"""Reaction-conditioned dynamic GAT-LSTM for binary gold forecasting."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.graph import EdgeGenerator, WeightedGAT

NUM_ASSETS = 5
MARKET_FEATURES = 12
REACTION_FEATURES = 7
EVENT_FEATURES = 44
EVENT_EMBEDDING_FEATURES = 32  # FinBERT PCA block at the start of X_event.
MACRO_FEATURES = 4


@dataclass(frozen=True)
class RCDGNNConfig:
    """Architecture dimensions and independent ablation switches.

    Without reaction features, set use_reaction=False. For node-only reaction
    features, keep use_reaction=True and set condition_edges_on_reaction=False.
    Set dynamic_graph=False to learn one shared static adjacency.
    Set use_event_embeddings=False to remove FinBERT PCA features while keeping
    sentiment, category and surprise, or use_event_context=False to omit all
    event inputs.
    """

    market_dim: int = 32
    reaction_dim: int = 16
    event_dim: int = 32
    graph_dim: int = 32
    gat_heads: int = 2
    lstm_dim: int = 64
    lstm_layers: int = 1
    dropout: float = 0.2
    output_classes: int = 1
    use_reaction: bool = True
    condition_edges_on_reaction: bool = True
    dynamic_graph: bool = True
    use_event_embeddings: bool = True
    use_event_context: bool = True


class RCDGNN(nn.Module):
    """Return one logit per sample, optionally with the pre-attention adjacency.

    The model consumes a batch from make_loaders(). Event context from each
    bar conditions that bar's graph; the cutoff bar's cumulative context and
    sample-level macro features enter the prediction head after the LSTM.
    The ordered node readout keeps the dataset's asset identities.
    """

    def __init__(self, config: RCDGNNConfig | None = None) -> None:
        super().__init__()
        self.config = cfg = config if config is not None else RCDGNNConfig()
        if cfg.output_classes != 1:
            raise ValueError("Binary forecasting requires one output logit")
        self.market_encoder = nn.Sequential(nn.Linear(MARKET_FEATURES, cfg.market_dim), nn.GELU())
        self.reaction_encoder = None
        if cfg.use_reaction:
            self.reaction_encoder = nn.Sequential(
                nn.Linear(2 * REACTION_FEATURES, cfg.reaction_dim), nn.GELU()
            )

        self.event_encoder = None
        if cfg.use_event_context:
            event_inputs = EVENT_FEATURES
            if not cfg.use_event_embeddings:
                event_inputs -= EVENT_EMBEDDING_FEATURES
            self.event_encoder = nn.Sequential(nn.Linear(event_inputs, cfg.event_dim), nn.GELU())

        node_dim = cfg.market_dim + (cfg.reaction_dim if cfg.use_reaction else 0)
        edge_dim = node_dim if cfg.condition_edges_on_reaction else cfg.market_dim
        event_dim = cfg.event_dim if cfg.use_event_context else 0
        self.edge_generator = EdgeGenerator(
            edge_dim, event_dim, cfg.graph_dim, NUM_ASSETS, dynamic=cfg.dynamic_graph
        )
        self.gat = WeightedGAT(node_dim, cfg.graph_dim, cfg.gat_heads, cfg.dropout)
        self.readout = nn.Sequential(
            nn.Linear(NUM_ASSETS * cfg.graph_dim, cfg.graph_dim), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.temporal = nn.LSTM(
            cfg.graph_dim, cfg.lstm_dim, num_layers=cfg.lstm_layers, batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.predictor = nn.Sequential(
            nn.Linear(cfg.lstm_dim + MACRO_FEATURES + event_dim, cfg.lstm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_dim, cfg.output_classes),
        )

    def forward(
        self, batch: dict[str, Tensor], *, return_graph: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        market = self.market_encoder(batch["X_market"])
        nodes = market
        if self.reaction_encoder is not None:
            available = batch["reaction_mask"]
            reaction = batch["X_reaction"].masked_fill(~available, 0)
            encoded = self.reaction_encoder(torch.cat((reaction, available.to(reaction.dtype)), dim=-1))
            encoded = encoded.masked_fill(~available.any(dim=-1, keepdim=True), 0)
            nodes = torch.cat((market, encoded), dim=-1)

        event = None
        if self.event_encoder is not None:
            event_input = batch["X_event"]
            event_mask = batch.get("event_mask")
            if event_mask is None:
                event_mask = event_input.ne(0).any(dim=-1)
            if not self.config.use_event_embeddings:
                event_input = event_input[..., EVENT_EMBEDDING_FEATURES:]
            event_input = event_input.masked_fill(~event_mask.unsqueeze(-1), 0)
            event = self.event_encoder(event_input).masked_fill(~event_mask.unsqueeze(-1), 0)

        edge_nodes = nodes if self.config.condition_edges_on_reaction else market
        adjacency = self.edge_generator(edge_nodes, event)
        graph_nodes = self.gat(nodes, adjacency)
        sequence = self.readout(graph_nodes.flatten(-2))
        _, (hidden, _) = self.temporal(sequence)
        context = [hidden[-1], batch["X_macro"]]
        if event is not None:
            context.append(event[:, -1])
        logits = self.predictor(torch.cat(context, dim=-1)).squeeze(-1)
        if return_graph:
            return logits, adjacency
        return logits
