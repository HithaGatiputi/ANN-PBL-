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
REACTION_START_BAR = 24  # Bars 24..35 cover the 60-minute early reaction window.


@dataclass(frozen=True)
class RCDGNNConfig:
    """Architecture dimensions and independent ablation switches.

    Without reaction features, set use_reaction=False. For node-only reaction
    features, keep use_reaction=True and set condition_edges_on_reaction=False.
    Set dynamic_graph=False to learn one shared static adjacency.
    Set use_event_embeddings=False to remove FinBERT PCA features while keeping
    sentiment, category and surprise, or use_event_context=False to omit all
    event inputs.

    Regularization & signal-preservation extensions (defaulting to False / "last"
    for backward compatibility with earlier checkpoints):
      - use_layer_norm: apply LayerNorm and Dropout in encoders and predictor.
      - use_bar_observed: append bar_observed flag to market inputs.
      - temporal_pool: "last" (legacy) or "last_and_reaction_mean" (adds reaction
        window pooling + Gold cutoff node residual).
      - input_noise_std: Gaussian jitter on observed market inputs during training.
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
    use_layer_norm: bool = False
    use_bar_observed: bool = False
    temporal_pool: str = "last"
    input_noise_std: float = 0.0

    @classmethod
    def regularized(cls, **overrides) -> "RCDGNNConfig":
        """Anti-overfitting preset tuned for noisy 5-min financial windows."""
        defaults = dict(
            market_dim=24,
            reaction_dim=12,
            event_dim=16,
            graph_dim=24,
            gat_heads=2,
            lstm_dim=32,
            lstm_layers=1,
            dropout=0.35,
            use_layer_norm=True,
            use_bar_observed=True,
            temporal_pool="last_and_reaction_mean",
            input_noise_std=0.05,
        )
        defaults.update(overrides)
        return cls(**defaults)


def _encoder_block(in_dim: int, out_dim: int, dropout: float, use_layer_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, out_dim)]
    if use_layer_norm:
        layers.append(nn.LayerNorm(out_dim))
    layers.append(nn.GELU())
    if use_layer_norm and dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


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
        if cfg.temporal_pool not in ("last", "last_and_reaction_mean"):
            raise ValueError(f"Unsupported temporal_pool: {cfg.temporal_pool}")

        market_in = MARKET_FEATURES + (1 if cfg.use_bar_observed else 0)
        self.market_encoder = _encoder_block(market_in, cfg.market_dim, cfg.dropout, cfg.use_layer_norm)

        self.reaction_encoder = None
        if cfg.use_reaction:
            self.reaction_encoder = _encoder_block(
                2 * REACTION_FEATURES, cfg.reaction_dim, cfg.dropout, cfg.use_layer_norm
            )

        self.event_encoder = None
        if cfg.use_event_context:
            event_inputs = EVENT_FEATURES
            if not cfg.use_event_embeddings:
                event_inputs -= EVENT_EMBEDDING_FEATURES
            self.event_encoder = _encoder_block(event_inputs, cfg.event_dim, cfg.dropout, cfg.use_layer_norm)

        node_dim = cfg.market_dim + (cfg.reaction_dim if cfg.use_reaction else 0)
        edge_dim = node_dim if cfg.condition_edges_on_reaction else cfg.market_dim
        event_dim = cfg.event_dim if cfg.use_event_context else 0
        self.edge_dropout = nn.Dropout(cfg.dropout) if cfg.use_layer_norm else nn.Identity()
        self.edge_generator = EdgeGenerator(
            edge_dim, event_dim, cfg.graph_dim, NUM_ASSETS, dynamic=cfg.dynamic_graph
        )
        self.gat = WeightedGAT(node_dim, cfg.graph_dim, cfg.gat_heads, cfg.dropout)

        readout_layers: list[nn.Module] = [nn.Linear(NUM_ASSETS * cfg.graph_dim, cfg.graph_dim)]
        if cfg.use_layer_norm:
            readout_layers.append(nn.LayerNorm(cfg.graph_dim))
        readout_layers.extend([nn.GELU(), nn.Dropout(cfg.dropout)])
        self.readout = nn.Sequential(*readout_layers)

        self.temporal = nn.LSTM(
            cfg.graph_dim, cfg.lstm_dim, num_layers=cfg.lstm_layers, batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )

        pred_in = cfg.lstm_dim + MACRO_FEATURES + event_dim
        if cfg.temporal_pool == "last_and_reaction_mean":
            pred_in += cfg.lstm_dim + cfg.graph_dim  # reaction-window mean + Gold cutoff residual

        pred_layers: list[nn.Module] = []
        if cfg.use_layer_norm:
            pred_layers.append(nn.LayerNorm(pred_in))
        pred_layers.extend([
            nn.Linear(pred_in, cfg.lstm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_dim, cfg.output_classes),
        ])
        self.predictor = nn.Sequential(*pred_layers)

    def forward(
        self, batch: dict[str, Tensor], *, return_graph: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        x_market = batch["X_market"]
        bar_obs = batch.get("bar_observed")
        if self.training and self.config.input_noise_std > 0.0:
            noise = torch.randn_like(x_market) * self.config.input_noise_std
            if bar_obs is not None:
                noise = noise * bar_obs.unsqueeze(-1).to(x_market.dtype)
            x_market = x_market + noise

        if self.config.use_bar_observed:
            if bar_obs is None:
                bar_obs = x_market.ne(0).any(dim=-1)
            x_market = torch.cat((x_market, bar_obs.unsqueeze(-1).to(x_market.dtype)), dim=-1)

        market = self.market_encoder(x_market)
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
        adjacency = self.edge_generator(self.edge_dropout(edge_nodes), event)
        graph_nodes = self.gat(nodes, adjacency)
        sequence = self.readout(graph_nodes.flatten(-2))
        lstm_out, (hidden, _) = self.temporal(sequence)

        context = [hidden[-1]]
        if self.config.temporal_pool == "last_and_reaction_mean":
            reaction_mean = lstm_out[:, REACTION_START_BAR:, :].mean(dim=1)
            gold_cutoff = graph_nodes[:, -1, 0, :]
            context.extend([reaction_mean, gold_cutoff])
        context.append(batch["X_macro"])
        if event is not None:
            context.append(event[:, -1])

        logits = self.predictor(torch.cat(context, dim=-1)).squeeze(-1)
        if return_graph:
            return logits, adjacency
        return logits

    @torch.inference_mode()
    def predict_mc_dropout(self, batch: dict[str, Tensor], n_samples: int = 20) -> Tensor:
        """Average sigmoid probabilities over stochastic dropout passes (Instruction.md 3D)."""
        if n_samples < 1:
            raise ValueError("n_samples must be >= 1")
        was_training = self.training
        # Enable dropout layers while keeping LayerNorm/LSTM deterministic
        self.eval()
        for mod in self.modules():
            if isinstance(mod, nn.Dropout):
                mod.train()
        probs = torch.stack([self.forward(batch).sigmoid() for _ in range(n_samples)], dim=0)
        self.train(was_training)
        return probs.mean(dim=0)
