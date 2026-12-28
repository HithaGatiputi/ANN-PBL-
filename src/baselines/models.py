"""Baseline models for event-driven gold directional forecasting.

All neural baselines follow the DATA_CONTRACT.md Section 10 batch contract
and return one binary classification logit per sample ([B]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from src.graph import EdgeGenerator, WeightedGAT
from src.models import RCDGNN, RCDGNNConfig

NUM_ASSETS = 5
MARKET_FEATURES = 12
EVENT_FEATURES = 44
MACRO_FEATURES = 4


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters of a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class MajorityBaseline:
    """Predict the training-set majority class probability for all samples."""

    def __init__(self) -> None:
        self.majority_prob: float = 0.5
        self.majority_class: int = 1

    def fit(self, y_train: np.ndarray) -> "MajorityBaseline":
        yt = np.asarray(y_train, dtype=np.float64)
        pos_rate = float(yt.mean())
        self.majority_class = 1 if pos_rate >= 0.5 else 0
        # Use empirical training positive rate as calibrated probability,
        # or 1.0/0.0 if strictly hard-class; empirical rate gives valid Brier/AUC=0.5
        # while thresholding at 0.5 yields the exact majority class.
        self.majority_prob = pos_rate if pos_rate != 0.5 else 0.5001
        return self

    def predict_proba(self, n_samples: int) -> np.ndarray:
        return np.full(n_samples, self.majority_prob, dtype=np.float64)


class PersistenceBaseline:
    """Predict gold direction based on the previous 60-minute observed gold move.

    Uses raw_close at cutoff (t=35) vs anchor/pseudo-event time (t=23),
    falling back to scaled log_ret_12 at t=35 if raw_close is NaN.
    """

    def predict_proba_batch(self, batch: dict[str, Tensor]) -> np.ndarray:
        raw = batch["raw_close"].cpu().numpy()  # [B, 36, 5], asset 0 = Gold
        gold_c = raw[:, -1, 0]
        gold_tau = raw[:, 23, 0]
        valid = np.isfinite(gold_c) & np.isfinite(gold_tau) & (gold_tau > 0)

        # Fallback: scaled log_ret_12 (feature index 2) at cutoff bar
        fallback = batch["X_market"][:, -1, 0, 2].cpu().numpy()
        diff = np.where(valid, np.log(np.clip(gold_c, 1e-8, None) / np.clip(gold_tau, 1e-8, None)), fallback)
        # Map return smoothly to (0, 1) around 0.5 so ROC-AUC & Brier work meaningfully,
        # while >= 0.5 corresponds exactly to diff > 0 (positive return).
        probs = 1.0 / (1.0 + np.exp(-np.clip(diff * 100.0, -20.0, 20.0)))
        # Ensure exact 0 return maps below 0.5 (tie -> DOWN=0 per contract)
        probs = np.where(diff <= 0, np.minimum(probs, 0.4999), np.maximum(probs, 0.5001))
        return probs.astype(np.float64)


@dataclass(frozen=True)
class BaselineConfig:
    market_dim: int = 32
    event_dim: int = 32
    graph_dim: int = 32
    gat_heads: int = 2
    lstm_dim: int = 64
    lstm_layers: int = 1
    dropout: float = 0.2


class MarketLSTM(nn.Module):
    """Baseline 3: LSTM using market features only (X_market)."""

    def __init__(self, config: BaselineConfig | None = None) -> None:
        super().__init__()
        cfg = config or BaselineConfig()
        self.encoder = nn.Sequential(
            nn.Linear(NUM_ASSETS * MARKET_FEATURES, cfg.lstm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.temporal = nn.LSTM(
            cfg.lstm_dim,
            cfg.lstm_dim,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.predictor = nn.Sequential(
            nn.Linear(cfg.lstm_dim, cfg.lstm_dim // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_dim // 2, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        x = batch["X_market"].flatten(-2)  # [B, T, N*F]
        h = self.encoder(x)
        _, (hidden, _) = self.temporal(h)
        return self.predictor(hidden[-1]).squeeze(-1)


class MarketEventLSTM(nn.Module):
    """Baseline 4: LSTM + FinBERT using market data and event embeddings."""

    def __init__(self, config: BaselineConfig | None = None) -> None:
        super().__init__()
        cfg = config or BaselineConfig()
        self.market_encoder = nn.Sequential(
            nn.Linear(NUM_ASSETS * MARKET_FEATURES, cfg.market_dim * 2),
            nn.GELU(),
        )
        self.event_encoder = nn.Sequential(
            nn.Linear(EVENT_FEATURES, cfg.event_dim),
            nn.GELU(),
        )
        self.temporal = nn.LSTM(
            cfg.market_dim * 2 + cfg.event_dim,
            cfg.lstm_dim,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.predictor = nn.Sequential(
            nn.Linear(cfg.lstm_dim + MACRO_FEATURES + cfg.event_dim, cfg.lstm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_dim, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        market = self.market_encoder(batch["X_market"].flatten(-2))
        ev_in = batch["X_event"]
        ev_mask = batch.get("event_mask")
        if ev_mask is None:
            ev_mask = ev_in.ne(0).any(dim=-1)
        ev_in = ev_in.masked_fill(~ev_mask.unsqueeze(-1), 0.0)
        event = self.event_encoder(ev_in).masked_fill(~ev_mask.unsqueeze(-1), 0.0)

        seq = torch.cat((market, event), dim=-1)
        _, (hidden, _) = self.temporal(seq)
        ctx = torch.cat((hidden[-1], batch["X_macro"], event[:, -1]), dim=-1)
        return self.predictor(ctx).squeeze(-1)


def compute_static_correlation_adjacency(X_market_train: np.ndarray) -> Tensor:
    """Compute a fixed positive row-normalized [N, N] adjacency from training correlations.

    Uses 1-bar log returns (feature index 0) across all training windows and bars.
    Half weight is reserved for self-loops (matching EdgeGenerator convention).
    """
    # X_market_train: [S, T, N, F]
    returns = X_market_train[..., 0].reshape(-1, NUM_ASSETS)  # [S*T, N]
    corr = np.corrcoef(returns, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    # Convert absolute correlation to positive weights via softmax-like normalization
    abs_corr = np.abs(corr)
    np.fill_diagonal(abs_corr, 0.0)
    row_sums = abs_corr.sum(axis=1, keepdims=True)
    off_diag = np.where(row_sums > 0, abs_corr / np.clip(row_sums, 1e-8, None), 1.0 / (NUM_ASSETS - 1))
    np.fill_diagonal(off_diag, 0.0)
    adj = 0.5 * np.eye(NUM_ASSETS, dtype=np.float32) + 0.5 * off_diag.astype(np.float32)
    return torch.from_numpy(adj)


class StaticGNNLSTM(nn.Module):
    """Baseline 5: Static GNN + LSTM using a fixed training-correlation adjacency."""

    def __init__(self, static_adjacency: Tensor | None = None, config: BaselineConfig | None = None) -> None:
        super().__init__()
        cfg = config or BaselineConfig()
        if static_adjacency is None:
            static_adjacency = torch.full((NUM_ASSETS, NUM_ASSETS), 0.5 / NUM_ASSETS) + 0.5 * torch.eye(NUM_ASSETS)
        self.register_buffer("static_adjacency", static_adjacency.float())

        self.market_encoder = nn.Sequential(nn.Linear(MARKET_FEATURES, cfg.market_dim), nn.GELU())
        self.event_encoder = nn.Sequential(nn.Linear(EVENT_FEATURES, cfg.event_dim), nn.GELU())
        self.gat = WeightedGAT(cfg.market_dim, cfg.graph_dim, cfg.gat_heads, cfg.dropout)
        self.readout = nn.Sequential(
            nn.Linear(NUM_ASSETS * cfg.graph_dim, cfg.graph_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.temporal = nn.LSTM(
            cfg.graph_dim,
            cfg.lstm_dim,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        self.predictor = nn.Sequential(
            nn.Linear(cfg.lstm_dim + MACRO_FEATURES + cfg.event_dim, cfg.lstm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.lstm_dim, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        nodes = self.market_encoder(batch["X_market"])  # [B, T, N, D]
        b, t, _, _ = nodes.shape
        adj = self.static_adjacency.unsqueeze(0).unsqueeze(0).expand(b, t, -1, -1)
        graph_nodes = self.gat(nodes, adj)
        seq = self.readout(graph_nodes.flatten(-2))
        _, (hidden, _) = self.temporal(seq)

        ev_in = batch["X_event"]
        ev_mask = batch.get("event_mask")
        if ev_mask is None:
            ev_mask = ev_in.ne(0).any(dim=-1)
        ev_in = ev_in.masked_fill(~ev_mask.unsqueeze(-1), 0.0)
        event = self.event_encoder(ev_in).masked_fill(~ev_mask.unsqueeze(-1), 0.0)

        ctx = torch.cat((hidden[-1], batch["X_macro"], event[:, -1]), dim=-1)
        return self.predictor(ctx).squeeze(-1)


def build_event_dynamic_gnn(
    market_dim: int = 32,
    event_dim: int = 32,
    graph_dim: int = 32,
    gat_heads: int = 2,
    lstm_dim: int = 64,
    dropout: float = 0.2,
) -> RCDGNN:
    """Baseline 6: Event-conditioned Dynamic GNN without reaction signatures."""
    cfg = RCDGNNConfig(
        market_dim=market_dim,
        event_dim=event_dim,
        graph_dim=graph_dim,
        gat_heads=gat_heads,
        lstm_dim=lstm_dim,
        dropout=dropout,
        use_reaction=False,
        condition_edges_on_reaction=False,
        dynamic_graph=True,
        use_event_embeddings=True,
        use_event_context=True,
    )
    return RCDGNN(cfg)
