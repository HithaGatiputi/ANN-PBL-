"""Baseline models for RC-DGNN comparative evaluation."""

from src.baselines.models import (
    BaselineConfig,
    MajorityBaseline,
    MarketEventLSTM,
    MarketLSTM,
    PersistenceBaseline,
    StaticGNNLSTM,
    build_event_dynamic_gnn,
    compute_static_correlation_adjacency,
    count_parameters,
)

__all__ = [
    "BaselineConfig",
    "MajorityBaseline",
    "MarketEventLSTM",
    "MarketLSTM",
    "PersistenceBaseline",
    "StaticGNNLSTM",
    "build_event_dynamic_gnn",
    "compute_static_correlation_adjacency",
    "count_parameters",
]
