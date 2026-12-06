"""Unit tests for Person 3 evaluation framework and baseline models."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.baselines.models import (
    MajorityBaseline,
    MarketEventLSTM,
    MarketLSTM,
    PersistenceBaseline,
    StaticGNNLSTM,
    build_event_dynamic_gnn,
    compute_static_correlation_adjacency,
)
from src.evaluation.metrics import (
    PREDICTION_COLUMNS,
    bootstrap_metric_ci,
    build_predictions_df,
    compute_calibration_data,
    compute_classification_metrics,
    mcnemar_test,
    paired_bootstrap_test,
    select_optimal_threshold,
)


def _dummy_batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    return {
        "X_market": torch.randn(batch_size, 36, 5, 12),
        "bar_observed": torch.ones(batch_size, 36, 5, dtype=torch.bool),
        "X_event": torch.randn(batch_size, 36, 44),
        "event_mask": torch.ones(batch_size, 36, dtype=torch.bool),
        "X_reaction": torch.randn(batch_size, 36, 5, 7),
        "reaction_mask": torch.ones(batch_size, 36, 5, 7, dtype=torch.bool),
        "X_macro": torch.randn(batch_size, 4),
        "raw_close": torch.full((batch_size, 36, 5), 2000.0) + torch.randn(batch_size, 36, 5),
        "y": torch.randint(0, 2, (batch_size,)).float(),
    }


def test_classification_metrics_and_confusion_matrix():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_prob = np.array([0.2, 0.8, 0.7, 0.9, 0.4, 0.1])
    # pred: [0, 1, 1, 1, 0, 0] -> TN=2, FP=1, FN=1, TP=2
    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert abs(m["accuracy"] - 4 / 6) < 1e-6
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["brier_score"] <= 1.0


def test_bootstrap_and_significance():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=100)
    p_good = np.clip(y_true * 0.7 + rng.uniform(0.0, 0.3, size=100), 0.01, 0.99)
    p_rand = rng.uniform(0.1, 0.9, size=100)

    ci = bootstrap_metric_ci(y_true, p_good, metric="macro_f1", n_resamples=100, seed=42)
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    paired = paired_bootstrap_test(y_true, p_good, p_rand, metric="macro_f1", n_resamples=100, seed=42)
    assert paired["diff"] > 0

    mc = mcnemar_test(y_true, p_good, p_rand)
    assert 0.0 <= mc["p_value"] <= 1.0


def test_calibration_and_threshold_selection():
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9, 0.4, 0.8])
    cal = compute_calibration_data(y_true, y_prob, n_bins=4)
    assert 0.0 <= cal["ece"] <= 1.0
    thresh, f1 = select_optimal_threshold(y_true, y_prob)
    assert 0.2 <= thresh <= 0.8
    assert f1 >= 0.8


def test_prediction_export_schema():
    meta = pd.DataFrame({
        "sample_id": ["S1", "S2"],
        "event_id": ["EV1", ""],
        "cutoff": ["2025-01-01 11:00:00", "2025-01-02 11:00:00"],
        "target_time": ["2025-01-01 12:00:00", "2025-01-02 12:00:00"],
    })
    df = build_predictions_df(["S1", "S2"], [1, 0], [0.75, 0.25], "test_model", samples_meta=meta)
    assert list(df.columns) == PREDICTION_COLUMNS
    assert list(df["y_pred"]) == [1, 0]


def test_baseline_models_forward_and_shapes():
    batch = _dummy_batch(4)
    maj = MajorityBaseline().fit(np.array([1, 1, 0, 1]))
    assert maj.predict_proba(4).shape == (4,)

    pers = PersistenceBaseline()
    p_pers = pers.predict_proba_batch(batch)
    assert p_pers.shape == (4,)
    assert np.all((p_pers > 0.0) & (p_pers < 1.0))

    adj = compute_static_correlation_adjacency(batch["X_market"].numpy())
    assert adj.shape == (5, 5)
    assert torch.allclose(adj.sum(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.all(adj.diag() >= 0.5)

    for model in (
        MarketLSTM(),
        MarketEventLSTM(),
        StaticGNNLSTM(adj),
        build_event_dynamic_gnn(),
    ):
        logits = model(batch)
        assert logits.shape == (4,)
        assert torch.isfinite(logits).all()


def test_rc_dgnn_legacy_checkpoint_and_regularized_preset():
    from src.models import RCDGNN, RCDGNNConfig
    from src.training.train_rc_dgnn import SmoothBCEWithLogitsLoss

    batch = _dummy_batch(4)

    # 1. Existing saved checkpoint must still load with zero key mismatches
    ckpt_path = ROOT / "artifacts" / "rc_dgnn" / "best_model.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        legacy_model = RCDGNN(RCDGNNConfig(**ckpt["model_config"]))
        legacy_model.load_state_dict(ckpt["model_state_dict"])
        legacy_model.eval()
        logits, adj = legacy_model(batch, return_graph=True)
        assert logits.shape == (4,)
        assert adj.shape == (4, 36, 5, 5)

    # 2. Regularized preset forward, backward, SmoothBCE, and MC-Dropout
    reg_model = RCDGNN(RCDGNNConfig.regularized())
    reg_model.train()
    logits, adj = reg_model(batch, return_graph=True)
    assert logits.shape == (4,)
    assert adj.shape == (4, 36, 5, 5)

    loss = SmoothBCEWithLogitsLoss(smoothing=0.05)(logits, batch["y"])
    assert torch.isfinite(loss)
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in reg_model.edge_generator.parameters()
    )

    mc_probs = reg_model.predict_mc_dropout(batch, n_samples=4)
    assert mc_probs.shape == (4,)
    assert torch.all((mc_probs > 0.0) & (mc_probs < 1.0))
