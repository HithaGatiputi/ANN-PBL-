"""Common evaluation metrics, bootstrap confidence intervals, and prediction export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

DEFAULT_THRESHOLD = 0.5
PREDICTION_COLUMNS = [
    "sample_id",
    "event_id",
    "prediction_cutoff",
    "target_timestamp",
    "y_true",
    "y_prob",
    "y_pred",
    "model_name",
]


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute all standard binary directional classification metrics.

    UP (1) is the positive class; DOWN (0) is the negative class.
    Confusion matrix uses [DOWN, UP] order for rows (true) and columns (pred).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.size == 0:
        raise ValueError("Cannot compute metrics on an empty array.")

    y_pred = (yp >= threshold).astype(np.int64)
    cm = confusion_matrix(yt, y_pred, labels=[0, 1])

    unique_classes = np.unique(yt)
    if len(unique_classes) < 2:
        roc_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(yt, yp))

    return {
        "threshold": float(threshold),
        "n_samples": int(yt.size),
        "positive_rate": float(yt.mean()),
        "accuracy": float(accuracy_score(yt, y_pred)),
        "precision": float(precision_score(yt, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(yt, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "brier_score": float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))),
        "confusion_matrix": cm.tolist(),
    }


def compute_classification_report(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    threshold: float = DEFAULT_THRESHOLD,
    as_dict: bool = False,
) -> str | dict[str, Any]:
    """Return sklearn classification report for DOWN (0) and UP (1)."""
    yt = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob, dtype=np.float64) >= threshold).astype(np.int64)
    return classification_report(
        yt,
        y_pred,
        labels=[0, 1],
        target_names=["DOWN (0)", "UP (1)"],
        zero_division=0,
        output_dict=as_dict,
    )


def select_optimal_threshold(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select threshold on validation probabilities maximizing macro F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    candidates = grid if grid is not None else np.linspace(0.20, 0.80, 61)
    best_thresh = DEFAULT_THRESHOLD
    best_f1 = -1.0
    for thresh in candidates:
        score = float(f1_score(yt, (yp >= thresh).astype(np.int64), average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return best_thresh, best_f1


def compute_roc_data(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
) -> dict[str, np.ndarray | float]:
    """Return FPR, TPR, thresholds, and ROC-AUC."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(yt)) < 2:
        return {"fpr": np.array([0.0, 1.0]), "tpr": np.array([0.0, 1.0]), "roc_auc": float("nan")}
    fpr, tpr, thresholds = roc_curve(yt, yp)
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "roc_auc": float(roc_auc_score(yt, yp))}


def compute_calibration_data(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute reliability curve coordinates and Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    prob_true, prob_pred = calibration_curve(yt, yp, n_bins=n_bins, strategy="uniform")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == 1.0:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))

    return {
        "prob_true": prob_true,
        "prob_pred": prob_pred,
        "ece": float(ece),
        "brier_score": float(brier_score_loss(yt, yp)),
    }


def _metric_fn(name: str, threshold: float = DEFAULT_THRESHOLD):
    if name == "macro_f1":
        return lambda yt, yp: float(f1_score(yt, (yp >= threshold).astype(np.int64), average="macro", zero_division=0))
    if name == "roc_auc":
        return lambda yt, yp: float(roc_auc_score(yt, yp)) if len(np.unique(yt)) >= 2 else float("nan")
    if name == "accuracy":
        return lambda yt, yp: float(accuracy_score(yt, (yp >= threshold).astype(np.int64)))
    if name == "brier_score":
        return lambda yt, yp: float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))
    raise ValueError(f"Unsupported bootstrap metric: {name}")


def bootstrap_metric_ci(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    metric: str = "macro_f1",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Compute point estimate and 95% percentile bootstrap CI (DATA_CONTRACT Section 10)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    fn = _metric_fn(metric, threshold=threshold)
    point = fn(yt, yp)

    rng = np.random.default_rng(seed)
    n = yt.size
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = fn(yt[idx], yp[idx])

    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}

    lo = float(np.percentile(valid, 100 * (alpha / 2)))
    hi = float(np.percentile(valid, 100 * (1 - alpha / 2)))
    return {"point": point, "ci_low": lo, "ci_high": hi}


def paired_bootstrap_test(
    y_true: np.ndarray | list[int],
    y_prob_model: np.ndarray | list[float],
    y_prob_baseline: np.ndarray | list[float],
    metric: str = "macro_f1",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Paired bootstrap test on (model - baseline) metric difference."""
    yt = np.asarray(y_true, dtype=np.int64)
    pm = np.asarray(y_prob_model, dtype=np.float64)
    pb = np.asarray(y_prob_baseline, dtype=np.float64)
    fn = _metric_fn(metric, threshold=threshold)

    obs_diff = fn(yt, pm) - fn(yt, pb)
    rng = np.random.default_rng(seed)
    n = yt.size
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = fn(yt[idx], pm[idx]) - fn(yt[idx], pb[idx])

    valid = diffs[np.isfinite(diffs)]
    if valid.size == 0:
        return {
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "significant": False,
            "p_value_two_sided": float("nan"),
        }

    lo = float(np.percentile(valid, 100 * (alpha / 2)))
    hi = float(np.percentile(valid, 100 * (1 - alpha / 2)))
    p_two = float(2.0 * min(np.mean(valid <= 0.0), np.mean(valid >= 0.0)))
    return {
        "diff": float(obs_diff),
        "ci_low": lo,
        "ci_high": hi,
        "significant": bool((lo > 0.0) or (hi < 0.0)),
        "p_value_two_sided": min(p_two, 1.0),
    }


def mcnemar_test(
    y_true: np.ndarray | list[int],
    y_prob_model: np.ndarray | list[float],
    y_prob_baseline: np.ndarray | list[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Exact/asymptotic McNemar test comparing two classifiers' accuracy."""
    from math import comb

    yt = np.asarray(y_true, dtype=np.int64)
    c_m = (np.asarray(y_prob_model, dtype=np.float64) >= threshold).astype(np.int64) == yt
    c_b = (np.asarray(y_prob_baseline, dtype=np.float64) >= threshold).astype(np.int64) == yt

    n10 = int(np.sum(c_m & ~c_b))  # model right, baseline wrong
    n01 = int(np.sum(~c_m & c_b))  # model wrong, baseline right
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": n10, "n01": n01, "statistic": 0.0, "p_value": 1.0, "significant": False}

    # Continuity-corrected chi-square when discordant pairs >= 25, else exact binomial
    stat = ((abs(n10 - n01) - 1.0) ** 2) / n_disc
    if n_disc < 25:
        k = min(n10, n01)
        p_val = 2.0 * sum(comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_val = min(1.0, float(p_val))
    else:
        # Survival function of chi2(df=1) via erfc
        from math import erfc, sqrt
        p_val = float(erfc(sqrt(stat / 2.0)))

    return {
        "n10": n10,
        "n01": n01,
        "statistic": float(stat),
        "p_value": p_val,
        "significant": bool(p_val < 0.05),
    }


def build_predictions_df(
    sample_ids: list[str] | np.ndarray,
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    model_name: str,
    samples_meta: pd.DataFrame | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """Construct a standardized prediction DataFrame matching DATA_CONTRACT Section 10."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= threshold).astype(np.int64)

    df = pd.DataFrame({
        "sample_id": list(sample_ids),
        "y_true": yt,
        "y_prob": yp,
        "y_pred": y_pred,
        "model_name": model_name,
    })

    if samples_meta is not None:
        meta_cols = [c for c in ("sample_id", "event_id", "cutoff", "target_time") if c in samples_meta.columns]
        merged = df.merge(samples_meta[meta_cols], on="sample_id", how="left")
        merged = merged.rename(columns={"cutoff": "prediction_cutoff", "target_time": "target_timestamp"})
    else:
        merged = df.copy()
        merged["event_id"] = ""
        merged["prediction_cutoff"] = pd.NaT
        merged["target_timestamp"] = pd.NaT

    for col in PREDICTION_COLUMNS:
        if col not in merged.columns:
            merged[col] = ""
    return merged[PREDICTION_COLUMNS]


def export_predictions(
    df: pd.DataFrame,
    output_path: Path | str,
) -> Path:
    """Save standardized predictions CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_predictions_with_meta(
    csv_path: Path | str,
    samples_meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load a prediction CSV and enrich with sample metadata if available."""
    df = pd.read_csv(csv_path, dtype={"sample_id": str})
    if df["sample_id"].isna().any() or not df["sample_id"].is_unique:
        raise ValueError(f"{csv_path}: missing or duplicate sample IDs")
    if not df["y_true"].isin([0, 1]).all() or not df["y_prob"].between(0, 1).all():
        raise ValueError(f"{csv_path}: invalid binary labels or probabilities")
    if samples_meta is not None and {"split", "y"}.issubset(samples_meta):
        expected = samples_meta.loc[samples_meta["split"].eq("test")].set_index("sample_id")
        split_file = Path(__file__).resolve().parents[2] / "data/processed/splits.json"
        split_ids = json.loads(split_file.read_text(encoding="utf-8"))["test"]["sample_ids"]
        if not expected.index.is_unique or set(expected.index) != set(split_ids):
            raise ValueError("Sample metadata differs from the frozen test split")
        if set(df["sample_id"]) != set(split_ids):
            raise ValueError(f"{csv_path}: prediction IDs differ from the frozen test split")
        df = df.set_index("sample_id").loc[split_ids].reset_index()
        if not np.array_equal(df["y_true"], expected.loc[split_ids, "y"]):
            raise ValueError(f"{csv_path}: target labels differ from metadata")
    if samples_meta is not None and not samples_meta.empty:
        join_cols = [
            c for c in (
                "sample_id", "event_id", "is_event", "event_category",
                "event_name", "cutoff", "target_time", "tau", "r",
            )
            if c in samples_meta.columns and c not in df.columns
        ]
        if join_cols:
            df = df.merge(samples_meta[["sample_id", *join_cols]], on="sample_id", how="left", validate="one_to_one")
    return df


def load_samples_metadata(proc_dir: Path, artifacts_dir: Path | None = None) -> pd.DataFrame:
    """Load samples.parquet if present, else construct fallback metadata from artifacts."""
    samples_path = proc_dir / "samples.parquet"
    if samples_path.exists():
        return pd.read_parquet(samples_path)

    # Fallback: build metadata from rc_dgnn test_predictions + selected_test_events.csv
    rows: list[pd.DataFrame] = []
    if artifacts_dir is not None:
        pred_path = artifacts_dir / "rc_dgnn" / "test_predictions.csv"
        if pred_path.exists():
            preds = pd.read_csv(pred_path)[["sample_id", "y_true"]].rename(columns={"y_true": "y"})
            preds["split"] = "test"
            preds["is_event"] = preds["sample_id"].astype(str).str.startswith("E")
            rows.append(preds)

    if not rows:
        return pd.DataFrame(columns=["sample_id", "split", "is_event", "event_id", "event_name", "event_category", "tau"])

    meta = rows[0]
    if artifacts_dir is not None:
        sel_path = artifacts_dir / "rc_dgnn" / "graph_weights" / "selected_test_events.csv"
        if sel_path.exists():
            sel = pd.read_csv(sel_path)
            meta = meta.merge(sel, on="sample_id", how="left")

    for col, default in (("event_id", ""), ("event_name", ""), ("event_category", ""), ("tau", "")):
        if col not in meta.columns:
            meta[col] = default
        else:
            meta[col] = meta[col].fillna(default)
    return meta
