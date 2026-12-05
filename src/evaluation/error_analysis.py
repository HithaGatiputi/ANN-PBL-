"""Error analysis, regime breakdowns, and overfitting diagnostics (Instruction.md 4E)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import PROC, ROOT
from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    compute_classification_metrics,
    load_predictions_with_meta,
    load_samples_metadata,
)

ARTIFACTS_DIR = ROOT / "artifacts"
ERROR_DIR = ARTIFACTS_DIR / "evaluation" / "error_analysis"


def analyze_model_errors(
    pred_csv: Path | str,
    samples_meta: pd.DataFrame | None = None,
    tensors_path: Path | None = None,
    history_csv: Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Perform comprehensive error analysis on a model's test predictions."""
    if samples_meta is None:
        samples_meta = load_samples_metadata(PROC, ARTIFACTS_DIR)

    df = load_predictions_with_meta(pred_csv, samples_meta)
    yt = df["y_true"].to_numpy(dtype=np.int64)
    yp = df["y_prob"].to_numpy(dtype=np.float64)
    y_pred = (yp >= threshold).astype(np.int64)

    df["y_pred"] = y_pred
    df["correct"] = yt == y_pred
    df["error_type"] = np.where(
        (yt == 1) & (y_pred == 1), "TP",
        np.where((yt == 0) & (y_pred == 0), "TN",
        np.where((yt == 0) & (y_pred == 1), "FP", "FN")),
    )
    df["confidence"] = np.abs(yp - 0.5)

    # 1. Event vs non-event performance
    event_vs_nonevent: dict[str, Any] = {}
    if "is_event" in df.columns:
        for flag, label in [(True, "event"), (False, "non_event")]:
            sub = df[df["is_event"] == flag]
            if not sub.empty:
                event_vs_nonevent[label] = compute_classification_metrics(
                    sub["y_true"].to_numpy(), sub["y_prob"].to_numpy(), threshold
                )

    # 2. Event category breakdown
    category_rows: list[dict[str, Any]] = []
    if "event_category" in df.columns:
        ev_df = df[df.get("is_event", True) == True]
        for cat, grp in ev_df.groupby("event_category", dropna=True):
            m = compute_classification_metrics(grp["y_true"].to_numpy(), grp["y_prob"].to_numpy(), threshold)
            m["event_category"] = str(cat)
            category_rows.append(m)

    # 3. Volatility regime breakdown (using vol_12 at cutoff bar from tensors.npz if available)
    volatility_breakdown: dict[str, Any] = {}
    t_path = tensors_path or (PROC / "tensors.npz")
    if t_path.exists() and "idx" in samples_meta.columns:
        # X_market feature index 8 is vol_12 for Gold at the cutoff.
        with np.load(t_path, allow_pickle=False) as tensors:
            if not np.array_equal(tensors["sample_id"], samples_meta.sort_values("idx")["sample_id"]):
                raise ValueError("Volatility tensors and sample metadata are misaligned")
            vol_all = tensors["X_market"][:, -1, 0, 8].copy()
        idx_map = samples_meta.set_index("sample_id")["idx"].to_dict()
        vols = np.array([vol_all[idx_map[sid]] if sid in idx_map else np.nan for sid in df["sample_id"]])
        df["gold_vol_12"] = vols
        valid_vol = np.isfinite(vols)
        if valid_vol.sum() >= 10:
            med = float(np.nanmedian(vols))
            for cond, label in [(vols >= med, "high_volatility"), (vols < med, "low_volatility")]:
                sub = df[cond & valid_vol]
                if not sub.empty:
                    m = compute_classification_metrics(sub["y_true"].to_numpy(), sub["y_prob"].to_numpy(), threshold)
                    m["vol_median_cutoff"] = med
                    volatility_breakdown[label] = m

    # 4. Move-size regime breakdown (using |r|)
    move_size_breakdown: dict[str, Any] = {}
    if "r" in df.columns:
        abs_r = df["r"].abs().to_numpy()
        valid_r = np.isfinite(abs_r)
        if valid_r.sum() >= 10:
            med_r = float(np.nanmedian(abs_r))
            for cond, label in [(abs_r >= med_r, "large_move"), (abs_r < med_r, "small_move")]:
                sub = df[cond & valid_r]
                if not sub.empty:
                    move_size_breakdown[label] = compute_classification_metrics(
                        sub["y_true"].to_numpy(), sub["y_prob"].to_numpy(), threshold
                    )

    # 5. Overfitting diagnostics from training_history.csv
    overfitting: dict[str, Any] = {}
    if history_csv is not None and Path(history_csv).exists():
        hist = pd.read_csv(history_csv)
        if not hist.empty and "train_loss" in hist.columns and "val_loss" in hist.columns:
            best_row = hist.loc[hist["val_macro_f1"].idxmax()] if "val_macro_f1" in hist.columns else hist.iloc[-1]
            overfitting = {
                "epochs_run": int(len(hist)),
                "best_epoch": int(best_row["epoch"]) if "epoch" in best_row else int(len(hist)),
                "train_loss_at_best": float(best_row["train_loss"]),
                "val_loss_at_best": float(best_row["val_loss"]),
                "loss_gap_at_best": float(best_row["val_loss"] - best_row["train_loss"]),
                "final_train_loss": float(hist["train_loss"].iloc[-1]),
                "final_val_loss": float(hist["val_loss"].iloc[-1]),
            }

    # 6. Top failure cases (confident mistakes)
    mistakes = df[~df["correct"]].sort_values("confidence", ascending=False)
    cols = [c for c in ("sample_id", "event_id", "event_name", "event_category", "is_event", "y_true", "y_pred", "y_prob", "error_type", "r") if c in mistakes.columns]

    return {
        "overall": compute_classification_metrics(yt, yp, threshold),
        "counts": {
            "TP": int((df["error_type"] == "TP").sum()),
            "TN": int((df["error_type"] == "TN").sum()),
            "FP": int((df["error_type"] == "FP").sum()),
            "FN": int((df["error_type"] == "FN").sum()),
        },
        "event_vs_nonevent": event_vs_nonevent,
        "by_event_category": pd.DataFrame(category_rows),
        "by_volatility": volatility_breakdown,
        "by_move_size": move_size_breakdown,
        "overfitting": overfitting,
        "top_failures": mistakes.groupby("error_type", sort=False).head(5)[cols],
        "top_correct": df[df["correct"]].sort_values("confidence", ascending=False)
            .groupby("error_type", sort=False).head(5)[cols],
        "predictions_enriched": df,
    }


def export_error_analysis(
    model_name: str = "rc_dgnn",
    model_dir: Path | None = None,
    output_dir: Path = ERROR_DIR,
) -> dict[str, Any]:
    """Run and save error analysis artifacts for a given model."""
    mdir = model_dir or (ARTIFACTS_DIR / model_name)
    out = output_dir / model_name
    out.mkdir(parents=True, exist_ok=True)

    res = analyze_model_errors(
        pred_csv=mdir / "test_predictions.csv",
        history_csv=mdir / "training_history.csv",
    )

    summary = {
        "model_name": model_name,
        "overall": res["overall"],
        "counts": res["counts"],
        "event_vs_nonevent": res["event_vs_nonevent"],
        "by_volatility": res["by_volatility"],
        "by_move_size": res["by_move_size"],
        "overfitting": res["overfitting"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if isinstance(res["by_event_category"], pd.DataFrame) and not res["by_event_category"].empty:
        res["by_event_category"].to_csv(out / "by_event_category.csv", index=False)
    if isinstance(res["top_failures"], pd.DataFrame) and not res["top_failures"].empty:
        res["top_failures"].to_csv(out / "top_failures.csv", index=False)
    res["top_correct"].to_csv(out / "top_correct.csv", index=False)
    return res
