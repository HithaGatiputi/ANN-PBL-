"""Comparative evaluation, ablation consolidation, and statistical significance testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import PROC, ROOT
from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    bootstrap_metric_ci,
    compute_classification_metrics,
    compute_classification_report,
    load_predictions_with_meta,
    load_samples_metadata,
    mcnemar_test,
    paired_bootstrap_test,
)

ARTIFACTS_DIR = ROOT / "artifacts"
EVAL_DIR = ARTIFACTS_DIR / "evaluation"

MODEL_DISPLAY_NAMES = {
    "majority_class": "Majority Class",
    "persistence": "Persistence (Prev 60m)",
    "market_lstm": "LSTM (Market Only)",
    "market_event_lstm": "LSTM + FinBERT",
    "static_gnn_lstm": "Static GNN + LSTM",
    "event_dynamic_gnn": "Event Dynamic GNN",
    "rc_dgnn": "RC-DGNN (Proposed)",
    "without_reaction_conditioning": "Ablation: No Reaction",
    "static_graph": "Ablation: Static Graph",
    "without_event_embeddings": "Ablation: No FinBERT PCA",
    "reaction_node_features_only": "Ablation: Reaction Node-Only",
}


def discover_model_artifacts(artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Path]:
    """Return mapping of model_name -> artifact directory for all available models."""
    found: dict[str, Path] = {}
    baselines_dir = artifacts_root / "baselines"
    if baselines_dir.exists():
        for d in sorted(baselines_dir.iterdir()):
            if d.is_dir() and (d / "test_predictions.csv").exists():
                found[d.name] = d

    rc_dir = artifacts_root / "rc_dgnn"
    if (rc_dir / "test_predictions.csv").exists():
        found["rc_dgnn"] = rc_dir

    no_reaction = rc_dir / "ablations" / "without_reaction_conditioning"
    if "event_dynamic_gnn" not in found and (no_reaction / "test_predictions.csv").is_file():
        found["event_dynamic_gnn"] = no_reaction
    return found


def discover_ablation_artifacts(artifacts_root: Path = ARTIFACTS_DIR) -> dict[str, Path]:
    """Return mapping of variant_name -> artifact directory for RC-DGNN and its ablations."""
    found: dict[str, Path] = {}
    rc_dir = artifacts_root / "rc_dgnn"
    if (rc_dir / "test_predictions.csv").exists():
        found["rc_dgnn"] = rc_dir
    abl_dir = rc_dir / "ablations"
    if abl_dir.exists():
        for d in sorted(abl_dir.iterdir()):
            if d.is_dir() and (d / "test_predictions.csv").exists():
                found[d.name] = d
    return found


def _read_optional_json(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def evaluate_model_suite(
    model_dirs: dict[str, Path],
    samples_meta: pd.DataFrame,
    event_only: bool = False,
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Evaluate a dictionary of models on all test samples or event-only subset."""
    rows: list[dict[str, Any]] = []
    for name, mdir in model_dirs.items():
        df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        if event_only and "is_event" in df.columns:
            df = df[df["is_event"] == True].copy()
        if df.empty:
            continue

        yt = df["y_true"].to_numpy(dtype=np.int64)
        yp = df["y_prob"].to_numpy(dtype=np.float64)
        metrics = compute_classification_metrics(yt, yp, DEFAULT_THRESHOLD)
        f1_ci = bootstrap_metric_ci(yt, yp, metric="macro_f1", n_resamples=n_bootstrap)
        auc_ci = bootstrap_metric_ci(yt, yp, metric="roc_auc", n_resamples=n_bootstrap)

        test_json = _read_optional_json(mdir / "test_metrics.json")
        rows.append({
            "model_name": name,
            "display_name": MODEL_DISPLAY_NAMES.get(name, name),
            "n_samples": metrics["n_samples"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "macro_f1": metrics["macro_f1"],
            "macro_f1_ci_low": f1_ci["ci_low"],
            "macro_f1_ci_high": f1_ci["ci_high"],
            "roc_auc": metrics["roc_auc"],
            "roc_auc_ci_low": auc_ci["ci_low"],
            "roc_auc_ci_high": auc_ci["ci_high"],
            "brier_score": metrics["brier_score"],
            "n_parameters": test_json.get("n_parameters", np.nan),
            "inference_time_ms": test_json.get("inference_time_ms", np.nan),
        })

    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False) if rows else pd.DataFrame()


def compute_pairwise_significance(
    model_dirs: dict[str, Path],
    samples_meta: pd.DataFrame,
    reference_model: str = "rc_dgnn",
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """Compare reference_model against every other model via paired bootstrap & McNemar."""
    if reference_model not in model_dirs:
        return pd.DataFrame()

    ref_df = load_predictions_with_meta(model_dirs[reference_model] / "test_predictions.csv", samples_meta)
    ref_df = ref_df.sort_values("sample_id").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for name, mdir in model_dirs.items():
        if name == reference_model:
            continue
        base_df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        merged = ref_df[["sample_id", "y_true", "y_prob"]].merge(
            base_df[["sample_id", "y_prob"]],
            on="sample_id",
            suffixes=("_ref", "_base"),
        )
        if merged.empty:
            continue

        yt = merged["y_true"].to_numpy(dtype=np.int64)
        pm = merged["y_prob_ref"].to_numpy(dtype=np.float64)
        pb = merged["y_prob_base"].to_numpy(dtype=np.float64)

        f1_test = paired_bootstrap_test(yt, pm, pb, metric="macro_f1", n_resamples=n_bootstrap)
        auc_test = paired_bootstrap_test(yt, pm, pb, metric="roc_auc", n_resamples=n_bootstrap)
        mc_test = mcnemar_test(yt, pm, pb)

        rows.append({
            "reference": reference_model,
            "baseline": name,
            "display_name": MODEL_DISPLAY_NAMES.get(name, name),
            "macro_f1_diff": f1_test["diff"],
            "macro_f1_ci_low": f1_test["ci_low"],
            "macro_f1_ci_high": f1_test["ci_high"],
            "macro_f1_sig": f1_test["significant"],
            "roc_auc_diff": auc_test["diff"],
            "roc_auc_ci_low": auc_test["ci_low"],
            "roc_auc_ci_high": auc_test["ci_high"],
            "roc_auc_sig": auc_test["significant"],
            "mcnemar_p_value": mc_test["p_value"],
            "mcnemar_sig": mc_test["significant"],
        })

    return pd.DataFrame(rows)


def run_comparative_evaluation(
    artifacts_root: Path = ARTIFACTS_DIR,
    output_dir: Path = EVAL_DIR,
    n_bootstrap: int = 1000,
) -> dict[str, pd.DataFrame]:
    """Run full comparative evaluation, event-only evaluation, ablations, and significance tests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_meta = load_samples_metadata(PROC, artifacts_root)

    model_dirs = discover_model_artifacts(artifacts_root)
    ablation_dirs = discover_ablation_artifacts(artifacts_root)

    all_comp = evaluate_model_suite(model_dirs, samples_meta, event_only=False, n_bootstrap=n_bootstrap)
    ev_comp = evaluate_model_suite(model_dirs, samples_meta, event_only=True, n_bootstrap=n_bootstrap)
    abl_comp = evaluate_model_suite(ablation_dirs, samples_meta, event_only=False, n_bootstrap=n_bootstrap)
    sig_df = compute_pairwise_significance(model_dirs, samples_meta, n_bootstrap=n_bootstrap)

    if not all_comp.empty:
        all_comp.to_csv(output_dir / "model_comparison.csv", index=False)
    if not ev_comp.empty:
        ev_comp.to_csv(output_dir / "model_comparison_events_only.csv", index=False)
    if not abl_comp.empty:
        abl_comp.to_csv(output_dir / "ablation_comparison.csv", index=False)
    if not sig_df.empty:
        sig_df.to_csv(output_dir / "statistical_tests.csv", index=False)

    details = {}
    for name, folder in model_dirs.items():
        predictions = load_predictions_with_meta(folder / "test_predictions.csv", samples_meta)
        labels, probs = predictions["y_true"], predictions["y_prob"]
        details[name] = {
            "metrics": compute_classification_metrics(labels, probs),
            "classes": compute_classification_report(labels, probs, as_dict=True),
        }
    (output_dir / "class_metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    return {
        "all_samples": all_comp,
        "events_only": ev_comp,
        "ablations": abl_comp,
        "significance": sig_df,
    }


if __name__ == "__main__":
    from src.evaluation.error_analysis import export_error_analysis

    out = run_comparative_evaluation()
    for name, directory in discover_model_artifacts().items():
        export_error_analysis(name, directory)
    for k, df in out.items():
        print(f"=== {k} ({len(df)} rows) ===")
        if not df.empty:
            print(df.to_string(index=False))
