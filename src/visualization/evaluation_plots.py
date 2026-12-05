"""Publication-quality evaluation, comparison, and ablation plots (Instruction.md 4F)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.dataset import PROC, ROOT
from src.evaluation.comparative import (
    ARTIFACTS_DIR,
    EVAL_DIR,
    MODEL_DISPLAY_NAMES,
    discover_ablation_artifacts,
    discover_model_artifacts,
    evaluate_model_suite,
)
from src.evaluation.error_analysis import analyze_model_errors
from src.evaluation.metrics import (
    compute_calibration_data,
    compute_classification_metrics,
    compute_roc_data,
    load_predictions_with_meta,
    load_samples_metadata,
)

EVAL_FIG_DIR = ROOT / "reports" / "figures" / "evaluation"
ASSETS = ["Gold", "USD", "Bonds", "Equities", "Oil"]


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


def plot_model_comparison(comp_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    """Bar chart comparing Macro F1 and ROC-AUC across baselines and RC-DGNN with 95% CIs."""
    _style()
    df = comp_df.copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, metric, title in [
        (axes[0], "macro_f1", "Macro F1-Score (95% Bootstrap CI)"),
        (axes[1], "roc_auc", "ROC-AUC (95% Bootstrap CI)"),
    ]:
        vals = df[metric].to_numpy()
        lo = vals - df[f"{metric}_ci_low"].to_numpy()
        hi = df[f"{metric}_ci_high"].to_numpy() - vals
        colors = ["#D97706" if m == "rc_dgnn" else "#3B82F6" for m in df["model_name"]]
        y_pos = np.arange(len(df))
        ax.barh(y_pos, vals, xerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], color=colors, alpha=0.9, capsize=4)
        ax.axvline(0.5, color="#64748B", linestyle="--", linewidth=1.1, label="Random (0.50)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["display_name"])
        ax.set_xlim(0.25, 0.75)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(metric.replace("_", " ").title())
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9)
        ax.legend(loc="lower right")

    fig.suptitle("Comparative Performance: Baselines vs Proposed RC-DGNN", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_roc_curves(
    model_dirs: dict[str, Path],
    samples_meta: pd.DataFrame,
    out_path: Path | None = None,
) -> plt.Figure:
    """Overlay ROC curves for all evaluated models."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    for name, mdir in model_dirs.items():
        df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        roc = compute_roc_data(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
        label = f"{MODEL_DISPLAY_NAMES.get(name, name)} (AUC={roc['roc_auc']:.3f})"
        lw = 2.6 if name == "rc_dgnn" else 1.5
        ls = "-" if name == "rc_dgnn" else "--"
        ax.plot(roc["fpr"], roc["tpr"], label=label, linewidth=lw, linestyle=ls)

    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Gold 60-min Direction Forecast", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_confusion_matrices(
    model_dirs: dict[str, Path],
    samples_meta: pd.DataFrame,
    out_path: Path | None = None,
) -> plt.Figure:
    """Grid of confusion matrices (DOWN, UP) for all models."""
    _style()
    names = list(model_dirs.keys())
    n = len(names)
    cols = min(4, max(1, n))
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, name in zip(axes_flat, names):
        df = load_predictions_with_meta(model_dirs[name] / "test_predictions.csv", samples_meta)
        m = compute_classification_metrics(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues" if name != "rc_dgnn" else "YlOrBr",
            cbar=False,
            xticklabels=["DOWN", "UP"],
            yticklabels=["DOWN", "UP"],
            ax=ax,
        )
        ax.set_title(f"{MODEL_DISPLAY_NAMES.get(name, name)}\nF1={m['macro_f1']:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle("Confusion Matrices Across Models", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_calibration_curves(
    model_dirs: dict[str, Path],
    samples_meta: pd.DataFrame,
    out_path: Path | None = None,
) -> plt.Figure:
    """Probability calibration reliability diagram."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], color="#64748B", linestyle="--", label="Perfectly calibrated")

    for name, mdir in model_dirs.items():
        if name in ("majority_class",):
            continue
        df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        cal = compute_calibration_data(df["y_true"].to_numpy(), df["y_prob"].to_numpy(), n_bins=8)
        lw = 2.5 if name == "rc_dgnn" else 1.5
        ax.plot(
            cal["prob_pred"],
            cal["prob_true"],
            marker="o",
            linewidth=lw,
            label=f"{MODEL_DISPLAY_NAMES.get(name, name)} (ECE={cal['ece']:.3f})",
        )

    ax.set_xlabel("Mean Predicted Probability P(UP)")
    ax.set_ylabel("Fraction of Positives (Actual UP)")
    ax.set_title("Probability Calibration Curves", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_training_curves(
    model_dirs: dict[str, Path],
    out_path: Path | None = None,
) -> plt.Figure:
    """Compare training and validation loss curves for neural models."""
    _style()
    neural = [(n, d / "training_history.csv") for n, d in model_dirs.items() if (d / "training_history.csv").exists()]
    if not neural:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No training_history.csv found", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, hpath in neural:
        hist = pd.read_csv(hpath)
        lbl = MODEL_DISPLAY_NAMES.get(name, name)
        lw = 2.4 if name == "rc_dgnn" else 1.4
        axes[0].plot(hist["epoch"], hist["train_loss"], label=lbl, linewidth=lw)
        axes[1].plot(hist["epoch"], hist["val_loss"], label=lbl, linewidth=lw)

    axes[0].set_title("Training Loss (BCE)", fontweight="bold")
    axes[1].set_title("Validation Loss (BCE)", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8.5)

    fig.suptitle("Training vs Validation Loss — Overfitting Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_ablation_chart(abl_df: pd.DataFrame, out_path: Path | None = None) -> plt.Figure:
    """Grouped bar chart of RC-DGNN ablation study."""
    _style()
    fig, ax = plt.subplots(figsize=(10, 5))
    melted = abl_df.melt(
        id_vars=["model_name", "display_name"],
        value_vars=["macro_f1", "roc_auc", "accuracy"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="display_name", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.axhline(0.5, color="#64748B", linestyle="--", linewidth=1.0)
    ax.set_ylim(0.35, 0.70)
    ax.set_xlabel("")
    ax.set_title("RC-DGNN Ablation Study (Test Split)", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def plot_event_category_performance(
    cat_df: pd.DataFrame,
    model_name: str = "RC-DGNN",
    out_path: Path | None = None,
) -> plt.Figure:
    """Bar chart of Macro F1 and Accuracy by event category."""
    _style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    if cat_df.empty:
        ax.text(0.5, 0.5, "No event category breakdown available", ha="center", va="center")
        return fig

    melted = cat_df.melt(
        id_vars=["event_category", "n_samples"],
        value_vars=["macro_f1", "accuracy", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="event_category", y="Score", hue="Metric", ax=ax, palette="viridis")
    ax.axhline(0.5, color="#64748B", linestyle="--", linewidth=1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"{model_name} — Performance by Event Category", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def generate_all_evaluation_plots(
    artifacts_root: Path = ARTIFACTS_DIR,
    fig_dir: Path = EVAL_FIG_DIR,
) -> list[Path]:
    """Generate and save all Person 3 evaluation figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    samples_meta = load_samples_metadata(PROC, artifacts_root)
    model_dirs = discover_model_artifacts(artifacts_root)
    abl_dirs = discover_ablation_artifacts(artifacts_root)

    saved: list[Path] = []
    comparison_path = EVAL_DIR / "model_comparison.csv"
    if artifacts_root == ARTIFACTS_DIR and comparison_path.is_file():
        comp_df = pd.read_csv(comparison_path)
    else:
        comp_df = evaluate_model_suite(model_dirs, samples_meta, n_bootstrap=500)
    if not comp_df.empty:
        p = fig_dir / "01_model_comparison.png"
        plot_model_comparison(comp_df, p)
        plt.close("all")
        saved.append(p)

    if model_dirs:
        for fn, fname in [
            (plot_roc_curves, "02_roc_curves.png"),
            (plot_confusion_matrices, "03_confusion_matrices.png"),
            (plot_calibration_curves, "04_calibration_curves.png"),
        ]:
            p = fig_dir / fname
            fn(model_dirs, samples_meta, p)
            plt.close("all")
            saved.append(p)

        p = fig_dir / "05_training_validation_loss.png"
        plot_training_curves(model_dirs, p)
        plt.close("all")
        saved.append(p)

    if abl_dirs:
        ablation_path = EVAL_DIR / "ablation_comparison.csv"
        if artifacts_root == ARTIFACTS_DIR and ablation_path.is_file():
            abl_df = pd.read_csv(ablation_path)
        else:
            abl_df = evaluate_model_suite(abl_dirs, samples_meta, n_bootstrap=500)
        if not abl_df.empty:
            p = fig_dir / "06_ablation_study.png"
            plot_ablation_chart(abl_df, p)
            plt.close("all")
            saved.append(p)

    if "rc_dgnn" in model_dirs:
        err = analyze_model_errors(
            model_dirs["rc_dgnn"] / "test_predictions.csv",
            samples_meta=samples_meta,
            history_csv=model_dirs["rc_dgnn"] / "training_history.csv",
        )
        p = fig_dir / "07_event_category_performance.png"
        plot_event_category_performance(err["by_event_category"], "RC-DGNN (Proposed)", p)
        plt.close("all")
        saved.append(p)

    return saved


if __name__ == "__main__":
    plt.switch_backend("Agg")
    paths = generate_all_evaluation_plots()
    print(f"Generated {len(paths)} evaluation figures:")
    for p in paths:
        print(f"  - {p}")
