"""Dark-themed interactive-ready Matplotlib charts for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from app.data_loader import ASSETS, REACTION_FEATURE_NAMES, get_display_name
from src.evaluation.metrics import (
    compute_calibration_data,
    compute_classification_metrics,
    compute_roc_data,
    load_predictions_with_meta,
)

BG_DARK = "#0E1117"
PANEL_DARK = "#161B22"
GRID_DARK = "#262D3A"
TEXT_LIGHT = "#E6EDF3"
MUTED_LIGHT = "#8B949E"
GOLD_HEX = "#F59E0B"
ASSET_COLORS = {
    "Gold": "#F59E0B",
    "USD": "#38BDF8",
    "Bonds": "#A78BFA",
    "Equities": "#34D399",
    "Oil": "#F87171",
}


def _apply_dark_theme(fig: plt.Figure, axes) -> None:
    fig.patch.set_facecolor(BG_DARK)
    for ax in np.atleast_1d(axes).ravel():
        ax.set_facecolor(PANEL_DARK)
        ax.tick_params(colors=TEXT_LIGHT, labelsize=9)
        ax.xaxis.label.set_color(TEXT_LIGHT)
        ax.yaxis.label.set_color(TEXT_LIGHT)
        ax.title.set_color(TEXT_LIGHT)
        ax.grid(color=GRID_DARK, linestyle="--", linewidth=0.6, alpha=0.7)
        for spine in ax.spines.values():
            spine.set_color(GRID_DARK)


def fig_asset_movements(raw_close: np.ndarray) -> plt.Figure:
    """Plot 5-asset % price change relative to anchor time tau (bar 23)."""
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    _apply_dark_theme(fig, ax)

    x_mins = np.arange(-115, 65, 5)  # 36 bars: tau-115 to tau+60
    ax.axvspan(0, 60, color=GOLD_HEX, alpha=0.10, label="Early Reaction Window [τ, c]")
    ax.axvline(0, color=GOLD_HEX, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axvline(60, color=TEXT_LIGHT, linestyle=":", linewidth=1.2, label="Prediction cutoff")
    ax.axhline(0, color=MUTED_LIGHT, linestyle=":", linewidth=1.0)

    for idx, asset in enumerate(ASSETS):
        series = raw_close[:, idx].astype(np.float64)
        base = series[23] if np.isfinite(series[23]) and series[23] > 0 else next((value for value in reversed(series[:24]) if np.isfinite(value) and value > 0), np.nan)
        if not np.isfinite(base) or base <= 0:
            continue
        pct = (series / base - 1.0) * 100.0
        lw = 2.6 if asset == "Gold" else 1.5
        alpha = 1.0 if asset == "Gold" else 0.85
        ax.plot(x_mins, pct, label=asset, color=ASSET_COLORS[asset], linewidth=lw, alpha=alpha)

    ax.set_title("Cross-Asset Price Trajectory Relative to Event Time τ (%)", fontweight="bold", pad=10)
    ax.set_xlabel("Minutes Relative to Event Time τ (Cutoff c = +60 min)")
    ax.set_ylabel("Return vs τ (%)")
    leg = ax.legend(loc="upper left", ncol=3, frameon=True, facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_reaction_signature_heatmap(X_reaction: np.ndarray, reaction_mask: np.ndarray) -> plt.Figure:
    """Visualize the 5x7 Market Reaction Signature at cutoff bar (t=35)."""
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    _apply_dark_theme(fig, ax)

    vals = X_reaction[-1].copy()  # [5, 7]
    mask = ~reaction_mask[-1]
    annot = np.where(mask, "N/A", np.vectorize(lambda v: f"{v:.2f}")(vals))

    sns.heatmap(
        vals,
        mask=mask,
        annot=annot,
        fmt="",
        cmap="coolwarm",
        center=0.0,
        linewidths=0.6,
        linecolor=BG_DARK,
        xticklabels=REACTION_FEATURE_NAMES,
        yticklabels=ASSETS,
        cbar_kws={"label": "Normalized Signature"},
        ax=ax,
    )
    ax.set_facecolor("#1E2430")
    ax.set_title("Market Reaction Signature at Prediction Cutoff (c = τ + 60m)", fontweight="bold", pad=10)
    ax.tick_params(colors=TEXT_LIGHT)
    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.yaxis.label.set_color(TEXT_LIGHT)
        cbar.ax.tick_params(colors=TEXT_LIGHT)
    fig.tight_layout()
    return fig


def _draw_network(ax, adj: np.ndarray, title: str) -> None:
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(ASSETS), endpoint=False)
    pos = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    max_w = 0.5  # Shared maximum for cross-asset weights across comparisons.

    for i in range(len(ASSETS)):
        for j in range(len(ASSETS)):
            if i == j:
                continue
            w = float(adj[i, j])
            if w < 0.03:
                continue
            norm_w = w / max_w
            ax.annotate(
                "",
                xy=pos[i] * 0.84,
                xytext=pos[j] * 0.84,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=GOLD_HEX if i == 0 else "#60A5FA",
                    alpha=0.25 + 0.7 * norm_w,
                    lw=0.8 + 3.4 * norm_w,
                    connectionstyle="arc3,rad=0.14",
                ),
            )

    for idx, asset in enumerate(ASSETS):
        self_w = float(adj[idx, idx])
        ax.scatter(pos[idx, 0], pos[idx, 1], s=1150, color=ASSET_COLORS[asset], edgecolors="#FFFFFF", linewidths=1.5, zorder=5)
        ax.text(pos[idx, 0], pos[idx, 1] + 0.03, asset, ha="center", va="center", color="#0B0E14", fontweight="bold", fontsize=8, zorder=6)
        ax.text(pos[idx, 0], pos[idx, 1] - 0.24, f"self:{self_w:.2f}", ha="center", va="center", color=MUTED_LIGHT, fontsize=7.5)

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontweight="bold", color=TEXT_LIGHT, pad=8)


def fig_dynamic_graph_comparison(adj_seq: np.ndarray) -> plt.Figure:
    """Side-by-side dynamic graph before (t=23) and after (t=35) reaction conditioning + delta heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    _apply_dark_theme(fig, axes)

    pre = adj_seq[23]
    post = adj_seq[35]
    delta = post - pre

    _draw_network(axes[0], pre, "Pre-Event Graph (t = τ)")
    _draw_network(axes[1], post, "Reaction-Conditioned Graph (t = c)")

    sns.heatmap(
        delta,
        annot=True,
        fmt="+.3f",
        cmap="RdBu_r",
        center=0.0,
        xticklabels=ASSETS,
        yticklabels=ASSETS,
        linewidths=0.5,
        linecolor=BG_DARK,
        cbar=True,
        ax=axes[2],
    )
    axes[2].set_title("Edge Weight Shift (Δ = Post − Pre)", fontweight="bold", color=TEXT_LIGHT)
    axes[2].set_xlabel("Sender Asset")
    axes[2].set_ylabel("Receiver Asset")
    cbar = axes[2].collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(colors=TEXT_LIGHT)

    fig.tight_layout()
    return fig


def fig_model_comparison_bar(comp_df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    _apply_dark_theme(fig, axes)

    for ax, metric, title in [
        (axes[0], "macro_f1", "Macro F1 (95% Bootstrap CI)"),
        (axes[1], "roc_auc", "ROC-AUC (95% Bootstrap CI)"),
    ]:
        vals = comp_df[metric].to_numpy()
        lo = np.clip(vals - comp_df[f"{metric}_ci_low"].to_numpy(), 0, None)
        hi = np.clip(comp_df[f"{metric}_ci_high"].to_numpy() - vals, 0, None)
        colors = [GOLD_HEX if m == "rc_dgnn" else "#38BDF8" for m in comp_df["model_name"]]
        y_pos = np.arange(len(comp_df))
        ax.barh(y_pos, vals, xerr=[lo, hi], color=colors, alpha=0.9, capsize=4, ecolor=TEXT_LIGHT)
        ax.axvline(0.5, color=MUTED_LIGHT, linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp_df["display_name"])
        ax.set_xlim(0.25, 0.72)
        ax.set_title(title, fontweight="bold")
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(v + 0.008, i, f"{v:.3f}", va="center", color=TEXT_LIGHT, fontsize=8.5)

    fig.tight_layout()
    return fig


def fig_roc_overlay(model_dirs: dict[str, Path], samples_meta: pd.DataFrame, event_only: bool = False) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    _apply_dark_theme(fig, ax)

    for name, mdir in model_dirs.items():
        df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        if event_only:
            df = df.loc[df["is_event"]]
        roc = compute_roc_data(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
        lw = 2.6 if name == "rc_dgnn" else 1.4
        color = GOLD_HEX if name == "rc_dgnn" else None
        ax.plot(
            roc["fpr"],
            roc["tpr"],
            linewidth=lw,
            color=color,
            label=f"{get_display_name(name)} ({roc['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], color=MUTED_LIGHT, linestyle=":", linewidth=1.1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Test Split)", fontweight="bold")
    leg = ax.legend(loc="lower right", fontsize=8, facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_calibration_overlay(model_dirs: dict[str, Path], samples_meta: pd.DataFrame, event_only: bool = False) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    _apply_dark_theme(fig, ax)
    ax.plot([0, 1], [0, 1], color=MUTED_LIGHT, linestyle="--", label="Perfect Calibration")

    for name, mdir in model_dirs.items():
        if name == "majority_class":
            continue
        df = load_predictions_with_meta(mdir / "test_predictions.csv", samples_meta)
        if event_only:
            df = df.loc[df["is_event"]]
        cal = compute_calibration_data(df["y_true"].to_numpy(), df["y_prob"].to_numpy(), n_bins=8)
        lw = 2.5 if name == "rc_dgnn" else 1.4
        color = GOLD_HEX if name == "rc_dgnn" else None
        ax.plot(
            cal["prob_pred"],
            cal["prob_true"],
            marker="o",
            linewidth=lw,
            color=color,
            label=f"{get_display_name(name)} (ECE={cal['ece']:.3f})",
        )
    ax.set_xlabel("Mean Predicted P(UP)")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title("Probability Calibration", fontweight="bold")
    leg = ax.legend(loc="upper left", fontsize=8, facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_loss_curves(model_dirs: dict[str, Path]) -> plt.Figure:
    neural = [(n, d / "training_history.csv") for n, d in model_dirs.items() if (d / "training_history.csv").exists()]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    _apply_dark_theme(fig, axes)

    for name, hpath in neural:
        hist = pd.read_csv(hpath)
        lw = 2.4 if name == "rc_dgnn" else 1.4
        color = GOLD_HEX if name == "rc_dgnn" else None
        axes[0].plot(hist["epoch"], hist["train_loss"], label=get_display_name(name), linewidth=lw, color=color)
        axes[1].plot(hist["epoch"], hist["val_loss"], label=get_display_name(name), linewidth=lw, color=color)

    axes[0].set_title("Training Loss (BCE)", fontweight="bold")
    axes[1].set_title("Validation Loss (BCE)", fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        leg = ax.legend(fontsize=8, facecolor=BG_DARK, edgecolor=GRID_DARK)
        for txt in leg.get_texts():
            txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_ablation_bar(abl_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    _apply_dark_theme(fig, ax)
    melted = abl_df.melt(
        id_vars=["model_name", "display_name"],
        value_vars=["macro_f1", "roc_auc", "accuracy"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="display_name", y="Score", hue="Metric", ax=ax, palette=[GOLD_HEX, "#38BDF8", "#34D399"])
    ax.axhline(0.5, color=MUTED_LIGHT, linestyle="--", linewidth=1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("")
    ax.set_title("Ablation Study — Contribution of Each Architectural Component", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", color=TEXT_LIGHT)
    leg = ax.legend(facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_category_performance(cat_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    _apply_dark_theme(fig, ax)
    if cat_df.empty:
        ax.text(0.5, 0.5, "No category data available", ha="center", va="center", color=TEXT_LIGHT)
        return fig

    melted = cat_df.melt(
        id_vars=["event_category", "n_samples"],
        value_vars=["macro_f1", "accuracy", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="event_category", y="Score", hue="Metric", ax=ax, palette=[GOLD_HEX, "#38BDF8", "#A78BFA"])
    ax.axhline(0.5, color=MUTED_LIGHT, linestyle="--", linewidth=1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("")
    ax.set_title("Performance Across Macroeconomic & Geopolitical Event Categories", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", color=TEXT_LIGHT)
    leg = ax.legend(facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_graph_snapshot(adjacency: np.ndarray, title: str) -> plt.Figure:
    fig, (network, heatmap) = plt.subplots(1, 2, figsize=(9.5, 4.0), layout="constrained")
    _apply_dark_theme(fig, (network, heatmap))
    _draw_network(network, adjacency, title)
    sns.heatmap(adjacency, ax=heatmap, annot=True, fmt=".3f", vmin=0, vmax=1,
                cmap="cividis", xticklabels=ASSETS, yticklabels=ASSETS, cbar=False)
    heatmap.set(xlabel="Sender", ylabel="Receiver", title="Adjacency weights")
    return fig


def fig_score_bar(comparison: pd.DataFrame, metric: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    _apply_dark_theme(fig, ax)
    colors = [GOLD_HEX if name == "rc_dgnn" else "#649CC3" for name in comparison["model_name"]]
    rows = ax.barh(comparison["display_name"], comparison[metric], color=colors)
    ax.bar_label(rows, fmt="%.3f", padding=4, color=TEXT_LIGHT)
    ax.set(xlim=(0, 1.07), xlabel={"macro_f1": "Macro F1", "roc_auc": "ROC-AUC",
           "accuracy": "Accuracy", "brier_score": "Brier score (lower is better)"}[metric])
    ax.invert_yaxis()
    return fig


def fig_confusion(matrix) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    _apply_dark_theme(fig, ax)
    sns.heatmap(np.asarray(matrix), annot=True, fmt="d", ax=ax, cmap="cividis",
                xticklabels=["DOWN", "UP"], yticklabels=["DOWN", "UP"], cbar=False)
    ax.set(xlabel="Predicted", ylabel="Observed", title="Confusion matrix (threshold 0.5)")
    return fig
