"""Dark-themed interactive-ready Matplotlib charts for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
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

from app.theme import (
    BACKGROUND as BG_DARK,
    BORDER as GRID_DARK,
    GOLD as GOLD_HEX,
    IVORY as TEXT_LIGHT,
    MUTED as MUTED_LIGHT,
    PANEL as PANEL_DARK,
    COPPER, LAVENDER, MASKED, NEGATIVE, POSITIVE, TEAL,
)

ASSET_COLORS = {"Gold": GOLD_HEX, "USD": TEAL, "Bonds": LAVENDER, "Equities": POSITIVE, "Oil": COPPER}
MODEL_COLORS = dict(zip(
    ("rc_dgnn", "market_lstm", "market_event_lstm", "static_gnn_lstm",
     "event_dynamic_gnn", "majority_class", "persistence"),
    (GOLD_HEX, TEAL, LAVENDER, POSITIVE, NEGATIVE, MUTED_LIGHT, COPPER),
))
SIGNED = LinearSegmentedColormap.from_list("gold_standard_signed", [NEGATIVE, PANEL_DARK, POSITIVE], N=257)
INTENSITY = LinearSegmentedColormap.from_list("gold_standard_weight", [PANEL_DARK, "#705A35", GOLD_HEX])
REACTION_UNITS = ("Minutes", "Direction", "Baseline scales", "Log ratio", "Minutes", "Window fraction", "Peak fraction")


def _apply_dark_theme(fig: plt.Figure, axes) -> None:
    fig.patch.set_facecolor(PANEL_DARK)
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
    fig, ax = plt.subplots(figsize=(10.5, 3.35))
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

    ax.set_xlim(-115, 60)
    ax.set_xticks([-115, -90, -60, -30, 0, 30, 60])
    ax.set_xlabel("Minutes from release grid")
    ax.set_ylabel("Change from pre-release close (%)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[2:], labels[2:], loc="upper left", ncol=5, frameon=False, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_architecture() -> plt.Figure:
    """Show the actual node, adjacency, temporal and cutoff fusion paths."""
    fig, ax = plt.subplots(figsize=(11.5, 3.0), layout="constrained")
    _apply_dark_theme(fig, ax)
    boxes = {
        "market": (1.25, 2.65, "Market inputs"),
        "reaction": (1.25, 1.65, "Market Reaction\nSignature"),
        "event": (1.25, 0.65, "Event context"),
        "nodes": (3.55, 2.55, "Asset embeddings"),
        "edges": (3.55, 1.25, "Dynamic edge\ngeneration"),
        "gat": (5.95, 2.05, "Weighted GAT"),
        "lstm": (8.05, 2.05, "Asset readout\nand LSTM"),
        "macro": (8.05, 0.65, "Macro features +\ncutoff event context"),
        "output": (10.3, 2.05, "Prediction fusion\nGold UP / DOWN"),
    }
    for key, (x, y, label) in boxes.items():
        accent = key in {"reaction", "edges"}
        ax.add_patch(Rectangle((x - .91, y - .34), 1.82, .68, facecolor=PANEL_DARK,
                               edgecolor=GOLD_HEX if accent else GRID_DARK, linewidth=1.4, zorder=2))
        ax.text(x, y, label, color=GOLD_HEX if accent else TEXT_LIGHT,
                ha="center", va="center", fontsize=10, weight="bold", zorder=3)
    for start, end in (("market", "nodes"), ("reaction", "nodes"), ("event", "edges"),
                       ("nodes", "gat"), ("edges", "gat"), ("gat", "lstm"),
                       ("lstm", "output"), ("macro", "output")):
        x, y, _ = boxes[start]
        u, v, _ = boxes[end]
        ax.annotate("", (u - .93, v), (x + .93, y),
                    arrowprops={"arrowstyle": "-|>", "color": MUTED_LIGHT, "lw": 1.3})
    ax.annotate("", (3.55, 1.61), (3.55, 2.19),
                arrowprops={"arrowstyle": "-|>", "color": MUTED_LIGHT, "lw": 1.3})
    ax.set(xlim=(0, 11.5), ylim=(.2, 3.12))
    ax.axis("off")
    return fig


def fig_timeline() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 1.35), layout="constrained")
    _apply_dark_theme(fig, ax)
    for start, width, label, color in (
        (-120, 120, "Pre-event observation\n120 min", "#34413A"),
        (0, 60, "Market reaction\n60 min", "#644D26"),
        (60, 60, "Gold forecast horizon\n60 min", "#37423E"),
    ):
        ax.barh(0, width, left=start, height=.48, color=color, edgecolor=BG_DARK)
        ax.text(start + width / 2, 0, label, color=TEXT_LIGHT, ha="center", va="center", fontsize=10)
    for x, label in ((0, "Release grid"), (60, "Prediction cutoff"), (120, "Outcome")):
        ax.text(x, -.39, label, color=TEXT_LIGHT, ha="right" if x == 120 else "center", va="top", fontsize=9)
    ax.set(xlim=(-120, 120), ylim=(-.65, .3))
    ax.axis("off")
    return fig


def fig_reaction_signature_heatmap(X_reaction: np.ndarray, reaction_mask: np.ndarray) -> plt.Figure:
    """Use a separate display scale for each feature and annotate actual values."""
    fig, ax = plt.subplots(figsize=(10, 2.85), layout="constrained")
    _apply_dark_theme(fig, ax)
    limits = ((0, 1), (-1, 1), (0, 10), (-10, 10), (0, 1), (0, 1), (0, 1))
    for row, col in np.ndindex(X_reaction[-1].shape):
        value = X_reaction[-1, row, col]
        available = reaction_mask[-1, row, col]
        lo, hi = limits[col]
        level = (value - lo) / (hi - lo)
        cmap = SIGNED if col in (1, 3) else INTENSITY
        color = cmap(level) if available else MASKED
        ax.add_patch(Rectangle((col, row), 1, 1, facecolor=color, edgecolor=BG_DARK))
        if not available:
            label = "N/A"
        elif col in (0, 4):
            label = f"{value * 60:.0f} min"
        elif col == 1:
            label = {-1: "Down", 0: "Flat", 1: "Up"}[int(value)]
        else:
            label = f"{value:.2f}"
        luminance = sum(channel * weight for channel, weight in zip(color, (.299, .587, .114))) if available else 0
        ax.text(col + .5, row + .5, label, ha="center", va="center",
                color=BG_DARK if luminance > .58 else TEXT_LIGHT, fontsize=10)
    ax.set(xlim=(0, 7), ylim=(5, 0))
    ax.set_xticks(np.arange(7) + .5, REACTION_FEATURE_NAMES, rotation=16, ha="right")
    ax.set_yticks(np.arange(5) + .5, ASSETS)
    ax.tick_params(length=0)
    ax.grid(False)
    return fig


def _draw_network(ax, adj: np.ndarray, title: str, selected=None) -> None:
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(ASSETS), endpoint=False)
    pos = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    max_w = 0.5  # Shared maximum for cross-asset weights across comparisons.

    for i in range(len(ASSETS)):
        for j in range(len(ASSETS)):
            if i == j:
                continue
            w = float(adj[i, j])
            focus = selected == (i, j)
            if w < 0.03 and not focus:
                continue
            norm_w = w / max_w
            ax.annotate(
                "",
                xy=pos[i],
                xytext=pos[j],
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=GOLD_HEX if focus else TEAL,
                    alpha=1 if focus else 0.28 + 0.55 * norm_w,
                    lw=1 + 6 * w,
                    shrinkA=20, shrinkB=20, mutation_scale=13,
                    connectionstyle="arc3,rad=0.14",
                ),
            )

    for idx, asset in enumerate(ASSETS):
        self_w = float(adj[idx, idx])
        ax.scatter(pos[idx, 0], pos[idx, 1], s=1150, color=ASSET_COLORS[asset], edgecolors=TEXT_LIGHT, linewidths=1.5, zorder=5)
        ax.text(pos[idx, 0], pos[idx, 1] + 0.03, asset, ha="center", va="center", color=BG_DARK, fontweight="bold", fontsize=8, zorder=6)
        ax.text(pos[idx, 0], pos[idx, 1] - 0.24, f"self:{self_w:.2f}", ha="center", va="center", color=MUTED_LIGHT, fontsize=7.5)

    if selected is not None and selected[0] == selected[1]:
        node = pos[selected[0]]
        ax.scatter(*node, s=1490, facecolors="none", edgecolors=GOLD_HEX, linewidths=2, zorder=4)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontweight="bold", color=TEXT_LIGHT, pad=8)


def fig_dynamic_graph_comparison(adj_seq: np.ndarray, selected, pre_label: str, post_label: str) -> plt.Figure:
    """Side-by-side dynamic graph before (t=23) and after (t=35) reaction conditioning + delta heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.75))
    _apply_dark_theme(fig, axes)

    pre = adj_seq[23]
    post = adj_seq[35]
    delta = post - pre

    _draw_network(axes[0], pre, pre_label, selected)
    _draw_network(axes[1], post, post_label, selected)
    fig.legend(
        handles=[Line2D([], [], color=TEAL, lw=1.6, label="Weight 0.10"),
                 Line2D([], [], color=TEAL, lw=2.8, label="Weight 0.30"),
                 Line2D([], [], color=GOLD_HEX, lw=2.3, label="Selected pair")],
        loc="lower center", ncol=3, frameon=False, labelcolor=TEXT_LIGHT,
    )

    sns.heatmap(
        delta,
        annot=True,
        fmt="+.3f",
        cmap=SIGNED,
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

    fig.tight_layout(rect=(0, .12, 1, 1))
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
        colors = [MODEL_COLORS.get(name, MUTED_LIGHT) for name in comp_df["model_name"]]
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
        color = MODEL_COLORS.get(name, MUTED_LIGHT)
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
        color = MODEL_COLORS.get(name, MUTED_LIGHT)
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
        color = MODEL_COLORS.get(name, MUTED_LIGHT)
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
    fig, ax = plt.subplots(figsize=(8, 2.85))
    _apply_dark_theme(fig, ax)
    labels = abl_df["display_name"]
    y = np.arange(len(labels))
    ax.scatter(abl_df["macro_f1"], y, color=GOLD_HEX, label="Test macro F1")
    ax.scatter(abl_df["roc_auc"], y, color=TEAL, marker="D", label="Test ROC-AUC")
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 1), xlabel="Score")
    ax.invert_yaxis()
    ax.legend(loc="center right", frameon=False, labelcolor=TEXT_LIGHT)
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
    sns.barplot(data=melted, x="event_category", y="Score", hue="Metric", ax=ax, palette=[GOLD_HEX, TEAL, LAVENDER])
    ax.axhline(0.5, color=MUTED_LIGHT, linestyle="--", linewidth=1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("")
    ax.set_title("Performance by Economic Calendar Category", fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", color=TEXT_LIGHT)
    leg = ax.legend(facecolor=BG_DARK, edgecolor=GRID_DARK)
    for txt in leg.get_texts():
        txt.set_color(TEXT_LIGHT)
    fig.tight_layout()
    return fig


def fig_graph_snapshot(adjacency: np.ndarray, title: str, selected) -> plt.Figure:
    fig, (network, heatmap) = plt.subplots(1, 2, figsize=(9.5, 4.0), layout="constrained")
    _apply_dark_theme(fig, (network, heatmap))
    _draw_network(network, adjacency, title, selected)
    sns.heatmap(adjacency, ax=heatmap, annot=True, fmt=".3f", vmin=0, vmax=1,
                cmap=INTENSITY, xticklabels=ASSETS, yticklabels=ASSETS, cbar=False)
    heatmap.set(xlabel="Sender", ylabel="Receiver", title="Adjacency weights")
    return fig


def fig_score_bar(comparison: pd.DataFrame, metric: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    _apply_dark_theme(fig, ax)
    colors = [MODEL_COLORS.get(name, MUTED_LIGHT) for name in comparison["model_name"]]
    rows = ax.barh(comparison["display_name"], comparison[metric], color=colors)
    ax.bar_label(rows, fmt="%.3f", padding=4, color=TEXT_LIGHT)
    ax.set(xlim=(0, 1.07), xlabel={"macro_f1": "Macro F1", "roc_auc": "ROC-AUC",
           "accuracy": "Accuracy", "brier_score": "Brier score (lower is better)"}[metric])
    ax.invert_yaxis()
    return fig


def fig_confusion(matrix) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    _apply_dark_theme(fig, ax)
    sns.heatmap(np.asarray(matrix), annot=True, fmt="d", ax=ax, cmap=INTENSITY,
                xticklabels=["DOWN", "UP"], yticklabels=["DOWN", "UP"], cbar=False)
    ax.set(xlabel="Predicted", ylabel="Observed", title="Confusion matrix (threshold 0.5)")
    return fig
