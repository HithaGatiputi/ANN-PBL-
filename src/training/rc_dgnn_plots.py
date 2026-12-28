"""Plot experimental results and export selected test-event adjacency arrays."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from src.reaction.signature import PRE_BARS

ASSETS = ("Gold", "USD", "Bonds", "Equities", "Oil")
VARIANT_LABELS = (
    "Full RC-DGNN", "No reaction", "Static graph", "No FinBERT embeddings", "Reaction at nodes only"
)


def save_plot(fig, path: Path) -> None:
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_history(history: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    best = max(history, key=lambda row: row["val_macro_f1"])
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(epochs, [row["train_loss"] for row in history], label="Train")
    ax.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.legend()
    save_plot(fig, directory / "training_validation_loss.png")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(epochs, [row["val_macro_f1"] for row in history], color="#236d84")
    ax.scatter(best["epoch"], best["val_macro_f1"], color="#9b441b",
               label=f'Selected epoch {best["epoch"]}', zorder=3)
    ax.set(xlabel="Epoch", ylabel="Validation macro F1")
    ax.legend()
    save_plot(fig, directory / "validation_macro_f1.png")


def plot_ablations(rows: list[dict], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    ypos = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, metric, label in zip(axes, ("macro_f1", "roc_auc"), ("Macro F1", "ROC-AUC")):
        ax.scatter([row[f"val_{metric}"] for row in rows], ypos - 0.12, label="Validation")
        ax.scatter([row[f"test_{metric}"] for row in rows], ypos + 0.12, label="Test")
        ax.axvline(0.5, color="0.75", linewidth=0.8)
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(ypos, VARIANT_LABELS)
    axes[0].invert_yaxis()
    axes[-1].legend()
    save_plot(fig, directory / "ablation_comparison.png")


def event_title(row) -> str:
    return f'{row["event_name"]}\n{row["tau"]:%Y-%m-%d %H:%M UTC} ({row["sample_id"]})'


def draw_graph(ax, adjacency: np.ndarray, title: str, scale: float) -> None:
    angles = np.pi / 2 + np.arange(len(ASSETS)) * 2 * np.pi / len(ASSETS)
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    # Limit the diagram to the five heaviest directed cross-asset edges.
    cross = [(adjacency[r, s], r, s) for r in range(len(ASSETS))
             for s in range(len(ASSETS)) if r != s]
    for weight, receiver, sender in sorted(cross, reverse=True)[:5]:
        ax.add_patch(FancyArrowPatch(
            points[sender], points[receiver], arrowstyle="-|>", connectionstyle="arc3,rad=0.14",
            shrinkA=21, shrinkB=21, mutation_scale=12, linewidth=0.8 + 3 * weight / scale,
            color="#227188", alpha=0.8,
        ))
    ax.scatter(*points.T, s=1100, color="#17344a", zorder=3)
    for asset, (x, y) in zip(ASSETS, points):
        ax.text(x, y, asset, ha="center", va="center", color="white", fontsize=8, zorder=4)
    ax.set(xlim=(-1.35, 1.35), ylim=(-1.3, 1.3), aspect="equal", title=title)
    ax.axis("off")


def plot_graphs(events, graphs: dict[str, np.ndarray], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    sample_ids = np.asarray([row["sample_id"] for row in events], dtype=str)
    event_ids = np.asarray([row["event_id"] for row in events], dtype=str)
    weights = np.stack([graphs[sid] for sid in sample_ids])
    minutes = (np.arange(weights.shape[1]) - (PRE_BARS - 1)) * 5
    np.savez_compressed(
        directory / "selected_test_events.npz",
        adjacency=weights, sample_id=sample_ids, event_id=event_ids,
        asset_order=np.asarray(ASSETS), minutes_from_anchor_grid=minutes,
    )
    with (directory / "selected_test_events.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("sample_id", "event_id", "event_name", "event_category", "tau")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in events)

    comparison = [PRE_BARS - 1, weights.shape[1] - 1]
    times = ("Pre-reaction (0 min)", "After reaction (+60 min)")
    fig, axes = plt.subplots(len(events), 2, figsize=(9, 3.5 * len(events)),
                             squeeze=False, layout="constrained")
    for row, adjacency, event in zip(axes, weights, events):
        for ax, bar, caption in zip(row, comparison, times):
            mesh = ax.imshow(adjacency[bar], vmin=0, vmax=1, cmap="viridis")
            for receiver, sender in np.ndindex(adjacency[bar].shape):
                weight = adjacency[bar, receiver, sender]
                ax.text(sender, receiver, f"{weight:.2f}", ha="center", va="center",
                        color="white" if weight < 0.5 else "#101820", fontsize=8)
            ax.set_xticks(range(len(ASSETS)), ASSETS, rotation=25, ha="right")
            ax.set_yticks(range(len(ASSETS)), ASSETS)
            ax.set(xlabel="Sender", ylabel="Receiver")
            ax.set_title(f"{event_title(event)}\n{caption}", fontsize=10)
    fig.colorbar(mesh, ax=axes, label="Adjacency prior")
    save_plot(fig, directory / "before_after_heatmaps.png")

    off_diagonal = ~np.eye(len(ASSETS), dtype=bool)
    scale = float(weights[..., off_diagonal].max())
    fig, axes = plt.subplots(len(events), 2, figsize=(9, 3.4 * len(events)),
                             squeeze=False, layout="constrained")
    for row, adjacency, event in zip(axes, weights, events):
        for ax, bar, caption in zip(row, comparison, times):
            draw_graph(ax, adjacency[bar], f"{event_title(event)}\n{caption}", scale)
    fig.suptitle("Five strongest cross-asset edges per graph (sender to receiver)")
    save_plot(fig, directory / "selected_event_graphs.png")

    time_steps = [PRE_BARS - 1, PRE_BARS, PRE_BARS + 5, weights.shape[1] - 1]
    fig, axes = plt.subplots(len(events), 1, figsize=(7, 3.2 * len(events)),
                             squeeze=False, layout="constrained")
    for ax, adjacency, event in zip(axes[:, 0], weights, events):
        change = np.abs(adjacency[-1] - adjacency[PRE_BARS - 1])
        candidates = np.argwhere(off_diagonal)
        top = sorted(candidates, key=lambda pair: change[tuple(pair)], reverse=True)[:3]
        for receiver, sender in top:
            ax.plot(minutes[time_steps], adjacency[time_steps, receiver, sender], marker="o",
                    label=f"{ASSETS[sender]} to {ASSETS[receiver]}")
        ax.set(xlabel="Minutes from anchor grid time", ylabel="Adjacency prior", title=event_title(event))
        ax.set_xticks(minutes[time_steps])
        ax.legend()
    save_plot(fig, directory / "selected_edge_timelines.png")
