"""Train and evaluate RC-DGNN using the dataset's published splits."""

import argparse
import csv
import json
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor, nn

from src.data.dataset import ROOT, make_loaders
from src.models import RCDGNN, RCDGNNConfig
from src.training.rc_dgnn_plots import plot_ablations, plot_graphs, plot_history

ARTIFACTS = ROOT / "artifacts" / "rc_dgnn"
FIGURES = ROOT / "reports" / "figures" / "rc_dgnn"
FULL = "rc_dgnn"
VARIANTS = {
    FULL: {},
    "without_reaction_conditioning": {"use_reaction": False},
    "static_graph": {"dynamic_graph": False},
    "without_event_embeddings": {"use_event_embeddings": False},
    "reaction_node_features_only": {"condition_edges_on_reaction": False},
}
MODEL_INPUTS = ("X_market", "bar_observed", "X_event", "event_mask", "X_macro", "X_reaction", "reaction_mask")
THRESHOLD = 0.5


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 0.0003
    weight_decay: float = 0.05
    label_smoothing: float = 0.05
    batch_size: int = 64
    max_epochs: int = 40
    patience: int = 8
    seed: int = 42
    gradient_clip: float = 1.0
    use_cosine_lr: bool = True
    mc_dropout_samples: int = 20
    preset: str = "regularized"


class SmoothBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy with logits and optional label smoothing."""

    def __init__(self, smoothing: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= smoothing < 0.5:
            raise ValueError("label smoothing must be in [0, 0.5)")
        self.smoothing = smoothing
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        if self.smoothing > 0.0:
            targets = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.bce(logits, targets)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0, graph_ids=(), mc_samples: int = 0):
    """Traverse one split and collect probabilities, IDs and requested graphs."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    ids, labels, probabilities = [], [], []
    graphs = {}
    with torch.set_grad_enabled(training):
        for batch in loader:
            inputs = {key: batch[key].to(device) for key in MODEL_INPUTS}
            targets = batch["y"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            batch_ids = batch["sample_id"]
            graph_rows = [i for i, sid in enumerate(batch_ids) if sid in graph_ids]
            if graph_rows:
                logits, adjacency = model(inputs, return_graph=True)
                graphs.update((batch_ids[i], adjacency[i].detach().cpu().numpy()) for i in graph_rows)
            else:
                logits = model(inputs)
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for batch starting at {batch_ids[0]}")
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
                probs = logits.detach().sigmoid().cpu().numpy()
            elif mc_samples > 1 and hasattr(model, "predict_mc_dropout"):
                probs = model.predict_mc_dropout(inputs, n_samples=mc_samples).cpu().numpy()
            else:
                probs = logits.detach().sigmoid().cpu().numpy()

            total_loss += loss.item() * targets.numel()
            ids.extend(batch_ids)
            labels.append(batch["y"].numpy().astype(np.int64))
            probabilities.append(probs)

    return total_loss / len(ids), np.concatenate(labels), np.concatenate(probabilities), ids, graphs


def macro_f1(labels, probabilities) -> float:
    return float(f1_score(
        labels, probabilities >= THRESHOLD, labels=[0, 1], average="macro", zero_division=0
    ))


def metrics(loss, labels, probabilities) -> dict:
    predictions = probabilities >= THRESHOLD
    result = {
        "loss": loss,
        "threshold": THRESHOLD,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "macro_f1": macro_f1(labels, probabilities),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "n_samples": len(labels),
    }
    return result


def select_graph_events(test_loader):
    """Select three distinct categories when available, using metadata only."""
    events = test_loader.dataset.meta
    events = events.loc[events["is_event"]].sort_values(["cutoff", "sample_id"])
    if events.empty:
        raise ValueError("The test split has no events for graph export")
    candidates = [
        group.iloc[len(group) // 2]
        for _, group in events.groupby("event_category", dropna=False, sort=False)
    ]
    if len(candidates) < 3:
        selected = {row["sample_id"] for row in candidates}
        extra = events.loc[~events["sample_id"].isin(selected)]
        candidates.extend(row for _, row in extra.head(3 - len(candidates)).iterrows())
    candidates.sort(key=lambda row: row["cutoff"])
    indices = np.linspace(0, len(candidates) - 1, min(3, len(candidates)), dtype=int)
    return [candidates[i] for i in indices]


def train_variant(
    name, loaders, cfg: TrainingConfig, device: torch.device, base_model_config: RCDGNNConfig | None = None
) -> None:
    train, val, test = loaders
    path = ARTIFACTS if name == FULL else ARTIFACTS / "ablations" / name
    path.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    train.generator.manual_seed(cfg.seed)

    if base_model_config is None:
        base_model_config = RCDGNNConfig.regularized() if cfg.preset == "regularized" else RCDGNNConfig()
    model_config = replace(base_model_config, **VARIANTS[name])
    model = RCDGNN(model_config).to(device)
    criterion = SmoothBCEWithLogitsLoss(smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs, eta_min=cfg.learning_rate * 0.1)
        if cfg.use_cosine_lr
        else None
    )
    print(f"Training {name} ({cfg.preset}) on {device}", flush=True)
    write_json(path / "config.json", {
        "model_name": name,
        "model": asdict(model_config),
        "training": asdict(cfg),
        "optimizer": "AdamW",
        "weight_decay": optimizer.param_groups[0]["weight_decay"],
        "loss": f"SmoothBCEWithLogitsLoss(smoothing={cfg.label_smoothing})",
        "selection_metric": "validation_macro_f1",
        "threshold": THRESHOLD,
        "device": str(device),
    })

    history = []
    best_f1 = -1.0
    best_epoch = 0
    best_validation = None
    checkpoint_path = path / "best_model.pt"
    for epoch in range(1, cfg.max_epochs + 1):
        tr_loss, tr_y, tr_p, _, _ = run_epoch(
            model, train, criterion, device, optimizer=optimizer, clip=cfg.gradient_clip
        )
        val_loss, val_y, val_p, val_ids, _ = run_epoch(model, val, criterion, device)
        val_f1 = macro_f1(val_y, val_p)
        history.append({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
            "train_macro_f1": macro_f1(tr_y, tr_p), "val_macro_f1": val_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        if scheduler is not None:
            scheduler.step()
        print(f"  {epoch:02d} train loss {tr_loss:.4f}, val loss {val_loss:.4f}, "
              f"val macro F1 {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_validation = (val_loss, val_y, val_p, val_ids)
            pending = checkpoint_path.with_suffix(".tmp")
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": asdict(model_config),
                "model_name": name,
                "epoch": epoch,
                "validation_macro_f1": val_f1,
            }, pending)
            pending.replace(checkpoint_path)
        if epoch - best_epoch >= cfg.patience:
            break

    assert best_validation is not None
    val_loss, val_y, val_p, val_ids = best_validation
    if val_ids != val.dataset.sample_id:
        raise ValueError("Validation predictions do not match the published sample IDs")
    if best_epoch != max(history, key=lambda row: row["val_macro_f1"])["epoch"]:
        raise RuntimeError("Saved epoch does not match validation selection")
    write_csv(path / "training_history.csv", history)
    write_json(path / "validation_metrics.json", {"epoch": best_epoch, **metrics(val_loss, val_y, val_p)})

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if (checkpoint["epoch"], checkpoint["validation_macro_f1"]) != (best_epoch, best_f1):
        raise RuntimeError("Reloaded checkpoint does not match validation selection")
    model.load_state_dict(checkpoint["model_state_dict"])

    graph_events = select_graph_events(test) if name == FULL else []
    graph_ids = {row["sample_id"] for row in graph_events}
    loss, labels, probabilities, ids, graphs = run_epoch(
        model, test, criterion, device, graph_ids=graph_ids, mc_samples=cfg.mc_dropout_samples
    )
    if ids != test.dataset.sample_id or len(ids) != len(set(ids)):
        raise ValueError("Test predictions do not match the published sample IDs")
    test_result = metrics(loss, labels, probabilities)
    write_json(path / "test_metrics.json", test_result)
    write_csv(path / "test_predictions.csv", [
        {"sample_id": sid, "y_true": int(label), "y_prob": float(prob),
         "y_pred": int(prob >= THRESHOLD), "model_name": name}
        for sid, label, prob in zip(ids, labels, probabilities, strict=True)
    ])
    if name == FULL:
        if set(graphs) != graph_ids:
            raise RuntimeError("Graph export is missing selected test events")
        plot_history(history, FIGURES)
        plot_graphs(graph_events, graphs, path / "graph_weights")
    print(f"Completed {name}. Best epoch {best_epoch}, validation macro F1 {best_f1:.4f}, "
          f"test macro F1 {test_result['macro_f1']:.4f}", flush=True)


def consolidate() -> None:
    rows = []
    for name in VARIANTS:
        path = ARTIFACTS if name == FULL else ARTIFACTS / "ablations" / name
        val_path, test_path = path / "validation_metrics.json", path / "test_metrics.json"
        if not val_path.is_file() or not test_path.is_file():
            return
        val = json.loads(val_path.read_text(encoding="utf-8"))
        test = json.loads(test_path.read_text(encoding="utf-8"))
        rows.append({
            "model_name": name, "best_epoch": val["epoch"],
            **{f"val_{key}": val[key] for key in ("loss", "accuracy", "precision", "recall",
                                                 "macro_f1", "roc_auc", "brier_score")},
            **{f"test_{key}": test[key] for key in ("loss", "accuracy", "precision", "recall",
                                                   "macro_f1", "roc_auc", "brier_score")},
        })
    write_csv(ARTIFACTS / "ablation_results.csv", rows)
    plot_ablations(rows, FIGURES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    parser.add_argument("--preset", choices=("regularized", "legacy"), default="regularized")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    if args.preset == "legacy":
        cfg = TrainingConfig(
            learning_rate=0.001,
            weight_decay=0.01,
            label_smoothing=0.0,
            max_epochs=30,
            patience=5,
            use_cosine_lr=False,
            mc_dropout_samples=0,
            preset="legacy",
        )
    else:
        cfg = TrainingConfig()

    loaders = make_loaders(batch_size=cfg.batch_size, seed=cfg.seed)
    if not loaders[0].dataset.arr["reaction_mask"].any():
        raise RuntimeError("Generate reaction_features.npz before training RC-DGNN")
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    for name in variants:
        train_variant(name, loaders, cfg, device)
    consolidate()


if __name__ == "__main__":
    main()
