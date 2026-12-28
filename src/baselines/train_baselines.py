"""Train and evaluate all baseline models on the shared chronological splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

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
from src.data.dataset import PROC, ROOT, make_loaders
from src.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    build_predictions_df,
    compute_classification_metrics,
    export_predictions,
)

BASELINES_DIR = ROOT / "artifacts" / "baselines"
MODEL_INPUTS = ("X_market", "X_event", "event_mask", "X_macro", "X_reaction", "reaction_mask")


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 5
    seed: int = 42
    gradient_clip: float = 1.0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_neural_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    clip: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray, list[str], float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    ids: list[str] = []
    labels: list[np.ndarray] = []
    probs: list[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            inputs = {k: batch[k].to(device) for k in MODEL_INPUTS}
            targets = batch["y"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()

            total_loss += float(loss.item()) * targets.numel()
            ids.extend(batch["sample_id"])
            labels.append(batch["y"].numpy().astype(np.int64))
            probs.append(logits.detach().sigmoid().cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(ids)
    return total_loss / n, np.concatenate(labels), np.concatenate(probs), ids, elapsed_ms


def _eval_statistical_baseline(
    name: str,
    val_loader,
    test_loader,
    samples_meta: pd.DataFrame,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if name == "majority_class":
        y_train = val_loader.dataset.arr["y"][val_loader.dataset.pos]
        # Fit strictly on training dataset
        train_ds = make_loaders(batch_size=64)[0].dataset
        y_train = train_ds.arr["y"][train_ds.pos]
        clf = MajorityBaseline().fit(y_train)

        def _predict(loader):
            ids, yt = [], []
            t0 = time.perf_counter()
            for b in loader:
                ids.extend(b["sample_id"])
                yt.append(b["y"].numpy().astype(np.int64))
            yp = clf.predict_proba(len(ids))
            ms = (time.perf_counter() - t0) * 1000.0
            return np.concatenate(yt), yp, ids, ms
    elif name == "persistence":
        clf = PersistenceBaseline()

        def _predict(loader):
            ids, yt, yp = [], [], []
            t0 = time.perf_counter()
            for b in loader:
                ids.extend(b["sample_id"])
                yt.append(b["y"].numpy().astype(np.int64))
                yp.append(clf.predict_proba_batch(b))
            ms = (time.perf_counter() - t0) * 1000.0
            return np.concatenate(yt), np.concatenate(yp), ids, ms
    else:
        raise ValueError(f"Unknown statistical baseline: {name}")

    vy, vp, _, _ = _predict(val_loader)
    ty, tp, tids, test_ms = _predict(test_loader)

    val_metrics = compute_classification_metrics(vy, vp, DEFAULT_THRESHOLD)
    test_metrics = compute_classification_metrics(ty, tp, DEFAULT_THRESHOLD)
    test_metrics["n_parameters"] = 0
    test_metrics["inference_time_ms"] = test_ms

    _write_json(out_dir / "validation_metrics.json", val_metrics)
    _write_json(out_dir / "test_metrics.json", test_metrics)
    pred_df = build_predictions_df(tids, ty, tp, name, samples_meta=samples_meta)
    export_predictions(pred_df, out_dir / "test_predictions.csv")
    return {"model_name": name, "val": val_metrics, "test": test_metrics}


def train_neural_baseline(
    name: str,
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    samples_meta: pd.DataFrame,
    cfg: TrainConfig,
    out_dir: Path,
    device: torch.device,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    patience_left = cfg.patience

    for epoch in range(1, cfg.max_epochs + 1):
        tr_loss, tr_y, tr_p, _, _ = _run_neural_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, clip=cfg.gradient_clip
        )
        va_loss, va_y, va_p, _, _ = _run_neural_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        tr_m = compute_classification_metrics(tr_y, tr_p, DEFAULT_THRESHOLD)
        va_m = compute_classification_metrics(va_y, va_p, DEFAULT_THRESHOLD)
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_macro_f1": tr_m["macro_f1"],
            "val_loss": va_loss,
            "val_macro_f1": va_m["macro_f1"],
            "val_roc_auc": va_m["roc_auc"],
        })

        if va_m["macro_f1"] > best_f1:
            best_f1 = va_m["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    assert best_state is not None
    torch.save({"model_name": name, "best_epoch": best_epoch, "model_state_dict": best_state}, out_dir / "best_model.pt")
    model.load_state_dict(best_state)
    model.to(device)

    _, va_y, va_p, _, _ = _run_neural_epoch(model, val_loader, criterion, device)
    te_loss, te_y, te_p, te_ids, test_ms = _run_neural_epoch(model, test_loader, criterion, device)

    val_metrics = compute_classification_metrics(va_y, va_p, DEFAULT_THRESHOLD)
    test_metrics = compute_classification_metrics(te_y, te_p, DEFAULT_THRESHOLD)
    test_metrics["loss"] = te_loss
    test_metrics["best_epoch"] = best_epoch
    test_metrics["n_parameters"] = count_parameters(model)
    test_metrics["inference_time_ms"] = test_ms

    _write_csv(out_dir / "training_history.csv", history)
    _write_json(out_dir / "config.json", {"model_name": name, "training": asdict(cfg)})
    _write_json(out_dir / "validation_metrics.json", val_metrics)
    _write_json(out_dir / "test_metrics.json", test_metrics)
    pred_df = build_predictions_df(te_ids, te_y, te_p, name, samples_meta=samples_meta)
    export_predictions(pred_df, out_dir / "test_predictions.csv")
    return {"model_name": name, "val": val_metrics, "test": test_metrics}


def run_all_baselines(models: list[str] | None = None, cfg: TrainConfig | None = None) -> list[dict]:
    if not (PROC / "tensors.npz").exists() or not (PROC / "samples.parquet").exists():
        raise FileNotFoundError(
            f"Missing processed dataset files in {PROC} (expected tensors.npz and samples.parquet). "
            "Run Person 1's pipeline (`python scripts/run_data_pipeline.py`) or copy the processed "
            "dataset files into data/processed/ before training baselines."
        )
    cfg = cfg or TrainConfig()
    _seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl = make_loaders(batch_size=cfg.batch_size, seed=cfg.seed)
    samples_meta = pd.read_parquet(PROC / "samples.parquet")

    # Precompute static correlation matrix from training split only
    tr_ds = train_dl.dataset
    static_adj = compute_static_correlation_adjacency(tr_ds.arr["X_market"][tr_ds.pos])
    bcfg = BaselineConfig()

    all_names = [
        "majority_class",
        "persistence",
        "market_lstm",
        "market_event_lstm",
        "static_gnn_lstm",
        "event_dynamic_gnn",
    ]
    selected = models or all_names
    results: list[dict] = []

    for name in selected:
        _seed_everything(cfg.seed)
        out_dir = BASELINES_DIR / name
        if name in ("majority_class", "persistence"):
            res = _eval_statistical_baseline(name, val_dl, test_dl, samples_meta, out_dir)
        elif name == "market_lstm":
            res = train_neural_baseline(name, MarketLSTM(bcfg), train_dl, val_dl, test_dl, samples_meta, cfg, out_dir, device)
        elif name == "market_event_lstm":
            res = train_neural_baseline(name, MarketEventLSTM(bcfg), train_dl, val_dl, test_dl, samples_meta, cfg, out_dir, device)
        elif name == "static_gnn_lstm":
            res = train_neural_baseline(name, StaticGNNLSTM(static_adj, bcfg), train_dl, val_dl, test_dl, samples_meta, cfg, out_dir, device)
        elif name == "event_dynamic_gnn":
            res = train_neural_baseline(name, build_event_dynamic_gnn(), train_dl, val_dl, test_dl, samples_meta, cfg, out_dir, device)
        else:
            raise ValueError(f"Unknown baseline model: {name}")
        results.append(res)
        print(f"[{name}] test macro_f1={res['test']['macro_f1']:.4f} roc_auc={res['test']['roc_auc']:.4f} acc={res['test']['accuracy']:.4f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate baseline models.")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of baseline names to run.")
    args = parser.parse_args()
    run_all_baselines(models=args.models)


if __name__ == "__main__":
    main()
