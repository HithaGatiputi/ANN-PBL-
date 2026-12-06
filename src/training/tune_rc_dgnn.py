"""Validation-only hyperparameter search for RC-DGNN (Instruction.md 3D & 4E)."""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import PROC, ROOT, make_loaders
from src.models import RCDGNN, RCDGNNConfig
from src.training.train_rc_dgnn import (
    ARTIFACTS,
    FULL,
    SmoothBCEWithLogitsLoss,
    TrainingConfig,
    macro_f1,
    metrics,
    run_epoch,
    train_variant,
)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_trial(
    model_cfg: RCDGNNConfig,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    loaders,
    device: torch.device,
    max_epochs: int = 30,
    patience: int = 7,
    seed: int = 42,
) -> dict:
    train_dl, val_dl, _ = loaders
    _seed(seed)
    train_dl.generator.manual_seed(seed)

    model = RCDGNN(model_cfg).to(device)
    criterion = SmoothBCEWithLogitsLoss(smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=lr * 0.1)

    best_val_f1 = -1.0
    best_record: dict = {}
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_y, tr_p, _, _ = run_epoch(model, train_dl, criterion, device, optimizer=optimizer, clip=1.0)
        val_loss, val_y, val_p, _, _ = run_epoch(model, val_dl, criterion, device)
        scheduler.step()

        val_f1 = macro_f1(val_y, val_p)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            m = metrics(val_loss, val_y, val_p)
            best_record = {
                "best_epoch": epoch,
                "train_loss_at_best": tr_loss,
                "val_loss_at_best": val_loss,
                "loss_gap": val_loss - tr_loss,
                "val_accuracy": m["accuracy"],
                "val_macro_f1": m["macro_f1"],
                "val_roc_auc": m["roc_auc"],
                "val_brier_score": m["brier_score"],
            }
        if epoch - best_epoch >= patience:
            break

    return best_record


def run_tuning(retrain_best: bool = False) -> list[dict]:
    if not (PROC / "tensors.npz").exists() or not (PROC / "samples.parquet").exists():
        raise FileNotFoundError(
            f"Missing processed dataset files in {PROC} (expected tensors.npz and samples.parquet). "
            "Build or copy the dataset before running RC-DGNN tuning."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = make_loaders(batch_size=64, seed=42)

    grid = list(itertools.product(
        [3e-4, 5e-4],          # learning_rate
        [0.03, 0.08],          # weight_decay
        [0.30, 0.40],          # dropout
        [(24, 24, 32), (32, 32, 48)],  # (graph_dim, event_dim, lstm_dim)
        [2, 4],                # gat_heads
        [0.05],                # label_smoothing
    ))

    results: list[dict] = []
    best_score = -1.0
    best_params: tuple[RCDGNNConfig, float, float, float] | None = None

    for idx, (lr, wd, drop, (gdim, edim, ldim), heads, smooth) in enumerate(grid, start=1):
        mcfg = RCDGNNConfig.regularized(
            market_dim=gdim,
            graph_dim=gdim,
            event_dim=edim,
            lstm_dim=ldim,
            gat_heads=heads,
            dropout=drop,
        )
        rec = evaluate_trial(mcfg, lr, wd, smooth, loaders, device)
        row = {
            "trial": idx,
            "lr": lr,
            "weight_decay": wd,
            "dropout": drop,
            "graph_dim": gdim,
            "event_dim": edim,
            "lstm_dim": ldim,
            "gat_heads": heads,
            "label_smoothing": smooth,
            **rec,
        }
        results.append(row)
        # Penalize trials that overfit (large val_loss - train_loss gap)
        gen_score = rec["val_macro_f1"] - 0.5 * max(0.0, rec["loss_gap"] - 0.02)
        if gen_score > best_score:
            best_score = gen_score
            best_params = (mcfg, lr, wd, smooth)
        print(
            f"[{idx:02d}/{len(grid)}] val_f1={rec['val_macro_f1']:.4f} "
            f"val_acc={rec['val_accuracy']:.4f} val_auc={rec['val_roc_auc']:.4f} gap={rec['loss_gap']:+.4f}",
            flush=True,
        )

    out_csv = ARTIFACTS / "tuning_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    if retrain_best and best_params is not None:
        mcfg, lr, wd, smooth = best_params
        tcfg = TrainingConfig(learning_rate=lr, weight_decay=wd, label_smoothing=smooth, preset="regularized")
        train_variant(FULL, loaders, tcfg, device, base_model_config=mcfg)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain-best", action="store_true", help="Retrain full RC-DGNN with best validation config.")
    args = parser.parse_args()
    run_tuning(retrain_best=args.retrain_best)


if __name__ == "__main__":
    main()
