"""Common dataset loader used by EVERY model (DATA_CONTRACT.md section 10).

    from src.data.dataset import make_loaders
    train_dl, val_dl, test_dl = make_loaders(batch_size=64)
    batch = next(iter(train_dl))
    batch["X_market"].shape   # [B, 36, 5, F]

Batch keys
  X_market [B,T,N,F] f32 | bar_observed [B,T,N] bool | X_event [B,T,E] f32 | event_mask [B,T] bool
  X_reaction [B,T,N,7] f32 | reaction_mask [B,T,N,7] bool  (from Person 2's file; zeros/False until it exists)
  X_macro [B,M] f32 | raw_close [B,T,N] f32 (NaN = missing) | y [B] f32 | is_event [B] bool
  sample_id, event_id (lists of str)
Models simply ignore keys they do not use.

Revision experiments (all optional; the defaults return exactly the original dataset):
  make_loaders(variant="fold1")            walk-forward fold1/2/3, preprocessing refitted per fold
  make_loaders(variant="window30")         reaction window 15/30/45/60/90 min (T = 24 + minutes/5)
  make_loaders(label="y_h30")              other target, see data/processed/labels_extra.parquet
  make_loaders(macro="pit")                strict point-in-time macro values
  make_loaders(mask_assets=["Oil"])        leave-one-asset-out (asset zeroed and marked unobserved)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
REACTION_FILE = PROC / "reaction_features.npz"   # written by Person 2: X_reaction, reaction_mask, sample_id
R = 7
ASSETS = ["Gold", "USD", "Bonds", "Equities", "Oil"]


class EventDataset(Dataset):
    def __init__(self, split: str, proc_dir: Path = PROC, label: str = "y", macro: str = "default",
                 mask_assets: tuple | list = ()):
        assert split in ("train", "val", "test")
        t = np.load(proc_dir / "tensors.npz", allow_pickle=False)
        samples = pd.read_parquet(proc_dir / "samples.parquet")
        ids = json.loads((proc_dir / "splits.json").read_text())[split]["sample_ids"]
        all_ids = t["sample_id"]
        assert (all_ids == samples.sample_id.to_numpy()).all(), "tensors.npz and samples.parquet out of sync"
        pos = pd.Index(all_ids).get_indexer(ids)
        assert (pos >= 0).all(), "splits.json references unknown sample_id"
        self.pos = pos
        self.split = split
        self.arr = {k: t[k] for k in ("X_market", "bar_observed", "X_event", "event_mask", "X_macro", "raw_close", "y")}
        S, T, N, _ = self.arr["X_market"].shape
        reaction_file = REACTION_FILE if proc_dir == PROC else proc_dir / "reaction_features.npz"
        if reaction_file.exists():
            r = np.load(reaction_file, allow_pickle=False)
            rpos = pd.Index(r["sample_id"]).get_indexer(all_ids)
            assert (rpos >= 0).all(), "reaction file is missing samples"
            self.arr["X_reaction"] = r["X_reaction"][rpos].astype(np.float32)
            self.arr["reaction_mask"] = r["reaction_mask"][rpos].astype(bool)
        else:
            warnings.warn("reaction_features.npz not found: X_reaction is all zeros, reaction_mask all False")
            self.arr["X_reaction"] = np.zeros((S, T, N, R), np.float32)
            self.arr["reaction_mask"] = np.zeros((S, T, N, R), bool)
        if macro == "pit":
            m = np.load(proc_dir / "macro_pit.npz", allow_pickle=False)
            assert (m["sample_id"] == all_ids).all(), "macro_pit.npz out of sync"
            self.arr["X_macro"] = m["X_macro"]
        elif macro != "default":
            raise ValueError("macro must be 'default' or 'pit'")
        if label != "y":                              # samples without this target are left out
            if proc_dir != PROC:
                raise ValueError("extra labels exist for the main dataset only; variants carry their own y")
            lab = pd.read_parquet(proc_dir / "labels_extra.parquet").set_index("sample_id")[label].reindex(all_ids)
            self.arr["y"] = lab.to_numpy(np.float32)
            pos = pos[np.isfinite(self.arr["y"][pos])]
            self.pos = pos
        for a in mask_assets:
            j = ASSETS.index(a)
            for k, fill in (("X_market", 0), ("bar_observed", False), ("raw_close", np.nan),
                            ("X_reaction", 0), ("reaction_mask", False)):
                self.arr[k][:, :, j] = fill
        self.sample_id = all_ids[pos].tolist()
        meta = samples.iloc[pos]
        self.event_id = meta.event_id.fillna("").tolist()
        self.is_event = meta.is_event.to_numpy()
        self.meta = meta.reset_index(drop=True)

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        p = self.pos[i]
        item = {k: torch.from_numpy(np.asarray(v[p])) for k, v in self.arr.items()}
        item["is_event"] = torch.tensor(bool(self.is_event[i]))
        item["sample_id"] = self.sample_id[i]
        item["event_id"] = self.event_id[i]
        return item


def make_loaders(batch_size: int = 64, num_workers: int = 0, seed: int = 42, variant: str | None = None,
                 label: str = "y", macro: str = "default", mask_assets: tuple | list = ()):
    g = torch.Generator().manual_seed(seed)
    tr, va, te = (EventDataset(s, PROC / "variants" / variant if variant else PROC, label, macro, mask_assets)
                  for s in ("train", "val", "test"))
    return (DataLoader(tr, batch_size, shuffle=True, generator=g, num_workers=num_workers),
            DataLoader(va, batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(te, batch_size, shuffle=False, num_workers=num_workers))


if __name__ == "__main__":
    tr, va, te = make_loaders()
    b = next(iter(tr))
    for k, v in b.items():
        print(f"{k:14s}", tuple(v.shape) if hasattr(v, "shape") else f"list[{len(v)}]", getattr(v, "dtype", ""))
    print({n: len(d.dataset) for n, d in zip(("train", "val", "test"), (tr, va, te))})
