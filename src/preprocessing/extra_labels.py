"""Additional prediction targets for the existing samples (inputs and cutoff unchanged).

Output: data/processed/labels_extra.parquet, one row per sample_id. NaN = target not available.
  r_h{15,30,60,120,240}, y_h{...}   log return / direction from the cutoff over each horizon
  y_common_h{...}                   same, only for samples where every horizon is available
  sigma_past                        std of observed 5-min gold returns inside the 36-bar input window
  y_nz{010,025,050}                 60-min direction with a neutral zone |r| <= k*sigma_past*sqrt(12); neutral = NaN
  r_norm                            r_60 / (sigma_past*sqrt(12)), regression target
  abs_r, rv_60                      |r_60| and realised volatility over the 60-min horizon (multi-task)
All columns except sigma_past are TARGETS built from prices after the cutoff: never use them as inputs.

Usage:  python -m src.preprocessing.extra_labels
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.samples import BAR, PROC, ROOT

HORIZONS = [15, 30, 60, 120, 240]
ZONES = {"010": 0.10, "025": 0.25, "050": 0.50}


def build():
    s = pd.read_parquet(PROC / "samples.parquet")
    panel = pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=["Gold_close"])
    lp = np.log(panel.Gold_close.to_numpy())
    c = ((s.cutoff - panel.index[0]) // BAR).to_numpy().astype(np.int64)
    padded = np.concatenate([lp, np.full(60, np.nan)])
    o = pd.DataFrame({"sample_id": s.sample_id, "split": s.split, "is_event": s.is_event})
    for h in HORIZONS:
        r = padded[c + h // 5] - lp[c]
        o[f"r_h{h}"] = r
        o[f"y_h{h}"] = np.where(np.isfinite(r), (r > 0).astype(float), np.nan)
    every = o[[f"r_h{h}" for h in HORIZONS]].notna().all(axis=1)
    for h in HORIZONS:
        o[f"y_common_h{h}"] = o[f"y_h{h}"].where(every)
    ret = np.diff(lp, prepend=np.nan)
    o["sigma_past"] = np.nanstd(ret[c[:, None] + np.arange(-34, 1)], axis=1, ddof=1)
    z = o.r_h60 / (o.sigma_past * np.sqrt(12))
    for name, k in ZONES.items():
        o[f"y_nz{name}"] = np.where(z.abs() > k, (z > 0).astype(float), np.nan)
    o["r_norm"], o["abs_r"] = z, o.r_h60.abs()
    o["rv_60"] = np.nanstd(np.concatenate([ret, np.full(60, np.nan)])[c[:, None] + np.arange(1, 13)], axis=1, ddof=1)
    assert np.allclose(o.r_h60, s.r) and (o.y_h60 == s.y).all() and np.isfinite(z).all()
    o.to_parquet(PROC / "labels_extra.parquet", index=False)

    L = ["# Alternative targets: availability and class balance", "",
         "| Target | " + " | ".join(f"{k} n | {k} UP" for k in ("train", "val", "test")) + " | available or non-neutral |", "|" + "---|" * 8]
    for col in [f"y_h{h}" for h in HORIZONS] + [f"y_common_h{HORIZONS[0]}"] + [f"y_nz{k}" for k in ZONES]:
        cells = [f"{o[o.split == k][col].notna().sum()} | {o[o.split == k][col].mean():.1%}" for k in ("train", "val", "test")]
        L.append(f"| `{col}` | " + " | ".join(cells) + f" | {o[col].notna().mean():.1%} |")
    L += ["", "`y_common_h*` columns share one sample set (row shown for 15 min); use them to compare horizons.",
          "Neutral share = 100% minus the last column for the `y_nz*` rows."]
    (ROOT / "reports" / "tables" / "alternative_targets.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    build()
