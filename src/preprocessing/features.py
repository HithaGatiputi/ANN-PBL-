"""Causal per-asset technical features on the 5-minute panel.

Every feature at bar t uses only bars <= t of the same asset. Indicators are computed on
each asset's OBSERVED bars only (closed-market gaps are skipped, not filled), then put back
on the common grid; unobserved bars stay NaN.

Output: data/processed/market_features.parquet  (grid index, columns {asset}__{feature})
        data/processed/feature_schema.json
Usage:  python -m src.preprocessing.features
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from src.config import CFG  # noqa: E402
RAW = ROOT / "data" / "processed" / "raw_aligned_market.parquet"
OUT = ROOT / "data" / "processed" / "market_features.parquet"
SCHEMA = ROOT / "data" / "processed" / "feature_schema.json"

FEATURES = {
    "log_ret_1": "log return over 1 bar (5 min)",
    "log_ret_3": "log return over 3 bars (15 min)",
    "log_ret_12": "log return over 12 bars (60 min)",
    "ma_ratio_12": "close / SMA(12) - 1",
    "ma_ratio_48": "close / SMA(48) - 1",
    "rsi_14": "RSI(14) on bar returns, Wilder smoothing, scaled to [0,1]",
    "macd": "(EMA12 - EMA26) / close",
    "macd_hist": "(MACD - EMA9(MACD)) / close",
    "vol_12": "rolling std of log_ret_1 over 12 bars",
    "vol_48": "rolling std of log_ret_1 over 48 bars",
    "hl_range": "log(high / low) of the bar",
    "activity": "traded minutes in the bar / 5 (volume proxy; HistData has no volume)",
}


def asset_features(bars: pd.DataFrame) -> pd.DataFrame:
    """bars: observed rows only, columns open/high/low/close/n_min."""
    c = bars["close"]
    lc = np.log(c)
    r1 = lc.diff()
    out = pd.DataFrame(index=bars.index)
    out["log_ret_1"] = r1
    out["log_ret_3"] = lc.diff(3)
    out["log_ret_12"] = lc.diff(12)
    out["ma_ratio_12"] = c / c.rolling(12).mean() - 1
    out["ma_ratio_48"] = c / c.rolling(48).mean() - 1
    up, dn = r1.clip(lower=0), (-r1).clip(lower=0)
    au = up.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ad = dn.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi_14"] = (au / (au + ad)).where((au + ad) > 0, 0.5)
    macd = c.ewm(span=12, adjust=False, min_periods=26).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = macd / c
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    out["vol_12"] = r1.rolling(12).std()
    out["vol_48"] = r1.rolling(48).std()
    out["hl_range"] = np.log(bars["high"] / bars["low"])
    out["activity"] = bars["n_min"] / 5.0
    return out[list(FEATURES)]


def build() -> pd.DataFrame:
    panel = pd.read_parquet(RAW)
    cols = {}
    for a in CFG["assets"]:
        n = a["name"]
        obs = panel[f"{n}_observed"]
        bars = panel.loc[obs, [f"{n}_{k}" for k in ("open", "high", "low", "close", "n_min")]]
        bars.columns = ["open", "high", "low", "close", "n_min"]
        f = asset_features(bars).reindex(panel.index)
        for k in FEATURES:
            cols[f"{n}__{k}"] = f[k].astype("float32")
    out = pd.DataFrame(cols, index=panel.index)
    out.to_parquet(OUT)
    schema = {
        "asset_order": [a["name"] for a in CFG["assets"]],
        "instruments": {a["name"]: (a.get("histdata") or a["dukascopy"]) + f" ({a['source']})" for a in CFG["assets"]},
        "market_features": list(FEATURES),
        "market_feature_descriptions": FEATURES,
        "F": len(FEATURES),
        "bar_minutes": CFG["bar_minutes"],
        "bar_label": "close time, UTC",
    }
    SCHEMA.write_text(json.dumps(schema, indent=2))
    print(f"features: {out.shape}, F={len(FEATURES)}")
    return out


if __name__ == "__main__":
    build()
