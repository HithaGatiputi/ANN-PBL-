"""Build the aligned 5-minute market panel for the five assets.

Steps
1. Load 1-minute bars (UTC, labelled by OPEN time) from HistData or Dukascopy.
2. Aggregate to 5-minute bars labelled by CLOSE time: bar "10:05" covers [10:00, 10:05).
3. Put all assets on one common UTC grid. A bar with no traded minute is NOT observed;
   nothing is forward-filled here (that happens per sample, at most one bar).

Output: data/processed/raw_aligned_market.parquet
        index  bar_time_utc (close-time label, UTC)
        cols   {asset}_{open,high,low,close,n_min}, {asset}_observed
Usage:  python -m src.preprocessing.market
"""
from __future__ import annotations

import datetime as dt
import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import histdata

ROOT = Path(__file__).resolve().parents[2]
from src.config import CFG  # noqa: E402
OUT = ROOT / "data" / "processed" / "raw_aligned_market.parquet"
DUKA_RAW = ROOT / "data" / "raw" / "dukascopy"
REC = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])


def load_dukascopy(sym: str, point: float) -> pd.DataFrame:
    frames = []
    for f in sorted((DUKA_RAW / sym).rglob("*.bi5")):
        day = pd.Timestamp(f.stem, tz="UTC")
        a = np.frombuffer(lzma.decompress(f.read_bytes()), dtype=REC)
        a = a[a["v"] > 0]  # zero-volume rows are padding for closed minutes
        if len(a) == 0:
            continue
        frames.append(pd.DataFrame({
            "open": a["o"] / point, "high": a["h"] / point, "low": a["l"] / point,
            "close": a["c"] / point, "volume": a["v"].astype(float),
        }, index=day + pd.to_timedelta(a["t"].astype(np.int64), unit="s")))
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                            index=pd.DatetimeIndex([], tz="UTC"))
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]


def downloaded_days(sym: str) -> set:
    """Days for which a Dukascopy file (data or confirmed-empty) exists."""
    root = DUKA_RAW / sym
    return {dt.date.fromisoformat(p.stem) for p in root.rglob("*") if p.suffix in (".bi5", ".empty")}


def to_5min(m1: pd.DataFrame) -> pd.DataFrame:
    """1-minute (open-time labels) -> 5-minute bars (close-time labels)."""
    key = m1.index.floor("5min") + pd.Timedelta(minutes=5)
    g = m1.groupby(key)
    out = pd.DataFrame({
        "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
        "close": g["close"].last(), "n_min": g["close"].size(),
    })
    out.index.name = "bar_time_utc"
    return out


def build() -> pd.DataFrame:
    start = pd.Timestamp(CFG["start_date"], tz="UTC")
    end = pd.Timestamp(CFG["end_date"], tz="UTC") + pd.Timedelta(days=1)
    grid = pd.date_range(start + pd.Timedelta(minutes=5), end, freq="5min", name="bar_time_utc")
    panel = pd.DataFrame(index=grid)
    for a in CFG["assets"]:
        name = a["name"]
        if a["source"] == "histdata":
            m1 = histdata.load_pair(a["histdata"])
        else:
            m1 = load_dukascopy(a["dukascopy"], a["point"])
        bars = to_5min(m1).reindex(grid)
        for col in ("open", "high", "low", "close", "n_min"):
            panel[f"{name}_{col}"] = bars[col].astype("float64")
        panel[f"{name}_observed"] = bars["close"].notna()
        print(f"{name:9s} {len(m1):>9,} minutes -> {int(panel[f'{name}_observed'].sum()):>7,} observed 5-min bars")
    _validate(panel)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT)
    return panel


def _validate(panel: pd.DataFrame) -> None:
    for a in CFG["assets"]:
        n = a["name"]
        obs = panel[f"{n}_observed"]
        if not obs.any():
            continue
        c = panel.loc[obs, f"{n}_close"]
        h, l = panel.loc[obs, f"{n}_high"], panel.loc[obs, f"{n}_low"]
        assert (h >= l).all(), f"{n}: high < low"
        assert (c > 0).all(), f"{n}: non-positive price"
        jumps = np.log(c).diff().abs()
        big = jumps[jumps > 0.10]
        if len(big):
            print(f"WARNING {n}: {len(big)} bar-to-bar moves >10% (first {big.index[0]})")
    # Gold's daily maintenance break is 17:00-18:00 New York time; check the UTC shift is right.
    g = panel["Gold_observed"]
    et = panel.index.tz_convert("America/New_York")
    wk = et.weekday < 4
    share_17 = g[wk & (et.hour == 17) & (et.minute >= 10)].mean()
    share_12 = g[wk & (et.hour == 12)].mean()
    assert share_17 < 0.2 < share_12, f"gold break not at 17:00 ET (17h obs {share_17:.2f}, 12h {share_12:.2f}): timezone wrong"


if __name__ == "__main__":
    build()
