"""Daily macro indicators from FRED (public CSV endpoint, no API key needed).

Series (daily, value for date d is published after d closes):
    DFF     effective federal funds rate
    DGS2    2-year Treasury yield
    DGS10   10-year Treasury yield
    T10YIE  10-year breakeven inflation
To avoid look-ahead, a sample whose cutoff falls on date D only sees the last value
dated strictly before D (see macro_asof).

Usage:  python -m src.data.fred
"""
from __future__ import annotations

import io
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "raw" / "fred" / "fred_daily.csv"
SERIES = ["DFF", "DGS2", "DGS10", "T10YIE"]
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2018-06-01"


def download() -> pd.DataFrame:
    frames = []
    for sid in SERIES:
        for attempt in range(5):
            try:
                req = urllib.request.Request(URL.format(sid=sid), headers={"User-Agent": "Mozilla/5.0"})
                txt = urllib.request.urlopen(req, timeout=60).read().decode()
                break
            except Exception as e:
                print(f"{sid} attempt {attempt + 1}: {e}")
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"FRED download failed for {sid}")
        s = pd.read_csv(io.StringIO(txt))
        s.columns = ["date", sid]
        s["date"] = pd.to_datetime(s["date"])
        s[sid] = pd.to_numeric(s[sid], errors="coerce")  # '.' marks holidays
        frames.append(s.set_index("date"))
    df = pd.concat(frames, axis=1).sort_index()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    print(f"FRED: {df.shape}, {df.index.min().date()} .. {df.index.max().date()}")
    return df


def macro_asof(cutoffs_utc: pd.Series) -> pd.DataFrame:
    """Last available value dated strictly before each cutoff's New York date."""
    df = pd.read_csv(OUT, parse_dates=["date"]).set_index("date").ffill()
    ny_date = cutoffs_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    idx = df.index.searchsorted(ny_date.values, side="left") - 1  # strictly earlier date
    vals = df.iloc[idx.clip(min=0)].to_numpy()
    out = pd.DataFrame(vals, columns=SERIES, index=cutoffs_utc.index)
    out[idx < 0] = float("nan")
    return out


if __name__ == "__main__":
    download()
