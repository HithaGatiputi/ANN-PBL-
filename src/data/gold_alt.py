"""Independent gold price check (revision section 5.4).

1. Dukascopy XAU/USD was tried first. On every day compared it is identical to the HistData series,
   so it is the same feed and not an independent source.
2. COMEX gold futures (Yahoo Finance GC=F, hourly) are independent and exchange traded. Yahoo serves
   only about 730 days of hourly history, so they cover the test period, and only cutoffs on the
   full hour can be compared.

    python -m src.data.gold_alt download   # refresh data/raw/yahoo/gc_60m.json (keep the saved copy: the window moves)
    python -m src.data.gold_alt            # report + data/processed/gold_alt_labels.parquet

To rescore a model, join its predictions with gold_alt_labels.parquet on sample_id and use y_comex.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

from src.preprocessing.samples import PROC, ROOT

RAW = ROOT / "data" / "raw" / "yahoo" / "gc_60m.json"
HOUR = pd.Timedelta(hours=1)


def download():
    now = int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=60m&period1={now - 728 * 86400}&period2={now}"
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read())


def comex_close() -> pd.Series:
    x = json.loads(RAW.read_text())["chart"]["result"][0]
    c = pd.Series(x["indicators"]["quote"][0]["close"], index=pd.to_datetime(x["timestamp"], unit="s", utc=True)).dropna()
    c = c[(c.index.minute == 0) & (c.index.second == 0)]
    c.index = c.index + HOUR                     # Yahoo labels bars by open time; ours are labelled by close
    return c


def dukascopy_identity() -> list[str]:
    from src.data.histdata import load_pair
    from src.preprocessing.market import load_dukascopy
    try:
        j = load_dukascopy("XAUUSD", 1000).join(load_pair("XAUUSD"), how="inner", lsuffix="_d", rsuffix="_h")
    except Exception as e:                       # sample files are optional
        return [f"Dukascopy sample files not available ({type(e).__name__})."]
    same = (j.close_d - j.close_h).abs() < 0.0011
    days = pd.Series(j.index.date).groupby(j.index.year).nunique()
    return [f"Minute closes are identical to 0.001 USD in {same.mean():.2%} of {len(j):,} common minutes "
            f"({', '.join(f'{y}: {n} days' for y, n in days.items())}).",
            "HistData and Dukascopy gold are therefore treated as one source; years not listed were not compared."]


def compare():
    s = pd.read_parquet(PROC / "samples.parquet")
    gold = pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=["Gold_close"]).Gold_close
    c = comex_close()
    pc, ph = c.reindex(s.cutoff).to_numpy(), c.reindex(s.target_time).to_numpy()
    o = pd.DataFrame({"sample_id": s.sample_id, "split": s.split, "is_event": s.is_event, "y": s.y, "r": s.r,
                      "r_comex": np.log(ph / pc)})
    o["y_comex"] = np.where(np.isfinite(o.r_comex), (o.r_comex > 0).astype(float), np.nan)
    o.to_parquet(PROC / "gold_alt_labels.parquet", index=False)
    m = o[o.y_comex.notna()]
    h = pd.DataFrame({"spot": np.log(gold.reindex(c.index)).diff().to_numpy(), "comex": np.log(c).diff().to_numpy()}, index=c.index)
    h = h[(c.index.to_series().diff() == HOUR).to_numpy()].dropna()
    big_h, big = h[h.spot.abs() >= 5e-4], m[m.r.abs() >= 5e-4]
    agree = lambda a, b: f"{((a > 0) == (b > 0)).mean():.1%}"
    L = ["# Independent gold source", "", "## Dukascopy XAU/USD versus HistData XAU/USD", "", *dukascopy_identity(), "",
         "## COMEX gold futures (GC=F, hourly) versus HistData XAU/USD", "",
         f"Period {h.index.min():%Y-%m-%d} to {h.index.max():%Y-%m-%d}; correlation of hourly returns {h.corr().iloc[0, 1]:.3f}.", "",
         "| Comparison | n | Same direction | Same direction when abs(spot return) >= 5 bp |", "|---|---|---|---|",
         f"| All common hours | {len(h):,} | {agree(h.spot, h.comex)} | {agree(big_h.spot, big_h.comex)} (n = {len(big_h):,}) |",
         f"| Samples with a full-hour cutoff ({', '.join(sorted(m.split.unique()))}) | {len(m)} | {agree(m.r, m.r_comex)} | {agree(big.r, big.r_comex)} (n = {len(big)}) |",
         "", "Limits: futures and spot are different instruments, the front contract rolls, and only test samples whose cutoff falls",
         "on the full hour are covered. This checks the labels; it is not a retraining on a second source."]
    out = ROOT / "reports" / "tables" / "gold_source_agreement.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else compare()
