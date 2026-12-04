"""Resumable downloader and parser for Dukascopy 1-minute BID candles.

Files: https://datafeed.dukascopy.com/datafeed/{SYM}/{YYYY}/{MM0}/{DD}/BID_candles_min_1.bi5
(MM0 is the month 0-indexed). Each file is LZMA-compressed records of 24 bytes:
big-endian int32 seconds-from-midnight-UTC, open, close, low, high (int, divide by point),
float32 volume. Candle time is the OPEN time of the minute.

Download uses only the standard library, so it can run before the venv exists.
Usage:  python -m src.data.dukascopy            (downloads everything in configs/data_config.json)
"""
from __future__ import annotations

import datetime as dt
import json
import lzma
import struct
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "dukascopy"
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y:04d}/{m0:02d}/{d:02d}/BID_candles_min_1.bi5"
REC = struct.Struct(">5if")


def day_path(sym: str, day: dt.date) -> Path:
    return RAW / sym / f"{day:%Y}" / f"{day:%Y-%m-%d}.bi5"


def fetch_day(sym: str, day: dt.date, log) -> str:
    """Download one day. Returns 'ok', 'empty', or 'cached'. Never gives up on rate limits."""
    path = day_path(sym, day)
    empty = path.with_suffix(".empty")
    if path.exists() or empty.exists():
        return "cached"
    path.parent.mkdir(parents=True, exist_ok=True)
    url = URL.format(sym=sym, y=day.year, m0=day.month - 1, d=day.day)
    wait = 30
    for attempt in range(40):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) == 0:
                empty.touch()
                return "empty"
            lzma.decompress(data)  # validate before saving
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                empty.touch()
                return "empty"
            log(f"{sym} {day} HTTP {e.code}; sleeping {wait}s")
        except (urllib.error.URLError, TimeoutError, OSError, lzma.LZMAError) as e:
            log(f"{sym} {day} {type(e).__name__}: {e}; sleeping {wait}s")
        time.sleep(wait)
        wait = min(wait * 2, 120)
    raise RuntimeError(f"failed {sym} {day} after retries")


def download_all(cfg: dict, workers: int = 8) -> None:
    logf = open(ROOT / "logs" / "dukascopy_download.log", "a")

    def log(msg):
        line = f"{dt.datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    start = dt.date.fromisoformat(cfg["start_date"])
    end = dt.date.fromisoformat(cfg["end_date"])
    syms = [a["dukascopy"] for a in cfg["assets"] if a.get("source") == "dukascopy"]
    all_days = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    all_days = [d for d in all_days if d.weekday() != 5]  # Saturdays never trade
    # Event days first (the server is heavily rate-limited), then everything else.
    ev_path = ROOT / "data" / "interim" / "events_clean.parquet"
    priority = []
    if ev_path.exists():
        import pandas as pd
        t = pd.read_parquet(ev_path, columns=["timestamp_utc"]).timestamp_utc
        need = set(t.dt.date) | set((t - pd.Timedelta(hours=4)).dt.date) | set((t + pd.Timedelta(hours=2)).dt.date)
        priority = sorted(d for d in need if start <= d <= end and d.weekday() != 5)
    order = priority + [d for d in all_days if d not in set(priority)]
    log(f"{len(priority)} priority event days, {len(order)} days total")
    # The server is slow per request (~15 s) but serves parallel requests fine.
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(s, d) for d in order for s in syms]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for n, _ in enumerate(ex.map(lambda j: fetch_day(j[0], j[1], log), jobs), 1):
            if n % 50 == 0:
                log(f"progress {n}/{len(jobs)}")
    log("DONE")


def parse_day(sym: str, day: dt.date, point: float):
    """Return list of (utc_open_time, o, h, l, c, v) for minutes with volume > 0."""
    path = day_path(sym, day)
    if not path.exists():
        return []
    raw = lzma.decompress(path.read_bytes())
    base = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
    out = []
    for off, o, c, lo, hi, v in REC.iter_unpack(raw):
        if v <= 0:  # Dukascopy pads non-trading minutes with flat zero-volume candles
            continue
        out.append((base + dt.timedelta(seconds=off), o / point, hi / point, lo / point, c / point, v))
    return out


if __name__ == "__main__":
    from src.config import CFG as cfg
    download_all(cfg)
    sys.exit(0)
