"""Downloader and parser for HistData.com free 1-minute ASCII bars.

Each year page carries a one-time token; the zip is fetched by POSTing the page's
hidden form to /get.php. Years still in progress are only offered as monthly files,
so a year without a yearly file falls back to 12 monthly downloads.

CSV row: "YYYYMMDD HHMMSS;open;high;low;close;volume"
Timestamps are the bar OPEN time in New York WALL-CLOCK time (they follow daylight saving).
HistData's documentation says "EST without DST", but the data says otherwise: the 8:30 ET
payroll spike sits at the 08:30 stamp in both winter and summer for every year 2019-2025,
and gold's 17:00 ET daily break sits at 17:00 in both seasons. Verified in the data card.
Volume is always 0 for these instruments.

Usage:  python -m src.data.histdata
"""
from __future__ import annotations

import http.cookiejar
import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "histdata"
PAGE = "https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{period}"
GET = "https://www.histdata.com/get.php"
UA = {"User-Agent": "Mozilla/5.0"}


def _opener():
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))


def _fetch(pair: str, period: str, out: Path) -> bool:
    """Fetch one yearly ('2020') or monthly ('2025/3') file. Returns False if not offered."""
    op = _opener()
    page_url = PAGE.format(pair=pair.lower(), period=period)
    html = op.open(urllib.request.Request(page_url, headers=UA), timeout=60).read().decode("utf-8", "replace")
    form = {}
    for name in ("tk", "date", "datemonth", "platform", "timeframe", "fxpair"):
        m = re.search(rf'id="{name}" value="([^"]*)"', html)
        if not m or not m.group(1):   # empty token = file listed but not downloadable
            return False
        form[name] = m.group(1)
    req = urllib.request.Request(GET, data=urllib.parse.urlencode(form).encode(),
                                 headers={**UA, "Referer": page_url})
    data = op.open(req, timeout=300).read()
    zipfile.ZipFile(io.BytesIO(data)).testzip()  # raises if not a valid zip
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(out)
    return True


def download_pair(pair: str, y0: int, y1: int) -> None:
    for y in range(y0, y1 + 1):
        out = RAW / pair / f"{pair}_{y}.zip"
        if out.exists() or any((RAW / pair).glob(f"{pair}_{y}_*.zip")):
            print(f"{pair} {y} cached"); continue
        for attempt in range(5):
            try:
                if _fetch(pair, str(y), out):
                    print(f"{pair} {y} ok ({out.stat().st_size:,} bytes)")
                else:  # no yearly file: monthly fallback
                    for mth in range(1, 13):
                        mo = RAW / pair / f"{pair}_{y}_{mth:02d}.zip"
                        if mo.exists():
                            continue
                        print(f"{pair} {y}-{mth:02d}", "ok" if _fetch(pair, f"{y}/{mth}", mo) else "not offered")
                        time.sleep(3)
                    if not any((RAW / pair).glob(f"{pair}_{y}_*.zip")):
                        raise SystemExit(f"HistData offers no {pair} data for {y}: choose another instrument")
                break
            except (OSError, ValueError, zipfile.BadZipFile) as e:  # network or bad zip: back off and retry
                print(f"{pair} {y} attempt {attempt + 1} failed: {e}")
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError(f"giving up on {pair} {y}")
        time.sleep(3)


def load_pair(pair: str) -> pd.DataFrame:
    """All downloaded minutes for a pair, indexed by UTC bar OPEN time."""
    frames = []
    for z in sorted((RAW / pair).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            name = next(n for n in zf.namelist() if n.endswith(".csv"))
            frames.append(pd.read_csv(zf.open(name), sep=";", header=None,
                                      names=["ts", "open", "high", "low", "close", "volume"]))
    df = pd.concat(frames, ignore_index=True)
    ny = pd.to_datetime(df.pop("ts"), format="%Y%m%d %H%M%S")
    # DST switches happen on Sunday 02:00 when these markets are closed; any stamp that falls
    # in the skipped/repeated hour is dropped rather than guessed.
    utc = ny.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    df.index = pd.DatetimeIndex(utc, name="open_time_utc")
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df


if __name__ == "__main__":
    from src.config import CFG as cfg
    y0, y1 = int(cfg["start_date"][:4]), int(cfg["end_date"][:4])
    for a in cfg["assets"]:
        if a.get("source") == "histdata":
            download_pair(a["histdata"], y0, y1)
    print("DONE")
