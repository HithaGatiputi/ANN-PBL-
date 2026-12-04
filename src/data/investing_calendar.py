"""Parse economic-calendar text copied from Investing.com into a clean table.

Input: text files in data/raw/events/pastes/*.txt (one paste each), copied with the
site's display timezone set to GMT+5:30 (IST, no DST). Times are converted to UTC.

Copied layout (one record):
    <Weekday, Month D, YYYY>      date header, applies to following records
    <HH:MM | All Day>
    <country code>
    <event name (period)>
    <actual \t forecast \t previous>   optional; may wrap over two lines

Output: data/raw/events/investing_calendar.csv (+ .xlsx copy).
Usage:  python -m src.data.investing_calendar
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PASTES = ROOT / "data" / "raw" / "events" / "pastes"
OUT_CSV = ROOT / "data" / "raw" / "events" / "investing_calendar.csv"
SOURCE_TZ = "Asia/Kolkata"  # Investing.com display time used when copying

DATE_RE = re.compile(r"^(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \w+ \d{1,2}, \d{4}$")
TIME_RE = re.compile(r"^(\d{2}:\d{2}|All Day)$")
COUNTRY_RE = re.compile(r"^[A-Z]{2,3}$")
STOP = {"Load more", "Legend"}
UNITS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def to_number(s: str):
    """'271K' -> 271000.0, '-0.1%' -> -0.1, '' -> None. Percent values stay in percent units."""
    s = s.strip().replace(",", "")
    if not s:
        return None
    mult = 1.0
    if s.endswith("%"):
        s = s[:-1]
    elif s[-1] in UNITS:
        mult, s = UNITS[s[-1]], s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def parse_text(text: str, source: str):
    lines = [ln.rstrip("\n") for ln in text.splitlines()]
    rows, problems = [], []
    date, i = None, 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln in STOP:
            break
        if DATE_RE.match(ln):
            date = datetime.strptime(ln, "%A, %B %d, %Y").date()
            i += 1
            continue
        if TIME_RE.match(ln):
            if date is None or i + 2 >= len(lines):
                problems.append((i + 1, ln)); i += 1; continue
            tm, country, event = ln, lines[i + 1].strip(), re.sub(r"\s+", " ", lines[i + 2]).strip()
            if not COUNTRY_RE.match(country):
                problems.append((i + 1, f"bad country '{country}'")); i += 1; continue
            j, val = i + 3, ""
            # value lines: everything until the next time/date/stop line
            while j < len(lines) and not (TIME_RE.match(lines[j].strip()) or DATE_RE.match(lines[j].strip())
                                          or lines[j].strip() in STOP):
                val += lines[j]
                j += 1
            vals = val.rstrip("\t").split("\t") if val.strip() else []
            is_holiday = vals[:1] == ["Holiday"] or "Holiday" in val
            if is_holiday:
                vals = []
            if len(vals) > 3:
                problems.append((i + 1, f"{event}: {len(vals)} values {vals}"))
            vals = (vals + ["", "", ""])[:3]
            all_day = tm == "All Day"
            local = pd.Timestamp(f"{date} {'00:00' if all_day else tm}").tz_localize(SOURCE_TZ)
            m = re.search(r"\(([^()]*)\)\s*$", event)
            rows.append({
                "timestamp_utc": local.tz_convert("UTC"),
                "all_day": all_day,
                "is_holiday": is_holiday,
                "country": country,
                "event": event,
                "event_base": re.sub(r"\s*\([^()]*\)\s*$", "", event).strip() if m and m.group(1) not in ("MoM", "YoY", "QoQ") else event,
                "period": m.group(1) if m and m.group(1) not in ("MoM", "YoY", "QoQ") else "",
                "actual_raw": vals[0].strip(), "forecast_raw": vals[1].strip(), "previous_raw": vals[2].strip(),
                "actual": to_number(vals[0]), "forecast": to_number(vals[1]), "previous": to_number(vals[2]),
                "source_file": source,
            })
            i = j
            continue
        i += 1
    return rows, problems


def build() -> pd.DataFrame:
    files = sorted(PASTES.glob("*.txt"))
    if not files:
        sys.exit(f"no paste files in {PASTES}")
    all_rows = []
    for f in files:
        rows, problems = parse_text(f.read_text(), f.name)
        print(f"{f.name}: {len(rows)} rows, {len(problems)} problems")
        for p in problems:
            print("   line", p)
        all_rows += rows
    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["timestamp_utc", "country", "event"]).sort_values("timestamp_utc")
    df = df.reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False)
    xl = df.copy()
    xl["timestamp_utc"] = xl["timestamp_utc"].dt.tz_localize(None)
    xl.to_excel(OUT_CSV.with_suffix(".xlsx"), index=False)
    return df


if __name__ == "__main__":
    d = build()
    real = d[~d.is_holiday]
    print(f"total {len(d)} rows ({len(real)} non-holiday), "
          f"{real.timestamp_utc.min()} -> {real.timestamp_utc.max()}")
