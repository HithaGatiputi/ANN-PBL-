"""Build the event table from the Investing.com calendar export (Book2).

Input : data/raw/events/investing_calendar_2019_2025.xlsx
        Layout: date-header rows ("Thursday, January 3, 2019") followed by event rows
        [time, country, event, holiday-flag, actual, forecast, previous].
        Times are in IST (Asia/Kolkata), the display timezone used when copying.
Output: data/interim/events_clean.parquet  (one row per timed event, UTC timestamps)

Value handling: Excel turned "0.4%" into 0.004 for some cells and kept text for others.
Every value is converted to one numeric unit per event: percent events in percent units
(0.4 means 0.4%), level events in absolute units ("271K" -> 271000).

Usage:  python -m src.data.events
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "raw" / "events" / "investing_calendar_2019_2025.xlsx"
OUT = ROOT / "data" / "interim" / "events_clean.parquet"
SOURCE_TZ = "Asia/Kolkata"
UNITS = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}

# Ordered category rules: first match wins. K = len(CATEGORIES).
CATEGORIES = ["monetary_policy", "inflation", "labour", "growth", "energy", "treasury_auction", "political"]
RULES = [
    ("treasury_auction", r"Auction"),
    ("monetary_policy", r"Fed |FOMC|Powell|Yellen|Kashkari|Monetary Policy"),
    ("inflation", r"CPI|PPI|PCE|Prices"),
    ("labour", r"Payrolls|Unemployment|Jobless|ADP|JOLTS|Hourly Earnings"),
    ("energy", r"Crude"),
    ("political", r"President|Election|Budget"),
    ("growth", r"GDP|PMI|Retail Sales|Durable|Philadelphia|Home Sales|Confidence"),
]


def categorize(event: str) -> str:
    for cat, pat in RULES:
        if re.search(pat, event):
            return cat
    return "growth"


def _clean_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def _base_name(event: str) -> str:
    """Drop a trailing reference-period tag like '(Dec)' or '(Q4)', keep '(MoM)'."""
    m = re.search(r"\s*\(([^()]*)\)\s*$", event)
    if m and m.group(1) not in ("MoM", "YoY", "QoQ"):
        return event[: m.start()].strip()
    return event


def _parse_value(v, is_pct_event: bool):
    """Return (number, display string, was_excel_fraction)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan, "", False
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if not s:
            return np.nan, "", False
        mult = 1.0
        if s.endswith("%"):
            s = s[:-1]
        elif s[-1] in UNITS:
            mult, s = UNITS[s[-1]], s[:-1]
        try:
            return float(s) * mult, v.strip(), False
        except ValueError:
            return np.nan, v.strip(), False
    x = float(v)
    if is_pct_event and abs(x) < 1:  # Excel stored 0.4% as 0.004; no real release is >=100%
        return x * 100, f"{x * 100:.2f}".rstrip("0").rstrip(".") + "%", True
    return x, f"{x:g}", False


def read_raw() -> pd.DataFrame:
    raw = pd.read_excel(SRC, header=None).iloc[1:]
    rows, date = [], None
    for r in raw.itertuples(index=False):
        a = r[0]
        if isinstance(a, str) and re.match(r"^\w+day, \w+ \d{1,2}, \d{4}$", a.strip()):
            date = dt.datetime.strptime(a.strip(), "%A, %B %d, %Y").date()
            continue
        if pd.isna(r[2]):
            continue
        rows.append({"date": date, "time": a, "country": r[1], "event": _clean_name(r[2]),
                     "holiday_flag": r[3], "actual_cell": r[4], "forecast_cell": r[5], "previous_cell": r[6]})
    return pd.DataFrame(rows)


def build() -> pd.DataFrame:
    df = read_raw()
    n_all = len(df)
    df = df[(df.holiday_flag != "Holiday") & df.time.map(lambda t: isinstance(t, dt.time))].copy()
    df["event_base"] = df.event.map(_base_name)

    # Percent events: any text cell with '%', or a name that is a rate/change.
    txt = df[["actual_cell", "forecast_cell", "previous_cell"]].map(lambda v: isinstance(v, str) and v.strip().endswith("%"))
    pct_by_text = txt.any(axis=1).groupby(df.event_base).any()
    pct_by_name = pd.Series({e: bool(re.search(r"\((MoM|YoY|QoQ)\)|Rate|Auction|PCE", e)) for e in df.event_base.unique()})
    pct = (pct_by_text.reindex(pct_by_name.index, fill_value=False) | pct_by_name)
    df["is_percent"] = df.event_base.map(pct)

    for col in ("actual", "forecast", "previous"):
        parsed = [_parse_value(v, p) for v, p in zip(df[f"{col}_cell"], df.is_percent)]
        df[col] = [p[0] for p in parsed]
        df[f"{col}_text"] = [p[1] for p in parsed]

    local = pd.to_datetime(df.date.astype(str) + " " + df.time.astype(str)).dt.tz_localize(SOURCE_TZ)
    df["timestamp_utc"] = local.dt.tz_convert("UTC")
    df["timestamp_et"] = df.timestamp_utc.dt.tz_convert("America/New_York")
    df["category"] = df.event.map(categorize)
    df["has_values"] = df.actual.notna()
    df["surprise_raw"] = df.actual - df.forecast          # NaN where no consensus
    df["surprise_available"] = df.surprise_raw.notna()
    df["text"] = [
        f"United States {e}." if not a else
        f"United States {e}: actual {a}" + (f", forecast {f}" if f else "") + (f", previous {p}" if p else "") + "."
        for e, a, f, p in zip(df.event, df.actual_text, df.forecast_text, df.previous_text)
    ]
    df = df.sort_values(["timestamp_utc", "event"]).drop_duplicates(["timestamp_utc", "event"]).reset_index(drop=True)
    df.insert(0, "event_id", [f"EV{i:05d}" for i in range(len(df))])

    _validate(df)
    keep = ["event_id", "timestamp_utc", "timestamp_et", "country", "event", "event_base", "category",
            "is_percent", "actual", "forecast", "previous", "actual_text", "forecast_text", "previous_text",
            "has_values", "surprise_raw", "surprise_available", "text"]
    out = df[keep]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"{n_all} raw rows -> {len(out)} timed events, {out.timestamp_utc.min()} .. {out.timestamp_utc.max()}")
    print(out.category.value_counts().to_string())
    print(f"surprise available: {out.surprise_available.mean():.1%}")
    return out


def _validate(df: pd.DataFrame) -> None:
    """Fail loudly if the timezone assumption or value units are wrong."""
    et = df.timestamp_et.dt.strftime("%H:%M")
    for name, want in [("Nonfarm Payrolls", "08:30"), ("CPI (MoM)", "08:30"), ("Initial Jobless Claims", "08:30")]:
        got = et[df.event_base == name].value_counts()
        share = got.get(want, 0) / got.sum()
        assert share > 0.97, f"{name}: only {share:.0%} at {want} ET ({got.to_dict()}) - timezone wrong?"
    fed = et[df.event_base == "Fed Interest Rate Decision"].value_counts()
    assert fed.get("14:00", 0) / fed.sum() > 0.9, f"Fed decisions not at 14:00 ET: {fed.to_dict()}"
    # Excel-fraction and text cells of one event must agree in scale.
    for e, g in df[df.is_percent & df.actual.notna()].groupby("event_base"):
        med = g.actual.abs().median()
        assert med < 30, f"{e}: median |actual| {med} too large for a percent series"
    assert df.event_id.is_unique


if __name__ == "__main__":
    build()
