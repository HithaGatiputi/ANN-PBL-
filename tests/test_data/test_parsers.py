"""Unit tests that need no downloaded data: parsing rules, timezones, categories, window maths."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.data.events import _base_name, _parse_value, categorize
from src.preprocessing.features import asset_features
from src.preprocessing.market import to_5min


@pytest.mark.parametrize("cell,pct,want", [
    ("271K", False, 271_000), ("-3.086M", False, -3_086_000), ("6,738B", False, 6_738e9),
    ("0.4%", True, 0.4), (0.004, True, 0.4), (-0.016, True, -1.6), (54.9, False, 54.9),
    (2.5, True, 2.5),          # already in percent units (>= 1) stays as is
])
def test_parse_value(cell, pct, want):
    assert _parse_value(cell, pct)[0] == pytest.approx(want)


def test_parse_value_missing():
    assert np.isnan(_parse_value(np.nan, True)[0])
    assert np.isnan(_parse_value("", False)[0])


def test_base_name_keeps_mom_drops_period():
    assert _base_name("CPI (MoM) (Dec)") == "CPI (MoM)"
    assert _base_name("Nonfarm Payrolls (Jan)") == "Nonfarm Payrolls"
    assert _base_name("GDP (QoQ) (Q4)") == "GDP (QoQ)"
    assert _base_name("Initial Jobless Claims") == "Initial Jobless Claims"


@pytest.mark.parametrize("name,cat", [
    ("Fed Interest Rate Decision", "monetary_policy"), ("FOMC Statement", "monetary_policy"),
    ("Core CPI (MoM) (Dec)", "inflation"), ("ISM Manufacturing Prices (Dec)", "inflation"),
    ("Nonfarm Payrolls (Jan)", "labour"), ("Crude Oil Inventories", "energy"),
    ("10-Year Note Auction", "treasury_auction"), ("GDP (QoQ) (Q4)", "growth"),
    ("U.S. President Trump Speaks", "political"),
])
def test_categorize(name, cat):
    assert categorize(name) == cat


def test_ist_to_utc_and_et():
    # CPI at 19:00 IST in January = 13:30 UTC = 08:30 New York (EST)
    t = pd.Timestamp("2019-01-11 19:00").tz_localize("Asia/Kolkata")
    assert t.tz_convert("UTC") == pd.Timestamp("2019-01-11 13:30", tz="UTC")
    assert t.tz_convert("America/New_York").strftime("%H:%M") == "08:30"
    # and 18:00 IST in summer = 08:30 New York (EDT)
    s = pd.Timestamp("2019-06-07 18:00").tz_localize("Asia/Kolkata")
    assert s.tz_convert("America/New_York").strftime("%H:%M") == "08:30"


def test_to_5min_uses_close_time_labels():
    idx = pd.date_range("2024-01-02 10:00", periods=10, freq="1min", tz="UTC")   # open times
    m1 = pd.DataFrame({"open": np.arange(10.0), "high": np.arange(10.0) + 1, "low": np.arange(10.0) - 1,
                       "close": np.arange(10.0) + 0.5, "volume": 0}, index=idx)
    b = to_5min(m1)
    assert list(b.index) == [pd.Timestamp("2024-01-02 10:05", tz="UTC"), pd.Timestamp("2024-01-02 10:10", tz="UTC")]
    first = b.iloc[0]
    assert first.open == 0 and first.close == 4.5 and first.high == 5 and first.low == -1 and first.n_min == 5


def test_features_are_causal():
    rng = np.random.default_rng(0)
    n = 300
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    idx = pd.date_range("2024-01-02", periods=n, freq="5min", tz="UTC")
    bars = pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999, "close": c, "n_min": 5}, index=idx)
    full = asset_features(bars)
    cut = asset_features(bars.iloc[:200])          # the future removed
    pd.testing.assert_frame_equal(full.iloc[:200], cut)  # identical: no feature looks ahead


def test_window_geometry():
    """tau, cutoff, window start and first reaction bar line up as the contract says."""
    BAR = pd.Timedelta(minutes=5)
    release = pd.Timestamp("2024-03-12 12:30:40", tz="UTC")
    tau = release.floor(BAR)
    c = tau + 12 * BAR
    window_start = c - 35 * BAR
    labels = pd.date_range(window_start, c, freq=BAR)
    assert len(labels) == 36
    assert labels[23] == tau                     # last pre-event bar ends at tau
    assert labels[24] == tau + BAR               # first bar containing the release
    assert labels[24] - BAR <= release < labels[24]
