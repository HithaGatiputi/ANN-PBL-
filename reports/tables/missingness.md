# Missing market observations

Share of 5-minute bars with no quote. Weekends excluded.

| Scope | Gold | USD | Bonds | Equities | Oil |
|---|---|---|---|---|---|
| All weekday bars | 12.3% | 19.4% | 30.4% | 15.5% | 18.8% |
| Weekday bars on event days | 11.3% | 18.5% | 16.5% | 14.4% | 18.0% |
| 60 min before a release (all 2,088 anchors) | 4.0% | 4.7% | 3.8% | 3.7% | 4.6% |
| 60 min after a release (all 2,088 anchors) | 3.6% | 4.6% | 3.8% | 4.5% | 4.3% |
| Inside the 4,813 final model windows | 0.0% | 0.0% | 0.6% | 0.0% | 0.0% |

Bonds were downloaded for event days only, so the first row overstates the gap that matters for the samples.

## By year (weekdays, 08:00-15:00 New York, event days)

| Year | Gold | USD | Bonds | Equities | Oil |
|---|---|---|---|---|---|
| 2019 | 0.0% | 0.3% | 19.3% | 0.2% | 0.5% |
| 2020 | 1.1% | 1.1% | 0.8% | 1.2% | 1.1% |
| 2021 | 0.5% | 0.5% | 0.9% | 0.4% | 0.5% |
| 2022 | 0.0% | 0.1% | 0.2% | 0.0% | 0.0% |
| 2023 | 23.6% | 23.6% | 0.8% | 23.5% | 23.5% |
| 2024 | 0.7% | 1.0% | 3.0% | 1.1% | 0.6% |
| 2025 | 0.4% | 0.1% | 3.0% | 0.4% | 0.3% |

The 2023 gap comes from the vendor: HistData files for February to July 2023 have multi-hour holes in all four of its
assets, and the vendor's own gap report lists them. It makes the 2023 event sample smaller than in other years.

## By feature

Share of observed bars where the feature is still undefined (indicator warm-up or missing earlier bars).

| Feature | Gold | USD | Bonds | Equities | Oil |
|---|---|---|---|---|---|
| `log_ret_1` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `log_ret_3` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `log_ret_12` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ma_ratio_12` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `ma_ratio_48` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `rsi_14` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `macd` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `macd_hist` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `vol_12` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `vol_48` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `hl_range` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `activity` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Figures: `reports/figures/revision/missing_by_hour.png`, `missing_around_events.png`.
Leave-one-asset-out runs: `make_loaders(mask_assets=["Oil"])`.
