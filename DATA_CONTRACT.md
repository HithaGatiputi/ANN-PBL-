# RC-DGNN — Data Contract & Sample Construction Rules

**Status:** v2 — data sources confirmed and pipeline built (Section 11). Dimensions below are final: T = 36, N = 5, F = 12, E = 44, K = 7, M = 4, R = 7.
**Applies to:** Person 1 (dataset pipeline), Person 2 (reaction signatures + RC-DGNN), Person 3 (baselines + evaluation).

Every model must use exactly the samples, labels, splits and tensors defined here. Nobody changes this document without telling the other two people. When it changes, bump the version number at the top and add a line to the changelog (Section 13).

---

## 1. Global conventions

| Item | Rule |
|---|---|
| Timezone | All timestamps stored in **UTC**. |
| Grid | 5-minute bars. |
| Bar label | A bar is labelled by its **close time**. Bar `10:05` covers `[10:00, 10:05)`. |
| Provider labels | Both providers label 1-min bars by **open** time; aggregation to 5-min bars assigns the close-time label. HistData timestamps are New York wall-clock time (with DST) and are converted to UTC; Dukascopy is already UTC. |
| Asset order | `0 Gold, 1 USD, 2 Bonds, 3 Equities, 4 Oil` (everywhere: tensors, configs, plots). |
| Bonds convention | **Price** series: Dukascopy US T-Bond CFD (`USTBONDTRUSD`). Price rises when yields fall. |
| Dtypes | Features `float32`, masks `bool`, labels `float32` (0.0 / 1.0). |
| Randomness | Seed `42` for every random step (`np.random.default_rng(42)`, `torch.manual_seed(42)`). |

## 2. Key time points of a sample

| Symbol | Definition |
|---|---|
| `τ` (event time) | Release / publication time **floored** to the 5-min grid (a release at 10:02 gets τ = 10:00). |
| `c` (prediction cutoff) | `τ + 60 min`. |
| `h` (target time) | `c + 60 min`. |
| `P_c` | Raw gold close of the bar labelled `c`. |
| `P_h` | Raw gold close of the bar labelled `h`. |

**Rule:** No input may use any bar labelled after `c`.

## 3. Input window (lookback)

**T = 36 bars = 24 pre-event + 12 reaction.**

| Index `t` | Bar labels | Meaning |
|---|---|---|
| 0 … 23 | `τ−115` … `τ` | Pre-event baseline (2 h). Used for σ_pre in the reaction signature. |
| 24 … 35 | `τ+5` … `τ+60 = c` | Early reaction window (60 min). |

- The window's data covers `[c − 180 min, c]`.
- Rolling indicators (RSI, MA, MACD, rolling volatility) are computed on the **full continuous series before windows are cut**, using past data only, so no window starts with NaNs.

### Missing bars
- `bar_observed [B, T, N]` is False for every bar with no trade (filled or missing).
- `raw_close` (unscaled prices for reaction signatures) is forward-filled **at most 1 bar** inside the window, NaN beyond that.
- `X_market` for an unobserved bar is **0** (the training mean after scaling); the mask says it is not real.
- **Drop the sample** if any asset:
  - is missing more than 10% of its bars in the window, or
  - is missing the bar at `c` or the gold bar at `h`.
- Never forward-fill across market closures (weekends, holidays, the daily futures halt) and treat the result as real data.

## 4. Events

### 4.1 Event sources and priority
1. **Primary:** scheduled macro releases with exact timestamps (FOMC decisions, CPI, NFP, PPI, jobless claims, GDP, …).
2. **Secondary:** news / geopolitical items (e.g. GDELT). Their timestamps can be ~15 min imprecise, so use them only where the timestamp is reliable, and flag them with `source_type`.

### 4.2 Multiple events
- **One sample per anchor event.** The anchor is the first event; `τ` is its time.
- **Events are never merged backwards in time.** Each event enters `X_event` only from **its own bar onward**. A second event 20 minutes after `τ` appears from its own bar, not from `τ`.
- Events falling on the **same bar** (e.g. CPI and jobless claims both at 8:30 ET) are averaged for that bar: embeddings and sentiment are averaged, and categories are combined as multi-hot.
- An event inside the 2-hour pre-window also appears at its own bar.
- An event becomes visible at the **first bar whose interval contains its release time** (label = floor(release) + 5 min) and stays visible to the cutoff. The anchor therefore always enters at index 24.
- `event_mask[t] = True` if any event is active at or before bar `t` within the window. It is **not** simply "t ≥ 24" (an earlier event in the pre-window switches it on sooner).
- An event that falls after `τ` but within 60 min of it does **not** create a separate sample, because its window would overlap. Record it in the anchor sample's `secondary_event_ids`.

### 4.3 Event feature vector (E = 32 + 3 + K + 2)

| Part | Dims | Details |
|---|---|---|
| FinBERT embedding (PCA) | 32 | Model `ProsusAI/finbert`. Mean-pool the last hidden state (attention-masked) → 768-d, then `PCA(32)` **fit on training events only**. |
| Sentiment probabilities | 3 | (positive, neutral, negative) from FinBERT. |
| Category | K = 7 | Multi-hot, order: monetary_policy, inflation, labour, growth, energy, treasury_auction, political. Rule-based keyword mapping (`src/data/events.py`). |
| Surprise | 1 | `(actual − forecast) / train-std of that event type`, clipped to ±5. Fed rate decision: raw difference in percentage points (= bp / 100). |
| Surprise available | 1 | 1 if actual and consensus exist, else 0 (and surprise = 0). **Never invent values.** |

- Multiple headlines for one event: average the embeddings and the sentiment probabilities.
- Store the full 768-d embeddings as well (`event_embeddings.npy`) in case we need them later. A learned `Linear(768→32)` may be tried **only as a separate ablation**.
- Bars with no event: `X_event = 0`, `event_mask = False`.

## 5. Non-event samples

1. **Candidate cutoffs:** any grid time `c` with **no event of any kind in `[c − 3 h, c]`**. Do not look past `c`, because using future events to select samples biases the set.
2. **Same quality rules** as event samples (Section 3).
3. **Matching:** for each event sample, draw **2 non-event samples**:
   - from the same split,
   - on the same weekday,
   - in the same **30-minute time-of-day slot in US Eastern time** (releases are fixed in ET, and DST moves them in UTC),
   - as close in date as possible,
   - without replacement.
4. **Pseudo-event time:** `τ = c − 60`, so the window has the same 24 + 12 shape. `event_mask` is all False, `X_event = 0`, and the reaction mask is inactive.
5. The chosen `sample_id`s are saved in `samples.parquet` and **never regenerated**.
6. Every sample carries `is_event` (bool) for event vs non-event analysis.

## 6. Splits, purging and embargo

**Order of operations (do not reorder):**
1. Sort **event** samples by `c`. The train/val boundary `b1` is the end of the UTC day where 70% of events lie before it; `b2` (val/test) is at 85%.
2. Assign event samples to splits by `c`.
3. Draw matched non-event samples **within each split** (Section 5).
4. Purge and embargo **all** samples:
   - A sample's span is `[c − 180 min, c + 60 min]`.
   - **Drop** any sample whose span crosses a boundary.
   - **Embargo:** drop any sample with `c ∈ [b, b + 24 h)` for each boundary `b`.
5. Fit **all** learned preprocessing (scalers, PCA, surprise std) on the **train split only**. Save the fitted objects (`scaler.pkl`, `pca.pkl`).
6. Write `splits.json`: boundaries plus the list of `sample_id`s per split. **Every model loads this file and never re-splits.**

```python
def assign_split(df, b1, b2, embargo=pd.Timedelta("1D")):
    start = df.cutoff - pd.Timedelta(minutes=180)
    end   = df.cutoff + pd.Timedelta(minutes=60)
    split = np.where(df.cutoff < b1, "train",
             np.where(df.cutoff < b2, "val", "test")).astype(object)
    for b in (b1, b2):
        crosses   = (start < b) & (end >= b)
        embargoed = (df.cutoff >= b) & (df.cutoff < b + embargo)
        split[crosses | embargoed] = "drop"
    return split
```

**Minimum size (rule of thumb):** roughly ≥ 80 event samples in the test split. If we have fewer, extend the date range before building models.

## 7. Target

- `r = ln(P_h / P_c)`, computed on **raw (unscaled)** gold prices.
- `y = 1` if `r > 0`, `y = 0` if `r ≤ 0`.
- Store `r` in `samples.parquet` (for error analysis by move size).
- **Ties (`r == 0`):** report their frequency in the data card.
  - Under 1%: keep the rule above.
  - 1% or more: drop tied samples from all splits, identically for every model, and document it.
- Report the class balance per split. The majority-class baseline is the minimum to beat.

## 8. Market features (X_market) and scaling

- **F = 12 per asset, in this order:** `log_ret_1, log_ret_3, log_ret_12, ma_ratio_12, ma_ratio_48, rsi_14, macd, macd_hist, vol_12, vol_48, hl_range, activity` (definitions in `feature_schema.json`). `activity` = traded minutes / 5, a volume proxy (the sources have no real volume).
- Indicators are computed on each asset's observed bars only, so closed-market gaps are skipped, not filled.
- Scaling: `StandardScaler` per asset and feature, **fit on observed bars of training windows only**, then clipped to ±10.
- **Raw aligned prices and returns** are kept separately in `raw_aligned_market.parquet`. Person 2 computes reaction signatures from these, not from scaled features.

## 9. Reaction signature (Person 2) — interface only

- Computed from `raw_close` + `bar_observed` (in the batch / `tensors.npz`) or `raw_aligned_market.parquet`, and `event_windows.parquet`.
- **Hand-off file:** `data/processed/reaction_features.npz` with arrays `X_reaction [S,36,5,7]`, `reaction_mask [S,36,5,7]`, `sample_id [S]`. The loader picks it up automatically; until it exists the loader returns zeros and an all-False mask.
- **Causal per time step:** the value at bar `t` uses only bars ≤ `t`. The completed 60-minute signature is never written back to earlier steps.
- Abnormal response is relative to the pre-event baseline (σ_pre from bars 0–23).
- Features that can't be measured yet (e.g. latency before any abnormal move; persistence/decay early in the window) have `reaction_mask = False` and value 0.
- Non-event samples: all zeros, mask all False.
- Exact formulas will be in `docs/reaction_signature.md` (Person 2).

## 10. Batch contract

The dataset loader returns this dictionary for **every** model. Models ignore the keys they don't need.

| Key | Shape | Dtype | Notes |
|---|---|---|---|
| `X_market` | `[B, 36, 5, F]` | float32 | Scaled features. |
| `bar_observed` | `[B, 36, 5]` | bool | False = filled or missing. |
| `X_event` | `[B, 36, E]` | float32 | E = 32 + 3 + K + 2. |
| `event_mask` | `[B, 36]` | bool | Causal (Section 4.2). |
| `X_reaction` | `[B, 36, 5, 7]` | float32 | From Person 2. |
| `reaction_mask` | `[B, 36, 5, 7]` | bool | From Person 2. |
| `X_macro` | `[B, 4]` | float32 | DFF, DGS2, DGS10, T10YIE: last FRED value dated before the cutoff's NY date, train-standardised. |
| `raw_close` | `[B, 36, 5]` | float32 | Unscaled closes, forward-filled ≤ 1 bar, NaN otherwise. For reaction signatures only. |
| `y` | `[B]` | float32 | 0.0 / 1.0. |
| `sample_id` | `[B]` | str | Unique. |
| `event_id` | `[B]` | str | Anchor event id, `""` for non-events. |
| `is_event` | `[B]` | bool | |

Usage: `from src.data.dataset import make_loaders; train_dl, val_dl, test_dl = make_loaders(batch_size=64)`.

**Sample metadata** (`samples.parquet`): `sample_id, is_event, event_id, tau, cutoff, target_time, window_start, split, event_category, event_name, matched_event_id, match_level, match_days, gold_close_c, gold_close_h, r, y, first_event_bar, n_window_events, secondary_event_ids, idx` (`idx` = row in `tensors.npz`).

### Model output and prediction export
- Every neural model returns **one logit per sample**. Evaluation applies the sigmoid.
- The exported prediction file (one per model) has these columns:
  `sample_id, event_id, prediction_cutoff, target_timestamp, y_true, y_prob, y_pred, model_name`
- `y_pred = y_prob ≥ 0.5` for the main comparison. Any other threshold must be chosen on validation data only.

### Reporting
- Report ROC-AUC and macro F1 with **95% bootstrap confidence intervals** (1,000 resamples of the test set).
- Compare the proposed model against each baseline with a **paired bootstrap** on the metric difference (or McNemar's test for accuracy).
- One-hour gold direction is close to random, so an AUC around 0.55 is meaningful. Claim an improvement only where the confidence interval of the difference excludes 0.
- Report every metric on **all samples** and on the **event-only** subset.

## 11. Data decisions (answered by Person 1)

| # | Item | Answer |
|---|---|---|
| 1 | Sources, 2019-01-01 to 2025-12-31 | Gold XAU/USD, USD index, S&P 500 (SPX CFD), Brent crude: HistData.com 1-min. Bonds: Dukascopy US T-Bond CFD 1-min. |
| 2 | Coverage at release times | CFDs trade ~23 h/day; 08:30 ET bars are ≥ 95% observed for every asset (`reports/figures/eda/04_missing_by_hour.png`). |
| 3 | Bond instrument | Price (CFD), not yield. |
| 4 | Consensus source | Investing.com calendar export (actual / forecast / previous), 81% of events have a forecast. |
| 5 | Event counts per split | Final build v1: 1259 / 268 / 268 events and 3329 / 683 / 801 samples in train / val / test (`data/data_card.md` §5). |
| 6 | F, K, E | F = 12, K = 7, E = 44, M = 4. |
| 7 | Tie frequency | 0.19%, below 1 %: kept as y = 0. |
| 8 | Fallback frequency | Not needed: 5-min data available for all assets. |

## 12. Mandatory pipeline checks (`tests/test_data/`)

```python
# shapes
assert X_market.shape[1:] == (36, 5, F)

# no input after cutoff
assert (samples.bar_time_max <= samples.cutoff).all()

# events appear only from their own bar onward
for s in samples.itertuples():
    if s.is_event:
        assert not event_mask[s.idx, :s.first_event_bar].any()
    else:
        assert not event_mask[s.idx].any()

# chronological, non-overlapping splits
order = ["train", "val", "test"]
g = samples.groupby("split").cutoff.agg(["min", "max"]).reindex(order)
assert (g["max"].values[:-1] < g["min"].values[1:]).all()

# disjoint ids
assert set(train_ids).isdisjoint(val_ids) and set(val_ids).isdisjoint(test_ids)

# preprocessing fit on train only
assert scaler_fit_ids <= set(train_ids) and pca_fit_ids <= set(train_ids)

# labels consistent with raw prices
assert ((samples.r > 0) == (samples.y == 1)).all()
```

## 13. Changelog

| Version | Date | Change | By |
|---|---|---|---|
| v1 | 2026-12-04 | Initial draft | P2 |
| v2 | 2026-12-04 | Final sources and dimensions; event visibility rule; `X_macro`, `raw_close`, `event_id` keys; reaction hand-off file; Oil = Brent | P1 |

**Revision additions (main dataset, schema and splits unchanged):** optional `make_loaders` arguments `variant`, `label`, `macro`,
`mask_assets`; see README "Revision experiments" and `configs/experiments.json`.

## 14. Deliverable files (Person 1)

`data/processed/`: `market_features.parquet`, `raw_aligned_market.parquet`, `events.parquet`, `event_embeddings.npy`, `event_windows.parquet`, `samples.parquet`, `splits.json`, `feature_schema.json`, `scaler.pkl`, `pca.pkl`
`data/data_card.md`: sources, date range, preprocessing decisions, open-item answers, limitations.
