# Market Reaction Signature

Run `.venv/Scripts/python.exe -m src.reaction.signature` from the repository root.
The generator consumes raw closes and observation flags shaped [S, 36, 5] and
one event flag per sample. Asset order is Gold, USD, Bonds, Equities, Oil.
It writes `data/processed/reaction_features.npz` with `X_reaction` (float32)
and `reaction_mask` (bool), both [4813, 36, 5, 7], and the original
`sample_id` strings [4813] in tensor order.

## Timing and baseline

Bars 0–23 end at or before the anchor grid time. Bar 24 closes five minutes
later and contains the release. The generator validates the anchor against
the event-window metadata. An earlier event can set `first_event_bar` before
bar 24. Let k = t − 23 for reaction bar t, so k counts elapsed five-minute
bars from the anchor grid time.

For each event sample and asset, let P_ref be the last observed pre-event
close and r_k = ln(P_k / P_ref). Estimate baseline volatility σ_pre as the
sample standard deviation (ddof = 1) of observed adjacent five-minute log
returns within bars 0–23. Set s = max(σ_pre, 10⁻⁶). An observed displacement
is abnormal when |r_k| ≥ 3s.

## Features in archive order

| Feature | Formula and availability |
|---|---|
| Reaction latency | L / 12, where L is the first observed abnormal bar. Available starting at detection. |
| Reaction direction | sign(r_k), yielding −1, 0, or +1. |
| Reaction magnitude | min(|r_k| / s, 10). |
| Volatility change | clip(ln(max(σ_post,k, 10⁻⁶) / s), −10, 10). σ_post,k is the sample standard deviation of adjacent observed returns ending from bar 24 through t, including the move from 23 to 24 when observed. Requires two such returns. |
| Time to peak | K / 12, where K is the earliest bar attaining the maximum observed absolute response through k. Available starting at detection. |
| Persistence | C_k / 12, where C_k is the consecutive run of observed abnormal bars ending at k with the same sign. A gap, sign reversal, or subthreshold move ends the run. A reversal starts a new run and a subthreshold move has zero run length. Available after the detection bar. |
| Decay | 1 − |r_k| / |r_K|, using the peak through k. Available after detection and when k > K. A new peak resets availability on that bar. |

## Masks and limitations

A close must be marked observed, finite, and positive. Filled prices are
ignored, and volatility excludes returns across gaps. A baseline with fewer
than two valid adjacent returns leaves all features for the asset unavailable.
A flat baseline uses the volatility floor. Missing reaction bars have false
masks for every feature. All unavailable values are zero, including the
entire pre-event period and every non-event sample.

Each reaction row uses only the pre-event baseline and observations through
that bar. A gap can delay the first detected move, hide the true peak, or
interrupt an otherwise continuous response. A stale pre-event reference
can span a missing bar. The threshold and clipping are fixed heuristics.
Other events and market moves in the window can contribute to the observed
displacement, and bar-level timing gives five-minute resolution.
