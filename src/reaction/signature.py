"""Generate the reaction feature archive with python -m src.reaction.signature."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import PROC

PRE_BARS = 24
POST_BARS = 12
ASSETS = 5
MIN_SCALE = 1e-6
CLIP = 10.0
FEATURES = (
    "latency", "direction", "magnitude", "volatility_change",
    "time_to_peak", "persistence", "decay",
)


def generate_reaction_signatures(
    raw_close: np.ndarray, bar_observed: np.ndarray, is_event: np.ndarray, rule: str = "3sigma"
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 values and a bool mask, both shaped [S, 36, 5, 7].

    For each event asset, use the latest observed pre-event log close as the
    reference. Estimate pre-event volatility as the sample standard deviation
    of at least two adjacent observed pre-event log returns. Let s be that
    volatility floored at MIN_SCALE, r the current log close minus the reference,
    and k the number of five-minute bars elapsed since the anchor.

    In FEATURES order, emit first k with |r| >= 3*s divided by 12, sign(r),
    min(|r|/s, 10), clipped log(floored post-volatility / s), earliest k of
    the largest |r| so far divided by 12, consecutive same-sign abnormal
    bars divided by 12, and 1 - |r| / peak so far. Post-volatility uses at
    least two adjacent observed returns ending after the anchor through k.
    Latency and peak time require a detection. Persistence and decay also
    require a later observation, relative to detection and peak respectively.
    Missing closes break the persistence streak. Unavailable, pre-event and
    non-event entries are zero with a false mask.
    """
    if raw_close.ndim != 3 or raw_close.shape[1:] != (PRE_BARS + POST_BARS, ASSETS):
        raise ValueError("raw_close must have shape [S, 36, 5]")
    if bar_observed.shape != raw_close.shape or bar_observed.dtype != np.bool_:
        raise ValueError("bar_observed must be boolean and match raw_close")
    if is_event.shape != (len(raw_close),) or is_event.dtype != np.bool_:
        raise ValueError("is_event must be boolean with shape [S]")

    shape = (*raw_close.shape, len(FEATURES))
    values = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    for sample in np.flatnonzero(is_event):
        for asset in range(ASSETS):
            prices = raw_close[sample, :, asset].astype(np.float64)
            observed = bar_observed[sample, :, asset] & np.isfinite(prices) & (prices > 0)
            log_prices = np.full(prices.shape, np.nan)
            np.log(prices, out=log_prices, where=observed)
            _fill_asset(log_prices, values[sample, :, asset], mask[sample, :, asset], rule)
    return values, mask


def abnormal_threshold(pre_returns: np.ndarray, scale: float, rule: str = "3sigma") -> float:
    """Abnormality threshold from pre-event 5-minute returns only: '<k>sigma', 'p95', 'p99' or 'mad3'."""
    if rule.endswith("sigma"):
        return float(rule[:-5]) * scale
    if rule in ("p95", "p99"):
        return max(float(np.percentile(np.abs(pre_returns), int(rule[1:]))), MIN_SCALE)
    if rule == "mad3":
        mad = np.median(np.abs(pre_returns - np.median(pre_returns)))
        return max(3 * 1.4826 * float(mad), MIN_SCALE)
    raise ValueError(f"Unknown threshold rule: {rule}")


def _fill_asset(log_prices: np.ndarray, values: np.ndarray, mask: np.ndarray, rule: str = "3sigma") -> None:
    pre = log_prices[:PRE_BARS]
    pre_returns = np.diff(pre)
    pre_returns = pre_returns[np.isfinite(pre_returns)]
    if pre_returns.size < 2:
        return

    scale = max(pre_returns.std(ddof=1), MIN_SCALE)
    reference = pre[np.isfinite(pre)][-1]
    threshold = abnormal_threshold(pre_returns, scale, rule)
    post_returns = []
    latency = peak_bar = streak = 0
    peak = streak_sign = 0.0

    for t in range(PRE_BARS, len(log_prices)):
        if not np.isfinite(log_prices[t]):
            streak = 0
            continue

        elapsed = t - PRE_BARS + 1
        response = log_prices[t] - reference
        magnitude = abs(response)
        direction = np.sign(response)
        values[t, 1:3] = direction, min(magnitude / scale, CLIP)
        mask[t, 1:3] = True

        if np.isfinite(log_prices[t - 1]):
            post_returns.append(log_prices[t] - log_prices[t - 1])
        if len(post_returns) >= 2:
            post_scale = max(np.std(post_returns, ddof=1), MIN_SCALE)
            values[t, 3] = np.clip(np.log(post_scale / scale), -CLIP, CLIP)
            mask[t, 3] = True

        if magnitude >= threshold:
            if latency == 0:
                latency = elapsed
            streak = streak + 1 if direction == streak_sign else 1
            streak_sign = direction
        else:
            streak = 0

        if latency:
            if magnitude > peak:
                peak, peak_bar = magnitude, elapsed
            values[t, 0] = latency / POST_BARS
            values[t, 4] = peak_bar / POST_BARS
            mask[t, [0, 4]] = True
            if elapsed > latency:
                values[t, 5] = streak / POST_BARS
                mask[t, 5] = True
            if elapsed > peak_bar:
                values[t, 6] = 1 - magnitude / peak
                mask[t, 6] = True


def save_reaction_signatures(proc_dir: Path = PROC) -> Path:
    """Read the processed dataset, validate sample and anchor alignment, and save."""
    with np.load(proc_dir / "tensors.npz", allow_pickle=False) as tensors:
        ids = tensors["sample_id"]
        raw_close = tensors["raw_close"]
        bar_observed = tensors["bar_observed"]

    samples = pd.read_parquet(
        proc_dir / "samples.parquet", columns=["sample_id", "is_event", "event_id"]
    ).set_index("sample_id")
    if (
        ids.dtype.kind != "U" or ids.shape != (len(raw_close),)
        or not samples.index.is_unique
        or not samples.index.equals(pd.Index(ids, dtype=samples.index.dtype))
    ):
        raise ValueError("Tensor and metadata sample IDs must match in loader order")
    is_event = samples["is_event"].to_numpy()

    windows = pd.read_parquet(proc_dir / "event_windows.parquet")
    anchors = windows.loc[windows["role"].eq("anchor")].set_index(
        "sample_id"
    )
    event_ids = samples.loc[samples["is_event"], "event_id"]
    if (
        not anchors.index.is_unique
        or len(anchors) != len(event_ids)
        or not event_ids.index.isin(anchors.index).all()
        or not np.array_equal(anchors.loc[event_ids.index, "event_id"], event_ids)
        or not anchors["first_bar"].eq(PRE_BARS).all()
    ):
        raise ValueError("Each event sample must have its metadata anchor at bar 24")

    values, mask = generate_reaction_signatures(raw_close, bar_observed, is_event)
    output = proc_dir / "reaction_features.npz"
    np.savez_compressed(output, X_reaction=values, reaction_mask=mask, sample_id=ids)
    return output


if __name__ == "__main__":
    print(save_reaction_signatures())
