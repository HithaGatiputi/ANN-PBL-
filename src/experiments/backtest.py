"""Economic check on the main test split. Usage:  python -m src.experiments.backtest

The price files hold bid quotes only, so spread and slippage cannot be estimated from the data. Results are
gross, with the break-even cost per round trip and a sensitivity to assumed costs. No profitability claim.
Entry: first price after the cutoff (open of the next 5-minute bar); exit: close at the 60-minute target.
A trade is skipped while the previous one is open. Position size: 1 unit of notional, no leverage, no financing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.dataset import PROC, ROOT
from src.experiments.run import load
from src.experiments.stats import md, prob, runs, samples
from src.experiments.registry import specs

BAR = pd.Timedelta(minutes=5)
COSTS = [0, 1, 2, 3, 5]


def trades(pos, s, g):
    """Non-overlapping trades: DataFrame with day and gross return."""
    entry, exit_ = g.Gold_open.reindex(s.cutoff + BAR).to_numpy(), g.Gold_close.reindex(s.target_time).to_numpy()
    r, free, out = np.log(exit_ / entry), pd.Timestamp(0, tz="UTC"), []
    for p, x, c, h, d in zip(pos, r, s.cutoff, s.target_time, s.day):
        if p != 0 and np.isfinite(x) and c >= free:
            out.append((d, p * x)); free = h
    return pd.DataFrame(out, columns=["day", "r"])


def perf(t, days, cost=0.0):
    r = t.r - cost * 1e-4
    d = r.groupby(t.day).sum().reindex(days, fill_value=0.0)
    eq = d.cumsum(); dd = (eq - np.maximum(eq.cummax(), 0)).min()
    down = np.sqrt((np.minimum(d, 0) ** 2).mean())
    ann = np.sqrt(252)
    return {"Trades": len(t), "Cum. return": f"{d.sum():+.1%}", "Annualised": f"{d.mean() * 252:+.1%}", "Sharpe": f"{d.mean() / d.std() * ann:.2f}" if d.std() else "-",
            "Sortino": f"{d.mean() / down * ann:.2f}" if down else "-", "Max drawdown": f"{dd:.1%}", "Turnover/yr": f"{2 * len(t) / len(days) * 252:.0f}x",
            "Win rate": f"{(r > 0).mean():.1%}", "Profit factor": f"{r[r > 0].sum() / -r[r < 0].sum():.2f}", "Break-even cost (bp)": f"{t.r.mean() * 1e4:.2f}"}


def main():
    g = pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=["Gold_open", "Gold_close"])
    ref = runs("main", "rc_dgnn")
    S = {k: samples().loc[ref[f"{k}_id"]] for k in ("val", "test")}
    assert all(s.cutoff.is_monotonic_increasing for s in S.values())
    te, days = S["test"], None
    ny = g.index.tz_convert("America/New_York")
    inside = (g.index >= te.cutoff.min()) & (g.index <= te.target_time.max()) & (ny.dayofweek < 5) & g.Gold_close.notna()
    days = sorted(set(ny[inside].date.astype(str)))
    rows, sens, raw = [], [], {}

    def add(name, pos, note="-"):
        t = trades(pos, te, g); raw[name] = t
        rows.append({"Strategy": name, "Band": note, **perf(t, days)})
        sens.append({"Strategy": name, **{f"{c} bp": f"{(t.r - c * 1e-4).sum():+.1%}" for c in COSTS}})

    for m in ("rc_dgnn", "xgboost", "market_lstm"):
        r = runs("main", m)
        pv, pt = prob(r["val_z"]).mean(0) - 0.5, prob(r["test_z"]).mean(0) - 0.5
        # abstention band from validation only: highest mean gross return per day among four candidate bands
        cand = [np.quantile(np.abs(pv), q) if q else 0.0 for q in (0, 0.25, 0.5, 0.75)]
        band = cand[int(np.argmax([trades(np.sign(pv) * (np.abs(pv) >= c), S["val"], g).r.sum() for c in cand]))]
        add(f"{m} (validation band)", np.sign(pt) * (np.abs(pt) >= band), f"±{band:.3f}")
    a = load(next(s for s in specs() if s["exp"] == "main" and s["name"] == "rc_dgnn"))["test"][0]["raw_close"][:, :, 0]
    add("persistence (last 60 min)", np.sign(np.nan_to_num(np.log(a[:, -1] / a[:, 23]))))
    add("momentum (last 175 min)", np.sign(np.nan_to_num(np.log(a[:, -1] / pd.DataFrame(a).bfill(axis=1).to_numpy()[:, 0]))))
    add("always long in the same hours", np.ones(len(te)))
    c = g.Gold_close[inside]
    d = np.log(c.groupby(ny[inside].date.astype(str)).last()).diff().fillna(0)
    eq = d.cumsum()
    rows.append({"Strategy": "buy and hold gold", "Band": "-", "Trades": 1, "Cum. return": f"{d.sum():+.1%}", "Annualised": f"{d.mean() * 252:+.1%}", "Sharpe": f"{d.mean() / d.std() * np.sqrt(252):.2f}",
                 "Sortino": f"{d.mean() / np.sqrt((np.minimum(d, 0) ** 2).mean()) * np.sqrt(252):.2f}", "Max drawdown": f"{(eq - eq.cummax()).min():.1%}", "Turnover/yr": "~0x", "Win rate": "-", "Profit factor": "-", "Break-even cost (bp)": "-"})
    rng, t = np.random.default_rng(0), raw["rc_dgnn (validation band)"]
    x = t.r.groupby(t.day).sum().reindex(days, fill_value=0.0).to_numpy()
    b = x[rng.integers(0, len(x), (5000, len(x)))].sum(1)
    out = ROOT / "reports" / "tables" / "experiments" / "backtest.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(["# Economic check (gross, main test period)", __doc__.split("\n\n")[1].strip(), f"Log returns, {len(days)} trading days.", md(rows),
        f"RC-DGNN cumulative gross return, 95% bootstrap interval over trading days: [{np.percentile(b, 2.5):+.1%}, {np.percentile(b, 97.5):+.1%}].",
        "## Cumulative return under assumed round-trip costs", "The cost levels are assumptions, not estimates from our data.", md(sens)]) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
