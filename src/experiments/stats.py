"""Metrics, cluster bootstrap and Holm correction shared by the analysis scripts."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef

from src.data.dataset import PROC
from src.experiments.run import OUT, auc

B = 2000


@lru_cache(maxsize=None)
def samples():
    s = pd.read_parquet(PROC / "samples.parquet").set_index("sample_id")
    s["day"] = s.cutoff.dt.tz_convert("America/New_York").dt.date.astype(str)
    return s


@lru_cache(maxsize=None)
def runs(exp, name):
    """Logits of every finished seed: dict with val_z/test_z [seeds, n], labels, ids, infos."""
    f = sorted((OUT / exp / name).glob("s*.npz"))
    if not f:
        raise FileNotFoundError(f"{exp}/{name}")
    r = [np.load(x) for x in f]
    o = {k: np.stack([x[k] for x in r]) for k in ("val_z", "test_z")}
    o.update({k: r[0][k] for k in ("val_y", "test_y", "val_id", "test_id")})
    o["info"] = [json.loads(x.with_suffix(".json").read_text()) for x in f]
    return o


def ece(y, p, bins=10, adaptive=False):
    e = np.quantile(p, np.linspace(0, 1, bins + 1)) if adaptive else np.linspace(0, 1, bins + 1)
    k = np.clip(np.searchsorted(e, p, side="right") - 1, 0, bins - 1)
    return float(sum((k == i).mean() * abs(y[k == i].mean() - p[k == i].mean()) for i in range(bins) if (k == i).any()))


def scores(y, p):
    y, h, q = np.asarray(y).astype(int), p >= 0.5, np.clip(p, 1e-6, 1 - 1e-6)
    const = np.ptp(p) == 0
    return {"AUC": 0.5 if const else auc(y, p), "PR-AUC": average_precision_score(y, p),
            "Macro F1": f1_score(y, h, average="macro", zero_division=0), "Bal. acc.": balanced_accuracy_score(y, h),
            "Brier": float(np.mean((p - y) ** 2)), "ECE": ece(y, p), "MCC": matthews_corrcoef(y, h),
            "NLL": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))}


def cluster_weights(ids, by="day", block=5, b=B, seed=0):
    """[b, n] resampling counts. 'day': whole trading days. 'block': runs of consecutive sampled days."""
    rng, day = np.random.default_rng(seed), samples().loc[list(ids)].day.to_numpy()
    u, k = np.unique(day, return_inverse=True)
    m = len(u)
    if by == "day":
        c = rng.multinomial(m, np.full(m, 1 / m), size=b)
    else:
        st = rng.integers(0, m, size=(b, int(np.ceil(m / block))))
        pick = ((st[:, :, None] + np.arange(block)) % m).reshape(b, -1)[:, :m]
        c = np.stack([np.bincount(x, minlength=m) for x in pick])
    return c[:, k].astype(np.float64)


def wauc(y, p, W):
    """Weighted ROC-AUC per row of W, with ties counted half."""
    o = np.argsort(p, kind="stable")
    st = np.flatnonzero(np.r_[True, np.diff(p[o]) != 0])
    yy = np.asarray(y)[o] > 0.5
    pos, neg = np.add.reduceat(W[:, o] * yy, st, 1), np.add.reduceat(W[:, o] * ~yy, st, 1)
    return (pos * (np.cumsum(neg, 1) - neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def wbrier(y, p, W):
    return (W @ (p - y) ** 2) / W.sum(1)


def wf1(y, p, W):
    y, h = np.asarray(y) > 0.5, p >= 0.5
    f = lambda a, c: 2 * (W @ (a & c)) / np.maximum(W @ a.astype(float) + W @ c.astype(float), 1e-9)
    return (f(y, h) + f(~y, ~h)) / 2


BOOT = {"AUC": wauc, "Macro F1": wf1, "Brier": wbrier}


def boot(metric, y, P, W):
    """Bootstrap distribution of the seed-averaged metric. P is [seeds, n]."""
    return np.mean([BOOT[metric](y, p, W) for p in P], 0)


def point(metric, y, P):
    return float(boot(metric, y, P, np.ones((1, len(y))))[0])


def ci(d):
    return tuple(np.nanpercentile(d, [2.5, 97.5]))


def pval(d):
    d = d[np.isfinite(d)]
    return min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))


def holm(p):
    p, o = np.asarray(p, float), np.argsort(p)
    adj = np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p)); out[o] = np.minimum(adj, 1)
    return out


def prob(z):
    return expit(z[..., 0] if z.ndim == 3 else z)


def md(rows, cols=None):
    d = pd.DataFrame(rows)
    d = d[cols] if cols else d
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in d.to_numpy()])
