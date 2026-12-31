"""Checks for the revision experiment code. No training runs beyond a single batch."""
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score, roc_auc_score

from src.data.dataset import PROC

pytestmark = pytest.mark.skipif(not (PROC / "macro_pit.npz").exists(), reason="dataset not built")

from src.experiments.backtest import trades  # noqa: E402
from src.experiments.models import NEW, RCDGNNX  # noqa: E402
from src.experiments.registry import specs  # noqa: E402
from src.experiments.run import RC, build, load, norm_adj, rolling_graph, tensors  # noqa: E402
from src.experiments.stats import cluster_weights, holm, samples, wauc, wf1  # noqa: E402
from src.models import RCDGNN, RCDGNNConfig  # noqa: E402

S = {(s["exp"], s["name"]): s for s in specs()}
MAIN = S[("main", "rc_dgnn")]
HP = {"lr": 1e-3, "dropout": 0.2}


@pytest.fixture(scope="module")
def small():
    a = {k: v[:16] for k, v in load(MAIN)["val"][0].items()}
    return a, tensors(a, MAIN)


def test_extended_model_equals_original(small):
    cfg = RCDGNNConfig.regularized(**RC, dropout=0.2)
    p, q = RCDGNN(cfg).eval(), RCDGNNX(cfg).eval()
    q.load_state_dict(p.state_dict(), strict=False)
    with torch.no_grad():
        assert torch.equal(p(small[1]), q(small[1]))


@pytest.mark.parametrize("name", list(NEW))
def test_new_baselines_use_reactions_and_train(small, name):
    torch.manual_seed(0)
    m, b = NEW[name](36, 0.0), small[1]
    z = m(b); z.sum().backward()
    assert z.shape == (16,) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval()
    with torch.no_grad():
        c = m({**b, "X_reaction": b["X_reaction"] + 1.0})
        assert not torch.allclose(m(b), c)                       # same information set as RC-DGNN


def test_switches_change_only_what_they_claim(small):
    a, b = small
    torch.manual_seed(0)
    edge_only = build(S[("architecture", "reaction_edges_only")], HP, a).eval()
    fixed = build(S[("architecture", "fixed_correlation_graph")], HP, a).eval()
    c = {**b, "X_reaction": b["X_reaction"] * 3 + 1}
    with torch.no_grad():
        (_, g0), (_, g1) = edge_only(b, return_graph=True), edge_only(c, return_graph=True)
        assert not torch.allclose(g0, g1)
        assert torch.allclose(fixed(b, return_graph=True)[1], fixed(c, return_graph=True)[1])
    one = {**S[("feature", "without_decay")]}
    m = load(one)["val"][0]["reaction_mask"]
    assert not m[..., 6].any() and m[..., 2].any()


def test_graphs_are_normalised_and_causal(small):
    assert np.allclose(norm_adj(np.random.default_rng(0).random((5, 5))).sum(1), 1)
    a = {k: v.copy() for k, v in small[0].items()}
    g = rolling_graph(a); a["X_market"][:, 30:] = 9
    assert np.allclose(g.sum(-1), 1, atol=1e-5) and np.array_equal(g[:, :30], rolling_graph(a)[:, :30])


def test_reaction_rules_default_unchanged():
    from src.reaction.signature import generate_reaction_signatures
    t, r = np.load(PROC / "tensors.npz"), np.load(PROC / "reaction_features.npz")
    ev = pd.read_parquet(PROC / "samples.parquet").is_event.to_numpy()[:200]
    x, m = generate_reaction_signatures(t["raw_close"][:200], t["bar_observed"][:200], ev)
    assert np.array_equal(x, r["X_reaction"][:200]) and np.array_equal(m, r["reaction_mask"][:200])
    n = [generate_reaction_signatures(t["raw_close"][:200], t["bar_observed"][:200], ev, k)[1][..., 0].sum() for k in ("2sigma", "3sigma", "4sigma")]
    assert n[0] > n[1] > n[2]


def test_weighted_metrics_and_holm():
    g = np.random.default_rng(1)
    y, p, w = g.integers(0, 2, 300), np.round(g.random(300), 1), g.integers(0, 4, 300).astype(float)
    assert wauc(y, p, w[None])[0] == pytest.approx(roc_auc_score(y, p, sample_weight=w))
    assert wf1(y, p, w[None])[0] == pytest.approx(f1_score(y, p >= 0.5, average="macro", sample_weight=w))
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_bootstrap_keeps_days_together():
    ids = samples().index[:200]
    W, d = cluster_weights(ids, b=5), samples().loc[ids].day.to_numpy()
    assert all(len(set(W[0][d == x])) == 1 for x in set(d))


def test_backtest_trades_do_not_overlap():
    s = samples()[samples().split == "val"]
    g = pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=["Gold_open", "Gold_close"])
    t = trades(np.ones(len(s)), s, g)
    last, n = pd.Timestamp(0, tz="UTC"), 0
    for c, h in zip(s.cutoff, s.target_time):
        if c >= last and np.isfinite(g.Gold_open.get(c + pd.Timedelta(minutes=5), np.nan)):
            last, n = h, n + 1
    assert len(t) == n < len(s)


@pytest.mark.parametrize("share", [0.25, 0.75])
def test_self_loop_share(small, share):
    a, b = small
    base = build(MAIN, HP, a).eval()
    m = build(S[("self_loop", f"self_loop_{share:.2f}")], HP, a).eval()
    m.load_state_dict(base.state_dict())
    with torch.no_grad():
        g0, g = base(b, return_graph=True)[1], m(b, return_graph=True)[1]
    eye = torch.eye(5)
    assert torch.allclose(g.sum(-1), torch.ones_like(g.sum(-1)), atol=1e-5)
    assert (g.diagonal(dim1=-2, dim2=-1) >= share - 1e-6).all()
    assert torch.allclose((g - share * eye) / (1 - share), 2 * g0 - eye, atol=1e-5)   # same learned part


def test_overlap_flags_match_direct_count():
    from src.experiments.extras import overlap_flags
    s, f = samples(), overlap_flags()
    t = pd.read_parquet(PROC / "events.parquet").timestamp_utc
    five = pd.Timedelta("5min")
    for i in np.random.default_rng(0).choice(len(s), 150, replace=False):
        r, g = s.iloc[i], f.iloc[i]
        inside = lambda lo, hi: int(((t >= lo) & (t < hi)).sum())
        assert g.same_bar == inside(r.tau, r.tau + five) - int(r.is_event)
        assert g.later == inside(r.tau + five, r.cutoff) and g.target == inside(r.cutoff, r.target_time)
        assert g.same_bar + g.later + g.earlier + int(r.is_event) == r.n_window_events   # agrees with the dataset build
    assert (f.min(numeric_only=True) >= 0).all() and not f.single_event[~s.is_event].any()
