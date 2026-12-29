"""Simulated fleets: events, scoring, and what each predictor is allowed to see."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
import fleet_study as fs  # noqa: E402
import fleet_world as fw  # noqa: E402

W = dict(fw.WORK, events=2.0, severity=0.004, ship_frac=0.5, horizon=365, train=274)


@pytest.fixture(scope="module")
def fleet():
    rng = np.random.default_rng(8)
    return fs.prepare(fw.simulate(W, rng))


def mission(d):
    return next(g for _, g in d.groupby(["ship", "mission"]) if g.ref.nunique() == 7)


def test_failures_add_up(fleet):
    assert (fleet.failures == fleet.ordinary + fleet.tagged).all()
    assert (fleet[fleet.events == 0].tagged == 0).all()


def test_event_losses_have_the_stated_mean(fleet):
    g = mission(fleet)
    n = np.random.default_rng(0).poisson(1.5, 40000)
    for w in (W, dict(W, spread=1.0), dict(W, reach=0.4)):
        m = fw.event_means(w, g, n, np.random.default_rng(1)).sum(axis=1).mean()
        assert m == pytest.approx(1.5 * 0.004 * w["reach"] * g.N.sum(), rel=0.03)


def test_truth_agrees_with_simulated_missions(fleet):
    g = mission(fleet)
    refs = [p for p in fw.REFS if p in set(g.ref)]
    T = fw.Truth(W, g, refs, 20000, np.random.default_rng(2))
    plan = np.array([4, 3, 6, 4, 1, 1, 1])
    rng, K = np.random.default_rng(3), 40000
    mu, _ = fw.realise(W, g, K, rng)
    n = rng.poisson(W["events"] * g.nights.iloc[0] / 365.0, K)
    agg = (g.ref.to_numpy()[:, None] == np.array(refs)[None, :]).astype(float)
    y = rng.poisson((mu + fw.event_means(W, g, n, rng)) @ agg)
    ok = np.all(y <= plan, axis=1)
    assert T.cover(plan) == pytest.approx(ok.mean(), abs=5 * np.sqrt(0.25 / K))
    for event in (True, False):
        x = ok[(n > 0) == event]
        assert T.cover(plan, event=event) == pytest.approx(x.mean(), abs=5 * np.sqrt(0.25 / len(x)))
    short = np.maximum(y - plan, 0).sum(axis=1)
    assert T.shortage(plan) == pytest.approx(short.mean(), abs=5 * short.std() / np.sqrt(K))


def test_no_leak_from_the_test_missions(fleet):
    new, train, test = fs.split(fleet, W, np.random.default_rng(4))
    assert not set(train.ship) & new
    assert (train.start + train.nights).max() <= W["train"] <= min(g.start.min() for _, _, g in test)
    assert new & {s for s, _, _ in test}


def test_record_faults(fleet):
    rng = np.random.default_rng(5)
    lost, moved = fs.spoil(fleet, "lost", 0.25, rng), fs.spoil(fleet, "swapped", 0.25, rng)
    n = fleet.failures.sum()
    assert 0.7 * n < lost.failures.sum() < 0.8 * n
    assert moved.failures.sum() == n and (moved.failures != fleet.failures).any()
    a, b = (d.groupby(["ship", "mission"]).failures.sum() for d in (moved, fleet))
    assert (a == b).all()
    assert np.allclose(fs.spoil(fleet, "hours", 0.1, rng).expected, 1.1 * fleet.expected)


def test_wide_spreads_only_double_the_persistent_effects():
    a, b = (fw.simulate(dict(W, persistent=k), np.random.default_rng(9)) for k in (1.0, 2.0))
    d = b._base - a._base
    assert d.groupby(a.sp).std().max() < 1e-12
    assert 0.35 < d.groupby(a.sp).first().std() < 0.7          # three effects of 0.3


def test_a_changing_rate_moves_once_and_for_every_ship_of_a_maker():
    d = fw.simulate(dict(fw.WORLD, change=0.6, ship_frac=0.5, horizon=365, train=274), np.random.default_rng(10))
    d["rest"] = (d._base - (fw.PAR["weibull_shape"] - 1) * d.log_age).round(9)
    values = d.groupby(["sp", "maker"]).rest.nunique()
    assert values.max() == 2
    s = d.sort_values("start").groupby(["maker", "sp"]).rest.agg(["first", "last"])
    jump = (s["last"] - s["first"])[lambda x: x != 0].round(6)
    assert (jump.groupby("maker").nunique() == 1).all() and jump.abs().max() > 0.05
