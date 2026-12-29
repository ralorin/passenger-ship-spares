import os
import sys

import numpy as np
import pandas as pd
import pytest

from jointspares.hierarchical import CountModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))


def records(seed=1, ships=12, refs=5, missions=12, tau=0.3, omega=0.3, phi=8.0):
    rng = np.random.default_rng(seed)
    b = np.log([2e-5, 4e-5, 1e-5, 8e-5, 3e-5])[:refs]
    u, w = rng.normal(0, tau, ships), rng.normal(0, omega, (ships, refs))
    rows = []
    for s in range(ships):
        for t in range(missions):
            x = rng.normal()
            for r in range(refs):
                h = 2e4 * rng.uniform(0.5, 2)
                mu = h * np.exp(b[r] + 0.2 * x + u[s] + w[s, r]) * rng.gamma(phi) / phi
                rows.append(dict(ship=s, sr=f"{s}:{r}", ref=r, x=x, hours=h, failures=rng.poisson(mu)))
    d = pd.DataFrame(rows)
    for r in range(1, refs):
        d[f"ref={r}"] = (d.ref == r).astype(float)
    return d, ["x"] + [f"ref={r}" for r in range(1, refs)]


def test_criterion_matches_the_earlier_implementation():
    import hglmm
    d, fixed = records()
    old = hglmm.Fit(hglmm.Design(d, fixed, ["ship", "sr"]))
    new = CountModel(d, fixed, ["ship", "sr"], coef_sd=5.0)
    for th in ([-1.0, -1.0, 2.0], [-3.0, -0.5, 0.5], [-5.5, -5.5, 6.0]):
        a, z, _ = old.laplace(np.array(th))
        b, z2, _ = new.criterion(np.array(th))
        assert a == pytest.approx(b, abs=1e-6)
        assert np.allclose(z, z2, atol=1e-6)


def test_score_and_information_by_differences():
    from jointspares.hierarchical import _terms
    y, eta = np.array([0.0, 3.0, 11.0]), np.array([-1.0, 1.2, 2.0])
    for phi in (None, 0.7, 30.0):
        f = lambda e: _terms(y, e, phi)[0]
        g = (f(eta + 1e-5) - f(eta - 1e-5)) / 2e-5
        h = -(f(eta + 1e-3) - 2 * f(eta) + f(eta - 1e-3)) / 1e-6
        _, g1, h1 = _terms(y, eta, phi)
        assert np.allclose(g, g1, atol=1e-6) and np.allclose(h, h1, atol=1e-4)


def test_intervals_cover_and_unseen_levels_are_wider():
    d, fixed = records(seed=3)
    m = CountModel(d, fixed, ["ship", "sr"]).fit()
    assert m.grad < 0.05
    rng = np.random.default_rng(0)
    D = m.draws(3000, rng)
    assert m.ess > 15
    lo, hi = np.quantile(D[0][:, 1], [0.005, 0.995])
    assert lo < 0.2 < hi
    new = d.iloc[:5].copy()
    old = np.log(m.rates(new, D, rng, spread=False)).std(axis=0)
    new["ship"], new["sr"] = 99, "99:0"
    assert (np.log(m.rates(new, D, rng, spread=False)).std(axis=0) > 1.3 * old).all()


def test_poisson_without_effects_is_the_glm():
    d, fixed = records(tau=0, omega=0, phi=1e6)
    m = CountModel(d, fixed, [], family="poisson").fit()
    mu = np.exp(m.eta(m.z))
    assert mu.sum() == pytest.approx(d.failures.sum(), rel=1e-6)       # score of the flat intercept


def test_item_without_failures_gets_a_sane_tail():
    d, _ = records(seed=5)
    d.loc[d.ref == 2, "failures"] = 0
    m = CountModel(d, ["x"], ["ref", "ship", "sr"]).fit()
    rng = np.random.default_rng(1)
    new = d[(d.ref == 2) & (d.ship == 0)].iloc[:1]
    mu = m.rates(new, m.draws(4000, rng), rng)
    seen = float(d.hours[d.ref == 2].sum() / new.hours.iloc[0])
    assert np.quantile(mu, 0.999) < 20 / seen + 1.0


def test_nested_levels_give_the_same_hessian():
    rng = np.random.default_rng(5)
    d = pd.DataFrame(dict(ship=rng.integers(0, 6, 400), ref=rng.integers(0, 4, 400), x=rng.normal(size=400)))
    d["sp"] = d.ship * 10 + d.ref
    d["hours"], d["failures"] = 1.0, rng.poisson(1.5, 400)
    m = CountModel(d, ["x"], ["ref", "ship", "sp"])
    assert m.up is not None
    w, prec = rng.uniform(0.2, 1, 400), m._prec(np.array([0.3, 0.5, 0.4]))
    fast = m._hess(w, prec)
    m.up = None
    for a, b in zip(fast, m._hess(w, prec)):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("family", ["nb", "poisson"])
@pytest.mark.parametrize("random", [["ship", "ref", "sp"], ["sp"], []])
def test_gradient_of_the_criterion(family, random):
    if family == "poisson" and not random:
        pytest.skip("nothing to differentiate")
    rng = np.random.default_rng(6)
    d = pd.DataFrame(dict(ship=np.repeat(np.arange(8), 60), ref=rng.integers(0, 4, 480), x=rng.normal(size=480)))
    d["sp"], d["hours"] = d.ship * 10 + d.ref, rng.uniform(0.5, 2, 480)
    d["failures"] = rng.poisson(d.hours * np.exp(0.3 * d.x + rng.normal(0, 0.4, 8)[d.ship]))
    m = CountModel(d, ["x"], random, family=family)
    for th in (np.r_[np.full(m.k, -0.7), np.full(m.nt - m.k, 1.0)], np.r_[np.full(m.k, -2.0), np.full(m.nt - m.k, 3.0)]):
        _, z, H = m.criterion(th)
        num = [(m.criterion(th + e, z)[0] - m.criterion(th - e, z)[0]) / 2e-4 for e in 1e-4 * np.eye(m.nt)]
        np.testing.assert_allclose(m.gradient(th, z, H), num, atol=2e-5)


def test_every_start_reaches_the_same_maximum():
    d, fixed = records(seed=6)
    m = CountModel(d, fixed, ["ship", "sr"])
    top = m.fit(prior=False).loglik
    for s in ([-3.0, -3.0, 2.0], [2.9, 2.9, -5.9], [-5.9, 2.9, 11.9]):
        m.fit(prior=False, starts=[np.array(s)])
        assert m.grad < 1e-2
        assert m.loglik == pytest.approx(top, abs=1e-5)


def test_a_failed_fit_is_not_returned(monkeypatch):
    d, fixed = records(seed=6)
    m = CountModel(d, fixed, ["ship", "sr"])
    monkeypatch.setattr(CountModel, "_newton", lambda *a: None)
    with pytest.raises(RuntimeError):
        m.fit()
