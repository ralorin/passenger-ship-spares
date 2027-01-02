import itertools
import math
import os
import sys

import numpy as np
import pytest
from scipy.special import gammaincinv, ndtr
from scipy.stats import nbinom

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
from dependence_value import rate_variance  # noqa: E402
from jointspares.laws import negative_binomial, poisson_lognormal  # noqa: E402
import limits  # noqa: E402
import machines  # noqa: E402
import stores  # noqa: E402
from record_check import SHARES, at_cover, gamma_problem, lognormal_problem, posterior, predictive, rate_grid, scores  # noqa: E402
from scenario_check import scenario_plan  # noqa: E402


def test_rate_variance_without_spread_is_that_of_a_count():
    assert rate_variance(2.0, 1e-4, 10) == pytest.approx((0.05, 0.05), rel=1e-5)


@pytest.mark.parametrize("lam, sigma", [(0.3, 0.6), (3.0, 0.6), (3.0, 1.2), (60.0, 0.9)])
def test_rate_variance_against_simulation(lam, sigma):
    """Failures over exposure, and the likelihood slope whose variance is the information."""
    rng, T = np.random.default_rng(4), 200000
    y = rng.poisson(lam * np.exp(sigma * rng.standard_normal(T) - sigma ** 2 / 2))
    efficient = rate_variance(lam, sigma, T)[0]
    crude = (1 / lam + np.expm1(sigma ** 2)) / T
    assert y.var() / lam ** 2 / T == pytest.approx(crude, rel=0.1)
    assert 1 / lam / T < efficient < crude
    x = np.linspace(-8, 8, 1601)
    mu = lam * np.exp(sigma * x - sigma ** 2 / 2)
    k, n = np.unique(y, return_counts=True)
    logp = k[:, None] * np.log(mu) - mu - x ** 2 / 2
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    slope = k - (p @ mu) / p.sum(axis=1)
    assert 1 / (n @ slope ** 2) == pytest.approx(efficient, rel=0.03)


def test_scenario_plan_against_enumeration():
    rng = np.random.default_rng(5)
    for _ in range(20):
        Y, cost = rng.poisson(rng.uniform(0.3, 2, 3), (60, 3)), rng.integers(1, 9, 3).astype(float)
        s, optimal = scenario_plan(Y, cost, 0.9, 30)
        best = min(cost @ k for k in itertools.product(*(range(m + 1) for m in Y.max(axis=0))) if (Y > np.array(k)).any(axis=1).sum() <= 6)
        assert optimal and cost @ s == best


def test_posterior_without_spread_is_a_gamma():
    """Flat prior on the log rate and Poisson counts: mean n / T and variance n / T^2."""
    y = np.random.default_rng(6).poisson(2.0, 50)
    u, prior, F = rate_grid(2.0, 0.1, lambda m, **k: poisson_lognormal(m, 1e-3, **(k or dict(tail=1e-6))), n=201)
    w, rate = posterior(y, prior, F), np.exp(u)
    assert w @ rate == pytest.approx(y.sum() / 50, rel=1e-4)
    assert w @ rate ** 2 - (w @ rate) ** 2 == pytest.approx(y.sum() / 2500, rel=1e-3)


def test_posterior_of_negative_binomial_counts_is_a_beta_prime():
    T, phi, rng = 60, 0.8, np.random.default_rng(7)
    y = rng.poisson(1.5 * rng.standard_gamma(phi, T) / phi)
    u, prior, F = rate_grid(1.5, np.sqrt((1 / 1.5 + 1 / phi) / T), lambda m, **k: negative_binomial(m, phi, **(k or dict(tail=1e-6))), n=201)
    w = posterior(y, prior, F)
    assert w @ np.exp(u) == pytest.approx(y.mean() * T * phi / (T * phi - 1), rel=1e-3)


def test_cost_at_a_given_cover():
    cost, cover = np.array([[0.8, 1.2], [1.2, 1.8]]), np.array([[0.88, 0.985], [0.92, 0.995]])
    assert np.isclose(at_cover(cost, cover, 0.90), 1.0) and np.isclose(at_cover(cost, cover, 0.99), 1.5)
    assert np.isclose(at_cover(cost, cover, 1 - np.sqrt(0.1 * 0.01)), 1.25)       # linear in the log of the risk


@pytest.mark.parametrize("size, shape", [(8.0, 1.6), (600.0, 1.6), (600.0, 1e5)])
def test_predictive_laws_average_the_draws(size, shape):
    rng = np.random.default_rng(2)
    mean, phi = rng.gamma(4.0, 0.5, (50, 3)) * [0.2, 1.0, size], rng.gamma(4.0, shape / 4, 50)
    laws = predictive(mean, phi, 1e-8)
    k = np.arange(laws[0].smax + 1)
    for l, m in zip(laws, mean.T):
        want = nbinom.cdf(k, phi[:, None], (phi / (phi + m))[:, None]).mean(axis=0)
        assert np.allclose(l.F, want, atol=1e-9) and 1 - l.F[-1] <= 1e-8


def test_every_form_of_the_load_agrees_when_the_risks_are_log_linear():
    """Geometric counts: the log of the risk is linear in the stock. Only the change of its
    slope with the mean separates the third form from the others."""
    x = gamma_problem(np.full(5, 40.0), np.ones(5), 1.0, 0.99)
    move, own = x.other_loads(False)
    assert own == pytest.approx(x.theory(100, False)["known"], rel=0.01)
    assert move < own


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_scores_with_a_common_factor(share):
    z = scores(np.random.default_rng(4), 40000, 3, share)
    assert np.allclose(np.corrcoef(z.T), share + (1 - share) * np.eye(3), atol=0.02)
    assert np.allclose(z.std(axis=0), 1, atol=0.02)


def test_a_store_adds_up_the_machines_at_work():
    whole, single = stores.load(84), machines.load(84)
    for fleet, (y, parts, _) in whole.items():
        g = single[fleet][0]
        assert y.block.is_unique and y.n.sum() == len(g)
        assert (y[parts].sum() == g[parts].sum()).all()


def test_coincidence_of_shortages_under_a_common_effect():
    from summary import coincidence
    lam, phi, f, s = np.array([0.1, 0.4, 1.5]), 0.8, 0.4, np.array([1, 2, 5])
    rng = np.random.default_rng(4)
    v = np.log1p(1 / phi)
    own = 1 / np.expm1((1 - f) * v)
    common = np.exp(rng.normal(-f * v / 2, np.sqrt(f * v), (1_500_000, 1)))
    short = (rng.poisson(lam * common * rng.gamma(own, 1 / own, (len(common), 3))) > s).sum(1)
    theta, apart = coincidence(lam, phi, f, s)
    assert theta == pytest.approx(short[short > 0].mean(), rel=0.004)
    assert 1 < apart < theta
    assert coincidence(lam, phi, 1e-9, s)[0] == pytest.approx(coincidence(lam, phi, 1e-9, s)[1], rel=1e-6)


@pytest.mark.parametrize("gamma", [False, True])
def test_cover_of_a_plan_when_the_items_share_their_variance(gamma):
    """Quadrature against simulated periods, for plans other than that of the true laws too."""
    lam, cost, sig = np.array([0.5, 1.0, 2.0]), np.array([4.0, 2.0, 1.0]), 0.9
    shape = 1 / math.expm1(sig ** 2)
    x = gamma_problem(lam, cost, shape, 0.95) if gamma else lognormal_problem(lam, cost, sig, 0.95)
    rng, n = np.random.default_rng(8), 50000
    for plan in (x.plan, x.plan + [-1, 1, 2]):
        c = x.covers(plan)
        assert c[0] == pytest.approx(x.cover(plan)) and np.all(np.diff(c) > 0)
        for f, v in zip(SHARES, c[1:]):
            z = scores(rng, n, 3, f)
            m = gammaincinv(shape, ndtr(z)) / shape if gamma else np.exp(sig * z - sig ** 2 / 2)
            assert (rng.poisson(lam * m) <= plan).all(axis=1).mean() == pytest.approx(v, abs=4 * math.sqrt(v * (1 - v) / n))


def test_break_even_formula_is_exact_for_a_weak_dependence():
    weak, strong = (limits.weak(levels=(0.99,), rhos=(r,))[0]["ratio"] for r in (0.02, 0.4))
    assert abs(weak - 1) < 0.01 < strong - 1


def test_dates_of_the_shortages_match_the_cover():
    rows, _, dates = stores.years(("truck 4", 0, 84))
    for r in rows:
        mine = [d["short"] for d in dates if d["method"] == r["method"] and d["level"] == r["level"]]
        assert len(mine) == r["n"] and mine.count(0) == r["covered"]
