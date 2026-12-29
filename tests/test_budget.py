import importlib.util
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

from scipy.stats import nbinom, poisson

from jointspares import Mixture, break_even, fitted_load, from_draws, negative_binomial, one_factor, poisson_lognormal, record_load, response_load, robust_plan, together
from jointspares.budget import shape_information

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import dependence_value  # noqa: E402
import machines  # noqa: E402

spec = importlib.util.spec_from_file_location("uwa_prep", os.path.join(ROOT, "analysis", "external", "uwa_prep.py"))
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def test_together_counts_the_items_short():
    rng = np.random.default_rng(1)
    Y = rng.poisson(1.0 * np.exp(0.8 * rng.standard_normal((4000, 1))), (4000, 5))
    s = np.array([3, 2, 4, 3, 5])
    short = (Y > s).sum(axis=1)
    laws = [from_draws(y) for y in Y.T]
    assert together(laws, s, (short == 0).mean()) == pytest.approx(short[short > 0].mean())


@pytest.mark.parametrize("level", (0.95, 0.99))
def test_theta_of_independent_items_is_below_its_bound(level):
    laws = [poisson_lognormal(v, 0.6) for v in (0.2, 0.7, 1.5, 3.0, 0.4)]
    s = robust_plan(laws, np.ones(5), level).plan
    b = sum(1 - l.cdf(int(k)) for l, k in zip(laws, s))
    theta = together(laws, s, math.prod(l.cdf(int(k)) for l, k in zip(laws, s)))
    assert 1 < theta <= b / (1 - math.exp(-b))


def test_load_is_half_the_variance_of_the_log_risks():
    """With the means and the shape drawn from the normal law of their estimates."""
    lam, cost, phi, T = np.array([0.2, 0.7, 1.5, 6.0]), np.array([3.0, 1.0, 7.0, 2.0]), 1.4, 4000
    laws = [negative_binomial(l, phi) for l in lam]
    s = robust_plan(laws, cost, 0.99).plan
    q = nbinom.sf(s, phi, phi / (phi + lam))
    rng = np.random.default_rng(3)
    nu = 1 / lam + 1 / phi
    mean = lam * np.exp(rng.standard_normal((40000, 4)) * np.sqrt(nu / T))
    shape = phi * np.exp(rng.standard_normal((40000, 1)) / math.sqrt(T * sum(shape_information(l, phi) for l in lam)))
    for load, f in ((record_load(laws, s, nu), phi), (record_load(laws, s, nu, phi), shape)):
        v = np.log(nbinom.sf(s, f, f / (f + mean))).var(axis=0)
        assert load / T == pytest.approx(q @ v / 2 / q.sum(), rel=0.03)


@pytest.mark.parametrize("lam, phi", [(0.1, 0.4), (1.0, 1.5), (10.0, 5.0)])
def test_information_about_the_shape(lam, phi):
    k, h = np.arange(3000), 1e-3
    L = [nbinom.logpmf(k, f, f / (f + lam)) for f in phi * np.exp([-h, 0, h])]
    assert shape_information(lam, phi) == pytest.approx(-np.exp(L[1]) @ (L[0] - 2 * L[1] + L[2]) / h ** 2, rel=1e-3)


def test_price_of_a_record_with_log_linear_tails():
    """Continuous stocks with risks exp(a - b s) and a estimated with variance v / T: at the
    mean risk of the best plan the mean extra cost is that of the budget divided by 1 + G / T."""
    rng = np.random.default_rng(5)
    a, b, c, v, T, risk = np.array([1.0, 2.0, 0.5]), np.array([0.7, 1.5, 0.4]), np.array([4.0, 1.0, 9.0]), np.array([20.0, 5.0, 40.0]), 2000, 0.01
    share = c / b / np.sum(c / b)
    stock = lambda a, total: (a - np.log(total * share)) / b
    est = a + rng.standard_normal((400000, 3)) * np.sqrt(v / T)
    spent = lambda total: np.exp(a - b * stock(est, total)).sum(axis=1).mean()
    total = risk * risk / spent(risk)                       # the mean risk is proportional to the nominal one
    assert spent(total) == pytest.approx(risk)
    extra = (stock(est, total) @ c).mean() - (stock(a, risk) @ c + ((est - a) / b @ c).mean())
    load = share @ v / 2
    assert extra == pytest.approx(c / b @ np.ones(3) * math.log(1 + load / T), rel=0.02)


@pytest.mark.parametrize("lam, sigma", [(0.1, 1.2), (1.0, 0.6), (3.0, 0.9)])
def test_moments_of_an_estimated_rate(lam, sigma):
    """Against derivatives of the likelihood by finite differences."""
    y, h = np.arange(int(lam * math.exp(5.5 * sigma)) + 40), 0.02
    L = {k: np.log(np.maximum(np.diff(poisson_lognormal(lam * math.exp(k * h), sigma, smax=len(y) - 1).F, prepend=0.0), 1e-300)) for k in range(-2, 3)}
    p, use = np.exp(L[0]), np.exp(L[0]) > 1e-12
    d2 = (L[1] - 2 * L[0] + L[-1]) / h ** 2
    d3 = (L[2] - 2 * L[1] + 2 * L[-1] - L[-2]) / 2 / h ** 3
    mean = lambda x: float(p[use] @ x[use])
    info = -mean(d2)
    nu, lag = dependence_value.rate_variance(lam, sigma, 1)
    assert nu == pytest.approx(1 / info, rel=0.01)
    assert lag == pytest.approx(-mean(d3) / info ** 2, rel=0.02, abs=0.02)


def test_moments_without_multipliers():
    assert dependence_value.rate_variance(2.0, 1e-6, 1) == pytest.approx((0.5, 0.5), rel=1e-4)


def test_load_with_geometric_tails():
    # log tails are straight lines whose slope changes with the mean, so the closed form is exact
    mean, s, nu = np.array([0.5, 1.0, 3.0]), np.array([4, 6, 14]), np.array([3.0, 2.0, 4 / 3])
    full, _ = response_load(lambda m, _: [negative_binomial(l * np.exp(m), 1.0, tail=1e-13) for l in mean], s, nu, h=1e-3)
    ratio = np.log(mean / (mean + 1))
    q = np.exp((s + 1) * ratio)
    risk, slope = (s + 1) / (mean + 1), 1 / (ratio * (mean + 1))        # derivatives of the logs in the log of the mean
    change = np.diag(risk + slope) - slope * q / q.sum()
    assert full == pytest.approx(q @ change ** 2 @ nu / 2 / q.sum(), rel=1e-4)
    assert full < record_load([negative_binomial(l, 1.0, tail=1e-13) for l in mean], s, nu)


def test_load_of_a_fitted_model():
    mean, phi = np.array([0.4, 1.5, 4.0]), 2.0
    s = np.array([3, 6, 13])
    laws = lambda m, shape: [negative_binomial(l * np.exp(m), phi * np.exp(shape), tail=1e-13) for l in mean]
    nu = 1 / mean + 1 / phi
    rates, both = response_load(laws, s, nu)[0], fitted_load(mean, phi, s)
    assert rates < both < record_load(laws(0, 0), s, nu, phi)


def test_break_even():
    assert break_even(20.0, 1.1) == pytest.approx(200.0)
    assert break_even(20.0, 1.0) == np.inf
    assert break_even(20.0, 1.05 * 1.02, 1.02) == pytest.approx(400.0)
    assert break_even(20.0, 1.01, 1.02) == np.inf


@pytest.mark.parametrize("f, slack", [(0.25, 0.01), (0.5, 0.02), (1.0, 0.6)])
def test_budget_iteration_is_feasible_and_close(f, slack):
    rng = np.random.default_rng(3)
    for _ in range(5):
        lam, cost = np.exp(rng.normal(0, 1, 6)), rng.integers(1, 15, 6).astype(float)
        laws = [poisson_lognormal(v, 0.8) for v in lam]
        r = robust_plan(laws, cost, 0.95)
        m = one_factor(lam, 0.8, f, int(r.plan.max()) + 4)
        a, b = m.by_budget(cost, 0.95, laws), m.exact(cost, 0.95, r.plan, seconds=30)
        assert m.cover(a.plan) >= 0.95
        assert b.value - 1e-9 <= a.value <= min(r.value, (1 + slack) * b.value)


def test_budget_iteration_with_opposed_effects():
    """Two groups of items that move in opposite directions: the independence plan can be short."""
    rng, short = np.random.default_rng(4), 0
    for _ in range(60):
        P = int(rng.integers(2, 7))
        lam, load = np.exp(rng.normal(-0.5, 1, P)), np.where(np.arange(P) % 2, 1.0, -1.0) * 1.2
        x = np.linspace(-6, 6, 121)
        w = np.exp(-x ** 2 / 2)
        mu = np.exp(np.outer(x, load)) * lam
        G = [np.array([poisson.cdf(np.arange(80), v) for v in m]) for m in mu.T]
        m = Mixture(w / w.sum(), G)
        cost = rng.integers(1, 10, P).astype(float)
        short += m.cover(robust_plan(m.laws(), cost, 0.9).plan) < 0.9
        assert m.cover(m.by_budget(cost, 0.9).plan) >= 0.9
    assert short


def test_shuffles_keep_what_they_should():
    rng = np.random.default_rng(6)
    Y, asset, block = rng.poisson(1.0, (60, 3)), np.repeat(np.arange(6), 10), np.tile(np.arange(10), 6)
    for check, group in (("shuffled", np.zeros(60)), ("shuffled by date", block), ("shuffled by machine", asset)):
        Z = machines.changed(Y, asset, block, check, np.random.default_rng(7))
        assert (Z != Y).any()
        for g in np.unique(group):
            assert (np.sort(Z[group == g], axis=0) == np.sort(Y[group == g], axis=0)).all()
    few = machines.changed(Y, asset, block, "40% lost", rng)
    assert (few <= Y).all() and few.sum() < Y.sum()


def test_observed_law_and_score():
    Y = np.array([[0, 2], [1, 0], [3, 0], [0, 0]])
    m = machines.observed(Y)
    s = np.array([1, 1])
    r = machines.score(s, Y)
    assert m.cover(s) == pytest.approx(0.5) and (r["covered"], r["short"], r["units"], r["n"]) == (2, 2, 2, 4)
    assert r["apart"] == pytest.approx(0.75 ** 2)


@pytest.mark.parametrize("text, part", [
    ("replace starter motor", "starter motor"), ("c/o both batteries", "battery"), ("changed out blown hyd hose", "hydraulic hose"),
    ("replace leaking radiator hose", "other hose"), ("fit new operators seat", "seat"), ("replace seat belt", "seat belt"), ("replace lhs headlight globe", "lamp")])
def test_dictionary_finds_the_part(text, part):
    found = [k for k, (yes, no) in prep.PARTS.items() if pd.Series([text]).str.contains(yes)[0] and not (no and pd.Series([text]).str.contains(no)[0])]
    assert found == [part] and pd.Series([text]).str.contains(prep.REPLACED)[0]


@pytest.mark.parametrize("text", ["replace starter motor bracket", "repair battery cable", "new alternator belt pulley"])
def test_dictionary_leaves_out_attached_pieces(text):
    s = pd.Series([text])
    for k in ("starter motor", "battery", "alternator"):
        yes, no = prep.PARTS[k]
        assert not (s.str.contains(yes)[0] and not s.str.contains(no)[0])


def test_time_at_work_skips_long_silences():
    day = lambda n: pd.Timestamp(prep.START) + pd.Timedelta(days=n)
    t = pd.Series([day(n) for n in (0, 30, 58, 200, 230)])
    # two stretches: days 0-58 and 200-230
    assert prep.at_work(t) == [0, 1, 2, 3, 15]
    assert prep.at_work(t, np.inf) == list(range(16))


def test_median_cost_with_missing_dear_orders():
    x = pd.Series(np.exp(np.random.default_rng(5).normal(6.0, 1.0, 20000)))
    assert prep.median_cost(x.where(x < 1000), 1000.0) == pytest.approx(math.exp(6.0), rel=0.04)


def test_machine_classes():
    assert prep.machine_class("manufacturer1 dozer d11") == "dozer"
    assert prep.machine_class("rear dump truck 793") == "truck"
    assert prep.machine_class("water truck") is None and prep.machine_class("wheel dozer 854") is None
