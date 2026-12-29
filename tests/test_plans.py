import itertools
import math

import numpy as np
import pytest
from scipy.stats import gamma, norm

from jointspares import (Mixture, certify, dp_plan, plan_cost, block_factor, bonferroni_plan, dependence_window, greedy_plan,
                         max_cover_plan, one_factor, poisson_lognormal, quantile_plan, reach, robust_plan)
from jointspares.laws import Law, negative_binomial
from jointspares.mixture import GammaFactor, LazyFactor


def instance(seed, P):
    rng = np.random.default_rng(seed)
    lams = np.exp(rng.uniform(math.log(0.05), math.log(2.0), P))
    sig = rng.uniform(0.2, 1.0, P)
    cost = rng.integers(1, 9, P).astype(float)
    return lams, sig, cost, [poisson_lognormal(a, b) for a, b in zip(lams, sig)]


def brute(laws, cost, ok, limit):
    lo = quantile_plan(laws, 0.9)
    best = math.inf
    for s in itertools.product(*[range(l, min(l + 9, L.smax)) for l, L in zip(lo, laws)]):
        c = float(np.dot(s, cost))
        if c < best and c <= limit and ok(s):
            best = c
    return best


@pytest.mark.parametrize("seed", range(8))
def test_robust_plan_is_the_enumerated_optimum(seed):
    _, _, cost, laws = instance(seed, 3)
    for g in (0.95, 0.99):
        s = robust_plan(laws, cost, g)
        J = lambda v: math.prod(l.F[k] for l, k in zip(laws, v))
        assert s.optimal and J(s.plan) >= g * (1 - 1e-12)
        assert s.value == pytest.approx(brute(laws, cost, lambda v: J(v) >= g, s.value))


@pytest.mark.parametrize("seed", range(6))
def test_bonferroni_plan_is_the_enumerated_optimum(seed):
    _, _, cost, laws = instance(seed, 3)
    s = bonferroni_plan(laws, cost, 0.99)
    miss = lambda v: sum(1 - l.F[k] for l, k in zip(laws, v))
    assert s.optimal and miss(s.plan) <= 0.01 * (1 + 1e-9)
    assert s.value == pytest.approx(brute(laws, cost, lambda v: miss(v) <= 0.01, s.value))


@pytest.mark.parametrize("seed", range(12))
def test_order_of_the_plans_and_loss_under_any_dependence(seed):
    _, _, cost, laws = instance(seed, 12)
    for g in (0.95, 0.99, 0.999):
        w = dependence_window(laws, cost, g)
        r, b = w["robust"], bonferroni_plan(laws, cost, g)
        assert w["low"] <= r.value + 1e-9 <= b.value + 2e-9
        worst = 1 - sum(1 - l.F[k] for l, k in zip(laws, r.plan))
        assert worst >= 1 + math.log(g) - 1e-12
        gr = greedy_plan(laws, cost, g)
        assert r.value <= np.dot(gr, cost) + 1e-9


def test_fractional_costs_and_unit():
    _, _, _, laws = instance(3, 6)
    cost = np.array([0.6, 1.0, 4.0, 1.2, 2.0, 1.5])
    a = robust_plan(laws, cost, 0.99)
    b = robust_plan(laws, cost, 0.99, unit=None)
    assert a.optimal and b.optimal and a.value == pytest.approx(b.value)


@pytest.mark.parametrize("seed", range(5))
def test_max_cover_is_the_inverse_problem(seed):
    _, _, cost, laws = instance(seed, 8)
    r = robust_plan(laws, cost, 0.99)
    m = max_cover_plan(laws, cost, r.value)
    assert m.optimal and m.info["cover"] >= 0.99 - 1e-12
    assert max_cover_plan(laws, cost, r.value - 1).info["cover"] < 0.99


def test_costs_near_a_common_unit_are_not_rounded_to_it():
    law = poisson_lognormal(0.5, 0.6)
    cost = np.array([10000.029, 9999.959, 9999.969, 10000.039])
    s = robust_plan([law] * 4, cost, 0.95)
    J = lambda v: math.prod(law.F[k] for k in v)
    assert s.optimal
    assert s.value == pytest.approx(brute([law] * 4, cost, lambda v: J(v) >= 0.95, s.value), abs=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_dynamic_programme_and_certificate(seed):
    _, _, cost, laws = instance(seed, 15)
    for g in (0.95, 0.999):
        s = robust_plan(laws, cost, g)
        d = dp_plan(laws, cost, g)
        assert plan_cost(d, cost) == s.value
        assert math.prod(l.F[k] for l, k in zip(laws, d)) >= g * (1 - 1e-12)
        c = certify(laws, cost, g, s.plan)
        assert c["feasible"] and c["least_cost"] and 0 < c["width"] < 1e-9
        worse = s.plan.copy()
        worse[0] += 1
        assert not certify(laws, cost, g, worse)["least_cost"]


def test_cover_grows_with_the_shared_fraction():
    lams, sig, cost, laws = instance(2, 5)
    s = robust_plan(laws, cost, 0.99).plan
    J = [one_factor(lams, sig, f).cover(s) for f in np.linspace(0, 1, 11)]
    assert J[0] == pytest.approx(math.prod(l.F[k] for l, k in zip(laws, s)), abs=1e-10)
    assert np.all(np.diff(J) > -1e-12)


def test_block_and_single_factor_agree_at_the_ends():
    lams, sig, cost, laws = instance(4, 6)
    s = quantile_plan(laws, 0.99)
    block = [0, 0, 1, 1, 2, 2]
    assert block_factor(lams, sig, 0.5, 0.0, block).cover(s) == pytest.approx(one_factor(lams, sig, 0.5).cover(s), abs=1e-7)
    assert block_factor(lams, sig, 0.0, 0.7, [0] * 6).cover(s) == pytest.approx(one_factor(lams, sig, 0.7).cover(s), abs=1e-7)
    g, b, one = (block_factor(lams, sig, x, y, block).cover(s) for x, y in ((0, 0), (0, .8), (.8, 0)))
    assert g < b < one


def test_marginals_do_not_depend_on_the_split():
    lams, sig, _, laws = instance(5, 4)
    for f in (0.0, 0.4, 1.0):
        for a, b in zip(one_factor(lams, sig, f).laws(), laws):
            n = min(len(a.F), len(b.F))
            assert np.allclose(a.F[:n], b.F[:n], atol=1e-9)


@pytest.mark.parametrize("f", [0.5, 1.0])
def test_branch_and_bound_against_enumeration(f):
    lams, sig, cost, laws = instance(6, 3)
    m = one_factor(lams, sig, f)
    start = robust_plan(laws, cost, 0.99)
    e = m.exact(cost, 0.99, start.plan)
    assert e.optimal
    assert e.value == pytest.approx(brute(laws, cost, lambda v: m.cover(v) >= 0.99, start.value))
    found = m.plan(cost, 0.99, start.plan)
    assert m.holder_bound(cost, 0.99, found.plan) <= e.value + 1e-9 <= found.value + 2e-9


def test_table_end_when_the_cheapest_stocks_are_inadmissible():
    """The last entry of the first law is at zero reduced cost only among stocks that
    already break the constraint; the optimum needs one unit more than its table holds."""
    A = -math.log(0.99)

    def law(weights):
        F = np.exp(-A * np.array(weights))

        def make(n):
            return Law(F[:n + 1] if n < len(F) else np.r_[F, np.ones(n + 1 - len(F))], extend=make)
        return make
    a, b, cost = law([1.5, 0.9, 0, 0]), law([0.999, 0.0999, 0]), [1.0, 1.15]
    s = robust_plan([a(1), b(2)], cost, 0.99)
    assert s.optimal and list(s.plan) == [2, 0]
    assert not certify([a(1), b(2)], cost, 0.99, [1, 1])["least_cost"]


def test_branch_and_bound_reports_short_tables():
    lams, sig, _, laws = instance(7, 3)
    cost = np.array([1.0, 6.0, 7.0])
    s = robust_plan(laws, cost, 0.99)
    assert not one_factor(lams, sig, 0.5, smax=[int(k) for k in s.plan]).exact(cost, 0.99, s.plan).optimal
    e = one_factor(lams, sig, 0.5, smax=reach(laws, cost, 0.99, s.value)).exact(cost, 0.99, s.plan)
    assert e.optimal and e.value == one_factor(lams, sig, 0.5, smax=[80] * 3).exact(cost, 0.99, s.plan).value


def test_bound_with_two_tables_that_cannot_grow():
    """The optimum lies beyond both tables, so the bound has to allow for both."""
    rng = np.random.default_rng(3)
    for _ in range(300):
        P = int(rng.integers(2, 4))
        full = [np.r_[np.sort(rng.uniform(0.5, 1, 3)), 1.0] for _ in range(P)]
        cost = rng.integers(1, 9, P).astype(float)
        plans = [(cost @ s, s) for s in np.ndindex(*(4,) * P) if math.prod(F[k] for F, k in zip(full, s)) >= 0.8]
        try:
            s = robust_plan([Law(F[:int(rng.integers(1, 4)) + 1], extend=None) for F in full], cost, 0.8)
        except ValueError:
            continue
        assert s.bound <= min(plans, key=lambda x: x[0])[0] + 1e-9


def test_marginal_analysis_stops_at_the_end_of_the_tables():
    with pytest.raises(ValueError):
        one_factor([3.0] * 4, 0.6, 0.5, smax=[1] * 4).greedy(np.ones(4), 0.3, [0] * 4)


def test_costs_too_small_for_the_tolerances():
    _, _, cost, laws = instance(1, 3)
    with pytest.raises(ValueError):
        robust_plan(laws, 1e-9 * cost, 0.99)


@pytest.mark.parametrize("f", [0.3, 1.0])
def test_law_without_tables(f):
    lams, _, cost, laws = instance(8, 5)
    s = robust_plan([poisson_lognormal(l, 0.8) for l in lams], cost, 0.99).plan
    a, b = one_factor(lams, 0.8, f, smax=[int(k) + 3 for k in s]), LazyFactor(lams, 0.8, f, int(s.max()) + 3)
    for k in (s, s // 2):
        assert a.cover(k) == pytest.approx(b.cover(k), abs=1e-12)


@pytest.mark.parametrize("shape, f", [(0.31, 0.5), (4.0, 0.25), (0.31, 1.0)])
def test_gamma_multipliers_with_a_common_factor(shape, f):
    lams = np.array([0.1, 1.0, 6.0])
    laws = [negative_binomial(l, shape) for l in lams]
    plan = np.array([l.quantile(0.95) for l in laws])
    m = GammaFactor(lams, shape, f, int(plan.max()) + 3)
    for p, l in enumerate(laws):
        assert m.w @ m.column(p, plan[p]) == pytest.approx(l.cdf(int(plan[p])), abs=1e-12)
    rng = np.random.default_rng(5)
    z = math.sqrt(f) * rng.standard_normal((400000, 1)) + math.sqrt(1 - f) * rng.standard_normal((400000, 3))
    y = rng.poisson(lams * gamma.ppf(norm.cdf(z), shape) / shape)
    assert m.cover(plan) == pytest.approx((y <= plan).all(axis=1).mean(), abs=2e-3)


def test_local_search_has_no_limit_of_steps():
    """Ten equal items with the whole variance shared: the best plan is hundreds of units
    below the independence plan, and equal stocks are optimal up to one unit."""
    lam, sig = np.full(10, 10.0), 1.2
    laws = [poisson_lognormal(10.0, sig)] * 10
    r = robust_plan(laws, np.ones(10), 0.95)
    m = LazyFactor(lam, sig, 1.0, int(r.plan.max()) + 3)
    down = m.reduce(r.plan, np.ones(10), 0.95)
    assert r.value - down.sum() > 500
    assert m.cover(down) >= 0.95 > max(m.cover(down - np.eye(10, dtype=int)[p]) for p in range(10))
    assert down.sum() <= m.holder_bound(np.ones(10), 0.95, down) + 2


def test_block_search_against_one_factor():
    lams, sig, cost, laws = instance(9, 5)
    r = robust_plan(laws, cost, 0.99).plan
    a, b = one_factor(lams, sig, 0.6), block_factor(lams, sig, 0.0, 0.6, [0] * 5)
    assert cost @ a.greedy(cost, 0.99) == pytest.approx(cost @ b.greedy(cost, 0.99))
    assert cost @ a.reduce(r, cost, 0.99) == pytest.approx(cost @ b.reduce(r, cost, 0.99))


def test_common_events_are_positive_dependence():
    lams, sig, cost, laws = instance(7, 4)
    m = one_factor(lams, sig, 0.0)
    e = m.with_events([800, 300, 500, 100], 0.002, 0.05)
    s = quantile_plan(e.laws(), 0.995)
    prod = math.prod(l.F[k] for l, k in zip(e.laws(), s))
    assert e.cover(s) > prod


def test_negative_dependence_can_break_the_product_bound_but_not_the_log_bound():
    # two items that never fail together
    a = 0.005
    G = [np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 1.0]])]
    m = Mixture([1 - 2 * a, a, a], G)
    J, prod = m.cover([0, 0]), math.prod(l.F[0] for l in m.laws())
    assert J < prod and J >= 1 + math.log(prod)


def test_short_tables_are_extended():
    laws = [poisson_lognormal(a, 0.6, tail=1e-9) for a in (0.4, 1.0, 2.0)]
    cut = [poisson_lognormal(a, 0.6, smax=l.quantile(0.997)) for a, l in zip((0.4, 1.0, 2.0), laws)]
    cost = [1.0, 40.0, 30.0]
    a, b = robust_plan(laws, cost, 0.99), robust_plan(cut, cost, 0.99)
    assert b.optimal and a.value == b.value


def test_short_tables_and_extreme_targets():
    laws = [poisson_lognormal(a, 0.6, tail=1e-12) for a in (0.4, 1.0, 2.0)]
    cut = [poisson_lognormal(a, 0.6, smax=3) for a in (0.4, 1.0, 2.0)]
    a, b = robust_plan(laws, [1.0] * 3, 0.9999), robust_plan(cut, [1.0] * 3, 0.9999)
    assert b.optimal and a.value == b.value


def test_budget_plan_does_not_stop_at_the_end_of_the_tables():
    laws = [poisson_lognormal(a, 0.6, tail=1e-12) for a in (0.4, 1.0, 2.0)]
    cut = [poisson_lognormal(a, 0.6, smax=3) for a in (0.4, 1.0, 2.0)]
    a, b = max_cover_plan(laws, [1.0] * 3, 30), max_cover_plan(cut, [1.0] * 3, 30)
    J = lambda s: math.prod(l.cdf(k) for l, k in zip(laws, s.plan))
    assert b.optimal and J(b) == pytest.approx(J(a), abs=1e-12) and J(b) > 0.999


def test_milp_agrees_and_respects_a_storage_limit():
    from jointspares import milp_plan
    laws = [poisson_lognormal(a, 0.6) for a in (0.2, 0.9, 1.5, 0.4)]
    cost, vol = [1.0, 4.0, 2.0, 8.0], [3.0, 1.0, 2.0, 1.0]
    r = robust_plan(laws, cost, 0.99)
    plan, status, _, _ = milp_plan(laws, cost, 0.99)
    assert status == "Optimal" and plan_cost(plan, cost) == pytest.approx(r.value)
    room = float(np.dot(vol, plan)) - 2
    tight, status, _, _ = milp_plan(laws, cost, 0.99, limits=[(vol, room)])
    if tight is not None:
        assert np.dot(vol, tight) <= room + 1e-9
        assert np.prod([l.cdf(k) for l, k in zip(laws, tight)]) >= 0.99 - 1e-9
        assert plan_cost(tight, cost) >= r.value


def test_removal_pass_leaves_nothing_to_remove():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
    from scaling import trim
    rng = np.random.default_rng(12)
    laws, cost = [poisson_lognormal(m, 0.9) for m in rng.uniform(0.05, 3, 6)], np.array([1.0, 7, 3, 20, 2, 5])
    s = trim(laws, cost, 0.95, np.array([15] * 6))
    cover = lambda k: math.prod(l.cdf(int(x)) for l, x in zip(laws, k))
    assert cover(s) >= 0.95
    for p in range(6):
        assert s[p] == 0 or cover(s - np.eye(6, dtype=int)[p]) < 0.95
    assert robust_plan(laws, cost, 0.95).value <= cost @ s
