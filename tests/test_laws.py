import math

import numpy as np
import pytest
from scipy.stats import binom, nbinom, poisson

from jointspares import from_draws, negative_binomial, poisson_law, poisson_lognormal, with_events
from jointspares.laws import riemann_bracket, trapezoid_error


def test_poisson_lognormal_without_spread_is_poisson():
    L = poisson_lognormal(2.3, 0.0)
    assert np.allclose(L.F, poisson.cdf(np.arange(L.smax + 1), 2.3), atol=1e-13)


@pytest.mark.parametrize("lam,sig", [(0.01, 0.3), (0.9, 0.6), (6.0, 1.2), (40.0, 0.9)])
def test_bracket_encloses_the_lattice_value(lam, sig):
    L = poisson_lognormal(lam, sig)
    for s in (0, L.quantile(0.9), L.quantile(0.999)):
        lo, hi = L.bracket(s)
        assert lo < L.F[s] <= hi and hi - lo < 1e-9
        a, b = riemann_bracket(lam, sig, s)
        assert a - 1e-13 <= lo and hi <= b + 1e-13 and b - a < 1e-4


@pytest.mark.parametrize("lam,sig", [(0.5, 0.6), (50.0, 0.9), (5000.0, 0.1), (20000.0, 0.05)])
def test_bracket_against_thirty_digits(lam, sig):
    mp = pytest.importorskip("mpmath")
    L = poisson_lognormal(lam, sig)
    with mp.workdps(30):
        for s in (L.quantile(0.5), L.quantile(0.99)):
            def f(z):
                m = mp.mpf(lam) * mp.exp(sig * z - mp.mpf(sig) ** 2 / 2)
                return mp.gammainc(s + 1, m, regularized=True) * mp.exp(-z * z / 2) / mp.sqrt(2 * mp.pi)
            h = mp.mpf(min(0.1, 0.4 / (sig * math.sqrt(s + 1))))      # half the step of the library
            exact = h * mp.fsum(f(k * h) for k in range(int(-10 / h), int(10 / h) + 1))
            lo, hi = L.bracket(s)
            assert lo <= exact <= hi


def test_trapezoid_error_bounds_coarse_rules():
    from jointspares.laws import poisson_cdf_table
    ref = poisson_lognormal(4.0, 0.9, smax=60).F
    for step in (0.6, 0.9, 1.3):
        for shift in (0.0, 0.31, 0.5):                       # the bound holds for any origin
            z = (np.arange(-40, 41) + shift) * step
            w = step * np.exp(-z * z / 2) / math.sqrt(2 * math.pi)
            F = w @ poisson_cdf_table(4.0 * np.exp(0.9 * z - 0.405), 60)
            for s in (0, 5, 20, 60):
                assert abs(F[s] - ref[s]) <= trapezoid_error(step, 0.9, s) + 1e-12


@pytest.mark.parametrize("lam,sig", [(0.2, 0.6), (5.0, 0.9)])
def test_moments(lam, sig):
    L = poisson_lognormal(lam, sig, smax=4000)
    s = np.arange(L.smax + 1)
    f = np.diff(np.r_[0.0, L.F])
    m = f @ s
    assert m == pytest.approx(lam, rel=1e-6)
    assert f @ s ** 2 - m ** 2 == pytest.approx(lam + lam ** 2 * math.expm1(sig ** 2), rel=1e-4)


def test_negative_binomial_and_shortage():
    L = negative_binomial(3.0, 2.0, smax=300)
    assert L.F[4] == pytest.approx(nbinom.cdf(4, 2.0, 0.4), rel=1e-12)
    f = np.diff(np.r_[0.0, L.F])
    for k in (0, 3, 10):
        assert L.shortage()[k] == pytest.approx(f @ np.maximum(np.arange(301) - k, 0), abs=1e-9)


def test_degenerate_laws():
    L = poisson_law(0.0)
    assert L.quantile(0.999) == 0
    D = from_draws(np.zeros(50, int))
    assert D.quantile(0.99) == 0 and D.cdf(5) == 1.0


def test_events_match_direct_sum():
    base, N, a, r = 0.7, 500, 0.002, 0.3
    L = with_events(poisson_law(base, smax=60), N, a, r)
    s = np.arange(40)
    want = np.zeros(40)
    for k in range(12):
        lost = binom.pmf(s, N * k, a) if k else np.r_[1.0, np.zeros(39)]
        want += poisson.pmf(k, r) * np.cumsum(np.convolve(poisson.pmf(s, base), lost)[:40])
    assert np.allclose(L.F[:40], want, atol=1e-9)


def test_quantile_outside_table_raises():
    with pytest.raises(ValueError):
        poisson_law(5.0, smax=2).quantile(0.99)


def test_cdf_beyond_a_cut_table():
    from jointspares.laws import Law
    whole = poisson.cdf(np.arange(4), 5.0)
    with pytest.raises(ValueError):
        Law(whole).cdf(9)
    assert poisson_law(5.0, smax=3).cdf(9) == pytest.approx(poisson.cdf(9, 5.0))
