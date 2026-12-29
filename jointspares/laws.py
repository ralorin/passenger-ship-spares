"""
Marginal laws of the demand of one item over the horizon.

A Law holds the distribution function on 0..smax. For the Poisson-lognormal law
the value comes from the trapezoidal rule on a lattice of the latent normal.
`bracket` encloses it with a bound of the error of the rule known beforehand
(`trapezoid_error`) plus an allowance for floating-point arithmetic. `riemann_bracket`
is a slower enclosure that uses only monotonicity and serves as a check.
"""
import math

import numpy as np
from scipy.special import gammaincc, gammaln, ndtr, ndtri
from scipy.stats import binom, nbinom, poisson

STEP = 0.2          # lattice step of the latent normal, in standard deviations
HALF = 9.0          # half-width
ROUNDING = 1e-12    # allowance for rounding in the sums, see Law.error


def lattice(step=STEP, half=HALF, sd=None, smax=None):
    """Nodes and weights. The Poisson distribution function at s, seen as a function
    of the latent normal, drops over a width of about 1 / (sd sqrt(s)); given sd and
    smax the step is kept below 0.8 of it, which leaves an error near 1e-13."""
    if sd is not None and sd > 0:
        step = min(step, 0.8 / (sd * math.sqrt(smax + 1.0)))
    k = int(math.ceil(half / step))
    z = np.arange(-k, k + 1) * step
    w = np.exp(-0.5 * z * z)
    return z, w / w.sum()


def trapezoid_error(step, sd, s):
    """Bound of the error of the trapezoidal rule with this step for E F(s; m exp(sd v)),
    v standard normal, whatever m > 0. Also valid for a product of such functions
    of the same v, with arrays sd and s.

    In the strip |Im v| <= a the integrand is analytic and its modulus is at most
    the normal density times exp(a^2 / 2) prod cos(sd a)^(-s), because the Poisson
    distribution function at a complex mean m e^(i t) is at most cos(t)^(-s) in
    modulus. The bound 2 M / (exp(2 pi a / step) - 1) for analytic functions follows;
    it is minimised over a grid of a."""
    sd, s = np.atleast_1d(sd).astype(float), np.atleast_1d(s).astype(float)
    if sd.max() <= 0:
        return 0.0
    a = np.linspace(0.01, min(math.pi / (2 * sd.max()) * 0.995, 12.0), 400)
    lm = a ** 2 / 2 - s @ np.log(np.cos(sd[:, None] * a))
    return float(np.exp(np.min(math.log(2) + lm - 2 * math.pi * a / step - np.log1p(-np.exp(-2 * math.pi * a / step)))))


def poisson_cdf_table(mu, smax):
    """F(s; mu) for s = 0..smax, shape mu.shape + (smax + 1,)."""
    mu = np.asarray(mu, float)
    if smax > 400:                               # exp(-mu) may underflow: go through logarithms
        s = np.arange(smax + 1)
        p = np.exp(s * np.log(np.maximum(mu, 1e-300))[..., None] - mu[..., None] - gammaln(s + 1.0))
        return np.minimum(np.cumsum(p, axis=-1), 1.0)
    out = np.empty((smax + 1,) + mu.shape)       # exp(-mu) = 0 only where the value is below 1e-30
    f = np.exp(-mu)
    out[0] = f
    for s in range(1, smax + 1):
        f = f * mu / s
        out[s] = out[s - 1] + f
    return np.minimum(np.moveaxis(out, 0, -1), 1.0)


def poisson_cdf_at(mu, s):
    """F(s; mu) at one s for an array of means."""
    if s > 150 or mu.max() > 600:
        return gammaincc(s + 1.0, mu)
    f = np.exp(-mu)
    out = f.copy()
    for k in range(1, int(s) + 1):
        f *= mu / k
        out += f
    return np.minimum(out, 1.0)


def mixed_poisson_cdf(w, mu, smax):
    """sum_i w_i F(s; mu_i) for s = 0..smax, summing the mixed probabilities in blocks."""
    p = np.empty(smax + 1)
    if mu.max() < 600:                      # exp(-mu) does not underflow: use the recurrence
        f = w * np.exp(-mu)
        p[0] = f.sum()
        for k in range(1, smax + 1):
            f *= mu / k
            p[k] = f.sum()
        return np.cumsum(p)
    logmu, reach = np.log(np.maximum(mu, 1e-300)), 12 * np.sqrt(mu) + 60
    for a in range(0, smax + 1, 256):       # means farther away than `reach` add less than e^-72
        s = np.arange(a, min(a + 256, smax + 1))
        k = np.flatnonzero((mu + reach > s[0]) & (mu - reach < s[-1]))
        p[s] = np.exp(s[:, None] * logmu[k] - mu[k] - gammaln(s + 1.0)[:, None]) @ w[k]
    return np.cumsum(p)


class Law:
    """Distribution function F[0..smax] of an integer demand; `error(s)`, if given,
    bounds the error of F[s], and `extend(smax)` gives a longer table."""

    def __init__(self, F, mean=None, name="", error=None, extend=None):
        F = np.minimum(np.maximum.accumulate(np.asarray(F, float)), 1.0)
        self.F, self.mean, self.name, self._error, self.extend = F, mean, name, error, extend

    @property
    def smax(self):
        return len(self.F) - 1

    def cdf(self, s):
        if s <= self.smax:
            return float(self.F[s])
        if self.extend:
            return self.extend(int(s)).cdf(s)
        if self.F[-1] < 1 - 1e-12:
            raise ValueError(f"law {self.name!r} tabulated only up to {self.smax}")
        return 1.0

    def quantile(self, level):
        k = int(np.searchsorted(self.F, level, side="left"))
        if k > self.smax:
            raise ValueError(f"law {self.name!r} tabulated only up to F = {self.F[-1]:.6f}")
        return k

    def penalty(self):
        """-log F, the separable cost of the joint constraint."""
        with np.errstate(divide="ignore"):
            return -np.log(self.F)

    def error(self, s):
        """Bound of the quadrature error of F(s) plus an allowance for rounding. The terms
        come from exponents of size s log s, so their relative error grows with it. The
        allowance is not proved; the tests compare it with 30-digit values."""
        s = int(s)
        return ROUNDING + 2.2e-16 * s * math.log1p(s) + (self._error(s) if self._error else 0.0)

    def bracket(self, s):
        """Lower and upper bound of F(s)."""
        e = self.error(s)
        return self.cdf(s) - e, min(self.cdf(s) + e, 1.0)

    def shortage(self):
        """E (Y - s)^+ for s = 0..smax; needs the mean."""
        if self.mean is None:
            raise ValueError("mean not set")
        return np.maximum(self.mean - np.r_[0.0, np.cumsum(1.0 - self.F)[:-1]], 0.0)


def _smax(mean, var, tail):
    return int(math.ceil(mean + 10 * math.sqrt(var) + 12 - 2 * math.log10(max(tail, 1e-300))))


def poisson_lognormal(lam, sigma, smax=None, tail=1e-7):
    """Y | v ~ Poisson(lam exp(sigma v - sigma^2 / 2)), v standard normal; E Y = lam."""
    lam, sigma = float(lam), float(sigma)
    if smax is None:
        # P(Y > smax) <= P(v > z) + P(Poisson(rate at z) > smax), half the tail each
        top = lam * math.exp(sigma * float(-ndtri(tail / 2)) - sigma ** 2 / 2)
        smax = int(poisson.isf(tail / 2, top)) + 1
    z, w = lattice(sd=sigma, smax=smax)
    F = mixed_poisson_cdf(w, lam * np.exp(sigma * z - sigma ** 2 / 2), smax)

    h = z[1] - z[0]
    return Law(F, mean=lam, name=f"PLN({lam:.4g},{sigma:.3g})",
               error=lambda s: trapezoid_error(h, sigma, s) + 3 * float(ndtr(-HALF)),
               extend=lambda smax: poisson_lognormal(lam, sigma, smax=smax))


def poisson_lognormal_cdf(lam, sigma, s):
    """F(s) of the same law at one s, without the table."""
    z, w = lattice(sd=sigma, smax=s)
    return float(w @ poisson_cdf_at(lam * np.exp(sigma * z - sigma ** 2 / 2), int(s)))


def riemann_bracket(lam, sigma, s, n=100000):
    """F(s) of the Poisson-lognormal law between the left and right Riemann sums,
    with exact normal weights, of a decreasing function of the latent variable."""
    x = np.linspace(-HALF, HALF, n + 1)
    P = np.diff(ndtr(x))
    h = gammaincc(s + 1.0, lam * np.exp(sigma * x - sigma ** 2 / 2))
    lo = float(P @ h[1:])                              # upper tail counted as zero
    hi = float(P @ h[:-1]) + 2 * float(ndtr(-HALF))    # both tails counted as one
    return lo, min(hi, 1.0)


def poisson_law(lam, smax=None, tail=1e-7):
    lam = float(lam)
    smax = _smax(lam, lam, tail) if smax is None else smax
    return Law(poisson.cdf(np.arange(smax + 1), lam), mean=lam, name=f"Pois({lam:.4g})",
               extend=lambda smax: poisson_law(lam, smax=smax))


def negative_binomial(mean, phi, smax=None, tail=1e-7):
    """Gamma-Poisson count with shape phi."""
    mean, phi = float(mean), float(phi)
    smax = _smax(mean, mean + mean ** 2 / phi, tail) if smax is None else smax
    return Law(nbinom.cdf(np.arange(smax + 1), phi, phi / (phi + mean)), mean=mean,
               name=f"NB({mean:.4g},{phi:.3g})", extend=lambda smax: negative_binomial(mean, phi, smax=smax))


def from_draws(y, smax=None):
    """Empirical law of integer draws."""
    y = np.asarray(y).astype(int)
    smax = int(y.max()) if smax is None else smax
    c = np.bincount(np.minimum(y, smax + 1), minlength=smax + 2)[:smax + 1]
    return Law(np.cumsum(c) / len(y), mean=float(y.mean()), name="draws")


def event_pmf(installed, share, conc, kmax, smax):
    """Laws of the units lost in k = 0..kmax common events, shape (kmax + 1, smax + 1).

    Each event fails Binomial(installed, share) units; with a finite `conc` the
    share is Beta(conc share, conc (1 - share)) and independent between events."""
    s = np.arange(smax + 1)
    if conc is None:
        one = binom.pmf(s, installed, share)
    else:
        from scipy.stats import betabinom
        one = betabinom.pmf(s, installed, conc * share, conc * (1 - share))
    out = [np.r_[1.0, np.zeros(smax)]]
    for _ in range(kmax):
        out.append(np.convolve(out[-1], one)[:smax + 1])
    return np.array(out)


def with_events(law, installed, share, events_mean, conc=None, kmax=None):
    """Law of the demand plus the units lost in a Poisson number of common events."""
    if events_mean <= 0 or share <= 0:
        return law
    kmax = int(poisson.ppf(1 - 1e-10, events_mean)) + 1 if kmax is None else kmax
    extra = int(kmax * (installed * share + 8 * math.sqrt(installed * share) + 6))
    f = np.diff(np.r_[0.0, law.F])
    smax = law.smax + extra
    f = np.r_[f, np.zeros(extra)]
    pk = poisson.pmf(np.arange(kmax + 1), events_mean)
    mix = pk @ event_pmf(installed, share, conc, kmax, smax)
    F = np.cumsum(np.convolve(f, mix)[:smax + 1])
    mean = None if law.mean is None else law.mean + events_mean * installed * share
    # an entry s needs the law without events only up to s
    longer = lambda smax: with_events(law.extend(smax), installed, share, events_mean, conc, kmax)
    return Law(F, mean=mean, name=law.name + "+events", extend=longer if law.extend else None)
