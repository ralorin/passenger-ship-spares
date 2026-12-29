"""
The risk budget of a joint target.

The sum of the shortage probabilities of a plan is the mean number of items short. The
joint cover reaches the target when that sum is at most (1 - target) times theta, the
mean number of items short in the periods with a shortage. Laws estimated from T periods
cost as much as if the same budget were divided by 1 + G / T, with G the load of the record.
`response_load` gives G to first order. `record_load` is the simple form, which takes the slope
of every log tail as known and is larger for Poisson and negative binomial demands.
"""
import math

import numpy as np
from scipy.special import digamma
from scipy.stats import nbinom

from .laws import negative_binomial


def together(laws, plan, cover):
    """theta, from the marginal laws and the joint cover of the plan."""
    return float(sum(1.0 - l.cdf(int(k)) for l, k in zip(laws, plan)) / (1.0 - cover))


def record_load(laws, plan, nu, phi=None):
    """Half the variance of the log of the estimated shortage probabilities for one period on
    record, averaged over the items with those probabilities as weights. `nu`: variance of the
    log of each estimated mean demand, 1/mean for Poisson counts and 1/mean + 1/phi for negative
    binomial ones. `phi`: shape of negative binomial laws, if the record has to give it too; one
    shape is estimated from all the items. Its estimate and those of the means are uncorrelated."""
    s = np.asarray(plan, int)
    F = np.array([[l.cdf(k), l.cdf(k + 1)] for l, k in zip(laws, s)])
    q = 1 - F[:, 0]
    v = nu * ((s + 1) * (F[:, 1] - F[:, 0]) / q) ** 2        # mean d/d(mean) of a mixed Poisson tail
    if phi is not None:
        mean = np.array([l.mean for l in laws])
        tail = lambda f: np.log(nbinom.sf(s, f, f / (f + mean)))
        h = 1e-3
        v = v + ((tail(phi * math.exp(h)) - tail(phi * math.exp(-h))) / (2 * h)) ** 2 / sum(shape_information(m, phi) for m in mean)
    return float(q @ v / 2 / q.sum())


def response_load(laws_at, plan, nu, shape_nu=0.0, h=0.02):
    """The load from the variance that the estimates give to the cheapest plan, for one period on
    record, with derivatives by finite differences. `laws_at(mean, shape)`: laws of the items with
    those amounts added to the logs of their means and of their shape. `nu`, `shape_nu`: variances
    of the estimated logs. The second value keeps every item at its own risk."""
    def tails(mean=0.0, shape=0.0):
        return np.log([[1 - l.cdf(int(k) + d) if k + d >= 0 else 1.0 for d in (-1, 0, 1)] for l, k in zip(laws_at(mean, shape), plan)])

    L = tails()
    q, one, two = np.exp(L[:, 1]), (L[:, 2] - L[:, 0]) / 2, L[:, 2] - 2 * L[:, 1] + L[:, 0]
    g, a = -q * one, q * np.maximum(one ** 2 + two, 0.2 * one ** 2)        # slope and curvature of the risks
    total = np.zeros(2)
    for k, v in (("mean", nu), ("shape", shape_nu)):
        if not np.any(v):
            continue
        D = (tails(**{k: h}) - tails(**{k: -h})) / (2 * h)
        up, m = q * D[:, 1], q * (one * D[:, 1] + (D[:, 2] - D[:, 0]) / 2)
        r = (up + g * m / a) / np.sum(g ** 2 / a)                    # response of the log of the price of risk
        if k == "mean":
            move = (np.outer(g / a, r) - np.diag(m / a)) ** 2 @ v
        else:
            move = (g / a * r.sum() - m / a) ** 2 * v
        total += np.array([a @ move, a @ ((up / g) ** 2 * v)]) / 2 / q.sum()
    return total


def fitted_load(mean, phi, plan):
    """The load to first order when a negative binomial model with one shape is fitted to the
    counts of independent items with these means."""
    mean = np.asarray(mean, float)
    laws_at = lambda m, shape: [negative_binomial(l * math.exp(m), phi * math.exp(shape), tail=1e-9) for l in mean]
    return float(response_load(laws_at, plan, 1 / mean + 1 / phi, 1 / sum(shape_information(l, phi) for l in mean))[0])


def shape_information(mean, phi):
    """Fisher information of a negative binomial count about the log of its shape."""
    k = np.arange(nbinom.isf(1e-13, phi, phi / (phi + mean)) + 1)
    score = phi * (digamma(k + phi) - digamma(phi) + math.log(phi / (phi + mean)) + 1 - (k + phi) / (mean + phi))
    return float(nbinom.pmf(k, phi, phi / (phi + mean)) @ score ** 2)


def break_even(load, theta, apart=1.0):
    """Periods on record at which exact marginals and the dependence are worth the same. `apart` is
    the theta of the same plan if the items were independent, close to one at high targets."""
    return load / (theta / apart - 1.0) if theta > apart else np.inf
