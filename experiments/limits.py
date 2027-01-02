"""
Small exact examples of what the bounds say and where they stop applying.

floor    least cover of an independence plan over every dependence, by target and P
pooled   two items that can replace each other, drawing on one stock: cover and
         expected shortage of the pooled stock against the shared fraction f
opposed  a shared factor that raises one demand and lowers the other
rates    cover lost to an error in the failure rates, against the worst dependence
weak     break-even record over T* as the dependence vanishes, in a case without simulation:
         equal items, log-linear tails with known slope, normal errors in the log tails and
         a normal copula with one factor

    python limits.py            writes data/v3/limits.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm, poisson, qmc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from jointspares import poisson_lognormal, robust_plan  # noqa: E402
from jointspares.laws import lattice  # noqa: E402


def floor():
    return [dict(level=g, P=P, floor=1 - P * (1 - g ** (1 / P)), limit=1 + math.log(g))
            for g in (0.95, 0.975, 0.99, 0.999) for P in (2, 7, 50)]


def pooled(lam=3.0, sigma=0.6, level=0.99):
    x, w = lattice(step=0.05)
    own = lambda f: np.exp(sigma * math.sqrt(1 - f) * x)[None, :] * np.exp(sigma * math.sqrt(f) * x)[:, None] * lam * math.exp(-sigma ** 2 / 2)
    out, S = [], None
    s = np.arange(200)
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        # Poisson mean of each item given the shared factor (rows) and its own (columns)
        m = own(f)
        pmf = np.einsum("j,ijs->is", w, poisson.pmf(s[None, None, :], m[:, :, None]))
        tot = np.array([np.convolve(a, a)[:200] for a in pmf])
        cdf = np.cumsum(w @ tot)
        if S is None:
            S = int(np.argmax(cdf >= level))
        joint = np.cumsum(pmf, axis=1)
        out.append(dict(f=f, stock=S, cover=float(cdf[S]), shortage=float(2 * lam - np.sum(1 - cdf[:S])),
                        stock_needed=int(np.argmax(cdf >= level)), separate=float(w @ joint[:, 10] ** 2)))
    return out


def opposed(lam=1.0, sigma=0.6, level=0.99):
    law = poisson_lognormal(lam, sigma)
    s = robust_plan([law, law], np.ones(2), level).plan
    x, w = lattice(step=0.05)
    a, b = (poisson.cdf(k, lam * np.exp(t * sigma * x - sigma ** 2 / 2)) for k, t in zip(s, (1, -1)))
    F = [law.cdf(k) for k in s]
    return dict(plan=s.tolist(), product=F[0] * F[1], opposed=float(w @ (a * b)), floor=F[0] + F[1] - 1)


def rates(level=0.99):
    from ship_case import COST, RATE
    laws = [poisson_lognormal(l, 0.6) for l in RATE * 14]
    s = robust_plan(laws, COST, level).plan
    F = np.array([l.cdf(k) for l, k in zip(laws, s)])
    out = dict(product=float(F.prod()), worst_dependence=float(1 - np.sum(1 - F)))
    for e in (0.05, 0.1, 0.25, 0.5):
        G = [poisson_lognormal((1 + e) * l, 0.6).cdf(k) for l, k in zip(RATE * 14, s)]
        out[f"rates +{100 * e:.0f} %"] = float(np.prod(G))
    return out


def weak(levels=(0.95, 0.99, 0.999), rhos=(0.02, 0.1, 0.4), P=5, var=4.0):
    """`var` / T is the variance of each estimated log tail, so the load is var / 2."""
    z, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()

    def cover(q, r):
        c = norm.isf(q)[..., None]
        return np.exp(np.log(norm.cdf((c - math.sqrt(r) * z) / math.sqrt(1 - r))).sum(axis=-2)) @ w

    e = norm.ppf(qmc.Sobol(P, seed=3).random_base2(11).clip(1e-9, 1 - 1e-9))
    e = np.vstack([e, -e])
    out = []
    for g in levels:
        q = 1 - g ** (1 / P)                                        # risk of each item in the independence plan
        for r in rhos:
            J = cover(np.full(P, q), r)
            gain = (1 - g) / (1 - J)                                # theta over its value for independent items
            cut = math.log(brentq(lambda x: cover(np.full(P, x), r) - g, q, 0.5) / q)       # saving, in logs of the risk
            short = lambda t: cover(np.minimum(q * np.exp(-math.sqrt(var / math.exp(t)) * e - cut), 0.9), r).mean() - J
            out.append(dict(level=g, rho=r, gain=gain, ratio=math.exp(brentq(short, 0, 14)) * (gain - 1) / (var / 2)))
    return out


if __name__ == "__main__":
    r = dict(floor=floor(), pooled=pooled(), opposed=opposed(), rates=rates(), weak=weak())
    json.dump(r, open(os.path.join(HERE, "..", "data", "v3", "limits.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))
