"""
What knowing the dependence can save, and what ignoring it can cost.

map      equal items and unit costs over a grid of P, latent spread, mean
         demand per item and shared fraction f: cost of the robust plan,
         best plan found for the true f, lower bound on the optimum for that f
matched  the grid of `map` with unequal items: same number, spread and average demand,
         with a lower bound on the cost of the best plan; up to ten items the exact search
         is tried when the bound does not already prove the plan optimal
events   shared supply events: plan that knows the events hit every item
         together against the robust plan for the same marginals
negative cover of robust plans under negatively dependent and worst-case laws
rates    error of the failure rates against ignorance of the dependence, both in cost
         and in cover: plans made with rates 5 % too high or too low, on the grid of
         `map` and `matched` and on the ship; `even` is the rate error that
         takes as much cover as the worst dependence; `load`, for estimated rates
both     what the dependence saves when the rates come from a record of T periods too
gamma    as `matched` with gamma multipliers of the same variance, for the problems of
         record_check.py, with the loads of the record for estimated rates and for estimated
         rates and shape

    python dependence_value.py map|matched|events|negative|rates|both|gamma [--workers 6]
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from jointspares import (bonferroni_plan, one_factor, poisson_lognormal, quantile_plan, reach,  # noqa: E402
                         robust_plan, with_events)
from jointspares.budget import record_load, together  # noqa: E402
from jointspares.laws import lattice, negative_binomial, poisson_cdf_table, poisson_lognormal_cdf  # noqa: E402
from jointspares.mixture import GammaFactor, LazyFactor  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
SEED = 20261228


def equal_refs(args):
    """Equal items with unit cost: stocks differ by at most one unit in the
    plans searched, k items at n + 1 and the rest at n."""
    P, sig, lam, level = args
    law = poisson_lognormal(lam, sig, tail=0.02 * (1 - level) / P)
    laws = [law] * P
    r = robust_plan(laws, np.ones(P), level)
    q = quantile_plan(laws, level)
    base = dict(P=P, sigma=sig, lam=lam, level=level, robust=int(r.value), quantile=int(q.sum()),
                bonferroni=int(bonferroni_plan(laws, np.ones(P), level).value))
    out = []
    sm = int(r.plan.max()) + 2
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        m = one_factor([lam], [sig], f, smax=[sm])
        G = np.maximum(m.G[0], 1e-300)
        L = np.log(G)

        def cover(tot):
            n, k = divmod(tot, P)
            if n + 1 > sm:
                return 1.0
            return float(m.w @ np.exp((P - k) * L[:, n] + k * L[:, n + 1]))

        u = int(q.sum())
        while cover(u) < level:
            u += 1
        # Hoelder with equal exponents is exact for equal stocks, so the bound is the
        # convex relaxation over mixtures of n
        h = -np.log(m.w @ G ** P) / P
        A = -math.log(level)
        lb = 0.0
        s = np.arange(sm + 1)
        for mu in np.exp(np.linspace(-6, 16, 600)):
            lb = max(lb, P * np.min(s + mu * h) - mu * A)
        lb = max(int(q.sum()), math.ceil(lb - 1e-7))
        n, k = divmod(int(r.value), P)
        out.append(dict(base, f=f, units=u, bound=lb, cover_robust=cover(int(r.value))))
    return out


def run_map(workers):
    jobs = [(P, s, l, g) for P in (4, 10, 25, 50, 100) for s in (0.3, 0.6, 0.9, 1.2)
            for l in (0.1, 0.3, 1.0, 3.0, 10.0) for g in (0.95, 0.99)]
    with Pool(workers) as p:
        rows = [r for x in p.imap_unordered(equal_refs, jobs[::-1]) for r in x]
    T = pd.DataFrame(rows).sort_values(["level", "P", "sigma", "lam", "f"])
    T.to_csv(os.path.join(OUT, "dependence_map.csv"), index=False)
    T["saving"] = 1 - T.units / T.robust
    T["window"] = 1 - T["quantile"] / T.robust
    for g in (0.95, 0.99):
        print(g)
        print(T[(T.level == g) & (T.f == 1)].pivot_table(index=["P", "sigma"], columns="lam", values="saving").round(3))
    print("bonferroni same", (T.bonferroni == T.robust).mean(), (T.bonferroni - T.robust).max())
    print("bound gap", ((T.units - T.bound) / T.units).describe())


MATCHED = [(P, s, l, g, i) for P in (4, 10, 25, 50, 100) for s in (0.3, 0.6, 0.9, 1.2) for l in (0.1, 0.3, 1.0, 3.0, 10.0)
           for g in (0.95, 0.99) for i in range(10)]
FRESH = 5                       # earlier draws served to develop the method


def matched_instance(P, sig, mean, level, i):
    rng = np.random.default_rng([SEED, 11, P, int(10 * sig), int(100 * mean), int(1000 * level), i])
    lam = np.exp(rng.normal(0, 1, P))
    return mean * lam / lam.mean(), np.round(np.exp(rng.uniform(0, math.log(20), P)))


def matched_case(args, shape=None):
    """`shape`: of the gamma multipliers, lognormal if it is not given."""
    P, sig, mean, level, i = args
    lam, cost = matched_instance(*args)
    law = (lambda v, **k: poisson_lognormal(v, sig, **k)) if shape is None else (lambda v, **k: negative_binomial(v, shape, **k))
    laws = [law(v, tail=0.02 * (1 - level) / P) for v in lam]
    r, q = robust_plan(laws, cost, level), quantile_plan(laws, level)
    out = []
    for f in (0.25, 0.5, 1.0):
        t = time.perf_counter()
        longest = reach(laws, cost, level, r.value).max() if P <= 10 else 0
        longest = max(int(r.plan.max()) + 3, int(longest))
        m = LazyFactor(lam, sig, f, longest) if shape is None else GammaFactor(lam, shape, f, longest)
        s = m.reduce(m.greedy(cost, level, q), cost, level)
        # the search downwards seldom helps and is slow when the plans are thousands of units apart
        if (r.plan - q).sum() < 3000:
            s = min((s, m.reduce(r.plan, cost, level)), key=lambda x: cost @ x)
        search, bound = float(cost @ s), m.holder_bound(cost, level, s, q, unit=1)
        solved = bound == search
        if P <= 10 and not solved:
            e = m.exact(cost, level, s, seconds=30)
            s, solved = e.plan, e.optimal
        seconds, quick = time.perf_counter() - t, m.by_budget(cost, level, laws)
        if quick.value < cost @ s:
            s, solved = quick.plan, bound == quick.value
        plan = float(cost @ s)
        assert bound <= plan
        theta = [together(laws, x, m.cover(x)) for x in (r.plan, s)]
        out.append(dict(P=P, sigma=sig, lam=mean, level=level, rep=i, f=f, robust=r.value, quantile=float(cost @ q), search=search, plan=plan,
                        solved=solved, bound=plan if solved else bound, cover_plan=m.cover(s), seconds=seconds, budget=quick.value,
                        budget_solves=quick.labels, budget_seconds=quick.seconds, theta=theta[0], theta_plan=theta[1]))
    return out


def run_matched(workers):
    rows = []
    with Pool(workers) as p:
        for k, x in enumerate(p.imap_unordered(matched_case, MATCHED[::-1])):
            rows += x
            if k % 100 == 0:
                print(k, len(MATCHED), flush=True)
    T = pd.DataFrame(rows).sort_values(["level", "f", "P", "sigma", "lam", "rep"])
    T.to_csv(os.path.join(OUT, "dependence_matched.csv"), index=False)
    T["saving"], T["limit"] = 1 - T.plan / T.robust, 1 - T.bound / T.robust
    print(T.groupby(["level", "f"])[["saving", "limit"]].agg(["mean", "max"]).round(4).to_string())
    print(T.groupby(["level", "f", "P"]).saving.mean().unstack().round(4).to_string())
    e = T[T.solved]
    print("solved", T.groupby(["P", "f"]).solved.mean().to_dict(), "search", (e["search"] / e.plan - 1).describe().to_dict())
    print("cover", (T.cover_plan - T.level).min(), "gap", (1 - T.bound / T.plan).describe().to_dict())


def gamma_case(args):
    P, sig, mean, level, i = args
    lam, cost = matched_instance(*args)
    shape = 1 / math.expm1(sig ** 2)
    laws = [negative_binomial(v, shape) for v in lam]
    plan = robust_plan(laws, cost, level).plan
    known, load = (record_load(laws, plan, 1 / lam + 1 / shape, s) for s in (None, shape))
    alone = together(laws, plan, math.prod(l.cdf(int(k)) for l, k in zip(laws, plan)))
    return [dict(x, known=known, load=load, independent=alone) for x in matched_case(args, shape)]


def run_gamma(workers):
    jobs = [c for c in MATCHED if c[4] >= FRESH]
    with Pool(workers) as p:
        T = pd.DataFrame([r for x in p.map(gamma_case, jobs[::-1], chunksize=1)[::-1] for r in x])
    T.to_csv(os.path.join(OUT, "dependence_gamma.csv"), index=False)
    T["saving"], T["limit"] = 1 - T.plan / T.robust, 1 - T.bound / T.robust
    print(T.groupby(["f", "sigma"])[["saving", "limit", "theta", "load", "solved"]].mean().round(4).to_string())
    print("cover", (T.cover_plan - T.level).min())


def event_case(args):
    P, q, share_loss, lam = args
    sig, level = 0.6, 0.99
    N = 1000
    base = [poisson_lognormal(lam, sig, tail=0.02 * (1 - level) / P)] * P
    rate = -math.log1p(-q) if q else 0.0
    a = share_loss / N
    law = with_events(base[0], N, a, rate)
    r = robust_plan([law] * P, np.ones(P), level)
    sm = int(r.plan.max()) + 2
    m = one_factor([lam], [sig], 0.0, smax=[sm]).with_events([N], a, rate) if q else one_factor([lam], [sig], 0.0, smax=[sm])
    L = np.log(np.maximum(m.G[0], 1e-300))

    def cover(tot):
        n, k = divmod(tot, P)
        return 1.0 if n + 1 > sm else float(m.w @ np.exp((P - k) * L[:, n] + k * L[:, n + 1]))

    u = 0
    while cover(u) < level:
        u += 1
    r0 = robust_plan(base, np.ones(P), level)
    return dict(P=P, q=q, loss=share_loss, lam=lam, robust=int(r.value), known=u, no_event=int(r0.value),
                cover_robust=cover(int(r.value)), cover_no_event=cover(int(r0.value)),
                quantile=int(P * law.quantile(level)))


def run_events(workers):
    jobs = [(P, q, l, lam) for P in (4, 10, 50) for q in (0, .002, .005, .01, .015, .02, .03, .05, .1, .2, .5)
            for l in (0.5, 2.0, 5.0) for lam in (0.1, 1.0)]
    with Pool(workers) as p:
        T = pd.DataFrame(p.map(event_case, jobs, chunksize=2))
    T.to_csv(os.path.join(OUT, "dependence_events.csv"), index=False)
    T["saving"] = 1 - T.known / T.robust
    print(T.pivot_table(index=["P", "lam", "loss"], columns="q", values="saving").round(2).to_string())
    print(T.pivot_table(index=["P", "lam", "loss"], columns="q", values="cover_no_event").round(3).to_string())
    print("robust cover min", T.cover_robust.min())


def negative_case(args):
    P, level, lam, sig = args
    rng = np.random.default_rng([SEED, 9, P, int(1000 * level), int(100 * lam)])
    laws = [poisson_lognormal(lam, sig, tail=0.02 * (1 - level) / P)] * P
    r = robust_plan(laws, np.ones(P), level)
    miss = sum(1 - l.F[k] for l, k in zip(laws, r.plan))
    prod = math.prod(l.F[k] for l, k in zip(laws, r.plan))
    # latent normals with the most negative common correlation, -1/(P-1): v = z - mean(z)
    R = 400000
    acc = []
    x = np.linspace(-9, 9, 4001)
    tab = {int(k): poisson_cdf_table(lam * np.exp(sig * x - sig ** 2 / 2), int(k))[:, -1] for k in set(r.plan)}
    for _ in range(max(1, P // 25)):
        z = rng.standard_normal((R // max(1, P // 25), P))
        v = (z - z.mean(axis=1, keepdims=True)) * math.sqrt(P / (P - 1))
        prodg = np.ones(len(v))
        for p in range(P):
            prodg *= np.interp(v[:, p], x, tab[int(r.plan[p])])
        acc.append(prodg)
    acc = np.concatenate(acc)
    return dict(P=P, level=level, lam=lam, sigma=sig, product=prod, latent_negative=float(acc.mean()),
                latent_negative_se=float(acc.std() / math.sqrt(len(acc))), worst=1 - miss, floor=1 + math.log(level))


def run_negative(workers):
    jobs = [(P, g, l, 0.9) for P in (2, 7, 25, 100) for g in (0.95, 0.975, 0.99, 0.999) for l in (0.3, 3.0)]
    with Pool(workers) as p:
        T = pd.DataFrame(p.map(negative_case, jobs, chunksize=1))
    T.to_csv(os.path.join(OUT, "dependence_negative.csv"), index=False)
    print(T.round(5).to_string())
    assert (T.worst >= T.floor - 1e-12).all()


ERROR = 0.05


def rate_variance(lam, sigma, periods):
    """The log of a mean demand estimated by maximum likelihood from `periods` earlier periods,
    each with its own multiplier, with sigma known. To first order: its variance, and twice how
    far the mean of its posterior lies below the estimate, with a flat prior. From the first
    three derivatives of the likelihood, which are moments of the multiplier given the count."""
    x = np.linspace(-9, 9, 3001)
    w = np.exp(-x ** 2 / 2)
    mu = lam * np.exp(sigma * x - sigma ** 2 / 2)
    top = lam * math.exp(6 * sigma)
    top += 12 * math.sqrt(top) + 40
    y = np.arange(min(top, 300))                         # every count up to 300, a trapezoidal sum beyond
    if top > 300:
        y = np.r_[y, np.unique(np.geomspace(300, top, int(100 * math.log(top / 300)) + 2).astype(int))]
    step = np.r_[1.0, np.diff(y)]
    step = (step + np.r_[step[1:], 1.0]) / 2
    p = np.exp(y[:, None] * np.log(mu) - mu - gammaln(y + 1)[:, None]) * (w / w.sum())
    q = np.maximum(p.sum(axis=1), 1e-300)
    m1, m2, m3 = (p @ mu / q, p @ mu ** 2 / q, p @ mu ** 3 / q)
    v = m2 - m1 ** 2
    first, third = y - m1, 3 * v - m1 - (m3 - 3 * m1 * m2 + 2 * m1 ** 3)
    q = step * q
    information = float(q @ first ** 2)
    return 1 / (periods * information), float(-q @ third) / (periods * information ** 2)


def rate_case(a):
    """Relative cost of planning with rates 5 % too high or too low, and cover left when they
    are 5 % too low, against the cover left by the worst dependence."""
    kind, key, lam, sig, cost, level = a
    P, same = len(lam), not np.ptp(lam)

    def laws(k=1.0):
        tail = 0.02 * (1 - level) / P
        return [poisson_lognormal(k * lam[0], sig, tail=tail)] * P if same else [poisson_lognormal(k * l, sig, tail=tail) for l in lam]

    def cover(plan, k):
        if same:
            return math.prod(poisson_lognormal_cdf(k * lam[0], sig, s) ** n for s, n in zip(*np.unique(plan, return_counts=True)))
        return math.prod(poisson_lognormal_cdf(k * l, sig, s) for l, s in zip(lam, plan))

    true = laws()
    r = robust_plan(true, cost, level)
    F = np.array([l.cdf(k) for l, k in zip(true, r.plan)])
    out = dict(kind=kind, **key, level=level, cost=r.value, cover=float(F.prod()), worst=float(1 - np.sum(1 - F)))
    out["extra_5"], out["less_5"] = (robust_plan(laws(k), cost, level).value / r.value - 1 for k in (1 + ERROR, 1 / (1 + ERROR)))
    out["cover_5"] = cover(r.plan, 1 + ERROR)            # the same plan when the rates turn out to be higher
    out["load"] = record_load(true, r.plan, np.array([rate_variance(l, sig, 1)[0] for l in (lam[:1] if same else lam)]))
    out["independent"] = float((1 - F).sum() / (1 - F.prod()))
    a, b = 0.0, 0.05
    for _ in range(18):
        e = (a + b) / 2
        a, b = (e, b) if cover(r.plan, 1 + e) > out["worst"] else (a, e)
    out["even"] = b
    return out


def run_rates(workers):
    from ship_case import COST, RATE
    jobs = [("map", dict(P=P, sigma=s, lam=l), np.full(P, l), s, np.ones(P), g) for P in (4, 10, 25, 50, 100)
            for s in (0.3, 0.6, 0.9, 1.2) for l in (0.1, 0.3, 1.0, 3.0, 10.0) for g in (0.95, 0.99)]
    for P, s, l, g, i in MATCHED:
        lam, cost = matched_instance(P, s, l, g, i)
        jobs.append(("matched", dict(P=P, sigma=s, lam=l, rep=i), lam, s, cost, g))
    jobs += [("ship", dict(P=7, sigma=s, days=d), RATE * d, s, COST, 0.99) for d in (7, 14, 28, 56) for s in (0.3, 0.6, 0.9, 1.2)]
    jobs += [("ship", dict(P=7, sigma=0.6, days=14), RATE * 14, 0.6, COST, g) for g in (0.95, 0.975, 0.999)]
    with Pool(workers) as p:
        T = pd.DataFrame(p.map(rate_case, jobs[::-1], chunksize=2)[::-1])
    T.to_csv(os.path.join(OUT, "dependence_rates.csv"), index=False)
    T["ratio"] = (T.cover - T.cover_5) / (T.cover - T.worst)
    print(T.groupby(["kind", "level"])[[c for c in T if c.startswith(("extra", "less", "load", "cover_", "ratio", "even"))]].median().round(4).T.to_string())


def both_case(a):
    """Saving of a known shared fraction of the variance with the predictive laws after T periods."""
    P, sig, mean, level, i = a
    lam, cost = matched_instance(*a)
    one, out = np.array([rate_variance(l, sig, 1) for l in lam]), []
    for T in (25, 50, 100, 250, 1000, np.inf):
        var, lag = (one / T).T
        m, wide = lam * np.exp((var - lag) / 2), np.sqrt(sig ** 2 + var)
        laws = [poisson_lognormal(l, v, tail=0.02 * (1 - level) / P) for l, v in zip(m, wide)]
        r = robust_plan(laws, cost, level)
        for f in (0.25, 0.5, 1.0):
            joint = one_factor(m, wide, f * sig ** 2 / wide ** 2, smax=[int(1.2 * k) + 6 for k in r.plan])
            best = joint.by_budget(cost, level, laws).value
            if f == 1:                                      # the iteration alone is unreliable here
                best = min(best, float(cost @ joint.reduce(r.plan, cost, level)))
            out.append(dict(P=P, sigma=sig, lam=mean, level=level, rep=i, f=f, T=T, robust=r.value, joint=best,
                            theta=together(laws, r.plan, joint.cover(r.plan))))
    return out


def run_both(workers):
    jobs = [c for c in MATCHED if c[0] <= 25 and FRESH <= c[4] < FRESH + 2]
    with Pool(workers) as p:
        T = pd.DataFrame([r for x in p.map(both_case, jobs[::-1], chunksize=1)[::-1] for r in x])
    T.to_csv(os.path.join(OUT, "dependence_both.csv"), index=False)
    T["save"] = 1 - T.joint / T.robust
    print(T.pivot_table(index=["level", "f"], columns="T", values=["save", "theta"]).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("map", "matched", "events", "negative", "rates", "both", "gamma"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    dict(map=run_map, matched=run_matched, events=run_events, negative=run_negative, rates=run_rates, both=run_both, gamma=run_gamma)[a.part](a.workers)
