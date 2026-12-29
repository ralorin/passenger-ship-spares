"""
Exact and heuristic plans from the marginals alone, from 2 to 250 items.

Per number of items, 48 instances: an L16 orthogonal array over service
level, horizon, latent spread, and the pair (cost type, demand type), times three
demand intensities. Methods:
  core      jointspares.robust_plan (dual bound, reduced costs, core enumeration)
  milp      the same knapsack as a binary programme, HiGHS, time limit
  greedy    marginal analysis; `trimmed` drops afterwards the units it can spare
  equal     every item at the common marginal level that meets the target
  bonf      optimum valid under every dependence
  dp        dynamic programme over the total cost (the costs are integers)
  bnb       branch and bound on the joint cover (jointspares.Mixture.exact), the
            routine that also takes dependent laws; up to 10 items
  quantile  each item at its own quantile (lower bound, usually infeasible)
Every plan is checked against the constraint. jointspares.certify then takes the plans
of the core method and checks, with the error bounds of the tables, that they hold for
the exact laws and that no cheaper plan does. `table_sec` is the time to tabulate the laws.

    python scaling.py [--workers 2] [--limit 30]        two workers leave the times undisturbed on four cores
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from jointspares import (Mixture, bonferroni_plan, certify, dp_plan, greedy_plan, milp_plan, poisson_lognormal, reach,  # noqa: E402
                         quantile_plan, robust_plan)

OUT = os.path.join(HERE, "..", "data", "v3")
SIZES = (2, 4, 7, 8, 10, 25, 50, 100, 250)
LEVELS = (0.95, 0.975, 0.99, 0.999)
DAYS = (7, 14, 28, 56)
SIGMAS = (0.3, 0.6, 0.9, 1.2)
INTENSITY = (0.03, 0.15, 0.6)          # mean failures per item and week
SEED = 20261227


def design():
    """L16: two factors and their Latin squares (Galois field of order 4)."""
    add = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    rows = []
    for a, b in itertools.product(range(4), range(4)):
        rows.append((a, b, add[a][b], add[mul[2][a]][b]))
    return rows


def instances():
    out = []
    for P in SIZES:
        for i, (a, b, c, d) in enumerate(design()):
            for k, m in enumerate(INTENSITY):
                out.append(dict(P=P, run=i, level=LEVELS[a], days=DAYS[b], sigma=SIGMAS[c],
                                costs=("equal", "unequal")[d // 2], demands=("equal", "unequal")[d % 2],
                                intensity=m, seed=[SEED, P, i, k]))
    return out


def build(c):
    rng = np.random.default_rng(c["seed"])
    P = c["P"]
    lam = np.full(P, c["intensity"]) if c["demands"] == "equal" else c["intensity"] * np.exp(rng.normal(0, 1, P) - 0.5)
    lam = lam * c["days"] / 7
    cost = np.ones(P) if c["costs"] == "equal" else np.round(np.exp(rng.uniform(0, math.log(50), P)))
    cache = {}
    laws = [cache.setdefault(l, poisson_lognormal(l, c["sigma"], tail=1e-3 * (1 - c["level"]) / P)) for l in lam]
    return lam, cost, laws


def equal_level(laws, level):
    P = len(laws)
    lo, hi = level, min(l.F[-1] for l in laws)
    f = lambda q: np.array([l.quantile(q) for l in laws])
    ok = lambda s: sum(math.log(l.F[k]) for l, k in zip(laws, s)) >= math.log(level)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(f(mid)) else (mid, hi)
    return f(hi)


def trim(laws, cost, level, s):
    """Removes units, the dearest first, while the target holds."""
    a, s = [l.penalty() for l in laws], s.copy()
    left = -math.log(level) - sum(a[p][s[p]] for p in range(len(s)))
    for p in np.argsort(-cost, kind="stable"):
        while s[p] > 0 and a[p][s[p] - 1] - a[p][s[p]] <= left:
            left -= a[p][s[p] - 1] - a[p][s[p]]
            s[p] -= 1
    return s


def one(args):
    c, limit = args
    t = time.perf_counter()
    lam, cost, laws = build(c)
    built = time.perf_counter() - t
    A = -math.log(c["level"])
    pen = lambda s: -sum(math.log(l.cdf(k)) for l, k in zip(laws, s))
    r = {k: v for k, v in c.items() if k != "seed"}
    r.update(mean_total=float(lam.sum()), table_sec=built, tables=len({id(l) for l in laws}))
    s = robust_plan(laws, cost, c["level"], seconds=limit)
    r.update(core_cost=s.value, core_sec=s.seconds, core_opt=s.optimal, core_gap=s.gap, core_labels=s.labels,
             core_refs=s.core, units=int(s.plan.sum()), dual=s.info["raw_bound"], cover=math.exp(-pen(s.plan)))
    x = certify(laws, cost, c["level"], s.plan, seconds=limit)
    r.update(cert_feasible=x["feasible"], cert_least=x["least_cost"], cert_width=x["width"])
    t = time.perf_counter()
    d = dp_plan(laws, cost, c["level"])
    r.update(dp_sec=time.perf_counter() - t, dp_cost=float(cost @ d), dp_ok=pen(d) <= A * (1 + 1e-9))
    b = bonferroni_plan(laws, cost, c["level"], seconds=limit)
    r.update(bonf_cost=b.value, bonf_opt=b.optimal, bonf_sec=b.seconds)
    t = time.perf_counter()
    g = greedy_plan(laws, cost, c["level"])
    r.update(greedy_sec=time.perf_counter() - t, greedy_cost=float(cost @ g), greedy_ok=pen(g) <= A)
    g2 = trim(laws, cost, c["level"], g)
    r.update(trimmed_cost=float(cost @ g2), trimmed_ok=pen(g2) <= A * (1 + 1e-12))
    e = equal_level(laws, c["level"])
    r.update(equal_cost=float(cost @ e), quantile_cost=float(cost @ quantile_plan(laws, c["level"])))
    r["quantile_cover"] = math.exp(-pen(quantile_plan(laws, c["level"])))
    plan, st, sec, lb = milp_plan(laws, cost, c["level"], limit)
    r.update(milp_status=st, milp_sec=sec, milp_bound=lb)
    if c["P"] <= 10:
        ends = reach(laws, cost, c["level"], float(cost @ g))
        m = Mixture(np.ones(1), [l.extend(max(int(k), l.smax)).F[None, :] for l, k in zip(laws, ends)])
        e = m.exact(cost, c["level"], g, seconds=limit)
        r.update(bnb_cost=e.value, bnb_done=e.optimal, bnb_sec=e.seconds, bnb_nodes=e.labels)
    if plan is not None:
        r.update(milp_cost=float(cost @ plan), milp_excess=pen(plan) / A - 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=float, default=30)
    a = ap.parse_args()
    jobs = [(c, a.limit) for c in instances()]
    t = time.time()
    with Pool(a.workers) as pool:
        rows = list(pool.imap_unordered(one, jobs[::-1], chunksize=1))
    T = pd.DataFrame(rows).sort_values(["P", "run", "intensity"])
    T.to_csv(os.path.join(OUT, "scaling.csv"), index=False)
    g = T.groupby("P")
    print(pd.DataFrame(dict(
        n=g.size(), solved=g.core_opt.mean(), sec_med=g.core_sec.median(), sec_max=g.core_sec.max(),
        gap=g.core_gap.max(), labels=g.core_labels.max(),
        greedy_med=(T.greedy_cost / T.core_cost - 1).groupby(T.P).median(),
        greedy_max=(T.greedy_cost / T.core_cost - 1).groupby(T.P).max(),
        trimmed_max=(T.trimmed_cost / T.core_cost - 1).groupby(T.P).max(),
        equal_med=(T.equal_cost / T.core_cost - 1).groupby(T.P).median(),
        bonf_max=(T.bonf_cost / T.core_cost - 1).groupby(T.P).max(),
        bonf_same=((T.bonf_cost - T.core_cost).abs() < 1e-6).groupby(T.P).mean(),
        milp_opt=(T.milp_status == "Optimal").groupby(T.P).mean(), milp_med=g.milp_sec.median(),
        milp_max=g.milp_sec.max(), milp_better=(T.milp_cost < T.core_cost - 1e-6).groupby(T.P).sum(),
        qcov=g.quantile_cover.min(), bnb_done=T.bnb_done.astype(float).groupby(T.P).mean(),
        bnb_med=g.bnb_sec.median(), bnb_diff=(T.bnb_cost - T.core_cost).abs().groupby(T.P).max(),
        table=g.table_sec.max(), dp_med=g.dp_sec.median(), dp_max=g.dp_sec.max(), dp_diff=(T.dp_cost - T.core_cost).abs().groupby(T.P).max(),
        feasible=g.cert_feasible.mean(), least=g.cert_least.mean(), width=g.cert_width.max())).to_string())
    print(json.dumps(dict(elapsed=time.time() - t, not_certified=int((~(T.cert_feasible & T.cert_least)).sum()))))


if __name__ == "__main__":
    main()
