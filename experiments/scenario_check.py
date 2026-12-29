"""
Plans for a known dependence from a binary programme over simulated scenarios, after
Luedtke et al. (2010), against the plans of `dependence_value.py matched`. Target 99 %,
shared fraction 0.5. The true cover of each scenario plan is computed by quadrature.

    python scenario_check.py [--workers 6]        -> data/v3/scenario_check.csv
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import highspy
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from dependence_value import SEED, matched_instance  # noqa: E402
from jointspares.mixture import LazyFactor  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
LEVEL, F, SECONDS = 0.99, 0.5, 60.0
CASES = [(P, s, l, LEVEL, i) for P in (4, 10, 25) for s in (0.6, 1.2) for l in (0.3, 3.0) for i in range(5)]


def scenario_plan(Y, cost, level, seconds):
    """Least cost of a stock that covers all but floor((1 - level) N) rows of Y. One binary per
    unit above the stock that every feasible plan needs, one per scenario that can fail."""
    N, P = Y.shape
    skip = int(math.floor((1 - level) * N + 1e-9))
    lo = np.sort(Y, axis=0)[N - 1 - skip]
    U = np.unique(np.maximum(Y, lo), axis=0, return_counts=True)
    rows, weight = U[0][(U[0] > lo).any(axis=1)], U[1][(U[0] > lo).any(axis=1)]
    hi = rows.max(axis=0) if len(rows) else lo
    first = np.r_[0, np.cumsum(hi - lo)]                     # x[p, k] = 1 if the stock of p is at least lo + k + 1
    n, inf = int(first[-1]), highspy.kHighsInf
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", seconds)
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("threads", 1)
    for p in range(P):
        for _ in range(hi[p] - lo[p]):
            h.addVar(0.0, 1.0)
    for _ in rows:
        h.addVar(0.0, 1.0)
    for p in range(P):
        for k in range(first[p], first[p + 1]):
            h.changeColCost(k, float(cost[p]))
            h.changeColIntegrality(k, highspy.HighsVarType.kInteger)
            if k > first[p]:
                h.addRow(0.0, inf, 2, np.array([k - 1, k]), np.array([1.0, -1.0]))
    for i, y in enumerate(rows):
        h.changeColIntegrality(n + i, highspy.HighsVarType.kInteger)
        for p in np.flatnonzero(y > lo):
            h.addRow(1.0, inf, 2, np.array([first[p] + y[p] - lo[p] - 1, n + i]), np.array([1.0, 1.0]))
    if len(rows):
        h.addRow(-inf, float(skip), len(rows), n + np.arange(len(rows)), weight.astype(float))
    h.run()
    x = np.round(np.array(h.getSolution().col_value[:n]))
    s = lo + np.array([int(x[first[p]:first[p + 1]].sum()) for p in range(P)])
    assert (Y > s).any(axis=1).sum() <= skip
    return s, h.getModelStatus() == highspy.HighsModelStatus.kOptimal


def case(a):
    (P, sig, lam, level, i), N = a
    mean, cost = matched_instance(P, sig, lam, level, i)
    rng = np.random.default_rng([SEED, 11, P, int(10 * sig), int(10 * lam), i, N])
    z = math.sqrt(F) * rng.standard_normal((N, 1)) + math.sqrt(1 - F) * rng.standard_normal((N, P))
    Y = rng.poisson(mean * np.exp(sig * z - sig ** 2 / 2))
    t = time.perf_counter()
    s, optimal = scenario_plan(Y, cost, level, SECONDS)
    t = time.perf_counter() - t
    m = LazyFactor(mean, sig, F, int(s.max()) + 2)
    return dict(P=P, sigma=sig, lam=lam, level=level, rep=i, N=N, cost=float(cost @ s), optimal=optimal, cover=m.cover(s), seconds=t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        T = pd.DataFrame(p.map(case, [(c, N) for N in (1000, 5000, 20000) for c in CASES], chunksize=1))
    key = ["P", "sigma", "lam", "level", "rep"]
    M = pd.read_csv(os.path.join(OUT, "dependence_matched.csv"))
    T = T.merge(M[M.f == F][key + ["robust", "plan", "solved"]], on=key, validate="many_to_one")
    T.to_csv(os.path.join(OUT, "scenario_check.csv"), index=False)
    T["ratio"], T["short"] = T.cost / T.plan, T.cover < T.level
    print(T.groupby(["N", "P"])[["optimal", "cover", "short", "ratio", "seconds"]].agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
