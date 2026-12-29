"""
How many predictive draws a plan needs.

The demand law is known (independent Poisson-lognormal items), so the plan made
from R draws can be scored exactly. `counts` uses the share of simulated counts at or
below each stock; `rates` averages the Poisson distribution function over the same
number of simulated rates. `optimism` is the cover the draws promise minus the true
one: choosing the plan on the draws that score it makes it positive.

    python draws.py [--repeats 60]
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from jointspares import Mixture, from_draws, poisson_lognormal, robust_plan  # noqa: E402
from ship_case import COST, RATE  # noqa: E402

SEED = 20270101


def problem(name):
    if name == "ship, 7 references":
        return RATE * 14, COST
    rng = np.random.default_rng(SEED)
    return 0.4 * np.exp(rng.normal(0, 1, 50) - 0.5), np.round(np.exp(rng.uniform(0, math.log(20), 50)))


def run(a):
    name, R, rep, level = a
    lam, cost = problem(name)
    rng = np.random.default_rng([SEED, len(lam), R, rep])
    true = [poisson_lognormal(l, 0.6, tail=1e-9) for l in lam]
    best = robust_plan(true, cost, level).value
    mu = lam * np.exp(0.6 * rng.standard_normal((R, len(lam))) - 0.18)
    fresh = lam * np.exp(0.6 * rng.standard_normal((R, len(lam))) - 0.18)
    y, y2 = rng.poisson(mu), rng.poisson(fresh)
    out = []
    for method, laws, check in (("counts", [from_draws(c) for c in y.T], [from_draws(c) for c in y2.T]),
                                ("rates", Mixture.from_means(mu).laws(), Mixture.from_means(fresh).laws())):
        s = robust_plan(laws, cost, level).plan
        prod = lambda L: math.prod(l.cdf(k) for l, k in zip(L, s))
        out.append(dict(problem=name, level=level, draws=R, rep=rep, method=method, cost=float(cost @ s), excess=float(cost @ s) / best - 1,
                        cover=prod(true), promised=prod(laws), fresh=prod(check)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=60)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(n, R, r, g) for n in ("ship, 7 references", "50 references") for R in (1000, 6000, 24000, 100000)
            for r in range(a.repeats) for g in (0.99,)]
    with Pool(a.workers) as pool:
        T = pd.DataFrame([x for r in pool.imap_unordered(run, jobs[::-1], chunksize=4) for x in r])
    T["optimism"], T["short"] = T.promised - T.cover, T.cover < T.level
    T.sort_values(["problem", "draws", "method", "rep"]).to_csv(os.path.join(HERE, "..", "data", "v3", "draws.csv"), index=False)
    print(T.groupby(["problem", "draws", "method"])[["cover", "optimism", "excess", "short"]].agg(["mean", "std"]).round(5).to_string())
