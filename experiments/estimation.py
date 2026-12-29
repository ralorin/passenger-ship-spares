"""
How much record is needed, and what estimating the variances costs the plan.

Campaigns with S ships, M missions and four items. Error of the total latent sd and
of its shared fraction, intervals, boundary tests, and the plans for a ship without record
made in three ways: parameters at the ML estimate, ML with coefficient uncertainty,
variance parameters integrated. The predictive marginals go to jointspares.robust_plan and
the cover is exact under the generating model. nuts_check.py compares the integrated fits
with sampling.

    python estimation.py plans --reps 100 [--workers 5] [--mean 1.0]
    python estimation.py scales --reps 40       the integrated plans under other prior scales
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
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from fleet_study import mixture  # noqa: E402
from jointspares import one_factor, robust_plan  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
SEED = 20261231
TRUTHS = {"none": (0.0, 0.0), "ship": (0.6, 0.0), "reference": (0.0, 0.6), "both": (0.42, 0.42)}
EPS, P = 0.3, 4


def campaign(S, M, tau, om, rng, mean=1.0):
    s, p, t = (x.ravel() for x in np.meshgrid(np.arange(S), np.arange(P), np.arange(M), indexing="ij"))
    u, w = rng.normal(0, tau, S), rng.normal(0, om, (S, P))
    e = rng.normal(0, EPS, len(s))
    y = rng.poisson(mean * np.exp(u[s] + w[s, p] + e - (tau ** 2 + om ** 2 + EPS ** 2) / 2))
    d = pd.DataFrame(dict(ship=s, ref=p, sr=s * P + p, hours=1.0, failures=y))
    for k in range(1, P):
        d[f"r{k}"] = (p == k).astype(float)
    return d


NEW = pd.DataFrame(dict(ship=-1, ref=range(P), sr=[-1 - k for k in range(P)], hours=1.0,
                        **{f"r{k}": [float(j == k) for j in range(P)] for k in range(1, P)}))


def truth(tau, om, mean=1.0):
    v = tau ** 2 + om ** 2 + EPS ** 2
    return one_factor([mean] * P, [math.sqrt(v)] * P, tau ** 2 / v if tau else 0.0, smax=[90] * P)


def boundary_p(full, restricted):
    """Likelihood-ratio test of one variance at zero: half the mass at zero, half chi2(1)."""
    lr = max(2 * (full.loglik - restricted.loglik), 0.0)
    return 1.0 if lr < 1e-8 else 0.5 * float(chi2.sf(lr, 1))


def one_campaign(a):
    S, M, name, rep, mean = a
    tau, om = TRUTHS[name]
    rng = np.random.default_rng([SEED, S, M, list(TRUTHS).index(name), rep, int(1000 * mean)])
    d = campaign(S, M, tau, om, rng, mean)
    base = dict(S=S, M=M, mean=mean, truth=name, rep=rep, failures=int(d.failures.sum()))
    if d.failures.sum() == 0:
        return dict(base, error="no failures"), []
    T = truth(tau, om, mean)
    cost, fixed = np.ones(P), [f"r{k}" for k in range(1, P)]
    ml = CountModel(d, fixed, ["ship", "sr"]).fit(prior=False)
    full = CountModel(d, fixed, ["ship", "sr"]).fit()
    no_ship, no_ref = (CountModel(d, fixed, [r]).fit(prior=False) for r in ("sr", "ship"))
    F = full.draws(4000, rng)
    v = (F[1] ** 2).sum(axis=1) + np.log1p(1 / F[2])
    f = F[1][:, 0] ** 2 / v
    v_ml = float((ml.sigma ** 2).sum() + math.log1p(1 / ml.phi))
    v_true = tau ** 2 + om ** 2 + EPS ** 2
    q = lambda x, k: float(np.quantile(x, k))
    fit = dict(base, sd_true=math.sqrt(v_true), f_true=tau ** 2 / v_true, sd_ml=math.sqrt(v_ml), f_ml=float(ml.sigma[0] ** 2 / v_ml),
               sd_full=q(np.sqrt(v), 0.5), sd_lo=q(np.sqrt(v), 0.05), sd_hi=q(np.sqrt(v), 0.95),
               f_full=q(f, 0.5), f_lo=q(f, 0.05), f_hi=q(f, 0.95), tau_ml=ml.sigma[0], omega_ml=ml.sigma[1],
               p_ship=boundary_p(ml, no_ship), p_ref=boundary_p(ml, no_ref), ess=full.ess, grad_ml=ml.grad, grad_full=full.grad)
    D = dict(plugin=(ml, ml.draws(4000, rng, plugin=True)), coef=(ml, ml.draws(4000, rng)), full=(full, F))
    rows = []
    for level in (0.95, 0.99):
        for key, (m, dr) in D.items():
            s = robust_plan(mixture(m.rates(NEW, dr, rng)).laws(), cost, level).plan
            rows.append(dict(base, level=level, method=key, units=int(s.sum()), cover=T.cover(s)))
        s = robust_plan(T.laws(), cost, level).plan
        rows.append(dict(base, level=level, method="known", units=int(s.sum()), cover=T.cover(s)))
    return fit, rows


def guarded(a):
    try:
        return one_campaign(a)
    except Exception as e:
        return dict(S=a[0], M=a[1], mean=a[4], truth=a[2], rep=a[3], error=f"{type(e).__name__}: {e}"), []


def one_scale(a):
    """The campaign of `one_campaign` with the same key; only the prior scale changes."""
    S, M, name, rep, mean = a
    tau, om = TRUTHS[name]
    d = campaign(S, M, tau, om, np.random.default_rng([SEED, S, M, list(TRUTHS).index(name), rep, int(1000 * mean)]), mean)
    T, rows = truth(tau, om, mean), []
    for scale in (0.25, 0.5, 1.0):
        rng = np.random.default_rng([SEED, 5, S, M, list(TRUTHS).index(name), rep, int(100 * scale)])
        m = CountModel(d, [f"r{k}" for k in range(1, P)], ["ship", "sr"]).fit(scale=scale)
        laws = mixture(m.rates(NEW, m.draws(4000, rng), rng)).laws()
        for level in (0.95, 0.99):
            s, k = robust_plan(laws, np.ones(P), level).plan, robust_plan(T.laws(), np.ones(P), level).plan
            rows.append(dict(S=S, M=M, truth=name, rep=rep, scale=scale, level=level, units=int(s.sum()), known=int(k.sum()), cover=T.cover(s)))
    return rows


def scales(reps, workers, mean):
    jobs = [(S, M, n, r, mean) for S, M in ((5, 1), (5, 4), (10, 4), (20, 4)) for n in TRUTHS for r in range(reps)]
    with Pool(workers) as pool:
        T = pd.DataFrame([r for x in pool.imap_unordered(one_scale, jobs) for r in x]).sort_values(["S", "M", "truth", "rep", "scale", "level"])
    T.to_csv(os.path.join(OUT, "raw", "estimation_scales.csv.gz"), index=False)
    T["extra"] = T.units / T.known
    print(T.groupby(["level", "S", "M", "scale"]).agg(cover=("cover", "mean"), extra=("extra", "median")).round(4).unstack().to_string())


def plans(reps, workers, mean):
    jobs = [(S, M, n, r, mean) for r in range(reps) for S in (5, 10, 20, 40) for M in (1, 2, 4, 8) for n in TRUTHS]
    fits, rows, t = [], [], time.time()
    with Pool(workers) as pool:
        for f, r in pool.imap_unordered(guarded, jobs, chunksize=2):
            fits.append(f)
            rows += r
            if len(fits) % 200 == 0:
                print(len(fits), "of", len(jobs), f"{time.time() - t:.0f} s", flush=True)
    keys = ["mean", "S", "M", "truth", "rep"]
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    pd.DataFrame(fits).sort_values(keys).to_csv(os.path.join(OUT, "raw", f"estimation_fits_{mean:g}.csv.gz"), index=False)
    T = pd.DataFrame(rows).sort_values(keys + ["level", "method"])
    T.to_csv(os.path.join(OUT, "raw", f"estimation_plans_{mean:g}.csv.gz"), index=False)
    print("errors:", [f for f in fits if "error" in f][:20])
    T["ok"] = T.cover >= T.level
    print(T.pivot_table(index=["level", "S", "M"], columns="method", values=["cover", "units", "ok"]).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("plans", "scales"))
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--mean", type=float, default=1.0)
    a = ap.parse_args()
    dict(plans=plans, scales=scales)[a.part](a.reps, a.workers, a.mean)
