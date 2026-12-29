"""
Integrated Laplace approximation against the posterior sampled by NUTS.

Same model and priors in both. The chains start at points drawn from the prior of the
spreads, not at the Laplace mode, so that the potential scale reduction can show a
second mode. A posterior whose diagnostics are poor is sampled again with a smaller
step and more iterations; `tries` keeps the count.

campaigns  the campaigns of estimation.py: 5 assets and 1 mission, 5 and 4, 20 and 4,
           under three prior scales
large      fleets of the sparse-record scenario and one block of the drive data

    python nuts_check.py campaigns --reps 10
    python nuts_check.py large            (DRIVES_CELLS as in drives.py)

Needs requirements-nuts.txt.
"""
import argparse
import functools
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from estimation import NEW, SEED, TRUTHS, P, campaign, truth  # noqa: E402
from fleet_study import mixture  # noqa: E402
from jointspares import robust_plan  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

jax.config.update("jax_enable_x64", True)
RAW = os.path.join(HERE, "..", "data", "v3", "raw")
CHAINS = 4


def model_of(sizes, top):
    """The model for random terms with `sizes` levels and counts up to `top`."""
    def model(X, off, idx, y, scale):
        b0 = numpyro.sample("b0", dist.ImproperUniform(dist.constraints.real, (), ()))
        b = numpyro.sample("b", dist.Normal(0, 1).expand([X.shape[1]]).to_event(1))
        eta = off + b0 + X @ b
        for k, n in enumerate(sizes):
            s = numpyro.sample(f"s{k}", dist.HalfNormal(scale))
            z = numpyro.sample(f"z{k}", dist.Normal(0, 1).expand([n]).to_event(1))
            eta = eta + s * z[idx[k]]
        v = numpyro.sample("q", dist.HalfNormal(scale)) ** 2 + 1e-12          # 1 / phi
        # negative binomial log-likelihood in a form that stays exact as phi grows
        rise = jnp.concatenate([jnp.zeros(1), jnp.cumsum(jnp.log1p(v * jnp.arange(top)))])
        numpyro.factor("y", jnp.sum(rise[y] + y * eta - (y + 1 / v) * jnp.log1p(v * jnp.exp(eta))))
    return model


@functools.lru_cache(maxsize=None)
def sampler(sizes, top, shape, warmup, samples, accept):
    """One compiled sampler per shape of the data; it runs one chain per call, because
    the chains of a single call are compiled again every time."""
    return MCMC(NUTS(model_of(sizes, top), target_accept_prob=accept, dense_mass=[("b0", "b")]), num_warmup=warmup,
                num_samples=samples, num_chains=1, progress_bar=False, jit_model_args=True)


def sample(m, scale, seed, plan=((800, 1000, 0.9), (1500, 2000, 0.99))):
    """Posterior draws for a CountModel, in the layout of CountModel.draws, with diagnostics."""
    raw = m.X[:, 1:]
    centre = raw.mean(axis=0)
    X = (raw - centre) * m.coef_sd
    rng = np.random.default_rng([SEED, 97, seed])
    level = math.log(max(m.y.sum(), 0.5) / np.exp(m.off).sum())
    t = time.perf_counter()
    for tries, (warmup, samples, accept) in enumerate(plan, 1):
        start = dict(b0=level + rng.normal(0, 0.5, CHAINS), b=rng.normal(0, 0.5, (CHAINS, X.shape[1])),
                     q=np.log(np.abs(rng.normal(0, scale, CHAINS))))
        for k, n in enumerate(m.q):
            start.update({f"s{k}": np.log(np.abs(rng.normal(0, scale, CHAINS))), f"z{k}": rng.normal(0, 0.5, (CHAINS, n))})
        mc = sampler(tuple(m.q), 64 * math.ceil((m.y.max() + 1) / 64), X.shape, warmup, samples, accept)
        x, bad = [], 0
        for c, key in enumerate(jax.random.split(jax.random.PRNGKey(seed), CHAINS)):
            mc.run(key, jnp.asarray(X), jnp.asarray(m.off), [jnp.asarray(c) for c in m.code], jnp.asarray(m.y.astype(int)),
                   jnp.asarray(scale), init_params={k: jnp.asarray(v[c]) for k, v in start.items()})
            x.append({k: np.asarray(v) for k, v in mc.get_samples().items()})
            bad += int(mc.get_extra_fields()["diverging"].sum())
        x = {k: np.stack([c[k] for c in x]) for k in x[0]}
        S = summary(x)
        diag = dict(rhat=float(max(np.max(v["r_hat"]) for v in S.values())), neff=float(min(np.min(v["n_eff"]) for v in S.values())),
                    divergences=bad, kept=CHAINS * samples, tries=tries)
        if diag["rhat"] < 1.01 and diag["divergences"] <= 0.001 * diag["kept"]:
            break
    diag["nuts_seconds"] = time.perf_counter() - t
    x = {k: v.reshape((-1,) + v.shape[2:]) for k, v in x.items()}
    b = x["b"] * m.coef_sd
    sig = np.column_stack([x[f"s{k}"] for k in range(m.k)])
    Z = np.hstack([(x["b0"] - b @ centre)[:, None], b] + [x[f"s{k}"][:, None] * x[f"z{k}"] for k in range(m.k)])
    return (Z, sig, 1 / (x["q"] ** 2 + 1e-12)), diag


def spread(D):
    """Total standard deviation of the log-rate multiplier."""
    return np.sqrt((D[1] ** 2).sum(axis=1) + np.log1p(1 / D[2]))


def describe(D):
    s = spread(D)
    return dict(sd_mean=float(s.mean()), sd_q10=float(np.quantile(s, 0.1)), sd_q90=float(np.quantile(s, 0.9)))


def campaigns(reps):
    fixed, rows = [f"r{k}" for k in range(1, P)], []
    for S, M in ((5, 1), (5, 4), (20, 4)):
        for name, (tau, om) in TRUTHS.items():
            for rep in range(reps):
                rng = np.random.default_rng([SEED, S, M, list(TRUTHS).index(name), rep])
                d, T = campaign(S, M, tau, om, rng), truth(tau, om)
                for scale in ((0.5, 0.25, 1.0) if rep < 3 else (0.5,)):
                    m = CountModel(d, fixed, ["ship", "sr"]).fit(scale=scale)
                    D = {"integrated": m.draws(4000, rng)}
                    D["nuts"], diag = sample(m, scale, rep)
                    base = dict(S=S, M=M, truth=name, rep=rep, scale=scale, ess=m.ess, **diag)
                    for key, x in D.items():
                        laws, about = mixture(m.rates(NEW, x, rng)).laws(), describe(x)
                        for level in (0.95, 0.99):
                            s = robust_plan(laws, np.ones(P), level).plan
                            rows.append(dict(base, method=key, level=level, units=int(s.sum()), cover=T.cover(s),
                                             tail=1 - laws[0].cdf(6), **about))
            pd.DataFrame(rows).to_csv(os.path.join(RAW, "estimation_nuts.csv"), index=False)
            print(S, M, name, len(rows), f"{sum(r['nuts_seconds'] for r in rows) / 4:.0f} s", flush=True)
    report(pd.DataFrame(rows))


def large(fleets):
    """Plans for the missions of whole fleets and for the clusters of one drive block."""
    import drives
    import fleet_study as fs
    from fleet_world import COST, REFS, SCENARIOS, simulate
    rows = []

    def compare(name, rep, train, fixed, random, y, H, jobs, rng):
        m = CountModel(train, fixed, random, y=y, H=H).fit()
        D = {"integrated": m.draws(4000, rng)}
        D["nuts"], diag = sample(m, 0.5, rep)
        print(name, rep, diag, f"ess {m.ess:.0f}", flush=True)
        for key, x in D.items():
            for job, g, refs, cost, plan_H in jobs:
                agg = (g.ref.to_numpy()[:, None] == np.array(refs)[None, :]).astype(float)
                laws = mixture(m.rates(g, x, rng, H=plan_H) @ agg).laws()
                for level in (0.95, 0.99):
                    r = robust_plan(laws, cost, level)
                    rows.append(dict(case=name, rep=rep, job=job, method=key, level=level, units=int(r.plan.sum()),
                                     cost=float(cost @ r.plan), cells=len(train), ess=m.ess, **diag, **describe(x)))
        pd.DataFrame(rows).to_csv(os.path.join(RAW, "estimation_nuts_large.csv"), index=False)

    w = SCENARIOS["sparse record"]
    for rep in range(fleets):
        rng = np.random.default_rng([fs.SEED, list(SCENARIOS).index("sparse record"), rep])
        d = fs.prepare(simulate(w, rng))
        _, train, test = fs.split(d, w, rng)
        jobs = []
        for s, t, g in test:
            refs = [p for p in REFS if p in set(g.ref)]
            jobs.append((f"{s}/{t}", g, refs, COST[[REFS.index(p) for p in refs]], "expected_plan"))
        compare("sparse fleet", rep, train, fs.FIXED, fs.RANDOM, "failures", "expected", jobs, rng)
    c = drives.load(28, "model", "2025-07-01")
    for b in (0, 10):
        train = c[(c.block < b) & (c.hours > 0)].reset_index(drop=True)
        test = c[(c.block == b) & (c.planned > 0)]
        jobs = [(k, g, sorted(g.ref), np.ones(len(g)), "planned") for k, g in test.assign(log_age=test.log_age_plan).groupby("cluster")]
        compare("drives", b, train, ["log_age"], drives.RANDOM, "failures", "hours", jobs, np.random.default_rng([SEED, 98, b]))
    T = pd.DataFrame(rows)
    print(T.pivot_table(index=["case", "rep", "level"], columns="method", values=["units", "cost", "sd_mean"]).round(3).to_string())


def report(T):
    print(T.pivot_table(index=["level", "scale", "S", "M"], columns="method", values=["cover", "units", "sd_mean", "tail"]).round(3).to_string())
    f = T.drop_duplicates(["S", "M", "truth", "rep", "scale"])
    print(f[["rhat", "neff", "divergences", "tries", "nuts_seconds", "ess"]].describe().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("campaigns", "large"))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fleets", type=int, default=3)
    a = ap.parse_args()
    campaigns(a.reps) if a.part == "campaigns" else large(a.fleets)
