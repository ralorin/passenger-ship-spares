"""
Plans tested on real failures: Backblaze drive statistics.

The public daily snapshots (reduced to counts by analysis/external/backblaze_prep.py)
give, for every storage cluster, the drives of each model in service and those that
failed. A cluster plays the asset, a drive model the item, and a block of H days
the period without resupply. For each block of the test span the predictors are
fitted to the blocks that ended before it, the plan uses the drives in service on the
first day, and the failures of the block are compared with it. The predictors are:

  one rate   Poisson, one failure rate for all drives
  own rate   Poisson, the rate of each item
  gamma      gamma-Poisson empirical Bayes, one prior for all items
  age        negative binomial regression on the age
  pooled     the same with indicators of the model and the manufacturer
  plugin     hierarchical model, every parameter at its estimate
  coef       hierarchical model, variance parameters fixed at the ML estimate
  full       hierarchical model, variance parameters integrated

`recent` in part `recent` is the integrated model fitted only to the last 182 days, which
follows a change of rate sooner and has less data. With --period another model adds an effect shared by all items of a cluster in a block, and its plans
with and without that dependence are compared. The setting is a data
centre, not a ship: it tests the predictive laws and the plans, not ship rates.

The items are the commercial models or, with --group family, the capacities, whose
models are then taken as interchangeable.

    python drives.py run --days 28 [--group model] [--start 2025-07-01] [--period]
    python drives.py recent --days 28 [--group model]
    python drives.py shared --days 28
    python drives.py seeds --days 28        misses of the integrated model over repeated draws
"""
import argparse
import glob
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from fleet_study import gamma_prior, mixture  # noqa: E402
from jointspares import bonferroni_plan, quantile_plan, robust_plan  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
CELLS = os.environ.get("DRIVES_CELLS", os.path.join(HERE, "..", "data", "external", "backblaze"))
LEVELS = (0.8, 0.9, 0.95, 0.99)
DRAWS = 20000
SEED = 20261230
MIN_DRIVES = 1000            # clusters smaller than this are left out
NOT_DRIVES = ("DELLBOSS VD",)


def maker(m):
    m = m.upper()
    for key, name in (("HGST", "HGST"), ("HITACHI", "HGST"), ("TOSHIBA", "Toshiba"), ("WD", "WDC"), ("WUH", "WDC"),
                      ("SEAGATE", "Seagate"), ("ST", "Seagate"), ("CT", "Micron"), ("MICRON", "Micron"),
                      ("SAMSUNG", "Samsung"), ("MZ", "Samsung")):
        if m.startswith(key):
            return name
    return "other"


def load(days, group, start):
    f = sorted(glob.glob(os.path.join(CELLS, "data_*_cells.csv.gz")))
    d = pd.concat([pd.read_csv(x) for x in f])
    d = d[~d.model.isin(NOT_DRIVES)]
    d["date"] = pd.to_datetime(d.date)
    d["cluster"] = d.datacenter.fillna("").astype(str) + "/" + d.cluster_id.astype(str)
    big = d.groupby(["cluster", "date"]).drives.sum().groupby("cluster").max()
    d = d[d.cluster.isin(big[(big >= MIN_DRIVES)].index) & (d.datacenter.fillna("") != "")]
    d["make"] = d.model.map(maker)
    if group == "family":
        size = (d.capacity_bytes / 1e12).round(0).clip(lower=0).astype(int)
        d["ref"] = np.where(d.capacity_bytes < 4e12, "small", size.astype(str) + " TB")
        d["make"] = "all"
    else:
        d["ref"] = d.model
    d["block"] = np.floor((d.date - pd.Timestamp(start)).dt.days / days).astype(int)
    last = d.date.max()
    end = pd.Timestamp(start) + pd.to_timedelta((d.block + 1) * days - 1, unit="D")
    first = pd.Timestamp(start) + pd.to_timedelta(d.block * days, unit="D")
    d = d[(end <= last) & (first >= d.date.min())]
    d["poh"] = d.poh * d.drives
    g = d.groupby(["cluster", "ref", "make", "block"])
    c = g.agg(days=("drives", "sum"), failures=("failures", "sum"), poh=("poh", "sum")).reset_index()
    one = d[d.date == d.groupby("block").date.transform("min")]
    s = one.groupby(["cluster", "ref", "block"]).agg(on_day_one=("drives", "sum"), poh_one=("poh", "sum")).reset_index()
    c = c.merge(s, how="left", on=["cluster", "ref", "block"]).fillna(dict(on_day_one=0))
    c["hours"] = c.days * 24.0
    c["planned"] = c.on_day_one * days * 24.0
    age = (c.poh / c.days).where(c.poh > 0)
    usual = age.groupby(c.ref).transform("median").fillna(age.median())
    logged = lambda h: np.log(np.maximum(h.fillna(usual), 500.0) / 30000.0)
    c["log_age"] = logged(age)
    # what is known on the first day: the age then, plus half the block
    one_age = (c.poh_one / c.on_day_one.where(c.on_day_one > 0)).where(c.poh_one > 0) + 12.0 * days
    c["log_age_plan"] = logged(one_age)
    c["cr"] = c.cluster + "|" + c.ref
    c["cb"] = c.cluster + "|" + c.block.astype(str)
    return c


RANDOM = ["make", "ref", "cluster", "cr"]


def one_block(c, b, group, rng, period=False):
    rnd = [r for r in RANDOM if not (group == "family" and r == "make")]
    train = c[(c.block < b) & (c.hours > 0)].reset_index(drop=True)
    test = c[(c.block == b) & (c.planned > 0)]
    test = test.assign(log_age=test.log_age_plan)
    t = time.perf_counter()
    full = CountModel(train, ["log_age"], rnd).fit()
    D = full.draws(DRAWS, rng)
    sec = time.perf_counter() - t
    ml = CountModel(train, ["log_age"], rnd).fit(prior=False, starts=[full.theta, np.r_[-1.0, np.full(len(rnd) - 1, -3.0), 2.0],
                                                                      np.r_[np.full(len(rnd), -1.0), 1.0]])
    M = {"full": (full, D), "plugin": (ml, ml.draws(DRAWS, rng, plugin=True)), "coef": (ml, ml.draws(DRAWS, rng))}
    # every indicator has the same N(0, 1) prior and none is dropped as the baseline;
    # the coefficient of a model not yet on record keeps that prior
    ind = [f"{k}={v}" for k in rnd if k in ("make", "ref") for v in sorted(set(train[k]) | set(test[k]))]
    code = lambda x: x.assign(**{i: (x[i.split("=", 1)[0]] == i.split("=", 1)[1]).astype(float) for i in ind})
    test = code(test)
    for key, fixed in (("age", ["log_age"]), ("pooled", ["log_age"] + ind)):
        m = CountModel(code(train), fixed, []).fit()
        M[key] = (m, m.draws(DRAWS, rng))
    if period:
        per = CountModel(train, ["log_age"], rnd + ["cb"]).fit()
        M["period"] = (per, per.draws(DRAWS, rng))
    rate = train.failures.sum() / train.hours.sum()
    g = train.groupby("ref").agg(y=("failures", "sum"), E=("hours", "sum"))
    a, r0 = gamma_prior(g.y.to_numpy(float), g.E.to_numpy())
    rows, marg = [], []
    for k, x in test.groupby("cluster"):
        x = x.sort_values("ref")
        refs, y, H = x.ref.tolist(), x.failures.to_numpy(int), x.planned.to_numpy()
        gy, gE = g.y.reindex(refs).fillna(0).to_numpy(float), g.E.reindex(refs).fillna(0).to_numpy()
        mu = {"one rate": (rate * H)[None, :],
              "own rate": np.where(gE > 0, gy / np.maximum(gE, 1), rate)[None, :] * H,
              "gamma": rng.gamma(a + gy, 1 / (r0 + gE), (DRAWS, len(refs))) * H}
        mu.update({key: m.rates(x, Dm, rng, H="planned") for key, (m, Dm) in M.items()})
        cost = np.ones(len(refs))
        # failures of models that arrived after day one cannot be planned for
        late = int(c[(c.block == b) & (c.cluster == k) & (c.planned == 0)].failures.sum())
        for key, m in mu.items():
            mix = mixture(m)
            laws = mix.laws()
            lp = float(np.mean([math.log(max(l.cdf(v) - (l.cdf(v - 1) if v else 0.0), 1e-12)) for l, v in zip(laws, y)]))
            for level in LEVELS:
                plans = {key: robust_plan(laws, cost, level).plan}
                if key == "full":
                    plans.update(full_bonf=bonferroni_plan(laws, cost, level).plan, full_quant=quantile_plan(laws, level),
                                 full_joint=mix.plan(cost, level, plans[key]).plan)
                elif key == "period":
                    plans["period_joint"] = mix.plan(cost, level, plans[key]).plan
                for name, s in plans.items():
                    rows.append(dict(block=b, cluster=k, P=len(refs), method=name, level=level, units=int(s.sum()),
                                     covered=int(np.all(y <= s)), short=int(np.maximum(y - s, 0).sum()),
                                     failures=int(y.sum()), late=late,
                                     unseen=int((gE == 0).sum()), nominal=mix.cover(s),
                                     log_score=lp if name == key else np.nan))
            if key in ("own rate", "pooled", "coef", "full"):
                for l, v, r, h in zip(laws, y, refs, H):
                    marg.append(dict(block=b, cluster=k, ref=r, method=key, y=v, lo=l.cdf(v - 1) if v else 0.0,
                                     hi=l.cdf(v), planned=h))
    info = dict(block=b, cells=len(train), failures=int(train.failures.sum()), phi=full.phi, ess=full.ess, seconds=sec,
                grad=full.grad, grad_ml=ml.grad, phi_ml=ml.phi, **{f"sd_{r}": s for r, s in zip(rnd, full.sigma)},
                **{f"ml_{r}": s for r, s in zip(rnd, ml.sigma)})
    if period:
        info.update(sd_period=per.sigma[-1], ess_period=per.ess, phi_period=per.phi, grad_period=per.grad)
    return rows, marg, info


def run(a):
    c = load(a.days, a.group, a.start)
    blocks = sorted(b for b in c.block.unique() if b >= 0)
    blocks = [b for i, b in enumerate(blocks) if i % a.of == a.part]
    rows, marg, info = [], [], []
    for b in blocks:
        r, m, i = one_block(c, b, a.group, np.random.default_rng([SEED, a.days, b, a.group == "model"]), a.period)
        rows, marg, info = rows + r, marg + m, info + [i]
        print(i, flush=True)
    tag = f"drives_{a.group}_{a.days}d_{a.part}of{a.of}"
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "raw", tag + ".csv.gz"), index=False)
    pd.DataFrame(marg).to_csv(os.path.join(OUT, "raw", tag + "_marginals.csv.gz"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(OUT, "raw", tag + "_info.csv"), index=False)


def recent(a, window=182):
    c = load(a.days, a.group, a.start)
    rnd = [r for r in RANDOM if not (a.group == "family" and r == "make")]
    rows = []
    for b in sorted(b for b in c.block.unique() if b >= 0):
        rng = np.random.default_rng([SEED, 8, a.days, b, a.group == "model"])
        train = c[(c.block < b) & (c.block >= b - window // a.days) & (c.hours > 0)].reset_index(drop=True)
        test = c[(c.block == b) & (c.planned > 0)]
        test = test.assign(log_age=test.log_age_plan)
        m = CountModel(train, ["log_age"], rnd).fit()
        D = m.draws(DRAWS, rng)
        for k, x in test.groupby("cluster"):
            y = x.failures.to_numpy(int)
            mix = mixture(m.rates(x, D, rng, H="planned"))
            laws = mix.laws()
            lp = float(np.mean([math.log(max(l.cdf(v) - (l.cdf(v - 1) if v else 0.0), 1e-12)) for l, v in zip(laws, y)]))
            late = int(c[(c.block == b) & (c.cluster == k) & (c.planned == 0)].failures.sum())
            for level in LEVELS:
                s = robust_plan(laws, np.ones(len(x)), level).plan
                rows.append(dict(block=b, cluster=k, P=len(x), method="recent", level=level, units=int(s.sum()), covered=int(np.all(y <= s)),
                                 short=int(np.maximum(y - s, 0).sum()), failures=int(y.sum()), late=late, unseen=int((~x.ref.isin(train.ref)).sum()),
                                 nominal=mix.cover(s), log_score=lp))
        print(b, len(train), int(train.failures.sum()), f"grad {m.grad:.1e} ess {m.ess:.0f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "raw", f"drives_{a.group}_{a.days}d_recent.csv.gz"), index=False)


def shared(a):
    """How much of the variance is common to the items of a cluster-block?"""
    c = load(a.days, a.group, a.start)
    c = c[c.hours > 0].reset_index(drop=True)
    rng = np.random.default_rng([SEED, a.days])
    out = []
    for rnd in (RANDOM, ["make", "ref", "cluster", "cb", "cr"]):
        if a.group == "family":
            rnd = [r for r in rnd if r != "make"]
        m = CountModel(c, ["log_age"], rnd).fit()
        _, sig, phi = m.draws(4000, rng)
        row = dict(days=a.days, group=a.group, cells=len(c), failures=int(c.failures.sum()), criterion=m.loglik,
                   ess=m.ess, dispersion=float(np.median(phi ** -0.5)),
                   dispersion_lo=float(np.quantile(phi ** -0.5, 0.025)), dispersion_hi=float(np.quantile(phi ** -0.5, 0.975)))
        for i, r in enumerate(rnd):
            row.update({f"sd_{r}": float(np.median(sig[:, i])), f"sd_{r}_lo": float(np.quantile(sig[:, i], 0.025)),
                        f"sd_{r}_hi": float(np.quantile(sig[:, i], 0.975))})
        if "cb" in rnd:
            v = sig[:, rnd.index("cb")] ** 2
            f = v / (v + np.log1p(1 / phi))
            row.update(shared=float(np.median(f)), shared_lo=float(np.quantile(f, 0.025)), shared_hi=float(np.quantile(f, 0.975)))
        out.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(out).to_csv(os.path.join(OUT, f"drives_shared_{a.group}_{a.days}d.csv"), index=False)


def seeds(a, repeats=20):
    """The same fits, other draws: how many misses are simulation noise?"""
    c = load(a.days, a.group, a.start)
    rnd = [r for r in RANDOM if not (a.group == "family" and r == "make")]
    out = []
    for b in sorted(b for b in c.block.unique() if b >= 0):
        test = c[(c.block == b) & (c.planned > 0)]
        test = test.assign(log_age=test.log_age_plan)
        m = CountModel(c[(c.block < b) & (c.hours > 0)].reset_index(drop=True), ["log_age"], rnd).fit()
        for R in (1000, 4000, DRAWS):
            for i in range(repeats):
                rng = np.random.default_rng([SEED, 7, b, R, i])
                D = m.draws(R, rng)
                for k, x in test.groupby("cluster"):
                    s = robust_plan(mixture(m.rates(x, D, rng, H="planned")).laws(), np.ones(len(x)), 0.99).plan
                    out.append(dict(block=b, cluster=k, draws=R, repeat=i, units=int(s.sum()), covered=int(np.all(x.failures.to_numpy() <= s))))
        print(b, len(out), flush=True)
    d = pd.DataFrame(out)
    d = d.groupby(["draws", "repeat"]).agg(misses=("covered", lambda v: int((1 - v).sum())), units=("units", "mean")).reset_index()
    d.assign(days=a.days, group=a.group).to_csv(os.path.join(OUT, f"drives_seeds_{a.group}_{a.days}d.csv"), index=False)
    print(d.groupby("draws").agg(["mean", "min", "max"]).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part_name", choices=("run", "recent", "shared", "seeds"))
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--group", choices=("model", "family"), default="model")
    ap.add_argument("--start", default="2025-07-01")
    ap.add_argument("--period", action="store_true")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    dict(run=run, recent=recent, shared=shared, seeds=seeds)[a.part_name](a)
