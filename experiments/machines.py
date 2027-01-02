"""
Plans tested on the maintenance orders of a mining operator (UWA Prognostics Data
Library, reduced to counts by analysis/external/uwa_prep.py).

An asset is a dozer or a haul truck, a period 84 days (or 28), an item a part that the
corrective orders say was replaced, and the demand its number of orders. The eight
fleets are the classes of machine that a site has at least MIN_MACHINES of. Parts with
fewer than MIN_ORDERS orders on record in a fleet are left out of its kit. These rules,
the parts and the methods were fixed before any plan was computed; the plans from the
last few periods (last N) and the part "checks" were added after the first results.

  forward   every period from the fourth year on is planned with the orders before it
              part     Poisson, the rate of the part in the fleet
              gamma    gamma-Poisson empirical Bayes of the machines, part by part
              plugin   hierarchical model, every parameter at its estimate
              full     hierarchical model, variance parameters integrated
              recent   the same fitted to the last two years
              last N   the same fitted to the last N periods of 84 days
              shared   the same with effects of the machine-period and of the date,
                       refitted once a year; plan for any dependence and joint plan
              yearly   the integrated model refitted on the same dates as `shared`
  spread    sizes of the shared and of the item effects in each fleet
  length    machine-periods split at random in two halves: plans from T periods of one
            half are tried on the other half, with and without the shared effect; with
            all of that half, also plans on its raw counts
  checks    the same halves with the data changed in one way at a time (CHECKS)

    python machines.py forward|spread|length|checks [--days 84] [--jobs 16]

`forward --silences` keeps the stretches of more than 60 days without orders, which the
planner cannot tell from a machine out of service until later; no common effects.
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
from fleet_study import gamma_prior, mixture  # noqa: E402
from jointspares import Mixture, from_draws, fitted_load, negative_binomial, record_load, robust_plan, together  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

DATA = os.path.join(HERE, "..", "data", "external", "uwa")
OUT = os.path.join(HERE, "..", "data", "v3")
SEED = 20261229
MIN_MACHINES, MIN_ORDERS = 20, 20
LEVELS = (0.8, 0.9, 0.95, 0.99)
TEST = (0.8, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995)
GRID = (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999)
LENGTHS = (10, 20, 50, 100, 200, 400)  # machine-periods of 84 days; as many days of record when they are shorter
WINDOWS = (2, 4, 12)  # periods of 84 days
SPLITS, REPEATS = 20, 5
CHECKS = ("as recorded", "28 days", "56 days", "168 days", "other machines", "equal costs", "silences kept",
          "shuffled", "shuffled by date", "shuffled by machine", "20% lost", "40% lost", "20% lost, 20% false")
KEY = ["kind", "site", "asset", "block"]


def load(days, silences=False):
    """Orders per part of every machine-period wholly at work, by fleet."""
    d = pd.read_csv(os.path.join(DATA, "fortnights.csv.gz"))
    if silences:
        d = pd.concat([d, pd.read_csv(os.path.join(DATA, "silences.csv.gz"))])
    w = days // 14
    d["block"] //= w
    n = d.groupby(KEY).size()
    d = d.groupby(KEY).sum()[(n == w).to_numpy()].reset_index()
    cost = pd.read_csv(os.path.join(DATA, "costs.csv")).set_index("part").cost
    fleets = {}
    for (k, s), g in d.groupby(["kind", "site"]):
        if g.asset.nunique() >= MIN_MACHINES:
            parts = [c for c in g.columns[4:] if g[c].sum() >= MIN_ORDERS]
            fleets[f"{k} {s[-1]}"] = (g[["asset", "block"] + parts].reset_index(drop=True), parts, cost[parts].to_numpy())
    return fleets


def cells(g, parts):
    """One row per machine-period and part."""
    n, P = len(g), len(parts)
    c = pd.DataFrame(dict(asset=np.repeat(g.asset.to_numpy(), P), block=np.repeat(g.block.to_numpy(), P),
                          ref=np.tile(parts, n), failures=g[parts].to_numpy().ravel(), hours=1.0))
    c["mb"] = c.asset + "|" + c.block.astype(str)
    c["mr"] = c.asset + "|" + c.ref
    return c


def by_levels(c, terms):
    """The term with most levels goes last, as CountModel wants."""
    return sorted(terms, key=lambda t: c[t].nunique())


def score(plan, Y):
    """`apart` is the cover the plan would have if the same demands of the items were independent."""
    short = Y > plan
    return dict(units=int(plan.sum()), covered=int((~short.any(axis=1)).sum()), short=int(short.sum()), n=len(Y),
                apart=float(np.prod(1 - short.mean(axis=0))))


def observed(Y):
    """The demands on record as a law, one state per machine-period."""
    return Mixture(np.full(len(Y), 1 / len(Y)), [(y[:, None] <= np.arange(y.max() + 2)).astype(float) for y in Y.T])


def forward(a):
    fleet, b, days, stage, silences = a
    g, parts, cost = load(days, silences)[fleet]
    year = 364 // days
    # the kit is made of the parts known before the first test
    early = g[g.block < 3 * year]
    keep = [i for i, p in enumerate(parts) if early[p].sum() >= MIN_ORDERS / 2]
    parts, cost = [parts[i] for i in keep], cost[keep]
    rng = np.random.default_rng([SEED, days, b, sum(map(ord, fleet)), stage])
    past = g[g.block < b]
    train, rows, info = cells(past, parts), [], []
    draws, record = {}, {}
    if stage == 1:
        test = g[(g.block >= b) & (g.block < b + year)]
        terms = by_levels(train, ["ref", "block", "asset", "mb", "mr"])
        m = CountModel(train, [], terms).fit()
        draws["shared"] = (m, m.draws(8000, rng))
        info.append(dict(fleet=fleet, block=b, days=days, ess=m.ess, grad=m.grad, phi=m.phi, **{f"sd_{t}": s for t, s in zip(terms, m.sigma)}))
    elif stage == 3:
        test = g[(g.block >= b) & (g.block < b + year)]
        m = CountModel(train, [], by_levels(train, ["ref", "asset", "mr"])).fit()
        draws["yearly"] = (m, m.draws(8000, rng))
    elif stage == 2:
        test = g[g.block == b]
        for w in WINDOWS:
            late = past[past.block >= b - w * 84 // days]
            c = cells(late, parts)
            m = CountModel(c, [], by_levels(c, ["ref", "asset", "mr"])).fit()
            draws[f"last {w}"], record[f"last {w}"] = (m, m.draws(8000, rng)), len(late)
    else:
        test = g[g.block == b]
        terms = by_levels(train, ["ref", "asset", "mr"])
        m = CountModel(train, [], terms).fit()
        ml = CountModel(train, [], terms).fit(prior=False)
        late = cells(past[past.block >= b - 2 * year], parts)
        record["recent"] = len(late) // len(parts)
        near = CountModel(late, [], by_levels(late, terms)).fit()
        draws = dict(full=(m, m.draws(8000, rng)), plugin=(ml, ml.draws(8000, rng, plugin=True)), recent=(near, near.draws(8000, rng)))
    tot = train.groupby(["ref", "asset"]).agg(y=("failures", "sum"), E=("hours", "sum")).reset_index()
    rate = train.groupby("ref").failures.mean().reindex(parts).to_numpy()
    prior = {p: gamma_prior(x.y.to_numpy(float), x.E.to_numpy()) for p, x in tot.groupby("ref")}
    for (asset, t), x in test.groupby(["asset", "block"]):
        y = x[parts].to_numpy()
        new = cells(x, parts)
        mu = {k: m.rates(new, D, rng) for k, (m, D) in draws.items()}
        if stage == 0:
            own = tot[tot.asset == asset].set_index("ref").reindex(parts)
            shape = np.array([prior[p][0] for p in parts]) + own.y.fillna(0).to_numpy()
            scale = 1 / (np.array([prior[p][1] for p in parts]) + own.E.fillna(0).to_numpy())
            mu.update(part=rate[None, :], gamma=rng.gamma(shape, scale, (8000, len(parts))))
        for k, v in mu.items():
            mix = mixture(v)
            laws = mix.laws()
            lp = float(sum(math.log(max(l.cdf(i) - (l.cdf(i - 1) if i else 0.0), 1e-12)) for l, i in zip(laws, y[0])))
            for level in TEST:
                plans = {k: robust_plan(laws, cost, level).plan}
                if stage == 1:
                    plans["joint"] = mix.plan(cost, level, plans[k]).plan
                for name, s in plans.items():
                    rows.append(dict(fleet=fleet, asset=asset, block=t, method=name, level=level, record=record.get(k, len(past)), cost=float(s @ cost),
                                     nominal=mix.cover(s), log_score=lp, **score(s, y)))
    return rows, info


def spread(a):
    fleet, days = a
    g, parts, _ = load(days)[fleet]
    c = cells(g, parts)
    rng = np.random.default_rng([SEED, 1, days])
    terms = by_levels(c, ["ref", "block", "asset", "mb", "mr"])
    m = CountModel(c, [], terms).fit()
    _, sig, phi = m.draws(4000, rng)
    v = {t: sig[:, i] ** 2 for i, t in enumerate(terms)}
    v["cell"] = np.log1p(1 / phi)
    out = dict(fleet=fleet, days=days, machines=g.asset.nunique(), periods=len(g), parts=len(parts), orders=int(g[parts].to_numpy().sum()),
               none=float((g[parts].sum(axis=1) == 0).mean()), ess=m.ess, grad=m.grad)
    f = {"within": v["mb"] / (v["mb"] + v["cell"]), "dated": (v["mb"] + v["block"]) / (v["mb"] + v["block"] + v["cell"])}
    for k, x in {**{f"sd_{t}": np.sqrt(z) for t, z in v.items()}, **f}.items():
        out.update({k: float(np.median(x)), k + "_lo": float(np.quantile(x, 0.025)), k + "_hi": float(np.quantile(x, 0.975))})
    return [out], []


def length(a):
    fleet, days, split = a
    record, parts, cost = load(days)[fleet]
    rng = np.random.default_rng([SEED, 2, days, split, sum(map(ord, fleet))])
    order = rng.permutation(len(record))
    demand = record[parts].to_numpy()
    pool, Y = order[:len(record) // 2], demand[order[len(record) // 2:]]
    rows, fits = [], []
    lengths = tuple(t * 84 // days for t in LENGTHS)
    for T in lengths + (len(pool),):
        if T > len(pool):
            continue
        for r in range(REPEATS if T < len(pool) else 1):
            c = cells(record.iloc[rng.choice(pool, T, replace=False)], parts)
            one = pd.DataFrame(dict(ref=parts, mb="next", hours=1.0))
            for name, terms in (("alone", ["ref"]), ("shared", by_levels(c, ["ref", "mb"]))):
                m = CountModel(c, [], terms).fit()
                mix = mixture(m.rates(one, m.draws(8000, rng), rng))
                laws = mix.laws()
                fit = dict(fleet=fleet, split=split, T=T, full=int(T == len(pool)), repeat=r, model=name, phi=m.phi, ess=m.ess,
                           **{f"sd_{t}": s for t, s in zip(terms, m.sigma)})
                plans = {(name, g): robust_plan(laws, cost, g).plan for g in GRID}
                if name == "shared":
                    plans.update({("joint", g): mix.plan(cost, g, plans[name, g]).plan for g in GRID})
                if name == "alone":
                    # shortages of the plan in its own record
                    mine = [score(plans[name, g], c.failures.to_numpy().reshape(T, -1)) for g in LEVELS]
                    mean = m.rates(one, m.draws(2000, np.random.default_rng([SEED, 3, split, T, r])), rng=np.random.default_rng([SEED, 4, split, T, r])).mean(axis=0)
                    guess = [negative_binomial(l, m.phi) for l in mean]
                    for g, x in zip(LEVELS, mine):
                        fit.update({f"missed_{g}": T - x["covered"], f"short_{g}": x["short"], f"alone_{g}": x["apart"],
                                    f"guess_{g}": fitted_load(mean, m.phi, robust_plan(guess, cost, g).plan)})
                else:
                    for g in LEVELS:
                        fit[f"theta_{g}"] = together(laws, plans[name, g], mix.cover(plans[name, g]))
                        fit[f"apart_{g}"] = together(laws, plans[name, g], math.prod(l.cdf(i) for l, i in zip(laws, plans[name, g])))
                if T == len(pool):
                    if name == "alone":
                        # the mean demands and the dispersion taken as true, for the theory
                        lam = c.groupby("ref").failures.mean().reindex(parts).to_numpy()
                        true = [negative_binomial(l, m.phi) for l in lam]
                        fit["mean"] = float(lam.mean())
                        for g in LEVELS:
                            s = robust_plan(true, cost, g).plan
                            fit[f"load_{g}"], fit[f"simple_{g}"] = fitted_load(lam, m.phi, s), record_load(true, s, 1 / lam + 1 / m.phi, m.phi)
                            for t in lengths + (T,):
                                b = 1 + fit[f"load_{g}"] / t
                                fit[f"cost_{g}_{'own' if t == T else t}"] = robust_plan(true, cost, 1 - (1 - g) / b).value / float(cost @ s) - 1
                    else:
                        past = demand[pool]
                        seen = observed(past)
                        plans.update({("counts", g): robust_plan([from_draws(y) for y in past.T], cost, g).plan for g in GRID})
                        plans.update({("counts joint", g): seen.reduce(plans["counts", g], cost, g) for g in GRID})
                fits.append(fit)
                for (k, level), s in plans.items():
                    rows.append(dict(fleet=fleet, split=split, T=T, full=int(T == len(pool)), repeat=r, method=k, level=level,
                                     cost=float(s @ cost), nominal=np.nan if k.startswith("counts") else mix.cover(s), **score(s, Y)))
    return rows, fits


def changed(Y, asset, block, check, rng):
    """The demands with every part shuffled among machine-periods, or with orders lost and false orders added."""
    if check.startswith("shuffled"):
        group = dict(date=block, machine=asset).get(check.split()[-1], np.zeros(len(Y)))
        group, Z = np.unique(group, return_inverse=True)[1], Y.copy()
        stay = np.lexsort((np.arange(len(Y)), group))
        for p in range(Y.shape[1]):
            Z[stay, p] = Y[np.lexsort((rng.random(len(Y)), group)), p]
        return Z
    lost = dict([("20% lost", 0.2), ("40% lost", 0.4), ("20% lost, 20% false", 0.2)]).get(check, 0)
    Z = rng.binomial(Y, 1 - lost) if lost else Y
    return Z + rng.poisson(0.2 * Y.mean(axis=0), Y.shape) if check.endswith("false") else Z


def checks(a):
    fleet, check, split = a
    days = int(check.split()[0]) if check.endswith("days") else 84
    record, parts, cost = load(days, check == "silences kept")[fleet]
    rng = np.random.default_rng([SEED, 5, CHECKS.index(check), split, sum(map(ord, fleet))])
    demand = changed(record[parts].to_numpy(), record.asset.to_numpy(), record.block.to_numpy(), check, rng)
    record = record.assign(**dict(zip(parts, demand.T)))
    if check == "equal costs":
        cost = np.ones(len(parts))
    if check == "other machines":
        names = rng.permutation(record.asset.unique())
        half = record.asset.isin(names[:len(names) // 2]).to_numpy()
    else:
        half = rng.permutation(len(record)) < len(record) // 2
    c, Y, rows = cells(record[half], parts), demand[~half], []
    one = pd.DataFrame(dict(ref=parts, mb="next", hours=1.0))
    for name, terms in (("alone", ["ref"]), ("shared", by_levels(c, ["ref", "mb"]))):
        m = CountModel(c, [], terms).fit()
        mix = mixture(m.rates(one, m.draws(8000, rng), rng))
        for g in LEVELS:
            plans = {name: robust_plan(mix.laws(), cost, g).plan}
            if name == "shared":
                plans["joint"] = mix.plan(cost, g, plans[name]).plan
            rows += [dict(fleet=fleet, check=check, split=split, method=k, level=g, cost=float(s @ cost), nominal=mix.cover(s), **score(s, Y))
                     for k, s in plans.items()]
    return rows, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("forward", "spread", "length", "checks"))
    ap.add_argument("--days", type=int, default=84)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--silences", action="store_true")
    a = ap.parse_args()
    F = load(a.days, a.silences)
    if a.part == "forward":
        year = 364 // a.days
        jobs = []
        for f, (g, _, _) in F.items():
            blocks = [b for b in sorted(g.block.unique()) if b >= 3 * year]
            if a.silences:
                jobs += [(f, b, a.days, 0, True) for b in blocks]
            else:
                jobs += [(f, b, a.days, s, False) for b in blocks if (b - 3 * year) % year == 0 for s in (1, 3)] + [(f, b, a.days, s, False) for b in blocks for s in (0, 2)]
        jobs.sort(key=lambda j: (j[3] != 1, -j[1]))
        run = forward
    elif a.part == "spread":
        run, jobs = spread, [(f, a.days) for f in F]
    elif a.part == "checks":
        run, jobs = checks, [(f, k, s) for s in range(SPLITS) for k in CHECKS for f in F]
    else:
        run, jobs = length, [(f, a.days, s) for s in range(SPLITS) for f in F]
    rows, extra = [], []
    with Pool(a.jobs) as p:
        for i, (r, e) in enumerate(p.imap_unordered(run, jobs, chunksize=1)):
            rows, extra = rows + r, extra + e
            print(i + 1, "of", len(jobs), flush=True)
    out = OUT if a.part == "spread" else os.path.join(OUT, "raw")
    os.makedirs(out, exist_ok=True)
    d, name = pd.DataFrame(rows), f"machines_{a.part}_{a.days}d" + ("_silences" if a.silences else "")
    d.sort_values(list(d.columns[:7])).to_csv(os.path.join(out, name + (".csv" if a.part == "spread" else ".csv.gz")), index=False)
    if extra:
        e = pd.DataFrame(extra)
        e.sort_values(list(e.columns[:3])).to_csv(os.path.join(out, name + "_fits.csv"), index=False)


if __name__ == "__main__":
    main()
