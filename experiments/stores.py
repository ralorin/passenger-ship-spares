"""
The mining orders of machines.py with one store for each fleet: the asset is the whole fleet, a
period 28 days (or 84) and the demand of an item the orders of that part by all the machines at
work, whose number is taken as known. Study added after the results for single machines.

  forward   every period from the fourth year on is planned with the orders before it
              part     Poisson, orders of the part per machine-period so far
              alone    hierarchical model with an effect of the part
              recent   the same fitted to the last three years
              shared   the same with an effect of the period, common to all parts
              joint    plan for the joint law of that model
  halves    periods split at random in two halves: plans from T periods of one half are tried on
            the other half. Also writes the dates of the periods with a shortage
  late      random halves of the periods from the fourth year on, without short records
  years     the splits of `halves` with a model whose rates may change from one year to the next:
            effects of the part, the year and the part in the year, and the same with the
            effect of the period

    python stores.py forward|halves|late|years [--days 28] [--jobs 6]   -> data/v3/raw/stores_*
"""
import argparse
import math
import os
from multiprocessing import Pool

import machines
import numpy as np
import pandas as pd
from fleet_study import mixture
from jointspares import fitted_load, negative_binomial, robust_plan, together
from jointspares.hierarchical import CountModel

LENGTHS = (5, 10, 20, 40)  # periods on record, those that fit in half of the periods of the fleet
SPLITS, REPEATS = 20, 5
SEED = machines.SEED + 1
LEVELS, GRID = machines.LEVELS, machines.GRID


def load(days):
    """Orders by part and machines at work (`n`) in every period, by fleet."""
    out = {}
    for f, (g, parts, cost) in machines.load(days).items():
        y = g.groupby("block")[parts].sum()
        y["n"] = g.groupby("block").size()
        out[f] = (y.reset_index(), parts, cost)
    return out


def cells(y, parts):
    return pd.DataFrame(dict(block=np.repeat(y.block.to_numpy(), len(parts)), ref=np.tile(parts, len(y)), failures=y[parts].to_numpy().ravel(),
                             hours=np.repeat(y.n.to_numpy(float), len(parts))))


def fit(y, parts, shared, rng):
    c = cells(y, parts)
    m = CountModel(c, [], machines.by_levels(c, ["ref", "block"]) if shared else ["ref"]).fit()
    return m, m.draws(8000, rng)


def predicted(model, parts, n, rng):
    """Joint predictive law for a new period with n machines."""
    m, D = model
    return mixture(m.rates(pd.DataFrame(dict(ref=parts, block="next", hours=float(n))), D, rng))


def forward(a):
    fleet, b, days = a
    y, parts, cost = load(days)[fleet]
    year = 364 // days
    early = y[y.block < 3 * year]
    keep = [i for i, p in enumerate(parts) if early[p].sum() >= machines.MIN_ORDERS / 2]
    parts, cost = [parts[i] for i in keep], cost[keep]
    rng = np.random.default_rng([SEED, days, b, sum(map(ord, fleet))])
    past, now = y[y.block < b], y[y.block == b]
    n, Y = int(now.n.iloc[0]), now[parts].to_numpy()
    late = past[past.block >= b - 3 * year]
    models = dict(alone=fit(past, parts, False, rng), recent=fit(late, parts, False, rng), shared=fit(past, parts, True, rng))
    laws = {k: predicted(m, parts, n, rng) for k, m in models.items()}
    laws["part"] = mixture((past[parts].sum() / past.n.sum() * n).to_numpy()[None, :])
    rows = []
    for k, mix in laws.items():
        for g in machines.TEST:
            plans = {k: robust_plan(mix.laws(), cost, g).plan}
            if k == "shared":
                plans["joint"] = mix.plan(cost, g, plans[k]).plan
            rows += [dict(fleet=fleet, block=b, method=name, level=g, machines=n, record=len(late if k == "recent" else past), cost=float(s @ cost),
                          nominal=mix.cover(s), **machines.score(s, Y)) for name, s in plans.items()]
    info = [dict(fleet=fleet, block=b, model=k, phi=m.phi, ess=m.ess, grad=m.grad, **{f"sd_{t}": s for t, s in zip(m.random, m.sigma)}) for k, (m, _) in models.items()]
    return rows, info, []


def halves(a, late=False):
    fleet, split, days = a
    y, parts, cost = load(days)[fleet]
    if late:
        y = y[y.block >= 3 * 364 // days]
    rng = np.random.default_rng([SEED, 2, days, split, sum(map(ord, fleet))])
    order = rng.permutation(len(y))
    pool, test = y.iloc[order[:len(y) // 2]], y.iloc[order[len(y) // 2:]]
    usual, rows, fits, dates = int(y.n.median()), [], [], []
    lengths = [] if late else [T for T in LENGTHS if T < len(pool)]
    for T in lengths + [len(pool)]:
        full = T == len(pool)
        for r in range(1 if full else REPEATS):
            record = pool if full else pool.iloc[rng.choice(len(pool), T, replace=False)]
            for name in ("alone", "shared") if full else ("alone",):
                model = fit(record, parts, name == "shared", rng)
                kept = {}
                for n, now in test.groupby("n"):
                    mix, Y = predicted(model, parts, n, rng), now[parts].to_numpy()
                    for g in GRID:
                        plans = {name: robust_plan(mix.laws(), cost, g).plan}
                        if name == "shared":
                            plans["joint"] = mix.plan(cost, g, plans[name]).plan
                        for k, s in plans.items():
                            kept.setdefault((k, g), []).append((len(Y) * float(s @ cost), Y > s))
                            if full and g in LEVELS:
                                dates += [dict(fleet=fleet, split=split, method=k, level=g, block=b, machines=n, nominal=mix.cover(s), short=int(v.sum()))
                                          for b, v in zip(now.block, Y > s)]
                for (k, g), x in kept.items():
                    short = np.vstack([v for _, v in x])
                    rows.append(dict(fleet=fleet, split=split, T=T, full=int(full), repeat=r, method=k, level=g, cost=sum(v for v, _ in x) / len(short),
                                     covered=int((~short.any(axis=1)).sum()), short=int(short.sum()), n=len(short), apart=float(np.prod(1 - short.mean(axis=0)))))
                if full:
                    m, mix = model[0], predicted(model, parts, usual, rng)
                    out = dict(fleet=fleet, split=split, T=T, model=name, machines=usual, phi=m.phi, **{f"sd_{t}": s for t, s in zip(m.random, m.sigma)})
                    lam = (record[parts].sum() / record.n.sum() * usual).to_numpy()
                    for g in LEVELS:
                        if name == "shared":
                            laws = mix.laws()
                            s = robust_plan(laws, cost, g).plan
                            out[f"theta_{g}"] = together(laws, s, mix.cover(s))
                            out[f"apart_{g}"] = together(laws, s, math.prod(l.cdf(i) for l, i in zip(laws, s)))
                        else:
                            # the mean demands and the dispersion taken as true, for the theory
                            true = [negative_binomial(l, m.phi) for l in lam]
                            s = robust_plan(true, cost, g)
                            out[f"mean_{g}"], out[f"load_{g}"] = lam.mean(), fitted_load(lam, m.phi, s.plan)
                            for t in lengths + [T]:
                                out[f"cost_{g}_{'own' if t == T else t}"] = robust_plan(true, cost, 1 - (1 - g) / (1 + out[f"load_{g}"] / t)).value / s.value - 1
                    fits.append(out)
    return rows, fits, dates


def late(a):
    return halves(a, late=True)


def years(a):
    fleet, split, days = a
    y, parts, cost = load(days)[fleet]
    y["year"] = y.block * days // 364
    rng = np.random.default_rng([SEED, 2, days, split, sum(map(ord, fleet))])
    order = rng.permutation(len(y))
    pool, test = y.iloc[order[:len(y) // 2]], y.iloc[order[len(y) // 2:]]
    c = cells(pool, parts)
    c["year"] = np.repeat(pool.year.to_numpy(), len(parts))
    c["part_year"] = c.ref + "|" + c.year.astype(str)
    dates, fits = [], []
    for name, terms in (("years", []), ("years_shared", ["block"])):
        m = CountModel(c, [], machines.by_levels(c, ["ref", "year", "part_year"] + terms)).fit()
        D = m.draws(8000, rng)
        for (n, t), now in test.groupby(["n", "year"]):
            new = pd.DataFrame(dict(ref=parts, year=t, part_year=[f"{p}|{t}" for p in parts], block="next", hours=float(n)))
            mix, Y = mixture(m.rates(new, D, rng)), now[parts].to_numpy()
            for g in LEVELS:
                s = robust_plan(mix.laws(), cost, g).plan
                dates += [dict(fleet=fleet, split=split, method=name, level=g, block=b, machines=n, nominal=mix.cover(s), short=int(v.sum()), cost=float(s @ cost))
                          for b, v in zip(now.block, Y > s)]
        fits.append(dict(fleet=fleet, split=split, T=len(pool), model=name, phi=m.phi, **{f"sd_{t}": v for t, v in zip(m.random, m.sigma)}))
    rows = [dict(fleet=fleet, split=split, T=len(pool), full=1, repeat=0, method=k, level=g, cost=x.cost.mean(), covered=int((x.short == 0).sum()),
                 short=int(x.short.sum()), n=len(x)) for (k, g), x in pd.DataFrame(dates).groupby(["method", "level"])]
    return rows, fits, dates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("forward", "halves", "late", "years"))
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    F = load(a.days)
    if a.part == "forward":
        run, jobs = forward, [(f, b, a.days) for f, (y, _, _) in F.items() for b in y.block[y.block >= 3 * 364 // a.days]]
        jobs.sort(key=lambda j: -j[1])
    else:
        run, jobs = dict(halves=halves, late=late, years=years)[a.part], [(f, s, a.days) for s in range(SPLITS) for f in F]
    rows, extra, dates = [], [], []
    with Pool(a.jobs) as p:
        for i, (r, e, t) in enumerate(p.imap_unordered(run, jobs, chunksize=1)):
            rows, extra, dates = rows + r, extra + e, dates + t
            if i % 20 == 0:
                print(i + 1, "of", len(jobs), flush=True)
    name = os.path.join(machines.OUT, "raw", f"stores_{a.part}_{a.days}d")
    d, e = pd.DataFrame(rows), pd.DataFrame(extra)
    d.sort_values(list(d.columns[:7])).to_csv(name + ".csv.gz", index=False)
    e.sort_values(list(e.columns[:4])).to_csv(name + "_fits.csv", index=False)
    if dates:
        t = pd.DataFrame(dates)
        t.sort_values(list(t.columns[:5])).to_csv(name + "_dates.csv.gz", index=False)


if __name__ == "__main__":
    main()
