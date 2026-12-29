"""
Plans for the seven power-electronic items of one large passenger ship.

Installed units, powered hours and rates per day come from data/v2/ship_cases.json
(analysis/ship_cases.py): published datasheet rates and cabin counts, assumed field
factor, costs and event parameters. Rates enter with every digit stored; rounding
them to two decimals moves the cover by more than the margin of the 99 % target.

    python ship_case.py            writes data/v3/ship_case.csv and ship_case_extra.json
"""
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
from jointspares import (bonferroni_plan, max_cover_plan, milp_plan, one_factor, poisson_lognormal, reach,  # noqa: E402
                         quantile_plan, robust_plan, with_events)
from jointspares.laws import poisson_law  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
SHIP = json.load(open(os.path.join(HERE, "..", "data", "v2", "ship_cases.json"), encoding="utf-8"))
RATE, COST = np.array(SHIP["failures_per_day"]), np.array(SHIP["cost"])
UNITS = np.array(SHIP["installed"])
# litres per packed spare, assumed: used only to show a storage limit
VOLUME = np.array([0.8, 0.5, 6.0, 2.0, 2.0, 2.5, 25.0])
LEVEL = 0.99


def case(a):
    days, sigma, level = a
    lam = RATE * days
    laws = [poisson_lognormal(l, sigma, tail=1e-10) for l in lam]
    t = time.perf_counter()
    r = robust_plan(laws, COST, level)
    sec = time.perf_counter() - t
    b, q = bonferroni_plan(laws, COST, level), quantile_plan(laws, level)
    lo = math.prod(l.bracket(k)[0] for l, k in zip(laws, r.plan))
    hi = math.prod(l.bracket(k)[1] for l, k in zip(laws, r.plan))
    prod = lambda s, L=laws: math.prod(l.cdf(k) for l, k in zip(L, s))
    row = dict(days=days, sigma=sigma, level=level, total=float(lam.sum()), seconds=sec, optimal=r.optimal,
               robust=" ".join(map(str, r.plan)), units=int(r.plan.sum()), cost=r.value, cover_lo=lo, cover_hi=hi,
               bonferroni=" ".join(map(str, b.plan)), bonferroni_cost=b.value,
               floor=1 - sum(1 - l.cdf(k) for l, k in zip(laws, r.plan)),
               quantile=" ".join(map(str, q)), quantile_cost=float(COST @ q), quantile_cover=prod(q),
               shortage=sum(float(l.shortage()[k]) for l, k in zip(laws, r.plan)))
    row["unused"] = row["units"] - row["total"] + row["shortage"]          # units left at the end, on average
    pois = robust_plan([poisson_law(l, tail=1e-10) for l in lam], COST, level)
    row.update(poisson_cost=pois.value, poisson_cover=prod(pois.plan))
    more = [poisson_lognormal(1.25 * l, sigma) for l in lam]
    row["cover_rate_125"] = prod(r.plan, more)
    wide = [poisson_lognormal(l, math.hypot(sigma, 0.4)) for l in lam]
    row["cover_wider"] = prod(r.plan, wide)
    smax = np.maximum(reach(laws, COST, level, r.value), r.plan + 3)
    for f in (0.5, 1.0):
        m = one_factor(lam, np.full(7, sigma), f, smax=smax)
        start = m.plan(COST, level, r.plan).plan
        e = m.exact(COST, level, start, seconds=1800)
        row.update({f"cost_f{f:g}": e.value, f"done_f{f:g}": e.optimal, f"cover_f{f:g}": m.cover(e.plan), f"cover_robust_f{f:g}": m.cover(r.plan),
                    f"cover_quantile_f{f:g}": m.cover(q), f"nodes_f{f:g}": e.labels})
    # events: 2 a year, each losing 0.05 % of the units (assumed)
    rate = SHIP["events_per_year"] * days / 365.0
    ev = [with_events(l, int(n), SHIP["event_share"], rate) for l, n in zip(laws, UNITS)]
    m = one_factor(lam, np.full(7, sigma), 0.0, smax=smax).with_events(list(UNITS), SHIP["event_share"], rate)
    re = robust_plan(ev, COST, level)
    big = one_factor(lam, np.full(7, sigma), 0.0, smax=[int(k) + 3 for k in re.plan]).with_events(list(UNITS), SHIP["event_share"], rate)
    j = big.plan(COST, level, re.plan).plan
    row.update(event_chance=-math.expm1(-rate), cover_with_events=m.cover(r.plan), event_robust_cost=re.value,
               event_known_cost=float(COST @ j), event_robust_cover=big.cover(re.plan))
    return row


def extra():
    """Variants of the decision for a fortnight and sigma = 0.6."""
    laws = [poisson_lognormal(l, 0.6, tail=1e-10) for l in RATE * 14]
    r = robust_plan(laws, COST, LEVEL)
    out = dict(base=dict(plan=r.plan.tolist(), cost=r.value, volume=float(VOLUME @ r.plan)))
    out["budget"] = []
    for B in (30, 40, 50, 60, r.value, 80, 100):
        s = max_cover_plan(laws, COST, B)
        out["budget"].append(dict(budget=float(B), cover=s.info["cover"], cost=float(COST @ s.plan), plan=s.plan.tolist(), certified=s.optimal))
    # storage: least volume able to meet the target, and what smaller limits allow
    v = robust_plan(laws, VOLUME, LEVEL)
    out["least_volume"] = dict(volume=v.value, plan=v.plan.tolist(), cost=float(COST @ v.plan), certified=v.optimal)
    out["storage"] = []
    for V in (120, 100, 90, 80, 70, 60):
        s = max_cover_plan(laws, VOLUME, V)
        out["storage"].append(dict(limit=V, cover=s.info["cover"], volume=float(VOLUME @ s.plan), cost=float(COST @ s.plan), plan=s.plan.tolist(), certified=s.optimal))
    out["storage_and_cost"] = []
    for g, V in ((0.95, 90), (0.95, 80), (0.975, 105), (0.975, 97)):
        free = robust_plan(laws, COST, g)
        plan, status, _, _ = milp_plan(laws, COST, g, limits=[(VOLUME, V)])
        out["storage_and_cost"].append(dict(level=g, limit=V, free_cost=free.value, free_volume=float(VOLUME @ free.plan), status=status,
                                            cost=None if plan is None else float(COST @ plan), plan=None if plan is None else plan.tolist()))
    groups = {"technical and fan-coil drives, 99.5 %": ([2, 6], 0.995), "the rest, 95 %": ([0, 1, 3, 4, 5], 0.95)}
    plan, det = np.zeros(7, int), {}
    for k, (i, g) in groups.items():
        s = robust_plan([laws[p] for p in i], COST[i], g)
        plan[i] = s.plan
        det[k] = dict(cost=s.value, cover=math.exp(-s.used))
    out["criticality"] = dict(plan=plan.tolist(), cost=float(COST @ plan), groups=det,
                              joint=math.prod(l.cdf(k) for l, k in zip(laws, plan)))
    # cost against the target, for the whole ship and with a target of its own for the drives
    out["frontier"] = []
    for sigma in (0.3, 0.6, 1.2):
        L = [poisson_lognormal(l, sigma, tail=1e-10) for l in RATE * 14]
        for g in (0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999):
            s = robust_plan(L, COST, g)
            out["frontier"].append(dict(sigma=sigma, level=g, cost=s.value, units=int(s.plan.sum()), certified=s.optimal))
    drives, rest = groups["technical and fan-coil drives, 99.5 %"][0], groups["the rest, 95 %"][0]
    out["two_targets"] = []
    for g in (0.8, 0.9, 0.95, 0.99):
        a, b = robust_plan([laws[p] for p in drives], COST[drives], 0.995), robust_plan([laws[p] for p in rest], COST[rest], g)
        out["two_targets"].append(dict(drives=0.995, rest=g, cost=a.value + b.value, cost_drives=a.value, units=int(a.plan.sum() + b.plan.sum()),
                                       joint=math.exp(-a.used - b.used), certified=a.optimal and b.optimal))
    lam2 = np.round(RATE * 14, 2)
    out["rounded_rates_cover"] = math.prod(poisson_lognormal(l, 0.6).cdf(k) for l, k in zip(lam2, r.plan))
    s = robust_plan([poisson_lognormal(l, 0.6) for l in lam2], COST, LEVEL)
    out["rounded_rates_plan"] = dict(plan=s.plan.tolist(), cost=s.value,
                                     true_cover=math.prod(l.cdf(k) for l, k in zip(laws, s.plan)))
    return out


def main():
    jobs = [(d, s, LEVEL) for d in (7, 14, 28, 56) for s in (0.3, 0.6, 0.9, 1.2)] + [(14, 0.6, g) for g in (0.95, 0.975, 0.999)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as pool:
        T = pd.DataFrame(pool.map(case, jobs, chunksize=1))
    T.to_csv(os.path.join(OUT, "ship_case.csv"), index=False)
    x = extra()
    json.dump(x, open(os.path.join(OUT, "ship_case_extra.json"), "w"), indent=1)
    print(T.drop(columns=["robust", "bonferroni", "quantile"]).T.to_string())
    print(json.dumps(x, indent=1))


if __name__ == "__main__":
    main()
