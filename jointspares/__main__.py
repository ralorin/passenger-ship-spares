"""
Offline planner.

    python -m jointspares train records.csv --out model.npz [--fixed c1 c2] [--random item maker ship ship_ref]
    python -m jointspares plan model.npz mission.csv --level 0.99 [--any-dependence] [--out plan.csv]
    python -m jointspares plan model.npz mission.csv --budget 40
    python -m jointspares plan model.npz mission.csv --level 0.99 --joint

records.csv   one row per cell: item, failures, hours and the columns named in
              --fixed and --random (missions with no failure included); with an
              mtbf_h column the model learns departures from the datasheet
mission.csv   one row per cell of the planned period: item, hours, the same
              columns and, if wanted, `cost` and `held` (stock already on board)

`train` needs the record; `plan` needs only the model file, about 1 MB, and no
network. The plan is the cheapest one whose predicted probability of covering
every demand reaches the level if items are independent, which is the worst
case when they are positively dependent; --any-dependence covers every other case.
--joint adds the cost of a plan for the joint law of the model. It says something about
dependence only if --random has an effect common to the items of a period, with one
level per asset and period (ship_mission in the example).
Warnings are given if a covariate of the mission is outside the values on record, and for
every item, maker or ship that the record does not have: it is planned as new.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import Mixture, bonferroni_plan, max_cover_plan, robust_plan
from .hierarchical import CountModel
from .laws import poisson_cdf_at

FORMAT = 1


def label(v):
    """Identifier as text. One blank cell makes pandas read the ship 2 as 2.0."""
    if pd.isna(v):
        return ""
    return str(int(v)) if isinstance(v, (float, np.floating)) and float(v).is_integer() else str(v).strip()


def labelled(d, names):
    d = d.assign(**{c: d[c].map(label).astype(object) for c in dict.fromkeys(names) if c in d})
    for c in dict.fromkeys(names):
        if c in d and (d[c] == "").any():
            raise ValueError(f"column {c}: {int((d[c] == '').sum())} blank cells, first in row {int(np.argmax(d[c] == '')) + 1}")
    return d


def exposure(d):
    """Hours or, if the table has an mtbf_h column, failures expected at datasheet rates."""
    return d.hours / d.mtbf_h if "mtbf_h" in d else d.hours


def train(records, fixed, random, draws=2000, seed=1):
    d = labelled(records[records.hours > 0].reset_index(drop=True), random)
    d = d.assign(exposure=exposure(d))
    m = CountModel(d, fixed, random, H="exposure").fit()
    Z, sig, phi = m.draws(draws, np.random.default_rng(seed))
    meta = dict(format=FORMAT, fixed=list(fixed), random=list(random), datasheet="mtbf_h" in records,
                levels=[list(lev) for lev in m.levels], failures=int(d.failures.sum()),
                cells=len(d), hours=float(d.hours.sum()), sigma=m.sigma.tolist(), phi=m.phi, ess=m.ess,
                gradient=m.grad, seed=seed, seen={c: [float(d[c].min()), float(d[c].max())] for c in fixed})
    return meta, dict(Z=Z.astype(np.float32), sig=sig.astype(np.float32), phi=phi.astype(np.float32))


def save(path, meta, arrays):
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load(path):
    f = np.load(path)
    meta = json.loads(str(f["meta"]))
    if meta["format"] != FORMAT:
        raise ValueError(f"model file of format {meta['format']}, expected {FORMAT}")
    return meta, {k: f[k].astype(float) for k in ("Z", "sig", "phi")}


def predict(meta, arrays, mission, seed=1):
    """References of the mission and draws of their Poisson means."""
    if meta["datasheet"] != ("mtbf_h" in mission):
        raise ValueError("the mission file must have the column mtbf_h if and only if the record had it")
    m = CountModel.__new__(CountModel)
    m.fixed, m.random, m.p = meta["fixed"], meta["random"], len(meta["fixed"]) + 1
    m.levels = [{k: i for i, k in enumerate(lev)} for lev in meta["levels"]]
    m.at = np.cumsum([m.p] + [len(v) for v in m.levels])[:-1]
    d = mission.assign(exposure=exposure(mission))
    mu = m.rates(d, (arrays["Z"], arrays["sig"], arrays["phi"]), np.random.default_rng(seed), H="exposure")
    refs = sorted(d["item"].unique())
    return refs, mu @ np.array([[float(a == r) for r in refs] for a in d["item"]])


def outside(meta, mission):
    """Covariates of the mission beyond the values on record. The slope there is a guess,
    and a stock can come out many times too large."""
    return [c for c, (lo, hi) in meta.get("seen", {}).items() if mission[c].min() < lo or mission[c].max() > hi]


def unseen(meta, mission):
    return {c: sorted(set(mission[c]) - set(lev)) for c, lev in zip(meta["random"], meta["levels"]) if set(mission[c]) - set(lev)}


def plan(meta, arrays, mission, level=None, budget=None, any_dependence=False, seed=1, joint=False):
    mission = labelled(mission.reset_index(drop=True), ["item"] + meta["random"])
    refs, mu = predict(meta, arrays, mission, seed)
    mix = Mixture.from_means(mu)
    laws = mix.laws()
    cost = np.ones(len(refs))
    if "cost" in mission:
        cost = mission.groupby("item").cost.first()[refs].to_numpy(float)
    if budget is not None:
        s = max_cover_plan(laws, cost, budget)
    else:
        s = (bonferroni_plan if any_dependence else robust_plan)(laws, cost, level)
    n = s.plan
    F = np.array([l.cdf(k) for l, k in zip(laws, n)])
    out = pd.DataFrame(dict(item=refs, stock=n, expected_demand=[l.mean for l in laws], cover=F,
                            expected_shortage=[float(l.shortage()[min(int(k), l.smax)]) for l, k in zip(laws, n)]))
    if "held" in mission:
        held = mission.groupby("item").held.first()[refs].to_numpy()
        out["to_load"] = np.maximum(n - held, 0)
    # least_cost: no cheaper plan for these draws. draws_se: error of if_independent
    # that comes from having a finite number of them
    share = sum(poisson_cdf_at(mu[:, p], int(k)) / max(f, 1e-300) for p, (k, f) in enumerate(zip(n, F)))
    info = {}
    if joint and level is not None:
        info = dict(joint_cost=mix.plan(cost, level, n).value)
        info["joint_saving"] = 1 - info["joint_cost"] / max(float(cost @ n), 1e-300)
    # mean number of items short when at least one is, under the fitted joint law
    covered = mix.cover(n)
    if covered < 1:
        info["short_together"] = float(np.sum(1 - F) / (1 - covered))
    return out, dict(info, cost=float(cost @ n), least_cost=bool(s.optimal), if_independent=float(F.prod()),
                     draws_se=float(F.prod() * share.std() / np.sqrt(len(mu))),
                     any_dependence=float(max(0.0, 1 - np.sum(1 - F))), model_dependence=covered, seconds=s.seconds,
                     outside_record=outside(meta, mission), not_on_record=unseen(meta, mission))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jointspares", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("records")
    t.add_argument("--out", required=True)
    t.add_argument("--fixed", nargs="*", default=[])
    t.add_argument("--random", nargs="*", default=["item", "maker", "ship", "ship_ref"])
    t.add_argument("--draws", type=int, default=2000)
    t.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("plan")
    p.add_argument("model")
    p.add_argument("mission")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--level", type=float)
    g.add_argument("--budget", type=float)
    p.add_argument("--any-dependence", action="store_true")
    p.add_argument("--joint", action="store_true")
    p.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        meta, arrays = train(pd.read_csv(a.records), a.fixed, a.random, a.draws, a.seed)
        save(a.out, meta, arrays)
        print(json.dumps({k: meta[k] for k in ("cells", "failures", "hours", "sigma", "phi", "ess", "gradient")}))
        return 0
    meta, arrays = load(a.model)
    table, info = plan(meta, arrays, pd.read_csv(a.mission), a.level, a.budget, a.any_dependence, joint=a.joint)
    print(table.to_string(index=False))
    print(json.dumps(info))
    if info["outside_record"]:
        print("warning: outside the values on record:", ", ".join(info["outside_record"]), file=sys.stderr)
    for c, v in info["not_on_record"].items():
        print(f"warning: {c} not on record, planned as new:", ", ".join(v), file=sys.stderr)
    if a.out:
        table.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
