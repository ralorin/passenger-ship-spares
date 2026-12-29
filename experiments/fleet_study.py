"""
Out-of-sample comparison of predictors and plans on the simulated fleets.

Part `plans` (scenarios of fleet_world.SCENARIOS). In each fleet one ship per
class is withheld from the record; plans are made for missions that start after the
record ends, on known and on withheld ships, at 95 and 99 %. Every
predictor gives a matrix of Poisson means (draws x items) and the same exact
optimiser turns it into a plan, so the columns differ in one thing at a time:

  datasheet   Poisson, datasheet rates                        exact optimum
  scaled      Poisson, datasheet rates x one factor fitted to the record
  glm         Poisson regression on the covariates, with coefficient uncertainty
  pooled      negative binomial regression, no ship effects
  gamma       gamma-Poisson empirical Bayes per item
  plugin      hierarchical model, every parameter at its estimate
  coef        hierarchical model, variance parameters fixed at the ML estimate
  full        hierarchical model, variance parameters integrated (used below too)
  full_bonf   full, plan valid under every dependence
  full_quant  full, each item at its own quantile
  full_joint  full, plan for the joint predictive law (heuristic search)
  known       ship effects and generator known, only the mission is random

The marginal laws are averages of Poisson distribution functions over draws, not
empirical frequencies. Plans are scored with fleet_world.Truth.

Part `events`: supply events added to the operational world, and four ways of
planning for them (see `event_plans`).

Part `records`: the operational world with faults put into the record.

Part `priors`: other priors for the integrated model, on the same fleets.

Part `mission`: the integrated model with one more effect, common to the items of a
mission, and its plans for independent items (mission) and for its own joint law
(mission_joint), next to those of the generating law (known, known_joint).

    python fleet_study.py plans|events|records|priors|mission --fleets 40 [--workers 5] [--only NAME]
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from fleet_world import COST, REFS, SCENARIOS, WORK, Truth, positive_poisson, simulate  # noqa: E402
from jointspares import Mixture, bonferroni_plan, quantile_plan, robust_plan  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
RAW = os.path.join(OUT, "raw")
SEED = 20261229
LEVELS = (0.95, 0.99)
DRAWS = 4000
PER_SHIP = 2                 # missions scored per ship
FIXED = ["crew", "temp_inside", "temp_exterior", "temp_technical", "temp_galley", "log_age", "occ_c"]
RANDOM = ["ref", "maker", "ship", "sp"]


def prepare(d):
    """Failures expected at datasheet rates are the exposure of every model."""
    d = d.copy()
    d["expected"], d["expected_plan"] = d.hours / d.mtbf_h, d.hours_plan / d.mtbf_h
    for p in REFS[1:]:
        d[f"ref={p}"] = (d.ref == p).astype(float)
    for m in sorted(d.maker.unique()):
        if m.endswith(":1"):
            d[f"maker={m}"] = (d.maker == m).astype(float)
    return d


def columns(d, prefix):
    return [c for c in d.columns if c.startswith(prefix)]


mixture = Mixture.from_means


class Predictors:
    def __init__(self, train, rng, which=None, y="failures", scale=0.5, coef_sd=None):
        self.rng, self.train = rng, train
        ds = train.hours / train.mtbf_h
        self.factor = float(train[y].sum() / ds.sum())
        refs, mk = columns(train, "ref="), columns(train, "maker=")
        use = lambda k: which is None or k in which
        self.info, self.D = {}, {}
        if use("glm"):
            self.glm = CountModel(train, FIXED + refs + mk, [], y=y, H="expected", family="poisson").fit()
            self.D["glm"] = self.glm.draws(DRAWS, rng)
        if use("pooled"):
            self.pooled = CountModel(train, FIXED + refs + mk, [], y=y, H="expected").fit()
            self.D["pooled"] = self.pooled.draws(DRAWS, rng)
        t = time.perf_counter()
        m = self.full = CountModel(train, FIXED, RANDOM, y=y, H="expected", coef_sd=coef_sd).fit(scale=scale)
        self.D["full"] = m.draws(DRAWS, rng)
        self.info.update(full_sigma=" ".join(f"{s:.4f}" for s in m.sigma), full_phi=m.phi, full_grad=m.grad,
                         ess=m.ess, full_seconds=time.perf_counter() - t)
        if use("coef"):
            m = self.ml = CountModel(train, FIXED, RANDOM, y=y, H="expected").fit(
                prior=False, starts=[self.full.theta, np.array([-1.0, -3.0, -3.0, -3.0, 2.0])])
            self.D["plugin"], self.D["coef"] = m.draws(DRAWS, rng, plugin=True), m.draws(DRAWS, rng)
            self.info.update(ml_sigma=" ".join(f"{s:.4f}" for s in m.sigma), ml_phi=m.phi, ml_grad=m.grad)
        if use("gamma"):
            self.eb = {}
            g = train.groupby(["ref", "ship"]).agg(y=(y, "sum"), E=("hours", "sum")).reset_index()
            for p, h in g.groupby("ref"):
                self.eb[p] = gamma_prior(h.y.to_numpy(float), h.E.to_numpy()) + (dict(zip(h.ship, zip(h.y, h.E))),)

    def means(self, key, g, refs):
        code = np.array([refs.index(p) for p in g.ref])
        agg = np.zeros((len(g), len(refs)))
        agg[np.arange(len(g)), code] = 1.0
        if key in ("datasheet", "scaled"):
            return ((g.hours_plan / g.mtbf_h).to_numpy() @ agg)[None, :] * (self.factor if key == "scaled" else 1.0)
        if key == "gamma":
            H, out = g.hours_plan.to_numpy() @ agg, []
            for p, h in zip(refs, H):
                a, b, seen = self.eb[p]
                y, E = seen.get(g.ship.iloc[0], (0.0, 0.0))
                out.append(self.rng.gamma(a + y, 1 / (b + E), DRAWS) * h)
            return np.column_stack(out)
        model = dict(glm="glm", pooled="pooled", plugin="ml", coef="ml", full="full")[key]
        return getattr(self, model).rates(g, self.D[key], self.rng, H="expected_plan") @ agg


def gamma_prior(y, E):
    """Shape and rate of the gamma law of the ship rates, by marginal likelihood."""
    from scipy import optimize
    from scipy.special import gammaln
    if y.sum() == 0:
        return 0.5, float(E.sum())

    def f(t):
        a, m = np.exp(t)
        b = a / m
        return -np.sum(gammaln(a + y) - gammaln(a) + a * np.log(b / (b + E)) + y * np.log(E / (b + E)))

    r = min((optimize.minimize(f, [math.log(a0), math.log(y.sum() / E.sum())], method="Nelder-Mead",
                               options=dict(xatol=1e-6, fatol=1e-9, maxiter=2000)) for a0 in (2.0, 50.0)),
            key=lambda r: r.fun)
    a, m = np.exp(np.minimum(r.x, 15))
    return float(a), float(a / m)


def split(d, w, rng):
    cls = d.groupby("ship").cls.first()
    new = {int(rng.choice(cls[cls == c].index)) for c in cls.unique()}
    train = d[~d.ship.isin(new) & (d.start + d.nights <= w["train"])]
    test = d[d.start >= w["train"]]
    keys = test[["ship", "mission"]].drop_duplicates()
    pick = np.concatenate([rng.permutation(i)[:PER_SHIP] for i in keys.groupby("ship").indices.values()])
    keys = keys.iloc[np.sort(pick)]
    test = {k: g for k, g in test.groupby(["ship", "mission"])}
    return new, train, [(s, t, test[(s, t)]) for s, t in keys.itertuples(index=False)]


def score(rows, base, method, level, plan, cost, truth, nominal=np.nan):
    rows.append(dict(base, method=method, level=level, cost=float(cost @ plan), units=int(plan.sum()),
                     cover=truth.cover(plan), short=truth.shortage(plan), nominal=nominal))


def plans_fleet(args):
    name, rep = args
    w = SCENARIOS[name]
    rng = np.random.default_rng([SEED, list(SCENARIOS).index(name), rep])
    d = prepare(simulate(w, rng))
    new, train, test = split(d, w, rng)
    pred = Predictors(train, rng)
    rows = []
    for s, t, g in test:
        refs = [p for p in REFS if p in set(g.ref)]
        cost = COST[[REFS.index(p) for p in refs]]
        truth = Truth(w, g, refs, 1500, rng)
        base = dict(scenario=name, rep=rep, ship=s, mission=t, new=int(s in new), nights=int(g.nights.iloc[0]))
        for key in ("datasheet", "scaled", "glm", "pooled", "gamma", "plugin", "coef", "full", "known"):
            m = mixture(truth.mu, truth.w) if key == "known" else mixture(pred.means(key, g, refs))
            laws = m.laws()
            for level in LEVELS:
                r = robust_plan(laws, cost, level)
                score(rows, base, key, level, r.plan, cost, truth, m.cover(r.plan))
                if key == "full":
                    b = bonferroni_plan(laws, cost, level).plan
                    q = quantile_plan(laws, level)
                    j = m.plan(cost, level, r.plan).plan
                    for k, x in (("full_bonf", b), ("full_quant", q), ("full_joint", j)):
                        score(rows, base, k, level, x, cost, truth, m.cover(x))
    info = dict(scenario=name, rep=rep, cells=len(train), failures=int(train.failures.sum()), factor=pred.factor, **pred.info)
    return rows, info


EVENT_WORLDS = {}
for _r in (0.2, 1.0, 4.0):
    for _a in (0.0005, 0.002, 0.005):
        EVENT_WORLDS[f"rate {_r:g}, severity {_a:g}"] = dict(WORK, events=_r, severity=_a)
EVENT_WORLDS["variable severity"] = dict(WORK, events=1.0, severity=0.002, spread=1.0)
EVENT_WORLDS["partial reach"] = dict(WORK, events=1.0, severity=0.002, reach=0.4)
for _m in (0.1, 0.25, 0.5, 1.0):
    EVENT_WORLDS[f"untagged {_m:g}"] = dict(WORK, events=1.0, severity=0.002, tag_miss=_m)


def event_draws(train, nights, installed, R, rng, known=None):
    """Losses expected from events in missions with at least one, and the chance of none.
    Rate: gamma posterior from the events logged. Severity: gamma posterior given the
    tagged losses and the units exposed to those events."""
    if known is not None:
        rate, sev = np.full(R, known["events"]), np.full(R, known["severity"])
    else:
        m = train.groupby(["ship", "mission"]).agg(n=("events", "first"), nights=("nights", "first"))
        rate = rng.gamma(0.5 + m.n.sum(), 1 / (m.nights.sum() / 365.0), R)
        exposed = float((train.events * train.N).sum())
        sev = rng.gamma(0.5 + train.tagged.sum(), 1 / max(exposed, 1.0), R)
    mean = rate * nights / 365.0
    n = positive_poisson(mean, R, rng)
    return (n * sev)[:, None] * installed[None, :], np.exp(-mean)


def event_plans(train, g, refs, cost, pred_all, pred_ord, w, rng):
    """Plans for one mission, as {(name, level): (plan, nominal cover)}:
      all          all failures train the model, no event term
      all+event    all failures train the model and an event term is added (counts
                   the event losses twice)
      split+event  ordinary failures train the model, tagged losses the event term
      split joint  the previous law, with the dependence that the events create
      split known  the generating rate and mean severity in the event term"""
    installed = g.groupby("ref").N.sum().reindex(refs).to_numpy(float)
    nights = float(g.nights.iloc[0])
    A, O = pred_all.means("full", g, refs), pred_ord.means("full", g, refs)
    out = {}
    for key, M, known in (("all", A, None), ("all+event", A, None), ("split+event", O, None), ("split known", O, w)):
        if key == "all":
            m = mixture(M)
        else:
            extra, none = event_draws(train, nights, installed, len(M), rng, known)
            m = mixture(np.vstack([M, M + extra]), np.r_[none, 1 - none] / len(M))
        laws = m.laws()
        for level in LEVELS:
            r = robust_plan(laws, cost, level).plan
            out[key, level] = (r, m.cover(r))
            if key == "split+event":
                j = m.plan(cost, level, r).plan
                out["split joint", level] = (j, m.cover(j))
    return out


def events_fleet(args):
    name, rep = args
    w = EVENT_WORLDS[name]
    rng = np.random.default_rng([SEED, 50 + list(EVENT_WORLDS).index(name), rep])
    d = prepare(simulate(w, rng))
    new, train, test = split(d, w, rng)
    pa = Predictors(train, rng, which=())
    po = Predictors(train, rng, which=(), y="ordinary")
    rows = []
    for s, t, g in test:
        refs = [p for p in REFS if p in set(g.ref)]
        cost = COST[[REFS.index(p) for p in refs]]
        truth = Truth(w, g, refs, 1500, rng)
        base = dict(scenario=name, rep=rep, ship=s, mission=t, new=int(s in new), nights=int(g.nights.iloc[0]),
                    chance=-math.expm1(-w["events"] * float(g.nights.iloc[0]) / 365.0))
        for (key, level), (plan, nom) in event_plans(train, g, refs, cost, pa, po, w, rng).items():
            score(rows, base, key, level, plan, cost, truth, nom)
            rows[-1].update(cover_quiet=truth.cover(plan, event=False), cover_event=truth.cover(plan, event=True))
    m = train.groupby(["ship", "mission"]).events.first()
    return rows, dict(scenario=name, rep=rep, events=int(m.sum()), tagged=int(train.tagged.sum()),
                      failures=int(train.failures.sum()), ess_all=pa.info["ess"], ess_ordinary=po.info["ess"],
                      grad_all=pa.info["full_grad"], grad_ordinary=po.info["full_grad"])


ERRORS = {"none": 0.0}
ERRORS.update({f"{k} {e:g}": (k, e) for k in ("lost", "repeated", "hours", "swapped") for e in (0.01, 0.05, 0.10, 0.25)})


def spoil(train, kind, e, rng):
    """Record faults: failures lost or logged twice, failures booked to another
    item of the ship, hours overstated by the fraction e."""
    d = train.copy()
    if kind == "lost":
        d["failures"] = d.failures - rng.binomial(d.failures, e)
    elif kind == "repeated":
        d["failures"] = d.failures + rng.binomial(d.failures, e)
    elif kind == "hours":
        d["expected"] = d.expected * (1 + e)
    elif kind == "swapped":
        moved = rng.binomial(d.failures, e)
        d["failures"] = d.failures - moved
        cells = d.groupby(["ship", "mission"]).indices
        to, pos = np.zeros(len(d), int), {c: k for c, k in cells.items()}
        for i in np.flatnonzero(moved):
            same = pos[(d.ship.iat[i], d.mission.iat[i])]
            other = same[d.ref.to_numpy()[same] != d.ref.iat[i]]
            np.add.at(to, rng.choice(other, moved[i]), 1)
        d["failures"] = d.failures + to
    return d


def records_fleet(args):
    name, rep = args
    w = SCENARIOS["operational"]
    rng = np.random.default_rng([SEED, 90, rep])            # the same fleet for every kind of fault
    d = prepare(simulate(w, rng))
    new, train, test = split(d, w, rng)
    if name != "none":
        train = spoil(train, *ERRORS[name], np.random.default_rng([SEED, 91, rep, list(ERRORS).index(name)]))
    pred = Predictors(train, np.random.default_rng([SEED, 92, rep]), which=())
    rows = []
    for s, t, g in test:
        refs = [p for p in REFS if p in set(g.ref)]
        cost = COST[[REFS.index(p) for p in refs]]
        truth = Truth(w, g, refs, 1500, np.random.default_rng([SEED, 93, rep, int(s), int(t)]))
        base = dict(scenario=name, rep=rep, ship=s, mission=t, new=int(s in new), nights=int(g.nights.iloc[0]))
        m = mixture(pred.means("full", g, refs))
        for level in LEVELS:
            r = robust_plan(m.laws(), cost, level).plan
            score(rows, base, "full", level, r, cost, truth, m.cover(r))
    return rows, dict(scenario=name, rep=rep, failures=int(train.failures.sum()), **pred.info)


# prior sd of the slopes in their own units: ageing exponent, 0.1 per degree C, occupancy
NATURAL = [1.0, 0.1, 0.1, 0.1, 0.1, 1.0, 2.0]
PRIORS = {"base": {}, "scale 0.25": dict(scale=0.25), "scale 1": dict(scale=1.0), "natural slopes": dict(coef_sd=NATURAL)}


def priors_fleet(args):
    """The fleets of part `plans` with other priors for the integrated model."""
    name, rep = args
    w = SCENARIOS[name]
    rng = np.random.default_rng([SEED, list(SCENARIOS).index(name), rep])
    d = prepare(simulate(w, rng))
    new, train, test = split(d, w, rng)
    pred = {k: Predictors(train, np.random.default_rng([SEED, 95, rep]), which=(), **v) for k, v in PRIORS.items()}
    lo, hi = train[FIXED].min(), train[FIXED].max()
    rows = []
    for s, t, g in test:
        refs = [p for p in REFS if p in set(g.ref)]
        cost = COST[[REFS.index(p) for p in refs]]
        truth = Truth(w, g, refs, 1500, np.random.default_rng([SEED, 96, rep, int(s), int(t)]))
        # distance to the ages on record, in log units
        out = max(float(lo.log_age - g.log_age.min()), float(g.log_age.max() - hi.log_age), 0.0)
        base = dict(scenario=name, rep=rep, ship=s, mission=t, new=int(s in new), nights=int(g.nights.iloc[0]), beyond=out)
        for key, p in list(pred.items()) + [("known", None)]:
            m = mixture(truth.mu, truth.w) if p is None else mixture(p.means("full", g, refs))
            laws = m.laws()
            for level in LEVELS:
                r = robust_plan(laws, cost, level).plan
                score(rows, base, key, level, r, cost, truth, m.cover(r))
    return rows, dict(scenario=name, rep=rep, failures=int(train.failures.sum()), **{f"{c} {k}": p.info[c] for c in ("ess", "full_grad") for k, p in pred.items()})


def mission_fleet(args):
    name, rep = args
    w = SCENARIOS[name]
    rng = np.random.default_rng([SEED, list(SCENARIOS).index(name), rep])
    d = prepare(simulate(w, rng))
    d["sm"] = d.ship.astype(str) + "|" + d.mission.astype(str)
    new, train, test = split(d, w, rng)
    rng = np.random.default_rng([SEED, 97, rep])
    pred = Predictors(train, rng, which=())
    m = CountModel(train, FIXED, RANDOM + ["sm"], H="expected").fit()
    D = m.draws(DRAWS, rng)
    rows = []
    for s, t, g in test:
        refs = [p for p in REFS if p in set(g.ref)]
        cost = COST[[REFS.index(p) for p in refs]]
        truth = Truth(w, g, refs, 1500, np.random.default_rng([SEED, 98, rep, int(s), int(t)]))
        agg = (g.ref.to_numpy()[:, None] == np.array(refs)[None, :]).astype(float)
        base = dict(scenario=name, rep=rep, ship=s, mission=t, new=int(s in new), nights=int(g.nights.iloc[0]))
        for key, x in (("full", mixture(pred.means("full", g, refs))), ("mission", mixture(m.rates(g, D, rng, H="expected_plan") @ agg)),
                       ("known", mixture(truth.mu, truth.w))):
            laws = x.laws()
            for level in LEVELS:
                r = robust_plan(laws, cost, level).plan
                score(rows, base, key, level, r, cost, truth, x.cover(r))
                j = x.plan(cost, level, r).plan
                score(rows, base, key + "_joint", level, j, cost, truth, x.cover(j))
    lo, hi = np.quantile(D[1][:, len(RANDOM)], (0.025, 0.975))
    return rows, dict(scenario=name, rep=rep, failures=int(train.failures.sum()), missions=int(train.sm.nunique()), sd_mission=m.sigma[-1],
                      sd_mission_lo=lo, sd_mission_hi=hi, ess=pred.info["ess"], full_grad=pred.info["full_grad"], ess_mission=m.ess, grad_mission=m.grad)


def attempt(job):
    """A fleet that fails is reported, not dropped in silence."""
    f, args = job
    try:
        return f(args)
    except Exception as e:
        return [], dict(scenario=args[0], rep=args[1], error=f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("plans", "events", "records", "priors", "mission"))
    ap.add_argument("--fleets", type=int, default=40)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--only")
    a = ap.parse_args()
    names, f = dict(plans=(SCENARIOS, plans_fleet), events=(EVENT_WORLDS, events_fleet), records=(ERRORS, records_fleet),
                    priors=(("sparse record", "operational"), priors_fleet),
                    mission=(("common stress", "operational"), mission_fleet))[a.part]
    os.makedirs(RAW, exist_ok=True)
    jobs = [(f, (n, r)) for r in range(a.first, a.first + a.fleets) for n in names if a.only in (None, n)]
    t, rows, info = time.time(), [], []
    with Pool(a.workers) as pool:
        for x, i in pool.imap_unordered(attempt, jobs):
            rows += x
            info.append(i)
            if len(info) % 10 == 0:
                print(len(info), "of", len(jobs), f"{time.time() - t:.0f} s", flush=True)
    print("failed:", [i for i in info if "error" in i])
    tag = f"fleet_{a.part}_{a.first:03d}" + ("" if a.only is None else "_" + a.only.replace(" ", "_").replace(",", ""))
    pd.DataFrame(rows).to_csv(os.path.join(RAW, tag + ".csv.gz"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(RAW, tag + "_info.csv"), index=False)
    T = pd.DataFrame(rows)
    print(f"{len(jobs)} fleets, {time.time() - t:.0f} s")
    print(T.pivot_table(index=["scenario", "level"], columns="method", values="cover").round(4).to_string())
    print(T.pivot_table(index=["scenario", "level"], columns="method", values="cost").round(1).to_string())


if __name__ == "__main__":
    main()
