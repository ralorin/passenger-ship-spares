"""
Cost of planning with laws estimated from simulated records, against the prediction to first
order. Records are drawn from the true laws, with independent items unless --shared is given.
The true cover of a plan depends on the dependence in the period it is made for: `know` and
`cover` are for independent items, and `know_25`, `know_50` and `know_100` for items that share
that percentage of the variance of their multipliers.

posterior   unequal items and the ship: exact posterior of every rate, with known sigma and a
            prior flat in its logarithm between 0.001 and 1000 per period
model       the unequal items with gamma multipliers of the same variance: hierarchical
            model, which estimates their dispersion too
fleets      mean demands, costs and dispersion of the eight mining fleets, with both planners

Stocks are whole units, so the plan for the true laws covers more than its target (`aim`), by
an amount that matters with rare items. Plans are therefore made for several nominal levels, and `know`
is the extra cost at which their mean true cover equals `aim`; `asked` and `cover` are the extra
cost and the cover of those made for the target itself. `lose` is the cover lost by the plan
that takes the estimates as exact. `theory_move` is the cost predicted with the load to first
order, `theory` with the simple load, `theory_known` with that of the rates alone and `theory_own`
with every item kept at its own risk. The results of the paper use the draws from FRESH on.

    python record_check.py posterior|model|fleets [--workers 6] [--records N] [--pilot | --shared 0.5]   -> data/v3/record_*.csv
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.special import gammaincinv, ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from dependence_value import FRESH, MATCHED, SEED, matched_instance, rate_variance  # noqa: E402
from jointspares.budget import record_load, response_load, shape_information  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402
from jointspares.laws import Law, negative_binomial, poisson_lognormal  # noqa: E402
from jointspares.mixture import GammaFactor, LazyFactor  # noqa: E402
from jointspares.separable import robust_plan  # noqa: E402
from machines import load  # noqa: E402
from ship_case import COST, RATE  # noqa: E402

OUT = os.path.join(HERE, "..", "data", "v3")
PERIODS = (25, 50, 100, 250, 500, 1000, 2500)
STEPS = (5, 3, 2, 1.5, 1, 0.7, 0.5, 0.3, 0.1, 0.05)         # nominal risks of the plans, relative to that of the target
SHARES = (0.25, 0.5, 1.0)                                   # of the variance, in the period planned
KEY = ["P", "sigma", "lam", "level", "rep"]


def rate_grid(lam, sd, law, n=45, wide=(1e-3, 1e3)):
    """Log rates over the whole prior, closer together around the true one, their weights in a
    trapezoidal sum, and the distribution function of a count at each of them. `sd`: standard
    deviation of the posterior; `law`: law of a count given its mean."""
    u = np.r_[np.linspace(*np.log(wide), 47), math.log(lam) + np.linspace(-6 * sd, 6 * sd, n)]
    u = np.unique(u[(u >= math.log(wide[0])) & (u <= math.log(wide[1]))])
    smax = law(lam * math.exp(min(6 * sd, 5.0))).smax
    return u, np.gradient(u), np.array([law(math.exp(v), smax=smax).F for v in u])


def posterior(y, prior, F):
    """Weights of the rates of the grid given the counts y."""
    f = np.diff(F, axis=1, prepend=0.0)
    f = np.c_[f, 1 - F[:, -1]]                              # counts beyond the table
    k, n = np.unique(np.minimum(y, F.shape[1]), return_counts=True)
    w = np.log(np.maximum(f[:, k], 1e-17)) @ n + np.log(prior)
    w = np.exp(w - w.max())
    return w / w.sum()


def at_cover(cost, cover, aim):
    """Mean cost at which the mean cover is `aim`; `cost` and `cover`: records by nominal level."""
    return np.interp(-math.log(1 - aim), -np.log(1 - cover.mean(axis=0)), cost.mean(axis=0))


class JointCover:
    """Cover of plans under a law with one factor common to the items. Keeps the columns it has used."""

    def __init__(self, mixture):
        self.mixture, self.kept = mixture, {}

    def __call__(self, plan):
        for a in enumerate(map(int, plan)):
            if a not in self.kept:
                self.kept[a] = np.log(np.maximum(self.mixture.column(*a), 1e-300))
        return float(self.mixture.w @ np.exp(sum(self.kept[a] for a in enumerate(map(int, plan)))))


class Problem:
    """True laws, costs and target, with the cheapest plan for them."""

    def __init__(self, law, lam, cost, level, sd, factor, shape=None):
        """`law`: law of a count given its mean. `sd`: standard deviation of each estimated log
        mean for one period on record. `factor`: joint law of the items given the share of the
        variance in common and the largest stock. `shape`: of the gamma multipliers, if there are."""
        self.law, self.lam, self.cost, self.level, self.sd, self.shape = law, np.asarray(lam, float), np.asarray(cost, float), level, sd, shape
        self.true = [law(l) for l in lam]
        self.plan = robust_plan(self.true, cost, level).plan
        self.joint = [JointCover(factor(f, 2 * int(self.plan.max()) + 20)) for f in SHARES]
        self.value, self.aim = float(self.cost @ self.plan), self.covers(self.plan)

    def cover(self, plan):
        return math.prod(l.cdf(int(k)) for l, k in zip(self.true, plan))

    def covers(self, plan):
        """Cover with independent items and with each of the shares in common."""
        return np.array([self.cover(plan)] + [c(plan) for c in self.joint])

    def plans(self, laws):
        """Extra cost and true cover of the plans for `laws` at every nominal level."""
        s = [robust_plan(laws, self.cost, 1 - r * (1 - self.level)).plan for r in STEPS]
        return [float(self.cost @ k) / self.value - 1 for k in s], [self.covers(k) for k in s]

    def predicted(self, load, periods):
        return robust_plan(self.true, self.cost, 1 - (1 - self.level) / (1 + load / periods)).value / self.value - 1

    def theory(self, periods, fitted):
        known = record_load(self.true, self.plan, self.sd ** 2)
        full = record_load(self.true, self.plan, self.sd ** 2, self.shape) if fitted else known
        out = dict(known=known, load=full, theory=self.predicted(full, periods), theory_known=self.predicted(known, periods))
        for k, x in zip(("move", "own"), self.other_loads(fitted)):
            out["load_" + k], out["theory_" + k] = x, self.predicted(x, periods)
        return out

    def other_loads(self, fitted):
        """The load with the first-order response of the optimal plan, and with every item kept at
        its own risk."""
        def laws_at(mean, shape):
            return [negative_binomial(l, self.shape * math.exp(shape), tail=1e-9) if shape else self.law(l * math.exp(mean)) for l in self.lam]

        return response_load(laws_at, self.plan, self.sd ** 2, 1 / sum(shape_information(l, self.shape) for l in self.lam) if fitted else 0.0)


def summary(costs, covers, aim):
    """Means over the records; rows of `costs` and `covers` are records, columns nominal levels.
    `covers` and `aim` have one more axis, for the dependence in the period planned."""
    c, every, here = np.array(costs), np.array(covers), STEPS.index(1)

    def spread(v, to):                                      # jackknife
        return np.std([at_cover(np.delete(c, i, 0), np.delete(v, i, 0), to) for i in range(len(c))]) * math.sqrt(len(c) - 1)

    shared = {}
    for j, f in enumerate(SHARES, 1):
        u, k = every[:, :, j], f"_{round(100 * f)}"
        m = u.mean(axis=0)
        shared.update({"aim" + k: aim[j], "know" + k: at_cover(c, u, aim[j]), "know_se" + k: spread(u, aim[j]), "inside" + k: int(m.min() <= aim[j] <= m.max())})
    v, aim = every[:, :, 0], aim[0]
    m = v.mean(axis=0)
    return dict(records=len(c), aim=aim, know=at_cover(c, v, aim), know_se=spread(v, aim), inside=int(m.min() <= aim <= m.max()),
                asked=c[:, here].mean(), asked_se=c[:, here].std(ddof=1) / math.sqrt(len(c)), cover=m[here], **shared)


def with_rates(x, draw, periods, records):
    """A planner who knows the law of the multipliers."""
    grids = [rate_grid(l, s / math.sqrt(periods), x.law) for l, s in zip(x.lam, x.sd)]
    c, v, lose = [], [], []
    for _ in range(records):
        y = draw()
        w = [posterior(y[:, p], dens, F) for p, (_, dens, F) in enumerate(grids)]
        for k, z in zip((c, v), x.plans([Law(a @ F) for a, (_, _, F) in zip(w, grids)])):
            k.append(z)
        mode = robust_plan([x.law(math.exp(u[(a / dens).argmax()])) for a, (u, dens, _) in zip(w, grids)], x.cost, x.level)
        lose.append(x.aim[0] - x.cover(mode.plan))
    return dict(summary(c, v, x.aim), lose=np.mean(lose), failed=0)


def predictive(mean, phi, tail):
    """Laws of the counts of the items, averaged over draws (rows) of their means and the shape."""
    phi = phi[:, None]
    low = phi * np.log(phi / (phi + mean))
    p, ratio, F, k = np.exp(low), mean / (mean + phi), [], 0
    vanish = low.min() < -700                               # no chance of zero counts in double precision
    F.append(p.mean(axis=0))
    while (1 - F[-1]).max() > tail:
        if vanish:
            low = low + np.log(ratio * (k + phi) / (k + 1))
            p = np.exp(low)
        else:
            p = p * ratio * (k + phi) / (k + 1)
        F.append(F[-1] + p.mean(axis=0))
        k += 1
    return [Law(f) for f in np.array(F).T]


def with_model(x, draw, periods, records, rng, draws=600):
    """A planner who fits the hierarchical model, with its usual priors."""
    P, tail = len(x.lam), 0.02 * STEPS[-1] * (1 - x.level) / len(x.lam)
    parts, c, v = [f"i{p}" for p in range(P)], [], []
    for _ in range(records):
        y = draw()
        try:
            m = CountModel(pd.DataFrame(dict(ref=np.tile(parts, periods), failures=y.ravel(), hours=1.0)), [], ["ref"]).fit()
        except RuntimeError as e:                           # left out of the means and counted
            print(x.level, periods, y.sum(axis=0), e, flush=True)
            continue
        d = m.draws(draws, rng)
        for k, z in zip((c, v), x.plans(predictive(m.rates(pd.DataFrame(dict(ref=parts, hours=1.0)), d, rng, spread=False), d[2], tail))):
            k.append(z)
    return dict(summary(c, v, x.aim), failed=records - len(c))


def lognormal_problem(lam, cost, sig, level):
    tail = 0.02 * STEPS[-1] * (1 - level) / len(lam)
    return Problem(lambda m, **k: poisson_lognormal(m, sig, **(k or dict(tail=tail))), lam, cost, level, np.sqrt([rate_variance(l, sig, 1)[0] for l in lam]),
                   lambda f, top: LazyFactor(lam, sig, f, top))


def gamma_problem(lam, cost, phi, level):
    tail = 0.02 * STEPS[-1] * (1 - level) / len(lam)
    return Problem(lambda m, **k: negative_binomial(m, phi, **(k or dict(tail=tail))), lam, cost, level, np.sqrt(1 / lam + 1 / phi),
                   lambda f, top: GammaFactor(lam, phi, f, top), phi)


def scores(rng, periods, P, share):
    """Normal scores of the multipliers, with one factor per period that carries `share` of their variance."""
    own = rng.standard_normal((periods, P))
    return own if share == 0 else math.sqrt(share) * rng.standard_normal((periods, 1)) + math.sqrt(1 - share) * own


def posterior_case(a):
    kind, key, periods, records, share = a
    if kind == "ship":
        P, sig, days, level, i = key
        lam, cost = RATE * days, COST
    else:
        P, sig, _, level, i = key
        lam, cost = matched_instance(*key)
    x = lognormal_problem(lam, cost, sig, level)
    rng = np.random.default_rng([SEED, 15, kind == "ship", P, int(10 * sig), int(100 * key[2]), int(round(1e4 * level)), i, periods])
    draw = lambda: rng.poisson(x.lam * np.exp(sig * scores(rng, periods, P, share) - sig ** 2 / 2))
    return dict(zip(["kind"] + KEY + ["T"], (kind, *key, periods)), **x.theory(periods, False), **with_rates(x, draw, periods, records or enough(P)))


def model_case(a):
    kind, key, periods, records, share = a
    P, sig, mean, level, i = key
    lam, cost = matched_instance(*key)
    x = gamma_problem(lam, cost, 1 / math.expm1(sig ** 2), level)
    rng = np.random.default_rng([SEED, 16, P, int(10 * sig), int(100 * mean), int(1000 * level), i, periods])
    if share == 0:
        draw = lambda: rng.poisson(x.lam * rng.standard_gamma(x.shape, (periods, P)) / x.shape)
    else:
        draw = lambda: rng.poisson(x.lam * gammaincinv(x.shape, ndtr(scores(rng, periods, P, share))) / x.shape)
    return dict(zip(["kind"] + KEY + ["T"], (kind, *key, periods)), **x.theory(periods, True), **with_model(x, draw, periods, records or enough(P), rng))


def fleet_case(a):
    """A mining fleet as if its mean demands and the dispersion of the fitted model were true."""
    (name, lam, cost, phi), planner, level, periods, records = a
    P, x = len(lam), gamma_problem(lam, cost, phi, level)
    rng = np.random.default_rng([SEED, 17, planner == "model", sum(map(ord, name)), int(1000 * level), periods])
    draw = lambda: rng.poisson(lam * rng.standard_gamma(phi, (periods, P)) / phi)
    out = with_model(x, draw, periods, records, rng) if planner == "model" else with_rates(x, draw, periods, records)
    return dict(fleet=name, planner=planner, level=level, T=periods, parts=P, mean=lam.mean(), phi=phi, **x.theory(periods, planner == "model"), **out)


def enough(P):
    """Records per problem: fewer when the cost is a sum over many items."""
    return min(40, max(10, 1000 // P))


def fleets():
    fits = pd.read_csv(os.path.join(OUT, "raw", "machines_length_84d_fits.csv"))
    phi = fits[(fits.full == 1) & (fits.model == "alone")].groupby("fleet").phi.mean()
    return [(f, g[parts].mean().to_numpy(), cost, phi[f]) for f, (g, parts, cost) in load(84).items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("posterior", "model", "fleets"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--records", type=int)
    ap.add_argument("--pilot", action="store_true", help="problems of the first draws, with up to 25 items")
    ap.add_argument("--shared", type=float, default=0.0, help="records whose items share this fraction of the variance: two draws, three lengths")
    a = ap.parse_args()
    if a.part == "fleets":
        f, name = fleet_case, "record_fleets"
        jobs = [(x, p, g, t, a.records or 400) for x in fleets() for p in ("rates", "model") for g in (0.95, 0.99) for t in (50, 100, 200, 400)]
        size, by, order = lambda j: (j[1] == "model", j[3]), ["planner", "level", "T"], ["planner", "level", "T", "fleet"]
    else:
        cases = [c for c in MATCHED if c[4] < FRESH and c[0] <= 25 and c[3] == 0.99] if a.pilot else [c for c in MATCHED if c[4] >= FRESH]
        f, name = (posterior_case, "record_check") if a.part == "posterior" else (model_case, "record_model")
        if a.shared:
            cases = [c for c in cases if c[4] < FRESH + 2]
        jobs = [("matched", c, t, a.records, a.shared) for c in cases for t in ((50, 100, 500) if a.shared else PERIODS)]
        if a.part == "posterior" and not a.pilot and not a.shared:
            jobs += [("ship", (7, 0.6, 14, g, 0), t, a.records or 400, 0.0) for g in (0.95, 0.975, 0.99, 0.999) for t in (50, 500)]
        size, by, order = lambda j: j[1][0] * j[2], ["kind", "level", "T"], ["kind"] + KEY + ["T"]
    rows = []
    with Pool(a.workers) as p:
        for k, r in enumerate(p.imap_unordered(f, sorted(jobs, key=size, reverse=True))):
            rows.append(r)
            if k % 200 == 0:
                print(k, len(jobs), flush=True)
    T = pd.DataFrame(rows).sort_values(order)
    T.to_csv(os.path.join(OUT, name + ("_pilot" if a.pilot else "_shared" if a.shared else "") + ".csv"), index=False)
    shared = [f"{a}_{round(100 * f)}" for a in ("know", "inside") for f in SHARES]
    print((100 * T.groupby(by)[["know"] + shared[:len(SHARES)] + ["theory", "theory_known", "theory_move", "theory_own", "asked", "aim", "cover"]].mean()).round(2).to_string())
    print("outside the plans", (T[["inside"] + shared[len(SHARES):]] == 0).sum().to_dict(), "records without a fit", T.failed.sum())


if __name__ == "__main__":
    main()
