"""
Plans that need only the marginal laws.

With items independent, Pr(Y_p <= s_p for all p) >= g is the same as
sum_p -log F_p(s_p) <= -log g, and with nothing known about the dependence the
exact robust constraint is sum_p (1 - F_p(s_p)) <= 1 - g. Both give a
multiple-choice knapsack,

    minimise  sum_p v_p(s_p)   subject to  sum_p w_p(s_p) <= W,

which `solve_mckp` solves exactly: the Lagrangian dual gives a lower bound, its
primal solutions an incumbent, options whose reduced cost exceeds the gap are
discarded, and the core left is enumerated keeping only undominated partial
sums. The maximum cover for a budget is the same problem with v and w swapped.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .laws import Law

EPS = 1e-12


@dataclass
class Solution:
    plan: np.ndarray
    value: float              # objective of the plan
    bound: float              # lower bound on the optimum
    optimal: bool             # search finished
    used: float               # left-hand side of the constraint
    labels: int = 0           # largest number of partial sums kept
    core: int = 0             # items with more than one option left
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def gap(self):
        return 0.0 if self.optimal else (self.value - self.bound) / max(self.bound, EPS)


def _frontier(v, w):
    """Options on the lower convex hull of (w, v), by increasing value."""
    o = np.lexsort((w, v))
    o = o[np.r_[True, w[o][1:] < np.minimum.accumulate(w[o])[:-1]]]       # drop the dominated ones
    x, y = v[o], w[o]
    if len(o) < 3 or np.all(np.diff(np.diff(y) / np.diff(x)) >= 0):
        return o
    keep = []
    for i in range(len(o)):
        while len(keep) > 1:
            a, b = keep[-2], keep[-1]
            if (y[b] - y[a]) * (x[i] - x[a]) < (y[i] - y[a]) * (x[b] - x[a]):
                break
            keep.pop()
        keep.append(i)
    return o[keep]


def _dual(V, Wt, W):
    """Maximise sum_p min_s (v + mu w) - mu W over mu >= 0.

    Along the convex frontiers the steps are taken by weight saved per unit of
    value; the step that first meets W gives the multiplier."""
    P = len(V)
    front = [_frontier(v, w) for v, w in zip(V, Wt)]
    idx = np.array([f[0] for f in front])
    tot = sum(Wt[p][idx[p]] for p in range(P))
    if tot <= W:
        return 0.0, sum(V[p][idx[p]] for p in range(P)), idx
    dv = np.concatenate([np.diff(V[p][f]) for p, f in enumerate(front)])
    dw = np.concatenate([-np.diff(Wt[p][f]) for p, f in enumerate(front)])
    ref = np.concatenate([np.full(len(f) - 1, p) for p, f in enumerate(front)])
    pos = np.concatenate([np.arange(1, len(f)) for f in front])
    o = np.lexsort((pos, ref, -dw / dv))
    met = np.flatnonzero(tot - np.cumsum(dw[o]) <= W)
    # the running sum can miss W by rounding when only the last step reaches it
    k = met[0] if met.size else len(o) - 1
    for j in range(k + 1):
        idx[ref[o[j]]] = front[ref[o[j]]][max(pos[o[j]], 0)]
    if sum(Wt[p][idx[p]] for p in range(P)) > W * (1 + 1e-12):
        raise ValueError("no feasible plan inside the tabulated range")
    mu = dv[o[k]] / dw[o[k]]
    return mu, sum(float(np.min(V[p] + mu * Wt[p])) for p in range(P)) - mu * W, idx


def _improve(idx, V, Wt, W):
    """Drop value while the constraint holds: single moves to a cheaper option."""
    idx = idx.copy()
    used = sum(Wt[p][idx[p]] for p in range(len(V)))
    while True:
        best = None
        for p in range(len(V)):
            j = idx[p]
            ok = np.flatnonzero((Wt[p] - Wt[p][j] <= W - used) & (V[p] < V[p][j] - EPS))
            if ok.size:
                k = ok[np.argmin(V[p][ok])]
                d = V[p][j] - V[p][k]
                if best is None or d > best[0]:
                    best = (d, p, k)
        if best is None:
            return idx, used
        _, p, k = best
        used += Wt[p][k] - Wt[p][idx[p]]
        idx[p] = k


def solve_mckp(V, Wt, W, unit=None, max_labels=2_000_000, seconds=None, incumbent=None):
    """V[p][j], Wt[p][j]: value and weight of option j of item p.

    `unit` is a common divisor of every value, if there is one; a plan can then
    only be improved by at least one unit, which tightens the search."""
    t0 = time.perf_counter()
    P = len(V)
    V = [np.asarray(v, float) for v in V]
    Wt = [np.asarray(w, float) for w in Wt]
    keep = [np.flatnonzero(np.isfinite(w) & (w <= W * (1 + EPS) + 1e-300)) for w in Wt]
    if any(k.size == 0 for k in keep):
        raise ValueError("no feasible plan inside the tabulated range")
    V = [v[k] for v, k in zip(V, keep)]
    Wt = [w[k] for w, k in zip(Wt, keep)]
    W_tol = W * (1 + 1e-13)
    mu, bound, idx = _dual(V, Wt, W)
    idx, used = _improve(idx, V, Wt, W_tol)
    ub = sum(V[p][idx[p]] for p in range(P))
    if incumbent is not None:
        inc = np.array([int(np.flatnonzero(k == j)[0]) for k, j in zip(keep, incumbent)])
        c = sum(V[p][inc[p]] for p in range(P))
        if c < ub:
            idx, ub = inc, c
    raw_bound = bound
    if unit:
        bound = unit * math.ceil(bound / unit - 1e-7)
    step = (unit or 0.0) * (1 - 1e-6)
    slack = ub - step - raw_bound

    def done(ix, val, bnd, opt, peak, core):
        plan = np.array([k[j] for k, j in zip(keep, ix)])
        u = sum(Wt[p][ix[p]] for p in range(P))
        return Solution(plan, float(val), float(bnd), opt, float(u), peak, core, time.perf_counter() - t0,
                        dict(mu=mu, raw_bound=float(raw_bound)))

    if ub <= bound + 1e-9 * max(1.0, abs(ub)) or slack < 0:
        return done(idx, ub, ub, True, 1, 0)
    red, opts = [], []
    for p in range(P):
        r = V[p] + mu * Wt[p]
        r = r - r.min()
        k = np.flatnonzero(r <= slack + 1e-9 * max(1.0, ub))
        red.append(r[k])
        opts.append(k)
    order = sorted(range(P), key=lambda p: len(opts[p]))
    core = sum(len(o) > 1 for o in opts)
    wmin = np.array([Wt[p][opts[p]].min() for p in order])
    wrest = np.r_[np.cumsum(wmin[::-1])[::-1][1:], 0.0]
    # partial sums: reduced cost, weight, value; back-pointers per stage
    R, A, C = np.zeros(1), np.zeros(1), np.zeros(1)
    back, peak = [], 1
    for i, p in enumerate(order):
        k = opts[p]
        n, m = len(R), len(k)
        if n * m > 60_000_000:
            return done(idx, ub, bound, False, peak, core)
        R2 = (R[:, None] + red[p][None, :]).ravel()
        A2 = (A[:, None] + Wt[p][k][None, :]).ravel()
        ok = np.flatnonzero((R2 <= slack + 1e-9 * max(1.0, ub)) & (A2 + wrest[i] <= W_tol))
        if ok.size == 0:                       # nothing better than the incumbent
            return done(idx, ub, ub, True, peak, core)
        C2 = (C[:, None] + V[p][k][None, :]).ravel()[ok]
        R2, A2 = R2[ok], A2[ok]
        o = np.lexsort((A2, np.round(C2, 9)))
        a = A2[o]
        first = np.r_[True, a[1:] < np.minimum.accumulate(a)[:-1]]
        o = o[first]
        R, A, C = R2[o], A2[o], C2[o]
        src = ok[o]
        back.append((src // m, k[src % m]))
        peak = max(peak, len(R))
        if peak > max_labels or (seconds and time.perf_counter() - t0 > seconds):
            return done(idx, ub, bound, False, peak, core)
    j = int(np.argmin(C))
    if C[j] >= ub - 1e-9 * max(1.0, abs(ub)):
        return done(idx, ub, ub, True, peak, core)
    val, out = C[j], np.empty(P, int)
    for i in range(P - 1, -1, -1):
        prev, ch = back[i]
        out[order[i]] = ch[j]
        j = prev[j]
    return done(out, val, val, True, peak, core)


def _values(laws, cost):
    return [c * np.arange(l.smax + 1) for l, c in zip(laws, cost)]


def _unit(cost, unit):
    if unit == "auto":
        c = np.asarray(cost, float)
        for d in (1.0, 0.5, 0.2, 0.1, 0.05, 0.01):
            if np.allclose(c / d, np.round(c / d), rtol=0, atol=1e-9):
                k = np.gcd.reduce(np.round(c / d).astype(int))
                return float(d * k)
        return None
    return unit


def plan_cost(plan, cost):
    return float(np.dot(plan, cost))


def _solve_laws(laws, cost, weight, W, **kw):
    """Solve on tables long enough not to matter. A stock beyond the table, even at
    zero weight, costs at least c (smax + 1); if its reduced cost is within the gap
    it could improve the plan, and the table is extended to where it cannot. Reduced
    costs are measured from the least one among the stocks that `solve_mckp` admits."""
    laws, cost = list(laws), np.asarray(cost, float)
    if cost.min() <= 0 or cost.max() < 1e-2:
        raise ValueError("costs must be positive and the largest at least 0.01; use a smaller currency unit")
    cache = {}
    while sum(weight(l)[-1] for l in laws) > W and any(l.extend for l in laws):
        if max(l.smax for l in laws) > 1_000_000:
            raise ValueError("the target needs more than a million units of one item")
        longer = {id(l): l.extend(2 * l.smax + 8) if l.extend else l for l in laws}
        laws = [longer[id(l)] for l in laws]
    while True:
        w = [weight(l) for l in laws]
        sol = solve_mckp(_values(laws, cost), w, W, **kw)
        mu, slack = sol.info["mu"], sol.value - sol.info["raw_bound"]
        short, beyond = False, []
        for p, (l, c, a) in enumerate(zip(laws, cost, w)):
            k = np.flatnonzero(a <= W * (1 + EPS) + 1e-300)
            m = np.min(c * k + mu * a[k])
            if c * (l.smax + 1) - m > slack:
                continue
            if l.extend is None:
                beyond.append(c * (l.smax + 1) - m)
                continue
            key = (id(l), c)
            if key not in cache:
                cache[key] = l.extend(int((slack + m) / c) + 2)
            laws[p], short = cache[key], True
        if not short:
            if beyond:              # tables that cannot grow: a plan may use several of their missing stocks
                least = min(beyond) if min(beyond) >= 0 else sum(d for d in beyond if d < 0)
                sol.optimal, sol.bound = False, min(sol.bound, sol.info["raw_bound"] + least)
            return sol


def robust_plan(laws, cost, level, unit="auto", **kw):
    """Cheapest plan with prod_p F_p(s_p) >= level: the optimum for independent
    items and the robust optimum over positively dependent ones."""
    return _solve_laws(laws, cost, lambda l: l.penalty(), -math.log(level), unit=_unit(cost, unit), **kw)


def bonferroni_plan(laws, cost, level, unit="auto", **kw):
    """Cheapest plan with cover at least `level` under every dependence."""
    return _solve_laws(laws, cost, lambda l: 1.0 - l.F, 1.0 - level, unit=_unit(cost, unit), **kw)


def max_cover_plan(laws, cost, budget, **kw):
    """Largest prod_p F_p(s_p) with cost at most `budget`. The tables are extended until
    they hold every stock the budget allows or nothing is left to gain, 1 - F < 1e-13."""
    laws, cut = list(laws), False
    for p, c in enumerate(np.asarray(cost, float)):
        most = int(budget // c)
        while laws[p].smax < most and laws[p].F[-1] < 1 - 1e-13:
            if laws[p].extend is None:
                cut = True
                break
            laws[p] = laws[p].extend(min(2 * laws[p].smax + 8, most))
    V = [l.penalty() for l in laws]
    keep = [np.isfinite(v) for v in V]
    big = [np.where(k, v, 1e6) for k, v in zip(keep, V)]
    s = solve_mckp(big, _values(laws, cost), float(budget), **kw)
    s.info["cover"] = math.exp(-s.value)
    s.optimal = s.optimal and not cut
    return s


def certify(laws, cost, level, plan, **kw):
    """Does the plan hold for the exact laws, given the error bounds of the tables?

    Feasible: the product of the lower ends of the brackets reaches the level. Least
    cost: with every table value raised to its upper end, no cheaper plan appears."""
    def raised(l):
        e = l.error(l.smax)
        return Law(np.minimum(l.F + e, 1.0), extend=(lambda m: raised(l.extend(m))) if l.extend else None)

    memo = {id(l): raised(l) for l in laws}
    ends = {(id(l), int(k)): l for l, k in zip(laws, plan)}
    ends = {key: l.bracket(key[1]) for key, l in ends.items()}
    lo, hi = (math.prod(ends[id(l), int(k)][i] for l, k in zip(laws, plan)) for i in (0, 1))
    s = robust_plan([memo[id(l)] for l in laws], cost, level, **kw)
    return dict(feasible=lo >= level, least_cost=bool(s.optimal and s.value >= plan_cost(plan, cost) * (1 - 1e-9)), width=hi - lo)


def quantile_plan(laws, level):
    """Each item at its own quantile: the cheapest plan under any dependence
    needs at least this, since joint cover <= min_p F_p(s_p)."""
    return np.array([l.quantile(level) for l in laws])


def reach(laws, cost, level, value):
    """Largest stock of each item in any feasible plan of cost at most `value`, when the
    other items stay at their quantiles. Tables this long hold every plan worth a look."""
    q, cost = quantile_plan(laws, level), np.asarray(cost, float)
    return q + np.maximum(np.floor((value - cost @ q) / cost + 1e-9), 0).astype(int)


def greedy_plan(laws, cost, level):
    """Marginal analysis: from the quantile plan, add the unit with the largest
    drop of -log F per unit cost until the target is met."""
    cost = np.asarray(cost, float)
    a = [l.penalty() for l in laws]
    s = quantile_plan(laws, level)
    A, used = -math.log(level), sum(a[p][s[p]] for p in range(len(s)))
    gain = np.array([(a[p][s[p]] - a[p][min(s[p] + 1, len(a[p]) - 1)]) / cost[p] for p in range(len(s))])
    while used > A:
        p = int(np.argmax(gain))
        if gain[p] <= 0:
            raise ValueError("no feasible plan inside the tabulated range")
        used -= gain[p] * cost[p]
        s[p] += 1
        gain[p] = (a[p][s[p]] - a[p][min(s[p] + 1, len(a[p]) - 1)]) / cost[p]
    return s


def dp_plan(laws, cost, level):
    """The robust plan by dynamic programming over the total cost, for integer costs:
    least weight for each amount spent above the quantile plan, up to the cost of the
    plan of marginal analysis. Time grows with that amount, not only with P."""
    c = np.round(np.asarray(cost, float)).astype(int)
    if np.any(np.abs(c - np.asarray(cost, float)) > 0) or c.min() < 1:
        raise ValueError("dynamic programming needs positive integer costs")
    q = quantile_plan(laws, level)
    B, A = int(c @ (greedy_plan(laws, c, level) - q)), -math.log(level)
    w, choice = np.r_[0.0, np.full(B, np.inf)], []
    for l, k0, ck in zip(laws, q, c):
        a = l.penalty()
        new, ch = w + a[k0], np.zeros(B + 1, np.int32)
        for k in range(1, min(B // ck, l.smax - k0) + 1):
            t = w[:B + 1 - k * ck] + a[k0 + k]
            better = t < new[k * ck:]
            new[k * ck:][better], ch[k * ck:][better] = t[better], k
        w = new
        choice.append(ch)
    b = int(np.argmax(w <= A * (1 + EPS)))
    s = q.copy()
    for p in range(len(q) - 1, -1, -1):
        k = choice[p][b]
        s[p] += k
        b -= k * c[p]
    return s


def dependence_window(laws, cost, level, **kw):
    """Cost of the quantile plan and of the robust plan. The optimum for any
    positively dependent law with these marginals lies between them, so their
    distance bounds what knowing the dependence can save."""
    q = quantile_plan(laws, level)
    r = robust_plan(laws, cost, level, **kw)
    lo, hi = plan_cost(q, cost), r.value
    return dict(quantile=q, robust=r, low=lo, high=hi, max_saving=1.0 - lo / hi if hi else 0.0)


def milp_plan(laws, cost, level, seconds=60.0, limits=()):
    """The robust plan as a binary programme solved by HiGHS, one variable per
    item and stock. `limits` adds rows (a, b) meaning sum_p a_p s_p <= b, for
    storage volume, weight or a second budget. The joint constraint is scaled to a
    right-hand side of 1000 because of the feasibility tolerance of the solver.
    Returns plan or None, status, seconds and lower bound."""
    import highspy
    cost = np.asarray(cost, float)
    A, t0, P = -math.log(level), time.perf_counter(), len(laws)
    ref, stock, use = [], [], []
    for p, l in enumerate(laws):
        a = l.penalty()
        k = np.arange(l.quantile(level), len(a))
        k = k[:np.searchsorted(-a[k], -1e-9 * A) + 1]
        ref.append(np.full(len(k), p))
        stock.append(k)
        use.append(a[k] / A * 1000)
    ref, stock, use = np.concatenate(ref), np.concatenate(stock), np.concatenate(use)
    n, m, inf = len(ref), 1 + P + len(limits), highspy.kHighsInf
    rows = [np.zeros(n, int), ref + 1] + [np.full(n, 1 + P + i) for i in range(len(limits))]
    vals = [use, np.ones(n)] + [np.asarray(a, float)[ref] * stock for a, _ in limits]
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, m
    lp.col_cost_ = cost[ref] * stock
    lp.col_lower_, lp.col_upper_ = np.zeros(n), np.ones(n)
    lp.row_lower_ = np.r_[-inf, np.ones(P), np.full(len(limits), -inf)]
    lp.row_upper_ = np.r_[1000.0, np.ones(P), [float(b) for _, b in limits]]
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = np.arange(n + 1) * len(rows)
    lp.a_matrix_.index_ = np.stack(rows, axis=1).ravel()
    lp.a_matrix_.value_ = np.stack(vals, axis=1).ravel()
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    h = highspy.Highs()
    for k, v in dict(output_flag=False, threads=1, time_limit=float(seconds), mip_rel_gap=0.0,
                     mip_abs_gap=0.999 if np.allclose(cost, np.round(cost), rtol=0) else 1e-6).items():
        h.setOptionValue(k, v)
    h.passModel(lp)
    h.run()
    x, plan = np.array(h.getSolution().col_value), None
    if len(x) == n and x.max() > 0.5:
        plan = np.zeros(P, int)
        plan[ref[x > 0.5]] = stock[x > 0.5]
    return plan, h.modelStatusToString(h.getModelStatus()), time.perf_counter() - t0, h.getInfo().mip_dual_bound
