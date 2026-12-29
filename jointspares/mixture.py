"""
Joint laws with items independent given a common state.

The state takes K values with weights w; G[p][k, s] = Pr(Y_p <= s | state k).
Quadrature nodes of shared normal factors, the number of common events and
predictive draws of a fitted model all fit this form, so one set of routines
gives the joint cover, its marginals and the plans.
"""
import math
import time

import numpy as np
from scipy.special import gammaincinv, gammainccinv, ndtr

from .laws import (Law, event_pmf, lattice, mixed_poisson_cdf, negative_binomial, poisson_cdf_at, poisson_cdf_table,
                   poisson_lognormal)
from .separable import Solution, bonferroni_plan, robust_plan


MAX_UNITS = 5_000_000        # largest demand tabulated


class Mixture:
    mu = None               # Poisson means by state, if made by from_means
    tables = None

    def __init__(self, w, G):
        self.w = np.asarray(w, float)
        self.G = [np.asarray(g, float) for g in G]
        self.P = len(G)

    @property
    def smax(self):
        return np.array([g.shape[1] - 1 for g in self.G])

    def column(self, p, k):
        """Pr(Y_p <= k | state), one value per state."""
        if self.mu is not None:
            return poisson_cdf_at(self.mu[:, p], int(k))
        g = self.G[p]
        return g[:, min(int(k), g.shape[1] - 1)]

    def cover(self, plan):
        prod = np.ones(len(self.w))
        for p, s in enumerate(plan):
            prod = prod * self.column(p, int(s))
        return float(self.w @ prod)

    @classmethod
    def from_means(cls, mu, w=None, keep=0.999):
        """Draws (or nodes) of Poisson means, shape (K, P), with weights w. The marginal
        laws are tabulated up to the quantile `keep` of the means and can be extended; no
        table by draw is stored, because a poor predictor can have means of 10^5 units."""
        mu = np.asarray(mu, float)
        m = cls(np.full(len(mu), 1.0 / len(mu)) if w is None else w, [])
        m.mu, m.P = mu, mu.shape[1]
        top = np.quantile(mu, keep, axis=0, method="higher")
        if top.max() > MAX_UNITS:
            raise ValueError(f"item {int(top.argmax())}: the predicted demand reaches {top.max():.0f} units in the upper "
                             "tail; the mission is probably outside the values on record")
        m.top = [int(t + 9 * math.sqrt(t) + 12) for t in top]
        return m

    def laws(self):
        """Marginal laws, tabulated once."""
        if self.tables is None:
            self.tables = self._laws()
        return self.tables

    def _laws(self):
        if self.mu is None:
            return [Law(self.w @ g) for g in self.G]

        def law(p, smax):
            return Law(mixed_poisson_cdf(self.w, self.mu[:, p], int(smax)), mean=float(self.w @ self.mu[:, p]),
                       extend=lambda n: law(p, n))
        return [law(p, t) for p, t in enumerate(self.top)]

    def _ratio(self, p, k, step):
        """Factor on the product of the items when the stock of p goes from k to k + step."""
        return np.maximum(self.column(p, k + step), 1e-300) / np.maximum(self.column(p, k), 1e-300)

    def reduce(self, plan, cost, level, swaps=True):
        """Cheaper feasible plan from a feasible one: remove units, then trade one
        unit of an item for a unit of a cheaper one, until neither move is possible.
        A heuristic. With equal costs only the removals can act."""
        cost = np.asarray(cost, float)
        s = np.array(plan, int)
        order = np.argsort(-cost, kind="stable")
        L = np.array([np.log(np.maximum(self.column(p, k), 1e-300)) for p, k in enumerate(s)])
        tot = L.sum(axis=0)
        down = np.column_stack([self._ratio(p, s[p], -1) if s[p] else np.zeros(len(self.w)) for p in range(self.P)])
        up = None

        def move(p, d):
            nonlocal tot
            s[p] += d
            new = np.log(np.maximum(self.column(p, s[p]), 1e-300))
            tot = tot - L[p] + new
            L[p] = new
            down[:, p] = self._ratio(p, s[p], -1) if s[p] else 0.0
            if up is not None:
                up[:, p] = self._ratio(p, s[p], 1)

        while True:
            v = self.w * np.exp(tot)
            c = v @ down
            ok = [p for p in order if c[p] >= level and s[p]]
            if ok:
                top = [p for p in ok if cost[p] == cost[ok[0]]]
                move(top[int(np.argmax(c[top]))], -1)
                continue
            if not swaps or np.ptp(cost) == 0:
                return s
            if up is None:
                up = np.column_stack([self._ratio(p, s[p], 1) for p in range(self.P)])
            C = (v[:, None] * down).T @ up
            gain = cost[:, None] - cost[None, :]
            C[(gain <= 1e-12) | (C < level) | (s[:, None] == 0)] = -1.0
            if C.max() < 0:
                return s
            gain[C < 0] = -1.0
            C[gain < gain.max()] = -1.0
            p, q = np.unravel_index(int(np.argmax(C)), C.shape)
            move(p, -1)
            move(q, 1)

    def greedy(self, cost, level, start=None):
        """Marginal analysis on the joint cover, from the quantile plan."""
        cost = np.asarray(cost, float)
        s = np.array([l.quantile(level) for l in self.laws()] if start is None else start, int)
        tot = sum(np.log(np.maximum(self.column(p, k), 1e-300)) for p, k in enumerate(s))
        up = np.column_stack([self._ratio(p, s[p], 1) for p in range(self.P)])
        c = float(self.w @ np.exp(tot))
        while c < level:
            cp = (self.w * np.exp(tot)) @ up
            g = np.log(cp / c) / cost
            p = int(np.argmax(g))
            if cp[p] <= c * (1 + 1e-13):        # rounding alone
                raise ValueError("no feasible plan inside the tabulated range")
            tot = tot + np.log(up[:, p])
            c = float(self.w @ np.exp(tot))
            s[p] += 1
            up[:, p] = self._ratio(p, s[p], 1)
        return s

    def exponents(self, plan, rounds=300):
        """Weights a_p = 1 / r_p, with sum 1, that make the Hoelder bound on the cover of
        this plan as low as they can. The bound is convex in them; exponentiated gradient."""
        L = np.log(np.maximum(np.column_stack([self.column(p, k) for p, k in enumerate(plan)]), 1e-300))
        lw = np.log(self.w)[:, None]

        def terms(a):
            t = lw + L / a
            top = t.max(axis=0)
            e = np.exp(t - top)
            m = e.sum(axis=0)
            return a * (np.log(m) + top), np.log(m) + top - (e * L).sum(axis=0) / m / a

        a = np.full(self.P, 1.0 / self.P)
        v, g = terms(a)
        step = 1.0
        for _ in range(rounds):
            d = g - a @ g
            if np.abs(d).max() < 1e-12 or step < 1e-9:
                break
            b = a * np.exp(-step * d / max(np.abs(d).max(), 1e-300))
            b = np.maximum(b / b.sum(), 1e-9)
            b /= b.sum()
            vb, gb = terms(b)
            if vb.sum() < v.sum():
                a, v, g, step = b, vb, gb, 1.5 * step
            else:
                step /= 3
        return a

    def holder_bound(self, cost, level, near, least=None, unit=None):
        """Lower bound on the cost of the best plan for this law, given a feasible plan `near`.

        For r_p > 0 with sum 1 / r_p = 1, cover <= prod_p (E G_p^r_p)^(1/r_p), so
        sum_p h_p(s_p) <= -log(level) with h_p = -log(E G_p^r_p) / r_p is a
        separable relaxation, bounded below by its Lagrangian dual. Every
        choice of r is valid. A stock below the quantile plan `least` is infeasible, and
        one that costs more than `near` allows is not needed."""
        cost, A = np.asarray(cost, float), -math.log(level)
        q = np.array([l.quantile(level) for l in self.laws()] if least is None else least, int)
        value, base = float(cost @ near), float(cost @ q)
        top = q + np.floor((value - base) / cost + 1e-9).astype(int)
        a, lw = self.exponents(near), np.log(self.w)
        known = [{} for _ in range(self.P)]

        def h(p, k):
            if k not in known[p]:
                t = lw + np.log(np.maximum(self.column(p, k), 1e-300)) / a[p]
                known[p][k] = max(-a[p] * (float(t.max()) + math.log(np.exp(t - t.max()).sum())), 0.0)
            return known[p][k]

        def least_value(p, mu):
            """min of cost s + mu h(s) over the range. h falls with s, which bounds the
            stocks between two that are already evaluated."""
            for k in (q[p], top[p], min(max(near[p], q[p]), top[p])):
                h(p, int(k))
            ks = sorted(known[p])
            val = {k: cost[p] * k + mu * h(p, k) for k in ks}
            best, floor = min(val.values()), math.inf
            todo = [(x, y) for x, y in zip(ks, ks[1:]) if y > x + 1]
            while todo:
                x, y = todo.pop()
                low = cost[p] * (x + 1) + mu * h(p, y)
                if low >= best - 1e-4 * cost[p]:
                    floor = min(floor, low)
                    continue
                k = (x + y) // 2
                best = min(best, cost[p] * k + mu * h(p, k))
                todo += [(i, j) for i, j in ((x, k), (k, y)) if j > i + 1]
            return min(best, floor)

        dual = lambda t: sum(least_value(p, math.exp(t)) for p in range(self.P)) - math.exp(t) * A
        slope = [cost[p] / max(h(p, int(k) - 1) - h(p, int(k)), 1e-12) for p, k in enumerate(near) if k > q[p]]
        t = math.log(np.median(slope)) if slope else 0.0
        best, step = dual(t), 1.0
        while step > 0.01:
            v = {d: dual(t + d) for d in (-step, step)}
            d = max(v, key=v.get)
            if v[d] > best:
                best, t = v[d], t + d
            else:
                step /= 2.5
        best = min(max(best, base), value)
        return unit * math.ceil(best / unit - 1e-7) if unit else best

    def exact(self, cost, level, incumbent, seconds=60.0):
        """Branch and bound on the joint cover. A branch is cut when the remaining
        items, each at the largest stock the incumbent's cost allows, cannot
        reach the target. Practical for about ten items. The result is not called
        optimal if a table of the law ends before a stock that the cost allows."""
        cost = np.asarray(cost, float)
        P, w, t0 = self.P, self.w, time.perf_counter()
        lo = np.array([l.quantile(level) for l in self.laws()])
        best, best_cost = np.array(incumbent, int), float(cost @ incumbent)
        end = np.maximum(lo + np.floor((best_cost - cost @ lo) / cost + 1e-9).astype(int), lo)
        G = [np.column_stack([self.column(p, k) for k in range(lo[p], end[p] + 1)]) for p in range(P)]
        rest = np.r_[np.cumsum((cost * lo)[::-1])[::-1][1:], 0.0]
        nodes, finished = 0, True

        def top(p, spent, rest_min):
            return min(end[p], int(math.floor((best_cost - spent - rest_min) / cost[p] - 1e-9)))

        stack = [(0, w.copy(), 0.0, [])]
        while stack:
            p, prefix, spent, s = stack.pop()
            nodes += 1
            if nodes % 500 == 0 and time.perf_counter() - t0 > seconds:
                finished = False
                break
            k = top(p, spent, rest[p])
            if k < lo[p]:
                continue
            if p == P - 1:
                ok = np.flatnonzero(prefix @ G[p][:, :k - lo[p] + 1] >= level)
                if ok.size:
                    best_cost, best = spent + cost[p] * (lo[p] + ok[0]), np.array(s + [lo[p] + ok[0]])
                continue
            children = []
            for sp in range(lo[p], k + 1):
                new = prefix * G[p][:, sp - lo[p]]
                spent2 = spent + cost[p] * sp
                tail = new
                for q in range(p + 1, P):
                    j = top(q, spent2, rest[p] - cost[q] * lo[q])
                    if j < lo[q]:
                        tail = None
                        break
                    tail = tail * G[q][:, j - lo[q]]
                if tail is None or tail.sum() < level:
                    continue
                children.append((p + 1, new, spent2, s + [sp]))
            stack.extend(children[::-1])
        whole = not self.G or all(e < g.shape[1] or g[:, -1].min() > 1 - 1e-12 for e, g in zip(end, self.G))
        return Solution(best, best_cost, best_cost if finished and whole else 0.0, finished and whole, self.cover(best),
                        labels=nodes, seconds=time.perf_counter() - t0)

    def by_budget(self, cost, level, laws=None, solves=12, close=1.003):
        """Plan from a few separable problems. The cover reaches the target when the sum of the
        shortage probabilities is at most (1 - level) times the mean number of items short in the
        periods with a shortage. Starting from the independence plan, that sum gets the budget
        its last plan admits, and the largest feasible budget is then bracketed. The cover of
        every plan is computed, so the result is feasible; it need not be optimal. If the
        dependence leaves the independence plan short, the search starts from the Bonferroni plan."""
        t0, cost = time.perf_counter(), np.asarray(cost, float)
        laws = self.laws() if laws is None else laws
        total = lambda s: sum(1.0 - l.cdf(int(k)) for l, k in zip(laws, s))
        best = robust_plan(laws, cost, level).plan
        cover = self.cover(best)
        if cover < level:
            best = bonferroni_plan(laws, cost, level).plan
            cover = self.cover(best)
        low, high = total(best), None
        b = max(low, (1 - level) * total(best) / max(1 - cover, 1e-300))
        for n in range(1, solves + 1):
            s = bonferroni_plan(laws, cost, 1 - min(b, 0.95)).plan
            c = self.cover(s)
            if c >= level:
                if cost @ s < cost @ best:
                    best, cover = s, c
                low = b
                b = max((1 - level) * total(s) / max(1 - c, 1e-300), 1.02 * b) if high is None else math.sqrt(low * high)
            else:
                high = b
                b = math.sqrt(low * high)
            if high is not None and high < close * low:
                break
        return Solution(best, float(cost @ best), 0.0, False, cover, labels=n, seconds=time.perf_counter() - t0)

    def plan(self, cost, level, start=None, far=3000):
        """Cheapest of two local searches, from the quantile plan upwards and from `start`
        downwards; no optimality claim. The second seldom helps and is slow when the plans
        are more than `far` units apart, and is then left out."""
        low = np.array([l.quantile(level) for l in self.laws()])
        cands = [self.reduce(self.greedy(cost, level, low), cost, level)]
        if start is not None and np.sum(np.asarray(start) - low) < far:
            cands.append(self.reduce(start, cost, level))
        costs = [float(np.dot(cost, s)) for s in cands]
        k = int(np.argmin(costs))
        return Solution(cands[k], costs[k], 0.0, False, self.cover(cands[k]))

    def with_events(self, installed, share, events_mean, conc=None, hit=None):
        """Adds a Poisson number of common events that fail units of the items in `hit`."""
        from scipy.stats import poisson
        kmax = int(poisson.ppf(1 - 1e-10, events_mean)) + 1
        pk = poisson.pmf(np.arange(kmax + 1), events_mean)
        pk[-1] += 1 - pk.sum()
        G = []
        for p, g in enumerate(self.G):
            extra = int(kmax * (installed[p] * share + 8 * math.sqrt(installed[p] * share) + 6))
            smax = g.shape[1] - 1 + extra
            f = np.diff(np.c_[np.zeros(len(g)), g], axis=1)
            f = np.c_[f, np.zeros((len(g), extra))]
            E = event_pmf(installed[p], share if hit is None or hit[p] else 0.0, None if hit is not None
                          and not hit[p] else conc, kmax, smax)
            rows = []
            for k in range(kmax + 1):
                H = np.zeros_like(f)
                for j in np.flatnonzero(E[k] > 1e-18):
                    H[:, j:] += E[k, j] * f[:, :smax + 1 - j]
                rows.append(np.cumsum(H, axis=1))
            G.append(np.vstack(rows))
        return Mixture(np.concatenate([q * self.w for q in pk]), G)


def _tables(lams, sigmas, common_sd, zc, smax):
    """Conditional distribution functions given the common normal value zc
    (one array per item, in units of its own shared standard deviation)."""
    out, seen = [], {}
    for lam, sig, sc, x, sm in zip(lams, sigmas, common_sd, zc, smax):
        so = math.sqrt(max(sig ** 2 - sc ** 2, 0.0))
        base = lam * np.exp(sc * x - sig ** 2 / 2)
        if so < 1e-9:
            out.append(poisson_cdf_table(base, sm))
            continue
        key = (lam, sig, sc, sm)
        if key not in seen:
            z, w = lattice(half=8.0, sd=so, smax=sm)
            acc = np.zeros((len(base), sm + 1))
            for zi, wi in zip(z, w):
                acc += wi * poisson_cdf_table(base * math.exp(so * zi), sm)
            seen[key] = acc
        out.append(seen[key])
    return out


def _sizes(lams, sigmas, level):
    tail = (1 - level) / (200 * len(lams))
    out = []
    for lam, sig in zip(lams, sigmas):
        F = poisson_lognormal(lam, sig).F
        out.append(max(3, int(np.searchsorted(F, 1 - tail)) + 3))
    return out


def one_factor(lams, sigmas, share, level=0.999, smax=None):
    """Latent log rates with one factor common to all items carrying a
    fraction `share` of each variance; `share` may differ between items."""
    lams = np.asarray(lams, float)
    sigmas = np.broadcast_to(np.asarray(sigmas, float), lams.shape)
    share = np.broadcast_to(np.asarray(share, float), lams.shape)
    smax = _sizes(lams, sigmas, level) if smax is None else smax
    if np.all(share < 1e-12):
        return Mixture(np.ones(1), _tables(lams, sigmas, 0 * sigmas, [np.zeros(1)] * len(lams), smax))
    z, w = lattice(half=8.0, sd=float((sigmas * np.sqrt(share)).max()), smax=max(smax))
    return Mixture(w, _tables(lams, sigmas, sigmas * np.sqrt(share), [z] * len(lams), smax))


class LazyFactor(Mixture):
    """`one_factor` without tables, for items with large means. The shared and the own
    parts of the latent log rate use lattices with the same step, so the conditional
    distribution function is a discrete convolution, done one stock at a time."""

    def __init__(self, lams, sigma, share, smax):
        self.lam, self.P, self.sigma = np.asarray(lams, float), len(lams), float(sigma)
        sc, so = sigma * math.sqrt(share), sigma * math.sqrt(1 - share)
        step = min([0.2 * x for x in (sc, so) if x > 1e-9] + [0.8 / math.sqrt(smax + 1.0)])
        grid = lambda sd: (lattice(step=step / sd, half=8.0) if sd > 1e-9 else (np.zeros(1), np.ones(1)))
        (z, self.w), (u, self.own) = grid(sc), grid(so)
        n = (len(z) - 1) // 2 + (len(u) - 1) // 2
        self.shift = np.exp(np.arange(-n, n + 1) * step - sigma ** 2 / 2)
        self.G = []

    def column(self, p, k):
        f = poisson_cdf_at(self.lam[p] * self.shift, int(k))
        return f if len(self.own) == 1 else np.maximum(np.convolve(f, self.own, "valid"), 0.0)

    def _laws(self):
        return [poisson_lognormal(l, self.sigma) for l in self.lam]


class GammaFactor(LazyFactor):
    """Negative binomial demands of one shape: every item has a gamma multiplier, and the normal
    scores of the multipliers have one common factor with a fraction `share` of their variance."""

    def __init__(self, lams, shape, share, smax):
        super().__init__(lams, 1.0, share, smax)
        self.shape = float(shape)
        n = (len(self.shift) - 1) // 2
        x = np.arange(-n, n + 1) * (math.log(self.shift[-1]) + 0.5) / n                 # the lattice of the scores
        self.shift = np.where(x < 0, gammaincinv(shape, ndtr(x)), gammainccinv(shape, ndtr(-x))) / shape

    def _laws(self):
        return [negative_binomial(l, self.shape) for l in self.lam]


class BlockMixture(Mixture):
    """A global factor and one factor per block. Given the global factor the blocks
    are independent, so the cover is a product of block integrals."""

    def __init__(self, w0, wb, G, block):
        self.w0, self.wb = w0, wb
        self.block = np.asarray(block)
        self.n0, self.nb = len(w0), len(wb)
        self.G = G                    # G[p] has shape (n0 * nb, smax + 1)
        self.P = len(G)
        self.w = np.outer(w0, wb).ravel()

    def cover(self, plan):
        out = np.ones(self.n0)
        for b in np.unique(self.block):
            prod = np.ones((self.n0, self.nb))
            for p in np.flatnonzero(self.block == b):
                g = self.G[p]
                prod = prod * g[:, min(int(plan[p]), g.shape[1] - 1)].reshape(self.n0, self.nb)
            out *= prod @ self.wb
        return float(self.w0 @ out)

    def _blocks(self, s):
        """Products of the items of each block, and how the cover follows from them."""
        prods = {b: np.prod([self.column(p, s[p]).reshape(self.n0, self.nb) for p in np.flatnonzero(self.block == b)], axis=0)
                 for b in np.unique(self.block)}

        def changed(moves):
            new = {}
            for p, d in moves:
                b = self.block[p]
                new[b] = new.get(b, prods[b]) * self._ratio(p, s[p], d).reshape(self.n0, self.nb)
            return new

        def cover(new):
            out = self.w0
            for b in prods:
                out = out * (new.get(b, prods[b]) @ self.wb)
            return float(out.sum())
        return prods, changed, cover

    def greedy(self, cost, level, start=None):
        cost = np.asarray(cost, float)
        s = np.array([l.quantile(level) for l in self.laws()] if start is None else start, int)
        prods, changed, cover = self._blocks(s)
        while cover({}) < level:
            c = cover({})
            cp = [cover(changed([(p, 1)])) for p in range(self.P)]
            p = int(np.argmax([math.log(v / c) / k for v, k in zip(cp, cost)]))
            if cp[p] <= c * (1 + 1e-13):
                raise ValueError("no feasible plan inside the tabulated range")
            prods.update(changed([(p, 1)]))
            s[p] += 1
        return s

    def holder_bound(self, *a, **k):
        raise NotImplementedError("the bound needs one state common to all items")

    def exact(self, *a, **k):
        raise NotImplementedError("the search needs one state common to all items")

    def reduce(self, plan, cost, level, swaps=True):
        cost = np.asarray(cost, float)
        s = np.array(plan, int)
        prods, changed, cover = self._blocks(s)
        while True:
            best = None
            for p in range(self.P):
                if s[p]:
                    m = ((p, -1),)
                    c = cover(changed(m))
                    if c >= level and (best is None or (cost[p], c) > best[0]):
                        best = ((cost[p], c), m)
            if best is None and swaps:
                for p in range(self.P):
                    for q in range(self.P):
                        if p == q or s[p] == 0 or cost[q] >= cost[p] - 1e-12:
                            continue
                        m = ((p, -1), (q, 1))
                        c = cover(changed(m))
                        if c >= level and (best is None or (cost[p] - cost[q], c) > best[0]):
                            best = ((cost[p] - cost[q], c), m)
            if best is None:
                return s
            prods.update(changed(best[1]))
            for p, d in best[1]:
                s[p] += d


def block_factor(lams, sigmas, share_global, share_block, block, level=0.999, smax=None):
    lams = np.asarray(lams, float)
    sigmas = np.broadcast_to(np.asarray(sigmas, float), lams.shape)
    smax = _sizes(lams, sigmas, level) if smax is None else smax
    tot = share_global + share_block
    if tot <= 0:
        return one_factor(lams, sigmas, 0.0, smax=smax)
    z, w = lattice(step=0.4, half=7.0, sd=float(sigmas.max()) * math.sqrt(max(share_global, share_block)),
                   smax=max(smax))
    m = (math.sqrt(share_global) * z[:, None] + math.sqrt(share_block) * z[None, :]).ravel() / math.sqrt(tot)
    G = _tables(lams, sigmas, sigmas * math.sqrt(tot), [m] * len(lams), smax)
    return BlockMixture(w, w, G, block)
