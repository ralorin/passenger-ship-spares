"""
Hierarchical negative binomial model for failure counts per cell.

    y_c | mu_c ~ NB(mean mu_c, shape phi)            Var = mu + mu^2 / phi
    log mu_c   = log H_c + x_c' beta + sum_k b_k[level_k(c)],   b_k ~ N(0, sigma_k^2)

H_c is the exposure: unit-hours or, when datasheet rates are known, the failures
they predict, so that the effects measure departures from the datasheet. `random`
may be empty, and family "poisson" drops the shape. The intercept is flat; the other
coefficients have N(0, 1) priors per standard deviation of the covariate, or per
indicator, unless coef_sd gives another scale (a number, or one per covariate). Without them, an item with no
failure on record would have a Gaussian log rate several units wide, whose upper
tail asks for absurd stocks. The coefficients and effects z are integrated out by Laplace's method for
theta = (log sigma_k, log phi). Two ways to deal with theta:

  prior=False   maximum of the Laplace marginal likelihood; theta is then fixed
  prior=True    sigma_k and phi^(-1/2), both spreads on the log-rate scale, get
                half-normal priors of scale `scale`; theta is integrated by
                importance sampling with a Student-t proposal at its mode

The last random term should be the one with most levels: its block of the
Hessian is diagonal and is eliminated in every Newton step.
"""
import math

import numpy as np
import pandas as pd
from scipy import optimize, sparse
from scipy.special import digamma, gammaln, logsumexp

LOG2PI = math.log(2 * math.pi)
LOW, HIGH = -6.0, 12.0          # log phi; log sigma stops at SPREAD, twenty times on the rate scale
SPREAD = 3.0
GRAD = 1e-2                     # a fit with a larger gradient at the optimum is not accepted


def _terms(y, eta, phi, uy=None, inv=None):
    """Log-likelihood, score and information of the linear predictor (offset included).
    uy, inv: the distinct counts and their positions, if known."""
    if uy is None:
        uy, inv = np.unique(y, return_inverse=True)
    if phi is None:
        mu = np.exp(np.minimum(eta, 700))
        return y * eta - mu - gammaln(uy + 1)[inv], y - mu, mu
    lp = math.log(phi)
    q = 1.0 / (1.0 + np.exp(np.clip(eta - lp, -700, 700)))       # phi / (phi + mu)
    ll = (gammaln(uy + phi) - gammaln(phi) - gammaln(uy + 1) - uy * lp)[inv] + y * eta + (phi + y) * np.log(q)
    return ll, y * q - phi * (1 - q), (1 - q) * q * (y + phi)


class CountModel:
    def __init__(self, cells, fixed, random, y="failures", H="hours", family="nb", coef_sd=None):
        self.fixed, self.random, self.family = list(fixed), list(random), family
        self.y = cells[y].to_numpy(float)
        self.off = np.log(cells[H].to_numpy(float))
        n = len(self.y)
        self.X = X = np.column_stack([np.ones(n)] + [cells[c].to_numpy(float) for c in self.fixed])
        self.XT, self.p = X.T.copy(), X.shape[1]
        self.buf = np.empty_like(self.XT)
        if coef_sd is None:
            binary = np.all((X == 0) | (X == 1), axis=0)
            self.coef_sd = np.where(binary, 1.0, 1.0 / np.maximum(X.std(axis=0), 1e-9))[1:]
        else:
            self.coef_sd = np.broadcast_to(np.asarray(coef_sd, float), (self.p - 1,)).copy()
        self.uy, self.inv = np.unique(self.y, return_inverse=True)
        self.levels, self.code, self.q, self.GT = [], [], [], []
        for k in self.random:
            code, lev = pd.factorize(cells[k], sort=True)
            self.levels.append({l: i for i, l in enumerate(lev)})
            self.q.append(len(lev))
            self.code.append(code)
            self.GT.append(sparse.csr_matrix((np.ones(n), (code, np.arange(n))), shape=(len(lev), n)))
        # when the levels of the last term are nested in all the others, every cross sum
        # of the Hessian can be taken over them instead of over the cells
        self.up = None
        if self.random:
            first = np.unique(self.code[-1], return_index=True)[1]
            up = [c[first] for c in self.code[:-1]]
            if all(np.array_equal(u[self.code[-1]], c) for u, c in zip(up, self.code)):
                self.up = up
        self.at = np.cumsum([self.p] + self.q)[:-1].astype(int)     # start of each term in z
        self.dim = self.p + sum(self.q)
        self.k = len(self.random)
        self.nt = self.k + (family == "nb")
        self.na = int(self.at[-1]) if self.k else self.dim
        self.nc = self.dim - self.na
        self.warm = None
        self.lower = np.full(self.nt, LOW)
        self.upper = np.r_[np.full(self.k, SPREAD), np.full(self.nt - self.k, HIGH)]

    def eta(self, z):
        out = self.off + self.X @ z[:self.p]
        for a, c in zip(self.at, self.code):
            out += z[a + c]
        return out

    def _back(self, g):
        """Transposed design times g."""
        return np.concatenate([self.XT @ g] + [np.bincount(c, g, q) for c, q in zip(self.code, self.q)])

    # conditional mode of z and Laplace criterion
    def _split(self, theta):
        return np.exp(theta[:self.k]), (math.exp(theta[self.k]) if self.family == "nb" else None)

    def _prec(self, sig):
        out = np.zeros(self.dim)
        out[1:self.p] = self.coef_sd ** -2.0
        for a, n, s in zip(self.at, self.q, sig):
            out[a:a + n] = s ** -2
        return out

    def _hess(self, w, prec):
        p, wX = self.p, np.multiply(self.XT, w, out=self.buf)
        A = np.zeros((self.na, self.na))
        A[:p, :p] = wX @ self.X
        B = np.zeros((self.na, self.nc))
        c = None
        if self.up is not None:
            W = np.array([np.bincount(self.code[-1], x, self.nc) for x in wX])
            d, cols = W[0], np.arange(self.nc)
            B[:p], c = W, d + prec[self.na:]
            for i, (u, o, n) in enumerate(zip(self.up, self.at, self.q)):
                B[o + u, cols] = d
                for j in range(p):
                    A[j, o:o + n] = np.bincount(u, W[j], n)
                for v, a, m in zip(self.up[:i], self.at, self.q):
                    A[a:a + m, o:o + n] = np.bincount(v * n + u, d, m * n).reshape(m, n)
                A[np.arange(o, o + n), np.arange(o, o + n)] = np.bincount(u, d, n)
        for i in range(self.k if self.up is None else 0):
            last = i == self.k - 1
            T, o, n = (B, 0, self.nc) if last else (A, self.at[i], self.q[i])
            T[:p, o:o + n] = (self.GT[i] @ wX.T).T
            for j in range(i):
                m = self.q[j]
                T[self.at[j]:self.at[j] + m, o:o + n] = np.bincount(self.code[j] * n + self.code[i], w, m * n).reshape(m, n)
            d = np.bincount(self.code[i], w, n)
            if last:
                c = d + prec[self.na:]
            else:
                A[np.arange(o, o + n), np.arange(o, o + n)] = d
        A = np.triu(A) + np.triu(A, 1).T
        A[np.diag_indices(self.na)] += prec[:self.na]
        if not self.nc:
            return A, None, None
        return A - (B / c) @ B.T, B, c             # Schur complement, cross block, diagonal

    def _solve(self, hess, g):
        S, B, c = hess
        if B is None:
            return np.linalg.solve(S, g)
        a = np.linalg.solve(S, g[:self.na] - B @ (g[self.na:] / c))
        return np.r_[a, (g[self.na:] - B.T @ a) / c]

    def mode(self, theta, z=None, tol=1e-9):
        """Newton's method on a concave function. The value is -inf if it did not get to
        the maximum, from the given start or from the default one."""
        for start in ([None] if z is None else [z, None]):
            try:
                out = self._newton(theta, start, tol)
            except np.linalg.LinAlgError:
                continue
            if out is not None:
                return out
        return self._start(), None, -np.inf

    def _start(self):
        z = np.zeros(self.dim)
        z[0] = math.log(max(self.y.sum(), 0.5) / np.exp(self.off).sum())
        return z

    def _newton(self, theta, z, tol):
        sig, phi = self._split(theta)
        prec = self._prec(sig)
        if z is None:
            z = self._start()
        ll, g, w = _terms(self.y, self.eta(z), phi, self.uy, self.inv)
        obj = ll.sum() - 0.5 * prec @ z ** 2
        for _ in range(100):
            step = self._solve(self._hess(w, prec), self._back(g) - prec * z)
            t = 1.0
            while True:
                zn = z + t * step
                ll, g, w = _terms(self.y, self.eta(zn), phi, self.uy, self.inv)
                new = ll.sum() - 0.5 * prec @ zn ** 2
                if new >= obj - 1e-10 or t < 1e-6:
                    break
                t *= 0.5
            z, done, obj = zn, abs(new - obj) < tol and np.abs(t * step).max() < 1e-6, new
            if done:
                break
        g = self._back(g) - prec * z
        H = self._hess(w, prec)
        # the last Newton step, and twice the gain it promises, must be negligible
        if not np.isfinite(obj) or abs(g @ self._solve(H, g)) > 1e-6:
            return None
        return z, H, obj

    def criterion(self, theta, z=None):
        """Laplace approximation to log p(y | theta); returns it with the mode and Hessian."""
        z, H, obj = self.mode(theta, z)
        if H is None:
            return -np.inf, z, H
        logdet = np.linalg.slogdet(H[0])[1] + (np.log(H[2]).sum() if H[2] is not None else 0.0)
        sig, _ = self._split(theta)
        const = 0.5 * (self.dim - sum(self.q)) * LOG2PI - sum(n * math.log(s) for n, s in zip(self.q, sig))
        return obj + const - 0.5 * logdet, z, H

    def gradient(self, theta, z, H):
        """Derivative of the criterion, at its mode z with Hessian H. The mode moves with
        theta, which brings in the third derivative of the likelihood."""
        sig, phi = self._split(theta)
        S, B, c = H
        V = np.linalg.inv(S)
        X, p, eta = self.X, self.p, self.eta(z)
        mu = np.exp(np.minimum(eta, 700))
        if phi is None:
            w1 = mu
        else:
            m = mu / (phi + mu)                                 # w = m (1 - m) (y + phi)
            r = m * (1 - m)
            w1 = r * (1 - 2 * m) * (self.y + phi)
        # variance of each linear predictor, and of each coefficient
        lev = np.einsum("ij,ij->i", X @ V[:p, :p], X)
        var = np.diag(V)
        if B is not None:
            T = -B / c
            for u, a in zip(self.up, self.at):
                T[a + u, np.arange(self.nc)] += 1.0
            VT = V @ T
            last = self.code[-1]
            lev = lev + 2 * np.einsum("ij,ij->i", X, VT[:p].T[last]) + (np.einsum("ij,ij->j", T, VT) + 1 / c)[last]
            R = B / c
            var = np.r_[var, 1 / c + np.einsum("ij,ij->j", R, V @ R)]
        a = self._solve(H, self._back(lev * w1))
        out = np.empty(self.nt)
        for k, (i, n, s) in enumerate(zip(self.at, self.q, sig)):
            b = z[i:i + n]
            out[k] = (b @ b + var[i:i + n].sum() - a[i:i + n] @ b) / s ** 2 - n
        if phi is not None:
            y, uy, inv = self.y, self.uy, self.inv
            dll = (digamma(uy + phi) - digamma(phi))[inv] - np.log1p(mu / phi) + (mu - y) / (phi + mu)
            dg = (y - mu) * r / phi                              # d score / d phi
            dw = r - r * (1 - 2 * m) * (y + phi) / phi
            out[self.k] = phi * (dll.sum() - 0.5 * lev @ dw - 0.5 * a @ self._back(dg))
        return out

    # variance parameters
    def log_prior(self, theta, scale):
        """Half-normal priors on sigma_k and phi^(-1/2), as a density in theta."""
        u = np.r_[theta[:self.k], -0.5 * theta[self.k:]]           # log spreads
        return float(np.sum(u - 0.5 * np.exp(2 * u) / scale ** 2))

    def log_prior_gradient(self, theta, scale):
        u = np.r_[theta[:self.k], -0.5 * theta[self.k:]]
        return (1 - np.exp(2 * u) / scale ** 2) * np.r_[np.ones(self.k), np.full(self.nt - self.k, -0.5)]

    def fit(self, prior=True, scale=0.5, starts=None):
        self.prior, self.scale = prior, scale
        nt = self.nt
        if nt == 0:
            self.theta, self.grad = np.zeros(0), 0.0
        else:
            nb = [math.log(5.0)] if self.family == "nb" else []
            if starts is None:
                starts = [np.r_[np.full(self.k, math.log(0.4)), nb]]
                if not prior:                       # the likelihood alone can have several maxima
                    starts += [np.r_[np.full(self.k, -3.0), [2.0] if nb else []],
                               np.r_[np.full(self.k, -1.5), [6.0] if nb else []]]

            exact = self.up is not None or self.k == 0

            def f(th):
                """Minus the criterion and its gradient."""
                th = np.clip(th, self.lower, self.upper)
                v, z, H = self.criterion(th, self.warm)
                if not np.isfinite(v):
                    return 1e12, np.zeros(nt)
                self.warm = z
                if exact:
                    g = self.gradient(th, z, H)
                else:                   # the criterion carries noise near 1e-9: the step cannot be tiny
                    g = np.array([(self.criterion(th + e, z)[0] - self.criterion(th - e, z)[0]) / 2e-4 for e in 1e-4 * np.eye(nt)])
                if prior:
                    v, g = v + self.log_prior(th, scale), g + self.log_prior_gradient(th, scale)
                return -v, -g

            def climb(s):
                self.warm = None
                r = optimize.minimize(f, s, jac=True, method="L-BFGS-B", bounds=list(zip(self.lower, self.upper)),
                                      options=dict(ftol=1e-12, gtol=1e-5, maxiter=300))
                v, g = f(r.x)
                g = np.where((r.x <= self.lower + 1e-6) & (g > 0) | (r.x >= self.upper - 1e-6) & (g < 0), 0.0, g)
                return v, r.x, float(np.abs(g).max()) if v < 1e12 else np.inf

            tops = [climb(s) for s in starts]
            again = np.random.default_rng(0)
            while not any(g < GRAD for _, _, g in tops):
                if len(tops) >= len(starts) + 6:
                    raise RuntimeError("no start of the variance parameters reached a maximum")
                tops.append(climb(np.r_[again.uniform(-2.5, 0.0, self.k), again.uniform(0.0, 3.0, nt - self.k)]))
            _, self.theta, self.grad = min((t for t in tops if t[2] < GRAD), key=lambda t: t[0])
            f(self.theta)
            if prior:
                E = 1e-3 * np.eye(nt)
                Hm = np.array([f(self.theta + e)[1] - f(self.theta - e)[1] for e in E]) / 2e-3
                ev, U = np.linalg.eigh((Hm + Hm.T) / 2)
                self.theta_cov = (U / np.maximum(ev, 0.05)) @ U.T
        self.loglik, self.z, self.H = self.criterion(self.theta, self.warm)
        self.sigma, self.phi = self._split(self.theta)
        self.beta = self.z[:self.p]
        return self

    def _gauss(self, z, H, R, rng):
        S, B, c = H
        L = np.linalg.cholesky(np.linalg.inv(S))
        a = (L @ rng.standard_normal((self.na, R))).T
        if B is None:
            return z + a
        return np.hstack([z[:self.na] + a,
                          z[self.na:] - (a @ B) / c + rng.standard_normal((R, self.nc)) / np.sqrt(c)])

    def _sample_theta(self, points, rng, rounds=5, df=6):
        """Weighted points of theta. While their effective number is under half of
        `points`, the proposal is moved to the weighted mean and covariance and another
        set is drawn; all sets are weighted against the mixture of their proposals."""
        nt, centre, cov = self.nt, self.theta, 1.2 * self.theta_cov
        th, fits, lp, props = np.empty((0, nt)), [], np.empty(0), []
        for _ in range(rounds):
            L = np.linalg.cholesky(cov)
            props.append((centre, L))
            e = rng.standard_normal((points, nt)) / np.sqrt(rng.chisquare(df, points) / df)[:, None]
            x = centre + e @ L.T
            x = x[np.all((x > self.lower) & (x < self.upper), axis=1)]        # the prior is cut at the bounds
            new = np.empty(len(x))
            for i, t in enumerate(x):
                v, z, H = self.criterion(t, self.z)
                fits.append((z, H))
                new[i] = v + self.log_prior(t, self.scale)
            th, lp = np.vstack([th, x]), np.r_[lp, new]
            q = [-0.5 * (df + nt) * np.log1p((np.linalg.solve(M, (th - c).T) ** 2).sum(axis=0) / df)
                 - np.log(np.diag(M)).sum() for c, M in props]
            lw = lp - logsumexp(q, axis=0)
            w = np.exp(lw - logsumexp(lw))
            if 1 / np.sum(w ** 2) >= points / 2:
                break
            v = np.minimum(w, 3 / math.sqrt(len(w)))              # one heavy point must not collapse the proposal
            v /= v.sum()
            centre = v @ th
            cov = 1.3 * (th - centre).T @ (v[:, None] * (th - centre)) + 0.1 * self.theta_cov
        return th, fits, w

    def draws(self, R, rng, points=64, plugin=False):
        """Draws of (z, sigma, phi). plugin: everything at its estimate. Without prior:
        theta fixed. With prior: theta from weighted points (see _sample_theta), whose
        effective number is left in self.ess."""
        sig, phi = self.sigma, self.phi
        one = lambda Z: (Z, np.tile(sig, (R, 1)), None if phi is None else np.full(R, phi))
        if plugin:
            return one(np.tile(self.z, (R, 1)))
        if not self.prior or self.nt == 0:
            return one(self._gauss(self.z, self.H, R, rng))
        th, fits, w = self._sample_theta(points, rng)
        self.ess = float(1 / np.sum(w ** 2))
        n = np.floor(np.cumsum(w) * R + rng.random()).astype(int)      # systematic resampling
        n = np.diff(np.r_[0, np.minimum(n, R)])
        n[np.argmax(w)] += R - n.sum()
        Z = np.vstack([self._gauss(*fits[i], n[i], rng) for i in np.flatnonzero(n)])
        th = np.repeat(th, n, axis=0)
        return Z, np.exp(th[:, :self.k]), np.exp(th[:, self.k]) if self.family == "nb" else None

    def rates(self, new, draws, rng, H="hours", spread=True):
        """Poisson means of the cells of `new`, one row per draw. Levels not in the
        record get fresh effects; `spread` adds the gamma multiplier of each cell."""
        Z, sig, phi = draws
        X = np.column_stack([np.ones(len(new))] + [new[c].to_numpy(float) for c in self.fixed])
        eta = Z[:, :self.p] @ X.T + np.log(new[H].to_numpy(float))
        for i, k in enumerate(self.random):
            v = new[k].to_numpy()
            pos = np.array([self.levels[i].get(x, -1) for x in v])
            old = pos >= 0
            if old.any():
                eta[:, old] += Z[:, self.at[i] + pos[old]]
            if (~old).any():
                u, inv = np.unique(v[~old].astype(str), return_inverse=True)
                eta[:, ~old] += (rng.standard_normal((len(Z), len(u))) * sig[:, [i]])[:, inv]
        mu = np.exp(np.minimum(eta, 50))
        if spread and phi is not None:
            mu = mu * rng.standard_gamma(np.repeat(phi[:, None], mu.shape[1], axis=1)) / phi[:, None]
        return mu
