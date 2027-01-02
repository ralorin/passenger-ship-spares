"""
Summaries of the simulation and validation outputs, with intervals over clusters.

    python summary.py fleets|priors|events|records|drives|machines|assumed|stores|estimation|break_even

Missions of one fleet share its fit, so the bootstrap resamples whole fleets. In the
drive data the clusters of one block share the fit and a cluster comes back in every
block, so blocks and clusters are both resampled; the same holds for the machines of the
mining fleets and their periods. Reads data/v3/raw, writes data/v3/summary_*.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import nbinom, t as student

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "v3")
RAW = os.path.join(OUT, "raw")
B = 2000


def boot(d, by, cols, seed=1):
    """Mean of each column with a percentile interval over resampled groups `by`."""
    g = d.groupby(by)[cols].agg(["sum", "count"])
    n = len(g)
    i = np.random.default_rng(seed).integers(0, n, (B, n))
    out = {}
    for c in cols:
        s, k = g[c]["sum"].to_numpy(), g[c]["count"].to_numpy()
        if not k.sum():            # e.g. no score for a plan without marginals
            out[c] = out[c + "_lo"] = out[c + "_hi"] = np.nan
            continue
        r = s[i].sum(axis=1) / k[i].sum(axis=1)
        out[c], out[c + "_lo"], out[c + "_hi"] = s.sum() / k.sum(), np.quantile(r, 0.025), np.quantile(r, 0.975)
    return out


def two_way(d, a, b, cols, seed=1):
    """Mean of each column with a percentile interval that resamples the levels of `a`
    and, independently, those of `b`; a cell counts as often as both were drawn."""
    ia, ib = pd.factorize(d[a])[0], pd.factorize(d[b])[0]
    rng = np.random.default_rng(seed)
    count = lambda n: rng.multinomial(n, np.full(n, 1 / n), B)
    w = count(ia.max() + 1)[:, ia] * count(ib.max() + 1)[:, ib]
    out = {}
    for c in cols:
        x = d[c].to_numpy(float)
        ok = ~np.isnan(x)
        if not ok.any():
            out[c] = out[c + "_lo"] = out[c + "_hi"] = np.nan
            continue
        t = w[:, ok].sum(axis=1)
        r = (w[:, ok] @ x[ok])[t > 0] / t[t > 0]
        out[c], out[c + "_lo"], out[c + "_hi"] = x[ok].mean(), np.quantile(r, 0.025), np.quantile(r, 0.975)
    return out


def table(d, keys, by, cols):
    rows = []
    for k, g in d.groupby(keys, sort=False):
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), **boot(g, by, cols), n=len(g), groups=g[by].nunique()))
    return pd.DataFrame(rows)


def middle(d, keys, by, col, reps=500, seed=1):
    """Median with a cluster bootstrap interval, and 95th percentile. A handful of plans
    made far outside the record cost a thousand times too much and rule any mean."""
    rows = []
    for k, g in d.groupby(keys, sort=False):
        x = [v.dropna().to_numpy() for _, v in g.groupby(by)[col]]
        i = np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))
        m = [np.median(np.concatenate([x[j] for j in r])) for r in i]
        rows.append(dict(zip(keys, k), **{col + "_med": g[col].median(), col + "_med_lo": np.quantile(m, 0.025),
                                          col + "_med_hi": np.quantile(m, 0.975), col + "_p95": g[col].quantile(0.95), col + "_max": g[col].max()}))
    return pd.DataFrame(rows)


def equal_cover(d, ref):
    """Cost at which each method would reach the cover of the 99 % plans of `ref`, relative to
    the cost of those: log cost against log(1 - cover) through its 95 and 99 % plans."""
    g = d.groupby(["scenario", "method", "level"])[["cover", "cost"]].mean().unstack()
    y, x = np.log(g["cost"]), np.log(1 - g["cover"])
    of = lambda t: t[0.99].unstack("method")[ref].reindex(t.index.get_level_values("scenario")).to_numpy()
    at = y[0.95] + (of(x) - x[0.95]) * (y[0.99] - y[0.95]) / (x[0.99] - x[0.95])
    return pd.DataFrame(dict(at_equal_cover=np.exp(at - of(y)), mean_cost=g["cost"][0.99], mean_cover=g["cover"][0.99])).reset_index()


def read(part):
    f = sorted(glob.glob(os.path.join(RAW, f"fleet_{part}_[0-9]*.csv.gz")))
    return pd.concat([pd.read_csv(x) for x in f], ignore_index=True)


def fleets():
    # a very short mission may need no spares at 95 %; its relative cost is left out
    d = read("plans")
    d["ok"], d["gap"] = (d.cover >= d.level).astype(float), d.level - d.cover
    known = d[d.method == "known"].set_index(["scenario", "rep", "ship", "mission", "level"]).cost.replace(0, np.nan)
    d["extra"] = d.cost / known.reindex(pd.MultiIndex.from_frame(d[["scenario", "rep", "ship", "mission", "level"]])).to_numpy()
    keys = ["scenario", "level", "method"]
    T = table(d, keys, "rep", ["cover", "ok", "extra", "short", "nominal", "cost"]).merge(middle(d, keys, "rep", "extra"), on=keys)
    T.to_csv(os.path.join(OUT, "summary_fleets.csv"), index=False)
    # every cost against the known law at 99 %, so that the plans for both targets share a scale
    base = known.xs(0.99, level="level")
    x = d.assign(rel=d.cost / base.reindex(pd.MultiIndex.from_frame(d[["scenario", "rep", "ship", "mission"]])).to_numpy())
    x.groupby(keys).agg(cover=("cover", "mean"), cost=("rel", "median")).reset_index().to_csv(os.path.join(OUT, "summary_fleets_frontier.csv"), index=False)
    N = table(d, ["scenario", "level", "new", "method"], "rep", ["cover", "ok"])
    N.to_csv(os.path.join(OUT, "summary_fleets_new.csv"), index=False)
    # paired differences against the hierarchical model with integrated variances
    p = d.pivot_table(index=["scenario", "rep", "ship", "mission", "level"], columns="method", values=["cover", "cost"])
    rows = []
    for m in d.method.unique():
        x = pd.DataFrame(dict(cover=p["cover"][m] - p["cover"]["full"], cost=p["cost"][m] / p["cost"]["full"].replace(0, np.nan) - 1)).reset_index()
        rows.append(table(x, ["scenario", "level"], "rep", ["cover", "cost"]).merge(
            middle(x, ["scenario", "level"], "rep", "cost"), on=["scenario", "level"]).assign(method=m))
    pd.concat(rows).to_csv(os.path.join(OUT, "summary_fleets_paired.csv"), index=False)
    # a fleet with an integrated plan more than 50 times too dear decides every mean of its
    # scenario, so the comparison at equal cover is made with all fleets and without those
    odd = d[(d.method == "full") & (d.extra > 50)][["scenario", "rep"]].drop_duplicates()
    print("extreme fleets", odd.to_dict("records"))
    e, out = d.merge(odd.assign(odd=True), how="left", on=["scenario", "rep"]), []
    for name, part in (("all", e), ("without extreme", e[e.odd.isna()])):
        out.append(equal_cover(part, "full").assign(fleets=name, left_out=0 if name == "all" else len(odd)))
    E = pd.concat(out)
    E.to_csv(os.path.join(OUT, "summary_fleets_equal_cover.csv"), index=False)
    print(E.pivot_table(index=["fleets", "scenario"], columns="method", values="at_equal_cover").round(3).to_string())
    for g in (0.95, 0.99):
        for c in ("cover", "ok", "extra", "extra_med", "extra_p95"):
            print(g, c)
            print((T[T.level == g].pivot(index="scenario", columns="method", values=c) * 100).round(1).to_string())
    i = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(RAW, "fleet_plans_*_info.csv")))])
    print(i.groupby("scenario")[["cells", "failures", "factor", "ess", "full_grad", "ml_grad"]].agg(["min", "median", "max"]).round(3).to_string())


def events():
    d = read("events")
    d["ok"] = (d.cover >= d.level).astype(float)
    known = d[d.method == "split known"].set_index(["scenario", "rep", "ship", "mission", "level"]).cost.replace(0, np.nan)
    d["extra"] = d.cost / known.reindex(pd.MultiIndex.from_frame(d[["scenario", "rep", "ship", "mission", "level"]])).to_numpy()
    keys = ["scenario", "level", "method"]
    T = table(d, keys, "rep", ["cover", "cover_quiet", "cover_event", "ok", "extra", "short", "cost"]).merge(middle(d, keys, "rep", "extra"), on=keys)
    T.to_csv(os.path.join(OUT, "summary_events.csv"), index=False)
    for g in (0.95, 0.99):
        for c in ("cover", "cover_event", "extra", "extra_med"):
            print(g, c)
            print((T[T.level == g].pivot(index="scenario", columns="method", values=c) * 100).round(1).to_string())


def priors():
    d = read("priors")
    d["ok"] = (d.cover >= d.level).astype(float)
    keys = ["scenario", "level", "method"]
    known = d[d.method == "known"].set_index(["scenario", "rep", "ship", "mission", "level"]).cost.replace(0, np.nan)
    d["extra"] = d.cost / known.reindex(pd.MultiIndex.from_frame(d[["scenario", "rep", "ship", "mission", "level"]])).to_numpy()
    T = table(d, keys, "rep", ["cover", "ok", "extra"]).merge(middle(d, keys, "rep", "extra"), on=keys)
    T.to_csv(os.path.join(OUT, "summary_priors.csv"), index=False)
    print(T.round(4).to_string())
    x = d[(d.level == 0.99) & (d.method != "known")]
    print(x.assign(beyond=pd.cut(x.beyond, [-1, 0, 0.5, 1, 9])).groupby(["scenario", "beyond", "method"], observed=True).extra.agg(["size", "median", "max"]).round(2).to_string())


def mission():
    """Fleets with and without a stress common to the items of a mission, for the model
    with and without that effect. The saving is the one that the joint law of each model
    promises, next to the saving that its joint plan gives and that of the true law."""
    d = read("mission")
    d["ok"] = (d.cover >= d.level).astype(float)
    keys, one = ["scenario", "level", "method"], ["scenario", "rep", "ship", "mission", "level"]
    known = d[d.method == "known"].set_index(one).cost.replace(0, np.nan)
    d["extra"] = d.cost / known.reindex(pd.MultiIndex.from_frame(d[one])).to_numpy()
    T = table(d, keys, "rep", ["cover", "ok", "extra", "cost", "nominal"]).merge(middle(d, keys, "rep", "extra"), on=keys)
    T.to_csv(os.path.join(OUT, "summary_mission.csv"), index=False)
    print(T[T.level == 0.99][["scenario", "method", "cover", "cover_lo", "cover_hi", "nominal", "extra_med", "cost"]].round(4).to_string())
    E = equal_cover(d[d.method.isin(["full", "mission", "known"])], "mission")
    E.to_csv(os.path.join(OUT, "summary_mission_equal_cover.csv"), index=False)
    print(E.round(4).to_string())
    c = d.pivot_table(index=one, columns="method", values="cost")
    S = pd.DataFrame({k: 1 - c[m + "_joint"] / c[m] for k, m in (("without", "full"), ("with_effect", "mission"), ("true", "known"))}).dropna()
    # one value per fleet: the saving promised by each model next to that of the true law
    F = S.groupby(level=["scenario", "level", "rep"]).mean().reset_index()
    F.to_csv(os.path.join(OUT, "summary_mission_saving.csv"), index=False)
    print(F.groupby(["scenario", "level"])[["without", "with_effect", "true"]].agg(["mean", "std", "min", "max"]).round(4).T.to_string())
    print(F.groupby(["scenario", "level"])[["with_effect", "true"]].corr().round(2).to_string())


def records():
    d = read("records")
    d["ok"] = (d.cover >= d.level).astype(float)
    p = d[d.scenario == "none"].set_index(["rep", "ship", "mission", "level"])
    k = pd.MultiIndex.from_frame(d[["rep", "ship", "mission", "level"]])
    d["d_cover"], d["d_cost"] = d.cover - p.cover.reindex(k).to_numpy(), d.cost / p.cost.reindex(k).to_numpy() - 1
    T = table(d, ["scenario", "level"], "rep", ["cover", "ok", "d_cover", "d_cost"])
    T.to_csv(os.path.join(OUT, "summary_records.csv"), index=False)
    print(T.round(4).to_string())


def many_hits(hit, chance):
    """Chance of at least sum(hit) successes in independent trials with these probabilities."""
    pmf = np.ones(1)
    for q in np.minimum(chance, 1.0):
        pmf = np.convolve(pmf, [1 - q, q])
    return float(pmf[int(np.sum(hit)):].sum())


def block_tests(chance=0.009, clusters=9, reps=20000):
    """Rejections at 5 % of the two tests of `drives` when every plan keeps a cover of 1 - chance."""
    rng, rows = np.random.default_rng(1), []
    for blocks in (16, 32):
        for together in (False, True):
            m = np.broadcast_to(rng.random((reps, blocks, 1 if together else clusters)) < chance, (reps, blocks, clusters))
            e = (m - chance).sum(axis=2)
            sd = e.std(axis=1, ddof=1)
            stat = np.where(sd > 0, e.mean(axis=1) / np.where(sd > 0, sd, 1.0) * math.sqrt(blocks), -np.inf)
            p = np.array([many_hits([1] * k, np.full(blocks, clusters * chance)) for k in range(blocks + 1)])
            rows.append(dict(blocks=blocks, together=together, t_test=(student.sf(stat, blocks - 1) < 0.05).mean(), count=(p[m.any(axis=2).sum(axis=1)] < 0.05).mean()))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "summary_drives_tests.csv"), index=False)
    print(T)


def drives():
    block_tests()
    rows, cal = [], []
    for f in sorted(glob.glob(os.path.join(RAW, "drives_*_0of1.csv.gz"))):
        _, group, days = os.path.basename(f).split("_")[:3]
        d = pd.concat([pd.read_csv(f), pd.read_csv(f.replace("_0of1", "_recent"))], ignore_index=True)
        # failures of models that arrived after day one, against which nothing was planned
        d["covered_late"] = d.covered * (d.late == 0)
        d["gap"] = d.covered - d.nominal
        full = d[d.method == "full"].set_index(["level", "block", "cluster"])
        k = pd.MultiIndex.from_frame(d[["level", "block", "cluster"]])
        for c in ("covered", "units", "log_score"):
            d["d_" + c] = d[c] - full[c].reindex(k).to_numpy()
        for (level, method), g in d.groupby(["level", "method"], sort=False):
            miss = g[g.covered == 0]
            # If the laws are right, misses minus the chance that the plan admits have mean
            # zero given the past, whatever the dependence between clusters: a t test on
            # the block totals
            e = (g.nominal - g.covered).groupby(g.block).sum()
            stat = e.mean() / (e.std() / math.sqrt(len(e))) if e.std() else np.nan
            # blocks with any miss: the chance of one is at most the sum of the chances that
            # the plans admit, also whatever the dependence between clusters
            hit, most = (g.covered == 0).groupby(g.block).any(), (1 - g.nominal).groupby(g.block).sum()
            rows.append(dict(level=level, method=method, group=group, days=int(days[:-1]), n=len(g), groups=g.block.nunique(), misses=len(miss),
                             close=int((miss.short <= 2).sum()), worst_cluster=int(miss.groupby("cluster").size().max()) if len(miss) else 0,
                             worst_block=int(miss.groupby("block").size().max()) if len(miss) else 0, clusters_hit=miss.cluster.nunique(),
                             t_stat=stat, p_value=float(student.sf(stat, len(e) - 1)), blocks_hit=int(hit.sum()), blocks_most=float(most.sum()),
                             p_blocks=many_hits(hit, most), tested=int(g.failures.sum()), late=int(g.late.sum()),
                             **two_way(g, "block", "cluster", ["covered", "covered_late", "nominal", "gap", "units", "short", "log_score",
                                                               "d_covered", "d_units", "d_log_score"])))
        m = pd.read_csv(f.replace(".csv.gz", "_marginals.csv.gz"))
        m["group"], m["days"] = group, int(days[:-1])
        cal.append(m)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "summary_drives.csv"), index=False)
    for (g, k), t in T.groupby(["group", "days"]):
        print(g, k, "clusters x blocks", t.n.iloc[0], "blocks", t.groups.iloc[0])
        for c in ("covered", "units"):
            print(c)
            print(t.pivot(index="method", columns="level", values=c).round(3).to_string())
        print(t[t.level == 0.99][["method", "misses", "t_stat", "p_value", "blocks_hit", "blocks_most", "p_blocks", "clusters_hit", "close", "worst_cluster", "worst_block", "covered", "covered_lo", "covered_hi", "covered_late", "nominal", "units",
                                  "d_covered_lo", "d_covered_hi", "log_score", "d_log_score", "d_log_score_lo", "d_log_score_hi"]].round(4).to_string())
    m = pd.concat(cal)
    # failures beyond the predicted 99.9 % point, which a calibrated law allows in 0.1 % at most
    H = m.assign(beyond=(m.lo >= 0.999).astype(int)).groupby(["group", "days", "method"]).beyond.agg(["sum", "size"]).reset_index()
    H.to_csv(os.path.join(OUT, "summary_drives_tail.csv"), index=False)
    print(H.to_string())
    # randomised-PIT histogram, computed without randomising (Czado et al. 2009)
    u = np.linspace(0, 1, 11)
    out = []
    for (g, k, meth), x in m.groupby(["group", "days", "method"]):
        lo, hi = x.lo.to_numpy()[:, None], x.hi.to_numpy()[:, None]
        F = np.clip((u[None, :] - lo) / np.maximum(hi - lo, 1e-15), 0, 1).mean(axis=0)
        for a, b, v in zip(u[:-1], u[1:], np.diff(F)):
            out.append(dict(group=g, days=k, method=meth, lo=a, hi=b, density=10 * v, n=len(x)))
    P = pd.DataFrame(out)
    P.to_csv(os.path.join(OUT, "summary_drives_pit.csv"), index=False)
    print(P.pivot_table(index=["group", "days", "method"], columns="lo", values="density").round(2).to_string())


def cost_of(x, target):
    """Mean cost at which the plans of `x`, made for several levels, attain the mean cover `target`."""
    g = x.groupby("level").agg(cost=("cost", "mean"), covered=("covered", "sum"), n=("n", "sum")).sort_index()
    miss = np.minimum.accumulate(np.log(np.maximum(1 - g.covered / g.n, 1e-6)).to_numpy())
    want = math.log(1 - target)
    return np.nan if not miss[-1] < want < miss[0] else float(np.interp(-want, -miss, g.cost.to_numpy()))


def equal_cover_interval(d, ref, target, reps=1000, seed=1):
    """Extra cost of every method at the mean cover of the plans of `ref` for `target`, with
    machines and periods resampled as in two_way."""
    levels = sorted(d.level.unique())
    x = d.pivot_table(index=["machine", "block"], columns=["method", "level"], values=["covered", "cost"])
    ia, ib = (pd.factorize(x.index.get_level_values(k))[0] for k in ("block", "machine"))
    rng = np.random.default_rng(seed)
    count = lambda n: rng.multinomial(n, np.full(n, 1 / n), reps)
    w = count(ia.max() + 1)[:, ia] * count(ib.max() + 1)[:, ib]
    w = np.vstack([np.ones(len(x)), w])
    w = w / w.sum(axis=1, keepdims=True)
    curve = {}
    for m in d.method.unique():
        miss = np.log(np.maximum(1 - w @ x["covered"][m][levels].to_numpy(), 1e-6))
        curve[m] = -np.minimum.accumulate(miss, axis=1), w @ x["cost"][m][levels].to_numpy()
    k, out = levels.index(target), {}

    def price(m):
        """Cost of the first plans of `m`, by level, with the cover of the reference."""
        new = [np.r_[True, np.diff(a) > 0] for a in curve[m][0]]
        return np.array([np.interp(t, a[i], c[i], left=np.nan, right=np.nan) for t, a, c, i in zip(curve[ref][0][:, k], *curve[m], new)])

    paid = price(ref)
    for m in curve:
        r = price(m) / paid - 1
        ok = np.isfinite(r[1:]).mean() > 0.99
        out[m] = (r[0], *(np.nanquantile(r[1:], q) if ok else np.nan for q in (0.025, 0.975)))
    return out


def machines():
    fwd, fleet, pairs, equal, value, theory, rule, more = [], [], [], [], [], [], [], []
    shown = (0.8, 0.9, 0.95, 0.99)
    for days in (84, 28):
        name = lambda part: os.path.join(RAW, f"machines_{part}_{days}d")
        d = pd.read_csv(name("forward") + ".csv.gz")
        full = d[d.method == "full"].set_index(["fleet", "asset", "block", "level"])
        k = pd.MultiIndex.from_frame(d[["fleet", "asset", "block", "level"]])
        for c in ("covered", "cost", "log_score"):
            d["d_" + c] = d[c] - full[c].reindex(k).to_numpy()
        d["gap"], d["machine"] = d.covered - d.nominal, d.fleet + d.asset
        # what each method pays for the cover of the integrated plan
        same = {l: equal_cover_interval(d, "full", l) for l in shown}
        for (level, method), g in d[d.level.isin(shown)].groupby(["level", "method"], sort=False):
            e = same[level][method]
            fwd.append(dict(days=days, level=level, method=method, n=len(g), machines=g.machine.nunique(), periods=g.block.nunique(), record=g.record.mean(),
                            misses=int((g.covered == 0).sum()), same_cover=e[0], same_cover_lo=e[1], same_cover_hi=e[2],
                            together=g.short.sum() / max(1, (g.covered == 0).sum()),
                            **two_way(g, "block", "machine", ["covered", "nominal", "gap", "cost", "units", "log_score", "d_covered", "d_cost", "d_log_score"])))
        # the shortest window against the longest, and the joint plan against its own model
        for ref, m in (("last 12", "last 2"), ("last 12", "full"), ("shared", "joint"), ("yearly", "joint"), ("full", "yearly")):
            e = {l: equal_cover_interval(d[d.method.isin((ref, m))], ref, l)[m] for l in (0.95, 0.99)}
            more += [dict(days=days, test="against " + ref, level=l, method=m, same_cover=v[0], same_cover_lo=v[1], same_cover_hi=v[2]) for l, v in e.items()]
        for (f, level, method), g in d[d.level.isin((0.95, 0.99)) & d.method.isin(("full", "part", "shared", "joint"))].groupby(["fleet", "level", "method"]):
            fleet.append(dict(days=days, fleet=f, level=level, method=method, n=len(g), cost=g.cost.mean(), misses=int((g.covered == 0).sum()), **two_way(g, "block", "machine", ["covered"])))
        # the same marginal laws, with and without their dependence
        x = d[d.method.isin(("shared", "joint")) & d.level.isin(shown)].pivot_table(index=["machine", "block", "level"], columns="method", values=["covered", "cost"])
        for level, g in x.groupby(level="level"):
            y = pd.DataFrame({"covered": g["covered", "joint"] - g["covered", "shared"], "cost": (g["cost", "shared"] - g["cost", "joint"]) / g["cost", "shared"].mean()}).reset_index()
            pairs.append(dict(days=days, level=level, more=int(-y.covered.sum()), **two_way(y, "block", "machine", ["covered", "cost"])))
        d, e = pd.read_csv(name("length") + ".csv.gz"), pd.read_csv(name("length") + "_fits.csv")
        for f, x in d.groupby("fleet"):
            ref = {t: cost_of(x[(x.full == 1) & (x.method == "alone")], t) for t in shown}
            for (whole, T, m), g in x.groupby(["full", "T", "method"]):
                for t, r in ref.items():
                    equal.append(dict(days=days, fleet=f, full=whole, T=T, method=m, target=t, cost=cost_of(g, t) / r - 1))
            for level in shown:
                z = x[(x.full == 1) & (x.level == level)].groupby("method").agg(cost=("cost", "mean"), covered=("covered", "sum"), n=("n", "sum"))
                z["covered"] /= z.n
                for m, r in (("joint", "shared"), ("joint", "alone"), ("shared", "alone"), ("counts joint", "counts")):
                    value.append(dict(days=days, fleet=f, level=level, method=m, against=r, saving=1 - z.cost[m] / z.cost[r], cover=z.covered[m], cover_against=z.covered[r]))
                g = x[(x.full == 1) & (x.method == "alone") & (x.level == level)]
                a, s = (e[(e.fleet == f) & (e.full == 1) & (e.model == m)] for m in ("alone", "shared"))
                miss, spent, own = 1 - g.covered.sum() / g.n.sum(), g.short.sum() / g.n.sum(), a[f"cost_{level}_own"]
                known = {c.replace(f"cost_{level}_", "cost_"): a[c] for c in e if c.startswith(f"cost_{level}_")}
                t = dict(days=days, fleet=f, level=level, periods=int(g["T"].iloc[0] + g.n.iloc[0]), mean=a["mean"].mean(), miss=miss,
                         miss_apart=1 - g.apart.mean(), theta=spent / miss, theta_apart=spent / (1 - g.apart.mean()),
                         theta_model=s[f"theta_{level}"].mean(), theta_model_apart=s[f"apart_{level}"].mean(), load=a[f"load_{level}"].mean(), simple=a[f"simple_{level}"].mean(),
                         **{c: v.mean() for c, v in known.items()}, **{c + "_rel": ((1 + v) / (1 + own) - 1).mean() for c, v in known.items()})
                t["star_count"], t["star"] = (t["load"] / max(t[q] / t[q + "_apart"] - 1, 1e-12) for q in ("theta", "theta_model"))
                theory.append(t)
                # the same quantities from the short records alone
                a, s = (e[(e.fleet == f) & (e.full == 0) & (e.model == m)].set_index(["T", "split", "repeat"]) for m in ("alone", "shared"))
                apart = a[f"short_{level}"] / a[f"missed_{level}"].clip(lower=1) - a[f"short_{level}"] / (a.index.get_level_values("T") * (1 - a[f"alone_{level}"])).clip(lower=1e-12)
                y = pd.DataFrame(dict(missed=a[f"missed_{level}"], none=apart < 1e-9, star=a[f"guess_{level}"] / (s[f"theta_{level}"] / s[f"apart_{level}"] - 1).clip(lower=1e-12)))
                for T, q in y.groupby(level="T"):
                    rule.append(dict(days=days, fleet=f, level=level, T=T, records=len(q), missed=q.missed.mean(), none=q.none.mean(), star=q.star.median(),
                                     star_lo=q.star.quantile(0.1), star_hi=q.star.quantile(0.9), long=t["star"], same=((T > q.star) == (T > t["star"])).mean()))
    d = pd.read_csv(os.path.join(RAW, "machines_forward_84d_silences.csv.gz"))
    d["machine"] = d.fleet + d.asset
    same = {l: equal_cover_interval(d, "full", l) for l in (0.95, 0.99)}
    for (level, method), g in d[d.level.isin(same)].groupby(["level", "method"], sort=False):
        e = same[level][method]
        more.append(dict(days=84, test="silences kept", level=level, method=method, n=len(g), same_cover=e[0], same_cover_lo=e[1], same_cover_hi=e[2], **two_way(g, "block", "machine", ["covered"])))
    d = pd.read_csv(os.path.join(RAW, "machines_checks_84d.csv.gz"))
    checks = []
    for (check, level, f), x in d.groupby(["check", "level", "fleet"], sort=False):
        z = x.groupby("method").agg(cost=("cost", "sum"), covered=("covered", "sum"), short=("short", "sum"), n=("n", "sum"))
        g = x[x.method == "alone"]
        miss = 1 - z.covered / z.n
        checks.append(dict(check=check, level=level, fleet=f, covered=1 - miss["alone"], theta=z.short["alone"] / z.n["alone"] / miss["alone"],
                           theta_apart=z.short["alone"] / z.n["alone"] / np.average(1 - g.apart, weights=g.n), saving=1 - z.cost["joint"] / z.cost["shared"],
                           shared=1 - miss["shared"], joint=1 - miss["joint"]))
    for part, rows in (("forward", fwd), ("fleets", fleet), ("pairs", pairs), ("equal", equal), ("value", value), ("theory", theory), ("rule", rule), ("checks", checks), ("more", more)):
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"summary_machines_{part}.csv"), index=False)
    F, P, E, V, T, R, C = map(pd.DataFrame, (fwd, pairs, equal, value, theory, rule, checks))
    print(F.drop(columns=[c for c in F if c.startswith("d_") or c.endswith("score")]).round(4).to_string())
    print(pd.DataFrame(fleet).pivot_table(index=["days", "level", "fleet"], columns="method", values="covered").round(3).to_string())
    print(P.round(4).to_string())
    print(pd.DataFrame(more).round(4).to_string())
    print(E.pivot_table(index=["days", "target", "method"], columns=["full", "T"], values="cost").round(3).to_string())
    print(V.groupby(["days", "level", "method", "against"])[["saving", "cover", "cover_against"]].agg(["mean", "sem"]).round(4).to_string())
    print(T.round(3).to_string())
    print(R.groupby(["days", "level", "T"])[["missed", "none", "star", "star_lo", "star_hi", "long", "same"]].mean().round(2).to_string())
    C["excess"] = C.theta / C.theta_apart - 1
    print(C.groupby(["level", "check"], sort=False)[["covered", "theta", "theta_apart", "excess", "saving", "shared", "joint"]].mean().round(4).to_string())


def coincidence(lam, phi, f, plan):
    """theta of a plan, and its value for independent demands, when an effect common to all the
    items takes a fraction f of ln(1 + 1/phi), the variance of the log of the multipliers. The
    effect is lognormal and the rest of the multiplier gamma, as in the model of the paper."""
    x, w = np.polynomial.hermite_e.hermegauss(61)
    var, w = math.log1p(1 / phi), w / w.sum()
    own, sd = 1 / math.expm1((1 - f) * var), math.sqrt(f * var)
    F = nbinom.cdf(plan, own, own / (own + lam * np.exp(sd * x[:, None] - sd ** 2 / 2)))
    q = 1 - w @ F
    return q.sum() / (1 - w @ F.prod(1)), q.sum() / (1 - (1 - q).prod())


def assumed():
    """Break-even record of the mining fleets for an assumed shared fraction, from the mean
    demands and the dispersion of the model without a common effect."""
    from record_check import fleets as kits                 # imports the planner
    from jointspares import break_even as formula, fitted_load, negative_binomial, robust_plan
    rows = []
    for fleet, lam, cost, phi in kits():
        laws = [negative_binomial(l, phi) for l in lam]
        for level in (0.95, 0.99):
            s = np.asarray(robust_plan(laws, cost, level).plan)
            load = fitted_load(lam, phi, s)
            for f in (0.25, 0.5):
                theta, apart = coincidence(np.asarray(lam), phi, f, s)
                rows.append(dict(fleet=fleet, level=level, f=f, phi=phi, load=load, theta=theta, apart=apart, star=formula(load, theta, apart), single=(s == 1).mean()))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "summary_machines_assumed.csv"), index=False)
    print(d.pivot_table(index=["level", "fleet"], columns="f", values="star").round(-1).to_string())


def stores():
    """One store for each mining fleet (stores.py): cover and cost forward in time and in random
    halves, and the terms of the break-even record."""
    fwd, equal, value, theory, years = [], [], [], [], []
    for days in (28, 84):
        name = lambda part: os.path.join(RAW, f"stores_{part}_{days}d")
        # cover of the random halves in the first three years and later, and cost of the plans
        cost = pd.concat([pd.read_csv(name(part) + ".csv.gz").query("full == 1") for part in ("halves", "years")]).groupby(["level", "fleet", "method"]).cost.mean()
        for part in ("halves", "late", "years"):
            d = pd.read_csv(name(part) + "_dates.csv.gz")
            d["met"], d["early"] = d.short == 0, d.block < 3 * 364 // days
            for (level, f, m), g in d.groupby(["level", "fleet", "method"]):
                years.append(dict(days=days, level=level, fleet=f, method=m + ("_late" if part == "late" else ""), covered=g.met.mean(), nominal=g.nominal.mean(),
                                  covered_early=g.met[g.early].mean(), covered_later=g.met[~g.early].mean(),
                                  cost=np.nan if part == "late" else cost[level, f, m] / cost[level, f, "alone"] - 1))
        d = pd.read_csv(name("forward") + ".csv.gz")
        d["machine"], d["gap"] = d.fleet, d.covered - d.nominal
        for level in (0.95, 0.99):
            same = {r: equal_cover_interval(d[d.method.isin(m)], r, level) for r, m in (("alone", list(d.method.unique())), ("shared", ["shared", "joint"]))}
            for method, g in d[d.level == level].groupby("method"):
                e = same["alone"][method]
                own = same["shared"][method] if method == "joint" else (np.nan,) * 3
                fwd.append(dict(days=days, level=level, method=method, n=len(g), record=g.record.mean(), misses=int((g.covered == 0).sum()), short=int(g.short.sum()),
                                same_cover=e[0], same_cover_lo=e[1], same_cover_hi=e[2], own=own[0], own_lo=own[1], own_hi=own[2], **two_way(g, "block", "machine", ["covered", "nominal", "gap", "cost"])))
        d, e = pd.read_csv(name("halves") + ".csv.gz"), pd.read_csv(name("halves") + "_fits.csv")
        for f, x in d.groupby("fleet"):
            for t in (0.9, 0.95, 0.99):
                r = cost_of(x[(x.full == 1) & (x.method == "alone")], t)
                equal += [dict(days=days, fleet=f, full=w, T=T, method=m, target=t, cost=cost_of(g, t) / r - 1) for (w, T, m), g in x.groupby(["full", "T", "method"])]
            for level in (0.95, 0.99):
                z = x[(x.full == 1) & (x.level == level)].groupby("method").agg(cost=("cost", "mean"), covered=("covered", "sum"), n=("n", "sum"))
                z["covered"] /= z.n
                value += [dict(days=days, fleet=f, level=level, method=m, against=r, saving=1 - z.cost[m] / z.cost[r], cover=z.covered[m], cover_against=z.covered[r])
                          for m, r in (("joint", "shared"), ("joint", "alone"))]
                g = x[(x.full == 1) & (x.method == "alone") & (x.level == level)]
                a, s = (e[(e.fleet == f) & (e.model == m)] for m in ("alone", "shared"))
                miss, spent, apart = 1 - g.covered.sum() / g.n.sum(), g.short.sum() / g.n.sum(), 1 - np.average(g.apart, weights=g.n)
                t = dict(days=days, fleet=f, level=level, periods=int(g["T"].iloc[0] + g.n.iloc[0]), machines=a.machines.iloc[0], mean=a[f"mean_{level}"].mean(), phi=a.phi.mean(), miss=miss, theta=spent / miss,
                         theta_apart=spent / apart, theta_model=s[f"theta_{level}"].mean(), theta_model_apart=s[f"apart_{level}"].mean(), load=a[f"load_{level}"].mean(),
                         **{c.replace(f"_{level}", ""): ((1 + a[c]) / (1 + a[f"cost_{level}_own"]) - 1).mean() for c in e if c.startswith(f"cost_{level}_")})
                theory.append(dict(t, star=t["load"] / (t["theta_model"] / t["theta_model_apart"] - 1), star_count=t["load"] / max(t["theta"] / t["theta_apart"] - 1, 1e-12)))
    for part, rows in (("forward", fwd), ("equal", equal), ("value", value), ("theory", theory), ("years", years)):
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"summary_stores_{part}.csv"), index=False)
        rows = pd.DataFrame(rows)
        if part == "equal":
            rows = rows.pivot_table(index=["days", "target", "method"], columns=["full", "T"], values="cost")
        print(rows.round(3).to_string())


def break_even():
    """Record at which exact marginals save as much as a known dependence: `even`, from the
    simulated records of record_check.py, with the cover measured under that dependence;
    `even_apart`, the same with the cover that the plans would have if the items of the period
    planned were independent; `line`, from the costs predicted for the same lengths;
    `star`, the formula, and `star_simple`, the formula with the simple load. For
    each problem, and for the means of each combination of spread, mean demand, target and shared
    fraction. Kind `rates`: lognormal multipliers of known spread; kind `model`: gamma multipliers,
    and a hierarchical model that estimates their shape too."""
    key = ["P", "sigma", "lam", "level", "rep"]
    r = pd.read_csv(os.path.join(OUT, "dependence_rates.csv"))
    r = r[r.kind == "matched"][key + ["load", "independent"]]
    kinds = dict(rates=("record_check", pd.read_csv(os.path.join(OUT, "dependence_matched.csv")).merge(r, on=key, validate="many_to_one")),
                 model=("record_model", pd.read_csv(os.path.join(OUT, "dependence_gamma.csv"))))

    def where(cost, T, save):
        cost = np.minimum.accumulate(cost)
        if save >= cost[0]:
            return 0.0
        return float(np.exp(np.interp(-math.log(save), -np.log(np.maximum(cost, 1e-12)), np.log(T)))) if save > max(cost[-1], 0) else np.inf

    each, means = [], []
    for kind, (name, c) in kinds.items():
        t = pd.read_csv(os.path.join(OUT, name + ".csv"))
        t = t[t.kind == "matched"]
        c = c.merge(t.drop_duplicates(key)[key + ["load_move"]], on=key, validate="many_to_one")
        shares = {0.25: "know_25", 0.5: "know_50", 1.0: "know_100"}
        t = t.pivot(index=key, columns="T", values=["know", "theory_move", *shares.values()])
        T = np.array(sorted(t["know"].columns), float)
        # against the independence plan, theta counts relative to its value under independence
        m = c.assign(kind=kind, save=1 - c.plan / c.robust, excess=c.theta / c.independent - 1).merge(t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1), left_on=key, right_index=True, validate="many_to_one")
        cols = {a: [f"{a}_{int(n)}" for n in T] for a in ("know", "theory_move")}
        cols["here"] = [f"here_{int(n)}" for n in T]
        m = m.assign(**{f"here_{int(n)}": np.select([m.f == f for f in shares], [m[f"{k}_{int(n)}"] for k in shares.values()], np.nan) for n in T})
        assert m[cols["here"]].notna().all().all()
        g = m.groupby(["kind", "sigma", "lam", "level", "f"])[["save", "excess", "load", "load_move"] + sum(cols.values(), [])].mean().reset_index()
        g["n"] = len(m) // len(g)
        for x, out in ((m, each), (g, means)):
            x["even"], x["even_apart"], x["line"] = ([where(k, T, v) for k, v in zip(x[cols[a]].to_numpy(), x.save)] for a in ("here", "know", "theory_move"))
            for a, load in (("star", x.load_move), ("star_simple", x.load)):
                x[a] = np.where(x.excess > 1e-12, load / x.excess.clip(lower=1e-12), np.inf)
            out.append(x.drop(columns=sum(cols.values(), [])))
    d = pd.concat(means)
    d.to_csv(os.path.join(OUT, "summary_break_even.csv"), index=False)
    each = pd.concat(each)[["kind"] + key + ["f", "save", "even", "even_apart", "line", "star", "star_simple", "load", "load_move", "excess"]]
    each.to_csv(os.path.join(OUT, "summary_break_even_each.csv"), index=False)
    for name, e in (("means", d), ("each", each)):
        for (kind, level), x in list(e.groupby(["kind", "level"])) + [((k, "both"), v) for k, v in e.groupby("kind")]:
            y = x[x.star.between(T[0], T[-1])]
            print(name, kind, level, "within 2, cover if independent", (y.even_apart / y.star).between(0.5, 2).sum(), "under the dependence", (y.even / y.star).between(0.5, 2).sum(), "of", len(y))
            for by in ("even", "star"):
                y = x[x[by].between(T[0], T[-1])]
                q = y.even / y.star
                print(name, kind, level, "chosen by", by, len(x), len(y), "median", round(q.median(), 2), "within 2", round(q.between(0.5, 2).mean(), 2), "line", round((y.line / y.star).median(), 2),
                      "by f", q.groupby(y.f).median().round(2).to_dict())


def estimation():
    f = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(RAW, "estimation_fits_*.csv.gz")))], ignore_index=True)
    if "error" in f:
        print("errors", f.error.notna().sum(), f[f.error.notna()].groupby(["mean", "S", "M"]).size().to_dict())
        f = f[f.error.isna()]
    for k in ("ml", "full"):
        f[f"sde_{k}"], f[f"fe_{k}"] = f[f"sd_{k}"] - f.sd_true, f[f"f_{k}"] - f.f_true
    f["sd_in"] = ((f.sd_lo <= f.sd_true) & (f.sd_true <= f.sd_hi)).astype(float)
    f["f_in"] = ((f.f_lo <= f.f_true) & (f.f_true <= f.f_hi)).astype(float)
    f["f_wide"] = f.f_hi - f.f_lo
    rms = lambda x: math.sqrt(np.mean(x ** 2))
    T = f.groupby(["mean", "S", "M", "truth"]).agg(
        reps=("rep", "size"), failures=("failures", "mean"), sd_true=("sd_true", "first"), f_true=("f_true", "first"),
        sd_bias_ml=("sde_ml", "mean"), sd_rmse_ml=("sde_ml", rms), sd_bias_full=("sde_full", "mean"), sd_rmse_full=("sde_full", rms),
        f_rmse_ml=("fe_ml", rms), f_rmse_full=("fe_full", rms), sd_cover=("sd_in", "mean"), f_cover=("f_in", "mean"),
        f_width=("f_wide", "mean"),
        reject_ship=("p_ship", lambda x: np.mean(x < 0.05)), reject_ref=("p_ref", lambda x: np.mean(x < 0.05)),
        zero_ship=("tau_ml", lambda x: np.mean(x < 0.01)), zero_ref=("omega_ml", lambda x: np.mean(x < 0.01)),
        ess_min=("ess", "min"), grad_max=("grad_full", "max")).reset_index()
    T.to_csv(os.path.join(OUT, "summary_estimation.csv"), index=False)
    print(T.round(3).to_string())
    d = pd.concat([pd.read_csv(x) for x in sorted(glob.glob(os.path.join(RAW, "estimation_plans_*.csv.gz")))], ignore_index=True)
    d["ok"] = (d.cover >= d.level).astype(float)
    kn = d[d.method == "known"].set_index(["mean", "S", "M", "truth", "rep", "level"]).units
    d["extra"] = d.units / kn.reindex(pd.MultiIndex.from_frame(d[["mean", "S", "M", "truth", "rep", "level"]])).to_numpy()
    d["id"] = d.truth + d.rep.astype(str)
    keys = ["mean", "level", "S", "M", "method"]
    P = table(d, keys, "id", ["cover", "ok", "extra"]).merge(middle(d, keys, "id", "extra"), on=keys)
    P.to_csv(os.path.join(OUT, "summary_estimation_plans.csv"), index=False)
    print(P[P.level == 0.99].pivot_table(index=["mean", "S", "M"], columns="method", values=["cover", "ok", "extra_med", "extra_p95"]).round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()
