"""
Numbers and tables of the paper, taken from data/v3.

    python paper_numbers.py [--out DIR]

Writes numbers.tex (one macro per number quoted in the text) and the bodies of the
tables. Nothing in the manuscript that comes from a computation is typed by hand.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom
from scipy.stats import t as student

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from jointspares.budget import break_even, together  # noqa: E402
from jointspares.laws import trapezoid_error  # noqa: E402
from machines import MIN_ORDERS, load  # noqa: E402
from dependence_value import FRESH  # noqa: E402

V3 = os.path.join(HERE, "..", "data", "v3")
N, TABLES = {}, {}


WORDS = "zero one two three four five six seven eight nine".split() + [str(i) for i in range(10, 100)]


def pct(x, d=1):
    """Share as a percentage; only an exact 1 is printed as 100."""
    s = f"{100 * x:.{d}f}"
    if x < 1 and float(s) >= 100:
        s = f"{100 - 10.0 ** -d:.{d}f}"
    return s.rstrip("0").rstrip(".") if d > 2 else s


def num(x, d=0):
    s = f"{x:,.{d}f}".replace(",", r"\,")
    return s.replace("-", r"\textminus ") if s.startswith("-") else s


def ci(r, c, d=1, scale=100.0):
    return f"{scale * r[c + '_lo']:.{d}f}--{scale * r[c + '_hi']:.{d}f}"


def signed(x, d=1):
    sign = "" if round(x, d) == 0 else "+" if x > 0 else r"\textminus "
    return sign + f"{abs(x):.{d}f}"


def read(name):
    return pd.read_csv(os.path.join(V3, name))


def between(lo, hi, d=1):
    return f"{lo:.{d}f}--{hi:.{d}f}" if lo > 0 else f"{signed(lo, d)} to {signed(hi, d)}"


def t_interval(x):
    """95% interval of the mean, each value one replicate; those missing do not count."""
    x = x[np.isfinite(x)]
    h = student.ppf(0.975, len(x) - 1) * x.std() / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def fresh(t):
    """The unequal problems that had no part in the choice of the load."""
    return t[(t.kind == "matched") & (t.rep >= FRESH)] if "kind" in t else t[t.rep >= FRESH]


def crossing(t, save, col="know"):
    """Periods on record at which the mean of `col` over the problems equals `save` (0 or inf
    outside the lengths simulated)."""
    m = t.groupby("T")[col].mean().cummin()
    if save >= m.iloc[0] or save <= m.iloc[-1]:
        return 0 if save >= m.iloc[0] else np.inf
    return np.exp(np.interp(-np.log(save), -np.log(m.to_numpy()), np.log(m.index.to_numpy(float))))


def mean_se(t, col="know", d=1):
    """Mean over the problems in %, with the error of the simulation in brackets."""
    se = t[col.replace("know", "know_se")]
    return f"{100 * t[col].mean():.{d}f} ({100 * np.sqrt((se ** 2).sum()) / len(t):.{d}f})"


def theory():
    L = json.load(open(os.path.join(V3, "limits.json")))
    for k, g in zip("ABCD", (0.95, 0.975, 0.99, 0.999)):
        N["floor" + k] = f"{100 * (1 + np.log(g)):.{4 if g == 0.999 else 2}f}"
    for g, k in ((0.95, "Low"), (0.99, ""), (0.999, "High")):
        for r, w in ((0.02, "Weak"), (0.4, "Strong")):
            N["lw" + w + k] = f"{next(x['ratio'] for x in L['weak'] if x['level'] == g and x['rho'] == r):.3f}"
    N["floorNN"] = f"{100 * (1 + np.log(0.99)):.2f}"
    # errors in the rates against ignorance of the dependence, on the ship
    r, c = read("dependence_rates.csv"), read("ship_case.csv")
    s = read("record_check.csv")
    s = s[s.kind == "ship"].pivot(index="level", columns="T", values="know").add_prefix("know_").reset_index()
    t = r[(r.kind == "ship") & (r.days == 14) & (r.sigma == 0.6)].merge(c, on=["days", "sigma", "level"], suffixes=("", "_ship")).merge(s, on="level", validate="one_to_one").sort_values("level")
    assert len(t) == 4
    N["rtShipLo"], N["rtShipHi"], N["rtShipMost"] = (f"{100 * v:.1f}" for v in (t.know_50.min(), t.know_50.max(), t.know_500.max()))
    N["rtShipSave"] = f"{100 * (1 - t['cost_f0.5'] / t.cost).max():.1f}"
    rows = []
    for k, x in zip("ABCD", t.itertuples()):
        dep, rate = x.cover - x.worst, x.cover - x.cover_5
        save = 1 - t.set_index("level").loc[x.level, "cost_f0.5"] / x.cost
        N["rtRatio" + k] = f"{rate / dep:.0f}"
        rows.append(rf"{100 * x.level:g}\% & {np.format_float_positional(100 * dep, 2, fractional=False)} & {100 * rate:.3f} & {num(round(rate / dep))} & {100 * x.know_50:.1f} & {num(100 * x.know_500, 1)} & {100 * save:.1f}" + r"\\")
        if k == "C":
            N["rateLossFive"], N["depLoss"] = f"{100 * rate:.2f}", f"{100 * dep:.3f}"
    TABLES["tab_rates"] = "\n".join(rows)
    m, u = r[r.kind == "map"], fresh(r)
    N["rtN"] = num(len(m) + len(u))
    q = (r.cover - r.cover_5) / (r.cover - r.worst)
    assert q.min() > 3
    N["rtRatioMin"], N["rtRatioMinHigh"] = (f"{np.floor(q[r.level == g].min()):.0f}" for g in (0.95, 0.99))
    for k, g in (("", 0.99), ("Low", 0.95)):
        y, x = m[m.level == g], u[u.level == g]
        N["rtLoss" + k], N["rtWorst" + k] = f"{100 * (x.cover - x.cover_5).mean():.2f}", f"{100 * (x.cover - x.worst).mean():.{3 if g == 0.99 else 2}f}"
        N["rtUn" + k], N["rtUnLess" + k] = f"{100 * x.extra_5.mean():.1f}", f"{-100 * x.less_5.mean():.1f}"
        # rate error that takes as much cover as the worst dependence
        v = 100 * pd.concat([x, y]).even
        N["rtEven" + k], N["rtEven" + k + "Max"] = f"{v.mean():.1g}", f"{v.max():.1g}"
    a, b = L["pooled"][0], L["pooled"][-1]
    N["poolS"], N["poolSB"] = str(a["stock"]), str(b["stock_needed"])
    N["poolCovA"], N["poolCovB"] = pct(a["cover"]), pct(b["cover"])
    N["poolShortA"], N["poolShortB"] = f"{a['shortage']:.2f}", f"{b['shortage']:.2f}"


def record_costs():
    """What it costs to plan from a record: simulated and predicted, for a planner who knows the
    dispersion (rk) and for one who fits the hierarchical model (rm)."""
    r, m = (fresh(read(f"record_{k}.csv")) for k in ("check", "model"))
    two = dict(rk=(r, fresh(read("dependence_matched.csv"))), rm=(m, fresh(read("dependence_gamma.csv"))))
    where = {100 * g: [x[x.level == g] for x in (r, m)] for g in (0.99, 0.95)}
    assert r.groupby("level").size().nunique() == 1 and len(r) == len(m)
    N["rkN"], N["rkSim"] = num(len(r) // r["T"].nunique()), num(r.records.sum())
    N["rkRecordsLo"], N["rkRecordsHi"] = str(r.records.min()), str(r.records.max())
    N["rmFailed"], N["rmSim"] = num(m.failed.sum()), num(m.records.sum() + m.failed.sum())
    assert m.failed.sum() == 0
    N["rkOut"] = str(int((r.inside == 0).sum() + (m.inside == 0).sum()))
    for w, (t, c) in two.items():
        c = c.assign(save=1 - c.plan / c.robust)
        for k, g in (("", 0.99), ("Low", 0.95)):
            x, z = t[t.level == g], c[c.level == g]
            for v, n in (("Quarter", 25), ("Fifty", 50), ("Hun", 100), ("FiveH", 500), ("Most", 2500)):
                y = x[x["T"] == n]
                N[w + v + k], N[w + "Theory" + v + k], N[w + "Known" + v + k] = (f"{100 * y[a].mean():.1f}" for a in ("know", "theory_move", "theory_known"))
                N[w + "Simple" + v + k] = f"{100 * y.theory.mean():.1f}"
                N[w + "Cover" + v + k] = f"{100 * y.cover.mean():.{2 if g == 0.99 else 1}f}"
                if w == "rk":
                    N["rkLose" + v + k] = f"{100 * y.lose.mean():.2g}"
            N[w + "Aim" + k] = f"{100 * x.aim.mean():.{2 if g == 0.99 else 1}f}"
            q = x.groupby("T")[["know", "theory_move"]].mean()
            q = q.know / q.theory_move
            N[w + "RatioLo" + k], N[w + "RatioHi" + k] = f"{q.min():.2f}", f"{q.max():.2f}"
            round2 = lambda e: num(float(f"{e:.2g}")) if 0 < e < np.inf else {0: "below 25", np.inf: "beyond 2500"}[e]
            for v, f in (("Quarter", 0.25), ("", 0.5), ("Full", 1.0)):
                s = z[z.f == f].save                       # the true cover is that of items with the same dependence
                N[w + "Even" + v + k] = round2(crossing(x, s.mean(), f"know_{100 * f:.0f}"))
                N[w + "Save" + v + k], N[w + "SaveMid" + v + k] = f"{100 * s.mean():.1f}", f"{100 * s.median():.1f}"
                for u, n in (("Fifty", 50), ("FiveH", 500)):
                    N[w + u + "With" + (v or "Half") + k] = f"{100 * x[x['T'] == n][f'know_{100 * f:.0f}'].mean():.1f}"
            for v, sg in (("Calm", 0.3), ("Mid", 0.6), ("Wide", 1.2)):
                N[w + "Even" + v + k] = round2(crossing(x[x.sigma == sg], z[(z.f == 0.5) & (z.sigma == sg)].save.mean(), "know_50"))
            # share of the risk allowed that both plans of each comparison spend
            N[w + "Spent" + k], N[w + "SpentAim" + k] = (f"{100 * (1 - v) / (1 - g):.0f}" for v in (z[z.f == 0.5].cover_plan.mean(), x.aim.mean()))
    for w, (t, _) in two.items():                          # the simple load against the load
        x = t.drop_duplicates(["P", "sigma", "lam", "level", "rep"])
        q = x.load / x.load_move
        k = dict(rk="ldRate", rm="ldFit")[w]
        N[k], N[k + "Lo"], N[k + "Hi"] = (f"{q.quantile(v):.2f}" for v in (0.5, 0.05, 0.95))
    TABLES["tab_prices"] = "\n".join(
        f"{num(n)} & " + " & ".join(f"{100 * y.theory_move.mean():.1f} & {mean_se(y)}" for w in where.values() for y in (x[x["T"] == n] for x in w)) + r"\\" for n in sorted(r["T"].unique()))
    rows = []
    for name, c in (("$P$", "P"), (r"$\sigma$", "sigma"), ("Demand", "lam")):
        for j, v in enumerate(sorted(r[c].unique())):
            g = [x[(x[c] == v) & (x["T"] == 100)] for w in where.values() for x in w]
            rows.append(f"{name if j == 0 else ''} & {v:g} & " + " & ".join(f"{100 * y.theory_move.mean():.1f} & {mean_se(y)}" for y in g) + r"\\" + (r"\addlinespace" if v == r[c].max() and c != "lam" else ""))
    TABLES["tab_pricewhere"] = "\n".join(rows)
    old, rows = [read(f"record_{k}_pilot.csv") for k in ("check", "model")], []
    assert (old[0].rep < FRESH).all() and (old[1].rep < FRESH).all()
    N["rkPilot"] = str(len(old[0]) // old[0]["T"].nunique())
    for name, sets in (("First draws", old), ("New draws", [x[(x.level == 0.99) & (x.P <= 25)] for x in (r, m)]), (r"New draws, $P\ge50$", [x[(x.level == 0.99) & (x.P >= 50)] for x in (r, m)])):
        for j, n in enumerate((25, 100, 500, 2500)):
            rows.append(f"{name if j == 0 else ''} & {num(n)} & " + " & ".join(" & ".join([f"{100 * y.know.mean():.2f}"] + [f"{100 * y[c].mean():.2f}" for c in ("theory_move", "theory", "theory_own")]) for y in (x[x["T"] == n] for x in sets)) + r"\\" + (r"\addlinespace" if n == 2500 and "50" not in name else ""))
    TABLES["tab_forms"] = "\n".join(rows)
    # records with dependent items too; the periods planned have that dependence in both cases
    key, pairs = ["P", "sigma", "lam", "level", "rep", "T"], {}
    for w, a, (t, c) in (("rk", "K", two["rk"]), ("rm", "E", two["rm"])):
        d = fresh(read(dict(rk="record_check_shared.csv", rm="record_model_shared.csv")[w]))
        x = d.merge(t[key + ["know_50", "know_se_50"]].rename(columns=dict(know_50="know_apart", know_se_50="know_se_apart")), on=key, validate="one_to_one")
        assert len(x) == len(d) and d.failed.sum() == 0
        x["more"], pairs[w] = x.know_50 - x.know_apart, x
        c = c[(c.f == 0.5) & c.rep.isin(x.rep.unique())]
        for k, g in (("", 0.99), ("Low", 0.95)):
            y, s = x[x.level == g], (1 - c.plan / c.robust)[c.level == g].mean()
            for v, n in (("Fifty", 50), ("Hun", 100), ("FiveH", 500)):
                N["rd" + a + v + k], N["rd" + a + "Apart" + v + k] = (f"{100 * y[y['T'] == n][q].mean():.1f}" for q in ("know_50", "know_apart"))
            N["rd" + a + "Even" + k], N["rd" + a + "EvenApart" + k] = (round2(crossing(y, s, q)) for q in ("know_50", "know_apart"))
    x = pd.concat([p.assign(w=w) for w, p in pairs.items()])
    N["rdN"], N["rdSim"] = num(len(x) // 6), num(x.records.sum())
    more = x.groupby(["w", "level", "T"]).more.mean()
    N["rdMoreFifty"], N["rdMoreRest"] = (f"{100 * v.max():.1f}" for v in (more.xs(50, level="T"), more[more.index.get_level_values("T") > 50]))
    TABLES["tab_dependent"] = "\n".join(
        f"{n} & " + " & ".join(f"{mean_se(y, 'know_apart', 2)} & {mean_se(y, 'know_50', 2)}" for g in (0.99, 0.95) for y in (p[(p.level == g) & (p["T"] == n)] for p in pairs.values())) + r"\\" for n in (50, 100, 500))


def scaling():
    s = read("scaling.csv")
    s["greedy"], s["equal"] = s.greedy_cost / s.core_cost - 1, s.equal_cost / s.core_cost - 1
    s["bonf"], s["low"] = s.bonf_cost / s.core_cost - 1, 1 - s.quantile_cost / s.core_cost
    s["trim"] = s.trimmed_cost / s.core_cost - 1
    s["milp"] = s.milp_status == "Optimal"
    s["done"] = s.core_opt & s.cert_feasible & s.cert_least
    ms = lambda x: f"{1000 * x:.1f}" if x < 0.01 else f"{1000 * x:.0f}"
    rows = []
    for P, g in s.groupby("P"):
        bnb, u = g.bnb_done.dropna(), g[g.costs == "unequal"]
        rows.append(f"{P} & {ms(g.core_sec.median())} & {ms(g.core_sec.max())} & {num(g.core_labels.max())} & "
                    f"{ms(g.dp_sec.median())} & {ms(g.milp_sec.median())} & {100 * g.milp.mean():.0f} & "
                    + (f"{100 * bnb.astype(bool).mean():.0f}" if len(bnb) else "--")
                    + f" & {100 * (u.greedy < 1e-9).mean():.0f} & {100 * (u.trim < 1e-9).mean():.0f} & {100 * u.trim.max():.1f} & {100 * g.equal.median():.1f} & "
                      f"{100 * g.bonf.max():.1f} & {100 * g.quantile_cover.median():.1f}" + r"\\")
    TABLES["tab_scaling"] = "\n".join(rows)
    big = s[s.P == 250]
    N["scN"], N["scPer"] = str(len(s)), str(len(big))
    N["scOpt"], N["scTable"] = str(int(s.done.sum())), f"{s.table_sec.max():.0f}"
    assert s.done.all() and ((s.dp_cost - s.core_cost).abs() < 1e-6 * s.core_cost).all()     # the text says "all" and "always"
    N["scDpMed"], N["scDpMax"] = f"{big.dp_sec.median():.1f}", f"{s.dp_sec.max():.0f}"
    N["scBigMed"], N["scBigMax"] = f"{big.core_sec.median():.2f}", f"{big.core_sec.max():.1f}"
    N["scLabels"] = num(s.core_labels.max())
    m = s[s.milp]
    N["scMilpSame"], N["scMilpN"] = str(int((abs(m.milp_cost - m.core_cost) < 1e-6 * m.core_cost).sum())), str(len(m))
    N["scMilpBig"] = f"{100 * big.milp.mean():.0f}"
    q = s[s.costs == "equal"], s[s.costs == "unequal"]
    N["scGreedyEqual"], N["scGreedyUnequal"] = (f"{100 * (x.greedy < 1e-9).mean():.0f}" for x in q)
    N["scUnequalN"], N["scTrimOpt"] = str(len(q[1])), f"{100 * (q[1].trim < 1e-9).mean():.0f}"
    N["scGreedyHigh"], N["scTrimHigh"] = (f"{100 * q[1][c].quantile(0.9):.1f}" for c in ("greedy", "trim"))
    w = s.loc[s.trim.idxmax()]
    N["scGreedyP"], N["scGreedyCost"], N["scGreedyBest"] = str(int(w.P)), num(w.trimmed_cost), num(w.core_cost)
    N["scEqualMed"], N["scEqualMax"] = f"{100 * s.equal.median():.1f}", f"{100 * s.equal.max():.0f}"
    N["scBonfMax"], N["scBonfZero"] = f"{100 * s.bonf.max():.1f}", f"{100 * (s.bonf < 1e-9).mean():.0f}"
    N["scBonfBig"] = f"{100 * s[s.P >= 25].bonf.max():.1f}"
    q = s[s.level == 0.99].groupby("P").quantile_cover.median()
    N["scQuantSeven"], N["scQuantFifty"] = f"{100 * q[7]:.0f}", f"{100 * q[50]:.0f}"
    e = 0.0
    for sig in (0.3, 0.6, 0.9, 1.2):
        e = max(e, trapezoid_error(1 / 16, sig, 200))
    N["certWidth"] = sci(float(s.cert_width.max()))
    for k, P in (("Seven", 7), ("Eight", 8), ("Ten", 10)):
        N["scBnb" + k] = f"{100 * s[s.P == P].bnb_done.astype(bool).mean():.0f}"
    N["quadExample"] = sci(e)


def sci(x):
    m, k = f"{x:.0e}".split("e")
    return rf"${int(m)}\times10^{{{int(k)}}}$" if int(m) != 1 else rf"$10^{{{int(k)}}}$"


def dependence():
    d = read("dependence_map.csv")
    d["save"], d["window"], d["prem"] = 1 - d.units / d.robust, 1 - d["quantile"] / d.robust, d.bonferroni / d.robust - 1
    x = d[d.level == 0.99]
    for k, f in (("Quarter", 0.25), ("Half", 0.5), ("Most", 0.75), ("Full", 1.0)):
        g = x[x.f == f]
        N["dv" + k], N["dv" + k + "Max"] = f"{100 * g.save.mean():.1f}", f"{100 * g.save.max():.0f}"
        g = d[(d.level == 0.95) & (d.f == f)]
        N["dvLow" + k], N["dvLow" + k + "Max"] = f"{100 * g.save.mean():.1f}", f"{100 * g.save.max():.0f}"
    N["dvN"] = num(len(d[d.f == 0]))
    N["dvWindow"] = f"{100 * x[x.f == 0].window.mean():.0f}"
    N["dvPrem"], N["dvPremMax"] = f"{100 * x[x.f == 0].prem.mean():.1f}", f"{100 * x[x.f == 0].prem.max():.1f}"
    N["dvPremMaxLow"] = f"{100 * d[(d.f == 0) & (d.level == 0.95)].prem.max():.0f}"
    lo = x[(x.f == 0.5) & (x.sigma <= 0.6)]
    N["dvHalfLow"], N["dvHalfLowMax"] = f"{100 * lo.save.mean():.1f}", f"{100 * lo.save.max():.0f}"
    N["dvGap"] = f"{100 * ((d.units - d.bound) / d.bound).mean():.1f}"
    N["dvGapMax"] = f"{100 * ((d.units - d.bound) / d.bound).max():.0f}"
    tight = d[(d.sigma == 0.3) & (d.level == 0.99)]
    N["dvTightHalf"], N["dvTightFull"] = (f"{100 * tight[tight.f == f].save.max():.0f}" for f in (0.5, 1.0))
    c = fresh(read("dependence_matched.csv"))
    c["save"], c["limit"] = 1 - c.plan / c.robust, 1 - c.bound / c.robust
    N["mtN"] = num(len(c[c.f == 0.5]))
    c["window"] = 1 - c["quantile"] / c.robust
    N["mtWindow"], N["mtWindowMax"] = (f"{100 * h(c[(c.f == 0.5) & (c.level == 0.99)].window):.0f}" for h in (np.mean, np.max))
    o, e = c[c.plan > c.bound], c[(c.P <= 10) & c.solved]
    N["mtPlans"], N["mtSolved"] = num(len(c)), f"{100 * (1 - len(o) / len(c)):.0f}"
    N["mtOpen"], N["mtOpenMax"] = f"{100 * (o.plan / o.bound - 1).mean():.1f}", f"{100 * (o.plan / o.bound - 1).max():.0f}"
    x = e.search / e.plan - 1
    N["mxExact"], N["mxSame"], N["mxGap"], N["mxGapMax"] = num(len(e)), f"{100 * (x < 1e-9).mean():.0f}", f"{100 * x.mean():.2f}", f"{100 * x.max():.1f}"
    h = c[(c.level == 0.99) & (c.f == 0.5)].save
    N["mtUnN"] = str(len(h))
    N["mtUnHalfMed"], N["mtUnHalfZero"] = f"{100 * h.median():.1f}", f"{100 * (h < 1e-9).mean():.0f}"
    for w, k in (("", 0.99), ("Low", 0.95)):
        for x_, f in (("Quarter", 0.25), ("Half", 0.5), ("Full", 1.0)):
            e, u = (z[(z.level == k) & (z.f == f)] for z in (d, c))
            for z, g in (("Eq", e), ("Un", u)):
                N["mt" + w + z + x_], N["mt" + w + z + x_ + "Max"] = f"{100 * g.save.mean():.1f}", f"{100 * g.save.max():.0f}"
                N["mt" + w + z + x_ + "Few"], N["mt" + w + z + x_ + "Many"] = (f"{100 * g[g.P == P].save.mean():.1f}" for P in (4, 100))
                for q, sg in (("Calm", 0.3), ("Wide", 1.2)):
                    N["mt" + w + z + x_ + q] = f"{100 * g[g.sigma == sg].save.mean():.1f}"
    r, h, k, rows = *(fresh(read(n + ".csv")) for n in ("record_check", "record_model", "dependence_gamma")), []
    k["save"] = 1 - k.plan / k.robust
    for g in (0.99, 0.95):
        for P in (4, 10, 25, 50, 100, None):
            z, x, u, y = (v[(v.level == g) & ((v.P == P) | (P is None))] for v in (c, r, k, h))
            t = [w for a, b in ((z, x), (u, y)) for w in [a[a.f == f].save.mean() for f in (0.25, 0.5, 1.0)] + [b[b["T"] == n].know.mean() for n in (50, 500)]]
            rows.append(f"{f'{100 * g:g}' if P == 4 else ''} & {P or 'All'} & " + " & ".join(f"{100 * v:.1f}" for v in t) + r"\\" + (r"\addlinespace" if P is None and g == 0.99 else ""))
    TABLES["tab_savings"] = "\n".join(rows)
    e = read("scenario_check.csv")
    e["excess"], e["short"] = e.cost / e.plan - 1, e.cover < e.level
    assert e.optimal.all() and e[~e.short].excess.min() > -1e-9         # "none that meets it is cheaper"
    N["seN"] = str(len(e[e.N == 5000]))
    for w, n in (("A", 1000), ("B", 5000), ("C", 20000)):
        g = e[e.N == n]
        N["seShort" + w], N["seCover" + w] = f"{100 * g.short.mean():.0f}", f"{100 * g.cover.mean():.2f}"
    TABLES["tab_scenarios"] = "\n".join(
        f"{num(n) if P == 4 else ''} & {P} & {100 * g.cover.mean():.2f} & {100 * g.cover.min():.2f} & {100 * g.short.mean():.0f} & {signed(100 * g.excess.mean(), 1)} & "
        + (f"{signed(100 * g[~g.short].excess.mean(), 1)}" if (~g.short).any() else "--") + f" & {g.seconds.median():.1f}" + r"\\" for (n, P), g in e.groupby(["N", "P"]))
    v = read("dependence_events.csv")
    v["save"] = 1 - v.known / v.robust
    N["evSaveMax"] = f"{100 * v.save.max():.0f}"
    w = v.loc[v.save.idxmax()]
    N["evSaveQ"], N["evSaveP"] = f"{100 * w.q:.1f}", str(int(w.P))
    N["evSaveKnown"], N["evSaveRobust"] = num(w.known), num(w.robust)
    N["evSaveHigh"] = f"{100 * v[v.q >= 0.02].save.max():.0f}"
    N["evSaveHighMean"] = f"{100 * v[v.q >= 0.02].save.mean():.0f}"
    N["evSaveOneMid"] = f"{100 * v[v.q == 0.01].save.median():.1f}"
    N["evSaveOne"], N["evSaveOneMax"] = f"{100 * v[v.q == 0.01].save.mean():.0f}", f"{100 * v[v.q == 0.01].save.max():.0f}"
    n = read("dependence_negative.csv")
    N["negWorst"], N["negBelow"], N["negCases"] = f"{100 * (n.level - n.worst).max():.2f}", str(int((n.worst < n.level).sum())), str(len(n))
    N["negLatent"], N["negLatentSe"] = f"{100 * (n.level - n.latent_negative).max():.2f}", f"{100 * n.latent_negative_se.max():.2f}"


def budget():
    """The iteration on the risk budget, and the break-even record that it predicts."""
    c, r = fresh(read("dependence_matched.csv")), fresh(read("dependence_rates.csv"))
    N["thZeroHigh"] = f"{np.ceil(1000 * r[r.level == 0.99].independent.max()) / 1000:.3f}"
    N["thZeroLow"] = f"{np.ceil(1000 * r[r.level == 0.95].independent.max()) / 1000:.3f}"
    N["bgSolves"], N["bgTime"] = f"{c.budget_solves.mean():.0f}", f"{c.budget_seconds.median():.2f}"
    gap, full = c.budget / c.plan - 1, c.f == 1
    N["bgGapHalf"], N["bgGapHalfMax"] = f"{100 * gap[~full].mean():.2f}", f"{100 * gap[~full].max():.1f}"
    N["bgGapFull"], N["bgGapFullMax"] = f"{100 * gap[full].mean():.1f}", f"{100 * gap[full].max():.0f}"
    N["bgBeats"] = f"{100 * (c.budget < c.search - 1e-9)[~full].mean():.0f}"
    c["save"] = 1 - c.plan / c.robust
    for k, g in (("High", 0.99), ("Low", 0.95)):
        x = c[(c.level == g) & (c.f == 0.5)]
        N["thCor" + k] = f"{np.corrcoef(np.log(x.theta), x.save)[0, 1]:.2f}"
        for w, f in (("Quarter", 0.25), ("Half", 0.5), ("Full", 1.0)):
            N["th" + w + ("" if g == 0.99 else "Low")] = f"{c[(c.level == g) & (c.f == f)].theta.mean():.2f}"
    c["gap"], c["wins"] = gap, c.budget < c.search - 1e-9
    TABLES["tab_budget"] = "\n".join(
        f"{100 * g:g} & {f:g} & {x.theta.mean():.2f} & {x.budget_solves.mean():.1f} & {100 * x.gap.mean():.2f} & {100 * x.gap.max():.1f} & {100 * x.wins.mean():.0f}" + r"\\"
        for (g, f), x in c.groupby(["level", "f"]))
    # simulated point against the formula; pairs chosen by the formula (points out of range count as misses) or by the point
    d, each = read("summary_break_even.csv"), read("summary_break_even_each.csv")
    assert d.n.nunique() == 1 and (each.rep >= FRESH).all()
    N["beEach"], N["beAll"], N["beProblems"] = WORDS[int(d.n.iloc[0])], num(len(d) // 2), num(len(each) // 2)
    lo, hi = (read("record_check.csv").query("kind == 'matched'")["T"].agg(k) for k in ("min", "max"))
    N["beLo"], N["beHi"], rows = str(lo), num(hi), []
    for a, kind in (("Rate", "rates"), ("Fit", "model")):
        for v, z in (("", d), ("One", each)):
            for k, g in (("", None), ("High", 0.99), ("Low", 0.95)):
                x = z[(z.kind == kind) & ((z.level == g) | (g is None))]
                for w, by, star in (("", "star", "star"), ("Point", "even", "star"), ("Simple", "star_simple", "star_simple")):
                    y = x[x[by].between(lo, hi)]
                    y = y.assign(star=y[star])
                    q, ok = y.even / y.star, np.isfinite(y.even) & (y.even > 0) & np.isfinite(y.star)
                    t = "be" + a + v + w + k
                    near = q.between(0.5, 2)
                    N[t + "N"], N[t + "Ratio"], N[t + "Within"], N[t + "Close"] = num(len(y)), f"{q.median():.2f}", f"{100 * near.mean():.0f}", num(near.sum())
                    N[t + "Cor"] = f"{np.corrcoef(np.log(y.even[ok]), np.log(y.star[ok]))[0, 1]:.2f}"
                    N[t + "Beyond"], N[t + "Below"] = num((y.even == np.inf).sum()), num((y.even == 0).sum())
                    if not w:
                        N[t + "Apart"] = num((y.even_apart / y.star).between(0.5, 2).sum())
                        N[t + "Long"], N[t + "Short"] = num((~near & (q > 2)).sum()), num((~near & (q < 0.5)).sum())
                        N[t + "Small"] = num((y.save < 0.01).sum())
                    if g and not v and not w:
                        for h, f in (("Quarter", 0.25), ("Half", 0.5), ("Full", 1.0)):
                            N[t + "Ratio" + h] = f"{q[y.f == f].median():.2f}"
                    if g:
                        rows.append((v, g, w, kind, [N[t + "N"], N[t + "Ratio"], N[t + "Within"], N[t + "Cor"]]))
                out = x[(x.star < lo) | (x.star > hi)]
                N["be" + a + v + k + "Out"], N["be" + a + v + k + "Same"] = num(len(out)), num((((out.star < lo) & (out.even < lo)) | ((out.star > hi) & (out.even > hi))).sum())
    x = d[(d.kind == "model") & (d.sigma == 0.3) & (d.lam == 0.1) & (d.level == 0.95)]
    assert len(x) == 3 and x.star.min() > hi and x.even.max() / x.even.min() < 1.1
    N["beWorstLo"], N["beWorstHi"], N["beWorstPoint"] = (num(float(f"{v:.2g}")) for v in (x.star.min(), x.star.max(), x.even.mean()))
    N["beWorstSave"] = f"{100 * x.save.max():.1f}"
    name = {("", ""): "Combinations, by $T^*$", ("", "Point"): "\\enspace by simulated point", ("", "Simple"): "\\enspace by $T^*$, simple load", ("One", ""): "Problems, by $T^*$", ("One", "Point"): "\\enspace by simulated point", ("One", "Simple"): "\\enspace by $T^*$, simple load"}
    assert N["beRateBelow"] == N["beFitBelow"] == "0"
    for q in ("N", "Close", "Apart", "Long", "Short", "Small"):
        N["beBoth" + q] = str(sum(int(N[f"be{a}{q}"]) for a in ("Rate", "Fit")))
    N["beBothMiss"] = str(int(N["beBothN"]) - int(N["beBothClose"]))
    assert N["beBothMiss"] == N["beBothLong"]                            # "in all the misses"
    # where the formula fails: long records, and dependences so strong that T* is shorter than any record simulated
    x = d.assign(q=d.even / d.star)
    near, inside = x.q.between(0.5, 2), x.star.between(lo, hi)
    long = inside & (x.star > 1000)
    N["beUpTo"], N["beUpToMiss"] = str((inside & ~long).sum()), WORDS[(inside & ~long & ~near).sum()]
    N["beLong"], N["beLongOpen"] = str(long.sum()), WORDS[(long & np.isinf(x.even)).sum()]
    assert (near | np.isinf(x.even))[long].all()
    point = x.even.between(lo, hi)
    for w, z in (("", x.f <= 0.5), ("Full", x.f == 1)):
        N["bePoint" + w], N["bePointNear" + w] = str((point & z).sum()), str((point & z & near).sum())
    y = x[point & (x.star < lo) & ~near]
    assert (y.f == 1).all() and (y.q > 2).all()
    N["beStrong"] = WORDS[len(y)]
    for w, v in (("Star", y.star), ("Point", y.even), ("Save", 100 * y.save)):
        N[f"beStrong{w}Lo"], N[f"beStrong{w}Hi"] = f"{v.min():.0f}", f"{v.max():.0f}"
    N["beStrongTimesLo"], N["beStrongTimesHi"] = f"{y.q.min():.1f}", f"{y.q.max():.1f}"
    y = each.assign(near=(each.even / each.star).between(0.5, 2))
    N["beOneShort"], N["beOneLong"] = (f"{100 * y.near[y.star.between(*z)].mean():.0f}" for z in ((50, 100), (1250, hi)))
    # the same by shared fraction, with the cost of a record under each
    R, rows2 = {k: fresh(read(f"record_{n}.csv")) for k, n in (("rates", "check"), ("model", "model"))}, []
    for g in (0.99, 0.95):
        for f in (0, 0.25, 0.5, 1.0):
            cells = []
            for kind, r in R.items():
                col, x = f"know_{100 * f:.0f}" if f else "know", r[r.level == g]
                y = d[(d.kind == kind) & (d.level == g) & (d.f == f) & d.star.between(lo, hi)]
                cells += [mean_se(x[x["T"] == n], col) for n in (50, 500)] + ([str(len(y)), str(int((y.even / y.star).between(0.5, 2).sum())), f"{(y.even / y.star).median():.2f}"] if f else ["--"] * 3)
            rows2.append(f"{f'{100 * g:g}' if f == 0 else ''} & {f:g} & " + " & ".join(cells) + r"\\" + (r"\addlinespace" if f == 1 and g == 0.99 else ""))
    TABLES["tab_coverf"] = "\n".join(rows2)
    get = {(v, g, w, k): x for v, g, w, k, x in rows}
    TABLES["tab_breakeven"] = "\n".join(f"{t if g == 0.99 else ''} & {100 * g:g} & " + " & ".join(" & ".join(get[v, g, w, k]) for k in ("rates", "model")) + r"\\" for (v, w), t in name.items() for g in (0.99, 0.95))
    b = read("dependence_both.csv")
    b["save"] = 100 * (1 - b.joint / b.robust)
    m = b.groupby(["level", "f", "T"]).save.mean()
    N["dbN"] = str(len(b[b.level == 0.99].drop_duplicates(["P", "sigma", "lam", "rep"])))
    TABLES["tab_both"] = "\n".join((str(int(T)) if T < np.inf else r"$\infty$") + " & " + " & ".join(f"{m[g, f, T]:.1f}" for g in (0.95, 0.99) for f in (0.25, 0.5, 1.0)) + r"\\"
                                   for T in sorted(b["T"].unique()))
    best = c.merge(b[(b.f == 1) & (b["T"] == np.inf)][["P", "sigma", "lam", "level", "rep", "f"]])
    N["dbFullBest"] = f"{100 * best[best.level == 0.99].save.mean():.1f}"
    b = read("record_fleets.csv")
    parts = [b[(b.level == g) & (b.planner == p)] for g in (0.95, 0.99) for p in ("rates", "model")]
    TABLES["tab_recordfleets"] = "\n".join(f"{T} & " + " & ".join(f"{100 * x.theory_move.mean():.1f} & {mean_se(x)}" for x in (y[y["T"] == T] for y in parts)) + r"\\" for T in sorted(b["T"].unique()))
    N["rfRecords"] = str(b.records.iloc[0])
    N["rfAim"], N["rfAimLow"] = (f"{100 * b[b.level == g].aim.mean():.2f}" for g in (0.99, 0.95))
    assert (b.inside == 1).all() and b.failed.sum() == 0
    for a, p in (("Rate", "rates"), ("Fit", "model")):
        for k, g in (("", 0.99), ("Low", 0.95)):
            x = b[(b.level == g) & (b.planner == p)]
            q = x.groupby("T")[["know", "theory_move"]].mean()
            q = 100 * (q.know / q.theory_move - 1)
            N["rf" + a + "Lo" + k], N["rf" + a + "Hi" + k] = signed(q.min(), 0), signed(q.max(), 0)
            for w, T in (("Fifty", 50), ("Two", 200)):
                y = x[x["T"] == T]
                N["rf" + a + w + k], N["rf" + a + "Theory" + w + k], N["rf" + a + "Cover" + w + k] = f"{100 * y.know.mean():.1f}", f"{100 * y.theory_move.mean():.1f}", f"{100 * y.cover.mean():.1f}"
                N["rf" + a + "Simple" + w + k] = f"{100 * y.theory.mean():.1f}"
    for w, T in (("Fifty", 50), ("TwoFifty", 250), ("Known", np.inf)):
        for k, g in (("", 0.99), ("Low", 0.95)):
            N["db" + w + k] = f"{m[g, 0.5, T]:.1f}"

def machines():
    """The fleets of the mining operator."""
    total = json.load(open(os.path.join(V3, "..", "external", "uwa", "totals.json")))
    N["mcRecords"], N["mcListed"], N["mcReplaced"] = (num(total[k]) for k in ("orders", "listed", "replacements"))
    F, L, P, E, V, T, R, C = (read(f"summary_machines_{k}.csv") for k in ("forward", "fleets", "pairs", "equal", "value", "theory", "rule", "checks"))
    S = read("machines_spread_84d.csv").set_index("fleet")
    fleet = lambda n: n.replace("dozer", "Dozers").replace("truck", "Trucks")
    N["mcFleets"], N["mcMachines"], N["mcPeriods"], N["mcOrders"] = str(len(S)), str(S.machines.sum()), num(S.periods.sum()), num(S.orders.sum())
    N["mcPartsLo"], N["mcPartsHi"] = str(S.parts.min()), str(S.parts.max())
    N["msLo"], N["msHi"], N["msDateLo"], N["msDateHi"] = (f"{100 * v:.0f}" for v in (S.within.min(), S.within.max(), S.dated.min(), S.dated.max()))
    kits = [int((g[g.block < 12][parts].sum() >= MIN_ORDERS / 2).sum()) for g, parts, _ in load(84).values()]
    N["mfKitLo"], N["mfKitHi"] = str(min(kits)), str(max(kits))
    d = S.orders / S.periods
    N["mcDemandLo"], N["mcDemandHi"] = f"{d.min():.1f}", f"{d.max():.1f}"
    N["mcRateLo"], N["mcRateHi"] = f"{(d / S.parts).min():.2f}", f"{(d / S.parts).max():.2f}"
    methods = (("full", "Full"), ("recent", "Recent"), ("plugin", "Plug"), ("part", "Part"), ("gamma", "Gamma"), ("shared", "Shared"), ("joint", "Joint"),
               ("last 2", "LastTwo"), ("last 4", "LastFour"), ("last 12", "LastDozen"))
    levels = ((0.9, "Mid"), (0.95, "Low"), (0.99, ""))
    around = lambda r, c: f"{signed(100 * r[c + '_lo'])} to {signed(100 * r[c + '_hi'])}"
    for days, tag in ((84, ""), (28, "Month")):
        f, l, p = F[F.days == days].set_index(["level", "method"]), L[(L.days == days)].set_index(["level", "method", "fleet"]), P[P.days == days].set_index("level")
        N["mfN" + tag] = num(f.n.iloc[0])
        for m, w in methods:
            N["mfRecord" + w + tag] = num(float(f"{f.loc[0.95, m].record:.2g}"))
            for g, k in levels:
                r = f.loc[g, m]
                N["mf" + w + k + tag], N["mf" + w + k + "Ci" + tag] = f"{100 * r.covered:.1f}", ci(r, "covered")
                N["mf" + w + "Equal" + k + tag], N["mf" + w + "Equal" + k + "Ci" + tag] = signed(100 * r.same_cover), around(r, "same_cover")
        for g, k in levels[1:]:
            v = 100 * l.loc[g, "full"].covered
            N["mfFleet" + k + "Lo" + tag], N["mfFleet" + k + "Hi" + tag] = f"{v.min():.1f}", f"{v.max():.1f}"
            r = p.loc[g]
            N["mfPairSave" + k + tag], N["mfPairSave" + k + "Ci" + tag] = f"{100 * r.cost:.1f}", ci(r, "cost")
            N["mfPairMore" + k + tag] = str(int(r.more))
            N["mfPairCover" + k + "Ci" + tag] = f"{signed(100 * r.covered_lo, 2)} to {signed(100 * r.covered_hi, 2)}"
        for m in ("full", "recent"):
            r = f.loc[0.99, m]
            N["mf" + ("Short" if m == "full" else "RecentShort") + tag] = f"{100 * (r.nominal - r.covered):.1f}"
        names = (("part", "Item rate"), ("gamma", "Gamma"), ("plugin", "Plug-in"), ("full", "Integrated"), ("yearly", "\\enspace refitted yearly"), ("last 12", "\\enspace last 12 periods"), ("recent", "\\enspace last 8 periods"),
                 ("last 4", "\\enspace last 4 periods"), ("last 2", "\\enspace last 2 periods"), ("shared", "Common effects"), ("joint", "\\enspace joint plan"))
        TABLES["tab_forward" + ("" if days == 84 else "month")] = "\n".join(
            name + f" & {num(f.loc[(0.95, m)].record)} & " + " & ".join(f"{100 * f.loc[(g, m)].covered:.1f} ({ci(f.loc[(g, m)], 'covered')})" for g in (0.8, 0.9, 0.95, 0.99))
            + f" & {num(f.loc[(0.95, m)].cost)} & " + (f"{signed(100 * f.loc[(0.95, m)].same_cover)} ({around(f.loc[(0.95, m)], 'same_cover')})" if m != "full" else "0") + r"\\" for m, name in names)
        if days == 84:
            TABLES["tab_forwardfleets"] = "\n".join(
                f"{fleet(n)} & {num(l.loc[(0.95, 'full', n)].n)} & " + " & ".join(f"{100 * l.loc[(g, m, n)].covered:.1f} ({ci(l.loc[(g, m, n)], 'covered')})" for g in (0.95, 0.99) for m in ("part", "full")) + r"\\" for n in S.index)
        e, v, t = E[E.days == days], V[V.days == days], T[T.days == days]
        scale = 84 // days
        for g, k in levels:
            x, u = e[(e.target == g) & (e.full == 0) & (e.method == "alone")], t[t.level == g]
            for w, n in (("Ten", 10), ("Twenty", 20), ("Fifty", 50), ("Hun", 100), ("Two", 200)):
                y = x[x["T"] == n * scale]
                assert len(y) == len(S)
                N["ml" + w + k + tag] = f"{100 * y.cost.mean():.1f}" if n > 20 else f"{100 * y.cost.mean():.0f}"
                N["mlPred" + w + k + tag] = f"{100 * u[f'cost_{n * scale}_rel'].mean():.1f}"
                N["ml" + w + k + "Ci" + tag] = between(*t_interval(100 * y.cost))
                if n >= 50:
                    q = x[x["T"] == n * scale].set_index("fleet").cost
                    N["mlCor" + w + k + tag] = num(np.corrcoef(q, u.set_index("fleet")[f"cost_{n * scale}_rel"].reindex(q.index))[0, 1], 2)
                if n >= 50 and days == 84 and g > 0.9:         # "all of them lie within the intervals"
                    lo, hi = t_interval(y.cost)
                    assert lo < u[f"cost_{n}_rel"].mean() < hi
            for m, r, w in (("joint", "shared", "Save"), ("joint", "alone", "Whole"), ("shared", "alone", "Wide"), ("counts joint", "counts", "Counts")):
                y = v[(v.level == g) & (v.method == m) & (v.against == r)]
                y = y[y.saving.notna()]
                a = 1 if w in ("Save", "Counts") else -1
                show = (lambda z: f"{z:.1f}") if a == 1 else signed
                lo, hi = sorted(a * 100 * np.array(t_interval(y.saving)))
                N["ml" + w + k + tag], N["ml" + w + k + "Ci" + tag] = show(100 * a * y.saving.mean()), between(lo, hi)
                N["ml" + w + k + "Cover" + tag], N["ml" + w + k + "From" + tag] = f"{100 * y.cover.mean():.1f}", f"{100 * y.cover_against.mean():.1f}"
            y = 100 * e[(e.target == g) & (e.full == 1) & (e.method == "joint")].cost
            N["mlEqual" + k + tag], N["mlEqual" + k + "Ci" + tag] = signed(y.mean()), "{} to {}".format(*map(signed, t_interval(y)))
            N["mlOwn" + k + tag] = f"{100 * u.cost_own.mean():.1f}"
            y = x[x["T"] == 400 * scale]
            N["mlFour" + k + tag], N["mlFourFleets" + tag] = f"{100 * y.cost.mean():.1f}", WORDS[len(y)]
            for w, c in (("", "theta"), ("Ind", "theta_apart"), ("Model", "theta_model"), ("ModelInd", "theta_model_apart")):
                N["mcTheta" + w + k + tag] = f"{u[c].mean():.2f}"
            two = lambda x: num(float(f"{x:.2g}"))
            N["mcStar" + k + "Lo" + tag], N["mcStar" + k + "Hi" + tag] = two(u.star.min()), two(u.star.max())
            N["mcSimple" + k + tag] = f"{(u.simple / u.load).mean():.2f}"
            for w, a, b in (("Pool", "theta_model", "theta_model_apart"), ("Count", "theta", "theta_apart")):
                x = (u[a] / u[b] - 1).mean()
                N["mcStar" + w + k + tag] = two(u.load.mean() / x) if x > 0 else r"$\infty$"
                N["mcExcess" + w + k + tag], N["mcExcess" + w + k + "Ci" + tag] = num(x, 3), "{} to {}".format(*(signed(z, 3) for z in t_interval(u[a] / u[b] - 1)))
            N["mcStarInf" + k + tag] = WORDS[int((u.theta <= u.theta_apart).sum())]
            N["mcPast" + k + tag] = WORDS[int((u.periods > u.star).sum())]         # records longer than T*
            z = u[u.fleet != "truck 2"]                        # the fleet with the largest counted excess
            x = (z.theta / z.theta_apart - 1).mean()
            N["mcExcessRest" + k + tag], N["mcStarRest" + k + tag] = num(x, 3), two(z.load.mean() / x) if x > 0 else r"$\infty$"
            for w, n in (("Fifty", 50), ("Two", 200)):
                r = R[(R.days == days) & (R.level == g) & (R["T"] == n * scale)]
                N["mrNone" + w + k + tag], N["mrMissed" + w + k + tag] = f"{100 * r.none.mean():.0f}", f"{r.missed.mean():.0f}"
                N["mrSame" + w + k + tag], N["mrStar" + w + k + tag] = f"{100 * r.same.mean():.0f}", f"{(r.star / r.long).median():.1f}"
        half = e[(e.full == 1)].groupby("fleet")["T"].first()
        N["mcHalfLo" + tag], N["mcHalfHi" + tag] = str(half.min()), num(half.max())
        N["mcHalfMean" + tag] = num(half.mean())
        rows, rows2 = [], []
        s = read(f"machines_spread_{days}d.csv").set_index("fleet")
        a, b = (t[t.level == g].set_index("fleet") for g in (0.95, 0.99))
        x = e[(e.target == 0.95) & (e.full == 0) & (e.method == "alone")].set_index(["fleet", "T"]).cost
        y = v[(v.level == 0.95) & (v.method == "joint") & (v.against == "shared")].set_index("fleet")
        for n, r in s.iterrows():
            q, h = a.loc[n], b.loc[n]
            rows.append(f"{fleet(n)} & {int(r.machines)} & {num(r.periods)} & {int(r.parts)} & {r.within:.2f} ({r.within_lo:.2f}--{r.within_hi:.2f}) & "
                        f"{q.theta:.2f} ({q.theta_apart:.2f}) & {q.theta_model:.2f} ({q.theta_model_apart:.2f}) & {two(q.star)} & "
                        f"{100 * x[n, 50 * scale]:.1f} & {num(100 * x[n, 200 * scale], 1)} & {100 * y.saving[n]:.1f}" + r"\\")
            star = lambda z: two(z) if z < 1e5 else r"$\infty$"
            rows2.append(f"{fleet(n)} & " + " & ".join(f"{z.load:.1f} & {z.theta / z.theta_apart:.3f} & {star(z.star_count)} & {z.theta_model / z.theta_model_apart:.3f} & {star(z.star)}" for z in (q, h)) + r"\\")
        TABLES["tab_mining" + ("" if days == 84 else "month")] = "\n".join(rows)
        if days == 84:
            TABLES["tab_star"] = "\n".join(rows2)
        if days == 84:
            assert (t[t.level == 0.95].theta / t[t.level == 0.95].theta_apart).idxmax() == t[(t.level == 0.95) & (t.fleet == "truck 2")].index[0]
            z = pd.read_csv(os.path.join(V3, "raw", "machines_length_84d.csv.gz"))
            z = z[z.method == "alone"]
            for g, k in levels[1:]:
                y = z[z.level == g]
                q = y.groupby(["fleet", "full", "T"]).agg(cost=("cost", "mean"), covered=("covered", "sum"), n=("n", "sum"), miss=("covered", "size"))
                a, b = q.xs(50, level="T").droplevel("full"), q.xs(1, level="full").droplevel("T")
                N["mlNominalFifty" + k] = f"{100 * (a.cost / b.cost - 1).mean():.1f}"
                N["mlNominalFifty" + k + "Cover"], N["mlNominalFifty" + k + "From"] = (f"{100 * (v.covered / v.n).mean():.1f}" for v in (a, b))
            N["mcMissedHigh"] = WORDS[round(((b.n - b.covered) / b.miss).mean())]
    A = read("summary_machines_assumed.csv")
    for g, k in levels[1:]:
        for w, f in (("Half", 0.5), ("Quarter", 0.25)):
            v = A[(A.level == g) & (A.f == f)]
            N["as" + w + k + "Lo"], N["as" + w + k + "Hi"] = two(v.star.min()), two(v.star.max())
            N["as" + w + k + "Pool"] = two(v["load"].mean() / (v.theta / v.apart - 1).mean())
        a, z = A[A.level == g].star, T[(T.level == g) & (T.days == 84)].star
        assert ((z > a.min()) & (z < a.max())).sum() == 7              # "seven of the fitted models"
        r, z = A[A.level == g].groupby("fleet").star.agg(["min", "max"]), T[(T.level == g) & (T.days == 84)].set_index("fleet").star
        N["asOwn" + k] = WORDS[int(((z > r["min"]) & (z < r["max"])).sum())]
        N["mcSingleLo" + k], N["mcSingleHi" + k] = f"{100 * v.single.min():.0f}", f"{100 * v.single.max():.0f}"
    assert S.within.max() < 0.5
    M = read("summary_machines_more.csv")
    m = M[(M.days == 84) & (M.test == "against last 12")].set_index(["method", "level"])
    for g, k in levels[1:]:
        r = m.loc[("last 2", g)]
        N["myTwoTwelve" + k], N["myTwoTwelve" + k + "Ci"] = signed(100 * r.same_cover), around(r, "same_cover")
        r = M[(M.days == 84) & (M.test == "against shared") & (M.level == g)].iloc[0]
        N["myJoint" + k], N["myJoint" + k + "Ci"] = signed(100 * r.same_cover), around(r, "same_cover")
        for days, tag in ((84, ""), (28, "Month")):        # both models refitted on the same dates
            r = M[(M.days == days) & (M.test == "against yearly") & (M.level == g)].iloc[0]
            N["myYear" + k + tag], N["myYear" + k + "Ci" + tag] = signed(100 * r.same_cover), around(r, "same_cover")
            r = M[(M.days == days) & (M.test == "against full") & (M.level == g)].iloc[0]
            N["myStale" + k + tag], N["myStale" + k + "Ci" + tag] = signed(100 * r.same_cover), around(r, "same_cover")
        m2 = M[(M.test == "silences kept") & (M.level == g)].set_index("method")
        for a, w in (("full", "Full"), ("part", "Part"), ("gamma", "Gamma"), ("plugin", "Plug")):
            N["myKept" + w + k], N["myKept" + w + k + "Ci"] = f"{100 * m2.covered[a]:.1f}", ci(m2.loc[a], "covered")
            if a != "full" and np.isfinite(m2.same_cover[a]):
                N["myKept" + w + "Equal" + k], N["myKept" + w + "Equal" + k + "Ci"] = signed(100 * m2.same_cover[a]), around(m2.loc[a], "same_cover")
        N["myKeptN"] = num(m2.n["full"])
    N["mlWindow"] = "twelve"
    w = (S.within_hi - S.within_lo).sort_values()
    N["myWidthLo"], N["myWidthHi"], N["myWidthMost"] = (f"{v:.2f}" for v in (w.iloc[0], w.iloc[-1], w.iloc[-2]))
    x = R[R.days == 84].groupby(["level", "T"])[["missed", "none", "same"]].mean()
    ratio = R[R.days == 84].assign(lo=R.star_lo / R.long, mid=R.star / R.long, hi=R.star_hi / R.long).groupby(["level", "T"])[["lo", "mid", "hi"]].median()
    TABLES["tab_rule"] = "\n".join(
        f"{n} & " + " & ".join(f"{x.loc[(g, n)].missed:.1f} & {100 * x.loc[(g, n)].none:.0f} & {ratio.loc[(g, n)].mid:.1f} ({ratio.loc[(g, n)].lo:.1f}--{ratio.loc[(g, n)].hi:.1f}) & {100 * x.loc[(g, n)].same:.0f}" for g in (0.95, 0.99)) + r"\\"
        for n in (20, 50, 100, 200))
    C["excess"] = C.theta / C.theta_apart - 1
    c = C[C.level == 0.95].groupby("check", sort=False)[["covered", "theta", "theta_apart", "excess", "saving", "shared", "joint"]].agg(["mean", "sem"])
    names = {"as recorded": "As recorded", "28 days": "Periods of 28 days", "56 days": "Periods of 56 days", "168 days": "Periods of 168 days", "other machines": "Tested on other machines", "equal costs": "Equal costs",
             "silences kept": "Silences kept", "20% lost": r"20\% of orders lost", "40% lost": r"40\% of orders lost", "20% lost, 20% false": r"20\% lost and 20\% false", "shuffled by machine": "Shuffled within machines",
             "shuffled by date": "Shuffled within dates", "shuffled": "Shuffled"}
    assert set(names) == set(c.index)
    TABLES["tab_checks"] = "\n".join(
        f"{w} & {c.theta['mean'][k]:.3f} & {c.theta_apart['mean'][k]:.3f} & {signed(c.excess['mean'][k], 3)} ({c.excess['sem'][k]:.3f}) & {100 * c.shared['mean'][k]:.1f} & {100 * c.joint['mean'][k]:.1f} & "
        f"{100 * c.saving['mean'][k]:.1f} ({100 * c.saving['sem'][k]:.1f})" + r"\\" for k, w in names.items())
    kept = [k for k in names if not k.startswith("shuffled")]
    N["mkLo"], N["mkHi"], N["mkShuffled"] = f"{100 * c.saving['mean'][kept].min():.1f}", f"{100 * c.saving['mean'][kept].max():.1f}", f"{100 * c.saving['mean']['shuffled']:.1f}"
    N["mkCoverLo"] = f"{100 * c.joint['mean'][kept].min():.1f}"
    f = F[F.days == 84].set_index(["level", "method"])
    N["mfPartMissRatio"] = f"{(1 - f.loc[0.99, 'part'].covered) / 0.01:.1f}"
    N["mfRise"] = f"{100 * (f.loc[0.99, 'full'].cost / f.loc[0.95, 'full'].cost - 1):.0f}"
    c = pd.read_csv(os.path.join(V3, "..", "external", "uwa", "costs.csv")).sort_values("orders", ascending=False)
    N["mcNoCost"] = f"{100 * np.average(c.missing, weights=c.orders):.0f}"
    idle = pd.read_csv(os.path.join(V3, "..", "external", "uwa", "silences.csv.gz"))
    work = pd.read_csv(os.path.join(V3, "..", "external", "uwa", "fortnights.csv.gz"), usecols=["kind"])
    N["mcIdle"] = f"{100 * len(idle) / (len(idle) + len(work)):.0f}"
    cell = [f"{(r.part[0].upper() + r.part[1:]).replace('A/c', 'A/C')} & {num(r.orders)} & {100 * r.missing:.0f} & {num(r.cost)}" for r in c.itertuples()]
    half = (len(cell) + 1) // 2
    TABLES["tab_parts"] = "\n".join(a + " & " + b + r"\\" for a, b in zip(cell[:half], cell[half:] + ["& & &"] * (2 * half - len(cell))))
    TABLES["tab_miningspread"] = "\n".join(
        f"{fleet(n)} & {d[n]:.1f} & " + " & ".join(f"{r[k]:.2f} ({r[k + '_lo']:.2f}--{r[k + '_hi']:.2f})" for k in ("sd_asset", "sd_mr", "sd_block", "sd_mb", "within", "dated"))
        + r"\\" for n, r in S.iterrows())


def stores():
    """The mining fleets with one store for all the machines of each."""
    F, E, V, T, Y = (read(f"summary_stores_{k}.csv") for k in ("forward", "equal", "value", "theory", "years"))
    name = lambda n: n.replace("dozer", "Dozers").replace("truck", "Trucks")
    two = lambda x: num(float(f"{x:.2g}"))
    H = pd.concat([pd.read_csv(os.path.join(V3, "raw", f"stores_halves_{d}d.csv.gz")).query("T == 5 and method == 'alone'").assign(days=d) for d in (28, 84)])
    H = H.groupby(["days", "level", "fleet"])[["covered", "n"]].sum().reset_index()
    methods = (("part", "Part", "Item rate"), ("recent", "Recent", "Integrated, last three years"), ("alone", "Alone", "Integrated"), ("shared", "Shared", "Common effect"), ("joint", "Joint", "\\enspace joint plan"))
    rows = []
    for days, tag in ((28, ""), (84, "Long")):
        f, e, v, t = F[F.days == days].set_index(["level", "method"]), E[E.days == days], V[V.days == days], T[T.days == days]
        N["stN" + tag] = num(f.n.iloc[0])
        N["stPeriodsLo" + tag], N["stPeriodsHi" + tag], N["stMachinesLo" + tag], N["stMachinesHi" + tag] = (str(int(x)) for x in (t.periods.min(), t.periods.max(), t.machines.min(), t.machines.max()))
        N["stDemandLo" + tag], N["stDemandHi" + tag] = f"{t['mean'].min():.1f}", f"{t['mean'].max():.1f}"
        for g, k in ((0.95, "Low"), (0.99, "")):
            for m, w, _ in methods:
                r = f.loc[g, m]
                N["st" + w + k + tag], N["st" + w + k + "Ci" + tag] = f"{100 * r.covered:.1f}", ci(r, "covered")
                if np.isfinite(r.same_cover_lo):
                    N["st" + w + "Equal" + k + tag], N["st" + w + "Equal" + k + "Ci" + tag] = signed(100 * r.same_cover), between(100 * r.same_cover_lo, 100 * r.same_cover_hi)
            u = t[t.level == g]
            y = 100 * v[(v.level == g) & (v.against == "shared")].saving
            N["stSave" + k + tag], N["stSave" + k + "Ci" + tag] = f"{y.mean():.1f}", between(*t_interval(y))
            N["stSave" + k + "Lo" + tag], N["stSave" + k + "Hi" + tag] = f"{y.min():.1f}", f"{y.max():.1f}"
            y = 100 * e[(e.target == g) & (e.full == 1) & (e.method == "joint")].cost
            N["stEqual" + k + tag], N["stEqual" + k + "Ci" + tag] = signed(y.mean()), between(*t_interval(y))
            N["stReach" + k + tag] = WORDS[y.count()]               # fleets in which the plain model reaches the cover
            N["stStar" + k + "Lo" + tag], N["stStar" + k + "Hi" + tag] = two(u.star.min()), two(u.star.max())
            N["stHalf" + k + tag] = f"{100 * (1 - u.miss.mean()):.1f}"
            z = u["mean"] / u.phi
            N["stExtraLo" + tag], N["stExtraHi" + tag] = (f"{100 * x:.0f}" for x in ((z / (1 + z)).min(), (z / (1 + z)).max()))
            N["stLonger" + k + tag] = WORDS[int((u.star > u.periods).sum())]
            N["stInf" + k + tag] = WORDS[int((u.theta <= u.theta_apart).sum())]
            N["stHalfWorst" + k + tag], N["stHalfBest" + k + tag] = f"{100 * (1 - u.miss.max()):.1f}", f"{100 * (1 - u.miss.min()):.1f}"
            x = H[(H.days == days) & (H.level == g)]
            N["stHalfFive" + k + tag] = f"{100 * (x.covered / x.n).mean():.1f}"
            for w, n in (("Five", 5), ("Ten", 10), ("Twenty", 20), ("Forty", 40)):
                y = 100 * e[(e.target == g) & (e.full == 0) & (e["T"] == n)].cost.dropna()
                if len(y) == len(u):
                    N["st" + w + k + tag], N["st" + w + k + "Ci" + tag] = f"{y.mean():.1f}", between(*t_interval(y))
                    N["stPred" + w + k + tag] = f"{100 * u[f'cost_{n}'].mean():.1f}"
        rows += [rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{Periods of {days} days ({num(f.n.iloc[0])} fleet-periods)}}}}\\"]
        for m, _, label in methods:
            a, b = f.loc[0.95, m], f.loc[0.99, m]
            same = lambda r: "0" if m == "alone" else f"{signed(100 * r.same_cover)} ({between(100 * r.same_cover_lo, 100 * r.same_cover_hi)})" if np.isfinite(r.same_cover_lo) else "--"
            rows.append(f"{label} & {100 * a.covered:.1f} ({ci(a, 'covered')}) & {100 * b.covered:.1f} ({ci(b, 'covered')}) & {num(a.cost)} & {num(b.cost)} & {same(a)}" + r"\\" + (r"\addlinespace" if m == "joint" and days == 28 else ""))
    TABLES["tab_storeforward"] = "\n".join(rows)
    rows = []
    for days, tag in ((28, ""), (84, "Long")):
        y = Y[Y.days == days].groupby(["level", "method"])[["covered", "covered_early", "covered_later", "cost"]].mean()
        for m, w, label in (("alone", "Alone", "Integrated"), ("alone_late", "Late", "\\enspace last periods only"), ("years", "Years", "\\enspace yearly rates"),
                            ("shared", "Shared", "Common effect"), ("years_shared", "Both", "\\enspace yearly rates")):
            for g, k in ((0.95, "Low"), (0.99, "")):
                r = y.loc[g, m]
                N["sy" + w + k + tag], N["sy" + w + "Early" + k + tag], N["sy" + w + "Later" + k + tag] = (f"{100 * x:.1f}" for x in (r.covered, r.covered_early, r.covered_later))
                if np.isfinite(r.cost):
                    N["sy" + w + "Cost" + k + tag] = signed(100 * r.cost)
                    N["sy" + w + "Less" + k + tag] = f"{-100 * r.cost:.1f}"
            cells = [" & ".join("--" if not np.isfinite(x) else f"{100 * x:.1f}" for x in y.loc[g, m][["covered", "covered_early", "covered_later"]]) for g in (0.95, 0.99)]
            c = y.loc[0.95, m].cost
            rows.append(f"{days if m == 'alone' else ''} & {label} & {cells[0]} & {cells[1]} & {'--' if not np.isfinite(c) else '0' if m == 'alone' else signed(100 * c)}" + r"\\" + (r"\addlinespace" if m == "years_shared" and days == 28 else ""))
        a = Y[(Y.days == days) & (Y.method == "alone") & (Y.level == 0.95)]
        N["syWorse" + tag] = WORDS[int((a.covered_early < a.covered_later).sum())]
    N["syYearsMoreLow"] = f"{float(N['syYearsLow']) - float(N['syAloneLow']):.1f}"
    # orders per machine and period, last three years over the first three
    from stores import load
    change = []
    for y, parts, _ in load(28).values():
        rate = lambda z: z[parts].to_numpy().sum() / z.n.sum()
        change.append(rate(y[y.block >= y.block.max() - 38]) / rate(y[y.block < 39]))
    print("orders per machine, last three years over the first", np.round(change, 2))
    N["syFell"], N["syRose"] = WORDS[sum(c < 0.8 for c in change)], WORDS[sum(c > 1.25 for c in change)]
    N["syFellMost"], N["syFellLeast"] = (f"{100 * (1 - v):.0f}" for v in (min(change), max(c for c in change if c < 0.8)))
    TABLES["tab_storeyears"] = "\n".join(rows)
    t, e, v = (x[x.days == 28] for x in (T, E, V))
    a, b = (t[t.level == g].set_index("fleet") for g in (0.95, 0.99))
    c = e[(e.target == 0.95) & (e.full == 0)].set_index(["fleet", "T"]).cost
    s = v[v.against == "shared"].set_index(["fleet", "level"]).saving
    TABLES["tab_stores"] = "\n".join(
        f"{name(n)} & {int(r.machines)} & {int(r.periods)} & {r['mean']:.1f} & {r.load:.1f} & {r.theta:.2f} ({r.theta_apart:.2f}) & {r.theta_model:.2f} ({r.theta_model_apart:.2f}) & {two(r.star)} & {two(b.star[n])} & "
        f"{100 * c[n, 10]:.1f} & {100 * c[n, 20]:.1f} & {100 * s[n, 0.95]:.1f} & {100 * s[n, 0.99]:.1f}" + r"\\" for n, r in a.iterrows())


def worked():
    """The small example of the break-even record."""
    from record_check import SHARES, lognormal_problem

    x = lognormal_problem(np.array([0.5, 1, 2]), np.array([4.0, 3, 2]), 0.6, 0.95)
    G = x.other_loads(False)[0]
    apart, theta = (together(x.true, x.plan, c) for c in (x.aim[0], x.aim[1 + SHARES.index(0.5)]))
    N["wxPlan"] = "{}, {} and {}".format(*map(int, x.plan))
    N["wxSpent"] = f"{100 * sum(1 - l.cdf(int(k)) for l, k in zip(x.true, x.plan)):.1f}"
    N["wxLoad"], N["wxDivide"], N["wxApart"], N["wxTheta"], N["wxGain"] = f"{G:.1f}", f"{1 + G / 50:.2f}", f"{apart:.3f}", f"{theta:.3f}", f"{theta / apart:.3f}"
    N["wxStar"] = num(float(f"{break_even(G, theta, apart):.2g}"))


def against():
    """Cost of the joint plan of the mining fleets against the two plans that ignore the dependence."""
    V, E, M, P = (read(f"summary_machines_{k}.csv") for k in ("value", "equal", "more", "pairs"))
    v, e, f = (read(f"summary_stores_{k}.csv") for k in ("value", "equal", "forward"))
    show = lambda m, lo, hi: f"{signed(100 * m)} ({signed(100 * lo)} to {signed(100 * hi)})"

    def halves(x, col):
        x = x[(x.method == "joint") & (x.get("against", "shared") == "shared") & (x.get("full", 1) == 1)]
        return lambda days, g: (lambda y: show(y.mean(), *t_interval(y)) + ("" if y.count() == 8 else f" [{y.count()}]"))(col(x[(x.days == days) & (x[g[0]] == g[1])]))

    def ahead(x):
        x = x[x.method == "joint"].set_index(["days", "level"])
        return lambda days, g: show(*(x.loc[(days, g[1]), "same_cover" + k] for k in ("", "_lo", "_hi")))

    pair = P.set_index(["days", "level"])
    saved = lambda x: halves(x, lambda y: -y.saving)
    dearer = lambda x: halves(x, lambda y: y.cost)
    machine, store = "Each machine", "Each fleet"
    first = [(machine, "Halves", saved(V), "level"), (machine, "Forward", lambda days, g: show(*(-pair.loc[(days, g[1]), "cost" + k] for k in ("", "_hi", "_lo"))), "level"), (store, "Halves", saved(v), "level")]
    second = [(machine, "Halves", dearer(E), "target"), (machine, "Forward", ahead(M[M.test == "against yearly"]), "level"), (store, "Halves", dearer(e), "target"), (store, "Forward", ahead(f), "level")]
    rows = []
    for title, block in (("Against the independence plan of the same model, same nominal target", first), ("Against the plan of the plain model, equal observed cover", second)):
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}}\\")
        for who, test, value, col in block:
            rows += [f"{who} & {test} & {days} & " + " & ".join(value(days, (col, g)) for g in (0.95, 0.99)) + r"\\" for days in (84, 28)]
        rows[-1] += r"\addlinespace" if block is first else ""
    TABLES["tab_against"] = "\n".join(rows)


def ship():
    d = read("ship_case.csv")
    x = json.load(open(os.path.join(V3, "ship_case_extra.json")))
    src = json.load(open(os.path.join(HERE, "..", "data", "v2", "ship_cases.json"), encoding="utf-8"))
    par = json.load(open(os.path.join(HERE, "..", "analysis", "fleet_params.json"), encoding="utf-8"))["products"]
    names = dict(cabin_led_driver="Cabin lighting driver", cabin_usb_psu="Cabin USB supply", fancoil_ec_drive="Fan-coil drive",
                 public_led_driver="Public-area lighting driver", galley_smps="Galley power supply",
                 exterior_led_driver="Exterior lighting driver", technical_vfd="Technical variable-speed drive")
    base = d[(d.sigma == 0.6) & (d.level == 0.99)].set_index("days")
    plan = {k: base.robust[k].split() for k in base.index}
    rows = []
    for i, p in enumerate(src["products"]):
        rows.append(f"{names[p]} & {num(src['installed'][i])} & {par[p]['mtbf_h'] / 1e6:.2f} & {14 * src['failures_per_day'][i]:.2f} & "
                    f"{src['cost'][i]:.1f} & " + " & ".join(plan[k][i] for k in (7, 14, 28, 56)) + r"\\")
    rows.append(r"\midrule")
    rows.append(f"Total & {num(sum(src['installed']))} & & {14 * sum(src['failures_per_day']):.2f} & & "
                + " & ".join(str(int(base.units[k])) for k in (7, 14, 28, 56)) + r"\\")
    TABLES["tab_ship"] = "\n".join(rows)
    v = [("Independence", "cost", "cover_lo"), ("Bonferroni", "bonferroni_cost", "floor"),
         ("Quantiles", "quantile_cost", "quantile_cover"), ("Poisson, same mean", "poisson_cost", "poisson_cover"),
         (r"Dependence known, $f=0.5$", "cost_f0.5", "cover_f0.5"), (r"Dependence known, $f=1$", "cost_f1", "cover_f1")]
    assert (base.robust == base.bonferroni).all()                       # `floor` belongs to the independence plan
    TABLES["tab_variants"] = "\n".join(f"{name} & " + " & ".join(f"{base[c][k]:.1f} & {100 * base[j][k]:.2f}" for k in (7, 14, 28, 56)) + r"\\" for name, c, j in v)
    for k, w in ((7, "A"), (14, "B"), (28, "C"), (56, "D")):
        N["shCost" + w], N["shUnits" + w] = f"{base.cost[k]:.1f}", str(int(base.units[k]))
    g = d[d.level == 0.99]
    N["shN"] = str(len(d))
    assert d["done_f0.5"].all() and d.done_f1.all()                     # "proves these plans optimal"
    N["shHalfB"] = f"{100 * (1 - base['cost_f0.5'] / base.cost).max():.1f}"
    N["shUnusedB"], N["shMeanB"] = f"{base.unused[14]:.0f}", f"{base.total[14]:.1f}"
    for k, z in zip("ABCD", x["two_targets"]):
        N["shTwo" + k], N["shTwoUnits" + k], N["shTwoJoint" + k] = f"{z['cost']:.1f}", str(z["units"]), pct(z["joint"])
    fr = {(z["sigma"], z["level"]): z for z in x["frontier"]}
    N["shFrA"], N["shFrB"] = f"{fr[0.6, 0.8]['cost']:.1f}", f"{fr[0.6, 0.9]['cost']:.1f}"
    N["shBonf"] = f"{100 * (g.bonferroni_cost / g.cost - 1).max():.1f}"
    N["shHalf"], N["shFull"] = f"{100 * (1 - g['cost_f0.5'] / g.cost).max():.0f}", f"{100 * (1 - g.cost_f1 / g.cost).max():.0f}"
    N["shFullB"] = f"{100 * (1 - base.cost_f1 / base.cost).max():.0f}"
    N["shQuantLo"], N["shQuantHi"] = pct(g.quantile_cover.min()), pct(g.quantile_cover.max())
    N["shPoisLo"], N["shPoisHi"] = pct(g.poisson_cover.min()), pct(g.poisson_cover.max())
    N["shPoisB"], N["shPoisD"] = pct(base.poisson_cover[14]), pct(base.poisson_cover[56])
    N["shQuantB"], N["shQuantD"] = pct(base.quantile_cover[14]), pct(base.quantile_cover[56])
    N["shCoverB"], N["shShortB"] = f"{100 * base.cover_lo[14]:.2f}", f"{base.shortage[14]:.3f}"
    N["shEvLo"], N["shEvHi"] = pct(g.cover_with_events.min()), pct(g.cover_with_events.max())
    N["shEvB"], N["shEvCostB"] = pct(base.cover_with_events[14]), f"{base.event_robust_cost[14]:.1f}"
    N["shEvChanceB"] = pct(base.event_chance[14])
    N["shRateB"] = pct(base.cover_rate_125[14])
    N["shWideLo"], N["shWideHi"] = pct(g.cover_wider.min()), pct(g.cover_wider.max())
    s = d[(d.days == 14) & (d.sigma == 0.6)].set_index("level").cost
    N["shLevA"], N["shLevB"], N["shLevD"] = f"{s[0.95]:.1f}", f"{s[0.975]:.1f}", f"{s[0.999]:.1f}"
    N["shRise"], N["shRiseMore"] = f"{100 * (s[0.99] / s[0.95] - 1):.0f}", f"{100 * (s[0.999] / s[0.99] - 1):.0f}"
    import ship_case as sc
    from jointspares import poisson_lognormal
    q = np.array(base.robust[14].split(), dtype=int)
    i = [k for k, n in enumerate(sc.SHIP["products"]) if n in ("fancoil_ec_drive", "technical_vfd")]
    N["shDriveCost"] = f"{(sc.COST * q)[i].sum():.0f}"
    N["shDriveCover"] = pct(np.prod([poisson_lognormal(sc.RATE[k] * 14, 0.6).cdf(q[k]) for k in i]))
    sg = d[(d.days == 14) & (d.level == 0.99)].set_index("sigma").cost
    N["shSigLow"], N["shSigHigh"] = f"{sg[0.3]:.1f}", f"{sg[1.2]:.1f}"
    b = {round(r["budget"], 1): r["cover"] for r in x["budget"]}
    N["shBudForty"], N["shBudFifty"], N["shBudEighty"] = pct(b[40.0]), pct(b[50.0]), pct(b[80.0])
    N["shVolume"] = f"{x['base']['volume']:.1f}"
    st = {r["limit"]: r for r in x["storage"]}
    N["shStoreA"], N["shStoreB"] = pct(st[100]["cover"]), pct(st[80]["cover"])
    b, st = x["budget"], x["storage"]
    TABLES["tab_storage"] = "\n".join(
        (f"{b[i]['budget']:g} & {b[i]['cost']:.1f} & {100 * b[i]['cover']:.1f}" if i < len(b) else " & & ") + " & "
        + (f"{st[i]['limit']} & {st[i]['cost']:.1f} & {100 * st[i]['cover']:.1f}" if i < len(st) else " & & ") + r"\\" for i in range(max(len(b), len(st))))
    c = x["criticality"]
    N["shCritCost"], N["shCritJoint"] = f"{c['cost']:.1f}", pct(c["joint"])


def fleets():
    T, Q, D = read("summary_fleets.csv"), read("summary_fleets_new.csv"), read("summary_fleets_paired.csv")
    order = ["well specified", "realised conditions", "heavy tails", "common stress", "operational", "sparse record", "wide spreads", "changing rates", "datasheet valid"]
    names = dict(zip(order, ["Well specified", "Realised conditions", "Heavy tails", "Common stress", "Operational", "Sparse record", "Wide spreads", "Changing rates", "Datasheets valid"]))
    cols = ["datasheet", "scaled", "glm", "pooled", "gamma", "plugin", "coef", "full"]
    t = T[T.level == 0.99].set_index(["scenario", "method"])
    for tag, c, f in (("a", "cover", lambda v: f"{100 * v:.1f}"), ("b", "ok", lambda v: f"{100 * v:.0f}"), ("c", "extra_med", lambda v: f"{v:.2f}"), ("d", "extra_p95", lambda v: f"{v:.2f}"), ("e", "extra", lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}")):
        TABLES["tab_fleets_" + tag] = "\n".join(names[s] + " & " + " & ".join(f(t[c][s, m]) for m in cols) + r"\\" for s in order)
    rng = lambda m, c="cover", k=order, d=1: (f"{100 * min(t[c][s, m] for s in k):.{d}f}", f"{100 * max(t[c][s, m] for s in k):.{d}f}")
    field = [s for s in order if s != "datasheet valid"]
    N["flDsLo"], N["flDsHi"] = rng("datasheet", k=field)
    N["flDsValid"] = f"{100 * t.cover['datasheet valid', 'datasheet']:.1f}"
    N["flScLo"], N["flScHi"] = rng("scaled", k=field)
    for k, m in (("Glm", "glm"), ("Nb", "pooled"), ("Gam", "gamma"), ("Plug", "plugin"), ("Coef", "coef"), ("Full", "full"), ("Quant", "full_quant")):
        N["fl" + k + "Lo"], N["fl" + k + "Hi"] = rng(m)
    for k, m in (("Nb", "pooled"), ("Plug", "plugin"), ("Coef", "coef"), ("Full", "full")):
        N["flOk" + k + "Lo"], N["flOk" + k + "Hi"] = rng(m, "ok", d=0)
    ex = [t.extra_med[s, "full"] for s in order]
    N["flSparseMean"], N["flSparseMed"] = f"{t.extra['sparse record', 'full']:.1f}", f"{t.extra_med['sparse record', 'full']:.2f}"
    N["flSparseMax"] = num(t.extra_max["sparse record", "full"])
    N["flCoefWorst"] = num(t.extra_max["sparse record", "coef"])
    N["flExtraLo"], N["flExtraHi"] = f"{100 * (min(ex) - 1):.0f}", f"{100 * (max(ex) - 1):.0f}"
    p = D[D.level == 0.99].set_index(["scenario", "method"])
    j = p.xs("full_joint", level=1)
    N["flJointCover"] = f"{100 * j.cover.abs().max():.2f}"
    assert j.cost.idxmin() == "sparse record" and j.cost.max() <= 0 and j.cost_med.abs().max() == 0
    N["flJointCost"], N["flJointRest"] = f"{-100 * j.cost['sparse record']:.1f}", f"{-100 * j.cost.drop('sparse record').min():.1f}"
    u = read("raw/fleet_plans_000.csv.gz")
    u = u[(u.scenario == "sparse record") & (u.level == 0.99)].pivot_table(index=["rep", "ship", "mission"], columns="method", values=["units", "cost"])
    worst = u["units"].full.idxmax()
    v = 100 * (1 - u["cost"].full_joint / u["cost"].full)
    N["flJointOdd"], N["flJointEven"] = f"{v.loc[worst[0]].mean():.0f}", f"{v.drop(worst[0]).mean():.1f}"
    u = u["units"].loc[worst]
    N["flWorstFull"], N["flWorstJoint"], N["flWorstKnown"] = num(u.full), num(u.full_joint), num(u.known)
    b = p.xs("full_bonf", level=1)
    N["flBonfCost"] = f"{100 * b.cost.max():.1f}"
    for k, s in (("", "operational"), ("Sparse", "sparse record")):
        for m, z in (("coef", "Coef"), ("plugin", "Plug"), ("pooled", "Nb")):
            r = p.loc[(s, m)]
            N["flD" + z + k] = f"{-100 * r.cover:.2f}"
            N["flD" + z + k + "Ci"] = f"{-100 * r.cover_hi:.2f}--{-100 * r.cover_lo:.2f}"
            N["flC" + z + k] = f"{abs(100 * r.cost):.1f}"
    n = Q[(Q.level == 0.99) & (Q.new == 1)].set_index(["scenario", "method"])
    N["flNewSparseFull"], N["flNewSparseCoef"] = pct(n.cover["sparse record", "full"]), pct(n.cover["sparse record", "coef"])
    N["flNewSparseNb"] = pct(n.cover["sparse record", "pooled"])
    w = T[T.level == 0.95].set_index(["scenario", "method"])
    TABLES["tab_fleets95"] = "\n".join(names[s] + " & " + " & ".join(f"{100 * w.cover[s, m]:.1f}" for m in cols) + r"\\" for s in order)
    TABLES["tab_fleetsnew"] = "\n".join(names[s] + " & " + " & ".join(f"{100 * n.cover[s, m]:.1f}" for m in cols) + r"\\" for s in order)
    i = read("raw/fleet_plans_000_info.csv").groupby("scenario")[["cells", "failures"]].median()
    N["flCells"], N["flFailures"] = num(round(i.cells["operational"], -2)), num(round(i.failures["operational"], -2))
    N["flSparseFailures"] = num(round(i.failures["sparse record"], -1))
    N["flFleets"], N["flMissions"] = str(int(t.groups.min())), num(t.n["operational", "full"])
    N["flTotal"] = str(int(t.groups.min()) * len(order))
    e = read("summary_fleets_equal_cover.csv").set_index(["fleets", "method", "scenario"])
    assert e.left_out.max() == 1                                        # the text speaks of one fleet
    for k, m in (("Sc", "scaled"), ("Glm", "glm"), ("Nb", "pooled"), ("Gam", "gamma"), ("Plug", "plugin"), ("Coef", "coef")):
        v = 100 * e.at_equal_cover["without extreme", m]
        N["flEq" + k + "Lo"], N["flEq" + k + "Hi"] = f"{v.min():.0f}", f"{v.max():.0f}"
    q = e.mean_cost.xs("sparse record", level="scenario")
    N["flAllCoef"], N["flMostCoef"] = (f"{q[w, 'full'] / q[w, 'coef']:.1f}" for w in ("all", "without extreme"))
    N["flAllEq"] = f"{100 * max(e.at_equal_cover['all', m, 'sparse record'] for m in ('glm', 'pooled', 'gamma', 'plugin', 'coef')):.0f}"
    # steps between pairs of predictors that differ in one element, scenarios with wrong datasheets
    c = t.cover.unstack("method").loc[field]
    for k, u, v in (("Factor", "datasheet", "scaled"), ("Reg", "scaled", "glm"), ("Over", "glm", "pooled"), ("Eff", "pooled", "full"), ("Beta", "plugin", "coef"), ("Var", "coef", "full")):
        z = 100 * (c[v] - c[u])
        N["flSt" + k + "Lo"], N["flSt" + k + "Hi"] = f"{z.min():.1f}", f"{z.max():.1f}"
    later = 100 * pd.DataFrame({k: c[v] - c[u] for k, u, v in (("reg", "scaled", "glm"), ("over", "glm", "pooled"), ("eff", "pooled", "full"))})
    N["flStLater"] = f"{later.max().max():.1f}"
    nc = n.loc[("sparse record", "coef")]
    N["flNewCoefCi"], N["flNewFullCi"] = ci(nc, "cover"), ci(n.loc[("sparse record", "full")], "cover")
    low = T[T.level == 0.95].set_index(["scenario", "method"])
    N["flLowFullLo"], N["flLowFullHi"] = (f"{100 * f(low.cover[s, 'full'] for s in order):.1f}" for f in (min, max))
    stress = t.cover["common stress", "full"]
    turn = t.cover.xs("changing rates")
    N["flTurn"], N["flTurnCi"], N["flTurnBest"] = pct(turn["full"]), ci(t.loc[("changing rates", "full")], "cover"), pct(turn[cols].max())
    assert turn[cols].idxmax() == "full"
    wide = t.cover.xs("wide spreads")
    N["flWide"], N["flWideNb"], N["flWideEff"] = pct(wide["full"]), pct(wide["pooled"]), f"{100 * (wide['full'] - wide['pooled']):.1f}"
    N["flWideSc"], N["flWideGlm"] = pct(wide["scaled"]), pct(wide["glm"])
    N["flScen"], N["flField"] = str(len(order)), str(len(field))
    N["flStress"], N["flStressOk"] = pct(stress), f"{100 * t.ok['common stress', 'full']:.0f}"
    N["flStressCi"] = ci(t.loc[("common stress", "full")], "cover")
    N["flVoyLo"], N["flVoyHi"] = rng("full", "ok", d=0)
    assert sum(t.cover[s, "full"] >= 0.99 for s in order) == 7          # "seven of the nine scenarios"


def mission():
    t = read("summary_mission.csv")
    t = t[t.level == 0.99].set_index(["scenario", "method"])
    v = read("summary_mission_saving.csv")
    v = {k: g for k, g in v[v.level == 0.99].groupby("scenario")}
    i = read("raw/fleet_mission_000_info.csv").set_index("scenario")
    a, b = "common stress", "operational"
    assert i.index.value_counts().nunique() == 1
    N["miFleets"], N["miMissions"] = str(int((i.index == a).sum())), num(round(i.missions.median(), -2))
    N["miSd"], N["miOpSd"] = (f"{i.sd_mission[k].median():.2f}" for k in (a, b))
    N["miFull"], N["miWith"], N["miWithCi"] = pct(t.cover[a, "full"]), pct(t.cover[a, "mission"]), ci(t.loc[(a, "mission")], "cover")
    N["miFullTwo"], N["miWithTwo"] = pct(t.cover[a, "full"], 2), pct(t.cover[a, "mission"], 2)
    e = read("summary_mission_equal_cover.csv").set_index(["scenario", "method"]).at_equal_cover
    N["miEqual"], N["miEqualMore"] = f"{100 * e[a, 'full']:.0f}", f"{100 * (e[a, 'full'] - 1):.0f}"
    N["miCost"], N["miOpCost"] = (f"{100 * (t.cost[k, 'mission'] / t.cost[k, 'full'] - 1):.{d}f}" for k, d in ((a, 0), (b, 1)))
    N["miOpCover"] = signed(100 * (t.cover[b, "mission"] - t.cover[b, "full"]), 2)
    N["miPromise"], N["miTrue"], N["miOpPromise"] = f"{100 * v[a].with_effect.mean():.1f}", f"{100 * v[a].true.mean():.1f}", f"{100 * v[b].with_effect.mean():.2f}"
    assert v[a].with_effect.min() > v[b].with_effect.max()              # "without overlap"
    N["miCorr"] = f"{v[a].with_effect.corr(v[a].true):.1f}"
    rows = []
    for k, w in ((a, "Common stress"), (b, "Operational")):
        for m, c, z in (("full", "without", "Integrated"), ("mission", "with_effect", "Integrated, mission effect"), ("known", "true", "Known")):
            r, x = t.loc[(k, m)], 100 * v[k][c]
            rows.append(f"{w if m == 'full' else ''} & {z} & {100 * r.cover:.2f} ({ci(r, 'cover', 2)}) & {r.extra_med:.2f} & {r.cost:.1f} & {x.mean():.2f} ({x.min():.2f}--{x.max():.2f})" + r"\\")
        if k == a:
            rows.append(r"\addlinespace")
    TABLES["tab_mission"] = "\n".join(rows)


def drives():
    s = read("summary_drives.csv").set_index(["group", "days", "method", "level"]).sort_index()
    names = [("one rate", "One rate"), ("own rate", "Item rate"), ("gamma", "Gamma"), ("age", "NB, age only"), ("pooled", "Pooled NB"),
             ("plugin", "Plug-in"), ("coef", r"Fixed-$\sigma$"), ("full", "Integrated"), ("recent", "Recent")]
    four = [("model", 28), ("model", 14), ("family", 28), ("family", 14)]
    minus = lambda x: f"{x:.3f}".replace("-", r"\textminus ")
    rows, low, full = [], [], []
    for m, t in names:
        z = [(s.loc[(g, k, m, 0.99)], s.units[g, k, "full", 0.99]) for g, k in four]
        rows.append(f"{t} & " + " & ".join(f"{100 * a.covered:.1f} ({int(a.misses)}) & {a.units / u:.2f}" for a, u in z) + r"\\")
    rows.append(r"\midrule")
    rows.append("Cluster-periods & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{int(s.n[g, k, 'full', 0.99])}}}" for g, k in four) + r"\\")
    for g, k in four:
        head = f"{'Models' if g == 'model' else 'Capacities'} as items, {k}-day periods"
        r = s.loc[(g, k, "full", 0.99)]
        full.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{head}, {int(r.n)} cluster-periods}}}}\\")
        low.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{head}}}}}\\")
        for m, t in names + [("full_quant", "Integrated, quantile plan"), ("full_bonf", "Integrated, Bonferroni")]:
            r, f = s.loc[(g, k, m, 0.99)], s.loc[(g, k, "full", 0.99)]
            ls = "" if np.isnan(r.log_score) else minus(r.log_score)
            if m not in ("full_quant", "full_bonf"):
                full.append(f"{t} & {int(r.misses)} & {100 * r.covered:.1f} ({ci(r, 'covered', 0)}) & {100 * r.covered_late:.1f} & {r.units:.0f} & {r.units / f.units:.2f} & {ls}" + r"\\")
            c = [s.loc[(g, k, m, v)] for v in (0.80, 0.90, 0.95, 0.99)]
            low.append(f"{t} & " + " & ".join(f"{100 * x.nominal:.1f} & {100 * x.covered:.1f}" for x in c) + r"\\")
        full.append(r"\addlinespace")
        low.append(r"\addlinespace")
    TABLES["tab_drives"], TABLES["tab_drivesfull"], TABLES["tab_drivelevels"] = "\n".join(rows), "\n".join(full[:-1]), "\n".join(low[:-1])
    from drives import CELLS, load
    c = load(28, "model", "2025-07-01")
    a = c[c.hours > 0]
    N["drFailures"], N["drClusters"] = num(a.failures.sum()), str(a.cluster.nunique())
    assert a.cluster.nunique() == 9                                     # "nine clusters"
    N["drModels"] = str(a.ref.nunique())
    N["drUnits"] = num(round(c[c.block == c.block.max()].on_day_one.sum(), -3))
    ep = a[a.ref.str.contains("MG08ACA16TEY")].groupby(["cluster", "block"]).failures.sum().unstack(0)["ams5/31"]
    N["epBefore"] = str(int(ep[ep.index < 0].max()))
    for w, b in zip("ABCD", range(4)):
        N["ep" + w] = str(int(ep[b]))
    f = s.loc[("model", 28, "full", 0.99)]
    N["drTestLong"], N["drBlocksLong"] = str(int(f.n)), str(int(f.groups))
    N["drTestShort"], N["drBlocksShort"] = str(int(s.n["model", 14, "full", 0.99])), str(int(s.groups["model", 14, "full", 0.99]))
    N["drFull"], N["drFullCi"] = pct(f.covered), ci(f, "covered")
    N["drFullMisses"], N["drFullClose"], N["drFullCluster"], N["drFullBlock"] = (str(int(f[c])) for c in ("misses", "close", "worst_cluster", "worst_block"))
    N["drTestFail"], N["drLate"] = num(f.tested + f.late), str(int(f.late))
    for k, m in (("One", "one rate"), ("Own", "own rate"), ("Gam", "gamma"), ("Age", "age"), ("Nb", "pooled"), ("Plug", "plugin"), ("Coef", "coef"), ("Full", "full")):
        r = [s.loc[(g, d, m, 0.99)] for g, d in four]
        u = [100 * (x.units / s.units[g, d, "full", 0.99] - 1) for x, (g, d) in zip(r, four)]
        N["dr" + k + "Lo"], N["dr" + k + "Hi"] = pct(min(x.covered for x in r)), pct(max(x.covered for x in r))
        N["dr" + k + "LateLo"], N["dr" + k + "LateHi"] = pct(min(x.covered_late for x in r)), pct(max(x.covered_late for x in r))
        N["dr" + k + "UnitsLo"], N["dr" + k + "UnitsHi"] = f"{min(u):.0f}".replace("-", r"\textminus "), f"{max(u):.0f}".replace("-", r"\textminus ")
        N["dr" + k + "MissLo"], N["dr" + k + "MissHi"] = str(int(min(x.misses for x in r))), str(int(max(x.misses for x in r)))
    gap = [100 * (s.nominal[g, k, "full", 0.99] - s.covered[g, k, "full", 0.99]) for g, k in four]
    N["drFullLowLo"], N["drFullLowHi"] = (pct(f_(s.covered[g, k, "full", 0.95] for g, k in four)) for f_ in (min, max))
    N["drGapLo"], N["drGapHi"] = f"{min(gap):.1f}", f"{max(gap):.1f}"
    N["drFullMiss"] = f"{100 - 100 * max(s.covered[g, k, 'full', 0.99] for g, k in four):.0f}--{100 - 100 * min(s.covered[g, k, 'full', 0.99] for g, k in four):.0f}"
    N["drMeanFail"], N["drMeanUnits"] = f"{f.tested / f.n:.0f}", f"{f.units:.0f}"
    N["drFullHit"] = str(int(f.clusters_hit))
    r = [s.loc[(g, k, "full", 0.99)] for g, k in four]
    p = [x.p_value for x in r]
    assert max(p) < 0.05                                                # "in the four analyses"
    y = read("summary_drives_tests.csv")
    N["drSizeT"] = f"{100 * y.t_test.max():.1f}"
    N["drSizeCount"] = " and ".join(f"{100 * v:.1f}" for v in y[~y.together].sort_values("blocks")["count"])
    b = [x.p_blocks for x in r]
    assert max(b) < 0.05
    low = [s.loc[(g, k, "full", 0.95)].p_blocks for g, k in four]
    N["drLowPLo"], N["drLowPHi"] = f"{min(low):.2f}", f"{max(low):.2f}"
    low = [s.loc[(g, k, "full", 0.95)] for g, k in four]
    N["drLowTLo"], N["drLowTHi"] = (f"{f_(x.p_value for x in low):.2f}" for f_ in (min, max))
    N["drLowMoreLo"], N["drLowMoreHi"] = (f"{f_(x.misses / (x.n * (1 - x.nominal)) for x in low):.1f}" for f_ in (min, max))
    assert all(s.loc[(g, k, "full", 0.95)].covered_lo < 0.95 < s.loc[(g, k, "full", 0.95)].covered_hi for g, k in four)
    N["drBlockPLo"], N["drBlockPHi"] = f"{min(b):.4f}", f"{max(b):.3f}"
    from summary import many_hits
    g = read(os.path.join("raw", "drives_model_28d_0of1.csv.gz"))
    g = g[(g.method == "full") & (g.level == 0.99) & (g.block > 3)].groupby("block")            # without the Toshiba episode
    hit = g.covered.min() == 0
    N["drNoEpHits"], N["drNoEpN"], N["drNoEpP"] = str(hit.sum()), str(len(hit)), f"{many_hits(hit, (g.nominal.size() - g.nominal.sum())):.3f}"
    N["drBlockHits"], N["drBlockMost"] = str(int(r[0].blocks_hit)), f"{r[0].blocks_most:.1f}"
    w = [s.loc[(g, k, "recent", 0.99)] for g, k in four]
    N["drRecP"] = ", ".join(f"{x.p_blocks:.1g}" if x.p_blocks < 0.01 else f"{x.p_blocks:.2f}" for x in w)
    N["drPLo"], N["drPHi"], N["drUpperLo"], N["drUpperHi"] = f"{min(p):.3f}", f"{max(p):.3f}", pct(min(x.covered_hi for x in r)), pct(max(x.covered_hi for x in r))
    N["drExpect"] = f"{f.n * (1 - f.nominal):.1f}"
    h = read("summary_drives_tail.csv").set_index(["group", "days", "method"]).loc[("model", 28, "full")]
    N["drTail"], N["drTailN"], N["drTailPct"] = str(int(h["sum"])), num(h["size"]), f"{100 * h['sum'] / h['size']:.2f}"
    q = [s.loc[(g, k, "plugin", 0.99)] for g, k in four]
    N["drPlugMoreLo"], N["drPlugMoreHi"] = (str(f_(int(a.misses - b.misses) for a, b in zip(q, r))) for f_ in (min, max))
    N["drPlugLessLo"], N["drPlugLessHi"] = (f"{100 * f_(1 - a.units / b.units for a, b in zip(q, r)):.0f}" for f_ in (min, max))
    assert all(x.d_log_score_hi > 0 for x in q)                         # the score does not separate them
    q = [s.loc[(g, k, "recent", 0.99)] for g, k in four]
    N["drRecLo"], N["drRecHi"] = pct(min(x.covered for x in q)), pct(max(x.covered for x in q))
    N["drRecUnitsLo"], N["drRecUnitsHi"] = (f"{100 * (f_(a.units / b.units for a, b in zip(q, r)) - 1):.0f}" for f_ in (min, max))
    assert all(a.covered >= b.covered for a, b in zip(q, r)) and all(x.d_log_score_lo < 0 < x.d_log_score_hi for x in q)
    w = [s.loc[(g, k, "pooled", 0.99)] for g, k in four]
    assert [x.d_log_score_hi < 0 for x in w] == [False, False, True, True]     # "only for capacities"
    N["drNominal"], N["drFullLate"] = pct(f.nominal), pct(f.covered_late)
    N["drCoefUnitsAbs"] = f"{max(abs(100 * (s.units[g, d, 'coef', 0.99] / s.units[g, d, 'full', 0.99] - 1)) for g, d in four):.1f}"
    w = [s.loc[(g, k, "pooled", 0.99)] for g, k in four]
    N["drScoreLo"], N["drScoreHi"] = f"{-max(x.d_log_score for x in w):.3f}", f"{-min(x.d_log_score for x in w):.3f}"
    j = [abs(s.units[g, d, m, 0.99] / s.units[g, d, "full", 0.99] - 1) for g in ("model", "family") for d in (28, 14) for m in ("full_joint", "full_bonf")]
    N["drJoint"] = f"{100 * max(j):.1f}"
    lo = [s.gap[g, d, "full", v] for g, d in four for v in (0.8, 0.9, 0.95)]
    N["drLowNeg"], N["drLowN"] = str(sum(x < 0 for x in lo)), str(len(lo))
    N["drLowWorst"] = f"{-100 * min(lo):.1f}"
    sh = {(g, d): read(f"drives_shared_{g}_{d}d.csv").iloc[1] for g in ("model", "family") for d in (7, 14, 28)}
    v = [r.shared for r in sh.values()]
    N["drShareLo"], N["drShareHi"] = f"{min(v):.2f}", f"{max(v):.2f}"
    N["drSharePctLo"], N["drSharePctHi"] = f"{100 * min(v):.0f}", f"{100 * max(v):.0f}"
    N["drShareCi"] = f"{min(r.shared_lo for r in sh.values()):.2f}--{max(r.shared_hi for r in sh.values()):.2f}"
    rows = []
    for g in ("model", "family"):
        for d in (7, 14, 28):
            z, r = read(f"drives_shared_{g}_{d}d.csv").criterion, sh[g, d]
            rows.append(f"{'Models' if g == 'model' else 'Capacities'} & {d} & {num(r.cells)} & {z[1] - z[0]:.0f} & {r.sd_cb:.2f} ({r.sd_cb_lo:.2f}--{r.sd_cb_hi:.2f}) & "
                        f"{r.dispersion:.2f} ({r.dispersion_lo:.2f}--{r.dispersion_hi:.2f}) & {r.shared:.2f} ({r.shared_lo:.2f}--{r.shared_hi:.2f})" + r"\\")
    TABLES["tab_shared"] = "\n".join(rows)
    a, b = read("drives_shared_model_28d.csv").criterion
    N["drShareGain"] = f"{b - a:.0f}"
    # plans against the joint law of the model with an effect per cluster and block
    u = {g: s.units[g, 28, "period_joint", 0.99] / s.units[g, 28, "period", 0.99] - 1 for g in ("model", "family")}
    N["drPerModel"], N["drPerFamily"] = f"{-100 * u['model']:.1f}", f"{-100 * u['family']:.1f}"
    N["drPerUnits"] = f"{100 * (s.units['model', 28, 'period', 0.99] / s.units['model', 28, 'full', 0.99] - 1):.0f}"
    N["drPerFamUnits"] = f"{100 * (s.units['family', 28, 'period', 0.99] / s.units['family', 28, 'full', 0.99] - 1):.0f}"
    N["drPerCover"], N["drPerJointCover"] = pct(s.covered["model", 28, "period", 0.99]), pct(s.covered["model", 28, "period_joint", 0.99])
    x, j, k = s.loc[("model", 28, "period", 0.99)], s.loc[("model", 28, "period_joint", 0.99)], s.loc[("model", 28, "full", 0.99)]
    N["drPerMisses"], N["drPerHits"], N["drPerP"] = str(int(x.misses)), str(int(x.blocks_hit)), f"{x.p_blocks:.4f}"
    assert j.misses == x.misses and k.misses > x.misses                 # "has the same misses"
    N["drPerScore"], N["drPerScoreCi"] = signed(x.d_log_score, 3), f"{signed(x.d_log_score_lo, 3)} to {signed(x.d_log_score_hi, 3)}"
    v = read("raw/drives_model_28d_0of1_info.csv").sort_values("block").sd_period.to_numpy()
    N["drPerSdEarly"], N["drPerSdLate"] = f"{v[:7].max():.2f}", f"{np.median(v[7:]):.2f}"
    assert v[7:].min() > 0.25 and v[7:].max() < 0.33                    # "about ... from then on"
    N["drPerFamCover"], N["drPerFamJointCover"] = pct(s.covered["family", 28, "period", 0.99]), pct(s.covered["family", 28, "period_joint", 0.99])


def parameters():
    """Generator parameters with unit and origin: P published, D derived from published values, A assumed."""
    p = json.load(open(os.path.join(HERE, "..", "analysis", "fleet_params.json"), encoding="utf-8"))
    c, w = p["classes"], []
    size = lambda k: "/".join(num(c[x][k]) for x in ("expedition", "midsize", "large", "very_large", "cruiseferry"))
    add = lambda *r: w.append(" & ".join(r) + r"\\")
    add("Ships per class", "/".join(str(x["ships"]) for x in c.values()), "ships", "A", "Expedition, midsize, large, very large, cruise ferry")
    add("Passenger cabins", size("pax_cabins"), "cabins", "P", r"Shipyard fact sheets \citep{fincantieri_laperouse,fincantieri_koningsdam}; press for the very large class \citep{oasis_class}; Wikipedia for the ferry")
    add("Crew cabins", size("crew_cabins"), "cabins", "P/A", "Fact sheets; Wikipedia for the very large class; ferry assumed")
    add("Public-area units", size("public_units"), "units", "A", "1.4 drivers per passenger cabin")
    add("Galley, exterior, technical units", "0.05, 0.2, 0.03", "per cabin", "A", "Ratios to cabins")
    add("Units per cabin", "3 or 2, 1, 1", "units", "A", "Lighting drivers (passenger or crew), USB supply, fan coil")
    m = {k: v["mtbf_h"] / 1e6 for k, v in p["products"].items()}
    add("Time between failures", ", ".join(f"{v:.2f}" for v in m.values()), "$10^6$ h", "P", r"Datasheets, in the order of Table~6 of the paper \citep{meanwell_lpv60,schneider_atv212}; two are close equivalents")
    add("Field factor", f"{p['field_factor']:g}", "--", "A", r"Pooled environment conversion 3.3 \citep{jeong2011}")
    add("Activation energy", f"{p['activation_energy_ev']:g}", "eV", "A", r"Within the 0.35--0.65 eV of the handbook for microcircuits \citep{milhdbk217f}")
    add("Zone temperature at 22$^\\circ$C outside", ", ".join(f"{v:g}" for v in p["zone_temp_base_c"].values()), "$^\\circ$C", "A", "Passenger and crew cabins, public areas, galley, technical spaces")
    add("Outside temperature", "2.6 to 28.9", "$^\\circ$C", "P", "Normals 1991--2020 of the weather services for Nassau, Barcelona, Bergen and Juneau, winter and summer")
    add("Voyage length", "3 to 14; ferry 1 to 2", "nights", "A", r"Mean close to the published 7.0 days \citep{clia2025}")
    add("Occupancy", f"{p['occupancy_mean']:g} ({p['occupancy_sd']:g})", "share", "A", "Mean and standard deviation of occupied cabins")
    add("Powered hours", "10 to 24", "h per day", "A", "By use: lighting, supplies, fan coils, public areas, galley, exterior, technical")
    add("Age at the start", f"{p['age_years'][0]} to {p['age_years'][1]}", "years", "A", "Uniform")
    add("Ageing exponent", f"{p['weibull_shape']:g}", "--", "A", "Weibull shape")
    add("Spread between ships", "0.3", "log rate", "A", "Standard deviation; same for ship--item and manufacturer; 0.6 with wide spreads")
    add("Spread between cells", "0.15", "log rate", "A", "Standard deviation; gamma in the well-specified scenario")
    add("Common stress", "0.6", "log rate", "A", "Scenario of that name; zero elsewhere")
    add("Bad lot", f"{p['lot_factor']:g}", "rate ratio", "A", r"One item, half the ships of a class; bad lots of lighting drivers do occur \citep{halifax2019}")
    add("Swaps logged as failures", "10", r"\%", "A", "Operational scenario and the three derived from it")
    add("Rate change", "0.6", "log rate", "A", "Changing rates only: standard deviation of one lognormal factor per item and manufacturer, from a random day on")
    add("Supply events", "0.2, 1, 4", "per ship-year", "A", "Event study only")
    add("Event severity", "0.05, 0.2, 0.5", r"\% of units", "A", "Event study only")
    add("Relative cost", ", ".join(f"{v['cost']:g}" for v in p["products"].values()), "--", "A", "In the order of Table~6 of the paper")
    TABLES["tab_params"] = "\n".join(w)


def events():
    t = read("summary_events.csv")
    t = t[t.level == 0.99].set_index(["scenario", "method"])
    ms = [("all", "all"), ("all+event", "all+event"), ("split+event", "split+event"), ("split joint", "split joint"), ("split known", "split known")]
    rows = []
    from fleet_study import EVENT_WORLDS
    for s in EVENT_WORLDS:
        nm = s
        if s.startswith("rate"):
            r, v = s.replace("rate ", "").split(", severity ")
            nm = rf"{r} per year, {100 * float(v):g}\%"
        elif s.startswith("untagged"):
            nm = rf"{100 * float(s.split()[1]):.0f}\% untagged"
        else:
            nm = s.capitalize()
        rows.append(nm + " & " + " & ".join(f"{100 * t.cover[s, m]:.1f}" for m, _ in ms) + " & " + " & ".join(f"{100 * t.cover_event[s, m]:.1f}" for m, _ in ms[:3])
                    + " & " + " & ".join(f"{t.extra_med[s, m]:.2f}" for m, _ in ms[:4]) + r"\\")
    TABLES["tab_events"] = "\n".join(rows)
    grid = [s for s in dict.fromkeys(i[0] for i in t.index) if s.startswith("rate")]
    for k, m in (("All", "all"), ("Two", "all+event"), ("Split", "split+event")):
        N["ev" + k + "Lo"], N["ev" + k + "Hi"] = (f"{100 * f(t.cover[s, m] for s in grid):.1f}" for f in (min, max))
        N["evIn" + k + "Lo"], N["evIn" + k + "Hi"] = (f"{100 * f(t.cover_event[s, m] for s in grid):.0f}" for f in (min, max))
        N["evC" + k + "Lo"], N["evC" + k + "Hi"] = (f"{f(t.extra_med[s, m] for s in grid):.2f}" for f in (min, max))
    r = [t.extra_med[s, "all+event"] / t.extra_med[s, "split+event"] - 1 for s in grid]
    N["evTwoMore"] = f"{100 * max(r):.0f}"
    j = [1 - t.extra_med[s, "split joint"] / t.extra_med[s, "split+event"] for s in grid]
    N["evJointLo"], N["evJointHi"] = f"{100 * min(j):.0f}", f"{100 * max(j):.0f}"
    N["evJCoverLo"], N["evJCoverHi"] = (f"{100 * f(t.cover[s, 'split joint'] for s in grid):.1f}" for f in (min, max))
    N["evFleets"] = str(int(t.groups.min()))
    for k, s in (("Ten", "untagged 0.1"), ("Quarter", "untagged 0.25"), ("Half", "untagged 0.5"), ("None", "untagged 1")):
        N["evTag" + k] = pct(t.cover[s, "split+event"])
    N["evTagRef"] = pct(t.cover["rate 1, severity 0.002", "split+event"])


def records():
    t = read("summary_records.csv")
    t = t[t.level == 0.99].set_index("scenario")
    kinds = (("lost", "Failures lost"), ("repeated", "Failures logged twice"), ("swapped", "Booked to another item"), ("hours", "Hours overstated"))
    TABLES["tab_records"] = "\n".join(name + " & " + " & ".join(
        f"{signed(100 * t.d_cover[f'{k} {e:g}'], 2)} ({signed(100 * t.d_cost[f'{k} {e:g}'])})" for e in (0.01, 0.05, 0.10, 0.25)) + r"\\" for k, name in kinds)
    N["rcBase"] = pct(t.cover["none"])
    N["rcLostCover"], N["rcHoursCover"], N["rcSwappedCover"] = (pct(t.cover[k + " 0.25"]) for k in ("lost", "hours", "swapped"))
    N["rcFive"] = f"{100 * max(abs(t.d_cover[k + ' 0.05']) for k, _ in kinds):.1f}"
    N["rcFleets"] = str(int(t.groups["none"]))
    for k, _ in kinds:
        w = k.capitalize()
        N["rc" + w], N["rc" + w + "Cost"] = signed(100 * t.d_cover[k + " 0.25"], 2), f"{100 * abs(t.d_cost[k + ' 0.25']):.0f}"


def priors():
    t = read("summary_priors.csv")
    t = t[t.level == 0.99].set_index(["scenario", "method"])
    rows = []
    for s, nm in (("sparse record", "Sparse record"), ("operational", "Operational")):
        for m, k in (("base", "As in the paper"), ("scale 0.25", "Spreads: scale 0.25"), ("scale 1", "Spreads: scale 1"), ("natural slopes", "Slopes in natural units")):
            r = t.loc[(s, m)]
            rows.append(f"{nm if m == 'base' else ''} & {k} & {100 * r.cover:.1f} & {100 * r.ok:.0f} & {r.extra_med:.2f} & {r.extra_p95:.2f} & {num(r.extra_max, 1)}" + r"\\")
        rows.append(r"\addlinespace")
    TABLES["tab_priors"] = "\n".join(rows[:-1])
    a, b = t.loc[("sparse record", "natural slopes")], t.loc[("sparse record", "base")]
    N["prCover"], N["prMax"], N["prBaseCover"] = pct(a.cover), num(a.extra_max, 1), pct(b.cover)
    N["prBaseMax"], N["prFleets"] = num(b.extra_max), str(int(a.groups))
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(V3, "raw", "fleet_priors_[0-9]*.csv.gz")))])
    x = x[(x.level == 0.99) & (x.scenario == "sparse record")].set_index(["rep", "ship", "mission"])
    k = x[x.method == "base"]
    k = k.cost / x[x.method == "known"].cost.reindex(k.index), k.beyond
    for z, lo, hi in (("Inside", -1, 0), ("Near", 0, 0.5), ("Mid", 0.5, 1)):
        N["pr" + z] = f"{k[0][(k[1] > lo) & (k[1] <= hi)].max():.1f}"
    # ages on record in the fleet with the largest factor
    import fleet_study as fs
    from fleet_world import SCENARIOS, simulate
    w, rep = SCENARIOS["sparse record"], int(k[0].idxmax()[0])
    rng = np.random.default_rng([fs.SEED, list(SCENARIOS).index("sparse record"), rep])
    age = 5 * np.exp(fs.split(fs.prepare(simulate(w, rng)), w, rng)[1].log_age)
    N["prAgeLo"], N["prAgeHi"] = f"{age.min():.0f}", f"{age.max():.0f}"
    N["prTight"], N["prWide"] = pct(t.cover["sparse record", "scale 0.25"]), pct(t.cover["sparse record", "scale 1"])
    N["prTightMed"], N["prWideMed"], N["prBaseMed"] = (f"{t.extra_med['sparse record', k]:.2f}" for k in ("scale 0.25", "scale 1", "base"))
    o = [t.cover["operational", k] for k in ("base", "scale 0.25", "scale 1", "natural slopes")]
    N["prOpLo"], N["prOpHi"] = pct(min(o), 2), pct(max(o), 2)


def planner():
    """Times of the planning program on the reference PC (bench/rpi5/results/pc)."""
    d = os.path.join(HERE, "..", "bench", "rpi5", "results", "pc")
    f = json.load(open(os.path.join(d, "f_offline.json")))
    N["imModel"], N["imFailures"] = f"{f['model_bytes'] / 1000:.0f}", num(f["failures"])
    N["imTrain"], N["imOffline"] = f"{f['train_seconds']:.1f}", f"{f['offline_process']['wall_median']:.1f}"
    g = pd.read_csv(os.path.join(d, "g_replanning.csv")).wall_median
    N["imReplanLo"], N["imReplanHi"] = f"{1000 * g.min():.0f}", f"{1000 * g.max():.0f}"


def draws():
    """Predictive draws against the known law (draws.csv)."""
    d = read("draws.csv")
    g = d.groupby(["problem", "draws", "method"]).agg(cover=("cover", "mean"), sd=("cover", "std"), opt=("optimism", "mean"), excess=("excess", "mean"), short=("short", "mean"))
    rows = []
    for p in ("ship, 7 references", "50 references"):
        for R in (1000, 6000, 24000, 100000):
            a, b = g.loc[(p, R, "counts")], g.loc[(p, R, "rates")]
            rows.append(f"{p[0].upper() + p[1:].replace('references', 'items') if R == 1000 else ''} & {num(R)} & " + " & ".join(
                f"{100 * x.cover:.3f} & {signed(100 * x.opt, 3)} & {100 * x.short:.0f} & {signed(100 * x.excess)}" for x in (a, b)) + r"\\")
        rows.append(r"\addlinespace")
    TABLES["tab_draws"] = "\n".join(rows[:-1])
    N["dwRepeats"] = str(int(d.rep.nunique()))


def estimation():
    t = read("summary_estimation.csv").set_index(["mean", "truth", "S", "M"])
    p = read("summary_estimation_plans.csv").set_index(["mean", "level", "S", "M", "method"]).sort_index()
    SM = [(S, M) for S in (5, 10, 20, 40) for M in (1, 2, 4, 8)]
    rows, plans, few = [], [], []
    for S, M in SM:
        b, h, z = (t.loc[(1.0, k, S, M)] for k in ("both", "ship", "none"))
        rows.append(f"{S if M == 1 else ''} & {M} & {b.failures:.0f} & {signed(b.sd_bias_ml, 2)} & {b.sd_rmse_ml:.2f} & {signed(b.sd_bias_full, 2)} & {b.sd_rmse_full:.2f} & "
                    f"{100 * b.sd_cover:.0f} & {b.f_rmse_ml:.2f} & {b.f_rmse_full:.2f} & {100 * b.f_cover:.0f} & {b.f_width:.2f} & "
                    f"{100 * z.reject_ship:.0f} & {100 * b.reject_ship:.0f} & {100 * h.reject_ship:.0f}" + r"\\")
        for mean, out in ((1.0, plans), (0.25, few)):
            q = lambda m, c: p.loc[(mean, 0.99, S, M, m), c]
            out.append(f"{S if M == 1 else ''} & {M} & {4 * mean * S * M:.0f} & " + " & ".join(pct(q(m, 'cover')) for m in ("plugin", "coef", "full")) + " & "
                       + " & ".join(f"{100 * q(m, 'ok'):.0f}" for m in ("plugin", "coef", "full")) + " & "
                       + " & ".join(f"{q(m, 'extra_med'):.2f}" for m in ("plugin", "coef", "full")) + r"\\")
        if M == 8 and S < 40:
            for out in (rows, plans, few):
                out.append(r"\addlinespace")
    TABLES["tab_estimation"], TABLES["tab_estplans"], TABLES["tab_estplanslow"] = "\n".join(rows), "\n".join(plans), "\n".join(few)
    # size of the record from which the integrated plan is not far too large, at both intensities
    z = p.xs(0.99, level="level").extra_med.unstack("method").reset_index()
    z["fail"] = 4 * z["mean"] * z.S * z.M
    big = z[(z.S >= 20) & (z.fail >= 80)]
    N["esRulePct"], N["esSparsePct"] = f"{100 * (big.full.max() - 1):.0f}", f"{100 * (z[(z.S == 20) & (z.fail == 20)].full.iloc[0] - 1):.0f}"
    y = z[(z.S >= 20) & (z.fail >= 300) & (z["mean"] == 1)]
    N["esFixSave"] = f"{100 * (1 - y.coef / y.full).max():.0f}"
    w = p.xs(0.99, level="level").cover.unstack("method").reset_index()
    N["esFixBigLo"] = pct(w[(w.S >= 20) & (w["mean"] == 1)].coef.min())
    N["esLowCoefLo"], N["esLowCoefHi"] = pct(w[w["mean"] == 0.25].coef.min()), pct(w[w["mean"] == 0.25].coef.max())
    N["esLowPlugLo"], N["esLowPlugHi"] = pct(w[w["mean"] == 0.25].plugin.min()), pct(w[w["mean"] == 0.25].plugin.max())
    N["esLowFullLo"], N["esLowFullHi"] = pct(w[w["mean"] == 0.25].full.min()), pct(w[w["mean"] == 0.25].full.max())
    both, ship, none = (t.loc[1.0].loc[k] for k in ("both", "ship", "none"))
    word = {5: "Five", 10: "Ten", 20: "Twenty", 40: "Forty"}
    for S, w in word.items():
        N["esWidth" + w], N["esPower" + w] = f"{both.f_width[S, 8]:.2f}", f"{100 * both.reject_ship[S, 8]:.0f}"
        N["esPlug" + w], N["esCoef" + w], N["esFull" + w] = (pct(p.loc[(1.0, 0.99, S, 4, m), "cover"]) for m in ("plugin", "coef", "full"))
    N["esSizeLo"], N["esSizeHi"] = f"{100 * none.reject_ship.min():.0f}", f"{100 * none.reject_ship.max():.0f}"
    N["esInLo"], N["esInHi"] = f"{100 * both.f_cover.min():.0f}", f"{100 * both.f_cover.max():.0f}"
    N["esSdInLo"], N["esSdInHi"] = f"{100 * both.sd_cover.min():.0f}", f"{100 * both.sd_cover.max():.0f}"
    f = pd.concat([pd.read_csv(os.path.join(V3, "raw", f"estimation_fits_{m}.csv.gz")) for m in ("1", "0.25")])
    bad = f[f.error.notna()]
    N["esCampaigns"], N["esReps"], N["esRepsLow"] = num(len(f)), str(int(both.reps.max())), str(int(t.loc[0.25].reps.max()))
    N["esNoPlan"], N["esEmpty"], N["esNoPlanMax"] = str(len(bad)), str(int((bad.error == "no failures").sum())), f"{(4 * bad['mean'] * bad.S * bad.M).max():.0f}"
    c = {m: p.xs(m, level="method").loc[(1.0, 0.99)] for m in ("plugin", "coef", "full")}
    for k, m in (("Plug", "plugin"), ("Coef", "coef"), ("Full", "full")):
        N["es" + k + "Lo"], N["es" + k + "Hi"] = pct(c[m].cover.min()), pct(c[m].cover.max())
        N["esX" + k + "Lo"], N["esX" + k + "Hi"] = f"{c[m].extra_med.min():.2f}", f"{c[m].extra_med.max():.2f}"
        N["esOk" + k + "Lo"], N["esOk" + k + "Hi"] = f"{100 * c[m].ok.min():.0f}", f"{100 * c[m].ok.max():.0f}"
        N["esFew" + k], N["esMany" + k] = f"{c[m].extra_med[5, 8]:.2f}", f"{c[m].extra_med[40, 1]:.2f}"      # 160 failures either way
        N["esBig" + k] = f"{c[m].extra_med.loc[20:].max():.2f}"
    N["esBigFullPct"] = f"{100 * (c['full'].extra_med.loc[20:].max() - 1):.0f}"
    raw = pd.read_csv(os.path.join(V3, "raw", "estimation_plans_1.csv.gz"))
    x = raw[raw.level == 0.99].pivot_table(index=["S", "M", "truth", "rep"], columns="method", values="units")
    q = (x["full"] / x["known"]).groupby(["S", "M", "truth"]).median().loc[(5, 1)]
    N["esSmallNone"], N["esSmallLo"], N["esSmallHi"] = f"{q['none']:.2f}", f"{q.drop('none').min():.2f}", f"{q.drop('none').max():.2f}"
    a = pd.read_csv(os.path.join(V3, "raw", "estimation_scales.csv.gz"))
    a = a[a.level == 0.99].assign(extra=lambda d: d.units / d.known).groupby(["S", "M", "scale"]).agg(extra=("extra", "median"), cover=("cover", "mean"))
    for w, c_ in (("Hard", (5, 1)), ("Mid", (5, 4)), ("Easy", (20, 4))):
        for z, v in (("A", 0.25), ("B", 0.5), ("C", 1.0)):
            N["esPrior" + w + z] = f"{a.extra[c_ + (v,)]:.2f}"
    TABLES["tab_scales"] = "\n".join(f"{S} & {M} & " + " & ".join(pct(a.cover[S, M, v]) for v in (0.25, 0.5, 1.0)) + " & "
                                     + " & ".join(f"{a.extra[S, M, v]:.2f}" for v in (0.25, 0.5, 1.0)) + r"\\" for S, M in ((5, 1), (5, 4), (10, 4), (20, 4)))
    k = c["coef"].cover, c["coef"].extra_med, c["coef"].ok, c["full"].ok
    small = [i for i in k[0].index if i[0] == 5]
    N["esCoefSmallLo"], N["esCoefSmallHi"] = (pct(f_(k[0][i] for i in small)) for f_ in (min, max))
    N["esXCoefSmallLo"], N["esXCoefSmallHi"] = (f"{f_(k[1][i] for i in small):.2f}" for f_ in (min, max))
    N["esXFullSmallLo"], N["esXFullSmallHi"] = (f"{f_(c['full'].extra_med[i] for i in small):.2f}" for f_ in (min, max))
    z = p.xs(0.99, level="level")
    for w, m in (("Coef", "coef"), ("Full", "full")):
        a_, b_ = z.loc[(1.0, 5, 1, m)], z.loc[(0.25, 5, 1, m)]
        N["esTail" + w + "Mean"], N["esTail" + w + "Hi"], N["esTail" + w + "Max"] = f"{a_.extra:.1f}", f"{a_.extra_p95:.1f}", f"{a_.extra_max:.0f}"
        N["esTailLow" + w + "Mean"], N["esTailLow" + w + "Hi"], N["esTailLow" + w + "Max"] = f"{b_.extra:.1f}", f"{b_.extra_p95:.1f}", f"{b_.extra_max:.0f}"
    big = lambda v: f"{v:.2f}" if v < 10 else f"{v:.0f}"
    TABLES["tab_esttails"] = "\n".join(
        f"{S if M == 1 else ''} & {M} & " + " & ".join(big(z.loc[(k, S, M, m), c]) for k in (1.0, 0.25) for m in ("coef", "full") for c in ("extra", "extra_p95", "extra_max"))
        + r"\\" + ("\n" + r"\addlinespace" if M == 8 and S < 40 else "") for S, M in SM)
    y = z.xs("coef", level="method").reset_index()
    N["esTailTen"], N["esTailTwenty"] = (f"{y[y.S >= v].extra_max.max():.0f}" for v in (10, 20))
    N["esShortCoefLo"], N["esShortCoefHi"] = (f"{100 * f_(1 - k[2][i] for i in small):.0f}" for f_ in (min, max))
    N["esShortFullLo"], N["esShortFullHi"] = (f"{100 * f_(1 - k[3][i] for i in small):.0f}" for f_ in (min, max))
    y = raw[raw.level == 0.99].groupby(["S", "M", "method"]).cover.agg(["std", "size"])
    N["esSeMax"] = f"{100 * (y['std'] / np.sqrt(y['size'])).max():.2f}"
    N["esWidthMin"], N["esWidthMax"] = f"{both.f_width.min():.2f}", f"{both.f_width.max():.2f}"
    N["esFailMax"] = num(round(both.failures.max(), -1))
    N["esKnown"] = pct(p.xs("known", level="method").loc[(1.0, 0.99)].cover.mean())


def checking():
    """Independent periods needed to tell a cover of 99 % from 97 %, exact binomial test of
    size 5 % and power 80 %: first number that reaches the power and first from which it is
    never lost again, because the power of a discrete test goes up and down."""
    n = np.arange(1, 1001)
    power = binom.sf(binom.isf(0.05, n, 0.01), n, 0.03)
    N["ckHigh"], N["ckSafe"] = str(n[power >= 0.8][0]), str(n[power < 0.8][-1] + 1)


def fits():
    """Largest gradients and smallest effective numbers of points over the fits of each study."""
    raw = lambda f: pd.read_csv(os.path.join(V3, "raw", f))
    e = pd.concat([raw(f"estimation_fits_{m}.csv.gz") for m in ("1", "0.25")])
    p, v, r, o, q = (raw(f"fleet_{k}_000_info.csv") for k in ("plans", "events", "records", "priors", "mission"))
    d = pd.concat([raw(f"drives_{g}_{k}d_0of1_info.csv") for g in ("model", "family") for k in (28, 14)])
    w = pd.concat([raw(f"stores_forward_{k}d_fits.csv") for k in (84, 28)])
    g = pd.concat([raw(f"machines_forward_{k}d_fits.csv") for k in (84, 28)] + [read(f"machines_spread_{k}d.csv") for k in (84, 28)])
    top = lambda t, *c: t[list(c)].max().max()
    low = lambda t, *c: t[list(c)].min().min()
    ess, grad = [c for c in o if c.startswith("ess")], [c for c in o if c.startswith("full_grad")]
    rows = [("Record size", len(e), top(e, "grad_ml"), top(e, "grad_full"), low(e, "ess")),
            ("Fleets, predictors", len(p), top(p, "ml_grad"), top(p, "full_grad"), low(p, "ess")),
            ("Fleets, priors", len(o), None, top(o, *grad), low(o, *ess)),
            ("Fleets, mission effect", len(q), None, top(q, "full_grad", "grad_mission"), low(q, "ess", "ess_mission")),
            ("Fleets, events", len(v), None, top(v, "grad_all", "grad_ordinary"), low(v, "ess_all", "ess_ordinary")),
            ("Fleets, faults", len(r), None, top(r, "full_grad"), low(r, "ess")),
            ("Storage drives", len(d), top(d, "grad_ml"), top(d, "grad", "grad_period"), low(d, "ess", "ess_period")),
            ("Mining fleets, with date", len(g), None, top(g, "grad"), low(g, "ess")),
            ("Mining fleets, one store", len(w), None, top(w, "grad"), low(w, "ess"))]
    TABLES["tab_fits"] = "\n".join(f"{n} & {num(k)} & {'--' if a is None else sci(a)} & {sci(b)} & {c:.0f}" + r"\\" for n, k, a, b, c in rows)
    assert max(x for row in rows for x in row[2:4] if x) < 1e-2 and min(row[4] for row in rows) >= 32
    s = read("verify_starts.csv")
    N["fitStarts"], N["fitStartsGap"] = str(len(s)), sci(s["default"].max())


def seeds():
    d = read("drives_seeds_model_28d.csv").groupby("draws").misses.agg(["min", "max", "mean"])
    for w, R in (("Few", 1000), ("Mid", 4000), ("Many", 20000)):
        N["sd" + w + "Lo"], N["sd" + w + "Hi"], N["sd" + w] = str(int(d["min"][R])), str(int(d["max"][R])), f"{d['mean'][R]:.1f}"


def nuts():
    d, b = read("raw/estimation_nuts.csv"), read("raw/estimation_nuts_large.csv")
    k = ["S", "M", "truth", "rep", "scale", "level"]
    p = d.pivot_table(index=k, columns="method", values=["cover", "units", "sd_mean", "tail"])
    rows = []
    for (s, S, M), g in p.groupby(level=["scale", "S", "M"]):
        a = g.xs(0.99, level="level")
        du = a["units"]["integrated"] / a["units"]["nuts"]
        rows.append(f"{s:g} & {S} & {M} & {len(a)} & " + " & ".join(f"{a[c]['integrated'].mean():.{q}f} & {a[c]['nuts'].mean():.{q}f}" for c, q in (("sd_mean", 2), ("units", 1)))
                    + f" & {du.median():.2f} & {du.min():.2f}--{du.max():.2f} & {100 * a['cover']['integrated'].mean():.2f} & {100 * a['cover']['nuts'].mean():.2f}" + r"\\")
    TABLES["tab_nuts"] = "\n".join(rows)
    main = p.xs(0.5, level="scale").xs(0.99, level="level")
    r = (main["units"]["integrated"] / main["units"]["nuts"]).groupby(level=["S", "M"])
    s = main["sd_mean"]["integrated"].groupby(level=["S", "M"]).mean() / main["sd_mean"]["nuts"].groupby(level=["S", "M"]).mean() - 1
    for w, c in (("Hard", (5, 1)), ("Mid", (5, 4)), ("Easy", (20, 4))):
        N["nuUnits" + w], N["nuSpread" + w] = f"{100 * (r.median()[c] - 1):.0f}", f"{100 * s[c]:.0f}"
        N["nuUnitsMean" + w] = f"{100 * (main['units']['integrated'].loc[c].mean() / main['units']['nuts'].loc[c].mean() - 1):.0f}"
    names = {"sparse fleet": "Sparse fleet", "drives": "Drives, block"}
    q = b.pivot_table(index=["case", "rep", "job", "level"], columns="method", values=["units", "cost"])
    sd = b.pivot_table(index=["case", "rep"], columns="method", values="sd_mean")
    rows = []
    for c in ("sparse fleet", "drives"):
        for i in sorted(b[b.case == c].rep.unique()):
            a, f = q.loc[(c, i)].xs(0.99, level="level"), b[(b.case == c) & (b.rep == i)].iloc[0]
            u = a["units"]
            rows.append(f"{names[c]} {i if c == 'drives' else i + 1} & {num(f.cells)} & {len(a)} & {sd.loc[(c, i), 'integrated']:.2f} & {sd.loc[(c, i), 'nuts']:.2f} & {num(u['integrated'].sum())} & "
                        f"{num(u['nuts'].sum())} & {int((u['integrated'] - u['nuts']).abs().max())} & {f.rhat:.3f} & {f.neff:.0f}" + r"\\")
    TABLES["tab_nutslarge"] = "\n".join(rows)
    fits = pd.concat([d.drop_duplicates(["S", "M", "truth", "rep", "scale"]), b.drop_duplicates(["case", "rep"])])
    N["nuFits"], N["nuBigN"] = str(len(d.drop_duplicates(["S", "M", "truth", "rep", "scale"]))), str(len(b.drop_duplicates(["case", "rep"])))
    N["nuRhat"], N["nuNeff"], N["nuDiv"] = f"{fits.rhat.max():.3f}", f"{fits.neff.min():.0f}", str(int(fits.divergences.sum()))
    N["nuKept"], N["nuTwice"] = num(fits.kept.sum()), str(int((fits.tries > 1).sum()))
    N["nuSec"] = f"{d.drop_duplicates(['S', 'M', 'truth', 'rep', 'scale']).nuts_seconds.median():.0f}"
    z = q.xs(0.99, level="level")["cost"]
    z = (z["integrated"] / z["nuts"] - 1).groupby(level="case")
    N["nuBigCostMax"] = f"{100 * z.apply(lambda v: v.abs().max()).max():.0f}"
    N["nuBigFleet"], N["nuBigDrives"] = (signed(100 * z.mean()[c], 1) for c in ("sparse fleet", "drives"))


def example():
    """The worked example of the supplement: examples/records.csv and mission.csv through the planner."""
    from jointspares.__main__ import plan, train
    d = os.path.join(HERE, "..", "examples")
    rec, mis = pd.read_csv(os.path.join(d, "records.csv")), pd.read_csv(os.path.join(d, "mission.csv"))
    meta, arrays = train(rec, [], ["item", "ship", "ship_ref"])
    out, info = plan(meta, arrays, mis, 0.99)
    safe, _ = plan(meta, arrays, mis, 0.99, any_dependence=True)
    tt = lambda s: r"\texttt{" + str(s).replace("_", r"\_") + "}"
    m = mis.set_index("item")
    TABLES["tab_example"] = "\n".join(f"{tt(r.item)} & {num(m.hours[r.item])} & {num(m.mtbf_h[r.item])} & {m.cost[r.item]:g} & {m.held[r.item]} & {r.expected_demand:.2f} & "
                                      f"{r.stock} & {100 * r.cover:.2f} & {r.to_load}" + r"\\" for r in out.itertuples())
    x = rec[rec.ship.isin(["S01"]) & (rec.mission <= 2)].head(5)
    TABLES["tab_examplerec"] = "\n".join(f"{r.ship} & {r.mission} & {tt(r.item)} & {num(r.hours)} & {num(r.mtbf_h)} & {r.failures} & {tt(r.ship_ref)}" + r"\\" for r in x.itertuples())
    N["exRows"], N["exFailures"], N["exCost"] = str(len(rec)), str(int(rec.failures.sum())), f"{info['cost']:.1f}"
    N["exCover"], N["exAny"], N["exSe"] = f"{100 * info['if_independent']:.2f}", f"{100 * info['any_dependence']:.2f}", f"{100 * info['draws_se']:.2f}"
    assert (safe.stock == out.stock).all()


N["codeTag"] = "v2.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "build"))
    a = ap.parse_args()
    skipped = []
    for f in (theory, worked, record_costs, scaling, dependence, budget, machines, stores, against, ship, fleets, mission, drives, parameters, events, records, priors, planner, draws, estimation, checking, nuts, example, fits, seeds):
        try:
            f()
        except (FileNotFoundError, KeyError, AttributeError, ValueError) as e:       # results still to be computed
            print("skipped", f.__name__, repr(e))
            skipped.append(f.__name__)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "numbers.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write("% written by experiments/paper_numbers.py\n")
        for k, v in N.items():
            assert k.isalpha(), k
            if "nan" in v:                                  # cover never reached by the rule
                continue
            f.write(rf"\newcommand{{\{k}}}{{{v}}}" + "\n")
    for k, v in TABLES.items():
        with open(os.path.join(a.out, k + ".tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write(v + "\n")
    for k, v in N.items():
        print(k, v, sep="\t")
    if skipped:
        sys.exit(f"incomplete: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
