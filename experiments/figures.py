"""
Figures of the paper, drawn from data/v3.

    python figures.py [--out DIR] [NAME ...]

Vector PDF, sized for a 5.3 in text width so that nothing is rescaled. Series are told
apart by marker or line style as well as by colour.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from dependence_value import FRESH  # noqa: E402

V3 = os.path.join(HERE, "..", "data", "v3")
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00a383", "#8a8a8a", "#191919"
RAMP = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "grid.color": "#dddddd", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "lines.linewidth": 1.3, "lines.markersize": 4, "legend.frameon": False, "pdf.fonttype": 42,
                     "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
WIDTH = 5.3
NUMBERED = dict(scaling="Figure_1", records="Figure_2", mining="Figure_3")         # figures of the paper; the others are in the supplement


def read(name):
    return pd.read_csv(os.path.join(V3, name))


def dependence():
    """Saving from knowing the shared fraction, 99 % target, unit costs."""
    d = read("dependence_map.csv")
    d["save"] = 100 * (1 - d.units / d.robust)
    Ps, lams, sig = sorted(d.P.unique()), sorted(d.lam.unique()), (0.6, 0.9, 1.2)
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 3.4), sharex=True, sharey=True, layout="constrained")
    for i, f in enumerate((0.5, 1.0)):
        for j, s in enumerate(sig):
            g = d[(d.level == 0.99) & (d.f == f) & (d.sigma == s)].pivot(index="P", columns="lam", values="save").loc[Ps, lams]
            a = ax[i, j]
            im = a.imshow(g.to_numpy(), cmap=RAMP, vmin=0, vmax=60, aspect="auto", origin="lower")
            for r in range(len(Ps)):
                for c in range(len(lams)):
                    v = g.iloc[r, c]
                    a.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 28 else INK)
            a.set_xticks(range(len(lams)), [f"{x:g}" for x in lams])
            a.set_yticks(range(len(Ps)), Ps)
            a.tick_params(length=0)
            for sp in a.spines.values():
                sp.set_visible(False)
            a.set_title(rf"$f={f:g}$, $\sigma={s:g}$", pad=3)
    fig.supxlabel("Mean demand per item and period", fontsize=8)
    fig.supylabel("Items $P$", fontsize=8)
    b = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.015, extend="max")
    b.set_label("Saving (% of plan cost)")
    b.outline.set_visible(False)
    return fig


def against_theory(a, ms=4.5):
    """Simulated break-even records against the formula, one mark per combination of spread,
    demand, target and shared fraction. Points beyond the records simulated go on the edge."""
    e, r = read("summary_break_even.csv"), read("record_check.csv")
    lo, hi = r[r.kind == "matched"]["T"].agg(["min", "max"])
    a.plot([4, 20000], [4, 20000], "-", color=GREY, lw=0.8)
    for y in (lo, hi):
        a.axhline(y, color=GREY, ls=":", lw=0.8)
    for kind, col, mk, name in (("rates", ORANGE, "s", "known"), ("model", AQUA, "o", "estimated")):
        for level, face in ((0.99, col), (0.95, "white")):
            g = e[(e.kind == kind) & (e.level == level) & e.star.between(4, 20000)]
            a.plot(g.star, g.even.clip(lo / 1.6, 1.6 * hi), ls="", marker=mk, ms=ms, mfc=face, mec=col, mew=0.8, alpha=0.85, label=name if level == 0.99 else None)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(4, 20000)
    a.set_ylim(10, 7000)
    a.set_xticks([10, 100, 1000, 10000], ["10", "100", "$10^3$", "$10^4$"])
    a.set_yticks([25, 100, 500, 2500], ["25", "100", "500", "2500"])
    a.minorticks_off()


def records():
    """Cost of an estimated record against a known dependence, unequal items, and the record at
    which both weigh the same, simulated and by the formula."""
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.7), layout="constrained", gridspec_kw=dict(width_ratios=(1, 1, 1.15)))
    for a, name, plans, col, mk, title in ((ax[0], "check", "matched", ORANGE, "s", "(a) Dispersion known"), (ax[1], "model", "gamma", AQUA, "o", "(b) Dispersion estimated")):
        t, c = read(f"record_{name}.csv"), read(f"dependence_{plans}.csv")
        t, c = t[(t.kind == "matched") & (t.level == 0.99)], c[(c.level == 0.99) & (c.rep >= FRESH)]
        c = c.assign(save=1 - c.plan / c.robust)
        g = 100 * t.groupby("T")[["know", "know_100", "theory", "theory_move"]].mean()
        a.plot(g.index, g.theory_move, "-", color=INK, lw=1, label="Load $G$")
        a.plot(g.index, g.theory, "--", color=INK, lw=0.8, label="Simple load $G_0$")
        a.plot(g.index, g.know, ls="", marker=mk, color=col, label="Simulated")
        a.plot(g.index, g.know_100, ls="", marker=mk, mfc="none", mec=col, mew=0.9, label="Simulated, $f=1$")
        for f, ls in ((1.0, "-"), (0.5, "--"), (0.25, ":")):
            v = 100 * c[c.f == f].save.mean()
            a.axhline(v, color=BLUE, ls=ls, lw=1.1, label="Known $f$" if f == 1 else None)
            a.text(*((3000, v * 1.06, f"$f={f:g}$") if f == 1 else (21, v * 1.06, f"$f={f:g}$")), ha="right" if f == 1 else "left", va="bottom", fontsize=6.5)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_ylim(0.04, 60)
        a.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
        a.set_xticks([25, 100, 500, 2500], ["25", "100", "500", "2500"])
        a.minorticks_off()
        a.set_xlabel("Periods on record, $T$")
        a.set_title(title, loc="left")
        a.grid(axis="y")
    h, l = ax[0].get_legend_handles_labels()
    other = ax[1].get_legend_handles_labels()[0]
    fig.legend([(x, y) if n.startswith("Simulated") else x for x, y, n in zip(h, other, l)], l, loc="outside lower left", ncol=5,
               handler_map={tuple: HandlerTuple(None, pad=0.2)}, handlelength=2, columnspacing=1.2)
    ax[0].set_ylabel("Mean saving (% of cost)")
    a = ax[2]
    against_theory(a, 4)
    a.set_xlabel(r"Predicted, $T^*$ (periods)")
    a.set_ylabel("Simulated (periods)")
    a.set_title("(c) Break-even record", loc="left")
    first = a.legend(title="Dispersion", title_fontsize=6.5, fontsize=6.5, loc="upper left", borderaxespad=0.1, handletextpad=0.1, bbox_to_anchor=(0, 0.82))
    a.add_artist(first)
    marks = [a.plot([], [], ls="", marker="o", ms=4, color=GREY, mfc=face, mew=0.8)[0] for face in (GREY, "white")]
    a.legend(marks, ["99%", "95%"], title="Target", title_fontsize=6.5, fontsize=6.5, loc="lower right", borderaxespad=0.1, handletextpad=0.1, bbox_to_anchor=(1, 0.14))
    return fig


def mining():
    F, E, T, S = (read(f"{n}.csv") for n in ("summary_machines_forward", "summary_machines_equal", "summary_machines_theory", "machines_spread_84d"))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.75), layout="constrained", gridspec_kw=dict(width_ratios=(1.1, 0.8, 1.1)))
    a, F = ax[0], F[F.days == 84]
    x0 = np.arange(4)
    for k, (m, name, col, mk) in enumerate((("full", "Integrated", BLUE, "o"), ("plugin", "Plug-in", AQUA, "^"), ("gamma", "Gamma", GREY, "D"), ("part", "Item rate", ORANGE, "s"))):
        g = F[F.method == m].sort_values("level")
        y = 100 * (g.covered - g.level)
        a.errorbar(x0 + 0.17 * (k - 1.5), y, yerr=[100 * (g.covered - g.covered_lo), 100 * (g.covered_hi - g.covered)], ls="", marker=mk, color=col,
                   elinewidth=0.9, label=name)
    a.axhline(0, color=INK, ls="--", lw=0.8)
    a.set_xticks(x0, ["80", "90", "95", "99"])
    a.set_xlabel("Target cover (%)")
    a.set_ylabel("Observed minus target (points)")
    a.set_title("(a) Forward test", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=0.8, handletextpad=0.3)
    a = ax[1]
    S = S.iloc[::-1].reset_index(drop=True)
    a.errorbar(S.within, S.index, xerr=[S.within - S.within_lo, S.within_hi - S.within], ls="", marker="o", color=BLUE, elinewidth=0.9)
    a.set_yticks(S.index, [f.replace("dozer", "Dozers").replace("truck", "Trucks") for f in S.fleet])
    a.set_xlim(0, 0.6)
    a.set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
    a.set_xlabel("Shared fraction $f$")
    a.set_title("(b) Dependence", loc="left")
    a.grid(axis="x")
    a = ax[2]
    e = E[(E.days == 84) & (E.target == 0.95)]
    g = 100 * e[(e.method == "alone") & (e.full == 0)].groupby("T").cost.agg(["mean", "min", "max"])
    g = g[e[(e.method == "alone") & (e.full == 0)].groupby("T").fleet.nunique() == e.fleet.nunique()]
    a.fill_between(g.index, g["min"], g["max"], color=ORANGE, alpha=0.18, lw=0)
    a.plot(g.index, g["mean"], "-", color=ORANGE, marker="s", label="Observed")
    t = T[(T.days == 84) & (T.level == 0.95)]
    a.plot(g.index, [100 * t[f"cost_{n}_rel"].mean() for n in g.index], ":", color=INK, lw=1.2, label="Predicted by $G$")
    j = 100 * E[(E.days == 84) & (E.target == 0.95) & (E.method == "joint") & (E.full == 1)].cost
    a.axhspan(j.min(), j.max(), color=BLUE, alpha=0.18, lw=0)
    a.axhline(j.mean(), color=BLUE, ls="--", label="Joint plan, half the record")
    a.set_xscale("log")
    a.set_ylim(-4, 54)
    a.set_xticks([10, 50, 200], ["10", "50", "200"])
    a.minorticks_off()
    a.set_xlabel("Machine-periods on record")
    a.set_ylabel("Extra cost (%)")
    a.set_title("(c) Price of a record", loc="left")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), handletextpad=0.4)
    for a in (ax[0], ax[2]):
        a.grid(axis="y")
    return fig


@plt.rc_context({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11.5})
def graphical():
    """Graphical abstract, to be read at a width of 13 cm."""
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 4.0), layout="constrained", gridspec_kw=dict(width_ratios=(1.35, 1, 1)))
    a = ax[0]
    for y, w, col, text in ((2, 1.0, GREY, "independent demands,\nexact rates"), (1, 1.35, BLUE, r"shortages that coincide: $\times\,\theta$"),
                            (0, 0.7, ORANGE, r"rates from $T$ periods: $\div\,(1+G/T)$")):
        a.barh(y, w, height=0.32, color=col)
        a.text(0, y + 0.2, text, fontsize=13, va="bottom", zorder=3, bbox=dict(fc="white", ec="none", pad=1))
    a.plot([1, 1], [-0.25, 2.25], color=INK, ls="--", lw=0.8)
    a.set_xlim(0, 1.6)
    a.set_ylim(-0.6, 2.95)
    a.axis("off")
    a.text(0, -0.55, r"Worth the same at $T^*\approx G/(\theta-1)$", fontsize=14, weight="bold")
    a.set_title("Shortage risk a plan may spend", loc="left")
    a = ax[1]
    against_theory(a, 4.5)
    a.set_xlabel(r"Predicted $T^*$ (periods)")
    a.set_ylabel("Simulated (periods)")
    a.set_title("Break-even record", loc="left")
    a.legend(title="Dispersion", title_fontsize=11, fontsize=11, loc="upper left", borderaxespad=0.1, handletextpad=0.1, bbox_to_anchor=(0, 0.83))
    a = ax[2]
    E = read("summary_machines_equal.csv")
    e = E[(E.days == 84) & (E.target == 0.95)]
    g = 100 * e[(e.method == "alone") & (e.full == 0) & (e["T"] <= 200)].groupby("T").cost.mean()
    a.plot(g.index, g, "-", color=ORANGE, marker="s", label="Short record")
    a.axhline(100 * e[(e.method == "joint") & (e.full == 1)].cost.mean(), color=BLUE, ls="--", label="Joint plan")
    a.set_xscale("log")
    a.set_xticks([10, 50, 200], ["10", "50", "200"])
    a.minorticks_off()
    a.set_ylim(0, 40)
    a.set_xlabel("Machine-periods on record")
    a.set_ylabel("Cost over half the record (%)")
    a.set_title("Mining fleets, 95% target", loc="left")
    a.legend(loc="upper right", borderaxespad=0.1)
    return fig


def scaling():
    s = read("scaling.csv")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
    a = ax[0]
    for col, name, c, m, ls in (("core_sec", "Core algorithm", BLUE, "o", "-"), ("dp_sec", "Dynamic programme", GREY, "D", "-."), ("milp_sec", "HiGHS", ORANGE, "s", "--")):
        g = s.groupby("P")[col]
        a.plot(g.median().index, g.median(), ls, color=c, marker=m, label=name)
        a.fill_between(g.median().index, g.quantile(0.1), g.quantile(0.9), color=c, alpha=0.15, lw=0)
    b = s[s.bnb_sec.notna()].groupby("P").bnb_sec
    a.plot(b.median().index, b.median(), ":", color=AQUA, marker="^", label="Branch and bound")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks([2, 4, 10, 25, 50, 100, 250], ["2", "4", "10", "25", "50", "100", "250"])
    a.minorticks_off()
    a.set_xlabel("Items $P$")
    a.set_ylabel("Time (s)")
    a.set_title("(a) Time to the optimum", loc="left")
    a.grid(axis="y")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=1.0, handlelength=2.2)
    a = ax[1]
    Ps = sorted(s.P.unique())
    for num, name, c, m, ls in (("equal_cost", "Equal levels", ORANGE, "s", "--"), ("greedy_cost", "Marginal analysis", BLUE, "o", "-"),
                                ("bonf_cost", "Bonferroni plan", AQUA, "^", ":")):
        x = 100 * (s[num] / s.core_cost - 1)
        q = x.groupby(s.P).quantile(0.9)
        a.plot(Ps, q.loc[Ps], ls, color=c, marker=m, label=name)
    a.set_xscale("log")
    a.set_xticks([2, 4, 10, 25, 50, 100, 250], ["2", "4", "10", "25", "50", "100", "250"])
    a.minorticks_off()
    a.set_yscale("symlog", linthresh=1)
    a.set_yticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    a.set_ylim(-0.1, 100)
    a.set_xlabel("Items $P$")
    a.set_ylabel("Extra cost, 90th percentile (%)")
    a.set_title("(b) Cost above the optimum", loc="left")
    a.grid(axis="y")
    a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=2, columnspacing=1.0, handlelength=2.2)
    return fig


def fleets():
    """Cover against cost: the plans of each predictor for 95 and 99 %, joined."""
    t = read("summary_fleets_frontier.csv").set_index(["scenario", "method", "level"]).sort_index()
    show = [("operational", "Operational"), ("sparse record", "Sparse record"), ("changing rates", "Changing rates")]
    style = (("scaled", "Scaled", GREY, "D", ":"), ("pooled", "Pooled NB", ORANGE, "s", "--"),
             ("coef", r"Fixed $\sigma$", AQUA, "^", "-."), ("full", "Integrated", BLUE, "o", "-"))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharex=True, sharey=True, layout="constrained")
    for a, (s, title) in zip(ax, show):
        for m, name, c, mk, ls in style:
            r = t.loc[(s, m)].loc[[0.95, 0.99]]
            a.plot(r.cost, -np.log10(1 - r.cover), ls, color=c, marker=mk, label=name)
        a.axhline(2, color=INK, lw=0.7, ls=(0, (4, 3)))
        a.set_title(title, loc="left")
        a.grid(axis="y")
    lv = [0.9, 0.95, 0.98, 0.99]
    ax[0].set_yticks([-np.log10(1 - v) for v in lv], [f"{100 * v:g}" for v in lv])
    ax[0].set_ylabel("Mean joint cover (%)")
    ax[1].set_xlabel("Median cost relative to the known law at 99%")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    return fig


def ship():
    """Cost of the target for one ship, and the effect of a lower target for the items that stop nothing."""
    x = json.load(open(os.path.join(V3, "ship_case_extra.json")))
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained")
    a = ax[0]
    f = pd.DataFrame(x["frontier"])
    for s, c, mk, ls in ((1.2, ORANGE, "s", "--"), (0.6, BLUE, "o", "-"), (0.3, AQUA, "^", ":")):
        g = f[f.sigma == s].sort_values("level")
        a.plot(-np.log10(1 - g.level), g.cost, ls, color=c, marker=mk, label=rf"$\sigma={s:g}$")
    lv = [0.8, 0.9, 0.95, 0.99, 0.999]
    a.set_xticks([-np.log10(1 - v) for v in lv], [f"{100 * v:g}" for v in lv])
    a.set_ylim(0, None)
    a.set_xlabel("Joint target (%)")
    a.set_ylabel("Relative cost")
    a.set_title("(a) One target", loc="left")
    a.grid(axis="y")
    a.legend()
    a = ax[1]
    z = pd.DataFrame(x["two_targets"])
    k = np.arange(len(z))
    a.bar(k, z.cost_drives, 0.6, color=BLUE, label="Two drives, 99.5%")
    a.bar(k, z.cost - z.cost_drives, 0.6, bottom=z.cost_drives, color=ORANGE, edgecolor="white", lw=1, label="Five others")
    a.axhline(x["base"]["cost"], color=INK, lw=0.7, ls=(0, (4, 3)))
    for i, v in zip(k, z.cost):
        a.text(i, max(v, x["base"]["cost"]) + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(k, [f"{100 * v:g}" for v in z.rest])
    a.set_ylim(0, 100)
    a.set_xlabel("Target of the five others (%)")
    a.set_title("(b) Two targets", loc="left")
    a.grid(axis="y")
    a.legend(loc="upper center", ncol=2, columnspacing=0.8, handletextpad=0.4)
    return fig


def drives():
    s, p = read("summary_drives.csv"), read("summary_drives_pit.csv")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.3), layout="constrained", width_ratios=(1, 1, 1))
    style = (("own rate", "Own rate", GREY, "D", ":"), ("pooled", "Pooled NB", ORANGE, "s", "--"), ("full", "Integrated", BLUE, "o", "-"))
    for a, g, title in ((ax[0], "model", "(a) Models, 28 days"), (ax[1], "family", "(b) Capacities, 28 days")):
        t = s[(s.group == g) & (s.days == 28)]
        for k, (m, name, c, mk, ls) in enumerate(style):
            r = t[t.method == m].sort_values("level")
            x = 100 * r.level + 0.35 * (k - 1)
            a.errorbar(x, 100 * r.covered, yerr=[100 * (r.covered - r.covered_lo), 100 * (r.covered_hi - r.covered)], fmt=mk + ls,
                       color=c, ms=4, elinewidth=0.7, lw=1, label=name)
        a.plot([79, 100], [79, 100], color=INK, lw=0.7, ls=(0, (4, 3)))
        a.set_xticks([80, 90, 95, 99])
        a.set_ylim(28, 101)
        a.set_xlabel("Target (%)")
        a.set_title(title, loc="left")
        a.grid(axis="y")
    ax[0].set_ylabel("Periods covered (%)")
    a = ax[2]
    for m, name, c, mk, ls in style:
        r = p[(p.group == "model") & (p.days == 28) & (p.method == m)].sort_values("lo")
        a.step(np.r_[r.lo, 1.0], np.r_[r.density, r.density.iloc[-1]], ls, where="post", color=c, lw=1.2)
    a.axhline(1, color=INK, lw=0.7, ls=(0, (4, 3)))
    a.set_xlabel("Probability integral transform")
    a.set_ylabel("Density")
    a.set_ylim(0, None)
    a.set_title("(c) Marginals, 28 days", loc="left")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    return fig


def estimation():
    """What S assets with M missions each say about the shared fraction and about the plan."""
    t = read("summary_estimation.csv")
    t = t[(t["mean"] == 1.0) & (t.truth == "both")]
    p = read("summary_estimation_plans.csv")
    p = p[(p["mean"] == 1.0) & (p.level == 0.99) & (p.M == 4)]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.4), layout="constrained")
    for M, c, mk, ls in ((1, "#84b9f3", "D", ":"), (2, "#519ced", "^", "-."), (4, "#1b64be", "s", "--"), (8, "#0e3d7e", "o", "-")):
        g = t[t.M == M].sort_values("S")
        ax[0].plot(g.S, g.f_width, ls, color=c, marker=mk, label=f"{M}")
    for m, name, c, mk, ls in (("plugin", "Plug-in", GREY, "D", ":"), ("coef", r"Fixed $\sigma$", ORANGE, "s", "--"), ("full", "Integrated", BLUE, "o", "-")):
        g = p[p.method == m].sort_values("S")
        ax[1].plot(g.S, 100 * g.cover, ls, color=c, marker=mk, label=name)
        ax[2].plot(g.S, g.extra_med, ls, color=c, marker=mk)
    ax[1].axhline(99, color=INK, lw=0.8, ls=(0, (4, 3)))
    for a, y, title in zip(ax, ("Width of the 90% interval", "Mean joint cover (%)", "Units, relative (median)"),
                           ("(a) Shared fraction $f_A$", "(b) Plans for a new asset", "(c) Their size")):
        a.set_xscale("log")
        a.set_xticks([5, 10, 20, 40], ["5", "10", "20", "40"])
        a.minorticks_off()
        a.set_xlabel("Assets on record")
        a.set_ylabel(y)
        a.set_title(title, loc="left")
        a.grid(axis="y")
    ax[0].set_ylim(0, 1)
    ax[0].legend(title="Missions per asset", ncol=2, loc="lower left")
    ax[1].legend(loc="lower right")
    return fig


def events():
    t = read("summary_events.csv")
    t = t[t.level == 0.99].set_index(["scenario", "method"])
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained")
    style = (("all", "All failures, no event term", GREY, "D", ":"), ("all+event", "All failures and event term", ORANGE, "s", "--"),
             ("split+event", "Separated", BLUE, "o", "-"))
    sev = ("0.0005", "0.002", "0.005")
    for a, col, lab, title, k in ((ax[0], "cover_event", "Cover in missions with an event (%)", "(a) Cover", 100),
                                  (ax[1], "extra_med", "Median relative cost", "(b) Cost", 1)):
        x0 = 0
        ticks, names = [], []
        for rate in ("0.2", "1", "4"):
            for j, (m, name, c, mk, ls) in enumerate(style):
                r = pd.DataFrame([t.loc[(f"rate {rate}, severity {v}", m)] for v in sev])
                a.plot(x0 + np.arange(3), k * r[col].to_numpy(), ls, color=c, marker=mk, label=name if x0 == 0 else None)
            ticks += list(x0 + np.arange(3))
            names += [f"{100 * float(v):g}" for v in sev]
            a.text(x0 + 1, 1.01, f"{rate} per year", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
            x0 += 4
        a.set_xticks(ticks, names)
        a.set_xlabel("Severity (% of installed units lost)")
        a.set_ylabel(lab)
        a.set_title(title, loc="left", pad=14)
        a.grid(axis="y")
    ax[0].axhline(99, color=INK, lw=0.7, ls=(0, (4, 3)))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    return fig


ALL = dict(dependence=dependence, records=records, mining=mining, graphical=graphical, scaling=scaling, estimation=estimation, fleets=fleets, events=events, drives=drives, ship=ship)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "build", "figures"))
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in a.names or ALL:
        try:
            fig = ALL[n]()
        except FileNotFoundError as e:
            print("skipped", n, e, file=sys.stderr)
            continue
        fig.savefig(os.path.join(a.out, NUMBERED.get(n, f"fig_{n}") + ".pdf"), metadata={"CreationDate": None})
        if a.png:
            fig.savefig(os.path.join(a.out, f"fig_{n}.png"), dpi=170)
        plt.close(fig)
