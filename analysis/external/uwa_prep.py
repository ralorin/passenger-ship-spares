"""
Counts of replaced parts per machine and fortnight from the maintenance orders of a
mining operator (UWA Prognostics Data Library, CC-BY-4.0).

Source: file data/wo-mobileequip-anon-600k.xlsx of github.com/nlp-tlp/pdl_excavator,
commit 95486de134c8f83616406b73556839e160e73fe9 (70.6 MB, sha256 8204fd9b...3477);
Hodkiewicz and Ho (2016), J. Qual. Maint. Eng. 22(2), 146-163.

A demand for a part is a corrective order (type PM01) whose text says that the part
was replaced. PARTS lists the parts a field store can hand out; engines, final drives,
tracks, cylinders and tyres are left out because they are changed on hours or managed
apart. The text gives no quantity, so a count is a number of orders: one order asks for
one kit of its part. Orders with the same text on the same machine and day count once.

A machine is at work from its first to its last order of any type, except in stretches
of more than GAP days without orders. Only fortnights wholly at work are kept; the
others between the first and the last order go to silences.csv.gz, to check that rule.

Order costs carry labour and are missing above about 1,000 AUD. The cost of a part is
the median of a lognormal law fitted to its positive costs with the missing ones taken
as larger than the largest cost on file; it is only used as a weight in the plans.

    python uwa_prep.py wo-mobileequip-anon-600k.xlsx [--sample 20] [--sheet DIR]

--sheet writes a sheet of order texts in random order to be read by hand, without the
part that the dictionary gives, and its key in another file.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import optimize, stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "external", "uwa")
START, DAYS, GAP = "2001-07-01", 14, 60
LAST = "2011-11-01"
COLUMNS = ["type", "po", "start", "act", "text", "wc", "fl", "desc", "us", "ss", "cost", "pint", "site", "asset",
           "dup", "afl", "insc", "excl", "exc", "sname"]

REPLACED = (r"\brepl|\brepalce|\bchange|\bc/o|\bchg|\brenew|\bnew\b|\bswap|\bfit(?:ted)? (?:a )?replac"
            r"|\bto be fitted")
# pieces that hang from a part and are not the part
AROUND = (r"bracket|cover|bolt|\bpins?\b|harness|cable|wiring|\bwire|gau?ge|guage|guard|sensor|switch|solenoid|relay|"
          r"lead\b|clamp|mount|housing|\bplug\b|decal|sticker")
PARTS = {
    "ground tool": (r"ripper (?:boot|tip|tooth|teeth|point)|\badapt[eo]r|\btooth\b|\bteeth\b|\bg\.?e\.?t\b", r"sprocket|gear"),
    "cutting edge": (r"cutting edge|corner (?:bit|tip)|\bend bit|\bc/edge", r"bolt"),
    "battery": (r"\bbatter|\bbatts?\b", AROUND + r"|isolat|box|charg|terminal|radio|torch"),
    "starter motor": (r"\bstarter|\bstart motor", AROUND + r"|\bsol\b"),
    "alternator": (r"\balternator|\balt\b", AROUND + r"|\bbelt|pulley|adjust"),
    "drive belt": (r"\bbelts?\b", AROUND + r"|seat|safety|\blap|sash|tension|pulley"),
    "wiper": (r"\bwiper", AROUND + r"|washer"),
    "glass": (r"\bglass|\bwindow|\bwindscreen", AROUND + r"|washer|wiper|winder|regulator|sight|mirror|seal|rubber"),
    "mirror": (r"\bmirror", AROUND + r"|ladder"),
    "lamp": (r"\blights?\b|\bglobes?\b|\blamps?\b|\bbeacon|\bbulbs?\b|\bheadlights?", AROUND + r"|warning light on"),
    "hydraulic hose": (r"\bhoses?\b", AROUND + r"|air ?con|a/c|heater|coolant|water|radiator|fuel|\bair\b|vac"),
    "other hose": (r"(?:air ?con|a/c|heater|coolant|water|radiator|fuel|\bair\b).*\bhoses?\b", AROUND),
    "air filter": (r"\bair (?:filter|cleaner)", AROUND + r"|\bcab\b|a/c|air ?con|compressor"),
    "water pump": (r"\bwater pump", AROUND + r"|line|hose|inject"),
    "radiator cap": (r"\bradiator.*\bcaps?\b", r"seal"),
    "radio": (r"\bradio|\btwo ?way|\b2 ?way|\buhf\b|\baerial|\bantenna", AROUND),
    "seat": (r"\bseat\b", AROUND + r"|belt|valve"),
    "seat belt": (r"\bseat ?belt|\blap ?sash", None),
    "roller": (r"\brollers?\b", AROUND + r"|door|belt"),
    "fuel injector": (r"\binjectors?\b", AROUND + r"|line|grease|water|set"),
    "a/c compressor": (r"(?:a/c|air ?con\w*|aircon\w*) (?:\w+ )?compressor", AROUND + r"|hose|belt|pulley"),
    "sensor": (r"\bsensors?\b|\bsenders?\b|\bsendor|\btransducer", None),
    "switch": (r"\bswitch(?:es)?\b", r"isolat"),
    "solenoid": (r"\bsolenoids?\b", None),
    "extinguisher": (r"\bexting|\bfire ext|\bextenguish", r"bracket"),
}


def machine_class(t):
    """Class of a machine from the description of the machine itself."""
    has = lambda *w: any(x in t for x in w)
    if has("dozer", "tractor") and not has("wheel", "tyre", "tiger", "690", "834", "844", "854", "824"):
        return "dozer"
    if has("water", "fuel", "service", "lube"):
        return None
    if has("rear dump", "coal hauler", "haul"):
        return "truck"
    if has("grader"):
        return "grader"
    if has("loader"):
        return "loader"
    if t.startswith("drill") or t.endswith("drill") or has("driltech"):
        return "drill"


def read(path):
    d = pd.read_pickle(path) if path.endswith(".pkl") else pd.read_excel(path, engine="calamine")
    d.columns = COLUMNS
    total = dict(rows=len(d))
    d = d.drop_duplicates("po")
    total.update(orders=len(d), machines=int(d.asset.nunique()))
    d["start"] = pd.to_datetime(d.start, errors="coerce")
    d = d[(d.start >= START) & (d.start < LAST)].copy()
    d["text"] = d.text.fillna("").astype(str).str.lower()
    d["desc"] = d.desc.fillna("").astype(str).str.lower()
    d["cost"] = pd.to_numeric(d.cost, errors="coerce")
    named = d[d.desc.str.contains(r"manufacturer|model\d|shovel truck|drill truck|loader|grader|dozer|tractor|excavator|truck|hauler|drill$")]
    kind = named.groupby("asset").desc.agg(lambda s: s.value_counts().index[0]).map(machine_class)
    d["kind"] = d.asset.map(kind)
    return d[d.kind.notna()], total


def at_work(days, gap=GAP):
    """Fortnights wholly inside stretches with no silence longer than gap."""
    t = np.unique((days - pd.Timestamp(START)).dt.days.to_numpy())
    cut = np.flatnonzero(np.diff(t) > gap)
    first, last = t[np.r_[0, cut + 1]], t[np.r_[cut, len(t) - 1]]
    return [b for a, z in zip(first, last) for b in range(-(-a // DAYS), (z + 1) // DAYS)]


def median_cost(c, top):
    """Median of a lognormal law from positive costs, the missing ones known to exceed top."""
    x, n = np.log(c[c > 0].to_numpy()), int(c.isna().sum())
    f = lambda t: -stats.norm.logpdf(x, t[0], np.exp(t[1])).sum() - n * stats.norm.logsf(np.log(top), t[0], np.exp(t[1]))
    return float(np.exp(optimize.minimize(f, [x.mean(), 0.0], method="Nelder-Mead").x[0]))


def sheet(r, hit, folder, each=10, seed=1):
    """`each` orders of every part and as many again that the dictionary leaves out."""
    pick = [hit.index[hit[k]].to_series().sample(min(each, int(hit[k].sum())), random_state=seed) for k in PARTS]
    pick.append(hit.index[~hit.any(axis=1)].to_series().sample(each * len(PARTS), random_state=seed))
    pick = pd.concat(pick).drop_duplicates().sample(frac=1, random_state=seed)
    s = pd.DataFrame(dict(n=range(1, len(pick) + 1), text=r.text[pick].to_numpy()))
    os.makedirs(folder, exist_ok=True)
    s.assign(parts_replaced="", doubt="").to_csv(os.path.join(folder, "sheet.csv"), index=False)
    s.assign(dictionary=[" + ".join(hit.columns[row]) for row in hit.loc[pick].to_numpy()])[["n", "dictionary"]].to_csv(
        os.path.join(folder, "key.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--sample", type=int, default=0, help="print this many matched texts of every part")
    ap.add_argument("--sheet", help="folder for the sheet of texts and its key")
    a = ap.parse_args()
    d, total = read(a.file)
    r = d[(d.type == "PM01") & d.text.str.contains(REPLACED)]
    r = r.drop_duplicates(["asset", "start", "text"])
    hit = pd.DataFrame({k: r.text.str.contains(yes) & (~r.text.str.contains(no) if no else True) for k, (yes, no) in PARTS.items()})
    total.update(in_classes=len(d), corrective=int((d.type == "PM01").sum()), replacements=len(r), listed=int(hit.any(axis=1).sum()))
    print(total)
    for i, k in enumerate(PARTS if a.sample else ()):
        print(k, "|", " ; ".join(r.text[hit[k]].sample(min(a.sample, int(hit[k].sum())), random_state=i)))
    if a.sheet:
        sheet(r, hit, a.sheet)
    r = r.assign(block=(r.start - pd.Timestamp(START)).dt.days // DAYS)
    counts = hit.astype(int).groupby([r.asset, r.block]).sum()
    groups = d.groupby(["kind", "site", "asset"])
    every = pd.DataFrame([(k, s, m, b) for (k, s, m), g in groups for b in at_work(g.start, np.inf)],
                         columns=["kind", "site", "asset", "block"])
    work = pd.DataFrame([(k, s, m, b) for (k, s, m), g in groups for b in at_work(g.start)], columns=every.columns)
    # a machine that changed site belongs to the one where it has most fortnights
    work = work.drop_duplicates(["asset", "block"])
    work["site"] = work.asset.map(work.groupby("asset").site.agg(lambda s: s.value_counts().index[0]))
    # the other fortnights of the same machines
    every = every.drop_duplicates(["asset", "block"]).drop(columns="site").merge(work.groupby("asset").site.first().reset_index(), on="asset")
    seen = pd.MultiIndex.from_frame(work[["asset", "block"]])
    rest = every[~pd.MultiIndex.from_frame(every[["asset", "block"]]).isin(seen)]
    names = {m: f"m{i:03d}" for i, m in enumerate(sorted(work.asset.unique()), 1)}
    out, rest = (x.merge(counts.reset_index(), how="left", on=["asset", "block"]).fillna(0).astype({p: int for p in PARTS})
                 .assign(asset=lambda x: x.asset.map(names))[["kind", "site", "asset", "block", *PARTS]] for x in (work, rest))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "totals.json"), "w") as f:
        json.dump(total, f)
    for name, x in (("fortnights", out), ("silences", rest)):
        x.sort_values(["kind", "site", "asset", "block"]).to_csv(os.path.join(OUT, name + ".csv.gz"), index=False,
                                                                compression=dict(method="gzip", mtime=0))
    top = float(d.cost.max())
    cost = pd.DataFrame([dict(part=k, orders=int(hit[k].sum()), missing=float(r.cost[hit[k]].isna().mean()),
                              cost=round(median_cost(r.cost[hit[k]], top), 1)) for k in PARTS])
    cost.to_csv(os.path.join(OUT, "costs.csv"), index=False)
    print(cost.to_string())
    g = out.groupby(["kind", "site"])
    print(g.agg(machines=("asset", "nunique"), fortnights=("block", "size")).join(g[list(PARTS)].sum()).T.to_string())


if __name__ == "__main__":
    main()
