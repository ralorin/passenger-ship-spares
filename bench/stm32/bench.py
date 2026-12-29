"""
Tests E1 to E6 of the acquisition bench.

    python bench.py schedule --hours 24 --seed 1 --out schedule.txt
    python bench.py sil --exe logger_host --out results.csv       software in the loop
    python bench.py analyse --log log.txt --truth truth.csv       after a run on the board

`sil` runs the firmware logic compiled for the PC in virtual time, with the same
schedule, receiver and analysis as the bench, and corrupts the stream afterwards.
It checks the logic of the logger and of the receiver. It says nothing about the
board: clocks, wiring, interrupts and memory wear need the run on hardware.
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from receiver import Stream  # noqa: E402

UNITS = 16


def schedule(hours, seed, single=20, common=4, chatter=12):
    """Drops of one unit, drops of several within 30 ms, and contact bounce shorter
    than the debounce time, so many per hour of each. Units come back after 5 to 60 s
    and events are at least 90 s apart, so none starts while another lasts."""
    single, common, chatter = (max(1, round(n * hours)) for n in (single, common, chatter))
    rng = np.random.default_rng(seed)
    end, ev, events, t = int(hours * 3.6e6), [], [], 5000
    kinds = rng.permutation(["single"] * single + ["common"] * common + ["bounce"] * chatter)
    gap = (end - 100000) // len(kinds)
    if gap < 90000:
        raise ValueError("too many events for the length of the run")
    for k in kinds:
        at = t + int(rng.integers(0, gap - 90000 + 1))
        if k == "bounce":
            u = int(rng.integers(UNITS))
            ev += [(at, u, 0), (at + int(rng.integers(3, 15)), u, 1)]
        else:
            n = 1 if k == "single" else int(rng.integers(3, 9))
            for u in rng.choice(UNITS, n, replace=False):
                a = at + (int(rng.integers(0, 30)) if n > 1 else 0)
                b = a + int(rng.integers(5000, 60000))
                ev += [(a, int(u), 0), (b, int(u), 1)]
                events.append((k, at, int(u), a, b))
        t += gap
    return sorted(ev), pd.DataFrame(events, columns=["kind", "event", "unit", "down", "up"]), end


def true_exposure(ev, end):
    on, last, tot = [1] * UNITS, [0] * UNITS, [0] * UNITS
    for t, u, v in ev:
        if on[u]:
            tot[u] += t - last[u]
        on[u], last[u] = v, t
    return np.array([tot[u] + (end - last[u] if on[u] else 0) for u in range(UNITS)])


def corrupt(lines, rate, rng):
    """Loses, garbles, repeats or swaps `rate` of the lines; returns what was done."""
    out, done = [], dict(lost=0, garbled=0, repeated=0, swapped=0)
    for x in lines:
        r = rng.random()
        if r >= rate:
            out.append(x)
            continue
        k = rng.choice(list(done))
        done[k] += 1
        if k == "garbled":
            i = rng.randrange(1, len(x) - 1)
            out.append(x[:i] + chr(33 + (ord(x[i]) - 33 + rng.randrange(1, 90)) % 94) + x[i + 1:])
        elif k == "repeated":
            out += [x, x]
        elif k == "swapped" and out:
            out.insert(len(out) - 1, x)
        elif k == "swapped":
            out.append(x)
    return out, done


def compare(records, truth, tol=5):
    """Drops found, false drops, time error and incident numbers, against the truth."""
    f = [r for r in records if r["event"] == "F"]
    used, err, good = set(), [], 0
    group = {}
    for e in truth.itertuples():
        c = [i for i, r in enumerate(f) if i not in used and r["unit"] == e.unit and abs(r["clock_ms"] - e.down) <= tol]
        if not c:
            continue
        used.add(c[0])
        r = f[c[0]]
        err.append(abs(r["clock_ms"] - e.down))
        good += (r["incident"] > 0) == (e.kind == "common")
        group.setdefault(e.event, []).append(r["incident"])
    found = len(used)
    whole = [k for k, g in truth[truth.kind == "common"].groupby("event") if len(group.get(k, [])) == len(g) and len(set(group[k])) == 1]
    return dict(drops=len(truth), found=found, false=len(f) - found, time_error_ms=max(err, default=0),
                classed_right=good, common_events=truth[truth.kind == "common"].event.nunique(), common_whole=len(whole))


def sil(exe, out, hours, seeds):
    rows = []
    for seed in range(seeds):
        ev, truth, end = schedule(hours, seed)
        with tempfile.TemporaryDirectory() as d:
            sc, st = os.path.join(d, "s.txt"), os.path.join(d, "store.bin")
            with open(sc, "w") as f:
                f.writelines("%d %d %d\n" % e for e in ev)
            def run(a, b, *more):
                x = subprocess.run([exe, sc, st, str(a), str(b), *more], capture_output=True, text=True, check=True)
                return x.stdout.splitlines()
            lines = run(0, end, *(["wrap"] if seed % 2 else []))
            os.remove(st)
            cuts = sorted(np.random.default_rng(seed).integers(end // 10, end - 120000, 5).tolist())
            parts = [run(a, b) for a, b in zip([0] + cuts, cuts + [end])]
        s = Stream()
        for x in lines:
            s.feed(x)
        last = {r["unit"]: r["exposure_ms"] for r in s.records if r["event"] == "E"}
        clock = max(r["clock_ms"] for r in s.records if r["event"] == "E")
        want = true_exposure([e for e in ev if e[0] <= clock], clock)
        base = dict(seed=seed, hours=hours)
        rows.append(dict(base, test="E1-E3 clean", exposure_error_ms=int(max(abs(last[u] - want[u]) for u in range(UNITS))),
                         **compare(s.records, truth), **s.count, missing=s.missing()))
        for rate in (0.0, 0.01, 0.05, 0.10, 0.25):
            bad, done = corrupt(lines, rate, random.Random(1000 * seed + int(100 * rate)))
            s = Stream()
            for x in bad:
                s.feed(x)
            rows.append(dict(base, test="E4 stream faults", rate=rate, **done, **s.count, missing=s.missing(),
                             **compare(s.records, truth)))
        s = Stream()
        for p in parts:
            for x in p:
                s.feed(x)
        # each cut can lose the exposure since the last save (10 s) and drops not yet sent;
        # the last report is placed in bench time from the clock of the last boot
        last = {r["unit"]: r["exposure_ms"] for r in s.records if r["event"] == "E"}
        boot = [r["clock_ms"] for r in s.records if r["event"] == "B"][-1]
        at = cuts[-1] + max(r["clock_ms"] for r in s.records if r["event"] == "E") - boot
        want = true_exposure([e for e in ev if e[0] <= at], at)
        rows.append(dict(base, test="E5 five power cuts", boots=max(r["boot"] for r in s.records), **s.count,
                         missing=s.missing(), exposure_lost_ms=int(max(want[u] - last[u] for u in range(UNITS))),
                         **compare_after_cuts(s.records, truth)))
    T = pd.DataFrame(rows)
    T.to_csv(out, index=False)
    g = T.fillna(dict(rate=0)).groupby(["test", "rate"])
    print(g[["drops", "found", "false", "time_error_ms", "classed_right", "common_events", "common_whole", "exposure_error_ms",
             "exposure_lost_ms", "corrupt", "duplicate", "late", "missing", "lost", "garbled", "repeated"]].sum().T.to_string())


def compare_after_cuts(records, truth):
    """The clock of the logger stops during a cut and goes back to the last save, so
    drops are matched by unit and order, not by time."""
    n = 0
    for u, g in truth.groupby("unit"):
        n += min(len(g), sum(r["event"] == "F" and r["unit"] == u for r in records))
    return dict(drops=len(truth), found=n)


def drops_of(truth):
    """Drops of 20 ms or more in the file of truth_rpi.py, grouped into events."""
    rows = []
    for u, g in truth.groupby("unit"):
        down = None
        for r in g.itertuples():
            if r.level == 0:
                down = r.t_ms
            elif down is not None:
                if r.t_ms - down >= 20:
                    rows.append((u, down, r.t_ms))
                down = None
    d = pd.DataFrame(rows, columns=["unit", "down", "up"]).sort_values("down").reset_index(drop=True)
    d["event"] = (d.down.diff().fillna(1e9) > 50).cumsum()
    d["kind"] = np.where(d.groupby("event").unit.transform("size") >= 3, "common", "single")
    return d


def clock_line(found, true, tol=25.0):
    """Offset and rate of the logger clock against the Pi, clock = a + b t, from the drops
    of one boot. `found`: (clock, unit) of the logger; `true`: (time, unit) of the Pi.
    The offset is voted by pairs of drops of the same unit among the first ones; then the
    pairs are followed forward, so that the drift of a day does not break the match."""
    if len(found) < 3 or len(true) < 3:
        return None
    diff = np.sort([c - t for c, u in found[:25] for t, v in true if u == v])
    votes = np.searchsorted(diff, diff + 2 * tol) - np.arange(len(diff))
    best = None
    for k in np.argsort(-votes, kind="stable")[:5]:
        off, rate, T, C = float(np.median(diff[k:k + votes[k]])), 0.0, [], []
        for t, u in true:
            guess = t + off + (rate * (t - T[-1]) if T else 0.0)
            near = [c for c, v in found if v == u and abs(c - guess) <= tol]
            if near:
                T.append(t)
                C.append(min(near, key=lambda c: abs(c - guess)))
                off = C[-1] - T[-1]
                if len(T) >= 10 and T[-1] - T[-10] > 60000:
                    rate = float(np.polyfit(np.array(T[-40:]) - T[-1], np.array(C[-40:]) - np.array(T[-40:]), 1)[0])
        if best is None or len(T) > len(best[0]):
            best = (T, C)
    T, C = map(np.array, best)
    if len(T) < 3:
        return None
    drift, a = np.polyfit(T, C - T, 1)
    return dict(a=float(a), b=1.0 + float(drift), pairs=len(T), residual_ms=float(np.abs(C - T - a - drift * T).max()))


def powered(truth, unit, t0, t1):
    """Time a unit was on between t0 and t1 of the Pi clock."""
    on, last, tot = 1, -np.inf, 0.0
    for r in truth[truth.unit == unit].itertuples():
        if on:
            tot += max(0.0, min(r.t_ms, t1) - max(last, t0))
        on, last = r.level, r.t_ms
    return tot + (max(0.0, t1 - max(last, t0)) if on else 0.0)


def read_log(lines):
    s = Stream()
    for x in lines:
        s.feed(x[x.find("$"):] if "$" in x else x)
    return s


def analyse(log, truth_csv, cuts=None, actions=None, out=None):
    """Tests E1 to E6 on a run of the board. The first lines of the output judge the run
    against the limits of the README; the clock of the Pi is the reference."""
    lines = [x.rstrip("\r\n") for x in open(log, encoding="ascii", errors="replace")]
    truth = pd.read_csv(truth_csv)
    wall0 = float(truth.wall.iloc[0]) if "wall" in truth else None
    truth = truth[truth.unit >= 0]
    d, s = drops_of(truth), read_log(lines)
    rows, fits, pos = [], {}, 0
    want = list(d[["down", "unit"]].itertuples(index=False, name=None))
    for boot in sorted({r["boot"] for r in s.records}):
        mine = [r for r in s.records if r["boot"] == boot]
        f = clock_line([(r["clock_ms"], r["unit"]) for r in mine if r["event"] == "F"], want[pos:])
        fits[boot] = f
        if f is None:
            continue
        end = (max(r["clock_ms"] for r in mine) - f["a"]) / f["b"]
        begin = (min(r["clock_ms"] for r in mine) - f["a"]) / f["b"]
        here = d[(d.down >= begin) & (d.down <= end - 200)].copy()          # a drop is sent 60 ms after it starts
        while pos < len(want) and want[pos][0] <= end:
            pos += 1
        here["down"] = f["a"] + f["b"] * here.down
        # a unit that went down while the board was off is reported when it starts
        start = min(r["clock_ms"] for r in mine)
        old = [r for r in mine if boot > 1 and r["event"] == "F" and r["clock_ms"] - start < 100]
        rep = [r for r in mine if r["event"] == "E"]
        clocks = sorted({r["clock_ms"] for r in rep})
        err = []
        if len(clocks) > 1:
            t0, t1 = ((c - f["a"]) / f["b"] for c in (clocks[0], clocks[-1]))
            first, last = ({r["unit"]: r["exposure_ms"] for r in rep if r["clock_ms"] == c} for c in (clocks[0], clocks[-1]))
            err = [last[u] - first[u] - powered(truth, u, t0, t1) for u in first if u in last]
        rows.append(dict(test="E1-E3", boot=boot, clock_ppm=1e6 * (f["b"] - 1), residual_ms=f["residual_ms"],
                         hours=(end - begin) / 3.6e6, exposure_error_ms=max(err, key=abs, default=np.nan),
                         exposure_error_ppm=1e6 * max(err, key=abs) / (t1 - t0) if err else np.nan,
                         down_at_boot=len(old), **compare([r for r in mine if r not in old], here, tol=15)))
    rows.append(dict(test="stream", **s.count, missing=s.missing(), boots=len(fits),
                     repeated_numbers=len(s.records) - len({(r["asset"], r["seq"]) for r in s.records})))
    # E4: the same log with lines lost, garbled, repeated or swapped
    whole = {(r["asset"], r["seq"]) for r in s.records}
    for rate in (0.01, 0.05, 0.10, 0.25):
        bad, done = corrupt([x[x.find("$"):] for x in lines if "$" in x], rate, random.Random(int(100 * rate)))
        z = read_log(bad)
        got = {(r["asset"], r["seq"]) for r in z.records}
        rows.append(dict(test="E4", rate=rate, **done, **z.count, missing=z.missing(), invented=len(got - whole)))
    # E5: exposure counted up to the cut and not after it
    if cuts:
        boots = [b for b in fits if fits[b]]
        C = pd.read_csv(cuts)
        if "off_ms" not in C:
            C["off_ms"] = 1000 * (C.wall - wall0)
        for c in C.itertuples():
            starts = {b: (min(r["clock_ms"] for r in s.records if r["boot"] == b) - fits[b]["a"]) / fits[b]["b"] for b in boots}
            before = [b for b in boots if starts[b] < c.off_ms - 1000]
            if not before or before[-1] + 1 not in {r["boot"] for r in s.records}:
                rows.append(dict(test="E5", cut_ms=c.off_ms, note="no fit of the clock before the cut or no boot after it"))
                continue
            f = fits[before[-1]]
            at = f["a"] + f["b"] * c.off_ms
            saved = next(r["clock_ms"] for r in s.records if r["boot"] == before[-1] + 1 and r["event"] == "B")
            rows.append(dict(test="E5", cut_ms=c.off_ms, exposure_lost_ms=at - saved))
    # E6: the actions typed, in order, against the M records
    if actions:
        typed = [(int(u), str(k)) for u, k in pd.read_csv(actions)[["unit", "code"]].itertuples(index=False)]
        stored = [(r["unit"], r["action"]) for r in s.records if r["event"] == "M"]
        rows.append(dict(test="E6", typed=len(typed), stored=len(stored), right=sum(a == b for a, b in zip(typed, stored))))
    T = pd.DataFrame(rows)
    if out:
        T.to_csv(out, index=False)
    for t, g in T.groupby("test", sort=False):
        print(t)
        print(g.drop(columns="test").dropna(axis=1, how="all").round(2).to_string(index=False))
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("schedule")
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True)
    p = sub.add_parser("sil")
    p.add_argument("--exe", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hours", type=float, default=2)
    p.add_argument("--seeds", type=int, default=6)
    p = sub.add_parser("analyse")
    p.add_argument("--log", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--cuts", help="E5: `wall` (date +%%s.%%N on the Pi) or `off_ms` of each cut")
    p.add_argument("--actions", help="E6: unit and code of each maintenance action, in order")
    p.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "schedule":
        ev, truth, _ = schedule(a.hours, a.seed)
        with open(a.out, "w") as f:
            f.writelines("%d %d %d\n" % e for e in ev)
        truth.to_csv(os.path.splitext(a.out)[0] + "_events.csv", index=False)
    elif a.cmd == "sil":
        sil(a.exe, a.out, a.hours, a.seeds)
    else:
        analyse(a.log, a.truth, a.cuts, a.actions, a.out)
