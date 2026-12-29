"""
Checks that the stored results belong to the present code.

replay  draws campaigns and fleets at random from the files of data/v3/raw, computes them
        again and compares every plan and cover
starts  fits the integrated model from five starting points on campaigns and fleets and
        reports the spread of the maxima

    python verify.py replay [--share 0.03] [--workers 3]
    python verify.py starts [--workers 3]
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import estimation as es  # noqa: E402
import fleet_study as fs  # noqa: E402
from fleet_world import SCENARIOS, simulate  # noqa: E402
from jointspares.hierarchical import CountModel  # noqa: E402

RAW = os.path.join(HERE, "..", "data", "v3", "raw")
OUT = os.path.join(HERE, "..", "data", "v3")
STUDIES = {"plans": fs.plans_fleet, "records": fs.records_fleet, "priors": fs.priors_fleet, "events": fs.events_fleet, "mission": fs.mission_fleet}


def again(job):
    study, key = job
    if study.startswith("estimation"):
        return study, key, es.one_campaign(key)[1]
    return study, key, STUDIES[study](key)[0]


def compare(old, new, by):
    a, b = old.set_index(by).sort_index(), pd.DataFrame(new).set_index(by).sort_index()
    if not a.index.equals(b.index):
        return dict(plans=len(a), same=0, cover=np.nan)
    return dict(plans=len(a), same=int((a.units == b.units).sum()), cover=float((a.cover - b.cover).abs().max()))


def replay(a):
    rng, jobs, old = np.random.default_rng(27), [], {}
    for m in ("1", "0.25"):
        d = pd.read_csv(os.path.join(RAW, f"estimation_plans_{m}.csv.gz"))
        keys = d[["S", "M", "truth", "rep", "mean"]].drop_duplicates()
        for k in keys.sample(max(1, round(a.share * len(keys))), random_state=rng).itertuples(index=False):
            k = (int(k.S), int(k.M), k.truth, int(k.rep), float(k.mean))
            jobs.append((f"estimation {m}", k))
            old[jobs[-1]] = d[(d.S == k[0]) & (d.M == k[1]) & (d.truth == k[2]) & (d.rep == k[3])]
    for study in STUDIES:
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RAW, f"fleet_{study}_[0-9]*.csv.gz")))])
        keys = d[["scenario", "rep"]].drop_duplicates()
        for k in keys.sample(max(3, round(a.share * len(keys))), random_state=rng).itertuples(index=False):
            jobs.append((study, (k.scenario, int(k.rep))))
            old[jobs[-1]] = d[(d.scenario == k.scenario) & (d.rep == k.rep)]
    rows = []
    with Pool(a.workers) as pool:
        for study, key, new in pool.imap_unordered(again, jobs):
            by = ["truth", "level", "method"] if study.startswith("estimation") else ["ship", "mission", "level", "method"]
            rows.append(dict(study=study, key=str(key), **compare(old[study, key], new, by)))
            if rows[-1]["same"] < rows[-1]["plans"]:
                print("differs", rows[-1], flush=True)
    T = pd.DataFrame(rows).sort_values(["study", "key"])
    T.to_csv(os.path.join(OUT, "verify_replay.csv"), index=False)
    print(T.groupby("study").agg(jobs=("key", "size"), plans=("plans", "sum"), same=("same", "sum"), cover=("cover", "max")).to_string())


def tops(job):
    kind, key = job
    if kind == "campaign":
        S, M, name, rep = key
        tau, om = es.TRUTHS[name]
        d = es.campaign(S, M, tau, om, np.random.default_rng([es.SEED, S, M, list(es.TRUTHS).index(name), rep, 1000]))
        args, kw = (d, [f"r{k}" for k in range(1, es.P)], ["ship", "sr"]), {}
    else:
        name, rep = key
        w, rng = SCENARIOS[name], np.random.default_rng([fs.SEED, list(SCENARIOS).index(name), rep])
        d = fs.prepare(simulate(w, rng))
        args, kw = (fs.split(d, w, rng)[1], fs.FIXED, fs.RANDOM), dict(y="failures", H="expected")
    k = len(args[2])
    rng = np.random.default_rng([28, *[ord(c) for c in str(key)][:8]])
    starts = [np.r_[np.full(k, np.log(0.4)), 2.0], np.r_[np.full(k, -3.0), 4.0], np.r_[np.full(k, 0.3), 0.0]] + [
        np.r_[rng.uniform(-3, 0.5, k), rng.uniform(0, 5)] for _ in range(2)]
    fits = [CountModel(*args, **kw).fit(starts=[s]) for s in starts]
    return dict(kind=kind, key=str(key), tops=[m.loglik + m.log_prior(m.theta, m.scale) for m in fits])


def starts(a):
    jobs = [("campaign", (S, M, n, r)) for S in (5, 20) for M in (1, 4) for n in es.TRUTHS for r in range(5)]
    jobs += [("fleet", (n, r)) for n in ("sparse record", "operational") for r in range(5)]
    with Pool(a.workers) as pool:
        rows = list(pool.imap(tops, jobs))
    T = pd.DataFrame([dict(kind=r["kind"], key=r["key"], gap=max(r["tops"]) - min(r["tops"]), default=max(r["tops"]) - r["tops"][0]) for r in rows])
    T.to_csv(os.path.join(OUT, "verify_starts.csv"), index=False)
    print(T.groupby("kind")[["gap", "default"]].agg(["size", "max"]).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("replay", "starts"))
    ap.add_argument("--share", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    dict(replay=replay, starts=starts)[a.part](a)
