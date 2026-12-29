"""
Benchmark of the planner on one machine. The same file runs on the Raspberry Pi 5
and on the reference PC.

    python bench.py all --out results/pi5            tests A to G, about an hour on a PC
    python bench.py a --out results/pi5              one test
    python bench.py compare results/pc results/pi5   table for the two machines (test D)

A  numerical agreement: the ship case and 40 problems of known optimum
B  planning time against the number of items, 2 to 250
C  time and spread of the plan against the number of predictive draws
E  sustained load for --minutes: time per plan, temperature, clock, throttling
F  offline run: plan from the saved model with the network unreachable
G  replanning after a change of horizon, stock on board or target

Every timing has a warm-up run that is discarded and at least 30 repetitions. Results
are one CSV per test plus machine.json. Training is timed apart from planning.
"""
import argparse
import json
import math
import os
import platform
import resource_probe as probe
import socket
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
from jointspares import Mixture, bonferroni_plan, greedy_plan, poisson_lognormal, robust_plan  # noqa: E402
from jointspares import __main__ as planner  # noqa: E402

SEED = 20270102
REPS = 30


def timed(f, reps=REPS):
    f()
    wall, cpu, out = [], [], None
    for _ in range(reps):
        a, c = time.perf_counter(), time.process_time()
        out = f()
        wall.append(time.perf_counter() - a)
        cpu.append(time.process_time() - c)
    return np.array(wall), np.array(cpu), out


def stats(wall, cpu):
    rng = np.random.default_rng(1)
    med = np.median(rng.choice(wall, (2000, len(wall))), axis=1)
    return dict(reps=len(wall), wall_median=np.median(wall), wall_p5=np.quantile(wall, 0.05), wall_p95=np.quantile(wall, 0.95),
                wall_iqr=np.subtract(*np.quantile(wall, [0.75, 0.25])), median_lo=np.quantile(med, 0.025),
                median_hi=np.quantile(med, 0.975), cpu_median=np.median(cpu), peak_mb=probe.peak_mb())


def instance(P, seed, level=0.99, sigma=0.6):
    rng = np.random.default_rng([SEED, P, seed])
    lam = 0.3 * np.exp(rng.normal(0, 1, P) - 0.5)
    cost = np.round(np.exp(rng.uniform(0, math.log(20), P)))
    return lam, cost, [poisson_lognormal(l, sigma, tail=1e-3 * (1 - level) / P) for l in lam]


def test_a(out):
    """Cover of the ship plans and optimal costs, against the values stored by the
    reference run (reference.json, written with --write-reference)."""
    from ship_case import COST, RATE
    rows = []
    for days, sigma in ((7, 0.3), (7, 0.6), (7, 0.9), (14, 0.6), (28, 0.6)):
        laws = [poisson_lognormal(l, sigma) for l in RATE * days]
        s = robust_plan(laws, COST, 0.99)
        b = [l.bracket(k) for l, k in zip(laws, s.plan)]
        rows.append(dict(problem=f"ship {days} d, sigma {sigma}", cost=s.value, plan=" ".join(map(str, s.plan)), optimal=s.optimal,
                         cover=math.exp(-s.used), cover_lo=math.prod(x[0] for x in b), cover_hi=math.prod(x[1] for x in b)))
    for i in range(40):
        P = (4, 7, 25, 100)[i % 4]
        _, cost, laws = instance(P, i)
        s = robust_plan(laws, cost, 0.99)
        rows.append(dict(problem=f"random {i}, P = {P}", cost=s.value, plan=" ".join(map(str, s.plan)), optimal=s.optimal,
                         cover=math.exp(-s.used), cover_lo=math.prod(l.bracket(k)[0] for l, k in zip(laws, s.plan)),
                         cover_hi=math.prod(l.bracket(k)[1] for l, k in zip(laws, s.plan))))
    T = pd.DataFrame(rows)
    ref = os.path.join(HERE, "reference.json")
    if os.path.exists(ref):
        R = pd.DataFrame(json.load(open(ref)))
        T["same_cost"] = np.isclose(T.cost, R.cost)
        T["cover_difference"] = (T.cover - R.cover).abs()
        T["same_plan"] = T.plan == R.plan
    T.to_csv(os.path.join(out, "a_agreement.csv"), index=False)
    return T


def test_b(out):
    rows = []
    for P in (2, 4, 7, 8, 10, 25, 50, 100, 250):
        for seed in range(3):
            lam, cost, laws = instance(P, seed)
            for name, f in dict(tables=lambda: instance(P, seed), robust=lambda: robust_plan(laws, cost, 0.99),
                                bonferroni=lambda: bonferroni_plan(laws, cost, 0.99), greedy=lambda: greedy_plan(laws, cost, 0.99)).items():
                w, c, s = timed(f)
                rows.append(dict(P=P, seed=seed, step=name, **stats(w, c), optimal=getattr(s, "optimal", None)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "b_items.csv"), index=False)


def test_c(out):
    lam, cost, laws = instance(7, 0)
    best = robust_plan(laws, cost, 0.99).value
    rows = []
    for R in (6000, 24000, 100000):
        k = iter(range(10 ** 6))

        def f():
            rng = np.random.default_rng([SEED, R, next(k)])
            mu = lam * np.exp(0.6 * rng.standard_normal((R, 7)) - 0.18)
            return robust_plan(Mixture.from_means(mu).laws(), cost, 0.99)

        w, c, _ = timed(f)
        plans = [f() for _ in range(REPS)]
        cover = [math.prod(l.cdf(s) for l, s in zip(laws, p.plan)) for p in plans]
        rows.append(dict(draws=R, **stats(w, c), cost_mean=np.mean([p.value for p in plans]), cost_optimum=best,
                         cover_mean=np.mean(cover), cover_sd=np.std(cover, ddof=1), short=np.mean(np.array(cover) < 0.99)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "c_draws.csv"), index=False)


def test_e(out, minutes):
    lam, cost, laws = instance(100, 0)
    rows, end = [], time.time() + 60 * minutes
    while time.time() < end:
        n, a, c = 0, time.perf_counter(), time.process_time()
        while time.perf_counter() - a < 5:
            robust_plan(laws, cost, 0.99)
            n += 1
        el = time.perf_counter() - a
        rows.append(dict(t=time.time(), plans=n, seconds_per_plan=el / n, cpu_share=(time.process_time() - c) / el,
                         threads=probe.threads(), peak_mb=probe.peak_mb(), **probe.thermal()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "e_sustained.csv"), index=False)


def records():
    """A small synthetic record with planned missions, fixed seed."""
    rng = np.random.default_rng(SEED)
    refs = [f"R{i}" for i in range(7)]
    mtbf = np.array([5.2e6, 9.1e6, 5.6e5, 2.7e6, 2.7e6, 2.2e6, 5.4e5])
    N = np.array([5169, 1919, 1919, 1860, 66, 265, 58])
    u, w = rng.normal(0, 0.3, 12), rng.normal(0, 0.3, (12, 7))
    rows = [dict(ship=f"S{s}", item=refs[p], maker=f"{refs[p]}-{s % 2}", ship_ref=f"S{s}:{refs[p]}", hours=N[p] * 12 * 7,
                 mtbf_h=mtbf[p], failures=rng.poisson(3 * N[p] * 84 / mtbf[p] * math.exp(u[s] + w[s, p])))
            for s in range(12) for _ in range(40) for p in range(7)]
    d = pd.DataFrame(rows)
    m = d[d.ship == "S3"].drop_duplicates("item").drop(columns="failures").assign(cost=[1, 0.6, 4, 1.2, 2, 1.5, 8], held=0)
    return d, m


def test_f(out):
    """Train, save, then plan in a process where opening a socket raises an error."""
    d, m = records()
    dcsv, mcsv, model = (os.path.join(out, n) for n in ("f_records.csv", "f_mission.csv", "f_model.npz"))
    d.to_csv(dcsv, index=False)
    m.to_csv(mcsv, index=False)
    a = time.perf_counter()
    meta, arrays = planner.train(d, [], ["item", "maker", "ship", "ship_ref"])
    train = time.perf_counter() - a
    planner.save(model, meta, arrays)
    code = ("import socket,sys\n"
            "def no(*a,**k): raise OSError('network disabled')\n"
            "socket.socket.connect = no; socket.create_connection = no\n"
            f"sys.path.insert(0, {ROOT!r})\n"
            "from jointspares.__main__ import main\n"
            f"main(['plan', {model!r}, {mcsv!r}, '--level', '0.99'])\n")
    w = []
    for _ in range(REPS + 1):
        a = time.perf_counter()
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        w.append(time.perf_counter() - a)
        if r.returncode:
            raise RuntimeError(r.stderr)
    w = np.array(w[1:])
    json.dump(dict(train_seconds=train, model_bytes=os.path.getsize(model), offline_process=stats(w, w) | dict(cpu_median=None),
                   output=r.stdout, failures=meta["failures"], ess=meta["ess"]), open(os.path.join(out, "f_offline.json"), "w"), indent=1)


def test_g(out):
    d, m = records()
    meta, arrays = planner.train(d, [], ["item", "maker", "ship", "ship_ref"])
    rows = []
    for name, change in dict(base={}, delayed_port=dict(scale=2.0), early_port=dict(scale=0.5), higher_target=dict(level=0.999),
                             budget=dict(budget=40.0), any_dependence=dict(any_dependence=True)).items():
        kw = dict(level=None if "budget" in change else 0.99)
        kw.update({k: v for k, v in change.items() if k != "scale"})
        mm = m.assign(hours=m.hours * change.get("scale", 1.0))
        w, c, (table, info) = timed(lambda: planner.plan(meta, arrays, mm, **kw))
        rows.append(dict(change=name, **stats(w, c), stock=" ".join(map(str, table.stock)), **{k: info[k] for k in ("cost", "least_cost", "if_independent")}))
    pd.DataFrame(rows).to_csv(os.path.join(out, "g_replanning.csv"), index=False)


def machine(out):
    import scipy
    info = dict(node=platform.machine(), system=platform.platform(), processor=probe.cpu_name(), cores=os.cpu_count(),
                memory_gb=probe.memory_gb(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, blas_threads=os.environ["OPENBLAS_NUM_THREADS"], seed=SEED,
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **probe.thermal())
    json.dump(info, open(os.path.join(out, "machine.json"), "w"), indent=1)


def compare(a, b):
    A, B = pd.read_csv(os.path.join(a, "b_items.csv")), pd.read_csv(os.path.join(b, "b_items.csv"))
    T = A.merge(B, on=["P", "seed", "step"], suffixes=("_1", "_2"))
    T["ratio"] = T.wall_median_2 / T.wall_median_1
    T = T.groupby(["step", "P"])[["wall_median_1", "wall_median_2", "ratio"]].median().reset_index()
    print(T.round(5).to_string(index=False))
    T.to_csv(os.path.join(b, "d_platforms.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=("all", "a", "b", "c", "e", "f", "g", "compare"))
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "results", socket.gethostname()))
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--write-reference", action="store_true")
    x = ap.parse_args()
    if x.test == "compare":
        return compare(*x.dirs)
    os.makedirs(x.out, exist_ok=True)
    machine(x.out)
    for k, f in dict(a=test_a, b=test_b, c=test_c, e=lambda o: test_e(o, x.minutes), f=test_f, g=test_g).items():
        if x.test in ("all", k):
            t = time.time()
            r = f(x.out)
            print(k, f"{time.time() - t:.0f} s", flush=True)
            if k == "a" and x.write_reference:
                r[["problem", "cost", "plan", "cover"]].to_json(os.path.join(HERE, "reference.json"), orient="records", indent=1)


if __name__ == "__main__":
    main()
