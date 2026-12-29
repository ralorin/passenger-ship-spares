"""Receiver of the logger and the offline planner."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "bench", "stm32"))
from receiver import Stream, crc16, parse  # noqa: E402

from jointspares import __main__ as planner  # noqa: E402


def line(seq, unit=3, boot=1, event="E", clock=1000):
    body = f"1,2,{unit},{clock},{boot},{seq},1,900,{event},0,-"
    return f"${body}*{crc16(body):04X}"


def test_crc_reference_value():
    assert crc16("123456789") == 0x29B1                     # CRC-16/CCITT-FALSE check value


def test_every_single_character_change_is_rejected():
    good = line(1000)
    assert parse(good)["seq"] == 1000
    for i in range(1, len(good)):
        for c in "07,*A":
            if c != good[i]:
                assert parse(good[:i] + c + good[i + 1:]) is None


def test_stream_counts_losses_repeats_and_late_lines():
    s = Stream()
    got = [s.feed(line(k)) for k in (1000, 1001, 1001, 1004, 1003)] + [s.feed("$noise"), s.feed(line(2000, boot=2))]
    assert got == ["ok", "ok", "duplicate", "ok", "late", "corrupt", "ok"]
    assert s.missing() == 1                                  # 1002; the jump at the boot is not a loss
    assert len(s.records) == 5


@pytest.fixture(scope="module")
def record():
    rng = np.random.default_rng(3)
    rows = [dict(ship=s, item=f"R{p}", maker=f"R{p}-{s % 2}", ship_ref=f"{s}:R{p}", hours=1e6, mtbf_h=2e6 / (p + 1),
                 failures=rng.poisson(1.5 * (p + 1) * np.exp(0.3 * np.sin(s)))) for s in range(8) for _ in range(12) for p in range(4)]
    d = pd.DataFrame(rows)
    return d, d[d.ship == 2].drop_duplicates("item").drop(columns="failures").assign(cost=[1.0, 3, 2, 5], held=[0, 9, 0, 1])


def test_planner_round_trip(record, tmp_path):
    d, m = record
    dcsv, mcsv, model, out = (str(tmp_path / n) for n in ("d.csv", "m.csv", "model.npz", "plan.csv"))
    d.to_csv(dcsv, index=False)
    m.to_csv(mcsv, index=False)
    planner.main(["train", dcsv, "--out", model])
    r = subprocess.run([sys.executable, "-m", "jointspares", "plan", model, mcsv, "--level", "0.99", "--out", out],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    p = pd.read_csv(out)
    assert p.cover.prod() >= 0.99 and list(p["item"]) == ["R0", "R1", "R2", "R3"]
    np.testing.assert_array_equal(p.to_load, np.maximum(p.stock - [0, 9, 0, 1], 0))


def test_planner_levels_and_unknown_ship(record):
    d, m = record
    meta, arrays = planner.train(d, [], ["item", "maker", "ship", "ship_ref"])
    a, ia = planner.plan(meta, arrays, m, level=0.99)
    b, ib = planner.plan(meta, arrays, m, level=0.99, any_dependence=True)
    assert ia["least_cost"] and ib["any_dependence"] >= 0.99 and ib["cost"] >= ia["cost"]
    assert ia["any_dependence"] >= 1 + np.log(0.99)
    _, new = planner.plan(meta, arrays, m.assign(ship=99, ship_ref=["99:" + r for r in m["item"]]), level=0.99)
    assert new["least_cost"] and new["cost"] != ia["cost"]
    _, least = planner.plan(meta, arrays, m, budget=ia["cost"])
    assert least["if_independent"] >= ia["if_independent"] - 1e-12
    with pytest.raises(ValueError):
        planner.plan(meta, arrays, m.drop(columns="mtbf_h"), level=0.99)


def test_joint_option(record):
    """The saving is nil without a common effect and grows with a mission effect."""
    d, m = record
    rng = np.random.default_rng(4)
    d = d.assign(mission=np.repeat(np.arange(len(d) // 4), 4))
    d["failures"] = rng.poisson(d.failures * np.exp(rng.normal(0, 0.8, len(d) // 4))[d.mission])
    m = m.assign(mission="next")
    plain = planner.train(d, [], ["item", "maker", "ship", "ship_ref"])
    common = planner.train(d, [], ["item", "maker", "ship", "ship_ref", "mission"])
    a, b = (planner.plan(*x, m, level=0.99, joint=True)[1] for x in (plain, common))
    assert 0 <= a["joint_saving"] < b["joint_saving"] and b["joint_cost"] < b["cost"]
    assert "joint_saving" not in planner.plan(*plain, m, level=0.99)[1]


def test_planner_flags_extrapolation(record):
    d, m = record
    d = d.assign(age=np.log(5.0 + d.ship / 8))
    meta, arrays = planner.train(d, ["age"], ["item", "maker", "ship", "ship_ref"])
    inside, outside = (planner.plan(meta, arrays, m.assign(age=np.log(a)), level=0.99)[1] for a in (5.5, 4.5))
    assert inside["outside_record"] == [] and outside["outside_record"] == ["age"]
    assert outside["cost"] > inside["cost"]
    with pytest.raises(ValueError, match="outside the values on record"):
        planner.plan(meta, arrays, m.assign(age=np.log(0.01)), level=0.99)


def test_identifiers_survive_a_blank_cell_elsewhere(record, tmp_path):
    d, m = record
    meta, arrays = planner.train(d, [], ["item", "maker", "ship", "ship_ref"])
    base = planner.plan(meta, arrays, m, level=0.99)
    as_read = planner.plan(meta, arrays, m.assign(ship=m.ship.astype(float)), level=0.99)     # what pandas gives next to a blank
    assert (base[0].stock == as_read[0].stock).all() and not base[1]["not_on_record"]
    with pytest.raises(ValueError, match="blank"):
        planner.plan(meta, arrays, m.assign(ship=[2.0, np.nan, 2.0, 2.0]), level=0.99)
    _, new = planner.plan(meta, arrays, m.assign(ship=99), level=0.99)
    assert new["not_on_record"] == {"ship": ["99"]}


def synthetic_log(schedule, a, b, cuts=()):
    """Records of a logger whose clock is a + b t; it stops at each cut and goes back `lost` ms."""
    ev, _, end = schedule
    out, seq, clock0, edges = [], 1000, 0.0, [0.0] + [c for c, _ in cuts] + [float(end)]
    for boot, (t0, t1) in enumerate(zip(edges, edges[1:]), 1):
        at = lambda t: int(round(clock0 + (a if boot == 1 else 0.0) + b * (t - t0)))
        now, on, last, expo = [], [1] * 16, [0.0] * 16, [0.0] * 16
        now.append((t0, 99, "B", 0.0))
        marks = [(t, u, v) for t, u, v in ev if t0 <= t < t1] + [(t, -1, 0) for t in np.arange(t0 + 60000, t1, 60000)]
        last = [t0] * 16
        for t, u, v in sorted(marks):
            if u < 0:
                now += [(t, k, "E", expo[k] + (t - last[k] if on[k] else 0.0)) for k in range(16)]
                continue
            if on[u]:
                expo[u] += t - last[u]
            on[u], last[u] = v, t
            bounce = any(x[1] == u and x[2] == 1 and 0 < x[0] - t < 20 for x in marks)
            if v == 0 and not bounce and t < t1 - 100:
                now.append((t, u, "F", expo[u]))
        for t, u, e, x in now:
            body = f"1,{min(u // 4 + 1, 4) if u < 99 else 0},{u},{at(t)},{boot},{seq},1,{int(round(b * x))},{e},0,-"
            out.append(f"${body}*{crc16(body):04X}")
            seq += 1
        clock0, seq = at(t1) - (cuts[boot - 1][1] if boot <= len(cuts) else 0), seq + 1000
    return out


@pytest.mark.parametrize("ppm", [0.0, 2.0, -40.0])
def test_bench_analysis_follows_a_drifting_clock(tmp_path, ppm):
    import bench
    sch = bench.schedule(6, 4)
    log, truth, cuts = (str(tmp_path / n) for n in ("log.txt", "truth.csv", "cuts.csv"))
    pd.DataFrame([(0, -1, 1)] + sch[0], columns=["t_ms", "unit", "level"]).to_csv(truth, index=False)
    with open(log, "w") as f:
        f.write("\n".join(synthetic_log(sch, 7000.0, 1 + 1e-6 * ppm)))
    T = bench.analyse(log, truth).set_index("test")
    r = T.loc["E1-E3"]
    assert r.found == r.drops == len(sch[1]) and r.false == 0
    assert r.clock_ppm == pytest.approx(ppm, abs=0.2)
    assert abs(r.exposure_error_ppm - ppm) < 5
    assert (T.loc["E4"].invented == 0).all()
    off = [2.1 * 3.6e6, 4.2 * 3.6e6]
    with open(log, "w") as f:
        f.write("\n".join(synthetic_log(sch, 7000.0, 1 + 1e-6 * ppm, list(zip(off, (6000, 9000))))))
    pd.DataFrame(dict(off_ms=off)).to_csv(cuts, index=False)
    T = bench.analyse(log, truth, cuts=cuts)
    assert T[T.test == "E5"].exposure_lost_ms.tolist() == pytest.approx([6000, 9000], abs=60)
