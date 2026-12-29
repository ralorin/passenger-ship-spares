"""Net energy per plan from the log of a USB meter. Times in ISO 8601.

    python energy.py log.csv runs.csv
"""
import sys

import numpy as np
import pandas as pd


def mean_power(log, a, b):
    x = log[(log.time >= a) & (log.time <= b)]
    if len(x) < 30:
        raise ValueError(f"only {len(x)} readings between {a} and {b}")
    t = (x.time - x.time.iloc[0]).dt.total_seconds().to_numpy()
    p = x.power_w.to_numpy(float)
    return float(np.sum((p[1:] + p[:-1]) / 2 * np.diff(t)) / t[-1]), float(np.diff(t).max())


def main(log, runs):
    log = pd.read_csv(log, parse_dates=["time"]).sort_values("time")
    if log.power_w.isna().any():
        log["power_w"] = log.power_w.fillna(log.voltage_v * log.current_a)
    r = pd.read_csv(runs, parse_dates=["idle_start", "idle_end", "load_start", "load_end"])
    out = []
    for x in r.itertuples():
        idle, g1 = mean_power(log, x.idle_start, x.idle_end)
        load, g2 = mean_power(log, x.load_start, x.load_end)
        s = (x.load_end - x.load_start).total_seconds()
        out.append(dict(run=x.run, idle_w=idle, load_w=load, largest_gap_s=max(g1, g2), joule_per_plan=(load - idle) * s / x.plans))
    T = pd.DataFrame(out)
    print(T.round(4).to_string(index=False))
    j = T.joule_per_plan.to_numpy()
    if len(j) > 1:
        from scipy.stats import t
        h = t.ppf(0.975, len(j) - 1) * j.std(ddof=1) / len(j) ** 0.5
        print(f"net energy per plan {j.mean():.4g} J, 95 % interval {j.mean() - h:.4g} to {j.mean() + h:.4g}, {len(j)} runs")


if __name__ == "__main__":
    main(*sys.argv[1:3])
