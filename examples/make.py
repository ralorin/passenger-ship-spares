"""
Small synthetic record for trying the planner: 24 ships, four items, eight
missions each. Failures come from three times the datasheet rate, with ship and
ship-item effects of 0.3. Nothing here was observed on a ship.

    python make.py          writes records.csv and mission.csv
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = pd.DataFrame(dict(item=["fan_coil_drive", "lighting_driver", "usb_supply", "vfd"], units=[900, 2500, 900, 40],
                         hours_day=[20, 12, 8, 24], mtbf_h=[560_000, 5_190_000, 9_090_000, 540_000], cost=[4.0, 1.0, 0.6, 8.0]))
rng = np.random.default_rng(20261227)
ship, pair, rows = rng.normal(0, 0.3, 24), rng.normal(0, 0.3, (24, 4)), []
for s in range(24):
    for m in range(8):
        days = int(rng.integers(5, 15))
        for p, r in REFS.iterrows():
            hours = r.units * r.hours_day * days
            mean = 3 * hours / r.mtbf_h * np.exp(ship[s] + pair[s, p]) * rng.gamma(4, 1 / 4)
            rows.append(dict(ship=f"S{s + 1:02d}", mission=m + 1, item=r["item"], hours=hours, mtbf_h=r.mtbf_h, failures=rng.poisson(mean)))
d = pd.DataFrame(rows)
d["ship_ref"] = d.ship + "/" + d["item"]
d["ship_mission"] = d.ship + "/" + d.mission.astype(str)
d.to_csv(os.path.join(HERE, "records.csv"), index=False, lineterminator="\n")
m = REFS.assign(ship="S03", ship_ref="S03/" + REFS["item"], ship_mission="S03/next", hours=REFS.units * REFS.hours_day * 14, held=[5, 4, 3, 0])
m[["ship", "ship_ref", "ship_mission", "item", "hours", "mtbf_h", "cost", "held"]].to_csv(os.path.join(HERE, "mission.csv"), index=False, lineterminator="\n")
