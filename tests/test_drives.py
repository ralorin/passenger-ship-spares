"""Blocks of the storage-drive test, from a small invented table of daily counts."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import drives  # noqa: E402


@pytest.fixture
def cells(tmp_path, monkeypatch):
    rows = []
    for i, day in enumerate(pd.date_range("2025-06-01", "2025-08-27")):
        rows.append((day.date(), "aa1", 1, 1, "ST1000", 8e12, 100, int(i % 10 == 0), 10_000 + 24 * i))
        if day >= pd.Timestamp("2025-07-05"):                       # arrives after the first day of block 0
            rows.append((day.date(), "aa1", 1, 1, "WDC2000", 8e12, 50, int(day == pd.Timestamp("2025-07-10")), 100))
    d = pd.DataFrame(rows, columns=["date", "datacenter", "cluster_id", "vault_id", "model", "capacity_bytes", "drives", "failures", "poh"])
    d.to_csv(tmp_path / "data_Q9_cells.csv.gz", index=False)
    monkeypatch.setattr(drives, "CELLS", str(tmp_path))
    monkeypatch.setattr(drives, "MIN_DRIVES", 100)
    return d


def test_blocks_are_complete_and_failures_add_up(cells):
    c = drives.load(28, "model", "2025-07-01")
    assert sorted(c.block.unique()) == [-1, 0, 1]                   # 3 to 30 June, July, August up to the 25th
    a = c[(c.ref == "ST1000") & (c.block == 0)].iloc[0]
    day = pd.to_datetime(cells.date)
    inside = cells[(day >= "2025-07-01") & (day <= "2025-07-28") & (cells.model == "ST1000")]
    assert a.failures == inside.failures.sum() and a.hours == 24 * inside.drives.sum()
    assert a.planned == 100 * 28 * 24


def test_late_arrivals_are_not_planned(cells):
    c = drives.load(28, "model", "2025-07-01").set_index(["ref", "block"])
    late = c.loc[("WDC2000", 0)]
    assert late.on_day_one == 0 and late.planned == 0 and late.failures == 1
    assert c.loc[("WDC2000", 1)].planned == 50 * 28 * 24


def test_planned_age_uses_only_the_first_day(cells):
    c = drives.load(28, "model", "2025-07-01").set_index(["ref", "block"])
    first = 10_000 + 24 * 30 + 12 * 28                              # 1 July is day 30; half a block is added
    assert c.loc[("ST1000", 0)].log_age_plan == pytest.approx(np.log(first / 30_000))


def test_capacities_merge_models(cells):
    c = drives.load(28, "family", "2025-07-01")
    x = c[c.block == 1]
    assert len(x) == 1 and x.iloc[0].on_day_one == 150
