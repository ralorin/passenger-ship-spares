"""
Backblaze drive statistics, reduced to counts.

Source: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
One zip per quarter with a CSV per day and a row per operational drive; a drive
has failure = 1 on its last day of operation. Each daily file is reduced to
drives, failures and mean power-on hours per site, cluster, vault and model,
and the zip can then be deleted.

    python backblaze_prep.py --zip data_Q1_2025.zip --out raw_dir
"""
import argparse
import io
import os
import zipfile

import pandas as pd

KEYS = ["date", "datacenter", "cluster_id", "vault_id", "model", "capacity_bytes"]


def reduce_day(fh):
    head = pd.read_csv(fh, nrows=0).columns
    fh.seek(0)
    use = [c for c in KEYS + ["failure", "smart_9_raw", "serial_number"] if c in head]
    d = pd.read_csv(fh, usecols=use, low_memory=False)
    rows, dup = len(d), int(d.serial_number.duplicated().sum())
    for c in KEYS:
        if c not in d:
            d[c] = "" if c == "datacenter" else -1
    d["datacenter"] = d.datacenter.fillna("")
    g = d.groupby(KEYS, dropna=False).agg(drives=("failure", "size"), failures=("failure", "sum"),
                                         poh=("smart_9_raw", "mean")).reset_index()
    return g, rows, dup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, log = [], []
    with zipfile.ZipFile(a.zip) as z:
        names = sorted(n for n in z.namelist()
                       if n.endswith(".csv") and "__MACOSX" not in n and not os.path.basename(n).startswith("."))
        for n in names:
            with z.open(n) as fh:
                g, rows, dup = reduce_day(io.BytesIO(fh.read()))
            out.append(g)
            log.append(dict(file=os.path.basename(n), rows=rows, duplicated_serials=dup,
                            failures=int(g.failures.sum())))
    tag = os.path.splitext(os.path.basename(a.zip))[0]
    os.makedirs(a.out, exist_ok=True)
    pd.concat(out).to_csv(os.path.join(a.out, f"{tag}_cells.csv.gz"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(a.out, f"{tag}_log.csv"), index=False)
    print(tag, len(names), "days", sum(r["rows"] for r in log), "rows", flush=True)


if __name__ == "__main__":
    main()
