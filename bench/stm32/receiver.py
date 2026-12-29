"""
Receiver for the logger: checks every line and turns the good ones into records.

    python receiver.py --port /dev/ttyACM0 --out log.txt      (needs pyserial)
    python receiver.py --file log.txt --csv records.csv

A line is `$asset,ref,unit,clock_ms,boot,seq,state,exposure_ms,event,incident,action*CRC16`.
Each one is classed as ok, corrupt (CRC or format), duplicate, or late (older
than one already seen); gaps in the sequence count the records lost. After a boot
the sequence jumps by up to 1000, which is told apart from a loss.
"""
import argparse
import re
import sys
import time

FIELDS = ("asset", "ref", "unit", "clock_ms", "boot", "seq", "state", "exposure_ms", "event", "incident", "action")
LINE = re.compile(r"^\$(\d+(?:,\d+){7},[BEFUM],\d+,[-RPI])\*([0-9A-F]{4})$")


def crc16(s):
    c = 0xFFFF
    for b in s.encode("ascii"):
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def parse(line):
    m = LINE.match(line)
    if not m or crc16(m.group(1)) != int(m.group(2), 16):
        return None
    v = m.group(1).split(",")
    return {k: (x if k in ("event", "action") else int(x)) for k, x in zip(FIELDS, v)}


class Stream:
    """Classifies records in order of arrival."""

    def __init__(self):
        self.seen, self.top = set(), {}
        self.count = dict(ok=0, corrupt=0, duplicate=0, late=0)
        self.records = []

    def feed(self, line):
        line = line.strip("\r\n")
        if not line:
            return None
        r = parse(line)
        if r is None:
            self.count["corrupt"] += 1
            return "corrupt"
        key = (r["asset"], r["seq"])
        if key in self.seen:
            self.count["duplicate"] += 1
            return "duplicate"
        self.seen.add(key)
        late = r["seq"] < self.top.get(r["asset"], -1)
        self.top[r["asset"]] = max(self.top.get(r["asset"], -1), r["seq"])
        self.count["late" if late else "ok"] += 1
        self.records.append(r)
        return "late" if late else "ok"

    def missing(self):
        """Records lost inside each boot, from the gaps in the sequence."""
        n = 0
        boots = {}
        for r in self.records:
            boots.setdefault((r["asset"], r["boot"]), []).append(r["seq"])
        for s in boots.values():
            n += max(s) - min(s) + 1 - len(s)
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--file")
    ap.add_argument("--out", help="raw lines as received, with the arrival time")
    ap.add_argument("--csv", help="accepted records")
    ap.add_argument("--hours", type=float, default=24.0)
    a = ap.parse_args()
    s = Stream()
    if a.port:
        import serial
        end = time.time() + 3600 * a.hours
        with serial.Serial(a.port, a.baud, timeout=1) as p, open(a.out, "a", encoding="ascii", errors="replace") as f:
            while time.time() < end:
                x = p.readline().decode("ascii", "replace")
                if x:
                    f.write(f"{time.time():.3f} {x.rstrip()}\n")
                    f.flush()
                    s.feed(x)
    else:
        for x in open(a.file, encoding="ascii", errors="replace"):
            s.feed(x[x.find("$"):] if "$" in x else x)
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(s.records)
    print(dict(s.count, missing=s.missing()))


if __name__ == "__main__":
    sys.exit(main())
