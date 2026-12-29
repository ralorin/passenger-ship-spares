"""
Drives the 16 inputs of the logger from the Raspberry Pi and writes the truth.

    python truth_rpi.py schedule.txt truth.csv         (needs gpiozero and lgpio)

schedule.txt has lines "t_ms unit level". The file written holds the time at which
each pin was really changed, from the monotonic clock of the Pi, so the truth does
not pass through the microcontroller. Set PINS to the wiring used.
"""
import csv
import sys
import time

PINS = [4, 17, 27, 22, 5, 6, 13, 19, 26, 18, 23, 24, 25, 12, 16, 20]      # BCM numbers, unit 0 to 15


def main():
    from gpiozero import DigitalOutputDevice
    out = [DigitalOutputDevice(p, initial_value=True) for p in PINS]
    plan = [tuple(int(v) for v in x.split()) for x in open(sys.argv[1]) if x.strip()]
    t0 = time.monotonic()
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", "unit", "level", "wall"])
        w.writerow([0, -1, 1, f"{time.time():.3f}"])
        for t, u, v in plan:
            while (time.monotonic() - t0) * 1000 < t - 2:
                time.sleep(max(0.0005, (t / 1000 - (time.monotonic() - t0)) / 2))
            while (time.monotonic() - t0) * 1000 < t:
                pass
            out[u].value = v
            w.writerow([f"{(time.monotonic() - t0) * 1000:.2f}", u, v, f"{time.time():.3f}"])
            f.flush()


if __name__ == "__main__":
    main()
