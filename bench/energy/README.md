# Energy per plan (optional)

Only worth doing if the USB meter reads the Pi 5 properly: 5 V up to 5 A over USB-C,
power resolution of 0.05 W or better, and a log of at least one reading per second.
If it only shows a figure on a screen, leave this out. **Status: pending.**

1. Pi with only the meter in line, no display or USB devices, network off, 10 min idle.
2. Log 10 min idle, then `python bench/rpi5/bench.py e --minutes 20`, then 10 min idle.
   Repeat five times, the order of idle and load alternated.
3. Export the log with the columns of `log_template.csv` and fill in one row of
   `runs_template.csv` per run. The clocks of the meter and of the Pi must agree to 1 s.
4. `python energy.py log.csv runs.csv` gives net energy per plan (load minus idle),
   with an interval over runs.

The result is a secondary figure: it depends on the supply and on the meter, whose
accuracy has to be stated.
