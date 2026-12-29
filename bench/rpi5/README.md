# Planner on a Raspberry Pi 5

`bench.py` runs the same tests on the Pi and on the reference PC. **Status: the PC
part has been run (`results/pc`). The Pi part is pending**, and no figure for the Pi
is given anywhere.

On the reference PC, once. The first command stores the plans that test A compares with;
without `reference.json` test A only checks each plan on its own machine.

    python bench/rpi5/bench.py a --write-reference --out bench/rpi5/results/pc
    python bench/rpi5/bench.py all --out bench/rpi5/results/pc

On the Pi:

    sh bench/rpi5/install.sh                                      once, with network
    . .venv/bin/activate
    python bench/rpi5/bench.py all --out bench/rpi5/results/pi5   about an hour
    python bench/rpi5/bench.py compare bench/rpi5/results/pc bench/rpi5/results/pi5

| Test | Question | File |
| --- | --- | --- |
| A | same plans and costs as the reference, unrounded rates; cover within the error bound | `a_agreement.csv` |
| B | time against the number of items, 2 to 250 | `b_items.csv` |
| C | time and spread of the plan with 6 000, 24 000 and 100 000 draws | `c_draws.csv` |
| D | Pi against PC | `d_platforms.csv` |
| E | 30 min of continuous load: time per plan, temperature, clock, throttling, memory | `e_sustained.csv` |
| F | plan from the saved model in a process where every socket call fails | `f_offline.json` |
| G | new plan after a change of horizon, target, budget or stock on board | `g_replanning.csv` |

Training and planning are timed apart: a ship needs only the model file. Each timing
discards one warm-up run and keeps 30; the files hold the median with a bootstrap
interval, the 5th and 95th percentiles, processor time and peak memory. For F also
unplug the network (`nmcli networking off`) and repeat.

Note with the results: model of Pi and memory, cooling, power supply, version of
Raspberry Pi OS, governor (`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`),
room temperature. `machine.json` takes the software versions and the sensors.
