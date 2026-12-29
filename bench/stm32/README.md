# Logger bench: STM32 and Raspberry Pi

A microcontroller watches 16 digital inputs that stand for 16 units of four
items, adds up the powered time of each one and reports drops. The bench
checks that exposure, single and common failures and record faults reach the
planner as they should. It says nothing about failure rates: the "failures" are
logic levels set by a program.

**Status.** The logger core has been run on a PC in virtual time (`sil`, results in
`data/v3/bench/sil.csv`). It has not been run on a board. Everything measured on
hardware is pending.

## Parts

    core/          logger, portable C99
    port_host/     build for the PC, virtual time
    port_stm32/    board layer to complete (pins, UART, memory); it stops with
                   #error until it is configured
    receiver.py    reads the serial port, checks CRC and sequence
    truth_rpi.py   sets the inputs from the Pi and writes the times it did so
    bench.py       schedule, software-in-the-loop test, analysis

The STM32 model is not assumed. The core needs about 1 kB of RAM and no floating
point; it compiles without warnings for Cortex-M0 and Cortex-M4.

## Wiring

Logic level only, 3.3 V. Nothing here is connected to mains or to a power load.

| From (Pi, BCM) | To (STM32) | Through |
| --- | --- | --- |
| GPIO 4, 17, 27, 22, 5, 6, 13, 19, 26, 18, 23, 24, 25, 12, 16, 20 | inputs of units 0 to 15, pull-down on | 1 kohm each |
| USB port, or GPIO 15 (RXD) | UART TX | USB-serial adapter, or 1 kohm |
| USB port, or GPIO 14 (TXD) | UART RX | same |
| GND | GND | common ground |

An I2C FRAM (for example 32 kB at address 0x50) keeps counters over a power cut.
For E5 the board is fed from a supply that can be switched off without cutting the Pi.

Record: `$asset,ref,unit,clock_ms,boot,seq,state,exposure_ms,event,incident,action*CRC16`.
Events are B (boot), E (exposure report, every minute), F (drop), U (back) and M
(maintenance: R replaced, P preventive, I inspected). `clock_ms` is the running time
of the logger over all boots, so it stops during a cut.

## Protocol

Build and check on the PC first:

    python -m ziglang cc -O2 -std=c99 core/logger.c port_host/main.c -o logger_host.exe
    python bench.py sil --exe logger_host.exe --out ../../data/v3/bench/sil.csv --hours 1 --seeds 10

Then on the bench, with the board configured:

    python bench.py schedule --hours 24 --seed 1 --out s24.txt
    python receiver.py --port /dev/ttyACM0 --out log24.txt --hours 24.1 &
    python truth_rpi.py s24.txt truth24.csv
    python bench.py analyse --log log24.txt --truth truth24.csv --out e24.csv

and, for the run with cuts and maintenance codes,

    python bench.py analyse --log logc.txt --truth truthc.csv --cuts cuts.csv --actions actions.csv --out ec.csv

`cuts.csv` has a column `wall` with the time of each cut, read on the Pi with
`date +%s.%N` as the supply is switched off; by hand that is good to about half a
second, against a loss of up to 10 s. `actions.csv` has the columns `unit` and `code`
in the order typed. The analysis fits the offset and the drift of the clock of the
board from the drops themselves, one line per boot, so an ordinary crystal does not
break the match. It was checked on the output of the compiled logger with clocks 20
and 80 ppm away and with cuts; `tests/test_records.py` repeats it on synthetic logs.

| Test | What is done | What is measured |
| --- | --- | --- |
| E1 exposure | 24 h run (2 h if 24 is not possible), no cuts | error of the exposure of each unit against `truth24.csv`, in ms and ppm |
| E2 single drops | in the schedule, 20 per hour | drops found, false drops, time error |
| E3 common drops | in the schedule, 4 per hour, 3 to 8 units in 30 ms | events numbered as one incident, single drops taken as common |
| E4 record faults | `analyse` spoils 1, 5, 10 and 25 % of the lines of the real log | lines rejected, repeats dropped, records missing against those removed |
| E5 power cuts | supply of the board cut 5 times at unplanned moments, at least 15 min apart, 20 s each | exposure lost per cut (at most 10 s expected), sequence never repeated |
| E6 classification | maintenance codes sent as `M05R`, `M05P` | actions stored under the right unit and code |
| E7 effect on plans | `experiments/fleet_study.py records` | cost and cover of plans made from spoiled records (simulation, done) |

The limits to judge the run by are fixed before it: no drop missed in the clean
stream, no false drop, no sequence number used twice, and at most 10 s of exposure
lost per cut. The clock of the Pi is the reference of E1; its error against NTP
should be noted (`chronyc tracking`) at the start and the end.

Keep for each run: part number and revision of the board, HAL version, compiler and
flags, commit, `s24.txt`, `truth24.csv`, `log24.txt`.
