# Joint spares provisioning when the dependence between demands is unknown

Code, data and results of a study of spares for assets that work without resupply
(P. Lamo and R. S. Alonso).

An asset works for a period without resupply and carries spares for many items, that is,
part types that cannot replace each other. The programs here compute the cheapest stock that covers every demand with a given
probability, certify it, and predict the demands from failure records.

No shipboard failure records are used, because we found none in public. Ship and
fleet results are computed or simulated from the parameters in
`analysis/fleet_params.json`, which says which ones are published and which are
assumed. The observed demands are of two
kinds: replacement orders of dozers and haul trucks from a mining operator, and failures of
the Backblaze storage drives.

## Layout

    jointspares/    the library: demand laws, exact plans, dependent plans, failure model
    experiments/    one script per study, plus tables and figures
    tests/          pytest
    data/v3/        results; raw/ has one row per plan and mission
    data/external/  mining orders and storage drives, reduced to counts
    examples/       small synthetic record and mission file for the planner
    bench/          logger for a microcontroller, planner on a Raspberry Pi 5, energy templates
    analysis/       parameters, the fleet generator and the scripts of earlier versions
    paper/          LaTeX sources of the previous article
    data/v2/        results of earlier versions; `ship_cases.json` is still read by `ship_case.py`

## Install

Python 3.10.

    pip install -r requirements-paper.txt
    python -m pytest tests

`requirements.txt` is enough for the library alone. `requirements-nuts.txt` is only for
the comparison with NUTS and needs its own environment.

## Plan from your own records

With the files of `examples/`:

    python -m jointspares train examples/records.csv --out model.npz --random item ship ship_ref
    python -m jointspares plan model.npz examples/mission.csv --level 0.99
    python -m jointspares plan model.npz examples/mission.csv --budget 40
    python -m jointspares plan model.npz examples/mission.csv --level 0.99 --joint

`python -m jointspares --help` describes the columns. The planner warns when a covariate of
the mission is outside the values on record, because the stock can then come out far too
large, and lists every item, maker or ship that the record does not have. `--joint` adds the
cost of a plan for the joint law of the model. It is informative only if `--random` includes an
effect common to the items of a period, with one level per asset and period, as in
`--random item ship ship_ref ship_mission`.

From Python:

```python
from jointspares import poisson_lognormal, robust_plan, bonferroni_plan
laws = [poisson_lognormal(mean, 0.6) for mean in (0.4, 0.2, 1.8)]
robust_plan(laws, [1.0, 0.6, 4.0], 0.99)      # any positive dependence
bonferroni_plan(laws, [1.0, 0.6, 4.0], 0.99)  # any dependence
```

How long must a record be before the dependence matters more than the rates? With the
demands of past periods, one row per period and one column per item:

```python
import numpy as np
from jointspares import break_even, fitted_load, negative_binomial, robust_plan, together
Y = np.random.default_rng(0).negative_binomial(3, 0.6, (200, 5))      # your counts here
mean, phi = Y.mean(axis=0), 3.0                                       # phi: from the fitted model
laws = [negative_binomial(m, phi) for m in mean]
s = robust_plan(laws, np.ones(5), 0.95).plan
load = fitted_load(mean, phi, s)      # means and phi both estimated from the record
short = (Y > s).sum(axis=1)
theta = short[short > 0].mean()       # items short in the periods with a shortage
apart = together(laws, s, np.prod([l.cdf(k) for l, k in zip(laws, s)]))   # the same if the items were independent
break_even(load, theta, apart)        # periods; infinite if the shortages coincide no more than by chance
```

A count of `theta` needs many shortages, and at a 95 % target 200 periods have about ten. With
records of that size take `theta` from a model fitted with an effect common to the items of a
period, as `together(laws, plan, mixture.cover(plan))`. The result is an order of magnitude.

## Reproduce the paper

Set `OPENBLAS_NUM_THREADS=1`. Times are for a laptop with four cores.

| Command (in `experiments/`) | Output in `data/v3/` | Paper | Time |
| --- | --- | --- | --- |
| `limits.py` | `limits.json` | limits of the theory | 1 min |
| `scaling.py` | `scaling.csv` | exact solution and scalability | 25 min |
| `dependence_value.py map`, `matched`, `events`, `negative`, `rates`, `both`, `gamma` | `dependence_*.csv` | value of the dependence, errors in the rates | 1 h, 14 cores |
| `machines.py length`, `spread`, `forward`, each with `--days 84` and `28` | `raw/machines_*`, `machines_spread_*` | mining fleets | 1.5 h with 14 cores |
| `machines.py forward --silences` | `raw/machines_forward_84d_silences*` | the same without leaving out the periods without orders (supplement) | 5 min with 14 cores |
| `machines.py checks` | `raw/machines_checks_*` | mining fleets, other periods, lost orders, shuffled orders (supplement) | 5 min with 14 cores |
| `stores.py forward`, `halves`, `late`, `years`, all with `--days 28` and `84` | `raw/stores_*` | mining fleets, one store for the whole fleet; `late` and `years` look for the reason of the low cover of `halves` | 25 min with 14 cores |
| `scenario_check.py` | `scenario_check.csv` | plans from simulated scenarios (supplement) | 2 min |
| `record_check.py posterior`, `model`, both also with `--pilot` and with `--shared 0.5`, and `fleets` | `record_check*.csv`, `record_model*.csv`, `record_fleets.csv` | cost of planning from simulated records | 4 h with 14 cores |
| `estimation.py plans --reps 100`, `plans --reps 40 --mean 0.25`, `scales --reps 40` | `raw/estimation_*` | how much record is needed | 3 h |
| `nuts_check.py campaigns`, `large` (environment of `requirements-nuts.txt`) | `raw/estimation_nuts*` | comparison with NUTS (supplement) | 2 h |
| `fleet_study.py plans --fleets 40` | `raw/fleet_plans_*` | simulated fleets | 1.5 h |
| `fleet_study.py events --fleets 20` | `raw/fleet_events_*` | supply events | 45 min |
| `fleet_study.py records --fleets 15` | `raw/fleet_records_*` | record faults | 10 min |
| `fleet_study.py priors --fleets 40` | `raw/fleet_priors_*` | priors (supplement) | 30 min |
| `fleet_study.py mission --fleets 40` | `raw/fleet_mission_*` | effect common to a mission, check of the dependence | 50 min |
| `drives.py run --days 28 --period`, `run --days 14`, both with `--group model` and `family` | `raw/drives_*` | storage drives | 3 h |
| `drives.py recent` with `--days` 28, 14 and both groups | `raw/drives_*_recent*` | model fitted to the last 26 weeks | 5 min |
| `drives.py shared` with `--days` 7, 14, 28 and both groups | `drives_shared_*` | dependence in the drives | 20 min |
| `drives.py seeds --days 28` | `drives_seeds_*` | effect of the random draws (supplement) | 30 min |
| `ship_case.py` | `ship_case*` | passenger ship | 5 min |
| `draws.py` | `draws.csv` | number of predictive draws (supplement) | 20 min |
| `summary.py` with `fleets`, `priors`, `mission`, `events`, `records`, `drives`, `estimation`, `machines`, `assumed`, `stores`, `break_even` | `summary_*.csv` | intervals over fleets and blocks, break-even records | 15 min |
| `verify.py replay`, `starts` | `verify_*.csv` | stored results against the present code | 20 min |
| `paper_numbers.py`, `figures.py` | LaTeX macros, tables, figures | all | 1 min |

In `record_check*.csv` and `record_model*.csv`, `know` is the extra cost of the plans at the mean
cover of the plan for the true laws if the items of the period planned are independent. `know_25`,
`know_50` and `know_100` are the same if they share that percentage of the variance of their
rates. In `raw/machines_forward_*`, `yearly` is the model without common effects refitted only on
the dates on which the one with them is.

Every script fixes its seeds. A run with other versions of the libraries or on another
processor can still differ slightly in a few fleets, because some random generators use a
variable number of draws and the last digits of a fit can shift the rest of the sequence. A fleet or campaign that fails is listed in the `_info` file
and at the end of the log. The supplement has a table with the file behind each table and
figure. `paper_numbers.py` and `figures.py` write to `build/`, or to the folder given with
`--out`. The first needs all of the results above and those of `bench/rpi5/bench.py all` on a PC.

## Data

`data/external/uwa` has the number of replacement orders of 25 parts per machine and
fortnight, a cost weight for each part, and in `silences.csv.gz` the fortnights left out because
the machine had more than 60 days without orders. `analysis/external/uwa_prep.py` makes them from
the file `wo-mobileequip-anon-600k.xlsx` of the UWA Prognostics Data Library
(https://github.com/nlp-tlp/pdl_excavator, commit 95486de), described by M. Hodkiewicz and
M. T.-W. Ho, *Cleaning historical maintenance work order data for reliability analysis*,
J. Qual. Maint. Eng. 22(2), 146-163, 2016. The source is licensed CC BY 4.0, and so are these
counts. Changes made: orders were classified by a dictionary, counted and renumbered; the
texts are not included. With `--sheet DIR` the script also draws a sample of orders to be read by
hand without seeing the class that the dictionary gave them. That check has not been done yet.

`data/external/backblaze` has daily counts of drives and failures by cluster, vault and
model, from October 2024 to September 2026, obtained with
`analysis/external/backblaze_prep.py` from the files that Backblaze publishes at
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data. Backblaze asks to be
cited as the source and does not allow the data to be sold. `sha256.txt` identifies the
original archives.

## Hardware

`bench/` has code and protocols for a logger and for the planner on a Raspberry Pi 5. The
logger has been tested only as software in simulated time, and the planner only on a PC. The
test of the logger, `bench/stm32/bench.py sil`, needs any C compiler, for example
`pip install ziglang`. No measurement on those boards exists yet.

## Earlier versions

Tags `v1.2-tr` and `v1.3` keep the previous article, *Ship-Wide and Ship-Product
Heterogeneity in Joint Spares Provisioning for Passenger-Ship Power Electronics*, with its
scripts (`analysis/`) and results (`data/v2/`). Two faults found afterwards affect them. The
likelihood optimiser of `analysis/hglmm.py` could stop below the maximum, and the incident
plans of `analysis/fleet_dep.py` counted the event losses twice. The library `jointspares`
replaces both.

## Licence

MIT for the code (`LICENSE`). The mining counts are under CC BY 4.0 and the drive counts keep
the terms of Backblaze.
