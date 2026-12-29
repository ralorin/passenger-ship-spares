"""
Simulated passenger-ship fleet with known truth.

Fleet parameters, their sources and the ones that are assumptions are in
analysis/fleet_params.json. Nothing here is a field record.

A mission is a cruise. For item p in zone z of ship s on mission t the
ordinary failures are Poisson with mean

    hours * field_factor / MTBF_p * temperature term * (age / 5)^(k - 1)
          * exp(maker effect + u_s + w_sp) * cell multiplier

and supply events arrive as a Poisson process per ship. An event has a severity a
(the expected share of units lost, fixed or beta distributed) and hits each
item with probability `reach`; a hit item loses Poisson(N a) units.
Several events in one mission are possible.

The two worlds differ in what the predictor can match:
  exact      planned hours are the hours run, the log rate is linear in the
             recorded covariates and the cell multiplier is gamma: the negative
             binomial model of jointspares.hierarchical holds as written
  realised   hours, temperature and occupancy differ from the plan, the
             temperature term is Arrhenius and the multiplier is lognormal

Because the truth is known, the cover of a plan on a mission is computed as a
probability given the ship's own effects, by averaging products of Poisson
distribution functions over realisations of the mission, instead of scoring one
simulated outcome.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "analysis")]
from jointspares.laws import poisson_cdf_at  # noqa: E402
from fleet import SD, arrhenius, hours_per_day, itinerary, latent, zone_counts, zone_temp  # noqa: E402

PAR = json.load(open(os.path.join(HERE, "..", "analysis", "fleet_params.json"), encoding="utf-8"))
REFS = list(PAR["products"])
COST = np.array([PAR["products"][p]["cost"] for p in REFS])
BETA_TEMP = PAR["activation_energy_ev"] / 8.617e-5 / 295.15 ** 2      # slope of the Arrhenius term at 22 C

WORLD = dict(exact=False, latent="normal", stress=0.0, misclass=0.0, lot=False, refit=False,
             field_factor=PAR["field_factor"], ship_frac=1.0, horizon=PAR["horizon_days"],
             train=PAR["train_days"], events=0.0, severity=0.0, spread=0.0, reach=1.0, tag_miss=0.0,
             persistent=1.0, change=0.0)
WORK = dict(WORLD, misclass=0.10, lot=True, refit=True)
SCENARIOS = {
    "well specified": dict(WORLD, exact=True),
    "realised conditions": WORLD,
    "heavy tails": dict(WORLD, latent="t3"),
    "common stress": dict(WORLD, stress=0.6),
    "operational": WORK,
    "sparse record": dict(WORK, ship_frac=0.5, horizon=365, train=274),
    "datasheet valid": dict(WORK, field_factor=1.0),
    # differences between ships and makers twice as large; a rate that changes once, at a
    # random day of the record or after it, for each item and maker
    "wide spreads": dict(WORK, persistent=2.0),
    "changing rates": dict(WORK, change=0.6),
}


def units(g):
    return g.N.to_numpy(float)


def simulate(w, rng):
    """Cells of every mission: planned covariates, exposures, records and, in
    columns starting with `_`, the truth."""
    makers = PAR["makers_per_product"]
    m_eff = {(p, k): latent(w["latent"], SD["maker"], 1, rng)[0] for p in REFS for k in range(makers)}
    wide = w["persistent"]
    turn = {k: (rng.uniform(0, w["horizon"]), rng.normal(0, w["change"])) for k in m_eff} if w["change"] else {}
    rows, ship = [], 0
    for cls, c in PAR["classes"].items():
        n = max(1, round(c["ships"] * w["ship_frac"]))
        maker = {p: int(rng.integers(makers)) for p in REFS}
        lot = None
        if w["lot"] and rng.random() < 0.5:
            lot = (str(rng.choice(REFS)), set(np.flatnonzero(rng.random(n) < 0.5)))
        counts = zone_counts(c)
        for i in range(n):
            u = latent(w["latent"], SD["tau"], 1, rng)[0]
            v = {p: latent(w["latent"], SD["omega"], 1, rng)[0] for p in REFS}
            age0 = rng.uniform(*PAR["age_years"])
            refit = rng.uniform(0, w["horizon"]) if w["refit"] and rng.random() < 0.3 else None
            for t, m in enumerate(itinerary(cls, w["horizon"], rng)):
                normal = PAR["regions"][m["region"]][m["season"]]
                for p in REFS:
                    spec = PAR["products"][p]
                    for zone, per in spec["zones"].items():
                        N = counts[zone] * per
                        if N == 0:
                            continue
                        age = age0 + m["start"] / 365.0
                        if refit is not None and m["start"] >= refit and zone.endswith("cabin"):
                            age = (m["start"] - refit) / 365.0
                        age = max(age, 0.25)
                        base = (math.log(w["field_factor"] / spec["mtbf_h"]) + wide * u + wide * v[p] + wide * m_eff[(p, maker[p])]
                                + (PAR["weibull_shape"] - 1) * math.log(age / 5.0))
                        if lot and lot[0] == p and i in lot[1]:
                            base += math.log(PAR["lot_factor"])
                        if turn and m["start"] >= turn[p, maker[p]][0]:
                            base += turn[p, maker[p]][1]
                        if w["exact"]:
                            base += math.log(arrhenius(zone_temp(zone, 22.0))) + (0.3 if zone == "technical" else
                                    0.2 if zone == "galley" else 1.0 if zone == "exterior" else 0.1) \
                                    * BETA_TEMP * (normal - 22.0)
                        rows.append((ship, cls, zone, p, f"{p}:{maker[p]}", t, m["start"], m["nights"], normal,
                                     m["occ_plan"], age, N, spec["mtbf_h"],
                                     N * m["nights"] * hours_per_day(spec["use"], m["occ_plan"], normal), base))
            ship += 1
    d = pd.DataFrame(rows, columns=["ship", "cls", "zone", "ref", "maker", "mission", "start", "nights",
                                    "temp_normal", "occ_plan", "age", "N", "mtbf_h", "hours_plan", "_base"])
    d["sp"] = d.ship.astype(str) + ":" + d.ref
    d["temp_c"], d["log_age"], d["occ_c"] = d.temp_normal - 22.0, np.log(d.age / 5.0), d.occ_plan - 0.9
    d["crew"] = (d.zone == "crew_cabin").astype(float)
    # temperature acts through the zone, so each zone type has its own slope
    for z in ("exterior", "technical", "galley"):
        d[f"temp_{z}"] = d.temp_c * (d.zone == z)
    d["temp_inside"] = d.temp_c * ~d.zone.isin(["exterior", "technical", "galley"])
    code = d.groupby(["ship", "mission"], sort=False).ngroup().to_numpy()
    mu, hours = realise(w, d, 1, rng, code)
    nights = d.groupby(code).nights.first().to_numpy()
    events = rng.poisson(w["events"] * nights / 365.0)
    extra = np.zeros(len(d))
    for m in np.flatnonzero(events):
        i = np.flatnonzero(code == m)
        extra[i] = event_means(w, d.iloc[i], events[[m]], rng)[0]
    y, e = rng.poisson(mu[0]), rng.poisson(extra)
    swaps = rng.binomial(rng.poisson(0.3 * mu[0]), w["misclass"])       # preventive swaps logged as failures
    missed = rng.binomial(e, w["tag_miss"])                             # event losses logged as ordinary
    d["hours"], d["events"] = hours[0], events[code]
    d["ordinary"], d["tagged"], d["failures"] = y + swaps + missed, e - missed, y + swaps + e
    return d


def realise(w, g, K, rng, code=None):
    """K realisations of the Poisson means of the cells of g given the ships: means and
    hours, both (K, cells). `code` numbers the mission of each cell (one if omitted)."""
    code = np.zeros(len(g), int) if code is None else code
    nm = code.max() + 1
    plan, base = g.hours_plan.to_numpy(), g["_base"].to_numpy()
    if w["exact"]:
        phi = 1 / SD["eps"] ** 2
        return plan * np.exp(base) * rng.gamma(phi, 1 / phi, (K, len(g))), np.broadcast_to(plan, (K, len(g)))
    first = np.unique(code, return_index=True)[1]
    amb = (g.temp_normal.to_numpy()[first] + rng.normal(0, 2.0, (K, nm)))[:, code]
    occ = np.clip(g.occ_plan.to_numpy()[first] + rng.normal(0, 0.03, (K, nm)), 0.3, 1.0)[:, code]
    zones = g.zone.to_numpy()
    use = g.ref.map(lambda r: PAR["products"][r]["use"]).to_numpy()
    hd, lt = np.empty((K, len(g))), np.empty((K, len(g)))
    for u in np.unique(use):
        j = np.flatnonzero(use == u)
        hd[:, j] = (24.0 * np.minimum(1.0, 0.5 + 0.03 * np.abs(amb[:, j] - 22.0)) if u == "hvac"
                    else hours_per_day(u, occ[:, j], 22.0))
    for z in np.unique(zones):
        j = np.flatnonzero(zones == z)
        lt[:, j] = np.log(arrhenius(zone_temp(z, amb[:, j])))
    hours = units(g) * g.nights.to_numpy() * hd
    e = rng.normal(0, SD["eps"], (K, len(g)))
    if w["stress"]:                      # a mission-wide multiplier with mean one
        e = e + w["stress"] * rng.standard_normal((K, nm))[:, code] - w["stress"] ** 2 / 2
    return hours * np.exp(base + lt + e), hours


def event_means(w, g, n, rng):
    """Expected losses per cell from n[k] events in realisation k."""
    refs, N = pd.factorize(g.ref)[0], units(g)
    out = np.zeros((len(n), len(g)))
    for e in range(int(n.max()) if len(n) else 0):
        on = np.flatnonzero(n > e)
        a = np.full(len(on), w["severity"])
        if w["spread"]:                                         # gamma severity, coefficient of variation `spread`
            k = w["spread"] ** -2
            a = np.minimum(rng.gamma(k, w["severity"] / k, len(on)), 0.5)
        hit = rng.random((len(on), refs.max() + 1)) < w["reach"]
        out[on] += a[:, None] * N * hit[:, refs]
    return out


class Truth:
    """Cover and expected shortage of plans on one mission, given the ship."""

    def __init__(self, w, g, refs, K, rng):
        code = np.array([refs.index(p) for p in g.ref])
        agg = np.zeros((len(g), len(refs)))
        agg[np.arange(len(g)), code] = 1.0
        mu, _ = realise(w, g, K, rng)
        self.w = np.full(K, 1.0 / K)
        if w["events"]:
            rate = w["events"] * g.nights.iloc[0] / 365.0
            p0 = math.exp(-rate)
            n = positive_poisson(rate, K, rng)
            mu2, _ = realise(w, g, K, rng)
            mu = np.vstack([mu, mu2 + event_means(w, g, n, rng)])
            self.w = np.r_[np.full(K, p0 / K), np.full(K, (1 - p0) / K)]
        self.mu = mu @ agg

    def cover(self, plan, event=None):
        """event: None for any mission, True for missions with a supply event, False without."""
        half = len(self.w) // 2 if event is not None else 0        # first the missions without events
        i = slice(None) if event is None else slice(half, None) if event else slice(half)
        out = self.w[i] / self.w[i].sum()
        for j, s in enumerate(plan):
            out = out * poisson_cdf_at(self.mu[i, j], int(s))
        return float(out.sum())

    def shortage(self, plan):
        """Expected units short, over all items. For a Poisson demand of mean m,
        E (Y - s)^+ = m Pr(Y >= s) - s Pr(Y > s)."""
        t = 0.0
        for j, s in enumerate(plan):
            m = self.mu[:, j]
            below = poisson_cdf_at(m, int(s) - 1) if s else 0.0
            t += float(self.w @ (m * (1.0 - below) - s * (1.0 - poisson_cdf_at(m, int(s)))))
        return t


def positive_poisson(rate, size, rng):
    """Poisson conditioned to be at least one; `rate` may have one value per draw."""
    u = rng.random(size) * -np.expm1(-rate) + np.exp(-rate)
    return np.maximum(poisson.ppf(np.minimum(u, 1 - 1e-15), rate).astype(int), 1)
