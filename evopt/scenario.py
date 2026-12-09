"""Scenario generation: the fleet, the site and the tariff.

Units: power in kW, energy in kWh, money in $, time in slots of `dt` hours.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EV:
    id: int
    arrival: int            # first slot the car is plugged in
    departure: int          # first slot the car is gone (exclusive)
    capacity_kwh: float     # usable battery size
    soc_arrival: float      # state of charge on arrival, 0-1
    soc_target: float       # required state of charge at departure, 0-1
    p_max_kw: float         # charger / on-board charger limit
    efficiency: float = 0.92

    @property
    def energy_needed_kwh(self):
        """Energy that must reach the battery."""
        return max(0.0, (self.soc_target - self.soc_arrival) * self.capacity_kwh)

    def max_deliverable_kwh(self, dt):
        return self.p_max_kw * self.efficiency * dt * (self.departure - self.arrival)

    def required_kwh(self, dt):
        """Energy requirement capped at what is physically possible during the stay."""
        return min(self.energy_needed_kwh, self.max_deliverable_kwh(dt))


@dataclass
class Site:
    grid_limit_kw: float              # grid connection (transformer) limit
    base_load_kw: np.ndarray          # other site consumption per slot
    pv_kw: np.ndarray                 # solar generation per slot
    price: np.ndarray                 # import price $/kWh per slot
    feed_in_price: float = 0.0        # $/kWh paid for exported energy
    demand_charge: float = 15.0       # $/kW per month on the peak import
    chargers: int = None              # number of physical chargers (None = one per car)
    p_min_kw: float = 4.2             # minimum charging power when a charger is on (6 A, 3-phase)


@dataclass
class Scenario:
    name: str
    evs: list
    site: Site
    dt: float = 0.25                  # hours per slot
    start_hour: float = 0.0           # clock hour of slot 0
    T: int = 96
    labels: list = field(default_factory=list)

    def hour_of(self, t):
        return (self.start_hour + t * self.dt) % 24

    def clock(self, t):
        h = self.hour_of(t)
        return f"{int(h):02d}:{int(round((h % 1) * 60)):02d}"


def tou_price(hours, off_peak=0.12, shoulder=0.20, peak=0.35):
    """Time-of-use tariff: peak 17-22h, off-peak 23-07h, shoulder otherwise."""
    price = np.full(len(hours), shoulder)
    price[(hours >= 17) & (hours < 22)] = peak
    price[(hours >= 23) | (hours < 7)] = off_peak
    return price


def _slot(hour, start_hour, dt, T):
    return int(np.clip(round(((hour - start_hour) % 24) / dt), 0, T))


def depot_scenario(n_evs=40, seed=7, grid_limit_kw=200.0, chargers=None, T=96, dt=0.25):
    """Overnight depot of electric delivery vans. Horizon 14:00 -> 14:00."""
    rng = np.random.default_rng(seed)
    start = 14.0
    hours = (start + np.arange(T) * dt) % 24

    evs = []
    for i in range(n_evs):
        arr_h = float(np.clip(rng.normal(18.0, 1.0), 15.5, 21.5))
        dep_h = float(np.clip(rng.normal(6.5, 0.6), 5.0, 8.5))
        cap = float(rng.choice([68.0, 75.0, 90.0]))
        evs.append(EV(
            id=i,
            arrival=_slot(arr_h, start, dt, T),
            departure=_slot(dep_h, start, dt, T),
            capacity_kwh=cap,
            soc_arrival=float(np.clip(rng.normal(0.30, 0.10), 0.08, 0.6)),
            soc_target=0.90,
            p_max_kw=float(rng.choice([11.0, 22.0], p=[0.7, 0.3])),
        ))

    base = np.where((hours >= 7) & (hours < 19), 25.0, 10.0) + rng.normal(0, 1.0, T)
    site = Site(grid_limit_kw=grid_limit_kw, base_load_kw=np.clip(base, 0, None),
                pv_kw=np.zeros(T), price=tou_price(hours), chargers=chargers)
    return Scenario("depot", evs, site, dt=dt, start_hour=start, T=T)


def workplace_scenario(n_evs=40, seed=7, grid_limit_kw=150.0, pv_kwp=150.0, chargers=None,
                       T=96, dt=0.25):
    """Office car park with rooftop solar. Horizon 06:00 -> 06:00."""
    rng = np.random.default_rng(seed)
    start = 6.0
    hours = (start + np.arange(T) * dt) % 24

    evs = []
    for i in range(n_evs):
        arr_h = float(np.clip(rng.normal(8.7, 0.6), 7.0, 10.5))
        dep_h = float(np.clip(rng.normal(17.3, 0.8), 15.0, 20.0))
        cap = float(rng.choice([50.0, 60.0, 77.0, 82.0]))
        evs.append(EV(
            id=i,
            arrival=_slot(arr_h, start, dt, T),
            departure=_slot(dep_h, start, dt, T),
            capacity_kwh=cap,
            soc_arrival=float(np.clip(rng.normal(0.45, 0.12), 0.1, 0.75)),
            soc_target=0.80,
            p_max_kw=11.0,
        ))

    # clear-sky-ish PV bell curve between 06:30 and 18:30 with some cloud noise
    pv = pv_kwp * np.clip(np.sin(np.pi * (hours - 6.5) / 12.0), 0, None) ** 1.3
    pv *= np.clip(1 - 0.25 * rng.random(T), 0.5, 1.0)
    base = np.where((hours >= 8) & (hours < 18), 60.0, 20.0) + rng.normal(0, 2.0, T)
    site = Site(grid_limit_kw=grid_limit_kw, base_load_kw=np.clip(base, 0, None), pv_kw=pv,
                price=tou_price(hours), feed_in_price=0.05, chargers=chargers)
    return Scenario("workplace", evs, site, dt=dt, start_hour=start, T=T)


SCENARIOS = {"depot": depot_scenario, "workplace": workplace_scenario}
