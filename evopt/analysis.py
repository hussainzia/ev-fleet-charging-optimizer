"""Sensitivity analysis: how cost and service quality change with the grid connection size."""

import copy

import numpy as np
import pandas as pd

from .metrics import evaluate
from .strategies import edf_heuristic, optimize


def grid_limit_sweep(scn, limits, time_limit_s=30):
    rows = []
    for limit in limits:
        s = copy.deepcopy(scn)
        s.site.grid_limit_kw = float(limit)
        for strategy in (edf_heuristic, optimize):
            r = evaluate(s, strategy(s, time_limit_s=time_limit_s) if strategy is optimize
                         else strategy(s))
            r["strategy"] = "Optimized" if strategy is optimize else "EDF heuristic"
            rows.append(r)
    return pd.DataFrame(rows)


def default_limits(scn, n=9):
    """From just above the base load peak up to the uncontrolled peak."""
    base_peak = float((scn.site.base_load_kw - scn.site.pv_kw).max())
    max_ev = sum(ev.p_max_kw for ev in scn.evs)
    lo = max(base_peak + 20, 40)
    hi = base_peak + 0.6 * max_ev
    return np.round(np.linspace(lo, hi, n), -1)


def min_feasible_limit(df):
    """Smallest grid limit at which each strategy delivers all required energy."""
    ok = df[df["unmet_kwh"] < 0.5]
    return ok.groupby("strategy")["grid_limit_kw"].min()


def charger_sweep(scn, counts, time_limit_s=30):
    """How many chargers does the fleet really need? Solves the MILP for each charger count."""
    rows = []
    for k in counts:
        s = copy.deepcopy(scn)
        s.site.chargers = int(k)
        for strategy in (edf_heuristic, optimize):
            sched = strategy(s, time_limit_s=time_limit_s) if strategy is optimize else strategy(s)
            r = evaluate(s, sched)
            r["strategy"] = "Optimized" if strategy is optimize else "EDF heuristic"
            r["chargers"] = int(k)
            r["mip_gap"] = sched.mip_gap
            rows.append(r)
    return pd.DataFrame(rows)


def min_chargers(df):
    """Fewest chargers with which each strategy fully charges every car."""
    ok = df[df["cars_fully_charged"] == df["cars"]]
    return ok.groupby("strategy")["chargers"].min()
