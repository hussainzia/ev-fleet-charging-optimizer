"""Charging strategies: two rule-based baselines and the mathematical optimizer.

Every strategy returns a `Schedule` whose `power` matrix holds the grid-side charging power
of each EV (rows) in each time slot (columns), in kW.
"""

import time
from dataclasses import dataclass

import numpy as np
from ortools.linear_solver import pywraplp

from .scenario import Scenario

UNMET_PENALTY = 5.0        # $/kWh of energy a car does not get (far above any tariff)
OVERLOAD_PENALTY = 1000.0  # $/kWh above the grid limit (only used if the limit is impossible)
TIE_BREAK = 1e-6           # tiny preference for charging earlier when prices are equal


@dataclass
class Schedule:
    name: str
    power: np.ndarray       # (n_evs, T) kW
    solve_time: float = 0.0
    status: str = "OK"
    mip_gap: float = None


# --------------------------------------------------------------------------- baselines
def uncontrolled(scn: Scenario) -> Schedule:
    """'Plug and charge': every car charges at full power as soon as it gets a charger.

    No site-level control at all. With a limited number of chargers, cars queue first-come
    first-served and keep the charger until they are full.
    """
    t0 = time.perf_counter()
    n, T, dt = len(scn.evs), scn.T, scn.dt
    P = np.zeros((n, T))
    remaining = np.array([ev.required_kwh(dt) for ev in scn.evs])
    K = scn.site.chargers or n
    plugged = set()
    queue = sorted(range(n), key=lambda i: scn.evs[i].arrival)

    for t in range(T):
        # release cars that left or are full
        plugged = {i for i in plugged if t < scn.evs[i].departure and remaining[i] > 1e-9}
        for i in queue:
            ev = scn.evs[i]
            if len(plugged) >= K:
                break
            if i not in plugged and ev.arrival <= t < ev.departure and remaining[i] > 1e-9:
                plugged.add(i)
        for i in plugged:
            ev = scn.evs[i]
            p = min(ev.p_max_kw, remaining[i] / (ev.efficiency * dt))
            P[i, t] = p
            remaining[i] -= p * ev.efficiency * dt
    return Schedule("Uncontrolled", P, time.perf_counter() - t0)


def edf_heuristic(scn: Scenario) -> Schedule:
    """Rule-based smart charging: Earliest-Deadline-First with site load management.

    In every slot the power left under the grid limit (after the building load and solar) is
    given to the cars that leave soonest, up to the number of chargers. It respects all limits
    but does not look at prices.
    """
    t0 = time.perf_counter()
    n, T, dt, site = len(scn.evs), scn.T, scn.dt, scn.site
    P = np.zeros((n, T))
    remaining = np.array([ev.required_kwh(dt) for ev in scn.evs])
    K = site.chargers or n

    for t in range(T):
        headroom = max(0.0, site.grid_limit_kw - site.base_load_kw[t] + site.pv_kw[t])
        active = [i for i, ev in enumerate(scn.evs)
                  if ev.arrival <= t < ev.departure and remaining[i] > 1e-9]
        active.sort(key=lambda i: (scn.evs[i].departure, -remaining[i]))
        for i in active[:K]:
            ev = scn.evs[i]
            need = remaining[i] / (ev.efficiency * dt)
            if site.chargers is not None:
                need = max(need, site.p_min_kw)   # a charger cannot run below its min current
            p = min(ev.p_max_kw, need, headroom)
            if site.chargers is not None and p < site.p_min_kw * 0.999:
                continue
            P[i, t] = p
            headroom -= p
            remaining[i] = max(0.0, remaining[i] - p * ev.efficiency * dt)
            if headroom <= 1e-9:
                break
    return Schedule("EDF heuristic", P, time.perf_counter() - t0)


# --------------------------------------------------------------------------- optimizer
def optimize(scn: Scenario, time_limit_s=60, mip_gap=0.001, solver_name=None,
             smooth=1e-4, verbose=False) -> Schedule:
    """Cost-optimal schedule.

    LP when every car has its own charger, MILP when chargers are shared (`site.chargers`).

    minimise   sum_t price_t * import_t * dt  - feed_in * export_t * dt
             + demand_charge / 30 * peak
             + UNMET_PENALTY * sum_i unmet_i
    subject to
      energy     sum_t p_it * eff_i * dt + unmet_i >= required_i            for every car i
      power      0 <= p_it <= p_max_i   (only while car i is plugged in)
      balance    import_t - export_t = base_t - pv_t + sum_i p_it          for every slot t
      grid       import_t <= limit,  export_t <= limit
      peak       peak >= import_t
      chargers   sum_i x_it <= K,  p_min x_it <= p_it <= p_max x_it,  x binary   (MILP only)

    A tiny extra cost `smooth` per kW of change between slots keeps each car's power steady.
    """
    t0 = time.perf_counter()
    site, dt, T, evs = scn.site, scn.dt, scn.T, scn.evs
    n = len(evs)
    use_mip = site.chargers is not None and site.chargers < n
    name = solver_name or ("SCIP" if use_mip else "GLOP")
    s = pywraplp.Solver.CreateSolver(name)
    if s is None:
        raise RuntimeError(f"OR-Tools solver {name} is not available")
    if verbose:
        s.EnableOutput()
    s.SetTimeLimit(int(time_limit_s * 1000))
    inf = s.infinity()
    obj = s.Objective()

    p, x = {}, {}
    for i, ev in enumerate(evs):
        for t in range(ev.arrival, ev.departure):
            p[i, t] = s.NumVar(0.0, ev.p_max_kw, f"p_{i}_{t}")
            obj.SetCoefficient(p[i, t], TIE_BREAK * t)
            if use_mip:
                x[i, t] = s.BoolVar(f"x_{i}_{t}")
                s.Add(p[i, t] <= ev.p_max_kw * x[i, t])
                s.Add(p[i, t] >= min(site.p_min_kw, ev.p_max_kw) * x[i, t])

    # Smoothness: a tiny cost on every change in a car's charging power. The LP has many
    # equally cheap optima; this picks a steady one instead of on/off flicker.
    # (LP only: in the MILP the extra variables slow branch-and-bound down a lot.)
    if smooth > 0 and not use_mip:
        for i, ev in enumerate(evs):
            for t in range(ev.arrival + 1, ev.departure):
                d = s.NumVar(0.0, inf, f"ramp_{i}_{t}")
                s.Add(d >= p[i, t] - p[i, t - 1])
                s.Add(d >= p[i, t - 1] - p[i, t])
                obj.SetCoefficient(d, smooth)

    unmet = []
    for i, ev in enumerate(evs):
        u = s.NumVar(0.0, inf, f"unmet_{i}")
        obj.SetCoefficient(u, UNMET_PENALTY)
        unmet.append(u)
        s.Add(sum(p[i, t] * ev.efficiency * dt for t in range(ev.arrival, ev.departure)) + u
              >= ev.required_kwh(dt))

    peak = s.NumVar(0.0, inf, "peak")
    obj.SetCoefficient(peak, site.demand_charge / 30.0)
    imp, exp = [], []
    for t in range(T):
        it = s.NumVar(0.0, inf, f"import_{t}")
        et = s.NumVar(0.0, site.grid_limit_kw, f"export_{t}")
        ot = s.NumVar(0.0, inf, f"overload_{t}")
        obj.SetCoefficient(it, float(site.price[t]) * dt)
        obj.SetCoefficient(et, -site.feed_in_price * dt)
        obj.SetCoefficient(ot, OVERLOAD_PENALTY * dt)
        ev_load = [p[i, t] for i in range(n) if (i, t) in p]
        s.Add(it - et == float(site.base_load_kw[t] - site.pv_kw[t]) + sum(ev_load))
        s.Add(it <= site.grid_limit_kw + ot)
        s.Add(peak >= it)
        if use_mip:
            s.Add(sum(x[i, t] for i in range(n) if (i, t) in x) <= site.chargers)
        imp.append(it)
        exp.append(et)
    obj.SetMinimization()

    if use_mip:
        params = pywraplp.MPSolverParameters()
        params.SetDoubleParam(params.RELATIVE_MIP_GAP, mip_gap)
        status = s.Solve(params)
    else:
        status = s.Solve()

    labels = {s.OPTIMAL: "OPTIMAL", s.FEASIBLE: "FEASIBLE (time limit)",
              s.INFEASIBLE: "INFEASIBLE", s.UNBOUNDED: "UNBOUNDED", s.NOT_SOLVED: "NOT SOLVED"}
    status_txt = labels.get(status, f"STATUS {status}")
    if status not in (s.OPTIMAL, s.FEASIBLE):
        raise RuntimeError(f"Optimizer failed: {status_txt}")

    P = np.zeros((n, T))
    for (i, t), var in p.items():
        P[i, t] = max(0.0, var.solution_value())

    gap = None
    if use_mip:
        best, bound = obj.Value(), obj.BestBound()
        gap = abs(best - bound) / max(abs(best), 1e-9)
    label = "Optimized (MILP)" if use_mip else "Optimized (LP)"
    return Schedule(label, P, time.perf_counter() - t0, status_txt, gap)


STRATEGIES = {"uncontrolled": uncontrolled, "edf": edf_heuristic, "optimal": optimize}
