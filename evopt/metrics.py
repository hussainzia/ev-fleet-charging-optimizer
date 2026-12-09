"""Turn a schedule into costs and KPIs, and check it against every constraint."""

import numpy as np
import pandas as pd


def evaluate(scn, sched):
    site, dt = scn.site, scn.dt
    P = sched.power
    ev_load = P.sum(axis=0)
    net = site.base_load_kw - site.pv_kw + ev_load
    imp = np.clip(net, 0, None)
    exp = np.clip(-net, 0, None)

    eff = np.array([ev.efficiency for ev in scn.evs])
    delivered = (P * eff[:, None]).sum(axis=1) * dt
    required = np.array([ev.required_kwh(dt) for ev in scn.evs])
    wanted = np.array([ev.energy_needed_kwh for ev in scn.evs])
    unmet = np.clip(required - delivered, 0, None)

    energy_cost = float((site.price * imp).sum() * dt - site.feed_in_price * exp.sum() * dt)
    peak = float(imp.max())
    demand_cost = site.demand_charge / 30.0 * peak
    ev_kwh = float(ev_load.sum() * dt)

    # solar used on site (by the building or the cars) instead of exported
    pv_used = float(np.minimum(site.pv_kw, site.base_load_kw + ev_load).sum() * dt)
    pv_total = float(site.pv_kw.sum() * dt)

    off_peak = site.price <= site.price.min() + 1e-9
    return {
        "strategy": sched.name,
        "total_cost": energy_cost + demand_cost,
        "energy_cost": energy_cost,
        "demand_cost": demand_cost,
        "peak_kw": peak,
        "grid_limit_kw": site.grid_limit_kw,
        "overload_kwh": float(np.clip(imp - site.grid_limit_kw, 0, None).sum() * dt),
        "ev_energy_kwh": ev_kwh,
        "avg_ev_price": float((site.price * ev_load).sum() * dt / ev_kwh) if ev_kwh else 0.0,
        "off_peak_share": float(ev_load[off_peak].sum() / ev_load.sum()) if ev_kwh else 0.0,
        "unmet_kwh": float(unmet.sum()),
        "cars_fully_charged": int((delivered >= wanted - 0.05).sum()),
        "cars": len(scn.evs),
        "pv_self_consumption": pv_used / pv_total if pv_total else None,
        "max_cars_charging": int((P > 1e-6).sum(axis=0).max()),
        "solve_time_s": sched.solve_time,
        "status": sched.status,
    }


def check_feasibility(scn, sched, tol=1e-4):
    """Return a list of constraint violations (empty list = feasible)."""
    problems = []
    P, dt, site = sched.power, scn.dt, scn.site
    for i, ev in enumerate(scn.evs):
        outside = np.r_[P[i, :ev.arrival], P[i, ev.departure:]]
        if (outside > tol).any():
            problems.append(f"EV {i} charges while not plugged in")
        if (P[i] > ev.p_max_kw + tol).any():
            problems.append(f"EV {i} exceeds its max power")
        if (P[i] < -tol).any():
            problems.append(f"EV {i} has negative power")
    imp = np.clip(site.base_load_kw - site.pv_kw + P.sum(axis=0), 0, None)
    if (imp > site.grid_limit_kw + 1e-3).any():
        problems.append(f"grid limit exceeded (peak {imp.max():.1f} kW > {site.grid_limit_kw} kW)")
    if site.chargers is not None and ((P > tol).sum(axis=0) > site.chargers).any():
        problems.append("more cars charging than chargers")
    return problems


def comparison_table(scn, schedules):
    return pd.DataFrame([evaluate(scn, s) for s in schedules]).set_index("strategy")
