import numpy as np
import pytest

from evopt.metrics import check_feasibility, evaluate
from evopt.scenario import EV, Scenario, Site, depot_scenario, tou_price, workplace_scenario
from evopt.strategies import edf_heuristic, optimize, uncontrolled


def tiny_scenario(limit=20.0, chargers=None):
    """Two cars, 8 one-hour slots, cheap power in the second half."""
    T = 8
    price = np.array([0.30] * 4 + [0.10] * 4)
    evs = [EV(0, 0, 8, 50.0, 0.5, 0.7, 10.0, efficiency=1.0),
           EV(1, 0, 8, 50.0, 0.5, 0.9, 10.0, efficiency=1.0)]
    site = Site(grid_limit_kw=limit, base_load_kw=np.zeros(T), pv_kw=np.zeros(T), price=price,
                demand_charge=0.0, chargers=chargers, p_min_kw=1.0)
    return Scenario("tiny", evs, site, dt=1.0, T=T)


def test_tou_price_bands():
    p = tou_price(np.array([3.0, 12.0, 18.0, 23.5]))
    assert list(p) == [0.12, 0.20, 0.35, 0.12]


def test_lp_charges_in_cheapest_slots():
    scn = tiny_scenario()
    sched = optimize(scn)
    # 10 + 20 kWh needed, all of it fits in the 4 cheap slots at 20 kW
    assert sched.power[:, :4].sum() == pytest.approx(0.0, abs=1e-6)
    r = evaluate(scn, sched)
    assert r["unmet_kwh"] == pytest.approx(0.0, abs=1e-6)
    assert r["energy_cost"] == pytest.approx(30 * 0.10, rel=1e-6)


def test_lp_beats_or_matches_baselines():
    scn = depot_scenario(n_evs=15, seed=1, grid_limit_kw=120)
    opt = evaluate(scn, optimize(scn))
    for base in (uncontrolled(scn), edf_heuristic(scn)):
        assert opt["total_cost"] <= evaluate(scn, base)["total_cost"] + 1e-6


@pytest.mark.parametrize("make", [depot_scenario, workplace_scenario])
def test_optimal_schedule_is_feasible(make):
    scn = make(n_evs=20, seed=3)
    sched = optimize(scn)
    assert check_feasibility(scn, sched) == []
    assert evaluate(scn, sched)["unmet_kwh"] < 1e-3


def test_edf_respects_grid_limit_and_uncontrolled_does_not():
    scn = depot_scenario(n_evs=30, seed=2, grid_limit_kw=120)
    assert check_feasibility(scn, edf_heuristic(scn)) == []
    assert any("grid limit" in p for p in check_feasibility(scn, uncontrolled(scn)))


def test_milp_respects_charger_count():
    scn = depot_scenario(n_evs=16, seed=4, grid_limit_kw=150, chargers=6)
    sched = optimize(scn, time_limit_s=30)
    assert sched.name == "Optimized (MILP)"
    assert ((sched.power > 1e-6).sum(axis=0) <= 6).all()
    on = sched.power[sched.power > 1e-6]
    assert (on >= scn.site.p_min_kw - 1e-6).all()
    assert check_feasibility(scn, sched) == []


def test_impossible_demand_is_capped_not_infeasible():
    # car can physically take at most 1 h * 10 kW = 10 kWh but wants 40 kWh
    ev = EV(0, 0, 1, 100.0, 0.1, 0.5, 10.0, efficiency=1.0)
    assert ev.required_kwh(1.0) == pytest.approx(10.0)


def test_tight_grid_limit_reports_unmet_energy():
    scn = tiny_scenario(limit=2.0)   # only 16 kWh can flow in 8 h, 30 kWh are needed
    r = evaluate(scn, optimize(scn))
    assert r["unmet_kwh"] == pytest.approx(14.0, abs=1e-4)
    assert r["peak_kw"] <= 2.0 + 1e-6
