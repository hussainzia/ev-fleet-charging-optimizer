"""
EV Fleet Charging Optimizer - command-line entry point.

Examples
  python main.py                                  # depot scenario, 40 vans, 200 kW grid
  python main.py --scenario workplace             # office car park with rooftop solar
  python main.py --evs 60 --grid-limit 250        # bigger fleet
  python main.py --chargers 20                    # only 20 chargers for 40 vans (MILP)
  python main.py --sweep                          # sensitivity analysis on the grid limit
  python main.py --charger-sweep                  # how many chargers does the fleet need?
"""

import argparse
import os

import pandas as pd

from evopt import plots
from evopt.analysis import (charger_sweep, default_limits, grid_limit_sweep, min_chargers,
                            min_feasible_limit)
from evopt.metrics import check_feasibility, comparison_table
from evopt.scenario import SCENARIOS
from evopt.strategies import edf_heuristic, optimize, uncontrolled


def parse_args():
    p = argparse.ArgumentParser(description="Cost-optimal smart charging for an EV fleet")
    p.add_argument("--scenario", default="depot", choices=list(SCENARIOS))
    p.add_argument("--evs", type=int, default=40, help="number of vehicles")
    p.add_argument("--seed", type=int, default=7, help="random seed for the scenario")
    p.add_argument("--grid-limit", type=float, default=None, help="grid connection limit in kW")
    p.add_argument("--chargers", type=int, default=None,
                   help="number of chargers shared by the fleet (turns the LP into a MILP)")
    p.add_argument("--demand-charge", type=float, default=None, help="$/kW per month")
    p.add_argument("--time-limit", type=float, default=60, help="solver time limit in seconds")
    p.add_argument("--sweep", action="store_true", help="run the grid-limit sensitivity analysis")
    p.add_argument("--charger-sweep", action="store_true",
                   help="find how many chargers the fleet really needs (solves one MILP per size)")
    p.add_argument("--out", default="results", help="output folder")
    return p.parse_args()


def main():
    args = parse_args()
    kwargs = dict(n_evs=args.evs, seed=args.seed, chargers=args.chargers)
    if args.grid_limit:
        kwargs["grid_limit_kw"] = args.grid_limit
    scn = SCENARIOS[args.scenario](**kwargs)
    if args.demand_charge is not None:
        scn.site.demand_charge = args.demand_charge
    os.makedirs(args.out, exist_ok=True)

    need = sum(ev.energy_needed_kwh for ev in scn.evs)
    print(f"\nScenario: {scn.name} | {len(scn.evs)} EVs | {need:,.0f} kWh needed | "
          f"grid limit {scn.site.grid_limit_kw:.0f} kW | "
          f"chargers: {scn.site.chargers or 'one per car'}\n")

    schedules = [uncontrolled(scn), edf_heuristic(scn), optimize(scn, args.time_limit)]
    df = comparison_table(scn, schedules)

    cols = ["total_cost", "energy_cost", "demand_cost", "peak_kw", "overload_kwh",
            "avg_ev_price", "off_peak_share", "unmet_kwh", "cars_fully_charged", "solve_time_s"]
    if scn.site.pv_kw.max() > 0:
        cols.insert(8, "pv_self_consumption")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:,.3f}".format):
        print(df[cols])

    for s in schedules:
        issues = check_feasibility(scn, s)
        print(f"  {s.name:<18} {'feasible' if not issues else 'VIOLATES: ' + '; '.join(issues)}"
              + (f"  (MIP gap {s.mip_gap:.2%})" if s.mip_gap is not None else ""))

    base, opt = df.iloc[0], df.iloc[-1]
    print(f"\nOptimizer vs uncontrolled: {1 - opt.total_cost / base.total_cost:.1%} cheaper, "
          f"peak {base.peak_kw:.0f} -> {opt.peak_kw:.0f} kW")
    heur = df.iloc[1]
    print(f"Optimizer vs EDF heuristic: {1 - opt.total_cost / heur.total_cost:.1%} cheaper")

    # outputs
    df.to_csv(os.path.join(args.out, f"{scn.name}_comparison.csv"))
    sched = schedules[-1]
    cols_t = [scn.clock(t) for t in range(scn.T)]
    pd.DataFrame(sched.power, columns=cols_t, index=[f"EV{ev.id:02d}" for ev in scn.evs]) \
        .round(3).to_csv(os.path.join(args.out, f"{scn.name}_optimal_schedule_kw.csv"))
    plots.plot_profiles(scn, schedules, os.path.join(args.out, f"{scn.name}_profiles.png"))
    plots.plot_comparison(df, os.path.join(args.out, f"{scn.name}_comparison.png"))
    plots.plot_ev_heatmap(scn, sched, os.path.join(args.out, f"{scn.name}_ev_schedule.png"))

    if args.sweep:
        print("\nRunning grid-limit sensitivity analysis...")
        sweep = grid_limit_sweep(scn, default_limits(scn), time_limit_s=args.time_limit)
        sweep.to_csv(os.path.join(args.out, f"{scn.name}_sweep.csv"), index=False)
        plots.plot_sensitivity(sweep, os.path.join(args.out, f"{scn.name}_sensitivity.png"))
        mins = min_feasible_limit(sweep)
        for name, v in mins.items():
            print(f"  Smallest grid connection that fully charges every car - {name}: {v:.0f} kW")

    if args.charger_sweep:
        n = len(scn.evs)
        counts = sorted({max(2, round(n * f)) for f in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0)})
        print(f"\nRunning charger sizing analysis for {counts} chargers...")
        cs = charger_sweep(scn, counts, time_limit_s=min(args.time_limit, 30))
        cs.to_csv(os.path.join(args.out, f"{scn.name}_charger_sweep.csv"), index=False)
        plots.plot_charger_sweep(cs, os.path.join(args.out, f"{scn.name}_chargers.png"))
        for name, v in min_chargers(cs).items():
            print(f"  Fewest chargers that fully charge all {n} cars - {name}: {v}")

    print(f"\nResults saved to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
