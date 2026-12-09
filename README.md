# EV Fleet Charging Optimizer

**Operations research for electric vehicle fleets.** This project decides when, and how fast, every vehicle in a fleet should charge. The goal is the lowest electricity bill while every car still leaves with the charge it needs, the site never exceeds its grid connection, and shared chargers are never over-booked.

It is formulated as a **linear program (LP)** and, when chargers are shared, a **mixed-integer linear program (MILP)**. Both are solved with Google **OR-Tools** (GLOP / SCIP) and benchmarked against two rule-based strategies used in practice.

![Site load profile for each strategy](assets/depot_profiles.png)

## Key results (depot of 40 electric vans, 200 kW grid connection)

| Strategy | Daily cost | Peak grid import | Avg. price paid for EV energy | Grid limit respected |
|---|---:|---:|---:|:---:|
| Uncontrolled (plug in and charge) | $993 | 487 kW | $0.319/kWh | No (2.4x over) |
| EDF heuristic (deadline-first load management) | $668 | 200 kW | $0.231/kWh | Yes |
| **Optimized (LP)** | **$524** | **200 kW** | **$0.162/kWh** | **Yes** |

- **47% cheaper than uncontrolled charging and 21% cheaper than the rule-based heuristic**, with every van fully charged.
- **73% of the charging moves into the off-peak window**, compared with 44% for the heuristic and 7% uncontrolled.
- **A smaller grid connection is enough:** the optimizer fully charges the fleet on **170 kW**, while the heuristic needs **210 kW**.
- **Fewer chargers are enough:** the optimizer fully charges all 40 vans with **12 shared chargers**, while the heuristic needs 14. From 16 chargers up, the daily cost is the same as having one charger per van.
- **Workplace scenario with solar:** 41% cheaper than uncontrolled, peak grid draw down from 372 kW to 80 kW, and **100% of the solar power used on site**.

![Cost and peak comparison](assets/depot_comparison.png)

## The optimization model

**Sets:** cars $i$, time slots $t$ (15 minutes, $\Delta t = 0.25$ h), and $A_i$ = the slots when car $i$ is plugged in.

**Decision variables:** $p_{it} \ge 0$ (charging power), $g_t^{+}, g_t^{-} \ge 0$ (grid import / export), $\hat{P}$ (peak import), $u_i \ge 0$ (energy shortfall). When chargers are shared, a binary $x_{it}$ says whether car $i$ holds a charger in slot $t$.

$$
\min \;\; \sum_t \Delta t\,\big(\pi_t\, g_t^{+} - \pi^{\text{feed}}\, g_t^{-}\big) \;+\; \frac{c^{\text{demand}}}{30}\,\hat{P} \;+\; M \sum_i u_i
$$

subject to

$$
\begin{aligned}
&\textstyle\sum_{t \in A_i} \eta_i\, p_{it}\, \Delta t + u_i \;\ge\; E_i && \text{every car gets its energy}\\
&0 \le p_{it} \le \bar{p}_i \;\; (t \in A_i), \qquad p_{it} = 0 \;\; (t \notin A_i) && \text{only while plugged in}\\
&g_t^{+} - g_t^{-} = L_t - S_t + \textstyle\sum_i p_{it} && \text{site power balance}\\
&g_t^{+} \le G, \qquad g_t^{-} \le G && \text{grid connection limit}\\
&\hat{P} \ge g_t^{+} && \text{peak for the demand charge}\\
&\textstyle\sum_i x_{it} \le K, \qquad \underline{p}\, x_{it} \le p_{it} \le \bar{p}_i\, x_{it}, \qquad x_{it} \in \{0,1\} && \text{shared chargers (MILP)}
\end{aligned}
$$

Where:
- $\pi_t$ is the time-of-use price and $\pi^{\text{feed}}$ the price paid for exported solar.
- $L_t$ is the building load, $S_t$ the solar generation and $G$ the grid limit.
- $\eta_i$ is the charging efficiency and $E_i$ the energy car $i$ needs (capped at what it can physically take during its stay).
- $K$ is the number of chargers and $\underline{p}$ a charger's minimum power (6 A, three-phase).
- $M$ is a high penalty for not delivering energy. It keeps the model feasible when demand is impossible and reports the shortfall instead.

A very small penalty on power changes between slots picks the *smoothest* of the many equally cheap LP solutions, so each car charges steadily instead of flickering on and off.

## Baselines

| Strategy | Logic |
|---|---|
| **Uncontrolled** | Every car charges at full power the moment it gets a charger. With shared chargers, cars queue first-come, first-served. No site control. |
| **EDF heuristic** | Earliest-Deadline-First load management. Each slot, the power left under the grid limit goes to the cars leaving soonest. It respects all limits but ignores prices. This is how many commercial load managers work. |
| **Optimized** | The LP / MILP above. It knows the whole day's prices, solar and departure times. |

## Analyses

**Grid connection sizing:** daily cost and service level as the grid limit changes. The heuristic's cost *rises* with a bigger connection, because it charges during the expensive evening peak as soon as it is allowed to. The optimizer's cost *falls* and levels off.

![Grid limit sensitivity](assets/depot_sensitivity.png)

**Charger sizing (MILP):** how many chargers does the depot actually need? This solves one mixed-integer program per charger count.

![Charger sizing](assets/depot_chargers.png)

> **Note on the scarce region:** below the feasible size, the LP minimizes *total* undelivered energy, so it spreads the shortfall over many cars. EDF instead fully charges the cars leaving first. Which one is better depends on the operation. A "maximize the number of fully charged vehicles" objective (binary per car) is a natural extension.

**Workplace scenario with rooftop solar:** the optimizer soaks up the solar during the day and keeps the grid draw flat at about 80 kW.

![Workplace with solar](assets/workplace_profiles.png)

**Per-vehicle schedule:** when each van charges. Grey outlines show when it is plugged in.

![EV schedule](assets/depot_ev_schedule.png)

## Installation and usage

```bash
git clone https://github.com/hussainzia/ev-fleet-charging-optimizer.git
cd ev-fleet-charging-optimizer
pip install -r requirements.txt

python main.py                                 # depot, 40 vans, 200 kW
python main.py --scenario workplace            # office car park with solar
python main.py --evs 60 --grid-limit 250       # bigger fleet
python main.py --chargers 20                   # 20 shared chargers -> MILP
python main.py --sweep                         # grid-limit sensitivity analysis
python main.py --charger-sweep                 # charger sizing (takes ~2 min)
python main.py --demand-charge 25 --seed 3     # different tariff / random fleet
```

Each run prints a comparison table and checks every schedule against all constraints. It also writes to `results/`: the comparison CSV, the optimal schedule for every car in kW per 15-minute slot (CSV), and all the figures.

| Option | Default | Description |
|---|---|---|
| `--scenario` | `depot` | `depot` (overnight vans) or `workplace` (daytime cars + 150 kWp solar) |
| `--evs` | 40 | Number of vehicles |
| `--grid-limit` | 200 / 150 | Grid connection in kW |
| `--chargers` | one per car | Shared chargers; switches the model to a MILP |
| `--demand-charge` | 15 | $/kW per month on peak import |
| `--time-limit` | 60 | Solver time limit in seconds |
| `--seed` | 7 | Random seed for the fleet |

## Project structure

```
ev-fleet-charging-optimizer/
├── main.py              # CLI: run, compare, export, analyse
├── evopt/
│   ├── scenario.py      # fleet, site, tariff generators (depot / workplace)
│   ├── strategies.py    # uncontrolled, EDF heuristic, LP/MILP optimizer (OR-Tools)
│   ├── metrics.py       # costs, KPIs and an independent feasibility checker
│   ├── analysis.py      # grid-limit and charger-count sweeps
│   └── plots.py         # figures
├── tests/               # pytest: optimality, feasibility, MILP, edge cases
└── assets/              # figures used in this README
```

## Tests

```bash
pip install pytest
pytest
```

The tests check that:
- the LP puts all charging in the cheapest slots on a hand-solvable instance;
- the optimizer is never more expensive than either baseline;
- every schedule passes the independent feasibility checker;
- the MILP never uses more chargers than exist and respects the minimum charging power;
- impossible demand is reported as unmet energy rather than crashing the solver.

## Assumptions and limitations

- Arrival and departure times are known in advance (day-ahead planning). In real time this would run as rolling-horizon model predictive control.
- Charging efficiency is constant, and battery taper above about 80% charge is not modelled.
- The demand charge is a monthly $/kW charge prorated to one day.
- Shared chargers assume vehicles can be moved between chargers ("valet" depot operation).
- Scenarios are synthetic but realistic: van battery sizes of 68-90 kWh, 11/22 kW AC chargers, and a typical three-band time-of-use tariff.

## Tech stack

Python · Google OR-Tools (GLOP LP, SCIP MILP) · NumPy · pandas · Matplotlib · pytest

## License

MIT

---
Made by [Hussain Zia](https://github.com/hussainzia)
