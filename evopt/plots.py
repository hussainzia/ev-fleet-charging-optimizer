"""Figures for the README and the results folder."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
BASE = "#bdbdbd"
LIMIT = "#191919"
STRATEGY_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # fixed categorical order
PV_COLOR = "#f2a600"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe2f8", "#257de0", "#0b3a75"])


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASE)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _xticks(ax, scn, every_h=3):
    step = int(every_h / scn.dt)
    ticks = list(range(0, scn.T + 1, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([scn.clock(t % scn.T) for t in ticks])
    ax.set_xlim(0, scn.T)


def color_for(i):
    return STRATEGY_COLORS[i % len(STRATEGY_COLORS)]


def plot_profiles(scn, schedules, path):
    """Price on top, then one site-load panel per strategy (all on the same y-scale)."""
    site, T = scn.site, scn.T
    x = np.arange(T + 1)
    n = len(schedules)
    fig, axes = plt.subplots(n + 1, 1, figsize=(11, 2.0 + 2.4 * n), sharex=True,
                             gridspec_kw={"height_ratios": [0.6] + [1] * n})

    ax = axes[0]
    ax.step(x, np.r_[site.price, site.price[-1]], where="post", color=TEXT, linewidth=1.6)
    ax.set_ylabel("$/kWh", color=TEXT_2, fontsize=9)
    ax.set_title("Electricity price", loc="left", fontsize=10, color=TEXT)
    ax.set_ylim(0, site.price.max() * 1.25)
    _style(ax)

    ymax = max((site.base_load_kw + s.power.sum(axis=0)).max() for s in schedules)
    ymax = max(ymax, site.grid_limit_kw, site.pv_kw.max()) * 1.1
    for k, (ax, s) in enumerate(zip(axes[1:], schedules)):
        ev = s.power.sum(axis=0)
        base = site.base_load_kw
        ax.stackplot(x, np.r_[base, base[-1]], np.r_[ev, ev[-1]], step="post",
                     colors=[BASE, color_for(k)], linewidth=0, alpha=0.95)
        ax.axhline(site.grid_limit_kw, color=LIMIT, linestyle="--", linewidth=1.2)
        ax.text(T - 0.5, site.grid_limit_kw, "grid limit", ha="right", va="bottom",
                fontsize=8, color=TEXT_2)
        if site.pv_kw.max() > 0:
            ax.step(x, np.r_[site.pv_kw, site.pv_kw[-1]], where="post", color=PV_COLOR,
                    linewidth=2)
            grid = np.clip(base + ev - site.pv_kw, 0, None)
            ax.step(x, np.r_[grid, grid[-1]], where="post", color=TEXT, linewidth=1.4)
        ax.set_ylim(0, ymax)
        ax.set_ylabel("kW", color=TEXT_2, fontsize=9)
        ax.set_title(s.name, loc="left", fontsize=10, color=TEXT)
        _style(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=BASE, label="Site base load")]
    handles += [plt.Rectangle((0, 0), 1, 1, color=color_for(k), label=f"EV charging - {s.name}")
                for k, s in enumerate(schedules)]
    if site.pv_kw.max() > 0:
        handles.append(plt.Line2D([], [], color=PV_COLOR, linewidth=2, label="Solar generation"))
        handles.append(plt.Line2D([], [], color=TEXT, linewidth=1.4,
                                  label="Grid import (load - solar)"))
    handles.append(plt.Line2D([], [], color=LIMIT, linestyle="--", label="Grid limit"))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3), frameon=False,
               fontsize=9)
    _xticks(axes[-1], scn)
    fig.suptitle(f"Site load profile - {scn.name} scenario, {len(scn.evs)} EVs",
                 x=0.01, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    rows = -(-len(handles) // 3)
    fig.tight_layout(rect=(0, 0.02 + 0.022 * rows, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(df, path):
    """Daily cost (energy + demand charge) and peak grid import per strategy."""
    names = list(df.index)
    y = np.arange(len(names))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.9 + 0.75 * len(names)))

    energy, demand = df["energy_cost"].values, df["demand_cost"].values
    for i in range(len(names)):
        a1.barh(y[i], energy[i], color=color_for(i), height=0.55)
        a1.barh(y[i], demand[i], left=energy[i] + 0.4, color=color_for(i), alpha=0.45,
                height=0.55)
        a1.text(energy[i] + demand[i] + 6, y[i], f"${energy[i] + demand[i]:,.0f}",
                va="center", fontsize=9, color=TEXT)
    a1.set_yticks(y)
    a1.set_yticklabels(names, color=TEXT)
    a1.invert_yaxis()
    a1.set_title("Daily cost  (solid = energy, light = demand charge)", loc="left",
                 fontsize=10, color=TEXT)
    a1.set_xlim(0, (energy + demand).max() * 1.2)
    _style(a1)
    a1.grid(axis="x", color=GRID)
    a1.grid(axis="y", visible=False)

    peaks = df["peak_kw"].values
    for i in range(len(names)):
        a2.barh(y[i], peaks[i], color=color_for(i), height=0.55)
        a2.text(peaks[i] + 4, y[i], f"{peaks[i]:,.0f} kW", va="center", fontsize=9, color=TEXT)
    limit = df["grid_limit_kw"].iloc[0]
    a2.axvline(limit, color=LIMIT, linestyle="--", linewidth=1.2)
    a2.text(limit, len(names) - 0.45, " grid limit", fontsize=8, color=TEXT_2, va="bottom")
    a2.set_yticks(y)
    a2.set_yticklabels([])
    a2.invert_yaxis()
    a2.set_title("Peak grid import", loc="left", fontsize=10, color=TEXT)
    a2.set_xlim(0, max(peaks.max(), limit) * 1.2)
    _style(a2)
    a2.grid(axis="x", color=GRID)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ev_heatmap(scn, sched, path):
    """Charging power of every car over time; outlines show when each car is plugged in."""
    P = sched.power
    order = np.argsort([ev.arrival for ev in scn.evs])
    fig, ax = plt.subplots(figsize=(11, 0.6 + 0.16 * len(order)))
    im = ax.imshow(P[order], aspect="auto", cmap=BLUES, interpolation="nearest",
                   extent=(0, scn.T, len(order), 0), vmin=0)
    for row, i in enumerate(order):
        ev = scn.evs[i]
        ax.add_patch(plt.Rectangle((ev.arrival, row + 0.1), ev.departure - ev.arrival, 0.8,
                                   fill=False, edgecolor=BASE, linewidth=0.6))
    ax.set_yticks([])
    ax.set_ylabel("EVs (sorted by arrival)", color=TEXT_2, fontsize=9)
    _xticks(ax, scn)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("charging power (kW)", color=TEXT_2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TEXT_2)
    ax.set_title(f"{sched.name}: when each car charges (grey outline = plugged in)",
                 loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sensitivity(sweep, path):
    """Daily cost and unmet energy as the grid connection limit changes."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, (name, g) in enumerate(sweep.groupby("strategy", sort=False)):
        c = color_for(k + 1)
        a1.plot(g["grid_limit_kw"], g["total_cost"], color=c, linewidth=2, marker="o",
                markersize=4)
        a1.annotate(name, (g["grid_limit_kw"].iloc[-1], g["total_cost"].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=TEXT)
        a2.plot(g["grid_limit_kw"], g["cars_fully_charged"], color=c, linewidth=2, marker="o",
                markersize=4, label=name)
    a1.set_title("Daily cost vs grid connection size", loc="left", fontsize=10, color=TEXT)
    a1.set_xlabel("grid limit (kW)", color=TEXT_2, fontsize=9)
    a1.set_ylabel("$ per day", color=TEXT_2, fontsize=9)
    a1.set_xlim(right=sweep["grid_limit_kw"].max() * 1.22)
    a2.axhline(sweep["cars"].iloc[0], color=BASE, linestyle=":", linewidth=1)
    a2.set_title("Cars fully charged by departure", loc="left", fontsize=10, color=TEXT)
    a2.set_xlabel("grid limit (kW)", color=TEXT_2, fontsize=9)
    a2.set_ylabel("cars", color=TEXT_2, fontsize=9)
    a2.legend(frameon=False, fontsize=9, loc="lower right")
    for a in (a1, a2):
        _style(a)
        a.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_charger_sweep(sweep, path):
    """Cost and service level as a function of how many chargers the site installs."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, (name, g) in enumerate(sweep.groupby("strategy", sort=False)):
        c = color_for(k + 1)
        a1.plot(g["chargers"], g["total_cost"], color=c, linewidth=2, marker="o", markersize=4)
        a1.annotate(name, (g["chargers"].iloc[-1], g["total_cost"].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
        a2.plot(g["chargers"], g["cars_fully_charged"], color=c, linewidth=2, marker="o",
                markersize=4, label=name)
    a1.set_title("Daily cost vs number of chargers", loc="left", fontsize=10, color=TEXT)
    a1.set_xlim(right=sweep["chargers"].max() * 1.3)
    a2.axhline(sweep["cars"].iloc[0], color=BASE, linestyle=":", linewidth=1)
    a2.set_title("Cars fully charged by departure", loc="left", fontsize=10, color=TEXT)
    a2.legend(frameon=False, fontsize=9, loc="lower right")
    for a, yl in ((a1, "$ per day"), (a2, "cars")):
        a.set_xlabel("chargers installed", color=TEXT_2, fontsize=9)
        a.set_ylabel(yl, color=TEXT_2, fontsize=9)
        _style(a)
        a.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
