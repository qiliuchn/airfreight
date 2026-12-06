"""Figures for the manuscript.

Shared styling lives here so every figure in the paper looks like it came from
the same study.  All functions take an ``ax`` (or make one) and return it.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

__all__ = ["setup", "save", "COL", "plot_cost_curves", "plot_phase_diagram",
           "plot_normalised_phase", "plot_hub_network", "plot_split_concavity"]

#: One palette for the whole paper: truck = warm, drone = cool, system = dark.
COL = {
    "truck": "#C1553B",
    "drone": "#2E6F9E",
    "system": "#333333",
    "hub": "#E8A33D",
    "accent": "#6A9955",
    "grid": "#D9D9D9",
}


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": COL["grid"],
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 1.8,
    })


def save(fig, name: str, folder: str | Path = "figures") -> Path:
    Path(folder).mkdir(parents=True, exist_ok=True)
    path = Path(folder) / name
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
def plot_cost_curves(deltas, c_truck, c_drone, c_system=None, ax=None,
                     title: str = "", annotate_crossing: bool = True):
    """The signature figure: per-parcel cost vs demand density, log-x."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(deltas, c_truck, color=COL["truck"], label=r"e-truck milk-run  $\propto\delta^{-1/2}$")
    ax.plot(deltas, c_drone, color=COL["drone"], label=r"drone from hubs  $\propto\delta^{-1/3}$")
    if c_system is not None:
        ax.plot(deltas, c_system, color=COL["system"], ls="--", lw=1.4,
                label="system optimum (mixed)")
    ax.set_xscale("log")
    ax.set_xlabel(r"demand density $\delta$  [parcels km$^{-2}$ day$^{-1}$]")
    ax.set_ylabel("cost per parcel  [USD]")
    if title:
        ax.set_title(title)

    if annotate_crossing:
        ct, cd = np.asarray(c_truck), np.asarray(c_drone)
        sign = np.sign(cd - ct)
        idx = np.where(np.diff(sign) != 0)[0]
        for i in idx:
            x = deltas[i]
            ax.axvline(x, color="0.6", lw=0.8, ls=":")
            ax.annotate(rf"$\delta^*\!=\!{x:.0f}$", (x, ax.get_ylim()[1]),
                        textcoords="offset points", xytext=(3, -10), fontsize=7.5,
                        color="0.35")
    ax.legend(loc="best")
    return ax


def plot_phase_diagram(H_grid, Theta_grid, pi: float = 0.2, ax=None,
                       points=None, sigma: float = 1.0):
    r"""The (H_eff, Theta) phase diagram of the entry frontier.

    Drones enter iff ``(1-pi) H_eff + (1-pi)^(2/3) Theta < 1 - sqrt(q)`` with
    ``q = 1-(1-pi)^sigma`` and

        H_eff = H + Psi (q - pi) / (1 - pi),

    i.e. the retained-stop service term is absorbed into the horizontal axis.
    The raw ``(H, Theta)`` pair is *not* a universal frontier: the third
    coordinate ``Psi`` varies with density, wage, speed, circuity and energy
    price even at fixed ``(pi, sigma)``, so each such setting would need its own
    line.  This earlier drew ``1 - sqrt(pi)`` with no ``q`` or ``Psi`` at all.

    ``points`` are ``(H_eff, Theta, label)`` or ``(H_eff, Theta, label, interior)``
    tuples; when the fourth element is False the point is drawn hollow, because
    the closed-form frontier is not an exact decision test where a hub floor
    binds or a truck is duration-bound.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 3.6))
    q = 1.0 - (1.0 - pi) ** max(sigma, 1.0)
    HH, TT = np.meshgrid(H_grid, Theta_grid)
    lhs = (1 - pi) * HH + (1 - pi) ** (2 / 3) * TT
    rhs = 1 - math.sqrt(q)
    ax.contourf(HH, TT, (lhs < rhs).astype(float), levels=[-0.5, 0.5, 1.5],
                colors=["#F2F2F2", "#D8E7F2"])
    ax.contour(HH, TT, lhs - rhs, levels=[0.0], colors=[COL["drone"]], linewidths=2)

    for p in points or []:
        h, t, label = p[0], p[1], p[2]
        interior = p[3] if len(p) > 3 else True
        inside = (1 - pi) * h + (1 - pi) ** (2 / 3) * t < rhs
        col = COL["drone"] if inside else COL["truck"]
        ax.plot(h, t, "o", ms=5, zorder=5,
                color=col if interior else "none",
                markeredgecolor=col, markeredgewidth=1.1)
        ax.annotate(label, (h, t), textcoords="offset points", xytext=(5, 3),
                    fontsize=7)
    ax.set_xlabel(r"effective handling handicap  $\mathcal{H}_{\rm eff}$")
    ax.set_ylabel(r"access-cost ratio  $\Theta = (B_D/B_T)\sqrt{\sigma}\,\delta^{1/6}$")
    ax.set_title(rf"entry frontier, $\pi={pi:g}$, $\sigma={sigma:g}$   (drone region shaded)")
    return ax


def plot_normalised_phase(points, ax=None, lim: float = 3.0):
    r"""Cross-district phase diagram on the normalised frontier ``X + Y = 1``.

    Each district is plotted at ``(X, Y)`` from
    ``ca.normalised_phase_coordinates``, which divides the entry frontier by its
    own right-hand side.  Districts with different ``pi`` and ``sigma`` have
    different frontiers in raw coordinates, so plotting them against a single
    fixed line -- as an earlier version did, with all ten cities against one
    ``pi = 0.2`` frontier -- compares them against the wrong boundary.

    ``points`` are ``(X, Y, label)`` or ``(X, Y, label, interior)``; hollow
    markers flag districts where a floor binds, so the closed-form frontier is
    not an exact decision test.

    Real districts span three orders of magnitude in these coordinates -- the ten
    city scenarios run to ``X = 334`` and ``Y = 133`` -- so the axes are drawn on
    a symmetric-log scale fitted to the data.  A fixed ``[0, 3]`` window put
    *every* city outside the plot and shipped an empty figure; ``lim`` is now a
    lower bound on the extent, not the extent.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.2))
    pts = list(points or [])
    hi = max([lim] + [max(abs(p[0]), abs(p[1])) for p in pts]) * 1.6
    xs = np.concatenate([np.linspace(0, 1, 200), np.geomspace(1, hi, 200)])
    ax.fill_between(xs, 0.0, np.clip(1 - xs, 0, None), color="#D8E7F2", zorder=0)
    ax.plot(xs, 1 - xs, color=COL["drone"], lw=2, zorder=2)
    # Districts cluster tightly on a log scale, so alternate the label offsets by
    # rank instead of using one fixed offset, which overprinted four of ten.
    order = sorted(range(len(pts)), key=lambda i: pts[i][0])
    offsets = [(6, 4), (6, -9), (-6, 6), (-6, -10)]
    for rank, i in enumerate(order):
        p = pts[i]
        x, y, label = p[0], p[1], p[2]
        interior = p[3] if len(p) > 3 else True
        col = COL["drone"] if x + y < 1 else COL["truck"]
        ax.plot(x, y, "o", ms=5, zorder=5, color=col if interior else "none",
                markeredgecolor=col, markeredgewidth=1.1)
        dx, dy = offsets[rank % len(offsets)]
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha="left" if dx > 0 else "right", fontsize=7, zorder=6)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlim(min([0.0] + [p[0] for p in pts]) - 0.5, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(r"handling handicap / access saving,  $X$")
    ax.set_ylabel(r"drone access cost / access saving,  $Y$")
    ax.set_title(r"normalised entry frontier: enter iff $X+Y<1$")
    return ax


def plot_hub_network(points, net, ax=None, title: str = "", max_points: int = 4000):
    """Hub network over the demand cloud, with catchment colouring."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))
    pts = np.asarray(points)
    if len(pts) > max_points:
        sel = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
    else:
        sel = np.arange(len(pts))
    cmap = plt.get_cmap("tab20")
    ax.scatter(pts[sel, 0], pts[sel, 1], s=1.2,
               c=[cmap(int(a) % 20) for a in net.assignment[sel]], alpha=0.45,
               linewidths=0)
    ax.scatter(net.xy[:, 0], net.xy[:, 1], s=55, marker="H",
               facecolor=COL["hub"], edgecolor="k", linewidths=0.6, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    ax.grid(False)
    if title:
        ax.set_title(title)
    return ax


def plot_split_concavity(phis, c_scattered, c_territorial, ax=None,
                         phi_max: float | None = None, title: str = ""):
    """System cost vs drone share: concave, so the optimum is at a corner."""
    if ax is None:
        _, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(phis, c_scattered, color=COL["truck"],
            label="functional split (scattered)")
    ax.plot(phis, c_territorial, color=COL["drone"],
            label="territorial split (contiguous)")
    ax.fill_between(phis, c_territorial, c_scattered, color=COL["accent"],
                    alpha=0.15, label="cost of diluting density")
    if phi_max is not None:
        ax.axvline(phi_max, color="0.5", ls=":", lw=1.0)
        ax.annotate(r"$\Phi_{\max}=1-\pi$", (phi_max, ax.get_ylim()[1]),
                    textcoords="offset points", xytext=(-52, -12), fontsize=7.5,
                    color="0.35")
    ax.set_xlabel(r"drone share of parcels  $\phi$")
    ax.set_ylabel("system cost per parcel  [USD]")
    if title:
        ax.set_title(title)
    ax.legend(loc="best")
    return ax
