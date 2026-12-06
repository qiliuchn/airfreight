"""Planning map: depot, hubs, service radii and the demand used to plan.

``plan_map(...)`` draws one PNG. ``airfreight plan`` calls it after every plan
and saves ``<city>_<timestamp>_plan.png`` in the current directory.
"""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .planner import Plan, latlon_to_xy

INK = "#263d51"
STREET = "#c9ced3"
CLEAR = "#2a7fb8"      # stops a drone can clear (every parcel eligible)
MIXED = "#e08a2c"      # some parcels eligible
TRUCK = "#8a929a"      # no parcel eligible
HUB = "#7a2e8f"
DEPOT = "#1d1d1d"



ZONE_ALPHA = 0.12          # faint zone shading keeps stops and radii readable

def default_name(name: str, when: _dt.datetime | None = None) -> str:
    """``<city>_<YYYYmmdd-HHMMSS>_plan.png`` with the name reduced to letters, digits and _."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "plan"
    return f"{slug}_{(when or _dt.datetime.now()).strftime('%Y%m%d-%H%M%S')}_plan.png"


def streets_from_sumo(net_xml, origin) -> list[np.ndarray]:
    """Street centre lines of a SUMO network in the plan's km frame (needs sumolib)."""
    import sumolib
    net = sumolib.net.readNet(str(net_xml))
    lines = []
    for e in net.getEdges():
        if e.getFunction() == "internal":
            continue
        ll = np.array([net.convertXY2LonLat(x, y) for x, y in e.getShape()])
        x, y = latlon_to_xy(ll[:, 1], ll[:, 0], origin)
        lines.append(np.c_[x, y])
    return lines


def _rings(p: Plan) -> list[dict]:
    """Service radii to draw: the base radius and one clearable radius per parcel count.

    The base radius is the reach of mixed stops: within it every eligible
    parcel flies. Clearable stops (every parcel eligible) are flown farther,
    with a radius for each parcel count n = 1..6 present in the demand. Counts
    whose radius reaches the flight limit share that ring.
    """
    rows = [r for r in p.reach if r["k"] > 0]
    out = []
    mixed = [r["reach_km"] for r in rows if r["k"] < r["n"]]
    if mixed:
        out.append(dict(km=max(mixed), kind="base", n=0,
                        label=f"base radius: {max(mixed):.2f} km (every eligible parcel; mixed stops)"))
    for r in sorted((r for r in rows if r["k"] == r["n"] and r["n"] <= 6), key=lambda r: r["n"]):
        n, km = int(round(r["n"])), r["reach_km"]
        cap = " (flight range)" if km >= p.flight_limit_km - 1e-3 else ""
        out.append(dict(km=km, kind="clear", n=n,
                        label=f"clearable radius, {n} parcel{'' if n == 1 else 's'}: {km:.2f} km{cap}"))
    return out


def plan_map(p, stops: pd.DataFrame, hubs: pd.DataFrame, path: str | Path, title: str = "",
             streets: list[np.ndarray] | None = None, radius_km: float | None = None,
             depot_xy=None, linehaul_km: float | None = None, centre_xy=(0., 0.),
             centred: bool = True, dpi: int = 170) -> Path:
    """Draw the planning map and save it as PNG.

    ``stops`` are the planning stops in the plan's km frame (all days);
    ``hubs`` has ``x_km``/``y_km``. ``depot_xy`` is the truck depot; without it
    the legend notes the plan's ``linehaul_km``. ``centre_xy`` is the district
    centre, from which the depot distance is measured.
    ``centred`` False labels the axes as plain x/y km (stop files without a case).
    With a ``ZonedPlan``, the zones are shaded and each hub's rings use its zone's radii.
    """
    from .planner import ZonedPlan
    zoned = isinstance(p, ZonedPlan)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    ax.set_aspect("equal")
    handles = []
    if zoned:                                 # shade the zones on their grid
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        cells = pd.DataFrame(p.zoning["cells"])
        c = p.zoning["cell_km"]
        shades = plt.get_cmap("Pastel2")
        patches = [Rectangle((x - c / 2, y - c / 2), c, c) for x, y in zip(cells["x_km"], cells["y_km"])]
        ax.add_collection(PatchCollection(patches, facecolor=["#b0b0b0" if int(z) == 0 else shades(int(z) % 8) for z in cells["zone"]],
                                          edgecolor="none", alpha=ZONE_ALPHA, zorder=0.5))
        for info in p.zoning["zones"]:
            ax.text(info["x_km"], info["y_km"], f"Z{info['zone'] + 1}", fontsize=10, weight="bold", color=INK,
                    alpha=0.7, ha="center", va="center", zorder=2)
    if streets:
        for line in streets:
            ax.plot(line[:, 0], line[:, 1], color=STREET, lw=0.6, zorder=1)
        handles.append(Line2D([], [], color=STREET, lw=1.2, label="streets (OpenStreetMap)"))

    # Demand used to plan: one dot per stop and day, area by parcels.
    days = stops["day"].nunique() if "day" in stops else 1
    n, k = stops["parcels"].to_numpy(), stops["eligible"].to_numpy()
    kind = np.where(k == 0, 0, np.where(k == n, 2, 1))
    size = 6 + 5 * np.minimum(n, 8)
    for code, color, label in ((0, TRUCK, "no parcel can fly"), (1, MIXED, "mixed: some parcels can fly"),
                               (2, CLEAR, "clearable: every parcel can fly")):
        m = kind == code
        ax.scatter(stops.loc[m, "x_km"], stops.loc[m, "y_km"], s=size[m], c=color, alpha=0.55, lw=0, zorder=3)
        handles.append(Line2D([], [], marker="o", ls="", color=color, alpha=0.8, markersize=6,
                              label=f"stop, {label} ({100 * m.mean():.0f}%)"))
    handles.append(Line2D([], [], ls="", label=f"   dot area ~ parcels; {len(stops)} stops over {days} day"
                          + ("s" if days != 1 else "")))

    # Service radii around each hub: dashed rings, red for the base radius and purple
    # for the clearable radii; the larger the radius, the thinner and lighter its line.
    if zoned:
        units = [(zp, hubs[hubs["zone"] == k] if len(hubs) else hubs, k) for k, zp in enumerate(p.zones)]
    else:
        units = [(p, hubs, None)]
    units = [(zp, h, k) for zp, h, k in units if zp.enter and len(h)]
    all_rings = [r for zp, _, _ in units for r in _rings(zp) if r["km"] > 1e-3]
    lo, hi = ((min(r["km"] for r in all_rings), max(r["km"] for r in all_rings)) if all_rings else (0, 0))
    cmaps = {"base": plt.get_cmap("Reds"), "clear": plt.get_cmap("Purples")}

    def style(r):
        t = (r["km"] - lo) / (hi - lo) if hi > lo else 0.
        color, lw = cmaps[r["kind"]](0.95 - 0.4 * t), 2.8 - 1.6 * t
        return color, lw, (0, (7 / lw, 4 / lw))   # dash units scale with width, so shorten for thick lines

    for zp, h, k in units:
        rings = [r for r in _rings(zp) if r["km"] > 1e-3]
        for r in sorted(rings, key=lambda r: (r["kind"] != "base", r["n"])):
            color, lw, dash = style(r)
            for x, y in zip(h["x_km"], h["y_km"]):
                ax.add_patch(Circle((x, y), r["km"], fill=False, color=color, lw=lw, ls=dash, zorder=4))
            if not zoned:
                handles.append(Line2D([], [], color=color, lw=lw, ls=dash, label=r["label"]))
        if not zoned and not any(r["kind"] == "base" for r in rings) and any(0 < x["k"] < x["n"] for x in zp.reach):
            handles.append(Line2D([], [], ls="", label="   base radius 0: mixed stops are not flown"))
    if zoned and units:
        handles.append(Line2D([], [], color=cmaps["base"](0.8), lw=2.2, ls=(0, (3, 2)),
                              label="base radius of the hub's zone"))
        handles.append(Line2D([], [], color=cmaps["clear"](0.7), lw=1.6, ls=(0, (4, 2.5)),
                              label="clearable radii of the hub's zone, one per parcel count"))
        shades = plt.get_cmap("Pastel2")
        for zp, info in zip(p.zones, p.zoning["zones"]):
            # a square in the zone's shade, as on the map
            swatch = dict(ls="", marker="s", ms=10, markerfacecolor=("#b0b0b0" if int(info["zone"]) == 0
                                           else shades(int(info["zone"]) % 8)),
                          markeredgecolor="none", alpha=min(1., 2 * ZONE_ALPHA))
            if not zp.enter:
                handles.append(Line2D([], [], **swatch, label=f"Zone Z{info['zone'] + 1}: "
                                      f"{zp.demand['density']:.0f} parcels/km²/day; trucks only"))
                continue
            rr = _rings(zp)
            base = next((r["km"] for r in rr if r["kind"] == "base"), 0.)
            clear = "/".join(f"{r['km']:.2f}" for r in rr if r["kind"] == "clear")
            handles.append(Line2D([], [], **swatch, label=f"Zone Z{info['zone'] + 1}: "
                                  f"{zp.demand['density']:.0f} parcels/km²/day, {zp.hubs} hubs\n"
                                  f"base {base:.2f} km; clearable {clear} km"))
    if units:
        handles.append(Line2D([], [], ls="", label=f"flight range: {units[0][0].flight_limit_km:.2f} km one way"))
        ax.scatter(hubs["x_km"], hubs["y_km"], marker="h", s=100, c=HUB, edgecolors="white", lw=0.9, zorder=6)
        for hid, x, y in zip(hubs["hub_id"], hubs["x_km"], hubs["y_km"]):
            ax.annotate(f"H{hid}", (x, y), xytext=(9, 7), textcoords="offset points", color=HUB,
                        weight="bold", fontsize=9, zorder=7)
        handles.append(Line2D([], [], marker="h", ls="", markersize=8, color=HUB, markeredgecolor="white",
                              label=f"drone hub ({len(hubs)})"))

    if depot_xy is not None:
        ax.scatter([depot_xy[0]], [depot_xy[1]], marker="s", s=65, c=DEPOT, edgecolors="white", lw=0.9, zorder=6)
        ax.annotate("depot", (depot_xy[0], depot_xy[1]), xytext=(9, -4), textcoords="offset points",
                    color=DEPOT, weight="bold", fontsize=9, zorder=7)
        handles.append(Line2D([], [], marker="s", ls="", markersize=7, color=DEPOT, markeredgecolor="white",
                              label="truck depot"))
    elif linehaul_km:
        handles.append(Line2D([], [], ls="", label=f"truck depot: location not given "
                                                   f"(plan assumes {linehaul_km:g} km line-haul)"))

    # Frame: the service area (not drawn), stops and rings.
    xs = [stops["x_km"].min(), stops["x_km"].max()]
    ys = [stops["y_km"].min(), stops["y_km"].max()]
    if radius_km:
        xs += [-radius_km, radius_km]
        ys += [-radius_km, radius_km]
    if depot_xy is not None:
        xs.append(depot_xy[0])
        ys.append(depot_xy[1])
    if units:
        big = max((r["km"] for r in all_rings), default=0.)
        xs += [hubs["x_km"].min() - big, hubs["x_km"].max() + big]
        ys += [hubs["y_km"].min() - big, hubs["y_km"].max() + big]
    pad = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys))
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_xlabel("km east of the centre" if centred else "x [km]")
    ax.set_ylabel("km north of the centre" if centred else "y [km]")
    ax.grid(color="#eceff1", lw=0.6, zorder=0)
    head = title or "Drone service plan"
    if zoned:
        entered = sum(zp.enter for zp in p.zones)
        sub = (f"{len(p.zones)} zones, drones in {entered}; {p.hubs} hubs in all, saving {p.saving_percent:.1f}% "
               f"of truck-only cost ({p.saving_usd_per_day:,.0f} USD/day)")
    elif p.enter:
        sub = (f"{p.hubs} hub{'s' if p.hubs != 1 else ''}, saving {p.saving_percent:.1f}% of truck-only cost "
               f"({p.saving_usd_per_day:,.0f} USD/day); {100 * p.flown_share:.0f}% of parcels flown, "
               f"{100 * p.stops_removed_share:.0f}% of truck stops removed")
    else:
        sub = "Trucks only: no hub count tested makes drones pay"
    inp = p.inputs
    dens = ("zone densities " + ", ".join(f"{zp.demand['density']:.0f}" for zp in p.zones) if zoned
            else f"{p.demand['density']:.0f}")
    sub2 = (f"driver {inp['wage']:g} USD/h, {inp['drones_per_operator']:g} drones per operator, "
            f"hub {inp['hub_cost_per_day']:g} USD/day, range {inp['range_km']:g} km; "
            f"{dens} parcels/km²/day")
    ax.set_title(f"{head}\n{sub}\n{sub2}", fontsize=9.5, color=INK, loc="left")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False,
              title="Legend", title_fontsize=9, alignment="left", handlelength=3.2)
    path = Path(path)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
