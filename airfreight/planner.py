"""Plan and operate drone delivery alongside trucks.

Three steps, each one function:

1. ``plan(demand, inputs)`` decides whether drones pay in a district, how many
   hubs to open, and how far to fly each kind of address (the inverse
   parcel-count rule of the manuscript, Algorithm 1). It also reports the
   regime, the planning indicators, the two-radius rule and the baselines.
2. ``site_hubs(plan, stops)`` places the hubs on the stops' footprint.
3. ``dispatch(plan, stops_today, hubs)`` assigns each of today's stops to the
   drone, the truck or both, keeping every hub within its drone-hour capacity.

Typical use::

    from airfreight import planner
    stops = planner.load_stops("stops.csv")          # parcels, eligible, x_km, y_km
    demand = planner.Demand.from_stops(stops)
    p = planner.plan(demand, planner.Inputs(wage=45))
    print(p.summary())
    hubs = planner.site_hubs(p, stops)
    today = planner.dispatch(p, planner.load_stops("today.csv"), hubs)

Costs are in USD, distances in km, times in hours unless a name says
otherwise. The defaults are the calibrated values of the manuscript
(Section 5.4, Amazon data, all metros).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .clearance import AddressClass, ClearanceModel
from .params import Scenario

DATA = Path(__file__).with_name("data")
# The inverse rule, its simplification (the two-radius rule), and the baselines of the paper
# (Section 5.1); truck only is the reference.
POLICIES = ("inverse_rule", "two_radii", "common_radius", "all_eligible")
POLICY_NAMES = {
    "inverse_rule": "Inverse rule (one radius per address class, Algorithm 1)",
    "two_radii": "Two-radius rule (Algorithm 2)",
    "common_radius": "Common-radius (Algorithm 3)",
    "all_eligible": "All-eligible (Algorithm 4)",
}


# --------------------------------------------------------------------------- #
#  Inputs
# --------------------------------------------------------------------------- #
INPUT_HELP = {
    "wage": "truck driver's loaded wage [USD/h]",
    "stop_time_s": "truck time per stop, whatever its parcel count [s]",
    "parcel_time_s": "truck time per parcel handed over [s]",
    "operator_wage": "drone operator's loaded wage [USD/h]",
    "drones_per_operator": "drones one operator supervises",
    "hub_cost_per_day": "cost of one hub site [USD/day]",
    "aircraft_spaces": "maximum drones based per hub (legacy input name)",
    "max_drones": "maximum drones based per hub",
    "open_hours": "hub opening hours per day [h]",
    "range_km": "drone round-trip range [km]",
    "linehaul_km": "truck depot to district [km]",
    "tour_constant": "local-tour constant chi (1.0 fits the Amazon routes)",
    "local_driving_s_per_stop": "measured local driving per stop [s]; sets the tour constant",
}

@dataclass
class Inputs:
    """Cost and operating inputs. Defaults are the manuscript's calibrated values."""

    wage: float = 45.0
    """Truck driver's loaded wage [USD/h]."""
    stop_time_s: float = 44.01
    """Truck time per stop, independent of parcel count [s]."""
    parcel_time_s: float = 42.16
    """Truck time per parcel handed over [s]."""
    operator_wage: float = 30.0
    """Drone operator's loaded wage [USD/h]."""
    drones_per_operator: float = 8.0
    """Drones one operator supervises."""
    hub_cost_per_day: float = 20.0
    """Cost of one hub site [USD/day]."""
    aircraft_spaces: int = 60
    """Maximum drones based per hub; legacy field retained for saved plans.

    JSON inputs also accept ``max_drones``. The default 60 is a nonbinding
    reference limit, not a recommended deployed fleet or a shared-pad count.
    """
    open_hours: float = 12.0
    """Hub opening hours per day [h]."""
    range_km: float = 4.0
    """Drone round-trip range [km]; the one-way flight limit is range / (2 x air circuity)."""
    linehaul_km: float = 4.0
    """Distance from the truck depot to the district [km]."""
    tour_constant: float = 1.0
    """Local-tour constant chi: local driving per stop = circuity chi sqrt(parcels per stop / density)."""
    local_driving_s_per_stop: float | None = None
    """Measured local driving time per stop [s]. When set, it fixes ``tour_constant``."""
    scenario_overrides: dict = field(default_factory=dict)
    """Further ``Scenario.vary`` keys, e.g. ``{"truck__capacity": 200}``."""

    def scenario(self, density: float, parcels_per_stop: float, area_km2: float) -> Scenario:
        sc = Scenario().vary(
            zone__area_km2=area_km2, zone__demand_density=density, zone__linehaul_km=self.linehaul_km,
            truck__wage=self.wage, truck__stop_time_h=self.stop_time_s / 3600,
            truck__parcel_time_h=self.parcel_time_s / 3600,
            drone__operator_wage=self.operator_wage, drone__span_of_control=self.drones_per_operator,
            drone__range_km=self.range_km, hub__cost_per_day=self.hub_cost_per_day,
            hub__max_drones=self.max_drones, hub__open_hours=self.open_hours)
        if self.scenario_overrides:
            sc = sc.vary(**self.scenario_overrides)
        chi = self.tour_constant
        if self.local_driving_s_per_stop is not None:
            chi = (self.local_driving_s_per_stop / 3600 * sc.truck.v
                   / (sc.zone.circuity * math.sqrt(parcels_per_stop / density)))
        return sc.vary(zone__k_local=chi)

    @property
    def max_drones(self) -> int:
        """Maximum fleet per hub (legacy dataclass field: ``aircraft_spaces``)."""
        return self.aircraft_spaces

    @property
    def flight_range_km(self) -> float:
        """One-way flight range [km]: round-trip range over twice the air circuity."""
        sc = self.scenario(1., 1., 1.)
        return sc.drone.range_km / (2 * sc.zone.air_circuity)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Inputs":
        d = dict(d)
        if "max_drones" in d:
            limit = d.pop("max_drones")
            if "aircraft_spaces" in d and d["aircraft_spaces"] != limit:
                raise ValueError("conflicting max_drones and legacy aircraft_spaces values")
            d["aircraft_spaces"] = limit
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown inputs: {sorted(unknown)}; valid ones are {sorted(known)}")
        return cls(**d)

    @classmethod
    def load(cls, path: str | Path) -> "Inputs":
        return cls.from_dict(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------- #
#  Demand
# --------------------------------------------------------------------------- #
def latlon_to_xy(lat, lon, origin) -> tuple[np.ndarray, np.ndarray]:
    """Local km east and north of ``origin = (lat0, lon0)`` (equirectangular)."""
    lat0, lon0 = origin
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lon - lon0) * 111.32 * math.cos(math.radians(lat0)), (lat - lat0) * 110.57


def xy_to_latlon(x, y, origin) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of :func:`latlon_to_xy`."""
    lat0, lon0 = origin
    x, y = np.asarray(x, float), np.asarray(y, float)
    return lat0 + y / 110.57, lon0 + x / (111.32 * math.cos(math.radians(lat0)))


def load_stops(path: str | Path, origin: Sequence[float] | None = None) -> pd.DataFrame:
    """Read a stop table (CSV) and check its columns.

    Required: ``parcels`` (parcels delivered at the stop) and ``eligible``
    (how many of them a drone may carry). Coordinates, needed for hub siting
    and dispatch, are ``x_km``/``y_km`` or ``lat``/``lon``. Latitude and
    longitude become km east and north of ``origin`` (lat, lon), by default
    the stops' mean; a plan keeps its origin so later days use the same frame.
    Optional: ``stop_id`` and ``day`` (for several days).
    """
    return prepare_stops(pd.read_csv(path), origin)


def prepare_stops(df: pd.DataFrame, origin: Sequence[float] | None = None) -> pd.DataFrame:
    """Check a stop table and add ``x_km``/``y_km`` from ``lat``/``lon`` if needed.

    Coordinates derived from latitude and longitude are recomputed when a
    different ``origin`` is given; ``x_km``/``y_km`` supplied by the user are
    kept as they are.
    """
    derived = bool(df.attrs.get("origin"))
    df = df.copy()
    if "lng" in df and "lon" not in df:
        df = df.rename(columns={"lng": "lon"})
    for col in ("parcels", "eligible"):
        if col not in df:
            raise ValueError(f"Stop table needs a '{col}' column; it has {list(df.columns)}")
    df["parcels"] = df["parcels"].astype(int)
    df["eligible"] = df["eligible"].astype(int)
    if (df["parcels"] <= 0).any() or (df["eligible"] < 0).any() or (df["eligible"] > df["parcels"]).any():
        raise ValueError("Each stop needs parcels >= 1 and 0 <= eligible <= parcels")
    if {"lat", "lon"} <= set(df.columns) and ("x_km" not in df or derived):
        o = tuple(map(float, origin)) if origin is not None else (
            df.attrs["origin"] if derived else (float(df["lat"].mean()), float(df["lon"].mean())))
        df["x_km"], df["y_km"] = latlon_to_xy(df["lat"], df["lon"], o)
        df.attrs["origin"] = o
    if "stop_id" not in df:
        df.insert(0, "stop_id", np.arange(len(df)))
    return df


def _hull_area(xy: np.ndarray) -> float:
    from scipy.spatial import ConvexHull
    return float(ConvexHull(xy).volume)


@dataclass
class Demand:
    """A district's address classes and parcel density."""

    classes: list[AddressClass]
    density: float
    """Parcels per km^2 per day."""
    area_km2: float
    """Planning district area [km^2]."""
    origin: tuple[float, float] | None = None
    """(lat, lon) of the km frame when the stops came with latitude and longitude."""

    @property
    def parcels_per_stop(self) -> float:
        return float(sum(c.share * c.parcels for c in self.classes))

    @property
    def parcels_per_day(self) -> float:
        return self.density * self.area_km2

    @property
    def stops_per_day(self) -> float:
        return self.parcels_per_day / self.parcels_per_stop

    @property
    def clearable_share(self) -> float:
        return float(sum(c.share for c in self.classes if c.clearable))

    @property
    def eligible_share(self) -> float:
        return float(sum(c.share * c.eligible for c in self.classes) / self.parcels_per_stop)

    @classmethod
    def from_stops(cls, stops: pd.DataFrame, area_km2: float | None = None,
                   max_parcels: int = 10, origin: Sequence[float] | None = None) -> "Demand":
        """Classes by (parcels, eligible) and the density of a stop table.

        Stops with more than ``max_parcels`` parcels are pooled into one
        clearable and one non-clearable class. The density is the mean daily
        parcels over ``area_km2``, or over the convex hull of the stops when no
        area is given.
        """
        stops = prepare_stops(stops, origin)
        days = stops["day"].nunique() if "day" in stops else 1
        if area_km2 is None:
            if "x_km" not in stops:
                raise ValueError("Give area_km2 or stop coordinates (x_km/y_km or lat/lon)")
            area_km2 = _hull_area(stops[["x_km", "y_km"]].to_numpy())
        n, k = stops["parcels"].to_numpy(), stops["eligible"].to_numpy()
        tail = n > max_parcels
        clear = k == n
        key = pd.DataFrame(dict(n=n, k=k, nc=np.where(tail, max_parcels + 1, n),
                                kc=np.where(tail, np.where(clear, max_parcels + 1, -1), k)))
        t = key.groupby(["nc", "kc"]).agg(stops=("n", "size"), n=("n", "mean"), k=("k", "mean")).reset_index()
        t["share"] = t["stops"] / t["stops"].sum()
        classes = [AddressClass(float(s), float(a), float(b)) for s, a, b in zip(t["share"], t["n"], t["k"])]
        return cls(classes, float(n.sum() / days / area_km2), float(area_km2), stops.attrs.get("origin"))

    @classmethod
    def from_classes(cls, table: Iterable[dict], density: float, area_km2: float = 50.) -> "Demand":
        """From rows ``{"n": parcels, "k": eligible, "share": share of stops}``."""
        rows = [r for r in table if r["share"] > 0]
        total = sum(r["share"] for r in rows)
        return cls([AddressClass(r["share"] / total, float(r["n"]), float(r["k"])) for r in rows],
                   float(density), float(area_km2))

    @classmethod
    def amazon(cls, area_km2: float = 50.) -> "Demand":
        """The Amazon address mix and density of the manuscript (all metros)."""
        d = json.loads((DATA / "amazon_classes.json").read_text())
        return cls.from_classes(d["classes"], d["density"], area_km2)

    def summary(self) -> dict:
        return dict(area_km2=round(self.area_km2, 2), density=round(self.density, 2),
                    parcels_per_day=round(self.parcels_per_day, 1), stops_per_day=round(self.stops_per_day, 1),
                    parcels_per_stop=round(self.parcels_per_stop, 3), clearable_share=round(self.clearable_share, 4),
                    eligible_share=round(self.eligible_share, 4), classes=len(self.classes))


# --------------------------------------------------------------------------- #
#  Policies at one hub density
# --------------------------------------------------------------------------- #
def _groups(classes):
    clear = [j for j, c in enumerate(classes) if c.clearable]
    mixed = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    return clear, mixed


def _restricted(m: ClearanceModel, groups):
    """Best coverage when the classes in each group share one radius (Algorithms 2-3)."""
    from scipy.optimize import minimize
    lbar = min(m.L, m.lR)
    groups = [g for g in groups if g]

    def expand(r):
        a = np.zeros(len(m.pi))
        for g, x in zip(groups, r):
            a[g] = (np.clip(x, 0, lbar) / m.L) ** 2
        return a

    if not groups:
        return np.zeros(len(m.pi)), []
    grid = np.linspace(0, lbar, 25)
    cands = [[x] for x in grid] if len(groups) == 1 else [[x, y] for x in grid for y in grid]
    best = min(cands, key=lambda r: m.cost(expand(r)))
    res = minimize(lambda r: m.cost(expand(r)), best, method="Nelder-Mead",
                   options=dict(xatol=1e-6, fatol=1e-12, maxiter=2000))
    r = np.clip(res.x, 0, lbar) if m.cost(expand(res.x)) < m.cost(expand(best)) else np.asarray(best, float)
    return expand(r), list(map(float, r))


def _design(m: ClearanceModel, classes, policy: str, rule=None):
    """Coverage and per-class reach (one-way km) of a policy at one hub density.

    Reach is capped at the flight limit, not the circular cell: a radius at the
    cell edge serves the whole hexagonal cell, whose corners lie beyond it.
    """
    clear, mixed = _groups(classes)
    lbar = min(m.L, m.lR)
    edge = (lbar / m.L) ** 2
    a = np.zeros(len(classes))
    reach = np.zeros(len(classes))

    def corner(r):
        return m.lR if r >= lbar - 1e-6 else float(r)

    if policy == "inverse_rule":
        rule, a = m.rule_pav() if rule is None else rule
        reach = np.minimum(m.radii_before_cap(rule), m.lR)
    elif policy == "all_eligible":
        a[clear + mixed] = edge
        reach[clear + mixed] = m.lR
    elif policy in ("two_radii", "common_radius"):
        groups = [clear, mixed] if policy == "two_radii" else [clear + mixed]
        a, r = _restricted(m, groups)
        for g, x in zip([g for g in groups if g], r):
            reach[g] = corner(x) if x > 0 else 0.
    else:
        raise ValueError(f"Unknown policy {policy!r}; choose from {POLICIES}")
    return a, reach


# --------------------------------------------------------------------------- #
#  The plan
# --------------------------------------------------------------------------- #
@dataclass
class Plan:
    """Result of ``plan()``: entry, hub count, reach by address class, and indicators."""

    policy: str
    enter: bool
    hubs: int
    area_km2: float
    cell_radius_km: float
    flight_limit_km: float
    reach: list[dict]
    """Rows ``{"n", "k", "share", "reach_km"}``: fly a stop's eligible parcels when it lies within reach of its hub."""
    saving_percent: float
    saving_usd_per_day: float
    truck_only_usd_per_day: float
    flown_share: float
    stops_removed_share: float
    hub_utilization: float
    regime: dict
    indicators: dict
    recommendation: str
    baselines: dict
    inputs: dict
    demand: dict
    marginal_per_km: float = 0.
    origin: list | None = None
    """(lat, lon) of the km frame; stop and hub tables with lat/lon are converted around it."""

    # --- lookup ---------------------------------------------------------------
    def reach_km(self, parcels: int, eligible: int) -> float:
        """Reach for a stop with these counts; unseen counts use the nearest class."""
        if eligible <= 0 or not self.enter:
            return 0.
        same = [r for r in self.reach if (r["k"] == r["n"]) == (eligible == parcels) and r["k"] > 0]
        if not same:
            return 0.
        exact = [r for r in same if abs(r["n"] - parcels) < 1e-9 and abs(r["k"] - eligible) < 1e-9]
        if exact:
            return exact[0]["reach_km"]
        best = min(same, key=lambda r: (abs(r["n"] - parcels), abs(r["k"] - eligible)))
        return best["reach_km"]

    def reach_table(self, max_parcels: int = 6) -> pd.DataFrame:
        t = pd.DataFrame(self.reach)
        t["clearable"] = np.isclose(t["n"], t["k"])
        return t[(t["n"] <= max_parcels) & (t["k"] > 0)].sort_values(["clearable", "n", "k"],
                                                                     ascending=[False, True, True])

    # --- output ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        return cls(**json.loads(Path(path).read_text()))

    def summary(self) -> str:
        d = self.demand
        lines = [f"District: {d['area_km2']:.1f} km2, {d['density']:.1f} parcels/km2/day, "
                 f"{d['stops_per_day']:.0f} stops/day, {d['parcels_per_stop']:.2f} parcels/stop, "
                 f"{100 * d['clearable_share']:.1f}% of stops clearable"]
        if not self.enter:
            lines += ["Decision: trucks only. No hub count tested makes drones pay.",
                      f"Recommendation: {self.recommendation}"]
            return "\n".join(lines)
        lines += [f"Decision: open {self.hubs} hub{'' if self.hubs == 1 else 's'} ({POLICY_NAMES[self.policy]})",
                  f"  saving {self.saving_percent:.2f}% of truck-only cost = "
                  f"{self.saving_usd_per_day:,.0f} USD/day (truck-only {self.truck_only_usd_per_day:,.0f} USD/day)",
                  f"  cell radius {self.cell_radius_km:.2f} km, flight limit {self.flight_limit_km:.2f} km",
                  f"  parcels flown {100 * self.flown_share:.1f}%, truck stops removed "
                  f"{100 * self.stops_removed_share:.1f}%, drone workload {100 * self.hub_utilization:.0f}% of fleet capacity",
                  "Reach by address class (fly the eligible parcels of stops within this distance of a hub):"]
        t = self.reach_table()
        for _, r in t[t["clearable"]].iterrows():
            lines.append(f"  clearable, {r['n']:.0f} parcels: {r['reach_km']:.2f} km  ({100 * r['share']:.1f}% of stops)")
        mixed = t[~t["clearable"]]
        if len(mixed) and np.ptp(mixed["reach_km"]) < 1e-6:
            share = sum(r["share"] for r in self.reach if 0 < r["k"] < r["n"])
            lines.append(f"  mixed (some parcels too heavy): {mixed['reach_km'].iloc[0]:.2f} km  "
                         f"({100 * share:.1f}% of stops)")
        else:
            for _, r in mixed.iterrows():
                lines.append(f"  mixed, {r['n']:.0f} parcels, {r['k']:.0f} eligible: {r['reach_km']:.2f} km"
                             f"  ({100 * r['share']:.1f}% of stops)")
        g = self.regime
        lines += [f"Regime: trucks {g['truck_limit']}; restocking {g['restocking']}; fleet capacity {g['hub_capacity']}",
                  f"Indicators: mixed-flight index I_M = {self.indicators['mixed_flight_index']:.2f}; "
                  f"clearable stops not fully covered {100 * self.indicators['not_fully_covered_share']:.1f}%",
                  f"Recommendation: {self.recommendation}"]
        if self.baselines:
            lines.append("Policies (saving %, hubs):")
            for name, b in self.baselines.items():
                lines.append(f"  {name:15s} {b['saving_percent']:6.2f}%  {b['hubs']:3d}")
        return "\n".join(lines)


def _regime(rule) -> dict:
    def word(x, one, zero):
        return one if x >= 1 - 1e-9 else zero if x <= 1e-9 else f"at the kink ({x:.2f})"
    return dict(theta=float(rule.theta), iota=float(rule.iota), nu=float(rule.nu),
                truck_limit=word(rule.theta, "load-limited", "hours-limited"),
                restocking=word(rule.iota, "positive (each flight saves restocking)", "zero"),
                hub_capacity="binding" if rule.nu > 1e-12 else "slack")


def _recommend(enter, regime, im, nfc, savings) -> str:
    if not enter:
        return "Keep trucks only; revisit if wages rise, operators supervise more drones, or hub costs fall."
    if regime["theta"] < 1 - 1e-9 or regime["nu"] > 1e-12 or 1e-9 < regime["iota"] < 1 - 1e-9:
        return ("Use the inverse rule: trucks are hours-limited, fleet capacity binds, or restocking is at "
                "its kink, and the baselines can lose entry or capacity.")
    if im >= 1:
        return "Fly every eligible parcel within the cell; a common radius is optimal (I_M >= 1)."
    rule, two = savings.get("inverse_rule"), savings.get("two_radii")
    near = two is not None and rule is not None and rule - two <= 0.1
    if nfc <= 0.05 and (two is None or near):
        return ("The two-radius rule suffices: clearable addresses to the cell edge or flight limit, "
                "mixed addresses to the base radius (at most 5% of clearable stops not fully covered).")
    return ("Use the inverse rule: more than 5% of clearable stops are not fully covered, "
            "or the district is close to entry.")


def plan(demand: Demand, inputs: Inputs | None = None, policy: str = "inverse_rule",
         max_hubs: int | None = None, compare: bool = True) -> Plan:
    """Choose the hub count and radii that minimize the district's daily cost.

    Hub counts 1..``max_hubs`` (default: 0.8 hubs per km^2, at least 1) are
    tried; each policy keeps its best count. ``compare`` also evaluates the
    other policies (slower: the two-radius rule searches a 25 x 25 grid per count).
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}; choose from {POLICIES}")
    inputs = inputs or Inputs()
    sc = inputs.scenario(demand.density, demand.parcels_per_stop, demand.area_km2)
    classes = demand.classes
    clear, mixed = _groups(classes)
    if not clear and not mixed:
        raise ValueError("No stop has a drone-eligible parcel")
    max_hubs = max_hubs or max(1, math.ceil(0.8 * demand.area_km2))
    names = POLICIES if compare else tuple(dict.fromkeys([policy, "inverse_rule"]))
    best: dict[str, tuple] = {}
    for N in range(1, max_hubs + 1):
        m = ClearanceModel(sc, classes, N / demand.area_km2)
        rule = m.rule_pav()
        for name in names:
            a, reach = _design(m, classes, name, rule)
            if name == "all_eligible" and (m.parts(a)["utilization"] > 1 + 1e-9 or m.L > m.lR + 1e-9):
                continue        # Algorithm 4: every eligible parcel must be reachable and carried
            cost = m.cost(a)
            if name not in best or cost < best[name][0]:
                best[name] = (cost, N, m, a, reach, rule)
    if policy not in best:
        raise ValueError("All-eligible: no hub count reaches and carries every eligible parcel")
    c0 = best[policy][2].truck_only()
    perday = demand.parcels_per_day
    savings = {}
    for name, (cost, N, m, a, reach, rule) in best.items():
        active = cost < c0 - 1e-12 or name == "all_eligible"
        savings[name] = dict(saving_percent=100 * (c0 - cost) / c0 if active else 0., hubs=N if active else 0)
    cost, N, m, a, reach, (rule, _) = best[policy]
    # All-eligible (Algorithm 4) has no truck-only option: it always flies, even at a loss.
    enter = cost < c0 - 1e-12 or policy == "all_eligible"
    rule_enters = best["inverse_rule"][0] < c0 - 1e-12
    parts = m.parts(a)
    lbar = min(m.L, m.lR)
    # Indicators from the inverse rule at the chosen network.
    _, Nr, mr, _, rreach, (rr, _) = best["inverse_rule"]
    lb = min(mr.L, mr.lR)
    im = (rr.base_saving - rr.marginal_fixed) / (rr.marginal_per_km * lb)
    cap = np.minimum(mr.radii_before_cap(rr), lb)
    share_clear = float(sum(mr.pi[j] for j in clear))
    nfc = float(sum(mr.pi[j] for j in clear if cap[j] < lb - 1e-6) / share_clear) if clear else 0.
    regime = _regime(rule)
    rec = _recommend(rule_enters, regime, im, nfc, {k: v["saving_percent"] for k, v in savings.items()})
    rows = [dict(n=c.parcels, k=c.eligible, share=c.share, reach_km=float(reach[j]) if enter else 0.)
            for j, c in enumerate(classes)]
    return Plan(
        policy=policy, enter=bool(enter), hubs=N if enter else 0, area_km2=demand.area_km2,
        cell_radius_km=float(m.L), flight_limit_km=float(m.lR), reach=rows,
        saving_percent=float(100 * (c0 - cost) / c0) if enter else 0.,
        saving_usd_per_day=float((c0 - cost) * perday) if enter else 0.,
        truck_only_usd_per_day=float(c0 * perday),
        flown_share=float(parts["phi"]) if enter else 0.,
        stops_removed_share=float(m.pi[m.clear] @ a[m.clear]) if enter else 0.,
        hub_utilization=float(parts["utilization"]) if enter else 0.,
        regime=regime,
        indicators=dict(mixed_flight_index=float(im), not_fully_covered_share=nfc,
                        base_saving_usd=float(rr.base_saving), marginal_fixed_usd=float(rr.marginal_fixed),
                        marginal_per_km_usd=float(rr.marginal_per_km), coverage_bound_km=float(lb)),
        recommendation=rec, baselines=savings if compare else {}, inputs=inputs.to_dict(),
        demand=demand.summary(), marginal_per_km=float(rule.marginal_per_km),
        origin=list(demand.origin) if demand.origin else None)


# --------------------------------------------------------------------------- #
#  Hub siting
# --------------------------------------------------------------------------- #
def _scenario_of(p: Plan) -> Scenario:
    d = p.demand
    return Inputs.from_dict(p.inputs).scenario(d["density"], d["parcels_per_stop"], d["area_km2"])


def site_hubs(p, stops: pd.DataFrame, method: str = "optimise", seed: int = 0) -> pd.DataFrame:
    """Hub locations for a plan on the stops' footprint (zone by zone for a ``ZonedPlan``).

    ``optimise`` (default) places the planned number of hubs by Cooper's
    location-allocation heuristic (``hubs.optimise_network``): parcels go to their
    nearest hub within flight range and fleet capacity, each hub moves to the
    geometric median of its parcels, and the two steps repeat. ``lattice`` places
    a hexagonal lattice at the planned density and drops hubs that serve no stop,
    as in the manuscript's replays.
    """
    from .hubs import lattice_network, optimise_network
    if isinstance(p, ZonedPlan):
        return _site_hubs_zoned(p, stops, method, seed)
    if not p.enter:
        return pd.DataFrame(columns=["hub_id", "x_km", "y_km"])
    stops = prepare_stops(stops, p.origin)
    if "x_km" not in stops:
        raise ValueError("Hub siting needs stop coordinates")
    sc = _scenario_of(p)
    pts = stops.loc[stops["eligible"] > 0, ["x_km", "y_km"]].to_numpy(float)
    if method == "lattice":
        net = lattice_network(sc, pts, rho=p.hubs / p.area_km2)
    elif method == "optimise":
        net = optimise_network(sc, np.repeat(pts, stops.loc[stops["eligible"] > 0, "eligible"], axis=0),
                               n_hubs=p.hubs, seed=seed)
    else:
        raise ValueError("method must be 'lattice' or 'optimise'")
    hubs = pd.DataFrame(dict(hub_id=np.arange(net.n_hubs), x_km=net.xy[:, 0].round(3), y_km=net.xy[:, 1].round(3)))
    if p.origin:
        lat, lon = xy_to_latlon(net.xy[:, 0], net.xy[:, 1], p.origin)
        hubs["lat"], hubs["lon"] = lat.round(6), lon.round(6)
    return hubs


def prepare_hubs(hubs: pd.DataFrame, origin: Sequence[float] | None = None) -> pd.DataFrame:
    """Hub table with ``x_km``/``y_km``; ``lat``/``lon`` need the plan's origin."""
    hubs = hubs.copy()
    if "lng" in hubs and "lon" not in hubs:
        hubs = hubs.rename(columns={"lng": "lon"})
    if "x_km" not in hubs:
        if not ({"lat", "lon"} <= set(hubs.columns)) or origin is None:
            raise ValueError("Hub table needs x_km/y_km, or lat/lon with a plan made from lat/lon stops")
        hubs["x_km"], hubs["y_km"] = latlon_to_xy(hubs["lat"], hubs["lon"], origin)
    if "hub_id" not in hubs:
        hubs.insert(0, "hub_id", np.arange(len(hubs)))
    return hubs


# --------------------------------------------------------------------------- #
#  Daily dispatch
# --------------------------------------------------------------------------- #
@dataclass
class DispatchResult:
    assignment: pd.DataFrame
    """One row per stop: hub, distance, reach, mode, drone and truck parcels."""
    hubs: pd.DataFrame
    """One row per hub: flights, drone-hours, capacity and utilization."""
    summary: dict


def dispatch(p, stops: pd.DataFrame, hubs: pd.DataFrame) -> DispatchResult:
    """Assign one day's stops with the plan's fixed reach.

    A stop's eligible parcels fly from its nearest hub when the straight-line
    distance is within the reach of its (parcels, eligible) class. A clearable
    stop then leaves the truck route (``drone``); a mixed stop keeps its truck
    visit for the other parcels (``split``). When a hub's drone workload exceeds
    its capacity, the stops with the least saving per drone-hour go back to
    the truck until it fits. The radii are kept fixed from day to day
    (Section 4.3 of the manuscript); re-plan only when inputs change. With a
    zoned plan, each stop uses its own zone's reach table and hubs.
    """
    if isinstance(p, ZonedPlan):
        return _dispatch_zoned(p, stops, hubs)
    stops = prepare_stops(stops, p.origin)
    keep = ["stop_id", "parcels", "eligible"] + [c for c in ("x_km", "y_km", "lat", "lon") if c in stops]
    out = stops[keep].copy()
    if not p.enter or len(hubs) == 0:
        out = out.assign(hub=-1, distance_km=np.nan, reach_km=0., mode="truck", drone_parcels=0,
                         truck_parcels=out["parcels"], returned_to_truck=False)
        return DispatchResult(out, pd.DataFrame(), _dispatch_summary(out, pd.DataFrame()))
    if "x_km" not in stops:
        raise ValueError("Dispatch needs stop coordinates")
    hubs = prepare_hubs(hubs, p.origin)
    sc = _scenario_of(p)
    d, z, h = sc.drone, sc.zone, sc.hub
    xy = stops[["x_km", "y_km"]].to_numpy(float)
    hxy = hubs[["x_km", "y_km"]].to_numpy(float)
    dist = np.sqrt(((xy[:, None, :] - hxy[None, :, :]) ** 2).sum(-1))
    nearest = dist.argmin(1)
    out["hub"] = hubs["hub_id"].to_numpy()[nearest]
    out["distance_km"] = dist[np.arange(len(xy)), nearest]
    out["reach_km"] = [p.reach_km(n, k) for n, k in zip(out["parcels"], out["eligible"])]
    flies = (out["eligible"] > 0) & (out["distance_km"] <= out["reach_km"])
    # Drone-hours per flown parcel: fixed sortie time plus the out-and-back flight.
    # Keep the legacy output column "flight_hours"; it includes the full cycle.
    per_parcel_h = d.sortie_fixed_h + 2 * z.air_circuity * out["distance_km"] / d.v
    out["flight_hours"] = np.where(flies, out["eligible"] * per_parcel_h, 0.)
    capacity = h.target_utilisation * h.max_drones * h.open_hours * d.availability
    out["returned_to_truck"] = False
    # Saving per drone-hour, up to the constant K: (reach - distance) per parcel.
    margin = (out["reach_km"] - out["distance_km"]) * out["eligible"] / out["flight_hours"].where(flies, np.inf)
    for hub, idx in out[flies].groupby("hub").groups.items():
        load = out.loc[idx, "flight_hours"].sum()
        if load <= capacity:
            continue
        for i in margin.loc[idx].sort_values().index:
            if load <= capacity:
                break
            load -= out.at[i, "flight_hours"]
            flies.at[i] = False
            out.at[i, "flight_hours"] = 0.
            out.at[i, "returned_to_truck"] = True
    out["drone_parcels"] = np.where(flies, out["eligible"], 0)
    out["truck_parcels"] = out["parcels"] - out["drone_parcels"]
    out["mode"] = np.where(~flies, "truck", np.where(out["truck_parcels"] == 0, "drone", "split"))
    out = out.round(dict(distance_km=3, reach_km=3, flight_hours=4))
    per_hub = out.groupby("hub").agg(stops=("stop_id", "size"), flights=("drone_parcels", "sum"),
                                     flight_hours=("flight_hours", "sum")).reset_index()
    per_hub["capacity_hours"] = capacity
    per_hub["utilization"] = per_hub["flight_hours"] / capacity
    per_hub = per_hub.round(dict(flight_hours=3, utilization=4))
    return DispatchResult(out, per_hub, _dispatch_summary(out, per_hub))


def _dispatch_summary(out: pd.DataFrame, per_hub: pd.DataFrame) -> dict:
    return dict(stops=int(len(out)), parcels=int(out["parcels"].sum()),
                drone_parcels=int(out["drone_parcels"].sum()),
                stops_removed=int((out["mode"] == "drone").sum()),
                split_stops=int((out["mode"] == "split").sum()),
                truck_stops=int((out["mode"] != "drone").sum()),
                returned_to_truck=int(out["returned_to_truck"].sum()),
                max_hub_utilization=float(per_hub["utilization"].max()) if len(per_hub) else 0.)


# --------------------------------------------------------------------------- #
#  Zoned plans: one plan per zone of a non-uniform city (Section 4.4)
# --------------------------------------------------------------------------- #
@dataclass
class ZonedPlan:
    """One ``Plan`` per zone, and the zoning that defines the zones."""

    zones: list[Plan]
    zoning: dict
    """``airfreight.zoning.Zoning.to_dict()``."""
    origin: list | None = None

    def _zoning(self):
        from .zoning import Zoning
        return Zoning.from_dict(self.zoning)

    def zone_of(self, stops: pd.DataFrame) -> np.ndarray:
        return self._zoning().zone_of(stops["x_km"].to_numpy(float), stops["y_km"].to_numpy(float))

    @property
    def enter(self) -> bool:
        return any(z.enter for z in self.zones)

    @property
    def hubs(self) -> int:
        return int(sum(z.hubs for z in self.zones))

    @property
    def truck_only_usd_per_day(self) -> float:
        return float(sum(z.truck_only_usd_per_day for z in self.zones))

    @property
    def saving_usd_per_day(self) -> float:
        return float(sum(z.saving_usd_per_day for z in self.zones))

    @property
    def saving_percent(self) -> float:
        c0 = self.truck_only_usd_per_day
        return 100 * self.saving_usd_per_day / c0 if c0 else 0.

    @property
    def inputs(self) -> dict:
        return self.zones[0].inputs

    def to_dict(self) -> dict:
        return dict(zoned=True, origin=self.origin, zoning=self.zoning, zones=[z.to_dict() for z in self.zones])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def from_dict(cls, d: dict) -> "ZonedPlan":
        return cls([Plan(**z) for z in d["zones"]], d["zoning"], d.get("origin"))

    def summary(self) -> str:
        zinfo = self.zoning["zones"]
        lines = [f"Zoned plan: {len(self.zones)} zones; open {self.hubs} hubs in all, saving "
                 f"{self.saving_percent:.2f}% of truck-only cost = {self.saving_usd_per_day:,.0f} USD/day "
                 f"(truck-only {self.truck_only_usd_per_day:,.0f} USD/day)"]
        for z, info in zip(self.zones, zinfo):
            head = (f"Zone {info['zone'] + 1}: {info['area_km2']:.0f} km2, {z.demand['density']:.1f} parcels/km2/day, "
                    f"{100 * z.demand['clearable_share']:.0f}% of stops clearable")
            if not z.enter:
                lines.append(f"{head}: trucks only")
                continue
            clear = [r for r in z.reach_table().itertuples() if r.clearable]
            mixed = [r.reach_km for r in z.reach_table().itertuples() if not r.clearable]
            radii = "/".join(f"{r.reach_km:.2f}" for r in clear[:6])
            lines.append(f"{head}: {z.hubs} hub{'s' if z.hubs != 1 else ''}, saving {z.saving_percent:.2f}%; "
                         f"clearable radii {radii} km (1-{len(clear[:6])} parcels), "
                         f"base radius {max(mixed) if mixed else 0:.2f} km")
        return "\n".join(lines)


def load_plan(path: str | Path):
    """Read a plan file written by ``Plan.save`` or ``ZonedPlan.save``."""
    d = json.loads(Path(path).read_text())
    return ZonedPlan.from_dict(d) if d.get("zoned") else Plan(**d)


def plan_zones(stops: pd.DataFrame, inputs: Inputs | None = None, zoning=None, origin=None,
               policy: str = "inverse_rule", compare: bool = True, max_hubs: int | None = None,
               area_km2: float | None = None, **zoning_kw):
    """Zone the stops (``airfreight.zoning``) and plan each zone with its own inputs.

    Returns a ``Plan`` when the stops form a single zone (with ``area_km2`` or the
    stops' hull as its area, as ``plan``), else a ``ZonedPlan`` whose zones use
    their grid area. ``zoning_kw`` are passed to ``zoning.zone_stops`` (cell_km,
    min_ranges, min_zone_km2, ratio, quantile, min_share); the smallest zone spans
    ``min_ranges`` (default 4) one-way flight ranges of ``inputs``.
    """
    from .zoning import zone_stops
    inputs = inputs or Inputs()
    zoning_kw.setdefault("flight_range_km", inputs.flight_range_km)
    stops = prepare_stops(stops, origin)
    if "x_km" not in stops:
        return plan(Demand.from_stops(stops, area_km2=area_km2, origin=origin), inputs, policy,
                    max_hubs, compare)
    z = zoning or zone_stops(stops, **zoning_kw)
    if z.n_zones == 1:
        return plan(Demand.from_stops(stops, area_km2=area_km2, origin=origin), inputs, policy, max_hubs, compare)
    label = z.zone_of(stops["x_km"], stops["y_km"])
    plans = []
    for info in z.zones:
        sz = stops[label == info["zone"]]
        plans.append(plan(Demand.from_stops(sz, area_km2=info["area_km2"], origin=origin), inputs, policy,
                          max_hubs, compare))
    return ZonedPlan(plans, z.to_dict(), list(stops.attrs["origin"]) if stops.attrs.get("origin") else None)


def _site_hubs_zoned(p: ZonedPlan, stops: pd.DataFrame, method: str, seed: int) -> pd.DataFrame:
    stops = prepare_stops(stops, p.origin)
    label = p.zone_of(stops)
    frames, next_id = [], 0
    for k, zp in enumerate(p.zones):
        if not zp.enter:
            continue
        h = site_hubs(zp, stops[label == k], method, seed)
        if method == "lattice" and len(h):
            # Keep the lattice hubs that stand in their own zone; hubs across the boundary
            # would serve only the edge of this zone and add sites the plan did not price.
            own = p.zone_of(h[["x_km", "y_km"]]) == k
            if own.any():
                h = h[own].reset_index(drop=True)
        h["hub_id"] = np.arange(next_id, next_id + len(h))
        h.insert(1, "zone", k)
        next_id += len(h)
        frames.append(h)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["hub_id", "zone", "x_km", "y_km"])


def _dispatch_zoned(p: ZonedPlan, stops: pd.DataFrame, hubs: pd.DataFrame) -> DispatchResult:
    stops = prepare_stops(stops, p.origin)
    hubs = prepare_hubs(hubs, p.origin) if len(hubs) else hubs
    label = p.zone_of(stops)
    parts, per_hub = [], []
    for k, zp in enumerate(p.zones):
        sz = stops[label == k]
        if not len(sz):
            continue
        hz = hubs[hubs["zone"] == k] if len(hubs) and "zone" in hubs else hubs.iloc[0:0]
        r = dispatch(zp, sz, hz)
        parts.append(r.assignment.assign(zone=k))
        if len(r.hubs):
            per_hub.append(r.hubs.assign(zone=k))
    out = pd.concat(parts, ignore_index=True)
    ph = pd.concat(per_hub, ignore_index=True) if per_hub else pd.DataFrame()
    return DispatchResult(out, ph, _dispatch_summary(out, ph))


# --------------------------------------------------------------------------- #
#  Example data
# --------------------------------------------------------------------------- #
def example_stops(area_km2: float = 50., days: int = 1, seed: int = 0,
                  demand: Demand | None = None) -> pd.DataFrame:
    """Synthetic stops: the Amazon address mix scattered uniformly on a square district."""
    demand = demand or Demand.amazon(area_km2)
    rng = np.random.default_rng(seed)
    side = math.sqrt(area_km2)
    frames = []
    shares = np.array([c.share for c in demand.classes])
    for day in range(days):
        count = rng.poisson(demand.density * area_km2 / demand.parcels_per_stop)
        pick = rng.choice(len(shares), size=count, p=shares / shares.sum())
        n = np.array([max(1, round(demand.classes[j].parcels)) for j in pick])
        k = np.array([min(n[i], round(demand.classes[j].eligible)) for i, j in enumerate(pick)])
        f = pd.DataFrame(dict(parcels=n, eligible=k, x_km=rng.uniform(0, side, count),
                              y_km=rng.uniform(0, side, count)))
        if days > 1:
            f.insert(0, "day", day)
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "stop_id", np.arange(len(df)))
    return df
