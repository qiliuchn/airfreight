"""Daily operation: dispatch one day with a fixed plan, then simulate it.

``simulate_day`` takes a plan, the day's stops and the hubs. It

1. dispatches the stops (``planner.dispatch``): drone, truck, or both;
2. flies every drone parcel from its hub in the kinematic drone simulator
   (one parcel per out-and-back sortie, queues and fleet size per hub);
3. routes trucks over the stops that keep a truck visit, from the depot,
   with their remaining parcels; on the ``sumo``/``gui`` backends the trucks
   are also driven on the SUMO road network;
4. routes trucks over all stops (the truck-only day) and compares daily costs.

Daily costs use the plan's cost rates: drone hours x hourly drone cost (with
the operator share), flight energy, hub sites, hub restocking (the plan's model
term, not simulated), and truck hours x hourly truck cost plus truck energy. Both
truck days are costed on the same router, so the saving is like for like.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .hubs import HubNetwork
from .planner import DispatchResult, Plan, ZonedPlan, _scenario_of, dispatch, prepare_hubs, xy_to_latlon
from .sim import DroneFleet, simulate_trucks_kinematic


def _n(count, word: str) -> str:
    count = int(count)
    return f"{count} {word}{'' if count == 1 else 's'}"


@dataclass
class DayResult:
    dispatch: DispatchResult
    drones: dict
    trucks: dict
    truck_only: dict
    costs: dict
    backend: str
    road: dict = field(default_factory=dict)
    """SUMO truck measurements on the ``sumo``/``gui`` backends."""

    def summary(self) -> str:
        s, d, t, c = self.dispatch.summary, self.drones, self.trucks, self.costs
        lines = [f"Dispatch: {s['stops']} stops, {s['parcels']} parcels -> {s['drone_parcels']} by drone; "
                 f"{s['stops_removed']} stops leave the truck route, {s['split_stops']} split, "
                 f"{s['returned_to_truck']} returned to the truck for fleet capacity"]
        if d.get("parcels", 0):
            lines.append(f"Drones: delivered {d['delivered']}/{d['parcels']}"
                         f"{'' if d['completed'] else ' (INCOMPLETE: raise max_hours)'} with {_n(d['drones'], 'drone')} "
                         f"({d['operators']:.1f} operators) from {_n(d['hubs'], 'hub')}; {d['km']:.0f} km flown, "
                         f"{d['busy_h']:.1f} drone-hours, mean sortie {d['mean_sortie_min']:.1f} min, "
                         f"day ends after {d['elapsed_h']:.1f} h")
        else:
            lines.append("Drones: none flown")
        lines.append(f"Trucks: {t['stops']} stops, {t['parcels']} parcels, {_n(t['tours'], 'tour')}, "
                     f"{t['km']:.0f} km, {t['hours']:.1f} truck-hours "
                     f"(truck-only day: {self.truck_only['stops']} stops, {_n(self.truck_only['tours'], 'tour')}, "
                     f"{self.truck_only['km']:.0f} km, {self.truck_only['hours']:.1f} h)")
        if self.road:
            r = self.road
            skipped = int(r.get("stops_skipped_unreachable", 0))
            lines.append(f"SUMO trucks on the road network: {_n(r['trucks'], 'vehicle')}, {r['truck_km']:.0f} km "
                         f"(within the road map), {r['truck_active_h']:.1f} h, mean moving speed "
                         f"{r['mean_speed_kmh']:.1f} km/h; {int(r['stops_served'])} of {t['stops']} stops served"
                         + (f", {skipped} skipped (no valid stop position or route)" if skipped else "")
                         + ("" if r.get("completed", True) else "; day not finished, raise max_hours"
                            if int(r['stops_served']) + skipped < t['stops'] else ""))
        lines.append(f"Cost (routed estimate): {c['total']:,.0f} USD/day (drones {c['drone']:,.0f}, hubs {c['hubs']:,.0f}, "
                     f"restocking {c['restocking']:,.0f}, trucks {c['truck']:,.0f}) vs truck only "
                     f"{c['truck_only']:,.0f} -> saving {c['saving']:,.0f} USD/day ({c['saving_percent']:.1f}%)")
        if not d.get("completed", True):
            lines.append("  NOT comparable: drones did not finish the day (undelivered parcels cost nothing here); "
                         "raise max_hours")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return dict(backend=self.backend, dispatch=self.dispatch.summary, drones=self.drones,
                    trucks=self.trucks, truck_only=self.truck_only, costs=self.costs, road=self.road)

    def save(self, out: str | Path) -> Path:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        self.dispatch.assignment.to_csv(out / "assignment.csv", index=False)
        self.dispatch.hubs.to_csv(out / "hub_load.csv", index=False)
        (out / "summary.json").write_text(json.dumps(self.to_dict(), indent=1, default=float) + "\n")
        (out / "summary.txt").write_text(self.summary() + "\n")
        return out


def _truck_day(sc, xy, parcels, depot, linehaul_km=0.):
    """Routed truck day; each tour also drives ``linehaul_km`` to the district and back."""
    if len(xy) == 0:
        return dict(stops=0, parcels=0, tours=0, km=0., hours=0., kwh=0., linehaul_km=0.)
    r = simulate_trucks_kinematic(sc, np.asarray(xy, float), np.asarray(depot, float),
                                  stop_demands=np.asarray(parcels, float))
    extra = 2 * sc.zone.circuity * linehaul_km * r.trucks_used
    kwh_per_km = r.truck_kwh / r.truck_km if r.truck_km else sc.truck.energy_per_km
    return dict(stops=int(len(xy)), parcels=int(np.sum(parcels)), tours=int(r.trucks_used),
                km=float(r.truck_km + extra), hours=float(r.truck_h + extra / sc.truck.v),
                kwh=float(r.truck_kwh + kwh_per_km * extra), linehaul_km=float(extra))


def simulate_day(p: Plan, stops: pd.DataFrame, hubs: pd.DataFrame, backend: str = "none",
                 depot_xy=None, net_xml: str | Path | None = None, origin=None,
                 max_hours: float | None = None, seed: int = 0, title: str = "",
                 traffic: float | None = None, delay_ms: int = 0, trails: bool = True,
                 max_trucks: int | None = None, road_depot_xy="same") -> DayResult:
    """Dispatch and simulate one operating day (see the module docstring).

    ``depot_xy`` is the truck depot in the plan's km frame. Without it,
    tours start at the district centre and each one adds the plan's
    ``linehaul_km`` to the district and back (as the plan assumes); restocking
    trips add it too. ``road_depot_xy`` is where SUMO trucks start: by default the
    depot; None starts them at the stops' centroid (for a depot off the road map,
    whose leg the road measurements then exclude). The ``sumo`` and
    ``gui`` backends need ``net_xml`` and ``origin`` (lat, lon of the km frame);
    ``traffic`` adds background cars every ``traffic`` seconds.
    """
    if backend not in ("none", "sumo", "gui"):
        raise ValueError("backend must be 'none', 'sumo' or 'gui'")
    r = dispatch(p, stops, hubs)
    a = r.assignment
    zoned = isinstance(p, ZonedPlan)
    sc = _scenario_of(p.zones[0] if zoned else p)   # cost rates are the same in every zone
    t, d, h, pe = sc.truck, sc.drone, sc.hub, sc.economy.p_energy
    linehaul = sc.zone.linehaul_km if depot_xy is None else 0.
    depot = np.zeros(2) if depot_xy is None else np.asarray(depot_xy, float)
    road_depot = depot if isinstance(road_depot_xy, str) else road_depot_xy
    max_hours = max_hours or h.open_hours + 4
    hubs = prepare_hubs(hubs, p.origin) if len(hubs) else hubs

    # Drone parcels: one point per parcel, assigned to its dispatch hub.
    fly = a[a["drone_parcels"] > 0]
    pts = np.repeat(fly[["x_km", "y_km"]].to_numpy(float), fly["drone_parcels"].to_numpy(), axis=0)
    hub_ids = list(hubs["hub_id"]) if len(hubs) else []
    hub_of = np.repeat([hub_ids.index(x) for x in fly["hub"]], fly["drone_parcels"].to_numpy()).astype(int)
    hub_xy = hubs[["x_km", "y_km"]].to_numpy(float) if len(hubs) else np.empty((0, 2))
    keep_truck = a[a["truck_parcels"] > 0]

    road = {}
    to_sumo = None
    if backend != "none":
        if net_xml is None or origin is None:
            raise ValueError("the sumo/gui backends need net_xml and origin")
        import sumolib
        net = sumolib.net.readNet(str(net_xml))

        def to_sumo(xy):
            if len(xy) == 0:
                return np.empty((0, 2))
            lat, lon = xy_to_latlon(xy[:, 0], xy[:, 1], origin)
            return np.array([net.convertLonLat2XY(float(b), float(c)) for c, b in zip(lat, lon)]) / 1000.0

    fleet = None
    if len(pts):
        frame = to_sumo if to_sumo else (lambda z: z)
        fleet = DroneFleet(sc, HubNetwork(frame(hub_xy), hub_of, method="plan"), frame(pts),
                           dt=1.0 if backend != "none" else 2.0, seed=seed)
        fleet.launch_fleet(fleet.size_fleet(window_h=h.open_hours))

    if backend == "none":
        if fleet is not None:
            for _ in range(int(max_hours * 3600 / fleet.dt)):
                fleet.step()
                if fleet.finished:
                    break
    else:
        from .sim import SumoRun, SumoTruckFleet
        from .sumonet import NetworkBuild, ensure_sumo_home, make_background_traffic
        ensure_sumo_home()
        steps_max = int(max_hours * 3600)
        routes = []
        if traffic:
            build = NetworkBuild("network", Path(net_xml), Path(net_xml).with_suffix("").with_suffix(".osm.xml"),
                                 origin[0], origin[1], 0)
            routes = [make_background_traffic(build, insertion_period=traffic, end_s=steps_max + 60)]
        trucks = None
        if len(keep_truck):
            trucks = SumoTruckFleet(sc, to_sumo(keep_truck[["x_km", "y_km"]].to_numpy(float)), net_xml,
                                    np.zeros(2), depot_xy_km=None if road_depot is None
                                    else to_sumo(np.asarray(road_depot, float)[None, :])[0],
                                    max_trucks=max_trucks, dt=1.0,
                                    stop_demands=keep_truck["truck_parcels"].to_numpy(float))
        run = SumoRun(net_xml, routes, gui=(backend == "gui"), step_length=1.0, seed=seed,
                      origin_xy_km=np.zeros(2), delay_ms=delay_ms, trails=trails and backend == "gui",
                      legend=backend == "gui")
        run.start()
        if routes:
            run.style_background_traffic()
        if fleet is not None:
            run.attach_drones(fleet)
        if trucks is not None:
            trucks.spawn(run.traci)
            run.attach_trucks(trucks)
            run.attach_depot(trucks.depot)
        if run.legend:
            run.attach_legend(title=title or "daily operation")
        for _ in range(steps_max):
            run.step()
            if trucks is not None:
                trucks.step(run.traci)
            if (fleet is None or fleet.finished) and (trucks is None or trucks.finished):
                break
        run.stop()
        if trucks is not None:
            road = trucks.result()

    # --- results and costs ---------------------------------------------------------
    if fleet is not None:
        res = fleet.result()
        used_hubs = int(len(set(hub_of.tolist())))
        drones = dict(parcels=int(len(pts)), delivered=int(res.parcels_delivered), completed=bool(res.completed),
                      drones=int(res.drones_used), operators=float(res.staff), hubs=used_hubs,
                      km=float(res.drone_km), kwh=float(res.drone_kwh), busy_h=float(res.drone_busy_h),
                      mean_sortie_min=float(res.mean_sortie_s / 60) if res.mean_sortie_s == res.mean_sortie_s else 0.,
                      elapsed_h=float(res.elapsed_h), drone_shortfall=int(res.drone_shortfall),
                      pad_shortfall=int(res.pad_shortfall))
    else:
        drones = dict(parcels=0, delivered=0, completed=True, drones=0, operators=0., hubs=0, km=0., kwh=0.,
                      busy_h=0., mean_sortie_min=0., elapsed_h=0., drone_shortfall=0, pad_shortfall=0)
    trucks_k = _truck_day(sc, keep_truck[["x_km", "y_km"]].to_numpy(float), keep_truck["truck_parcels"],
                          depot, linehaul)
    only = _truck_day(sc, a[["x_km", "y_km"]].to_numpy(float), a["parcels"], depot, linehaul)

    # Restocking is not simulated: use the plan's model term for this day's volumes
    # (truck detours to the hubs, less what flown parcels save, plus their share of
    # the depot line-haul), as the research simulations do.
    restock = 0.
    if len(fly) and p.hubs:
        from .clearance import AddressClass, ClearanceModel
        units = ([(zp, a[a["zone"] == k]) for k, zp in enumerate(p.zones)] if zoned else [(p, a)])
        for zp, az in units:                      # per zone, with the zone's own density
            if not zp.hubs or not len(az) or not az["drone_parcels"].sum():
                continue
            classes = [AddressClass(r["share"], r["n"], r["k"]) for r in zp.reach]
            m = ClearanceModel(_scenario_of(zp), classes, zp.hubs / zp.area_km2)
            phi = float(az["drone_parcels"].sum() / az["parcels"].sum())
            restock += float(az["parcels"].sum() * (max(m.J - m.l * phi, 0.)
                                                    + phi * m.M * m.bT / h.replenish_parcels_per_trip))
    drone_cost = d.gamma() * drones["busy_h"] + pe * drones["kwh"]
    hub_cost = h.cost_per_day * drones["hubs"]
    truck_cost = t.gamma() * trucks_k["hours"] + pe * trucks_k["kwh"]
    only_cost = t.gamma() * only["hours"] + pe * only["kwh"]
    total = drone_cost + hub_cost + restock + truck_cost
    costs = dict(drone=drone_cost, hubs=hub_cost, restocking=restock, truck=truck_cost, total=total,
                 truck_only=only_cost, saving=only_cost - total,
                 saving_percent=100 * (only_cost - total) / only_cost if only_cost else 0.,
                 planned_saving_percent=p.saving_percent)
    if road:
        road = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in road.items()}
    return DayResult(r, drones, trucks_k, only, costs, backend, road)
