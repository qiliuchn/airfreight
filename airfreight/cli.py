"""Command line interface.

City cases, from map to daily operation (see airfreight/case.py):

    airfreight case create austin --name Austin --lat 30.2672 --lon -97.7431 --radius-km 2
    airfreight case demand austin --synthetic          # or copy stops.csv and days/*.csv in
    airfreight plan austin                             # drone service planning
    airfreight simulate austin day_01 --backend gui    # daily operation simulation

Planning and operating from stop files (see airfreight/planner.py):

    airfreight example --dir my_district     # sample stops, today's stops, inputs.json
    airfreight plan my_district/stops.csv --area-km2 50 --wage 45 --out plan.json --hubs-out hubs.csv
    airfreight dispatch plan.json my_district/today.csv --hubs hubs.csv --out assignment.csv
    airfreight inputs                        # list every input and its default

Research tools:

    python -m airfreight assess --delta 120 --mu 8 --tau 1.5
    python -m airfreight cities
    python -m airfreight demo --city phoenix --gui
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .ca import (critical_circuity, critical_density_window, critical_mu,
                 drone_cost, switching, truck_cost)
from .params import Scenario


def _scenario_from_args(a: argparse.Namespace) -> Scenario:
    sc = Scenario()
    kw = {}
    if a.delta is not None:
        kw["zone__demand_density"] = a.delta
    if a.tau is not None:
        kw["zone__circuity"] = a.tau
    if a.pi is not None:
        kw["zone__ineligible_fraction"] = a.pi
    if a.sigma is not None:
        kw["truck__parcels_per_stop"] = a.sigma
    if a.mu is not None:
        kw["drone__span_of_control"] = a.mu
    if a.vt is not None:
        kw["truck__v"] = a.vt
    if a.wage_truck is not None:
        kw["truck__wage"] = a.wage_truck
    if a.wage_op is not None:
        kw["drone__operator_wage"] = a.wage_op
    if a.hub_cost is not None:
        kw["hub__cost_per_day"] = a.hub_cost
    return sc.vary(**kw) if kw else sc


def cmd_assess(a: argparse.Namespace) -> int:
    sc = _scenario_from_args(a)
    r = switching(sc)
    tc, dc = r.truck, r.drone

    print(f"\n  district           delta = {sc.zone.demand_density:g} parcels/km2/day, "
          f"tau = {sc.zone.circuity:g}, pi = {sc.zone.ineligible_fraction:g}, "
          f"sigma = {tc.sigma:.2f}")
    print(f"  drone technology   mu = {sc.drone.span_of_control:g} drones/operator, "
          f"v_D = {sc.drone.v:g} km/h, R = {sc.drone.range_km:g} km")
    print()
    print("  --- truck (milk-run) ------------------------------------------")
    print(f"   fixed  A_T  = {tc.A_T:7.4f}   (stop service + line-haul)")
    print(f"   access      = {tc.local_per_parcel:7.4f}   = B_T/sqrt(sigma delta), B_T={tc.B_T:.3f}")
    print(f"   TOTAL       = {tc.cost_per_parcel:7.4f} USD/parcel   "
          f"[{tc.stops_per_tour:.0f} stops/tour, {tc.binding}-bound]")
    print()
    print("  --- drone (point-to-point from hubs) --------------------------")
    print(f"   fixed  A_D  = {dc.A_D:7.4f}   (sortie overhead)")
    print(f"   flight      = {dc.flight_per_parcel:7.4f}")
    print(f"   hubs        = {dc.hub_per_parcel:7.4f}   (share {dc.hub_cost_share:.3f}; "
          f"1/3 on the interior direct-replenishment branch)")
    print(f"   TOTAL       = {dc.cost_per_parcel:7.4f} USD/parcel")
    print(f"   hub network : rho* = {dc.rho:.3f} /km2, spacing {dc.hub_spacing_km:.2f} km, "
          f"{dc.hub_throughput:.0f} parcels/hub/day  [{dc.constrained_by}]")
    print()
    print("  --- switching condition ---------------------------------------")
    print(f"   benefit (total truck cost released) = {r.benefit:7.4f}")
    print(f"   penalty (overhead + flight+hub) = {r.penalty:7.4f}")
    print(f"   suitability index  S            = {r.S:7.3f}   exact margin = {r.exact_margin:+.3f}")
    print(f"   ==> {'INTRODUCE DRONES' if r.introduce else 'TRUCK ONLY'}"
          f"   (system cost {r.cost_with_drones:.4f} vs {r.cost_truck_only:.4f}, "
          f"{r.saving_pct:+.1f}%)")
    print()
    print("  --- critical values -------------------------------------------")
    cm = critical_mu(sc)
    cc = critical_circuity(sc)
    lo, hi = critical_density_window(sc)
    print(f"   critical span of control mu* = {cm if cm is None else round(cm, 2)}")
    print(f"   critical circuity       tau* = {cc if cc is None else round(cc, 3)}")
    print(f"   density window               = "
          f"[{'-inf' if lo is None else round(lo, 1)}, {'+inf' if hi is None else round(hi, 1)}]")
    print()
    return 0


def cmd_cities(a: argparse.Namespace) -> int:
    from .city import CITY_CASES
    for c in CITY_CASES:
        print(f"  {c.key:14s} {c.name:34s} {c.country:8s} {c.morphology:12s} "
              f"delta~{c.demand_density:6.0f}  w_T={c.wage_truck:5.1f}  {c.note}")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    """Small end-to-end run: hubs + drone fleet, optionally shown in SUMO-GUI."""
    from .city import CITY_CASES, load_city, sample_demand, scenario_for
    from .hubs import balance_loads, density_rule, lattice_network
    from .sim import DroneFleet, SumoRun, simulate_drones

    case = next((c for c in CITY_CASES if c.key == a.city), None)
    if case is None:
        print(f"unknown city {a.city!r}; try `python -m airfreight cities`")
        return 2

    city = load_city(case)
    sc = scenario_for(case, mu=a.mu if a.mu is not None else 8.0, city=city)
    if not 0 < a.day_fraction <= 1:
        raise ValueError("--day-fraction must be in (0, 1]")
    radius = min(a.radius_km, case.radius_m / 1000.0)
    n = max(1, round(case.demand_density * math.pi * radius**2 * a.day_fraction))
    pts = sample_demand(city, n, mode="street_weighted", radius_km=radius)
    net = balance_loads(sc, pts, lattice_network(sc, pts,
                       float(density_rule(sc, case.demand_density))))
    print(f"  {case.name}: {n} parcels, {net.n_hubs} hubs, tau={sc.zone.circuity:.3f}")

    if a.gui:
        import sumolib
        from .sumonet import build_network
        build = build_network(case.key, case.lat, case.lon, int(radius * 1000))
        sumo_net = sumolib.net.readNet(str(build.net_xml))
        anchor = city.centre_lonlat or (case.lon, case.lat)
        origin = -np.asarray(sumo_net.convertLonLat2XY(*anchor)) / 1000.0
        fleet = DroneFleet(sc, net, pts, dt=1.0)
        fleet.launch_fleet(fleet.size_fleet(window_h=sc.hub.open_hours * a.day_fraction))
        run = SumoRun(build.net_xml, gui=True, step_length=1.0,
                      origin_xy_km=origin, legend=True)
        run.start()
        run.attach_drones(fleet)
        run.attach_legend(title=case.name)
        print(f"  SUMO-GUI running with {len(fleet.drones)} drones. Close the window to stop.")
        run.run_until(lambda: fleet.finished, max_steps=a.max_steps)
        print(json.dumps(run.stop(), indent=2))
        res = fleet.result()
    else:
        res, _ = simulate_drones(sc, net, pts, dt=2.0,
                                 max_hours=a.max_steps / 3600,
                                 window_h=sc.hub.open_hours * a.day_fraction)

    print(f"  delivered {res.parcels_delivered}/{res.parcels_offered} with "
          f"{res.drones_used} drones ({res.staff:.1f} staff), "
          f"{res.drone_km:.0f} km, {res.drone_kwh:.0f} kWh")
    print("  cost/parcel:", {k: round(v, 4) for k, v in
                             res.cost_breakdown(sc, day_fraction=a.day_fraction).items()})
    return 0


# --------------------------------------------------------------------------- #
#  Planning and operating
# --------------------------------------------------------------------------- #
def _input_fields():
    from dataclasses import fields
    from .planner import Inputs
    return [f for f in fields(Inputs) if f.name != "scenario_overrides"]


def _inputs_from_args(a: argparse.Namespace):
    from .planner import Inputs
    base = Inputs.load(a.config).to_dict() if a.config else Inputs().to_dict()
    for f in _input_fields():
        v = getattr(a, f.name, None)
        if v is not None:
            base[f.name] = v
    return Inputs.from_dict(base)


def cmd_inputs(a: argparse.Namespace) -> int:
    from .planner import INPUT_HELP, Inputs
    d = Inputs().to_dict()
    text = json.dumps(d, indent=1)
    if not a.out:
        for k, v in d.items():
            print(f"  {k:26s} {str(v):8s} {INPUT_HELP.get(k, 'Scenario.vary keys, e.g. truck__capacity')}")
        print("Write them to a file with --out, edit, and pass it to 'airfreight plan --config'.")
        return 0
    if a.out:
        open(a.out, "w").write(text + "\n")
        print(f"wrote {a.out}")
    else:
        print(text)
    return 0


def cmd_example(a: argparse.Namespace) -> int:
    from pathlib import Path
    from .planner import Inputs, example_stops
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    example_stops(area_km2=a.area_km2, days=a.days, seed=1).to_csv(out / "stops.csv", index=False)
    example_stops(area_km2=a.area_km2, days=1, seed=99).to_csv(out / "today.csv", index=False)
    (out / "inputs.json").write_text(json.dumps(Inputs().to_dict(), indent=1) + "\n")
    print(f"wrote {out}/stops.csv ({a.days} days), {out}/today.csv and {out}/inputs.json")
    print("next:")
    print(f"  airfreight plan {out}/stops.csv --area-km2 {a.area_km2:g} --config {out}/inputs.json "
          f"--out {out}/plan.json --hubs-out {out}/hubs.csv")
    print(f"  airfreight dispatch {out}/plan.json {out}/today.csv --hubs {out}/hubs.csv "
          f"--out {out}/assignment.csv")
    return 0


def _is_case(path) -> bool:
    from pathlib import Path
    return path is not None and (Path(path) / "case.json").exists()


def cmd_plan(a: argparse.Namespace) -> int:
    from .planner import Demand, load_stops, plan, site_hubs
    if _is_case(a.stops):
        from .case import Case
        case = Case.open(a.stops)
        base = case.inputs()
        base_d = base.to_dict()
        if a.config:
            from .planner import Inputs
            base_d = {**base_d, **Inputs.load(a.config).to_dict()}
        for f in _input_fields():
            v = getattr(a, f.name, None)
            if v is not None:
                base_d[f.name] = v
        from .planner import Inputs
        p = case.plan(policy=a.policy, compare=not a.no_compare, site=a.site, max_hubs=a.max_hubs,
                      inputs=Inputs.from_dict(base_d), zoning=not a.no_zoning,
                      cell_km=a.cell_km, min_ranges=a.min_zone_ranges, min_zone_km2=a.min_zone_km2)
        print(p.summary())
        print(f"wrote {case.root / 'plan.json'} and {case.root / 'hubs.csv'}")
        if not a.no_map:
            print(f"wrote planning map {case.plan_map(a.map)}")
        return 0
    from .planner import plan_zones
    if a.amazon:
        stops = None
        p = plan(Demand.amazon(a.area_km2 or 50.), _inputs_from_args(a), policy=a.policy, max_hubs=a.max_hubs,
                 compare=not a.no_compare)
    elif a.stops:
        stops = load_stops(a.stops)
        if a.no_zoning or "x_km" not in stops:
            p = plan(Demand.from_stops(stops, area_km2=a.area_km2), _inputs_from_args(a), policy=a.policy,
                     max_hubs=a.max_hubs, compare=not a.no_compare)
        else:                           # zone first; one zone gives the ordinary plan
            p = plan_zones(stops, _inputs_from_args(a), policy=a.policy, compare=not a.no_compare,
                           max_hubs=a.max_hubs, area_km2=a.area_km2, cell_km=a.cell_km,
                           min_ranges=a.min_zone_ranges, min_zone_km2=a.min_zone_km2)
    else:
        print("give a stop table (CSV) or --amazon", file=sys.stderr)
        return 2
    print(p.summary())
    if a.out:
        p.save(a.out)
        print(f"wrote {a.out}")
    hubs = None
    if stops is not None and "x_km" in stops:
        hubs = site_hubs(p, stops, method=a.site)
    if a.hubs_out:
        if hubs is None:
            print("hub siting needs stop coordinates; skipped", file=sys.stderr)
        else:
            hubs.to_csv(a.hubs_out, index=False)
            print(f"wrote {a.hubs_out} ({len(hubs)} hubs)")
    if not a.no_map and hubs is not None:
        from pathlib import Path
        from .plotmap import default_name, plan_map
        src = Path(a.stops).resolve()
        name = src.parent.name if src.stem in ("stops", "history") else src.stem
        latlon = bool(p.origin)
        out = plan_map(p, stops, hubs, a.map or default_name(name), title=name,
                       linehaul_km=p.inputs["linehaul_km"], centred=latlon)
        print(f"wrote planning map {out}")
    return 0


def cmd_dispatch(a: argparse.Namespace) -> int:
    import pandas as pd
    from .planner import dispatch, load_plan, load_stops
    p = load_plan(a.plan)
    r = dispatch(p, load_stops(a.stops), pd.read_csv(a.hubs))
    s = r.summary
    print(f"{s['stops']} stops, {s['parcels']} parcels: {s['drone_parcels']} by drone, "
          f"{s['stops_removed']} stops leave the truck route, {s['split_stops']} split, "
          f"{s['truck_stops']} truck stops remain")
    print(f"busiest hub at {100 * s['max_hub_utilization']:.0f}% of drone-hour capacity; "
          f"{s['returned_to_truck']} stops returned to the truck for capacity")
    if a.out:
        r.assignment.to_csv(a.out, index=False)
        print(f"wrote {a.out}")
    if a.hub_report:
        r.hubs.to_csv(a.hub_report, index=False)
        print(f"wrote {a.hub_report}")
    return 0


def _add_planning(sub) -> None:
    from .planner import INPUT_HELP, POLICIES
    e = sub.add_parser("example", help="write sample stop tables and an inputs file")
    e.add_argument("--dir", default="airfreight_example")
    e.add_argument("--days", type=int, default=5, help="days of history in stops.csv")
    e.add_argument("--area-km2", type=float, default=50.)
    e.set_defaults(func=cmd_example)

    i = sub.add_parser("inputs", help="print the planning inputs and their defaults")
    i.add_argument("--out", help="write them to a JSON file to edit")
    i.set_defaults(func=cmd_inputs)

    p = sub.add_parser("plan", help="decide hubs and reach for a district",
                       description="Plan drone delivery for a district from a stop table with columns "
                                   "parcels, eligible and x_km/y_km or lat/lon (optional: day, stop_id).")
    p.add_argument("stops", nargs="?", help="stop table (CSV), or a case folder (uses its stops.csv and inputs.json)")
    p.add_argument("--amazon", action="store_true", help="use the built-in Amazon address mix instead")
    p.add_argument("--area-km2", type=float, help="district area (default: convex hull of the stops)")
    p.add_argument("--config", help="inputs JSON (see 'airfreight inputs'); flags below override it")
    p.add_argument("--policy", choices=POLICIES, default="inverse_rule")
    p.add_argument("--max-hubs", type=int, help="largest hub count to try (default 0.8 per km2)")
    p.add_argument("--no-compare", action="store_true", help="skip evaluating the other policies (faster)")
    p.add_argument("--out", help="save the plan (JSON)")
    p.add_argument("--hubs-out", help="save hub locations (CSV)")
    p.add_argument("--site", choices=("optimise", "lattice"), default="optimise",
                   help="hub siting: optimise (default, location-allocation) or lattice (hexagonal)")
    p.add_argument("--map", help="planning map PNG (default: <city>_<timestamp>_plan.png in the current folder)")
    p.add_argument("--no-map", action="store_true", help="do not draw the planning map")
    p.add_argument("--no-zoning", action="store_true", help="plan the whole area as one zone")
    p.add_argument("--cell-km", type=float, default=1., help="zoning grid cell (default 1 km)")
    p.add_argument("--min-zone-ranges", type=float, default=4.,
                   help="smallest zone, in one-way flight ranges on a side (default 4)")
    p.add_argument("--min-zone-km2", type=float, default=None, help="smallest zone in km2 (overrides --min-zone-ranges)")
    g = p.add_argument_group("inputs (defaults: the manuscript's calibrated values)")
    for f in _input_fields():
        typ = int if f.type in (int, "int") else float
        doc = INPUT_HELP.get(f.name, "")
        flags = ["--max-drones", "--aircraft-spaces"] if f.name == "aircraft_spaces" else ["--" + f.name.replace("_", "-")]
        g.add_argument(*flags, dest=f.name, type=typ, default=None,
                       help=f"{doc} (default {f.default})")
    p.set_defaults(func=cmd_plan)

    d = sub.add_parser("dispatch", help="assign one day's stops to drones and trucks")
    d.add_argument("plan", help="plan JSON from 'airfreight plan'")
    d.add_argument("stops", help="today's stop table (CSV)")
    d.add_argument("--hubs", required=True, help="hub locations (CSV with x_km, y_km)")
    d.add_argument("--out", help="save the per-stop assignment (CSV)")
    d.add_argument("--hub-report", help="save per-hub flights and utilization (CSV)")
    d.set_defaults(func=cmd_dispatch)


# --------------------------------------------------------------------------- #
#  City cases and daily simulation
# --------------------------------------------------------------------------- #
def cmd_case(a: argparse.Namespace) -> int:
    from .case import Case
    if a.case_cmd == "create":
        if a.builtin:
            case = Case.from_builtin(a.dir, a.builtin, radius_km=a.radius_km, download=not a.no_map,
                                     sumo=not a.no_sumo, overwrite=a.overwrite)
        else:
            if a.lat is None or a.lon is None:
                print("give --lat and --lon (or --builtin CITY)", file=sys.stderr)
                return 2
            if not a.no_map:
                print("downloading the street map from OpenStreetMap (can take a few minutes) ...")
            if (a.depot_lat is None) != (a.depot_lon is None):
                print("give both --depot-lat and --depot-lon", file=sys.stderr)
                return 2
            case = Case.create(a.dir, a.name or a.dir, a.lat, a.lon, a.radius_km or 3.0,
                               download=not a.no_map, sumo=not a.no_sumo, overwrite=a.overwrite,
                               depot_lat=a.depot_lat, depot_lon=a.depot_lon)
        print(case.summary())
        print(f"next: put your stops in {case.root}/stops.csv and days/*.csv "
              f"(or: airfreight case demand {case.root} --synthetic), edit {case.root}/inputs.json, "
              f"then: airfreight plan {case.root}")
        return 0
    case = Case.open(a.dir)
    if a.case_cmd == "map":
        print("downloading the street map from OpenStreetMap (can take a few minutes) ...")
        case.download_map(sumo=not a.no_sumo, force=a.force)
    elif a.case_cmd == "demand":
        if not a.synthetic:
            print(f"copy your stop tables to {case.root}/stops.csv and {case.root}/days/, "
                  "or pass --synthetic", file=sys.stderr)
            return 2
        hist = case.synthetic_demand(days=a.days, operate_days=a.operate_days, density=a.density, seed=a.seed,
                                     gradient_km=a.gradient_km)
        print(f"wrote {case.root}/stops.csv ({len(hist)} stops over {a.days} days) and "
              f"{a.operate_days} day(s) in {case.root}/days/")
    print(case.summary())
    return 0


def cmd_simulate(a: argparse.Namespace) -> int:
    from .case import Case
    case = Case.open(a.case)
    if a.backend == "gui":
        print("opening sumo-gui; press play (or it starts by itself) and close the window to stop")
    r = case.simulate(a.day, backend=a.backend, max_hours=a.max_hours, traffic=a.traffic,
                      delay_ms=a.delay if a.delay is not None else (30 if a.backend == "gui" else 0),
                      seed=a.seed)
    print(r.summary())
    from pathlib import Path
    print(f"wrote {case.root / 'runs' / Path(case.day_path(a.day)).stem}/ "
          "(assignment.csv, hub_load.csv, summary.json, summary.txt)")
    return 0


def _add_cases(sub) -> None:
    c = sub.add_parser("case", help="create and manage a city case (map, demand, inputs)")
    cs = c.add_subparsers(dest="case_cmd", required=True)
    cr = cs.add_parser("create", help="make a case folder and download its map")
    cr.add_argument("dir", help="case folder to create")
    cr.add_argument("--name", help="display name (default: the folder name)")
    cr.add_argument("--lat", type=float, help="centre latitude")
    cr.add_argument("--lon", type=float, help="centre longitude")
    cr.add_argument("--radius-km", type=float, help="radius of the service area (default 3)")
    cr.add_argument("--builtin", help="start from a built-in city (see 'airfreight cities')")
    cr.add_argument("--depot-lat", type=float, help="truck depot latitude (default: line-haul km south of the centre)")
    cr.add_argument("--depot-lon", type=float, help="truck depot longitude")
    cr.add_argument("--no-map", action="store_true", help="do not download the map now")
    cr.add_argument("--no-sumo", action="store_true", help="skip the SUMO road network")
    cr.add_argument("--overwrite", action="store_true")
    m = cs.add_parser("map", help="download or rebuild the case's map")
    m.add_argument("dir")
    m.add_argument("--no-sumo", action="store_true")
    m.add_argument("--force", action="store_true", help="download again")
    d = cs.add_parser("demand", help="write synthetic stops (or check yours)")
    d.add_argument("dir")
    d.add_argument("--synthetic", action="store_true", help="generate stops on the street network")
    d.add_argument("--days", type=int, default=5, help="days of history in stops.csv")
    d.add_argument("--operate-days", type=int, default=1, help="days to write in days/")
    d.add_argument("--density", type=float, help="parcels per km2 per day (default from case.json)")
    d.add_argument("--gradient-km", type=float,
                   help="density falls as exp(-r / gradient) from the centre: a dense core and sparse suburbs")
    d.add_argument("--seed", type=int, default=0)
    i = cs.add_parser("info", help="show the case's status")
    i.add_argument("dir")
    for sp in (cr, m, d, i):
        sp.set_defaults(func=cmd_case)

    s = sub.add_parser("simulate", help="dispatch and simulate one operating day of a case")
    s.add_argument("case", help="case folder (with plan.json from 'airfreight plan')")
    s.add_argument("day", help="a file in days/ (e.g. day_01) or a path to a stop table")
    s.add_argument("--backend", choices=("none", "sumo", "gui"), default="none",
                   help="none: fast kinematic; sumo: trucks on the road network; gui: watch it in sumo-gui")
    s.add_argument("--max-hours", type=float, help="simulated hours (default: hub opening hours + 4)")
    s.add_argument("--traffic", type=float, help="background cars every N seconds (sumo/gui)")
    s.add_argument("--delay", type=int, help="GUI milliseconds per step (default 30)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_simulate)


import math  # noqa: E402  (used by cmd_demo)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="airfreight",
                                description="Plan and operate drone delivery alongside trucks")
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_cases(sub)
    _add_planning(sub)

    a = sub.add_parser("assess", help="evaluate the switching condition for a district")
    for name, typ, helptext in [
        ("delta", float, "demand density [parcels/km2/day]"),
        ("tau", float, "road circuity"),
        ("pi", float, "fraction of parcels too heavy to fly"),
        ("sigma", float, "parcels per truck stop"),
        ("mu", float, "drones per operator"),
        ("vt", float, "effective truck speed [km/h]"),
        ("wage-truck", float, "driver wage [USD/h]"),
        ("wage-op", float, "drone operator wage [USD/h]"),
        ("hub-cost", float, "hub site cost [USD/day]"),
    ]:
        a.add_argument(f"--{name}", type=typ, default=None, help=helptext)
    a.set_defaults(func=cmd_assess, wage_truck=None, wage_op=None, hub_cost=None)

    c = sub.add_parser("cities", help="list the built-in city test cases")
    c.set_defaults(func=cmd_cities)

    d = sub.add_parser("demo", help="run a small city simulation")
    d.add_argument("--city", default="phoenix")
    d.add_argument("--mu", type=float, default=None)
    d.add_argument("--gui", action="store_true", help="show drones on the SUMO GUI")
    d.add_argument("--radius-km", type=float, default=3.0)
    d.add_argument("--day-fraction", type=float, default=0.15,
                   help="fraction of a day's parcels to simulate")
    d.add_argument("--max-steps", type=int, default=40000)
    d.set_defaults(func=cmd_demo)

    args = p.parse_args(argv)
    # argparse turns --wage-truck into wage_truck already; normalise the rest
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
