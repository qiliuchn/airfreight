"""Six-city street-network replay of the inverse parcel-count rule.

One drone hub serves a circular 10 km2 district (cell radius 1.78 km) on the
cached OSM/SUMO network of each city. Addresses lie on street segments within
the district, chosen with probability proportional to segment length, and their
parcel counts and drone eligibility are drawn from the Amazon LMRRC address
classes (exp21, base eligibility rule). Demand density, stop and parcel times
and the tour constant are the all-metro Amazon calibration, and the truck wage is
45 USD/h with eight drones per operator. All cities share these inputs, so
differences between cities come from street geometry alone.

Four policies are executed on the same addresses:

* truck-only;
* common radius: one radius for all eligible parcels;
* two radii: one for clearable addresses, one for the rest;
* inverse rule: one radius per parcel count (Proposition cutoffs, pooled).

All radii come from the continuous model (airfreight.clearance) without
reference to the routed outcome. Delivery and replenishment tours are built on
network shortest-path distances (Clarke-Wright, 2-opt, exact stop directions);
SUMO executes them with explicit stop dwell and DroneFleet executes every
sortie after the hub supply arrives. No background traffic is added.

Run: .venv/bin/python experiments_v1/exp25_city_rule_sumo.py [--cities ...] [--replicates 2]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import networkx as nx
import numpy as np
import sumolib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import Scenario
from airfreight.city import CITY_CASES
from airfreight.clearance import AddressClass, ClearanceModel
from airfreight.energy import truck_energy_kwh
from airfreight.hubs import HubNetwork
from airfreight.routing import clarke_wright
from airfreight.sim import DroneFleet, SumoRun
from airfreight.sumonet import sumo_home
from pyproj.datadir import get_data_dir
from exp18_selective_sumo import NO_ADDRESS_TYPES, midpoint, reverse_edge, _leg, best_directions
from exp22_lmrrc_rule import DENSITY, K_ROUTE, restricted

CITIES = ['bergen', 'phoenix', 'sanfrancisco', 'paris', 'tokyo', 'shenzhen']
OUT = ROOT / 'data/city_rule_sumo.json'
AREA, WAGE, MU = 10., 45., 8.
S_T, S_P, K_LOCAL = 44., 42., K_ROUTE
DEPOT_OFFSET_KM = 3.
POLICIES = ['truck_only', 'all_eligible', 'common_radius', 'two_radii', 'inverse_rule']


def amazon_classes():
    comp = json.loads((ROOT / 'data/lmrrc_composition.json').read_text())
    rows = [r for r in comp['base_rule_class_shares']['All'] if r['share'] > 0]
    total = sum(r['share'] for r in rows)
    return [AddressClass(r['share'] / total, r['n'], r['k']) for r in rows]


def scenario(linehaul_km, **kw):
    return Scenario().vary(zone__area_km2=AREA, zone__demand_density=DENSITY, zone__linehaul_km=linehaul_km,
                           zone__k_local=K_LOCAL, truck__wage=WAGE, truck__stop_time_h=S_T / 3600,
                           truck__parcel_time_h=S_P / 3600, drone__range_km=4., drone__span_of_control=MU,
                           hub__cost_per_day=20., hub__max_pads=12, **kw)


def make_district(city, replicate, classes):
    path = ROOT / f'data/sumo/{city}_case/{city}_case.net.xml'
    net = sumolib.net.readNet(str(path))
    graph = nx.DiGraph()
    for edge in net.getEdges():
        if not edge.allows('delivery'):
            continue
        graph.add_node(edge.getID())
        # Lane-level turn permissions, as SUMO's own router applies them.
        for target in edge.getAllowedOutgoing('delivery'):
            if target.allows('delivery'):
                graph.add_edge(edge.getID(), target.getID(), w=(edge.getLength() + target.getLength()) / 2)
    component = max(nx.strongly_connected_components(graph), key=len)
    edges = [e for e in net.getEdges() if e.getID() in component and e.getLength() >= 12]
    addressable = [e for e in edges if not e.getType().startswith(NO_ADDRESS_TYPES)]
    mids = np.array([midpoint(e) for e in edges])
    case = next(c for c in CITY_CASES if c.key == city)
    center = np.array(net.convertLonLat2XY(case.lon, case.lat)) / 1000
    hub_edge = edges[int(np.argmin(np.linalg.norm(mids - center, axis=1)))]
    hub = midpoint(hub_edge)
    depot_edge = edges[int(np.argmin(np.linalg.norm(mids - (hub + [0, -DEPOT_OFFSET_KM]), axis=1)))]
    depot = midpoint(depot_edge)
    radius = math.sqrt(AREA / math.pi)
    pool, seen = [], set()
    for e in addressable:
        if e in (hub_edge, depot_edge) or np.linalg.norm(midpoint(e) - hub) > radius:
            continue
        r = reverse_edge(e, component)
        segment = frozenset([e.getID()] + ([r.getID()] if r else []))
        if segment in seen:
            continue
        seen.add(segment)
        pool.append(e)
    seed = 251000 + 100 * CITIES.index(city) + replicate
    rng = np.random.default_rng(seed)
    pi = np.array([c.share for c in classes])
    sigma = float(pi @ np.array([c.parcels for c in classes]))
    n_addr = int(round(AREA * DENSITY / sigma))
    if len(pool) < n_addr:
        raise ValueError(f'{city}: {len(pool)} address segments for {n_addr} addresses')
    weights = np.array([e.getLength() for e in pool]); weights /= weights.sum()
    chosen = rng.choice(len(pool), n_addr, replace=False, p=weights)
    address_edges = [pool[i] for i in chosen]
    cls = rng.choice(len(classes), n_addr, p=pi)
    d = dict(city=city, name=case.name, replicate=replicate, seed=seed, path=path, net=net,
             hub_edge=hub_edge, hub=hub, depot_edge=depot_edge, depot=depot, radius=radius,
             address_edges=address_edges, xy=np.array([midpoint(e) for e in address_edges]),
             cls=cls, parcels=np.array([int(classes[j].parcels) for j in cls]),
             eligible=np.array([int(classes[j].eligible) for j in cls]), pool_size=len(pool))
    d['options'] = [[e] + ([r] if (r := reverse_edge(e, component)) is not None else []) for e in address_edges]
    d['hub_options'] = [hub_edge] + ([r] if (r := reverse_edge(hub_edge, component)) is not None else [])
    sources = {e.getID() for opts in d['options'] + [d['hub_options']] for e in opts} | {depot_edge.getID()}
    d['dist'] = {s: {t: v / 1000 for t, v in nx.single_source_dijkstra_path_length(graph, s, weight='w').items()}
                 for s in sources}
    return d


def network_tours(d, options, demands, capacity):
    """Clarke-Wright on symmetrized network distance, 2-opt, exact directions."""
    allopts = [[d['depot_edge']]] + options
    n = len(allopts)
    D = np.zeros((n, n))
    for a in range(n):
        da = [d['dist'][x.getID()] for x in allopts[a]]
        for b in range(n):
            if a != b:
                D[a, b] = min(row[y.getID()] if x != y else 0. for x, row in zip(allopts[a], da) for y in allopts[b])
    S = (D + D.T) / 2
    tours = clarke_wright(np.zeros((n - 1, 2)), np.zeros(2), capacity, D=S, demands=demands)
    out = []
    for tour in tours:
        seq = np.r_[0, [i + 1 for i in tour.order], 0]
        improved = True
        while improved:
            improved = False
            for i in range(1, len(seq) - 2):
                a, b = seq[i - 1], seq[i]
                c, e = seq[i + 1:-1], seq[i + 2:]
                delta = S[a, c] + S[b, e] - S[a, b] - S[c, e]
                j = int(np.argmin(delta)) if len(delta) else -1
                if j >= 0 and delta[j] < -1e-10:
                    seq[i:i + j + 2] = seq[i:i + j + 2][::-1]
                    improved = True
        order = [int(i) - 1 for i in seq[1:-1]]
        edges, km = best_directions(d, [options[i] for i in order])
        out.append((order, edges, km))
    return out


def add_routes(root, d, sc, counts, prefix, supply=False):
    options = [d['hub_options']] if supply else d['options']
    xy = d['hub'][None, :] if supply else d['xy']
    keep = np.flatnonzero(counts)
    if not len(keep):
        return []
    capacity = int(sc.hub.replenish_parcels_per_trip if supply else sc.truck.capacity)
    metadata = []
    for index, (order, chosen, planned_km) in enumerate(network_tours(d, [options[i] for i in keep], counts[keep], capacity)):
        stops = [int(keep[j]) for j in order]
        targets = chosen + [d['depot_edge']]
        route = [d['depot_edge']]
        for target in targets:
            segment, _ = d['net'].getShortestPath(route[-1], target, vClass='delivery')
            if not segment:
                raise ValueError('Unreachable route segment')
            route.extend(segment[1:])
        vid = f'{prefix}_{index}'
        vehicle = ET.SubElement(root, 'vehicle', id=vid, type='van', depart=str(20 * index),
                                departPos='base', arrivalPos='max')
        ET.SubElement(vehicle, 'route', edges=' '.join(e.getID() for e in route))
        dwell_total = 0.
        for i, e in zip(stops, chosen):
            dwell = 1. if supply else 3600 * (sc.truck.stop_time_h + sc.truck.parcel_time_h * counts[i])
            dwell_total += dwell
            ET.SubElement(vehicle, 'stop', edge=e.getID(), endPos=str(e.getLength() / 2), duration=str(dwell))
        metadata.append(dict(id=vid, kind=prefix, parcels=int(counts[stops].sum()), address_indices=stops,
                             stops=len(stops), service_seconds=dwell_total, capacity=capacity,
                             planned_km=planned_km, route_edges=[e.getID() for e in route],
                             euclidean_km=float(np.linalg.norm(np.diff(np.vstack([d['depot'], xy[stops], d['depot']]),
                                                                       axis=0), axis=1).sum())))
    assert sorted(i for m in metadata for i in m['address_indices']) == keep.tolist()
    assert sum(m['parcels'] for m in metadata) == int(counts.sum())
    return metadata


def plan_radii(classes, sc):
    """Radii per class for each policy, chosen on the continuous model."""
    m = ClearanceModel(sc, classes, 1 / AREA)
    clear = [j for j, c in enumerate(classes) if c.clearable]
    other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    c0 = m.truck_only()
    rule, a_rule = m.rule_pav()
    a_two, _ = restricted(m, [clear, other])
    a_one, _ = restricted(m, [clear + other])
    plans = {'truck_only': np.zeros(len(classes))}
    # Naive baseline: every eligible parcel within the flight limit flies, whatever it costs.
    plans['all_eligible'] = np.zeros(len(classes))
    plans['all_eligible'][clear + other] = (min(m.L, m.lR) / m.L) ** 2
    for name, a in [('common_radius', a_one), ('two_radii', a_two), ('inverse_rule', a_rule)]:
        plans[name] = a if m.cost(a) < c0 else np.zeros(len(classes))
    radii = {k: m.L * np.sqrt(np.clip(a, 0, None)) for k, a in plans.items()}
    predicted = {k: 100 * (c0 - m.cost(a)) / c0 if a.any() else 0. for k, a in plans.items()}
    return radii, predicted, m


def run_policy(d, sc, classes, policy, radii, workdir):
    r = radii[policy][d['cls']]
    dist = np.linalg.norm(d['xy'] - d['hub'], axis=1)
    served = (dist <= r) & (r > 0) & (d['eligible'] > 0)
    air = np.where(served, d['eligible'], 0)
    ground = d['parcels'] - air
    root = ET.Element('routes')
    ET.SubElement(root, 'vType', id='van', vClass='delivery', length='6.5', maxSpeed='22', speedFactor='1', sigma='0')
    metadata = add_routes(root, d, sc, ground, 'delivery')
    metadata += add_routes(root, d, sc, np.array([air.sum()]), 'supply', supply=True)
    vehicles = list(root)[1:]
    for v in vehicles:
        root.remove(v)
    root.extend(sorted(vehicles, key=lambda v: float(v.attrib['depart'])))
    directory = workdir / f'{d["city"]}_{d["replicate"]}_{policy}'
    directory.mkdir()
    ET.ElementTree(root).write(directory / 'routes.rou.xml', encoding='utf-8', xml_declaration=True)
    args = [SumoRun._sumo_binary('sumo'), '-n', str(d['path']), '-r', str(directory / 'routes.rou.xml'),
            '--seed', str(d['seed']), '--step-length', '1', '--no-step-log', 'true',
            '--time-to-teleport', '-1', '--end', '86400', '--collision.action', 'warn',
            '--tripinfo-output', str(directory / 'trips.xml'), '--stop-output', str(directory / 'stops.xml'),
            '--error-log', str(directory / 'errors.log')]
    result = subprocess.run(args, capture_output=True, text=True, timeout=900,
                            env={**os.environ, 'SUMO_HOME': str(sumo_home()), 'PROJ_DATA': get_data_dir()})
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    trips = {t.attrib['id']: t.attrib for t in ET.parse(directory / 'trips.xml').getroot().findall('tripinfo')}
    stop_records = [s.attrib for s in ET.parse(directory / 'stops.xml').getroot().findall('stopinfo')]
    done = Counter(s['id'] for s in stop_records)
    completed = len(trips) == len(metadata) and all(done[m['id']] == m['stops'] for m in metadata)
    truck_delivered = sum(m['parcels'] for m in metadata if m['kind'] == 'delivery' and done[m['id']] == m['stops'])
    road_h = energy = road_km = 0.
    tours = []
    for m in metadata:
        t = trips.get(m['id'])
        if t is None:
            continue
        km, hours = float(t['routeLength']) / 1000, float(t['duration']) / 3600
        kwh = truck_energy_kwh(sc.truck, km, km / max(hours - m['service_seconds'] / 3600, 1e-9))
        road_h += hours; road_km += km; energy += kwh
        tours.append(dict(**m, km=km, hours=hours, kwh=kwh))
    supply_end = max((float(s['ended']) for s in stop_records if s['id'].startswith('supply_')), default=0.)
    points = np.repeat(d['xy'], air, axis=0)
    drone = None
    if len(points):
        fleet = DroneFleet(sc, HubNetwork(d['hub'][None, :], np.zeros(len(points), dtype=int)), points,
                           dt=1., seed=d['seed'])
        fleet.launch_fleet(fleet.size_fleet())
        while not fleet.finished and fleet.t < 86400:
            fleet.step()
        drone = fleet.result()
        completed &= drone.completed
    drone_delivered = drone.parcels_delivered if drone else 0
    completed &= truck_delivered + drone_delivered == int(d['parcels'].sum())
    finish_h = supply_end / 3600 + (drone.max_drone_busy_h if drone else 0.)
    range_km = float(np.max(2 * sc.zone.air_circuity * dist[served], initial=0.))
    warnings = ((directory / 'errors.log').read_text() if (directory / 'errors.log').exists() else '') + result.stderr
    anomaly = 'teleport' in warnings.lower() or 'collision' in warnings.lower()
    feasible = (completed and not anomaly and all(t['hours'] <= sc.truck.shift_hours for t in tours if t['kind'] == 'delivery')
                and finish_h <= sc.hub.open_hours * sc.drone.availability and range_km <= sc.drone.range_km)
    drone_h = drone.drone_busy_h if drone else 0.
    drone_kwh = drone.drone_kwh if drone else 0.
    parcels = int(d['parcels'].sum())
    cost = (sc.truck.gamma() * road_h + sc.economy.p_energy * (energy + drone_kwh)
            + sc.drone.gamma() * drone_h + (sc.hub.cost_per_day if len(points) else 0.)) / parcels
    return dict(city=d['city'], replicate=d['replicate'], policy=policy, cost=cost, completed=bool(completed),
                feasible=bool(feasible), anomaly=bool(anomaly), drone_parcels=int(air.sum()),
                truck_parcels=int(ground.sum()), served=served.tolist(),
                removed_stops=int(np.count_nonzero(served & (ground == 0))),
                truck_stops=int(np.count_nonzero(ground)), delivery_tours=sum(t['kind'] == 'delivery' for t in tours),
                road_km=road_km, road_h=road_h, drone_busy_h=drone_h, drones_used=drone.drones_used if drone else 0,
                drone_finish_h=finish_h, range_km=range_km,
                max_tour_h=max((t['hours'] for t in tours if t['kind'] == 'delivery'), default=0.),
                tours=[{k: t[k] for k in ('id', 'kind', 'parcels', 'stops', 'km', 'hours', 'planned_km',
                                           'euclidean_km', 'route_edges', 'service_seconds')} for t in tours])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cities', nargs='+', default=CITIES)
    p.add_argument('--replicates', type=int, default=2)
    args = p.parse_args()
    classes = amazon_classes()
    rows, districts = [], []
    if OUT.exists():
        old = json.loads(OUT.read_text())
        rows = [r for r in old['rows'] if r['city'] not in args.cities]
        districts = [x for x in old['districts'] if x['city'] not in args.cities]
    with tempfile.TemporaryDirectory(prefix='airfreight-city-rule-') as tmp:
        for city in args.cities:
            for replicate in range(args.replicates):
                t0 = time.time()
                d = make_district(city, replicate, classes)
                linehaul = float(np.linalg.norm(d['depot'] - d['hub']))
                sc = scenario(linehaul)
                radii, predicted, m = plan_radii(classes, sc)
                base = None
                for policy in POLICIES:
                    row = run_policy(d, sc, classes, policy, radii, Path(tmp))
                    if base is None:
                        base = row
                        tours = [t for t in row['tours'] if t['kind'] == 'delivery']
                        km = sum(t['km'] for t in tours)
                        drive_h = sum(t['hours'] - t['service_seconds'] / 3600 for t in tours)
                        measured = dict(circuity=km / sum(t['euclidean_km'] for t in tours), speed_kmh=km / drive_h)
                        # The same radii priced with the circuity and speed measured
                        # on the truck-only replay: separates input from structure.
                        m_cal = ClearanceModel(sc.vary(zone__circuity=measured['circuity'], truck__v=measured['speed_kmh']),
                                               classes, 1 / AREA)
                    a = (radii[policy] / m.L) ** 2
                    c0 = m_cal.truck_only()
                    row.update(saving_percent=100 * (base['cost'] - row['cost']) / base['cost'],
                               predicted_percent=predicted[policy],
                               predicted_calibrated_percent=100 * (c0 - m_cal.cost(a)) / c0 if a.any() else 0.,
                               radius_by_parcels_km={int(c.parcels): float(x) for c, x in zip(classes, radii[policy])
                                                     if c.clearable and c.parcels <= 6},
                               base_radius_km=float(max(x for c, x in zip(classes, radii[policy])
                                                        if not c.clearable and c.eligible > 0)),
                               calibration=measured)
                    rows.append(row)
                    print(f"{city:12s} r{replicate} {policy:13s} saving {row['saving_percent']:6.2f}% "
                          f"pred {row['predicted_percent']:6.2f}% cal {row['predicted_calibrated_percent']:6.2f}% "
                          f"drone {row['drone_parcels']:4d} removed {row['removed_stops']:3d} tours {row['delivery_tours']} "
                          f"feasible {row['feasible']}", flush=True)
                districts.append(dict(city=city, name=d['name'], replicate=replicate, seed=d['seed'],
                                      hub_xy_km=d['hub'].tolist(), depot_xy_km=d['depot'].tolist(), radius_km=d['radius'],
                                      addresses=d['xy'].tolist(), parcels=d['parcels'].tolist(),
                                      eligible=d['eligible'].tolist(), pool_size=d['pool_size'],
                                      linehaul_km=linehaul, seconds=time.time() - t0))
                OUT.write_text(json.dumps(dict(
                    method='One hub, 10 km2 district on cached OSM/SUMO networks; Amazon LMRRC address classes; '
                           'calibrated stop/parcel times; radii from the continuous model; network-distance tours '
                           'executed in headless SUMO (1 s, no background traffic); DroneFleet sorties after supply.',
                    inputs=dict(area_km2=AREA, density=DENSITY, wage=WAGE, span_of_control=MU, s_T=S_T, s_p=S_P,
                                k_local=K_LOCAL, depot_offset_km=DEPOT_OFFSET_KM),
                    rows=rows, districts=districts), indent=1, allow_nan=False))


if __name__ == '__main__':
    main()
