"""Six-city street-network test with the hub count chosen by each policy (Section 5.3 and Supplement S5).

A circular 30 km2 district around each city centre, on new, wider OSM/SUMO networks
(data/sumo/<city>_wide, built with --build; the cached 10 km2 cases are left untouched).
Each policy chooses its hub count in the continuous model, among 1 to 10, together with
its radii; truck-only uses none. Hubs sit on a regular layout: the centroids of N
equal-area cells of the disc (Lloyd's algorithm), each moved to the nearest street.
Addresses lie on street segments, with probability proportional to segment length, and
their parcel counts and drone eligibility come from the Amazon address classes; demand
density, stop and parcel times and the tour constant are the all-metro calibration, with
a truck wage of 45 USD/h and eight drones per operator, as in exp25.

Each address is served by its nearest hub. Delivery tours and one restocking route
through the hubs start at the depot, on the district edge to the south; they are built
on network distances (Clarke-Wright, 2-opt, exact stop directions) and executed in
headless SUMO, which routes each van through its stops. DroneFleet flies each hub's
sorties, which start when that hub's supply arrives, with enough drones to finish within the
window left after that arrival. No background traffic is added.

Run: .venv/bin/python experiments_v1/exp39_city_rule_hubs.py --build      (download and convert networks)
     .venv/bin/python experiments_v1/exp39_city_rule_hubs.py [--cities ...] [--replicates 2]
     .venv/bin/python experiments_v1/exp39_city_rule_hubs.py --table | --figure   (from the saved results)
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

import numpy as np
import sumolib
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import Scenario
from airfreight.city import CITY_CASES
from airfreight.clearance import ClearanceModel
from airfreight.energy import truck_energy_kwh
from airfreight.hubs import HubNetwork
from airfreight.routing import clarke_wright
from airfreight.sim import DroneFleet, SumoRun
from airfreight.sumonet import sumo_home, sumo_tool
from pyproj.datadir import get_data_dir
from exp18_selective_sumo import NO_ADDRESS_TYPES, midpoint, reverse_edge
from exp22_lmrrc_rule import DENSITY, K_ROUTE, restricted
from exp25_city_rule_sumo import amazon_classes

CITIES = ['bergen', 'phoenix', 'sanfrancisco', 'paris', 'tokyo', 'shenzhen']
OUT = ROOT / 'data/city_rule_hubs.json'
AREA, WAGE, MU = 30., 45., 8.
RADIUS = math.sqrt(AREA / math.pi)
S_T, S_P, K_LOCAL = 44., 42., K_ROUTE
HUB_COUNTS = range(1, 11)
BBOX_M = 3700
POLICIES = ['truck_only', 'all_eligible', 'common_radius', 'two_radii', 'inverse_rule']
ROAD_TYPES = {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                          "residential", "living_street", "service", "motorway_link", "trunk_link",
                          "primary_link", "secondary_link", "tertiary_link"]}


def net_path(city):
    return ROOT / f'data/sumo/{city}_wide/{city}_wide.net.xml'


def build(city):
    """Download the roads around the city centre and convert them; new folder only."""
    case = next(c for c in CITY_CASES if c.key == city)
    out = net_path(city).parent
    out.mkdir(parents=True, exist_ok=True)
    osm = out / f'{city}_wide_bbox.osm.xml'
    if not osm.exists():
        dlat = BBOX_M / 111_320.
        dlon = BBOX_M / (111_320. * math.cos(math.radians(case.lat)))
        bbox = f'{case.lon - dlon},{case.lat - dlat},{case.lon + dlon},{case.lat + dlat}'
        subprocess.run([sys.executable, str(sumo_tool('osmGet.py')), f'--bbox={bbox}', '--prefix', f'{city}_wide',
                        '--output-dir', str(out), '-r', json.dumps(ROAD_TYPES), '--retries', '6',
                        '--retry-delay', '20'], check=True)
    if not net_path(city).exists():
        subprocess.run([str(sumo_home().parent.parent / 'bin' / 'netconvert'), '--osm-files', str(osm),
                        '--output-file', str(net_path(city)), '--geometry.remove', '--ramps.guess',
                        '--junctions.join', '--tls.guess-signals', '--tls.discard-simple', '--tls.join',
                        '--keep-edges.by-vclass', 'passenger', '--remove-edges.isolated',
                        '--no-turnarounds', 'true', '--proj.utm'], check=True,
                       env={**os.environ, 'SUMO_HOME': str(sumo_home()), 'PROJ_DATA': get_data_dir()})


def scenario(linehaul_km):
    return Scenario().vary(zone__area_km2=AREA, zone__demand_density=DENSITY, zone__linehaul_km=linehaul_km,
                           zone__k_local=K_LOCAL, truck__wage=WAGE, truck__stop_time_h=S_T / 3600,
                           truck__parcel_time_h=S_P / 3600, drone__range_km=4., drone__span_of_control=MU,
                           hub__cost_per_day=20., hub__max_pads=12)


def hub_layout(n, seed=7):
    """Centroids of n equal-area cells of the district disc (Lloyd's algorithm)."""
    if n == 1:
        return np.zeros((1, 2))
    g = np.linspace(-RADIUS, RADIUS, 161)
    pts = np.array([(x, y) for x in g for y in g if x * x + y * y <= RADIUS ** 2])
    rng = np.random.default_rng(seed)
    centres = pts[rng.choice(len(pts), n, replace=False)]
    for _ in range(200):
        lab = np.argmin(((pts[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
        new = np.array([pts[lab == k].mean(0) for k in range(n)])
        if np.allclose(new, centres, atol=1e-7):
            break
        centres = new
    return centres[np.lexsort((centres[:, 0], -centres[:, 1]))]


def make_district(city, replicate, classes, hub_counts):
    net = sumolib.net.readNet(str(net_path(city)))
    edges_all = [e for e in net.getEdges() if e.allows('delivery')]
    index = {e.getID(): i for i, e in enumerate(edges_all)}
    rows, cols, w = [], [], []
    for e in edges_all:
        for t in e.getAllowedOutgoing('delivery'):
            if t.allows('delivery') and t.getID() in index:
                rows.append(index[e.getID()]); cols.append(index[t.getID()])
                w.append((e.getLength() + t.getLength()) / 2000)
    graph = csr_matrix((w, (rows, cols)), shape=(len(edges_all), len(edges_all)))
    from scipy.sparse.csgraph import connected_components
    _, comp = connected_components(graph, directed=True, connection='strong')
    big = np.bincount(comp).argmax()
    component = {e.getID() for e in edges_all if comp[index[e.getID()]] == big}
    edges = [e for e in edges_all if e.getID() in component and e.getLength() >= 12]
    addressable = [e for e in edges if not e.getType().startswith(NO_ADDRESS_TYPES)]
    mids = np.array([midpoint(e) for e in addressable])
    case = next(c for c in CITY_CASES if c.key == city)
    centre = np.array(net.convertLonLat2XY(case.lon, case.lat)) / 1000
    depot_edge = addressable[int(np.argmin(np.linalg.norm(mids - (centre + [0, -RADIUS]), axis=1)))]
    depot = midpoint(depot_edge)
    hubs = {}
    for n in sorted(set(hub_counts)):
        sites = []
        for target in centre + hub_layout(n):
            order = np.argsort(np.linalg.norm(mids - target, axis=1))
            e = next(addressable[i] for i in order if addressable[i] not in [s for s, _ in sites])
            sites.append((e, midpoint(e)))
        hubs[n] = dict(edges=[s for s, _ in sites], xy=np.array([p for _, p in sites]),
                       options=[[s] + ([r] if (r := reverse_edge(s, component)) is not None else []) for s, _ in sites])
    used = {depot_edge} | {e for h in hubs.values() for e in h['edges']}
    pool, seen = [], set()
    for e in addressable:
        if e in used or np.linalg.norm(midpoint(e) - centre) > RADIUS:
            continue
        r = reverse_edge(e, component)
        segment = frozenset([e.getID()] + ([r.getID()] if r else []))
        if segment in seen:
            continue
        seen.add(segment)
        pool.append(e)
    seed = 391000 + 100 * CITIES.index(city) + replicate
    rng = np.random.default_rng(seed)
    pi = np.array([c.share for c in classes])
    sigma = float(pi @ np.array([c.parcels for c in classes]))
    n_addr = int(round(AREA * DENSITY / sigma))
    if len(pool) < n_addr:
        raise ValueError(f'{city}: {len(pool)} address segments for {n_addr} addresses')
    weights = np.array([e.getLength() for e in pool]); weights /= weights.sum()
    address_edges = [pool[i] for i in rng.choice(len(pool), n_addr, replace=False, p=weights)]
    cls = rng.choice(len(classes), n_addr, p=pi)
    options = [[e] + ([r] if (r := reverse_edge(e, component)) is not None else []) for e in address_edges]
    sources = sorted({e.getID() for opts in options for e in opts} | {depot_edge.getID()}
                     | {e.getID() for h in hubs.values() for opts in h['options'] for e in opts})
    src = np.array([index[s] for s in sources])
    dist = {}
    for k in range(0, len(src), 200):
        block = dijkstra(graph, directed=True, indices=src[k:k + 200])[:, src]
        for i, s in enumerate(sources[k:k + 200]):
            dist[s] = dict(zip(sources, block[i].tolist()))
    return dict(city=city, name=case.name, replicate=replicate, seed=seed, path=net_path(city), net=net,
                centre=centre, depot_edge=depot_edge, depot=depot, hubs=hubs, address_edges=address_edges,
                xy=np.array([midpoint(e) for e in address_edges]), cls=cls, options=options, dist=dist,
                parcels=np.array([int(classes[j].parcels) for j in cls]),
                eligible=np.array([int(classes[j].eligible) for j in cls]), pool_size=len(pool))


def _leg(d, a, b):
    return 0. if a.getID() == b.getID() else d['dist'][a.getID()][b.getID()]


def best_directions(d, options):
    depot = d['depot_edge']
    cost = [_leg(d, depot, e) for e in options[0]]
    back = []
    for prev, nxt in zip(options[:-1], options[1:]):
        step = [min(range(len(prev)), key=lambda i: cost[i] + _leg(d, prev[i], e)) for e in nxt]
        cost = [cost[i] + _leg(d, prev[i], e) for i, e in zip(step, nxt)]
        back.append(step)
    cost = [c + _leg(d, e, depot) for c, e in zip(cost, options[-1])]
    j = int(np.argmin(cost))
    chosen = [j]
    for step in reversed(back):
        j = step[j]
        chosen.append(j)
    chosen.reverse()
    return [opts[i] for opts, i in zip(options, chosen)], float(min(cost))


def network_tours(d, options, demands, capacity):
    """Clarke-Wright on symmetrized network distance, 2-opt, exact directions."""
    allopts = [[d['depot_edge']]] + options
    n = len(allopts)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a != b:
                D[a, b] = min(_leg(d, x, y) for x in allopts[a] for y in allopts[b])
    S = (D + D.T) / 2
    out = []
    for tour in clarke_wright(np.zeros((n - 1, 2)), np.zeros(2), capacity, D=S, demands=demands):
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


def add_trips(root, d, sc, options, xy, counts, prefix, supply=False):
    keep = np.flatnonzero(counts)
    if not len(keep):
        return []
    capacity = int(sc.hub.replenish_parcels_per_trip if supply else sc.truck.capacity)
    metadata = []
    for index, (order, chosen, planned_km) in enumerate(network_tours(d, [options[i] for i in keep],
                                                                      counts[keep], capacity)):
        stops = [int(keep[j]) for j in order]
        vid = f'{prefix}_{index}'
        trip = ET.SubElement(root, 'trip', id=vid, type='van', depart=str(20 * index), departPos='base',
                             arrivalPos='max', **{'from': d['depot_edge'].getID(), 'to': d['depot_edge'].getID()})
        dwell_total = 0.
        for i, e in zip(stops, chosen):
            dwell = 60. if supply else 3600 * (sc.truck.stop_time_h + sc.truck.parcel_time_h * counts[i])
            dwell_total += dwell
            ET.SubElement(trip, 'stop', edge=e.getID(), endPos=str(e.getLength() / 2), duration=str(dwell))
        metadata.append(dict(id=vid, kind=prefix, parcels=int(counts[stops].sum()), address_indices=stops,
                             stop_edges=[e.getID() for e in chosen], stops=len(stops), service_seconds=dwell_total,
                             capacity=capacity, planned_km=planned_km,
                             euclidean_km=float(np.linalg.norm(np.diff(np.vstack([d['depot'], xy[stops], d['depot']]),
                                                                       axis=0), axis=1).sum())))
    assert sorted(i for m in metadata for i in m['address_indices']) == keep.tolist()
    assert sum(m['parcels'] for m in metadata) == int(counts.sum())
    return metadata


def plan(classes, sc):
    """Hub count and radii per policy, chosen on the continuous model."""
    best, c0 = {}, None
    for n in HUB_COUNTS:
        m = ClearanceModel(sc, classes, n / AREA)
        c0 = m.truck_only()
        clear = [j for j, c in enumerate(classes) if c.clearable]
        other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
        _, a_rule = m.rule_pav()
        a_two, _ = restricted(m, [clear, other])
        a_one, _ = restricted(m, [clear + other])
        a_all = np.zeros(len(classes)); a_all[clear + other] = (min(m.L, m.lR) / m.L) ** 2
        for name, a in (('all_eligible', a_all), ('common_radius', a_one), ('two_radii', a_two), ('inverse_rule', a_rule)):
            if name == 'all_eligible' and (m.parts(a)['utilization'] > 1 + 1e-9 or m.L > m.lR + 1e-9):
                continue
            cost = m.cost(a)
            if name not in best or cost < best[name]['cost']:
                best[name] = dict(cost=cost, hubs=n, L=m.L, radii=m.L * np.sqrt(np.clip(a, 0, None)))
    out = {'truck_only': dict(hubs=0, radii=np.zeros(len(classes)), predicted=0.)}
    for name, b in best.items():
        enters = b['cost'] < c0 - 1e-12 or name == 'all_eligible'
        out[name] = dict(hubs=b['hubs'] if enters else 0, cell_km=b['L'],
                         radii=b['radii'] if enters else np.zeros(len(classes)),
                         predicted=100 * (c0 - b['cost']) / c0 if enters else 0.)
    return out


def run_policy(d, sc, classes, policy, p, workdir):
    n = p['hubs']
    root = ET.Element('routes')
    ET.SubElement(root, 'vType', id='van', vClass='delivery', length='6.5', maxSpeed='22', speedFactor='1', sigma='0')
    if n:
        H = d['hubs'][n]
        to_hub = np.linalg.norm(d['xy'][:, None, :] - H['xy'][None], axis=2)
        hub_of = to_hub.argmin(1)
        dist = to_hub[np.arange(len(hub_of)), hub_of]
        r = p['radii'][d['cls']]
        served = (dist <= r) & (r > 0) & (d['eligible'] > 0)
    else:
        hub_of, dist, served = np.zeros(len(d['xy']), dtype=int), np.zeros(len(d['xy'])), np.zeros(len(d['xy']), bool)
    air = np.where(served, d['eligible'], 0)
    ground = d['parcels'] - air
    metadata = add_trips(root, d, sc, d['options'], d['xy'], ground, 'delivery')
    per_hub = np.bincount(hub_of, weights=air, minlength=max(n, 1)).astype(int)
    if n and per_hub.sum():
        metadata += add_trips(root, d, sc, d['hubs'][n]['options'], d['hubs'][n]['xy'], per_hub, 'supply', supply=True)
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
            '--vehroute-output', str(directory / 'routes.xml'), '--error-log', str(directory / 'errors.log')]
    result = subprocess.run(args, capture_output=True, text=True, timeout=1800,
                            env={**os.environ, 'SUMO_HOME': str(sumo_home()), 'PROJ_DATA': get_data_dir()})
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    trips = {t.attrib['id']: t.attrib for t in ET.parse(directory / 'trips.xml').getroot().findall('tripinfo')}
    stop_records = [s.attrib for s in ET.parse(directory / 'stops.xml').getroot().findall('stopinfo')]
    done = Counter(s['id'] for s in stop_records)
    driven = {v.attrib['id']: v.find('route').attrib['edges'].split()
              for v in ET.parse(directory / 'routes.xml').getroot().findall('vehicle')}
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
        tours.append(dict(**m, km=km, hours=hours, kwh=kwh, route_edges=driven.get(m['id'], [])))
    # Supply arrival at each hub: the end of the supply van's stop on that hub's street.
    arrival = np.zeros(max(n, 1))
    if n:
        hub_edge = {e.getID(): k for k, opts in enumerate(d['hubs'][n]['options']) for e in opts}
        for s in stop_records:
            if s['id'].startswith('supply_'):
                k = hub_edge.get(s['lane'].rsplit('_', 1)[0])
                if k is not None:
                    arrival[k] = max(arrival[k], float(s['ended']) / 3600)
    finish_h = drone_h = drone_kwh = 0.
    drones_used = delivered = 0
    for k in range(n):
        mask = (hub_of == k) & served
        if not mask.any():
            continue
        points = np.repeat(d['xy'][mask], air[mask], axis=0)
        fleet = DroneFleet(sc, HubNetwork(d['hubs'][n]['xy'][k:k + 1], np.zeros(len(points), dtype=int)), points,
                           dt=1., seed=d['seed'] + k)
        # Base enough drones to finish within the window left after this hub's supply arrives.
        left_h = sc.hub.open_hours - arrival[k] / sc.drone.availability
        fleet.launch_fleet(fleet.size_fleet(window_h=max(left_h, .5)))
        while not fleet.finished and fleet.t < 86400:
            fleet.step()
        res = fleet.result()
        completed &= res.completed
        delivered += res.parcels_delivered
        drone_h += res.drone_busy_h; drone_kwh += res.drone_kwh; drones_used += res.drones_used
        finish_h = max(finish_h, arrival[k] + res.max_drone_busy_h)
    completed &= truck_delivered + delivered == int(d['parcels'].sum())
    range_km = float(np.max(2 * sc.zone.air_circuity * dist[served], initial=0.))
    warnings = ((directory / 'errors.log').read_text() if (directory / 'errors.log').exists() else '') + result.stderr
    anomaly = 'teleport' in warnings.lower() or 'collision' in warnings.lower()
    feasible = (completed and not anomaly and all(t['hours'] <= sc.truck.shift_hours for t in tours if t['kind'] == 'delivery')
                and finish_h <= sc.hub.open_hours * sc.drone.availability and range_km <= sc.drone.range_km)
    parcels = int(d['parcels'].sum())
    hubs_open = int(np.count_nonzero(per_hub)) if n else 0
    cost = (sc.truck.gamma() * road_h + sc.economy.p_energy * (energy + drone_kwh)
            + sc.drone.gamma() * drone_h + sc.hub.cost_per_day * hubs_open) / parcels
    return dict(city=d['city'], replicate=d['replicate'], policy=policy, hubs=n, hubs_open=hubs_open, cost=cost,
                completed=bool(completed), feasible=bool(feasible), anomaly=bool(anomaly),
                drone_parcels=int(air.sum()), truck_parcels=int(ground.sum()), served=served.tolist(),
                hub_of=hub_of.tolist(), removed_stops=int(np.count_nonzero(served & (ground == 0))),
                truck_stops=int(np.count_nonzero(ground)), delivery_tours=sum(t['kind'] == 'delivery' for t in tours),
                road_km=road_km, road_h=road_h, drone_busy_h=drone_h, drones_used=drones_used,
                drone_finish_h=finish_h, range_km=range_km,
                max_tour_h=max((t['hours'] for t in tours if t['kind'] == 'delivery'), default=0.),
                tours=[{k: t[k] for k in ('id', 'kind', 'parcels', 'stops', 'km', 'hours', 'planned_km',
                                           'euclidean_km', 'service_seconds', 'route_edges')} for t in tours])


def figure():
    """Gallery of the executed inverse-rule plans, first demand draw of each city."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from exp26_rule_and_hub_figures import DRONE, INK, TRUCK
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    data = json.loads(OUT.read_text())
    rows = {(r['city'], r['replicate'], r['policy']): r for r in data['rows']}
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.6))
    for ax, city in zip(axes.flat, CITIES):
        dist = next(x for x in data['districts'] if x['city'] == city and x['replicate'] == 0)
        row = rows[(city, 0, 'inverse_rule')]
        net = sumolib.net.readNet(str(net_path(city)))
        centre = np.array(dist['centre_xy_km'])
        R = dist['radius_km'] + .3
        lo, hi = centre - R, centre + R
        shapes = {e.getID(): np.asarray(e.getShape()) / 1000 for e in net.getEdges()}
        segs = [sh for sh in shapes.values() if ((sh > lo) & (sh < hi)).all(1).any()]
        ax.add_collection(LineCollection(segs, colors='.75', linewidths=.25, zorder=1))
        for t in row['tours']:
            if t['kind'] == 'delivery' and t['route_edges']:
                path = np.vstack([shapes[e] for e in t['route_edges']])
                ax.plot(*path.T, color='#c2378a', lw=.6, alpha=.7, zorder=2)
        hubs = np.array(dist['hubs_xy_km'][str(row['hubs'])])
        xy = np.array(dist['addresses'])
        served = np.array(row['served'])
        hub_of = np.array(row['hub_of'])
        ax.add_collection(LineCollection([[hubs[h], p] for h, p in zip(hub_of[served], xy[served])],
                                         colors=DRONE, linewidths=.25, alpha=.35, zorder=2))
        ax.scatter(*xy[served].T, s=3.5, color=DRONE, zorder=3, lw=0)
        ax.scatter(*xy[~served].T, s=3.5, color=TRUCK, zorder=3, lw=0)
        ax.add_patch(Circle(centre, dist['radius_km'], facecolor='none', edgecolor='.3', lw=.7, ls='--', zorder=4))
        ax.scatter(*hubs.T, marker='D', s=36, color=INK, edgecolor='white', zorder=5)
        ax.scatter(*dist['depot_xy_km'], marker='s', s=30, color='k', zorder=5)
        ax.set(aspect='equal', xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_color('.6')
        ax.plot([lo[0] + .15, lo[0] + 1.15], [lo[1] + .15] * 2, color='k', lw=1.5)
        ax.text(lo[0] + .65, lo[1] + .25, '1 km', ha='center', fontsize=7.5)
        sv = {p: np.mean([rows[(city, r, p)]['saving_percent'] for r in (0, 1)])
              for p in ('common_radius', 'two_radii', 'inverse_rule')}
        ax.set_title(f"{dist['name']}: {row['hubs']} hubs", fontsize=9.5)
        ax.text(.5, -.03, f"saving: common radius {sv['common_radius']:.1f}%\n"
                          f"two-radius rule {sv['two_radii']:.1f}%   "
                          f"inverse rule {sv['inverse_rule']:.1f}%", transform=ax.transAxes, ha='center', va='top',
                fontsize=7.8)
    handles = [Line2D([], [], marker='D', ls='', color=INK, label='drone hub'),
               Line2D([], [], marker='s', ls='', color='k', label='truck depot'),
               Line2D([], [], color='.3', ls='--', lw=.8, label='district (30 km$^2$)'),
               Line2D([], [], marker='o', ls='', ms=4, color=DRONE, label='address served by drone'),
               Line2D([], [], marker='o', ls='', ms=4, color=TRUCK, label='address served by truck'),
               Line2D([], [], color='#c2378a', lw=1, label='truck tour as driven in SUMO')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(.5, 0))
    fig.subplots_adjust(hspace=.25, wspace=.05, bottom=.14, top=.95, left=.02, right=.98)
    for suffix in ('pdf', 'png'):
        fig.savefig(ROOT / 'figures' / f'city_rule_hubs_gallery.{suffix}', dpi=200, bbox_inches='tight')


def table():
    """Means over the two demand draws per city, as in the manuscript table.

    'Re-priced' prices each policy's chosen hubs and radii in the model with the circuity and
    driving speed measured on the truck-only replay of the same demand draw."""
    data = json.loads(OUT.read_text())
    classes = amazon_classes()
    dists = {(x['city'], x['replicate']): x for x in data['districts']}
    for city in CITIES:
        rs = [r for r in data['rows'] if r['city'] == city]
        if not rs:
            continue
        m = lambda pol, k: np.mean([r[k] for r in rs if r['policy'] == pol])
        cal = [r['calibration'] for r in rs if r['policy'] == 'truck_only']
        repriced = []
        for r in rs:
            if r['policy'] != 'inverse_rule':
                continue
            sc = scenario(dists[(city, r['replicate'])]['linehaul_km']).vary(
                zone__circuity=r['calibration']['circuity'], truck__v=r['calibration']['speed_kmh'])
            mm = ClearanceModel(sc, classes, r['hubs'] / AREA)
            p = plan(classes, scenario(dists[(city, r['replicate'])]['linehaul_km']))['inverse_rule']
            a_ = (p['radii'] / mm.L) ** 2
            repriced.append(100 * (mm.truck_only() - mm.cost(a_)) / mm.truck_only())
        print(f"{city:12s} tau {np.mean([c['circuity'] for c in cal]):.2f} v {np.mean([c['speed_kmh'] for c in cal]):.1f} "
              + ' '.join(f"{p}:{m(p, 'saving_percent'):.2f}({m(p, 'hubs'):.0f}h)" for p in POLICIES[1:])
              + f" pred {m('inverse_rule', 'predicted_percent'):.2f} repriced {np.mean(repriced):.2f}"
              + f" feasible {all(r['feasible'] for r in rs)}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cities', nargs='+', default=CITIES)
    p.add_argument('--replicates', type=int, default=2)
    p.add_argument('--build', action='store_true')
    p.add_argument('--figure', action='store_true')
    p.add_argument('--table', action='store_true')
    args = p.parse_args()
    if args.figure:
        figure()
        return
    if args.table:
        table()
        return
    if args.build:
        for city in args.cities:
            build(city)
        return
    classes = amazon_classes()
    rows, districts = [], []
    if OUT.exists():
        old = json.loads(OUT.read_text())
        rows = [r for r in old['rows'] if r['city'] not in args.cities]
        districts = [x for x in old['districts'] if x['city'] not in args.cities]
    with tempfile.TemporaryDirectory(prefix='airfreight-city-hubs-') as tmp:
        for city in args.cities:
            for replicate in range(args.replicates):
                t0 = time.time()
                # The depot distance sets the plan, and the plan sets the hub counts to site.
                probe = make_district(city, replicate, classes, [1])
                linehaul = float(np.linalg.norm(probe['depot'] - probe['centre']))
                sc = scenario(linehaul)
                plans = plan(classes, sc)
                d = make_district(city, replicate, classes, [q['hubs'] for q in plans.values() if q['hubs']] or [1])
                base = None
                for policy in POLICIES:
                    row = run_policy(d, sc, classes, policy, plans[policy], Path(tmp))
                    if base is None:
                        base = row
                        tours = [t for t in row['tours'] if t['kind'] == 'delivery']
                        km = sum(t['km'] for t in tours)
                        drive_h = sum(t['hours'] - t['service_seconds'] / 3600 for t in tours)
                        measured = dict(circuity=km / sum(t['euclidean_km'] for t in tours), speed_kmh=km / drive_h)
                    row.update(saving_percent=100 * (base['cost'] - row['cost']) / base['cost'],
                               predicted_percent=plans[policy]['predicted'],
                               radius_by_parcels_km={int(c.parcels): float(x) for c, x in zip(classes, plans[policy]['radii'])
                                                     if c.clearable and c.parcels <= 6},
                               base_radius_km=float(max(x for c, x in zip(classes, plans[policy]['radii'])
                                                        if not c.clearable and c.eligible > 0)),
                               cell_km=plans[policy].get('cell_km', 0.), calibration=measured)
                    rows.append(row)
                    print(f"{city:12s} r{replicate} {policy:13s} hubs {row['hubs']:2d} saving {row['saving_percent']:6.2f}% "
                          f"pred {row['predicted_percent']:6.2f}% drone {row['drone_parcels']:4d} removed {row['removed_stops']:3d} "
                          f"tours {row['delivery_tours']} finish {row['drone_finish_h']:.2f} feasible {row['feasible']}", flush=True)
                districts.append(dict(city=city, name=d['name'], replicate=replicate, seed=d['seed'],
                                      centre_xy_km=d['centre'].tolist(), depot_xy_km=d['depot'].tolist(), radius_km=RADIUS,
                                      hubs_xy_km={str(k): v['xy'].tolist() for k, v in d['hubs'].items()},
                                      addresses=d['xy'].tolist(), parcels=d['parcels'].tolist(),
                                      eligible=d['eligible'].tolist(), pool_size=d['pool_size'],
                                      linehaul_km=linehaul, seconds=time.time() - t0))
                OUT.write_text(json.dumps(dict(
                    method='Each policy chooses its hub count (1-10) and radii in the continuous model for a 30 km2 '
                           'district on wider OSM/SUMO networks; Amazon LMRRC address classes; calibrated stop/parcel '
                           'times; nearest-hub service; network-distance tours executed in headless SUMO (1 s, no '
                           'background traffic); DroneFleet sorties per hub after its supply arrives.',
                    inputs=dict(area_km2=AREA, density=DENSITY, wage=WAGE, span_of_control=MU, s_T=S_T, s_p=S_P,
                                k_local=K_LOCAL, hub_counts=[min(HUB_COUNTS), max(HUB_COUNTS)]),
                    rows=rows, districts=districts), indent=1, allow_nan=False))


if __name__ == '__main__':
    main()
