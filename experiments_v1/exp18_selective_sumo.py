"""Matched selected-policy replay on two cached OSM/SUMO street networks.

Known synthetic demand is sampled on road edges in a 2 km2 circular district.
The same addresses, depot, hub, and costs are used for all three policies. SUMO
executes complete delivery/replenishment tours with explicit parcel counts and
service dwell; DroneFleet executes finite-aircraft cycles after supply arrival.
No exogenous traffic is added. This tests street geometry and operational
execution, not measured city demand or empirical commercial performance.

Routing uses network distances. The cached networks forbid turnarounds, so an
address is a street segment that may be served from either travel direction.
Tours are built from midpoint-to-midpoint shortest-path lengths, the direction
of each stop is chosen by dynamic programming along the tour, and SUMO receives
the corresponding shortest-length edge sequence. Addresses are not placed on
motorway or trunk carriageways or their ramps.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import sumolib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import Scenario
from airfreight.city import CITY_CASES
from airfreight.energy import truck_energy_kwh
from airfreight.hubs import HubNetwork
from airfreight.routing import clarke_wright
from airfreight.selective import AddressMix, evaluate_design, optimize_fixed_density
from airfreight.sim import DroneFleet, SumoRun
from airfreight.sumonet import sumo_home
from pyproj.datadir import get_data_dir


NO_ADDRESS_TYPES = ('highway.motorway', 'highway.trunk')


def midpoint(edge):
    return np.asarray(sumolib.geomhelper.positionAtShapeOffset(edge.getShape(), edge.getLength() / 2)) / 1000


def reverse_edge(edge, component):
    """Opposite carriageway of the same street segment, if it is usable."""
    for other in edge.getToNode().getOutgoing():
        if other.getToNode() == edge.getFromNode() and other.getID() in component:
            return other
    return None


def make_district(city, replicate):
    path = ROOT / f'data/sumo/{city}_case/{city}_case.net.xml'
    net = sumolib.net.readNet(str(path))
    import networkx as nx
    graph = nx.DiGraph()
    for edge in net.getEdges():
        if not edge.allows('delivery'): continue
        graph.add_node(edge.getID())
        for target in edge.getOutgoing():
            if target.allows('delivery'):
                graph.add_edge(edge.getID(), target.getID(), w=(edge.getLength() + target.getLength()) / 2)
    component = max(nx.strongly_connected_components(graph), key=len)
    edges = [e for e in net.getEdges() if e.getID() in component and e.getLength() >= 12]
    # Parcels are not handed over on motorway/trunk carriageways or their ramps.
    addressable = [e for e in edges if not e.getType().startswith(NO_ADDRESS_TYPES)]
    mids = np.array([midpoint(e) for e in edges])
    case = next(c for c in CITY_CASES if c.key == city)
    center = np.array(net.convertLonLat2XY(case.lon, case.lat)) / 1000
    # The existing city-case center fixes the requested hub position. Restrict
    # sites to the mutually reachable street component, without using costs or
    # policy outcomes to select the hub, depot, or demand.
    hub_edge = edges[int(np.argmin(np.linalg.norm(mids - center, axis=1)))]
    hub = midpoint(hub_edge)
    depot_edge = edges[int(np.argmin(np.linalg.norm(mids - (hub + [0, -2]), axis=1)))]
    depot = midpoint(depot_edge)
    radius = math.sqrt(2 / math.pi)
    # One candidate per street segment: a two-way street contributes once.
    pool, seen = [], set()
    for e in addressable:
        if e in [hub_edge, depot_edge] or np.linalg.norm(midpoint(e) - hub) > radius:
            continue
        r = reverse_edge(e, component)
        segment = frozenset([e.getID()] + ([r.getID()] if r else []))
        if segment in seen:
            continue
        seen.add(segment)
        pool.append(e)
    if len(pool) < 100:
        raise ValueError(f'{city}: fewer than 100 reachable distinct address segments')
    seed = 231000 + 100 * ['bergen', 'phoenix'].index(city) + replicate
    rng = np.random.default_rng(seed)
    weights = np.array([e.getLength() for e in pool]); weights /= weights.sum()
    chosen = rng.choice(len(pool), 100, replace=False, p=weights)
    address_edges = [pool[i] for i in chosen]
    xy = np.array([midpoint(e) for e in address_edges])
    full = np.zeros(100, dtype=bool); full[rng.permutation(100)[:50]] = True
    d = dict(city=city, replicate=replicate, seed=seed, path=path, net=net,
        hub_edge=hub_edge, hub=hub, depot_edge=depot_edge, depot=depot,
        address_edges=address_edges, xy=xy, full=full,
        parcels=np.where(full, 1, 3), radius=radius, pool_size=len(pool))
    d['options'] = [[e] + ([r] if (r := reverse_edge(e, component)) is not None else [])
                    for e in address_edges]
    d['hub_options'] = [hub_edge] + ([r] if (r := reverse_edge(hub_edge, component)) is not None else [])
    # Midpoint-to-midpoint shortest road lengths [km] between every candidate edge.
    sources = {e.getID() for opts in d['options'] + [d['hub_options']] for e in opts} | {depot_edge.getID()}
    d['dist'] = {s: {t: v / 1000 for t, v in nx.single_source_dijkstra_path_length(graph, s, weight='w').items()}
                 for s in sources}
    return d


def _leg(d, a, b):
    return 0. if a.getID() == b.getID() else d['dist'][a.getID()][b.getID()]


def best_directions(d, options):
    """Exact choice of travel direction at each stop for a fixed visiting order."""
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
    """Clarke-Wright on symmetrized network distance, then asymmetric 2-opt."""
    allopts = [[d['depot_edge']]] + options
    n = len(allopts)
    D = np.array([[0. if a == b else min(_leg(d, x, y) for x in allopts[a] for y in allopts[b])
                   for b in range(n)] for a in range(n)])
    tours = clarke_wright(np.zeros((n - 1, 2)), np.zeros(2), capacity, D=(D + D.T) / 2, demands=demands)
    out = []
    for tour in tours:
        seq = [i + 1 for i in tour.order]
        def length(s):
            path = np.r_[0, s, 0]
            return D[path[:-1], path[1:]].sum()
        best, improved, passes = length(seq), True, 0
        while improved and passes < 20:
            improved, passes = False, passes + 1
            for i in range(len(seq) - 1):
                for j in range(i + 1, len(seq)):
                    trial = seq[:i] + seq[i:j + 1][::-1] + seq[j + 1:]
                    value = length(trial)
                    if value < best - 1e-12:
                        seq, best, improved = trial, value, True
        order = [i - 1 for i in seq]
        edges, km = best_directions(d, [options[i] for i in order])
        out.append((order, edges, km))
    return out


def scenario(d):
    return Scenario().vary(zone__area_km2=2., zone__demand_density=100.,
        zone__linehaul_km=float(np.linalg.norm(d['depot'] - d['hub'])),
        truck__wage=65., truck__parcel_time_h=15/3600,
        drone__range_km=4., drone__span_of_control=8.,
        hub__cost_per_day=20., hub__max_pads=4)


def add_routes(root, d, sc, counts, prefix, supply=False):
    xy = d['hub'][None, :] if supply else d['xy']
    options = [d['hub_options']] if supply else d['options']
    keep = np.flatnonzero(counts)
    if not len(keep):
        return []
    capacity = int(sc.hub.replenish_parcels_per_trip if supply else sc.truck.capacity)
    tours = network_tours(d, [options[i] for i in keep], counts[keep], capacity)
    metadata = []
    for index, (order, chosen, planned_km) in enumerate(tours):
        stops = [int(keep[j]) for j in order]
        edges = dict(zip(stops, chosen))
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
        for i in stops:
            # One second makes a supply arrival observable. It is explicitly
            # charged, rather than hiding an unmeasured hub-handling service.
            dwell = 1. if supply else 3600 * (sc.truck.stop_time_h + sc.truck.parcel_time_h * counts[i])
            dwell_total += dwell
            ET.SubElement(vehicle, 'stop', edge=edges[i].getID(), endPos=str(edges[i].getLength()/2), duration=str(dwell))
        # Same stop order, same direction choice: SUMO drives the planned tour.
        assert [s.attrib['edge'] for s in vehicle.findall('stop')] == [e.getID() for e in chosen]
        metadata.append(dict(id=vid, kind=prefix, parcels=int(counts[stops].sum()),
            address_indices=stops, stops=len(stops), service_seconds=dwell_total,
            capacity=capacity, planned_km=planned_km,
            euclidean_km=float(np.linalg.norm(np.diff(np.vstack([d['depot'], xy[stops], d['depot']]), axis=0),
                                              axis=1).sum()),
            stop_edges=[edges[i].getID() for i in stops]))
    assert sorted(i for m in metadata for i in m['address_indices']) == keep.tolist()
    assert sum(m['parcels'] for m in metadata) == int(counts.sum())
    assert all(m['parcels'] <= capacity for m in metadata)
    return metadata


def calibration(truck_only, sc):
    """Effective road circuity and van speed measured on the truck-only replay."""
    tours = [t for t in truck_only['tours'] if t['kind'] == 'delivery']
    km = sum(t['km'] for t in tours)
    driving_h = sum(t['hours'] - t['service_seconds'] / 3600 for t in tours)
    return dict(circuity=km / sum(t['euclidean_km'] for t in tours), speed_kmh=km / driving_h,
                network_circuity=sum(t['planned_km'] for t in tours) / sum(t['euclidean_km'] for t in tours))


POLICIES = ['truck_only', 'common', 'two_fixed', 'selective', 'all_eligible']


def run_policy(d, sc, policy, workdir, calibrated=None):
    if policy == 'truck_only':
        rf = rm = predicted = 0.
        predicted_calibrated = 0.
    else:
        plan = optimize_fixed_density(sc, AddressMix(), .5, policy=policy)
        rf, rm = plan.radius_fully_eligible_km, plan.radius_mixed_km
        predicted = plan.truck_only_cost_per_parcel - plan.cost_per_parcel
        # The same executed radii priced with inputs measured ex post on the
        # truck-only replay; this separates input error from model structure.
        predicted_calibrated = None
        if calibrated is not None:
            area = lambda r: min(1., math.pi * .5 * r ** 2)
            ex_post = evaluate_design(calibrated, AddressMix(), .5, area(rf), area(rm))
            predicted_calibrated = ex_post.truck_only_cost_per_parcel - ex_post.cost_per_parcel
    distances = np.linalg.norm(d['xy'] - d['hub'], axis=1)
    flown = (distances <= np.where(d['full'], rf, rm)) & (np.where(d['full'], rf, rm) > 0)
    air = flown.astype(int)  # Exactly one eligible parcel at every address.
    ground = d['parcels'] - air
    assert int(air.sum() + ground.sum()) == 200
    root = ET.Element('routes')
    ET.SubElement(root, 'vType', id='van', vClass='delivery', length='6.5', maxSpeed='22', speedFactor='1', sigma='0')
    metadata = add_routes(root, d, sc, ground, 'delivery')
    metadata += add_routes(root, d, sc, np.array([air.sum()]), 'supply', supply=True)
    # SUMO requires vehicles sorted by departure time.
    vehicles = list(root)[1:]
    for v in vehicles: root.remove(v)
    root.extend(sorted(vehicles, key=lambda v: float(v.attrib['depart'])))
    directory = workdir / f'{d["city"]}_{d["replicate"]}_{policy}'
    directory.mkdir()
    ET.ElementTree(root).write(directory/'routes.rou.xml', encoding='utf-8', xml_declaration=True)
    args = [SumoRun._sumo_binary('sumo'), '-n', str(d['path']), '-r', str(directory/'routes.rou.xml'),
        '--seed', str(d['seed']), '--step-length', '1', '--no-step-log', 'true',
        '--time-to-teleport', '-1', '--end', '43200', '--collision.action', 'warn',
        '--tripinfo-output', str(directory/'trips.xml'), '--stop-output', str(directory/'stops.xml'),
        '--error-log', str(directory/'errors.log')]
    result = subprocess.run(args, capture_output=True, text=True, timeout=180,
        env={**os.environ, 'SUMO_HOME': str(sumo_home()), 'PROJ_DATA': get_data_dir()})
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    trips = {t.attrib['id']: t.attrib for t in ET.parse(directory/'trips.xml').getroot().findall('tripinfo')}
    stop_records = [s.attrib for s in ET.parse(directory/'stops.xml').getroot().findall('stopinfo')]
    completed = len(trips) == len(metadata)
    completed_stops = Counter(r['id'] for r in stop_records)
    completed &= all(completed_stops[m['id']] == m['stops'] for m in metadata)
    completed &= all(abs(sum(float(r['ended']) - float(r['started']) for r in stop_records
        if r['id'] == m['id']) - m['service_seconds']) <= m['stops'] for m in metadata)
    # Count delivered parcels only after every scheduled address dwell ends.
    all_parcels = sum(m['parcels'] for m in metadata if m['kind']=='delivery' and completed_stops[m['id']]==m['stops'])
    road_h = road_km = energy = 0.
    tours = []
    for m in metadata:
        t = trips.get(m['id'])
        if t is None: continue
        km, hours = float(t['routeLength'])/1000, float(t['duration'])/3600
        driving_h = max(hours - m['service_seconds']/3600, 1e-9)
        kwh = truck_energy_kwh(sc.truck, km, km/driving_h)
        road_h += hours; road_km += km; energy += kwh
        tours.append(dict(**m, km=km, hours=hours, kwh=kwh))
    supply_end = max((float(r['ended']) for r in stop_records if r['id'].startswith('supply_')), default=0.)
    points = d['xy'][flown]
    fleet = DroneFleet(sc, HubNetwork(d['hub'][None,:], np.zeros(len(points), dtype=int)), points, dt=1., seed=d['seed'])
    fleet.launch_fleet(fleet.size_fleet())
    while not fleet.finished and fleet.t < 43200:
        fleet.step()
    drone = fleet.result()
    completed &= drone.completed and all_parcels + drone.parcels_delivered == 200
    finish_h = supply_end/3600 + drone.max_drone_busy_h if len(points) else 0.
    range_km = float(np.max(2*sc.zone.air_circuity*distances[flown], initial=0.))
    feasible = (completed and all(t['hours'] <= sc.truck.shift_hours for t in tours)
        and finish_h <= sc.hub.open_hours*sc.drone.availability
        and range_km <= sc.drone.range_km)
    cost = (sc.truck.gamma()*road_h + sc.economy.p_energy*(energy+drone.drone_kwh)
        + sc.drone.gamma()*drone.drone_busy_h + (sc.hub.cost_per_day if len(points) else 0.))/200
    # Reject any teleport/collision warning as a validation failure rather than
    # accepting an artificially short trip. Other warnings remain in the output.
    warnings = (directory/'errors.log').read_text() if (directory/'errors.log').exists() else ''
    warnings += result.stderr
    anomaly = 'teleport' in warnings.lower() or 'collision' in warnings.lower()
    feasible &= not anomaly
    return dict(city=d['city'], replicate=d['replicate'], seed=d['seed'], policy=policy,
        radius_fully_eligible_km=rf, radius_mixed_km=rm, predicted_saving=predicted,
        predicted_saving_calibrated=predicted_calibrated,
        cost=cost, completed=bool(completed), feasible=bool(feasible),
        truck_parcels=int(ground.sum()), drone_parcels=int(air.sum()),
        truck_stops=int(np.count_nonzero(ground)), removed_stops=int(np.count_nonzero(ground==0)),
        drone_count=drone.drones_used, drone_completion_h=finish_h,
        range_km=range_km, drone_kwh=drone.drone_kwh, road_km=road_km,
        supply_arrival_h=supply_end/3600, max_tour_h=max(t['hours'] for t in tours),
        tours=tours, warnings=warnings, trip_records=trips, stop_records=stop_records,
        drone_delivered=drone.parcels_delivered, truck_delivered=all_parcels,
        drone_busy_h=drone.drone_busy_h, ground_and_supply_hours=road_h,
        ground_and_supply_kwh=energy,
        sumo_version=subprocess.check_output([SumoRun._sumo_binary('sumo'), '--version'], text=True).splitlines()[0],
        depot_distance_km=sc.zone.linehaul_km, hub_xy_km=d['hub'].tolist(),
        depot_xy_km=d['depot'].tolist(), addresses=d['xy'].tolist(), fully_eligible=d['full'].tolist(),
        network_sha256=hashlib.sha256(d['path'].read_bytes()).hexdigest())


def audit_saved_results():
    """Recompute claims and verify raw stop/trip conservation and cost totals."""
    data = json.loads((ROOT/'data/selective_sumo.json').read_text())
    groups = {}
    for row in data['rows']:
        groups.setdefault((row['city'], row['replicate']), {})[row['policy']] = row
        assert row['truck_delivered'] + row['drone_delivered'] == 200
        assert row['drone_delivered'] == row['drone_parcels']
        assert row['truck_delivered'] == row['truck_parcels']
        assert row['completed'] and row['feasible']
        for tour in row['tours']:
            stops = [r for r in row['stop_records'] if r['id'] == tour['id']]
            assert len(stops) == tour['stops']
            assert tour['id'] in row['trip_records']
            assert tour['parcels'] <= tour['capacity']
            assert abs(sum(float(r['ended']) - float(r['started']) for r in stops)
                       - tour['service_seconds']) <= len(stops)
        reconstructed = ((65+6)*row['ground_and_supply_hours']
            + .15*(row['ground_and_supply_kwh']+row['drone_kwh'])
            + ((30/8+4.5)/.85)*row['drone_busy_h']
            + (20 if row['drone_parcels'] else 0))/200
        assert abs(row['cost']-reconstructed) < 1e-10
    for rows in groups.values():
        for row in rows.values():
            assert row['addresses'] == rows['truck_only']['addresses']
            assert row['fully_eligible'] == rows['truck_only']['fully_eligible']
            assert abs(row['saving']-(rows['truck_only']['cost']-row['cost'])) < 1e-10
        assert rows['common']['removed_stops'] == rows['selective']['removed_stops'] == 50
        assert rows['common']['drone_parcels'] == 100 and rows['selective']['drone_parcels'] == 50
        assert rows['selective']['cost'] < rows['common']['cost']
    print(f'SUMO audit: all {len(data["rows"])} complete tours/flight runs, address identity, stop dwell, parcel conservation, and total costs verified.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-saved', action='store_true')
    p.add_argument('--replicates',type=int,default=2)
    p.add_argument('--cities',nargs='+',default=['bergen','phoenix'])
    args=p.parse_args()
    if args.audit_saved:
        audit_saved_results(); return
    rows=[]
    with tempfile.TemporaryDirectory(prefix='airfreight-selective-sumo-') as tmp:
        for city in args.cities:
            for replicate in range(args.replicates):
                d=make_district(city,replicate);sc=scenario(d)
                baseline=calibrated=None
                # Inverse rule ('selective'), common radius (Algorithm 3), the two-radius
                # rule (Algorithm 2) and all eligible (every eligible parcel in the cell).
                for policy in POLICIES:
                    row=run_policy(d,sc,policy,Path(tmp),calibrated)
                    if baseline is None:
                        baseline=row['cost']
                        measured=calibration(row,sc)
                        calibrated=sc.vary(zone__circuity=measured['circuity'],truck__v=measured['speed_kmh'])
                    row.update(saving=baseline-row['cost'],saving_percent=100*(baseline-row['cost'])/baseline,
                               calibration=measured)
                    rows.append(row)
                    print(json.dumps({k:row[k] for k in ['city','replicate','policy','cost','saving_percent','completed','feasible','drone_parcels','max_tour_h']}),flush=True)
    summary=dict(runs=len(rows),districts=len(rows)//len(POLICIES),completed=sum(r['completed'] for r in rows),feasible=sum(r['feasible'] for r in rows),
        policies={p:dict(mean_saving_percent=float(np.mean([r['saving_percent'] for r in rows if r['policy']==p])),
        min_saving_percent=min(r['saving_percent'] for r in rows if r['policy']==p),max_saving_percent=max(r['saving_percent'] for r in rows if r['policy']==p),
        mean_saving=float(np.mean([r['saving'] for r in rows if r['policy']==p])),
        mean_predicted_saving=float(np.mean([r['predicted_saving'] for r in rows if r['policy']==p])),
        mean_predicted_saving_calibrated=float(np.mean([r['predicted_saving_calibrated'] for r in rows if r['policy']==p])),
        mean_absolute_saving_error=float(np.mean([abs(r['predicted_saving']-r['saving']) for r in rows if r['policy']==p])),
        mean_absolute_saving_error_calibrated=float(np.mean([abs(r['predicted_saving_calibrated']-r['saving']) for r in rows if r['policy']==p]))) for p in POLICIES[1:]},
        calibration={f"{r['city']}_{r['replicate']}":r['calibration'] for r in rows if r['policy']=='truck_only'})
    out=dict(method='Synthetic, known street-address demand on cached OSM networks; headless SUMO 1 s, no background traffic; complete explicit-demand delivery and supply tours built on network shortest-path distances with either-direction stops; finite DroneFleet after replenishment; productive-time costs.',
        fixed_inputs=dict(area_km2=2,addresses=100,parcels=200,fully_eligible_addresses=50,truck_wage=65,parcel_seconds=15,supervision=8,hubs=1,hub_daily_cost=20,pads=4),
        summary=summary,rows=rows)
    (ROOT/'data/selective_sumo.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
