"""Common radius, the two-radius rule, and the inverse rule replayed on real Amazon routes.

Each evaluation route keeps its real stops, parcels, driver order, and historical
travel times. For each metro and truck wage, every policy takes its radii and its
own best hub count from the analytical model (exp22), so nothing here is tuned on
the routes. Hubs sit on a hexagonal lattice at that density, with a random offset
and rotation; each route is repeated over five lattice draws, shared by the
policies. A stop is served when its distance to the nearest hub is within the radius
for its class. Radii at the cell edge extend to the flight limit, because a hub's
real service area has corners beyond the model's circular cell.

Cost per route, in the rates of the model:

* truck: truck hourly cost times planned service time, plus the driving rate times
  the travel time of the driver's order with cleared stops skipped. A cleared stop
  saves its whole planned time; a parcel flown from a stop that remains saves s_p.
* drone: fixed sortie cost plus K0 per km of hub distance, for each parcel flown.
* hub and restocking: the model's terms per original parcel.

Two treatments of the depot legs: 'kept' keeps the route (one van, whatever it
carries) and 'pooled' scales the legs by the parcels left, which is what the model
assumes when load sets the number of tours.

Run: .venv/bin/python experiments_v1/exp33_lmrrc_policy_replay.py   (--table prints Table amazonbaselines)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import (ZONES_FILE, classes_for, hub_counts, metro_scenario, restricted, timings,
                              zone_classes, zone_scenario)
from exp23_lmrrc_stop_value import ROUTE, SEQ, TRAVEL, local_time, path_time

OUT = ROOT / 'data/lmrrc_policy_replay.json'
WAGES = [35., 45., 65.]
POLICIES = ['common_radius', 'two_radii', 'inverse_rule', 'all_eligible', 'inverse_rule_corner']
METROS = ['Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle']
DRAWS = 5
SEED = 20261107


ZONES = {z['label']: z for z in json.loads(ZONES_FILE.read_text())['zones']}


def design(label, wage, saved):
    """Each policy's plan in one zone: hub count, lookup of reach by class, and cost rates.

    The zone (exp38) has its own classes, density, and tour constant; stop and
    parcel times are its metro's. ``saved`` holds the zone's results from exp22.
    """
    z = ZONES[label]
    metro = z['metro']
    classes = zone_classes(z, lmrrc.BASE_RULE)
    s_T, s_p = timings(metro)['calibrated']
    sc = zone_scenario(z, wage, s_T, s_p)
    clear = [j for j, c in enumerate(classes) if c.clearable]
    other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    plans = {}
    for policy in POLICIES[:3]:
        hubs = saved[policy]['hubs']
        if hubs == 0:
            plans[policy] = None
            if policy == 'inverse_rule':
                plans['inverse_rule_corner'] = None
            continue
        m = ClearanceModel(sc, classes, hubs / sc.zone.area_km2)
        lbar = min(m.L, m.lR)
        if policy == 'inverse_rule':
            rule, _ = m.rule_pav()
            reach = np.minimum(m.radii_before_cap(rule), m.lR)
            base = float(max(reach[j] for j in other))
            big = float(min(reach[j] for j in clear))
            table = {(int(round(classes[j].parcels)), int(round(classes[j].eligible))): float(reach[j])
                     for j in clear + other if classes[j].parcels <= 10}
            # Sensitivity: the corner rule of the baselines (a radius at the circular cap
            # extends to the flight limit) instead of the uncapped economic radius.
            capped = np.asarray(rule.radii_km)
            corner = np.where(capped >= lbar - 1e-6, m.lR, np.minimum(reach, m.lR))
            plans['inverse_rule_corner'] = dict(
                hubs=hubs, m=m, base=float(max(corner[j] for j in other)), big=float(min(corner[j] for j in clear)),
                table={(int(round(classes[j].parcels)), int(round(classes[j].eligible))): float(corner[j])
                       for j in clear + other if classes[j].parcels <= 10})
        else:
            _, r = restricted(m, [clear, other] if policy == 'two_radii' else [clear + other])
            r = [m.lR if x >= lbar - 1e-6 else float(x) for x in r]
            big, base = (r[0], r[1]) if policy == 'two_radii' else (r[0], r[0])
            table = {}
        plans[policy] = dict(hubs=hubs, m=m, table=table, big=big, base=base)
    # All eligible (Algorithm 4): every eligible parcel to the flight limit, with its own hub count.
    from exp36_multiclass_guidance import designs
    best = {}
    for N in hub_counts(sc.zone.area_km2):
        m = ClearanceModel(sc, classes, N / sc.zone.area_km2)
        cov, rule, base, lbar = designs(m, classes)
        for policy in ('all_eligible',):
            if m.parts(cov[policy])['utilization'] > 1 + 1e-9 or m.L > m.lR + 1e-9:
                continue        # Algorithm 4: every eligible parcel must be reachable and carried
            cost = m.cost(cov[policy])
            if policy not in best or cost < best[policy][0]:
                best[policy] = (cost, N, m, base)
    for policy, (cost, N, m, base) in best.items():
        if cost >= m.truck_only() - 1e-12 and policy != 'all_eligible':
            plans[policy] = None
            continue
        plans[policy] = dict(hubs=N, m=m, table={}, big=m.lR, base=m.lR)
    return plans


def reach_of(plan, n, k):
    out = np.zeros(len(n))
    for i, (a, b) in enumerate(zip(n, k)):
        if b > 0:
            out[i] = plan['table'].get((a, b), plan['big'] if a == b else plan['base'])
    return out


def nearest_hub(xy, rho, offset, angle):
    """Distance to the nearest hub of a rotated hexagonal lattice with `rho` hubs per km2."""
    spacing = math.sqrt(2 / rho / math.sqrt(3))
    c, s = math.cos(angle), math.sin(angle)
    p = xy @ np.array([[c, s], [-s, c]]) / spacing + offset
    row = p[:, 1] / (math.sqrt(3) / 2)
    best = np.full(len(p), np.inf)
    for j in np.floor(row).astype(int)[None, :] + np.arange(-1, 3)[:, None]:
        x = p[:, 0] - (j % 2) / 2
        d = np.hypot(x - np.round(x), p[:, 1] - j * math.sqrt(3) / 2)
        best = np.minimum(best, d)
    return best * spacing


def main():
    routes, stops, packages = lmrrc.load_tables(('evaluation',))
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    info = comp.set_index(['route_id', 'stop_id'])[['n', 'k', 'service_s']].to_dict('index')
    metro_of = routes.set_index('route_id')['metro'].to_dict()
    rows_saved = [r for r in json.loads((ROOT / 'data/lmrrc_rule.json').read_text())['rows']
                  if r['timing'] == 'calibrated' and r['rule'] == lmrrc.BASE_RULE and r.get('zoned')]
    saved = {(r['metro'], r['wage']): r for r in rows_saved}               # zoned metro results
    zone_saved = {(zr['label'], r['wage']): zr for r in rows_saved if r['metro'] == 'All' for zr in r['zones']}
    route_zone = json.loads(ZONES_FILE.read_text())['route_zone']
    plans = {(label, w): design(label, w, zone_saved[label, w]) for label in ZONES for w in WAGES}
    s_p = {m: timings(m)['calibrated'][1] for m in METROS}
    seqs, meta = json.loads(SEQ.read_text()), json.loads(ROUTE.read_text())
    rng = np.random.default_rng(SEED)
    station_of = routes.set_index('route_id')['station'].to_dict()
    date_of = routes.set_index('route_id')['date'].to_dict()
    # --station-layout: one lattice per station, in one geographic frame for all its
    # routes and days, instead of a new random lattice for every route.
    station_layout = '--station-layout' in sys.argv
    frames, layouts = {}, {}
    if station_layout:
        ll_all = comp.merge(stops[['route_id', 'stop_id', 'lat', 'lng']], on=['route_id', 'stop_id'])
        ll_all['station'] = ll_all['route_id'].map(station_of)
        frames = ll_all.groupby('station')[['lat', 'lng']].mean().to_dict('index')
        srng = np.random.default_rng(SEED + 1)
        layouts = {s: (srng.uniform(0, 1, (DRAWS, 2)), srng.uniform(0, math.pi, DRAWS)) for s in sorted(frames)}
    rows, t0 = [], time.monotonic()
    for count, (rid, mat) in enumerate(lmrrc.iter_travel_times(TRAVEL)):
        names = [s for s, _ in sorted(seqs[rid]['actual'].items(), key=lambda x: x[1])]
        station = [s for s, v in meta[rid]['stops'].items() if v['type'] == 'Station'][0]
        if names[0] != station:
            continue
        keep = [j for j, s in enumerate(names) if j == 0 or (rid, s) in info]
        names = [names[j] for j in keep]
        t = np.array([[mat[a][b] for b in names] for a in names], float)
        rec = [info[rid, s] for s in names[1:]]
        n = np.array([r['n'] for r in rec], int)
        k = np.array([r['k'] for r in rec], int)
        service = np.array([r['service_s'] for r in rec], float)
        ll = np.array([[meta[rid]['stops'][s]['lat'], meta[rid]['stops'][s]['lng']] for s in names[1:]])
        lat0, lng0 = ll.mean(axis=0)
        offsets, angles = rng.uniform(0, 1, (DRAWS, 2)), rng.uniform(0, math.pi, DRAWS)
        if station_layout:
            f = frames[station_of[rid]]
            lat0, lng0 = f['lat'], f['lng']
            offsets, angles = layouts[station_of[rid]]
        xy = np.c_[(ll[:, 1] - lng0) * 111.32 * math.cos(math.radians(lat0)), (ll[:, 0] - lat0) * 110.57]
        full = list(range(len(names)))
        drive0, local0 = path_time(t, full), local_time(t, full)
        metro = metro_of[rid]
        for wage in WAGES:
            sc = metro_scenario(metro, wage)
            truck = sc.truck
            gT, beta_h = truck.gamma(), truck.beta(sc.economy.p_energy) * truck.v
            base_cost = (gT * service.sum() + beta_h * drive0) / 3600
            row = dict(route_id=rid, metro=metro, zone=route_zone[rid], station=station_of[rid], date=date_of[rid], wage=wage,
                       parcels=int(n.sum()), stops=len(n), truck_only=base_cost)
            for policy in POLICIES:
                plan = plans[route_zone[rid], wage][policy]
                if plan is None:
                    row[policy] = dict(kept=base_cost, pooled=base_cost, flown=0., removed=0.)
                    continue
                m, reach = plan['m'], reach_of(plan, n, k)
                res = dict(kept=0., pooled=0., flown=0., removed=0.)
                for offset, angle in zip(offsets, angles):
                    dist = nearest_hub(xy, plan['m'].rho, offset, angle)
                    served = (dist <= reach) & (k > 0)
                    cleared = served & (k == n)
                    partial = served & (k < n)
                    flown = int(k[served].sum())
                    kept_stops = [0] + [j + 1 for j in np.flatnonzero(~cleared)]
                    local = local_time(t, kept_stops)
                    stem = path_time(t, kept_stops) - local if len(kept_stops) > 1 else 0.
                    left = 1 - flown / n.sum()
                    saved_s = service[cleared].sum() + np.minimum(k[partial] * s_p[metro], service[partial]).sum()
                    truck_part = gT * (service.sum() - saved_s) / 3600
                    air = m.d0 * flown + m.K0 * (k[served] * dist[served]).sum()
                    site = (m.hub + max(m.J - m.l * flown / n.sum(), 0.)) * n.sum()
                    res['kept'] += (truck_part + beta_h * (local + stem) / 3600 + air + site) / DRAWS
                    res['pooled'] += (truck_part + beta_h * (local + stem * left) / 3600 + air + site) / DRAWS
                    res['flown'] += flown / DRAWS
                    res['removed'] += int(cleared.sum()) / DRAWS
                row[policy] = res
            rows.append(row)
        if count % 500 == 0:
            print(count, round(time.monotonic() - t0), flush=True)
    zone_model = {k: {p: v[p]['saving_percent'] for p in POLICIES[:4]} for k, v in zone_saved.items()}
    summarize(rows, saved, OUT_STATION if station_layout else OUT, zone_model)


OUT_STATION = ROOT / 'data/lmrrc_policy_replay_station.json'


def summarize(rows, saved, out_path=None, saved_zone=None):
    saved_zone = saved_zone or {}
    rng = np.random.default_rng(SEED)
    out = []
    for metro in ['All'] + METROS:
        for wage in WAGES:
            r = [x for x in rows if x['wage'] == wage and (metro == 'All' or x['metro'] == metro)]
            c0 = np.array([x['truck_only'] for x in r])
            rec = dict(metro=metro, wage=wage, routes=len(r), parcels=int(sum(x['parcels'] for x in r)))
            for mode in ('kept', 'pooled'):
                rec[mode] = {p: 100 * (1 - sum(x[p][mode] for x in r) / c0.sum()) for p in POLICIES}
            for p in POLICIES:
                key = 'inverse_rule' if p == 'inverse_rule_corner' else p
                rec[p] = dict(flown_per_route=float(np.mean([x[p]['flown'] for x in r])),
                              removed_per_route=float(np.mean([x[p]['removed'] for x in r])),
                              model_percent=saved[metro, wage][key]['saving_percent'])
            # Intervals resample station-days, because routes of one station and day are related.
            days = {}
            for i, x in enumerate(r):
                days.setdefault((x['station'], x['date']), []).append(i)
            groups = list(days.values())
            for mode in ('kept', 'pooled'):
                a = np.array([x['two_radii'][mode] - x['inverse_rule'][mode] for x in r])   # > 0: rule cheaper
                ga = np.array([a[g].sum() for g in groups])
                gc = np.array([c0[g].sum() for g in groups])
                draws = [100 * ga[i].sum() / gc[i].sum() for i in rng.integers(0, len(groups), (1000, len(groups)))]
                rec[f'rule_minus_two_{mode}'] = dict(points=100 * a.sum() / c0.sum(), low=float(np.quantile(draws, .025)),
                                                     high=float(np.quantile(draws, .975)), routes_better=float((a > 1e-9).mean()),
                                                     routes_worse=float((a < -1e-9).mean()))
            out.append(rec)
            print(metro, int(wage), len(r), {m: {p[:6]: round(v, 2) for p, v in rec[m].items()} for m in ('kept', 'pooled')},
                  'rule-two', {m: (round(rec[f'rule_minus_two_{m}']['points'], 2), round(rec[f'rule_minus_two_{m}']['low'], 2),
                                   round(rec[f'rule_minus_two_{m}']['high'], 2)) for m in ('kept', 'pooled')},
                  'flown', [round(rec[p]['flown_per_route'], 1) for p in POLICIES],
                  'removed', [round(rec[p]['removed_per_route'], 1) for p in POLICIES], flush=True)
    by_zone = []
    for zone in sorted({x['zone'] for x in rows}):
        for wage in WAGES:
            r = [x for x in rows if x['wage'] == wage and x['zone'] == zone]
            c0 = sum(x['truck_only'] for x in r)
            by_zone.append(dict(zone=zone, wage=wage, routes=len(r),
                                model={p: saved_zone.get((zone, wage), {}).get(p) for p in POLICIES[:4]},
                                **{mode: {p: 100 * (1 - sum(x[p][mode] for x in r) / c0) for p in POLICIES[:4]}
                                   for mode in ('kept', 'pooled')}))
    (out_path or OUT).write_text(json.dumps(dict(draws=DRAWS, seed=SEED, wages=WAGES, station_layout=out_path == OUT_STATION,
                                                  results=out, by_zone=by_zone), indent=1))


def baseline_table(tol=.005):
    """Table amazonbaselines: case by case over the 15 metro-wage cases, the number in which
    the inverse rule costs less or more than each policy (differences within tol points are
    ties), with the largest gap each way in points of truck-only cost. No means are taken.
    Also prints the largest effect of mapping the rule's radii as the baselines do."""
    res = [r for r in json.loads(OUT.read_text())['results'] if r['metro'] != 'All']
    cols = dict(model=lambda r, p: 0. if p == 'truck_only' else r[p]['model_percent'],
                pooled=lambda r, p: 0. if p == 'truck_only' else r['pooled'][p],
                kept=lambda r, p: 0. if p == 'truck_only' else r['kept'][p])
    print('policy & ' + ' & '.join(f'{c} (wins/losses, ahead by up to, behind by up to)' for c in cols))
    for p in ('two_radii', 'truck_only', 'all_eligible', 'common_radius'):
        line = [p]
        for f in cols.values():
            d = np.array([f(r, 'inverse_rule') - f(r, p) for r in res])
            line.append(f'{int((d > tol).sum())}/{int((d < -tol).sum())}, '
                        f'{max(d.max(), 0.) + 0.:.2f}, {max(-d.min(), 0.) + 0.:.2f}')
        print(' & '.join(line))
    corner = max(abs(r[m]['inverse_rule_corner'] - r[m]['inverse_rule'])
                 for r in json.loads(OUT.read_text())['results'] for m in ('kept', 'pooled'))
    print('largest effect of the baselines\' radius mapping on the rule:', round(corner, 4), 'points')


if __name__ == '__main__':
    baseline_table() if '--table' in sys.argv else main()
