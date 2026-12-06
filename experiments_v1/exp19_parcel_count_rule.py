"""Finite-routing test of the inverse parcel-count rule.

Addresses belong to four known classes: one, two, or three parcels that can all
fly (clearable), or three parcels of which one can fly (mixed). Policies are
evaluated on identical demand, hubs, depot, and costs with the exp15 routing
evaluator (Clarke-Wright truck tours, separately routed replenishment):

* truck-only;
* best common radius on a six-value grid;
* best two-radius policy on a 6x6 grid (all clearable classes share one radius);
* analytical inverse-rule radii (one per class) from airfreight.clearance;
* analytical two-radius design from airfreight.selective (mean clearable size);
* a routed per-class benchmark: coordinate search on the six-value grid for
  each class, started from both grid optima and the rule.

Run: .venv/bin/python experiments_v1/exp19_parcel_count_rule.py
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
from airfreight.clearance import AddressClass, ClearanceModel
from airfreight.selective import AddressMix, optimize_fixed_density
from experiments_v1.exp15_selective_coverage import Demand, RoutedDistrict, scenario_for

CLASSES = [AddressClass(.30, 1, 1), AddressClass(.20, 2, 2), AddressClass(.10, 3, 3), AddressClass(.40, 3, 1)]
WAGES = [45., 65., 85.]
SECONDS = 15.
PADS = 4


def draw(replicate, area=8., density=100., hubs_per_side=2):
    n_hubs = hubs_per_side ** 2
    radius = math.sqrt(area / (math.pi * n_hubs))
    axis = (np.arange(hubs_per_side) - (hubs_per_side - 1) / 2) * 2 * radius
    hubs = np.array([(x, y) for y in axis for x in axis])
    sigma = sum(c.share * c.parcels for c in CLASSES)
    per_hub = int(round(density * area / n_hubs / sigma / 10)) * 10
    counts = [int(round(per_hub * c.share)) for c in CLASSES]
    rng = np.random.default_rng(np.random.SeedSequence(0x19C1EA, spawn_key=(replicate,)).generate_state(1)[0])
    labels = np.tile(np.repeat(np.arange(len(CLASSES)), counts), n_hubs)
    hub_of = np.repeat(np.arange(n_hubs), sum(counts))
    dist = radius * np.sqrt(rng.random(len(labels)))
    ang = rng.uniform(0, 2 * math.pi, len(labels))
    xy = hubs[hub_of] + dist[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
    parcels = np.array([CLASSES[j].parcels for j in labels])
    eligible = np.array([CLASSES[j].eligible for j in labels])
    full = eligible == parcels
    d = Demand(xy, parcels, full, eligible, hubs, hub_of, dist, np.array([0., -4.]), radius, area, replicate)
    return d, labels


def evaluate(district, labels, sc, radii):
    d = district.demand
    r = np.asarray(radii)[labels]
    air = d.eligible * ((r > 0) & (d.radial_distance <= r + 1e-12))
    residual = d.parcels - air
    ground = district.route(residual, SECONDS)
    cost = ground.distance_km * sc.truck.beta(sc.economy.p_energy)
    cost += sc.truck.gamma() * (ground.n_stops * sc.truck.stop_time_h + ground.n_parcels * SECONDS / 3600)
    n_air = int(air.sum())
    out = dict(flown=n_air, stops_removed=int(np.sum(residual == 0)), tours=ground.n_tours)
    if n_air:
        km = 2 * sc.zone.air_circuity * d.radial_distance * air
        hours = np.bincount(d.hub_for_stop, weights=air * sc.drone.sortie_fixed_h + km / sc.drone.v, minlength=len(d.hubs))
        util = float(hours.max() / (sc.hub.max_pads * sc.hub.open_hours * sc.drone.availability))
        rng_ok = float(np.max(km / np.maximum(air, 1))) <= sc.drone.range_km + 1e-10
        cost += n_air * (sc.drone.gamma() * sc.drone.sortie_fixed_h + sc.economy.p_energy * sc.drone.sortie_fixed_kwh)
        cost += float(km.sum()) * sc.drone.beta(sc.economy.p_energy)
        demand = np.bincount(d.hub_for_stop, weights=air, minlength=len(d.hubs)).astype(int)
        # A hub needing more than one load receives full loads directly; only
        # the remainders are routed jointly.
        load = int(sc.hub.replenish_parcels_per_trip)
        full_trips = demand // load
        direct_km = float(np.sum(full_trips * 2 * sc.zone.circuity * np.linalg.norm(d.hubs - d.depot, axis=1)))
        supply = district.route(demand - full_trips * load, 0., replenishment=True)
        cost += (supply.distance_km + direct_km) * sc.truck.beta(sc.economy.p_energy) + len(d.hubs) * sc.hub.cost_per_day
        out.update(feasible=bool(util <= 1 + 1e-10 and rng_ok), utilization=util)
    else:
        out.update(feasible=True, utilization=0.)
    out['cost'] = cost / d.n_parcels
    return out


def run():
    rows, t0 = [], time.monotonic()
    for rep in range(4):
        d, labels = draw(rep)
        sc_ref = scenario_for(d, 45., 8., SECONDS).vary(hub__max_pads=PADS)
        district = RoutedDistrict(d, sc_ref)
        rho = len(d.hubs) / d.area
        grid = np.linspace(0, 1, 6) * d.cell_radius
        for wage in WAGES:
            sc = scenario_for(d, wage, 8., SECONDS).vary(hub__max_pads=PADS)
            cache = {}
            def ev(r):
                key = tuple(np.round(r, 12))
                if key not in cache:
                    cache[key] = evaluate(district, labels, sc, r)
                return cache[key]
            def best(cands):
                feas = [c for c in cands if ev(c)['feasible']]
                return min(feas, key=lambda c: ev(c)['cost'])
            base = ev([0.] * 4)
            common = best([[g] * 4 for g in grid])
            two = best([[f, f, f, m] for f in grid for m in grid])
            model = ClearanceModel(sc, CLASSES, rho)
            rule_r = model.rule_pav()[0].radii_km
            clear = [c for c in CLASSES if c.clearable]
            mix = AddressMix(fraction_fully_eligible=sum(c.share for c in clear),
                             fully_eligible_parcels=sum(c.share * c.parcels for c in clear) / sum(c.share for c in clear),
                             mixed_parcels=3., mixed_eligible_parcels=1.)
            sel = optimize_fixed_density(sc, mix, rho)
            two_analytic = [sel.radius_fully_eligible_km] * 3 + [sel.radius_mixed_km]
            # routed per-class benchmark: coordinate search on the grid
            starts = [list(common), list(two), [grid[int(np.argmin(np.abs(grid - x)))] for x in rule_r]]
            bench = None
            for s in starts:
                cur = list(s)
                improved = True
                while improved:
                    improved = False
                    for j in range(4):
                        trial = best([cur[:j] + [g] + cur[j + 1:] for g in grid])
                        if ev(trial)['cost'] < ev(cur)['cost'] - 1e-12:
                            cur, improved = trial, True
                if bench is None or ev(cur)['cost'] < ev(bench)['cost']:
                    bench = cur
            policies = dict(truck_only=[0.] * 4, grid_common=common, grid_two_radius=two,
                            analytic_two_radius=two_analytic, analytic_inverse_rule=list(rule_r),
                            routed_per_class=bench)
            for name, r in policies.items():
                res = ev(r)
                rows.append(dict(replicate=rep, wage=wage, policy=name, radii=[float(x) for x in r],
                                 saving_percent=100 * (base['cost'] - res['cost']) / base['cost'],
                                 predicted_saving_percent=(100 * (model.truck_only() - model.cost((np.asarray(r) / model.L) ** 2)) / model.truck_only()
                                                           if name.startswith('analytic') else None),
                                 **res))
            print(json.dumps({'rep': rep, 'wage': wage, 'elapsed_s': round(time.monotonic() - t0),
                              **{k: round(rows[-6 + i]['saving_percent'], 2) for i, k in enumerate(policies)}}), flush=True)
    return rows


def summarize(rows):
    pol = sorted(set(r['policy'] for r in rows))
    ctx = {}
    for r in rows:
        ctx.setdefault((r['replicate'], r['wage']), {})[r['policy']] = r
    s = {p: dict(mean_saving_percent=float(np.mean([r['saving_percent'] for r in rows if r['policy'] == p])),
                 infeasible=sum(not r['feasible'] for r in rows if r['policy'] == p)) for p in pol}
    s['inverse_rule_minus_two_radius_analytic_pp'] = float(np.mean([v['analytic_inverse_rule']['saving_percent'] - v['analytic_two_radius']['saving_percent'] for v in ctx.values()]))
    s['per_class_benchmark_minus_two_radius_grid_pp'] = float(np.mean([v['routed_per_class']['saving_percent'] - v['grid_two_radius']['saving_percent'] for v in ctx.values()]))
    s['inverse_rule_gap_to_benchmark_pp'] = float(np.mean([v['routed_per_class']['saving_percent'] - v['analytic_inverse_rule']['saving_percent'] for v in ctx.values()]))
    s['benchmark_radii_nonincreasing_in_parcels'] = sum(v['routed_per_class']['radii'][0] >= v['routed_per_class']['radii'][1] >= v['routed_per_class']['radii'][2] >= v['routed_per_class']['radii'][3] for v in ctx.values())
    s['contexts'] = len(ctx)
    return s


if __name__ == '__main__':
    rows = run()
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    (ROOT / 'data/parcel_count_rule.json').write_text(json.dumps(dict(classes=[c.__dict__ for c in CLASSES], wages=WAGES,
        parcel_seconds=SECONDS, pads=PADS, summary=summary, rows=rows), indent=1))
