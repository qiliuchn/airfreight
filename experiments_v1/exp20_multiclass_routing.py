"""Multi-class finite-routing evaluation of the inverse parcel-count rule.

One central hub serves a circular 10 km2 catchment (cell radius 1.78 km), so
the rule's radii for two- to four-parcel addresses fall inside the cell. Six
known address classes: one to four parcels that can all fly (clearable), and
two or four parcels of which one can fly (mixed). Policies are evaluated on the
same addresses, depot, and costs with the exp15 routing evaluator
(Clarke-Wright truck tours split at the shift limit, separately routed
replenishment):

* truck-only;
* best common radius on an eight-value grid;
* best two-radius policy on an 8x8 grid (all clearable classes share a radius,
  all mixed classes share another);
* analytical inverse rule (Algorithm 1, airfreight.clearance, one radius per class);
* analytical common radius (Algorithm 3) and two-radius rule (Algorithm 2), chosen
  in the same continuous model;
* all eligible: every eligible parcel to the coverage bound (never declines);
* routed per-class benchmark: coordinate search on the grid over the four
  clearable radii and one mixed radius, from several starts.

Run: .venv/bin/python experiments_v1/exp20_multiclass_routing.py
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
from airfreight.planner import _restricted
from experiments_v1.exp15_selective_coverage import Demand, RoutedDistrict, scenario_for
from experiments_v1 import exp19_parcel_count_rule as exp19

CLASSES = [AddressClass(.30, 1, 1), AddressClass(.15, 2, 2), AddressClass(.08, 3, 3),
           AddressClass(.05, 4, 4), AddressClass(.22, 2, 1), AddressClass(.20, 4, 1)]
CLEAR = [0, 1, 2, 3]
MIXED = [4, 5]
WAGES = [45., 55., 65.]
SUPERVISION = [8., 16.]
SECONDS = 15.
STOP_SECONDS = 90.
TAG = ''
PADS = 8
AREA = 10.
GRID_POINTS = 8


def draw(replicate, area=AREA, density=100.):
    radius = math.sqrt(area / math.pi)
    sigma = sum(c.share * c.parcels for c in CLASSES)
    n_addr = int(round(density * area / sigma))
    counts = [int(round(n_addr * c.share)) for c in CLASSES]
    rng = np.random.default_rng(np.random.SeedSequence(0x20C1A5, spawn_key=(replicate,)).generate_state(1)[0])
    labels = np.repeat(np.arange(len(CLASSES)), counts)
    dist = radius * np.sqrt(rng.random(len(labels)))
    ang = rng.uniform(0, 2 * math.pi, len(labels))
    xy = dist[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
    parcels = np.array([CLASSES[j].parcels for j in labels])
    eligible = np.array([CLASSES[j].eligible for j in labels])
    d = Demand(xy, parcels, eligible == parcels, eligible, np.zeros((1, 2)), np.zeros(len(labels), dtype=int),
               dist, np.array([0., -4.]), radius, area, replicate)
    return d, labels


def expand(clear_radii, mixed_radius):
    r = np.zeros(len(CLASSES))
    r[CLEAR] = clear_radii
    r[MIXED] = mixed_radius
    return list(r)


def run(replicates=4):
    exp19.SECONDS = SECONDS
    rows, t0 = [], time.monotonic()
    for rep in range(replicates):
        d, labels = draw(rep)
        district = RoutedDistrict(d, scenario_for(d, 45., 8., SECONDS).vary(hub__max_pads=PADS,
                                truck__stop_time_h=STOP_SECONDS / 3600))
        rho = 1 / d.area
        for mu in SUPERVISION:
            for wage in WAGES:
                sc = scenario_for(d, wage, mu, SECONDS).vary(hub__max_pads=PADS, truck__stop_time_h=STOP_SECONDS / 3600)
                model = ClearanceModel(sc, CLASSES, rho)
                lbar = min(model.L, model.lR)
                grid = list(np.linspace(0., lbar, GRID_POINTS))
                cache = {}

                def ev(r):
                    key = tuple(np.round(r, 9))
                    if key not in cache:
                        cache[key] = exp19.evaluate(district, labels, sc, r)
                    return cache[key]

                def best(cands):
                    feas = [c for c in cands if ev(c)['feasible']]
                    return min(feas, key=lambda c: ev(c)['cost'])

                base = ev([0.] * len(CLASSES))
                common = best([[g] * len(CLASSES) for g in grid])
                two = best([expand([f] * 4, m) for f in grid for m in grid])
                c0 = model.truck_only()

                def entered(radii):
                    """Analytical policies decline entry when the model finds no saving."""
                    a = (np.asarray(radii) / model.L) ** 2
                    return list(radii) if model.cost(a) < c0 - 1e-12 else [0.] * len(CLASSES)

                rule = model.rule_pav()[0]
                rule_r = entered(list(rule.radii_km))
                _, r_two = _restricted(model, [CLEAR, MIXED])
                two_analytic = entered(expand([r_two[0]] * 4, r_two[1]))
                _, r_one = _restricted(model, [CLEAR + MIXED])
                common_analytic = entered([r_one[0]] * len(CLASSES))
                all_eligible = [lbar] * len(CLASSES)

                def snap(x):
                    return grid[int(np.argmin(np.abs(np.asarray(grid) - x)))]

                rule_start = list(rule.radii_km)
                starts = [[common[0]] * 4 + [common[4]], [two[0]] * 4 + [two[4]],
                          [snap(rule_start[j]) for j in CLEAR] + [snap(rule_start[MIXED[0]])]]
                bench = None
                for s in starts:
                    cur = list(s)
                    improved = True
                    while improved:
                        improved = False
                        for k in range(5):
                            cand = [cur[:k] + [g] + cur[k + 1:] for g in grid]
                            trial = best([expand(c[:4], c[4]) for c in cand])
                            trial_short = [trial[j] for j in CLEAR] + [trial[MIXED[0]]]
                            if ev(trial)['cost'] < ev(expand(cur[:4], cur[4]))['cost'] - 1e-12:
                                cur, improved = trial_short, True
                    if bench is None or ev(expand(cur[:4], cur[4]))['cost'] < ev(expand(bench[:4], bench[4]))['cost']:
                        bench = cur
                policies = dict(truck_only=[0.] * len(CLASSES), grid_common=common, grid_two_radius=two,
                                analytic_common=common_analytic, analytic_two_radius=two_analytic,
                                analytic_inverse_rule=rule_r, all_eligible=all_eligible,
                                routed_per_class=expand(bench[:4], bench[4]))
                for name, r in policies.items():
                    res = ev(r)
                    pred = None
                    if name.startswith('analytic') or name == 'all_eligible':
                        pred = 100 * (c0 - model.cost((np.asarray(r) / model.L) ** 2)) / c0
                    rows.append(dict(replicate=rep, wage=wage, supervision=mu, policy=name,
                                     radii=[float(x) for x in r],
                                     saving_percent=100 * (base['cost'] - res['cost']) / base['cost'],
                                     predicted_saving_percent=pred, **res))
                print(json.dumps({'rep': rep, 'mu': mu, 'wage': wage, 'elapsed_s': round(time.monotonic() - t0),
                                  **{k: round(rows[-len(policies) + i]['saving_percent'], 2) for i, k in enumerate(policies)}}),
                      flush=True)
    return rows


def summarize(rows):
    ctx = {}
    for r in rows:
        ctx.setdefault((r['replicate'], r['wage'], r['supervision']), {})[r['policy']] = r
    pol = sorted(set(r['policy'] for r in rows))
    out = {p: dict(mean_saving_percent=float(np.mean([v[p]['saving_percent'] for v in ctx.values()])),
                   mean_flown=float(np.mean([v[p]['flown'] for v in ctx.values()])),
                   mean_stops_removed=float(np.mean([v[p]['stops_removed'] for v in ctx.values()])),
                   infeasible=sum(not v[p]['feasible'] for v in ctx.values())) for p in pol}
    diff = lambda a, b: [v[a]['saving_percent'] - v[b]['saving_percent'] for v in ctx.values()]
    for a, b in [('analytic_inverse_rule', 'analytic_two_radius'), ('analytic_inverse_rule', 'analytic_common'),
                 ('analytic_inverse_rule', 'all_eligible'), ('analytic_inverse_rule', 'grid_common'),
                 ('analytic_inverse_rule', 'grid_two_radius'),
                 ('routed_per_class', 'grid_two_radius'), ('routed_per_class', 'analytic_inverse_rule'),
                 ('grid_two_radius', 'grid_common')]:
        x = diff(a, b)
        out[f'{a}_minus_{b}_pp'] = dict(mean=float(np.mean(x)), min=float(min(x)), max=float(max(x)),
                                         positive=sum(v > 1e-9 for v in x))
    out['benchmark_nonincreasing_in_parcels'] = sum(
        all(v['routed_per_class']['radii'][j] >= v['routed_per_class']['radii'][j + 1] - 1e-9 for j in range(3))
        and min(v['routed_per_class']['radii'][:4]) >= v['routed_per_class']['radii'][4] - 1e-9 for v in ctx.values())
    out['rule_mean_abs_prediction_error_pp'] = float(np.mean(
        [abs(v['analytic_inverse_rule']['predicted_saving_percent'] - v['analytic_inverse_rule']['saving_percent'])
         for v in ctx.values()]))
    out['contexts'] = len(ctx)
    out['max_utilization'] = max(r['utilization'] for r in rows)
    out['max_truck_tours'] = max(r['tours'] for r in rows)
    return out


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrated', action='store_true',
                        help='LMRRC planned times: 44 s per stop, 42 s per parcel (notes/47)')
    args = parser.parse_args()
    if args.calibrated:
        STOP_SECONDS, SECONDS, TAG = 44., 42., '_calibrated'
    rows = run()
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    (ROOT / f'data/multiclass_routing{TAG}.json').write_text(json.dumps(dict(
        classes=[c.__dict__ for c in CLASSES], wages=WAGES, supervision=SUPERVISION, parcel_seconds=SECONDS, stop_seconds=STOP_SECONDS,
        pads=PADS, area_km2=AREA, grid_points=GRID_POINTS, summary=summary, rows=rows), indent=1))
