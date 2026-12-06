"""Two-class radius comparison on the first single-hub layout from experiment 20.

Run from the project root with .venv/bin/python -m experiments_v1.exp42_single_hub_two_class.
Each candidate is evaluated on the same addresses with the multi-class tour evaluator.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from airfreight.clearance import AddressClass, ClearanceModel
from airfreight.planner import _restricted
from experiments_v1 import exp19_parcel_count_rule as routing
from experiments_v1 import exp20_multiclass_routing as single_hub
from experiments_v1.exp15_selective_coverage import GRID_LEVELS, RoutedDistrict, scenario_for

ROOT = Path(__file__).resolve().parents[1]
WAGE = 65.
SUPERVISION = 8.


def setup():
    original, _ = single_hub.draw(0)
    # The original generator draws positions independently of address index.
    labels = (np.arange(len(original.xy)) >= len(original.xy) // 2).astype(int)
    demand = replace(original, parcels=1 + 2 * labels, eligible=np.ones_like(labels),
                     fully_eligible=labels == 0)
    scenario = scenario_for(demand, WAGE, SUPERVISION, single_hub.SECONDS).vary(
        hub__max_drones=single_hub.PADS, truck__stop_time_h=single_hub.STOP_SECONDS / 3600)
    classes = [AddressClass(float(np.mean(labels == i)), n, 1) for i, n in enumerate([1, 3])]
    model = ClearanceModel(scenario, classes, 1 / demand.area)
    district = RoutedDistrict(demand, scenario)
    grid = np.linspace(0., min(model.lR, model.L), GRID_LEVELS)
    # The shared tour evaluator takes parcel handling time from this module setting.
    routing.SECONDS = single_hub.SECONDS
    return district, labels, model, grid


def candidate_row(clear_index):
    district, labels, model, grid = setup()
    return [dict(clear_index=clear_index, mixed_index=j, **routing.evaluate(
        district, labels, model.sc, [grid[clear_index], radius])) for j, radius in enumerate(grid)]


def run():
    district, labels, model, grid = setup()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(candidate_row, range(len(grid))) for row in batch]
    baseline = rows[0]['cost']

    def saving(cost):
        return 100 * (baseline - cost) / baseline

    for row in rows:
        row['saving_percent'] = saving(row['cost'])
    feasible = [row for row in rows if row['feasible']]
    common = [row for row in feasible if row['clear_index'] == row['mixed_index']]
    benchmarks = dict(best_separate=min(feasible, key=lambda r: r['cost']),
                      best_common=min(common, key=lambda r: r['cost']))

    def score(radii):
        radii = np.asarray(radii)
        if model.cost((radii / model.L) ** 2) >= model.truck_only():
            radii = np.zeros(2)
        result = routing.evaluate(district, labels, model.sc, radii)
        return dict(radii_km=radii.tolist(), saving_percent=saving(result['cost']), **result)

    _, common_radii = _restricted(model, [[0, 1]])
    _, two_radii = _restricted(model, [[0], [1]])
    policies = dict(inverse=score(model.rule_pav()[0].radii_km),
                    two_radius=score(two_radii), common=score(common_radii * 2))
    demand = district.demand
    return dict(layout='experiments_v1.exp20_multiclass_routing.draw(0)', area_km2=demand.area,
                cell_radius_km=model.L, flight_radius_km=model.lR, class_counts=np.bincount(labels).tolist(),
                parcels=demand.n_parcels, parcel_density=demand.n_parcels/demand.area, wage=WAGE,
                drones_per_operator=SUPERVISION, fleet_limit=model.sc.hub.max_drones,
                stop_seconds=single_hub.STOP_SECONDS, parcel_seconds=single_hub.SECONDS,
                radii_km=grid.tolist(), rows=rows, benchmarks=benchmarks, analytical_policies=policies)


if __name__ == '__main__':
    results = run()
    path = ROOT / 'data' / 'single_hub_two_class_surface.json'
    path.write_text(json.dumps(results, indent=1, allow_nan=False) + '\n')
    print(json.dumps({name: results[name] for name in ['benchmarks', 'analytical_policies']}, indent=2))
