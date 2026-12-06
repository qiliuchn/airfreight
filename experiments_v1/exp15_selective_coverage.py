"""Matched finite-routing test of common and address-specific drone coverage.

The deterministic planner knows the address classes. Sampling only creates finite
synthetic districts for replication; no decision is made under demand uncertainty.
A square district of 8 km2 is split into four square quadrants, each served by a fixed
hub at its centre. A radius at the model's cell bound (full coverage) serves the whole
quadrant, out to its corners; shorter radii are applied as they are. Both coverage policies
use the same addresses, depot, vehicles, hub charges and route heuristic. All truck
and replenishment distances include their actual depot stems; no analytical travel
formula enters the routed costs. An independent discrete radius grid provides a
matched structural comparison alongside evaluation of analytically chosen radii.

Run: MPLCONFIGDIR=/private/tmp/airfreight-mpl .venv/bin/python \
    experiments_v1/exp15_selective_coverage.py --replicates 4
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import Scenario
from airfreight.routing import clarke_wright


@dataclass
class Demand:
    xy: np.ndarray
    parcels: np.ndarray
    fully_eligible: np.ndarray
    eligible: np.ndarray
    hubs: np.ndarray
    hub_for_stop: np.ndarray
    radial_distance: np.ndarray
    depot: np.ndarray
    cell_radius: float
    area: float
    seed: int
    quadrant_corner: float = 0.
    """Distance from a hub to its quadrant's corners; 0 for circular catchments."""

    def effective_radius(self, radius: float) -> float:
        """A radius at the model's cell bound (full coverage) serves the whole quadrant."""
        if self.quadrant_corner > 0 and radius >= self.cell_radius * (1 - 1e-9):
            return self.quadrant_corner + 1e-9
        return radius

    @property
    def n_parcels(self):
        return int(self.parcels.sum())


@dataclass(frozen=True)
class RouteStats:
    distance_km: float
    n_stops: int
    n_parcels: int
    n_tours: int
    max_tour_h: float
    max_load: int


def demand_draw(fraction_full: float, replicate: int, area=8., density=100., hubs_per_side=2,
                layout='square'):
    """Fix class counts at every hub, then draw independent uniform positions in its cell.

    ``square`` (the main experiment): the district is a square of ``area`` and each hub
    sits at the centre of its square quadrant. ``circle`` (exp17): disjoint circular
    catchments of the model's cell radius. ``cell_radius`` is the model's equal-area
    cell radius sqrt(area/(pi N)) in both layouts.
    """
    n_hubs = hubs_per_side ** 2
    radius = math.sqrt(area / (math.pi * n_hubs))
    side = math.sqrt(area) / hubs_per_side if layout == 'square' else 2 * radius
    axis = (np.arange(hubs_per_side) - (hubs_per_side - 1) / 2) * side
    hub_xy = np.array([(x, y) for y in axis for x in axis])
    sigma = fraction_full + 3 * (1 - fraction_full)
    n_per_hub = int(round(density * area / n_hubs / sigma / 4)) * 4
    n_full = int(round(n_per_hub * fraction_full))
    seed = int(np.random.SeedSequence(0x5E1EC7, spawn_key=(int(100 * fraction_full), replicate,
                       hubs_per_side)).generate_state(1)[0])
    rng = np.random.default_rng(seed)
    n_stops = n_per_hub * n_hubs
    labels = np.tile(np.r_[np.ones(n_full, dtype=bool), np.zeros(n_per_hub - n_full, dtype=bool)], n_hubs)
    assignments = np.repeat(np.arange(n_hubs), n_per_hub)
    if layout == 'square':
        offset = (rng.random((n_stops, 2)) - .5) * side
        distances = np.linalg.norm(offset, axis=1)
    else:
        distances = radius * np.sqrt(rng.random(n_stops))
        angle = rng.uniform(0, 2 * math.pi, n_stops)
        offset = distances[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    xy = hub_xy[assignments] + offset
    parcels = np.where(labels, 1, 3).astype(int)
    return Demand(xy, parcels, labels, np.ones(n_stops, dtype=int), hub_xy,
                  assignments, distances, np.array([0., -4.]), radius, area, seed,
                  quadrant_corner=side / math.sqrt(2) if layout == 'square' else 0.)


class RoutedDistrict:
    """Cache deterministic routes, while evaluating all economic cases separately."""
    def __init__(self, demand: Demand, scenario: Scenario):
        self.demand, self.scenario = demand, scenario
        self.orders_cache = {}
        self.stats_cache = {}
        self.route_calls = 0

    def route(self, residual, parcel_seconds: float, replenishment=False):
        sc, draw = self.scenario, self.demand
        capacity = int(sc.hub.replenish_parcels_per_trip if replenishment else sc.truck.capacity)
        key = (replenishment, np.asarray(residual, dtype=np.int32).tobytes())
        stat_key = (key, parcel_seconds)
        if stat_key in self.stats_cache:
            return self.stats_cache[stat_key]
        indices = np.flatnonzero(residual)
        xy = (draw.hubs if replenishment else draw.xy)[indices]
        counts = np.asarray(residual, dtype=int)[indices]
        if np.any(counts > capacity):
            raise ValueError('A single stop exceeds vehicle capacity; split-delivery routing is required')
        if key not in self.orders_cache:
            tours = clarke_wright(xy, draw.depot, capacity, demands=counts)
            orders = [tour.order for tour in tours]
            assert sorted(i for order in orders for i in order) == list(range(len(xy)))
            self.orders_cache[key] = orders
            self.route_calls += 1
        else:
            orders = self.orders_cache[key]
        fixed_time = 0. if replenishment else sc.truck.stop_time_h
        parcel_time = 0. if replenishment else parcel_seconds / 3600
        speed, circuity, shift = sc.truck.v, sc.zone.circuity, sc.truck.shift_hours
        def distance(order):
            points = np.vstack([draw.depot, xy[order], draw.depot])
            return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) * circuity
        # Capacity-constrained CW orders are cut only if their complete tour,
        # including return to the depot, would violate the same working shift.
        feasible_orders = []
        for order in orders:
            chunk = []
            for index in order:
                trial = chunk + [index]
                hours = distance(trial) / speed + fixed_time * len(trial) + parcel_time * counts[trial].sum()
                if hours > shift + 1e-10 and chunk:
                    feasible_orders.append(chunk)
                    chunk = [index]
                else:
                    chunk = trial
                single_hours = distance(chunk) / speed + fixed_time * len(chunk) + parcel_time * counts[chunk].sum()
                if single_hours > shift + 1e-10:
                    raise ValueError('A single delivery cannot fit in one shift')
            if chunk:
                feasible_orders.append(chunk)
        kms = [distance(order) for order in feasible_orders]
        loads = [int(counts[order].sum()) for order in feasible_orders]
        hours = [km / speed + fixed_time * len(order) + parcel_time * load
                 for km, order, load in zip(kms, feasible_orders, loads)]
        assert sum(loads) == int(np.sum(counts))
        assert max(loads, default=0) <= capacity
        assert max(hours, default=0.) <= shift + 1e-10
        stats = RouteStats(sum(kms), len(xy), int(counts.sum()), len(kms), max(hours, default=0.), max(loads, default=0))
        self.stats_cache[stat_key] = stats
        return stats

    def evaluate(self, scenario, radius_full, radius_mixed, parcel_seconds):
        draw, sc = self.demand, scenario
        radii = np.where(draw.fully_eligible, draw.effective_radius(radius_full), draw.effective_radius(radius_mixed))
        selected = (radii > 0.) & (draw.radial_distance <= radii + 1e-12)
        air = draw.eligible * selected
        residual = draw.parcels - air
        assert np.all(residual >= 0)
        assert int(residual.sum() + air.sum()) == draw.n_parcels
        ground = self.route(residual, parcel_seconds)
        ground_cost = ground.distance_km * sc.truck.beta(sc.economy.p_energy)
        ground_cost += sc.truck.gamma() * (ground.n_stops * sc.truck.stop_time_h + ground.n_parcels * parcel_seconds / 3600)
        air_parcels = int(air.sum())
        if not air_parcels:
            return dict(cost=ground_cost/draw.n_parcels, ground_cost=ground_cost/draw.n_parcels,
                        drone_cost=0., replenishment_cost=0., hub_cost=0., flown_parcels=0,
                        removed_stops=0, truck_tours=ground.n_tours, replenishment_tours=0,
                        max_truck_tour_h=ground.max_tour_h, max_replenishment_tour_h=0.,
                        max_site_utilization=0., max_round_trip_km=0., feasible=True,
                        farther_full_than_excluded_mixed=False, radius_full=0., radius_mixed=0.)
        flight_km = 2 * sc.zone.air_circuity * draw.radial_distance * air
        site_hours = np.bincount(draw.hub_for_stop, weights=air * sc.drone.sortie_fixed_h + flight_km / sc.drone.v,
                                minlength=len(draw.hubs))
        site_available = sc.hub.max_pads * sc.hub.open_hours * sc.drone.availability * sc.hub.target_utilisation
        site_util = float(max(site_hours) / site_available)
        range_km = float(np.max(flight_km / np.maximum(air, 1)))
        feasible = site_util <= 1 + 1e-10 and range_km <= sc.drone.range_km + 1e-10
        drone_cost = (air_parcels * (sc.drone.gamma() * sc.drone.sortie_fixed_h + sc.economy.p_energy * sc.drone.sortie_fixed_kwh)
                      + float(flight_km.sum()) * sc.drone.beta(sc.economy.p_energy))
        hub_demands = np.bincount(draw.hub_for_stop, weights=air, minlength=len(draw.hubs)).astype(int)
        upstream = self.route(hub_demands, 0., replenishment=True)
        replenishment_cost = upstream.distance_km * sc.truck.beta(sc.economy.p_energy)
        hub_cost = len(draw.hubs) * sc.hub.cost_per_day
        full_selected = draw.radial_distance[draw.fully_eligible & selected]
        mixed_excluded = draw.radial_distance[(~draw.fully_eligible) & (~selected)]
        inversion = bool(len(full_selected) and len(mixed_excluded) and max(full_selected) > min(mixed_excluded))
        total = (ground_cost + drone_cost + replenishment_cost + hub_cost) / draw.n_parcels
        return dict(cost=total, ground_cost=ground_cost/draw.n_parcels,
                    drone_cost=drone_cost/draw.n_parcels, replenishment_cost=replenishment_cost/draw.n_parcels,
                    hub_cost=hub_cost/draw.n_parcels, flown_parcels=air_parcels,
                    removed_stops=int(np.sum(residual == 0)), truck_tours=ground.n_tours,
                    replenishment_tours=upstream.n_tours, max_truck_tour_h=ground.max_tour_h,
                    max_replenishment_tour_h=upstream.max_tour_h, max_site_utilization=site_util,
                    max_round_trip_km=range_km, feasible=feasible,
                    farther_full_than_excluded_mixed=inversion, radius_full=float(radius_full), radius_mixed=float(radius_mixed))


def scenario_for(draw, wage, supervision, parcel_seconds, replenish=600.):
    return Scenario().vary(zone__area_km2=draw.area, zone__demand_density=draw.n_parcels/draw.area,
                           zone__linehaul_km=4., truck__wage=wage,
                           truck__parcel_time_h=parcel_seconds/3600,
                           drone__span_of_control=supervision, drone__range_km=4.,
                           hub__cost_per_day=20., hub__max_pads=2,
                           hub__replenish_parcels_per_trip=float(replenish))


# Analytical policies: the inverse rule (Corollary 1, 'selective'), a common radius
# (Algorithm 3, 'common') and the two-radius rule (Algorithm 2, 'two_fixed'). All eligible
# flies every eligible parcel in the catchment; with fixed hubs that is the full grid
# corner. Grid policies choose radii by routed cost (hindsight benchmarks).
ANALYTICAL = ['common', 'selective', 'two_fixed']


GRID_LEVELS = 21
"""Candidate radii of the routed-cost benchmarks: 0 to 0.95 of the cell radius in steps of 0.05,
and the cell bound, which serves the whole quadrant. Both radii take every level (441 pairs)."""
CENTRAL = dict(fraction_full=.5, replicate=0, wage=65., supervision=8., parcel_seconds=15.)


def _district(job):
    """All settings of one demand draw (one district): routed grid, benchmarks, and analytical policies."""
    fraction_full, replicate, pilot, include_analytical, replenish = job
    if include_analytical:
        from airfreight.selective import AddressMix, optimize_fixed_density
    wages = [35., 60., 90.] if pilot else [25., 45., 65., 85.]
    controls = [8.] if pilot else [1., 2., 8., 30.]     # drones per operator; 1 is today's practice
    handling = [0.] if pilot else [0., 15., 30.]
    radii = np.linspace(0., 1., GRID_LEVELS)
    top = GRID_LEVELS - 1
    started = time.monotonic()
    rows, central_grid = [], []
    stats = dict(evaluations=0, infeasible=0, max_truck_tour_h=0.)
    draw = demand_draw(fraction_full, replicate)
    reference = scenario_for(draw, 35., 8., 0., replenish)
    district = RoutedDistrict(draw, reference)
    rho = len(draw.hubs)/draw.area
    for wage in wages:
        for mu in controls:
            for seconds in handling:
                sc = scenario_for(draw, wage, mu, seconds, replenish)
                context = dict(fraction_full=fraction_full, replicate=replicate, seed=draw.seed,
                               wage=wage, supervision=mu, parcel_seconds=seconds,
                               n_stops=len(draw.parcels), n_parcels=draw.n_parcels,
                               density=draw.n_parcels/draw.area, area=draw.area,
                               hub_count=len(draw.hubs), hub_density=rho, cell_radius=draw.cell_radius)
                is_central = all(context[k] == v for k, v in CENTRAL.items())
                baseline = district.evaluate(sc, 0., 0., seconds)
                grids = []
                for i, full_fraction in enumerate(radii):
                    for j, mixed_fraction in enumerate(radii):
                        # Evaluate the full 2-D grid: do NOT impose the
                        # theoretical radius order on routed optimization.
                        outcome = district.evaluate(sc, full_fraction*draw.cell_radius,
                                                    mixed_fraction*draw.cell_radius, seconds)
                        item = dict(grid_full=i, grid_mixed=j, **outcome)
                        grids.append(item)
                        stats['evaluations'] += 1
                        stats['infeasible'] += not outcome['feasible']
                        stats['max_truck_tour_h'] = max(stats['max_truck_tour_h'], outcome['max_truck_tour_h'])
                        if is_central:
                            central_grid.append(dict(**context, **item))
                candidates = [x for x in grids if x['feasible']]
                common = min((x for x in candidates if x['grid_full'] == x['grid_mixed']), key=lambda x:x['cost'])
                selective = min(candidates, key=lambda x:x['cost'])
                maximum = next(x for x in grids if x['grid_full'] == top and x['grid_mixed'] == top)
                outcomes = dict(truck_only=baseline, routed_common=common, routed_selective=selective,
                                all_eligible=maximum)
                predictions, predicted_savings = {}, {}
                if include_analytical:
                    mix = AddressMix(fraction_fully_eligible=fraction_full, fully_eligible_parcels=1.,
                                     mixed_parcels=3., mixed_eligible_parcels=1.)
                    for policy in ANALYTICAL:
                        design = optimize_fixed_density(sc, mix, rho, policy=policy)
                        outcomes['analytical_'+policy] = district.evaluate(sc, design.radius_fully_eligible_km,
                                                            design.radius_mixed_km, seconds)
                        predictions['analytical_'+policy] = design.cost_per_parcel
                        predicted_savings['analytical_'+policy] = design.truck_only_cost_per_parcel-design.cost_per_parcel
                for policy, outcome in outcomes.items():
                    outcome = {k:v for k,v in outcome.items() if k not in context and k not in ['grid_full','grid_mixed']}
                    rows.append(dict(**context, policy=policy, **outcome,
                                     saving=baseline['cost']-outcome['cost'],
                                     saving_percent=100*(baseline['cost']-outcome['cost'])/baseline['cost'],
                                     predicted_cost=predictions.get(policy), predicted_saving=predicted_savings.get(policy)))
    diag = dict(fraction_full=fraction_full, replicate=replicate, seed=draw.seed, route_calls=district.route_calls,
                elapsed_seconds=time.monotonic()-started)
    print(json.dumps(diag), flush=True)
    return rows, central_grid, stats, diag


def experiment(replicates=4, pilot=False, include_analytical=True, replenish=600., workers=10):
    """Run every district, in parallel. Returns the case rows, the full grid of the example case
    (for the cost-surface figure), grid statistics over all cases, and per-district diagnostics."""
    from concurrent.futures import ProcessPoolExecutor
    mixtures = [.5] if pilot else [.25, .5, .75]
    jobs = [(f, r, pilot, include_analytical, replenish) for f in mixtures for r in range(replicates)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        results = list(pool.map(_district, jobs))
    rows = [x for r in results for x in r[0]]
    central_grid = [x for r in results for x in r[1]]
    stats = dict(levels=GRID_LEVELS, evaluations=sum(r[2]['evaluations'] for r in results),
                 infeasible=sum(r[2]['infeasible'] for r in results),
                 max_truck_tour_h=max(r[2]['max_truck_tour_h'] for r in results))
    return rows, central_grid, stats, [r[3] for r in results]


def summarize(rows):
    contexts = {}
    for row in rows:
        key = (row['fraction_full'], row['replicate'], row['wage'], row['supervision'], row['parcel_seconds'])
        contexts.setdefault(key, {})[row['policy']] = row
    def record(policy): return [value[policy] for value in contexts.values() if policy in value]
    selective = record('routed_selective')
    partial_wins = [v for v in contexts.values() if v['routed_selective']['cost'] < v['truck_only']['cost']-1e-8
                    and v['all_eligible']['cost'] > v['truck_only']['cost']+1e-8]
    common_loses = [v for v in contexts.values() if v['routed_selective']['cost'] < v['truck_only']['cost']-1e-8
                    and v['routed_common']['cost'] >= v['truck_only']['cost']-1e-8]
    active = [r for r in selective if r['flown_parcels']]
    joint_active = [r for r in active if r['radius_mixed'] > 1e-8 and r['radius_full'] > r['radius_mixed']+1e-8]
    gain = [v['routed_common']['cost']-v['routed_selective']['cost'] for v in contexts.values()]
    max_example = max(partial_wins or list(contexts.values()), key=lambda v:v['routed_common']['cost']-v['routed_selective']['cost'])
    summary = dict(contexts=len(contexts), independent_districts=len(set((r['fraction_full'],r['replicate']) for r in rows)),
                   grid_comparisons=len(contexts)*GRID_LEVELS**2,
                   active_selective=len(active), farther_full_than_excluded_mixed=sum(r['farther_full_than_excluded_mixed'] for r in active),
                   selective_radius_order_violations=sum(r['radius_mixed']>r['radius_full']+1e-8 for r in active),
                   active_distinct_positive_radii=len(joint_active),
                   selective_saves_while_all_eligible_increases=len(partial_wins),
                   selective_saves_while_common_rejects=len(common_loses),
                   mean_selective_saving_percent=float(np.mean([r['saving_percent'] for r in selective])),
                   mean_selective_saving_percent_conditional_on_entry=float(np.mean([r['saving_percent'] for r in active])) if active else 0,
                   mean_improvement_over_common=float(np.mean(gain)),
                   max_improvement_over_common=max(gain),
                   mean_improvement_over_common_percent_baseline=float(np.mean([100*g/v['truck_only']['cost'] for g,v in zip(gain,contexts.values())])),
                   infeasible_evaluated_policies=sum(not r['feasible'] for r in rows),
                   max_site_utilization=max(r['max_site_utilization'] for r in rows),
                   max_truck_tour_h=max(r['max_truck_tour_h'] for r in rows),
                   max_replenishment_tour_h=max(r['max_replenishment_tour_h'] for r in rows),
                   max_round_trip_km=max(r['max_round_trip_km'] for r in rows),
                   example={p:r for p,r in max_example.items()})
    for policy in ['common','selective']:
        if not record('analytical_'+policy):
            continue
        pred = record('analytical_'+policy)
        regrets = [v['analytical_'+policy]['cost']-v['routed_'+policy]['cost'] for v in contexts.values()]
        # A fine analytical radius can beat the routed-cost benchmark's few candidates. Preserve
        # negative differences; this is a benchmark gap, not optimal regret.
        summary['analytical_'+policy] = dict(
            mean_saving_percent=float(np.mean([r['saving_percent'] for r in pred])),
            negative_realized_saving_count=sum(r['saving'] < -1e-8 for r in pred),
            mean_gap_to_routed_grid=float(np.mean(regrets)),
            mean_absolute_cost_error=float(np.mean([abs(r['predicted_cost']-r['cost']) for r in pred])),
            mean_absolute_saving_error=float(np.mean([abs(r['predicted_saving']-r['saving']) for r in pred])),
            entry_agreement_with_routed_grid=sum((v['analytical_'+policy]['flown_parcels'] > 0) == (v['routed_'+policy]['flown_parcels'] > 0) for v in contexts.values())/len(contexts),
            max_gap_to_routed_grid=max(regrets), min_gap_to_routed_grid=min(regrets))
    summary['by_mix'] = []
    for fraction in sorted(set(r['fraction_full'] for r in rows)):
        block = [v for v in contexts.values() if v['truck_only']['fraction_full'] == fraction]
        summary['by_mix'].append(dict(fraction_full=fraction, contexts=len(block),
            mean_saving_percent=float(np.mean([v['routed_selective']['saving_percent'] for v in block])),
            mean_gain_over_common_percent=float(np.mean([100*(v['routed_common']['cost']-v['routed_selective']['cost'])/v['truck_only']['cost'] for v in block])),
            selective_only_entry=sum(v['routed_selective']['saving']>1e-8 and v['routed_common']['saving']<=1e-8 for v in block),
            limited_beats_full=sum(v['routed_selective']['saving']>1e-8 and v['all_eligible']['saving'] < -1e-8 for v in block)))
    return summary


def figures(rows, grid_rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
    output.mkdir(parents=True, exist_ok=True)
    # Matched observations are summarized over district replicates, not treated
    # as independent observations for confidence intervals across prices.
    wages = sorted(set(r['wage'] for r in rows))
    mu = 8.
    fig, axes = plt.subplots(1, 3, figsize=(7.2,3.2), sharey=True)
    for ax, fraction in zip(axes,[.25,.5,.75]):
        for policy,label,color,style in [('all_eligible','All-eligible','#a2a5aa','-'),
                                          ('analytical_common','Common-radius','#d48432','-'),
                                          ('analytical_selective','Inverse rule','#267e9d','-'),
                                          ('analytical_two_fixed','Two-radius rule','#9fd0e8','--')]:
            values=[]
            for wage in wages:
                data=[r['saving_percent'] for r in rows if r['fraction_full']==fraction and r['wage']==wage
                      and r['supervision']==mu and r['parcel_seconds']==0. and r['policy']==policy]
                values.append(np.mean(data) if data else np.nan)
            ax.plot(wages,values,marker='o' if style=='-' else None,ms=4,color=color,ls=style,
                    lw=1.2 if style=='--' else 1.6,label=label)
        ax.axhline(0,color='.3',linewidth=.7)
        ax.set_title(f'{fraction:.0%} clearable\naddresses')
        ax.set_xlabel('Truck wage (USD/h)')
    axes[0].set_ylabel('Savings from truck-only (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0,.12,1,1])
    fig.savefig(output/'selective_routing_savings.pdf',bbox_inches='tight')
    fig.savefig(output/'selective_routing_savings.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
    # A fixed, declared central case; no retrospective cherry-picking of the
    # best district is used to draw the policy cost surface.
    central = [r for r in grid_rows if r['fraction_full']==.5 and r['replicate']==0 and r['wage']==65.
               and r['supervision']==8. and r['parcel_seconds']==15.]
    if central:
        matrix=np.empty((GRID_LEVELS,GRID_LEVELS))
        base=next(r['cost'] for r in central if r['grid_full']==r['grid_mixed']==0)
        for r in central: matrix[r['grid_mixed'],r['grid_full']]=100*(base-r['cost'])/base
        fig,ax=plt.subplots(figsize=(5.4,4.9))
        h=.5/(GRID_LEVELS-1)
        img=ax.imshow(matrix,origin='lower',extent=(-h,1+h,-h,1+h),aspect='equal',cmap='RdYlBu')
        ax.plot([0,1],[0,1],color='black',ls='--',lw=1,label='Candidates of the common-radius')
        # Each policy's choice in this case; a radius at the cell bound is the whole quadrant (1).
        pick={r['policy']:r for r in rows if r['fraction_full']==.5 and r['replicate']==0 and r['wage']==65.
              and r['supervision']==8. and r['parcel_seconds']==15.}
        cell=central[0]['cell_radius']
        def at(policy):
            r=pick[policy]; return round(min(1.,r['radius_full']/cell),3), round(min(1.,r['radius_mixed']/cell),3)
        # The two-radius rule (model and routed cost) and the common-radius (model and routed cost,
        # with all-eligible) each share one cell here; the asserts keep the legend honest.
        assert at('analytical_two_fixed')==at('routed_selective') and at('analytical_common')==at('routed_common')==at('all_eligible')
        assert at('analytical_selective')==at('analytical_two_fixed')
        x,y=at('analytical_selective')
        ax.scatter([x],[y],marker='*',s=170,color='white',edgecolor='black',zorder=4,
                   label='Inverse rule, Two-radius rule, Two-radius rule (routed cost)')
        x,y=at('analytical_common')
        ax.scatter([x],[y],marker='D',s=60,color='black',zorder=4,
                   label='Common-radius, Common-radius (routed cost), all-eligible')
        ticks=['0','0.2','0.4','0.6','0.8','whole\nquadrant']
        ax.set(xlabel='Radius for clearable addresses / cell radius',ylabel='Radius for mixed addresses / cell radius',xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
        ax.set_xticklabels(ticks,fontsize=8); ax.set_yticklabels(ticks,fontsize=8)
        ax.legend(frameon=False,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=1)
        fig.colorbar(img,ax=ax,label='Savings relative to truck-only (%)')
        fig.tight_layout(); fig.savefig(output/'selective_routing_surface.pdf',bbox_inches='tight'); fig.savefig(output/'selective_routing_surface.png',dpi=180,bbox_inches='tight'); plt.close(fig)


def redraw_figures():
    """Redraw the two figures from the saved results."""
    data = json.loads((ROOT/'data/selective_coverage.json').read_text())
    figures(data['rows'], data['grid'], ROOT/'figures')


def _hub_replicate(replicate):
    """One demand draw of the hub-count check: 1, 4, and 9 hubs, routed grid and analytical choices."""
    from airfreight.selective import AddressMix, optimize_hub_counts
    network_rows, diagnostics, analytical_rows = [], [], []
    area, n_stops, fraction_full = 8., 400, .5
    mix = AddressMix(fraction_fully_eligible=fraction_full, fully_eligible_parcels=1.,
                     mixed_parcels=3., mixed_eligible_parcels=1.)
    side = math.sqrt(area)
    started = time.monotonic()
    seed = int(np.random.SeedSequence(0x48B00C, spawn_key=(replicate,)).generate_state(1)[0])
    rng = np.random.default_rng(seed)
    xy = (rng.random((n_stops, 2))-.5)*side
    fully = np.arange(n_stops)<n_stops//2
    parcels = np.where(fully,1,3).astype(int)
    districts = {}
    for hubs_per_side in [1,2,3]:
        spacing=side/hubs_per_side
        axis=-side/2+(np.arange(hubs_per_side)+.5)*spacing
        hub_xy=np.array([(x,y) for y in axis for x in axis])
        distances=np.linalg.norm(xy[:,None,:]-hub_xy[None,:,:],axis=-1)
        assignment=distances.argmin(axis=1)
        nearest=distances[np.arange(n_stops),assignment]
        cell_max=spacing/math.sqrt(2)
        draw=Demand(xy,parcels,fully,np.ones(n_stops,dtype=int),hub_xy,assignment,
                    nearest,np.array([0.,-4.]),cell_max,area,seed)
        reference=scenario_for(draw,35.,8.,15.)
        district=RoutedDistrict(draw,reference)
        radius_upper=min(cell_max,reference.drone.range_km/(2*reference.zone.air_circuity))
        districts[len(hub_xy)]=(district,radius_upper)
        for wage in [45.,65.,85.]:
            sc=scenario_for(draw,wage,8.,15.)
            baseline=district.evaluate(sc,0.,0.,15.)
            candidates=[]
            for i,rf in enumerate(np.linspace(0.,radius_upper,GRID_LEVELS)):
                for j,rm in enumerate(np.linspace(0.,radius_upper,GRID_LEVELS)):
                    r=district.evaluate(sc,rf,rm,15.)
                    candidates.append(dict(grid_full=i,grid_mixed=j,**r))
            for policy in ['common','selective']:
                feasible=[r for r in candidates if r['feasible'] and (policy=='selective' or r['grid_full']==r['grid_mixed'])]
                best=min(feasible,key=lambda r:r['cost'])
                network_rows.append(dict(replicate=replicate,seed=seed,wage=wage,supervision=8.,parcel_seconds=15.,
                    policy=policy,hub_count=len(hub_xy) if best['flown_parcels'] else 0,
                    candidate_hub_count=len(hub_xy),cell_max_radius=cell_max,
                    radius_upper=radius_upper,truck_only_cost=baseline['cost'],
                    saving_percent=100*(baseline['cost']-best['cost'])/baseline['cost'],
                    infeasible_grid_policies=sum(not r['feasible'] for r in candidates),**best))
        diagnostics.append(dict(replicate=replicate,hub_count=len(hub_xy),route_calls=district.route_calls,
                                elapsed_seconds=time.monotonic()-started))
        print(json.dumps(diagnostics[-1]),flush=True)
    # Analytical policies choose their hub count among 1, 4 and 9 in the model
    # (Algorithms 1-4), and the chosen design is evaluated on the routed district.
    for wage in [45.,65.,85.]:
        district1=districts[1][0]
        sc=scenario_for(district1.demand,wage,8.,15.)
        base=district1.evaluate(sc,0.,0.,15.)
        for policy in ANALYTICAL+['all_eligible']:
            d=optimize_hub_counts(sc,mix,[1,4,9],policy=policy)
            if d.active:
                n=int(round(d.hub_count)); district,upper=districts[n]
                rf,rm=((upper,upper) if policy=='all_eligible'
                       else (min(d.radius_fully_eligible_km,upper),min(d.radius_mixed_km,upper)))
                r=district.evaluate(sc,rf,rm,15.)
            else:
                n,r=0,base
            analytical_rows.append(dict(replicate=replicate,seed=seed,wage=wage,policy='analytical_'+policy,
                                        hub_count=n,truck_only_cost=base['cost'],
                                        saving_percent=100*(base['cost']-r['cost'])/base['cost'],
                                        predicted_saving_percent=100*(d.truck_only_cost_per_parcel-d.cost_per_parcel)/d.truck_only_cost_per_parcel,
                                        **{k:v for k,v in r.items()}))
    return network_rows, analytical_rows, diagnostics


def hub_count_sensitivity(replicates=4):
    """Give both policy classes the same 1/4/9-hub choices on fixed square draws.

    This changes neither demand nor its location when the hub count changes.
    Unlike the circle-based main check, the analytical spatial approximation is
    not used: the complete finite grid is evaluated by independently routed cost.
    Per-hub drone-fleet capacity and physical flight range are enforced for every design.
    """
    from concurrent.futures import ProcessPoolExecutor
    outcomes, network_rows, diagnostics, analytical_rows = [], [], [], []
    with ProcessPoolExecutor(max_workers=replicates) as pool:
        for n_rows, a_rows, diag in pool.map(_hub_replicate, range(replicates)):
            network_rows += n_rows; analytical_rows += a_rows; diagnostics += diag
    for replicate in range(replicates):
        for wage in [45.,65.,85.]:
            for policy in ['common','selective']:
                alternatives=[r for r in network_rows if r['replicate']==replicate and r['wage']==wage and r['policy']==policy]
                outcomes.append(min(alternatives,key=lambda r:r['cost']))
    contexts={}
    for row in outcomes:contexts.setdefault((row['replicate'],row['wage']),{})[row['policy']]=row
    gains=[100*(v['common']['cost']-v['selective']['cost'])/v['common']['truck_only_cost'] for v in contexts.values()]
    summary=dict(contexts=len(contexts),independent_districts=replicates,
        candidate_network_sizes=[1,4,9],grid_size=GRID_LEVELS,
        mean_gain_over_common_percent_baseline=float(np.mean(gains)),
        minimum_gain_over_common_percent_baseline=float(min(gains)),
        maximum_gain_over_common_percent_baseline=float(max(gains)),
        selective_strictly_better=sum(g>1e-8 for g in gains),
        selected_different_hub_count=sum(v['common']['hub_count']!=v['selective']['hub_count'] for v in contexts.values()),
        mean_savings_percent={p:float(np.mean([v[p]['saving_percent'] for v in contexts.values()])) for p in ['common','selective']},
        max_selected_site_utilization=max(r['max_site_utilization'] for r in outcomes),
        max_selected_truck_tour_h=max(r['max_truck_tour_h'] for r in outcomes))
    acontexts={}
    for row in analytical_rows:acontexts.setdefault((row['replicate'],row['wage']),{})[row['policy']]=row
    names=sorted({r['policy'] for r in analytical_rows})
    summary['analytical']=dict(
        mean_savings_percent={p:float(np.mean([v[p]['saving_percent'] for v in acontexts.values()])) for p in names},
        hub_counts={p:[v[p]['hub_count'] for v in acontexts.values()] for p in names},
        inverse_rule_better_than={p:sum(v['analytical_selective']['cost']<v[p]['cost']-1e-8 for v in acontexts.values()) for p in names if p!='analytical_selective'},
        inverse_rule_worse_than={p:sum(v['analytical_selective']['cost']>v[p]['cost']+1e-8 for v in acontexts.values()) for p in names if p!='analytical_selective'},
        infeasible=sum(not r['feasible'] for r in analytical_rows))
    payload=dict(method='Paired square districts; independently optimized 1/4/9 lattice hub count and 21 radii per class; all physical/site limits checked; active hub sites all charged. Analytical policies choose the hub count in the model.',
                 summary=summary,rows=outcomes,networks=network_rows,analytical=analytical_rows,diagnostics=diagnostics)
    with (ROOT/'data/selective_coverage_hub_counts.json').open('w') as file:json.dump(payload,file,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2),flush=True)
    return payload


def replenishment_sensitivity(capacity=150, replicates=4):
    """Rerun the main comparison with a smaller replenishment capacity.

    Every policy is re-planned with the revised capacity (the analytical ones in
    the model, the grid ones on routed cost), and replenishment is rerouted for
    every assignment. Customer demand and hubs are those of the main experiment.
    """
    rows, _, _, _ = experiment(replicates=replicates, replenish=capacity)
    contexts = {}
    for row in rows:
        key = (row['fraction_full'], row['replicate'], row['wage'], row['supervision'], row['parcel_seconds'])
        contexts.setdefault(key, {})[row['policy']] = row
    policies = sorted({r['policy'] for r in rows})
    def saving(v, p): return v[p]['saving_percent']
    summary = dict(replenishment_capacity=capacity, contexts=len(contexts),
                   mean_saving_percent={p: float(np.mean([saving(v, p) for v in contexts.values()])) for p in policies},
                   mean_gain_over_routed_common_percent_baseline=float(np.mean(
                       [100*(v['routed_common']['cost']-v['routed_selective']['cost'])/v['truck_only']['cost'] for v in contexts.values()])),
                   inverse_rule_better_than={p: sum(v['analytical_selective']['cost'] < v[p]['cost']-1e-8 for v in contexts.values())
                                             for p in policies if p != 'analytical_selective'},
                   inverse_rule_worse_than={p: sum(v['analytical_selective']['cost'] > v[p]['cost']+1e-8 for v in contexts.values())
                                            for p in policies if p != 'analytical_selective'},
                   routed_selective_saves_while_routed_common_rejects=sum(
                       v['routed_selective']['saving'] > 1e-8 and v['routed_common']['saving'] <= 1e-8 for v in contexts.values()),
                   inverse_rule_saves_while_common_rejects=sum(
                       v['analytical_selective']['saving'] > 1e-8 and v['analytical_common']['saving'] <= 1e-8 for v in contexts.values()))
    payload = dict(method=f'Main comparison rerun with replenishment capacity {capacity}; every policy re-planned and replenishment rerouted.',
                   summary=summary, rows=rows)
    (ROOT/'data/selective_coverage_replenishment.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)
    return payload


def audit_saved_results():
    """Validate saved arithmetic and write the scope/adverse-case audit."""
    original=json.loads((ROOT/'data/selective_coverage.json').read_text())
    contexts={}
    for row in original['rows']:
        key=(row['fraction_full'],row['replicate'],row['wage'],row['supervision'],row['parcel_seconds'])
        assert abs(row['cost']-sum(row[k] for k in ['ground_cost','drone_cost','hub_cost','replenishment_cost']))<1e-10
        contexts.setdefault(key,{})[row['policy']]=row
    assert len(contexts)==original['summary']['contexts']
    assert len(set(row['seed'] for row in original['rows']))==12
    geometries={}
    within_hub_inversions=0
    for key,value in contexts.items():
        row=value['routed_selective']
        if row['flown_parcels']==0:continue
        dk=key[:2]
        if dk not in geometries:geometries[dk]=demand_draw(*dk)
        draw=geometries[dk]
        selected=(draw.radial_distance<=np.where(draw.fully_eligible,draw.effective_radius(row['radius_full']),
                                                    draw.effective_radius(row['radius_mixed']))+1e-12)
        inversions=[]
        for hub in range(len(draw.hubs)):
            f=draw.radial_distance[draw.fully_eligible&selected&(draw.hub_for_stop==hub)]
            m=draw.radial_distance[(~draw.fully_eligible)&(~selected)&(draw.hub_for_stop==hub)]
            inversions.append(bool(len(f) and len(m) and max(f)>min(m)))
        within_hub_inversions+=any(inversions)
    baseline=float(np.mean([v['truck_only']['cost'] for v in contexts.values()]))
    analytical=[v['analytical_selective'] for v in contexts.values()]
    negative=[r for r in analytical if r['saving']<-1e-8]
    positive=[r for r in analytical if r['flown_parcels']]
    audit=dict(
        arithmetic='All component costs sum to total costs within 1e-10 USD/parcel; all policy savings use the same original-parcel baseline.',
        independent_districts=12, paired_cases=len(contexts), mean_baseline_cost=baseline,
        max_tour_hours_all_grid_policies=original['grid_stats']['max_truck_tour_h'],
        infeasible_grid_policies=original['grid_stats']['infeasible'],
        savings_mae_percent_mean_baseline=100*original['summary']['analytical_selective']['mean_absolute_saving_error']/baseline,
        savings_mae_conditional_on_analytical_entry=float(np.mean([abs(r['predicted_saving']-r['saving']) for r in positive])),
        within_same_hub_farther_full_nearer_mixed_cases=within_hub_inversions,
        analytical_entry_count=len(positive), analytical_realized_loss_count=len(negative),
        worst_analytical_realized_loss_percent=-min(r['saving_percent'] for r in analytical),
        adverse_rows=negative,
        findings_scope=[
            'Every active optimal two-radius grid design extends the fully eligible class to its cell boundary; mixed-address radius is 0, interior, or full.',
            f'The routed-cost search over all {GRID_LEVELS**2} radius pairs did not impose the analytical radius ordering.',
            'The main grid has no binding site, flight-range or truck working-hour constraint; it does not validate policy accuracy near those limits.',
            'Changing the fully eligible address fraction also changes the eligible parcel share because every synthetic address contains one eligible parcel; this is not a fixed-eligibility comparison.',
            f'The {len(contexts)} sensitivity cases comprise {len(contexts) // 12} economic settings per district and are not {len(contexts)} independent demand replications.',
            'The radius grid is coarse and customer routing is a heuristic. Report best grid policy rather than unrestricted optimum or routing regret.',
            'Analytical radii are assessed on the exact same known demand draws but are not retuned to routed cost; their small adverse outcomes are retained.',
            'Drone personnel and capital costs retain continuous active-hour accounting; this is not integer staffing or paid-shift fleet validation.',
            'All four sites are charged if drone service is used; no-entry receives no hub or replenishment charge. Unused sites remain charged in active designs.',
            'Actual depot stems, local truck travel, parcel loads, sortie distances and per-hub sortie hours are evaluated explicitly. Replenishment routes are independent of delivery routes.',
            'Hub handling is represented by the daily hub charge; no additional per-parcel upstream handling time is modeled.',
            'Two single-parcel versus three-parcel address classes and a homogeneous square district of four quadrants are deliberate controlled settings, not empirical city estimates.',
            'A radius at the model cell bound serves the whole square quadrant, out to its corners; shorter radii are applied as computed.'
        ])
    (ROOT/'data/selective_coverage_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in audit.items() if k not in ['adverse_rows','findings_scope']},indent=2),flush=True)
    return audit


def self_check():
    """Independent exact-distance and parcel-accounting checks on a tiny fixture."""
    draw = Demand(xy=np.array([[1.,0.],[2.,0.]]), parcels=np.array([1,3]),
                  fully_eligible=np.array([True,False]), eligible=np.array([1,1]),
                  hubs=np.array([[1.,0.]]), hub_for_stop=np.array([0,0]),
                  radial_distance=np.array([0.,1.]), depot=np.array([0.,0.]),
                  cell_radius=1., area=2., seed=0)
    sc=Scenario().vary(zone__circuity=1., zone__air_circuity=1., drone__range_km=4.,
                       hub__cost_per_day=20., truck__parcel_time_h=15/3600)
    district=RoutedDistrict(draw,sc)
    # Zero radii explicitly denote no drone service.
    zero=district.evaluate(sc,0.,0.,15.)
    expected=(4*sc.truck.beta(sc.economy.p_energy)+sc.truck.gamma()*(2*sc.truck.stop_time_h+4*15/3600))/4
    assert abs(zero['cost']-expected)<1e-12
    full=district.evaluate(sc,1.,1.,15.)
    assert full['flown_parcels']==2 and full['removed_stops']==1 and full['feasible']
    assert full['max_round_trip_km']==2
    assert abs(full['replenishment_cost']-2*sc.truck.beta(sc.economy.p_energy)/4)<1e-12
    assert abs(full['hub_cost']-5.)<1e-12
    assert abs(full['cost']-sum(full[k] for k in ['ground_cost','drone_cost','replenishment_cost','hub_cost']))<1e-12
    print('Exact-distance, cost decomposition, parcel conservation, and feasibility checks passed.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replicates',type=int,default=4)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--hub-count-sensitivity',action='store_true',help='Run only the separate paired candidate-network check')
    parser.add_argument('--replenishment-sensitivity',action='store_true',help='Reprice saved grids with 150-parcel replenishment vehicles')
    parser.add_argument('--audit-saved',action='store_true',help='Audit and summarize the saved full-grid results')
    parser.add_argument('--figures',action='store_true',help='Redraw the figures from the saved results')
    parser.add_argument('--no-analytical',action='store_true',help='Run finite routing grid before the analytical module is available')
    parser.add_argument('--prefix',default='selective_coverage')
    args=parser.parse_args()
    self_check()
    if args.hub_count_sensitivity:
        hub_count_sensitivity(args.replicates)
        return
    if args.replenishment_sensitivity:
        replenishment_sensitivity()
        return
    if args.audit_saved:
        audit_saved_results()
        return
    if args.figures:
        redraw_figures()
        return
    rows, grid, grid_stats, diagnostics=experiment(args.replicates,args.pilot,not args.no_analytical)
    summary=summarize(rows)
    payload=dict(method=dict(geometry='Square 8 km2 district of four square quadrants, one fixed hub at each quadrant centre; a radius at the model cell bound serves the whole quadrant; exact depot stems',
                 stochastic_interpretation='Independent synthetic finite districts; each deterministic planning decision knows its district',
                 routing='Clarke-Wright plus 2-opt; whole-order shift splitting including depot return',
                 policies=f'Common-radius versus two independent radii on a {GRID_LEVELS} by {GRID_LEVELS} grid (0 to 0.95 of the cell radius in steps of 0.05, and the whole quadrant); analytical radii evaluated without rerouting-policy optimization',
                 replenishment='Independent capacitated depot-hub routes, zero additional handling; handling included in hub daily charge',
                 hub_activation='All four fixed-network hubs paid whenever any parcel flies',
                 analytical_scope='Fixed hub network; no site-location or hub-count optimization in this experiment',
                 wages='USD/hour',supervision='Drones per operator',parcel_seconds='Incremental truck handling per parcel',
                 cost_basis='USD per original parcel; active operating hours and hub daily costs'),
                 summary=summary,diagnostics=diagnostics,rows=rows,grid=grid,grid_stats=grid_stats)
    (ROOT/'data').mkdir(exist_ok=True)
    with (ROOT/'data'/f'{args.prefix}.json').open('w') as file: json.dump(payload,file,indent=2,allow_nan=False)
    with (ROOT/'data'/f'{args.prefix}.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    figures(rows,grid,ROOT/'figures')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
