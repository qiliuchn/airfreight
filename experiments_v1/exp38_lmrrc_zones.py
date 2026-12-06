"""Zoning the Amazon metros (Section 5.4 and Supplement S6) and calibrating each zone.

Each metro is zoned with SKATER on a 1 km grid (airfreight.zoning): a cell's density
is the parcel-weighted harmonic mean of the densities of the routes that stop there
(route parcels over the area of the route's convex hull, the estimator of exp32). A
zone is split only where needed: while more than 10 % of its parcels lie a factor of
two or more from its median density, and only if the two parts then differ in density
by more than a factor of two. Every zone spans at least four one-way flight ranges
(48 km2) and holds at least 5 % of the metro's parcels. A route belongs to the zone
holding most of its stops.

Each zone then gets its own inputs: density (route parcels over route area), address
classes under each eligibility rule, parcels per stop, and the tour constant that
reproduces its routes' local driving per stop. Each zone also records how its vans reach it:
parcels per route and the mean time per route to and from the station (the depot legs, from
historical travel times). Stop and parcel times stay at the metro values, which per-zone
regressions would estimate poorly.

Writes data/lmrrc_zones.json and figures/lmrrc_zones.
Run: .venv/bin/python experiments_v1/exp38_lmrrc_zones.py   (needs exp21, exp23, exp32; --table, --figure)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from airfreight.planner import Inputs
from airfreight.zoning import zone_points
from exp32_lmrrc_overview import km, route_density

OUT = ROOT / 'data/lmrrc_zones.json'
FIG = ROOT / 'figures/lmrrc_zones'
METROS = ['Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle']
RULES = [lmrrc.BASE_RULE, 'S/base/2.3kg', 'L/base/3.6kg']
# Zones span at least four one-way flight ranges (1.74 km): 48 km2 (Supplement S6).
ZONING = dict(cell_km=1., ratio=2., quantile=.1, min_share=.05, min_ranges=4.,
              flight_range_km=Inputs().flight_range_km)


def main():
    routes, stops, packages = lmrrc.load_tables()
    eligible = {rule: lmrrc.rule_grid()[rule].eligible(packages) for rule in RULES}
    comp = lmrrc.stop_composition(packages, eligible[lmrrc.BASE_RULE])
    comp = comp.merge(routes[['route_id', 'metro', 'station', 'date']], on='route_id')
    comp = comp.merge(stops[['route_id', 'stop_id', 'lat', 'lng']], on=['route_id', 'stop_id'])
    other = {rule: lmrrc.stop_composition(packages, eligible[rule]).set_index(['route_id', 'stop_id'])['k']
             for rule in RULES[1:]}
    rd = route_density(comp).set_index('route_id')
    times = pd.read_csv(ROOT / 'data/lmrrc/stop_value_rows.csv').drop_duplicates('route_id').set_index('route_id')
    zones, route_zone, cells = [], {}, {}
    for metro in METROS:
        c = comp[comp['metro'] == metro]
        xy = km(c['lat'].to_numpy(), c['lng'].to_numpy())
        z = zone_points(xy, c['n'].to_numpy(), local_density=c['route_id'].map(rd['density']).to_numpy(), **ZONING)
        c = c.assign(zone=z.zone_of(xy[:, 0], xy[:, 1]))
        major = c.groupby('route_id')['zone'].agg(lambda s: int(s.value_counts().index[0]))
        cells[metro] = dict(x=z.cells['x_km'].round(3).tolist(), y=z.cells['y_km'].round(3).tolist(),
                            zone=z.cells['zone'].astype(int).tolist(), cell_km=z.cell_km)
        for k in range(z.n_zones):
            ids = major[major == k].index
            label = f'{metro}|{k}'
            for rid in ids:
                route_zone[rid] = label
            g = c[c['route_id'].isin(ids)]
            d = rd.loc[ids]
            density = float(d['parcels'].sum() / d['area'].sum())
            per_stop = float(g['n'].sum() / len(g))
            t = times.loc[times.index.intersection(ids)]
            local_s = float((t['local_s'] / t['stops']).mean())
            classes = {lmrrc.BASE_RULE: lmrrc.class_shares(g)[['n', 'k', 'share']].to_dict('records')}
            for rule in RULES[1:]:
                gk = g.assign(k=[other[rule].get((a, b), 0) for a, b in zip(g['route_id'], g['stop_id'])])
                gk['clearable'] = gk['k'] == gk['n']
                classes[rule] = lmrrc.class_shares(gk)[['n', 'k', 'share']].to_dict('records')
            zones.append(dict(metro=metro, zone=k, label=label, area_km2=z.zones[k]['area_km2'],
                              routes=int(len(ids)), stops=int(len(g)), parcels=int(g['n'].sum()),
                              parcel_share=float(g['n'].sum() / c['n'].sum()), density=density,
                              parcels_per_stop=per_stop, clearable_share=float(g['clearable'].mean()),
                              local_s_per_stop=local_s, timed_routes=int(len(t)),
                              parcels_per_route=float(g['n'].sum() / len(ids)),
                              stem_h=float(t['stem_s'].mean() / 3600),
                              chi=float(lmrrc.tour_constant(local_s, per_stop, density)),
                              stations=int(g['station'].nunique()), classes=classes))
            print(label, round(zones[-1]['area_km2']), len(ids), round(density, 1), round(per_stop, 2),
                  round(zones[-1]['clearable_share'], 3), round(zones[-1]['chi'], 2), flush=True)
    OUT.write_text(json.dumps(dict(method=ZONING, zones=zones, route_zone=route_zone, cells=cells), indent=1))
    figure()


def figure():
    data = json.loads(OUT.read_text())
    zones = {z['label']: z for z in data['zones']}
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.1))
    norm = LogNorm(vmin=8, vmax=250)
    for ax, metro in zip(axes, METROS):
        c = data['cells'][metro]
        dens = [zones[f'{metro}|{k}']['density'] for k in c['zone']]
        x, y, zz = np.array(c['x']), np.array(c['y']), np.array(c['zone'])
        span_km = max(x.max() - x.min(), y.max() - y.min()) + c['cell_km']
        side_pt = 1.9 * 72 / span_km * c['cell_km']          # one cell in points (panels about 1.9 in wide)
        sc = ax.scatter(x, y, c=dens, s=side_pt ** 2, marker='s', cmap='viridis_r', norm=norm, lw=0)
        for k in sorted(set(c['zone'])):
            m = zz == k
            ax.text(np.median(x[m]), np.median(y[m]), str(k + 1), fontsize=7, ha='center', va='center',
                    color='white', weight='bold', bbox=dict(boxstyle='round,pad=0.15', fc='#263d51', ec='none', alpha=.75))
        ax.set_aspect('equal')
        ax.set_title(metro, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        span = max(x.max() - x.min(), y.max() - y.min())
        ax.plot([x.min(), x.min() + 20], [y.min() - .04 * span] * 2, color='k', lw=1.2)
        ax.text(x.min() + 10, y.min() - .1 * span, '20 km', ha='center', va='top', fontsize=7)
    cb = fig.colorbar(sc, ax=axes, fraction=.02, pad=.01)
    cb.set_label('Zone density [parcels/km$^2$/day]')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG}.{ext}', dpi=250, bbox_inches='tight')


def table():
    """Rows of Table lmrrczones."""
    for z in json.loads(OUT.read_text())['zones']:
        print(f"{z['metro']} {z['zone'] + 1} & {z['area_km2']:,.0f} & {z['routes']:,} & {100 * z['parcel_share']:.0f} & "
              f"{z['density']:.0f} & {z['parcels_per_stop']:.2f} & {100 * z['clearable_share']:.1f} & {z['chi']:.2f} & "
              f"{z['parcels_per_route']:.0f} & {z['stem_h'] * 20 / 2.8:.1f}\\\\")   # station distance at 20 km/h, circuity 1.4


if __name__ == '__main__':
    if '--figure' in sys.argv:
        figure()
    elif '--table' in sys.argv:
        table()
    else:
        main()
