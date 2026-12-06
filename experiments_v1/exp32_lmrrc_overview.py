"""Overview of the Amazon routes: the data table and the stop map of Section 5.4.

Table: coverage, truck routes, and address classes by metro under the base
eligibility rule. Route times come from the evaluation routes (the only split
with travel times; rows saved by exp23).

The calibrated models use the density measured here: a metro's parcels divided
by the total area of its routes, where a route's area is the convex hull of its
stops. Same-day routes rarely overlap (checked in `overlap`), so this is the
carrier's own daily density where it delivers. The tour constant then reproduces
the metro's observed local driving per stop. The "planning day" row is the
stops per day in a 50 km2 district at that density. exp22 reads these values.

Figure: for each metro, the station-day with the most sampled stops, and a 6 km
close-up around that day's route of median density, with one dot per stop
(size = parcels n, colour = share k/n that can fly); then the class shares. The
data sample routes, so no map shows a complete day.

Run: .venv/bin/python experiments_v1/exp32_lmrrc_overview.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay, cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import lmrrc

plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
OUT = ROOT / 'data/lmrrc_overview.json'
FIG = ROOT / 'figures/lmrrc_stop_map'
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
SHARE = LinearSegmentedColormap.from_list('share', [TRUCK, '#d5d8da', DRONE])
METROS = ['Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle']
DISTRICT_KM2 = 50.
WINDOW_KM = 6.                # width of the close-up maps


def km(lat, lng):
    """Local east and north coordinates in km around the mean position."""
    lat0, lng0 = np.mean(lat), np.mean(lng)
    return np.c_[(lng - lng0) * 111.32 * math.cos(math.radians(lat0)), (lat - lat0) * 110.57]


def route_density(comp):
    """Parcels and convex-hull area of each route's stops."""
    rows = []
    for rid, g in comp.groupby('route_id', sort=False):
        area = ConvexHull(km(g['lat'].to_numpy(), g['lng'].to_numpy())).volume
        rows.append((rid, g['metro'].iloc[0], g['n'].sum(), area, g['n'].sum() / area))
    return pd.DataFrame(rows, columns=['route_id', 'metro', 'parcels', 'area', 'density'])


def overlap(comp, min_routes=20):
    """Share of stops inside the hull of another route, on station-days with many routes."""
    keep = comp.groupby(['station', 'date'])['route_id'].transform('nunique') >= min_routes
    shares = []
    for _, g in comp[keep].groupby(['station', 'date'], sort=False):
        xy, ids = km(g['lat'].to_numpy(), g['lng'].to_numpy()), g['route_id'].to_numpy()
        inside = np.zeros(len(g), bool)
        for rid in np.unique(ids):
            mine = ids == rid
            inside |= (Delaunay(xy[mine]).find_simplex(xy) >= 0) & ~mine
        shares.append(inside.mean())
    return dict(station_days=len(shares), median_share_of_stops=float(np.median(shares)), max_share_of_stops=float(np.max(shares)))


def neighbours(comp):
    """Is a stop's nearest neighbour on the same route of the same kind?"""
    same, base = [], []
    for _, g in comp.groupby('route_id', sort=False):
        clear = (g['k'] == g['n']).to_numpy()
        _, near = cKDTree(km(g['lat'].to_numpy(), g['lng'].to_numpy())).query(km(g['lat'].to_numpy(), g['lng'].to_numpy()), k=2)
        same.append(clear[near[:, 1]][clear])
        base.append(np.full(clear.sum(), clear.mean()))
    return dict(clearable_stops_with_clearable_neighbour=float(np.concatenate(same).mean()),
                expected_if_mixed_within_route=float(np.concatenate(base).mean()))


def summary(routes, comp, density, times, classes, metro=None):
    pick = (lambda t: t) if metro is None else (lambda t: t[t['metro'] == metro])
    r, c, d, t = pick(routes), pick(comp), pick(density), pick(times)
    days = c.groupby(['station', 'date']).agg(stops=('n', 'size'), routes=('route_id', 'nunique'))
    per_stop = c['n'].sum() / len(c)
    local_s = float((t['local_s'] / t['stops']).mean())
    density = round(float(d['parcels'].sum() / d['area'].sum()))
    return dict(
        stations=int(r['station'].nunique()), days=int(r['date'].nunique()), routes=len(r),
        stops=len(c), parcels=int(c['n'].sum()),
        station_days=len(days), routes_per_station_day=float(days['routes'].median()),
        stops_per_station_day=float(days['stops'].median()), most_stops_in_a_station_day=int(days['stops'].max()),
        stops_per_route=len(c) / len(r), parcels_per_route=c['n'].sum() / len(r), parcels_per_stop=per_stop,
        van_m3=float(r['capacity_cm3'].median() / 1e6),
        volume_used_percent=float(100 * t['volume_utilization'].median()),
        route_h=float((t['drive_s'] + t['service_s']).mean() / 3600), local_h=float(t['local_s'].mean() / 3600),
        stem_h=float(t['stem_s'].mean() / 3600), service_h=float(t['service_s'].mean() / 3600),
        local_s_per_stop=local_s, density=density,
        chi=round(lmrrc.tour_constant(local_s, per_stop, density), 2),
        parcels_per_km2_median=float(d['density'].median()),
        parcels_per_km2_q25=float(d['density'].quantile(.25)), parcels_per_km2_q75=float(d['density'].quantile(.75)),
        share_of_routes_at_least_100=float((d['density'] >= 100).mean()),
        classes=sum(x['share'] > 0 for x in classes[metro or 'All']),
        eligible_parcels_percent=float(100 * c['k'].sum() / c['n'].sum()),
        clearable_percent=float(100 * (c['k'] == c['n']).mean()),
        mixed_percent=float(100 * ((c['k'] > 0) & (c['k'] < c['n'])).mean()),
        none_percent=float(100 * (c['k'] == 0).mean()),
        planning_day_parcels=DISTRICT_KM2 * density, planning_day_stops=DISTRICT_KM2 * density / per_stop)


def table(rows):
    """Print the LaTeX rows of Table tab:lmrrcdata."""
    spec = [('Stations', 'stations', '{:,.0f}'), ('Days with routes', 'days', '{:,.0f}'), ('Routes', 'routes', '{:,.0f}'),
            ('Stops [thousand]', 'stops', 'k'), ('Parcels [thousand]', 'parcels', 'k'),
            ('Routes per station-day', 'routes_per_station_day', '{:.1f}'),
            ('Stops per station-day', 'stops_per_station_day', '{:,.0f}'),
            ('Stops per route', 'stops_per_route', '{:.0f}'), ('Parcels per route', 'parcels_per_route', '{:.0f}'),
            ('Parcels per stop', 'parcels_per_stop', '{:.2f}'), ('Van volume [m$^3$]', 'van_m3', '{:.1f}'),
            ('Van volume used [\\%]', 'volume_used_percent', '{:.0f}'), ('Route time [h]', 'route_h', '{:.1f}'),
            ('\\quad Local driving', 'local_h', '{:.1f}'), ('\\quad To and from station', 'stem_h', '{:.1f}'),
            ('\\quad Planned service', 'service_h', '{:.1f}'), ('Local driving per stop [s]', 'local_s_per_stop', '{:.0f}'),
            ('Demand density $\\delta$ [parcels/km$^2$/day]', 'density', '{:.0f}'),
            ('Tour constant $\\chi$', 'chi', '{:.2f}'),
            ('Classes $(n_j,k_j)$', 'classes', '{:.0f}'), ('Eligible parcels [\\%]', 'eligible_parcels_percent', '{:.1f}'),
            ('Clearable stops [\\%]', 'clearable_percent', '{:.1f}'), ('Mixed stops [\\%]', 'mixed_percent', '{:.1f}'),
            ('Stops with no eligible parcel [\\%]', 'none_percent', '{:.1f}'),
            ('Parcels per day', 'planning_day_parcels', '{:,.0f}'), ('Stops per day', 'planning_day_stops', '{:,.0f}')]
    for label, key, fmt in spec:
        cells = [(f'{r[key] / 1000:,.0f}' if fmt == 'k' else fmt.format(r[key])) for r in rows]
        print(label, *cells, sep=' & ', end=' \\\\\n')


def class_panel(ax, comp):
    shares = comp.groupby(['n', 'k']).size() / len(comp)
    for (n, k), share in shares.items():
        if n > 6:
            continue
        area = 460 * share + 4
        ax.scatter(n, k, s=area, color=SHARE(k / n), linewidths=.5, edgecolors='white', zorder=2)
        if share >= .01:
            ax.annotate(f'{100 * share:.0f}%', (n, k), ha='left', va='center', xytext=(math.sqrt(area) / 2 + 2, 0),
                        textcoords='offset points', fontsize=7.5, color=INK, zorder=3)
    ax.set_xlim(.6, 6.6)
    ax.set_ylim(-.7, 6.5)
    ax.set_xticks(range(1, 7))
    ax.set_yticks(range(0, 7))
    ax.set_xlabel('Parcels at the stop, $n$', labelpad=2)
    ax.set_ylabel('Eligible parcels, $k$')
    ax.grid(color='#e6e8ea', lw=.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=8)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#b8bec4')


def frame(ax, half, bar_km, center=(0., 0.)):
    """Square map frame with a scale bar above its right corner."""
    x0, y0 = center
    ax.set_xlim(x0 - half, x0 + half)
    ax.set_ylim(y0 - half, y0 + half)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('#b8bec4')
    y = y0 + half * 1.09
    ax.plot([x0 + half - bar_km, x0 + half], [y, y], color=INK, lw=1.2, solid_capstyle='butt', clip_on=False)
    ax.text(x0 + half - 1.15 * bar_km, y, f'{bar_km:g} km', ha='right', va='center', fontsize=7, color=INK)


def size(n):
    return 4.5 * np.minimum(n, 12)


def window_center(day, xy, density):
    """Middle of the route with the median density among the day's routes."""
    routes = density[density['route_id'].isin(day['route_id'])].sort_values('density')
    rid = routes['route_id'].iloc[len(routes) // 2]
    mine = xy[(day['route_id'] == rid).to_numpy()]
    return (mine.min(axis=0) + mine.max(axis=0)) / 2


def figure(comp, density):
    fig = plt.figure(figsize=(7.2, 5.3))
    grid = fig.add_gridspec(2, 5, left=.012, right=.988, top=.925, bottom=.355, hspace=.15, wspace=.07)
    chosen = {}
    for i, metro in enumerate(METROS):
        c = comp[comp['metro'] == metro]
        station, date = c.groupby(['station', 'date']).size().idxmax()
        day = c[(c['station'] == station) & (c['date'] == date)]
        xy = km(day['lat'].to_numpy(), day['lng'].to_numpy())
        xy = xy - (xy.min(axis=0) + xy.max(axis=0)) / 2
        # All sampled stops of the day; size and colour would not be readable at this scale.
        top = fig.add_subplot(grid[0, i])
        center = window_center(day, xy, density)
        box = WINDOW_KM / 2
        half = 1.03 * max(float(np.abs(xy).max()), float(np.abs(center).max()) + box)
        top.scatter(*xy.T, s=.35, color=INK, linewidths=0, rasterized=True)
        frame(top, half, 10.)
        top.set_title(f'({"abcde"[i]}) {metro}', loc='left', fontsize=8.5, pad=13)
        # The close-up, with one dot per stop: size n, colour k/n; small stops on top.
        top.add_patch(Rectangle(center - box, WINDOW_KM, WINDOW_KM, fill=False, ec=TRUCK, lw=1.))
        low = fig.add_subplot(grid[1, i])
        order = np.argsort(-day['n'].to_numpy(), kind='stable')
        n, share = day['n'].to_numpy()[order], (day['k'] / day['n']).to_numpy()[order]
        low.scatter(*xy[order].T, s=size(n), c=SHARE(share), linewidths=.25, edgecolors='white', rasterized=True)
        frame(low, box, 1., center)
        inside = (np.abs(xy - center) <= box).all(axis=1)
        chosen[metro] = dict(station=station, date=date, stops=len(day), routes=int(day['route_id'].nunique()),
                             panel_width_km=2 * half, stops_in_window=int(inside.sum()))
    ax = fig.add_axes([.075, .075, .47, .225])
    class_panel(ax, comp)
    ax.set_title('(f) Stops by class, all metros', loc='left', fontsize=8.5, pad=4)
    bar = fig.add_axes([.63, .235, .34, .022])
    bar.imshow(np.linspace(0, 1, 256)[None, :], cmap=SHARE, aspect='auto', extent=(0, 1, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([0, .5, 1])
    bar.tick_params(length=2, labelsize=8)
    bar.set_title("Share of a stop's parcels that can fly, $k/n$", fontsize=8.5, pad=4, loc='left')
    for spine in bar.spines.values():
        spine.set_visible(False)
    keys = [Line2D([], [], ls='', marker='o', ms=math.sqrt(size(n)), color='#7d858d', mew=0, label=f'{n}{"+" if n == 12 else ""}')
            for n in (1, 2, 4, 8, 12)]
    fig.legend(handles=keys, title='Parcels at the stop, $n$ (close-ups)', loc='lower left', bbox_to_anchor=(.62, .045), ncol=5,
               frameon=False, fontsize=8, title_fontsize=8.5, columnspacing=1.2, handletextpad=.3, alignment='left')
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG}.{ext}', dpi=300)
    plt.close(fig)
    return chosen


def main():
    routes, stops, packages = lmrrc.load_tables()
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    comp = comp.merge(routes[['route_id', 'metro', 'station', 'date']], on='route_id')
    comp = comp.merge(stops[['route_id', 'stop_id', 'lat', 'lng']], on=['route_id', 'stop_id'])
    times = pd.read_csv(ROOT / 'data/lmrrc/stop_value_rows.csv').drop_duplicates('route_id')
    classes = json.loads((ROOT / 'data/lmrrc_composition.json').read_text())['base_rule_class_shares']
    density = route_density(comp)
    rows = [summary(routes, comp, density, times, classes, m) for m in METROS]
    rows.append(summary(routes, comp, density, times, classes))
    table(rows)
    chosen = figure(comp, density)
    mix, over = neighbours(comp), overlap(comp)
    print(mix, over)
    OUT.write_text(json.dumps(dict(metros=METROS + ['All'], rows=rows, map_days=chosen, spatial_mixing=mix,
                                   overlap=over), indent=1))
    print(json.dumps(chosen, indent=1))
    print({k: rows[-1][k] for k in ('parcels_per_km2_q25', 'parcels_per_km2_q75', 'share_of_routes_at_least_100',
                                    'most_stops_in_a_station_day', 'station_days')})


if __name__ == '__main__':
    main()
