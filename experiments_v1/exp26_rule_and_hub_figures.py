"""Figures for the inverse parcel-count rule and the hub-planning example.

* figures/rule_curve.pdf: (a) the worked example of Table ruleexample, drawn as
  radius against parcel count with addresses A-E; (b) the calibrated radius
  profile at the best 45 USD/h network for several truck wages.
* figures/hub_plan.pdf: (a) saving against hub count for several wages;
  (b) radii by parcel count against hub count at 45 USD/h; (c) one map of the
  best 45 USD/h network with sampled Amazon-composition addresses.

Inputs are those of Table hubplan: Amazon LMRRC classes and timing (exp21),
the measured density and matched tour constant (exp32), a 50 km2 district and
20 USD/day hub sites.

Run: .venv/bin/python experiments_v1/exp26_rule_and_hub_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import AREA, DENSITY, EXAMPLE_HUBS, K_ROUTE, classes_for, scenario, timings

plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
CLASSES = classes_for('All', lmrrc.BASE_RULE)
S_T, S_P = timings('All')['calibrated']


def model(wage, hubs):
    return ClearanceModel(scenario(wage, S_T, S_P).vary(zone__k_local=K_ROUTE), CLASSES, hubs / AREA)


def profile(m):
    """Radius by parcel count for clearable classes, base radius, saving %."""
    rule, a = m.rule_pav()
    prof = {int(c.parcels): float(r) for c, r in zip(CLASSES, rule.radii_km) if c.clearable}
    base = float(max(r for c, r in zip(CLASSES, rule.radii_km) if not c.clearable and c.eligible > 0))
    c0 = m.truck_only()
    return prof, base, 100 * (c0 - m.cost(a)) / c0, a


def rule_curve():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axes[0]
    D, K, BM, V, cell = .77, .38, .79, 1.28, 1.63
    l0 = (BM - D) / K
    n = np.linspace(.8, 7, 200)
    ax.plot(n, l0 + V / (n * K), color=INK, lw=1, ls='--', label=r'$\ell_0+V/(nK)$')
    ax.axhline(cell, color='.55', lw=.9, ls=':')
    ax.text(1.5, cell + .04, 'cell radius', ha='center', fontsize=8.5, color='.35')
    steps = np.arange(1, 7)
    radius = np.minimum(l0 + V / (steps * K), cell)
    ax.step(np.r_[.5, steps + .5], np.r_[radius[0], radius], where='pre', color=DRONE, lw=2,
            label='radius: all parcels can fly')
    ax.hlines(l0, .5, 6.5, color=TRUCK, lw=2, label='radius: some parcels cannot fly')
    for name, parcels, dist, clear in [('A', 1, 1.0, True), ('B', 4, 1.0, True), ('C', 4, .6, True),
                                       ('D', 3, .3, False), ('E', 2, .9, True)]:
        r = min(l0 + V / (parcels * K), cell) if clear else l0
        fly = dist <= r
        ax.scatter(parcels, dist, s=70, marker='o' if clear else 's', zorder=5,
                   color=DRONE if fly else TRUCK, edgecolor='white', lw=.8)
        ax.annotate(name, (parcels, dist), xytext=(6, 3), textcoords='offset points', fontsize=10, weight='bold')
    ax.set(xlim=(.5, 7), ylim=(0, 2.), xticks=steps, xlabel='Parcels at the address, $n$',
           ylabel='Distance from hub [km]', title='(a) Worked example')
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], marker='o', ls='', color=DRONE, label='address served by drone'),
                Line2D([], [], marker='o', ls='', color=TRUCK, label='address stays on truck')]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(.5, -.2), ncol=2,
              columnspacing=1)

    ax = axes[1]
    colors = ['#9ecae1', '#4292c6', '#08519c', '#08306b']
    for wage, color in zip([35, 45, 55, 65], colors):
        prof, base, saving, _ = profile(model(wage, EXAMPLE_HUBS))
        ns = [k for k in sorted(prof) if k <= 8]
        ax.plot(ns, [prof[k] for k in ns], marker='o', ms=4, color=color, lw=1.6, label=f'{wage} USD/h')
        ax.plot([.6, 8.4], [base, base], color=color, lw=1, ls=':')
    ax.axhline(model(45, EXAMPLE_HUBS).L, color='.55', lw=.9, ls=':')
    ax.set(xlim=(.5, 8.5), ylim=(0, 1.8), xticks=range(1, 9), xlabel='Parcels at a clearable address, $n$',
           ylabel='Radius [km]', title=f'(b) Amazon-calibrated, {EXAMPLE_HUBS} hubs')
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color='.4', ls=':', label='non-clearable\naddresses')]
    ax.legend(handles=handles, title='Truck wage', fontsize=8, title_fontsize=8, frameon=False,
              loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, columnspacing=1)
    fig.subplots_adjust(wspace=.3)
    for suffix in ['pdf', 'png']:
        fig.savefig(ROOT / 'figures' / f'rule_curve.{suffix}', dpi=180, bbox_inches='tight')


def lloyd(n, side, rng, iters=60):
    pts = rng.uniform(0, side, (20000, 2))
    sites = rng.uniform(0, side, (n, 2))
    for _ in range(iters):
        lab = np.argmin(((pts[:, None] - sites[None]) ** 2).sum(-1), axis=1)
        sites = np.array([pts[lab == i].mean(0) for i in range(n)])
    return sites


def hub_plan():
    hubs = np.arange(1, 21)
    result = {}
    for wage in [30, 40, 45, 65]:
        rows = []
        for N in hubs:
            m = model(wage, N)
            prof, base, saving, a = profile(m)
            rows.append(dict(N=int(N), cell=m.L, saving=saving, prof=prof, base=base))
        result[wage] = rows
    fig = plt.figure(figsize=(7.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.75], hspace=.4, wspace=.3)
    ax = fig.add_subplot(gs[0, 0])
    for (wage, rows), color in zip(result.items(), ['#bdbdbd', '#969696', DRONE, INK]):
        s = np.array([r['saving'] for r in rows])
        ax.plot(hubs, s, color=color, lw=1.7, label=f'{wage} USD/h')
        k = int(np.argmax(s))
        if s[k] > 0:
            ax.scatter(hubs[k], s[k], color=color, zorder=5, s=25)
    ax.axhline(0, color='k', lw=.7)
    ax.set(xlabel='Number of hubs in 50 km$^2$', ylabel='Saving vs truck-only [%]', ylim=(-12, 25),
           title='(a) Entry and hub count')
    ax.legend(fontsize=8, frameon=False, ncol=2, loc='upper right')
    ax = fig.add_subplot(gs[0, 1])
    rows = result[45]
    ax.plot(hubs, [r['cell'] for r in rows], color='.5', lw=1, ls=':', label='cell radius')
    for npar, color in zip([1, 3, 4, 6], ['#08306b', '#2171b5', '#6baed6', '#c6dbef']):
        ax.plot(hubs, [r['prof'][npar] for r in rows], color=color, lw=1.8, label=f'{npar} parcel' + ('s' if npar > 1 else ''))
    best = hubs[int(np.argmax([r['saving'] for r in rows]))]
    ax.axvline(best, color=DRONE, lw=.8, ls='--')
    ax.text(best + .5, .2, f'best: {best} hubs', fontsize=8, color=DRONE)
    ax.set(xlabel='Number of hubs in 50 km$^2$', ylabel='Radius [km]', ylim=(0, 2.6),
           title='(b) Radii at 45 USD/h')
    ax.legend(fontsize=8, frameon=False, loc='upper right')

    ax = fig.add_subplot(gs[1, :])
    rng = np.random.default_rng(7)
    side = np.sqrt(AREA)
    m = model(45, int(best))
    rule, _ = m.rule_pav()
    # The model's circular cell stands in for each hub's actual service area.
    # On the map a hub serves its nearest-hub (Voronoi) area, so radii are the
    # rule's values before the circular-cell cap, capped only by drone range.
    reach = np.minimum(m.radii_before_cap(rule), m.lR)
    sites = lloyd(int(best), side, rng)
    pi = np.array([c.share for c in CLASSES])
    n_addr = round(AREA * DENSITY / sum(c.share * c.parcels for c in CLASSES))   # one planning day
    xy = rng.uniform(0, side, (n_addr, 2))
    cls = rng.choice(len(CLASSES), n_addr, p=pi)
    dist = np.min(np.linalg.norm(xy[:, None] - sites[None], axis=2), axis=1)
    clear = np.array([CLASSES[j].clearable for j in cls])
    served = dist <= reach[cls]
    g = np.linspace(0, side, 600)
    X, Y = np.meshgrid(g, g)
    lab = np.argmin((X[..., None] - sites[:, 0]) ** 2 + (Y[..., None] - sites[:, 1]) ** 2, axis=2)
    ax.contour(X, Y, lab, levels=np.arange(int(best)) + .5, colors='.45', linewidths=.6)
    r4 = float(reach[next(j for j, c in enumerate(CLASSES) if c.clearable and c.parcels == 4)])
    for s in sites:
        ax.add_patch(Circle(s, r4, facecolor=DRONE, alpha=.07, edgecolor=DRONE, lw=.7, ls='--'))
    cats = [(clear & served, DRONE, 'o', 'cleared by drone'),
            (clear & ~served, TRUCK, 'o', 'clearable, but beyond its radius'),
            (~clear, '.6', 's', 'not clearable: truck')]
    for mask, color, marker, label in cats:
        ax.scatter(*xy[mask].T, s=7, color=color, marker=marker, label=f'{label} ({mask.mean():.1%})', lw=0)
    ax.scatter(*sites.T, marker='D', s=45, color=INK, zorder=5, label=f'hub ({best} in total)')
    ax.plot([], [], color='.45', lw=.8, label='service area of a hub')
    ax.add_patch(Circle((-9, -9), .1, facecolor=DRONE, alpha=.15, edgecolor=DRONE, ls='--', label=f'reach for 4-parcel\naddresses ({r4:.2f} km)'))
    ax.set(aspect='equal', xlim=(0, side), ylim=(0, side), xlabel='km', ylabel='km')
    ax.set_title(f'(c) Best network at 45 USD/h, {n_addr} sampled addresses', fontsize=10)
    ax.legend(fontsize=8.5, frameon=False, loc='center left', bbox_to_anchor=(1.03, .5), markerscale=1.6)
    cleared_by_n = {int(CLASSES[j].parcels): float(served[(cls == j)].mean()) for j in range(len(CLASSES))
                    if CLASSES[j].clearable and CLASSES[j].parcels <= 6 and (cls == j).any()}
    left = [(int(CLASSES[j].parcels), round(float(d), 2)) for j, d, c, f in zip(cls, dist, clear, served) if c and not f]
    from collections import Counter
    print('addresses', n_addr, 'clearable', int(clear.sum()), 'left on trucks by parcels', sorted(Counter(n for n, _ in left).items()), 'farthest', round(float(dist.max()), 2))
    print('map reach', {int(c.parcels): round(float(r), 2) for c, r in zip(CLASSES, reach) if c.clearable and c.parcels <= 6},
          'cleared share by n', {k: round(v, 2) for k, v in cleared_by_n.items()})
    for suffix in ['pdf', 'png']:
        fig.savefig(ROOT / 'figures' / f'hub_plan.{suffix}', dpi=180, bbox_inches='tight')
    summary = {w: [dict(N=r['N'], cell=round(r['cell'], 3), saving=round(r['saving'], 3),
                        prof={k: round(v, 3) for k, v in r['prof'].items() if k <= 6}) for r in rows]
               for w, rows in result.items()}
    (ROOT / 'data/hub_plan_figure.json').write_text(json.dumps(summary, indent=1))
    for w, rows in result.items():
        k = int(np.argmax([r['saving'] for r in rows]))
        print(w, 'best', rows[k]['N'], round(rows[k]['saving'], 2), 'cell', round(rows[k]['cell'], 2))


if __name__ == '__main__':
    rule_curve()
    hub_plan()
