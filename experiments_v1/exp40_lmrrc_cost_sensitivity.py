"""Sensitivity of the Amazon results to inputs the data do not give (Section 5.4).

The zoned Amazon plans of exp22 (all five metros, base eligibility rule, calibrated stop and
parcel times, each zone with its own density, address classes, and tour constant) are
recomputed over a grid of three inputs that the route data do not record:

* truck wage, the driver's loaded cost: 15, 25, 35, 45, 65 USD/h (base 45);
* drones per operator: 1, 2, 4, 8, 16, 30 (base 8);
* site cost per hub: 20, 50, 100, 250, 500, 1000 USD/day (base 50).

In each zone every policy chooses its hub count over the zone's area and its entry, as in exp22
(with the zone's station distance and van load);
all-eligible never declines. Savings are aggregated over zones, weighted by truck-only cost.

Run: .venv/bin/python experiments_v1/exp40_lmrrc_cost_sensitivity.py [--figure | --table]
"""
from __future__ import annotations

import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
import exp22_lmrrc_rule as e22

OUT = ROOT / 'data/lmrrc_cost_sensitivity.json'
WAGES = (15., 25., 35., 45., 65.)
SPANS = (1., 2., 4., 8., 16., 30.)
SITES = (20., 50., 100., 250., 500., 1000.)
BASE = dict(wage=45., mu=8., site=50.)   # the Section 5.4 inputs
ZONES = json.loads(e22.ZONES_FILE.read_text())['zones']


def one(args):
    wage, mu, site = args
    res = []
    for z in ZONES:
        s_T, s_p = e22.timings(z['metro'])['calibrated']
        sc = e22.zone_scenario(z, wage, s_T, s_p, mu=mu).vary(hub__cost_per_day=site)
        r = e22.evaluate(e22.zone_classes(z, lmrrc.BASE_RULE), sc)
        rec = dict(label=z['label'], metro=z['metro'], parcels=z['parcels'], truck_only_cost=r['truck_only_cost'])
        for p in e22.POLICY_KEYS:
            rec[p] = {k: r[p][k] for k in ('active', 'hubs', 'hub_density', 'saving_percent', 'flown_share')}
        res.append(rec)
    agg = e22.aggregate(res)
    return dict(wage=wage, mu=mu, site=site, zones=res,
                **{p: {k: agg[p][k] for k in ('saving_percent', 'zones_entered', 'entered_parcel_share')}
                   for p in e22.POLICY_KEYS})


def run():
    grid = list(itertools.product(WAGES, SPANS, SITES))
    with Pool() as pool:
        rows = pool.map(one, grid, chunksize=2)
    OUT.write_text(json.dumps(dict(wages=WAGES, spans=SPANS, sites=SITES, base=BASE, rows=rows), indent=1))
    table()


def table():
    d = json.loads(OUT.read_text())
    rows = {(r['wage'], r['mu'], r['site']): r for r in d['rows']}
    print('Inverse rule saving [%] (zones entered of 13), all metros')
    for wage in d['wages']:
        print(f'truck wage {wage:.0f} USD/h; rows: drones per operator; columns: site cost', d['sites'])
        for mu in d['spans']:
            print(f'{mu:5.0f}', ' '.join(f"{rows[wage, mu, s]['inverse_rule']['saving_percent']:6.2f}({rows[wage, mu, s]['inverse_rule']['zones_entered']:2d})"
                                         for s in d['sites']))
    b = BASE
    print('one factor at a time around the base', b)
    for key, values in (('wage', d['wages']), ('mu', d['spans']), ('site', d['sites'])):
        for v in values:
            k = dict(b, **{key: v})
            r = rows[k['wage'], k['mu'], k['site']]
            print(key, v, {p: round(r[p]['saving_percent'], 2) for p in e22.POLICY_KEYS})


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8.5, 'pdf.fonttype': 42})
    d = json.loads(OUT.read_text())
    rows = {(r['wage'], r['mu'], r['site']): r for r in d['rows']}
    wages = d['wages']
    fig, axes = plt.subplots(1, len(wages), figsize=(11, 2.9), sharey=True)
    vmax = max(r['inverse_rule']['saving_percent'] for r in d['rows'])
    cmap = plt.get_cmap('Blues').copy()
    for ax, wage in zip(axes, wages):
        z = np.array([[rows[wage, mu, s]['inverse_rule']['saving_percent'] for s in d['sites']] for mu in d['spans']])
        shown = np.where(z > 0, z, np.nan)
        cmap.set_bad('white')
        ax.imshow(shown, cmap=cmap, vmin=0, vmax=vmax, origin='lower', aspect='auto')
        for i, mu in enumerate(d['spans']):
            for j, s in enumerate(d['sites']):
                v = z[i, j]
                ax.text(j, i, '–' if v <= 0 else f'{v:.1f}', ha='center', va='center', fontsize=6.6,
                        color='white' if v > .55 * vmax else '#263d51')
        bj, bi = d['sites'].index(BASE['site']), d['spans'].index(BASE['mu'])
        if wage == BASE['wage']:
            ax.add_patch(plt.Rectangle((bj - .5, bi - .5), 1, 1, fill=False, ec='#c2378a', lw=1.6))
        ax.set_xticks(range(len(d['sites'])), [f'{s:.0f}' for s in d['sites']], fontsize=7, rotation=45)
        ax.set_yticks(range(len(d['spans'])), [f'{m:.0f}' for m in d['spans']], fontsize=7)
        ax.set_title(f'Truck wage {wage:.0f} USD/h', fontsize=8.5)
        ax.set_xlabel('Site cost [USD/day per hub]', fontsize=7.5)
    axes[0].set_ylabel('Drones per operator')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/lmrrc_cost_sensitivity.{ext}', dpi=220, bbox_inches='tight')


if __name__ == '__main__':
    if '--figure' in sys.argv:
        figure()
    elif '--table' in sys.argv:
        table()
    else:
        run()
        figure()
