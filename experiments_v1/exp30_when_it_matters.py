"""Figure: when does distinguishing addresses by the stops they remove matter?

For truck wages from 25 to 95 USD/h, the analytical model (all-metro Amazon
address classes, 50 km2, 100 parcels/km2/day, hub count optimized over 1..40,
as in exp22) gives the best saving of three policies: a common radius, two
radii, and the inverse rule. Two timings are compared: the Amazon calibration
(s_T = 44 s, s_p = 42 s, measured density, matched k) and the synthetic high stop-time inputs
(s_T = 90 s, s_p = 15 s, k = 0.72).

Writes data/when_it_matters.json and figures/when_it_matters.pdf.
Run: .venv/bin/python experiments_v1/exp30_when_it_matters.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from exp22_lmrrc_rule import (DENSITY, DENSITY_PAPER, K_PAPER, K_ROUTE, SITE, classes_for, evaluate, geometry, metro_zones,
                              scenario, timings, with_geometry)

OUT = ROOT / 'data/when_it_matters.json'
WAGES = list(range(25, 100, 5))
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'


def compute():
    classes = classes_for('All', lmrrc.BASE_RULE)
    t = timings('All')
    cases = {'calibrated': (*t['calibrated'], DENSITY, K_ROUTE), 'synthetic': (90., 15., DENSITY_PAPER, K_PAPER)}
    rows = []
    for name, (s_T, s_p, density, k) in cases.items():
        for w in WAGES:
            sc = scenario(float(w), s_T, s_p, density=density, site=SITE).vary(zone__k_local=k)
            if name == 'calibrated':      # all metros as one zone, with their area, station distance, and van load
                sc = with_geometry(sc, geometry(metro_zones('All')))
            res = evaluate(classes, sc)
            row = dict(timing=name, wage=w, s_T=s_T, s_p=s_p,
                       **{p: res[p]['saving_percent'] for p in ('common_radius', 'two_radii', 'inverse_rule', 'all_eligible')},
                       hub_density={p: res[p]['hub_density'] for p in ('common_radius', 'two_radii', 'inverse_rule', 'all_eligible')})
            rows.append(row)
            print(name, w, {p: round(row[p], 2) for p in ('common_radius', 'two_radii', 'inverse_rule', 'all_eligible')}, row['hub_density'],
                  flush=True)
    OUT.write_text(json.dumps(dict(wages=WAGES, rows=rows), indent=1))


def draw():
    rows = json.loads(OUT.read_text())['rows']
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4))
    titles = {'calibrated': '(a) Amazon-calibrated: 44 s per stop, 42 s per parcel',
              'synthetic': '(b) Synthetic: 90 s per stop, 15 s per parcel'}
    for ax, timing in zip(axes, ['calibrated', 'synthetic']):
        r = [x for x in rows if x['timing'] == timing]
        w = [x['wage'] for x in r]
        ax.plot(w, [x['inverse_rule'] for x in r], color=INK, lw=2, label='inverse rule')
        ax.plot(w, [x['two_radii'] for x in r], color=DRONE, lw=1.5, ls='--', label='two-radius rule')
        ax.plot(w, [x['common_radius'] for x in r], color=TRUCK, lw=1.5, label='common-radius')
        ax.plot(w, [x['all_eligible'] for x in r], color='#8a929a', lw=1.3, ls=':', label='all-eligible')
        ax.fill_between(w, [x['common_radius'] for x in r], [x['inverse_rule'] for x in r], color=DRONE, alpha=.12,
                        label='gain from distinguishing\naddresses')
        ax.axhline(0, color='k', lw=.6)
        ax.set(xlabel='Truck wage [USD/h]', xlim=(25, 95), ylim=(-12, 36))
        ax.axhline(0, color='.6', lw=.6)
        ax.set_title(titles[timing], fontsize=9.5)
    axes[0].set_ylabel('Saving vs truck-only [%]')
    axes[0].legend(fontsize=8, frameon=False, loc='upper left')
    fig.tight_layout(w_pad=2)
    for suffix in ['pdf', 'png']:
        fig.savefig(ROOT / 'figures' / f'when_it_matters.{suffix}', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    if '--draw' not in sys.argv:
        compute()
    draw()
