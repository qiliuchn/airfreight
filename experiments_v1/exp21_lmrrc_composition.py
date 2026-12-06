"""R1-R2 of notes/46: real address composition and stop vs parcel time (LMRRC).

R1. For each of 27 eligibility scenarios: eligible parcel share, share of stops
drones can clear, share of eligible parcels at clearable stops, and the class
shares (n, k) by metro used by airfreight.clearance.

R2. Planned stop service time against parcel count. Amazon allocates a stop's
planned time equally among its packages (checked here), so only stop totals
are used: means and medians by n, and OLS with zone fixed effects and
route-clustered standard errors, pooled and by metro.

Run: .venv/bin/python experiments_v1/exp21_lmrrc_composition.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import lmrrc

OUT = ROOT / 'data/lmrrc_composition.json'


def composition(routes, stops, packages):
    grid = lmrrc.rule_grid()
    metro_of = routes.set_index('route_id')['metro']
    rows, base_classes = [], {}
    for name, rule in grid.items():
        elig = rule.eligible(packages)
        comp = lmrrc.stop_composition(packages, elig)
        comp['metro'] = comp['route_id'].map(metro_of)
        for metro, c in [('All', comp)] + list(comp.groupby('metro')):
            parcels = c['n'].sum()
            rows.append(dict(rule=name, metro=metro, stops=int(len(c)), parcels=int(parcels),
                             eligible_parcel_share=float(c['k'].sum() / parcels),
                             clearable_stop_share=float(c['clearable'].mean()),
                             eligible_at_clearable_share=float(c.loc[c['clearable'], 'k'].sum() / max(c['k'].sum(), 1)),
                             clearable_by_n={int(n): float(s) for n, s in
                                             c[c['clearable']].groupby('n').size().div(len(c)).head(8).items()}))
            if name == lmrrc.BASE_RULE:
                t = lmrrc.class_shares(c)
                base_classes[metro] = t[['n_class', 'k_class', 'n', 'k', 'share', 'clearable']].round(6).to_dict('records')
    return rows, base_classes


def stop_times(routes, stops, packages):
    comp = lmrrc.stop_composition(packages, np.zeros(len(packages), bool))
    comp = comp.merge(stops[['route_id', 'stop_id', 'zone_id']], on=['route_id', 'stop_id'], how='left')
    comp = comp.merge(routes[['route_id', 'station', 'metro']], on='route_id')
    comp['zone_key'] = comp['station'] + '|' + comp['zone_id'].fillna('NA').astype(str)
    comp['time_window'] = comp['time_window'].astype(float)
    # Equal-allocation check on per-package planned times.
    g = packages.groupby(['route_id', 'stop_id'])['service_s']
    size, std = g.transform('size'), g.transform('std')
    equal_share = float((std[size > 1] < 1e-6).groupby([packages['route_id'][size > 1],
                                                        packages['stop_id'][size > 1]]).first().mean())
    by_n = comp.groupby('n')['service_s'].agg(['mean', 'median', 'size']).head(10)
    out = dict(equal_allocation_share=equal_share,
               by_n={int(n): dict(mean_s=float(r['mean']), median_s=float(r['median']), stops=int(r['size']))
                     for n, r in by_n.iterrows()},
               regressions={})
    specs = {
        'pooled_ols': dict(fe='const', controls=()),
        'zone_fe': dict(fe='zone_key', controls=()),
        'zone_fe_controls': dict(fe='zone_key', controls=('volume_l', 'time_window')),
    }
    comp['const'] = 0
    for name, sp in specs.items():
        out['regressions'][name] = lmrrc.stop_time_regression(comp, sp['fe'], sp['controls'])
        small = comp[comp['n'] <= 4]
        out['regressions'][name + '_n_le_4'] = lmrrc.stop_time_regression(small, sp['fe'], sp['controls'])
    out['by_metro'] = {}
    for metro, c in comp.groupby('metro'):
        fit = lmrrc.stop_time_regression(c, 'zone_key', ('volume_l', 'time_window'))
        fit4 = lmrrc.stop_time_regression(c[c['n'] <= 4], 'zone_key', ('volume_l', 'time_window'))
        m = c.groupby('n')['service_s'].median()
        out['by_metro'][metro] = dict(fit=fit, fit_n_le_4=fit4, median_n1=float(m.get(1)), median_n2=float(m.get(2)),
                                      median_n3=float(m.get(3)), mean_n1=float(c.loc[c['n'] == 1, 'service_s'].mean()))
    return out, comp


def figures(rows, times, comp):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    base = [r for r in rows if r['rule'] == lmrrc.BASE_RULE and r['metro'] != 'All']
    metros = [r['metro'] for r in base]
    bottom = np.zeros(len(base))
    for n, color in zip(range(1, 5), ['#1f5f7a', '#3f8fae', '#7bbcd5', '#bfe0ec']):
        vals = np.array([r['clearable_by_n'].get(n, 0.) for r in base]) * 100
        axes[0].bar(metros, vals, bottom=bottom, color=color, label=f'{n} parcel' + ('s' if n > 1 else ''))
        bottom += vals
    axes[0].set_ylabel('Stops drones can clear (%)')
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].set_ylim(0, 85)
    axes[0].legend(fontsize=8, frameon=False, ncol=2, loc='upper center')
    axes[0].set_title('Clearable stops by parcel count\n(base eligibility rule)', fontsize=10)
    ns = np.arange(1, 9)
    for metro, c in comp.groupby('metro'):
        med = c.groupby('n')['service_s'].median().reindex(ns)
        axes[1].plot(ns, med.values, marker='o', ms=3, label=metro)
    axes[1].set_xlabel('Parcels at the stop')
    axes[1].set_ylabel('Median planned stop time (s)')
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_title('Planned service time per stop', fontsize=10)
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/lmrrc_composition.pdf', bbox_inches='tight')
    fig.savefig(ROOT / 'figures/lmrrc_composition.png', dpi=180, bbox_inches='tight')
    plt.close(fig)


def main():
    routes, stops, packages = lmrrc.load_tables()
    rows, classes = composition(routes, stops, packages)
    times, comp = stop_times(routes, stops, packages)
    figures(rows, times, comp)
    summary = dict(
        data=dict(routes=int(len(routes)), dropoff_stops=int(len(stops)), packages=int(len(packages)),
                  stops_with_packages=int(len(comp)), packages_per_stop=float(len(packages) / len(comp)),
                  missing_dimensions=int((~packages['dims_ok']).sum()),
                  time_window_share=float(packages['time_window'].mean()),
                  metros=routes['metro'].value_counts().to_dict()),
        composition=rows, base_rule_class_shares=classes, stop_times=times)
    OUT.write_text(json.dumps(summary, indent=1))
    base = [r for r in rows if r['rule'] == lmrrc.BASE_RULE]
    print(json.dumps(dict(base=base, stop_times={k: v for k, v in times.items() if k != 'by_metro'}), indent=1))


if __name__ == '__main__':
    main()
