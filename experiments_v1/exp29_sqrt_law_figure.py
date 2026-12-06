"""Figure: does removing stops shorten real routes as the square-root law predicts?

Reads data/lmrrc_stop_value.json (exp23). (a) Share of local driving saved
against share of stops removed: the prediction 1 - sqrt(1 - x), the mean over
3,052 evaluation routes for six removal scenarios (driver's order, removed stops
skipped), the resequenced subsample, and individual routes of that subsample.
(b) Driving saved per removed stop, against the prediction
dbar (1 - sqrt(1 - x)) / x, which lies between dbar/2 and dbar.

Run: .venv/bin/python experiments_v1/exp29_sqrt_law_figure.py
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
LABELS = {'random_10': 'random', 'random_30': 'random', 'random_50': 'random', 'random_70': 'random',
          'single_parcel_clearable': 'single-parcel clearable', 'all_clearable': 'all clearable'}


def main():
    data = json.loads((ROOT / 'data/lmrrc_stop_value.json').read_text())
    s = data['summary']
    x = np.linspace(1e-3, .95, 200)
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.95))
    ax = axes[0]
    rs = data['reseq']
    route_handles = []
    for scenario, marker, shade, label in [
        ('random_30', 'o', '.35', 'One route, random 30%'),
        ('all_clearable', 'D', '.71', 'One route, all clearable'),
    ]:
        rows = [r for r in rs if r['scenario'] == scenario]
        route_handles.append(ax.scatter(
            [r['share'] for r in rows],
            [r['local_saved_skip'] / r['local_s'] for r in rows],
            s=6, color=shade, marker=marker, lw=0, label=label,
        ))
    ax.plot(x, 1 - np.sqrt(1 - x), color=INK, lw=1.8, label=r'Prediction $1-\sqrt{1-z}$')
    ax.plot(x, x / 2, color='.5', lw=.8, ls=':', label=r'Reference $z/2$')
    ax.legend(handles=ax.lines, fontsize=8, frameon=False, loc='upper left')
    for name, label in LABELS.items():
        g = s[name]
        marker = 'o' if label == 'random' else ('s' if label.startswith('single') else 'D')
        ax.scatter(g['mean_share'], g['local_fraction_saved'], s=40, marker=marker, color=DRONE,
                   edgecolor='white', zorder=5)
    for name, g in s['resequenced'].items():
        x0 = float(np.mean([r['share'] for r in rs if r['scenario'] == name]))
        ax.scatter(x0, g['local_fraction_saved_reseq'], s=90, marker='^', facecolors='none',
                   edgecolors=TRUCK, linewidths=1.15, zorder=6)
    from matplotlib.lines import Line2D
    handles = route_handles + [
        Line2D([], [], marker='o', ls='', color=DRONE, label='Mean, random removal'),
        Line2D([], [], marker='s', ls='', color=DRONE, label='Mean, single-parcel clearable'),
        Line2D([], [], marker='D', ls='', color=DRONE, label='Mean, all clearable'),
        Line2D([], [], marker='^', ls='', color=TRUCK, markerfacecolor='none', label='Mean, both routes re-optimized'),
    ]
    fig.legend(handles=handles, fontsize=8, frameon=False, loc='lower center', ncol=3,
               handlelength=1.2, columnspacing=1.4, scatterpoints=1, markerscale=1.15)
    ax.set(xlim=(0, .9), ylim=(0, .75), xlabel='Share of stops removed, $z$',
           ylabel='Share of local driving time saved', title='(a) Local driving time saved')
    ax.title.set_fontsize(10)

    ax = axes[1]
    dbar = s['all_clearable']['dbar_s']
    ax.plot(x, dbar * (1 - np.sqrt(1 - x)) / x, color=INK, lw=1.8, label=r'Prediction $\bar d\,(1-\sqrt{1-z})/z$')
    ax.axhline(dbar, color='.5', lw=.8, ls=':')
    ax.axhline(dbar / 2, color='.5', lw=.8, ls=':')
    ax.text(.02, dbar + 1, r'$\bar d=%.0f$ s, mean local driving per stop' % dbar, fontsize=8, color='.35')
    ax.text(.02, dbar / 2 - 4, r'$\bar d/2$', fontsize=8, color='.35')
    for name, label in LABELS.items():
        g = s[name]
        marker = 'o' if label == 'random' else ('s' if label.startswith('single') else 'D')
        ax.scatter(g['mean_share'], g['local_saved_per_stop_s'], s=40, marker=marker, color=DRONE,
                   edgecolor='white', zorder=5)
    ax.set(xlim=(0, .9), ylim=(20, 62), xlabel='Share of stops removed, $z$',
           ylabel='Local driving saved per removed stop [s]', title='(b) Saving per removed stop')
    ax.title.set_fontsize(10)
    ax.legend(fontsize=8, frameon=False, loc='lower right')
    fig.tight_layout(w_pad=2, rect=(0, .14, 1, 1))
    for suffix in ['pdf', 'png']:
        fig.savefig(ROOT / 'figures' / f'lmrrc_sqrt_law.{suffix}', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    main()
