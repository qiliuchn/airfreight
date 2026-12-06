"""Short-paper setting and radius comparison; uses the original draw and saved plans."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments_v1.exp20_multiclass_routing import CLASSES, draw


def main():
    demand, classes = draw(0)
    rows = json.loads((ROOT / 'data/multiclass_routing.json').read_text())['rows']
    plans = {r['policy']: r for r in rows
             if r['replicate'] == 0 and r['wage'] == 45 and r['supervision'] == 8}
    inverse = np.asarray(plans['analytic_inverse_rule']['radii'])
    two = np.asarray(plans['analytic_two_radius']['radii'])
    limit = max(plans['all_eligible']['radii'])
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.2, 4.7), layout='constrained',
                                 gridspec_kw={'width_ratios': [1, 1.12]})
    for mask, color, marker, label in [
        (classes < 4, '#007f78', 'o', 'Clearable'),
        (classes >= 4, '#858585', '^', 'Mixed'),
    ]:
        ax.scatter(*demand.xy[mask].T, s=10, c=color, marker=marker,
                   alpha=.78, linewidths=0, label=label)
    ax.add_patch(Circle((0, 0), demand.cell_radius, fill=False, ec='#263d51', lw=1))
    ax.scatter(0, 0, marker='h', s=55, c='#7b2d8e', ec='white', lw=.7, zorder=4)
    ax.annotate('Hub', (0, 0), (.18, -.25), color='#7b2d8e', fontsize=9,
                bbox={'facecolor':'white', 'edgecolor':'none', 'pad':1})
    ax.scatter(*demand.depot, marker='s', s=35, c='#263d51')
    ax.text(.18, -4, 'Truck depot', va='center', fontsize=9)
    # Dimension endpoints align with hub and depot, not the district boundary.
    for y in (0, -4):
        ax.plot([-2.05, 0], [y, y], color='.65', lw=.6, ls='--', zorder=0)
    ax.annotate('', (-2.05, 0), (-2.05, -4),
                arrowprops={'arrowstyle':'<->', 'color':'.35', 'lw':.8})
    ax.text(-2.2, -2.7, '4 km', rotation=90, ha='right', va='center', fontsize=9)
    ax.text(0, 2.0, '440 addresses; 1,003 parcels', ha='center', fontsize=9)
    ax.text(.1, -2.25, 'District: 10 km²\nRadius: 1.78 km', fontsize=9, ha='center')
    ax.set(xlim=(-2.55, 2.05), ylim=(-4.4, 2.35), aspect='equal',
           xlabel='East–west distance [km]', ylabel='North–south distance [km]')
    ax.set_xticks([-2, 0, 2])
    ax.legend(loc='lower center', bbox_to_anchor=(.5, -.28), ncol=2,
              frameon=False, fontsize=9, handletextpad=.3, columnspacing=.8)
    ax.set_title('(a) Demand and fixed network', fontsize=11, pad=12)

    y = np.arange(len(CLASSES))
    names = [f'Clearable: {c.parcels} parcel'+('s' if c.parcels > 1 else '')
             if j < 4 else f'Mixed: {c.parcels} parcels' for j, c in enumerate(CLASSES)]
    labels = [f'{name}\n{c.share:.0%} of addresses' for name, c in zip(names, CLASSES)]
    for radii, offset, color, name in [(inverse, -.17, '#286995', 'Inverse rule'),
                                      (two, .17, '#b56626', 'Two-radius rule')]:
        bx.barh(y + offset, radii, height=.27, color=color, label=name)
        for yi, radius in zip(y + offset, radii):
            bx.text(radius + .04, yi, f'{radius:.2f}', va='center', color=color, fontsize=9)
    bx.axvline(limit, color='.5', lw=.8, ls='--', zorder=0)
    bx.text(limit, -.76, 'Flight limit', ha='center', fontsize=8.5, color='.4',
            bbox={'facecolor':'white', 'edgecolor':'none', 'pad':1})
    bx.set(yticks=y, yticklabels=labels, xlim=(0, 2.08), ylim=(5.55, -.95),
           xlabel='Planned service radius [km]')
    bx.tick_params(axis='y', labelsize=9, length=0, pad=7)
    bx.set_xticks([0, .5, 1, 1.5, 2])
    bx.legend(loc='lower center', bbox_to_anchor=(.5, -.28), ncol=2,
              frameon=False, fontsize=9, handlelength=1.4, columnspacing=.8)
    bx.set_title('(b) Coverage by address class', fontsize=11, pad=12)
    out = ROOT / 'manuscript_short/figures/multiclass_layout'
    for suffix in ('pdf', 'png'):
        fig.savefig(out.with_suffix('.'+suffix), dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Original draw:', len(classes), 'addresses,', demand.parcels.sum(), 'parcels')
    print('Saved radii:', inverse.tolist(), two.tolist())

if __name__ == '__main__':
    main()
