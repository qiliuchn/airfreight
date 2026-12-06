"""Schematic of the inverse parcel-count rule (Figure 2; illustrative, not data).

Left: nested service zones around one hub, one radius per parcel count for
addresses whose parcels can all fly, and a small base radius for addresses that
keep their truck visit. Right: the radii as crossings of the marginal drone
cost D + K l with the truck saving per flight, B_M + V/n.

Run: .venv/bin/python experiments_v1/illustrate_rule_schematic.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Wedge
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
SHADES = {1: '#dceaf0', 2: '#bfdbe6', 3: '#a3cddc', 4: '#88bfd2'}
COUNTS = (1, 2, 3, 4)

# Illustrative inputs: marginal drone cost D + K l, base saving B_M, stop value V.
D, K, BM, V, CELL = .40, .80, .60, 1.28, 1.3
l0 = (BM - D) / K
radius = {n: min(CELL, l0 + V / (n * K)) for n in COUNTS}

fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.3), gridspec_kw={'width_ratios': [1, 1.08]})
ax = axes[0]
ax.add_patch(Circle((0, 0), CELL, facecolor='none', edgecolor='.45', ls='--', lw=.9))
for n in COUNTS:
    ax.add_patch(Circle((0, 0), radius[n], facecolor=SHADES[n], edgecolor='#5b6c78', lw=.7))
ax.add_patch(Circle((0, 0), l0, facecolor='#f3d9c6', edgecolor=TRUCK, lw=.8))
ax.scatter([0], [0], marker='D', s=30, color=INK, zorder=6)
# Radius labels sit on their circles, at angles that keep them apart.
for n, angle in [(1, 200), (2, 222), (3, 188), (4, 247)]:
    r, t = radius[n], np.radians(angle)
    ax.text(r * np.cos(t), r * np.sin(t), rf'$\ell({n})$', ha='center', va='center', fontsize=9.5,
            zorder=7)
t0 = np.radians(-60)
ax.text(l0 * np.cos(t0), l0 * np.sin(t0), r'$\ell_0$', fontsize=9.5, color=TRUCK, ha='center', va='center',
        zorder=7)
ax.text(CELL * .45, -CELL * .98, 'cell edge', fontsize=8.5, color='.35')
# Example addresses, each between two radii: (x, y, parcels, all can fly)
def at(d, angle):
    t = np.radians(angle)
    return d * np.cos(t), d * np.sin(t)
addresses = [(*at(1.175, 100), 1, True), (*at(1.175, 160), 1, True), (*at(.915, 40), 4, True),
             (*at(.45, 60), 4, True), (*at(.915, -30), 2, True), (*at(1.175, -72), 2, True),
             (*at(.915, 10), 3, True), (*at(.45, 160), 3, True), (*at(.15, 125), 3, False),
             (*at(.45, 118), 3, False)]
for x, y, n, clear in addresses:
    d = np.hypot(x, y)
    fly = d <= (radius[n] if clear else l0)
    color = DRONE if fly else TRUCK
    ax.scatter([x], [y], s=120, marker='o' if clear else 's', color=color, edgecolor='white', lw=.7, zorder=5)
    ax.text(x, y, str(n), ha='center', va='center', color='white', fontsize=7.5, weight='bold', zorder=6)
ax.set(aspect='equal', xlim=(-1.45, 1.45), ylim=(-1.45, 1.45))
ax.axis('off')
ax.set_title('(a) Nested service zones around a hub', fontsize=10, pad=8)
# Column 1 describes the markers; column 2 the colours. The numeral entry explains the numbers.
handles = [Line2D([], [], marker='o', ls='', ms=9, color='.45', label='clearable address'),
           Line2D([], [], marker='s', ls='', ms=9, color='.45', label='non-clearable address'),
           Line2D([], [], marker=r'$\mathbf{3}$', ls='', ms=8, color='.3', label='parcels at the address'),
           Line2D([], [], marker='o', ls='', ms=9, color=DRONE, label='served by drone'),
           Line2D([], [], marker='o', ls='', ms=9, color=TRUCK, label='served by truck'),
           Line2D([], [], ls='', marker='', label=' ')]
ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.0), ncol=2, fontsize=8.5,
          frameon=False, handletextpad=.4, columnspacing=1.6)

ax = axes[1]
x = np.linspace(0, 1.5, 200)
ax.plot(x, D + K * x, color='#d62728', lw=2, label=r'drone cost of one flight, $D+K\ell$')
for n, color in [(1, '#08306b'), (2, '#2171b5'), (3, '#4292c6'), (4, '#6baed6')]:
    level = BM + V / n
    ax.axhline(level, color=color, lw=1.5)
    below = n == 4  # keep the V/3 and V/4 labels apart
    ax.text(1.48, level + (-.015 if below else .012), rf'$B_M+V/{n}$' if n > 1 else r'$B_M+V$', ha='right',
            va='top' if below else 'bottom', fontsize=9, color=color)
    r = (level - D) / K
    if r <= CELL:
        ax.plot([r, r], [.25, level], ls=':', color='.4', lw=1)
ax.axhline(BM, color=TRUCK, lw=1.5)
ax.text(1.48, BM + .012, r'$B_M$: truck still stops', ha='right', va='bottom', fontsize=9, color=TRUCK)
ax.plot([l0, l0], [.25, BM], ls=':', color='.4', lw=1)
ax.axvline(CELL, color='.45', ls='--', lw=.9)
ax.text(CELL + .02, .3, 'cell\nedge', fontsize=8.5, color='.35')
ticks = [l0, radius[4], radius[3], radius[2], CELL]
ax.set(xlim=(0, 1.5), ylim=(.25, 2.0), xticks=ticks,
       xticklabels=[r'$\ell_0$', r'$\ell(4)$', r'$\ell(3)$', r'$\ell(2)$', r'$\ell(1)$'], yticks=[],
       xlabel='Distance from hub', ylabel='USD per flight')
ax.legend(loc='upper left', fontsize=8.5, frameon=False)
ax.set_title('(b) Each radius is where a flight stops paying', fontsize=10, pad=8)
fig.subplots_adjust(wspace=.18, bottom=.12, top=.9, left=.02, right=.98)
for suffix in ['pdf', 'png']:
    fig.savefig(ROOT / 'figures' / f'rule_schematic.{suffix}', dpi=180, bbox_inches='tight')
print({n: round(r, 3) for n, r in radius.items()}, 'l0', round(l0, 3))
