"""Schematic of the operating setting in Section 3 (illustrative, not data).

One depot outside the district at distance r; drone hubs inside the district,
one per cell; delivery tours drive a stem to the district and visit the
addresses left on trucks; replenishment trips carry the parcels that will fly
from the depot to the hubs; drones fly out and back from each hub.

Run: .venv/bin/python experiments_v1/illustrate_operations.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42})
DRONE, TRUCK, RESTOCK, INK = '#146987', '#b65c22', '#6b7f2a', '#263d51'

rng = np.random.default_rng(7)
HUBS = [(-1.5, 1.5), (1.5, 1.5), (-1.5, -1.5), (1.5, -1.5)]
CELL, RADIUS = 1.5, 1.05
DEPOT = (0.0, -5.2)

fig, ax = plt.subplots(figsize=(6.6, 6.4))
ax.add_patch(Rectangle((-3, -3), 6, 6, facecolor='#f6f4ef', edgecolor='.35', lw=1.0))
ax.text(-2.92, 2.82, 'district (area $A$, density $\\delta$)', fontsize=9, va='top', color='.3')
for i, (hx, hy) in enumerate(HUBS):
    ax.add_patch(Rectangle((hx - CELL, hy - CELL), 2 * CELL, 2 * CELL, facecolor='none', edgecolor='.6', ls=':', lw=.8))
    ax.add_patch(Circle((hx, hy), RADIUS, facecolor='#d8eaf0', edgecolor='#5b6c78', lw=.6, alpha=.8))

# Addresses: drones serve those inside the drone radius whose parcels can all fly.
pts = rng.uniform(-2.8, 2.8, size=(48, 2))
clear = rng.random(len(pts)) < .85
hub_of = np.array([np.argmin([np.hypot(*(p - h)) for h in HUBS]) for p in pts])
dist = np.array([np.hypot(*(p - HUBS[k])) for p, k in zip(pts, hub_of)])
fly = clear & (dist <= RADIUS)
for p, k in zip(pts[fly], hub_of[fly]):
    ax.plot([HUBS[k][0], p[0]], [HUBS[k][1], p[1]], color=DRONE, lw=.8, alpha=.85, zorder=3)
ax.scatter(*pts[fly].T, s=22, color=DRONE, edgecolor='white', lw=.5, zorder=4)
ax.scatter(*pts[~fly].T, s=26, marker='s', color=TRUCK, edgecolor='white', lw=.5, zorder=4)

# Delivery tours: sweep the truck addresses into two tours, then 2-opt each.
def two_opt(path):
    improved = True
    while improved:
        improved = False
        for i in range(1, len(path) - 2):
            for j in range(i + 1, len(path) - 1):
                a, b, c, d = path[i - 1], path[i], path[j], path[j + 1]
                if np.hypot(*(a - c)) + np.hypot(*(b - d)) < np.hypot(*(a - b)) + np.hypot(*(c - d)) - 1e-9:
                    path[i:j + 1] = path[i:j + 1][::-1].copy()
                    improved = True
    return path


truck = pts[~fly]
for side, entry in ((truck[:, 0] < 0, (-.3, -3)), (truck[:, 0] >= 0, (.3, -3))):
    sub = truck[side]
    order = sub[np.argsort(np.arctan2(sub[:, 1] + 3, sub[:, 0]))]
    path = two_opt(np.vstack([entry, order, entry]))
    ax.plot(*np.vstack([DEPOT, path, DEPOT]).T, color=TRUCK, lw=1.1, alpha=.9, zorder=2)

# Replenishment trip: depot -> four hubs -> depot.
loop = np.array([DEPOT, (0.15, -3), HUBS[3], HUBS[1], HUBS[0], HUBS[2], (0.15, -3), DEPOT])
loop[2:-2] += [[.12, .12]]
ax.plot(*loop.T, color=RESTOCK, lw=1.6, ls=(0, (5, 3)), zorder=2.5)

ax.scatter(*np.array(HUBS).T, marker='D', s=70, color=INK, zorder=6)
ax.scatter([DEPOT[0]], [DEPOT[1]], marker='s', s=160, color='black', zorder=6)
ax.text(DEPOT[0] + .35, DEPOT[1], 'depot\n(all parcels start here)', va='center', fontsize=9)

# Dimension labels.
ax.add_patch(FancyArrowPatch((-1.2, DEPOT[1]), (-1.2, 0), arrowstyle='<->', mutation_scale=10, color='.25', lw=.8))
ax.text(-1.3, -3.7, '$r$', ha='right', fontsize=11)
ax.text(-1.3, -4.45, 'stem $M=2\\tau r$\nper tour', ha='right', fontsize=8.5, color='.3')
h = HUBS[1]
ax.annotate('', xy=(h[0] + RADIUS * np.cos(.6), h[1] + RADIUS * np.sin(.6)), xytext=h,
            arrowprops=dict(arrowstyle='->', color=INK, lw=.8))
ax.text(h[0] + .55, h[1] + .1, '$\\ell$', fontsize=11, color=INK)
ax.text(2.95, -2.93, 'cell (radius $L_\\rho$)', fontsize=8, color='.4', ha='right', va='bottom')

handles = [Line2D([], [], marker='D', ls='', ms=7, color=INK, label='drone hub (density $\\rho$)'),
           Line2D([], [], color=DRONE, lw=1, marker='o', ms=4, label='drone flight, hub to address and back'),
           Line2D([], [], color=TRUCK, lw=1.1, marker='s', ms=4, label='delivery tour, depot to addresses left on trucks'),
           Line2D([], [], color=RESTOCK, lw=1.6, ls=(0, (5, 3)), label='replenishment trip, depot to hubs')]
ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, -.01), ncol=2, fontsize=8.3, frameon=False,
          handlelength=2.4, columnspacing=1.2)
ax.set(aspect='equal', xlim=(-3.3, 3.3), ylim=(-5.6, 3.2))
ax.axis('off')
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(ROOT / 'figures' / f'operations_schematic.{ext}', dpi=220, bbox_inches='tight')
print('saved figures/operations_schematic')
