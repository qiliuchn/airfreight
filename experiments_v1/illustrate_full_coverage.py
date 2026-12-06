"""Why the longest radius reaches the cell edge at the best hub density.

(a) Four hubs in a 50 km2 district with a 1.5 km service disk leave gaps between
hubs (schematic hub positions). (b) Seven hubs bring the equivalent circular
cell radius close to the service radius; geometric gaps remain on the map.
(c) Net saving against hub count, Amazon calibration at 45 USD/h, from the
model: radii are fixed, the longest at 1.5 km, and cut back to the cell radius
once the cells become smaller than a radius, up to 60 hubs. The dashed line
continues the scaling formula Omega A - sqrt(Omega) R of Proposition 5 from four
hubs.

Run: .venv/bin/python experiments_v1/illustrate_full_coverage.py
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import AREA, K_ROUTE, classes_for, scenario, timings

plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
DISK, GAP = '#b5d8e4', '#f3d9c6'
RADIUS = 1.5
SIDE = math.sqrt(AREA)


def lloyd(n, rng, iters=80):
    pts = rng.uniform(0, SIDE, (20000, 2))
    sites = rng.uniform(0, SIDE, (n, 2))
    for _ in range(iters):
        lab = np.argmin(((pts[:, None] - sites[None]) ** 2).sum(-1), axis=1)
        sites = np.array([pts[lab == i].mean(0) for i in range(n)])
    return sites


def layout(ax, n):
    rng = np.random.default_rng(11)
    sites = (SIDE * np.array([[.25, .25], [.25, .75], [.75, .25], [.75, .75]])
             if n == 4 else lloyd(n, rng))
    frame = Rectangle((0, 0), SIDE, SIDE, facecolor=GAP, edgecolor='none')
    ax.add_patch(frame)
    for s in sites:
        disk = ax.add_patch(Circle(s, RADIUS, facecolor=DISK, edgecolor='none'))
        disk.set_clip_path(frame)
    for s in sites:
        ring = ax.add_patch(Circle(s, RADIUS, facecolor='none', edgecolor=DRONE, lw=.8))
        ring.set_clip_path(frame)
    g = np.linspace(0, SIDE, 500)
    X, Y = np.meshgrid(g, g)
    lab = np.argmin((X[..., None] - sites[:, 0]) ** 2 + (Y[..., None] - sites[:, 1]) ** 2, axis=2)
    # Trace each cell separately: numeric site labels have no spatial ordering.
    for i in range(n):
        ax.contour(X, Y, (lab == i).astype(float), levels=[.5],
                   colors='.35', linewidths=.6, linestyles='--')
    ax.add_patch(Rectangle((0, 0), SIDE, SIDE, facecolor='none', edgecolor=INK, lw=1))
    ax.scatter(sites[:, 0], sites[:, 1], marker='D', s=26, color=INK, zorder=5)
    ax.set(xlim=(-.1, SIDE + .1), ylim=(-.1, SIDE + .1), aspect='equal', xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)


CLASSES = classes_for('All', lmrrc.BASE_RULE)
S_T, S_P = timings('All')['calibrated']
SC = scenario(45., S_T, S_P).vary(zone__k_local=K_ROUTE)


def fixed_radii():
    m = ClearanceModel(SC, CLASSES, 7 / AREA)
    rule, _ = m.rule_pav()
    return np.minimum(m.radii_before_cap(rule), RADIUS)


def net_saving(N, radii):
    m = ClearanceModel(SC, CLASSES, N / AREA)
    a = np.array([min(r, m.L) ** 2 / m.L ** 2 if c.eligible > 0 else 0. for r, c in zip(radii, CLASSES)])
    parts = m.parts(a)
    return m.truck_only() - m.cost(a), parts['repl'], m.truck_only()


fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2), gridspec_kw={'width_ratios': [1, 1, 1.25]})
layout(axes[0], 4)
axes[0].set_title('(a) 4 hubs\nService radius below cell radius', fontsize=9)
layout(axes[1], 7)
axes[1].set_title('(b) 7 hubs\nService radius near cell radius', fontsize=9)

ax = axes[2]
radii = fixed_radii()
Ns = np.linspace(1, 60, 591)
net, _, C0 = zip(*(net_saving(N, radii) for N in Ns))
net = np.array(net) / C0[0] * 100
s4, r4, _ = net_saving(4., radii)
A = s4 + r4
scaled = np.array([(N / 4 * A - math.sqrt(N / 4) * r4) for N in Ns]) / C0[0] * 100
closes = AREA / (math.pi * RADIUS ** 2)
keep = scaled <= 17
ax.plot(Ns[keep], scaled[keep], color=INK, lw=1.2, ls='--')
ax.plot(Ns, net, color=DRONE, lw=2)
ax.axvline(closes, color='.55', lw=.9, ls=':')
ax.text(closes + .8, .4, r'$L_\rho=1.5$ km', fontsize=8.5, color='.3')
ax.text(16.5, 16.3, 'scaling formula', fontsize=8.5, color=INK)
best = int(net.argmax())
ax.scatter([Ns[best]], [net[best]], s=30, color=DRONE, edgecolor='white', lw=.8, zorder=5)
ax.text(Ns[best] + 2, net[best] + .6, f'peak: about {Ns[best]:.0f} hubs', fontsize=8.5, color=INK)
ax.set(xlabel='Hubs in 50 km$^2$', ylabel='Net saving [% of $G_0$]', xlim=(0, 30), ylim=(0, 18), title='(c) Saving as hubs are added')
ax.title.set_fontsize(10)
fig.tight_layout(w_pad=1.2)
for suffix in ['pdf', 'png']:
    fig.savefig(ROOT / 'figures' / f'full_coverage.{suffix}', dpi=180, bbox_inches='tight')
print('net at 20, 30, 40, 60 hubs:', [round(float(net[np.argmin(abs(Ns - n))]), 2) for n in (20, 30, 40, 60)])
print('cell radius equals service radius at', round(closes, 2),
      'hubs; net saving at 4, 7 hubs [%]:',
      [round(100 * net_saving(n, radii)[0] / C0[0], 2) for n in (4, 7)],
      'max net', round(float(net.max()), 2), 'at', Ns[net.argmax()])
