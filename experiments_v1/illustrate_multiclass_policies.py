"""How the policies that enter serve one cell, and how their hubs fill the district (Section 5.2).

One case of the multi-class sweep (exp36): the Amazon-like composition (sigma = 1.65,
p = 0.7), 30 s per stop and 60 s per parcel, a truck wage of 55 USD/h, four drones per
operator, and 32 parcels/km2/day. In this case the inverse rule and the two-radius rule open
different hub counts, the common radius stays out, and all-eligible, which never declines,
flies every eligible parcel at a loss, with cells inside the flight limit. Each policy chooses its own hub count in the 50 km2
model district, exactly as in exp36, and its radii come from the continuous model. The common
radius declines entry here, so it is not drawn; the caption says so.

(a) One cell of each policy: the model's circle of the cell's area, with addresses drawn
    as an illustration of uniform demand at that density.
(b) The same plans in a 50 km2 square: N hubs on a regular layout (Lloyd's algorithm, which
    makes each hub the center of its part), each with its service area, the addresses nearest
    to it.
    A radius that reaches the cell edge serves the whole service area, as in the model; a
    shorter radius serves a disc around the hub.

Run: .venv/bin/python experiments_v1/illustrate_multiclass_policies.py
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path as MPath
from shapely.geometry import MultiPoint, Point, box
from shapely.ops import voronoi_diagram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import AREA
from exp36_multiclass_guidance import CHI, HUBS, designs, groups, make_classes, scenario

CASE = dict(sigma=1.65, p=0.7, s_T=30., s_p=60., wage=55., mu=4., density=32.)
NAMES = {'inverse_rule': 'Inverse rule', 'two_radii': 'Two-radius rule', 'all_eligible': 'All-eligible'}
INK, HUB, GREY = '#263d51', '#7b2d8e', '#b9bec4'
CLEAR, MIXED = '#2468a8', '#d0782a'
plt.rcParams.update({'font.size': 8.5, 'pdf.fonttype': 42})


def best_designs():
    classes = make_classes(CASE['sigma'], CASE['p'])
    sc = scenario(CASE['wage'], CASE['s_T'], CASE['s_p'], mu=CASE['mu'],
                  density=CASE['density']).vary(zone__k_local=CHI)
    best = {}
    for N in HUBS:
        m = ClearanceModel(sc, classes, N / AREA)
        cov, _, _, _ = designs(m, classes)
        for name, a in cov.items():
            if name == 'all_eligible' and (m.parts(a)['utilization'] > 1 + 1e-9 or m.L > m.lR + 1e-9):
                continue
            c = m.cost(a)
            if name not in best or c < best[name][0]:
                best[name] = (c, N, m, a)
    c0 = best['inverse_rule'][2].truck_only()
    out = {}
    for name, (c, N, m, a) in best.items():
        active = c < c0 - 1e-12 or name == 'all_eligible'
        out[name] = dict(hubs=N if active else 0, L=m.L, lbar=min(m.L, m.lR),
                         saving=100 * (c0 - c) / c0 if active else 0.,
                         radii=m.L * np.sqrt(np.clip(a, 0, None)) if active else np.zeros(len(classes)))
    return classes, out


def square_layout(n, side, seed=7):
    """Centers of n equal-area parts of a square (Lloyd's algorithm) and their service areas."""
    g = np.linspace(-side / 2, side / 2, 141)
    pts = np.array([(x, y) for x in g for y in g])
    if n == 1:
        centres = np.zeros((1, 2))
    else:
        rng = np.random.default_rng(seed)
        centres = pts[rng.choice(len(pts), n, replace=False)]
        for _ in range(300):
            lab = np.argmin(((pts[:, None, :] - centres[None]) ** 2).sum(-1), axis=1)
            new = np.array([pts[lab == k].mean(0) for k in range(n)])
            if np.allclose(new, centres, atol=1e-8):
                break
            centres = new
    sq = box(-side / 2, -side / 2, side / 2, side / 2)
    cells = voronoi_diagram(MultiPoint([tuple(c) for c in centres]), envelope=sq.buffer(side))
    areas = []
    for c in centres:
        poly = next(p for p in cells.geoms if p.contains(Point(*c))).intersection(sq)
        areas.append(poly)
    return centres, areas


def draw_shape(ax, geom, **kw):
    geoms = getattr(geom, 'geoms', [geom])
    for g in geoms:
        if g.is_empty:
            continue
        ax.add_patch(Polygon(np.asarray(g.exterior.coords), closed=True, **kw))


def main():
    classes, plans = best_designs()
    clear, mixed = groups(classes)
    shares = np.array([c.share for c in classes])
    sigma = float(shares @ np.array([c.parcels for c in classes]))
    rng = np.random.default_rng(53)
    fig, grid = plt.subplots(2, 3, figsize=(8.0, 8.4), gridspec_kw=dict(height_ratios=[1., 1.]))

    def class_radii(r):
        byn = {}
        for j in clear:
            byn.setdefault(int(classes[j].parcels), r[j])
        return byn, max(r[j] for j in mixed)

    # (a) Use the largest cell to set a common distance scale for all three axes.
    extent = max(plans[name]["L"] for name in NAMES)
    for ax, name in zip(grid[0], NAMES):
        plan = plans[name]
        L, r = plan['L'], plan['radii']
        n_addr = rng.poisson(CASE['density'] / sigma * math.pi * L ** 2)
        dist = L * np.sqrt(rng.random(n_addr))
        ang = rng.uniform(0, 2 * math.pi, n_addr)
        xy = dist[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
        labels = rng.choice(len(classes), n_addr, p=shares)
        parcels = np.array([classes[j].parcels for j in labels])
        is_clear = np.array([classes[j].clearable for j in labels])
        has_eligible = np.array([classes[j].eligible > 0 for j in labels])
        flown = has_eligible & (dist <= r[labels] + 1e-9) & (r[labels] > 0)
        size = 5 + 5 * np.minimum(parcels, 5)
        ax.scatter(xy[~flown, 0], xy[~flown, 1], s=size[~flown], facecolor='none', edgecolor=GREY, lw=.5)
        for mask, color in ((flown & is_clear, CLEAR), (flown & ~is_clear, MIXED)):
            ax.scatter(xy[mask, 0], xy[mask, 1], s=size[mask], color=color, lw=0, alpha=.95)
        ax.add_patch(Circle((0, 0), L, facecolor='none', edgecolor=INK, lw=1.1))
        ax.scatter(0, 0, marker='h', s=90, color=HUB, edgecolor='white', zorder=4)
        byn, r_mixed = class_radii(r)
        outer = max(r)
        if outer < L - 1e-6:
            ax.add_patch(Circle((0, 0), outer, facecolor='none', edgecolor=CLEAR, lw=1.2, ls=(0, (5, 2))))
        if 1e-6 < r_mixed < L - 1e-6:
            ax.add_patch(Circle((0, 0), r_mixed, facecolor='none', edgecolor=MIXED, lw=1.3))
        if name == 'inverse_rule':
            edge = [n for n, x in sorted(byn.items()) if x >= L - 1e-6]
            inner = [n for n, x in sorted(byn.items()) if 1e-6 < x < L - 1e-6][:4]
            for n in inner:
                ax.add_patch(Circle((0, 0), byn[n], facecolor='none', edgecolor=CLEAR, lw=1.0, ls=(0, (4, 2)), alpha=.85))
            notes = [f'{edge[-1]} parcel: cell edge' if len(edge) == 1 else f'1-{edge[-1]} parcels: cell edge']
            notes += [f'{n} parcels: {byn[n]:.2f} km' for n in inner]
            notes.append('mixed: on trucks' if r_mixed < 1e-6 else f'mixed: {r_mixed:.2f} km')
        elif name == 'two_radii':
            notes = ['every clearable class: cell edge', 'mixed: on trucks' if r_mixed < 1e-6 else f'mixed: {r_mixed:.2f} km']
        else:
            notes = [f'every eligible parcel: {outer:.2f} km' + (' (flight limit)' if outer < L - 1e-6 else ' (cell edge)'),
                     'beyond it: trucks only' if outer < L - 1e-6 else '']
        ax.text(0, -extent * 1.06, '\n'.join(x for x in notes if x), ha='center', va='top', fontsize=7.4, color=INK)
        ax.set_title(f'{NAMES[name]}\n{plan["hubs"]} hub{"s" * (plan["hubs"] > 1)}, cell radius {L:.2f} km\n'
                     + (f'saves {plan["saving"]:.1f}%' if plan['saving'] >= 0 else f'loses {-plan["saving"]:.1f}%'),
                     fontsize=8.5, color=INK)
        ax.set(xlim=(-extent * 1.03, extent * 1.03), ylim=(-extent * 1.75, extent * 1.2), aspect='equal')
        if ax is grid[0, -1]:
            ax.plot([-.5, .5], [extent * 1.1] * 2, color=INK, lw=1.2)
            ax.text(0, extent * 1.08, '1 km', ha='center', va='top', fontsize=6.8, color=INK)
        ax.axis('off')

    # (b) The same plans in a 50 km2 square.
    side = math.sqrt(AREA)
    for ax, name in zip(grid[1], NAMES):
        plan = plans[name]
        L, r = plan['L'], plan['radii']
        ax.add_patch(Polygon([(-side / 2, -side / 2), (side / 2, -side / 2), (side / 2, side / 2), (-side / 2, side / 2)],
                             closed=True, facecolor='none', edgecolor=INK, lw=1.4, zorder=5))
        ax.set(xlim=(-side / 2 - .1, side / 2 + .1), ylim=(-side / 2 - 1.5, side / 2 + .1), aspect='equal')
        ax.axis('off')
        if not plan['hubs']:
            ax.set_title('no hubs: trucks only', fontsize=8.2, color=INK)
            continue
        centres, areas = square_layout(plan['hubs'], side)
        byn, r_mixed = class_radii(r)
        outer = max(r)
        for c, poly in zip(centres, areas):
            draw_shape(ax, poly, facecolor='white', edgecolor=INK, lw=.9, zorder=1)
            clip = Polygon(np.asarray(poly.exterior.coords), closed=True, transform=ax.transData)
            reach = poly if outer >= L - 1e-6 else poly.intersection(Point(*c).buffer(outer, 64))
            draw_shape(ax, reach, facecolor=CLEAR, edgecolor='none', alpha=.28, zorder=2)
            if r_mixed > 1e-6:
                mixed_reach = poly if r_mixed >= L - 1e-6 else poly.intersection(Point(*c).buffer(r_mixed, 64))
                draw_shape(ax, mixed_reach, facecolor='none', edgecolor=MIXED, hatch='////', lw=0, alpha=.55, zorder=3)
                if r_mixed < L - 1e-6:
                    ring = Circle(tuple(c), r_mixed, facecolor='none', edgecolor=MIXED, lw=1.1, zorder=4)
                    ax.add_patch(ring); ring.set_clip_path(clip)
            if outer < L - 1e-6:
                ring = Circle(tuple(c), outer, facecolor='none', edgecolor=CLEAR, lw=1.1, ls=(0, (5, 2)), zorder=4)
                ax.add_patch(ring); ring.set_clip_path(clip)
            for n, x in sorted(byn.items()):
                if 1e-6 < x < L - 1e-6 and n <= 5 and x < outer - 1e-6:
                    ring = Circle(tuple(c), x, facecolor='none', edgecolor=CLEAR, lw=.7, ls=(0, (3, 2)), zorder=4)
                    ax.add_patch(ring); ring.set_clip_path(clip)
        ax.scatter(centres[:, 0], centres[:, 1], marker='h', s=40, color=HUB, edgecolor='white', zorder=6)
        if outer >= L - 1e-6:
            head = f'outermost radius {outer:.2f} km = cell edge'
        else:
            head = f'outermost radius {outer:.2f} km < cell edge {L:.2f} km'
        n_h = plan['hubs']
        ax.set_title((f'{n_h} service areas, {AREA / n_h:.2f} km$^2$ on average' if n_h > 1
                      else f'1 service area, the whole {AREA:.0f} km$^2$') + '\n' + head, fontsize=8.2, color=INK)
        if name == 'inverse_rule':
            note = ('1 parcel: whole service area\n2-5 parcels: dashed radii\n'
                    + ('mixed: on trucks' if r_mixed < 1e-6 else f'mixed: within {r_mixed:.2f} km (orange)'))
        elif name == 'two_radii':
            note = ('every clearable class: whole service area\n'
                    + ('mixed: on trucks' if r_mixed < 1e-6 else f'mixed: within {r_mixed:.2f} km (orange)'))
        elif outer >= L - 1e-6:
            note = 'every eligible parcel:\nwhole service area'
        else:
            note = 'every eligible parcel within the flight limit;\nthe rest of the square by truck'
        ax.text(0, -side / 2 - .2, note, ha='center', va='top', fontsize=7.4, color=INK)
    grid[1][-1].plot([side / 2 - 2, side / 2], [-side / 2 - 1.3] * 2, color=INK, lw=1.4)
    grid[1][-1].text(side / 2 - 1, -side / 2 - 1.36, '2 km', ha='center', va='top', fontsize=7.4, color=INK)
    fig.text(.005, .975, '(a)', fontsize=11, weight='bold', color=INK, va='top')
    fig.text(.005, .5, '(b)', fontsize=11, weight='bold', color=INK, va='top')
    handles = [plt.Line2D([], [], marker='o', ls='', color=CLEAR, ms=5, label='clearable address flown: stop removed'),
               plt.Line2D([], [], marker='o', ls='', color=MIXED, ms=5, label='mixed address: eligible parcel flown, stop remains'),
               plt.Line2D([], [], marker='o', ls='', mfc='none', mec=GREY, ms=5, label='served by truck only'),
               plt.Line2D([], [], marker='h', ls='', color=HUB, ms=7, label='hub'),
               plt.Rectangle((0, 0), 1, 1, facecolor=CLEAR, alpha=.28, label='flown out to the outermost radius'),
               plt.Rectangle((0, 0), 1, 1, facecolor='none', edgecolor=MIXED, hatch='////', label='mixed addresses: eligible parcel flown'),
               plt.Line2D([], [], color=INK, lw=.9, label="hub's service area: addresses nearest to it"),
               plt.Line2D([], [], color=CLEAR, lw=.8, ls=(0, (3, 2)), label='shorter radius of a larger clearable class'),
               plt.Line2D([], [], color=MIXED, lw=1.2, label='radius for mixed addresses')]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=7.4, bbox_to_anchor=(.5, .0))
    fig.tight_layout(rect=(0.02, .085, 1, 1), h_pad=1.2)
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/multiclass_policies.{ext}', dpi=220, bbox_inches='tight')
    for name, plan in plans.items():
        print(name, plan['hubs'], round(plan['L'], 2), round(plan['saving'], 2))


if __name__ == '__main__':
    main()
