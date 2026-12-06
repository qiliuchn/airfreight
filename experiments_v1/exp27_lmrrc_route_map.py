"""Figure: the inverse rule, the two-radius rule, and all-eligible on one real Amazon route.

One evaluation route from the LMRRC data is drawn with its observed stop order. Each policy uses
its Section 5.4 plan for the route's zone at a truck wage of 45 USD/h (exp22 and exp33.design:
eight drones per operator, 50 USD/day per site, the zone's own area, van load, and distance to
the station), with its own hub density. Hubs sit on a hexagonal lattice at that density, anchored
at the route centroid with the same offset for every policy; the lattice is illustrative, not a
siting. A stop is served when its distance to the nearest hub is within the policy's radius for
its class, as in the replay (exp33). The truck then keeps its observed order and skips cleared
stops; Amazon's historical travel times give the driving time with and without them, and the
planned service times the doorstep time removed (a parcel flown from a stop that remains saves
the metro's time per parcel).

The route (ROUTE_ID, in Chicago's middle zone) was chosen among the zone's evaluation routes that
span at least 2.5 km in both directions, so that several hubs and cells show, and on which the
inverse rule saves money: of these it leaves the most clearable stops beyond the inverse rule's
radius (28; a tie with a route that shows a single hub). Each panel also gives the policy's net saving on the route, in
percent of its truck-only cost, priced as in the replay with routes merged (exp33): truck time
saved, less drone flights, hub sites, and restocking.

Run: .venv/bin/python experiments_v1/exp27_lmrrc_route_map.py [--zone LABEL] [--route ROUTE_ID]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from exp22_lmrrc_rule import ZONES_FILE, metro_scenario, timings
from exp23_lmrrc_stop_value import ROUTE, SEQ, TRAVEL, local_time, path_time
from exp26_rule_and_hub_figures import DRONE, INK, TRUCK
import exp33_lmrrc_policy_replay as e33

plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
OUT = ROOT / 'data/lmrrc_route_map.json'
WAGE = 45.
ZONE = 'Chicago|1'
ROUTE_ID = 'RouteID_0e0d620a-18c3-4c66-8f23-6d80d0a5fa78'
POLICIES = [('inverse_rule', 'Inverse rule'), ('two_radii', 'Two-radius rule'), ('all_eligible', 'All-eligible')]
OFFSET = np.array([.25, .2])     # lattice offset, in units of the hub spacing
MIXED = '#9cc3d5'                # eligible parcels flown, stop stays


def zone_plans(label):
    rows = json.loads((ROOT / 'data/lmrrc_rule.json').read_text())['rows']
    r = next(x for x in rows if x['rule'] == lmrrc.BASE_RULE and x['metro'] == 'All' and x['timing'] == 'calibrated'
             and x['wage'] == WAGE and x.get('zoned'))
    saved = next(z for z in r['zones'] if z['label'] == label)
    return e33.design(label, WAGE, saved)


def lattice(rho, lo, hi):
    spacing = math.sqrt(2 / rho / math.sqrt(3))
    m = int(max(hi - lo) / spacing) + 4
    pts = np.array([(i * spacing + (j % 2) * spacing / 2, j * spacing * math.sqrt(3) / 2)
                    for i in range(-m, m + 1) for j in range(-m, m + 1)])
    return pts + OFFSET * spacing


def classify(plan, xy, n, k, lo, hi):
    hubs = lattice(plan['m'].rho, lo, hi)
    dist = np.min(np.linalg.norm(xy[:, None] - hubs[None], axis=2), axis=1)
    reach = e33.reach_of(plan, n, k)
    served = (k > 0) & (dist <= reach)
    clear = k == n
    return hubs, dict(cleared=served & clear, beyond=~served & clear, partial=served & ~clear,
                      other=~served & ~clear), dist


def routes_in_zone(label):
    route_zone = json.loads(ZONES_FILE.read_text())['route_zone']
    return {r for r, z in route_zone.items() if z == label}


def load_route(rid, seqs, meta, info):
    order = [s for s, _ in sorted(seqs[rid]['actual'].items(), key=lambda x: x[1])]
    station = [s for s, v in meta[rid]['stops'].items() if v['type'] == 'Station'][0]
    if order[0] != station:
        return None
    order = [order[0]] + [s for s in order[1:] if (rid, s) in info]
    ll = np.array([[meta[rid]['stops'][s]['lat'], meta[rid]['stops'][s]['lng']] for s in order[1:]])
    lat0, lng0 = ll.mean(axis=0)
    xy = np.c_[(ll[:, 1] - lng0) * 111.32 * math.cos(math.radians(lat0)), (ll[:, 0] - lat0) * 110.57]
    n = np.array([info[rid, s]['n'] for s in order[1:]], int)
    k = np.array([info[rid, s]['k'] for s in order[1:]], int)
    service = np.array([info[rid, s]['service_s'] for s in order[1:]], float)
    return order, xy, n, k, service


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zone', default=ZONE)
    p.add_argument('--route')
    p.add_argument('--out-dir', default=str(ROOT / 'figures'), help='where to write the figure (for previews)')
    args = p.parse_args()
    routes, stops, packages = lmrrc.load_tables(('evaluation',))
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    info = comp.set_index(['route_id', 'stop_id'])[['n', 'k', 'service_s']].to_dict('index')
    seqs, meta = json.loads(SEQ.read_text()), json.loads(ROUTE.read_text())
    plans = zone_plans(args.zone)
    rid = args.route or ROUTE_ID
    order, xy, n, k, service = load_route(rid, seqs, meta, info)
    t = next(np.array([[mat[a][b] for b in order] for a in order], float)
             for r_id, mat in lmrrc.iter_travel_times(TRAVEL) if r_id == rid)
    s_p = timings(args.zone.split('|')[0])['calibrated'][1]
    # Frame: the stops and every hub that is the nearest hub of some stop, under any policy.
    lo, hi = xy.min(0), xy.max(0)
    for key, _ in POLICIES:
        hubs = lattice(plans[key]['m'].rho, lo, hi)
        near = hubs[np.argmin(np.linalg.norm(xy[:, None] - hubs[None], axis=2), axis=1)]
        lo, hi = np.minimum(lo, near.min(0)), np.maximum(hi, near.max(0))
    pad = .3
    lo, hi = lo - pad, hi + pad
    full = list(range(len(order)))
    drive0, local0 = path_time(t, full), local_time(t, full)
    sc = metro_scenario(args.zone.split('|')[0], WAGE)
    gT, beta_h = sc.truck.gamma(), sc.truck.beta(sc.economy.p_energy) * sc.truck.v
    base_cost = (gT * service.sum() + beta_h * drive0) / 3600
    total = n.sum()
    res = dict(route_id=rid, zone=args.zone, wage=WAGE, stops=len(n), parcels=int(n.sum()),
               clearable=int((k == n).sum()), drive_s=drive0, service_s=float(service.sum()), policies={})
    panels = {}
    for key, _ in POLICIES:
        plan = plans[key]
        hubs, c, dist = classify(plan, xy, n, k, lo, hi)
        kept = [0] + [j + 1 for j in np.flatnonzero(~c['cleared'])]
        drive1, local1 = path_time(t, kept), local_time(t, kept)
        m = plan['m']
        served = c['cleared'] | c['partial']
        flown = int(k[served].sum())
        removed = float(service[c['cleared']].sum() + np.minimum(k[c['partial']] * s_p, service[c['partial']]).sum())
        saved_min = (drive0 - drive1 + removed) / 60
        # Cost with routes merged, as in exp33: depot legs scale with the parcels left.
        cost = (gT * (service.sum() - removed) / 3600 + m.d0 * flown + m.K0 * float((k[served] * dist[served]).sum())
                + (m.hub + max(m.J - m.l * flown / total, 0.)) * total
                + beta_h * (local1 + (drive1 - local1) * (1 - flown / total)) / 3600)
        cell = (math.pi * plan['m'].rho) ** -.5
        res['policies'][key] = dict(hub_density=plan['m'].rho, cell_km=cell, cleared=int(c['cleared'].sum()),
                                    beyond=int(c['beyond'].sum()), partial=int(c['partial'].sum()),
                                    parcels_flown=int(n[c['cleared']].sum() + k[c['partial']].sum()),
                                    stops_kept=len(kept) - 1, drive_saved_min=(drive0 - drive1) / 60,
                                    doorstep_saved_min=removed / 60, saved_min=saved_min,
                                    saved_share=(drive0 - drive1 + removed) / (drive0 + service.sum()),
                                    net_saving_percent=100 * (base_cost - cost) / base_cost)
        panels[key] = (hubs, c, kept)
    if Path(args.out_dir) == ROOT / 'figures':
        OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

    fig, axes = plt.subplots(2, 3, figsize=(9.2, 6.6), sharex=True, sharey=True)
    g = np.linspace(lo[0], hi[0], 500), np.linspace(lo[1], hi[1], 500)
    X, Y = np.meshgrid(*g)
    letters = 'abcdef'
    for col, (key, name) in enumerate(POLICIES):
        hubs, c, kept = panels[key]
        r = res['policies'][key]
        for row in (0, 1):
            ax = axes[row, col]
            lab = np.argmin((X[..., None] - hubs[:, 0]) ** 2 + (Y[..., None] - hubs[:, 1]) ** 2, axis=2)
            ax.contour(X, Y, lab, levels=np.unique(lab)[:-1] + .5, colors='.7', linewidths=.6)
            pts = xy if row == 0 else xy[[j - 1 for j in kept[1:]]]
            ax.plot(*pts.T, color='.5', lw=.6, zorder=2)
            show = ['cleared', 'beyond', 'partial', 'other'] if row == 0 else ['beyond', 'partial', 'other']
            style = dict(cleared=(DRONE, 'o'), beyond=(TRUCK, 'o'), partial=(MIXED, 's'), other=('.55', 's'))
            for cat in show:
                color, marker = style[cat]
                ax.scatter(*xy[c[cat]].T, s=13, color=color, marker=marker, edgecolor='white', lw=.3, zorder=4)
            inside = (hubs > lo).all(1) & (hubs < hi).all(1)
            ax.scatter(*hubs[inside].T, marker='D', s=30, color=INK, zorder=5)
            ax.set(aspect='equal', xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
            if row == 0:
                ax.set_title(f"({letters[col]}) {name}: cells {r['cell_km']:.2f} km\n"
                             f"{r['cleared']} cleared, {r['beyond']} clearable left", fontsize=9)
            else:
                ax.set_title(f"({letters[col + 3]}) {name}: {r['stops_kept']} truck stops;\n"
                             f"net saving {r['net_saving_percent']:.1f}%", fontsize=9)
                ax.set_xlabel('km')
        axes[0, 0].set_ylabel('km')
        axes[1, 0].set_ylabel('km')
    handles = [Line2D([], [], marker='o', ls='', color=DRONE, label='cleared by drone'),
               Line2D([], [], marker='o', ls='', color=TRUCK, label='clearable, beyond its radius'),
               Line2D([], [], marker='s', ls='', color=MIXED, label='eligible parcels flown, stop stays'),
               Line2D([], [], marker='s', ls='', color='.55', label='served by truck only'),
               Line2D([], [], marker='D', ls='', color=INK, label='drone hub'),
               Line2D([], [], color='.5', lw=.8, label="driver's visiting order"),
               Line2D([], [], color='.7', lw=.8, label='hub service areas')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(.5, 0))
    fig.subplots_adjust(wspace=.06, hspace=.28, bottom=.13, top=.93)
    for suffix in ['pdf', 'png']:
        fig.savefig(Path(args.out_dir) / f'lmrrc_route_map.{suffix}', dpi=180, bbox_inches='tight')


if __name__ == '__main__':
    main()
