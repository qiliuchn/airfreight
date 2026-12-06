"""Multi-class planning guidance: when does each policy suffice? (Section 5.2 and Supplement S4)

Synthetic multi-class districts are generated from two numbers: parcels per address
(sigma), with a geometric distribution of parcel counts, and the share of parcels a
drone can carry (p), drawn independently per parcel. Each address class is then a pair
(n, k). sigma = 1.65 and p = 0.7 resemble the Amazon routes.

A. Model sweep. Over composition, stop and parcel times, truck wage, supervision, and
   density, every policy chooses its own hub count in a 50 km2 district:
   * inverse rule (Algorithm 1);
   * the two-radius rule (Algorithm 2) and a common radius (Algorithm 3);
   * all eligible (Algorithm 4): every eligible parcel to the coverage bound, the hub
     count with the lowest cost among those whose hubs carry the load; never declines.
B. Routed check (--routed). The policies are executed with the routing evaluator of
   exp15 in the one-hub, 10 km2 district of exp20, for several compositions, timings,
   and wages, four demand draws each.

Run: .venv/bin/python experiments_v1/exp36_multiclass_guidance.py [--routed | --figure]
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight.clearance import AddressClass, ClearanceModel
from exp22_lmrrc_rule import AREA, restricted, scenario

OUT = ROOT / 'data/multiclass_guidance.json'
OUT_ROUTED = ROOT / 'data/multiclass_guidance_routed.json'
# The ranges contain every setting of the Amazon tests (Section 5.4) and extend beyond them:
# densities 17-46 (16-100 in its sensitivity check), stop and parcel times 33-50 s (and 90 s
# per stop), wages 25-95, supervision 4-30, clearable shares 16-88 %.
SIGMAS = (1.3, 1.65, 2.2, 3.0)
SHARES = (.3, .5, .7, .85, .95)
TIMINGS = ((90., 15.), (60., 30.), (44., 42.), (90., 42.), (30., 60.))
WAGES = (25., 35., 45., 55., 65., 85., 95.)
SPANS = (4., 8., 16., 30.)
DENSITIES = (16., 32., 64., 100., 200.)
HUBS = range(1, 41)
CHI = 1.0
POLICIES = ('inverse_rule', 'two_radii', 'common_radius', 'all_eligible')


def make_classes(sigma, p, nmax=12, floor=1e-5):
    q = 1 / sigma
    pn = np.array([q * (1 - q) ** (n - 1) for n in range(1, nmax + 1)])
    pn /= pn.sum()
    rows = [(w * math.comb(n, k) * p ** k * (1 - p) ** (n - k), n, k)
            for n, w in zip(range(1, nmax + 1), pn) for k in range(n + 1)]
    rows = [r for r in rows if r[0] > floor]
    total = sum(r[0] for r in rows)
    return [AddressClass(w / total, float(n), float(k)) for w, n, k in rows]


def groups(classes):
    clear = [j for j, c in enumerate(classes) if c.clearable]
    mixed = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    return clear, mixed


def designs(m, classes):
    """Coverage of each policy at one hub density, and the rule's indicators."""
    clear, mixed = groups(classes)
    lbar = min(m.L, m.lR)
    rule, a_rule = m.rule_pav()
    base = float(max(rule.radii_km[j] for j in mixed)) if mixed else 0.
    a_two, r_two = restricted(m, [clear, mixed])
    a_one, r_one = restricted(m, [clear + mixed])
    a_all = np.zeros(len(classes))
    a_all[clear + mixed] = (lbar / m.L) ** 2
    return dict(inverse_rule=a_rule, two_radii=a_two, common_radius=a_one, all_eligible=a_all), rule, base, lbar


def case(sigma, p, s_T, s_p, wage, mu, density):
    classes = make_classes(sigma, p)
    sc = scenario(wage, s_T, s_p, mu=mu, density=density).vary(zone__k_local=CHI)
    best = {}
    for N in HUBS:
        m = ClearanceModel(sc, classes, N / AREA)
        a, rule, base, lbar = designs(m, classes)
        for name, cov in a.items():
            if name == 'all_eligible' and (m.parts(cov)['utilization'] > 1 + 1e-9 or m.L > m.lR + 1e-9):
                continue        # Algorithm 4: every eligible parcel must be reachable and carried
            cost = m.cost(cov)
            if name not in best or cost < best[name][0]:
                best[name] = (cost, N, m, cov, rule, base, lbar)
    c0 = best['inverse_rule'][2].truck_only()
    clear, mixed = groups(classes)
    out = dict(sigma=sigma, p=p, s_T=s_T, s_p=s_p, wage=wage, mu=mu, density=density,
               clearable_share=float(sum(classes[j].share for j in clear)))
    for name, (cost, N, m, cov, rule, base, lbar) in best.items():
        active = cost < c0 - 1e-12 or name == 'all_eligible'   # the naive baseline never declines
        out[name] = dict(saving=100 * (c0 - cost) / c0 if active else 0., hubs=N if active else 0,
                         flown=float(m.e @ cov) if active else 0.,
                         removed=float(m.pi[m.clear] @ cov[m.clear]) if active else 0.)
    cost, N, m, cov, rule, base, lbar = best['inverse_rule']
    reach = np.minimum(m.radii_before_cap(rule), lbar)
    interior = [j for j in clear if reach[j] < lbar - 1e-6]
    zero = [j for j in clear if reach[j] <= 1e-9]
    out['rule'] = dict(lbar=lbar, base=base, B=rule.base_saving, D=rule.marginal_fixed, K=rule.marginal_per_km,
                       theta=float(rule.theta), iota=float(rule.iota), nu=float(rule.nu), range_limited=bool(m.lR < m.L - 1e-9),
                       zero_share=float(sum(m.pi[j] for j in zero) / sum(m.pi[j] for j in clear)),
                       one_parcel_at_edge=bool(min((reach[j] for j in clear if classes[j].parcels == 1), default=0) >= lbar - 1e-6),
                       interior_share=float(sum(m.pi[j] for j in interior) / sum(m.pi[j] for j in clear)),
                       interior_parcels=float(sum(m.e[j] for j in interior) / sum(m.e[j] for j in clear)),
                       largest_at_edge=int(max((classes[j].parcels for j in clear if reach[j] >= lbar - 1e-6), default=0)),
                       radius_two=float(min((reach[j] for j in clear if classes[j].parcels == 2), default=0)))
    return out


def _case(args):
    sigma, p, (s_T, s_p), wage, mu, density = args
    return case(sigma, p, s_T, s_p, wage, mu, density)


def sweep():
    from multiprocessing import Pool
    t0 = time.monotonic()
    grid = list(itertools.product(SIGMAS, SHARES, TIMINGS, WAGES, SPANS, DENSITIES))
    rows = []
    with Pool() as pool:
        for i, row in enumerate(pool.imap(_case, grid, chunksize=20)):
            rows.append(row)
            if i % 1000 == 0:
                print(i, len(grid), round(time.monotonic() - t0), flush=True)
    OUT.write_text(json.dumps(dict(sigmas=SIGMAS, shares=SHARES, timings=TIMINGS, wages=WAGES, spans=SPANS,
                                   densities=DENSITIES, hubs=[1, 40], chi=CHI, rows=rows), indent=1))
    return rows


# --- routed check ------------------------------------------------------------
ROUTED_MIXES = ((1.65, .7), (2.5, .55), (1.3, .85))
ROUTED_TIMINGS = ((90., 15.), (44., 42.))
ROUTED_WAGES = (45., 65.)
ROUTED_DENSITIES = (32., 100.)   # 32 is the Amazon density


def routed():
    from airfreight import Scenario
    from exp15_selective_coverage import Demand, RoutedDistrict, scenario_for
    import exp19_parcel_count_rule as exp19
    area, pads, draws = 10., 16, 4   # fleet limit is nonbinding, as in the sweep
    rows, t0 = [], time.monotonic()
    for (sigma, p), density in itertools.product(ROUTED_MIXES, ROUTED_DENSITIES):
        classes = make_classes(sigma, p)
        clear, mixed = groups(classes)
        for rep in range(draws):
            radius = math.sqrt(area / math.pi)
            n_addr = int(round(density * area / sum(c.share * c.parcels for c in classes)))
            counts = np.random.default_rng(np.random.SeedSequence(0x36A1, spawn_key=(rep, int(sigma * 100), int(p * 100), int(density))).generate_state(1)[0])
            labels = counts.choice(len(classes), n_addr, p=[c.share for c in classes])
            dist = radius * np.sqrt(counts.random(n_addr))
            ang = counts.uniform(0, 2 * math.pi, n_addr)
            xy = dist[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
            parcels = np.array([classes[j].parcels for j in labels]).astype(int)
            eligible = np.array([classes[j].eligible for j in labels]).astype(int)
            d = Demand(xy, parcels, eligible == parcels, eligible, np.zeros((1, 2)), np.zeros(n_addr, dtype=int),
                       dist, np.array([0., -4.]), radius, area, rep)
            for s_T, s_p in ROUTED_TIMINGS:
                exp19.SECONDS = s_p
                district = RoutedDistrict(d, scenario_for(d, 45., 8., s_p).vary(hub__max_pads=pads, truck__stop_time_h=s_T / 3600))
                for wage in ROUTED_WAGES:
                    sc = scenario_for(d, wage, 8., s_p).vary(hub__max_pads=pads, truck__stop_time_h=s_T / 3600)
                    m = ClearanceModel(sc, classes, 1 / area)
                    a, rule, base, lbar = designs(m, classes)
                    c0m = m.truck_only()
                    base_cost = exp19.evaluate(district, labels, sc, [0.] * len(classes))['cost']
                    rec = dict(sigma=sigma, p=p, density=density, replicate=rep, s_T=s_T, s_p=s_p, wage=wage, addresses=n_addr)
                    for name in POLICIES:
                        cov = a[name] if (m.cost(a[name]) < c0m or name == 'all_eligible') else np.zeros(len(classes))
                        r = list(m.L * np.sqrt(np.clip(cov, 0, None)))
                        res = exp19.evaluate(district, labels, sc, r)
                        predicted = 100 * (c0m - m.cost(cov)) / c0m if cov.any() else 0.   # no entry: truck-only cost
                        rec[name] = dict(saving=100 * (base_cost - res['cost']) / base_cost, predicted=predicted,
                                         flown=res['flown'], removed=res['stops_removed'], tours=res['tours'], feasible=res.get('feasible', True))
                    rows.append(rec)
                    print(sigma, p, rep, s_T, wage, {k: round(rec[k]['saving'], 2) for k in POLICIES}, round(time.monotonic() - t0), flush=True)
    OUT_ROUTED.write_text(json.dumps(dict(mixes=ROUTED_MIXES, timings=ROUTED_TIMINGS, wages=ROUTED_WAGES, area_km2=area,
                                          densities=ROUTED_DENSITIES, pads=pads, draws=draws, rows=rows), indent=1))


def figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    rows = json.loads(OUT.read_text())['rows']
    c = pd.DataFrame([dict(ratio=r['s_T'] / r['s_p'], interior=r['rule']['interior_share'],
                           x=(r['rule']['B'] - r['rule']['D']) / (r['rule']['K'] * r['rule']['lbar']),
                           active=r['inverse_rule']['saving'] > 0,
                           **{f'gap_{p}': r['inverse_rule']['saving'] - r[p]['saving'] for p in POLICIES[1:]}) for r in rows])
    a = c[c['active']]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    ax = axes[0]
    # Median gain by the share of clearable stops in classes with a shorter radius, one line per ratio of
    # stop time to parcel time: the scatter of single cases hides the two effects.
    edges = [-1e-9, 1e-9, 5, 10, 20, 30, 40, 100]
    ticks = ['0', '0-5', '5-10', '10-20', '20-30', '30-40', '>40']
    colors = {0.5: '#c6dbef', 44 / 42: '#6baed6', 2.: '#2c7fb8', 90 / 42: '#146987', 6.: '#263d51'}
    labels = {0.5: '0.5 (30/60 s)', 44 / 42: '1.05 (44/42 s, Amazon)', 2.: '2 (60/30 s)',
              90 / 42: '2.1 (90/42 s)', 6.: '6 (90/15 s)'}
    a = a.assign(bin=pd.cut(100 * a['interior'], edges, labels=False))
    for ratio, color in colors.items():
        g = a[np.isclose(a['ratio'], ratio)].groupby('bin')['gap_two_radii']
        med = g.median().reindex(range(len(ticks)))
        ax.plot(range(len(ticks)), med.to_numpy(), marker='o', ms=3.5, lw=1.6, color=color, label=labels[ratio])
    ax.axvline(1.5, color='.5', lw=.8, ls=':')
    ax.set_xticks(range(len(ticks)), ticks, fontsize=7.5)
    ax.set(xlabel='Clearable stops in classes with a shorter radius [%]', ylabel='Median gain over the two-radius rule [points]',
           title='(a) When the inverse rule pays')
    ax.legend(title='Stop time / parcel time', fontsize=6.8, title_fontsize=7, frameon=False, loc='upper left')
    ax = axes[1]
    bins = [-9, -1, -.5, 0, .5, 1, 9]
    mids = ['<-1', '-1 to -0.5', '-0.5 to 0', '0 to 0.5', '0.5 to 1', '>1']
    groups = a.groupby(pd.cut(a['x'], bins))
    for col, label, color, mk in (('gap_two_radii', 'Two-radius rule', '#146987', 'o'),
                                  ('gap_common_radius', 'Common-radius', '#b65c22', 'D'),
                                  ('gap_all_eligible', 'All-eligible', '#8a929a', 's')):
        ax.plot(range(len(mids)), groups[col].median().to_numpy(), marker=mk, ms=4, color=color, lw=1.6, label=label)
    ax.set_xticks(range(len(mids)), mids, fontsize=7.5)
    ax.set(xlabel='$I_M$, base radius / coverage bound', ylabel='Median loss against the inverse rule [points]', title='(b) Two-radius rule and baselines')
    ax.legend(fontsize=7, frameon=False, loc='upper center')
    for a_ in axes:
        a_.title.set_fontsize(9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/multiclass_guidance.{ext}', dpi=300)


if __name__ == '__main__':
    if '--figure' in sys.argv:
        figure()
    elif '--routed' in sys.argv:
        routed()
    else:
        sweep()
        figure()
