"""What drives the two-class results: factor effects and two closed-form margins.

Uses the 576 routed cases of exp15 (no new routing). For each case the analytical
model gives the rates B_M, V_F, D, K, the parcel shares e_F and e_M, and the site and
restocking costs H and J. With every flight at the mean distance 2L/3 of the cell:

    M_F = B_M + V_F/n_F - D - (2/3) K L     margin of a flight to a clearable address
    M_M = B_M - D - (2/3) K L               margin of a flight to a mixed address
    Pi_F = e_F M_F - (H + J)                network saving, clearable addresses only
    Pi_C = Pi_F + e_M M_M                   network saving, all eligible parcels
    G    = min(Pi_F, -e_M M_M)              gain of separate radii when Pi_F > 0, M_M < 0

These are compared with the routed entry decisions, savings, and gains. The script
also reports main effects, the balance of factors, where the saving comes from, and,
from the model, the gain against the wage and the entry wages against the composition.

Run: .venv/bin/python experiments_v1/exp35_two_class_factors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight.clearance import AddressClass, ClearanceModel
from airfreight.selective import AddressMix, optimize_fixed_density
from exp15_selective_coverage import scenario_for

OUT = ROOT / 'data/two_class_factors.json'
FIG = ROOT / 'figures/two_class_factors'
KEYS = ['fraction_full', 'replicate', 'wage', 'supervision', 'parcel_seconds']
FACTORS = {'fraction_full': 'Clearable share $f$', 'wage': 'Truck wage [USD/h]', 'supervision': 'Drones per operator',
           'parcel_seconds': 'Parcel handling [s]'}
DRONE, TRUCK, INK = '#146987', '#b65c22', '#263d51'
DISTRICT = SimpleNamespace(area=8., n_parcels=800)
REFERENCE = dict(fraction_full=.5, wage=65., supervision=8., parcel_seconds=15.)   # the example case


def margins(scenario, f):
    classes = [AddressClass(f, 1., 1.), AddressClass(1 - f, 3., 1.)]
    m = ClearanceModel(scenario, classes, .5)
    rule, _ = m.rule_pav()
    bar = min(m.L, m.lR)
    B, D, K, V = rule.base_saving, rule.marginal_fixed, rule.marginal_per_km, float(rule.stop_values[0])
    MF, MM = B + V - D - 2 / 3 * K * bar, B - D - 2 / 3 * K * bar
    eF, eM, fixed = float(m.e[0]), float(m.e[1]), m.hub + m.J
    PiF = eF * MF - fixed
    return dict(B=B, D=D, K=K, V=V, bar=bar, MF=MF, MM=MM, eF=eF, eM=eM, fixed=fixed, PiF=PiF, PiC=PiF + eM * MM,
                c0=m.truck_only(), base_edge=B - D - K * bar, base_hub=B - D)


def load():
    rows = pd.DataFrame(json.loads((ROOT / 'data/selective_coverage.json').read_text())['rows'])
    table = {p: g.set_index(KEYS) for p, g in rows.groupby('policy')}
    c = table['truck_only'][['cost', 'n_parcels', 'n_stops']].rename(columns={'cost': 'c0'})
    # 'two' is the inverse rule and 'com' the common radius, both planned in the model and
    # evaluated on routes; 'grid' is the two-radius rule (routed cost) (the routed optimum),
    # used only to test the regime boundaries against routed choices.
    for policy, tag in (('analytical_selective', 'two'), ('analytical_common', 'com'), ('routed_selective', 'grid')):
        x = table[policy]
        c[tag] = x['cost']
        c[f'{tag}_flown'] = x['flown_parcels']
        c[f'{tag}_removed'] = x['removed_stops']
        for col in ('ground_cost', 'drone_cost', 'replenishment_cost', 'hub_cost', 'radius_mixed', 'truck_tours'):
            c[f'{tag}_{col}'] = x[col]
    c = c.reset_index()
    c['save_two'] = 100 * (c['c0'] - c['two']) / c['c0']
    c['save_com'] = 100 * (c['c0'] - c['com']) / c['c0']
    c['gain'] = c['save_two'] - c['save_com']
    extra = [margins(scenario_for(SimpleNamespace(area=8., n_parcels=r.n_parcels), r.wage, r.supervision, r.parcel_seconds), r.fraction_full)
             for r in c.itertuples()]
    e = pd.DataFrame(extra).rename(columns={'c0': 'model_c0'})
    c = pd.concat([c, e], axis=1)
    c['p_two'] = 100 * c['PiF'].clip(lower=0) / c['c0']
    c['p_com'] = 100 * c['PiC'].clip(lower=0) / c['c0']
    c['p_gain'] = c['p_two'] - c['p_com']
    return c


def main_effects(c):
    out = []
    for factor in FACTORS:
        for level, g in c.groupby(factor):
            out.append(dict(factor=factor, level=level, cases=len(g), enter_two=int((g['two_flown'] > 0).sum()),
                            enter_common=int((g['com_flown'] > 0).sum()), save_two=g['save_two'].mean(), save_common=g['save_com'].mean(),
                            gain=g['gain'].mean(), flown=g['two_flown'].mean(), mixed_served=int((g['two_radius_mixed'] > 0).sum())))
    return out


def eta(c, y):
    total = ((c[y] - c[y].mean()) ** 2).sum()
    return {f: float(((c.groupby(f)[y].transform('mean') - c[y].mean()) ** 2).sum() / total) for f in FACTORS}


def sources(c):
    # The reference case (65 USD/h, eight drones per operator, 15 s) at each composition; means are
    # over the four spatial draws of the same setting, not over the grid of settings.
    at = (c['wage'] == REFERENCE['wage']) & (c['supervision'] == REFERENCE['supervision']) & (c['parcel_seconds'] == REFERENCE['parcel_seconds'])
    c = c[at]
    a = c[c['two_flown'] > 0].copy()
    gamma = a['wage'] + 6.
    a['door'] = gamma * 90 / 3600 * a['two_removed'] / a['n_parcels']
    a['handling'] = gamma * a['parcel_seconds'] / 3600 * a['two_flown'] / a['n_parcels']
    a['truck'] = a['c0'] - a['two_ground_cost']
    a['driving'] = a['truck'] - a['door'] - a['handling']
    a['per_flight'] = (a['c0'] - a['two']) * a['n_parcels'] / a['two_flown']
    b = c[c['com_flown'] > 0]
    res = []
    for f, g in a.groupby('fraction_full'):
        h = b[b['fraction_full'] == f]
        res.append(dict(f=f, cases=len(g), door=g['door'].mean(), handling=g['handling'].mean(), driving=g['driving'].mean(),
                        drone=g['two_drone_cost'].mean(), restock=g['two_replenishment_cost'].mean(), hub=g['two_hub_cost'].mean(),
                        saving=(g['c0'] - g['two']).mean(), per_flight=g['per_flight'].mean(),
                        per_flight_common=float(((h['c0'] - h['com']) * h['n_parcels'] / h['com_flown']).mean())))
    return res


def sweeps():
    tent = []
    for mu in (1., 2., 8., 30.):
        for w in np.arange(20., 200.1, 2.5):
            sc = scenario_for(DISTRICT, float(w), mu, 15.)
            x = margins(sc, .5)
            mix = AddressMix(fraction_fully_eligible=.5, fully_eligible_parcels=1., mixed_parcels=3., mixed_eligible_parcels=1.)
            two = optimize_fixed_density(sc, mix, .5, policy='selective')
            com = optimize_fixed_density(sc, mix, .5, policy='common')
            c0 = two.truck_only_cost_per_parcel
            tent.append(dict(mu=mu, wage=float(w), closed=100 * (max(x['PiF'], 0) - max(x['PiC'], 0)) / x['c0'],
                             model=100 * (com.cost_per_parcel - two.cost_per_parcel) / c0, PiF=x['PiF'], PiC=x['PiC']))
    entry = []
    for mu in (8., 30.):
        for f in np.arange(.1, .91, .05):
            wages = np.arange(10., 200.1, .25)
            vals = [margins(scenario_for(DISTRICT, float(w), mu, 15.), float(f)) for w in wages]
            w_two = next((w for w, v in zip(wages, vals) if v['PiF'] > 0), None)
            w_com = next((w for w, v in zip(wages, vals) if v['PiC'] > 0), None)
            entry.append(dict(mu=mu, f=float(f), two=None if w_two is None else float(w_two), common=None if w_com is None else float(w_com)))
    return tent, entry


def figure(c, res):
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.1))
    ax = axes[0, 0]
    ax.scatter(c['p_com'], c['save_com'], s=9, color=TRUCK, alpha=.55, lw=0, label='common-radius')
    ax.scatter(c['p_two'], c['save_two'], s=9, color=DRONE, alpha=.55, lw=0, label='inverse rule')
    top = float(max(c['p_two'].max(), c['save_two'].max())) + 2
    ax.plot([0, top], [0, top], color='.5', lw=.8, ls=':')
    ax.set(xlim=(-1, top), ylim=(-1, top), xlabel='Closed-form saving [%]', ylabel='Saving on actual tours [%]', title='(a) Two margins against actual tours')
    ax.legend(fontsize=7.5, frameon=False, loc='upper left')
    ax = axes[0, 1]
    t = pd.DataFrame(res['tent'])
    for mu, color, ls in ((1., '#6baed6', (0, (4, 2))), (2., '#9ecae1', '-'), (8., DRONE, '-'), (30., INK, '-')):
        g = t[t['mu'] == mu]
        ax.plot(g['wage'], g['model'], color=color, lw=1.8, ls=ls, label=f'{mu:.0f} drone{"s" if mu > 1 else ""} per operator')
        r = c[(c['fraction_full'] == .5) & (c['parcel_seconds'] == 15) & (c['supervision'] == mu)].groupby('wage')['gain'].mean()
        ax.scatter(r.index, r.values, s=18, color=color, edgecolor='white', lw=.5, zorder=3)
    ax.set(xlabel='Truck wage [USD/h]', ylabel='Gain over a common radius [points]', xlim=(20, 200), ylim=(0, 16.5), title='(b) The gain is a tent in the wage')
    ax.set_yticks(range(0, 15, 2))
    ax.legend(fontsize=7, frameon=False, loc='upper center', ncol=2, columnspacing=1.2)
    ax = axes[1, 0]
    e = pd.DataFrame(res['entry'])
    g = e[e['mu'] == 8.].dropna()
    ax.fill_between(g['f'], g['two'], g['common'], color=DRONE, alpha=.14, lw=0, label='only separate radii pay')
    ax.plot(g['f'], g['two'], color=DRONE, lw=1.8, label='inverse rule enters above')
    ax.plot(g['f'], g['common'], color=TRUCK, lw=1.8, label='common-radius enters above')
    ax.set(xlabel='Clearable share of addresses, $f$', ylabel='Entry wage [USD/h]', ylim=(0, 120), title='(c) Entry wage by composition')
    ax.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax = axes[1, 1]
    s = pd.DataFrame(res['sources'])
    x = np.arange(len(s))
    bottom = np.zeros(len(s))
    for col, label, color in (('door', 'stop time saved', DRONE), ('driving', 'driving saved', '#6baed6'), ('handling', 'parcel handling saved', '#c6dbef')):
        ax.bar(x - .19, s[col], .36, bottom=bottom, color=color, label=label)
        bottom += s[col].to_numpy()
    bottom = np.zeros(len(s))
    for col, label, color in (('drone', 'drone cost', TRUCK), ('restock', 'restocking', '#d9a07a'), ('hub', 'hub sites', '#ecd0bb')):
        ax.bar(x + .19, s[col], .36, bottom=bottom, color=color, label=label)
        bottom += s[col].to_numpy()
    ax.set_xticks(x, [f'$f={v:g}$' for v in s['f']])
    ax.set(ylabel='USD per original parcel', title='(d) Where the saving comes from')
    ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=1)
    for a in axes.flat:
        a.title.set_fontsize(9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG}.{ext}', dpi=300)


def regimes(c):
    """Routed regime of each case against the regime predicted by the closed forms."""
    cell = 0.7978845608028654
    def routed(r):
        if r.grid_flown == 0:
            return 'none'
        if r.grid_radius_mixed <= 1e-9:
            return 'clearable only'
        return 'all-eligible' if r.grid_radius_mixed >= cell * .999 else 'partial mixed'
    x = (c['B'] - c['D']) / (c['K'] * c['bar'])
    def predicted(i):
        r = c.loc[i]
        if x[i] >= 1:
            return 'all-eligible' if r.PiC > 0 else 'none'
        if x[i] > 0:
            l0 = (r.B - r.D) / r.K
            extra = r.eM * (l0 / r.bar) ** 2 * (r.B - r.D - 2 / 3 * r.K * l0)
            return 'partial mixed' if r.PiF + extra > 0 else 'none'
        return 'clearable only' if r.PiF > 0 else 'none'
    c = c.assign(index_mixed=x, regime=c.apply(routed, axis=1), regime_predicted=[predicted(i) for i in c.index])
    active = c[c['regime'] != 'none']
    l0 = np.clip((active['B'] - active['D']) / active['K'], 0, active['bar'])
    names = ['none', 'clearable only', 'partial mixed', 'all-eligible']
    table = {a: {b: int(((c['regime_predicted'] == a) & (c['regime'] == b)).sum()) for b in names} for a in names}
    return c, dict(agree=int((c['regime'] == c['regime_predicted']).sum()), table=table,
                   mixed_radius_r=float(np.corrcoef(active['grid_radius_mixed'], l0)[0, 1]),
                   counts={n: int((c['regime'] == n).sum()) for n in names})


def regime_figure(c):
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={'width_ratios': [1, 1.25]})
    style = {'none': ('#b8bec4', 'o'), 'clearable only': (DRONE, 'o'), 'partial mixed': ('#6baed6', 's'), 'all-eligible': (TRUCK, 'D')}
    cell = 0.7978845608028654
    ax = axes[0]
    a = c[c['regime'] != 'none']
    # One marker per distinct point, sized by the number of cases it holds; the benchmark's
    # radii lie on its grid of candidate levels (steps of 0.05 of the cell radius).
    pts = (a.assign(x=a['index_mixed'].round(3), y=(a['grid_radius_mixed'] / cell).round(3))
           .groupby(['x', 'y']).size().reset_index(name='n'))
    ax.scatter(pts['x'], pts['y'], s=8 + 9 * pts['n'], color=DRONE, alpha=.8, lw=.4, edgecolor='white', zorder=3,
               label='two-radius rule\n(routed cost)')
    for k in (1, 4, 12):
        ax.scatter([], [], s=8 + 9 * k, color=DRONE, alpha=.8, lw=.4, edgecolor='white', label=f'{k} case' + ('s' if k > 1 else ''))
    xs = np.linspace(-2.5, 2.8, 200)
    ax.plot(xs, np.clip(xs, 0, 1), color=INK, lw=1.6, label='$\\min\\{1,\\max\\{0,I_M\\}\\}$')
    ax.set(xlabel='$I_M=(B_M-D_\\rho)/(K_\\rho\\bar\\ell_\\rho)$, base radius / coverage bound', ylabel='Radius for mixed addresses / cell radius',
           title='(a) Radius for mixed addresses, cases with drones')
    ax.set_yticks([0, .2, .4, .6, .8, 1.], ['0', '0.2', '0.4', '0.6', '0.8', 'whole\nquadrant'])
    ax.legend(fontsize=7, frameon=False, loc='upper left', bbox_to_anchor=(0, .9), labelspacing=.6)
    ax = axes[1]
    y = 100 * c['PiF'] / c['c0']
    for name, (color, marker) in style.items():
        g = c['regime'] == name
        ax.scatter(c.loc[g, 'index_mixed'] + (c.loc[g, 'replicate'] - 1.5) * .03, y[g], s=12, color=color, marker=marker,
                   alpha=.75, lw=0, label=f'{name} ({int(g.sum())})')
    for v in (0, 1):
        ax.axvline(v, color='.45', lw=.8, ls=':')
    ax.axhline(0, color='.45', lw=.8, ls=':')
    ax.set(xlabel='$I_M$, base radius / coverage bound', ylabel='$\\Pi_F$ [% of truck-only cost]', ylim=(-40, 50), title='(b) Choice of the two-radius rule (routed cost)')
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    for a_ in axes:
        a_.title.set_fontsize(9)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/two_class_regimes.{ext}', dpi=300)

def baselines(c):
    """Uniform comparison of the two-class design with the baselines of Section 5.1."""
    data = json.loads((ROOT / 'data/selective_coverage.json').read_text())
    rows = pd.DataFrame(data['rows']).set_index(KEYS)
    base = rows[rows['policy'] == 'truck_only']['cost']
    pol = {'Inverse rule': rows[rows['policy'] == 'analytical_selective']['cost'],
           'Truck-only': base,
           'All-eligible': rows[rows['policy'] == 'all_eligible']['cost'],
           'Common-radius': rows[rows['policy'] == 'analytical_common']['cost'],
           'Two-radius rule': rows[rows['policy'] == 'analytical_two_fixed']['cost'],
           'Common-radius (routed cost)': rows[rows['policy'] == 'routed_common']['cost'],
           'Two-radius rule (routed cost)': rows[rows['policy'] == 'routed_selective']['cost']}
    out = []
    for name, cost in pol.items():
        ours = pol['Inverse rule']
        save = 100 * (base - cost) / base
        gap = 100 * (cost - ours) / base
        out.append(dict(policy=name, saving=float(save.mean()), enters=int((cost < base - 1e-9).sum()),
                        ours_better=int((gap > 1e-9).sum()), ours_worse=int((gap < -1e-9).sum()), gap=float(gap.mean())))
    return out


SWEEP = dict(fraction_full=np.linspace(.15, .9, 31), wage=np.arange(20., 100.1, 2.5),
             supervision=np.array([1., 1.5, 2., 3., 4., 6., 8., 12., 16., 24., 30.]),
             parcel_seconds=np.arange(0., 45.1, 2.5))


def _model_point(f, wage, mu, seconds):
    sc = scenario_for(DISTRICT, float(wage), float(mu), float(seconds))
    mix = AddressMix(fraction_fully_eligible=float(f), fully_eligible_parcels=1., mixed_parcels=3., mixed_eligible_parcels=1.)
    two = optimize_fixed_density(sc, mix, .5, policy='selective')
    com = optimize_fixed_density(sc, mix, .5, policy='common')
    c0 = two.truck_only_cost_per_parcel
    return dict(inverse=100 * max(c0 - two.cost_per_parcel, 0) / c0, common=100 * max(c0 - com.cost_per_parcel, 0) / c0)


def sensitivity(rows):
    """One factor at a time from the reference case: the model over each factor's range, and the
    routed result at every tested level (mean over the four spatial draws of the same setting)."""
    ctx = {}
    for r in rows:
        ctx.setdefault(tuple(r[k] for k in KEYS), {})[r['policy']] = r
    out = dict(reference=REFERENCE, model={}, routed={})
    for fac, grid in SWEEP.items():
        pts = []
        for x in grid:
            a = dict(REFERENCE, **{fac: float(x)})
            pts.append(dict(level=float(x), **_model_point(a['fraction_full'], a['wage'], a['supervision'], a['parcel_seconds'])))
        out['model'][fac] = pts
        levels = sorted({r[fac] for r in rows})
        tested = []
        for x in levels:
            a = dict(REFERENCE, **{fac: x})
            vs = [ctx[(a['fraction_full'], rp, a['wage'], a['supervision'], a['parcel_seconds'])] for rp in range(4)]
            c0 = [v['truck_only']['cost'] for v in vs]
            tested.append(dict(level=x,
                               inverse=float(np.mean([v['analytical_selective']['saving_percent'] for v in vs])),
                               common=float(np.mean([v['analytical_common']['saving_percent'] for v in vs])),
                               all_eligible=float(np.mean([v['all_eligible']['saving_percent'] for v in vs])),
                               gain=float(np.mean([100 * (v['analytical_common']['cost'] - v['analytical_selective']['cost']) / b
                                                   for v, b in zip(vs, c0)])),
                               enter_inverse=int(sum(v['analytical_selective']['flown_parcels'] > 0 for v in vs)),
                               enter_common=int(sum(v['analytical_common']['flown_parcels'] > 0 for v in vs)),
                               flown=float(np.mean([v['analytical_selective']['flown_parcels'] for v in vs])),
                               mixed_radius=float(np.mean([v['analytical_selective']['radius_mixed'] for v in vs]))))
        out['routed'][fac] = tested
    return out



def curve_shapes(sens):
    """Unit-free description of the model curves of the sensitivity figure (Section 5.2.3).

    Supervision: the saving is fitted as a - b/mu over the levels at which each policy enters
    (supervision cost is proportional to flights per operator). Wage: points added per 10 USD/h
    just above entry and between 90 and 100 USD/h. Composition: points added per 0.1 of f just
    above entry (0.25 to 0.35) and near f = 0.9 (0.8 to 0.9). Handling: where the two curves meet."""
    m = {fac: pd.DataFrame(pts).set_index('level') for fac, pts in sens['model'].items()}
    out = {}
    sup = m['supervision']
    for pol in ('inverse', 'common'):
        g = sup[sup[pol] > 0]
        b, a = np.polyfit(1 / g.index.values, g[pol].values, 1)
        out[f'supervision_{pol}'] = dict(ceiling=float(a), slope=float(-b), zero_at=float(-b / a),
                                         max_residual=float(np.abs(a + b / g.index.values - g[pol].values).max()))
    w = m['wage']['inverse']
    out['wage_inverse_per_10'] = dict(entry_35_45=float(w[45.] - w[35.]), high_90_100=float(w[100.] - w[90.]))
    f = m['fraction_full']['inverse']
    out['fraction_inverse_per_01'] = dict(entry_025_035=float(f[.35] - f[.25]), high_08_09=float(f[.9] - f[.8]))
    h = m['parcel_seconds']
    out['handling_meet_s'] = float(h.index[(h['inverse'] - h['common']) < .01][0])
    return out


def flight_economics(c):
    """Per-flight economics behind Section 5.2.3, in USD (model), and the causes of the cases in which
    the common-radius beats the inverse rule on tours.

    Values at the example case and at the entry points; thresholds solve Pi_F = 0 and Pi_C = 0 of
    Eq. (twonetworks); the handling time at which mixed flights pay to the cell edge solves
    B_M = D + K * cell radius."""
    from scipy.optimize import brentq
    sc = lambda w=65., mu=8., s=15.: scenario_for(DISTRICT, float(w), float(mu), float(s))
    ex, s0, s1 = margins(sc(), .5), margins(sc(s=0.), .5), margins(sc(s=1.), .5)
    per_s = s1['B'] - s0['B']
    out = dict(example={k: float(ex[k]) for k in ('B', 'V', 'D', 'K', 'bar', 'MF', 'MM', 'fixed')},
               parcel_depot_share=float(s0['B']), handling_per_s=float(per_s),
               flight_cost_mean=float(ex['D'] + 2 / 3 * ex['K'] * ex['bar']), flight_cost_edge=float(ex['D'] + ex['K'] * ex['bar']),
               handling_meet_s=float((ex['D'] + ex['K'] * ex['bar'] - s0['B']) / per_s),
               entry_eF=float(ex['fixed'] / ex['MF']),
               f_entry_inverse=float(brentq(lambda f: margins(sc(), f)['PiF'], .1, .5)),
               f_entry_common=float(brentq(lambda f: margins(sc(), f)['PiC'], .2, .6)),
               wage_35={k: float(margins(sc(w=35.), .5)[k]) for k in ('MF', 'MM')},
               mu_22={k: float(margins(sc(mu=2.2), .5)[k]) for k in ('D', 'MF')})
    def parts(mu=8., w=65.):
        scn = sc(w=w, mu=mu)
        m = ClearanceModel(scn, [AddressClass(.5, 1., 1.), AddressClass(.5, 3., 1.)], .5)
        d, h, pe = scn.drone, scn.hub, scn.economy.p_energy
        return dict(truck_hourly=float(m.gT), drone_hourly=float(d.gamma()), sortie=float(d.gamma() * d.sortie_fixed_h),
                    energy_and_restocking=float(pe * d.sortie_fixed_kwh + m.M * m.bT / h.replenish_parcels_per_trip - m.l),
                    stop_time_value=float(m.gT * scn.truck.stop_time_h), site=float(m.hub), restock_between_hubs=float(m.J),
                    energy=float(pe * d.sortie_fixed_kwh), restock_stem=float(m.M * m.bT / h.replenish_parcels_per_trip),
                    skipped_link=float(m.l), skipped_link_over_J_max=float(m.l * (528 / 792) / m.J))
    out['parts_mu8'], out['parts_mu22'] = parts(), parts(mu=2.2)
    out['mu_22']['K'] = float(margins(sc(mu=2.2), .5)['K'])
    out['wage_35']['fixed'] = float(margins(sc(w=35.), .5)['fixed'])
    out['example_PiF'], out['example_c0'] = float(ex['PiF']), float(ex['c0'])
    rows = pd.DataFrame(json.loads((ROOT / 'data/selective_coverage.json').read_text())['rows'])
    s = rows[rows.policy == 'analytical_selective'].set_index(KEYS)
    cm = rows[rows.policy == 'analytical_common'].set_index(KEYS)
    t = rows[rows.policy == 'truck_only'].set_index(KEYS)
    j = s.join(cm, lsuffix='_s', rsuffix='_c').join(t[['cost']].rename(columns={'cost': 'cost_t'}))
    worse = j[j.cost_s > j.cost_c + 1e-9]
    thin = worse[worse.flown_parcels_c == 0]
    rest = worse[worse.flown_parcels_c > 0]
    lose = j[(j.flown_parcels_s > 0) & (j.cost_s > j.cost_t)]
    out['common_beats_inverse'] = dict(cases=len(worse), thin_margin=len(thin),
                                       fewer_tours=int((rest.truck_tours_c < rest.truck_tours_s).sum()),
                                       same_tours=int((rest.truck_tours_c >= rest.truck_tours_s).sum()))
    out['losing_deployments'] = dict(cases=len(lose), predicted_percent_min=float((100 * lose.predicted_saving_s / lose.cost_t).min()),
                                     predicted_percent_max=float((100 * lose.predicted_saving_s / lose.cost_t).max()))
    lc = j[(j.flown_parcels_c > 0) & (j.cost_c > j.cost_t)]
    out['losing_deployments_common'] = dict(cases=len(lc), predicted_percent_max=float((100 * lc.predicted_saving_c / lc.cost_t).max()),
                                            loss_points_max=float((100 * (lc.cost_c - lc.cost_t) / lc.cost_t).max()))
    return out


def closed_vs_model(c):
    """Eq. (twonetworks) against the full model's planned savings, case by case.

    Pi_C and Pi_F are the model's cost at corner coverage, so they equal the planned savings of the
    common-radius and the inverse rule unless the rule also flies some mixed addresses. Also counts
    the entry reversal on tours (two-radius rule (routed cost) enters, common-radius (routed cost) not)."""
    rows = pd.DataFrame(json.loads((ROOT / 'data/selective_coverage.json').read_text())['rows']).set_index(KEYS)
    x = c.set_index(KEYS)
    sel = rows[rows.policy == 'analytical_selective']
    com = rows[rows.policy == 'analytical_common']
    dF = 100 * (x['PiF'].clip(lower=0) - sel['predicted_saving']) / x['model_c0']
    dC = 100 * (x['PiC'].clip(lower=0) - com['predicted_saving']) / x['model_c0']
    off = dF.abs() > 1e-6
    rs = rows[rows.policy == 'routed_selective']['flown_parcels'] > 0
    rc = rows[rows.policy == 'routed_common']['flown_parcels'] > 0
    return dict(common_exact=int((dC.abs() <= 1e-6).sum()), common_max_diff=float(dC.abs().max()),
                inverse_exact=int((~off).sum()), inverse_off=int(off.sum()),
                inverse_off_mixed_flown=int((off & (sel['radius_mixed'] > 0)).sum()),
                inverse_understatement_min=float(-dF[off].max()), inverse_understatement_max=float(-dF[off].min()),
                only_inverse_model=int(((x['PiF'] > 0) & (x['PiC'] <= 0)).sum()),
                only_two_radius_routed=int((rs & ~rc).sum()))

def sensitivity_figure(sens):
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.0), sharey=True)
    labels = dict(fraction_full='Clearable share $f$', wage='Truck wage [USD/h]', supervision='Drones per operator',
                  parcel_seconds='Parcel handling [s]')
    for ax, fac in zip(axes, SWEEP):
        m = pd.DataFrame(sens['model'][fac])
        t = pd.DataFrame(sens['routed'][fac])
        ax.fill_between(m['level'], m['common'], m['inverse'], color=DRONE, alpha=.13, lw=0)
        ax.plot(m['level'], m['inverse'], color=DRONE, lw=1.8)
        ax.plot(m['level'], m['common'], color=TRUCK, lw=1.8)
        ax.scatter(t['level'], t['inverse'], s=22, color=DRONE, zorder=3)
        ax.scatter(t['level'], t['common'], s=22, color=TRUCK, marker='D', zorder=3)
        ax.axvline(REFERENCE[fac], color='.6', lw=.8, ls=':')
        if fac == 'supervision':
            ax.set_xscale('log'); ax.set_xticks([1, 2, 4, 8, 16, 30]); ax.set_xticklabels(['1', '2', '4', '8', '16', '30'])
        ax.set_xlabel(labels[fac])
    axes[0].set_ylabel('Saving vs truck-only [%]')
    axes[0].set_ylim(bottom=-1)
    # One entry per policy: the line is the model's prediction, the points are routed results.
    h = [Line2D([], [], color=DRONE, lw=1.8, marker='o', ms=4.5), Line2D([], [], color=TRUCK, lw=1.8, marker='D', ms=4),
         Patch(facecolor=DRONE, alpha=.13, lw=0)]
    fig.legend(h, ['Inverse rule', 'Common-radius', 'Gain from separate radii'], loc='lower center', ncol=3,
               frameon=False, fontsize=7.6, bbox_to_anchor=(.5, -.06))
    fig.tight_layout(rect=(0, .08, 1, 1))
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'figures/two_class_sensitivity.{ext}', dpi=220, bbox_inches='tight')


def main():
    c = load()
    two, com = c['two_flown'] > 0, c['com_flown'] > 0
    pt, pc = c['PiF'] > 0, c['PiC'] > 0
    both = c[two & com]
    subsidy = 100 * (-both['eM'] * both['MM']).clip(lower=0) / both['c0']
    res = dict(cases=len(c),
               entry=dict(two_agree=int((pt == two).sum()), common_agree=int((pc == com).sum()), wedge_routed=int((two & ~com).sum()),
                          wedge_predicted=int((pt & ~pc).sum()), wedge_both=int((two & ~com & pt & ~pc).sum())),
               fit=dict(two_r=float(np.corrcoef(c['p_two'], c['save_two'])[0, 1]), common_r=float(np.corrcoef(c['p_com'], c['save_com'])[0, 1]),
                        gain_r=float(np.corrcoef(c['p_gain'], c['gain'])[0, 1]), two_mae=float((c['p_two'] - c['save_two']).abs().mean()),
                        common_mae=float((c['p_com'] - c['save_com']).abs().mean()), gain_mae=float((c['p_gain'] - c['gain']).abs().mean())),
               subsidy=dict(cases=len(both), r=float(np.corrcoef(both['gain'], subsidy)[0, 1]), mean_gain=float(both['gain'].mean()),
                            mean_subsidy=float(subsidy.mean())),
               mixed=dict(active=int(two.sum()), hub_margin_positive=int((c[two]['base_hub'] > 0).sum()), served=int((c[two]['two_radius_mixed'] > 0).sum()),
                          both=int(((c[two]['base_hub'] > 0) & (c[two]['two_radius_mixed'] > 0)).sum()),
                          edge_positive=int((c[two]['base_edge'] > 0).sum()), edge_positive_served=int(((c[two]['base_edge'] > 0) & (c[two]['two_radius_mixed'] > 0)).sum())),
               effects=main_effects(c), eta=dict(save=eta(c, 'save_two'), gain=eta(c, 'gain')), sources=sources(c))
    res['gain_by_wage_mu'] = {f'{int(k[0])}|{int(k[1])}': float(v) for k, v in c.groupby(['supervision', 'wage'])['gain'].mean().items()}
    res['gain_by_wage_handling'] = {f'{int(k[0])}|{int(k[1])}': float(v) for k, v in c.groupby(['parcel_seconds', 'wage'])['gain'].mean().items()}
    res['baselines'] = baselines(c)
    print(pd.DataFrame(res['baselines']).round(2).to_string())
    c, res['regimes'] = regimes(c)
    regime_figure(c)
    res['tent'], res['entry_wages'] = sweeps()
    res['sensitivity'] = sensitivity(json.loads((ROOT / 'data/selective_coverage.json').read_text())['rows'])
    sensitivity_figure(res['sensitivity'])
    res['curve_shapes'] = curve_shapes(res['sensitivity'])
    res['flight_economics'] = flight_economics(c)
    res['closed_vs_model'] = closed_vs_model(c)
    print('closed vs model', json.dumps(res['closed_vs_model'], indent=1))
    print('flight economics', json.dumps(res['flight_economics'], indent=1))
    print('curve shapes', json.dumps(res['curve_shapes'], indent=1))
    for fac, t in res['sensitivity']['routed'].items():
        print(fac, [(r['level'], round(r['inverse'], 1), round(r['common'], 1), round(r['gain'], 1)) for r in t])
    res['entry'] = res['entry'] | {}
    res2 = dict(res)
    res2['entry'] = res['entry_wages']
    figure(c, res2)
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ('tent', 'entry_wages')}, indent=0, default=float)[:5200])
    t = pd.DataFrame(res['tent'])
    print(t.pivot(index='wage', columns='mu', values='model').round(2).to_string())
    print('closed vs model', float((t['closed'] - t['model']).abs().mean()), float((t['closed'] - t['model']).abs().max()))
    print(pd.DataFrame(res['entry_wages']).to_string())


if __name__ == '__main__':
    main()
