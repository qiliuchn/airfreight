"""R3-R4 of notes/46: calibrated radius profile, entry, and policy comparison.

Uses the LMRRC address-class shares (exp21, by metro and eligibility rule) and
the planned stop and parcel times estimated there (zone fixed effects, volume
and time-window controls). For each metro, truck wage, and timing assumption,
the analytical model of airfreight.clearance chooses the hub count in the area planned
(hub_counts) and compares:

* inverse rule: one radius per class (pool-adjacent-violators, exact with
  slack hub capacity);
* two radii: one for clearable stops, one for non-clearable stops;
* common radius: one radius for all eligible parcels;
* truck-only.

Timing assumptions: 'calibrated' (metro s_T, s_p from LMRRC), 'paper' (the
synthetic base: s_T = 90 s, s_p = 15 s), and 'stop90' (s_T = 90 s with the
calibrated s_p). The calibrated cases use each metro's measured demand density
and the tour constant that reproduces its local driving per stop (exp32); the
'paper' case keeps the synthetic 100 parcels/km2/day and k = 0.72. Other inputs
follow the numerical inputs in Supplement S2, with hub capacity slack (checked) and range 4 km.

Geometry (Section 5.4): each zone is planned over its own area, and a metro planned as one zone
over the total area of its zones. The model's costs depend on the hub density, not on the area,
so the area only sets which hub counts are tried. Each zone's van carries its measured parcels per
route, and its station distance reproduces its measured depot legs (time per route to and from the
station, exp38): the same distance serves the restocking trips. The synthetic 'paper' case keeps a
50 km2 district, a 4 km station distance, and vans of 150 parcels.

Zoned plans (Supplement S6): the calibrated and 's_T = 90 s' cases are
also planned zone by zone, with the zones of exp38, each with its own classes,
density, and tour constant; a metro's saving is the sum over its zones, weighted by
each zone's truck-only cost. The homogeneous metro rows are kept for the
illustrations in Section 5.4 and Supplement S6.

Run: .venv/bin/python experiments_v1/exp22_lmrrc_rule.py   (needs exp38 for the zones)
Add --table to print the rows of the calibrated table from the saved results.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import Scenario, lmrrc
from airfreight.clearance import AddressClass, ClearanceModel

COMP = json.loads((ROOT / 'data/lmrrc_composition.json').read_text())
OUT = ROOT / 'data/lmrrc_rule.json'
WAGES = [35., 45., 65.]
SITE = 50.   # site cost per hub [USD/day] in the Amazon tests (Section 5.4); exp40 varies it
HUBS = range(1, 41)
AREA = 50.          # synthetic district (Sections 4 and 5.2, and the 'paper' timing)
MAX_HUB_DENSITY = .8   # hubs/km2, as 40 hubs in 50 km2
MIN_HUB_DENSITY = .02
DENSITY_STEP = .02     # largest relative step between hub densities tried in a large area
RULES = [lmrrc.BASE_RULE, 'S/base/2.3kg', 'L/base/3.6kg']
# Measured density and matched tour constant by metro, from exp32; 'All' is the
# calibrated base. The 'paper' timing keeps the synthetic density and constant.
OVERVIEW = json.loads((ROOT / 'data/lmrrc_overview.json').read_text())
LOCAL = {m: (float(r['density']), float(r['chi'])) for m, r in zip(OVERVIEW['metros'], OVERVIEW['rows'])}
DENSITY, K_ROUTE = LOCAL['All']
DENSITY_PAPER, K_PAPER = 100., 0.72
EXAMPLE_HUBS = 6   # best all-metro network at 45 USD/h, used by the worked examples


def classes_for(metro, rule):
    if rule == lmrrc.BASE_RULE:
        rows = COMP['base_rule_class_shares'][metro]
    else:
        rows = COMP.setdefault('_extra', {}).get((metro, rule))
    rows = [r for r in rows if r['share'] > 0]
    total = sum(r['share'] for r in rows)   # saved shares are rounded
    return [AddressClass(r['share'] / total, r['n'], r['k']) for r in rows]


def extra_class_shares():
    """Class shares for the non-base eligibility rules (recomputed from raw data)."""
    routes, stops, packages = lmrrc.load_tables()
    metro_of = routes.set_index('route_id')['metro']
    out = {}
    for rule in RULES[1:]:
        comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[rule].eligible(packages))
        comp['metro'] = comp['route_id'].map(metro_of)
        for metro, c in [('All', comp)] + list(comp.groupby('metro')):
            t = lmrrc.class_shares(c)
            out[(metro, rule)] = t[['n', 'k', 'share']].to_dict('records')
    return out


def timings(metro):
    fits = COMP['stop_times']
    f = fits['regressions']['zone_fe_controls'] if metro == 'All' else fits['by_metro'][metro]['fit']
    s_T, s_p = f['s_T'], f['s_p']
    return {'calibrated': (s_T, s_p), 'paper': (90., 15.), 'stop90': (90., s_p)}


def scenario(wage, s_T, s_p, mu=8., density=DENSITY, site=20.):
    return Scenario().vary(zone__area_km2=AREA, zone__demand_density=density, zone__linehaul_km=4.,
                           truck__wage=wage, truck__stop_time_h=s_T / 3600, truck__parcel_time_h=s_p / 3600,
                           drone__range_km=4., drone__span_of_control=mu, hub__cost_per_day=site,
                           hub__max_pads=60)


def hub_counts(area):
    """Hub counts tried in an area: every count whose hub density lies in
    [MIN_HUB_DENSITY, MAX_HUB_DENSITY] (at least one hub), thinned in a large area so that
    consecutive densities differ by at most DENSITY_STEP. In 50 km2 this is 1..40."""
    lo, hi = max(1, math.floor(MIN_HUB_DENSITY * area)), max(1, math.floor(MAX_HUB_DENSITY * area))
    out, n = [], lo
    while n <= hi:
        out.append(n)
        n = max(n + 1, math.floor(n * (1 + DENSITY_STEP)))
    return out


def geometry(zone):
    """Area, station distance, and van load of a zone (dict from exp38) or of a pooled set of zones."""
    zs = zone if isinstance(zone, list) else [zone]
    sc = Scenario()
    stem_h = sum(z['stem_h'] * z['timed_routes'] for z in zs) / sum(z['timed_routes'] for z in zs)
    return dict(area_km2=sum(z['area_km2'] for z in zs),
                linehaul_km=stem_h * sc.truck.v / (2 * sc.zone.circuity),   # depot legs of stem_h hours
                capacity=int(round(sum(z['parcels'] for z in zs) / sum(z['routes'] for z in zs))))


def with_geometry(sc, g):
    return sc.vary(zone__area_km2=g['area_km2'], zone__linehaul_km=g['linehaul_km'], truck__capacity=g['capacity'])


def metro_zones(metro):
    zones = json.loads(ZONES_FILE.read_text())['zones']
    return [z for z in zones if metro == 'All' or z['metro'] == metro]


def metro_scenario(metro, wage, mu=8.):
    """Calibrated scenario of a metro as one zone: its times, density, tour constant, and geometry."""
    s_T, s_p = timings(metro)['calibrated']
    density, chi = LOCAL[metro]
    sc = scenario(float(wage), s_T, s_p, mu=mu, density=density, site=SITE).vary(zone__k_local=chi)
    return with_geometry(sc, geometry(metro_zones(metro)))


def restricted(m: ClearanceModel, groups):
    """Best coverage when the classes in each group share one radius."""
    lbar = min(m.L, m.lR)
    k = len(groups)

    def expand(r):
        a = np.zeros(len(m.pi))
        for g, x in zip(groups, r):
            a[g] = (np.clip(x, 0, lbar) / m.L) ** 2
        return a

    grid = np.linspace(0, lbar, 25)
    if k == 1:
        cands = [[x] for x in grid]
    else:
        cands = [[x, y] for x in grid for y in grid]
    best = min(cands, key=lambda r: m.cost(expand(r)))
    res = minimize(lambda r: m.cost(expand(r)), best, method='Nelder-Mead',
                   options=dict(xatol=1e-6, fatol=1e-12, maxiter=2000))
    r = np.clip(res.x, 0, lbar) if m.cost(expand(res.x)) < m.cost(expand(best)) else np.asarray(best)
    return expand(r), r


def evaluate(classes, sc):
    clear = [j for j, c in enumerate(classes) if c.clearable]
    other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    best = {}
    area = sc.zone.area_km2
    for N in hub_counts(area):
        m = ClearanceModel(sc, classes, N / area)
        c0 = m.truck_only()
        rule, a_rule = m.rule_pav()
        a_two, r_two = restricted(m, [clear, other])
        a_one, r_one = restricted(m, [clear + other])
        lbar = min(m.L, m.lR)
        edge = (lbar / m.L) ** 2
        a_all = np.zeros(len(m.pi))
        a_all[clear + other] = edge
        for name, a, extra in [('inverse_rule', a_rule, dict(radii=rule)), ('two_radii', a_two, dict(r=r_two)),
                               ('common_radius', a_one, dict(r=r_one)), ('all_eligible', a_all, {})]:
            if name == 'all_eligible' and (m.parts(a)['utilization'] > 1 + 1e-9 or m.L > m.lR + 1e-9):
                continue        # Algorithm 4: skip hub counts whose hubs cannot carry the load
            cost = m.cost(a)
            if name not in best or cost < best[name]['cost']:
                best[name] = dict(cost=cost, N=N, a=a, m=m, **extra)
    out = {}
    for name, b in best.items():
        m, a = b['m'], b['a']
        c0 = m.truck_only()
        # The all-eligible baseline flies every eligible parcel even when that loses money.
        active = b['cost'] < c0 - 1e-12 or name == 'all_eligible'
        parts = m.parts(a)
        rec = dict(active=bool(active), hubs=b['N'] if active else 0, hub_density=b['N'] / area if active else 0.,
                   cell_km=m.L,
                   saving_percent=100 * (c0 - b['cost']) / c0 if active else 0.,
                   flown_share=parts['phi'] if active else 0.,
                   stops_removed_share=float(m.pi[m.clear] @ a[m.clear]) if active else 0.,
                   utilization=parts['utilization'] if active else 0.)
        if name == 'inverse_rule':
            r = b['radii']
            lb = min(m.L, m.lR)
            reach = np.minimum(m.radii_before_cap(r), lb)
            rec['interior_share'] = (float(sum(m.pi[j] for j in clear if reach[j] < lb - 1e-6)
                                           / sum(m.pi[j] for j in clear)) if (clear and active) else 0.)
            rec['mixed_flight_index'] = float((r.base_saving - r.marginal_fixed) / (r.marginal_per_km * lb))
            prof = {}
            for j in clear:
                n = classes[j].parcels
                if n <= 6:
                    prof[int(round(n))] = float(r.radii_km[j]) if active else 0.
            rec.update(radius_by_parcels=prof,
                       base_radius_km=float(r.radii_km[other[0]]) if (other and active) else 0.,
                       stop_value_usd=float(r.stop_values[clear[0]]), base_saving_usd=float(r.base_saving),
                       marginal_fixed_usd=float(r.marginal_fixed), per_km_usd=float(r.marginal_per_km),
                       largest_clearable=(float(r.stop_values[clear[0]] / (r.marginal_fixed - r.base_saving))
                                          if r.marginal_fixed > r.base_saving else None))
        out[name] = rec
    out['truck_only_cost'] = float(best['inverse_rule']['m'].truck_only())
    return out


ZONES_FILE = ROOT / 'data/lmrrc_zones.json'
POLICY_KEYS = ('inverse_rule', 'two_radii', 'common_radius', 'all_eligible')


def zone_classes(z, rule):
    rows = [r for r in z['classes'][rule] if r['share'] > 0]
    total = sum(r['share'] for r in rows)
    return [AddressClass(r['share'] / total, r['n'], r['k']) for r in rows]


def zone_scenario(z, wage, s_T, s_p, mu=8.):
    sc = scenario(float(wage), s_T, s_p, mu=mu, density=z['density'], site=SITE).vary(zone__k_local=z['chi'])
    return with_geometry(sc, geometry(z))


def aggregate(results):
    """Metro result from zone results: savings weighted by each zone's truck-only cost."""
    w = np.array([r['parcels'] * r['truck_only_cost'] for r in results])
    out = {}
    for p in POLICY_KEYS:
        s = np.array([r[p]['saving_percent'] for r in results])
        out[p] = dict(saving_percent=float(w @ s / w.sum()),
                      zones_entered=int(sum(r[p]['active'] for r in results)), zones=len(results),
                      entered_parcel_share=float(sum(r['parcels'] for r in results if r[p]['active'])
                                                 / sum(r['parcels'] for r in results)),
                      flown_share=float(np.average([r[p]['flown_share'] for r in results],
                                                   weights=[r['parcels'] for r in results])))
    return out


def zoned_rows():
    zones = json.loads(ZONES_FILE.read_text())['zones']
    rows, cache = [], {}
    for rule in RULES:
        for metro in (['All', 'Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle'] if rule == lmrrc.BASE_RULE else ['All']):
            zs = [z for z in zones if metro == 'All' or z['metro'] == metro]
            for timing in (('calibrated', 'stop90') if rule == lmrrc.BASE_RULE else ('calibrated',)):
                for wage in WAGES:
                    res = []
                    for z in zs:
                        key = (z['label'], rule, timing, wage)
                        if key in cache:
                            res.append(cache[key])
                            continue
                        s_T, s_p = timings(z['metro'])[timing]
                        r = evaluate(zone_classes(z, rule), zone_scenario(z, wage, s_T, s_p))
                        rec = dict(label=z['label'], parcels=z['parcels'], density=z['density'],
                                   truck_only_cost=r['truck_only_cost'])
                        for p in POLICY_KEYS:
                            rec[p] = {k: v for k, v in r[p].items() if k in ('active', 'hubs', 'hub_density', 'saving_percent',
                                                                             'flown_share', 'stops_removed_share',
                                                                             'base_radius_km', 'radius_by_parcels',
                                                                             'interior_share', 'mixed_flight_index')}
                        cache[key] = rec
                        res.append(rec)
                    agg = aggregate(res)
                    rows.append(dict(rule=rule, metro=metro, timing=timing, wage=wage, zoned=True, zones=res, **agg))
                    print('zoned', rule, metro, timing, wage, {p: round(agg[p]['saving_percent'], 2) for p in POLICY_KEYS},
                          {p: f"{agg[p]['zones_entered']}/{agg[p]['zones']}" for p in POLICY_KEYS}, flush=True)
    return rows


def main():
    extra = extra_class_shares()
    COMP['_extra'] = extra
    rows = []
    metros = ['All', 'Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle']
    for rule in RULES:
        for metro in (metros if rule == lmrrc.BASE_RULE else ['All']):
            classes = classes_for(metro, rule)
            for timing, (s_T, s_p) in timings(metro).items():
                if rule != lmrrc.BASE_RULE and timing != 'calibrated':
                    continue
                for wage in WAGES:
                    density, k_local = (DENSITY_PAPER, K_PAPER) if timing == 'paper' else LOCAL[metro]
                    sc = scenario(wage, s_T, s_p, density=density, site=SITE).vary(zone__k_local=k_local)
                    if timing != 'paper':
                        sc = with_geometry(sc, geometry(metro_zones(metro)))
                    res = evaluate(classes, sc)
                    rows.append(dict(rule=rule, metro=metro, timing=timing, s_T=s_T, s_p=s_p, density=density,
                                     k_local=k_local, wage=wage, **res))
                    ir, tw, cr = res['inverse_rule'], res['two_radii'], res['common_radius']
                    print(f"{rule:13s} {metro:11s} {timing:10s} w={wage:.0f} sT={s_T:.0f} sp={s_p:.0f} | "
                          f"rule {ir['saving_percent']:.2f}% N={ir['hubs']} | two {tw['saving_percent']:.2f}% | "
                          f"common {cr['saving_percent']:.2f}% | radii {ir['radius_by_parcels']} base {ir['base_radius_km']:.2f} "
                          f"| n* {ir['largest_clearable']} util {ir['utilization']:.2f}", flush=True)
    rows += zoned_rows()
    OUT.write_text(json.dumps(dict(wages=WAGES, hub_density=[MIN_HUB_DENSITY, MAX_HUB_DENSITY], rules=RULES,
                                   rows=rows), indent=1))


def table():
    """Print the LaTeX rows of Table tab:calibrated from the saved results."""
    rows = json.loads(OUT.read_text())['rows']
    cases = [(m, 'calibrated', 'All metros' if m == 'All' else m)
             for m in ('All', 'Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle')]
    cases += [('All', 'stop90', '$s_T=90$~s'), ('All', 'paper', 'Synthetic')]
    for metro, timing, label in cases:
        cells = [label]
        zoned = timing != 'paper'          # the synthetic inputs are uniform: one zone
        for wage in WAGES:
            r = next(x for x in rows if x['rule'] == lmrrc.BASE_RULE and x['metro'] == metro
                     and x['timing'] == timing and x['wage'] == wage and x.get('zoned', False) == zoned)
            # all eligible is reported in Table amazonbaselines (exp33 --table)
            cells += [f"{r[p]['saving_percent']:.2f}" if r[p]['saving_percent'] > 0 else '0'
                      for p in ('common_radius', 'two_radii', 'inverse_rule')]
            cells.append(f"{r['inverse_rule']['zones_entered']}/{r['inverse_rule']['zones']}" if zoned else '1/1')
        print(' & '.join(cells) + '\\\\')


if __name__ == '__main__':
    table() if '--table' in sys.argv else main()
