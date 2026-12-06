"""Targeted multi-class tests (Section 5.2 and Supplement S4): matched comparisons and other regimes.

A. Matched eligibility. Every address has two parcels and half of all parcels are
   eligible; a share t of addresses has both eligible, 1 - 2t has one, and t has none.
   Total eligibility, parcels per stop, and costs stay fixed while the clearable share
   (t) changes, which isolates the value of knowing whether a flight removes a stop.
B. Fixed handling workload. The truck's time per address, s_T + sigma s_p, is held at the
   Amazon value while its split between stop time and parcel time changes, which tests
   whether the split itself decides when per-class radii pay.
C. Other regimes. The broad sweep of exp36 only met load-limited trucks, positive
   restocking between hubs, and slack hub capacity. Here hours-limited trucks, binding
   hub capacity, a restocking kink, and a short flight range are imposed, and the
   inverse rule is compared with the four baselines; every policy keeps only hub
   counts whose hubs carry its load.
D. Routed check (--routed) of A and B with the routing evaluator.

Run: .venv/bin/python experiments_v1/exp37_multiclass_targeted.py [--routed]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight.clearance import AddressClass, ClearanceModel
from exp22_lmrrc_rule import AREA, scenario
from exp36_multiclass_guidance import CHI, designs, groups, make_classes

OUT = ROOT / 'data/multiclass_targeted.json'
OUT_ROUTED = ROOT / 'data/multiclass_targeted_routed.json'
HUBS = range(1, 26)
SHARES_T = [round(x, 2) for x in np.arange(0., .51, .05)]
SPLITS = [round(x, 2) for x in np.arange(0., 1.01, .1)]
WORK = 44. + 1.65 * 42.        # Amazon seconds per address at 1.65 parcels per stop
POLICIES = ('inverse_rule', 'two_radii', 'common_radius', 'all_eligible')


def matched_classes(t):
    rows = [(t, 2., 2.), (1 - 2 * t, 2., 1.), (t, 2., 0.)]
    rows = [r for r in rows if r[0] > 1e-9]
    total = sum(r[0] for r in rows)
    return [AddressClass(w / total, n, k) for w, n, k in rows]


def best_by_policy(sc, classes):
    best = {}
    for N in HUBS:
        m = ClearanceModel(sc, classes, N / AREA)
        cov, rule, base, lbar = designs(m, classes)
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
        out[name] = dict(saving=100 * (c0 - c) / c0 if active else 0., hubs=N if active else 0)
    return out


def part_a():
    rows = []
    for t in SHARES_T:
        for s_T, s_p in ((90., 15.), (44., 42.)):
            for wage in (45., 65.):
                sc = scenario(wage, s_T, s_p, density=32.).vary(zone__k_local=CHI)
                rows.append(dict(t=t, s_T=s_T, s_p=s_p, wage=wage, **best_by_policy(sc, matched_classes(t))))
    return rows


def part_b():
    rows = []
    classes = make_classes(1.65, .7)
    sigma = sum(c.share * c.parcels for c in classes)
    for share in SPLITS:
        s_T, s_p = share * WORK, (1 - share) * WORK / sigma
        for wage in (45., 65.):
            for density in (32., 100.):
                sc = scenario(wage, s_T, s_p, density=density).vary(zone__k_local=CHI)
                res = best_by_policy(sc, classes)
                rows.append(dict(stop_share=share, s_T=s_T, s_p=s_p, wage=wage, density=density, **res))
    return rows


REGIMES = {
    'baseline': {},
    'hours-limited trucks': dict(truck__capacity=1000),
    'binding hub capacity': dict(hub__max_pads=1),
    'restocking kink': dict(hub__replenish_parcels_per_trip=40.),
    'short flight range': dict(drone__range_km=3.),
}


def part_c():
    rows = []
    classes = make_classes(1.65, .7)
    for regime, change in REGIMES.items():
        for s_T, s_p in ((44., 42.), (90., 15.)):
            for wage in (45., 65.):
                sc = scenario(wage, s_T, s_p, density=32.).vary(zone__k_local=CHI, **change)
                best = {}
                for N in HUBS:
                    m = ClearanceModel(sc, classes, N / AREA)
                    rule, a_rule = m.rule_pav()
                    cov, _, _, _ = designs(m, classes)
                    cand = dict(inverse_rule=(a_rule, rule), two_radii=(cov['two_radii'], None),
                                common_radius=(cov['common_radius'], None), all_eligible=(cov['all_eligible'], None))
                    for name, (a, r) in cand.items():
                        feasible = m.parts(a)['utilization'] <= 1 + 1e-9 and (name != 'all_eligible' or m.L <= m.lR + 1e-9)
                        c = m.cost(a)
                        if feasible and (name not in best or c < best[name][0]):
                            best[name] = (c, N, m, a, r)
                c0 = best['inverse_rule'][2].truck_only()
                rec = dict(regime=regime, s_T=s_T, s_p=s_p, wage=wage)
                for name, (c, N, m, a, r) in best.items():
                    active = c < c0 - 1e-12 or name == 'all_eligible'   # all eligible never declines
                    rec[name] = dict(saving=100 * (c0 - c) / c0 if active else 0., hubs=N if active else 0)
                    if name == 'inverse_rule':
                        rec['multipliers'] = dict(theta=float(r.theta), iota=float(r.iota), nu=float(r.nu),
                                                  range_limited=bool(m.lR < m.L))
                # How many hub counts the two-radius rule must skip because they overload the hubs.
                rec['two_radii_infeasible_hub_counts'] = int(sum(
                    ClearanceModel(sc, classes, N / AREA).parts(designs(ClearanceModel(sc, classes, N / AREA), classes)[0]['two_radii'])['utilization'] > 1 + 1e-9
                    for N in HUBS))
                rows.append(rec)
                print(regime, s_T, wage, {k: (round(v['saving'], 2), v['hubs']) for k, v in rec.items() if isinstance(v, dict) and 'saving' in v},
                      rec['multipliers'], rec['two_radii_infeasible_hub_counts'], flush=True)
    return rows


def routed():
    from exp15_selective_coverage import Demand, RoutedDistrict, scenario_for
    import exp19_parcel_count_rule as exp19
    area, density, pads, draws = 10., 100., 16, 4
    radius = math.sqrt(area / math.pi)
    rows = []
    cases = [('matched', t, (s_T, s_p)) for t in (.1, .3, .5) for s_T, s_p in ((90., 15.), (44., 42.))]
    sigma = sum(c.share * c.parcels for c in make_classes(1.65, .7))
    cases += [('split', share, (share * WORK, (1 - share) * WORK / sigma)) for share in (.2, .5, .8)]
    for kind, level, (s_T, s_p) in cases:
        classes = matched_classes(level) if kind == 'matched' else make_classes(1.65, .7)
        for rep in range(draws):
            rng = np.random.default_rng(np.random.SeedSequence(0x37A1, spawn_key=(rep, int(level * 100), len(kind))).generate_state(1)[0])
            n_addr = int(round(density * area / sum(c.share * c.parcels for c in classes)))
            labels = rng.choice(len(classes), n_addr, p=[c.share for c in classes])
            dist = radius * np.sqrt(rng.random(n_addr))
            ang = rng.uniform(0, 2 * math.pi, n_addr)
            xy = dist[:, None] * np.column_stack([np.cos(ang), np.sin(ang)])
            parcels = np.array([classes[j].parcels for j in labels]).astype(int)
            eligible = np.array([classes[j].eligible for j in labels]).astype(int)
            d = Demand(xy, parcels, eligible == parcels, eligible, np.zeros((1, 2)), np.zeros(n_addr, dtype=int),
                       dist, np.array([0., -4.]), radius, area, rep)
            exp19.SECONDS = s_p
            wage = 65. if kind == 'matched' else 45.   # matched mixes enter only at the higher wage
            district = RoutedDistrict(d, scenario_for(d, wage, 8., s_p).vary(hub__max_pads=pads, truck__stop_time_h=s_T / 3600))
            sc = scenario_for(d, wage, 8., s_p).vary(hub__max_pads=pads, truck__stop_time_h=s_T / 3600)
            m = ClearanceModel(sc, classes, 1 / area)
            cov, _, _, _ = designs(m, classes)
            c0m = m.truck_only()
            base = exp19.evaluate(district, labels, sc, [0.] * len(classes))['cost']
            rec = dict(kind=kind, level=level, s_T=s_T, s_p=s_p, wage=wage, replicate=rep)
            for name in POLICIES:
                a = cov[name] if (m.cost(cov[name]) < c0m or name == 'all_eligible') else np.zeros(len(classes))
                res = exp19.evaluate(district, labels, sc, list(m.L * np.sqrt(np.clip(a, 0, None))))
                rec[name] = dict(saving=100 * (base - res['cost']) / base, feasible=res.get('feasible', True),
                                 predicted=100 * (c0m - m.cost(a)) / c0m if a.any() else 0.)
            rows.append(rec)
            print(kind, level, s_T, rep, {k: round(rec[k]['saving'], 2) for k in POLICIES}, flush=True)
    OUT_ROUTED.write_text(json.dumps(dict(rows=rows, area_km2=area, density=density, pads=pads, draws=draws), indent=1))


if __name__ == '__main__':
    if '--routed' in sys.argv:
        routed()
    else:
        res = dict(matched=part_a(), split=part_b(), regimes=part_c(), work_seconds=WORK)
        OUT.write_text(json.dumps(res, indent=1))
