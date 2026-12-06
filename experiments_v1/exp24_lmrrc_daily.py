"""R6 of notes/46: plan on the average day, dispatch on each actual day.

For each station, the hub density and the inverse-rule radii are chosen from
the station's average address composition (planning). Each day's actual
composition is then served with (a) the planned radii, unchanged, and (b) radii
re-optimized for that day at the same hub density. Two notions of a "day" are
used: a station-day with at least five sampled routes, and a single route, a
higher-variance proxy for one hub area's demand on one day. The dataset samples
routes, so station-day composition includes sampling noise.

Reported: the saving lost by not re-optimizing, days on which the planned
radii lose money, day-to-day variation of the optimal radii, and the gap between
the mean daily optimum and the saving computed at the average composition (a
Jensen-type check of planning on the average day).

Inputs: metro stop and parcel times from exp21, each metro's measured density and
matched tour constant (exp32), base eligibility rule, 8 drones per
operator, each zone planned over its own area with its station distance and van load (exp22),
slack hub capacity.

Run: .venv/bin/python experiments_v1/exp24_lmrrc_daily.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import lmrrc
from airfreight.clearance import AddressClass, ClearanceModel
import experiments_v1.exp22_lmrrc_rule as e22

OUT = ROOT / 'data/lmrrc_daily.json'
WAGES = [35., 45., 65.]
MIN_ROUTES = 5


def classes_from(comp):
    t = lmrrc.class_shares(comp)
    t = t[t['share'] > 0]
    return [AddressClass(float(s), float(n), float(k)) for s, n, k in zip(t['share'], t['n'], t['k'])]


def radius_lookup(model, rule, classes):
    """Planned radius by (clearable, rounded n); non-clearable share the base radius."""
    clear = {}
    base = 0.
    for c, r in zip(classes, rule.radii_km):
        if c.clearable:
            clear[int(round(c.parcels))] = float(r)
        elif c.eligible > 0:
            base = float(r)
    return clear, base


def apply_radii(model, classes, clear, base):
    a = np.zeros(len(classes))
    keys = sorted(clear)
    for j, c in enumerate(classes):
        if c.eligible <= 0:
            continue
        if c.clearable:
            n = int(round(c.parcels))
            r = clear.get(n, clear[max([k for k in keys if k <= n], default=keys[0])])
        else:
            r = base
        a[j] = min(1., (r / model.L) ** 2)
    return a


def main():
    routes, stops, packages = lmrrc.load_tables()
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    comp = comp.merge(routes[['route_id', 'station', 'date', 'metro']], on='route_id')
    # Plans are made per zone (exp38, Supplement S6): the zone takes the place of the
    # station, so a "station-day" below is a zone-day.
    zones_data = json.loads(e22.ZONES_FILE.read_text())
    zones = {z['label']: z for z in zones_data['zones']}
    comp['station'] = comp['route_id'].map(zones_data['route_zone'])
    rpd = comp.groupby(['station', 'date'])['route_id'].nunique()
    rows, plans = [], []
    for station, cs in comp.groupby('station'):
        days = [d for d in cs['date'].unique() if rpd.get((station, d), 0) >= MIN_ROUTES]
        if len(days) < 5:
            continue
        metro = cs['metro'].iloc[0]
        s_T, s_p = e22.timings(metro)['calibrated']
        avg_classes = classes_from(cs)
        for wage in WAGES:
            sc = e22.zone_scenario(zones[station], wage, s_T, s_p)
            best = None
            area = sc.zone.area_km2
            for N in e22.hub_counts(area):
                m = ClearanceModel(sc, avg_classes, N / area)
                rule, a = m.rule_pav()
                if best is None or m.cost(a) < best[0]:
                    best = (m.cost(a), N, m, rule, a)
            cost, N, m_avg, rule_avg, a_avg = best
            c0_avg = m_avg.truck_only()
            plan_saving = 100 * (c0_avg - cost) / c0_avg
            active = cost < c0_avg
            clear, base = radius_lookup(m_avg, rule_avg, avg_classes)
            plans.append(dict(station=station, metro=metro, wage=wage, hubs=N if active else 0,
                              plan_saving_percent=plan_saving if active else 0., radius_by_parcels=clear,
                              base_radius=base))
            if not active:
                continue
            rho = N / area
            units = [('station_day', cs[cs['date'] == d]) for d in days]
            units += [('route', g) for _, g in cs.groupby('route_id')]
            for kind, g in units:
                cl = classes_from(g)
                m = ClearanceModel(sc, cl, rho)
                c0 = m.truck_only()
                fixed = m.cost(apply_radii(m, cl, clear, base))
                rule_d, a_d = m.rule_pav()
                adapted = m.cost(a_d)
                prof, _ = radius_lookup(m, rule_d, cl)
                rows.append(dict(station=station, metro=metro, wage=wage, kind=kind, stops=int(len(g)),
                                 saving_fixed=100 * (c0 - fixed) / c0, saving_adapted=100 * (c0 - adapted) / c0,
                                 radius_n2=prof.get(2), radius_n3=prof.get(3), radius_n4=prof.get(4),
                                 clearable_share=float(g['clearable'].mean())))
        print(station, 'done', flush=True)
    import pandas as pd
    d = pd.DataFrame(rows)
    summary = {}
    for (kind, wage), g in d.groupby(['kind', 'wage']):
        p = pd.DataFrame([x for x in plans if x['wage'] == wage and x['hubs'] > 0]).set_index('station')
        loss = g['saving_adapted'] - g['saving_fixed']
        jensen = g.groupby('station')['saving_adapted'].mean() - p['plan_saving_percent'].reindex(g['station'].unique())
        summary[f'{kind}_w{int(wage)}'] = dict(
            units=int(len(g)), stations=int(g['station'].nunique()),
            mean_saving_fixed=float(g['saving_fixed'].mean()), mean_saving_adapted=float(g['saving_adapted'].mean()),
            loss_mean_pp=float(loss.mean()), loss_p95_pp=float(loss.quantile(.95)), loss_max_pp=float(loss.max()),
            fixed_negative_share=float((g['saving_fixed'] < 0).mean()),
            adapted_negative_share=float((g['saving_adapted'] < 0).mean()),
            clearable_share_sd=float(g.groupby('station')['clearable_share'].std().mean()),
            radius_sd_km={f'n{n}': float(g.groupby('station')[f'radius_n{n}'].std().mean()) for n in (2, 3, 4)},
            mean_daily_minus_plan_pp=float(jensen.mean()), min_daily_minus_plan_pp=float(jensen.min()))
    OUT.write_text(json.dumps(dict(wages=WAGES, min_routes=MIN_ROUTES, plans=plans,
                                   summary=summary), indent=1, default=float))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
