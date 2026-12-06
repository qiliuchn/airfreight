"""How well does 'plan on the average day, dispatch each day' work on the Amazon data?

Extends exp24 with five analyses of the operation policy of Section 4.3.

A. Day-to-day variation: how much the address mix really moves between days, after
   removing the noise from sampling a few routes per day. Weekday and month effects.
B. Out-of-sample replay: plans are made from the training routes (39 days, July 19 to
   August 26) and dispatched on the held-out evaluation routes, with
   real stops and historical travel times. Compared with the plan made from the same
   days, with radii re-optimized on each day's mix, and with a hindsight benchmark that
   picks the best radii for each day on realized cost.
C. Hub counts: whether a fixed hub count stays right from day to day.
D. Volume: daily demand above or below the plan, and drones needed for it.
E. Wrong inputs: plans made with a wrong wage, time, density, or eligibility, then
   evaluated at the true inputs, which shows when a plan must be revised.

Run: .venv/bin/python experiments_v1/exp34_lmrrc_operation_policy.py
     (add --figure to redraw from the saved results)
Needs exp21, exp22, exp23, exp32.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments_v1'))
from airfreight import lmrrc
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import (LOCAL, SITE, ZONES_FILE, classes_for, geometry, hub_counts as counts_in, metro_scenario, scenario,
                              timings, with_geometry, zone_scenario)
from exp23_lmrrc_stop_value import ROUTE, SEQ, TRAVEL, local_time, path_time
from exp24_lmrrc_daily import MIN_ROUTES, apply_radii, classes_from, radius_lookup
from exp33_lmrrc_policy_replay import DRAWS, nearest_hub

OUT = ROOT / 'data/lmrrc_operation.json'
FIG = ROOT / 'figures/lmrrc_operation'
WAGES = [35., 45., 65.]
METROS = ['Austin', 'Boston', 'Chicago', 'Los Angeles', 'Seattle']
SEED = 20261108
CLEAR_SCALES = (.6, .7, .8, .9, 1., 1.15, 1.3)
BASE_LEVELS = (0., .3, .6, .9, 1.2)
VOLUMES = (.5, .7, .85, 1., 1.15, 1.3, 1.5, 2.)
DRONE, TRUCK, INK, GREY = '#146987', '#b65c22', '#263d51', '#8a929a'


# Plans are made per zone (exp38, Supplement S6): parts B and C group routes by zone, so
# their 'station' column holds the zone label and a "station-day" is a zone-day.
_ZONES = json.loads(ZONES_FILE.read_text())
ZONES = {z['label']: z for z in _ZONES['zones']}
ROUTE_ZONE = _ZONES['route_zone']


def plan_scenario(unit, metro, wage):
    """Scenario of a planning unit: a zone's own density and tour constant, else the metro's."""
    if unit in ZONES:
        s_T, s_p = timings(metro)['calibrated']
        return zone_scenario(ZONES[unit], wage, s_T, s_p)
    return metro_scenario(metro, wage)


def best_plan(sc, classes):
    best = None
    for N in counts_in(sc.zone.area_km2):
        m = ClearanceModel(sc, classes, N / sc.zone.area_km2)
        rule, a = m.rule_pav()
        if best is None or m.cost(a) < best[0]:
            best = (m.cost(a), N, m, rule)
    cost, N, m, rule = best
    return (N, m, rule) if cost < m.truck_only() else (0, m, rule)


def baseline_plans(sc, classes):
    """Plans of the baselines from the same classes: common radius (Algorithm 3), the two-radius
    rule (Algorithm 2), and all eligible (Algorithm 4), each with its own hub count.

    Returns, per baseline, None when it declines entry, else its hub count, model, and the
    reach of clearable and of mixed stops (a radius at the cell edge reaches the flight
    limit, the corner rule of the replay).
    """
    from airfreight.planner import _restricted
    clear = [j for j, c in enumerate(classes) if c.clearable]
    other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    best = {}
    for N in counts_in(sc.zone.area_km2):
        m = ClearanceModel(sc, classes, N / sc.zone.area_km2)
        lbar = min(m.L, m.lR)
        corner = lambda r: m.lR if r >= lbar - 1e-6 else float(r)
        a2, (rF, rM) = _restricted(m, [clear, other])
        a1, (r1,) = _restricted(m, [clear + other])
        a4 = np.zeros(len(classes))
        a4[clear + other] = (lbar / m.L) ** 2
        cand = dict(common_radius=(a1, corner(r1), corner(r1)), two_radii=(a2, corner(rF), corner(rM)),
                    all_eligible=(a4, m.lR, m.lR))
        for name, (a, big, base) in cand.items():
            if m.parts(a)['utilization'] > 1 + 1e-9:
                continue
            if name == 'all_eligible' and m.L > m.lR + 1e-9:
                continue        # Algorithm 4: every eligible parcel must be reachable
            c = m.cost(a)
            if name not in best or c < best[name][0]:
                best[name] = (c, N, m, big, base)
    out = {}
    for name, (c, N, m, big, base) in best.items():
        enters = c < m.truck_only() - 1e-12 or name == 'all_eligible'
        out[name] = dict(N=N, m=m, big=big, base=base) if enters else None
    return out


BASELINES = ('common_radius', 'two_radii', 'all_eligible')


def reach_table(m, rule, classes):
    """Reach by (n, k), the cap being the flight limit, not the circular cell."""
    reach = np.minimum(m.radii_before_cap(rule), m.lR)
    clear = [j for j, c in enumerate(classes) if c.clearable]
    other = [j for j, c in enumerate(classes) if not c.clearable and c.eligible > 0]
    table = {}
    for j in clear + other:
        n, k = classes[j].parcels, classes[j].eligible
        if abs(n - round(n)) < 1e-9 and abs(k - round(k)) < 1e-9 and n <= 10:
            table[int(round(n)), int(round(k))] = float(reach[j])
    return table, float(min(reach[clear])) if clear else 0., float(max(reach[other])) if other else 0.


def lookup(plan, n, k):
    table, big, base = plan
    return np.array([0. if b == 0 else table.get((a, b), big if a == b else base) for a, b in zip(n, k)])


# --- A. day-to-day variation ------------------------------------------------
def variation(comp, days):
    """How much a depot's address mix changes from day to day.

    A day's mix is estimated by pooling all stops of the routes sampled that day (as the plans do),
    e.g. clearable stops over all stops. Because only some of a day's routes are sampled, the
    estimate carries sampling error; routes are the sampled units, so its variance is that of a
    ratio estimator over clusters, n/(n-1) * sum_i ((num_i - y * den_i) / sum den)^2. The real
    day-to-day variance is the observed variance of the day estimates around their depot mean,
    less the mean sampling variance.
    """
    d = comp.merge(days, on=['station', 'date'])
    r = d.groupby(['metro', 'station', 'date', 'route_id']).agg(
        stops=('n', 'size'), clear=('clearable', 'sum'), parcels=('n', 'sum'), eligible=('k', 'sum')).reset_index()
    measures = (('clearable share', 'clear', 'stops'), ('parcels per stop', 'parcels', 'stops'),
                ('eligible share', 'eligible', 'parcels'))
    rows = []
    for name, num, den in measures:
        r['ratio'] = r[num] / r[den]
        for metro in ['All'] + METROS:
            x = r if metro == 'All' else r[r['metro'] == metro]
            days_y, noise, within = [], [], []
            for (station, date), g in x.groupby(['station', 'date']):
                y = g[num].sum() / g[den].sum()
                w = (g[num] - y * g[den]) / g[den].sum()
                n = len(g)
                days_y.append(dict(station=station, y=y))
                noise.append(n / (n - 1) * float((w ** 2).sum()))
                within.append(float(g['ratio'].var(ddof=1)))
            day = pd.DataFrame(days_y)
            station = day.groupby('station')['y'].transform('mean')
            across = float(((day['y'] - station) ** 2).sum() / (len(day) - day['station'].nunique()))
            noise = float(np.mean(noise))
            rows.append(dict(measure=name, metro=metro, station_days=len(day),
                             mean=float(x[num].sum() / x[den].sum()),
                             between_stations_sd=float(day.groupby('station')['y'].mean().std()),
                             day_sd=math.sqrt(across), sampling_sd=math.sqrt(noise),
                             true_day_sd=math.sqrt(max(across - noise, 0.)), route_sd=float(np.sqrt(np.nanmean(within)))))
    r['clear_share'] = r['clear'] / r['stops']
    d0 = r.assign(when=pd.to_datetime(r['date']))
    pooled = r.groupby('station')[['clear', 'stops']].sum()
    d0['station_mean'] = d0['station'].map(pooled['clear'] / pooled['stops'])
    d0['gap'] = d0['clear_share'] - d0['station_mean']
    names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    weekday = {names[k]: dict(gap_points=100 * float(np.average(g['gap'], weights=g['stops'])), routes=len(g))
               for k, g in d0.groupby(d0['when'].dt.dayofweek)}
    month = {str(k): dict(gap_points=100 * float(np.average(g['gap'], weights=g['stops'])), routes=len(g))
             for k, g in d0.groupby(d0['when'].dt.month)}
    stations = []
    for s, g in r.groupby('station'):
        day = g.groupby('date').apply(lambda h: h['clear'].sum() / h['stops'].sum())
        noise = []
        for _, h in g.groupby('date'):
            y = h['clear'].sum() / h['stops'].sum()
            w = (h['clear'] - y * h['stops']) / h['stops'].sum()
            noise.append(len(h) / (len(h) - 1) * float((w ** 2).sum()))
        stations.append(dict(station=s, metro=g['metro'].iloc[0], days=len(day), mean=float(g['clear'].sum() / g['stops'].sum()),
                             low=float(day.min()), high=float(day.max()), day_sd=float(day.std()),
                             sampling_sd=math.sqrt(float(np.mean(noise)))))
    return dict(measures=rows, weekday=weekday, month=month, stations=stations)


# --- C. hub counts ----------------------------------------------------------
def hub_counts(comp, days):
    d = comp.merge(days, on=['station', 'date'])
    out, radii = [], []
    for station, cs in d.groupby('station'):
        metro = cs['metro'].iloc[0]
        for wage in WAGES:
            sc = plan_scenario(station, metro, wage)
            avg = classes_from(cs)
            N, m, rule = best_plan(sc, avg)
            if N == 0:
                continue
            clear, base = radius_lookup(m, rule, avg)
            area = sc.zone.area_km2
            counts = counts_in(area)
            for date, g in cs.groupby('date'):
                cl = classes_from(g)
                costs = []
                for n in counts:
                    mm = ClearanceModel(sc, cl, n / area)
                    costs.append(mm.cost(mm.rule_pav()[1]))
                c0 = mm.truck_only()
                best_n = counts[int(np.argmin(costs))]
                mp = ClearanceModel(sc, cl, N / area)
                fixed = mp.cost(apply_radii(mp, cl, clear, base))
                rd, _ = mp.rule_pav()
                prof, b = radius_lookup(mp, rd, cl)
                out.append(dict(station=station, metro=metro, wage=wage, date=date, plan_hubs=N, day_hubs=best_n,
                                regret_points=100 * (fixed - min(costs)) / c0, saving_fixed=100 * (c0 - fixed) / c0,
                                flown=mp.parts(apply_radii(mp, cl, clear, base))['phi']))
                radii.append(dict(station=station, wage=wage, plan_base=base, day_base=b,
                                  **{f'plan_{k}': clear.get(k) for k in (2, 3, 4)}, **{f'day_{k}': prof.get(k) for k in (2, 3, 4)}))
    h = pd.DataFrame(out)
    summary = {}
    for wage, g in h.groupby('wage'):
        summary[str(int(wage))] = dict(station_days=len(g), same_count=float((g['plan_hubs'] == g['day_hubs']).mean()),
                                       within_10pct=float(((g['plan_hubs'] - g['day_hubs']).abs() <= .1 * g['plan_hubs']).mean()),
                                       regret_mean=float(g['regret_points'].mean()), regret_p95=float(g['regret_points'].quantile(.95)),
                                       regret_max=float(g['regret_points'].max()), saving_p05=float(g['saving_fixed'].quantile(.05)),
                                       saving_median=float(g['saving_fixed'].median()), saving_p95=float(g['saving_fixed'].quantile(.95)),
                                       losing_days=float((g['saving_fixed'] < 0).mean()),
                                       flown_sd_relative=float((g.groupby('station')['flown'].std() / g.groupby('station')['flown'].mean()).mean()),
                                       flown_max_relative=float((g['flown'] / g.groupby('station')['flown'].transform('mean')).max()))
    return summary, pd.DataFrame(radii)


# --- B. out-of-sample replay ------------------------------------------------
def replay(comp_all):
    comp = comp_all[comp_all['split'] == 'evaluation']
    train = comp_all[comp_all['split'] == 'training']
    seqs, meta = json.loads(SEQ.read_text()), json.loads(ROUTE.read_text())
    info = comp.set_index(['route_id', 'stop_id'])[['n', 'k', 'service_s']].to_dict('index')
    route_day = comp.groupby('route_id')[['station', 'date', 'metro']].first().to_dict('index')
    plans = {}
    for (station, metro), cs in comp.groupby(['station', 'metro']):
        tr = train[train['station'] == station]
        for wage in WAGES:
            sc = plan_scenario(station, metro, wage)
            entry = dict(metro=metro)
            if len(tr):
                cl = classes_from(tr)
                N, m, rule = best_plan(sc, cl)
                if N:
                    entry['train'] = dict(N=N, m=m, plan=reach_table(m, rule, cl))
                entry['baselines'] = baseline_plans(sc, cl)
            cl = classes_from(cs)
            N, m, rule = best_plan(sc, cl)
            if N:
                entry['same'] = dict(N=N, m=m, plan=reach_table(m, rule, cl))
            entry['skip'] = not len(tr)
            plans[station, wage] = entry
    day_plan = {}
    for (station, date), g in comp.groupby(['station', 'date']):
        for wage in WAGES:
            e = plans[station, wage]
            if 'train' not in e:
                continue
            cl = classes_from(g)
            sp = plan_scenario(station, e['metro'], wage)
            mm = ClearanceModel(sp, cl, e['train']['N'] / sp.zone.area_km2)
            day_plan[station, date, wage] = reach_table(mm, mm.rule_pav()[0], cl)
    rng = np.random.default_rng(SEED)
    grid = [(s, b) for s in CLEAR_SCALES for b in BASE_LEVELS]
    days, t0 = {}, time.monotonic()
    for count, (rid, mat) in enumerate(lmrrc.iter_travel_times(TRAVEL)):
        names = [s for s, _ in sorted(seqs[rid]['actual'].items(), key=lambda x: x[1])]
        station_id = [s for s, v in meta[rid]['stops'].items() if v['type'] == 'Station'][0]
        if names[0] != station_id or rid not in route_day:
            continue
        kept = [j for j, s in enumerate(names) if j == 0 or (rid, s) in info]
        names = [names[j] for j in kept]
        t = np.array([[mat[a][b] for b in names] for a in names], float)
        rec = [info[rid, s] for s in names[1:]]
        n = np.array([r['n'] for r in rec], int)
        k = np.array([r['k'] for r in rec], int)
        service = np.array([r['service_s'] for r in rec], float)
        ll = np.array([[meta[rid]['stops'][s]['lat'], meta[rid]['stops'][s]['lng']] for s in names[1:]])
        lat0, lng0 = ll.mean(axis=0)
        xy = np.c_[(ll[:, 1] - lng0) * 111.32 * math.cos(math.radians(lat0)), (ll[:, 0] - lat0) * 110.57]
        info_d = route_day[rid]
        station, date, metro = info_d['station'], info_d['date'], info_d['metro']
        total = n.sum()
        drive0 = path_time(t, list(range(len(names))))
        offsets, angles = rng.uniform(0, 1, (DRAWS, 2)), rng.uniform(0, math.pi, DRAWS)
        sp = timings(metro)['calibrated'][1]
        for wage in WAGES:
            e = plans[station, wage]
            if 'train' not in e:
                continue
            sc = metro_scenario(metro, wage)
            gT, beta_h = sc.truck.gamma(), sc.truck.beta(sc.economy.p_energy) * sc.truck.v
            base_cost = (gT * service.sum() + beta_h * drive0) / 3600

            def cost(reach, m, dist):
                served = (dist <= reach) & (k > 0)
                cleared = served & (k == n)
                partial = served & (k < n)
                flown = int(k[served].sum())
                stops = [0] + [j + 1 for j in np.flatnonzero(~cleared)]
                local = local_time(t, stops)
                stem = path_time(t, stops) - local if len(stops) > 1 else 0.
                saved = service[cleared].sum() + np.minimum(k[partial] * sp, service[partial]).sum()
                common = gT * (service.sum() - saved) / 3600 + m.d0 * flown + m.K0 * (k[served] * dist[served]).sum() \
                    + (m.hub + max(m.J - m.l * flown / total, 0.)) * total
                return common + beta_h * (local + stem) / 3600, common + beta_h * (local + stem * (1 - flown / total)) / 3600

            rec_d = days.setdefault((station, date, wage), dict(metro=metro, routes=0, c0=0., train=np.zeros(2), same=np.zeros(2),
                                                                day=np.zeros(2), oracle=np.zeros((len(grid), 2)), hours=0.,
                                                                **{b: np.zeros(2) for b in BASELINES}))
            rec_d['routes'] += 1
            rec_d['c0'] += base_cost
            m, N = e['train']['m'], e['train']['N']
            rp = lookup(e['train']['plan'], n, k)
            rd = lookup(day_plan[station, date, wage], n, k)
            rs = lookup(e['same']['plan'], n, k) if 'same' in e else None
            for offset, angle in zip(offsets, angles):
                dist = nearest_hub(xy, m.rho, offset, angle)
                rec_d['train'] += np.array(cost(rp, m, dist)) / DRAWS
                rec_d['day'] += np.array(cost(rd, m, dist)) / DRAWS
                if rs is not None:
                    d2 = dist if e['same']['N'] == N else nearest_hub(xy, e['same']['m'].rho, offset, angle)
                    rec_d['same'] += np.array(cost(rs, e['same']['m'], d2)) / DRAWS
                else:
                    rec_d['same'] += np.array([base_cost, base_cost]) / DRAWS
                for i, (s, b) in enumerate(grid):
                    r = np.where(k == n, np.minimum(s * rp, m.lR), np.where(k > 0, min(b, m.lR), 0.))
                    rec_d['oracle'][i] += np.array(cost(r, m, dist)) / DRAWS
                # The baselines' plans from the same training days, each on its own hub lattice.
                for b in BASELINES:
                    pb = e['baselines'][b]
                    if pb is None:
                        rec_d[b] += np.array([base_cost, base_cost]) / DRAWS
                        continue
                    db = dist if pb['N'] == N else nearest_hub(xy, pb['m'].rho, offset, angle)
                    reach = np.where(k == n, pb['big'], np.where(k > 0, pb['base'], 0.))
                    rec_d[b] += np.array(cost(reach, pb['m'], db)) / DRAWS
        if count % 500 == 0:
            print('replay', count, round(time.monotonic() - t0), flush=True)
    rows = []
    for (station, date, wage), r in days.items():
        for j, mode in enumerate(('kept', 'pooled')):
            rows.append(dict(station=station, date=date, wage=wage, metro=r['metro'], routes=r['routes'], mode=mode, c0=r['c0'],
                             train=r['train'][j], same=r['same'][j], day=r['day'][j],
                             **{b: r[b][j] for b in BASELINES},
                             # best tested daily alternative: the grid, the plan itself, and the daily solution
                             oracle=float(min(r['oracle'][:, j].min(), r['train'][j], r['day'][j]))))
    d = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    out = []
    for (wage, mode), g in d.groupby(['wage', 'mode']):
        c = g['c0'].to_numpy()
        res = dict(wage=wage, mode=mode, station_days=len(g), routes=int(g['routes'].sum()))
        for p in ('train', 'same', 'day', 'oracle') + BASELINES:
            res[p] = 100 * (1 - g[p].sum() / c.sum())
        res['rule_cheaper_days'] = {b: int((g['train'] < g[b] - 1e-9).sum()) for b in BASELINES}
        res['rule_costlier_days'] = {b: int((g['train'] > g[b] + 1e-9).sum()) for b in BASELINES}
        res['baseline_losing_days'] = {b: float((g[b] > g['c0'] + 1e-9).mean()) for b in BASELINES}
        for p in ('day', 'oracle'):
            gap = (g['train'] - g[p]).to_numpy()
            draws = [100 * gap[i].sum() / c[i].sum() for i in rng.integers(0, len(g), (1000, len(g)))]
            res[f'gap_{p}'] = dict(points=100 * gap.sum() / c.sum(), low=float(np.quantile(draws, .025)), high=float(np.quantile(draws, .975)),
                                   day_p95=float(np.quantile(100 * gap / c, .95)), day_max=float((100 * gap / c).max()))
        res['losing_days'] = float((g['train'] > g['c0']).mean())
        res['day_saving'] = [float(x) for x in np.quantile(100 * (1 - g['train'] / g['c0']), (.05, .5, .95))]
        res['by_metro'] = {m: {p: 100 * (1 - x[p].sum() / x['c0'].sum()) for p in ('train', 'day', 'oracle') + BASELINES} for m, x in g.groupby('metro')}
        out.append(res)
        print(wage, mode, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k in ('train', 'same', 'day', 'oracle') + BASELINES},
              res['gap_day'], res['gap_oracle'], flush=True)
    declined = sum(1 for k, e in plans.items() if 'train' not in e)
    return dict(results=out, stations=len({k[0] for k in plans}), wages_stations_declined=declined,
                train_plans={f'{k[0]}|{int(k[1])}': (e['train']['N'] if 'train' in e else 0) for k, e in plans.items()},
                baseline_hubs={f'{k[0]}|{int(k[1])}': {b: (v['N'] if v else 0) for b, v in e.get('baselines', {}).items()}
                               for k, e in plans.items()},
                same_plans={f'{k[0]}|{int(k[1])}': (e['same']['N'] if 'same' in e else 0) for k, e in plans.items()}), d


# --- D. volume ---------------------------------------------------------------
def volume():
    geo = geometry(list(ZONES.values()))
    rows = []
    classes = classes_for('All', lmrrc.BASE_RULE)
    density, chi = LOCAL['All']
    s_T, s_p = timings('All')['calibrated']
    for wage in WAGES:
        sc = with_geometry(scenario(wage, s_T, s_p, density=density, site=SITE).vary(zone__k_local=chi), geo)
        N, m0, rule0 = best_plan(sc, classes)
        if N == 0:
            continue        # no drone plan at this wage: nothing to scale
        clear, base = radius_lookup(m0, rule0, classes)
        for v in VOLUMES:
            s = with_geometry(scenario(wage, s_T, s_p, density=density * v, site=SITE).vary(zone__k_local=chi), geo)
            area = s.zone.area_km2
            m = ClearanceModel(s, classes, N / area)
            a = apply_radii(m, classes, clear, base)
            c0, fixed, opt = m.truck_only(), m.cost(a), m.cost(m.rule_pav()[1])
            best = min(mm.cost(mm.rule_pav()[1]) for mm in (ClearanceModel(s, classes, n / area) for n in counts_in(area)))
            rows.append(dict(wage=wage, volume=v, hubs=N, saving_fixed=100 * (c0 - fixed) / c0, saving_radii=100 * (c0 - opt) / c0,
                             saving_best=100 * (c0 - best) / c0, utilization=m.parts(a)['utilization']))
    # Preserve the saved-data key "spaces"; it denotes the per-hub drone limit P.
    fleet_limits = []
    for wage in WAGES:
        for P in (2, 3, 4, 6):
            sc = with_geometry(scenario(wage, s_T, s_p, density=density, site=SITE).vary(zone__k_local=chi, hub__max_drones=P), geo)
            sl = with_geometry(scenario(wage, s_T, s_p, density=density, site=SITE).vary(zone__k_local=chi), geo)
            N, m0, rule0 = best_plan(sl, classes)
            if N == 0:
                continue
            clear, base = radius_lookup(m0, rule0, classes)
            m = ClearanceModel(sc, classes, N / sc.zone.area_km2)
            u = m.parts(apply_radii(m, classes, clear, base))['utilization']
            fleet_limits.append(dict(wage=wage, spaces=P, hubs=N, utilization=u, headroom=1 / u))
    return dict(rows=rows, spaces=fleet_limits)


# --- E. wrong inputs ---------------------------------------------------------
def wrong_inputs():
    classes = classes_for('All', lmrrc.BASE_RULE)
    density, chi = LOCAL['All']
    s_T, s_p = timings('All')['calibrated']
    other = {'smaller drones': 'S/base/2.3kg', 'larger drones': 'L/base/3.6kg'}
    routes, stops, packages = lmrrc.load_tables()
    alt = {}
    for label, rule in other.items():
        c = lmrrc.stop_composition(packages, lmrrc.rule_grid()[rule].eligible(packages))
        alt[label] = classes_from(c)

    geo = geometry(list(ZONES.values()))

    def base(true_wage, **kw):
        return with_geometry(scenario(kw.get('wage', true_wage), kw.get('s_T', s_T), kw.get('s_p', s_p), mu=kw.get('mu', 8.),
                                      density=kw.get('density', density)).vary(zone__k_local=chi, hub__cost_per_day=kw.get('site', SITE)), geo)
    cases = [('Truck wage 20% low', dict(wage_f=.8)), ('Truck wage 20% high', dict(wage_f=1.2)),
             ('Stop time 25% low', dict(s_T=.75 * s_T)), ('Stop time 25% high', dict(s_T=1.25 * s_T)),
             ('Parcel time 25% low', dict(s_p=.75 * s_p)), ('Parcel time 25% high', dict(s_p=1.25 * s_p)),
             ('Density halved', dict(density=.5 * density)), ('Density doubled', dict(density=2 * density)),
             ('Site cost halved', dict(site=SITE / 2)), ('Site cost doubled', dict(site=2 * SITE)),
             ('Drones per operator 4', dict(mu=4.)), ('Drones per operator 16', dict(mu=16.)),
             ('Plan for smaller drones', dict(cl='smaller drones')), ('Plan for larger drones', dict(cl='larger drones'))]
    rows = []
    for wage in WAGES:
        truth = base(wage)
        N0, m0, rule0 = best_plan(truth, classes)
        if N0 == 0:
            continue        # drones do not pay at this wage with the true inputs
        c0, opt = m0.truck_only(), m0.cost(m0.rule_pav()[1])
        for label, kw in cases:
            kw = dict(kw)
            if 'wage_f' in kw:
                kw['wage'] = wage * kw.pop('wage_f')
            cl = alt[kw.pop('cl')] if 'cl' in kw else classes
            N, m, rule = best_plan(base(wage, **kw), cl)
            if N == 0:
                rows.append(dict(wage=wage, case=label, plan_hubs=0, plan_density=0., loss_radii=None, loss_all=100 * (c0 - opt) / c0, saving=0.))
                continue
            clear, b = radius_lookup(m, rule, cl)
            area = truth.zone.area_km2
            at_true_n = ClearanceModel(truth, classes, N0 / area)
            at_plan_n = ClearanceModel(truth, classes, N / area)
            c1 = at_true_n.cost(apply_radii(at_true_n, classes, clear, b))
            c2 = at_plan_n.cost(apply_radii(at_plan_n, classes, clear, b))
            rows.append(dict(wage=wage, case=label, plan_hubs=N, plan_density=N / area, loss_radii=100 * (c1 - opt) / c0, loss_all=100 * (c2 - opt) / c0,
                             saving=100 * (c0 - c2) / c0))
        rows.append(dict(wage=wage, case='True inputs', plan_hubs=N0, plan_density=N0 / truth.zone.area_km2, loss_radii=0., loss_all=0., saving=100 * (c0 - opt) / c0))
    return rows


def main():
    routes, stops, packages = lmrrc.load_tables()
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    comp = comp.merge(routes[['route_id', 'station', 'date', 'metro', 'split']], on='route_id')
    per = routes.groupby(['station', 'date']).size().rename('routes').reset_index()
    per = per[per['routes'] >= MIN_ROUTES]
    keep = per.groupby('station')['date'].transform('size') >= 5
    days = per[keep][['station', 'date']]
    # Zone-days for the plan-based parts (B and C): the zone takes the place of the station.
    comp_z = comp.assign(station=comp['route_id'].map(ROUTE_ZONE))
    routes_z = routes.assign(station=routes['route_id'].map(ROUTE_ZONE))
    per_z = routes_z.groupby(['station', 'date']).size().rename('routes').reset_index()
    per_z = per_z[per_z['routes'] >= MIN_ROUTES]
    days_z = per_z[per_z.groupby('station')['date'].transform('size') >= 5][['station', 'date']]
    res = dict(variation=variation(comp, days))
    print(json.dumps(res['variation']['measures'], indent=0)[:1500], flush=True)
    res['hub_counts'], radii = hub_counts(comp_z, days_z)
    print(res['hub_counts'], flush=True)
    res['radii'] = {str(int(w)): {c: dict(plan_mean=float(g[f'plan_{c}'].mean()), day_sd=float((g[f'day_{c}'] - g[f'plan_{c}']).std()),
                                          day_p05=float((g[f'day_{c}'] - g[f'plan_{c}']).quantile(.05)),
                                          day_p95=float((g[f'day_{c}'] - g[f'plan_{c}']).quantile(.95)))
                                  for c in ('2', '3', '4', 'base') if f'plan_{c}' in g} for w, g in radii.groupby('wage')}
    res['radius_gaps'] = {str(int(w)): {str(c): [round(float(x), 4) for x in (g[f'day_{c}'] - g[f'plan_{c}']).dropna()]
                                        for c in (2, 3, 4, 'base')} for w, g in radii.groupby('wage')}
    res['volume'] = volume()
    res['wrong_inputs'] = wrong_inputs()
    print(pd.DataFrame(res['wrong_inputs']).round(2).to_string(), flush=True)
    res['replay'], d = replay(comp_z)
    d.to_csv(ROOT / 'data/lmrrc/operation_days.csv', index=False)
    OUT.write_text(json.dumps(res, indent=1, default=float))


def figure():
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    d = json.loads(OUT.read_text())
    days = pd.read_csv(ROOT / 'data/lmrrc/operation_days.csv')
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2))
    # (a) the mix by station: the range over days, the mean, and the sampling noise.
    ax = axes[0, 0]
    st = sorted(d['variation']['stations'], key=lambda x: x['mean'])
    y = np.arange(len(st))
    for i, x in enumerate(st):
        ax.plot([100 * x['low'], 100 * x['high']], [i, i], color='#c9ced3', lw=2.4, solid_capstyle='round', zorder=1)
        ax.plot([100 * (x['mean'] - x['day_sd']), 100 * (x['mean'] + x['day_sd'])], [i, i], color=DRONE, lw=2.4, zorder=2)
    ax.scatter([100 * x['mean'] for x in st], y, s=16, color=INK, zorder=3)
    ax.set_yticks(y, [x['station'] for x in st], fontsize=7)
    ax.set(xlabel='Clearable stops [%]', title='(a) Address mix by depot and day')
    ax.title.set_fontsize(9)
    ax.plot([], [], color='#c9ced3', lw=2.4, label='lowest to highest day')
    ax.plot([], [], color=DRONE, lw=2.4, label='mean $\\pm$ 1 SD over days')
    ax.legend(fontsize=7, frameon=False, loc='upper left')
    # (b) daily optimal radii against the plan.
    ax = axes[0, 1]
    gaps = d['radius_gaps']['45']
    colors = {'2': '#9ecae1', '3': DRONE, '4': INK}
    bins = np.linspace(-.12, .12, 41)
    for k in ('2', '3', '4'):
        ax.hist(gaps[k], bins=bins, histtype='step', lw=1.5, color=colors[k], label=f'{k} parcels')
    ax.axvline(0, color='.5', lw=.8, ls=':')
    ax.set(xlabel='Daily optimum minus plan [km]', ylabel='Zone-days', title='(b) Radii, truck wage 45 USD/h')
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7, frameon=False)
    # (c) replay: planned against re-optimized radii, by station-day.
    ax = axes[1, 0]
    g = days[(days['wage'] == 45) & (days['mode'] == 'pooled')]
    x, y = 100 * (1 - g['day'] / g['c0']), 100 * (1 - g['train'] / g['c0'])
    ax.scatter(x, y, s=5, color=DRONE, alpha=.35, lw=0, rasterized=True)
    lim = (float(min(x.min(), y.min())) - 1, float(max(x.max(), y.max())) + 1)
    ax.plot(lim, lim, color='.45', lw=.8, ls=':')
    ax.set(xlim=lim, ylim=lim, xlabel='Saving, radii re-optimized on the day [%]', ylabel='Saving, radii from training routes [%]',
           title='(c) Held-out routes, truck wage 45 USD/h')
    ax.title.set_fontsize(9)
    # (d) volume.
    ax = axes[1, 1]
    r = [x for x in d['volume']['rows'] if x['wage'] == 65]   # at 45 USD/h the all-metro plan saves too little to show
    v = [x['volume'] for x in r]
    ax.plot(v, [x['saving_best'] for x in r], color='.6', lw=1.4, ls='--', label='best hubs and radii for that volume')
    ax.plot(v, [x['saving_fixed'] for x in r], color=DRONE, lw=2, marker='o', ms=3.5, label='planned hubs and radii')
    ax.set(xlabel='Daily volume relative to plan', ylabel='Saving vs truck-only [%]', ylim=(0, 20), title='(d) Daily volume, model, truck wage 65 USD/h')
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{FIG}.{ext}', dpi=300)


def variation_only():
    """Recompute part A only and update the saved results (the other parts are unchanged)."""
    routes, stops, packages = lmrrc.load_tables()
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    comp = comp.merge(routes[['route_id', 'station', 'date', 'metro', 'split']], on='route_id')
    per = routes.groupby(['station', 'date']).size().rename('routes').reset_index()
    per = per[per['routes'] >= MIN_ROUTES]
    days = per[per.groupby('station')['date'].transform('size') >= 5][['station', 'date']]
    res = json.loads(OUT.read_text())
    res['variation'] = variation(comp, days)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps([m for m in res['variation']['measures'] if m['metro'] == 'All'], indent=1))
    print(res['variation']['weekday'])


if __name__ == '__main__':
    if '--figure' in sys.argv:
        figure()
    elif '--variation' in sys.argv:
        variation_only()
    else:
        main()
