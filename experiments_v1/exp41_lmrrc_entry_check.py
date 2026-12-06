"""The drone-entry rule-out condition on the Amazon calibration (Section 5.4 and Supplement S6).

For each address profile (all routes and each metro), supervision level, and site
cost, this finds two truck wages, in steps of 1 USD/h:
  - the rule-out wage: the lowest wage at which one hub's best saving Pi exceeds the
    site cost c_H, so that the condition no longer rules drones out;
  - the entry wage: the lowest wage at which the inverse rule, at its best hub count
    over the metro's area (exp22.hub_counts), costs less than trucks alone.
The condition is necessary, so the entry wage cannot be below the rule-out wage;
the gap between them shows how much the condition leaves undecided.

Run: .venv/bin/python experiments_v1/exp41_lmrrc_entry_check.py  (prints the table and saves data/lmrrc_entry_check.json)
"""
import json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'experiments_v1'))
import numpy as np
from airfreight import lmrrc
from airfreight.clearance import ClearanceModel
from exp22_lmrrc_rule import COMP, classes_for, hub_counts, metro_scenario

METROS = ['All'] + sorted(k for k in COMP['base_rule_class_shares'] if k != 'All')
SPANS = (4., 8., 16., 30.)
SITES = (20., 50., 100., 250.)
WAGES = range(10, 301)

def design(metro, wage, mu, site):
    return metro_scenario(metro, wage, mu=mu).vary(hub__cost_per_day=site)

def best_saving(sc, classes):
    """Pi of Eq. (hubgain) at the economic radii, with theta^0."""
    m = ClearanceModel(sc, classes, 1/sc.zone.area_km2)   # the rates used here do not depend on the hub density
    p = m.parts(np.zeros(len(classes))); theta = 1. if p['load'] > p['hours'] else 0.
    _, _, gh, bh, B0, _, _ = m._rates_at(theta, 1.)
    B = np.full(len(m.pi), B0); S = 0.
    for j in sorted(np.flatnonzero(m.clear), key=lambda j: m.n[j]):
        f = m.pi[j]
        psi = m.lam0*m.sigma*(math.sqrt(1 - S) - math.sqrt(max(1 - S - f, 0)))/f
        B[j] = B0 + (gh*m.sc.truck.stop_time_h + bh*psi)/m.n[j]; S += f
    ell = np.minimum(m.lR, np.maximum(B - m.d0, 0)/m.K0)
    g = (B - m.d0)*ell**2 - 2/3*m.K0*ell**3
    return math.pi*sc.zone.demand_density*float(m.e @ g)

def best_network(sc, classes):
    """Saving in percent of truck-only cost and hub density of the best network."""
    costs = {}
    area = sc.zone.area_km2
    for N in hub_counts(area):
        m = ClearanceModel(sc, classes, N/area); c0 = m.truck_only()
        _, a = m.rule_pav(); costs[N] = m.cost(a)
    N = min(costs, key=costs.get)
    return 100*(c0 - costs[N])/c0, N/area

rows = []
for metro in METROS:
    classes = classes_for(metro, lmrrc.BASE_RULE)
    for mu in SPANS:
        for site in SITES:
            w_r = next(w for w in WAGES if best_saving(design(metro, w, mu, site), classes) > site)
            for w in range(w_r - 3, w_r):        # the condition must hold below w_r
                assert best_network(design(metro, w, mu, site), classes)[0] <= 1e-9, (metro, mu, site, w)
            for w in WAGES:
                if w < w_r: continue
                sv, N = best_network(design(metro, w, mu, site), classes)
                if sv > 1e-9: break
            rows.append((metro, mu, site, w_r, w, N, sv))

print('metro        mu   site  rule-out  entry  hubs/km2  saving%')
for r in rows:
    print(f'{r[0]:12s} {r[1]:4.0f} {r[2]:5.0f}  {r[3]:6d}  {r[4]:5d}  {r[5]:6.3f}  {r[6]:.2f}')
gap = np.array([r[4] - r[3] for r in rows])
print(f'{len(rows)} cases; gap mean {gap.mean():.2f}, median {np.median(gap):.1f}, max {gap.max()}; '
      f'within 1 USD/h: {(gap <= 1).sum()}, within 2: {(gap <= 2).sum()}, within 3: {(gap <= 3).sum()}')
print('rule-out wages', min(r[3] for r in rows), 'to', max(r[3] for r in rows))
print('entry wages', min(r[4] for r in rows), 'to', max(r[4] for r in rows))

(ROOT / 'data/lmrrc_entry_check.json').write_text(json.dumps(dict(
    spans=SPANS, sites=SITES, rows=[dict(metro=r[0], mu=r[1], site=r[2], rule_out_wage=r[3], entry_wage=r[4],
                                         hub_density=r[5], saving_percent=r[6]) for r in rows]), indent=1))
