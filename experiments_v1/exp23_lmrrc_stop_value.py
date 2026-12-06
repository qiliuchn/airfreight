"""R5 of notes/46: truck time saved by removing stops from real LMRRC routes.

For each evaluation route, the driver's observed stop order and Amazon's
historical stop-to-stop travel times give the truck's driving time. Stops are
removed under several scenarios and the driving time saved is measured:

* skip: the driver keeps the observed order and skips removed stops;
* re-sequenced (subsample): both the full and reduced orders are improved by
  the same asymmetric relocate local search, so the comparison is like for like.

Scenarios: all clearable stops (base eligibility rule); single-parcel
clearable stops; random removal of 10/30/50/70 % of drop-off stops.

Tests:
1. Driving: the share of local driving removed against the square-root
   prediction 1 - sqrt(1 - x) for a removed stop share x, and the driving
   saved per removed stop against the model's psi = dbar (1 - sqrt(1 - x)) / x.
2. Stop value: total truck time saved per cleared stop (planned service plus
   driving) against the model's s_T + n s_p + psi.
3. Load: route volume utilization and duration, which determine whether
   parcel transfers also save tours (theta in the model).

Run: .venv/bin/python experiments_v1/exp23_lmrrc_stop_value.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from airfreight import lmrrc

SPLIT = 'evaluation'
TRAVEL = lmrrc.DATA / 'almrrc2021-data-evaluation/model_apply_inputs/eval_travel_times.json'
SEQ = lmrrc.DATA / 'almrrc2021-data-evaluation/model_score_inputs/eval_actual_sequences.json'
ROUTE = lmrrc.DATA / 'almrrc2021-data-evaluation/model_apply_inputs/eval_route_data.json'
OUT = ROOT / 'data/lmrrc_stop_value.json'
RANDOM_SHARES = [.1, .3, .5, .7]
RESEQ_EVERY = 10


def path_time(t, seq):
    """Closed tour time: seq starts at the station and returns to it."""
    idx = np.asarray(seq)
    return float(t[idx[:-1], idx[1:]].sum() + t[idx[-1], idx[0]])


def local_time(t, seq):
    idx = np.asarray(seq[1:])
    return float(t[idx[:-1], idx[1:]].sum()) if len(idx) > 1 else 0.


def relocate(t, seq, max_passes=30):
    """Asymmetric relocate (or-1) local search with the station fixed first."""
    seq = list(seq)
    for _ in range(max_passes):
        improved = False
        for pos in range(1, len(seq)):
            n = len(seq)
            i = seq[pos]
            a, b = seq[pos - 1], seq[(pos + 1) % n]
            gain = t[a, i] + t[i, b] - t[a, b]
            rest = seq[:pos] + seq[pos + 1:]
            u = np.asarray(rest)
            v = np.roll(u, -1)
            cost = t[u, i] + t[i, v] - t[u, v]
            j = int(np.argmin(cost))
            if cost[j] < gain - 1e-9:
                seq = rest[:j + 1] + [i] + rest[j + 1:]
                improved = True
        if not improved:
            break
    return seq


def main():
    routes, stops, packages = lmrrc.load_tables((SPLIT,))
    comp = lmrrc.stop_composition(packages, lmrrc.rule_grid()[lmrrc.BASE_RULE].eligible(packages))
    info = {(r.route_id, r.stop_id): r for r in comp.itertuples()}
    seqs = json.loads(SEQ.read_text())
    route_meta = json.loads(ROUTE.read_text())
    capacity = routes.set_index('route_id')['capacity_cm3'].to_dict()
    metro = routes.set_index('route_id')['metro'].to_dict()
    vol = packages.groupby('route_id')['volume_l'].sum().to_dict()
    rows, reseq, t0 = [], [], time.monotonic()
    rng = np.random.default_rng(20261024)
    for k, (rid, mat) in enumerate(lmrrc.iter_travel_times(TRAVEL)):
        order = sorted(seqs[rid]['actual'].items(), key=lambda x: x[1])
        names = [s for s, _ in order]
        station = [s for s, v in route_meta[rid]['stops'].items() if v['type'] == 'Station'][0]
        if names[0] != station:
            continue
        ix = {s: j for j, s in enumerate(names)}
        t = np.array([[mat[a][b] for b in names] for a in names], float)
        full = list(range(len(names)))
        drop = full[1:]
        D0, L0 = path_time(t, full), local_time(t, full)
        stop_rec = [info.get((rid, names[j])) for j in drop]
        service0 = sum(r.service_s for r in stop_rec if r is not None)
        clear = [j for j, r in zip(drop, stop_rec) if r is not None and r.clearable]
        single = [j for j, r in zip(drop, stop_rec) if r is not None and r.clearable and r.n == 1]
        scen = {'all_clearable': clear, 'single_parcel_clearable': single}
        for x in RANDOM_SHARES:
            scen[f'random_{int(100 * x)}'] = list(rng.choice(drop, int(round(x * len(drop))), replace=False))
        base = dict(route_id=rid, metro=metro[rid], stops=len(drop), drive_s=D0, local_s=L0,
                    stem_s=D0 - L0, service_s=service0,
                    volume_utilization=vol.get(rid, 0.) * 1000 / capacity[rid])
        for name, removed in scen.items():
            rem = set(removed)
            red = [j for j in full if j not in rem]
            D1, L1 = path_time(t, red), local_time(t, red)
            rec_r = [info.get((rid, names[j])) for j in removed]
            # The square-root law predicts local driving between stops; removing the
            # first or last stop also changes the depot legs, so the two are kept apart.
            rows.append(dict(base, scenario=name, removed=len(rem), share=len(rem) / len(drop),
                             drive_saved_s=D0 - D1, local_saved_s=L0 - L1, stem_saved_s=(D0 - L0) - (D1 - L1),
                             service_removed_s=float(sum(r.service_s for r in rec_r if r is not None)),
                             parcels_removed=int(sum(r.n for r in rec_r if r is not None))))
        if k % RESEQ_EVERY == 0:
            f_opt = relocate(t, full)
            for name in ['all_clearable', 'random_30']:
                rem = set(scen[name])
                r_opt = relocate(t, [j for j in f_opt if j not in rem])
                reseq.append(dict(route_id=rid, scenario=name, share=len(rem) / len(drop),
                                  local_s=L0, drive_full_opt=path_time(t, f_opt), drive_red_opt=path_time(t, r_opt),
                                  local_full_opt=local_time(t, f_opt), local_red_opt=local_time(t, r_opt),
                                  drive_full_actual=D0,
                                  drive_saved_skip=next(r['drive_saved_s'] for r in rows[::-1]
                                                        if r['route_id'] == rid and r['scenario'] == name),
                                  local_saved_skip=next(r['local_saved_s'] for r in rows[::-1]
                                                        if r['route_id'] == rid and r['scenario'] == name)))
        if k % 250 == 0:
            print(json.dumps(dict(routes=k + 1, elapsed_s=round(time.monotonic() - t0))), flush=True)
    summary = summarize(rows, reseq)
    OUT.write_text(json.dumps(dict(summary=summary, reseq=reseq), indent=1))
    import pandas as pd
    pd.DataFrame(rows).to_csv(ROOT / 'data/lmrrc/stop_value_rows.csv', index=False)  # git-ignored
    print(json.dumps(summary, indent=1))


def summarize(rows, reseq):
    import pandas as pd
    d = pd.DataFrame(rows)
    d['local_fraction_saved'] = d['local_saved_s'] / d['local_s']
    d['predicted_fraction'] = 1 - np.sqrt(1 - d['share'])
    d['dbar_s'] = d['local_s'] / d['stops']
    d['saved_per_stop_s'] = d['local_saved_s'] / d['removed'].clip(lower=1)
    d['abs_error'] = (d['local_fraction_saved'] - d['predicted_fraction']).abs()
    d['predicted_per_stop_s'] = d['dbar_s'] * d['predicted_fraction'] / d['share'].clip(lower=1e-9)
    out = {}
    for name, g in d.groupby('scenario'):
        out[name] = dict(routes=int(len(g)), mean_share=float(g['share'].mean()),
                         local_fraction_saved=float(g['local_fraction_saved'].mean()),
                         predicted_fraction=float(g['predicted_fraction'].mean()),
                         ratio_realized_to_predicted=float(g['local_saved_s'].sum() /
                                                           (g['predicted_fraction'] * g['local_s']).sum()),
                         route_abs_error_mean=float(g['abs_error'].mean()),
                         route_abs_error_p95=float(g['abs_error'].quantile(.95)),
                         local_saved_per_stop_s=float(g['local_saved_s'].sum() / g['removed'].sum()),
                         drive_saved_per_stop_s=float(g['drive_saved_s'].sum() / g['removed'].sum()),
                         stem_saved_per_stop_s=float(g['stem_saved_s'].sum() / g['removed'].sum()),
                         predicted_per_stop_s=float((g['predicted_per_stop_s'] * g['removed']).sum() / g['removed'].sum()),
                         dbar_s=float(g['dbar_s'].mean()),
                         service_per_removed_stop_s=float(g['service_removed_s'].sum() / g['removed'].sum()),
                         parcels_per_removed_stop=float(g['parcels_removed'].sum() / g['removed'].sum()),
                         total_saved_per_route_h=float((g['drive_saved_s'] + g['service_removed_s']).mean() / 3600))
    base = d[d['scenario'] == 'all_clearable']
    out['route'] = dict(routes=int(len(base)), mean_drive_h=float(base['drive_s'].mean() / 3600),
                        mean_local_h=float(base['local_s'].mean() / 3600), mean_stem_h=float(base['stem_s'].mean() / 3600),
                        mean_service_h=float(base['service_s'].mean() / 3600),
                        mean_total_h=float((base['drive_s'] + base['service_s']).mean() / 3600),
                        volume_utilization=dict(zip(['p10', 'p50', 'p90', 'max'],
                                                    map(float, np.percentile(base['volume_utilization'], [10, 50, 90, 100])))))
    r = pd.DataFrame(reseq)
    if len(r):
        out['resequenced'] = {}
        for name, g in r.groupby('scenario'):
            saved_opt = g['local_full_opt'] - g['local_red_opt']
            out['resequenced'][name] = dict(routes=int(len(g)),
                                            saved_skip_h=float(g['drive_saved_skip'].mean() / 3600),
                                            saved_reseq_h=float(saved_opt.mean() / 3600),
                                            reseq_over_skip=float(saved_opt.sum() / g['local_saved_skip'].sum()),
                                            reseq_over_predicted=float(saved_opt.sum() / ((1 - np.sqrt(1 - g['share'])) * g['local_full_opt']).sum()),
                                            full_opt_vs_actual=float((g['drive_full_opt'] / g['drive_full_actual']).mean()),
                                            local_fraction_saved_reseq=float((saved_opt / g['local_full_opt']).mean()),
                                            predicted_fraction=float((1 - np.sqrt(1 - g['share'])).mean()))
    return out


if __name__ == '__main__':
    main()
