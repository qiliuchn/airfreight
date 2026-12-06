"""Amazon Last Mile Routing Research Challenge (LMRRC 2021) data, as tidy tables.

Merchan et al. (2022), Transportation Science, doi:10.1287/trsc.2022.1173.
Licensed CC BY-NC 4.0. Download into ``data/lmrrc/almrrc2021/`` (git-ignored);
see notes/46 for the files used.

``load_tables`` returns three pandas DataFrames:

* routes   -- one row per route: split, station, metro, date, capacity, score;
* stops    -- one row per drop-off stop: zone, coordinates, observed position,
              package count, planned service time, eligible-package counts are
              added later by :func:`stop_composition`;
* packages -- one row per package: status, time window, planned service time,
              dimensions, volume.

Coordinates in the data are obfuscated and perturbed; planned service times are
Amazon's planning estimates, not measured dwell times. Package weights are not
recorded, so drone eligibility uses the dimension-and-density proxy of
:class:`EligibilityRule`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/lmrrc/almrrc2021'
CACHE = ROOT / 'data/lmrrc/cache'

SPLITS = {
    'training': ('almrrc2021-data-training/model_build_inputs/route_data.json',
                 'almrrc2021-data-training/model_build_inputs/package_data.json',
                 'almrrc2021-data-training/model_build_inputs/actual_sequences.json'),
    'evaluation': ('almrrc2021-data-evaluation/model_apply_inputs/eval_route_data.json',
                   'almrrc2021-data-evaluation/model_apply_inputs/eval_package_data.json',
                   'almrrc2021-data-evaluation/model_score_inputs/eval_actual_sequences.json'),
    'sample': ('almrrc2021-data-training/model_apply_inputs/new_route_data.json',
               'almrrc2021-data-training/model_apply_inputs/new_package_data.json',
               None),
}

METRO = {'DAU': 'Austin', 'DBO': 'Boston', 'DCH': 'Chicago', 'DLA': 'Los Angeles', 'DSE': 'Seattle'}


def _metro(station: str) -> str:
    return METRO.get(station[:3], 'Other')


def _parse(split: str, data_dir: Path):
    route_file, package_file, sequence_file = SPLITS[split]
    routes_raw = json.loads((data_dir / route_file).read_text())
    packages_raw = json.loads((data_dir / package_file).read_text())
    seq_raw = json.loads((data_dir / sequence_file).read_text()) if sequence_file else {}
    routes, stops, packages = [], [], []
    for rid, r in routes_raw.items():
        routes.append(dict(route_id=rid, split=split, station=r['station_code'], metro=_metro(r['station_code']),
                           date=r['date_YYYY_MM_DD'], departure_utc=r['departure_time_utc'],
                           capacity_cm3=r['executor_capacity_cm3'], score=r.get('route_score'),
                           n_dropoffs=sum(s['type'] == 'Dropoff' for s in r['stops'].values())))
        order = seq_raw.get(rid, {}).get('actual', {})
        for sid, s in r['stops'].items():
            if s['type'] != 'Dropoff':
                continue
            stops.append(dict(route_id=rid, stop_id=sid, zone_id=s['zone_id'], lat=s['lat'], lng=s['lng'],
                              position=order.get(sid)))
        for sid, pk in packages_raw.get(rid, {}).items():
            if r['stops'].get(sid, {}).get('type') != 'Dropoff':
                continue
            for pid, p in pk.items():
                dims = p['dimensions']
                tw = p['time_window']
                start = tw.get('start_time_utc')
                packages.append(dict(route_id=rid, stop_id=sid, package_id=pid,
                                     status=p.get('scan_status'),
                                     time_window=isinstance(start, str),
                                     service_s=p['planned_service_time_seconds'],
                                     depth_cm=dims['depth_cm'], height_cm=dims['height_cm'],
                                     width_cm=dims['width_cm']))
    return pd.DataFrame(routes), pd.DataFrame(stops), pd.DataFrame(packages)


def iter_travel_times(path: Path, chunk: int = 1 << 24):
    """Yield (route_id, {from: {to: seconds}}) one route at a time.

    The travel-time files are single JSON objects of several hundred MB; this
    reader tracks brace depth outside strings so only one route is parsed and
    held in memory at a time.
    """
    with open(path, 'rb') as f:
        buf = bytearray()
        depth, in_str, esc, start, key = 0, False, False, None, None
        while True:
            data = f.read(chunk)
            if not data:
                break
            base = len(buf)
            buf.extend(data)
            i = base
            while i < len(buf):
                ch = buf[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == 0x5C:
                        esc = True
                    elif ch == 0x22:
                        in_str = False
                elif ch == 0x22:
                    in_str = True
                    if depth == 1:
                        end = buf.index(b'"', i + 1)
                        key = buf[i + 1:end].decode()
                        i, in_str = end, False
                elif ch == 0x7B:
                    depth += 1
                    if depth == 2:
                        start = i
                elif ch == 0x7D:
                    depth -= 1
                    if depth == 1:
                        yield key, json.loads(bytes(buf[start:i + 1]))
                        del buf[:i + 1]
                        i = -1
                i += 1


def load_tables(splits=('training', 'evaluation'), data_dir: Path = DATA, cache: bool = True):
    """Load and concatenate splits; cache each split as a pandas pickle."""
    out = [[], [], []]
    for split in splits:
        path = CACHE / f'{split}.pkl'
        if cache and path.exists() and data_dir == DATA:
            tables = pd.read_pickle(path)
        else:
            tables = _parse(split, data_dir)
            if cache and data_dir == DATA:
                CACHE.mkdir(parents=True, exist_ok=True)
                pd.to_pickle(tables, path)
        for i, t in enumerate(tables):
            out[i].append(t)
    routes, stops, packages = (pd.concat(x, ignore_index=True) for x in out)
    dims = packages[['depth_cm', 'height_cm', 'width_cm']].to_numpy(float)
    packages['volume_l'] = np.prod(dims, axis=1) / 1000.
    packages['longest_cm'] = dims.max(axis=1)
    packages['dims_ok'] = np.all(np.isfinite(dims) & (dims > 0), axis=1)
    return routes, stops, packages


@dataclass(frozen=True)
class EligibilityRule:
    """Dimension-and-density proxy for drone eligibility (no weights recorded).

    A package is eligible if its longest side and volume fit the payload bay and
    its estimated mass, volume times ``density_kg_m3``, is within the payload.
    Packages without valid dimensions are ineligible.
    """
    name: str
    longest_cm: float
    volume_l: float
    density_kg_m3: float
    payload_kg: float

    def eligible(self, packages: pd.DataFrame) -> np.ndarray:
        mass = packages['volume_l'].to_numpy() / 1000. * self.density_kg_m3
        return (packages['dims_ok'].to_numpy()
                & (packages['longest_cm'].to_numpy() <= self.longest_cm)
                & (packages['volume_l'].to_numpy() <= self.volume_l)
                & (mass <= self.payload_kg))


SIZE = {'S': (30., 6.), 'M': (40., 15.), 'L': (60., 30.)}
DENSITY = {'low': 100., 'base': 200., 'high': 300.}
PAYLOAD = {'1.1kg': 1.1, '2.3kg': 2.3, '3.6kg': 3.6}


def rule_grid():
    """The 27 eligibility scenarios of notes/46, keyed size/density/payload."""
    return {f'{s}/{d}/{p}': EligibilityRule(f'{s}/{d}/{p}', SIZE[s][0], SIZE[s][1], DENSITY[d], PAYLOAD[p])
            for s in SIZE for d in DENSITY for p in PAYLOAD}


BASE_RULE = 'M/base/2.3kg'


def stop_composition(packages: pd.DataFrame, eligible: np.ndarray) -> pd.DataFrame:
    """Per-stop parcel count n, eligible count k, clearability, and planned time."""
    p = packages.assign(eligible=eligible)
    g = p.groupby(['route_id', 'stop_id'], sort=False)
    out = g.agg(n=('package_id', 'size'), k=('eligible', 'sum'), service_s=('service_s', 'sum'),
                volume_l=('volume_l', 'sum'), time_window=('time_window', 'any')).reset_index()
    out['clearable'] = out['k'] == out['n']
    return out


def class_shares(comp: pd.DataFrame, max_parcels: int = 10) -> pd.DataFrame:
    """Shares of addresses by (n, k), with n above ``max_parcels`` pooled.

    Pooled stops keep their mean n and k, so parcel totals are preserved.
    """
    c = comp.copy()
    tail = c['n'] > max_parcels
    c['n_class'] = np.where(tail, max_parcels + 1, c['n'])
    c['k_class'] = np.where(tail, -1, c['k'])
    c.loc[tail & c['clearable'], 'k_class'] = max_parcels + 1
    t = c.groupby(['n_class', 'k_class']).agg(stops=('n', 'size'), n=('n', 'mean'), k=('k', 'mean')).reset_index()
    t['share'] = t['stops'] / t['stops'].sum()
    t['clearable'] = np.isclose(t['n'], t['k'])
    return t


def tour_constant(seconds_per_stop: float, parcels_per_stop: float, density: float,
                  circuity: float = 1.4, speed_kmh: float = 20.) -> float:
    """Tour constant that reproduces a local driving time per stop.

    The model drives circuity * chi * sqrt(parcels_per_stop / density) km per stop
    at ``speed_kmh``, with ``density`` in parcels/km2/day.
    """
    return seconds_per_stop / 3600 * speed_kmh / (circuity * math.sqrt(parcels_per_stop / density))


def within(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract group means (fixed-effects within transformation)."""
    s = pd.Series(y)
    return y - s.groupby(groups).transform('mean').to_numpy()


def stop_time_regression(comp: pd.DataFrame, fixed_effect: str = 'zone_key',
                         controls=('volume_l', 'time_window')) -> dict:
    """OLS of stop planned time on parcel count with fixed effects.

    Returns the per-parcel slope s_p with a route-clustered standard error, and
    the implied fixed stop time s_T as the mean of (T - s_p n - b'x) at the
    sample mean of controls. Times are in seconds.
    """
    y = comp['service_s'].to_numpy(float)
    X = np.column_stack([comp['n'].to_numpy(float)] + [comp[c].to_numpy(float) for c in controls])
    fe = comp[fixed_effect].to_numpy()
    yw, Xw = within(y, fe), np.column_stack([within(X[:, j], fe) for j in range(X.shape[1])])
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    # cluster-robust (route) sandwich covariance
    bread = np.linalg.inv(Xw.T @ Xw)
    clusters = pd.factorize(comp['route_id'])[0]
    scores = np.zeros((clusters.max() + 1, Xw.shape[1]))
    np.add.at(scores, clusters, Xw * resid[:, None])
    cov = bread @ (scores.T @ scores) @ bread
    G, N, Kp = clusters.max() + 1, len(y), Xw.shape[1]
    cov *= G / (G - 1) * (N - 1) / (N - Kp)
    se = np.sqrt(np.diag(cov))
    intercept = float(np.mean(y - X @ beta) + (X[:, 1:].mean(axis=0) @ beta[1:] if X.shape[1] > 1 else 0.))
    return dict(s_p=float(beta[0]), s_p_se=float(se[0]), s_T=intercept,
                controls={c: float(b) for c, b in zip(controls, beta[1:])}, stops=int(N), routes=int(G))


__all__ = ['load_tables', 'iter_travel_times', 'EligibilityRule', 'rule_grid', 'BASE_RULE', 'stop_composition', 'class_shares',
           'stop_time_regression', 'tour_constant', 'METRO']
