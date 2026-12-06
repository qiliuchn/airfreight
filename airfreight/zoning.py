"""Zoning a non-uniform city into roughly homogeneous zones.

The planning rules come from a continuous approximation with uniform demand.
In a city whose density varies slowly compared with a hub cell, they apply zone
by zone, each zone planned with its own inputs. This module draws the zones.

Method: SKATER regionalization (Assuncao, Neves, Camara and Freitas, 2006, Int. J.
Geographical Information Science 20:797-811), on a grid.

1. Lay a square grid of side ``cell_km`` over the demand. Each cell that holds
   demand gets a parcel density, smoothed over its occupied neighbours (3 x 3),
   and the attribute ``log2(density)``.
2. Join occupied cells that touch (queen adjacency) and build a minimum spanning
   tree with edge weights ``|log2 d_a - log2 d_b|``.
3. Split a zone only where it is needed. A zone is a candidate while its density
   spreads too widely: the parcel-weighted ``q`` and ``1 - q`` quantiles of its
   cells' ``log2`` density lie more than ``log2(ratio)`` from its median (by
   default, 10 % of parcels more than a factor of two away). The cut tried is the
   tree edge that most reduces the parcel-weighted sum of squared deviations, among
   cuts that leave both parts at least the minimum zone area and ``min_share`` of
   the parcels. The cut is kept only if the two parts differ in density by more
   than ``ratio`` (parcel-weighted geometric means); otherwise the zone stays whole.
4. Disconnected pieces below these limits join the nearest zone.

The minimum zone area is ``(min_ranges * flight_range_km)**2``: a zone must span
several flight ranges, so that most hubs and their service areas lie inside one zone
and the zone boundaries do not cut across the drone radii (``min_zone_km2``
overrides it). The factor two follows the paper's finding that a plan made with a
density off by a factor of two loses little, so a split that separates densities by
less is not needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class Zoning:
    """Zones on a grid. ``cells`` has one row per occupied cell."""

    cell_km: float
    x0: float
    y0: float
    cells: pd.DataFrame
    """Columns ix, iy, x_km, y_km (centre), parcels, density, zone."""
    zones: list[dict] = field(default_factory=list)
    """One dict per zone: zone, cells, area_km2, density, parcels_per_day, x_km, y_km."""

    @property
    def n_zones(self) -> int:
        return len(self.zones)

    def zone_of(self, x, y) -> np.ndarray:
        """Zone of each point; points in empty cells take the nearest occupied cell's zone."""
        from scipy.spatial import cKDTree
        x, y = np.asarray(x, float), np.asarray(y, float)
        ix = np.floor((x - self.x0) / self.cell_km).astype(int)
        iy = np.floor((y - self.y0) / self.cell_km).astype(int)
        lookup = {(a, b): z for a, b, z in zip(self.cells["ix"], self.cells["iy"], self.cells["zone"])}
        out = np.array([lookup.get((a, b), -1) for a, b in zip(ix, iy)], int)
        miss = out < 0
        if miss.any():
            tree = cKDTree(self.cells[["x_km", "y_km"]].to_numpy())
            _, j = tree.query(np.c_[x[miss], y[miss]])
            out[miss] = self.cells["zone"].to_numpy()[j]
        return out

    def to_dict(self) -> dict:
        return dict(cell_km=self.cell_km, x0=self.x0, y0=self.y0,
                    cells=self.cells.to_dict(orient="list"), zones=self.zones)

    @classmethod
    def from_dict(cls, d: dict) -> "Zoning":
        return cls(d["cell_km"], d["x0"], d["y0"], pd.DataFrame(d["cells"]), d["zones"])

    def summary(self) -> str:
        lines = [f"{self.n_zones} zone{'s' if self.n_zones != 1 else ''} on a {self.cell_km:g} km grid"]
        for z in self.zones:
            lines.append(f"  zone {z['zone']}: {z['area_km2']:.0f} km2, {z['density']:.1f} parcels/km2/day, "
                         f"{z['parcels_per_day']:.0f} parcels/day")
        return "\n".join(lines)


def _weighted_quantile(values, weights, q):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, v))


def _homogeneous(a, w, ratio, q):
    if len(a) < 2:
        return True
    med = _weighted_quantile(a, w, .5)
    lim = math.log2(ratio)
    return (_weighted_quantile(a, w, q) >= med - lim - 1e-12
            and _weighted_quantile(a, w, 1 - q) <= med + lim + 1e-12)


def _best_cut(nodes, adj, a, w, area, min_cells, min_weight=0.):
    """Tree edge inside ``nodes`` whose removal most reduces the weighted SSD of ``a``."""
    nodes = list(nodes)
    inside = set(nodes)
    root = nodes[0]
    parent = {root: None}
    order = [root]
    for u in order:                       # breadth-first over the zone's tree
        for v in adj[u]:
            if v in inside and v not in parent:
                parent[v] = u
                order.append(v)
    sw = {u: w[u] for u in nodes}
    swa = {u: w[u] * a[u] for u in nodes}
    swa2 = {u: w[u] * a[u] ** 2 for u in nodes}
    cnt = {u: 1 for u in nodes}
    for u in reversed(order[1:]):
        p = parent[u]
        sw[p] += sw[u]
        swa[p] += swa[u]
        swa2[p] += swa2[u]
        cnt[p] += cnt[u]
    W, WA, WA2, N = sw[root], swa[root], swa2[root], cnt[root]

    def ssd(s, sa, sa2):
        return sa2 - sa * sa / s if s > 0 else 0.

    total = ssd(W, WA, WA2)
    best, best_gain = None, 0.
    for u in order[1:]:
        if cnt[u] < min_cells or N - cnt[u] < min_cells or sw[u] < min_weight or W - sw[u] < min_weight:
            continue
        gain = total - ssd(sw[u], swa[u], swa2[u]) - ssd(W - sw[u], WA - swa[u], WA2 - swa2[u])
        if gain > best_gain + 1e-12:
            best, best_gain = u, gain
    if best is None:
        return None
    side = {best}
    stack = [best]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if parent.get(v) == u:
                side.add(v)
                stack.append(v)
    return side


DEFAULT_FLIGHT_RANGE_KM = 1.74      # one way: 4 km round trip, air circuity 1.15
MIN_RANGES = 4.


def min_zone_area(flight_range_km: float = DEFAULT_FLIGHT_RANGE_KM, min_ranges: float = MIN_RANGES) -> float:
    """Smallest zone [km2]: a square ``min_ranges`` one-way flight ranges on a side."""
    return (min_ranges * flight_range_km) ** 2


def zone_points(xy, parcels, days: int = 1, cell_km: float = 1.0, min_zone_km2: float | None = None,
                ratio: float = 2., quantile: float = .1, min_share: float = .05,
                local_density: Sequence[float] | None = None,
                flight_range_km: float = DEFAULT_FLIGHT_RANGE_KM, min_ranges: float = MIN_RANGES) -> Zoning:
    """Zone demand points (km coordinates) with SKATER on a grid.

    ``parcels`` are the parcels at each point over ``days`` days. The cell density
    is parcels per km^2 per day; with ``local_density`` (a density measured around
    each point, e.g. per truck route) it is the parcel-weighted harmonic mean of
    that instead, total parcels over total area, which suits sampled data where
    counts understate the true density.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    xy = np.asarray(xy, float)
    w_pt = np.asarray(parcels, float)
    x0, y0 = float(xy[:, 0].min()), float(xy[:, 1].min())
    ix = np.floor((xy[:, 0] - x0) / cell_km).astype(int)
    iy = np.floor((xy[:, 1] - y0) / cell_km).astype(int)
    df = pd.DataFrame(dict(ix=ix, iy=iy, w=w_pt))
    if local_density is not None:
        df["wd"] = w_pt / np.asarray(local_density, float)     # area each parcel occupies
    g = df.groupby(["ix", "iy"]).sum().reset_index()
    cell_area = cell_km ** 2
    key = {(a, b): i for i, (a, b) in enumerate(zip(g["ix"], g["iy"]))}
    n = len(g)
    # Smoothed density over occupied neighbours (3 x 3, queen adjacency).
    nbrs = [[] for _ in range(n)]
    for i, (a, b) in enumerate(zip(g["ix"], g["iy"])):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                j = key.get((a + da, b + db))
                if j is not None and j != i:
                    nbrs[i].append(j)
    dens = np.zeros(n)
    for i in range(n):
        group = [i] + nbrs[i]
        if local_density is not None:
            dens[i] = g["w"].to_numpy()[group].sum() / g["wd"].to_numpy()[group].sum()
        else:
            dens[i] = g["w"].to_numpy()[group].sum() / (days * cell_area * len(group))
    a = np.log2(np.maximum(dens, 1e-9))
    w = g["w"].to_numpy()
    # Minimum spanning tree of the adjacency graph, weighted by density difference.
    rows, cols, vals = [], [], []
    for i in range(n):
        for j in nbrs[i]:
            if j > i:
                rows.append(i)
                cols.append(j)
                vals.append(abs(a[i] - a[j]) + 1e-9)
    mst = minimum_spanning_tree(coo_matrix((vals, (rows, cols)), shape=(n, n))).tocoo()
    adj = [[] for _ in range(n)]
    for i, j in zip(mst.row, mst.col):
        adj[i].append(j)
        adj[j].append(i)
    # Connected components of the tree are the starting zones.
    zone = -np.ones(n, int)
    pieces = []
    for s in range(n):
        if zone[s] >= 0:
            continue
        stack, comp = [s], []
        zone[s] = len(pieces)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if zone[v] < 0:
                    zone[v] = len(pieces)
                    stack.append(v)
        pieces.append(comp)
    if min_zone_km2 is None:
        min_zone_km2 = min_zone_area(flight_range_km, min_ranges)
    min_cells = max(1, int(math.ceil(min_zone_km2 / cell_area - 1e-9)))
    min_weight = min_share * w.sum()
    zones = [p for p in pieces if len(p) >= min_cells and w[p].sum() >= min_weight]
    small = [p for p in pieces if not (len(p) >= min_cells and w[p].sum() >= min_weight)]
    if not zones:                          # all pieces small: one zone of everything
        zones, small = [list(range(n))], []
    # SKATER splits.
    queue = list(range(len(zones)))
    while queue:
        k = queue.pop(0)
        nodes = zones[k]
        if len(nodes) < 2 * min_cells or _homogeneous(a[nodes], w[nodes], ratio, quantile):
            continue
        side = _best_cut(nodes, adj, a, w, cell_area, min_cells, min_weight)
        if side is None:
            continue
        rest = [u for u in nodes if u not in side]
        part = sorted(side)
        gap = abs(np.average(a[part], weights=w[part]) - np.average(a[rest], weights=w[rest]))
        if gap <= math.log2(ratio):        # the parts are alike: no split needed
            continue
        zones[k] = rest
        zones.append(part)
        queue += [k, len(zones) - 1]
    label = -np.ones(n, int)
    for k, nodes in enumerate(zones):
        label[nodes] = k
    cx = x0 + (g["ix"].to_numpy() + .5) * cell_km
    cy = y0 + (g["iy"].to_numpy() + .5) * cell_km
    if small:                              # small disconnected pieces join the nearest zone
        from scipy.spatial import cKDTree
        big = np.flatnonzero(label >= 0)
        tree = cKDTree(np.c_[cx[big], cy[big]])
        for p in small:
            _, j = tree.query(np.c_[cx[p], cy[p]])
            nearest = label[big[j]]
            label[p] = np.bincount(nearest).argmax()
    # Order zones by density, densest first.
    zd = [g["w"].to_numpy()[label == k].sum() / (days * cell_area * (label == k).sum()) for k in range(len(zones))]
    rank = {k: r for r, k in enumerate(np.argsort(zd)[::-1])}
    label = np.array([rank[k] for k in label])
    cells = pd.DataFrame(dict(ix=g["ix"], iy=g["iy"], x_km=cx, y_km=cy, parcels=w,
                              density=dens, zone=label))
    info = []
    for k in range(len(zones)):
        m = label == k
        area = float(m.sum() * cell_area)
        par = float(w[m].sum() / days)
        if local_density is not None:
            d = float(w[m].sum() / g["wd"].to_numpy()[m].sum())
        else:
            d = par / area
        info.append(dict(zone=k, cells=int(m.sum()), area_km2=area, density=d, parcels_per_day=par,
                         x_km=float(np.average(cx[m], weights=w[m])), y_km=float(np.average(cy[m], weights=w[m]))))
    return Zoning(cell_km, x0, y0, cells, info)


def zone_stops(stops: pd.DataFrame, **kw) -> Zoning:
    """Zone a stop table with ``x_km``/``y_km``, ``parcels`` and optionally ``day``."""
    days = int(stops["day"].nunique()) if "day" in stops else 1
    return zone_points(stops[["x_km", "y_km"]].to_numpy(float), stops["parcels"].to_numpy(float), days=days, **kw)
