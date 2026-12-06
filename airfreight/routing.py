"""Truck tour construction — used to *measure* the CA constant k on real networks.

The continuous-approximation model asserts that the local component of a
capacitated tour is ``k * sqrt(n A)``.  We do not want to assume ``k``; we route
for real (Clarke-Wright savings + 2-opt, on either Euclidean or true road
distances) and regress the observed tour length on ``sqrt(n A)``.

This is the piece that lets the experiments say "the theory predicts X and the
simulation gives Y" rather than "the theory predicts X".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["Tour", "clarke_wright", "two_opt", "route_zone", "estimate_k"]


@dataclass
class Tour:
    order: list[int]
    """Indices into the customer array, in visiting order (depot excluded)."""
    length_km: float


# --------------------------------------------------------------------------- #
def _dist_matrix(pts: np.ndarray, depot: np.ndarray) -> np.ndarray:
    allp = np.vstack([depot.reshape(1, 2), pts])
    return np.linalg.norm(allp[:, None, :] - allp[None, :, :], axis=-1)


def clarke_wright(pts: np.ndarray, depot: np.ndarray, capacity: int,
                  D: np.ndarray | None = None,
                  demands: np.ndarray | None = None) -> list[Tour]:
    """Clarke & Wright (1964) parallel savings heuristic.

    ``D`` may be supplied to use true road distances; index 0 is the depot.

    ``demands`` gives the number of parcels at each stop.  The analytical model
    charges the truck a *parcel* capacity (``C = 150`` parcels per tour), so
    without this the capacity acted as a cap on the number of stop points and a
    tour could carry ``150 * sigma`` parcels.  Defaults to one parcel per stop,
    which reproduces the old behaviour when every point is a parcel.
    """
    n = len(pts)
    if n == 0:
        return []
    if D is None:
        D = _dist_matrix(pts, depot)
    if demands is None:
        dem = np.ones(n + 1, dtype=float)
    else:
        dem = np.concatenate([[0.0], np.asarray(demands, dtype=float)])
    load = {i: dem[i] for i in range(1, n + 1)}

    # each customer starts on its own out-and-back route
    routes: list[list[int]] = [[i] for i in range(1, n + 1)]
    where = {i: r for r, route in enumerate(routes) for i in route}

    savings = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            savings.append((D[0, i] + D[0, j] - D[i, j], i, j))
    savings.sort(reverse=True)

    for _, i, j in savings:
        ri, rj = where[i], where[j]
        if ri == rj:
            continue
        a, b = routes[ri], routes[rj]
        if not a or not b:
            continue
        if sum(dem[v] for v in a) + sum(dem[v] for v in b) > capacity:
            continue
        # only merge at route ends (the standard restriction)
        if a[-1] == i and b[0] == j:
            merged = a + b
        elif a[-1] == i and b[-1] == j:
            merged = a + b[::-1]
        elif a[0] == i and b[-1] == j:
            merged = b + a
        elif a[0] == i and b[0] == j:
            merged = b[::-1] + a
        else:
            continue
        routes[ri] = merged
        routes[rj] = []
        for v in merged:
            where[v] = ri

    out = []
    for route in routes:
        if not route:
            continue
        route = two_opt(route, D)
        length = D[0, route[0]] + sum(D[route[t], route[t + 1]] for t in range(len(route) - 1)) + D[route[-1], 0]
        out.append(Tour(order=[v - 1 for v in route], length_km=float(length)))
    return out


def two_opt(route: list[int], D: np.ndarray, max_passes: int = 30) -> list[int]:
    """2-opt improvement of a single route (depot fixed at index 0)."""
    seq = [0] + list(route) + [0]
    improved = True
    passes = 0
    while improved and passes < max_passes:
        improved = False
        passes += 1
        for i in range(1, len(seq) - 2):
            for j in range(i + 1, len(seq) - 1):
                a, b, c, d = seq[i - 1], seq[i], seq[j], seq[j + 1]
                if a == c or b == d:
                    continue
                if D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-12:
                    seq[i:j + 1] = seq[i:j + 1][::-1]
                    improved = True
    return seq[1:-1]


def route_zone(pts: np.ndarray, depot: np.ndarray, capacity: int,
               circuity: float = 1.0, D: np.ndarray | None = None,
               demands: np.ndarray | None = None) -> dict:
    """Route a zone and report the CA decomposition of the resulting distance.

    Returns total km, the line-haul component (2 * depot distance per tour) and
    the residual *local* component, which is what ``k sqrt(n A)`` models.
    """
    tours = clarke_wright(pts, depot, capacity, D=D, demands=demands)
    total = sum(t.length_km for t in tours) * circuity
    linehaul = 0.0
    for t in tours:
        first, last = t.order[0], t.order[-1]
        linehaul += (np.linalg.norm(pts[first] - depot) + np.linalg.norm(pts[last] - depot)) * circuity
    return {
        "n_tours": len(tours),
        "total_km": total,
        "linehaul_km": linehaul,
        "local_km": total - linehaul,
        "km_per_parcel": total / max(len(pts), 1),
        "tours": tours,
    }


def estimate_k(pts: np.ndarray, depot: np.ndarray, area_km2: float,
               capacity: int, D: np.ndarray | None = None) -> float:
    """Empirical CA constant ``k = local_km / sqrt(n * A)``."""
    res = route_zone(pts, depot, capacity, D=D)
    n = len(pts)
    return res["local_km"] / math.sqrt(max(n, 1) * area_km2)
