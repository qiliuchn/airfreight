"""Geometric constants and network-circuity utilities.

The continuous-approximation model needs three families of constants:

``c_h``  mean distance from a cell centroid, normalised by sqrt(area).
``zeta`` maximum distance from a cell centroid, normalised by sqrt(area).
``k``    the local tour constant in  L_local = k * sqrt(n A).

All the ``c_h`` / ``zeta`` values below are derived analytically where possible
and confirmed by Monte-Carlo in ``experiments/exp0_constants.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CellShape",
    "DISC",
    "HEXAGON",
    "SQUARE",
    "K_TSP_BHH",
    "K_VRP_DAGANZO",
    "grid_circuity",
    "spider_circuity",
    "measure_circuity",
    "hex_lattice",
    "spacing_for_density",
]


@dataclass(frozen=True)
class CellShape:
    """Normalised distance constants for a hub catchment cell of unit area."""

    name: str
    c_h: float
    """E[|x - centroid|] / sqrt(area)."""
    zeta: float
    """max |x - centroid| / sqrt(area)."""


#: Disc: c_h = 2R/3 with R = 1/sqrt(pi); zeta = R.
DISC = CellShape("disc", 2.0 / (3.0 * math.sqrt(math.pi)), 1.0 / math.sqrt(math.pi))
#: Regular hexagon (the optimal tessellation); Monte-Carlo values.
HEXAGON = CellShape("hexagon", 0.37729, 0.62040)
#: Square (the practical tessellation); c_h has a closed form but it is ugly.
SQUARE = CellShape("square", 0.38258, math.sqrt(2.0) / 2.0)

#: Beardwood-Halton-Hammersley constant for the Euclidean TSP.
K_TSP_BHH = 0.7124
#: Daganzo's constant for a near-optimal strip-partitioned capacitated VRP.
K_VRP_DAGANZO = 0.57


# --------------------------------------------------------------------------- #
#  Circuity of idealised networks
# --------------------------------------------------------------------------- #
def grid_circuity() -> float:
    """Expected L1/L2 ratio over uniformly random directions on a perfect grid.

    ``E[cos t + sin t]`` for ``t ~ U(0, pi/2)`` = ``4/pi`` = 1.2732.
    """
    return 4.0 / math.pi


def spider_circuity(n: int = 500_000, seed: int = 0) -> float:
    """Monte-Carlo circuity of an idealised ring-radial ("spider") network.

    The city is a unit disc.  Travel is permitted along radii and along
    concentric arcs, so the network distance between ``(r1, a1)`` and
    ``(r2, a2)`` separated by angle ``d`` is

        min( (r1 - s) + (r2 - s) + s*d  with  s = min(r1, r2),   r1 + r2 )

    i.e. either "in to the smaller radius, around, back out", or "through the
    centre".  Returns the mean of network/great-circle over uniform points.
    """
    rng = np.random.default_rng(seed)
    r1 = np.sqrt(rng.random(n))
    r2 = np.sqrt(rng.random(n))
    a1 = rng.uniform(0.0, 2 * math.pi, n)
    a2 = rng.uniform(0.0, 2 * math.pi, n)
    d = np.abs(a1 - a2)
    d = np.minimum(d, 2 * math.pi - d)

    s = np.minimum(r1, r2)
    via_ring = (r1 - s) + (r2 - s) + s * d
    via_centre = r1 + r2
    net = np.minimum(via_ring, via_centre)

    euc = np.sqrt(r1**2 + r2**2 - 2 * r1 * r2 * np.cos(d))
    ok = euc > 1e-9
    return float(np.mean(net[ok] / euc[ok]))


def measure_circuity(net_dists: np.ndarray, geo_dists: np.ndarray,
                     min_geo_km: float = 0.3) -> dict[str, float]:
    """Summarise measured circuity from paired network / great-circle distances.

    Pairs closer than ``min_geo_km`` are dropped: at short range the ratio is
    dominated by block granularity and is not the quantity the CA model wants.
    """
    net = np.asarray(net_dists, dtype=float)
    geo = np.asarray(geo_dists, dtype=float)
    m = np.isfinite(net) & np.isfinite(geo) & (geo >= min_geo_km)
    if not m.any():
        return {"tau_mean": float("nan"), "tau_ratio": float("nan"), "n": 0}
    ratio = net[m] / geo[m]
    return {
        # mean of ratios: what the CA model's per-leg detour factor means
        "tau_mean": float(np.mean(ratio)),
        "tau_median": float(np.median(ratio)),
        # ratio of means: the network-wide aggregate detour
        "tau_ratio": float(net[m].sum() / geo[m].sum()),
        "tau_p90": float(np.percentile(ratio, 90)),
        "n": int(m.sum()),
    }


# --------------------------------------------------------------------------- #
#  Tessellation
# --------------------------------------------------------------------------- #
def hex_lattice(width_km: float, height_km: float, spacing_km: float,
                origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Centres of a hexagonal lattice covering ``width x height``.

    ``spacing_km`` is the centre-to-centre distance.  A hexagonal cell with
    that spacing has area ``sqrt(3)/2 * spacing^2``, so to realise a target hub
    density ``rho`` use ``spacing = sqrt(2 / (sqrt(3) * rho))``.
    """
    dx = spacing_km
    dy = spacing_km * math.sqrt(3.0) / 2.0
    pts = []
    j = 0
    y = origin[1]
    while y <= origin[1] + height_km + 1e-9:
        x0 = origin[0] + (dx / 2.0 if j % 2 else 0.0)
        x = x0
        while x <= origin[0] + width_km + 1e-9:
            pts.append((x, y))
            x += dx
        y += dy
        j += 1
    return np.array(pts, dtype=float).reshape(-1, 2)


def spacing_for_density(rho: float) -> float:
    """Hexagonal lattice spacing that realises hub density ``rho`` [hubs/km^2]."""
    return math.sqrt(2.0 / (math.sqrt(3.0) * rho))
