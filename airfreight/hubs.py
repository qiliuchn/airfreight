"""Drone-hub network design.

Three levels of fidelity, deliberately kept side by side so the experiments can
show that the cheap one is nearly as good as the expensive one:

1. ``density_rule``          -- the closed-form two-thirds law, applied pointwise
                               to a spatially varying demand field.  No solver.
2. ``lattice_network``       -- lay a hexagonal lattice at the prescribed density.
3. ``optimise_network``      -- p-median style local search with workload and
                               range checks on the actual demand points.

The scientific claim tested in ``experiments/exp3_hub_density_law.py`` is that
(1) reproduces the cost of (3) to within a few per cent while being closed form.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import hex_lattice, spacing_for_density
from .params import Scenario

__all__ = [
    "HubNetwork",
    "density_rule",
    "lattice_network",
    "optimise_network",
    "balance_loads",
    "evaluate_network",
]


@dataclass
class HubNetwork:
    """A set of hub locations plus the assignment of demand to them."""

    xy: np.ndarray
    """(n_hubs, 2) hub coordinates in km."""
    assignment: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    """(n_points,) index of the serving hub for each demand point; -1 = unserved."""
    method: str = "unknown"

    @property
    def n_hubs(self) -> int:
        return len(self.xy)

    def density(self, area_km2: float) -> float:
        return self.n_hubs / area_km2


# --------------------------------------------------------------------------- #
#  1. Closed-form density rule
# --------------------------------------------------------------------------- #
def density_rule(sc: Scenario, delta: float | np.ndarray) -> np.ndarray | float:
    """Prescribed two-thirds hub-density design rule, eq. (5) + floors.

    ``rho*(x) = (c_h tau_A beta_D delta(x) / c_H)^(2/3)``, clipped from below by
    the endurance and hub-throughput floors. The formula is optimal on the
    direct-replenishment branch with locally homogeneous demand. Applying it
    pointwise to a varying field is a planning approximation; ``exp3`` measures
    selected finite-design consequences. Multi-hub replenishment changes the
    optimum: use ``ca.drone_cost(sc, delta).rho`` for its refined homogeneous
    minimiser rather than treating this prescribed rule as an exact optimiser.
    """
    from .ca import hub_density_floor, optimal_hub_density

    scalar = np.ndim(delta) == 0
    deltas = np.atleast_1d(np.asarray(delta, dtype=float))
    out = np.empty_like(deltas)
    for i, dd in enumerate(deltas):
        rho_star = optimal_hub_density(sc, float(dd))
        rho_floor, _ = hub_density_floor(sc, float(dd))
        out[i] = max(rho_star, rho_floor)
    return float(out[0]) if scalar else out


# --------------------------------------------------------------------------- #
#  2. Lattice
# --------------------------------------------------------------------------- #
def lattice_network(sc: Scenario, points: np.ndarray, rho: float | None = None,
                    bounds: tuple[float, float, float, float] | None = None) -> HubNetwork:
    """Hexagonal lattice of hubs at density ``rho``, assigned nearest-hub.

    Hubs that end up serving no demand are dropped — this is what makes the
    lattice competitive on irregular city footprints.
    """
    if rho is None:
        rho = float(density_rule(sc, sc.zone.demand_density))
    if bounds is None:
        bounds = (points[:, 0].min(), points[:, 1].min(),
                  points[:, 0].max(), points[:, 1].max())
    x0, y0, x1, y1 = bounds
    # Lattice points sit at *cell centres* inside the footprint, otherwise the
    # boundary rows own only half a cell each.  On a small or ragged footprint
    # neither convention lands on the target count, so bisect the spacing until
    # the number of lattice points that actually catch demand matches
    # rho * (footprint area).
    target = max(1, int(round(rho * _footprint_area(points))))
    lo, hi = spacing_for_density(rho) * 0.25, spacing_for_density(rho) * 4.0
    best_xy = None
    for _ in range(40):
        spacing = math.sqrt(lo * hi)
        xy = _lattice_in_box(spacing, x0, y0, x1, y1)
        used = np.unique(_nearest(points, xy)) if len(xy) else np.empty(0, dtype=int)
        n_used = len(used)
        if best_xy is None or abs(n_used - target) < abs(len(best_xy) - target):
            best_xy = xy[used] if n_used else xy
        if n_used == target:
            break
        if n_used > target:
            lo = spacing        # too many hubs -> widen the spacing
        else:
            hi = spacing
    xy = best_xy if best_xy is not None and len(best_xy) else np.array(
        [[(x0 + x1) / 2, (y0 + y1) / 2]])
    assign = _nearest(points, xy)
    used = np.unique(assign)
    xy = xy[used]
    remap = {int(o): i for i, o in enumerate(used)}
    assign = np.array([remap[int(a)] for a in assign], dtype=int)
    return HubNetwork(xy=xy, assignment=assign, method="lattice")


def _lattice_in_box(spacing: float, x0: float, y0: float,
                    x1: float, y1: float) -> np.ndarray:
    dy = spacing * math.sqrt(3.0) / 2.0
    width, height = x1 - x0, y1 - y0
    # A footprint narrower than one lattice cell needs its centre, not a
    # half-spacing offset outside the footprint.  Preserve the usual alternating
    # row offset where full cells fit; narrow strips may contain alternate rows.
    xy = hex_lattice(max(width - spacing, 0.0), max(height - dy, 0.0), spacing,
                     origin=(x0 + min(spacing, width) / 2,
                             y0 + min(dy, height) / 2))
    inside = ((xy[:, 0] >= x0) & (xy[:, 0] <= x1)
              & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))
    xy = xy[inside]
    if len(xy) == 0:
        xy = np.array([[(x0 + x1) / 2.0, (y0 + y1) / 2.0]])
    return xy


def _footprint_area(points: np.ndarray) -> float:
    """Convex-hull area of the demand cloud [km^2]."""
    return _hull_area(points)


def _nearest(points: np.ndarray, hubs: np.ndarray) -> np.ndarray:
    d2 = ((points[:, None, :] - hubs[None, :, :]) ** 2).sum(-1)
    return np.argmin(d2, axis=1)


# --------------------------------------------------------------------------- #
#  3. Explicit optimisation
# --------------------------------------------------------------------------- #
def optimise_network(sc: Scenario, points: np.ndarray, n_hubs: int | None = None,
                     candidates: np.ndarray | None = None, iters: int = 60,
                     seed: int = 0, verbose: bool = False) -> HubNetwork:
    """Hub siting by alternating workload-aware assignment and relocation.

    At fixed hub count, relocation targets the ordinary-distance flight cost
    ``sum_i 2 tau_A beta_D |x_i-hub_i|``. The count sweep compares full daily
    cost through ``evaluate_network``, including site, fixed-sortie and
    replenishment charges; replenishment itself can vary with hub count.

    Each hub has a sortie-hour budget ``eta P H_D omega``; each assigned parcel
    uses ``s_D + 2 tau_A |x-hub|/v_D`` hours. One-way distance must be
    <= ``range_km / (2 tau_A)``.  This is a heuristic: when its assignment or
    relocation cannot satisfy these constraints, the returned method is marked
    ``infeasible`` and ``evaluate_network()["feasible"]`` is false. It does not
    certify that no feasible design exists. When ``n_hubs`` is ``None`` the number is swept
    around the density-rule prediction and the best is kept — which is exactly
    the test of whether the closed-form law finds the right count.
    """
    rng = np.random.default_rng(seed)
    if n_hubs is None:
        area = _hull_area(points)
        rho = float(density_rule(sc, len(points) / max(area, 1e-9)))
        guess = max(1, int(round(rho * area)))
        best: HubNetwork | None = None
        best_key = (True, math.inf)
        for n in _sweep_counts(guess):
            net = optimise_network(sc, points, n_hubs=n, candidates=candidates,
                                   iters=iters, seed=seed)
            ev = evaluate_network(sc, points, net)
            c = ev["total_per_parcel"]
            if verbose:
                print(f"    n_hubs={n:4d}  cost/parcel={c:.4f}")
            # A cheap constraint violation must never beat an available feasible
            # design. Retain a clearly marked fallback if every trial fails.
            key = (not ev["feasible"], c)
            if key < best_key:
                best_key, best = key, net
        assert best is not None
        best.method = best.method.replace("optimised", "optimised(swept)", 1)
        return best

    # --- k-means style alternating minimisation with capacity repair --------
    idx = rng.choice(len(points), size=min(n_hubs, len(points)), replace=False)
    xy = points[idx].astype(float).copy()
    budget_h = _site_budget_h(sc)
    _cycle_hours(sc, np.empty(0))     # validate kinematics before divisions
    max_leg = sc.drone.range_km / (2.0 * sc.zone.air_circuity)

    assign = np.zeros(len(points), dtype=int)
    for _ in range(iters):
        d2 = ((points[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
        cycle_h = _cycle_hours(sc, np.sqrt(d2))
        order = np.argsort(d2, axis=1)
        load = np.zeros(len(xy))
        assign[:] = -1
        # greedy capacity-respecting assignment, farthest-first so that the
        # awkward points get their choice before the easy ones
        prio = np.argsort(-d2.min(axis=1))
        for p in prio:
            for hcand in order[p]:
                if (load[hcand] + cycle_h[p, hcand] <= budget_h + _hours_tol(budget_h)
                        and math.sqrt(d2[p, hcand]) <= max_leg):
                    assign[p] = hcand
                    load[hcand] += cycle_h[p, hcand]
                    break
            if assign[p] == -1:                       # nothing feasible: nearest
                assign[p] = order[p][0]
                load[order[p][0]] += cycle_h[p, order[p][0]]
        new_xy = xy.copy()
        for hidx in range(len(xy)):
            m = assign == hidx
            if m.any():
                new_xy[hidx] = _geometric_median(points[m])
        if np.allclose(new_xy, xy, atol=1e-6):
            xy = new_xy
            break
        xy = new_xy

    keep = np.unique(assign)
    remap = {int(o): i for i, o in enumerate(keep)}
    net = HubNetwork(xy=xy[keep],
                     assignment=np.array([remap[int(a)] for a in assign], dtype=int),
                     method="optimised")
    # Moving a hub to its geometric median reduces summed flight distance but
    # can increase its longest leg past the range limit. Repair/check the final
    # geometry rather than treating feasibility before relocation as sufficient.
    net = balance_loads(sc, points, net)
    if not evaluate_network(sc, points, net)["feasible"]:
        net.method += "+infeasible"
    return net


def _geometric_median(pts: np.ndarray, iters: int = 64, tol: float = 1e-9) -> np.ndarray:
    """Point minimising the sum of *ordinary* distances (Weiszfeld iteration).

    The objective here is total flight distance, i.e. a sum of L2 distances, whose
    minimiser is the geometric median.  Relocating to the arithmetic centroid --
    which this used to do -- minimises the sum of *squared* distances instead,
    making the routine a k-means heuristic for a different objective than the one
    being reported.
    """
    x = pts.mean(axis=0)
    for _ in range(iters):
        d = np.linalg.norm(pts - x, axis=1)
        near = d < 1e-12
        if near.any():
            # Sitting on a demand point.  Returning immediately here is WRONG:
            # a demand point is optimal only if the subgradient condition holds,
            # |sum_{j != i} (p_j - x)/|p_j - x||  <=  (multiplicity at x).
            # Otherwise Weiszfeld must be restarted off the point along the
            # descent direction (Vardi-Zhang / modified Weiszfeld).  Without this
            # test the routine returned e.g. (0,0) for
            # {(0,0),(100,0),(-34,0),(-33,1),(-33,-1)} at cost 200.03 when
            # (-33,0) costs 169.0.
            far = ~near
            if not far.any():
                return x
            R = ((pts[far] - x) / d[far][:, None]).sum(axis=0)
            nR = float(np.linalg.norm(R))
            if nR <= near.sum() + 1e-12:
                return x                     # genuinely optimal at the point
            step = R / nR * max(d[far].min(), 1e-9) * 0.5
            x = x + step                     # nudge off and continue
            continue
        w = 1.0 / d
        nxt = (pts * w[:, None]).sum(axis=0) / w.sum()
        if np.linalg.norm(nxt - x) < tol:
            return nxt
        x = nxt
    return x


def _sweep_counts(guess: int) -> list[int]:
    lo = max(1, int(guess * 0.35))
    hi = max(lo + 1, int(guess * 2.2))
    n = 9
    return sorted({max(1, int(round(lo * (hi / lo) ** (i / (n - 1))))) for i in range(n)})


def _hull_area(points: np.ndarray) -> float:
    """Area of the demand footprint [km^2], via the convex hull (shoelace)."""
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return 1.0
    # Andrew monotone chain
    pts = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross2(a: np.ndarray, b: np.ndarray) -> float:
        return float(a[0] * b[1] - a[1] * b[0])

    def half(seq):
        out: list[np.ndarray] = []
        for q in seq:
            while len(out) >= 2 and cross2(out[-1] - out[-2], q - out[-2]) <= 0:
                out.pop()
            out.append(q)
        return out

    hull = np.array(half(pts)[:-1] + half(pts[::-1])[:-1])
    x, y = hull[:, 0], hull[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


# --------------------------------------------------------------------------- #
#  Load balancing
# --------------------------------------------------------------------------- #
def _site_budget_h(sc: Scenario) -> float:
    """Productive aircraft-hours available at one site per day."""
    if (not math.isfinite(sc.hub.max_drones) or sc.hub.max_drones <= 0
            or not math.isfinite(sc.hub.open_hours) or sc.hub.open_hours <= 0
            or not 0 < sc.drone.availability <= 1
            or not 0 < sc.hub.target_utilisation <= 1):
        raise ValueError("positive finite productive drone-hours with availability/utilisation in (0, 1] are required")
    budget_h = (sc.hub.max_drones * sc.hub.open_hours * sc.drone.availability
                * sc.hub.target_utilisation)
    if not math.isfinite(budget_h) or budget_h <= 0:
        raise ValueError("positive finite productive drone-hours are required")
    return budget_h


def _cycle_hours(sc: Scenario, legs: np.ndarray) -> np.ndarray:
    """Workload of the actual assignments, independent of a CA shape constant."""
    if (not math.isfinite(sc.drone.v) or sc.drone.v <= 0
            or not math.isfinite(sc.drone.sortie_fixed_h) or sc.drone.sortie_fixed_h < 0
            or not math.isfinite(sc.zone.air_circuity) or sc.zone.air_circuity <= 0
            or not math.isfinite(sc.drone.range_km) or sc.drone.range_km <= 0
            or not np.isfinite(legs).all()):
        raise ValueError("finite nonnegative sortie time/distance and positive speed/circuity/range are required")
    return sc.drone.sortie_fixed_h + 2.0 * sc.zone.air_circuity * legs / sc.drone.v


def _hours_tol(budget_h: float) -> float:
    return 1e-10 * max(1.0, abs(budget_h))


def balance_loads(sc: Scenario, points: np.ndarray, net: HubNetwork,
                  capacity: float | None = None) -> HubNetwork:
    """Repair per-hub sortie workload and range by spilling to neighbours.

    Nearest-hub assignment on a lattice produces unequal catchments — edge cells
    are larger, and demand is never exactly uniform — so some hubs exceed the
    capacity that the *average* density rule says is feasible.  This is an
    operational-coordination question in its own right: which parcels move?

    The rule implemented here is "spill the marginal parcel, not the farthest
    one": from an over-loaded hub we hand over the parcels whose *extra* flight
    distance to the next feasible hub is smallest. This is a greedy repair,
    not a global assignment solver. Residual overload is retained and marked
    ``capacity-unresolved`` or ``range-unresolved`` when no further direct spill
    is feasible; inspect ``evaluate_network`` before treating a design as
    feasible. By default feasibility uses the sum of the assigned parcels'
    actual cycle times. An explicit ``capacity`` instead requests a parcel-count
    cap (rounded down), preserving the separate count-limited repair interface.
    """
    pts = np.asarray(points, dtype=float)
    assign = net.assignment.copy()
    d = np.linalg.norm(pts[:, None, :] - net.xy[None, :, :], axis=-1)
    cycle_h = _cycle_hours(sc, d)
    max_leg = sc.drone.range_km / (2.0 * sc.zone.air_circuity)
    order = np.argsort(d, axis=1)
    if capacity is None:
        resource = cycle_h
        limit = _site_budget_h(sc)
        tol = _hours_tol(limit)
    else:
        # Parcels are indivisible: a cap of 1138.114 admits 1138, not 1139.
        if capacity < 0:
            raise ValueError("fleet workload capacity must be nonnegative")
        resource = np.ones_like(d)
        limit = math.floor(capacity)
        tol = 0.0
    loads = np.bincount(assign, weights=resource[np.arange(len(pts)), assign],
                        minlength=net.n_hubs)
    while True:
        bad_range = d[np.arange(len(pts)), assign] > max_leg
        over = [h for h in range(net.n_hubs)
                if loads[h] > limit + tol or np.any(bad_range & (assign == h))]
        if not over:
            break
        moved = False
        for h in over:
            members = np.where(assign == h)[0]
            if len(members) == 0:
                continue
            # for each member, the cheapest feasible alternative hub
            best_alt = np.full(len(members), -1)
            extra = np.full(len(members), np.inf)
            for i, p in enumerate(members):
                for alt in order[p]:
                    if (alt == h or loads[alt] + resource[p, alt] > limit + tol
                            or d[p, alt] > max_leg):
                        continue
                    best_alt[i] = alt
                    extra[i] = d[p, alt] - d[p, h]
                    break
            # Repair impossible legs first, then cheapest marginal transfers.
            # In the workload interface one transfer can release a different
            # number of hours, so no fixed parcel-count n_move is appropriate.
            cand = np.lexsort((extra, ~bad_range[members]))
            for i in cand:
                if best_alt[i] < 0 or not np.isfinite(extra[i]):
                    continue
                p, alt = members[i], int(best_alt[i])
                if not bad_range[p] and loads[h] <= limit + tol:
                    continue
                if loads[alt] + resource[p, alt] > limit + tol:
                    continue
                assign[p] = alt
                loads[h] -= resource[p, h]
                loads[alt] += resource[p, alt]
                moved = True
        if not moved:
            break   # no feasible direct spill; retain the diagnostic below

    method = net.method + "+balanced"
    if np.any(loads > limit + tol):
        method += "+capacity-unresolved"
    if np.any(d[np.arange(len(pts)), assign] > max_leg):
        method += "+range-unresolved"
    return HubNetwork(net.xy, assign, method)


# --------------------------------------------------------------------------- #
#  Evaluation
# --------------------------------------------------------------------------- #
def evaluate_network(sc: Scenario, points: np.ndarray, net: HubNetwork) -> dict:
    """Daily cost and actual range/workload feasibility (one parcel per point).

    ``site_capacity`` and ``over_capacity`` retain the legacy CA parcel-count
    diagnostic. They use a shape-constant cycle and cannot establish feasibility
    of an explicit network. ``feasible`` instead checks each hub's summed actual
    sortie-hours and every assigned parcel's range; these remain fluid checks,
    not a certificate for integer-aircraft scheduling or random disruptions.
    Invalid nonfinite/nonpositive workload budgets, speed or range raise
    ``ValueError``; availability and target utilisation must lie in ``(0, 1]``.
    """
    from .ca import hub_replenishment_cost, sortie_cycle_h

    z, d, h, ec = sc.zone, sc.drone, sc.hub, sc.economy
    budget_h = _site_budget_h(sc)
    legs = np.linalg.norm(points - net.xy[net.assignment], axis=1)
    cycle_h = _cycle_hours(sc, legs)
    beta_D = d.beta(ec.p_energy)
    flight_km = 2.0 * z.air_circuity * legs
    flight_cost = float((flight_km * beta_D).sum())
    hub_cost = net.n_hubs * h.cost_per_day
    n = max(len(points), 1)
    # A_D must match ca.drone_cost exactly, replenishment included, or the
    # closed form and this reference are not being compared like for like.
    _area = max(_hull_area(points), 1e-9)
    _rho = net.n_hubs / _area
    _delta_air = len(points) / _area
    A_D = (d.gamma() * d.sortie_fixed_h + ec.p_energy * d.sortie_fixed_kwh
           + hub_replenishment_cost(sc, _delta_air, _rho))

    loads = np.bincount(net.assignment, minlength=net.n_hubs)
    max_leg = d.range_km / (2.0 * z.air_circuity)
    rho_eff = net.n_hubs / max(_hull_area(points), 1e-9)
    cap = h.site_capacity(sortie_cycle_h(sc, rho_eff), d.availability)
    workload_h = np.bincount(net.assignment, weights=cycle_h, minlength=net.n_hubs)
    overloaded = workload_h > budget_h + _hours_tol(budget_h)
    out_of_range = int((legs > max_leg).sum())
    utilisation = workload_h / budget_h if budget_h > 0 else np.full_like(workload_h, math.inf)
    return {
        "n_hubs": net.n_hubs,
        "flight_cost": flight_cost,
        "hub_cost": hub_cost,
        "fixed_cost": A_D * n,
        "total_per_parcel": (flight_cost + hub_cost + A_D * n) / n,
        "variable_per_parcel": (flight_cost + hub_cost) / n,
        "hub_cost_share": hub_cost / (flight_cost + hub_cost) if flight_cost + hub_cost else float("nan"),
        "site_capacity": cap,
        "site_capacity_basis": "CA mean-cycle parcel-count diagnostic",
        "mean_leg_km": float(legs.mean()),
        "mean_flight_km": float(flight_km.mean()),
        "max_load": int(loads.max()) if net.n_hubs else 0,
        "over_capacity": int((loads > cap).sum()),
        "out_of_range": out_of_range,
        "site_budget_h": budget_h,
        "hub_sortie_hours": workload_h.tolist(),
        "hub_workload_utilisation": utilisation.tolist(),
        "max_workload_h": float(workload_h.max()) if net.n_hubs else 0.0,
        "max_workload_utilisation": float(utilisation.max()) if net.n_hubs else 0.0,
        "over_workload": int(overloaded.sum()),
        "feasible": bool(not overloaded.any() and out_of_range == 0),
    }
