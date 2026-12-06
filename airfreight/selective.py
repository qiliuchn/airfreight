"""Planning drone coverage separately for two known address classes.

The classes are spatially homogeneous: an ``F`` address has only parcels that
can be flown; an ``M`` address also has parcels that must remain on trucks.
All eligible parcels inside the corresponding class radius are flown. Demand
composition is known, rather than obtained by independent parcel thinning.

For each positive hub density the coverage problem is convex. Truck tour and
hub-replenishment maxima are represented by epigraph variables; analytic
gradients are supplied to SLSQP. A separate linear program certifies a lower
bound using supporting hyperplanes of the convex objective and site workload.
The reported optimality gap therefore checks the solution independently of an
optimizer's termination flag. This certifies the approximation, not the accuracy
of its spatial assumptions for a particular finite road network.

Costs are USD per original parcel, distances km, and time hours. The model
charges resources in proportion to operating time, as in :mod:`airfreight.ca`.
It does not round aircraft, operators, or truck shifts to integer paid units.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Literal

import numpy as np
from scipy.optimize import brentq, linprog, minimize

from .params import Scenario

Policy = Literal["selective", "common", "maximum", "two_fixed", "all_eligible"]


@dataclass(frozen=True)
class AddressMix:
    """Known address composition; parcel counts may be class means.

    Both classes must be present. Mixed addresses must retain a positive number
    of truck parcels even when every one of their eligible parcels is flown.
    ``Scenario.truck.parcels_per_stop`` and ``zone.ineligible_fraction`` are
    superseded by these explicit data in this module.
    """

    fraction_fully_eligible: float = 0.5
    fully_eligible_parcels: float = 1.0
    mixed_parcels: float = 3.0
    mixed_eligible_parcels: float = 1.0

    def __post_init__(self) -> None:
        values = (self.fraction_fully_eligible, self.fully_eligible_parcels,
                  self.mixed_parcels, self.mixed_eligible_parcels)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Address composition must be finite")
        if not 0 < self.fraction_fully_eligible < 1:
            raise ValueError("Both address classes must be present: 0 < f < 1")
        if self.fully_eligible_parcels < 1 or self.mixed_parcels < 1:
            raise ValueError("Each address class must have at least one parcel on average")
        if not 0 < self.mixed_eligible_parcels < self.mixed_parcels:
            raise ValueError("Mixed addresses require both eligible and ineligible parcels")

    @property
    def parcels_per_stop(self) -> float:
        f = self.fraction_fully_eligible
        return f * self.fully_eligible_parcels + (1 - f) * self.mixed_parcels

    @property
    def eligible_share_fully_eligible(self) -> float:
        return self.fraction_fully_eligible * self.fully_eligible_parcels / self.parcels_per_stop

    @property
    def eligible_share_mixed(self) -> float:
        return ((1 - self.fraction_fully_eligible) * self.mixed_eligible_parcels
                / self.parcels_per_stop)

    @property
    def eligible_share(self) -> float:
        return self.eligible_share_fully_eligible + self.eligible_share_mixed


@dataclass(frozen=True)
class DesignCosts:
    """Evaluation with the candidate hub network activated, even at zero flow.

    ``cost_per_parcel`` at zero coverage is the positive-service extension: hub
    activation and the limiting replenishment-network term are still charged.
    Truck-only service must instead use ``truck_only_cost_per_parcel``.
    """

    cost_per_parcel: float
    truck_only_cost_per_parcel: float
    truck_cost_per_parcel: float
    drone_cost_per_parcel: float
    hub_cost_per_parcel: float
    replenishment_cost_per_parcel: float
    flown_share: float
    remaining_stop_share: float
    remaining_parcel_share: float
    site_utilization: float
    coverage_upper_bound: float
    feasible: bool
    truck_branch: str


@dataclass(frozen=True)
class SelectiveDesign:
    """Selected plan plus the best positive-network candidate for inspection.

    A cost tie selects truck-only. In that case selected radii, hub density and
    hub count are zero; ``candidate_hub_density`` and ``positive_*`` preserve
    the network comparison. ``maximum`` maximizes common feasible coverage,
    so its ``optimality_gap`` is None, rather than a cost-optimality claim.
    """

    policy: str
    active: bool
    coverage_fully_eligible: float
    coverage_mixed: float
    radius_fully_eligible_km: float
    radius_mixed_km: float
    hub_density: float
    hub_count: float
    candidate_hub_density: float
    cost_per_parcel: float
    truck_only_cost_per_parcel: float
    flown_share: float
    remaining_stop_share: float
    site_utilization: float
    positive_cost_per_parcel: float
    positive_coverage_fully_eligible: float
    positive_coverage_mixed: float
    positive_radius_fully_eligible_km: float
    positive_radius_mixed_km: float
    positive_site_utilization: float
    coverage_upper_bound: float
    optimality_gap: float | None
    positive_costs: DesignCosts


@dataclass(frozen=True)
class _Model:
    scenario: Scenario
    mix: AddressMix
    rho: float
    e: np.ndarray
    upper: float
    h0: float
    h_slope: np.ndarray
    local0: float
    local_slope: np.ndarray
    truck_affine0: float
    truck_affine_slope: np.ndarray
    stem0: np.ndarray
    stem_slope: np.ndarray
    drone_fixed: float
    drone_flight: float
    replenishment_stem: float
    replenishment0: float
    replenishment_slope: float
    hub_cost: float
    site_fixed: float
    site_flight: float
    site_available: float

    def flight(self, a: np.ndarray) -> float:
        return float(self.e @ np.maximum(a, 0) ** 1.5)

    def flight_gradient(self, a: np.ndarray) -> np.ndarray:
        return 1.5 * self.e * np.sqrt(np.maximum(a, 0))

    def utilization(self, a: np.ndarray) -> float:
        return (self.site_fixed * float(self.e @ a)
                + self.site_flight * self.flight(a)) / self.site_available

    def utilization_gradient(self, a: np.ndarray) -> np.ndarray:
        return (self.site_fixed * self.e + self.site_flight * self.flight_gradient(a)) / self.site_available

    def objective(self, x: np.ndarray) -> float:
        a = x[:2]
        return float(self.truck_affine0 + self.hub_cost
                     + self.truck_affine_slope @ a
                     + (self.drone_fixed + self.replenishment_stem) * (self.e @ a)
                     + self.drone_flight * self.flight(a) + x[2] + x[3])

    def gradient(self, x: np.ndarray) -> np.ndarray:
        a = x[:2]
        return np.r_[self.truck_affine_slope
                     + (self.drone_fixed + self.replenishment_stem) * self.e
                     + self.drone_flight * self.flight_gradient(a), 1., 1.]

    def epigraph(self, a: np.ndarray) -> np.ndarray:
        return np.r_[a, max(self.stem0 + self.stem_slope @ a),
                     max(self.replenishment0 - self.replenishment_slope * (self.e @ a), 0.)]


def _model(sc: Scenario, mix: AddressMix, rho: float) -> _Model:
    t, d, z, h = sc.truck, sc.drone, sc.zone, sc.hub
    positive = {"hub density": rho, "demand density": z.demand_density,
                "area": z.area_km2, "truck speed": t.v, "truck capacity": t.capacity,
                "truck shift": t.shift_hours, "drone speed": d.v,
                "drone range": d.range_km, "supervision": d.span_of_control,
                "road circuity": z.circuity, "air circuity": z.air_circuity,
                "maximum drones per hub": h.max_drones, "hub open hours": h.open_hours,
                "replenishment capacity": h.replenish_parcels_per_trip}
    nonnegative = {"stop time": t.stop_time_h, "parcel time": t.parcel_time_h,
                   "truck wage": t.wage, "truck capital": t.capital_per_h,
                   "truck energy": t.energy_per_km, "operator wage": d.operator_wage,
                   "drone capital": d.capital_per_h, "drone energy": d.energy_per_km,
                   "sortie time": d.sortie_fixed_h, "sortie energy": d.sortie_fixed_kwh,
                   "hub cost": h.cost_per_day, "energy price": sc.economy.p_energy,
                   "depot distance": z.linehaul_km, "local tour constant": z.k_local}
    for name, value in positive.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name, value in nonnegative.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name, value in {"availability": d.availability, "target utilization": h.target_utilisation}.items():
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    M = 2 * z.circuity * z.linehaul_km
    U = t.shift_hours - M / t.v
    if U <= 0:
        raise ValueError("Truck shift must exceed the depot round-trip travel time")
    beta = t.beta(sc.economy.p_energy)
    if d.beta(sc.economy.p_energy) <= 0:
        raise ValueError("Positive drone flight cost is required")
    sigma, f = mix.parcels_per_stop, mix.fraction_fully_eligible
    e = np.array([mix.eligible_share_fully_eligible, mix.eligible_share_mixed])
    h0 = t.stop_time_h / sigma + t.parcel_time_h
    hs = -t.parcel_time_h * e - np.array([t.stop_time_h * f / sigma, 0.])
    l0 = z.k_local * z.circuity / math.sqrt(sigma * z.demand_density)
    ls = np.array([-l0 * (1 - math.sqrt(1 - f)), 0.])
    stem0 = M * beta * np.array([1 / t.capacity, (h0 + l0 / t.v) / U])
    stems = M * beta * np.array([-e / t.capacity, (hs + ls / t.v) / U])
    denominator = math.sqrt(math.pi * rho)
    return _Model(
        sc, mix, rho, e,
        min(1., math.pi * rho * (d.range_km / (2 * z.air_circuity)) ** 2),
        h0, hs, l0, ls, t.gamma() * h0 + beta * l0, t.gamma() * hs + beta * ls,
        stem0, stems, d.gamma() * d.sortie_fixed_h + sc.economy.p_energy * d.sortie_fixed_kwh,
        4 * z.air_circuity * d.beta(sc.economy.p_energy) / (3 * denominator),
        M * beta / h.replenish_parcels_per_trip,
        z.circuity * beta * math.sqrt(rho) / z.demand_density,
        z.circuity * beta / (h.replenish_parcels_per_trip * math.sqrt(rho)),
        h.cost_per_day * rho / z.demand_density,
        z.demand_density * d.sortie_fixed_h,
        4 * z.demand_density * z.air_circuity / (3 * d.v * denominator),
        rho * h.max_drones * h.open_hours * d.availability * h.target_utilisation)


def _evaluate(m: _Model, a: np.ndarray) -> DesignCosts:
    phi, flight = float(m.e @ a), m.flight(a)
    stem = m.stem0 + m.stem_slope @ a
    ground = float(m.truck_affine0 + m.truck_affine_slope @ a + max(stem))
    drone = m.drone_fixed * phi + m.drone_flight * flight
    replenishment = m.replenishment_stem * phi + max(m.replenishment0 - m.replenishment_slope * phi, 0.)
    baseline = m.truck_affine0 + max(m.stem0)
    usage = m.utilization(a)
    feasible = bool(min(a) >= -1e-10 and max(a) <= m.upper + 1e-10 and usage <= 1 + 1e-9)
    # Diagnose tour constraints before multiplying by depot distance: with a
    # zero depot stem, both *cost* branches vanish but tour limits still differ.
    sc, t = m.scenario, m.scenario.truck
    usable = t.shift_hours - 2 * sc.zone.circuity * sc.zone.linehaul_km / t.v
    tours_load = (1 - phi) / t.capacity
    tours_hours = (m.h0 + m.h_slope @ a + (m.local0 + m.local_slope @ a) / t.v) / usable
    branch = ("both" if abs(tours_load - tours_hours) < 1e-10
              else ("load" if tours_load > tours_hours else "hours"))
    return DesignCosts(float(ground + drone + replenishment + m.hub_cost), float(baseline),
                       ground, drone, m.hub_cost, replenishment, phi,
                       float(1 - m.mix.fraction_fully_eligible * a[0]), 1 - phi,
                       usage, m.upper, feasible, branch)


def evaluate_design(sc: Scenario, mix: AddressMix, rho: float,
                    coverage_fully_eligible: float, coverage_mixed: float) -> DesignCosts:
    """Evaluate an activated network; report rather than hide site infeasibility.

    Coverages must be in [0, 1]. Physical range and workload violations are
    identified by ``feasible``. A zero-radius evaluation includes network costs.
    """
    a = np.array([coverage_fully_eligible, coverage_mixed], dtype=float)
    if not np.all(np.isfinite(a)) or min(a) < 0 or max(a) > 1:
        raise ValueError("Coverage fractions must be finite and in [0, 1]")
    return _evaluate(_model(sc, mix, rho), a)


def _linear_constraints(m: _Model) -> tuple[np.ndarray, np.ndarray]:
    # A x <= b for the truck and replenishment epigraphs.
    A = np.zeros((3, 4))
    A[:2, :2], A[:2, 2] = m.stem_slope, -1.
    A[2, :2], A[2, 3] = -m.replenishment_slope * m.e, -1.
    return A, np.r_[-m.stem0, -m.replenishment0]


def _lower_bound(m: _Model, x: np.ndarray, common: bool) -> float:
    """Global supporting-plane relaxation; no solver multipliers are reused."""
    A, b = _linear_constraints(m)
    g = np.r_[m.utilization_gradient(x[:2]), 0., 0.]
    A = np.vstack([A, g])
    b = np.r_[b, 1 - m.utilization(x[:2]) + g @ x]
    gradient = m.gradient(x)
    result = linprog(gradient, A_ub=A, b_ub=b,
                     A_eq=[[1., -1., 0., 0.]] if common else None,
                     b_eq=[0.] if common else None,
                     bounds=[(0., m.upper)] * 2 + [(0., None)] * 2,
                     method="highs", options={"dual_feasibility_tolerance": 1e-9,
                                               "primal_feasibility_tolerance": 1e-9})
    if not result.success:
        raise RuntimeError(f"Selective planning certificate failed: {result.message}")
    return float(m.objective(x) - gradient @ x + result.fun)


def _maximum_common(m: _Model) -> float:
    if m.utilization(np.full(2, m.upper)) <= 1:
        return m.upper
    return float(brentq(lambda a: m.utilization(np.full(2, a)) - 1, 0, m.upper,
                        xtol=1e-14, rtol=1e-14))


def _convex_optimum(m: _Model, common: bool) -> tuple[np.ndarray, float]:
    A, b = _linear_constraints(m)
    constraints = [{"type": "ineq", "fun": lambda x: b - A @ x,
                    "jac": lambda x: -A},
                   {"type": "ineq", "fun": lambda x: 1 - m.utilization(x[:2]),
                    "jac": lambda x: -np.r_[m.utilization_gradient(x[:2]), 0., 0.]}]
    if common:
        constraints.append({"type": "eq", "fun": lambda x: x[0] - x[1],
                            "jac": lambda x: np.array([1., -1., 0., 0.])})
    common_upper = _maximum_common(m)
    starts = [np.full(2, common_upper / 2), np.zeros(2), np.full(2, common_upper)]
    if not common:
        starts.append(np.array([common_upper, 0.]))
    best = None
    tolerance = 2e-7 * max(1., m.truck_affine0 + max(m.stem0))
    for start in starts:
        result = minimize(m.objective, m.epigraph(start), jac=m.gradient, method="SLSQP",
                          bounds=[(0., m.upper)] * 2 + [(0., None)] * 2,
                          constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
        a = np.clip(result.x[:2], 0, m.upper)
        a[a < 1e-14] = 0.
        if common:
            a[:] = np.mean(a)
        # Make the returned design genuinely feasible even when the optimizer
        # finishes just outside the nonlinear boundary by roundoff.
        if m.utilization(a) > 1:
            scale = brentq(lambda s: m.utilization(s * a) - 1, 0, 1,
                           xtol=1e-14, rtol=1e-14)
            a *= scale
        x = m.epigraph(a)
        lower = _lower_bound(m, x, common)
        gap = max(0., m.objective(x) - lower)
        if best is None or m.objective(x) < m.objective(best[0]):
            best = (x, gap)
        if gap <= tolerance:
            return a, gap
    assert best is not None
    raise RuntimeError(f"Selective planning failed global accuracy check; gap={best[1]:.3g}")


def _two_fixed_search(m: _Model, rho: float) -> np.ndarray:
    """Algorithm 2 of the paper (the two-radius rule): one radius per address group, by grid and Nelder--Mead.

    Radii run over 25 evenly spaced values in [0, coverage bound]; the best
    feasible pair is refined by Nelder--Mead, and kept if it costs less.
    Infeasible pairs (drone workload above fleet capacity) are never chosen.
    """
    L = (math.pi * rho) ** -0.5
    lbar = math.sqrt(m.upper) * L

    def coverage(r):
        return (np.clip(np.asarray(r, float), 0., lbar) / L) ** 2

    def cost(r):
        c = _evaluate(m, coverage(r))
        return c.cost_per_parcel if c.feasible else math.inf

    grid = np.linspace(0., lbar, 25)
    best = min(((x, y) for x in grid for y in grid), key=cost)
    result = minimize(cost, np.array(best), method="Nelder-Mead",
                      options=dict(xatol=1e-6, fatol=1e-12, maxiter=2000))
    r = np.clip(result.x, 0., lbar) if cost(result.x) < cost(best) else np.array(best)
    return coverage(r)


def optimize_fixed_density(sc: Scenario, mix: AddressMix, rho: float, *,
                           policy: Policy = "selective", entry_tolerance: float = 1e-9) -> SelectiveDesign:
    """Choose class radii and compare the candidate network with truck-only.

    ``selective`` is the inverse rule (Corollary 1: the exact optimum with one
    radius per class). ``common`` restricts both classes to the same radius.
    ``two_fixed`` is the two-radius rule, Algorithm 2 (grid and Nelder--Mead
    search over the two radii). ``all_eligible`` flies every eligible parcel to the coverage bound
    and never declines entry; it raises ``ValueError`` when the hubs cannot
    carry that load. ``maximum`` takes the largest feasible common radius
    before the same entry comparison.
    No claim of cost optimality is made for the maximum-coverage comparator.
    The cell model uses ``a_i = pi * rho * radius_i**2`` and a common cell/range
    bound. Spatially unequal loads at individual hubs require separate checks.
    """
    if policy not in {"selective", "common", "maximum", "two_fixed", "all_eligible"}:
        raise ValueError(f"Unknown coverage policy {policy!r}")
    if not math.isfinite(entry_tolerance) or entry_tolerance < 0:
        raise ValueError("entry_tolerance must be finite and nonnegative")
    m = _model(sc, mix, rho)
    if policy == "maximum":
        a, gap = np.full(2, _maximum_common(m)), None
    elif policy == "two_fixed":
        a, gap = _two_fixed_search(m, rho), None
    elif policy == "all_eligible":
        a, gap = np.full(2, m.upper), None
    else:
        a, gap = _convex_optimum(m, policy == "common")
    costs = _evaluate(m, a)
    if not costs.feasible:
        if policy == "all_eligible":
            raise ValueError("The hubs cannot carry every eligible parcel at this density")
        raise RuntimeError("Selective planning returned an infeasible candidate")
    active = bool(costs.flown_share > 1e-12
                  and (policy == "all_eligible"
                       or costs.cost_per_parcel < costs.truck_only_cost_per_parcel - entry_tolerance))
    chosen = a if active else np.zeros(2)
    radii = np.sqrt(chosen / (math.pi * rho))
    candidate_radii = np.sqrt(a / (math.pi * rho))
    return SelectiveDesign(
        policy, active, float(chosen[0]), float(chosen[1]), float(radii[0]), float(radii[1]),
        rho if active else 0., rho * sc.zone.area_km2 if active else 0., rho,
        costs.cost_per_parcel if active else costs.truck_only_cost_per_parcel,
        costs.truck_only_cost_per_parcel, costs.flown_share if active else 0.,
        costs.remaining_stop_share if active else 1., costs.site_utilization if active else 0.,
        costs.cost_per_parcel, float(a[0]), float(a[1]),
        float(candidate_radii[0]), float(candidate_radii[1]), costs.site_utilization,
        m.upper, gap, costs)


def optimize_hub_counts(sc: Scenario, mix: AddressMix, counts: Iterable[int], *,
                        policy: Policy = "selective", entry_tolerance: float = 1e-9) -> SelectiveDesign:
    """Enumerate positive integer hub counts; truck-only is always available.

    Each candidate still uses the homogeneous cell geometry, not an optimized
    finite site layout. If all candidates reject entry, preserve the candidate
    with the smallest positive-network cost for diagnostic reporting.
    """
    counts = list(counts)
    if not math.isfinite(sc.zone.area_km2) or sc.zone.area_km2 <= 0:
        raise ValueError("area must be finite and positive")
    if not counts or any(isinstance(n, bool) or not math.isfinite(n) or n <= 0
                         or int(n) != n for n in counts):
        raise ValueError("Supply at least one positive integer candidate hub count")
    candidates = []
    for n in sorted(set(counts)):
        try:
            d = optimize_fixed_density(sc, mix, n / sc.zone.area_km2, policy=policy,
                                       entry_tolerance=entry_tolerance)
        except ValueError:
            if policy != "all_eligible":
                raise
            continue
        # All-eligible flies every eligible parcel, so its cells must lie within the flight limit.
        if policy == "all_eligible" and d.coverage_upper_bound < 1 - 1e-9:
            continue
        candidates.append(d)
    if not candidates:
        raise ValueError("No candidate hub count reaches and carries every eligible parcel")
    return min(candidates, key=lambda d: (d.cost_per_parcel,
                                          d.positive_cost_per_parcel, d.candidate_hub_density))


__all__ = ["AddressMix", "DesignCosts", "SelectiveDesign", "evaluate_design",
           "optimize_fixed_density", "optimize_hub_counts"]
