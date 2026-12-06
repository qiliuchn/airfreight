"""Continuous-approximation cost models and the switching condition.

This module is the executable form of ``notes/02_model_derivation.md``.
The interior design laws are closed form. Replenishment-aware hub sizing and
the constrained switching thresholds use scalar root finding; radial policies
use a finite comparison of analytically derived coverage candidates.

Cost decomposition used throughout
----------------------------------
    truck :   C_T(delta) = A_T + B_T * (sigma*delta)^(-1/2)
    drone :   C_D(delta) = A_D + B_D * delta^(-1/3)          [hubs optimally sized]

with

    A_T = gamma_T * s_T / sigma  +  2 tau r beta_T / C_eff
    B_T = k tau beta_T
    A_D = gamma_D * s_D + p_e E_0 + hub replenishment
    B_D = 3 (c_h tau_A beta_D)^(2/3) c_H^(1/3)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Callable

from .params import Scenario

__all__ = [
    "TruckCost",
    "DroneCost",
    "SwitchResult",
    "truck_cost",
    "drone_cost",
    "optimal_hub_density",
    "hub_density_floor",
    "switching",
    "suitability_index",
    "phase_coordinates",
    "service_retention",
    "phase_frontier_rhs",
    "normalised_phase_coordinates",
    "interior_regime",
    "dense_limit_drone_cost",
    "critical_mu",
    "critical_circuity",
    "circuity_windows",
    "truck_speed_windows",
    "critical_truck_speed",
    "critical_density_window",
    "density_windows",
    "handling_parity_mu",
    "critical_consolidation",
    "dense_limit_sigma_crit",
    "dense_consolidation_windows",
    "stop_survival_bounds",
    "RadialSplit",
    "radial_split",
    "sortie_cycle_h",
    "stop_survival",
    "residual_sigma",
    "system_cost_scattered",
    "system_cost_territorial",
]


# --------------------------------------------------------------------------- #
#  Truck
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TruckCost:
    A_T: float
    """Stop service plus effective line-haul [USD/parcel]; shift limits can make it density-dependent."""
    B_T: float
    """Local-access coefficient [USD*km^-1 * km] so that local = B_T/sqrt(sigma delta)."""
    cost_per_parcel: float
    local_per_parcel: float
    stops_per_tour: float
    """Legacy field name: C_eff is parcels per tour, limited by load or shift."""
    km_per_parcel: float
    binding: str
    """'capacity' or 'duration'."""
    sigma: float
    """Effective parcels per stop actually used."""

    def as_dict(self) -> dict:
        return asdict(self)


def truck_cost(sc: Scenario, delta: float | None = None,
               sigma: float | None = None) -> TruckCost:
    """Per-parcel cost of electric-truck milk-run delivery.

    Implements eq. (3) of the derivation, including the shift-duration limit
    that replaces vehicle capacity in sparse districts.

    Parameters
    ----------
    sigma
        Force the effective parcels per stop, bypassing ``Zone.sigma``.  The
        residual truck in a mixed district has a consolidation set by stop
        *survival*, not by the density-consolidation map; routing it through
        ``Zone.sigma`` again applied the saturating transformation twice and
        handed the residual truck consolidation the stop-survival calculation
        says it does not have.
    """
    z, t, ec = sc.zone, sc.truck, sc.economy
    delta = z.demand_density if delta is None else delta
    sigma = z.sigma(delta, t.parcels_per_stop) if sigma is None else max(sigma, 1.0)
    beta_T = t.beta(ec.p_energy)
    gamma_T = t.gamma()

    # local (inter-stop) road distance per parcel
    local_km = z.circuity * z.k_local / math.sqrt(sigma * delta)

    # Doorstep work per parcel: the fixed per-stop part amortises over sigma, the
    # per-parcel part does not.  s_p = 0 recovers the classical all-per-stop model.
    doorstep_h = t.stop_time_h / sigma + t.parcel_time_h

    # how many parcels actually fit in one tour?
    time_per_parcel = local_km / t.v + doorstep_h
    usable_h = t.shift_hours - 2.0 * z.circuity * z.linehaul_km / t.v
    if usable_h <= 0:
        raise ValueError("truck round-trip line-haul exhausts the shift; "
                         "increase speed or shift length, or reduce line-haul distance")
    if time_per_parcel <= 0:
        raise ValueError("truck travel and service time per parcel must be positive")
    n_duration = usable_h / time_per_parcel
    c_eff = min(float(t.capacity), n_duration)
    binding = "capacity" if t.capacity <= n_duration else "duration"

    linehaul_km = 2.0 * z.circuity * z.linehaul_km / c_eff

    A_T = gamma_T * doorstep_h + linehaul_km * beta_T
    B_T = z.k_local * z.circuity * beta_T
    local_cost = B_T / math.sqrt(sigma * delta)

    return TruckCost(
        A_T=A_T,
        B_T=B_T,
        cost_per_parcel=A_T + local_cost,
        local_per_parcel=local_cost,
        stops_per_tour=c_eff,
        km_per_parcel=local_km + linehaul_km,
        binding=binding,
        sigma=sigma,
    )


# --------------------------------------------------------------------------- #
#  Drone
# --------------------------------------------------------------------------- #
def optimal_hub_density(sc: Scenario, delta: float | None = None) -> float:
    """Unconstrained optimum, eq. (5):  rho* = (c_h tau_A beta_D delta / c_H)^(2/3)."""
    z, d, h, ec = sc.zone, sc.drone, sc.hub, sc.economy
    delta = z.demand_density if delta is None else delta
    beta_D = d.beta(ec.p_energy)
    return (z.c_shape * z.air_circuity * beta_D * delta / h.cost_per_day) ** (2.0 / 3.0)


def hub_replenishment_cost(sc: Scenario, delta_air: float, rho: float) -> float:
    """Cost per parcel of trucking parcels from the consolidation centre to the hubs.

    The drone system's counterpart to the truck's line-haul term.  A replenishment
    vehicle carries ``C_R`` parcels from the consolidation centre at distance ``r``.
    If a hub's daily intake is smaller than ``C_R`` the trip serves several hubs
    and we add the inter-hub travel; otherwise it is pure line-haul.

        per parcel = tau * [ 2 r + (hubs_per_trip - 1) / sqrt(rho) ] * beta_T / C_R
    """
    z, t, h, ec = sc.zone, sc.truck, sc.hub, sc.economy
    C_R = max(h.replenish_parcels_per_trip, 1.0)
    beta_T = t.beta(ec.p_energy)
    intake = delta_air / rho if rho > 0 else float("inf")     # parcels per hub per day
    hubs_per_trip = max(1.0, C_R / intake) if intake > 0 else 1.0
    inter_hub_km = (hubs_per_trip - 1.0) / math.sqrt(rho) if rho > 0 else 0.0
    return z.circuity * (2.0 * z.linehaul_km + inter_hub_km) * beta_T / C_R


def stop_survival(pi: float, sigma: float, dispersion: str = "deterministic") -> float:
    r"""Probability that a truck stop still has to be visited once drones fly.

    Let ``N`` be the random number of parcels at a stop and ``e = 1 - pi`` the
    eligible share.  The truck must still call unless *every* parcel there flew,
    so in general the survival probability is set by the probability generating
    function of the stop size,

        q = 1 - E[e^N] = 1 - G_N(e).

    Only the mean ``sigma = E[N]`` is observable in the city inputs, so a
    distribution has to be assumed.  ``dispersion`` selects it:

    ``"deterministic"``
        ``q = 1 - e^sigma``.  Exactly ``G_N(e)`` when every stop holds the same
        integer number of parcels, and a smooth interpolation otherwise.  This
        is the default and the value used throughout the paper.
    ``"integer"``
        the least-dispersed *realisable* stop size with mean ``sigma``: a
        mixture of ``floor(sigma)`` and ``ceil(sigma)``.
    ``"geometric"``
        a strongly over-dispersed count (geometric on 1, 2, ... with mean
        ``sigma``), i.e. many single-parcel stops beside a few large ones.

    The choice is not arbitrary.  ``e^n`` is convex in ``n`` (``0 < e < 1``), so
    Jensen's inequality gives ``E[e^N] >= e^{E[N]}`` for *every* distribution
    with mean ``sigma``, hence

        q <= 1 - e^sigma        (independent eligibility, any stop-size law),

    with equality only when the stop size is degenerate.  The deterministic
    default is therefore the **maximum** stop survival in the independence
    family, i.e. the fewest stops removed and the smallest access saving --
    the least favourable assumption for drones.  Dispersion can only help them,
    down to the infimum ``q -> pi`` as the stop-size law spreads out.

    Thinning stops in proportion to parcels (``q = pi``) is correct only at
    ``sigma = 1``.  At ``sigma = 3.5`` and ``pi = 0.2`` the true survival is
    0.54, not 0.20, and the truck access cost released falls from 0.55 to 0.26 --
    a factor of two in exactly the high-consolidation districts the city ranking
    turns on.

    Independence of eligibility *within* a stop is a separate assumption.
    Perfectly shared eligibility gives q=pi; generic positive or negative
    pairwise correlation does not order the probability that all parcels fly.
    The guarantee above covers dispersion under independence only. See
    :func:`stop_survival_bounds`.
    """
    pi = min(max(pi, 0.0), 1.0)
    sigma = max(sigma, 1.0)
    if pi <= 0.0:
        return 0.0
    if pi >= 1.0:
        return 1.0
    if dispersion == "deterministic":
        return -math.expm1(sigma * math.log1p(-pi))
    if dispersion == "integer":
        lo = math.floor(sigma)
        f = sigma - lo
        log_e = math.log1p(-pi)
        return ((1.0 - f) * -math.expm1(lo * log_e)
                + f * -math.expm1((lo + 1) * log_e))
    if dispersion == "geometric":
        # N >= 1 geometric with mean sigma:  G(z) = z/(sigma - (sigma-1) z)
        if sigma <= 1.0:
            return pi
        return sigma * pi / (1.0 + (sigma - 1.0) * pi)
    raise ValueError(f"unknown dispersion model {dispersion!r}")


def stop_survival_bounds(pi: float, sigma: float) -> tuple[float, float]:
    r"""Range of ``q`` over every stop-size law with mean ``sigma``, eligibility independent.

    Returns ``(q_inf, q_sup)`` where

    * ``q_sup = 1 - (1-pi)^sigma`` is a Jensen upper bound, attained by the
      degenerate stop size only when ``sigma`` is an integer. For noninteger
      means the sharp integer-count supremum is the ``"integer"`` model in
      :func:`stop_survival`, which is slightly smaller;
    * ``q_inf = pi`` is the infimum, approached as the stop-size law spreads out
      (mass at ``N = 1`` plus a vanishing tail carrying the mean).

    So the default sits at the top of the admissible range: the paper's numbers
    are the pessimistic end of stop-size dispersion uncertainty under independent
    eligibility. General dependence between parcels is outside these bounds.
    """
    pi = min(max(pi, 0.0), 1.0)
    return pi, stop_survival(pi, sigma)


def residual_sigma(pi: float, sigma: float) -> float:
    """Parcels per stop for the truck that remains after drones take the rest.

    The residual truck delivers ``pi`` of the parcels but still calls at ``q`` of
    the stops, so it carries ``sigma_res = pi*sigma/q`` parcels per stop. This
    approaches one as pi tends to zero at fixed sigma; at fixed positive pi it
    grows like pi*sigma as sigma grows. Substituting this
    into the ordinary truck cost reproduces the correct released-access factor
    ``1 - sqrt(q)`` exactly.
    """
    if pi <= 0.0:
        return max(sigma, 1.0)
    q = stop_survival(pi, sigma)
    return max(pi * max(sigma, 1.0) / q, 1.0)


def sortie_cycle_h(sc: Scenario, rho: float) -> float:
    """Round-trip cycle time of one sortie at hub density ``rho`` [h]."""
    z, d = sc.zone, sc.drone
    return d.sortie_fixed_h + 2.0 * z.c_shape * z.air_circuity / (d.v * math.sqrt(rho))


def hub_density_floor(sc: Scenario, delta: float | None = None) -> tuple[float, str]:
    """Lower bound on hub density imposed by endurance and per-hub drone-hours.

    Two floors, both of which the closed-form optimum (5) must respect:

    ``range``      one-way leg must fit the battery:
                   ``rho >= (2 zeta tau_A / R)^2``.
    ``fleet``      a hub with at most ``P`` drones can complete
                   ``eta * P * H_D * omega / t_cycle(rho)`` sorties a day, and
                   ``t_cycle`` itself grows as hubs get further apart, so this
                   floor is implicit and is solved by bisection.  This limit can bind
                   when demand exceeds the delivery capacity of the fleet.
    Returns ``(rho_floor, reason)``.
    """
    z, d, h = sc.zone, sc.drone, sc.hub
    delta = z.demand_density if delta is None else delta

    rho_range = (2.0 * z.zeta_shape * z.air_circuity / d.range_km) ** 2

    # site floor: smallest rho with  delta / rho <= site_capacity(t_cycle(rho))
    # i.e. delta * t_cycle(rho) <= rho * eta * max_drones * H_D * omega.
    # Monotone (LHS falls, RHS rises in rho), so bisect.
    def slack(rho: float) -> float:
        return (rho * h.max_drones * h.open_hours * d.availability * h.target_utilisation
                - delta * sortie_cycle_h(sc, rho))

    rho_site = 0.0
    if delta > 0:
        drone_hours = (h.max_drones * h.open_hours * d.availability
                     * h.target_utilisation)
        if drone_hours <= 0:
            raise ValueError("positive drone-hours are required for drone service")
        lo, hi = 1e-9, max(1.0, delta * d.sortie_fixed_h / drone_hours)
        while slack(hi) < 0:
            hi *= 4.0
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if slack(mid) >= 0:
                hi = mid
            else:
                lo = mid
        rho_site = hi

    floors = {"range": rho_range, "site": rho_site}
    reason = max(floors, key=lambda kk: floors[kk])
    return floors[reason], reason


@dataclass(frozen=True)
class DroneCost:
    A_D: float
    B_D: float
    cost_per_parcel: float
    flight_per_parcel: float
    hub_per_parcel: float
    rho: float
    """Hub density actually used [hubs/km^2]."""
    rho_unconstrained: float
    hub_spacing_km: float
    hub_throughput: float
    """Parcels per hub per day."""
    mean_flight_km: float
    """Round-trip flight distance per parcel."""
    sortie_time_h: float
    replenish_per_parcel: float
    """Line-haul cost of stocking the hubs, included in ``A_D``."""
    constrained_by: str
    hub_cost_share: float
    """Diagnostic for the one-third rule: hub / (hub + flight)."""

    def as_dict(self) -> dict:
        return asdict(self)


def _refine_hub_density(sc: Scenario, delta: float, rho_star: float) -> float:
    """Minimise the density-dependent drone cost over ``rho``, replenishment included.

    Direct replenishment applies up to ``rho = delta / C_R``. Beyond this kink
    the objective has the form ``a / sqrt(rho) + b rho + c sqrt(rho)`` plus a
    constant, with a possibly negative ``a``. Its derivative, multiplied by
    ``2 rho**(3/2)``, is strictly increasing, so its root (or the kink itself)
    gives the global minimiser. No arbitrary search bracket is needed.
    """
    if delta <= 0 or rho_star <= 0:
        return rho_star
    z, d, h, ec = sc.zone, sc.drone, sc.hub, sc.economy
    C_R = max(h.replenish_parcels_per_trip, 1.0)
    kink = delta / C_R
    if rho_star <= kink:
        return rho_star

    flight = 2.0 * z.c_shape * z.air_circuity * d.beta(ec.p_energy)
    road = z.circuity * sc.truck.beta(ec.p_energy)

    def derivative_sign(rho: float) -> float:
        return (2.0 * h.cost_per_day * rho ** 1.5 / delta
                + road * rho / delta + road / C_R - flight)

    if derivative_sign(kink) >= 0.0:
        return kink
    lo, hi = kink, rho_star
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if derivative_sign(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def drone_cost(sc: Scenario, delta: float | None = None,
               rho: float | None = None, eligible_fraction: float | None = None) -> DroneCost:
    """Per-parcel cost of hub-based point-to-point drone delivery, eq. (4)/(6).

    Parameters
    ----------
    delta
        Demand density of the *drone-served* stream [parcels/km^2/day].
        Pass ``eligible_fraction`` instead if you want it derived from the
        zone's total density and ``pi``.
    rho
        Force a hub density; otherwise the optimum subject to floors is used.
    """
    z, d, h, ec = sc.zone, sc.drone, sc.hub, sc.economy
    delta = z.demand_density if delta is None else delta
    if eligible_fraction is not None:
        delta = delta * eligible_fraction

    beta_D = d.beta(ec.p_energy)
    gamma_D = d.gamma()

    rho_star = optimal_hub_density(sc, delta)
    rho_floor, reason = hub_density_floor(sc, delta)
    if rho is None:
        # The closed form (5) is the stationary point of the *direct*-replenishment
        # objective.  When a replenishment trip serves several hubs the inter-hub
        # term depends on rho too, and rho_star is no longer stationary; refine it
        # numerically so the cost we call "exact" really is the minimum of the
        # objective we charge, not the cost of a prescribed rule.
        rho_ref = _refine_hub_density(sc, delta, rho_star)
        rho_used = max(rho_ref, rho_floor)
        # Compare the floor with the *refined* optimum, not the closed-form one.
        # Where rho_ref < rho_floor <= rho_star the floor is genuinely active but
        # was being reported as cost-optimal, which also made interior_regime()
        # return True for a floor-bound district.
        constrained = reason if rho_floor > rho_ref else "cost-optimal"
    else:
        rho_used = rho
        constrained = "forced"

    mean_flight_km = 2.0 * z.c_shape * z.air_circuity / math.sqrt(rho_used)
    flight_cost = mean_flight_km * beta_D
    hub_cost = h.cost_per_day * rho_used / delta if delta > 0 else float("inf")

    replenish = hub_replenishment_cost(sc, delta, rho_used)
    A_D = (gamma_D * d.sortie_fixed_h + ec.p_energy * d.sortie_fixed_kwh + replenish)
    B_D = 3.0 * (z.c_shape * z.air_circuity * beta_D) ** (2.0 / 3.0) * h.cost_per_day ** (1.0 / 3.0)

    denom = flight_cost + hub_cost
    return DroneCost(
        A_D=A_D,
        B_D=B_D,
        cost_per_parcel=A_D + flight_cost + hub_cost,
        flight_per_parcel=flight_cost,
        hub_per_parcel=hub_cost,
        rho=rho_used,
        rho_unconstrained=rho_star,
        hub_spacing_km=1.0 / math.sqrt(rho_used),
        hub_throughput=delta / rho_used if rho_used > 0 else float("inf"),
        mean_flight_km=mean_flight_km,
        sortie_time_h=d.sortie_fixed_h + mean_flight_km / d.v,
        replenish_per_parcel=replenish,
        constrained_by=constrained,
        hub_cost_share=hub_cost / denom if denom > 0 else float("nan"),
    )


# --------------------------------------------------------------------------- #
#  Coexistence
# --------------------------------------------------------------------------- #
def _allocation_share(sc: Scenario, phi: float, relaxation: bool) -> float:
    """Validate a share; only an explicit relaxation may fly ineligible demand."""
    ceiling = 1.0 if relaxation else 1.0 - sc.zone.ineligible_fraction
    if not math.isfinite(phi) or phi < 0.0 or phi > ceiling:
        raise ValueError(f"drone parcel share must lie in [0, {ceiling}]")
    return phi


def system_cost_scattered(sc: Scenario, phi: float, delta: float | None = None,
                          *, relaxation: bool = False) -> float:
    """Mean system cost per parcel when drones take a *scattered* share ``phi``.

    Eq. (8).  Both modes cover the whole district, so each sees its own
    demand diluted.  This is the honest model of a drone programme operating
    inside a truck district. The default requires ``0 <= phi <= 1-pi``;
    ``relaxation=True`` allows the mathematical extension up to phi=1.
    """
    z = sc.zone
    delta = z.demand_density if delta is None else delta
    phi = _allocation_share(sc, phi, relaxation)
    tc = truck_cost(sc, delta)
    if phi <= 0.0:
        return tc.cost_per_parcel
    # A stop survives unless every parcel at it flew: q = 1 - phi^sigma. The
    # residual truck therefore keeps most of its stops while losing most of its
    # parcels, which is why its cost per remaining parcel rises so steeply.
    # Go through stop_survival() rather than inlining 1 - phi**sigma, so this
    # path and switching() share one definition of stop survival and both
    # respond to a change of stop-size law.  q_phi = 1 - G_N(phi), which is
    # stop_survival evaluated at an "ineligible share" of 1 - phi.
    q = stop_survival(1.0 - phi, tc.sigma) if phi < 1.0 else 0.0
    if q <= 0.0:
        out = 0.0
    else:
        sigma_res = max((1.0 - phi) * tc.sigma / q, 1.0)
        tc_rem = truck_cost(sc, delta * (1.0 - phi), sigma=sigma_res)
        out = (1.0 - phi) * tc_rem.cost_per_parcel
    if phi > 0:
        dc = drone_cost(sc, delta * phi)
        out += phi * dc.A_D + phi * (dc.flight_per_parcel + dc.hub_per_parcel)
    return out


def system_cost_territorial(sc: Scenario, phi: float, delta: float | None = None,
                            *, relaxation: bool = False) -> float:
    """Mean system cost per parcel when drones take a *contiguous territory*.

    Eq. (9).  Each mode keeps density ``delta`` on its own turf, so the cost is
    simply the convex combination of the two stand-alone costs. This territorial
    cost is itself a spatial relaxation when pi>0. The share is constrained to
    ``[0,1-pi]`` unless its mathematical extension is explicitly requested with
    ``relaxation=True``.
    """
    z = sc.zone
    delta = z.demand_density if delta is None else delta
    phi = _allocation_share(sc, phi, relaxation)
    ct = truck_cost(sc, delta).cost_per_parcel
    cd = drone_cost(sc, delta).cost_per_parcel
    return (1.0 - phi) * ct + phi * cd


# --------------------------------------------------------------------------- #
#  Switching condition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SwitchResult:
    introduce: bool
    S: float
    """Suitability index; introduce drones iff ``S > 1``, exactly.

    Truck cost released divided by drone cost incurred, both taken from the
    *constrained* endpoint costs, so ``S > 1`` is equivalent to ``introduce`` by
    construction. For sweeps and root-finding use ``exact_margin``.
    ``margin`` is the interior closed form and can disagree where a floor binds.
    """
    margin: float
    """Closed-form *diagnostic* margin, normalised by the truck's local access cost.

    This is the interior-optimum phase equation.  It assumes the hub density is
    at its unconstrained optimum and the residual truck is capacity-bound; where
    an endurance or site floor binds it is not the cost the model computes, and
    it can then disagree in sign with ``introduce``.  Use ``exact_margin``.
    """
    exact_margin: float
    """``(cost_truck_only - cost_with_drones) / b``.  **Authoritative.**

    Same sign convention and scale as ``margin`` but built from the constrained
    costs, so ``exact_margin > 0`` iff ``introduce``.  All critical values
    (:func:`critical_mu`, :func:`critical_circuity`,
    :func:`critical_density_window`) are roots of this.
    """
    benefit: float
    """Total truck cost released [USD/parcel] = access + handling components."""
    benefit_access: float
    """Access component, ``B_T (1 - sqrt(q)) / sqrt(sigma delta)``."""
    benefit_handling: float
    """Handling/line-haul component, ``A_T(delta) - pi A_T(pi delta)``.

    Zero-net only when the truck is capacity-bound at both densities; otherwise
    the surviving truck amortises its line-haul over fewer parcels."""
    penalty: float
    """Constrained drone cost incurred per original parcel [USD/parcel]."""
    delta_cost: float
    """Exact mixed-endpoint minus truck-only cost; negative favours that endpoint."""
    cost_truck_only: float
    cost_with_drones: float
    saving_pct: float
    truck: TruckCost
    drone: DroneCost
    H: float
    """Dimensionless handling handicap."""
    Theta: float
    """Dimensionless access-cost ratio."""
    profitable_truck_only: bool
    profitable_with_drones: bool


def switching(sc: Scenario, delta: float | None = None) -> SwitchResult:
    """Evaluate the switching condition, eq. (10)/(11), for one district."""
    z, t, ec = sc.zone, sc.truck, sc.economy
    delta = z.demand_density if delta is None else delta
    pi = z.ineligible_fraction

    tc = truck_cost(sc, delta)
    sigma = tc.sigma
    # the drone stream is only the eligible share of the demand
    dc = drone_cost(sc, delta * (1.0 - pi)) if pi < 1.0 else drone_cost(sc, delta)

    b = tc.B_T / math.sqrt(sigma * delta)          # truck local access cost
    # The truck that remains in a drone district serves only the ineligible share,
    # so its line-haul amortises over fewer parcels and A_T rises.  Evaluating
    # A_T at the full density (as the tidy closed form does) overstates the
    # benefit; it is exact only where the truck is capacity-bound.
    # The residual truck delivers pi of the parcels but still calls at q of the
    # stops, so it is a *less* consolidated operation, not a smaller copy of the
    # same one.  See stop_survival().
    q = stop_survival(pi, sigma)
    sigma_res = residual_sigma(pi, sigma)
    tc_rem = (truck_cost(sc, delta * pi, sigma=sigma_res) if pi > 0 else tc)
    benefit_access = b * (1.0 - math.sqrt(q))
    benefit_handling = tc.A_T - pi * tc_rem.A_T
    benefit = benefit_access + benefit_handling
    penalty = (1.0 - pi) * dc.A_D + dc.B_D * (1.0 - pi) ** (2.0 / 3.0) / delta ** (1.0 / 3.0)

    cost_truck_only = tc.cost_per_parcel
    # Keep pi itself here: for a small positive pi, 1-pi can round to 1 and
    # routing through system_cost_scattered would erase the residual stops.
    cost_with_drones = ((pi * tc_rem.cost_per_parcel if pi > 0.0 else 0.0)
                        + (1.0 - pi) * dc.cost_per_parcel)
    # The closed forms above assume an interior hub optimum and a capacity-bound
    # truck.  Where a floor binds they are not the cost the model actually
    # computes, so the *verdict* is taken from the full constrained comparison
    # and the closed-form margin is reported alongside it as a diagnostic.
    introduce = cost_with_drones < cost_truck_only

    H, Theta = phase_coordinates(sc, delta)
    margin = (benefit - penalty) / b
    # The authoritative statistic.  Same sign convention and normalisation as
    # `margin`, but computed from the constrained costs the model actually
    # evaluates, so it agrees with `introduce` by construction.  Every critical
    # value is a root of this, not of `margin`.
    exact_margin = (cost_truck_only - cost_with_drones) / b if b > 0 else float("nan")
    # Suitability index.  Built from the *constrained* endpoint costs, so that
    # S > 1 is equivalent to `introduce` by construction.  Defining it from the
    # closed-form benefit/penalty made it disagree with the verdict wherever a
    # floor binds, for exactly the same reason `margin` does -- and it was being
    # quoted as an if-and-only-if rule.
    released = cost_truck_only - (cost_with_drones - (1.0 - pi) * dc.cost_per_parcel)
    incurred = (1.0 - pi) * dc.cost_per_parcel
    if incurred > 0:
        S = released / incurred
    elif released > 0:
        S = float("inf")
    else:
        S = 0.0
    return SwitchResult(
        introduce=introduce,
        S=S,
        margin=margin,
        exact_margin=exact_margin,
        benefit=benefit,
        benefit_access=benefit_access,
        benefit_handling=benefit_handling,
        penalty=incurred,
        delta_cost=cost_with_drones - cost_truck_only,
        cost_truck_only=cost_truck_only,
        cost_with_drones=cost_with_drones,
        saving_pct=100.0 * (cost_truck_only - cost_with_drones) / cost_truck_only,
        truck=tc,
        drone=dc,
        H=H,
        Theta=Theta,
        profitable_truck_only=ec.revenue_per_parcel >= cost_truck_only,
        profitable_with_drones=ec.revenue_per_parcel >= cost_with_drones,
    )


def suitability_index(sc: Scenario, delta: float | None = None) -> float:
    """Shorthand for ``switching(sc, delta).S``."""
    return switching(sc, delta).S


def phase_coordinates(sc: Scenario, delta: float | None = None) -> tuple[float, float]:
    r"""Effective handling handicap ``H_eff`` and access ratio ``Theta``.

    The entry frontier in the interior regime is

        (1-pi) H + (q-pi) Psi + (1-pi)^(2/3) Theta  <  1 - sqrt(q)

    with ``H = (A_D-A_T)/b``, ``Psi = (gamma_T s_T/sigma)/b`` and
    ``b = B_T/sqrt(sigma delta)``.  That is a *plane* in three coordinates, not a
    line in two: ``Psi`` varies with density, wage, speed, circuity and energy
    price even at fixed ``(pi, sigma)``, so a two-coordinate ``(H, Theta)``
    diagram cannot be universal.  Absorbing the retained-stop term into the
    horizontal axis,

        H_eff = H + Psi (q - pi) / (1 - pi),

    restores a genuine two-coordinate frontier

        (1-pi) H_eff + (1-pi)^(2/3) Theta  <  1 - sqrt(q),

    which is what this function returns and what the phase figures draw.  Use
    :func:`service_retention` for the raw ``(q, Psi)`` pair.

    The frontier still assumes an unconstrained interior hub optimum and a
    capacity-bound residual truck; :func:`interior_regime` reports whether those
    hold, and the authoritative verdict is always ``SwitchResult.exact_margin``.
    """
    z, t = sc.zone, sc.truck
    delta = z.demand_density if delta is None else delta
    pi = z.ineligible_fraction
    if pi >= 1.0:
        return float("nan"), float("nan")
    tc = truck_cost(sc, delta)
    dc = drone_cost(sc, delta * (1.0 - pi))
    b = tc.B_T / math.sqrt(tc.sigma * delta)
    H = (dc.A_D - tc.A_T) / b
    Theta = (dc.B_D / delta ** (1.0 / 3.0)) / b
    q = stop_survival(pi, tc.sigma)
    Psi = (t.gamma() * t.stop_time_h / tc.sigma) / b
    H_eff = H + Psi * (q - pi) / (1.0 - pi) if pi < 1.0 else H
    return H_eff, Theta


def phase_frontier_rhs(sc: Scenario, delta: float | None = None) -> float:
    """Right-hand side ``1 - sqrt(q)`` of the two-coordinate frontier."""
    z = sc.zone
    delta = z.demand_density if delta is None else delta
    return 1.0 - math.sqrt(stop_survival(z.ineligible_fraction,
                                         truck_cost(sc, delta).sigma))


def normalised_phase_coordinates(sc: Scenario,
                                 delta: float | None = None) -> tuple[float, float]:
    r"""Phase coordinates rescaled so the frontier is ``x + y = 1`` for every district.

    Dividing the frontier through by its right-hand side ``1 - sqrt(q)`` gives

        X + Y < 1,   X = (1-pi) H_eff / (1-sqrt q),
                     Y = (1-pi)^(2/3) Theta / (1-sqrt q),

    so districts with *different* ``pi`` and ``sigma`` -- which have different
    frontiers in the ``(H_eff, Theta)`` plane -- can be compared on one diagram.
    ``X`` is the handling handicap as a fraction of the access saving the drone
    unlocks; ``Y`` is the drone's own access cost on the same scale.  Use this
    for cross-city plots; use :func:`phase_coordinates` within a single
    ``(pi, sigma)`` slice, where the untransformed axes keep their cost units.
    """
    z = sc.zone
    delta = z.demand_density if delta is None else delta
    pi = z.ineligible_fraction
    H_eff, Theta = phase_coordinates(sc, delta)
    rhs = phase_frontier_rhs(sc, delta)
    if rhs <= 0:
        return float("nan"), float("nan")
    return (1.0 - pi) * H_eff / rhs, (1.0 - pi) ** (2.0 / 3.0) * Theta / rhs


def interior_regime(sc: Scenario, delta: float | None = None) -> bool:
    """Do the assumptions behind the closed-form frontier actually hold here?

    True iff *all* the assumptions behind the closed forms hold:

    * the drone hub density is at its unconstrained cost optimum (no endurance
      or site floor binding);
    * replenishment is on the **direct** branch, so that ``A_D`` does not vary
      with ``rho`` or ``phi`` and the ``B_D delta^(-1/3)`` term is exact.  Since
      the hub density is now refined numerically, ``constrained_by ==
      "cost-optimal"`` no longer implies this and must be checked separately;
    * both the full and residual trucks are capacity- rather than
      duration-bound.

    Points failing any of these must not be read off the phase diagram as an
    exact decision test.
    """
    z = sc.zone
    delta = z.demand_density if delta is None else delta
    pi = z.ineligible_fraction
    dc = drone_cost(sc, delta * (1.0 - pi))
    if dc.constrained_by != "cost-optimal":
        return False
    if dc.hub_throughput < sc.hub.replenish_parcels_per_trip:
        return False                       # inter-hub replenishment is active
    tc = truck_cost(sc, delta)
    if tc.binding != "capacity":
        return False
    if pi > 0:
        rem = truck_cost(sc, delta * pi,
                         sigma=residual_sigma(pi, tc.sigma))
        if rem.binding != "capacity":
            return False
    return True


def service_retention(sc: Scenario, delta: float | None = None) -> tuple[float, float]:
    """Stop survival ``q`` and normalised stop-service cost ``Psi``.

    ``Psi = (gamma_T s_T / sigma) / b`` is the truck's doorstep service cost per
    parcel measured in units of its local access cost.  Together with
    :func:`phase_coordinates` it completes the entry frontier; see there.
    """
    z, t = sc.zone, sc.truck
    delta = z.demand_density if delta is None else delta
    tc = truck_cost(sc, delta)
    b = tc.B_T / math.sqrt(tc.sigma * delta)
    q = stop_survival(z.ineligible_fraction, tc.sigma)
    # Only the fixed per-stop component scales with stop survival; per-parcel
    # work leaves with the parcels and is already inside A_T.
    Psi = (t.gamma() * t.stop_time_h / tc.sigma) / b
    return q, Psi


# --------------------------------------------------------------------------- #
#  Critical values (invert the switching condition)
# --------------------------------------------------------------------------- #
def _bisect(f: Callable[[float], float], lo: float, hi: float,
            tol: float = 1e-9, iters: int = 200) -> float | None:
    """Bisect for a sign change of ``f`` on ``[lo, hi]``; ``None`` if none exists."""
    flo, fhi = f(lo), f(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo * fhi > 0:
        return None
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if abs(hi - lo) < tol:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def critical_mu(sc: Scenario, delta: float | None = None,
                lo: float = 1.0, hi: float = 500.0) -> float | None:
    """Smallest span of control ``mu`` at which drones should be introduced.

    Root of the *exact constrained* cost difference, so the returned value is
    always the span of control at which ``switching().introduce`` flips.  Rooting
    the closed-form ``margin`` instead disagreed wherever a hub floor binds.

    Returns ``lo`` if the district is already in the drone regime there, and
    ``None`` if it never switches below ``hi``.
    """
    if sc.zone.ineligible_fraction >= 1.0:
        return None

    def f(mu: float) -> float:
        return -switching(sc.vary(drone__span_of_control=mu), delta).exact_margin

    if f(lo) <= 0:
        return lo
    return _bisect(f, lo, hi)


def _profitable_intervals(f: Callable[[float], float], lo: float, hi: float,
                          n: int = 600, log: bool = False,
                          breakpoints: tuple[float, ...] = ()) -> list[tuple[float, float]]:
    """Numerically locate intervals of ``[lo, hi]`` on which ``f > 0``.

    The exact constrained margin is *not* monotone in circuity or truck speed:
    raising circuity lifts the truck's last-mile cost but also the cost of the
    truck that replenishes the drone hubs, and either vehicle can switch between
    its capacity- and duration-bound branches.  A single endpoint bisection
    therefore returns ``None`` whenever the two endpoints share a sign, even when
    a profitable interval sits between them. Add known regime boundaries to the
    scan, then refine crossings. Unlike a bare regular grid this detects narrow
    islands around those boundaries. Smooth islands smaller than the sampling
    resolution can still be missed; this is not an exhaustive root certificate.
    """
    if hi <= lo:
        return []
    if n < 2:
        raise ValueError("interval scans require at least two samples")
    if log:
        xs = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
    else:
        xs = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    xs = sorted(set(xs + [x for x in breakpoints if lo < x < hi]))
    vals = [f(x) for x in xs]
    out: list[tuple[float, float]] = []
    start = xs[0] if vals[0] > 0 else None
    for i in range(1, len(xs)):
        if vals[i] > 0 and vals[i - 1] <= 0:
            root = _bisect(lambda x: -f(x), xs[i - 1], xs[i])
            start = root if root is not None else xs[i]
        elif vals[i] <= 0 and vals[i - 1] > 0 and start is not None:
            root = _bisect(f, xs[i - 1], xs[i])
            end = root if root is not None else xs[i - 1]
            out.append((start, end))
            start = None
    if start is not None:
        out.append((start, xs[-1]))
    return out


def _truck_branch_boundaries(sc: Scenario, delta: float | None,
                             variable: str) -> tuple[float, ...]:
    """Exact capacity/shift transition values for the full and residual trucks."""
    z, t = sc.zone, sc.truck
    delta = z.demand_density if delta is None else delta
    sigma = z.sigma(delta, t.parcels_per_stop)
    streams = [(delta, sigma)]
    if 0.0 < z.ineligible_fraction < 1.0:
        streams.append((delta * z.ineligible_fraction,
                        residual_sigma(z.ineligible_fraction, sigma)))
    values = []
    for density, sig in streams:
        service = t.stop_time_h / sig + t.parcel_time_h
        remaining = t.shift_hours - t.capacity * service
        if remaining <= 0.0:
            continue
        travel = 2.0 * z.linehaul_km + t.capacity * z.k_local / math.sqrt(sig * density)
        if variable == "circuity" and travel > 0.0:
            values.append(t.v * remaining / travel)
        elif variable == "speed":
            values.append(z.circuity * travel / remaining)
    return tuple(values)


def critical_circuity(sc: Scenario, delta: float | None = None,
                      lo: float = 1.0, hi: float = 6.0) -> float | None:
    """Lowest road circuity ``tau`` at which drones should be introduced.

    Returns the left edge of the first profitable interval, or ``None`` if there
    is none in ``[lo, hi]``.  **The decision is not monotone in ``tau``** --- see
    :func:`circuity_windows` for the full picture and use that when the answer
    matters.  This scalar is retained for plotting and for the common case of a
    single crossing.
    """
    w = circuity_windows(sc, delta, lo, hi)
    return w[0][0] if w else None


def circuity_windows(sc: Scenario, delta: float | None = None,
                     lo: float = 1.0, hi: float = 6.0) -> list[tuple[float, float]]:
    """Numerically detected profitable circuity intervals in the truck-shift domain.

    Excludes circuity at which the round-trip stem alone consumes the shift;
    the two delivery architectures cannot be compared using this truck model
    beyond that physical domain.
    """
    if sc.zone.linehaul_km > 0:
        limit = sc.truck.shift_hours * sc.truck.v / (2.0 * sc.zone.linehaul_km)
        hi = min(hi, limit * (1.0 - 1e-10))
    if hi <= lo:
        return []
    return _profitable_intervals(
        lambda tau: switching(sc.vary(zone__circuity=tau), delta).exact_margin, lo, hi,
        breakpoints=_truck_branch_boundaries(sc, delta, "circuity"))


def critical_truck_speed(sc: Scenario, delta: float | None = None,
                         lo: float = 3.0, hi: float = 60.0) -> float | None:
    """Highest truck speed ``v_T`` at which drones should still be introduced.

    The fourth planner-facing inversion: congestion enters the model only through
    ``v_T``, so :mod:`experiments.exp7_sumo_congestion` measures ``v_T`` from SUMO
    and this converts it into a verdict.

    Returns the right edge of the last profitable interval, or ``None``.  **The
    decision is not monotone in ``v_T``**: slowing the truck also slows the
    vehicle that replenishes the drone hubs, so "below which" is not generally
    true.  Use :func:`truck_speed_windows` when the answer matters.
    """
    w = truck_speed_windows(sc, delta, lo, hi)
    return w[-1][1] if w else None


def truck_speed_windows(sc: Scenario, delta: float | None = None,
                        lo: float = 3.0, hi: float = 60.0) -> list[tuple[float, float]]:
    """Numerically detected profitable speed intervals in the truck-shift domain."""
    limit = 2.0 * sc.zone.circuity * sc.zone.linehaul_km / sc.truck.shift_hours
    lo = max(lo, limit * (1.0 + 1e-10))
    if hi <= lo:
        return []
    return _profitable_intervals(
        lambda v: switching(sc.vary(truck__v=v), delta).exact_margin, lo, hi,
        breakpoints=_truck_branch_boundaries(sc, delta, "speed"))


@dataclass(frozen=True)
class RadialSplit:
    """Optimal drone service radius around each hub, and the resulting split."""

    radius_km: float
    """ell*: serve by drone iff the customer is within this distance of a hub."""
    phi: float
    """Fraction of all parcels that ends up flying."""
    coverage: float
    """Fraction of the hub cell's area inside the service radius (capped at 1)."""
    cost_per_parcel: float
    cost_truck_only: float
    saving_pct: float
    rho: float
    binding: str
    """Which constraint is active at the optimum.

    ``'full-cell'``    the disc covers the whole hub cell;
    ``'pad-limited'``  legacy code: full coverage exceeds drone-fleet capacity;
    ``'range-limited'`` full coverage at the chosen density exceeds endurance;
    ``'interior'``     both constraints slack -- a genuine interior ring;
    ``'none'``         no positive coverage beats truck-only.
    """


def _radial_cost_at(sc: Scenario, delta: float, rho: float,
                    ell: float | None, sigma0: float,
                    why: bool = False):
    """System cost of the radial policy at one ``(rho, ell)``; ``None`` if infeasible.

    ``ell=None`` means the full cell, i.e. the equal-area disc of radius
    ``1/sqrt(pi rho)``. Sharing one routine between the candidate comparison and
    independent design checks makes them comparable: evaluating the boundary with
    a different mean-distance constant is what produced spurious near-full
    "interior" optima.
    """
    z, t, ec = sc.zone, sc.truck, sc.economy
    beta_D = sc.drone.beta(ec.p_energy)
    e = 1.0 - z.ineligible_fraction
    cell_r = 1.0 / math.sqrt(math.pi * rho)
    if ell is None:
        ell, cov = cell_r, 1.0
    else:
        cov = min(rho * math.pi * ell * ell, 1.0)
    if ell > (sc.drone.range_km / (2.0 * z.air_circuity)) * (1.0 + 1e-12):
        return (None, "range") if why else None       # leg exceeds the battery
    phi = e * cov
    if phi <= 0.0:
        return (None, "empty") if why else None
    mean_leg = (2.0 / 3.0) * ell
    t_cycle = sc.drone.sortie_fixed_h + 2.0 * z.air_circuity * mean_leg / sc.drone.v
    drone_hours = (rho * sc.hub.max_drones * sc.hub.open_hours
                 * sc.drone.availability * sc.hub.target_utilisation)
    if phi * delta * t_cycle > drone_hours * (1.0 + 1e-12):
        return (None, "pads") if why else None        # legacy reason code: fleet cannot complete this workload
    # The residual stops have different densities inside and outside the
    # covered discs. Integrate the local BHH length over these two regions;
    # applying sqrt to the district-average survival would erase the zoning.
    q_eligible = stop_survival(z.ineligible_fraction, sigma0)
    q = (1.0 - cov) + cov * q_eligible
    remaining = (1.0 - cov) + cov * z.ineligible_fraction
    access_factor = (1.0 - cov) + cov * math.sqrt(q_eligible)
    local_km = z.circuity * z.k_local / math.sqrt(sigma0 * delta)
    service = t.stop_time_h * q / sigma0 + t.parcel_time_h * remaining
    stem_km = 2.0 * z.circuity * z.linehaul_km
    usable_h = t.shift_hours - stem_km / t.v
    if usable_h <= 0.0:
        raise ValueError("truck round-trip line-haul exhausts the shift")
    beta_T = t.beta(ec.p_energy)
    linehaul = max(beta_T * stem_km * remaining / t.capacity,
                   beta_T * stem_km / usable_h
                   * (service + local_km * access_factor / t.v))
    c_ground = (t.gamma() * service + beta_T * local_km * access_factor
                + linehaul)
    A_D = (sc.drone.gamma() * sc.drone.sortie_fixed_h
           + ec.p_energy * sc.drone.sortie_fixed_kwh
           + hub_replenishment_cost(sc, phi * delta, rho))
    c_air = A_D + 2.0 * z.air_circuity * beta_D * mean_leg + sc.hub.cost_per_day * rho / (phi * delta)
    cost = phi * c_air + c_ground
    return (cost, "ok") if why else cost


def radial_split(sc: Scenario, delta: float | None = None,
                 n_rho: int = 90, n_ell: int = 220) -> RadialSplit:
    r"""Minimise the equal-area-disc radial policy by a finite candidate comparison.

    Eligibility is independent within an address, while the coverage event is
    shared by all its parcels. At covered-area share ``a``, the flown share is
    ``a*(1-pi)``. Residual stop density is piecewise uniform: it equals its
    original value outside the discs and ``q_e=1-(1-pi)^sigma`` times that value
    inside. Integrating the local BHH length gives ``1-a+a*sqrt(q_e)``. The
    approximation neglects cell interfaces and needs enough stops in each zone.

    For fixed ``a``, changing the drone shape constants to the served disc's
    mean/max radius and passing demand ``a*(1-pi)*delta`` to ``drone_cost``
    exactly solves hub sizing, including replenishment and the two floors.

    At least one optimum occurs among ``a=0``, ``a=1`` and an interior truck
    capacity/duration transition; other tied coverage shares can also be optimal.
    Ground cost is the maximum of two affine functions of a.
    Write ``z=rho/a``: the drone feasible set in z is independent of a and each
    fixed-z cost has the concave form ``a*K(z)+sqrt(a)*I(z)``, with I>=0.
    Minimising over z preserves concavity on each truck branch, so its minimum
    occurs at a branch endpoint. This is exact for this continuous spatial
    approximation, not a statement about every discrete spatial allocation.

    ``n_rho`` and ``n_ell`` remain accepted for call compatibility; the candidate
    method does not use a grid or depend on those values.
    """
    z, t = sc.zone, sc.truck
    delta = z.demand_density if delta is None else delta
    full_truck = truck_cost(sc, delta)
    c_truck_only, sigma0 = full_truck.cost_per_parcel, full_truck.sigma
    pi = z.ineligible_fraction
    if pi >= 1.0:
        return RadialSplit(0.0, 0.0, 0.0, c_truck_only, c_truck_only, 0.0, 0.0, "none")
    e = 1.0 - pi
    q_e = stop_survival(pi, sigma0)
    g = 1.0 - q_e
    local0 = z.circuity * z.k_local / math.sqrt(sigma0 * delta)
    usable = t.shift_hours - 2.0 * z.circuity * z.linehaul_km / t.v
    time0 = t.stop_time_h / sigma0 + t.parcel_time_h + local0 / t.v
    time_released = (t.stop_time_h * g / sigma0 + t.parcel_time_h * e
                     + local0 * (1.0 - math.sqrt(q_e)) / t.v)
    denominator = t.capacity * time_released - usable * e
    candidates = [1.0]
    if denominator != 0.0:
        crossing = (t.capacity * time0 - usable) / denominator
        if 0.0 < crossing < 1.0:
            candidates.append(crossing)

    best = RadialSplit(0.0, 0.0, 0.0, c_truck_only, c_truck_only, 0.0, 0.0, "none")
    for coverage in candidates:
        disc = sc.vary(zone__c_shape=(2.0 / (3.0 * math.sqrt(math.pi))) * math.sqrt(coverage),
                       zone__zeta_shape=math.sqrt(coverage / math.pi))
        dc = drone_cost(disc, delta * coverage * e)
        radius = math.sqrt(coverage / (math.pi * dc.rho))
        cost = _radial_cost_at(sc, delta, dc.rho,
                               None if coverage == 1.0 else radius, sigma0)
        if cost is None or cost >= best.cost_per_parcel - 1e-12:
            continue
        if coverage == 1.0:
            binding = "full-cell"
        else:
            _, reason = _radial_cost_at(sc, delta, dc.rho, None, sigma0, why=True)
            binding = {"pads": "pad-limited", "range": "range-limited"}.get(reason, "interior")
        best = RadialSplit(radius, coverage * e, coverage, cost, c_truck_only,
                           100.0 * (c_truck_only - cost) / c_truck_only,
                           dc.rho, binding)
    return best


def handling_parity_mu(sc: Scenario) -> float | None:
    """Span of control at which a drone sortie costs the same as a doorstep visit.

    This compares only the truck's handling component with the drone's fixed
    time component; it is not a full-system dense-limit entry test:

        gamma_T s_T / sigma   vs   (s_D / omega) (w_D / mu + c_D_cap)

    Solving for mu gives the handling-parity span of control. Returns
    ``None`` when no finite mu suffices, i.e. when the drone loses on handling
    even with free supervision (see :func:`critical_consolidation`).
    """
    t, d, z = sc.truck, sc.drone, sc.zone
    sigma = z.sigma(z.demand_density, t.parcels_per_stop)
    doorstep = t.gamma() * (t.stop_time_h / sigma + t.parcel_time_h)
    denom = doorstep * d.availability / d.sortie_fixed_h - d.capital_per_h
    if denom <= 0:
        return None
    return d.operator_wage / denom


def critical_consolidation(sc: Scenario) -> float:
    """Parcels per stop at which a doorstep visit costs a drone's airframe capital.

        sigma_crit = gamma_T s_T omega / (c_D_cap s_D)

    Above this, a courier's marginal doorstep visit is cheaper than a drone's
    *airframe capital alone*, before any supervision cost.  This is the sense in
    which the parcel locker, not the van, is the drone's real competitor.

    **Scope.**  This compares two isolated doorstep-handling components.  It is
    *not* the dense limit of the full system: line-haul, drone replenishment,
    fixed sortie energy and the hub site-capacity floor all survive
    ``delta -> infinity``, and stop survival makes the handling comparison
    ``(1-q) gamma_T s_T / sigma`` against ``(1-pi) c_D_cap s_D / omega`` rather
    than a pure-mode comparison.  Use :func:`dense_limit_sigma_crit` for the
    threshold of the model as actually implemented.
    """
    t, d = sc.truck, sc.drone
    # gamma_T (s_0/sigma + s_p) = c_cap_D s_D / omega  solved for sigma.
    drone_overhead = d.capital_per_h * d.sortie_fixed_h / d.availability
    residual = drone_overhead / t.gamma() - t.parcel_time_h
    if residual <= 0:
        # per-parcel courier work alone already costs more than a drone sortie's
        # airframe: no finite consolidation makes the truck the cheaper handler
        return float("inf")
    return t.stop_time_h / residual


def dense_limit_drone_cost(sc: Scenario) -> float:
    r"""Per-parcel drone cost surviving ``delta -> infinity`` with free supervision.

        D_inf = c_D_cap s_D / omega            airframe capital per sortie
              + p_e E_0                        fixed sortie energy
              + 2 tau r beta_T / C_R           hub replenishment line-haul
              + c_H s_D / (P H_D omega)        hub charge under the site floor

    Every term is a genuine limit, not a small remainder.  The last one is the
    subtle one: as density grows the site-capacity floor forces
    ``rho_site -> delta_air s_D / (P H_D omega)``, so hub cost per parcel tends
    to a constant rather than to zero.  Flight and access costs do vanish.
    """
    z, t, d, h, ec = sc.zone, sc.truck, sc.drone, sc.hub, sc.economy
    beta_T = t.beta(ec.p_energy)
    return (d.capital_per_h * d.sortie_fixed_h / d.availability
            + ec.p_energy * d.sortie_fixed_kwh
            + 2.0 * z.circuity * z.linehaul_km * beta_T
            / max(h.replenish_parcels_per_trip, 1.0)
            + h.cost_per_day * d.sortie_fixed_h
            / (h.max_drones * h.open_hours * d.availability * h.target_utilisation))


def _dense_consolidation_gap(sc: Scenario, sigma: float) -> float:
    """Exact truck-only minus mixed cost as density and supervision tend to infinity."""
    pi = sc.zone.ineligible_fraction
    full = truck_cost(sc, math.inf, sigma=sigma).cost_per_parcel
    residual = (pi * truck_cost(sc, math.inf,
                               sigma=residual_sigma(pi, sigma)).cost_per_parcel
                if pi > 0.0 else 0.0)
    return full - residual - (1.0 - pi) * dense_limit_drone_cost(sc)


def dense_consolidation_windows(sc: Scenario, lo: float = 1.0,
                                hi: float = 12.0,
                                n: int = 600) -> list[tuple[float, float]]:
    r"""Numerically detected consolidation intervals with a positive dense-limit saving.

    :func:`critical_consolidation` drops every term that does not involve
    doorstep handling.  Taking ``delta -> infinity`` and ``mu -> infinity``
    properly, access costs vanish but line-haul, replenishment, fixed energy and
    the site-floor hub charge do not, so the asymptotic cost difference is

        C_T - C_mixed  ->  (1-q) h_T + (1-pi) L_T - (1-pi) D_inf,

    with ``h_T = gamma_T s_T / sigma``, ``L_T = 2 tau r beta_T / C`` and
    ``D_inf`` from :func:`dense_limit_drone_cost` when both trucks remain
    capacity-bound. Each truck is evaluated on its own infinite-density
    capacity/duration branch. Savings need not decrease with consolidation:
    two crossings and disconnected profitable intervals are possible.

    Exact full/residual truck branch transitions are added to the scan. The
    result is numerical, with the resolution limitations of
    :func:`_profitable_intervals`, rather than an exhaustive root certificate.
    """
    z, t = sc.zone, sc.truck
    pi = z.ineligible_fraction
    if pi >= 1.0 or hi <= lo:
        return []
    usable = t.shift_hours - 2.0 * z.circuity * z.linehaul_km / t.v
    boundaries = []
    remaining = usable - t.capacity * t.parcel_time_h
    if remaining > 0.0:
        boundaries.append(t.capacity * t.stop_time_h / remaining)
    if pi > 0.0:
        residual_transition = _bisect(
            lambda sigma: (t.capacity * (t.stop_time_h / residual_sigma(pi, sigma)
                                        + t.parcel_time_h) - usable), lo, hi)
        if residual_transition is not None:
            boundaries.append(residual_transition)
    return _profitable_intervals(lambda sigma: _dense_consolidation_gap(sc, sigma),
                                 lo, hi, n=n, breakpoints=tuple(boundaries))


def dense_limit_sigma_crit(sc: Scenario, lo: float = 1.0,
                           hi: float = 12.0) -> float | None:
    r"""First dense-limit consolidation crossing in ``[lo, hi]``, if any.

    This scalar is retained for the common single-crossing case. It does not
    assert that higher consolidation always excludes drones. Use
    :func:`dense_consolidation_windows` for all numerically detected intervals.

    Evaluating the finite model at a large but finite ``delta`` does **not**
    give this number: the proxy approaches the limit from below (2.055 at
    ``delta = 2e4``, 2.134 at ``2e5``, 2.162 at ``2e6``, 2.175 at ``1e12``), so a
    finite proxy that happens to land near the handling-only 2.141 is a
    coincidence of where it was truncated, not a verification.
    """
    if sc.zone.ineligible_fraction >= 1.0:
        return None
    if _dense_consolidation_gap(sc, lo) == 0.0:
        return lo
    windows = dense_consolidation_windows(sc, lo, hi)
    if not windows:
        return None
    left, right = windows[0]
    if left > lo:
        return left
    return right if right < hi else None


def critical_density_window(sc: Scenario, lo: float = 0.05, hi: float = 1e5,
                            n: int = 4000) -> tuple[float | None, float | None]:
    """The density band ``[delta_-, delta_+]`` in which drones should be introduced.

    Returns the **outer hull** ``(delta_-, delta_+)`` of the profitable region,
    with ``None`` where profitability extends to the search bound.

    .. warning::
       Profitability need not be a single connected band, and this function
       cannot express a gap: it reports only the first and last crossing, so two
       disjoint bands are returned as one interval spanning the unprofitable
       region between them.  Use :func:`density_windows`, which returns every
       connected band, whenever the answer matters.  ``(None, None)`` is also
       overloaded: it means "no profitable density" only when
       :func:`density_windows` is empty.
    """
    bands = density_windows(sc, lo, hi, n)
    if not bands:
        return None, None
    d_lo = None if bands[0][0] <= lo * (1 + 1e-9) else bands[0][0]
    d_hi = None if bands[-1][1] >= hi * (1 - 1e-9) else bands[-1][1]
    return d_lo, d_hi


def density_windows(sc: Scenario, lo: float = 0.05, hi: float = 1e5,
                    n: int = 4000) -> list[tuple[float, float]]:
    """Numerically detected demand-density bands on which drones reduce system cost.

    The suitability region is genuinely non-monotone -- range-limited hubs make
    very sparse districts unprofitable, handling and site-floor costs govern
    the dense limit, and branch changes in between can split the region into
    *several* bands.  Scans logarithmically over ``[lo, hi]`` and refines every
    sign change of the exact constrained cost difference. Smooth profitable
    islands narrower than the sampling resolution may be missed.
    """
    return _profitable_intervals(
        lambda d: switching(sc, d).exact_margin, lo, hi, n=n, log=True)
