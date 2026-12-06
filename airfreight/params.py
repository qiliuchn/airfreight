"""Parameter containers for ``airfreight``.

Unit conventions (kept rigorously throughout the package)
---------------------------------------------------------
* distance ....... km
* time ........... h  (vehicle rates), day (hub rates, demand)
* money .......... USD
* energy ......... kWh
* demand density . parcels per km^2 per day
* hub density .... hubs per km^2

The two composite rates that drive every result are

    gamma  [USD/h]   hourly cost of one delivery unit *in service*
    beta   [USD/km]  cost per kilometre travelled  =  gamma / v + p_e * e

See ``notes/02_model_derivation.md`` for the derivation and
``notes/05_parameters.md`` for the provenance of every default value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "TruckSpec",
    "DroneSpec",
    "HubSpec",
    "Economy",
    "Zone",
    "Scenario",
    "DEFAULT_SCENARIO",
]


# --------------------------------------------------------------------------- #
#  Vehicles
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TruckSpec:
    """Battery-electric parcel van operating a milk-run (multi-stop) tour."""

    name: str = "e-van (Ford E-Transit class)"

    # --- kinematics -------------------------------------------------------
    v_free: float = 32.0
    """Free-flow effective door-to-door speed [km/h] (already net of turns/lights)."""
    v: float = 20.0
    """Effective speed actually used [km/h]; overwritten by congestion model."""

    # --- capacity / duty --------------------------------------------------
    capacity: int = 150
    """Parcels carried per tour."""
    shift_hours: float = 9.0
    """Length of the driver shift H [h]."""
    stop_time_h: float = 0.025
    """Service time per *stop* s_T [h] (90 s: park, walk, hand over).

    This is the **fixed** part of doorstep work, incurred once per address
    regardless of how many parcels are dropped there.
    """
    parcel_time_h: float = 0.0
    """Incremental service time per *parcel* s_p [h], on top of ``stop_time_h``.

    Scanning, locating in the van, unloading and handing over each additional
    parcel at an address that is already being visited.  Unlike ``stop_time_h``
    this does **not** amortise over consolidation, so it puts a floor under the
    truck's per-parcel handling cost and is decisive for
    :func:`~airfreight.ca.critical_consolidation`.

    The default of zero reproduces the classical assumption -- all doorstep work
    is per-stop -- and is what the headline thresholds assume.  It is almost
    certainly an underestimate of reality and favours trucks: any positive
    ``s_p`` raises truck cost and widens the conditions in which drones enter.
    With the default rates a drone sortie's airframe overhead is worth 42 s of
    courier time, so at ``s_p`` above that the truck's per-parcel floor alone
    exceeds the drone's and no finite consolidation threshold exists.  Sweep it
    rather than trusting the point value; see ``exp5``.
    """
    parcels_per_stop: float = 1.2
    """Address consolidation sigma: parcels delivered per stop."""

    # --- cost -------------------------------------------------------------
    wage: float = 28.0
    """Driver wage incl. on-costs w_T [USD/h]."""
    capital_per_h: float = 6.0
    """Amortised vehicle capital + maintenance + insurance [USD/h]."""
    energy_per_km: float = 0.40
    """Traction energy e_T [kWh/km]."""

    # --- physical (for the SUMO / energy model) ---------------------------
    mass_kg: float = 3500.0
    frontal_area_m2: float = 4.5
    c_drag: float = 0.55
    c_roll: float = 0.010
    eta_drivetrain: float = 0.73
    """Tank-to-wheel efficiency (0.9 engine x 0.9 transmission x 0.9 charging)."""

    def gamma(self) -> float:
        """Hourly cost of one truck+driver unit in service [USD/h]."""
        return self.wage + self.capital_per_h

    def beta(self, p_energy: float) -> float:
        """Cost per kilometre [USD/km]."""
        return self.gamma() / self.v + p_energy * self.energy_per_km


@dataclass(frozen=True)
class DroneSpec:
    """Multirotor delivery drone flying one parcel per out-and-back sortie."""

    name: str = "multirotor, 2.5 kg payload"

    # --- kinematics -------------------------------------------------------
    v_free: float = 60.0
    """Free-flow cruise ground speed [km/h]."""
    v: float = 60.0
    """Effective cruise ground speed [km/h]; specified externally.

    Airspace conflicts and capacity are not simulated. Wind affects the energy
    calculation separately and does not change this prescribed ground speed.
    """
    cruise_alt_m: float = 120.0

    # --- capability -------------------------------------------------------
    payload_kg: float = 2.5
    """Payload limit \\bar m [kg] — sets the ineligible fraction pi."""
    range_km: float = 24.0
    """Round-trip range R [km] on one battery."""
    availability: float = 0.85
    """omega (alpha in the manuscript): fraction of the window available for service.

    A fixed allowance for weather and downtime, not a model of facility queues.
    """

    # --- duty cycle -------------------------------------------------------
    sortie_fixed_h: float = 0.075
    """s_D [h]: load + climb + descend + drop/hover + battery swap (~270 s)."""
    sortie_fixed_kwh: float = 0.059
    """E_0 [kWh]: climb, hover and descend energy, independent of range.

    Calibrated against ``energy.calibrate_energy_per_km`` for this airframe."""

    # --- cost -------------------------------------------------------------
    operator_wage: float = 30.0
    """w_D [USD/h] loaded cost of one remote operator."""
    span_of_control: float = 1.0
    """mu: drones supervised per operator. The key technology hyperparameter."""
    capital_per_h: float = 4.5
    """Amortised airframe, batteries, losses, and dedicated support equipment [USD/h].

    Dedicated storage/charging equipment is allocated per drone and accounted
    here; shared site infrastructure belongs in ``HubSpec.cost_per_day``.
    This accounting does not reserve a shared landing pad during a flight.
    """
    energy_per_km: float = 0.024
    """Cruise energy e_D [kWh/km] at nominal payload.

    Calibrated from the physical model in ``energy.py`` (24 Wh/km for this
    airframe class). Sensitivity depends on the electricity price, supervision
    rate and energy coefficient; the baseline energy share does not bound it
    under arbitrary operating conditions. See ``experiments/exp1_theory_curves.py``.
    """
    energy_payload_slope: float = 0.004
    """Extra kWh/km per kg of payload carried (outbound leg only)."""

    # --- physical (Kirschstein-style momentum-theory model) ---------------
    tare_kg: float = 7.0
    rotor_radius_m: float = 0.25
    n_rotors: int = 4
    figure_of_merit: float = 0.70
    """Rotor FM: ratio of ideal momentum-theory power to actual induced power."""
    frontal_area_m2: float = 0.10
    c_drag: float = 1.00
    power_avionics_w: float = 60.0
    eta_charge: float = 0.90

    @property
    def rotor_disc_area_m2(self) -> float:
        """Total swept disc area of all rotors [m^2]."""
        return self.n_rotors * math.pi * self.rotor_radius_m**2

    @property
    def disc_loading_kg_m2(self) -> float:
        """Maximum-take-off disc loading — the sanity check on rotor sizing."""
        return (self.tare_kg + self.payload_kg) / self.rotor_disc_area_m2

    def gamma(self) -> float:
        """Hourly cost of one drone in service [USD/h], incl. its share of an operator."""
        return (self.operator_wage / self.span_of_control + self.capital_per_h) / self.availability

    def beta(self, p_energy: float) -> float:
        """Cost per kilometre flown [USD/km]."""
        return self.gamma() / self.v + p_energy * self.energy_per_km

    def with_mu(self, mu: float) -> "DroneSpec":
        """Return a copy with a different span of control."""
        return replace(self, span_of_control=mu)


@dataclass(frozen=True)
class HubSpec:
    """A drone hub (micro-fulfilment site / vertiport).

    Cost accounting note (this matters, and getting it wrong distorts the
    hub-density law): ``cost_per_day`` is the cost of *having a site* — lease,
    sortation equipment, connection, fixed local staffing — and is independent
    of how many drones are based there. Dedicated aircraft support equipment
    scales with the fleet and belongs in ``DroneSpec.capital_per_h``.
    ``max_drones`` bounds the number of drones that may be based at the hub,
    for example because of fleet allocation or storage/servicing capacity.
    It is an upper limit, not the number of aircraft actually deployed.

    Shared takeoff/landing and ground-handling facilities are assumed to have
    sufficient throughput for that fleet. Their queues and airspace congestion
    are outside the model. ``max_pads`` is the legacy storage/configuration name
    for the fleet limit; it does not count shared takeoff/landing pads.
    """

    name: str = "urban rooftop micro-hub"
    cost_per_day: float = 150.0
    """c_H [USD/day]: site lease + sortation + connection + fixed staffing."""
    max_pads: int = 12
    """Legacy name for P, the maximum number of drones based at each hub."""
    replenish_parcels_per_trip: float = 600.0
    """Parcels delivered per line-haul replenishment trip from the consolidation centre.

    The default 600 parcels assumes greater bulk-loading productivity than the
    150-parcel delivery van, while pricing both with the same per-kilometre rate.
    This is an uncalibrated productivity assumption, not an identical-vehicle
    comparison; capacity and replenishment vehicle cost require joint sensitivity.
    This is the drone system's analogue of the truck's line-haul term: parcels do
    not appear at a hub by magic, and omitting the cost of getting them there
    flatters the drone case (see notes/09_formulation_audit.md)."""
    target_utilisation: float = 1.0
    """Fraction eta of available drone-hours the workload plan may use.

    The fluid constraint ``delta_D t_cycle <= rho eta P H_D omega`` permits equality,
    i.e. every drone productive for every nominally available minute. That is a
    deterministic lower bound, not an operational design: arrival peaks,
    correlated weather closures, maintenance downtime, integer aircraft, unequal
    hub loads and queueing all need slack. A finite network must also check the
    summed sortie hours at each individual hub, rather than use a CA average
    cycle time as a universal parcel-count capacity.

    Default 1.0 preserves the published fluid results; set below one for a
    capacity design.  It enters the dense limit as
    ``c_H s_D / (eta P H_D omega)``.
    """
    open_hours: float = 12.0
    """Daily operating window H_D [h] for drone flights."""

    @property
    def max_drones(self) -> int:
        """P: maximum drones based at this hub (legacy field: ``max_pads``).

        Use ``Scenario.vary(hub__max_drones=...)`` to change this limit.
        """
        return self.max_pads

    def site_capacity(self, cycle_h: float, availability: float) -> float:
        """Daily deliveries supported by the maximum fleet, given the full cycle.

        Scaled by ``target_utilisation`` so that hub siting, load balancing and
        simulator fleet sizing all use the same capacity the analytical floor
        uses.  This previously ignored eta, so setting a target utilisation
        tightened the closed-form floor but left every other path unchanged.
        """
        if cycle_h <= 0:
            return float("inf")
        return (self.max_drones * self.open_hours * availability
                * self.target_utilisation / cycle_h)


# --------------------------------------------------------------------------- #
#  Environment / economy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Economy:
    p_energy: float = 0.15
    """Electricity price [USD/kWh]."""
    revenue_per_parcel: float = 3.00
    """p: last-mile revenue per parcel [USD]."""


@dataclass(frozen=True)
class Zone:
    """A homogeneous service district."""

    name: str = "generic urban district"
    area_km2: float = 50.0
    demand_density: float = 100.0
    """delta [parcels / km^2 / day]."""
    circuity: float = 1.40
    """tau: road distance / great-circle distance."""
    air_circuity: float = 1.15
    """tau_A: flight path / great-circle distance (corridors, no-fly zones)."""
    linehaul_km: float = 8.0
    """r: consolidation centre -> district [km]."""
    ineligible_fraction: float = 0.20
    """pi: share of parcels too heavy/bulky to fly."""
    ruggedness: float = 0.0
    """Terrain Ruggedness Index proxy [m]; informational, feeds circuity/energy."""

    # CA constants
    k_local: float = 0.72
    """VRP local-tour constant k."""
    c_shape: float = 0.38
    """Mean-distance shape constant c_h (0.376 disc / 0.377 hex / 0.383 square)."""
    zeta_shape: float = 0.62
    """Max-distance shape constant (hexagonal cell)."""

    # --- address consolidation ------------------------------------------
    # Dense districts are dense partly *because* they are vertical: one stop at
    # a tower serves many parcels.  Trucks capture this; a one-parcel-per-sortie
    # drone cannot.  Consolidation is therefore the truck's structural defence
    # and must be allowed to grow with density.
    consolidation: str = "constant"
    """'constant' (use ``TruckSpec.parcels_per_stop``) or 'saturating'."""
    sigma_max: float = 6.0
    """Asymptotic parcels per stop as density -> infinity ('saturating' model)."""
    sigma_half: float = 800.0
    """Density [parcels/km^2/day] at which sigma reaches half way to sigma_max."""

    def sigma(self, delta: float, sigma_base: float) -> float:
        """Effective parcels per stop at demand density ``delta``."""
        if self.consolidation == "constant":
            return sigma_base
        if self.consolidation == "saturating":
            frac = delta / (delta + self.sigma_half)
            return sigma_base + (self.sigma_max - sigma_base) * frac
        raise ValueError(f"unknown consolidation model {self.consolidation!r}")


@dataclass(frozen=True)
class Scenario:
    """Everything needed to evaluate the analytical model or run a simulation."""

    zone: Zone = Zone()
    truck: TruckSpec = TruckSpec()
    drone: DroneSpec = DroneSpec()
    hub: HubSpec = HubSpec()
    economy: Economy = Economy()

    def replace(self, **kw: Any) -> "Scenario":
        """Shallow-replace top-level components, e.g. ``sc.replace(zone=z2)``."""
        return replace(self, **kw)

    def vary(self, **kw: Any) -> "Scenario":
        """Replace a *leaf* field by dotted name, e.g. ``sc.vary(drone__span_of_control=8)``.

        Keys use ``component__field`` so they stay valid Python identifiers.
        ``hub__max_drones`` is the preferred fleet-limit name; the legacy
        ``hub__max_pads`` name remains accepted for saved configurations.
        """
        buckets: dict[str, dict[str, Any]] = {}
        for key, val in kw.items():
            comp, _, field = key.partition("__")
            if not field:
                raise ValueError(f"expected 'component__field', got {key!r}")
            if comp == "hub" and field == "max_drones":
                field = "max_pads"
            if field in buckets.get(comp, {}) and buckets[comp][field] != val:
                raise ValueError(f"conflicting values for {comp}__{field}")
            buckets.setdefault(comp, {})[field] = val
        out = self
        for comp, fields in buckets.items():
            out = replace(out, **{comp: replace(getattr(out, comp), **fields)})
        return out


DEFAULT_SCENARIO = Scenario()
