"""Physical energy models for electric trucks and multirotor drones.

Follows Kirschstein (2020), *Transportation Research Part D* 78, 102209, with
the notation of that paper.  These models are used by the simulator to produce
energy figures that are independent of the CA model's linearised ``e_T``,
``e_D`` coefficients — which lets us *check* those coefficients rather than
assume them.

All functions return energy in kWh and take distances in km, speeds in km/h.
"""

from __future__ import annotations

import math

from .params import DroneSpec, TruckSpec

__all__ = [
    "G",
    "RHO_AIR",
    "truck_power_kw",
    "truck_energy_kwh",
    "drone_power_kw",
    "drone_sortie_energy_kwh",
    "calibrate_energy_per_km",
]

G = 9.81           # m/s^2
RHO_AIR = 1.225    # kg/m^3


# --------------------------------------------------------------------------- #
#  Ground vehicle
# --------------------------------------------------------------------------- #
def truck_power_kw(t: TruckSpec, v_kmh: float, grade: float = 0.0,
                   payload_kg: float = 0.0, n_acc_per_km: float = 3.0) -> float:
    """Mechanical power demand of an electric van [kW].

    ``P = P_roll + P_air + P_grade + P_inert`` with the acceleration term of
    Kirschstein & Meisel (2015): ``n_acc`` stop-and-go cycles per kilometre
    is the cleanest single proxy for traffic conditions.
    """
    v = v_kmh / 3.6                       # m/s
    m = t.mass_kg + payload_kg

    p_roll = G * t.c_roll * m * v
    p_air = 0.5 * RHO_AIR * t.c_drag * t.frontal_area_m2 * v**3
    p_grade = G * grade * m * v
    # kinetic energy 0.5 m v^2 injected n_acc times per km, spread over the
    # time to cover that km (1000/v seconds)
    p_inert = n_acc_per_km * 0.5 * m * v**2 * (v / 1000.0)
    return (p_roll + p_air + p_grade + p_inert) / 1000.0


def truck_energy_kwh(t: TruckSpec, dist_km: float, v_kmh: float, grade: float = 0.0,
                     payload_kg: float = 0.0, n_acc_per_km: float = 3.0) -> float:
    """Battery energy for a leg, including drivetrain and charging losses."""
    if v_kmh <= 0 or dist_km <= 0:
        return 0.0
    hours = dist_km / v_kmh
    p = truck_power_kw(t, v_kmh, grade, payload_kg, n_acc_per_km)
    return p * hours / t.eta_drivetrain


# --------------------------------------------------------------------------- #
#  Multirotor
# --------------------------------------------------------------------------- #
def drone_power_kw(d: DroneSpec, v_kmh: float, payload_kg: float,
                   climb_rate_ms: float = 0.0, headwind_kmh: float = 0.0,
                   upscale: float = 1.15) -> float:
    """Electrical power demand of a multirotor [kW].

    Momentum-theory induced power plus parasitic drag plus climb power plus
    avionics, scaled by ``upscale`` (1.15, Langelaan et al. via Kirschstein) to
    account for motor/ESC losses.

    ``v_kmh`` is airspeed-equivalent ground speed; ``headwind_kmh`` is added to
    the airspeed used for drag and for the induced-power calculation.
    """
    v_air = max((v_kmh + headwind_kmh) / 3.6, 0.0)
    m = d.tare_kg + payload_kg
    weight = m * G

    # body drag at airspeed
    drag = 0.5 * RHO_AIR * d.c_drag * d.frontal_area_m2 * v_air**2
    thrust = math.hypot(weight, drag)

    # induced (lift) power from momentum theory over the total disc area,
    # degraded by the rotor figure of merit
    disc = d.rotor_disc_area_m2
    p_induced = thrust ** 1.5 / math.sqrt(2.0 * RHO_AIR * disc) / d.figure_of_merit

    # parasitic power to push the airframe forward
    p_parasitic = drag * v_air

    # climb power
    p_climb = weight * climb_rate_ms

    total_w = upscale * (p_induced + p_parasitic + p_climb) + d.power_avionics_w
    return total_w / 1000.0


def drone_sortie_energy_kwh(d: DroneSpec, one_way_km: float, payload_kg: float,
                            hover_s: float = 60.0, climb_rate_ms: float = 4.0,
                            headwind_kmh: float = 0.0,
                            release_alt_m: float = 0.0) -> dict[str, float]:
    """Energy of a complete out-and-back sortie [kWh], broken down by phase.

    Phases: climb (loaded) -> cruise out (loaded) -> hover/drop (loaded)
            -> descend+climb turnaround -> cruise back (empty) -> descend.
    The return leg carries no payload and, over a full day, faces the wind from
    the opposite quarter, so the headwind is applied outbound only.
    """
    alt_km = d.cruise_alt_m / 1000.0
    t_climb_h = (d.cruise_alt_m / climb_rate_ms) / 3600.0
    t_desc_h = t_climb_h  # symmetric, powered descent at the same rate
    if not 0 <= release_alt_m <= d.cruise_alt_m:
        raise ValueError("release altitude must lie between ground and cruise altitude")
    t_turn_h = (d.cruise_alt_m - release_alt_m) / climb_rate_ms / 3600.0

    e = {}
    e["climb"] = drone_power_kw(d, 0.0, payload_kg, climb_rate_ms) * t_climb_h
    e["cruise_out"] = drone_power_kw(
        d, d.v, payload_kg, 0.0, headwind_kmh) * (one_way_km / d.v)
    e["hover"] = drone_power_kw(d, 0.0, payload_kg, 0.0, headwind_kmh) * (hover_s / 3600.0)
    e["descend"] = drone_power_kw(d, 0.0, payload_kg, -0.5 * climb_rate_ms) * t_turn_h
    e["climb_back"] = drone_power_kw(d, 0.0, 0.0, climb_rate_ms) * t_turn_h
    e["cruise_back"] = drone_power_kw(d, d.v, 0.0) * (one_way_km / d.v)
    e["descend_back"] = drone_power_kw(d, 0.0, 0.0, -0.5 * climb_rate_ms) * t_desc_h

    total = sum(e.values()) / d.eta_charge
    e["total"] = total
    e["altitude_km"] = alt_km
    return e


def calibrate_energy_per_km(d: DroneSpec, payload_kg: float | None = None,
                            ref_one_way_km: float = 6.0) -> tuple[float, float]:
    """Fit the CA linearisation ``E(l) = E_0 + e_D * (2l)`` to the physical model.

    Returns ``(E_0_kwh, e_D_kwh_per_km)`` by evaluating the full sortie model at
    two ranges and taking the secant.  This is how the CA parameters
    ``sortie_fixed_kwh`` and ``energy_per_km`` should be set for a new airframe.
    """
    payload_kg = d.payload_kg if payload_kg is None else payload_kg
    l1, l2 = 0.5 * ref_one_way_km, 1.5 * ref_one_way_km
    e1 = drone_sortie_energy_kwh(d, l1, payload_kg)["total"]
    e2 = drone_sortie_energy_kwh(d, l2, payload_kg)["total"]
    e_per_km = (e2 - e1) / (2.0 * (l2 - l1))
    e0 = e1 - e_per_km * 2.0 * l1
    return e0, e_per_km
