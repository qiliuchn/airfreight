"""airfreight — plan and operate drone delivery alongside trucks.

City cases (start here)::

    from airfreight import Case
    case = Case.create("austin", name="Austin", lat=30.2672, lon=-97.7431, radius_km=2)  # 1. map
    case.synthetic_demand(days=5)       # 2. or copy stops.csv and days/*.csv in; edit inputs.json
    plan = case.plan()                  # 3. drone service planning
    day = case.simulate("day_01")       # 4. daily operation simulation ("sumo"/"gui" backends)

Planning and operating from stop files::

    from airfreight import Demand, Inputs, plan, site_hubs, dispatch, load_stops
    stops = load_stops("stops.csv")                 # parcels, eligible, x_km, y_km
    p = plan(Demand.from_stops(stops), Inputs(wage=45))
    print(p.summary())                              # hubs, reach by address class, saving
    p = plan_zones(stops, Inputs(wage=45))          # zone a non-uniform city first (Plan if one zone)
    hubs = site_hubs(p, stops)
    today = dispatch(p, load_stops("today.csv"), hubs)

The same steps run from the shell: ``airfreight example``, ``airfreight plan``,
``airfreight dispatch`` (see ``airfreight --help``).

Modules:

``case``        city cases: map, demand, inputs, plan and runs in one folder.
``operation``   daily operation: dispatch one day and simulate drones and trucks.
``planner``     plan / plan_zones / site_hubs / dispatch from stop tables.
``zoning``      zones of roughly uniform density (SKATER) for non-uniform cities.
``clearance``   the multi-class cost model and the inverse parcel-count rule.
``selective``   the two-class model.
``lmrrc``       Amazon Last Mile Routing Research Challenge data tools.

``params``      typed parameter containers with documented units.
``ca``          the closed-form continuous-approximation theory: cost curves,
                the two-thirds hub-density law, and the switching condition.
``geometry``    shape constants and network-circuity measurement.
``energy``      physical energy models for e-trucks and multirotors.
``hubs``        hub-network design (density rule, capacitated siting, assignment).
``city``        OpenStreetMap loading, circuity measurement, demand synthesis.
``routing``     truck tour construction on the real road graph.
``sim``         the discrete-event simulator (drones) and its SUMO/TraCI coupling.
``viz``         figures.

Research use of the continuous-approximation layer::

    from airfreight import Scenario, switching
    sc = Scenario().vary(zone__demand_density=60, drone__span_of_control=8)
    r = switching(sc)
    print(r.S, r.introduce)
"""

from __future__ import annotations

from .params import (
    Scenario,
    Zone,
    TruckSpec,
    DroneSpec,
    HubSpec,
    Economy,
    DEFAULT_SCENARIO,
)
from .ca import (
    truck_cost,
    drone_cost,
    switching,
    suitability_index,
    optimal_hub_density,
    hub_density_floor,
    phase_coordinates,
    critical_mu,
    critical_circuity,
    critical_density_window,
    handling_parity_mu,
    critical_consolidation,
    dense_consolidation_windows,
    radial_split,
    system_cost_scattered,
    system_cost_territorial,
)
from .clearance import AddressClass, ClearanceModel
from .case import Case
from .operation import DayResult, simulate_day
from .planner import (
    Demand,
    DispatchResult,
    Inputs,
    Plan,
    ZonedPlan,
    dispatch,
    example_stops,
    load_plan,
    load_stops,
    plan,
    plan_zones,
    site_hubs,
)
from .zoning import Zoning, zone_points, zone_stops

__version__ = "0.2.0"

__all__ = [
    "Case",
    "DayResult",
    "simulate_day",
    "Demand",
    "DispatchResult",
    "Inputs",
    "Plan",
    "ZonedPlan",
    "dispatch",
    "example_stops",
    "load_plan",
    "load_stops",
    "plan",
    "plan_zones",
    "site_hubs",
    "Zoning",
    "zone_points",
    "zone_stops",
    "AddressClass",
    "ClearanceModel",
    "Scenario",
    "Zone",
    "TruckSpec",
    "DroneSpec",
    "HubSpec",
    "Economy",
    "DEFAULT_SCENARIO",
    "truck_cost",
    "drone_cost",
    "switching",
    "suitability_index",
    "optimal_hub_density",
    "hub_density_floor",
    "phase_coordinates",
    "critical_mu",
    "critical_circuity",
    "critical_density_window",
    "handling_parity_mu",
    "critical_consolidation",
    "dense_consolidation_windows",
    "radial_split",
    "system_cost_scattered",
    "system_cost_territorial",
    "__version__",
]
