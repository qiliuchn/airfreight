"""City cases: one folder per service area, from map to daily operation.

A case folder holds everything about one district::

    my_city/
      case.json      name, centre (lat, lon), radius, depot; map summary
      inputs.json    cost and operating inputs (edit this)
      stops.csv      past delivery stops, used to plan (yours, or synthetic)
      days/          one stop table per operating day to simulate
      map/           street nodes from OpenStreetMap and the SUMO road network
      plan.json      the plan: hubs, reach by address class, saving
      hubs.csv       hub locations (x_km, y_km, lat, lon)
      runs/<day>/    dispatch and simulation results of each day

The four steps::

    from airfreight.case import Case
    case = Case.create("my_city", name="Austin", lat=30.27, lon=-97.74, radius_km=3)  # 1. map
    case.synthetic_demand(days=5)            # 2. or copy your own stops.csv and days/*.csv
    plan = case.plan()                       # 3. drone service planning
    day = case.simulate("day_01")            # 4. daily operation simulation

Coordinates: stop and hub tables may use ``lat``/``lon`` or ``x_km``/``y_km``.
The km frame of a case is east and north of its centre.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime as _dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .planner import (Demand, Inputs, Plan, ZonedPlan, latlon_to_xy, load_plan as _load_plan, load_stops,
                      plan as _plan, plan_zones, prepare_hubs, site_hubs, xy_to_latlon)

CASE_FILE = "case.json"


@dataclass
class CaseInfo:
    """Contents of ``case.json``."""

    name: str
    lat: float
    lon: float
    radius_km: float = 3.0
    area_km2: float | None = None
    """Planning area [km^2]; default the disc of ``radius_km``."""
    depot_lat: float | None = None
    """Truck depot, where truck tours start and end. ``create`` sets it, by default
    ``linehaul_km`` (inputs.json) south of the centre. Its distance from the centre is
    the line-haul the plan uses."""
    depot_lon: float | None = None
    demand_density: float = 32.0
    """Parcels per km^2 per day for synthetic demand (Amazon all-metro mean)."""
    use_measured_circuity: bool = True
    """Use the road circuity measured on the map in planning and simulation."""
    country: str = ""
    note: str = ""
    created: str = ""
    map: dict = field(default_factory=dict)
    """Filled by ``download_map``: nodes, street km, measured circuity, SUMO files."""


class Case:
    """A case folder. Create with :meth:`create` or open with :meth:`open`."""

    def __init__(self, root: str | Path, info: CaseInfo):
        self.root = Path(root)
        self.info = info

    # --- creating and opening ---------------------------------------------------
    @classmethod
    def create(cls, root: str | Path, name: str, lat: float, lon: float, radius_km: float = 3.0,
               download: bool = True, sumo: bool = True, overwrite: bool = False,
               inputs: Inputs | None = None, **info) -> "Case":
        """Make a case folder, write ``case.json`` and ``inputs.json``, and fetch the map.

        ``download=False`` skips the map (fetch it later with :meth:`download_map`);
        ``sumo=False`` skips the SUMO network, which only the road simulation needs.
        """
        root = Path(root)
        if (root / CASE_FILE).exists() and not overwrite:
            raise FileExistsError(f"{root / CASE_FILE} exists; open it with Case.open or pass overwrite=True")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180) or radius_km <= 0:
            raise ValueError("lat must be in [-90, 90], lon in [-180, 180], radius_km > 0")
        root.mkdir(parents=True, exist_ok=True)
        (root / "days").mkdir(exist_ok=True)
        ci = CaseInfo(name=name, lat=float(lat), lon=float(lon), radius_km=float(radius_km),
                      created=_dt.date.today().isoformat(), **info)
        case = cls(root, ci)
        if overwrite or not (root / "inputs.json").exists():
            (root / "inputs.json").write_text(json.dumps((inputs or Inputs()).to_dict(), indent=1) + "\n")
        if ci.depot_lat is None or ci.depot_lon is None:
            dlat, dlon = case.to_latlon(*case.depot_xy)
            ci.depot_lat, ci.depot_lon = round(float(dlat), 6), round(float(dlon), 6)
        case.save()
        if download:
            case.download_map(sumo=sumo)
        return case

    @classmethod
    def from_builtin(cls, root: str | Path, key: str, radius_km: float | None = None, **kw) -> "Case":
        """A case from one of the ten built-in cities (``airfreight cities``)."""
        from .city import CITY_CASES
        c = next((c for c in CITY_CASES if c.key == key), None)
        if c is None:
            raise KeyError(f"unknown city {key!r}; built-in: {[c.key for c in CITY_CASES]}")
        inputs = Inputs(wage=c.wage_truck, operator_wage=c.wage_operator,
                        scenario_overrides={"economy__p_energy": c.p_energy})
        return cls.create(root, c.name, c.lat, c.lon, radius_km or c.radius_m / 1000, inputs=inputs,
                          demand_density=c.demand_density, country=c.country, note=c.note, **kw)

    @classmethod
    def open(cls, root: str | Path) -> "Case":
        root = Path(root)
        path = root / CASE_FILE
        if not path.exists():
            raise FileNotFoundError(f"no {CASE_FILE} in {root}; create the case first "
                                    "(airfreight case create ...)")
        return cls(root, CaseInfo(**json.loads(path.read_text())))

    def save(self) -> None:
        (self.root / CASE_FILE).write_text(json.dumps(asdict(self.info), indent=1) + "\n")

    # --- geometry -----------------------------------------------------------------
    @property
    def origin(self) -> tuple[float, float]:
        return (self.info.lat, self.info.lon)

    @property
    def area_km2(self) -> float:
        return self.info.area_km2 or math.pi * self.info.radius_km ** 2

    @property
    def depot_xy(self) -> np.ndarray:
        """The truck depot in km. Without one in case.json: ``linehaul_km`` south of the centre."""
        i = self.info
        if i.depot_lat is None or i.depot_lon is None:
            path = self.root / "inputs.json"
            lh = (Inputs.load(path) if path.exists() else Inputs()).linehaul_km
            return np.array([0., -float(lh)])
        x, y = latlon_to_xy(i.depot_lat, i.depot_lon, self.origin)
        return np.array([float(x), float(y)])

    @property
    def depot_km(self) -> float:
        """Straight-line distance from the depot to the district centre [km]."""
        return float(np.hypot(*self.depot_xy))

    def to_xy(self, lat, lon):
        return latlon_to_xy(lat, lon, self.origin)

    def to_latlon(self, x, y):
        return xy_to_latlon(x, y, self.origin)

    # --- map --------------------------------------------------------------------------
    @property
    def map_dir(self) -> Path:
        return self.root / "map"

    @property
    def has_map(self) -> bool:
        return (self.map_dir / "nodes.csv").exists()

    @property
    def net_xml(self) -> Path | None:
        p = self.info.map.get("sumo_net")
        return self.root / p if p and (self.root / p).exists() else None

    def download_map(self, sumo: bool = True, force: bool = False, circuity_pairs: int = 4000) -> dict:
        """Fetch the drive network from OpenStreetMap, measure circuity, build SUMO.

        Needs ``osmnx`` (``pip install -e ".[sim]"``) and internet access; the
        SUMO network also needs SUMO installed. Results are saved in ``map/``.
        """
        import osmnx as ox
        from .city import measure_city_circuity

        self.map_dir.mkdir(exist_ok=True)
        if force or not self.has_map:
            ox.settings.use_cache = True
            ox.settings.cache_folder = str(self.map_dir / "osmnx_cache")
            ox.settings.log_console = False
            g_geo = ox.graph_from_point(self.origin, dist=int(self.info.radius_km * 1000),
                                        network_type="drive", simplify=True)
            ids = np.array(list(g_geo.nodes), dtype=np.int64)
            lat = np.array([g_geo.nodes[n]["y"] for n in ids])
            lon = np.array([g_geo.nodes[n]["x"] for n in ids])
            x, y = self.to_xy(lat, lon)
            pd.DataFrame(dict(node=ids, lat=lat.round(7), lon=lon.round(7), x_km=x.round(4),
                              y_km=y.round(4))).to_csv(self.map_dir / "nodes.csv", index=False)
            g = ox.project_graph(g_geo)
            pxy = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in ids]) / 1000.0
            circ = measure_city_circuity(g, ids, pxy - pxy.mean(0), n_pairs=circuity_pairs)
            street_km = sum(d.get("length", 0.) for _, _, d in g.edges(data=True)) / 1000.0
            self.info.map.update(nodes=int(len(ids)), street_km=round(street_km, 1),
                                 circuity=round(float(circ.get("tau_mean", 1.4)), 4),
                                 circuity_detail={k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in circ.items()},
                                 source="OpenStreetMap drive network (osmnx)",
                                 downloaded=_dt.date.today().isoformat())
            self.save()
        if sumo and (force or self.net_xml is None):
            from .sumonet import build_network, ensure_sumo_home
            ensure_sumo_home()
            build = build_network("network", self.info.lat, self.info.lon,
                                  int(self.info.radius_km * 1000), force=force, out_dir=self.map_dir)
            self.info.map.update(sumo_net=str(build.net_xml.relative_to(self.root)),
                                 sumo_osm=str(build.osm_xml.relative_to(self.root)))
            self.save()
        return self.info.map

    def nodes(self) -> pd.DataFrame:
        if not self.has_map:
            raise FileNotFoundError("no map yet; run download_map() (airfreight case map ...)")
        return pd.read_csv(self.map_dir / "nodes.csv")

    # --- demand and inputs -----------------------------------------------------------
    def inputs(self) -> Inputs:
        """``inputs.json``, plus the measured circuity unless switched off or overridden."""
        path = self.root / "inputs.json"
        return self._with_circuity(Inputs.load(path) if path.exists() else Inputs())

    def _with_circuity(self, inp: Inputs) -> Inputs:
        """Case adjustments: the measured circuity, and the line-haul from the depot location."""
        tau = self.info.map.get("circuity")
        if self.info.use_measured_circuity and tau and "zone__circuity" not in inp.scenario_overrides:
            inp.scenario_overrides = {**inp.scenario_overrides, "zone__circuity": float(tau)}
        inp.linehaul_km = round(self.depot_km, 3)
        return inp

    def stops(self, path: str | Path = "stops.csv") -> pd.DataFrame:
        """A stop table of this case, in the case's km frame."""
        p = Path(path)
        p = p if p.is_absolute() or p.exists() else self.root / p
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; copy your stops there or run synthetic_demand()")
        return load_stops(p, origin=self.origin)

    def day_path(self, day: str | Path) -> Path:
        """``day`` may be a file path or a name in ``days/`` (with or without .csv)."""
        p = Path(day)
        for cand in (p, self.root / p, self.root / "days" / p, self.root / "days" / f"{p}.csv"):
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"day {day!r} not found in {self.root / 'days'}")

    def days(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "days").glob("*.csv"))

    def synthetic_demand(self, days: int = 5, operate_days: int = 1, density: float | None = None,
                         demand: Demand | None = None, seed: int = 0,
                         gradient_km: float | None = None) -> pd.DataFrame:
        """Write synthetic ``stops.csv`` (``days`` of history) and ``days/day_XX.csv``.

        Stops follow the street network when the map is loaded (uniform on the
        disc otherwise), with the Amazon address mix unless ``demand`` is given.
        ``density`` is the mean over the service area. With ``gradient_km``, density
        falls with distance r from the centre as exp(-r / gradient_km), a dense core
        and sparse suburbs, which the zoning of ``plan`` then separates.
        """
        rng = np.random.default_rng(seed)
        mix = demand or Demand.amazon()
        dens = density or self.info.demand_density
        r = self.info.radius_km
        pool = None
        if self.has_map:
            n = self.nodes()
            n = n[np.hypot(n["x_km"], n["y_km"]) <= r]
            pool = n[["x_km", "y_km"]].to_numpy() if len(n) > 10 else None
        shares = np.array([c.share for c in mix.classes])
        shares = shares / shares.sum()

        def place(count):
            if pool is not None:
                return pool[rng.integers(0, len(pool), count)] + rng.normal(scale=0.02, size=(count, 2))
            ang, rad = rng.uniform(0, 2 * math.pi, count), r * np.sqrt(rng.random(count))
            return np.c_[rad * np.cos(ang), rad * np.sin(ang)]

        def one_day(day):
            count = rng.poisson(dens * self.area_km2 / mix.parcels_per_stop)
            if gradient_km:                       # thin a larger uniform draw by exp(-r / gradient)
                xy = np.empty((0, 2))
                while len(xy) < count:
                    c = place(4 * count)
                    keep = rng.random(len(c)) < np.exp(-np.hypot(c[:, 0], c[:, 1]) / gradient_km)
                    xy = np.vstack([xy, c[keep]])
                xy = xy[:count]
            else:
                xy = place(count)
            pick = rng.choice(len(shares), size=count, p=shares)
            parcels = np.array([max(1, round(mix.classes[j].parcels)) for j in pick])
            eligible = np.array([min(parcels[i], round(mix.classes[j].eligible)) for i, j in enumerate(pick)])
            lat, lon = self.to_latlon(xy[:, 0], xy[:, 1])
            return pd.DataFrame(dict(day=day, parcels=parcels, eligible=eligible,
                                     lat=lat.round(6), lon=lon.round(6)))

        hist = pd.concat([one_day(d) for d in range(days)], ignore_index=True)
        hist.insert(0, "stop_id", np.arange(len(hist)))
        hist.to_csv(self.root / "stops.csv", index=False)
        (self.root / "days").mkdir(exist_ok=True)
        for k in range(operate_days):
            t = one_day(days + k).drop(columns="day")
            t.insert(0, "stop_id", np.arange(len(t)))
            t.to_csv(self.root / "days" / f"day_{k + 1:02d}.csv", index=False)
        return hist

    # --- planning ------------------------------------------------------------------------
    def plan(self, policy: str = "inverse_rule", compare: bool = True, site: str = "optimise",
             max_hubs: int | None = None, stops: str | Path = "stops.csv",
             inputs: Inputs | None = None, zoning: bool = True, **zoning_kw):
        """Plan from ``stops.csv`` and ``inputs.json``; save ``plan.json`` and ``hubs.csv``.

        The stops are first zoned (``airfreight.zoning``, Section 4.4 of the paper):
        if the density varies too much for one zone, each zone is planned with its
        own inputs and a ``ZonedPlan`` is returned; otherwise a ``Plan`` for the
        whole service area. ``zoning=False`` skips zoning. ``inputs`` replaces
        ``inputs.json`` for this plan (the measured circuity is still added unless it
        sets ``zone__circuity``)."""
        st = self.stops(stops)
        inp = self._with_circuity(inputs) if inputs else self.inputs()
        if zoning:
            p = plan_zones(st, inp, origin=self.origin, policy=policy, compare=compare, max_hubs=max_hubs,
                           area_km2=self.area_km2, **zoning_kw)
        else:
            demand = Demand.from_stops(st, area_km2=self.area_km2, origin=self.origin)
            p = _plan(demand, inp, policy=policy, max_hubs=max_hubs, compare=compare)
        p.save(self.root / "plan.json")
        hubs = site_hubs(p, st, method=site)
        hubs.to_csv(self.root / "hubs.csv", index=False)
        return p

    def plan_map(self, path: str | Path | None = None, stops: str | Path = "stops.csv") -> Path:
        """Draw the saved plan: streets, service area, planning stops, hubs, radii, depot.

        Saved to ``path``, by default ``<city>_<timestamp>_plan.png`` in the
        current directory. Streets come from the SUMO network when there is one.
        """
        from .plotmap import default_name, plan_map, streets_from_sumo
        p, hubs = self.load_plan()
        streets = None
        if self.net_xml is not None:
            try:
                streets = streets_from_sumo(self.net_xml, self.origin)
            except ImportError:
                streets = None
        return plan_map(p, self.stops(stops), hubs, path or default_name(self.info.name),
                        title=self.info.name, streets=streets, radius_km=self.info.radius_km,
                        depot_xy=self.depot_xy)

    def load_plan(self):
        if not (self.root / "plan.json").exists():
            raise FileNotFoundError("no plan.json yet; run plan() (airfreight case plan ...)")
        p = _load_plan(self.root / "plan.json")
        hubs = prepare_hubs(pd.read_csv(self.root / "hubs.csv"), p.origin) \
            if (self.root / "hubs.csv").exists() else pd.DataFrame(columns=["hub_id", "x_km", "y_km"])
        return p, hubs

    # --- daily operation -----------------------------------------------------------------
    def simulate(self, day: str | Path, backend: str = "none", save: bool = True, **kw):
        """Dispatch one day with the saved plan and simulate it; results go to ``runs/<day>/``.

        ``backend``: ``none`` (kinematic drones, trucks on the routed tours at
        the model speed), ``sumo`` (trucks driven on the SUMO road network) or
        ``gui`` (the same, in sumo-gui). See :func:`airfreight.operation.simulate_day`.
        """
        from .operation import simulate_day
        p, hubs = self.load_plan()
        path = self.day_path(day)
        stops = load_stops(path, origin=self.origin)
        if backend != "none" and self.net_xml is None:
            raise FileNotFoundError("no SUMO network; run download_map(sumo=True) or use backend='none'")
        # SUMO trucks need a depot on the road map; a depot outside it starts them in the district.
        inside = self.depot_km <= self.info.radius_km
        res = simulate_day(p, stops, hubs, backend=backend, depot_xy=self.depot_xy,
                           road_depot_xy=self.depot_xy if inside else None,
                           net_xml=self.net_xml, origin=self.origin, title=self.info.name, **kw)
        if save:
            res.save(self.root / "runs" / path.stem)
        return res

    def _depot_latlon(self) -> str:
        lat, lon = self.to_latlon(*self.depot_xy)
        return f"{float(lat):.5f}, {float(lon):.5f}"

    def summary(self) -> str:
        i, m = self.info, self.info.map
        lines = [f"Case: {i.name}  ({self.root})",
                 f"  centre {i.lat:.5f}, {i.lon:.5f}; radius {i.radius_km:g} km; planning area {self.area_km2:.1f} km2",
                 f"  map: " + (f"{m.get('nodes')} street nodes, {m.get('street_km')} km of streets, "
                               f"measured circuity {m.get('circuity')}" if self.has_map else "not downloaded"),
                 f"  SUMO network: {self.net_xml.relative_to(self.root) if self.net_xml else 'none'}",
                 f"  truck depot: {self._depot_latlon()}, {self.depot_km:.2f} km from the centre "
                 "(the plan's line-haul)",
                 f"  stops.csv: {'yes' if (self.root / 'stops.csv').exists() else 'missing'}; "
                 f"days: {', '.join(self.days()) or 'none'}",
                 f"  plan: {'yes' if (self.root / 'plan.json').exists() else 'not made'}"]
        return "\n".join(lines)
