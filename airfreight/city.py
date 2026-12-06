"""City loading from OpenStreetMap, circuity measurement and demand synthesis.

The purpose of this module is to replace the *assumptions* of the analytical
model with *measurements*:

* ``tau`` (road circuity) is measured from the real drive network instead of
  being taken from the idealised grid/spider values;
* ``k`` (the CA local-tour constant) is measured by actually routing;
* the demand field is synthesised from street density so that the spatial
  heterogeneity the density rule must cope with is realistic.

Everything is cached in ``data/`` so experiments are reproducible offline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["CityCase", "CITY_CASES", "City", "load_city", "sample_demand",
           "measure_city_circuity", "save_summary", "scenario_for", "WAGE_REF"]

DATA_DIR = Path(os.environ.get("SKYFREIGHT_DATA", "data"))


# --------------------------------------------------------------------------- #
#  The test cities
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CityCase:
    """A city test case: where to cut the network and what it is meant to show."""

    key: str
    name: str
    country: str
    lat: float
    lon: float
    radius_m: int = 4000
    morphology: str = "organic"
    """'grid', 'organic', 'radial', 'mountainous'."""
    note: str = ""
    # Local operating context (used to build the Scenario for this city)
    demand_density: float = 100.0
    """delta [parcels/km^2/day] — order-of-magnitude estimate for the district."""
    wage_truck: float = 28.0
    wage_operator: float = 30.0
    parcels_per_stop: float = 1.2
    p_energy: float = 0.15


#: Deliberately spans the design space: flat grid / dense vertical / hilly /
#: radial-historic / sprawling low-density, across four continents and a 6x
#: range of wages.
CITY_CASES: list[CityCase] = [
    CityCase("manhattan", "New York (Midtown/Upper West)", "USA", 40.7800, -73.9700, 3500,
             "grid", "canonical flat grid, very high vertical consolidation",
             demand_density=1400.0, wage_truck=34.0, wage_operator=38.0,
             parcels_per_stop=4.5, p_energy=0.22),
    CityCase("phoenix", "Phoenix (north suburbs)", "USA", 33.6300, -112.1000, 5000,
             "grid", "flat sprawling grid, single-family, low density (Hong et al. case)",
             demand_density=45.0, wage_truck=26.0, wage_operator=30.0,
             parcels_per_stop=1.05, p_energy=0.13),
    CityCase("sanfrancisco", "San Francisco (central/hilly)", "USA", 37.7600, -122.4400, 3500,
             "grid", "grid imposed on steep hills: high grade, moderate circuity",
             demand_density=520.0, wage_truck=36.0, wage_operator=40.0,
             parcels_per_stop=2.2, p_energy=0.30),
    CityCase("chongqing", "Chongqing (Yuzhong)", "China", 29.5550, 106.5500, 3500,
             "mountainous", "extreme relief, river-cut: the high-circuity limit case",
             demand_density=900.0, wage_truck=6.5, wage_operator=8.0,
             parcels_per_stop=4.0, p_energy=0.09),
    CityCase("shenzhen", "Shenzhen (Nanshan)", "China", 22.5300, 113.9300, 4000,
             "grid", "dense superblocks, high-rise, cheap labour, drone-policy pilot city",
             demand_density=1800.0, wage_truck=6.0, wage_operator=7.5,
             parcels_per_stop=5.5, p_energy=0.09),
    CityCase("paris", "Paris (11e/12e)", "France", 48.8500, 2.3800, 3000,
             "radial", "historic radial-organic, dense mid-rise",
             demand_density=1100.0, wage_truck=27.0, wage_operator=30.0,
             parcels_per_stop=3.5, p_energy=0.25),
    CityCase("saopaulo", "Sao Paulo (Pinheiros/Butanta)", "Brazil", -23.5700, -46.7000, 4000,
             "organic", "hilly organic street pattern, severe congestion, mid wages",
             demand_density=600.0, wage_truck=8.0, wage_operator=10.0,
             parcels_per_stop=2.6, p_energy=0.14),
    CityCase("nairobi", "Nairobi (Westlands/Karen)", "Kenya", -1.2700, 36.7800, 5000,
             "organic", "sparse, poor road connectivity, very low wages",
             demand_density=35.0, wage_truck=3.0, wage_operator=4.5,
             parcels_per_stop=1.3, p_energy=0.18),
    CityCase("bergen", "Bergen", "Norway", 60.3900, 5.3300, 4000,
             "mountainous", "fjord + mountain fragmentation, high wages, low density",
             demand_density=90.0, wage_truck=45.0, wage_operator=48.0,
             parcels_per_stop=1.4, p_energy=0.12),
    CityCase("tokyo", "Tokyo (Setagaya)", "Japan", 35.6450, 139.6600, 3500,
             "organic", "very fine-grained organic lanes, extreme density, high consolidation",
             demand_density=1600.0, wage_truck=16.0, wage_operator=20.0,
             parcels_per_stop=4.8, p_energy=0.20),
]


# --------------------------------------------------------------------------- #
#  Loaded city
# --------------------------------------------------------------------------- #
@dataclass
class City:
    case: CityCase
    nodes_xy: np.ndarray
    """(n, 2) projected node coordinates in km, origin at the network centroid."""
    graph: object = None
    """The osmnx MultiDiGraph (projected).  ``None`` if loaded from cache only."""
    area_km2: float = 0.0
    street_km: float = 0.0
    circuity: dict = field(default_factory=dict)
    node_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    elevation_m: np.ndarray | None = None
    centre_lonlat: tuple[float, float] | None = None
    """(lon, lat) of the node centroid, i.e. of model coordinate (0, 0).

    Needed to line the model's km grid up with a SUMO network exactly, rather
    than assuming the two centroids coincide (they do not: the two extractions
    cover different footprints)."""

    @property
    def street_density(self) -> float:
        """Street kilometres per km^2 — the proxy for how easy trucking is."""
        return self.street_km / self.area_km2 if self.area_km2 else float("nan")

    def summary(self) -> dict:
        return {
            "key": self.case.key,
            "name": self.case.name,
            "morphology": self.case.morphology,
            "n_nodes": len(self.nodes_xy),
            "area_km2": round(self.area_km2, 2),
            "street_km": round(self.street_km, 1),
            "street_density_km_per_km2": round(self.street_density, 2),
            **{k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in self.circuity.items()},
        }


# --------------------------------------------------------------------------- #
#  Loading
# --------------------------------------------------------------------------- #
def _cache_path(case: CityCase, tag: str) -> Path:
    h = hashlib.md5(f"{case.key}|{case.lat}|{case.lon}|{case.radius_m}|{tag}|v2".encode()).hexdigest()[:10]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / f"{case.key}_{tag}_{h}.pkl"


class _CityCacheUnpickler(pickle.Unpickler):
    """Read city caches saved before the package was renamed to airfreight."""

    def find_class(self, module: str, name: str):
        if module == "skyfreightsim" or module.startswith("skyfreightsim."):
            module = "airfreight" + module[len("skyfreightsim"):]
        return super().find_class(module, name)


def load_city(case: CityCase, n_circuity_pairs: int = 4000,
              use_cache: bool = True, seed: int = 0) -> City:
    """Download (or load from cache) a city's drive network and measure circuity."""
    cache = _cache_path(case, "city")
    if use_cache and cache.exists():
        with open(cache, "rb") as fh:
            city: City = _CityCacheUnpickler(fh).load()
        return city

    import networkx as nx
    import osmnx as ox

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(DATA_DIR / "osmnx_cache")
    ox.settings.log_console = False

    g_geo = ox.graph_from_point((case.lat, case.lon), dist=case.radius_m,
                                network_type="drive", simplify=True)
    ids_geo = list(g_geo.nodes)
    centre_lonlat = (float(np.mean([g_geo.nodes[n]["x"] for n in ids_geo])),
                     float(np.mean([g_geo.nodes[n]["y"] for n in ids_geo])))
    g = ox.project_graph(g_geo)

    node_ids = np.array(list(g.nodes), dtype=np.int64)
    xy = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in node_ids], dtype=float) / 1000.0
    xy -= xy.mean(axis=0)

    street_km = sum(d.get("length", 0.0) for _, _, d in g.edges(data=True)) / 1000.0
    # the disc we asked for, not the convex hull: keeps areas comparable
    area_km2 = math.pi * (case.radius_m / 1000.0) ** 2

    circ = measure_city_circuity(g, node_ids, xy, n_pairs=n_circuity_pairs, seed=seed)

    city = City(case=case, nodes_xy=xy, graph=g, area_km2=area_km2,
                street_km=street_km, circuity=circ, node_ids=node_ids,
                centre_lonlat=centre_lonlat)
    with open(cache, "wb") as fh:
        # the graph is large and not picklable across versions; drop it
        pickle.dump(City(case=case, nodes_xy=xy, graph=None, area_km2=area_km2,
                         street_km=street_km, circuity=circ, node_ids=node_ids,
                         centre_lonlat=centre_lonlat), fh)
    return city


def measure_city_circuity(g, node_ids: np.ndarray, xy: np.ndarray,
                          n_pairs: int = 4000, seed: int = 0,
                          min_km: float = 0.3) -> dict:
    """Measure ``tau`` = road distance / great-circle over random node pairs.

    Uses single-source Dijkstra from a modest number of sources to many targets,
    which is far cheaper than ``n_pairs`` independent shortest-path calls and
    gives the same estimator.
    """
    import networkx as nx

    rng = np.random.default_rng(seed)
    n = len(node_ids)
    idx = {int(v): i for i, v in enumerate(node_ids)}
    n_sources = max(4, int(math.ceil(n_pairs / 200)))
    sources = rng.choice(n, size=min(n_sources, n), replace=False)

    net_d, geo_d = [], []
    for s in sources:
        src = int(node_ids[s])
        try:
            lengths = nx.single_source_dijkstra_path_length(g, src, weight="length")
        except Exception:
            continue
        targets = list(lengths.keys())
        if len(targets) < 5:
            continue
        pick = rng.choice(len(targets), size=min(200, len(targets)), replace=False)
        for p in pick:
            t = targets[int(p)]
            if t == src or t not in idx:
                continue
            d_net = lengths[t] / 1000.0
            d_geo = float(np.linalg.norm(xy[idx[t]] - xy[s]))
            if d_geo >= min_km and d_net > 0:
                net_d.append(d_net)
                geo_d.append(d_geo)

    from .geometry import measure_circuity
    return measure_circuity(np.array(net_d), np.array(geo_d), min_geo_km=min_km)


# --------------------------------------------------------------------------- #
#  Demand synthesis
# --------------------------------------------------------------------------- #
def sample_demand(city: City, n: int, mode: str = "street_weighted",
                  seed: int = 0, radius_km: float | None = None) -> np.ndarray:
    """Sample ``n`` delivery points [km] inside the city footprint.

    ``mode``:
      ``uniform``          — uniform over the disc (the CA model's own assumption);
      ``street_weighted``  — snapped to random network nodes, so demand
                             concentrates where the street network is dense.
                             This is the realistic, *heterogeneous* case that
                             stresses the density rule.
    """
    rng = np.random.default_rng(seed)
    r = radius_km if radius_km is not None else city.case.radius_m / 1000.0
    if mode == "uniform":
        ang = rng.uniform(0, 2 * math.pi, n)
        rad = r * np.sqrt(rng.random(n))
        return np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    if mode == "street_weighted":
        inside = np.linalg.norm(city.nodes_xy, axis=1) <= r
        pool = city.nodes_xy[inside] if inside.sum() > 10 else city.nodes_xy
        pick = rng.integers(0, len(pool), size=n)
        jitter = rng.normal(scale=0.02, size=(n, 2))   # 20 m address jitter
        return pool[pick] + jitter
    raise ValueError(f"unknown demand mode {mode!r}")


def save_summary(cities: list[City], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump([c.summary() for c in cities], fh, indent=2)


# --------------------------------------------------------------------------- #
#  City -> Scenario  (single source of truth)
# --------------------------------------------------------------------------- #
#: Reference wage against which local hub costs are scaled (the US default).
WAGE_REF = 28.0


def scenario_for(case: CityCase, mu: float = 1.0, city: "City | None" = None,
                 k_local: float | None = None, **overrides):
    """Build the :class:`~airfreight.params.Scenario` for a city case.

    Every experiment must construct city scenarios the same way, or the same
    city reports different numbers in different figures.  In particular a hub in
    a high-wage, high-rent city costs more than one in a low-wage city, so the
    site cost is scaled with the local driver wage; forgetting that scaling
    moved Bergen's critical span of control from 14.5 to 11.

    ``city`` supplies the measured circuity when available; otherwise the
    default 1.4 is used.  Extra keyword arguments are passed to
    ``Scenario.vary`` and take precedence.
    """
    from .params import Scenario

    tau = 1.4
    if city is not None:
        tau = city.circuity.get("tau_mean", 1.4)
    kw = dict(
        zone__name=case.name,
        zone__demand_density=case.demand_density,
        zone__circuity=tau,
        truck__wage=case.wage_truck,
        truck__parcels_per_stop=case.parcels_per_stop,
        drone__operator_wage=case.wage_operator,
        drone__span_of_control=mu,
        hub__cost_per_day=150.0 * (0.45 + 0.55 * case.wage_truck / WAGE_REF),
        economy__p_energy=case.p_energy,
    )
    if k_local is not None:
        kw["zone__k_local"] = k_local
    kw.update(overrides)
    return Scenario().vary(**kw)
