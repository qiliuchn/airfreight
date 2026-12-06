"""Build SUMO networks and background traffic from OpenStreetMap.

Wraps ``osmGet.py`` / ``netconvert`` / ``randomTrips.py`` from ``$SUMO_HOME``
with caching, so a city is downloaded and converted once and then reused by
every experiment.

The *traffic demand level* — the brief's variable that sets truck speed — is
controlled by ``insertion_period``: smaller means more background vehicles per
second, hence more congestion, hence a lower measured ``v_T``.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

__all__ = ["sumo_home", "ensure_sumo_home", "sumo_tool", "NetworkBuild",
           "build_network", "make_background_traffic"]

DATA_DIR = Path(os.environ.get("SKYFREIGHT_DATA", "data")) / "sumo"


#: Places SUMO is commonly installed, tried in order when ``$SUMO_HOME`` is unset
#: and ``sumo`` is not on ``PATH``.  Globs are expanded and the newest match wins.
_SUMO_HOME_GLOBS = [
    "/Library/Frameworks/EclipseSUMO.framework/Versions/*/EclipseSUMO/share/sumo",  # macOS pkg
    "/opt/homebrew/share/sumo", "/usr/local/share/sumo",                            # brew
    "/usr/share/sumo", "/usr/local/opt/sumo/share/sumo",                            # apt / linux
    "C:/Program Files (x86)/Eclipse/Sumo", "C:/Program Files/Eclipse/Sumo",          # windows
]


def sumo_home() -> Path:
    """Locate the SUMO installation.

    Order: ``$SUMO_HOME`` -> the directory implied by ``sumo`` on ``PATH`` ->
    the well-known install locations in ``_SUMO_HOME_GLOBS``.  Raises with
    platform-appropriate install advice if none is found.
    """
    env = os.environ.get("SUMO_HOME")
    if env and Path(env).exists():
        # Accept both the share/sumo folder and the install root above it
        # (the macOS framework puts tools/ under <root>/share/sumo).
        for cand in (Path(env), Path(env) / "share" / "sumo"):
            if (cand / "tools").exists():
                return cand
        return Path(env)

    exe = shutil.which("sumo") or shutil.which("sumo-gui")
    if exe:
        # .../bin/sumo -> .../share/sumo
        share = Path(exe).resolve().parent.parent / "share" / "sumo"
        if share.exists():
            return share

    import glob as _glob
    hits: list[Path] = []
    for pattern in _SUMO_HOME_GLOBS:
        hits += [Path(h) for h in _glob.glob(pattern)]
    hits = [h for h in hits if h.exists()]
    if hits:
        return sorted(hits)[-1]        # newest version when the glob matched several

    raise RuntimeError(
        "Cannot locate SUMO.\n"
        "  macOS   : brew install --cask sumo\n"
        "  Ubuntu  : sudo apt install sumo sumo-tools\n"
        "  Windows : https://eclipse.dev/sumo/  (installer sets SUMO_HOME)\n"
        "Then set SUMO_HOME to the directory containing 'tools/', e.g.\n"
        "  export SUMO_HOME=$(dirname $(dirname $(which sumo)))/share/sumo")


def ensure_sumo_home() -> Path:
    """Locate SUMO, export ``SUMO_HOME`` for child processes, and return the path.

    Call this at the top of anything that shells out to SUMO tools; several of
    them read ``$SUMO_HOME`` directly rather than taking it as an argument.
    """
    home = sumo_home()
    os.environ["SUMO_HOME"] = str(home)
    tools = str(home / "tools")
    if tools not in sys.path:
        sys.path.append(tools)
    return home


def sumo_tool(name: str) -> Path:
    p = sumo_home() / "tools" / name
    if not p.exists():
        raise FileNotFoundError(f"SUMO tool not found: {p}")
    return p


def _route_file_is_complete(path: Path) -> bool:
    """A SUMO route file is usable only if it was written to completion."""
    try:
        if path.stat().st_size < 64:
            return False
        with open(path, "rb") as fh:
            fh.seek(-256, 2)
            return b"</routes>" in fh.read()
    except OSError:
        return False


def _run(cmd: list[str], what: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{what} failed (exit {res.returncode}):\n"
                           f"cmd: {' '.join(map(str, cmd))}\n"
                           f"stderr:\n{res.stderr[-4000:]}")


@dataclass
class NetworkBuild:
    key: str
    net_xml: Path
    osm_xml: Path
    centre_lat: float
    centre_lon: float
    radius_m: int


def _bbox(lat: float, lon: float, radius_m: int) -> tuple[float, float, float, float]:
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def build_network(key: str, lat: float, lon: float, radius_m: int = 3000,
                  force: bool = False, out_dir: str | Path | None = None) -> NetworkBuild:
    """Download OSM for a bounding box and convert it to a SUMO network.

    Files go to ``out_dir`` (default ``data/sumo/<key>``)."""
    out = Path(out_dir) if out_dir is not None else DATA_DIR / key
    out.mkdir(parents=True, exist_ok=True)
    osm = out / f"{key}.osm.xml"
    net = out / f"{key}.net.xml"

    if force or not osm.exists():
        w, s, e, n = _bbox(lat, lon, radius_m)
        # NB: `--bbox <value>` fails when the value starts with '-' (western or
        # southern hemisphere), because argparse reads it as a flag. Use '='.
        _run([sys.executable, str(sumo_tool("osmGet.py")),
              f"--bbox={w},{s},{e},{n}",
              "--prefix", key, "--output-dir", str(out)],
             "osmGet.py")
        # osmGet writes <prefix>_bbox.osm.xml
        cand = list(out.glob(f"{key}*.osm.xml"))
        if not cand:
            raise RuntimeError(f"osmGet produced no .osm.xml in {out}")
        if cand[0] != osm:
            shutil.move(str(cand[0]), str(osm))

    if force or not net.exists():
        _run([str(sumo_home().parent.parent / "bin" / "netconvert"),
              "--osm-files", str(osm),
              "--output-file", str(net),
              "--geometry.remove", "--ramps.guess", "--junctions.join",
              "--tls.guess-signals", "--tls.discard-simple", "--tls.join",
              "--keep-edges.by-vclass", "passenger",
              "--remove-edges.isolated",
              "--no-turnarounds", "true",
              "--osm.elevation", "true",
              "--proj.utm"],
             "netconvert")

    return NetworkBuild(key=key, net_xml=net, osm_xml=osm,
                        centre_lat=lat, centre_lon=lon, radius_m=radius_m)


def make_background_traffic(build: NetworkBuild, insertion_period: float = 1.0,
                            end_s: int = 3600, seed: int = 42,
                            force: bool = False) -> Path:
    """Generate background car traffic; ``insertion_period`` sets the demand level.

    ``insertion_period`` is seconds between vehicle insertions: 0.2 is heavy
    congestion, 4.0 is nearly free flow.  Returns the route file path.
    """
    out = build.net_xml.parent
    tag = f"bg_p{insertion_period:g}_e{end_s}"
    trips = out / f"{tag}.trips.xml"
    routes = out / f"{tag}.rou.xml"
    if routes.exists() and not force:
        if _route_file_is_complete(routes):
            return routes
        # A run killed mid-generation leaves a truncated file behind. Because it
        # exists, a naive cache hands it back for ever and SUMO dies with
        # "unexpected end of input" on every subsequent run. Regenerate instead.
        print(f"    (cached {routes.name} is truncated; regenerating)")
        routes.unlink(missing_ok=True)

    # Generate to temporary names and rename only on success, so an interrupted
    # run can never leave a file that looks like a valid cache entry.
    tmp_trips = trips.with_suffix(trips.suffix + ".part")
    tmp_routes = routes.with_suffix(routes.suffix + ".part")
    _run([sys.executable, str(sumo_tool("randomTrips.py")),
          "-n", str(build.net_xml),
          "-o", str(tmp_trips),
          "-r", str(tmp_routes),
          "-b", "0", "-e", str(end_s),
          "--period", str(insertion_period),
          "--seed", str(seed),
          "--validate",
          "--vehicle-class", "passenger",
          "--prefix", "bg"],
         "randomTrips.py")
    if not _route_file_is_complete(tmp_routes):
        raise RuntimeError(f"randomTrips.py produced an incomplete route file: {tmp_routes}")
    os.replace(tmp_routes, routes)
    if tmp_trips.exists():
        os.replace(tmp_trips, trips)
    return routes
