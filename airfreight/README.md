<div align="center">

# <code>airfreight</code>

### Urban Drone Delivery Planning & Operations Simulation

</div>

`airfreight` plans and operates drone delivery alongside truck delivery in a city. You create a
case for a service area, which downloads its street map. You then give it the delivery stops
and your costs. It decides whether drones pay, how many hubs to open, where to put them and how
far to fly each kind of address. Finally it simulates operating days: dispatching each stop to
drone or truck, flying the drones, and driving the trucks on the road network in
[SUMO](https://eclipse.dev/sumo/). The planning rule is the inverse parcel-count rule of the
accompanying paper (Algorithm 1), compared with simpler policies.

Costs are compared with truck-only delivery of the same parcels. The tool does not cover
safety, regulation, noise, or airspace capacity.

## Install

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -e .             # planning tool: numpy, scipy, pandas, matplotlib
./.venv/bin/python -m pip install -e ".[sim,test]" # also the OSM/SUMO simulation tools and pytest
```

This installs the `airfreight` command. Downloading maps needs the `[sim]` extra and internet
access. Driving trucks on the road network (the `sumo` and `gui` backends) also needs SUMO
(`brew install --cask sumo` on macOS, `sudo apt install sumo sumo-tools` on Ubuntu).

If `./.venv/bin/pip` fails with `bad interpreter: .../python3.13: no such file or directory`, the
venv was created in another folder and then moved. `python -m pip` still works. To rebuild the
venv from scratch, run `rm -rf .venv` and then the commands above.

## The workflow in four steps

1. **Create a city case.** This makes a folder for one service area and downloads its street map.
2. **Supply demand and configuration.** Put your delivery stops in `stops.csv` and `days/`,
   or generate synthetic ones, and edit the costs in `inputs.json`.
3. **Plan the drone service.** This gives the hub count, hub locations and how far to fly
   each kind of stop.
4. **Simulate daily operation.** Each day's stops are dispatched with the plan, the drones fly,
   the trucks drive, and the day's cost is compared with trucks only.

### Try it now: two example cases

Two ready-made cases need no download: a simple one,
[examples/austin/](../examples/austin), a small district planned as one zone with one hub, and
a more complex one, [examples/zoned_city/](../examples/zoned_city), a large city whose density
varies, planned zone by zone.

#### A simple case: central Austin

[examples/austin/](../examples/austin) is a ready-made case for central Austin: a disc of
1.5 km radius (7.1 km²). It contains everything step 1 and step 2 produce, so it needs no download:

| file | content |
|---|---|
| `case.json` | service area, map summary (749 street nodes, measured circuity 1.37) |
| `map/nodes.csv`, `map/network.net.xml.gz` | street nodes and the SUMO road network (map data © OpenStreetMap contributors, ODbL) |
| `stops.csv` | three days of synthetic stops on the streets, Amazon address mix (about 133 stops a day) |
| `days/day_01.csv` | one operating day |
| `inputs.json` | the default costs, except a driver wage of 65 USD/h and a 5 km drone range (`range_km`; flight limit 5 / (2 × 1.15) = 2.17 km one way) |

Run these from the repository root after installing (step 3, then step 4):

```bash
airfreight case info examples/austin
```

```bash
airfreight plan examples/austin
```

```bash
airfreight simulate examples/austin day_01
```

```bash
airfreight simulate examples/austin day_01 --backend sumo
```

```bash
airfreight simulate examples/austin day_01 --backend gui
```

- **`case info`** shows what the case contains.
- **`plan`** writes `examples/austin/plan.json` and `hubs.csv`, plus a planning map in the
  current folder (a second or two):

  ```text
  District: 7.1 km2, 30.2 parcels/km2/day, 133 stops/day, 1.61 parcels/stop, 61.8% of stops clearable
  Decision: open 1 hub (Inverse rule (one radius per address class, Algorithm 1))
    saving 17.18% of truck-only cost = 84 USD/day (truck-only 487 USD/day)
    cell radius 1.50 km, flight limit 2.17 km
    ...
    mixed (some parcels too heavy): 0.70 km  (15.1% of stops)
  ...
  ```

  The planning map is named `<city>_<timestamp>_plan.png`, here
  `austin_central_20261109-105610_plan.png`. It shows:
  - the streets;
  - the stops used to plan, coloured by whether none, some or all of their parcels can fly,
    with dot area showing parcels;
  - the drone hubs and their service radii as dashed rings around each hub: the base radius in
    red (every eligible parcel flies, including those of mixed stops) and the clearable radii in
    purple (stops whose parcels can all fly, one ring for each parcel count n = 1–6; counts
    flown to the flight range share that ring and are marked "flight range" in the legend). The
    larger the radius, the thinner and lighter its ring;
  - the flight range (the flight limit, one way);
  - the truck depot, where truck tours start and end;
  - a legend.

  ![Planning map of the Austin example](../examples/austin_plan.png)

- **`simulate ... day_01`** dispatches the day and simulates it with the fast backend (about 2 s).
  It writes `examples/austin/runs/day_01/`.
- **`--backend sumo`** also drives the trucks on the road network in SUMO (about 15 s):

  ```text
  Dispatch: 133 stops, 239 parcels -> 109 by drone; 73 stops leave the truck route, 4 split, 0 returned to the truck for fleet capacity
  Drones: delivered 109/109 with 2 drones (0.2 operators) from 1 hub; 230 km flown, 12.0 drone-hours, mean sortie 6.6 min, day ends after 6.1 h
  Trucks: 60 stops, 130 parcels, 1 tour, 26 km, 3.6 truck-hours (truck-only day: 133 stops, 2 tours, 43 km, 6.6 h)
  SUMO trucks on the road network: 1 vehicle, 47 km (within the road map), 4.1 h, mean moving speed 25.2 km/h; 59 of 60 stops served, 1 skipped (no valid stop position or route)
  Cost (routed estimate): 410 USD/day (drones 118, hubs 20, restocking 18, trucks 255) vs truck only 469 -> saving 58 USD/day (12.4%)
  ```

  SUMO also prints an `Answered with error ... invalid position` line for the one skipped stop.
- **`--backend gui`** shows the same day in `sumo-gui`: drones as coloured dots by flight phase,
  the truck on the streets, the hub and the depot. Press play if it does not start by itself.
  Add `--delay 0` to run at full speed.

What-if runs, for example a lower wage or background traffic:

```bash
airfreight plan examples/austin --wage 45
```

```bash
airfreight simulate examples/austin day_01 --backend sumo --traffic 4
```

`--wage 45` applies to that plan only; `inputs.json` is unchanged. `--traffic 4` adds a
background car every 4 s.

#### A complex case with zoning: a large non-uniform city

[examples/zoned_city/](../examples/zoned_city) is a synthetic city of 8 km radius (201 km²)
whose stops thin out from the centre as exp(−r / 3 km): from about 150 parcels/km²/day at the
centre to 10 at the edge, 32 on average. It is too large and too uneven for one plan, so
`plan` first divides it into zones ([Zoning non-uniform cities](#zoning-non-uniform-cities))
and plans each zone with its own inputs. It has no street map; the coordinates only anchor
latitude and longitude.

| file | content |
|---|---|
| `case.json` | service area (8 km radius), no map |
| `stops.csv` | three days of synthetic stops, Amazon address mix (about 4,000 stops a day) |
| `days/day_01.csv`, `days/day_02.csv` | two operating days |
| `inputs.json` | the default costs: driver wage 45 USD/h, 4 km drone range (flight limit 1.74 km one way, so a zone must cover at least 48 km²) |

Run these from the repository root:

```bash
airfreight case info examples/zoned_city
```

```bash
airfreight plan examples/zoned_city
```

```bash
airfreight simulate examples/zoned_city day_01
```

- **`plan`** zones the stops, plans each zone, and sites each zone's hubs (about 5 s):

  ```text
  Zoned plan: 2 zones; open 27 hubs in all, saving 6.94% of truck-only cost = 755 USD/day
  Zone 1: 83 km2, 53.2 parcels/km2/day, 60% of stops clearable: 13 hubs, saving 8.20%; ...
  Zone 2: 134 km2, 15.6 parcels/km2/day, 61% of stops clearable: 14 hubs, saving 4.76%; ...
  ```

  The dense centre (zone Z1) gets closer hubs and shorter radii for multi-parcel stops; the
  suburbs (Z2) get wider spacing. The planning map shades the zones, and its legend gives
  each zone's density, hubs and radii:

  ![Planning map of the zoned example](../examples/zoned_city_synthetic_plan.png)

- **`simulate ... day_01`** routes about 3,850 stops twice (with drones and truck only), so it
  takes about 2.5 minutes. The day flies 2,656 of 6,328 parcels from the 27 hubs, removes
  2,101 truck stops, cuts the trucks from 43 tours to 25, and saves 5.1% on the routed
  estimate, below the planned 6.9% for the reasons given in
  [Step 4](#step-4-daily-operation-simulation). There is no SUMO network, so use the default
  backend.

`plan` and `simulate` write into the case folder (`plan.json`, `hubs.csv`, `runs/`). To try
variations, copy the case first and run on the copy:

```bash
cp -R examples/zoned_city my_zoned_city
```

```bash
airfreight plan my_zoned_city --no-zoning
```

`--no-zoning` plans the whole city as one zone, for comparison. `--site lattice` sites hubs on
a hexagonal lattice instead; on this case it leaves a gap along the zone boundary, and the
day saves only 2.7%. To build such a case yourself, in Python:

```python
import airfreight as af
case = af.Case.create("my_city", name="My city", lat=30.27, lon=-97.74, radius_km=8, download=False)
case.synthetic_demand(days=3, operate_days=2, gradient_km=3, seed=0)
plan = case.plan()
```

With `radius_km=5` and `gradient_km=2`, the same steps give one zone: the 79 km² area is too
small to split into zones at least four flight ranges across.

### Your own city

Replace the centre and radius with your service area:

```bash
airfreight case create mycity --name "My city" --lat 30.2672 --lon -97.7431 --radius-km 1.5
```

```bash
airfreight case demand mycity --synthetic
```

```bash
airfreight plan mycity
```

```bash
airfreight simulate mycity day_01 --backend sumo
```

- **`case create`** writes the case folder `mycity/` and downloads the street map from
  OpenStreetMap. It measures the road circuity and builds the SUMO road network. The download
  can take several minutes, mostly for the SUMO network.
- **`case demand --synthetic`** writes synthetic stops. With real data, skip it and copy your
  own `stops.csv` and `days/*.csv` into the folder (format below).
- Before planning, set your costs in `mycity/inputs.json`.

The same steps from Python:

```python
from airfreight import Case
case = Case.create("mycity", name="My city", lat=30.2672, lon=-97.7431, radius_km=1.5)
case.synthetic_demand(days=5)              # or copy your stops.csv and days/*.csv in
plan = case.plan()                         # reads stops.csv and inputs.json
day = case.simulate("day_01", backend="sumo")
print(day.summary())
```

## Step 1: create a city case

```bash
airfreight case create DIR --lat LAT --lon LON [--radius-km 3] [--name NAME] [--depot-lat LAT --depot-lon LON] [--no-map] [--no-sumo]
airfreight case create DIR --builtin phoenix      # one of the ten built-in cities ('airfreight cities')
airfreight case map DIR [--force] [--no-sumo]     # download the map later, or again
airfreight case info DIR
```

The service area is the disc of `--radius-km` around the centre. `--no-map` creates the case
without internet access: planning and the `none` backend still work, with uniform synthetic
demand and the default circuity 1.4. `--no-sumo` downloads the street map but skips the SUMO
network, which only the `sumo` and `gui` backends need. A built-in city also copies its wages,
electricity price and demand density into the case.

The case folder:

```text
DIR/
  case.json      service area and map summary (edit depot or area here)
  inputs.json    costs and operating inputs (edit)
  stops.csv      past delivery stops, used to plan (yours or synthetic)
  days/          one stop table per operating day, e.g. day_01.csv
  map/           nodes.csv (street nodes), network.osm.xml, network.net.xml (SUMO)
  plan.json      the plan
  hubs.csv       hub locations: hub_id, x_km, y_km, lat, lon (for your own sites, give hub_id, lat, lon)
  runs/<day>/    assignment.csv, hub_load.csv, summary.json, summary.txt
```

`case.json`:

| key | default | meaning |
|---|---|---|
| `name`, `lat`, `lon`, `radius_km` | from `create` | name, centre and radius of the service area |
| `area_km2` | null | planning area [km²]; null means the disc, π × radius² |
| `depot_lat`, `depot_lon` | set by `create` | truck depot, where truck tours start and end. Give it with `case create --depot-lat ... --depot-lon ...`; otherwise `create` puts it `linehaul_km` (4 km) south of the centre. Edit it here to move it. Its distance from the centre is the line-haul the plan uses, replacing `linehaul_km` of `inputs.json` |
| `demand_density` | 32 | parcels per km² per day for synthetic demand |
| `use_measured_circuity` | true | plan and simulate with the circuity measured on the map |
| `map` | filled by the download | street nodes, street km, measured circuity, SUMO file paths |

Coordinates in a case are km east (`x_km`) and north (`y_km`) of the centre. Stop and hub files
may use `lat`/`lon` instead, and the case converts them.

## Step 2: demand and configuration

- **`stops.csv`**: past stops, one row per delivery stop. Several days are allowed, with a `day`
  column. The plan uses the address mix and the mean daily density. Format: see
  [Stop table](#stop-table-csv-plan-and-dispatch) below.
- **`days/*.csv`**: one file per day to operate, in the same format without `day`.
- **`inputs.json`**: costs and operating inputs. See [Costs and operating inputs](#costs-and-operating-inputs-json-or-flags-plan).
  The measured circuity is added unless `scenario_overrides` sets `zone__circuity`.

Without data, `airfreight case demand DIR --synthetic [--days 5] [--operate-days 1] [--density D]`
writes both kinds of file. Stops are placed on the street nodes, with the Amazon address mix.

## Step 3: drone service planning

```bash
airfreight plan DIR [--policy inverse_rule] [--site optimise|lattice] [--wage 65 ...]
```

This reads `stops.csv` and `inputs.json` and writes `plan.json` and `hubs.csv` into the case.
It also saves the planning map `<city>_<timestamp>_plan.png` in the current folder. Choose
another name with `--map FILE.png`, or skip it with `--no-map`. From Python, call
`case.plan_map()`. Flags override `inputs.json` for this plan only. The output is explained in
[What the plan reports](#what-the-plan-reports).

### Hub siting

The plan fixes how many hubs each zone opens; `hubs.csv` says where. By default (`--site
optimise`), hubs are placed to make the total drone flight distance to the parcels as small as
possible. It does this with Cooper's location–allocation heuristic, which is k-means adapted
to drones. It is implemented in [airfreight/hubs.py](hubs.py) (`optimise_network`).

**Inputs:** the planned hub count for the zone and the zone's demand points. Each eligible
parcel counts as one point, so a stop with three eligible parcels pulls three times as hard.

**The loop:**

1. **Start:** put the hubs on randomly chosen demand points (seed 0, so the result repeats).
2. **Assign:** give each parcel to its nearest hub, subject to two drone limits:
   - the hub must be within the one-way flight range (1.74 km here);
   - the full delivery-cycle workload must fit within the fleet's available drone-hours
     (maximum drones × opening hours × availability × utilization allowance).

   The farthest parcels choose first, so awkward points get a hub before the easy ones fill
   them up.
3. **Relocate:** move each hub to the geometric median of its parcels. That is the point with
   the smallest total straight-line distance, which is the flight cost, not the squared
   distance plain k-means uses.
4. Repeat steps 2–3 until the hubs stop moving (at most 60 rounds).
5. **Repair:** a final step rebalances loads, and the result is flagged infeasible if some
   parcel is still out of range or a hub is overloaded.

In a zoned plan each zone is sited on its own parcels, so the hubs nearest a zone boundary
end up just inside the zone. `--site lattice` instead lays a hexagonal lattice at the planned
density and drops hubs that serve no stop, as in the manuscript's replays on the Amazon
routes; on a zoned plan it can leave gaps along zone boundaries.

### Zoning non-uniform cities

The planning rules assume that density and the address mix are the same across the service
area. Before planning, `plan` therefore zones the stops (Section 4.4 of the manuscript) with
SKATER regionalization on a 1 km grid, and plans each zone with its own density and address
mix. Zoning is rough and only splits where it must:

- a zone is split only if more than 10% of its parcels lie in cells a factor of two or more
  from its median density, and the split is kept only if the two parts differ in density by
  more than a factor of two (the planner tolerates errors smaller than that);
- every zone spans at least four one-way flight ranges, an area of at least
  (4 × range)², 48 km² for the default 1.74 km, and holds at least 5% of the parcels, so that
  zone boundaries do not cut through the hubs' service areas.

A small or roughly uniform area is one zone, and you get an ordinary plan. Otherwise the plan
is a `ZonedPlan`: `plan.json` holds one plan per zone and the zone grid, the map shades the
zones, hubs are sited zone by zone (`hubs.csv` gains a `zone` column), and dispatch serves each
stop with the radii of its own zone. `--no-zoning` plans the whole area as one zone;
`--min-zone-ranges` changes the smallest zone.




The zoned example case in [Try it now](#try-it-now-two-example-cases) shows zoning at work.

## Step 4: daily operation simulation

```bash
airfreight simulate DIR DAY [--backend none|sumo|gui] [--max-hours H] [--traffic SECONDS] [--delay MS]
```

`DAY` is a file in `days/` (`day_01`) or a path. The simulation runs in five steps:

1. **Dispatch.** Each stop flies from its nearest hub if it is within its class's reach. Hubs are
   kept within their drone-hour capacity.
2. **Drones.** Every drone parcel is one out-and-back flight in the kinematic drone simulator.
   It includes climb, cruise, hover, battery swap, and a fleet sized per hub for the opening
   hours.
3. **Trucks.** The stops that keep a truck visit are routed from the depot with their
   remaining parcels and the truck capacity.
   - `none`: the routes are driven at the model's speed on straight lines × circuity.
   - `sumo`: the trucks also drive the SUMO road network, stopping at each stop for its service time.
   - `gui`: the same, shown in `sumo-gui`
     (see [Watch a day in the SUMO GUI](#watch-a-day-in-the-sumo-gui)).
   - `--traffic 2` adds background cars, one every 2 s.
4. **Truck-only day.** The same stops are routed for trucks alone.
5. **Cost.** The day's cost is costed with the plan's rates and compared with the truck-only
   day. It counts:
   - drone hours × hourly drone cost, including the operator share;
   - flight energy;
   - hub sites;
   - hub restocking (the plan's model term, not simulated);
   - truck hours × hourly truck cost, plus truck energy.

   Both truck days use the same router, so the saving is like for like. On the `sumo` backend
   the road measurements (km, hours, speed, stops served) are reported next to it.

Results go to `runs/<day>/`: `assignment.csv` (one row per stop), `hub_load.csv`, `summary.json`
and `summary.txt`.

The simulated saving is usually below the planned one; in the Austin example it is 12.4% against
17.2%. The router drives less per stop than the tour constant calibrated on the Amazon routes,
so removing a stop saves less. Sited hubs also leave some stops beyond the flight limit. A
stop SUMO cannot reach, or cannot stop on, is skipped and reported. Truck tours start and end
at the depot. SUMO needs the depot on its road map. When the depot lies outside the map, as in
the example (3 km away on a 1.5 km map), SUMO trucks start inside the district, and the road
measurements leave out the leg to the depot. The routed cost still includes it.

## Watch a day in the SUMO GUI

`--backend gui` runs the daily operation of step 4 in `sumo-gui`, so you can watch the plan at
work:

```bash
airfreight simulate examples/austin day_01 --backend gui
```

A `sumo-gui` window opens on the case's road network and the day starts. It shows:
- **drones** as dots coloured by flight phase: red flying out with a parcel, blue flying back,
  amber climbing or descending, green hovering over the drop;
- **flight trails**, the straight out-and-back paths, which clear when a drone lands;
- **delivery trucks** driving the streets from stop to stop, with their road trails;
- **hubs and the truck depot**, the depot drawn where trucks start;
- **a legend** pinned to a corner, with live counts of drones, trucks, and parcels delivered and
  queued.

Options:

| option | meaning |
|---|---|
| `--delay MS` | milliseconds per simulated second (default 30); `--delay 0` runs as fast as the computer allows |
| `--max-hours H` | stop after `H` simulated hours (default: hub opening hours + 4) |
| `--traffic SECONDS` | add background cars, one every `SECONDS`; smaller is more congested |
| `--seed N` | random seed |

Pan with the mouse, zoom with the wheel, and use the GUI's play, pause and step buttons. Close
the window to stop. The results are written to `runs/<day>/` as for the other backends. If you
stop early, the drones have not finished; the summary then marks the cost as not comparable.
The GUI needs SUMO (`brew install --cask sumo` on macOS, `sudo apt install sumo sumo-tools` on
Ubuntu). SUMO is found through `SUMO_HOME` or the `sumo-gui` binary on `PATH`.

## Example without a map: planning from stop files

The planner also works on plain stop files, with no case or map. This is useful for a quick
check of whether drones pay.
[examples/simple_district/](../examples/simple_district) is a 4 km x 4 km district (16 km²)
with about 320 stops and 515 parcels a day. Its address mix is drawn from the Amazon data. It
holds three input files:

| file | content |
|---|---|
| `stops.csv` | three days of past stops (961 rows), used to plan |
| `today.csv` | one day of stops (318 rows), to dispatch |
| `inputs.json` | costs and operating inputs: the defaults, with the driver wage set to 55 USD/h |

Each row of `stops.csv` is one delivery stop:

```text
stop_id,day,parcels,eligible,x_km,y_km
0,0,1,0,1.597,0.798
1,0,4,2,3.788,1.142
2,0,1,1,2.595,2.437
3,0,1,1,2.34,3.346
4,0,2,2,0.261,0.876
```

- Stop 0 has one parcel, too heavy to fly: truck only.
- Stop 1 has four parcels, two of which may fly. It is a *mixed* stop: the truck still calls.
- Stops 2–4 are *clearable*: a drone may carry every parcel, so flying them removes the truck visit.

Run these from the repository root:

**1. Plan.** This decides whether drones pay, how many hubs to open, and how far to fly each
kind of stop. It saves the plan and places the hubs.

```bash
airfreight plan examples/simple_district/stops.csv --area-km2 16 \
    --config examples/simple_district/inputs.json \
    --out examples/simple_district/plan.json --hubs-out examples/simple_district/hubs.csv
```

```text
District: 16.0 km2, 32.2 parcels/km2/day, 320 stops/day, 1.61 parcels/stop, 62.2% of stops clearable
Decision: open 2 hubs (Inverse rule (one radius per address class, Algorithm 1))
  saving 13.76% of truck-only cost = 143 USD/day (truck-only 1,039 USD/day)
  cell radius 1.60 km, flight limit 1.74 km
  parcels flown 52.3%, truck stops removed 61.9%, drone workload 3% of fleet capacity
Reach by address class (fly the eligible parcels of stops within this distance of a hub):
  clearable, 1 parcels: 1.74 km  (47.5% of stops)
  clearable, 2 parcels: 1.74 km  (10.5% of stops)
  clearable, 3 parcels: 1.74 km  (2.8% of stops)
  clearable, 4 parcels: 1.46 km  (1.1% of stops)
  clearable, 5 parcels: 1.26 km  (0.2% of stops)
  clearable, 6 parcels: 1.13 km  (0.1% of stops)
  mixed (some parcels too heavy): 0.45 km  (16.4% of stops)
Regime: trucks load-limited; restocking positive (each flight saves restocking); fleet capacity slack
Indicators: mixed-flight index I_M = 0.28; clearable stops not fully covered 2.3%
Recommendation: The two-radius rule suffices: clearable addresses to the cell edge or flight limit, ...
Policies (saving %, hubs):
  inverse_rule     13.76%    2
  two_radii        13.74%    2
  common_radius    11.51%    3
  all_eligible     11.51%    3
```

Read it as follows. Two hubs save 13.8% of the truck-only cost. Single-parcel clearable stops
are flown up to the 1.74 km flight limit. Clearable stops with more parcels are flown less far,
because each extra parcel costs a flight but the truck stop is saved only once. Mixed stops
keep their truck visit, so they are flown only within 0.45 km. The two-radius rule (one radius for
clearable, one for mixed stops) comes within 0.02 points of the inverse rule here, so the
recommendation says they suffice. A common radius for all eligible parcels saves 2.3 points
less, as does flying every eligible parcel (all eligible).

**2. Dispatch one day.** The plan's reach stays fixed; each of today's stops goes to the drone,
the truck, or both.

```bash
airfreight dispatch examples/simple_district/plan.json examples/simple_district/today.csv \
    --hubs examples/simple_district/hubs.csv \
    --out examples/simple_district/assignment.csv --hub-report examples/simple_district/hub_load.csv
```

```text
318 stops, 508 parcels: 226 by drone, 164 stops leave the truck route, 3 split, 154 truck stops remain
busiest hub at 2% of drone-hour capacity; 0 stops returned to the truck for capacity
```

Fewer stops leave the truck route on the day (52%) than in the plan (62%). Two hubs cannot
reach the whole square: its corners lie beyond the flight limit. The plan's figure assumes
every stop has a hub within the cell radius.

To make a larger case, `airfreight example --dir my_district` writes a 50 km² district with five
days of stops, today's stops and an `inputs.json`, and prints the commands to run.
`airfreight plan --amazon` plans on the built-in Amazon address mix (2021 LMRRC, all metros,
32 parcels/km²/day) without a stop file.

## Inputs and their formats

### Stop table (CSV): `plan` and `dispatch`

One row per delivery stop: an address that a truck would visit once. `plan` reads past stops,
which may span several days. `dispatch` reads one day's stops.

| column | required | type | meaning |
|---|---|---|---|
| `parcels` | yes | integer >= 1 | parcels delivered at the stop |
| `eligible` | yes | integer, 0 to `parcels` | how many of them a drone may carry (by weight and size) |
| `x_km`, `y_km` | for hubs and dispatch | number [km] | location in any planar frame |
| `lat`, `lon` (or `lng`) | instead of `x_km`, `y_km` | degrees | converted to km around the mean point |
| `day` | no | any label | the day of the stop; the density is the mean over days |
| `stop_id` | no | any label | copied to the assignment (row numbers otherwise) |

A stop is *clearable* when `eligible == parcels`: flying its parcels removes the truck visit. It
is *mixed* when `0 < eligible < parcels`: the truck still calls for the other parcels. Other
columns are ignored. `plan` without coordinates works when `--area-km2` is given, but then
cannot place hubs.

The demand density is the mean daily parcels divided by `--area-km2`. If no area is given, it is
the area of the convex hull of the stops. Give the area when you know it: a hull understates the
area of an irregular district. Stops with more than 10 parcels are pooled into one clearable and
one mixed class.

### Costs and operating inputs (JSON or flags): `plan`

`airfreight inputs` lists them, and `airfreight inputs --out inputs.json` writes them to a file
to edit. Pass the file with `--config`. Any flag overrides the file, e.g. `--wage 65` or
`--drones-per-operator 16`. Keys left out of the file keep their defaults, which are the
calibrated values of the manuscript (Section 5.4).

```json
{"wage": 55.0, "drones_per_operator": 8.0, "hub_cost_per_day": 20.0, "range_km": 4.0}
```

| key | default | meaning |
|---|---|---|
| `wage` | 45 | truck driver's loaded wage [USD/h] |
| `stop_time_s` | 44.01 | truck time per stop, whatever its parcel count [s] |
| `parcel_time_s` | 42.16 | truck time per parcel handed over [s] |
| `operator_wage` | 30 | drone operator's loaded wage [USD/h] |
| `drones_per_operator` | 8 | drones one operator supervises |
| `hub_cost_per_day` | 20 | cost of one hub site [USD/day] |
| `max_drones` (legacy: `aircraft_spaces`) | 60 | maximum drones based at each hub; an upper limit, not the number deployed |
| `open_hours` | 12 | daily operating window; with the fleet limit, availability, and utilization allowance, this sets usable drone-hours |
| `range_km` | 4 | drone round-trip range [km]; the one-way flight limit is range / (2 x 1.15) |
| `linehaul_km` | 4 | truck depot to district [km] |
| `tour_constant` | 1.0 | local driving per stop = 1.4 x constant x sqrt(parcels per stop / density) km; 1.0 fits the Amazon routes |
| `local_driving_s_per_stop` | null | measured driving time between stops [s]; when given, it sets `tour_constant` |
| `scenario_overrides` | {} | any other model parameter as `"group__name": value`, e.g. `{"truck__capacity": 200}`; see [params.py](params.py) |

The fleet limit applies to the complete delivery cycle: handling, flight, and
turnaround occupy a drone until it is ready for another delivery. Shared
takeoff/landing and ground-handling facilities are assumed to provide sufficient
throughput for the planned fleet. Their queues and airspace congestion are outside
the model; a departing drone does not reserve a shared pad throughout its trip.
The default limit of 60 is a nonbinding reference setting, not a recommendation
to deploy 60 drones per hub. Check individual hub workloads and schedules when
choosing a smaller practical fleet.

Use `--max-drones` on the planning CLI or `max_drones` in input JSON. For the
lower-level model, use `Scenario().vary(hub__max_drones=3)` and read
`scenario.hub.max_drones`. Existing `--aircraft-spaces`, `aircraft_spaces`, and
`hub__max_pads` inputs remain accepted. Dataclass serialization retains the
legacy field names so saved plans and experiments remain readable; they all
represent the same fleet limit. `SimResult.drone_shortfall` and the daily-operation
JSON field `drone_shortfall` report additional aircraft needed above that limit;
`pad_shortfall` remains a legacy name. The older `pad-limited` status code likewise means fleet-limited.

### Hub locations (CSV): `dispatch`

`plan --hubs-out` writes this file. You can also write your own, for example with existing
sites.

| column | meaning |
|---|---|
| `hub_id` | label (optional; row numbers otherwise) |
| `x_km`, `y_km` | location, in the same frame as the stop table |

### Plan options

| option | meaning |
|---|---|
| `--area-km2` | district area [km²] |
| `--max-hubs` | largest hub count tried (default: 0.8 per km², at least 1) |
| `--policy` | `inverse_rule` (default), its simplification `two_radii` (the two-radius rule), or a baseline: `common_radius`, `all_eligible` (always flies every eligible parcel, even at a loss; it has no truck-only option) |
| `--no-compare` | skip evaluating the other policies (faster) |
| `--site` | hub placement: `optimise` (default, location–allocation; see [Hub siting](#hub-siting)) or `lattice` (hexagonal lattice) |
| `--map FILE.png` | where to save the planning map (default `<name>_<timestamp>_plan.png` in the current folder; for stop files without a case, the name is the folder's) |
| `--no-map` | do not draw the planning map |
| `--no-zoning` | plan the whole area as one zone (default: zone first, see [Zoning](#zoning-non-uniform-cities)) |
| `--min-zone-ranges` | smallest zone, in one-way flight ranges on a side (default 4) |
| `--min-zone-km2` | smallest zone in km² (overrides `--min-zone-ranges`) |
| `--cell-km` | zoning grid cell (default 1 km) |

## Outputs

| file | from | content |
|---|---|---|
| `plan.json` | `plan --out` | the decision, hub count, reach for each (`n` parcels, `k` eligible) class, saving, regime, indicators, policy comparison, and the inputs used; read by `dispatch` |
| `hubs.csv` | `plan --hubs-out` | `hub_id`, `x_km`, `y_km` |
| `assignment.csv` | `dispatch --out` | per stop: `hub` (nearest), `distance_km`, `reach_km`, `flight_hours`, `returned_to_truck` (removed for fleet capacity), `drone_parcels`, `truck_parcels`, `mode` (`drone`: the truck visit is removed; `split`: drone and truck; `truck`) |
| `hub_load.csv` | `dispatch --hub-report` | per hub: `stops`, `flights`, `flight_hours`, `capacity_hours`, `utilization` |

The legacy `flight_hours` columns count full drone delivery cycles, including
fixed handling and turnaround time; `capacity_hours` is the usable fleet budget.
A stop flies when it is within the reach of its class from its nearest hub. If a hub's drone
workload exceeds its fleet capacity, stops go back to the truck, least saving per drone-hour first. Keep
the plan fixed from day to day. Re-plan when wages, supervision, costs or the address mix
change (Section 4.3 of the manuscript).

## Python

```python
import airfreight as af

stops = af.load_stops("stops.csv")
p = af.plan(af.Demand.from_stops(stops, area_km2=50), af.Inputs(wage=45))
print(p.summary())
p.reach_km(parcels=2, eligible=2)        # how far to fly a two-parcel clearable stop
hubs = af.site_hubs(p, stops)            # "optimise" (default) or method="lattice"
today = af.dispatch(p, af.load_stops("today.csv"), hubs)
today.assignment, today.hubs, today.summary
```

`af.plan_zones(stops, inputs)` zones the stops first and returns a `Plan` for a single zone or
a `ZonedPlan`; `site_hubs`, `dispatch` and `af.load_plan` accept both, and
`af.zone_stops(stops)` returns the zones alone.

`plan(..., policy=...)` also plans with the simplified rule (`two_radii`) and the baselines
(`common_radius`, `all_eligible`); `compare=False` skips evaluating them, which is faster for
what-if sweeps. [examples/plan_and_dispatch.py](../examples/plan_and_dispatch.py) runs the full
workflow and a wage-by-supervision sweep.

## What the plan reports

- **Decision**: whether any hub count from 1 to 0.8 per km² beats trucks only, the best count, and the saving.
- **Reach by address class**: the inverse rule flies clearable stops with few parcels farthest;
  mixed stops get the base radius, often near zero.
- **Regime**: whether trucks are load- or hours-limited, whether flights still save restocking
  trips, and whether fleet capacity binds. These change which simpler policy is safe.
- **Indicators and recommendation**: the mixed-flight index I_M and the share of clearable stops
  not fully covered, read against the paper's guidance table.

## Lower-level API: continuous-approximation assessment

```python
from airfreight import Scenario, switching, critical_mu
from airfreight.ca import drone_cost, truck_cost, radial_split

sc = Scenario().vary(
    zone__demand_density=90,       # parcels / km² / day
    zone__circuity=1.70,
    truck__parcels_per_stop=1.4,
    truck__wage=45.0,              # USD / hour
    drone__span_of_control=12,
)
result = switching(sc)
print(result.cost_truck_only, result.cost_with_drones)
print(result.introduce, result.S, result.exact_margin)
print(critical_mu(sc))
```

`switching()` compares truck-only service with an endpoint assigning every eligible parcel
to drones. `introduce`, `S > 1` and `exact_margin > 0` describe the same constrained endpoint
comparison. `margin` is an interior closed-form diagnostic and can disagree when a floor
binds. Use `exact_margin` for sweeps and roots. `delta_cost` is the authoritative
mixed-minus-truck cost, and `penalty` is the constrained drone cost incurred per original parcel.

The hub-density law `rho* ∝ delta^(2/3)` and the one-third site-cost share are exact only for
the unconstrained direct-replenishment objective. The implemented cost minimises the richer
piecewise replenishment objective and enforces range and drone-fleet workload floors. Truck costs
also enforce a continuous shift-duration bound.

Under independent per-parcel eligibility, a stop with `N` parcels disappears only if all
parcels fly: `q = 1 - E[(1-pi)^N]`. The default `1-(1-pi)^sigma` interpolates using mean
consolidation; it is not an identified stop-size distribution. The truck access saving is
proportional to `1-sqrt(q)`.

Only access terms have density exponents −1/2 (truck) and −1/3 (interior drone design).
Handling, line-haul and constrained hub charges remain. `critical_consolidation()` compares
handling components; it is not a system impossibility threshold. `dense_limit_sigma_crit()`
retains the other surviving terms.

## Lower-level API: hub design and drone simulation

`airfreight.hubs` provides a prescribed two-thirds density rule, lattice placement,
geometric-median relocation and workload balancing. Each hub's actual assigned sorties must
fit its productive aircraft-hour budget `eta * P * H_D * omega`; every assigned leg must
also fit the range. Inspect `evaluate_network()['feasible']`, `over_workload` and
`out_of_range`. The retained `site_capacity` and `over_capacity` fields are approximate
CA parcel-count diagnostics and cannot establish physical feasibility. These checks assess
fluid workload, while discrete aircraft scheduling and delivery-window feasibility require
simulation. The relocation heuristic supplies no global-optimality certificate and marks
unresolved designs as infeasible.
The checker rejects invalid nonfinite or nonpositive workload budgets, speeds and ranges;
availability and target utilisation must lie in `(0, 1]`.

```python
import numpy as np
from airfreight.hubs import lattice_network, balance_loads
from airfreight.sim import simulate_drones

points = np.random.default_rng(0).uniform(0, 2, (200, 2))
delta_air = len(points) / 4.0  # density of the parcels actually simulated
design = drone_cost(sc, delta_air)
network = balance_loads(sc, points, lattice_network(sc, points, design.rho))
simulation, fleet = simulate_drones(sc, network, points, dt=1.0)
cost = simulation.cost_breakdown(sc)
print(simulation.completed, cost['within_operating_window'])

# Replenishment is not dispatched by this drone-only simulation. Match boundaries:
theory_without_replenishment = design.cost_per_parcel - design.replenish_per_parcel
print(cost['total_per_parcel'], theory_without_replenishment)
```

Drone completion requires delivery, return and battery handling. Cost validity also checks
the busiest aircraft against the effective operating window; average utilisation can hide
an overloaded hub. For a fraction-day simulation, use `window_h=sc.hub.open_hours*day_fraction` in
`simulate_drones()`/`size_fleet()` and the same `day_fraction` in `cost_breakdown()`. `charge='busy'` matches fluid analytical costing;
`charge='fleet'` bills the installed fleet for its window; `charge='airborne'` omits handling
and is diagnostic only.

SUMO delivery trucks are parcel-capacitated, serve consolidated addresses, credit delivery
after dwell, and return to their depot. Output records skipped, capped and failed ground
demand. A completed drone fleet alone does not establish whole-system completion.

## Citation

The method is described in the accompanying paper:

> [TBD]

Please cite it when you use the package.
