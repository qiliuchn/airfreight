<h1 align="center">Fly Parcels to Remove Truck Stops</h1>

<h3 align="center">The Economics of Selective Drone Delivery</h3>


<p align="center">
<strong>
  <a href="https://arxiv.org/abs/2612.09382">Read the paper</a> ·
  <a href="supplement.pdf">Supplementary material</a> ·
  <a href="experiments_v1/README.md">Reproduce the experiments</a> ·
  <a href="airfreight/README.md">Use the airfreight package</a>
</strong>
</p>

![Drone hub network](assets/drone_hub_network_with_background.png)
<p align="center">
  <sub><strong>Figure 1: Illustration of the drone hub network described in the paper.</strong></sub>
</p>

Commercial drone delivery is expanding across urban markets, with Amazon Prime Air serving 10 U.S. metropolitan areas in 2026 and Meituan having launched 70 delivery routes in cities including Shenzhen, Shanghai, and Dubai.

This study develops a continuous-approximation model that uses this difference to decide whether to introduce drones, how many fixed hubs to operate, and how far drones should serve each kind of address. Trucks make multi-stop tours and ground vehicles replenish the hubs. Each drone carries one parcel per round trip. The model compares the total cost of serving the same demand with trucks alone and with a combined truck–drone service.

![intro](assets/city_rule_hubs_gallery.png)
<p align="center">
  <sub><strong>Figure 2: Simulation tests on six cities.</strong></sub>
</p>

## Findings

1. **Fly parcels to remove truck stops.** An address is *clearable* when every parcel destined for it can go by drone. Flying the only parcel at an address eliminates a truck visit in one flight. If three parcels must fly to eliminate the visit, the same stop saving is spread over three flights. The **inverse parcel-count rule** gives the optimal service radius for each address class in the model. Clearable addresses receive at least as wide a radius as addresses that still need a truck. Among clearable addresses, those with fewer parcels receive at least as wide a radius as those with more. The **two-radius rule** applies the same principle using just two distance limits, one for each group.

2. **The longest radius can cover the entire hub area while other radii remain short.** For the inverse rule, the paper proves that the longest radius reaches the edge of each modeled hub cell when drone service saves money, the optimal hub density is below its upper limit, and the same constraint uniquely determines truck tours before and after drones enter. The class with the longest radius can then be served throughout the district. Other classes may be economical only near a hub. The experiments also find wide coverage under the two-radius and common-radius rules. With a discrete choice of hub counts, flight range can be the limiting factor. Across 10,914 active inverse-rule designs, the longest radius reached the cell edge in 9,744 and the flight limit in 1,170.

3. **Greater selectivity can mean fewer flights, fewer hubs, and lower total cost.** One optimized district illustrates the “cherry-picking” effect. Moving from flying every eligible parcel to the two-radius rule and then to the inverse rule, the network used **10, 8, and 6 hubs**. The share of flown parcels going to single-parcel clearable addresses rose from **37% to 52% to 66%**. The first design cost 0.8% more than truck-only service, while the other two saved 2.6% and 3.1%. Each remaining hub served a larger area, but fewer costly flights went to addresses where they saved little truck work. The hub-count pattern held, allowing ties, in all 10,361 synthetic cases where both proposed rules chose to deploy drones.

4. **Coverage can be planned in advance and used for daily dispatch.** A carrier can use delivery records from representative days to choose a hub count and service radii for each zone. On the delivery day, the parcels at each address and its distance from the hub determine which parcels fly. On held-out Amazon routes, radii planned from 39 days of records performed nearly as well as radii recalculated from each day’s address mix. Even choosing the best radii tested *after seeing that day’s replay costs* added only 0.08–0.14 percentage points of savings at the two wages tested with route consolidation.

5. **Separate radii matter most near the point where a common radius starts to pay.** Even with the same share of eligible parcels, drones can eliminate many truck stops if those parcels go to clearable addresses, or few if most go to addresses that still need trucks. Near break-even, this distinction can determine whether to open hubs at all. The Amazon replays reproduced the tent-shaped advantage found in the synthetic tests. As the truck wage rose from 35 to 45 to 65 USD per hour, the inverse rule’s advantage over a common radius rose from 0.37 to 2.04 percentage points of truck-only cost, then fell to 0.86 points. At the higher wage, even flights that leave a truck stop in place can save enough driver time to pay.

6. **Two radii capture most of the benefit when few clearable addresses need a shorter radius.** In that setting, a separate distance limit for each parcel count changes few delivery decisions. Across 3,052 Amazon route replays at a truck wage of 45 USD per hour, eight drones per operator, and a daily hub cost of 50 USD, the inverse and two-radius rules saved **2.35% and 2.01%** of truck-only cost. A common radius saved **0.31%**, and flying every eligible parcel increased cost by **5.47%**. These pooled results assume that a lighter truck workload permits route consolidation. The replay approximates its benefit by reducing depot travel in proportion to the parcels removed.

7. **The split between time per stop and time per parcel changes the network decision.** When parking and serving an address take substantial fixed time, eliminating the whole visit is especially valuable. When handling each parcel takes longer, transferring even one parcel saves driver time, so a common radius becomes more competitive. Higher truck wages raise the value of the work saved, while allowing one operator to supervise more drones lowers flight costs. Higher daily hub costs make it harder for a network to recover its fixed costs, particularly at low demand.

![inverse rule illustration](assets/austin_central_plan.png)
<p align="center">
  <sub><strong>Figure 3: Inverse rule design for a single drone hub</strong></sub>
</p>



## Experiments

| Paper section | Experiment | How the policies are evaluated |
|---|---|---|
| 5.1 · Coverage design for a single drone hub | Synthetic districts with a fixed hub | Compare planned radii with radii selected by searching over costs on constructed truck tours. |
| 5.2 · Drone hub network design | 14,000 synthetic planning cases | Compare analytical costs as each policy selects its hub count and coverage. Additional tests evaluate selected cases on constructed tours. |
| 5.3 · Simulations in six cities | Bergen, Phoenix, San Francisco, Paris, Tokyo, and Shenzhen | Execute planned deliveries on OpenStreetMap street networks in SUMO. Both proposed rules cost less than the three baselines across all 12 demand draws. |
| 5.4 · Validation with Amazon delivery data | 9,164 recorded routes across five U.S. metropolitan areas | Replay plans on the 3,052 routes with historical travel times, preserving the driver’s recorded order among the remaining stops. |

The baselines are truck-only delivery, a common drone radius for all address classes, and drone delivery of every eligible parcel. The Amazon replays use observed truck routes and travel times. Drone eligibility, flights, and costs are modeled. To assess how route consolidation affects savings, the study compares keeping depot travel unchanged with reducing it in proportion to the parcels transferred to drones.

We test the proposed rules on Amazon delivery data by replaying Amazon delivery routes.
![Amazon replays](assets/lmrrc_route_map.png)
<p align="center">
  <sub><strong>Figure 4: Test by replays of Amazon delivery routes.</strong></sub>
</p>


## The `airfreight` Python package

`airfreight` implements the paper’s coverage rules for planning a drone network and assigning daily deliveries. It takes historical delivery stops, parcel counts, drone eligibility, and local operating costs as inputs.

![architecture](assets/airfreight_architecture.png)
<p align="center">
  <sub><strong>Figure 5. Architecture of airfreight</strong></sub>
</p>

- **Plan a network.** Compare the inverse and two-radius rules with truck-only delivery and simpler drone policies. For each policy, the planner estimates total cost. If drones are economical, it recommends how many hubs to open and how far to fly each address class. With stop coordinates, it can also suggest hub locations.
- **Dispatch a delivery day.** Apply the planned radii to the parcels at each address. The dispatcher reports which parcels fly, which stops trucks still need to visit, and how much of each hub’s available drone time the assignments use.
- **Simulate operations.** For a city case, simulate drone flights and truck tours on the same clock and compare the day’s cost with truck-only delivery. The optional SUMO backend runs trucks on an OpenStreetMap street network. Its graphical interface shows truck routes and drone flights as they unfold.

### Set up the environment

From the repository root (the directory containing `pyproject.toml`), use Python 3.10 or later to create a virtual environment. The base installation supports the planning and dispatch example below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m airfreight --help
```

These commands use a macOS or Linux shell. In Windows PowerShell, use `py -3 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. In a new terminal, activate the environment again before running the examples.

### Plan a network and dispatch one day

The [example district](examples/simple_district) includes historical stops for planning, operating costs, and a separate day of deliveries. Run both steps from the repository root.

```bash
mkdir -p demo-output
python -m airfreight plan examples/simple_district/stops.csv \
    --area-km2 16 --config examples/simple_district/inputs.json --no-map \
    --out demo-output/plan.json --hubs-out demo-output/hubs.csv

python -m airfreight dispatch demo-output/plan.json examples/simple_district/today.csv \
    --hubs demo-output/hubs.csv --out demo-output/assignment.csv
```

The planner recommends two hubs for the example district. The dispatcher reads that plan and the hub locations, assigns 226 of the day’s 508 parcels to drones, and eliminates 164 of 318 truck stops. Open `demo-output/assignment.csv` to see the assignments by stop.

### Use your own delivery records

1. **Prepare the stop files.** Use one row per truck stop on each delivery day. Record the total parcel count in `parcels` and the number within the drone’s size and weight limits in `eligible`. Include `x_km` and `y_km` in the same coordinate system for historical and daily stops so the dispatcher can measure distances to the planned hubs. If the historical file spans multiple days, include a `day` column so the planner can calculate average daily demand.
2. **Set local costs and operating limits.** Run `python -m airfreight inputs --out demo-output/inputs.json` to write an editable configuration. Set the driver wage in USD per hour, the daily cost per hub, the number of drones each operator can supervise, and the maximum fleet per hub.
3. **Apply the plan.** In the example commands, substitute your historical stop file, service area in km², and configuration when running `plan`. Then run `dispatch` for each new day using its stop file and the saved plan and hubs. The [package guide](airfreight/README.md) gives all input fields and units.

### Simulate a delivery day on city streets

To use the street simulator, install the optional Python dependencies with `python -m pip install -e '.[sim]'` in the activated environment. Install the [Eclipse SUMO application](https://eclipse.dev/sumo/) separately and check that `sumo --version` runs. The [Austin example](examples/austin) includes a street network and one day of deliveries.

```bash
python -m airfreight plan examples/austin --no-map
python -m airfreight simulate examples/austin day_01 --backend sumo
```

The first command saves the plan in the Austin case folder. The second simulates that day’s truck tours and drone flights and writes the results under `examples/austin/runs/day_01/`. Use `--backend gui` in a graphical session to watch the same deliveries on the map.

### Reproduce the paper’s experiments

To inspect the saved Amazon planning results for Section 5.4, run:

```bash
.venv/bin/python -m experiments_v1.exp22_lmrrc_rule --table
```

The [experiment guide](experiments_v1/README.md) maps the scripts to the paper and Supplement S1–S6. It includes commands for regenerating figures, downloading the raw Amazon challenge data, and setting up SUMO.
