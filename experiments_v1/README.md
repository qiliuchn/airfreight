# Experiments for *Fly Parcels to Remove Truck Stops*

This directory contains the experiments and figure scripts for the [short manuscript](../manuscript_short/main.tex) and its [online supplement](../manuscript_short/supplement.tex). The original script numbers are retained so results can be traced to the same files in [data](../data). Use the section numbers below for this version of the paper.

| Manuscript | Supplement | Experiment and source |
|---|---|---|
| 5.1 Coverage design for a single drone hub | S1–S3 | `exp20` evaluates analytically planned radii on constructed truck tours and searches for alternative radii using routed cost. `exp42` evaluates the grid of radius pairs for the two-class example on the first one-hub layout. |
| 5.2 Drone hub network design | S4 | `exp36` compares network designs across 14,000 analytical cases and has a separate routed check. `exp37` tests address composition at fixed eligibility, the split between per-stop and per-parcel handling, and changes in operating limits. |
| 5.3 Simulations in six cities | S5 | `exp39` plans a hub count and radii for each policy, then runs those plans on street networks in SUMO. The 60 runs cover six cities, two demand draws per city, and five policies. |
| 5.4 Validation with Amazon delivery data | S6 | `exp21`, `exp23`, `exp32`, and `exp38` produce the calibration, stop-removal tests, and zones. `exp22` estimates savings analytically. `exp33` replays plans on historical routes. `exp24` and `exp34` study daily operations. `exp40` and `exp41` test cost sensitivity and the entry condition. |

Supplement S1 defines the comparison policies, and S2 gives common inputs and the routed-cost evaluation. S3 also reports a **four-hub** check of radius ordering and supervision. Its data come from `exp15` and `exp35`, including the supervision panel in Section 5.4. The **one-hub** radius-pair figure in Section 5.1 uses `exp42`.

## Setup and saved results

Run the commands below from the repository root. They use the shared [airfreight package](../airfreight), [data](../data), and [figures](../figures). Recomputing an experiment updates those shared outputs. Tables in the two TeX files contain their values directly.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[sim]'
```

The saved result files support the redraws below. To recompute results from raw Amazon routes, download the public challenge data to the path the scripts expect. To execute the street simulations, install the SUMO binaries and run `./run.sh doctor`. The Paris GUI screenshot also requires a display.

```bash
aws s3 sync --no-sign-request s3://amazon-last-mile-challenges/almrrc2021/ data/lmrrc/almrrc2021/
```

The following shell function runs a copied script by module name. Define it once in the shell where you run the examples.

```bash
run_exp() { .venv/bin/python -m "experiments_v1.$1" "${@:2}"; }
```

## Recompute the experiments

**Amazon inputs.** These calibrations are shared by several experiments, including the street simulations. When working from raw inputs, run them first. A checkout with the saved calibrations can use those directly.

```bash
run_exp exp21_lmrrc_composition
run_exp exp23_lmrrc_stop_value
run_exp exp32_lmrrc_overview
run_exp exp38_lmrrc_zones
run_exp exp22_lmrrc_rule
```

**Sections 5.1 and 5.2.** The two `exp20` commands use synthetic and Amazon-calibrated handling times, respectively. The `--routed` runs evaluate selected cases on constructed tours. The 14,000-case sweep itself uses analytical costs.

```bash
run_exp exp20_multiclass_routing
run_exp exp20_multiclass_routing --calibrated
run_exp exp42_single_hub_two_class
run_exp exp36_multiclass_guidance
run_exp exp36_multiclass_guidance --routed
run_exp exp37_multiclass_targeted
run_exp exp37_multiclass_targeted --routed
```

**Supplement S3 supervision check.** Four replicates reproduce the demand draws used in the combined wage and supervision figure.

```bash
run_exp exp15_selective_coverage --replicates 4
run_exp exp35_two_class_factors
```

**Section 5.3.** The build step downloads missing street networks from OpenStreetMap and converts them for SUMO. To reproduce runs on the original roads, use the saved networks in `data/sumo/<city>_wide/`. Rebuilding from current maps can change the streets. Use `--table` to inspect saved results without rerunning the simulations.

```bash
run_exp exp39_city_rule_hubs --build
run_exp exp39_city_rule_hubs --replicates 2
run_exp exp39_city_rule_hubs --table
```

**Section 5.4.** After the Amazon input stage, run the replay, the alternative hub layout, the daily-operation comparisons, and the sensitivity analyses. The route replay uses the recorded stop order and historical travel times.

```bash
run_exp exp33_lmrrc_policy_replay
run_exp exp33_lmrrc_policy_replay --station-layout
run_exp exp24_lmrrc_daily
run_exp exp34_lmrrc_operation_policy
run_exp exp30_when_it_matters
run_exp exp40_lmrrc_cost_sensitivity
run_exp exp41_lmrrc_entry_check
```

## Figures

The following commands produce the four figures with layouts specific to the short manuscript. They write directly to `manuscript_short/figures/`.

| Output | Command | Inputs |
|---|---|---|
| `multiclass_layout.pdf` | `run_exp illustrate_short_multiclass_layout` | First layout and plans from `exp20` |
| `selective_routing_surface.pdf` | `run_exp plot_single_hub_two_class` | The one-hub result from `exp42` |
| `city_execution_validation.pdf`, `when_it_matters.pdf` | `run_exp plot_short_validation` | Saved outputs from `exp39`, `exp30`, `exp15`, and `exp35` |

Other figure generators write to the shared `figures/` directory. Copy the named PDF or PNG to `manuscript_short/figures/` after regenerating it, for example `cp figures/lmrrc_sqrt_law.pdf manuscript_short/figures/`. Copying the entire directory can overwrite the short manuscript's one-hub surface or combined supervision figure with a different version.

| Location | Output in `figures/` | Command |
|---|---|---|
| Introduction and Section 4 | `operations_schematic.pdf`, `rule_schematic.pdf`, `full_coverage.pdf` | `run_exp illustrate_operations`, `run_exp illustrate_rule_schematic`, `run_exp illustrate_full_coverage` |
| Section 5.2 | `multiclass_policies.pdf`, `multiclass_guidance.pdf` | `run_exp illustrate_multiclass_policies`, `run_exp exp36_multiclass_guidance --figure` |
| Section 5.3 | `city_rule_hubs_gallery.pdf` | `run_exp exp39_city_rule_hubs --figure` |
| Section 5.4 | `lmrrc_composition.pdf`, `lmrrc_zones.pdf` | `run_exp exp21_lmrrc_composition`, `run_exp exp38_lmrrc_zones --figure` |
| Section 5.4 | `lmrrc_sqrt_law.pdf`, `lmrrc_route_map.pdf` | `run_exp exp29_sqrt_law_figure` uses saved stop-removal results. `run_exp exp27_lmrrc_route_map` also needs raw route data. |
| Section 5.4 | `lmrrc_cost_sensitivity.pdf`, `lmrrc_operation.pdf` | `run_exp exp40_lmrrc_cost_sensitivity --figure`, `run_exp exp34_lmrrc_operation_policy --figure` |
| Supplement overview | `airfreight_architecture.pdf`, `airfreight_gui_paris_120min.png` | `run_exp illustrate_architecture`, `run_exp exp31_gui_snapshot` (Paris case network and SUMO GUI) |
| Supplement overview | `austin_central_plan.png`, `zoned_city_synthetic_plan.png` | `.venv/bin/airfreight plan examples/austin --map figures/austin_central_plan.png`, `.venv/bin/airfreight plan examples/zoned_city --map figures/zoned_city_synthetic_plan.png` |
| Supplement S6 | `lmrrc_stop_map.pdf` | `run_exp exp32_lmrrc_overview` |

Four scripts are retained for the functions used by other experiments. `exp19_parcel_count_rule.py` provides the class-specific tour evaluator. `exp18_selective_sumo.py` and `exp25_city_rule_sumo.py` supply street-network and simulation routines. `exp26_rule_and_hub_figures.py` supplies map-drawing helpers. Running their standalone experiments is unnecessary for this manuscript.
