# HELIX: Active Exploration on the Evidential Map

HELIX is the viewpoint planner of this package. It ranks loop-closure, object re-observation,
semantic-uncertainty and frontier goals on the evidential map that the [HESFM mapper](README.md)
builds. This page holds its offline exploration benchmark and its Gazebo worlds. Installation and the
Python environment are those of the main README.

The papers describe two planners of this code.

| Planner | What it does | How to run it |
|---|---|---|
| WISE | flies to the viewpoint whose whole motion shows the most per second | `--policy abl_p3p4` with the lattice switches of [experiment 2](#mission-time-protocol-experiment-2) |
| PLUM | runs on top of WISE and returns to old places when their loop closures give back more usable map than they cost | the same with `--goal-rule "rule=usable"` |

HELIX-T in the older results below is the first version of WISE, which still had landmark goals.

- [Exploration benchmark on ScanNet](#helix-exploration-benchmark-scannet)
- [Usable map, when to go back](#usable-map-when-to-go-back)
- [Gazebo worlds of three difficulty levels](#gazebo-worlds-of-three-difficulty-levels)

**Run it on the robot.**

```bash
# with OpenVINS (camera and VIO on the robot)
roslaunch hesfm helix.launch map_frame:=global base_frame:=camera_link \
    cloud_frame:=camera_color_optical_frame
# without OpenVINS: the pose comes from TF of another odometry source
roslaunch hesfm helix.launch launch_ov_msckf:=false base_frame:=camera_link \
    cloud_frame:=camera_color_optical_frame
# hardware-free smoke test of the live stack (synthetic RGB-D room, private roscore)
~/.venvs/edl-train/bin/python scripts/tools/helix_live_smoke.py --out-dir /tmp/helix_smoke
```

## HELIX exploration benchmark (ScanNet)

![HELIX in a validation room](docs/images/helix_teaser.png)

*HELIX in a validation room: the final evidential map from above, by most likely class, and the
camera path coloured by the tier of the goal it flew to. Regenerate with
`scripts/tools/helix_figures.py`.*

A ROS-free teleport simulator renders ScanNet v2 meshes for a flying RGB-D camera (1.2 m height,
87 x 58 deg, 0.4-4.5 m, depth noise) and runs the same mapper, free-space layer and object layer for
every method. The semantic input (M2) is a bank of real network outputs on the real ScanNet frames,
moved to the simulated views by the nearest real view of each mesh vertex; `--semantic oracle`
gives ground-truth labels instead (M0). Methods: HELIX and its tier ablations, nearest frontier,
FUEL-style viewpoint coverage, an entropy signal and an oracle-feasible random walk, all on
identical input. Rooms are split into validation (`scene0019`, `0426`, `0549`) and test
(`scene0217`, `0304`, `0412`, `0414`, `0488`, `0568`, `0575`).

1. Prepare the scans: ground-truth cache, navigable grid and frozen start poses.

   ```bash
   export HELIX_SIM_SCANNET_ROOT=~/hesfm_dataset/ScanNet HELIX_SIM_CACHE_ROOT=~/hesfm_runs/helix_sim/cache
   ~/.venvs/edl-train/bin/python scripts/benchmark/helix_sim_prepare_all.py \
       --scannet-root $HELIX_SIM_SCANNET_ROOT --cache-root $HELIX_SIM_CACHE_ROOT \
       --binary ~/hesfm_ws/devel/lib/hesfm/helix_sim_benchmark \
       --starts-dir config/helix_sim --jobs 10 --table prepare_table.tsv
   ```

2. Build the evidence bank from the network outputs on every 10th real frame.

   ```bash
   ~/.venvs/edl-train/bin/python scripts/benchmark/helix_sim_bank.py \
       --checkpoint checkpoints/segformer_b2_sunrgbd37/last.pth --scenes all \
       --data-root ~/hesfm_dataset/ScanNet --bank-dir ~/hesfm_runs/helix_sim/bank
   ```

3. Freeze the binaries and run a grid (one directory per episode; finished episodes are skipped).

   ```bash
   scripts/benchmark/helix_sim_freeze.sh ~/hesfm_runs/helix_sim/bin/$(git rev-parse --short HEAD)
   source ~/hesfm_runs/helix_sim/bin/<hash>/env.sh
   "$HELIX_SIM_GRID" --root ~/hesfm_runs/helix_sim/runs/val \
       --scans "scene0019_00 scene0426_00 scene0549_00" --starts "0 1 2 3 4" --seeds "1 2" \
       --semantics bank --policies "helix_full nearest_frontier fuel_style random" --jobs 12
   ```

4. Summarize. Cov.Rate is the area under the coverage curve over 20 m of path; paired
   differences use a Student-t interval over per-room means; mIoU pools the confusion matrices.

   ```bash
   ~/.venvs/edl-train/bin/python "$HELIX_SIM_SUMMARIZE" ~/hesfm_runs/helix_sim/runs/val \
       --reference helix_full: --csv groups.csv --pairs-csv pairs.csv --episodes-csv episodes.csv
   ```

5. Paper tables and figures (values read from the files above).

   ```bash
   ~/.venvs/edl-train/bin/python scripts/tools/helix_results_to_paper.py table \
       --groups groups.csv --pairs pairs.csv --method "HELIX=helix_full:" \
       --method "Nearest frontier=nearest_frontier:" --reference HELIX --out results --name val
   ~/.venvs/edl-train/bin/python scripts/tools/helix_results_to_paper.py curves \
       --root ~/hesfm_runs/helix_sim/runs/val --method "HELIX=helix_full:" \
       --method "Nearest frontier=nearest_frontier:" --out results --name val
   ```

Test rooms (7 rooms x 5 starts x 2 seeds, run once). Cov.Rate: area under the surface-coverage
curve over 20 m of path, higher is better. Differences are paired by room, start and seed, with
95 % Student-t intervals over the 7 room means.

| Method | Cov.Rate | Difference to HELIX [95 % CI] |
|---|---|---|
| HELIX | 0.743 | – |
| Entropy signal (same planner) | 0.745 | +0.002 [−0.008, +0.012] |
| Nearest frontier (tuned) | 0.793 | +0.050 [+0.030, +0.071] |
| FUEL-style (tuned) | 0.776 | +0.033 [+0.019, +0.048] |
| Random (oracle-feasible) | 0.722 | −0.021 [−0.041, −0.001] |

On coverage per metre of path, the tuned frontier baselines are better than HELIX in this
benchmark, and the vacuity signal does no better than entropy. The landmark tiers do not change
coverage; they only act under simulated odometry drift, where they trigger loop-closure goals.

### Mission-time protocol (experiment 2)

`config/helix_sim_scannet_time.yaml` budgets 120 s of mission time on a clock fitted to flights of
a simulated quadrotor: 2.12 s per motion + path / 2.32 m/s + turn / 2.35 rad/s, planning free, one
frame per second also while turning. The semantic input is a multi-look bank (up to 16 real views
per vertex). The time-aware planner (HELIX-T) is `helix_full` with the lattice switches below.

```bash
# multi-look evidence bank (format 2) for a list of scans
~/.venvs/edl-train/bin/python scripts/benchmark/helix_sim_bank.py --format 2 \
    --checkpoint checkpoints/segformer_b2_sunrgbd37/last.pth --data-root ~/hesfm_dataset/ScanNet \
    --bank-dir ~/hesfm_runs/helix_sim/bank2 --scenes scene0316_00 scene0647_00
# one HELIX-T episode under the time protocol
export HELIX_SIM_BANK_ROOT=~/hesfm_runs/helix_sim/bank2
"$HELIX_SIM_GRID" --protocol time --root ~/hesfm_runs/helix_sim/runs/time --scans scene0549_00 \
    --starts 0 --seeds 1 --policies helix_full --semantics bank --jobs 1 --label h2 -- \
    --set helix.enable_lattice=true --set helix.rate_utility=true --set helix.path_frame_period=1.0 \
    --set helix.unknown_decay=0.5 --set helix.bonus_vacuity=0 --set helix.w_risk=0 --set helix.w_3d=0 \
    --set helix.body_collision=lethal_only --set helix.lattice_hit_weight=0.15 --set helix.lattice_novelty=0.1
# baselines with a random-walk continuation
"$HELIX_SIM_GRID" --protocol time ... --policies nearest_frontier -- --policy-set ranking=viewpoint,after=random
# primary metrics with Holm p-values, and a rescoring on other clocks
~/.venvs/edl-train/bin/python scripts/benchmark/helix_sim_summarize.py <roots> --reference helix_full:h2 \
    --holm nearest_frontier:<tag> fuel_style:<tag> random:<tag> helix_entropy:<tag> --clock-sweep
```

Test rooms of experiment 2 (20 new rooms x 5 starts x 2 seeds, run once). (A) pooled mIoU, (B)
coverage AUC over 0-120 s; differences to HELIX-T with 95 % intervals over rooms; a claim needs the
Holm-adjusted p (four comparisons per metric) below 0.05.

| Method | mIoU (A) | Difference [95 % CI] | Coverage AUC (B) | Difference [95 % CI] | p (Holm, B) |
|---|---|---|---|---|---|
| HELIX-T | 0.346 | – | 0.772 | – | – |
| Nearest frontier | 0.338 | −0.008 [−0.021, +0.004] | 0.689 | −0.083 [−0.122, −0.044] | 0.001 |
| FUEL-style | 0.340 | −0.006 [−0.013, +0.001] | 0.721 | −0.050 [−0.087, −0.013] | 0.031 |
| Random walk (oracle-feasible) | 0.360 | +0.014 [−0.000, +0.028] | 0.781 | +0.009 [−0.029, +0.047] | 0.615 |
| Entropy signal (same planner) | 0.345 | −0.001 [−0.005, +0.003] | 0.773 | +0.001 [−0.001, +0.003] | 0.608 |
| Random order over the same viewpoints | 0.353 | +0.006 [−0.006, +0.019] | 0.771 | −0.001 [−0.028, +0.027] | – |

![Coverage over mission time on the test rooms](docs/images/helix_test2_curves.png)

On the measured clock HELIX-T covers faster than both frontier baselines, but not faster than random
viewpoints, and the uncertainty signal changes nothing measurable. Without the per-motion term of
the clock, the lead over the frontier baselines vanishes.

### Published baselines and multi-room buildings (experiment 3)

Four published exploration planners run on the same map, executor and clock as WISE. Each port
keeps the decision of its method and replaces only the platform (camera, flight height, the clock
speeds in its cost, the executor).

| Policy | Method | Source | Where |
|---|---|---|---|
| `nbvp` | NBVP, receding-horizon next-best view (ICRA 2016) | released code 5c07657, Apache-2.0 | `src/tools/helix_sim/nbvp/` (own LICENSE and NOTICE) |
| `ssmi` | SSMI, semantic Shannon mutual information (T-RO 2023) | the paper's equations with the released defaults | `src/tools/helix_sim/ssmi_policy.cpp` |
| `fuel` | FUEL (RA-L 2021) | released code 662dd23, GPL-3.0 | a separate package, not in this repository |
| `falcon` | FALCON (T-RO 2025) | re-implemented from the paper (the release has no license) | a separate package, not in this repository |

A policy can end its own mission (`Policy::finished()`, stop reason `policy_finished`), and a goal can
cap the path flown to it (`Goal::max_path`). External policies link the benchmark library and call
`helix_sim::benchmarkMain` (`src/tools/helix_sim/benchmark_main.h`).

**Exact incremental scoring.** `--set helix.lattice_cache=true` keeps the first-pass ray statistics of
every lattice viewpoint and recomputes only those whose view the frames since the last plan can have
changed; the lattice is scored in parallel (`OMP_NUM_THREADS`) and merged in a fixed order. The
decisions are identical to the full computation (`--set helix.lattice_cache_check=true` recomputes and
compares every reused value). A bit mask of the known free voxels, always on, speeds up every ray and is
exact as well. Median planning time per cycle of WISE (`abl_p3p4`) on an
Intel i7-13700KF:

| Scene | Direct ray casting | + bit mask | + cache | + cache, 4 threads |
|---|---|---|---|---|
| ScanNet room, 13 m² | 0.66 s | 0.16 s | 0.13 s | 0.05 s |
| Generated corridor building, 171 m² | 21.35 s | 2.39 s | 1.36 s | 0.37 s |
| Generated ring building, 245 m² | 30.25 s | 3.08 s | 1.09 s | 0.37 s |
| Furnished world `level_hard`, 247 m² | 31.96 s | 3.16 s | 1.23 s | 0.42 s |

**Multi-room buildings.** `scripts/tools/gazebo_world_gen.py` draws furnished buildings from a seed:
`corridor` (3-6 rooms on a straight corridor) and `ring` (6-8 rooms around a loop), 1.5-2.2 m
corridors, 1.0-1.2 m doors, at most one dim and one textureless room, and checks every building (one
navigable component, passable doors).

```bash
# four validation and twelve test buildings, then export and prepare them for the simulator
python3 scripts/tools/gazebo_world_gen.py --family corridor --seeds 1001 1002 --assets <model dirs> \
    --textures <texture dirs> --base-world <empty.world> --out <worlds>/val
python3 scripts/tools/gazebo_level_to_scan.py --worlds <worlds>/val --level corridor_1001 --root <scan root> \
    --cache-root <cache> --tsv <scannetv2-labels.combined.tsv> --scan corridor_1001
devel/lib/hesfm/helix_sim_benchmark prepare --scan corridor_1001 --scannet-root <scan root> --cache-root <cache>
# one episode of a baseline on the measured clock
devel/lib/hesfm/helix_sim_benchmark run --scan corridor_1001 --start-index 0 --seed 1 --policy nbvp \
    --policy-set extension_range=2.0 --semantic oracle --config <config with bounds.margin_xy 34> \
    --scannet-root <scan root> --cache-root <cache> --budget-time-s 270 --starts <cache>/corridor_1001/starts.yaml
```

**Closed-loop flights.** With `--flight-link <folder>` a vehicle flies every motion of an episode. Its flight
times, its camera poses and the depth of its camera at the ticks of the mission clock replace the simulated
ones; the mission clock stops while the planner computes. `scripts/flight/helix_flight_node.py` flies the
motions with the PAIRS UAV stack (PX4 and Gazebo, true state as the estimate) and exchanges files with the
benchmark, so the benchmark needs no ROS.

```bash
python3 scripts/flight/helix_flight_node.py /dev/shm/flight &   # next to the running UAV stack
devel/lib/hesfm/helix_sim_benchmark run <options of the episode> --flight-link /dev/shm/flight
touch /dev/shm/flight/stop                                      # ends the node
```

The comparison was registered before it ran: every baseline got up to four configurations on the
validation buildings (its published defaults among them), WISE none, and the twelve test buildings
ran once (5 starts x 2 seeds). Coverage AUC over the mission time, mean over the buildings, higher is
better; the difference is WISE minus the method, paired by building, with a 95 % Student-t interval
and Holm-corrected p over the four published planners.

| Method | Coverage AUC | Final coverage | WISE - method [95 % CI] | p (Holm) | Buildings WISE ahead |
|---|---|---|---|---|---|
| WISE | **0.607** | **0.844** | – | – | – |
| FUEL | 0.429 | 0.645 | +0.179 [+0.126, +0.232] | < 0.001 | 12/12 |
| SSMI | 0.405 | 0.680 | +0.203 [+0.162, +0.243] | < 0.001 | 12/12 |
| NBVP | 0.340 | 0.565 | +0.267 [+0.231, +0.304] | < 0.001 | 12/12 |
| FALCON | 0.317 | 0.432 | +0.290 [+0.221, +0.359] | < 0.001 | 12/12 |
| Random walk (reference) | 0.386 | 0.593 | +0.221 [+0.189, +0.254] | – | 12/12 |
| Nearest frontier (reference) | 0.287 | 0.573 | +0.321 [+0.312, +0.329] | – | 12/12 |

Planning is free on this clock for every method. WISE plans in a median of 1.4 s per cycle on four
threads (10 s on one loaded thread); with the four-thread planning time charged on the clock it still
leads every baseline in every building (post-hoc rescoring), but at single-thread speed FUEL leads.
FUEL and FALCON end their own missions early in most episodes: the pitched camera never sees above
1.9 m, so their remaining frontiers cannot be qualified.

## Usable map, when to go back

The odometry of a robot drifts, so part of its map ends up in the wrong place. A surface is usable when it has been seen and lies
within a tolerance of its true place, 5 cm here. PLUM counts exploring and closing loops in this unit. It flies back to old
surface when the loop closures there are expected to return more usable surface than exploring would have found in the same time,
and otherwise it moves exactly like its explorer. The rule has no weight, no threshold and no timer.

```bash
devel/lib/hesfm/helix_sim_benchmark run <options of the episode> --policy abl_p3p4 --mapper-set benchmark.light_map=true \
    --loc "q_xy=3e-4;q_psi=2.5e-5;q_turn=6.6e-5;replays=8" --estimated-map --goal-rule "rule=usable;tolerance=0.05"
```

`--loc` gives the odometry noise (variance per metre and per radian of turning), runs the pose graph, and replays the flown path
with new noise. The result file holds the usable coverage of every replay for tolerances of 5, 10 and 20 cm. `--estimated-map`
lets the explorer plan on the drifting map, and `--host fuel_style` or `nearest_frontier` takes another explorer.

| `rule=` | Goes back | Parameter |
|---|---|---|
| `passive` | never, the explorer alone | |
| `usable` | PLUM, when the usable map gains more than it loses | |
| `timer` | after a fixed time | `interval` [s] |
| `detour` | when it delays the exploration by less than a bound | `max_delay` [s] |
| `threshold` | when the pose is less certain than a bound | `max_deviation` [m] |
| `trace` | when the weighted fall of the covariance exceeds the new surface per second | `trace_factor` |
| `pareto` | by the front of new surface and uncertainty | `priority` |
| `entropy` | when the entropy of path and map falls faster | |
| `virtual` | when the uncertainty of the mapped surface falls enough per second | `delay_weight` |

The back end is in `helix_localizer`, the belief and the forecast in `helix_usable_map`, the rules in `helix_usable_planner`.
[`explore_building.py`](scripts/rig/README.md#explore-a-recorded-floor-in-simulation) does all of this for a building that you
recorded yourself.

## Gazebo worlds of three difficulty levels

`scripts/tools/gazebo_model_levels.py` builds furnished Gazebo (classic) worlds for flights with a
simulated UAV. Rooms of a given type (office, living room, bedroom, kitchen, library, meeting room,
gym, storage) get furniture from open Gazebo models (the AWS RoboMaker small house, bookstore and
small warehouse worlds, MIT-0), placed by simple rules: against a wall with the back to it, in a
corner, in the middle, chairs around a table or in front of a desk, never in front of a door.
Floors and walls are textured meshes. Doors are 1.2 m (medium) or 1.0 m (hard): the x500 spans
0.77 m.

| Level | Layout | Rooms | Doors | Narrowest passage | Furniture | Free space | Check route |
|---|---|---|---|---|---|---|---|
| Easy | one living room | 1 | – | – | 8 | 33 m² | 20.5 m |
| Medium | a 2.0 m corridor | 3 | 3 | 1.2 m (doors) | 28 | 106 m² | 24.9 m |
| Hard | a 1.65 m loop corridor with a 4 m dead end and wardrobes in it; neighbouring rooms open into each other; a dim bedroom and a textureless library | 8 | 13 | 1.0 m (doors, wardrobes) | 66 | 302 m² | 109.5 m |

![The three levels in Gazebo](docs/images/gazebo_levels_3d.jpg)

*The three levels in Gazebo, rendered by a camera in the simulator.*

![The three levels from above](docs/images/gazebo_levels_top.jpg)

*The three levels from straight above, at one scale: Gazebo renders from a camera far above with a
narrow lens, so nearly orthographic. The generator also writes a schematic plan with the check route
(`levels_top.png`).*

```bash
# furniture: the ros1 branch of the AWS RoboMaker worlds
for w in small-house bookstore small-warehouse; do
  git clone --depth 1 -b ros1 https://github.com/aws-robotics/aws-robomaker-$w-world.git; done
~/.venvs/edl-train/bin/python scripts/tools/gazebo_model_levels.py \
    --assets aws-robomaker-*-world/models \
    --textures aws-robomaker-*-world/models /usr/share/gazebo-11/media/materials/textures \
    --out ~/gazebo_levels --base-world <a world file of your UAV simulator>
GAZEBO_MODEL_PATH=~/gazebo_levels/models:$GAZEBO_MODEL_PATH gazebo ~/gazebo_levels/hard.world
```

Each level also comes with `<level>.json` (rooms, furniture with semantic classes and poses, doors,
start pose, a check route through every door, a safety box) and `<level>_grid.npz` (free space and
clearance at flight height, 5 cm cells). `scripts/tools/gazebo_levels.py` builds the same layouts
from the scanned validation rooms of the benchmark instead (`scannet_to_gazebo.py` bakes each
scan's colours into a texture).

The simulated x500 (Gazebo with PX4 SITL, ground-truth state estimate, goals every 0.2 m) flew the
check route of every level through every door: easy 9 of 9 motions, medium 10 of 10, hard 49 of 49.
The true path kept at least 0.425 m from every obstacle at flight height (UAV radius 0.38 m).

**HELIX in the levels.** `scripts/tools/gazebo_level_to_scan.py` exports a level as a ScanNet-like
scan (one labelled mesh, one instance per piece of furniture, the check route as camera poses), so
the HELIX teleport benchmark can explore it. Each method ran 10 episodes per level (5 starts x 2
seeds) on the measured mission clock, with ground-truth semantics. Coverage AUC over the mission,
higher is better:

| Level | Mission | HELIX-T | Nearest frontier | FUEL-style | Random walk | Random lattice | HELIX-T w/o landmark tiers* |
|---|---|---|---|---|---|---|---|
| Easy (1 room) | 120 s | **0.754** | 0.587 | 0.681 | 0.722 | 0.742 | 0.747 |
| Medium (3 rooms) | 240 s | 0.707 | 0.482 | 0.592 | 0.590 | 0.561 | **0.737** |
| Hard (8 rooms) | 360 s | 0.265 | 0.251 | 0.353 | 0.294 | 0.253 | **0.555** |

In the easy and medium levels HELIX-T beats both frontier baselines and the random walk (paired over
the 5 starts, Holm-adjusted p < 0.05). In the hard level 83 % of its goals are loop closures, so
FUEL-style is faster (+0.088). *Added after the first hard results. The hard level (27.5 x 26.1 m)
needs a larger map box than the benchmark default (+-12 m around the start): its runs use
`bounds.margin_xy: 28`.

```bash
~/.venvs/edl-train/bin/python scripts/tools/gazebo_level_to_scan.py --worlds ~/gazebo_levels \
    --level hard --root ~/levels_root --cache-root ~/levels_cache \
    --tsv <ScanNet>/scannetv2-labels.combined.tsv
helix_sim_benchmark prepare --scan level_hard --scannet-root ~/levels_root --cache-root ~/levels_cache
# grid as for ScanNet: --protocol time --semantics oracle, run args --budget-time-s 360
#   --starts ~/levels_cache/level_hard/starts.yaml; then the table and curves:
~/.venvs/edl-train/bin/python scripts/tools/helix_levels_results.py --runs <grid root> \
    --groups easy=<groups.csv> --groups medium=<groups.csv> --groups hard=<groups.csv> --out <dir>
```
