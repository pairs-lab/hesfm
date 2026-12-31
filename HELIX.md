# HELIX: Exploration with WISE and PLUM

HELIX is the exploration part of this package. A flying robot with a depth camera decides where to look next while the
[HESFM mapper](README.md) builds its map. It consists of two planners.

| Planner | Paper | Question that it answers |
|---|---|---|
| **WISE** | Whole-Motion Information per Second for Exploration | Where should a robot fly next? |
| **PLUM** | Pricing Loop Closures by the Usable Map in Autonomous Exploration | When should a robot go back to repair its map? |

**The planners have their own repository, [pairs-lab/helix](https://github.com/pairs-lab/helix).** It needs no ROS, reproduces the
tables of both papers and flies your own buildings. This page covers what lives here, the ROS node, the simulator on the
HESFM map and the Gazebo worlds.

![Maps of the explorer alone and of PLUM at half of the mission](docs/images/helix_plum.jpg)

*Two flights with the same odometry noise. Blue surface is within 5 cm of its true place, orange surface is not.*

- [How they work](#how-they-work)
- [Quick start](#quick-start)
- [On the robot](#on-the-robot)
- [Results](#results)
- [Simulator](#simulator)
- [Gazebo worlds](#gazebo-worlds)

## How they work

**WISE** rates a viewpoint by the information of all frames on the way to it, divided by the time of the motion. The time comes
from a clock that was fitted to flights of a simulated quadrotor, where every stop costs 2.12 s. It scores a full lattice of
viewpoints at every step.

**PLUM** runs on top of WISE. A surface is usable when it has been seen and lies within a tolerance of its true place, 5 cm here.
PLUM flies back to an old place when the loop closures there are expected to return more usable surface than exploring would find
in the same time. The rule has no weight, no threshold and no timer.

## Quick start

Build the package as described in the [README](README.md) and install `trimesh`. The commands make a furnished building from a
seed and let WISE alone and PLUM explore it with the same drift.

```bash
source ~/hesfm_ws/devel/setup.bash && cd ~/hesfm_ws/src/hesfm
for w in small-house bookstore small-warehouse; do                     # furniture, MIT-0
  git clone --depth 1 -b ros1 https://github.com/aws-robotics/aws-robomaker-$w-world.git ~/furniture/aws-robomaker-$w-world; done
mkdir -p ~/buildings && echo '<sdf version="1.6"><world name="base"><model name="ground_plane"></model></world></sdf>' > ~/buildings/base.world

python3 scripts/tools/gazebo_world_gen.py --family corridor --seeds 7 --out ~/buildings/worlds --base-world ~/buildings/base.world \
    --assets ~/furniture/*/models --textures ~/furniture/*/models /usr/share/gazebo-11/media/materials/textures
python3 scripts/tools/gazebo_level_to_scan.py --worlds ~/buildings/worlds --level corridor_7 --scan corridor_7 \
    --root ~/buildings/root --cache-root ~/buildings/cache --tsv <ScanNet>/scannetv2-labels.combined.tsv
rosrun hesfm helix_sim_benchmark prepare --scan corridor_7 --scannet-root ~/buildings/root --cache-root ~/buildings/cache
python3 scripts/rig/explore_building.py ~/buildings corridor_7 --starts 1
```

The last command prints how much of the building each planner has seen and how much of it is usable, and draws both paths. The
families are `corridor` (3 to 6 rooms), `ring` (6 to 8 rooms around a loop), `wing` and `block` (14 to 18 rooms). A building that you
recorded yourself works as well, see [Explore a recorded floor](scripts/rig/README.md#explore-a-recorded-floor-in-simulation).

## On the robot

```bash
# with OpenVINS (camera and VIO on the robot)
roslaunch hesfm helix.launch map_frame:=global base_frame:=camera_link cloud_frame:=camera_color_optical_frame
# the pose comes from the TF of another odometry source
roslaunch hesfm helix.launch launch_ov_msckf:=false base_frame:=camera_link cloud_frame:=camera_color_optical_frame
# test without hardware, a synthetic RGB-D room and its own roscore
python3 scripts/tools/helix_live_smoke.py --out-dir /tmp/helix_smoke
```

The node runs the first version of the planner, with landmark goals. WISE and PLUM have been flown in simulation only, not on a real
robot.

## Results

All planners read the same map and fly on the same clock. Coverage AUC is the coverage averaged over the mission. **Bold** is the best
value, <ins>underlined</ins> the second.

### Where to fly next

Twelve generated buildings with three to eight rooms, never used for tuning, 120 missions per planner.

| Planner | Coverage AUC ↑ | Final coverage ↑ | Planning time per step |
|---|---|---|---|
| Nearest frontier | 0.287 | 0.573 | 0.03 s |
| FALCON | 0.317 | 0.432 | 8.33 s |
| NBVP | 0.340 | 0.565 | 0.08 s |
| Random walk | 0.386 | 0.593 | – |
| SSMI, rule of the paper | 0.405 | 0.680 | 0.22 s |
| FUEL | 0.429 | 0.645 | 0.01 s |
| SSMI, rule of the released code | <ins>0.536</ins> | <ins>0.781</ins> | 0.14 s |
| **WISE (ours)** | **0.607** | **0.844** | 0.38 s |

WISE is first in all 12 buildings, also when the planning time counts. The published planners are ports that stop at every goal. Our
FALCON is not optimized, so its planning time does not describe the original.

![FUEL and WISE explore a scanned museum floor](docs/images/helix_wise.jpg)

Coverage AUC in the other scenes. In single rooms, random viewpoints are as fast as planned ones. The lead of WISE over a random walk
grows with the size of the scene.

| Planner | 20 rooms | World, 1 room | World, 3 rooms | World, 8 rooms | Apartment | Castle hall | Museum floor |
|---|---|---|---|---|---|---|---|
| Nearest frontier | 0.719 | 0.587 | 0.482 | 0.251 | 0.355 | 0.412 | 0.244 |
| FALCON | 0.610 | 0.679 | 0.610 | 0.124 | 0.274 | 0.495 | 0.291 |
| NBVP | 0.608 | 0.745 | 0.602 | 0.262 | 0.140 | 0.552 | 0.281 |
| Random walk | **0.781** | 0.722 | 0.590 | 0.294 | 0.519 | 0.431 | 0.274 |
| SSMI, rule of the paper | 0.770 | 0.736 | 0.642 | 0.287 | 0.452 | 0.504 | 0.276 |
| FUEL | 0.733 | 0.680 | 0.596 | 0.246 | 0.368 | 0.522 | 0.386 |
| SSMI, rule of the released code | 0.767 | **0.748** | <ins>0.686</ins> | <ins>0.455</ins> | <ins>0.558</ins> | <ins>0.620</ins> | <ins>0.446</ins> |
| **WISE (ours)** | <ins>0.772</ins> | <ins>0.747</ins> | **0.737** | **0.555** | **0.658** | **0.654** | **0.494** |

### When to go back

Usable coverage at 5 cm, averaged over the mission, in 32 generated buildings that were drawn after all methods were frozen. All rules
run on WISE. The lead is the mean over three levels of drift and tolerances of 5, 10 and 20 cm, with its 95 % interval.

| Rule | `rule=` | Goes back | Low drift ↑ | Medium drift ↑ | High drift ↑ | Lead of PLUM |
|---|---|---|---|---|---|---|
| WISE alone | `passive` | never | 0.437 | 0.370 | 0.123 | +0.034 ± 0.007 |
| Timer | `timer` | after a fixed time | <ins>0.468</ins> | <ins>0.429</ins> | 0.152 | +0.014 ± 0.005 |
| Detour | `detour` | when it delays the exploration by less than a bound | 0.422 | 0.395 | <ins>0.167</ins> | +0.048 ± 0.007 |
| Threshold | `threshold` | when the pose is less certain than a bound | 0.455 | 0.416 | <ins>0.167</ins> | +0.027 ± 0.005 |
| Trace | `trace` | when the weighted covariance falls faster than new surface comes | 0.467 | 0.424 | 0.163 | +0.019 ± 0.006 |
| Pareto | `pareto` | by the front of new surface and uncertainty | 0.400 | 0.379 | 0.160 | +0.062 ± 0.006 |
| Entropy | `entropy` | when the entropy of path and map falls faster | 0.439 | 0.375 | 0.127 | +0.031 ± 0.007 |
| Virtual map | `virtual` | when the uncertainty of the mapped surface falls enough per second | 0.464 | 0.405 | 0.157 | +0.021 ± 0.005 |
| **PLUM (ours)** | `usable` | when the usable map gains more than it loses | **0.479** | **0.438** | **0.171** | – |

- PLUM sees less of the building than WISE alone, so WISE stays better when the accuracy of the map does not matter.
- With the planning time on the clock, the gain over WISE alone at medium drift falls from 0.068 to 0.048.
- In a simulated yard with false loop closures, four other rules are ahead.

### What did not help

The first version of HELIX also flew to landmarks and rated the uncertainty of the semantic map. In eight further buildings,
landmark goals lower the coverage AUC of WISE by 0.195, and the uncertainty changes nothing measurable. Both are switched off.

## Simulator

`helix_sim_benchmark` renders a building for a camera with 87 x 58 degrees at 1.2 m height, runs the HESFM mapper on the images and
moves the robot on the measured clock. It needs no ROS master. `helix_sim_benchmark run --help` lists all options.

```bash
B=~/buildings
SCENE="--scan corridor_7 --start-index 0 --seed 1 --scannet-root $B/root --cache-root $B/cache --starts $B/cache/corridor_7/starts.yaml
  --config $B/config/helix_sim_scannet_time.yaml --semantic oracle --budget-time-s 270 --out $B/runs"     # explore_building.py wrote the config
WISE="--policy abl_p3p4"
for s in enable_lattice=true rate_utility=true path_frame_period=1.0 unknown_decay=0.5 bonus_vacuity=0 w_risk=0 w_3d=0 \
         body_collision=lethal_only lattice_hit_weight=0.15 lattice_novelty=0.1 lattice_cache=true; do WISE="$WISE --set helix.$s"; done
DRIFT="--mapper-set benchmark.light_map=true --estimated-map --loc q_xy=3e-4;q_psi=2.5e-5;q_turn=6.58e-5;replays=8"   # medium

rosrun hesfm helix_sim_benchmark run $SCENE $WISE --tag wise                                                   # WISE without drift
rosrun hesfm helix_sim_benchmark run $SCENE $WISE --tag plum $DRIFT --goal-rule "rule=usable;tolerance=0.05"   # PLUM
rosrun hesfm helix_sim_benchmark run $SCENE --policy ssmi --policy-set select=release                          # a published planner
```

| `--policy` | Planner | Source |
|---|---|---|
| `abl_p3p4` with the switches above | WISE | ours |
| `ssmi` | SSMI (T-RO 2023), `--policy-set select=release` for the rule of its released code | implemented from the paper |
| `nbvp` | NBVP (ICRA 2016) | ported from the released code, Apache-2.0, `src/tools/helix_sim/nbvp/` |
| `fuel_style` | viewpoints that cover frontier clusters, in the style of FUEL | implemented here |
| `nearest_frontier`, `random` | the nearest frontier, a random walk | implemented here |

The ports of FUEL and FALCON need GPL-3.0 code or a solver with its own terms and are not in this repository.

**Planning time.** A bit mask of the free space and a cache of the lattice (`lattice_cache=true`) speed up WISE without changing a
decision. Median time per step in seconds on an idle Intel i7-13700KF.

| Scene | Area | Direct ray casting | + bit mask | + cache | + cache, 4 threads |
|---|---|---|---|---|---|
| ScanNet room | 13 m² | 0.19 | 0.06 | 0.05 | 0.03 |
| World, 1 room | 33 m² | 1.51 | 0.26 | 0.22 | 0.08 |
| World, 3 rooms | 93 m² | 5.46 | 0.68 | 0.38 | 0.15 |
| Corridor building | 171 m² | 7.16 | 1.15 | 0.47 | 0.21 |
| Ring building | 245 m² | 9.03 | 1.55 | 0.38 | 0.21 |
| World, 8 rooms | 247 m² | 9.82 | 1.55 | 0.42 | 0.23 |

**ScanNet rooms.** With `--semantic bank`, the labels come from a network that ran on the real images.

```bash
export HELIX_SIM_SCANNET_ROOT=<ScanNet> HELIX_SIM_CACHE_ROOT=~/helix/cache HELIX_SIM_BANK_ROOT=~/helix/bank
python3 scripts/benchmark/helix_sim_prepare_all.py --scannet-root $HELIX_SIM_SCANNET_ROOT --cache-root $HELIX_SIM_CACHE_ROOT \
    --binary ~/hesfm_ws/devel/lib/hesfm/helix_sim_benchmark --starts-dir config/helix_sim --jobs 10
python3 scripts/benchmark/helix_sim_bank.py --format 2 --checkpoint <checkpoint> --data-root $HELIX_SIM_SCANNET_ROOT \
    --bank-dir $HELIX_SIM_BANK_ROOT --scenes scene0316_00 scene0647_00
```

**A flying vehicle in the loop.** With `--flight-link <folder>` a vehicle flies every motion of a mission. Its flight times, its poses and
its depth images replace the simulated ones, and the mission clock stops while the planner computes.

```bash
python3 scripts/flight/helix_flight_node.py /dev/shm/flight &   # next to the running UAV stack (PX4 and Gazebo)
rosrun hesfm helix_sim_benchmark run $SCENE $WISE --flight-link /dev/shm/flight
touch /dev/shm/flight/stop                                      # ends the node
```

## Gazebo worlds

`scripts/tools/gazebo_model_levels.py` builds three furnished worlds for flights with a simulated UAV. The furniture comes from the AWS
RoboMaker worlds and never stands in front of a door. The x500 of PX4 spans 0.77 m and has flown the check route of every
world through every door.

| World | Layout | Rooms | Doors | Narrowest passage | Furniture | Free space | Check route |
|---|---|---|---|---|---|---|---|
| Easy | one living room | 1 | – | – | 8 | 33 m² | 20.5 m |
| Medium | a 2.0 m corridor | 3 | 3 | 1.2 m | 28 | 106 m² | 24.9 m |
| Hard | a 1.65 m loop corridor with a dead end, a dim bedroom and a library without texture | 8 | 13 | 1.0 m | 66 | 302 m² | 109.5 m |

![The three worlds in Gazebo](docs/images/gazebo_levels_3d.jpg)

```bash
python3 scripts/tools/gazebo_model_levels.py --out ~/gazebo_levels --base-world <a world file of your UAV simulator> \
    --assets ~/furniture/*/models --textures ~/furniture/*/models /usr/share/gazebo-11/media/materials/textures
GAZEBO_MODEL_PATH=~/gazebo_levels/models:$GAZEBO_MODEL_PATH gazebo ~/gazebo_levels/hard.world
```

Each world comes with a `.json` file (rooms, furniture with classes and poses, doors, start, check route) and a `_grid.npz` file (free
space at flight height in cells of 5 cm). `gazebo_level_to_scan.py` turns a world into a building of the simulator, as in the quick start.
