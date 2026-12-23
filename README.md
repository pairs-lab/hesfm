# HESFM: Hierarchical Evidential Semantic-Functional Mapping for Uncertainty-Aware Robot Navigation

**Under review, 2026**

Paper (under review) | Video (with the submission)

![HESFM overview](docs/images/hesfm_overview.png)

*One evidential signal is carried from pixel to plan; nothing is thresholded into a hard label until
the last step.*

HESFM is a ROS Noetic package for uncertainty-aware semantic mapping and active exploration.

- **Evidential perception.** A SegFormer network with an evidential head outputs a per-pixel
  Dirichlet `α`, so the vacuity `u = C/S` comes with every label.
- **Evidential mapping.** Gaussian primitives, clustered within each predicted class, are
  integrated into a voxel map by a metric-bounded Bayesian kernel and fused by Dempster's rule.
- **Functional layer.** Traversability, obstacle risk and affordance corridors are read from the
  map state, not from a hand-written class-to-cost table.
- **Active exploration (HELIX).** A viewpoint planner that ranks loop-closure, object
  re-observation, semantic-uncertainty and frontier goals on the evidential map, with an offline
  ScanNet exploration benchmark.

## Table of Contents

1. [Installation](#installation)
2. [Data](#data)
3. [Run](#run)
4. [Evaluation](#evaluation)
5. [Training](#training)
6. [Configuration](#configuration)
7. [Code structure](#code-structure)
8. [Troubleshooting](#troubleshooting)
9. [Acknowledgement](#acknowledgement)
10. [Citation](#citation)
11. [Contact](#contact)
12. [License](#license)

## Installation

Tested on Ubuntu 20.04, ROS Noetic, an RTX 4070 Ti and CUDA 12.

1. Create a catkin workspace and clone the package.

   ```bash
   mkdir -p ~/hesfm_ws/src && cd ~/hesfm_ws/src
   git clone https://github.com/pairs-lab/hesfm.git
   ```

2. Install ROS and system dependencies.

   ```bash
   sudo apt install ros-noetic-desktop-full ros-noetic-pcl-ros ros-noetic-cv-bridge \
                    ros-noetic-nodelet ros-noetic-tf2-eigen ros-noetic-realsense2-camera
   sudo apt install libeigen3-dev libyaml-cpp-dev libgtest-dev python3-scipy python3-sklearn
   ```

3. Create the Python environment. The ROS nodes and the trainer share one interpreter, so it is
   built on the system Python with `--system-site-packages`. NumPy must stay below 2 for
   `cv_bridge`.

   ```bash
   uv venv --python /usr/bin/python3.8 --system-site-packages ~/.venvs/edl-train
   uv pip install --python ~/.venvs/edl-train/bin/python torch torchvision \
       --index-url https://download.pytorch.org/whl/cu124
   uv pip install --python ~/.venvs/edl-train/bin/python "numpy<2" transformers pillow \
       scipy matplotlib pyyaml scikit-learn safetensors tqdm gdown
   ```

4. Build.

   ```bash
   cd ~/hesfm_ws && source /opt/ros/noetic/setup.bash
   catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm -DCMAKE_BUILD_TYPE=Release -j$(nproc)
   source devel/setup.bash
   ```

5. Run the tests: 13 suites, 362 tests.

   ```bash
   SUITES="test_core test_primitives test_functional test_corridor test_helix_utility \
           test_helix_occupancy test_helix_planner test_helix_objects test_helix_sim \
           test_integration test_map_io test_uabki test_uncertainty"
   catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm $SUITES
   for t in $SUITES; do ./devel/lib/hesfm/$t --gtest_color=no || echo "FAILED: $t"; done
   ```

## Data

| Dataset | Used for | How to get it |
|---|---|---|
| RELLIS-3D | outdoor mapping benchmark, training | `scripts/datasets/download_datasets.sh [DATASET_ROOT]` |
| RUGD | outdoor training | same script |
| SUN RGB-D | indoor training (37 classes) | same script |
| ScanNet v2 | HELIX exploration benchmark | registration required; not covered by the script |

The default dataset root is `~/hesfm_dataset`.

## Run

| Launch file | Starts a camera | Segmentation | Use it for |
|---|---|---|---|
| `hesfm.launch` | yes, a RealSense D455 (`launch_camera:=false` to skip) | `segmentation_backend`, default `esanet_trt` | the full indoor stack: camera, mapper, costmap, RViz |
| `hesfm_evidential.launch` | no | `model:=esanet\|dformerv2\|segformer` | evidential perception and mapping on topics that already exist |
| `helix.launch` | as `hesfm.launch` | as `hesfm.launch` | the indoor stack plus the HELIX object layer and planner |

**Full indoor stack, live camera.**

```bash
roslaunch hesfm hesfm.launch
```

**Evidential pipeline, outdoor SegFormer.** `hesfm_evidential.launch` starts no camera: it
subscribes to `rgb_topic`, `depth_topic` and `info_topic`. `model:=segformer` switches the pipeline
to the outdoor configuration (7 classes at 0.2 m, `config/benchmark_rellis.yaml`).

```bash
roslaunch hesfm hesfm_evidential.launch model:=segformer \
    segformer_checkpoint:=$(rospack find hesfm)/checkpoints/segformer_b2_rellis7/last.pth
rosbag play --clock your_sequence.bag
```

The SegFormer node consumes RGB only; the cloud builder still needs registered depth and
`camera_info`. RELLIS-3D has no such depth image, so evaluate it offline (see
[Evaluation](#evaluation)).

**Active exploration (HELIX).**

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

Published topics:

| Topic | Type | Contents | Default |
|---|---|---|---|
| `/hesfm/semantic_image` | `sensor_msgs/Image` (mono8) | arg-max label | on |
| `/hesfm/semantic_probs` | `sensor_msgs/Image` (32FC*C*) | Dirichlet mean `α/S` | on |
| `/hesfm/semantic_uncertainty` | `sensor_msgs/Image` (32FC1) | vacuity `C/S` | on |
| `semantic_map` | `sensor_msgs/PointCloud2` | labelled map cloud | on |
| `evidential_map` | `sensor_msgs/PointCloud2` | label, confidence, vacuity, conflict, nav cost | on |
| `object_landmarks` | `hesfm/ObjectLandmarkArray` | sparse object landmarks with covariance (HELIX) | with `helix.launch` |
| `helix/goals`, `helix/top_goal` | `hesfm/HelixGoalArray`, `geometry_msgs/PoseStamped` | ranked viewpoints (HELIX) | with `helix.launch` |
| `affordance_corridors` | `visualization_msgs/MarkerArray` | affordance corridors | off |
| `primitives` | `visualization_msgs/MarkerArray` | Gaussian primitive ellipsoids | off |
| `uncertainty_map`, `uncertainty_cloud` | `sensor_msgs/PointCloud2` | per-cell vacuity | off |

The last four serialise the whole map every cycle. They are arguments of `hesfm.launch`:

```bash
roslaunch hesfm hesfm.launch publish_corridors:=true publish_primitives:=true
```

A tmux launcher is in `scripts/tmux_hesfm_pipeline.sh`; its variables are documented in the script
header.

## Evaluation

### Outdoor mapping (RELLIS-3D)

One map per sequence, every fifth annotated frame inserted, queries at the 0.05 m label-consistent
voxels of the whole sequence, an unobserved query counted as a miss, five folds pooled.

1. Precompute evidential frames by projecting the network's Dirichlet onto the LiDAR returns.
   `--gt-source` selects the reference annotation and must match the benchmark config.

   ```bash
   cd $(rospack find hesfm)/scripts
   ~/.venvs/edl-train/bin/python benchmark/rellis_precompute.py \
       --data-root ~/hesfm_dataset/Rellis-3D --seq 00004 --lidar os1 \
       --checkpoint ../checkpoints/segformer_b2_rellis7/last.pth \
       --out ~/hesfm_benchmark/frames_00004 \
       --frames annotated --scale 0.5 --fp16 \
       --gt-source image_projection      # or lidar_label for the stricter reference
   ```

2. Build the map and score it. A mismatch between the frames and `benchmark.gt_source` is a hard
   error.

   ```bash
   ~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark \
       --frames ~/hesfm_benchmark/frames_00004 \
       --config config/benchmark_rellis_imggt.yaml \
       --accumulate --input-stride 5 \
       --out ~/hesfm_benchmark/results/fold4.json
   ```

3. Pool the folds. Pool the confusion matrices; averaging per-fold mIoU understates the result by
   about 5 points because a class can be absent from one sequence.

   ```bash
   ~/.venvs/edl-train/bin/python benchmark/pool_folds.py \
       fold0=.../fold0.json ... fold4=.../fold4.json
   ```

**Results, matched protocol (2D image annotation, as the baselines use).** Five-fold
hold-one-sequence-out, Ouster scans, pooled confusion matrices.

| Method | puddle | object | paved | dirt | grass | veg. | mIoU ↑ | Acc ↑ | BS ↓ |
|---|---|---|---|---|---|---|---|---|---|
| S-CSM | 37.7 | 8.1 | 45.5 | 19.5 | 74.5 | 77.0 | 43.7 | 67.7 | 15.0 |
| S-BKI | 35.9 | 8.3 | 49.4 | 19.0 | 73.8 | 76.6 | 43.8 | 78.9 | 16.3 |
| SEE-CSOM | 36.5 | 10.0 | 51.5 | 18.6 | 74.0 | 77.2 | 44.6 | 80.0 | 14.1 |
| ConvBKI | 35.1 | 11.4 | <u>56.0</u> | 11.2 | 75.2 | 76.8 | 44.3 | 80.7 | 15.2 |
| EBS | 39.8 | 8.2 | 55.0 | 15.6 | 74.4 | 77.6 | 45.1 | 80.9 | 13.2 |
| E²-BKI | 44.8 | 10.7 | **57.9** | 16.1 | <u>75.3</u> | <u>79.2</u> | 47.3 | <u>83.5</u> | <u>13.0</u> |
| No-kernel control (ours) | **50.7** | <u>22.1</u> | 45.5 | **31.5** | 73.5 | 73.5 | <u>49.5</u> | 78.1 | – |
| **HESFM** (ours) | <u>48.2</u> | **27.9** | 47.4 | <u>26.6</u> | **75.8** | **81.6** | **51.3** | **85.9** | **10.9** |

The comparison is system-to-system: our front-end is SegFormer with an evidential head, the
baselines use LRASPP with an evidential head. The no-kernel control isolates the mapping layer
(identical input, voxel-majority vote, no kernel): against it the mapper adds 1.8 mIoU and 7.8 Acc
and loses on `puddle` and `dirt`.

**Stricter reference (3D LiDAR annotation).**

| Method | mIoU ↑ | Acc ↑ | BS ↓ |
|---|---|---|---|
| No-kernel control (ours) | 41.2 | 75.0 | – |
| **HESFM** (ours) | 44.2 | 82.2 | 14.1 |

The two RELLIS annotations disagree on about 14 % of projected returns. The thin and boundary
classes move most (`paved` 31 points, `water` 25, `object` 23), the large classes least (`grass`
1.6, `vegetation` 0.9).

**Ablations** (same protocol and pooling; each row removes one component).

| Configuration | mIoU ↑ | Δ |
|---|---|---|
| **Full (shipped)** | **41.7** | – |
| w/o metric support bound | 37.7 | −4.0 |
| w/o class-partitioned clustering | 41.2 | −0.5 |
| w/o conflict-driven splitting | 41.7 | ±0.0 |

The metric support bound is the load-bearing component; removing it also gives 4× the map cells
and 2.6× the runtime.

**Uncertainty sources (a negative result).** AUPRC<sub>vac</sub> measures how well a cell's
vacuity flags a wrong label; chance is 20.6.

| Sources fused | mIoU ↑ | Acc ↑ | ECE ↓ | BS ↓ | AUPRC<sub>vac</sub> ↑ |
|---|---|---|---|---|---|
| `u_evi` only | 42.4 | 81.5 | **17.7** | **13.7** | **33.6** |
| `+ u_coh` | **42.5** | **81.9** | 17.8 | 15.9 | 27.3 |
| `+ u_geo` | 41.5 | 81.7 | **17.7** | 16.7 | 23.3 |
| `+ u_tem` (full, shipped) | 41.7 | 81.7 | **17.7** | 16.7 | 23.4 |
| DST → weighted averaging | 42.4 | 81.6 | 18.1 | 13.9 | 22.5 |

Adding sources leaves mIoU flat and degrades the vacuity ranking. Dempster's rule makes the fused
vacuity the product `u_evi·u_coh·u_geo·u_tem`; on these frames `u_coh` is exactly 0 for 68.6 % of
points and `u_tem` for 30.8 %, so the fused value is exactly zero on 73.4 % of the map. For one
uncertainty number, use the evidential vacuity alone:

```bash
hesfm_benchmark --frames <dir> --config config/benchmark_rellis.yaml --accumulate --input-stride 5 \
    --set uncertainty.use_coherence=false \
    --set uncertainty.use_geometric=false \
    --set uncertainty.use_temporal=false
```

The four-source fusion stays the shipped default so that the numbers above match the system as
published.

Diagnostics:

```bash
# per-point front-end score, and the no-kernel voxel-majority control
~/.venvs/edl-train/bin/python benchmark/frontend_ceiling.py <frames_dir> --mode all
# where each class is lost between the frames and the map
~/.venvs/edl-train/bin/python benchmark/class_flow.py <frames_dir> 5
# the four uncertainty sources' distributions, from the mapper's own values
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark --frames <dir> --config <cfg> \
    --accumulate --input-stride 5 --out /tmp/r.json --dump-sources /tmp/sources.json
```

### HELIX exploration benchmark (ScanNet)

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

#### Mission-time protocol (experiment 2)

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

#### Published baselines and multi-room buildings (experiment 3)

Four published exploration planners run on the same map, executor and clock as HELIX-T. Each port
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
exact as well. Median planning time per cycle of HELIX-T without the landmark tiers (`abl_p3p4`) on an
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
validation buildings (its published defaults among them), HELIX-T none, and the twelve test buildings
ran once (5 starts x 2 seeds). Coverage AUC over the mission time, mean over the buildings, higher is
better; the difference is HELIX-T minus the method, paired by building, with a 95 % Student-t interval
and Holm-corrected p over the four published planners.

| Method | Coverage AUC | Final coverage | HELIX-T - method [95 % CI] | p (Holm) | Buildings HELIX-T ahead |
|---|---|---|---|---|---|
| HELIX-T (no landmark tiers) | **0.607** | **0.844** | – | – | – |
| FUEL | 0.429 | 0.645 | +0.179 [+0.126, +0.232] | < 0.001 | 12/12 |
| SSMI | 0.405 | 0.680 | +0.203 [+0.162, +0.243] | < 0.001 | 12/12 |
| NBVP | 0.340 | 0.565 | +0.267 [+0.231, +0.304] | < 0.001 | 12/12 |
| FALCON | 0.317 | 0.432 | +0.290 [+0.221, +0.359] | < 0.001 | 12/12 |
| Random walk (reference) | 0.386 | 0.593 | +0.221 [+0.189, +0.254] | – | 12/12 |
| Nearest frontier (reference) | 0.287 | 0.573 | +0.321 [+0.312, +0.329] | – | 12/12 |

Planning is free on this clock for every method. HELIX-T plans in a median of 1.4 s per cycle on four
threads (10 s on one loaded thread); with the four-thread planning time charged on the clock it still
leads every baseline in every building (post-hoc rescoring), but at single-thread speed FUEL leads.
FUEL and FALCON end their own missions early in most episodes: the pitched camera never sees above
1.9 m, so their remaining frontiers cannot be qualified.

### Gazebo worlds of three difficulty levels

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

### Figures and videos

`--dump-map` writes the map as CSV (`x,y,z,label,conf,vacuity,conflict`): one `map_final.csv`, and
a cumulative `bin_NNN.csv` per bin when `--bin-size` is given.

```bash
# map snapshots as the sequence accumulates
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark --frames <dir> --config <cfg> \
    --accumulate --input-stride 5 --bin-size 15 --out /tmp/r.json --dump-map ~/mapseq

# still figures: semantic, vacuity and conflict views
~/.venvs/edl-train/bin/python scripts/tools/render_map.py ~/mapseq/map_final.csv \
    --out-dir figures/ --view iso --elev 28 --azim 20 --crop=-40,40,-70,10 --min-cells 12 --legend

# videos (mp4 via OpenCV)
~/.venvs/edl-train/bin/python scripts/tools/make_video.py ~/mapseq \
    --kind build --mode semantic --out build.mp4 --crop=-40,40,-70,10 --min-cells 12
~/.venvs/edl-train/bin/python scripts/tools/make_video.py ~/mapseq \
    --kind orbit --mode vacuity --out orbit.mp4 --fps 24

# qualitative comparison: ground truth | no-kernel control | ours | our vacuity.
# Windows are ranked by our margin over the control; --worst shows where the control wins.
~/.venvs/edl-train/bin/python scripts/tools/qualitative_panel.py \
    <frames_dir> ~/mapseq/map_final.csv --out compare.png --win 30 --rank 8
```

## Training

One trainer covers both domains. Checkpoints are self-describing and load through
`scripts/evidential/ckpt_io.py`, which also absorbs NumPy and `transformers` version drift.

```bash
~/.venvs/edl-train/bin/python scripts/training/train_segformer_evidential.py \
    --data-root ~/hesfm_dataset/Rellis-3D/Rellis-3D --dataset rellis \
    --backbone nvidia/mit-b2 --split-train -4 --split-val 4 \
    --epochs 15 --batch-size 4 --grad-accum 4 --lr 6e-5 --crop-size 512 512 \
    --edl-mode vanilla --evidence softplus --edl-form log --amp \
    --out-dir checkpoints/segformer_b2_rellis7
```

Use `last.pth`, not `best.pth`: the validation split is the held-out sequence, so selecting on it
is selection on the test set.

## Configuration

Runtime parameters live in YAML; launch arguments set the topology only.

| File | Use |
|---|---|
| `config/hesfm_params.yaml` | indoor deployment defaults |
| `config/benchmark_rellis.yaml` | outdoor benchmark preset |
| `config/segformer_evidential_params.yaml` | RGB-only inference node |
| `config/helix_params.yaml` | HELIX planner |
| `config/helix_objects.yaml` | HELIX object layer |
| `config/helix_sim_scannet.yaml` | HELIX exploration benchmark protocol |

| Parameter | Meaning |
|---|---|
| `kernel.length_scale_mode` | `metric` (default), `adaptive` or `fixed` |
| `kernel.max_support_radius` | metric cap on a primitive's influence, in metres |
| `kernel.length_scale_min/max` | a Mahalanobis multiplier, not a distance |
| `primitives.class_partitioned` | K-means within each predicted class |
| `primitives.random_seed` | `-1` for nondeterministic |
| `functional.environment` | `indoor` or `outdoor`; scopes support-surface and doorway terms |
| `map.num_classes` | the Dirichlet prior is derived from this |

`kernel.length_scale` is a Mahalanobis multiplier. Copying a reference paper's 0.2 m into it gives
1.8 % map coverage.

## Code structure

| Module | Paper section | Contents |
|---|---|---|
| `scripts/evidential/`, `scripts/segformer_evidential_node.py` | Evidential perception | EDL heads, losses, checkpoint I/O, inference node |
| `src/hesfm_core/uncertainty.cpp` | Uncertainty decomposition | four sources, Dempster's rule |
| `src/hesfm_core/gaussian_primitives.cpp` | Primitives | class-partitioned K-means++ primitives |
| `src/hesfm_core/adaptive_kernel.cpp`, `semantic_map.cpp` | Uncertainty-aware BKI | metric-bounded kernel, voxel map |
| `src/hesfm_core/functional.cpp` | Functional layer | traversability, risk, corridors |
| `include/hesfm/helix_*.h`, `src/hesfm_core/helix_*.cpp` | HELIX | free-space layer, viewpoint utility, four-priority planner, object layer |
| `src/nodes/`, `src/nodelets/` | System | mapper, cloud, costmap, HELIX nodes |
| `src/tools/hesfm_benchmark.cpp` | Mapping evaluation | offline mapping benchmark |
| `src/tools/helix_sim/`, `src/tools/helix_sim_benchmark.cpp` | Exploration evaluation | ScanNet teleport simulator, policies, metrics |
| `scripts/tools/gazebo_model_levels.py`, `gazebo_assets.py`, `gazebo_levels.py`, `scannet_to_gazebo.py` | UAV simulation | Gazebo worlds of three difficulty levels: furnished from 3D models, or from scanned ScanNet rooms |
| `scripts/tools/gazebo_level_to_scan.py`, `helix_levels_results.py` | Exploration evaluation | a level as a benchmark scan; the results of the methods in the levels |
| `scripts/benchmark/` | Evaluation | dataset loaders, projection, pooling, grid driver, summarizer |
| `scripts/training/` | Training | trainers |
| `test/` | – | 13 gtest suites |

## Troubleshooting

- **A YAML change has no effect.** A launch-file `<param>` overrides a YAML value of the same
  name. Check the launch file first.
- **`cv_bridge` raises `KeyError` on a probability image.** Its encoding table stops at four
  channels. Per-class images are packed by hand; see `_imgmsg` in
  `scripts/segformer_evidential_node.py`.
- **A checkpoint will not load.** Load it through `scripts/evidential/ckpt_io.py`.
- **Map coverage is very low.** `kernel.length_scale_*` is a Mahalanobis multiplier; see
  [Configuration](#configuration).
- **A benchmark run prints `*** NOT COMPARABLE`.** A class had no ground truth in the evaluated
  window. Run a full sequence.

## Acknowledgement

This work builds on the Bayesian Kernel Inference mapping line, in particular S-BKI and its
evidential successors, whose protocols and baseline numbers we reproduce. The segmentation backbone
is SegFormer. The evaluation uses RELLIS-3D, RUGD, SUN RGB-D and ScanNet.

## Citation

```bibtex
@article{anonymous2026hesfm,
  title   = {HESFM: Hierarchical Evidential Semantic-Functional Mapping
             for Uncertainty-Aware Robot Navigation},
  author  = {Anonymous Authors},
  year    = {2026},
  note    = {Under review}
}
```

## Contact

Please open an issue on this repository.

## License

BSD 3-Clause. See [LICENSE](LICENSE).
