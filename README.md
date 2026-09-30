<h1 align="center">HESFM</h1>
<h3 align="center">Hierarchical Evidential Semantic-Functional Mapping<br/>for Uncertainty-Aware Robot Navigation</h3>

<p align="center">
  <b>Anonymous Authors</b><br/>
  <i>Under review, 2026</i>
</p>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/paper-under%20review-b31b1b" alt="paper"/></a>
  <a href="#installation"><img src="https://img.shields.io/badge/ROS-Noetic-22314E?logo=ros&logoColor=white" alt="ROS Noetic"/></a>
  <img src="https://img.shields.io/badge/Ubuntu-20.04-E95420?logo=ubuntu&logoColor=white" alt="Ubuntu 20.04"/>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17"/>
  <img src="https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.4"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue" alt="license"/></a>
  <img src="https://img.shields.io/badge/tests-121%20passing-brightgreen" alt="tests"/>
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#run">Run</a> &nbsp;·&nbsp;
  <a href="#benchmark">Benchmark</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="https://github.com/pairs-lab/hesfm/issues">Issues</a>
</p>

<p align="center">
  <img src="docs/images/hesfm_overview.png" alt="HESFM pipeline overview" width="900"/>
</p>

## Overview

HESFM is a ROS Noetic package for uncertainty-aware semantic mapping. **One evidential signal is
carried from pixel to plan** — nothing is thresholded into a hard label until the very last step.

| Stage | What it produces | Where |
|---|---|---|
| 1. Evidential perception | a per-pixel Dirichlet `α`, so vacuity `u = C/S` comes free with the label | `scripts/segformer_evidential_node.py` |
| 2. Uncertainty decomposition | four sources — evidential, coherence, geometric, temporal — fused by Dempster–Shafer | `src/hesfm_core/uncertainty.cpp` |
| 3. Anisotropic primitives | Gaussian primitives clustered within each predicted class | `src/hesfm_core/gaussian_primitives.cpp` |
| 4. Uncertainty-aware BKI | a fractional-anisotropy-gated, **metric-bounded** kernel integrates them into the map | `src/hesfm_core/adaptive_kernel.cpp` |
| 5. Functional layer | traversability, obstacle risk and affordance corridors read from the map state, not from a hand-written class-to-cost table | `src/hesfm_core/functional.cpp` |

### Quick start

```bash
# build (assumes ROS Noetic; full instructions under Installation)
mkdir -p ~/hesfm_ws/src && cd ~/hesfm_ws/src
git clone https://github.com/pairs-lab/hesfm.git
cd ~/hesfm_ws && source /opt/ros/noetic/setup.bash
catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm -DCMAKE_BUILD_TYPE=Release -j$(nproc)
source devel/setup.bash

# reproduce the headline table on one RELLIS-3D fold.
# Needs precomputed evidential frames; see Benchmark for how to make them.
# Paths below are relative to ~/hesfm_ws.
./devel/lib/hesfm/hesfm_benchmark --frames <frames_dir> \
    --config src/hesfm/config/benchmark_rellis_imggt.yaml \
    --accumulate --input-stride 5 --out /tmp/fold.json
```

## Table of Contents

1. [Results](#results)
2. [Installation](#installation)
3. [Run](#run)
4. [Benchmark](#benchmark)
5. [Training](#training)
6. [Configuration](#configuration)
7. [Repository layout](#repository-layout)
8. [Troubleshooting](#troubleshooting)
9. [Acknowledgement](#acknowledgement)
10. [Citation](#citation)
11. [License](#license)

## Results

RELLIS-3D, five-fold hold-one-sequence-out, Ouster scans, confusion matrices pooled across folds
before computing IoU.

**Which ground truth.** RELLIS ships two independent annotations: a 2D image annotation
(`pylon_camera_node_label_color`) and a 3D per-point LiDAR annotation
(`os1_cloud_node_semantickitti_label_id`). They disagree on ~14% of projected returns, so the choice
changes the numbers materially. The BKI baselines use the **2D** annotation — E²-BKI's released code
reads only `pylon_camera_node_label_color`, never references the 3D annotation, and its documented
data layout does not include it. We report both.

### Matched protocol (the 2D annotation, as the baselines use)

| Method | puddle | object | paved | dirt | grass | veg. | **mIoU** ↑ | **Acc** ↑ | BS ↓ |
|---|---|---|---|---|---|---|---|---|---|
| S-CSM | 37.7 | 8.1 | 45.5 | 19.5 | 74.5 | 77.0 | 43.7 | 67.7 | 15.0 |
| S-BKI | 35.9 | 8.3 | 49.4 | 19.0 | 73.8 | 76.6 | 43.8 | 78.9 | 16.3 |
| SEE-CSOM | 36.5 | 10.0 | 51.5 | 18.6 | 74.0 | 77.2 | 44.6 | 80.0 | 14.1 |
| ConvBKI | 35.1 | 11.4 | <u>56.0</u> | 11.2 | 75.2 | 76.8 | 44.3 | 80.7 | 15.2 |
| EBS | 39.8 | 8.2 | 55.0 | 15.6 | 74.4 | 77.6 | 45.1 | 80.9 | 13.2 |
| E²-BKI | 44.8 | 10.7 | **57.9** | 16.1 | <u>75.3</u> | <u>79.2</u> | 47.3 | <u>83.5</u> | <u>13.0</u> |
| No-kernel control *(ours)* | **50.7** | <u>22.1</u> | 45.5 | **31.5** | 73.5 | 73.5 | <u>49.5</u> | 78.1 | – |
| **HESFM** *(ours)* | <u>48.2</u> | **27.9** | 47.4 | <u>26.6</u> | **75.8** | **81.6** | **51.3** | **85.9** | **10.9** |

**+4.0 mIoU, +2.4 Acc and −2.1 Brier over E²-BKI**, leading five of six classes. The margins are
largest on the two rarest: `object` +17.2 and `dirt` +10.5.

### Stricter reference (the 3D LiDAR annotation)

| Method | mIoU ↑ | Acc ↑ | BS ↓ |
|---|---|---|---|
| No-kernel control *(ours)* | 41.2 | 75.0 | – |
| **HESFM** *(ours)* | 44.2 | 82.2 | 14.1 |

Scoring the *same* predictions against the 3D annotation moves `paved` by 31 points, `water` by 25
and `object` by 23, while `grass` moves 1.6 and `vegetation` 0.9. The thin and boundary classes
collapse and the large homogeneous ones do not, which is the signature of annotation disagreement.
This is the harder number and where the remaining work is.

**Read the comparison honestly.** It is **system-to-system, not mapper-to-mapper**: our front-end is
SegFormer+EDL against the baselines' LRASPP+EDL, so part of the margin is the stronger backbone. The
row that isolates the mapping layer is the **no-kernel control** — identical input, accumulated by
voxel-majority vote with no kernel and no inference. Against it the mapper is worth **+1.8 mIoU and
+7.8 Acc**, and it *loses* to plain accumulation on `puddle` and `dirt`.

### Ablations

Same protocol, same pooling. Each row removes one component of the shipped system.

| Configuration | mIoU ↑ | Δ |
|---|---|---|
| **Full (shipped)** | **41.7** | — |
| w/o metric support bound | 37.7 | −4.0 |
| w/o class-partitioned clustering | 41.2 | −0.5 |
| w/o conflict-driven splitting | 41.7 | ±0.0 |

The metric support bound is the load-bearing component: removing it also produces 4× the map cells
and 2.6× the runtime. Conflict-driven splitting changes nothing on any fold — we report the null
rather than omit the row.

#### Uncertainty sources: a negative result

HESFM decomposes vacuity into four sources and fuses them by Dempster–Shafer combination. We ablated
every source. **It does not work, and the table says so.** AUPRC<sub>vac</sub> is how well a map
cell's own vacuity flags a *wrong* label — the thing the decomposition exists to provide; chance is
20.6.

| Sources fused | mIoU ↑ | Acc ↑ | ECE ↓ | BS ↓ | AUPRC<sub>vac</sub> ↑ |
|---|---|---|---|---|---|
| `u_evi` only | 42.4 | 81.5 | **17.7** | **13.7** | **33.6** |
| `+ u_coh` | **42.5** | **81.9** | 17.8 | 15.9 | 27.3 |
| `+ u_geo` | 41.5 | 81.7 | **17.7** | 16.7 | 23.3 |
| `+ u_tem` (full, shipped) | 41.7 | 81.7 | **17.7** | 16.7 | 23.4 |
| DST → weighted averaging | 42.4 | 81.6 | 18.1 | 13.9 | 22.5 |

Adding sources leaves mIoU flat and **monotonically degrades the vacuity**: 33.6 → 27.3 → 23.3 → 23.4.
The mechanism is the product. Dempster's rule makes the fused vacuity
`u_evi·u_coh·u_geo·u_tem`, every factor in [0,1], and on these frames `u_coh` is exactly 0 for 68.6 %
of points and `u_tem` for 30.8 %, so the fused value is **exactly zero on 73.4 % of the map** — a
score that cannot rank anything. Two of the four sources are also weaker than the method describes:
`u_geo` reduces to its range term because nothing computes point density or surface normals, and
`u_tem` is effectively a binary revisit flag.

If you want one uncertainty number from this system, use the evidential vacuity alone:

```bash
hesfm_benchmark --frames <dir> --config config/benchmark_rellis.yaml --accumulate --input-stride 5 \
    --set uncertainty.use_coherence=false \
    --set uncertainty.use_geometric=false \
    --set uncertainty.use_temporal=false
```

The four-source fusion remains the shipped default so the numbers above correspond to the system as
published. Fixing `u_geo` and `u_tem` and re-running is the obvious next experiment.

## Installation

Tested on Ubuntu 20.04 with ROS Noetic, an RTX 4070 Ti and CUDA 12.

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
built on the system Python with `--system-site-packages`. NumPy must stay below 2 for `cv_bridge`.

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

5. Run the tests. All nine suites should pass, 121 tests.

```bash
SUITES="test_core test_primitives test_functional test_corridor test_helix_utility \
        test_integration test_uncertainty test_uabki test_map_io"
catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm $SUITES
for t in $SUITES; do ./devel/lib/hesfm/$t || echo "FAILED: $t"; done
```

## Run

Two launch files, and the difference matters.

| Launch file | Starts a camera | Segmentation | Use it for |
|---|---|---|---|
| `hesfm.launch` | yes, a RealSense D455 (`launch_camera:=false` to skip) | `segmentation_backend`, default `esanet_trt` | the full indoor stack: camera, mapper, costmap, RViz |
| `hesfm_evidential.launch` | **no** | `model:=esanet\|dformerv2\|segformer` | evidential perception + mapper on topics that already exist |

### Full indoor stack, live camera

```bash
roslaunch hesfm hesfm.launch
```

### Evidential pipeline, outdoor SegFormer

`hesfm_evidential.launch` starts no camera: it subscribes to `rgb_topic`, `depth_topic` and
`info_topic`, so a camera, a bag or a LiDAR-projected depth source must already be publishing.
`model:=segformer` switches the whole pipeline to the outdoor configuration — 7 classes at 0.2 m
over a ±320 m box, via `config/benchmark_rellis.yaml`.

```bash
roslaunch hesfm hesfm_evidential.launch model:=segformer \
    segformer_checkpoint:=$(rospack find hesfm)/checkpoints/segformer_b2_rellis7/last.pth
rosbag play --clock your_sequence.bag
```

The SegFormer node consumes RGB only, but the cloud builder still needs registered depth on
`depth_topic` plus `camera_info` to lift pixels to 3-D. For RELLIS-3D there is no such depth image;
evaluate offline instead, where the Dirichlet is sampled at projected LiDAR points — see
[Benchmark](#benchmark).

Published topics:

| Topic | Type | Contents | On by default |
|---|---|---|---|
| `/hesfm/semantic_image` | `sensor_msgs/Image` (mono8) | argmax label | yes |
| `/hesfm/semantic_probs` | `sensor_msgs/Image` (32FC*C*) | Dirichlet mean `μ = α/S` | yes |
| `/hesfm/semantic_uncertainty` | `sensor_msgs/Image` (32FC1) | vacuity `u = C/S` | yes |
| `semantic_map` | `sensor_msgs/PointCloud2` | labelled map cloud | yes |
| `evidential_map` | `sensor_msgs/PointCloud2` | label, confidence, vacuity, conflict, nav cost | yes |
| `affordance_corridors` | `visualization_msgs/MarkerArray` | tractography-style corridors | no |
| `primitives` | `visualization_msgs/MarkerArray` | anisotropic Gaussian ellipsoids | no |
| `uncertainty_map`, `uncertainty_cloud` | `sensor_msgs/PointCloud2` | per-cell vacuity | no |

The last four serialise the whole map every cycle, so they are off by default. They are arguments of
`hesfm.launch`, not of `hesfm_evidential.launch`:

```bash
roslaunch hesfm hesfm.launch publish_corridors:=true publish_primitives:=true
```

### tmux launcher

```bash
./scripts/tmux_hesfm_pipeline.sh
```

Configurable through `SESSION_NAME`, `WORKSPACE`, `SEGMENTATION_BACKEND`, `CONFIG_FILE`,
`USE_NODELETS` and `CAMERA_NAME`; defaults are documented in the script header.

## Benchmark

Reproduces the outdoor results. One map per sequence, every fifth annotated frame inserted, queries
at the 0.05 m label-consistent voxels of the whole sequence, an unobserved query counted as a miss,
five folds pooled.

**1. Precompute evidential frames** by projecting the network's Dirichlet onto the LiDAR returns.
`--gt-source` picks which annotation becomes the reference, and it must match the config you
benchmark with.

```bash
cd $(rospack find hesfm)/scripts
~/.venvs/edl-train/bin/python benchmark/rellis_precompute.py \
    --data-root ~/hesfm_dataset/Rellis-3D --seq 00004 --lidar os1 \
    --checkpoint ../checkpoints/segformer_b2_rellis7/last.pth \
    --out ~/hesfm_benchmark/frames_00004 \
    --frames annotated --scale 0.5 --fp16 \
    --gt-source image_projection      # or lidar_label for the stricter reference
```

**2. Build the map and score it.** Use the config whose `benchmark.gt_source` matches the frames;
a mismatch is a hard error rather than a silent wrong number.

```bash
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark \
    --frames ~/hesfm_benchmark/frames_00004 \
    --config config/benchmark_rellis_imggt.yaml \
    --accumulate --input-stride 5 \
    --out ~/hesfm_benchmark/results/fold4.json
```

**3. Pool the folds.** Averaging per-fold mIoU understates the result by ~5 points, because a class
can be absent from an individual sequence. Pooling the confusion matrices is what the baselines do.

```bash
~/.venvs/edl-train/bin/python benchmark/pool_folds.py \
    fold0=.../fold0.json ... fold4=.../fold4.json
```

Reference points for sanity-checking a run:

```bash
# per-point front-end score, and the no-kernel voxel-majority control
~/.venvs/edl-train/bin/python benchmark/frontend_ceiling.py <frames_dir> --mode all
# where each class is lost between the frames and the map
~/.venvs/edl-train/bin/python benchmark/class_flow.py <frames_dir> 5
# the four uncertainty sources' distributions, from the mapper's own values
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark --frames <dir> --config <cfg> \
    --accumulate --input-stride 5 --out /tmp/r.json --dump-sources /tmp/sources.json
```

### Figures and videos

`--dump-map` writes the map as CSV (`x,y,z,label,conf,vacuity,conflict`): one `map_final.csv`, plus
a cumulative `bin_NNN.csv` per bin when `--bin-size` is given, which is what the videos are built
from.

```bash
# map snapshots as the sequence accumulates
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark --frames <dir> --config <cfg> \
    --accumulate --input-stride 5 --bin-size 15 --out /tmp/r.json --dump-map ~/mapseq

# still figures: semantic, vacuity and conflict views
~/.venvs/edl-train/bin/python scripts/tools/render_map.py ~/mapseq/map_final.csv \
    --out-dir figures/ --view iso --elev 28 --azim 20 --crop=-40,40,-70,10 --min-cells 12 --legend

# supplementary videos (mp4 via OpenCV, no ffmpeg needed)
~/.venvs/edl-train/bin/python scripts/tools/make_video.py ~/mapseq \
    --kind build --mode semantic --out build.mp4 --crop=-40,40,-70,10 --min-cells 12
~/.venvs/edl-train/bin/python scripts/tools/make_video.py ~/mapseq \
    --kind orbit --mode vacuity --out orbit.mp4 --fps 24

# qualitative comparison: ground truth | no-kernel control | ours | our vacuity.
# Crops are RANKED automatically by our margin over the control and the ranking is
# printed, so the chosen window is reproducible rather than hand-picked. --worst
# renders the windows where the control wins.
~/.venvs/edl-train/bin/python scripts/tools/qualitative_panel.py \
    <frames_dir> ~/mapseq/map_final.csv --out compare.png --win 30 --rank 8
```

## Training

One trainer covers both domains. Checkpoints are self-describing and are loaded through
`scripts/evidential/ckpt_io.py`, which also absorbs NumPy and `transformers` version drift.

```bash
~/.venvs/edl-train/bin/python scripts/training/train_segformer_evidential.py \
    --data-root ~/hesfm_dataset/Rellis-3D/Rellis-3D --dataset rellis \
    --backbone nvidia/mit-b2 --split-train -4 --split-val 4 \
    --epochs 15 --batch-size 4 --grad-accum 4 --lr 6e-5 --crop-size 512 512 \
    --edl-mode vanilla --evidence softplus --edl-form log --amp \
    --out-dir checkpoints/segformer_b2_rellis7
```

Use `last.pth`, not `best.pth`: the validation split is the held-out sequence, so selecting on it is
selection on the test set.

Datasets are fetched and laid out by `scripts/datasets/download_datasets.sh`.

## Configuration

Runtime parameters live in YAML; launch arguments control topology only.

| File | Use |
|---|---|
| `config/hesfm_params.yaml` | indoor deployment defaults |
| `config/benchmark_rellis.yaml` | outdoor benchmark preset |
| `config/segformer_evidential_params.yaml` | RGB-only inference node |

Parameters worth knowing before changing anything:

| Parameter | Meaning |
|---|---|
| `kernel.length_scale_mode` | `metric` (default), `adaptive` or `fixed` |
| `kernel.max_support_radius` | metric cap on a primitive's influence halo, in **metres** |
| `kernel.length_scale_min/max` | a **Mahalanobis multiplier**, not a distance |
| `primitives.class_partitioned` | K-means within each predicted class |
| `primitives.random_seed` | `-1` for nondeterministic |
| `functional.environment` | `indoor` or `outdoor`; scopes support-surface and doorway terms |
| `map.num_classes` | the Dirichlet prior is derived from this |

`kernel.length_scale` being a Mahalanobis multiplier rather than a distance is the single most
misleading field in the package. Transcribing a reference paper's 0.2 m into it yields 1.8 % map
coverage.

## Repository layout

```
include/hesfm/        core library headers (uncertainty, primitives, kernel, map, functional)
src/hesfm_core/       core implementation, no ROS dependency in the math
src/nodes/            mapper, semantic cloud, costmap, visualisation, HELIX planner
src/nodelets/         zero-copy nodelet variants
src/tools/            hesfm_benchmark, the offline evaluation runner
scripts/benchmark/    RELLIS loaders, projection, frame format, pooling, diagnostics
scripts/evidential/   EDL heads, losses, checkpoint I/O, shared inference
scripts/training/     trainers
config/ launch/ rviz/ runtime configuration
test/                 nine gtest suites, 121 tests
```

## Troubleshooting

**A YAML change has no effect.** A launch-file `<param>` overrides a YAML value of the same final
name. Check the launch file first.

**`cv_bridge` raises `KeyError` on a probability image.** Its encoding table stops at four channels.
Per-class images must be packed by hand; see `_imgmsg` in `scripts/segformer_evidential_node.py`.

**A checkpoint will not load.** Load it through `scripts/evidential/ckpt_io.py`, which handles
checkpoints pickled under NumPy 2 and the `transformers` module renaming.

**Map coverage is very low.** `kernel.length_scale_*` is a Mahalanobis multiplier. See
[Configuration](#configuration).

**A benchmark run prints `*** NOT COMPARABLE`.** A class present in the dataset had no ground truth
in the evaluated window, so the mIoU is not comparable to a full-sequence number. Run a full
sequence.

## Acknowledgement

This work builds on the Bayesian Kernel Inference mapping line, in particular S-BKI and its
evidential successors, whose published protocols and baseline numbers we reproduce for comparison.
The segmentation backbone is SegFormer. The off-road evaluation uses RELLIS-3D and RUGD.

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

## License

BSD 3-Clause. See [LICENSE](LICENSE).
