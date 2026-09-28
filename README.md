# HESFM: Hierarchical Evidential Semantic-Functional Mapping

**Anonymous Authors**

Under review, 2026

[Paper](#citation) | [Protocol](#benchmark) | [Report an issue](https://github.com/pairs-lab/hesfm/issues)

<p align="center">
  <img src="docs/images/hesfm_overview.png" alt="HESFM pipeline overview" width="900"/>
</p>

HESFM is a ROS Noetic package for uncertainty-aware semantic mapping. One evidential signal is
carried from pixel to plan: an evidential deep-learning head emits a per-pixel Dirichlet, four
uncertainty sources are fused by Dempster–Shafer combination, anisotropic Gaussian primitives are
integrated by Bayesian Kernel Inference with a fractional-anisotropy-gated, metric-bounded kernel,
and a functional layer reads traversability, obstacle risk and affordance corridors directly from
the map state instead of a hand-written class-to-cost table.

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
before computing IoU. Baseline rows are reproduced from the published tables of the respective
papers under their original protocol.

| Method | mIoU ↑ | Acc ↑ | BS ↓ |
|---|---|---|---|
| S-BKI | 43.8 | 78.9 | 16.3 |
| SEE-CSOM | 44.6 | 80.0 | 14.1 |
| EBS | 45.1 | 80.9 | 13.2 |
| E²-BKI | **47.3** | **83.5** | **13.0** |
| No-kernel control (ours) | 40.1 | 74.8 | – |
| **HESFM (ours)** | 41.7 | 81.7 | 16.7 |

Read these honestly. The comparison is **system-to-system, not mapper-to-mapper**: our perception
front-end differs from the baselines', and its own per-point score (45.8 mIoU) already sits below
E²-BKI's map, so the absolute gap is not evidence about the mapping layer. The controlled comparison
is the *no-kernel control*, which consumes identical input and accumulates it by voxel-majority vote:
against it HESFM gains **+1.6 mIoU and +6.9 Acc**, winning on five of six classes. HESFM is also the
best entry in the table on the rarest class, `object` (11.9).

Ablation, same protocol, each row removing one component:

| Configuration | mIoU ↑ | Δ |
|---|---|---|
| Full | **41.7** | — |
| w/o metric support bound | 37.7 | −4.0 |
| w/o class-partitioned clustering | 41.2 | −0.5 |
| w/o conflict-driven splitting | 41.7 | ±0.0 |

Conflict-driven splitting changes nothing on any fold. We report that rather than omit the row.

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

5. Run the tests. All nine suites should pass, 112 tests.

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

Reproduces the outdoor protocol used for the table above. The protocol itself, with page-level
citations to the reference paper, is documented separately; the short version is one map per
sequence, every fifth annotated frame inserted, queries taken at the 0.05 m label-consistent voxels
of the whole sequence, an unobserved query counted as a miss, and the five folds pooled.

1. Precompute evidential frames by projecting the network's Dirichlet onto the LiDAR returns.

```bash
cd $(rospack find hesfm)/scripts
~/.venvs/edl-train/bin/python benchmark/rellis_precompute.py \
    --data-root ~/hesfm_dataset/Rellis-3D --seq 00004 --lidar os1 \
    --checkpoint ../checkpoints/segformer_b2_rellis7/last.pth \
    --out ~/hesfm_benchmark/frames_00004_os1 --frames annotated --scale 0.5 --fp16
```

2. Build the map and score it.

```bash
~/hesfm_ws/devel/lib/hesfm/hesfm_benchmark \
    --frames ~/hesfm_benchmark/frames_00004_os1 \
    --config config/benchmark_rellis.yaml --accumulate --input-stride 5 \
    --out ~/hesfm_benchmark/results/fold4.json
```

3. Pool the folds. Averaging per-fold mIoU understates the result, because a class can be absent
from an individual sequence; pooling the confusion matrices first is what the baselines report.

```bash
~/.venvs/edl-train/bin/python benchmark/pool_folds.py \
    fold0=.../fold0.json ... fold4=.../fold4.json
```

Two reference points are available for sanity-checking a run:

```bash
# per-point front-end score, and the no-kernel voxel-majority control
~/.venvs/edl-train/bin/python benchmark/frontend_ceiling.py <frames_dir> --mode all
# where each class is lost between the frames and the map
~/.venvs/edl-train/bin/python benchmark/class_flow.py <frames_dir> 5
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
test/                 nine gtest suites, 112 tests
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
