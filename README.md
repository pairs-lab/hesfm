# HESFM: Hierarchical Evidential Semantic-Functional Mapping

**Under review, 2026** · Paper (under review) · Video (with the submission) · [Exploration with HELIX](HELIX.md)

![The map grows while the vehicle drives off road](docs/images/hesfm_demo.webp)

*RELLIS-3D, sequence 00001. The map grows while the vehicle drives. Right, from top to bottom, the camera, the vacuity
and the risk of the same map.*

HESFM builds a 3D semantic map that claims only what its sensor, its network and its experience support. One opinion
travels from the pixel to the plan: a belief in every class and a vacuity, the share that the evidence
leaves open.

| Part | What it does | Code |
|---|---|---|
| **Range-following kernel** | A measurement reaches as far as the sensor leaves gaps at its range, and its weight shrinks so that every measurement counts the same. | [semantic_map.cpp](src/hesfm_core/semantic_map.cpp) |
| **Opinion map** | A cell keeps the mean of the opinions that reach it. The label is that of counting. The doubt falls with the number of independent views, and it splits into its sources: missing evidence, and conflict inside a point, between points and between views. | [semantic_map.cpp](src/hesfm_core/semantic_map.cpp) |
| **Shape prior** | What a cell does not know falls back on the share of each class among the cells of the map with the same surface shape. No label from outside is needed. | [semantic_map.cpp](src/hesfm_core/semantic_map.cpp) |
| **Functional readout** | Traversability, obstacle risk and navigation cost are beliefs in sets of classes, without a cost table. | [functional.cpp](src/hesfm_core/functional.cpp) |
| **Self-calibration** | Frames that disagree about the same place reveal a wrong camera to LiDAR calibration. A search corrects it while driving, without labels or targets. | [self_calibration.cpp](src/hesfm_core/self_calibration.cpp) |

The package is written in C++ for ROS Noetic and runs with LiDARs and RGB-D cameras with one setting.

![Overview of HESFM](docs/images/hesfm_overview.png)

## Results

All rows of the second block get the same network output, so they compare the mappers alone. S-BKI and
EBS are rebuilt after their released code. Their tuned versions use the constant radius that scored best on
development data of each dataset, while HESFM keeps one setting everywhere.

**RELLIS-3D**, average over the five folds, IoU per class in percent.

| Method | puddle | object | paved | dirt | grass | vegetation | mIoU ↑ | Acc ↑ | Brier ↓ |
|---|---|---|---|---|---|---|---|---|---|
| *Published, with the network of E²-BKI* | | | | | | | | | |
| S-CSM | 37.7 | 8.1 | 45.5 | **19.5** | 74.5 | 77.0 | 43.7 | 67.7 | 15.0 |
| S-BKI | 35.9 | 8.3 | 49.4 | <ins>19.0</ins> | 73.8 | 76.6 | 43.8 | 78.9 | 16.3 |
| SEE-CSOM | 36.5 | 10.0 | 51.5 | 18.6 | 74.0 | 77.2 | 44.6 | 80.0 | 14.1 |
| ConvBKI | 35.1 | **11.4** | <ins>56.0</ins> | 11.2 | <ins>75.2</ins> | 76.8 | 44.3 | 80.7 | 15.2 |
| EBS | <ins>39.8</ins> | 8.2 | 55.0 | 15.6 | 74.4 | <ins>77.6</ins> | <ins>45.1</ins> | <ins>80.9</ins> | <ins>13.2</ins> |
| E²-BKI | **44.8** | <ins>10.7</ins> | **57.9** | 16.1 | **75.3** | **79.2** | **47.3** | **83.5** | **13.0** |
| *Identical input* | | | | | | | | | |
| No kernel | 43.7 | 17.3 | 29.5 | 25.1 | 73.9 | 72.5 | 43.7 | 77.8 | 8.5 |
| S-BKI | 44.1 | 21.8 | 43.8 | **25.9** | 79.5 | 83.4 | 49.7 | 88.0 | 11.5 |
| S-BKI, tuned | <ins>44.7</ins> | 26.5 | <ins>47.4</ins> | 24.7 | <ins>80.0</ins> | 84.4 | 51.3 | <ins>89.0</ins> | 10.9 |
| EBS | 43.3 | **31.5** | 47.1 | 20.5 | 79.7 | 84.3 | 51.1 | <ins>89.0</ins> | 8.5 |
| EBS, tuned | 44.1 | <ins>30.2</ins> | **47.6** | 23.3 | 79.9 | <ins>84.5</ins> | <ins>51.6</ins> | <ins>89.0</ins> | <ins>8.4</ins> |
| **HESFM (ours)** | **45.8** | 29.7 | 46.4 | <ins>25.5</ins> | **80.2** | **85.0** | **52.1** | **89.3** | **8.1** |

**RELLIS-3D with the corrected files.** In December 2026 the authors of the dataset published a new calibration and new
poses. The mIoU of every map rises by about 7 to 8 points.

| Method | mIoU ↑ | Acc ↑ | Brier ↓ | wrong labels, AUROC ↑ | hazards, FPR95 ↓ | 3D annotation, mIoU ↑ | 3D annotation, Acc ↑ |
|---|---|---|---|---|---|---|---|
| No kernel | 50.6 | 82.2 | 7.4 | <ins>86.3</ins> | 13.8 | 39.8 | 78.2 |
| S-BKI | 57.1 | 90.3 | 9.4 | 79.0 | 9.4 | 44.5 | 85.8 |
| S-BKI, tuned | 59.1 | <ins>91.0</ins> | 8.9 | 82.8 | <ins>8.8</ins> | 46.9 | **86.7** |
| EBS | 58.8 | <ins>91.0</ins> | 6.9 | 85.9 | 9.0 | <ins>47.4</ins> | **86.7** |
| EBS, tuned | <ins>59.4</ins> | <ins>91.0</ins> | <ins>6.8</ins> | 85.9 | 9.0 | 47.3 | <ins>86.6</ins> |
| **HESFM (ours)** | **60.3** | **91.3** | **6.5** | **88.0** | **7.8** | **47.6** | **86.7** |

**Other datasets**, identical input. HESFM keeps the setting that it has on RELLIS-3D.

| Method | KITTI-360 mIoU | KITTI-360 Acc | ScanNet mIoU | ScanNet Acc | STONE mIoU | STONE IoU<sub>occ</sub> |
|---|---|---|---|---|---|---|
| No kernel | 47.0 | 68.1 | 39.4 | 63.6 | 36.3 | 63.6 |
| S-BKI | 54.2 | 83.1 | 39.5 | 67.9 | **38.1** | **70.3** |
| S-BKI, tuned | <ins>56.7</ins> | <ins>85.7</ins> | 42.7 | <ins>72.0</ins> | **38.1** | **70.3** |
| EBS | 56.4 | 85.6 | <ins>43.8</ins> | <ins>72.0</ins> | 29.8 | 53.6 |
| EBS, tuned | 56.1 | 85.3 | <ins>43.8</ins> | **72.5** | <ins>38.0</ins> | 69.6 |
| **HESFM (ours)** | **56.9** | **86.1** | **43.9** | **72.5** | 37.9 | <ins>69.9</ins> |

**Uncertainty and hazards**, identical input. The expected calibration error (ECE) compares the confidence with the share of
correct labels, the AUROC tells how well the confidence finds wrong labels, and AP and FPR95 how well the risk finds
places where a robot cannot drive.

| Method | KITTI-360 Brier ↓ | ECE ↓ | AUROC ↑ | AP ↑ | FPR95 ↓ | ScanNet Brier ↓ | ECE ↓ | AUROC ↑ | AP ↑ | FPR95 ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| No kernel | 10.7 | 11.1 | **86.2** | 61.5 | 24.1 | 19.1 | 20.3 | 82.3 | 88.9 | 17.6 |
| S-BKI | 14.1 | 7.1 | 80.4 | 94.3 | 4.9 | 29.8 | 17.0 | 78.6 | 96.9 | 10.8 |
| S-BKI, tuned | 13.3 | <ins>4.3</ins> | 82.4 | <ins>98.0</ins> | **3.9** | 27.9 | <ins>7.2</ins> | 81.3 | <ins>99.2</ins> | **5.1** |
| EBS | 10.4 | 9.0 | 82.9 | 96.3 | 5.2 | 18.3 | 20.5 | 82.8 | 97.7 | 6.9 |
| EBS, tuned | <ins>10.2</ins> | 8.6 | <ins>83.4</ins> | 97.1 | 4.7 | <ins>18.2</ins> | 21.7 | **83.1** | 99.1 | 6.0 |
| **HESFM (ours)** | **9.4** | **3.7** | **86.2** | **98.4** | <ins>4.1</ins> | **16.2** | **2.2** | <ins>82.9</ins> | **99.3** | <ins>5.8</ins> |

**Driving in simulation.** A robot that has to stay on sidewalks builds its map while it drives, and it plans on the risk of
this map. It drives 31 missions in each of three towns of CARLA that its network has not seen, in percent of all missions.
Two robots frame the maps. One knows only heights, and the other one uses HESFM with the true classes.

| Map of the robot | 64 rings, arrived ↑ | contact ↓ | stopped ↓ | SPL ↑ | 16 rings, arrived ↑ | contact ↓ | stopped ↓ | SPL ↑ |
|---|---|---|---|---|---|---|---|---|
| Heights only | 37.6 | 48.4 | 14.0 | 37.0 | 44.1 | 43.0 | 12.9 | 39.4 |
| True classes | 93.5 | 0.0 | 6.5 | 91.2 | 89.2 | 0.0 | 10.8 | 84.9 |
| No kernel | <ins>76.3</ins> | 19.4 | **4.3** | <ins>74.9</ins> | 59.1 | 37.6 | **3.2** | 55.8 |
| S-BKI, tuned | 75.3 | <ins>12.9</ins> | <ins>11.8</ins> | 72.7 | 65.6 | 18.3 | <ins>16.1</ins> | 60.8 |
| EBS, tuned | <ins>76.3</ins> | **4.3** | 19.4 | 73.3 | <ins>69.9</ins> | <ins>8.6</ins> | 21.5 | <ins>67.5</ins> |
| **HESFM (ours)** | **80.6** | **4.3** | 15.1 | **77.8** | **79.6** | **3.2** | 17.2 | **74.5** |

**Run time**, in milliseconds to add one frame to the map on an Intel Core i7-13700KF with eight threads, averaged over six runs.
At one image and one scan every 100 ms, HESFM with the network on an RTX 4070 Ti takes 58 ms from the sensors to the
updated map, and 99 % of the frames stay below 85 ms.

| Method | RELLIS-3D, mean ↓ | slowest frame ↓ | ScanNet, mean ↓ | slowest frame ↓ |
|---|---|---|---|---|
| No kernel | **1.1** | **2** | **3.1** | **8** |
| S-BKI | <ins>3.2</ins> | <ins>7</ins> | <ins>5.4</ins> | <ins>16</ins> |
| S-BKI, tuned | 6.9 | 14 | 72.9 | 176 |
| EBS | 15.1 | 30 | 18.8 | 51 |
| EBS, tuned | 9.0 | 18 | 67.7 | 167 |
| **HESFM (ours)** | 14.5 | 32 | 27.4 | 85 |

## Installation

Tested on Ubuntu 20.04 with ROS Noetic, an RTX 4070 Ti and CUDA 12.

```bash
# 1. workspace
mkdir -p ~/hesfm_ws/src && cd ~/hesfm_ws/src
git clone https://github.com/pairs-lab/hesfm.git

# 2. system packages
sudo apt install ros-noetic-desktop-full ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-nodelet \
                 ros-noetic-tf2-eigen ros-noetic-realsense2-camera libeigen3-dev libyaml-cpp-dev \
                 libgtest-dev python3-scipy python3-sklearn

# 3. Python, on top of the system interpreter that ROS uses (cv_bridge needs NumPy 1)
uv venv --python /usr/bin/python3.8 --system-site-packages ~/.venvs/edl-train
uv pip install --python ~/.venvs/edl-train/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install --python ~/.venvs/edl-train/bin/python "numpy<2" transformers pillow scipy matplotlib pandas \
    pyyaml scikit-learn safetensors tqdm gdown

# 4. build
cd ~/hesfm_ws && source /opt/ros/noetic/setup.bash
catkin_make -DCATKIN_WHITELIST_PACKAGES=hesfm -DCMAKE_BUILD_TYPE=Release -j$(nproc)
source devel/setup.bash

# 5. test
catkin_make run_tests_hesfm && catkin_test_results build/test_results/hesfm
```

## Data

The scripts look for the datasets in `~/hesfm_dataset`.

| Dataset | Used for | How to get it |
|---|---|---|
| RELLIS-3D | off-road mapping and training | images and labels with `scripts/datasets/download_datasets.sh`, LiDAR scans and poses from the [authors](https://github.com/unmannedlab/RELLIS-3D). Unpack the corrected calibration and poses of December 2026 into `Rellis-3D/release_2026` |
| KITTI-360 | urban mapping and training | registration, [cvlibs.net](https://www.cvlibs.net/datasets/kitti-360/) |
| ScanNet v2 | indoor mapping | registration, [scan-net.org](http://www.scan-net.org/) |
| STONE | off-road traversability | from its authors, then `scripts/datasets/stone_extract.py` |
| SUN RGB-D | indoor training | `scripts/datasets/download_datasets.sh` |

## Reproduce the results

One command runs the network once per sequence, builds the map of every method and prints the table.
Finished maps are kept, so an interrupted run continues where it stopped. A map is built again when its settings change.

```bash
scripts/benchmark/reproduce.sh rellis                          # main table: no_kernel s_bki s_bki_tuned ebs ebs_tuned hesfm
scripts/benchmark/reproduce.sh kitti360                        # also: scannet, stone, rellis_3d (3D annotation)
scripts/benchmark/reproduce.sh rellis_2026                     # corrected files of December 2026, also rellis_3d_2026 (3D annotation)
scripts/benchmark/reproduce.sh rellis fixed_reach no_dilution one_view class_rate uniform_rate counts log_odds   # ablation
STRIDE=50 scripts/benchmark/reproduce.sh rellis                # sparse input, every 50th frame
~/.venvs/edl-train/bin/python scripts/benchmark/run_time.py --live        # time per frame, on an idle machine
```

The path test plans on the risk of finished maps and checks the paths against the annotation.

```bash
mkdir -p maps/hesfm_00000                                      # one folder per <method>_<sequence>
rosrun hesfm hesfm_benchmark --frames <network output of 00000> --config config/benchmark_rellis.yaml --accumulate \
    --dump-map maps/hesfm_00000
~/.venvs/edl-train/bin/python scripts/benchmark/path_eval.py rellis/00000 --methods hesfm --maps maps
```

The settings of each dataset are in `config/benchmark_<dataset>.yaml`, and `method_flags` in the script
lists what each row changes. `hesfm_benchmark --help` explains the runner behind it.

### Drive in simulation

A robot builds its map in [CARLA](https://carla.org) 0.9.15 while it drives on the sidewalks of a town, and it plans on the
risk of this map. `drive_eval.py` counts how often it arrives, touches a hazard or stops. It surveys the true ground of a
town before the first drive. The Python environment needs the client of CARLA.

```bash
./CarlaUE4.sh -RenderOffScreen -nosound                        # in a second terminal, in the folder of CARLA
P=~/.venvs/edl-train/bin/python
for t in Town01 Town02 Town03 Town04 Town05; do $P scripts/benchmark/carla_images.py render $t --out images; done
$P scripts/benchmark/carla_images.py fold Town01 --out images  # the network of a town learns from the images of the others
$P scripts/training/train_segformer_evidential.py --data-root images/without_Town01 --dataset kitti360 \
    --kitti360-label-map strict --backbone nvidia/mit-b2 --num-classes 11 --crop-size 512 512 --ds-factor 1.0 \
    --scale-jitter-min 1.0 --scale-jitter-max 1.25 --batch-size 2 --grad-accum 4 --lr 6e-5 --epochs 4 \
    --class-weights inv_sqrt --class-weight-cap 20 \
    --edl-mode vanilla --evidence softplus --edl-form log --kl-max 0.5 --anneal-frac 0.5 --amp --val-every 4 \
    --init checkpoints/kitti360_urban11_b2/best.pth --out-dir checkpoints/carla_without_Town01
$P scripts/benchmark/drive_eval.py Town01 --ground sidewalk --missions 31 --out Town01.json --keep Town01 \
    --methods heights,no_kernel,s_bki_tuned,ebs_tuned,hesfm,true_labels       # --rings 16 for the sparse LiDAR
$P scripts/benchmark/drive_eval.py --merge Town01.json Town03.json Town05.json
$P scripts/tools/drive_figure.py Town01_0.npz --out drive.pdf
```

### Calibrate a recorded sequence

The search needs the images, the scans and the poses of one drive, at least 100 frames over 100 m with some structure
around. It keeps the given calibration unless another one explains the map clearly better, and it rejects its own result
when the minimum is flat. In our tests it reduced errors of one degree and more to about half a degree. Smaller errors
may stay.

```bash
~/.venvs/edl-train/bin/python scripts/benchmark/calibration_inputs.py rellis --seq 00002 \
    --checkpoint checkpoints/edl_ff_f2/last.pth --out /tmp/seq2
rosrun hesfm hesfm_calibrate /tmp/seq2.bin /tmp/seq2.npy --json /tmp/seq2.json   # prints the correction and its check
~/.venvs/edl-train/bin/python scripts/benchmark/rellis_precompute.py ... --correction /tmp/seq2.json   # new network output
```

### Record your own data

A Velodyne VLP-16, a RealSense D455 and a Jetson on one plate record all that the map needs, carried by hand or on a cart.
The [guide of the rig](scripts/rig/README.md) leads from the mounting to the finished map. It comes with a Docker image, a
check to run right after a recording, LiDAR-inertial odometry and a calibration without a target.

## Run on a robot

The mapper needs the network output, the pose in TF, and either a depth image registered to the camera or motion-compensated
LiDAR scans. The pose of the first command comes from [OpenVINS](https://github.com/rpng/open_vins) (`ov_msckf`). Add
`launch_ov_msckf:=false` if another source publishes it.

```bash
# RealSense D455, visual-inertial odometry, segmentation, map, costmap and RViz
roslaunch hesfm hesfm.launch launch_segmentation:=true semantic_cloud:=true launch_mapper:=true \
    launch_costmap:=true rviz:=true

# evidential network with the off-road preset of the map, on image and depth topics that already exist
roslaunch hesfm hesfm_evidential.launch model:=segformer segformer_checkpoint:=<checkpoint>

# the same with a LiDAR, the calibration from TF is refined after the first 100 m (add rectified:=true for rectified images)
roslaunch hesfm hesfm_evidential.launch model:=segformer segformer_checkpoint:=<checkpoint> \
    lidar_topic:=<scans> info_topic:=<camera_info>

# map only, for a network that already publishes the three image topics below
roslaunch hesfm hesfm_evidential.launch model:=none map_num_classes:=<classes> map_config:=<config file>
```

| Topic | Type | Contents |
|---|---|---|
| `/hesfm/semantic_image`, `/hesfm/semantic_probs`, `/hesfm/semantic_uncertainty` | `sensor_msgs/Image` | label, class probabilities and vacuity of the network |
| `lidar_semantic_cloud_node/calibration` | `geometry_msgs/TransformStamped` | calibration in use, takes LiDAR points into the camera frame |
| `evidential_map` | `sensor_msgs/PointCloud2` | label, confidence, vacuity, conflict with its three sources, and navigation cost of every cell |
| `semantic_map` | `sensor_msgs/PointCloud2` | labeled map |
| `costmap` | `nav_msgs/OccupancyGrid` | largest risk over the height of the robot |

Parameters live in YAML files, and launch arguments only choose what starts.

| Parameter | Default | Meaning |
|---|---|---|
| `map.resolution` | 0.05 m | cell size |
| `map.reach_slope` | 0.04 | reach of a measurement per meter of range |
| `map.reach_min`, `map.reach_max` | 0.3 m, 1 m | limits of the reach, the lower one is never below 1.5 cells |
| `map.fusion` | `opinion` | mean of the opinions. `evidence` averages the evidence instead and costs about one point of mIoU. `counts` and `log_odds` are the usual rules, `log_odds` needs `map.base_rate: uniform` |
| `map.view_correlation` | 0.4 | n views of a cell count as n / (1 + 0.4 (n - 1)) independent ones |
| `map.base_rate` | `shape` | what the vacuity falls back on. `shape` takes the share of a class among the cells with the same surface shape, `class` the share in the whole map, `uniform` one over the number of classes |
| `map.occupied_weight` | 0 | cells with fewer effective points are not published |
| `functional.traversable_classes` | floor | the set of classes the robot can drive on |
| `functional.risk_aversion` | 0.5 | only with `map.base_rate: uniform`, share of the vacuity that counts as risk |

## Training

One trainer covers all datasets. Checkpoints describe themselves and load through
`scripts/evidential/ckpt_io.py`. The weights are not part of this repository.

```bash
# RELLIS-3D, held-out sequence 00000
~/.venvs/edl-train/bin/python scripts/training/train_segformer_evidential.py --dataset rellis \
    --data-root ~/hesfm_dataset/Rellis-3D/Rellis-3D --backbone nvidia/mit-b2 --split-train -0 --split-val 0 \
    --epochs 6 --batch-size 2 --grad-accum 8 --lr 6e-5 --crop-size 540 960 --class-weights inv_sqrt \
    --class-weight-cap 20 --edl-mode vanilla --evidence softplus --edl-form log --amp --out-dir checkpoints/edl_ff_f0
```

Use `last.pth` for the folds. Their validation split is the held-out sequence, so `best.pth` is selected on
the test data.

## Repository

| Path | Contents |
|---|---|
| `src/hesfm_core/`, `include/hesfm/` | map, functional layer, primitives of the ablation, HELIX planner |
| `src/nodes/`, `src/nodelets/`, `launch/` | ROS nodes and launch files |
| `src/tools/hesfm_benchmark.cpp`, `src/tools/hesfm_calibrate.cpp` | offline mapping benchmark and calibration of a recorded sequence |
| `scripts/evidential/`, `scripts/training/`, `scripts/datasets/` | evidential heads, trainer, dataset loaders |
| `scripts/benchmark/` | network output, scoring, run time and the script that reproduces the tables |
| `scripts/rig/` | recording and processing of own data with a hand-held rig |
| `scripts/tools/` | figures of the paper, export tools, Gazebo worlds of HELIX |
| `test/`, `scripts/benchmark/tests/` | C++ and Python tests |

## Troubleshooting

- **A YAML change has no effect.** A `<param>` in the launch file overrides the YAML value of the same name.
- **`cv_bridge` raises `KeyError` on a probability image.** Its table stops at four channels. The nodes pack
  such images by hand, see `_imgmsg` in `scripts/segformer_evidential_node.py`.
- **The benchmark refuses the frames.** Their reference or network differs from the config. Write them again.

## Citation

```bibtex
@article{anonymous2026hesfm,
  title  = {From Semantic to Affordances: Hierarchical Evidential Semantic-Functional Mapping},
  author = {Anonymous Authors},
  year   = {2026},
  note   = {Under review}
}
```

## Acknowledgement

HESFM builds on the ideas and protocols of [S-BKI](https://github.com/ganlumomo/BKISemanticMapping),
[EBS](https://github.com/junwon-vision/EvSemMap) and E²-BKI. The network is [SegFormer](https://github.com/NVlabs/SegFormer).

## License

BSD 3-Clause, see [LICENSE](LICENSE). Please open an issue for questions.
