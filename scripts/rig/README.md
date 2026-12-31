# Record your own data with a hand-held rig or a cart

A Velodyne VLP-16, a RealSense D455 with its IMU and a Jetson on one plate record all that the map needs. A PC turns the
recording into frames with poses, which the scripts of this repository read like RELLIS-3D.

| Step | Where | Command | Result |
|---|---|---|---|
| 1 record | Jetson | `record.launch` | one bag |
| 2 check | Jetson, still at the place | `check_recording.py` | PASS, WARN or FAIL per sensor, delays of the stamps |
| 3 process | PC | `process_recording.py` | path, scans without motion blur, images |
| 4 calibrate | PC, once after mounting | `calibrate_rig.py` | exact angles between LiDAR and camera |
| 5 map | PC | `rellis_precompute.py`, `hesfm_benchmark` | labels, risk and vacuity of every cell |
| 6 run time | Jetson | `hesfm_benchmark` | time that the map needs per scan |
| 7 explore | PC | `recording_to_building.py`, `explore_building.py` | HELIX explores a simulated copy of the recorded floor |

## Build the rig

| Part | How | Why |
|---|---|---|
| Plate | LiDAR and camera on one stiff plate | the angles are calibrated once and must stay |
| LiDAR | 10 to 15 cm above the lens, tilted about 12 degrees forward | from 1 m height its lowest ring then meets the ground 2.0 m ahead, without tilt 3.7 m |
| Camera | level, nothing of the rig in its view | |
| Height | about 1 m, on a cart if you have one | smoother than by hand, and the way is one that a robot could take |
| Power of the LiDAR | 9 to 18 V, only through its interface box | the sensor has no protection against wrong polarity |
| Power of the Jetson | as printed on its carrier board | a 12 V supply serves many boards and the LiDAR |
| Network | LiDAR at the wired port, address 192.168.1.100 for the Jetson | the LiDAR sends from 192.168.1.201 |
| Camera cable | USB 3 port | the images do not fit through USB 2 |
| Disk | SSD | about 0.8 GB per minute |

Open `http://192.168.1.201` in a browser on the Jetson. The page names the model of the LiDAR, and the motor must run at 600 rpm.
Then measure the place of the LiDAR with a ruler and write it into [rig.yaml](rig.yaml).

## Install

Both computers need only Docker. The image of the Jetson has the drivers, the one of the PC also the odometry.

```bash
docker build -t hesfm_rig --target record scripts/rig        # on the Jetson, JetPack 5 or 6
docker build -t hesfm_rig scripts/rig                        # on the PC
```

Give the wired port of the Jetson an address in the network of the LiDAR, once. `ip link` shows the name of the port.

```bash
sudo nmcli con add type ethernet ifname eth0 con-name velodyne ip4 192.168.1.100/24
```

## Record on the Jetson

```bash
docker run -it --rm --name rig --net=host --privileged -v /dev:/dev -v $PWD/scripts/rig:/rig -v ~/recordings:/data hesfm_rig
roslaunch /rig/record.launch record:=false            # look at the sensors first
roslaunch /rig/record.launch bag:=/data/campus        # Ctrl-C ends the recording
python3 /rig/check_recording.py /data/campus_*.bag
```

While the first launch file runs, a second terminal shows the rates. The LiDAR needs about 10 Hz and the IMU more than 150 Hz.

```bash
docker exec -it rig bash -ic "rostopic hz /velodyne_points /camera/imu"
```

| | What to do | Why |
|---|---|---|
| 1 | Put the rig down, start, wait 5 s | the odometry finds the vertical and the bias of the IMU |
| 2 | Turn it left and right five times, about 45 degrees | the check measures the delays from these turns |
| 3 | Walk at most 1 m/s without fast turns for 2 to 5 minutes | sharp images |
| 4 | Keep people out of the view ahead, as far as you can | the map takes the world as static, so a person who walks ahead leaves a trail |
| 5 | End at the place where you started | the drift of the path becomes visible |

If the check prints a delay above 10 ms, write it into `rig.yaml`. Add `depth:=true` indoors to record depth images too.

## Process on the PC

```bash
docker run -it --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD/scripts/rig:/rig -v ~/recordings:/data hesfm_rig
python3 /rig/process_recording.py /data/campus_<date>.bag --out /data/rig --seq 00000        # indoors add --voxel 0.2
python3 /rig/calibrate_rig.py /data/rig/00000                                                # only after mounting
```

Copy the line that `calibrate_rig.py` prints into `rig.yaml` and process again with `--overwrite`. Look at two pictures in
`~/recordings/rig/00000` before you go on.

| Picture | Good | Bad |
|---|---|---|
| `path.jpg` | thin walls and trunks, the path closes | double walls, so walk more slowly or correct the delay of the LiDAR |
| `check_*.jpg` | points end at the edges of trunks, posts and curbs | points beside the edges, so calibrate again |

## Build the map

```bash
R=~/recordings; P=~/.venvs/edl-train/bin/python
$P scripts/benchmark/rellis_precompute.py --data-root $R/rig --release $R/rig --seq 00000 --frames all --gt-source labeled_images \
    --checkpoint checkpoints/kitti360_urban11_b2/best.pth --scale 1 --fp16 --out $R/frames/00000
mkdir -p $R/map && rosrun hesfm hesfm_benchmark --frames $R/frames/00000 --config config/benchmark_kitti360.yaml \
    --gt-source labeled_images --accumulate --dump-map $R/map --out $R/map/scores.json
$P scripts/tools/render_map.py $R/map/map_final.csv --classes urban11 --max-height 2 --modes semantic,risk,vacuity --legend --out-dir $R/map
```

The network of KITTI-360 knows streets, sidewalks, lawns, trees, buildings, people and cars, so a campus is a good first place.
The off-road networks mislabel paving and lawns that look different from their training data.

The labels of the network can check the calibration once more. If the angles are right, this prints a rotation of zero.

```bash
$P scripts/benchmark/calibration_inputs.py rellis --data-root $R/rig --release $R/rig --seq 00000 --all-frames --every 6 \
    --checkpoint checkpoints/kitti360_urban11_b2/best.pth --scale 1 --out $R/calib
rosrun hesfm hesfm_calibrate $R/calib.bin $R/calib.npy --json $R/calib.json
```

Without labels every score is `nan`. To score the map, label some images by hand and save them as
`rig/00000/pylon_camera_node_label_id/<name of the image>.png`. A pixel holds the number of its class (0 road, 1 sidewalk,
2 building, 3 fence, 4 pole, 5 sign, 6 vegetation, 7 terrain, 8 person, 9 car, 10 truck) or 255 for no label. Then run the same
commands into new folders.

## Explore a recorded floor in simulation

An explorer chooses its own way, so a recording along one path cannot test it. A recording of a whole floor can. It becomes a
building of the simulator, and HELIX explores this building as if it had never seen it.

Record one floor with five or more rooms in 8 to 15 minutes, and add `depth:=true` to the launch file.

| | What to do | Why |
|---|---|---|
| 1 | Hold the camera at 1.2 m and tilt it down about 20 degrees | it sees the floor and the furniture |
| 2 | Open the doors between the rooms wide, close doors to the outside and curtains | the robot needs 0.6 m to pass, and everything it can reach must be recorded |
| 3 | Walk slowly (0.5 m/s), turn once around in every room, look behind tables and into corners | what you do not see is missing in the building |
| 4 | Nobody walks in front of the camera | people leave traces that block the way |
| 5 | End where you started, in a loop if the floor has one | the odometry can close its path |

```bash
python3 /rig/process_recording.py /data/floor_<date>.bag --out /data/rig --seq 00001 --voxel 0.2      # in the image, as above
source ~/hesfm_ws/devel/setup.bash                                                                   # on the PC from here on
pip install numpy scipy opencv-python pyyaml trimesh vdbfusion
python3 scripts/rig/recording_to_building.py ~/recordings/rig/00001 --name floor --out ~/recordings/buildings
python3 scripts/rig/explore_building.py ~/recordings/buildings floor
```

The first command draws `floor.png` with the space that the robot can reach. If a room is missing there, record it again. The second
one prints the usable map of the explorer alone and of HELIX and draws both paths. A mesh of a survey scanner or a phone works as
well (`recording_to_building.py floor.ply --name floor --out ...`), and `--box` cuts out a part and closes it with a fence.

## Measure the run time on the Jetson

Copy `~/recordings/frames` to the Jetson. Choose the highest power mode that `sudo nvpmodel -q --verbose` lists and run
`sudo jetson_clocks`. Then build the mapper in the image and run it.

```bash
docker run -it --rm -v $PWD:/ws/src/hesfm -v ~/recordings:/data hesfm_rig
cd /ws && catkin_make -DCMAKE_BUILD_TYPE=Release -j4 hesfm_benchmark && source devel/setup.bash
rosrun hesfm hesfm_benchmark --frames /data/frames/00000 --config src/hesfm/config/benchmark_kitti360.yaml \
    --gt-source labeled_images --accumulate --out /data/jetson.json          # the line "timing" has the time per scan
```

## If something goes wrong

| What you see | What to do |
|---|---|
| no `/velodyne_points` | `ping 192.168.1.201`, look at the cable, the power and the address of the wired port |
| no `/camera/imu` | use the USB 3 port of the board, unplug the camera and plug it in again |
| `check_recording.py` warns about gaps or late packets | record to the SSD, stop other programs |
| `fast_lio stopped` or a path that jumps | wait 5 s at the start, walk more slowly, use `--voxel 0.2` indoors |
| `calibrate_rig.py` prints NOT RELIABLE | record a place with trees, posts, curbs or lane marks within 20 m in good light. The script is made to reject a good result rather than to accept a bad one |

## What was tested

| Part | Tested with | Result |
|---|---|---|
| `record.launch`, LiDAR | recorded packets of a VLP-16 | 98 scans with 16 rings, every point with its time. The busy PC delayed packets in 28 % of them, and the check warns about it |
| `check_recording.py` | [BotanicGarden](https://github.com/robot-pesg/BotanicGarden), a robot with a VLP-16, 99 s | no FAIL, and delays that we added by hand are found within 2 ms |
| `process_recording.py` | the same, against its surveyed path of 113 m | 4.3 cm error (RMSE), 10.6 cm at most |
| `calibrate_rig.py` | the same, against its surveyed angles | 0.2 degrees left of 1.5 degrees |
| `calibrate_rig.py` | three sequences of RELLIS-3D with 64 rings | 0.06, 0.14 and 0.25 degrees from the published angles, the last one rejected by the script itself |
| map and run time | the garden, in the same image on a PC | the mapper builds and runs in the image and gives the same 2.4 million cells as outside of it |
| depth images of `process_recording.py` | 12 images through the ROS transport into a bag | read back without a changed pixel |
| `recording_to_building.py` | a simulated walk of the rig (depth with lens and noise, 16 rings with 2 cm noise) through a known building of 133 m2 | surface 1.3 cm off (median), 91 % within 5 cm, 128 m2 free |
| `recording_to_building.py` | five recordings each of a home and of a corridor in [OpenLORIS-Scene](https://lifelong-robotic-vision.github.io/dataset/scene.html) | rooms and corridors complete, 39 s and 51 s on a PC. The furniture splits the small home into six parts, and the robot stays in one of them |
| `explore_building.py` | the building of the simulated walk | explorer and HELIX finish their missions from both starts |
| D455, Jetson | | not tested yet, but all packages of the image exist for ARM |

The odometry is [FAST-LIO2](https://github.com/hku-mars/FAST_LIO). `calibrate_rig.py` compares reflectivity and brightness like
the [toolbox of Koide et al.](https://github.com/koide3/direct_visual_lidar_calibration). On the garden `hesfm_calibrate` leaves
0.4 degrees of the same 1.5 degrees, and it keeps the angles that `calibrate_rig.py` found.
