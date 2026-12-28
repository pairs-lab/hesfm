#!/usr/bin/env python3
"""
Smoke test of the live HELIX stack (launch/helix.launch) without hardware.

What it does
  1. Starts a private roscore on a free port. ROS_MASTER_URI, ROS_HOME and
     ROS_LOG_DIR are set for every child process, so no other ROS graph and
     no ~/.ros log is touched.
  2. Starts `roslaunch hesfm helix.launch` with the camera, the segmentation
     network, OpenVINS and RViz off. With launch_ov_msckf:=false hesfm.launch
     publishes the static TF map -> odom -> base_frame.
  3. Plays the parts that are off. As the RealSense driver it publishes the
     static TF base_frame -> camera_color_optical_frame, the camera_info and
     the aligned depth image; as the segmentation node the label and the
     uncertainty images. The images show a synthetic room rendered by ray
     casting (floor, three walls in view, a chair and a table), labelled in
     the 13-class space of config/hesfm_params.yaml (wall 0, floor 1,
     chair 3, table 4). The camera does not move (see FLOOR_Z for its height).
  4. Everything else is the launch file's own nodes: semantic_cloud_node ->
     /semantic_cloud -> hesfm_mapper_node (/evidential_map with num_obs),
     helix_object_layer_node (/object_landmarks), helix_planner_node
     (occupancy_cloud, /helix/goals), costmap_node and visualization_node.

Checks (the exit code is 0 only when all pass)
  semantic_cloud   /semantic_cloud arrives, in cloud_frame (hesfm.launch remaps)
  num_obs_field    /evidential_map has FLOAT32 num_obs at offset 32, point_step 48
  num_obs_counts   every num_obs is a whole number in [0, 65535]; max > 1
  num_obs_planner  the planner logs "evidential_map carries num_obs" with
                   counted cells > 0
  occupancy        the planner logs its first integrated occupancy_cloud
  landmarks        /object_landmarks carries >= 1 landmark
  goals            /helix/goals carries >= 1 goal
  costmap          costmap_node logs the evidential layout and /costmap arrives
  map_saver        the parser of scripts/map_saver_node.py reads the
                   48-byte cloud and agrees with a by-name parse
  nodes_alive      every node of the launch answers rosnode ping at the end
  no_crash         the launch output has no "has died", FATAL, "terminate
                   called", Traceback or "Segmentation fault"

Usage (ROS and the workspace sourced):
  python3 scripts/tools/helix_live_smoke.py [--duration 40] [--out-dir DIR]
      [--base-frame camera_link] [--cloud-frame camera_color_optical_frame]
      [--launch-arg name:=value ...]

Outputs in --out-dir: roscore.log, roslaunch.log (all screen output of the
nodes), summary.json and ros_home/ (the ROS log directory).
"""

import argparse
import importlib.util
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

PKG_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Synthetic room in the map frame. The camera (= base_frame) sits at the
# origin looking along +x, 1.2 m above the floor, like a hand-held camera
# whose start pose is the map origin. The floor is then below the mapper's
# z bounds (origin_z -0.5 m in config/hesfm_params.yaml) and is not mapped.
# With the floor inside the bounds (camera 0.45 m above it) the mapper's
# kernel spreads the floor cells up past the camera height, and every
# viewpoint fails the planner's body test (no goals).
FLOOR_Z = -1.2
WALL = 2.8            # walls at x = +-2.8 m and y = +-2.8 m (inside the 3 m depth limit)
WALL_TOP = 2.4        # no ceiling
LABEL_WALL, LABEL_FLOOR, LABEL_CHAIR, LABEL_TABLE = 0, 1, 3, 4
NO_RETURN = 255
BOXES = (  # (label, min corner, max corner) [m]
    (LABEL_CHAIR, (1.2, 0.2, FLOOR_Z), (1.6, 0.6, FLOOR_Z + 0.45)),
    (LABEL_TABLE, (1.6, -1.2, FLOOR_Z), (2.4, -0.6, FLOOR_Z + 0.75)),
)

# Camera: 320 x 240, 90 deg horizontal field of view.
WIDTH, HEIGHT = 320, 240
FX = FY = 160.0
CX, CY = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0

# base_frame (x forward, z up) -> optical frame (z forward, x right, y down)
OPTICAL_QUATERNION = (-0.5, 0.5, -0.5, 0.5)  # x, y, z, w

CRASH_PATTERN = re.compile(r'has died|FATAL|terminate called|Traceback|Segmentation fault')
NUM_OBS_LOG = re.compile(r'evidential_map carries num_obs \((\d+) of (\d+) cells counted, '
                         r'max (\d+) frames\)')
OCCUPANCY_LOG = re.compile(r'first occupancy_cloud integrated \((\d+) rays, (\d+) known voxels\)')
COSTMAP_LOG = re.compile(r'Cloud layout: evidential')


def render_room():
    """Depth [mm] (uint16), label (uint8) and uncertainty (uint8) images."""
    u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
    xo = (u - CX) / FX
    yo = (v - CY) / FY
    # Optical ray (xo, yo, 1) in the map frame: x = z_o, y = -x_o, z = -y_o.
    dx = np.ones_like(xo)
    dy = -xo
    dz = -yo
    t_best = np.full(xo.shape, np.inf)
    label = np.full(xo.shape, NO_RETURN, dtype=np.uint8)

    def take(t, lab, ok):
        better = ok & np.isfinite(t) & (t > 1e-6) & (t < t_best)
        t_best[better] = t[better]
        label[better] = lab

    with np.errstate(divide='ignore', invalid='ignore'):
        take(FLOOR_Z / dz, LABEL_FLOOR, dz < 0)
        for d, sign in ((dx, 1.0), (dx, -1.0), (dy, 1.0), (dy, -1.0)):
            t = sign * WALL / d
            z = t * dz
            take(t, LABEL_WALL, (sign * d > 0) & (z <= WALL_TOP) & (z >= FLOOR_Z))
        for lab, lo, hi in BOXES:
            t_near = np.zeros_like(xo)
            t_far = np.full(xo.shape, np.inf)
            for d, low, high in ((dx, lo[0], hi[0]), (dy, lo[1], hi[1]), (dz, lo[2], hi[2])):
                t1 = low / d
                t2 = high / d
                near = np.minimum(t1, t2)
                far = np.maximum(t1, t2)
                parallel = d == 0
                inside = low <= 0.0 <= high
                near = np.where(parallel, -np.inf if inside else np.inf, near)
                far = np.where(parallel, np.inf if inside else -np.inf, far)
                t_near = np.maximum(t_near, near)
                t_far = np.minimum(t_far, far)
            take(t_near, lab, t_near <= t_far)

    # The ray has optical z = 1, so the depth (optical z of the hit) is t.
    depth_m = np.where(np.isfinite(t_best), t_best, 0.0)
    depth_mm = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)
    uncertainty = np.where(np.isin(label, (LABEL_CHAIR, LABEL_TABLE)), 20, 30).astype(np.uint8)
    uncertainty[label == NO_RETURN] = 255
    return depth_mm, label, uncertainty


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def wait_for_master(timeout):
    import rosgraph
    master = rosgraph.Master('/helix_live_smoke_probe')
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if master.is_online():
                return True
        except Exception:  # noqa: BLE001 - master not up yet
            pass
        time.sleep(0.2)
    return False


def stop(proc, name, timeout=20.0):
    """SIGINT the process group, then SIGKILL it if it does not exit."""
    if proc is None or proc.poll() is not None:
        return proc.returncode if proc is not None else None
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f'[smoke] {name} did not stop on SIGINT, killing it', flush=True)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass
    return proc.returncode


def cloud_array(msg):
    """Structured numpy view of a PointCloud2, fields found by name."""
    types = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
    endian = '>' if msg.is_bigendian else '<'
    names, formats, offsets = [], [], []
    for f in msg.fields:
        names.append(f.name)
        formats.append(endian + types[f.datatype])
        offsets.append(f.offset)
    dtype = np.dtype({'names': names, 'formats': formats, 'offsets': offsets,
                      'itemsize': msg.point_step})
    return np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width * msg.height)


class Collector:
    """Counts and keeps the last message of every checked topic."""

    def __init__(self):
        self.lock = threading.Lock()
        self.count = {}
        self.last = {}
        self.first = {}
        self.max_goals = 0
        self.goal_types = set()
        self.max_landmarks = 0
        self.landmark_classes = set()

    def store(self, topic, msg):
        with self.lock:
            self.count[topic] = self.count.get(topic, 0) + 1
            self.first.setdefault(topic, msg)
            self.last[topic] = msg
            if topic == '/helix/goals':
                self.max_goals = max(self.max_goals, len(msg.goals))
                self.goal_types.update(int(g.goal_type) for g in msg.goals)
            elif topic == '/object_landmarks':
                self.max_landmarks = max(self.max_landmarks, len(msg.landmarks))
                self.landmark_classes.update(int(lm.class_id) for lm in msg.landmarks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--duration', type=float, default=40.0,
                        help='seconds of synthetic data after the launch is up')
    parser.add_argument('--out-dir', default=None, help='logs and summary.json')
    parser.add_argument('--base-frame', default='camera_link')
    parser.add_argument('--cloud-frame', default='camera_color_optical_frame')
    parser.add_argument('--rate', type=float, default=5.0, help='camera frames per second')
    parser.add_argument('--launch-arg', action='append', default=[],
                        help='extra helix.launch argument name:=value (repeatable)')
    parser.add_argument('--save-map', action='store_true',
                        help='also write the last /evidential_map to evidential_map.npz')
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir or tempfile.mkdtemp(prefix='helix_live_smoke_'))
    ros_home = os.path.join(out_dir, 'ros_home')
    os.makedirs(ros_home, exist_ok=True)
    port = free_port()
    env = dict(os.environ)
    env.update(ROS_MASTER_URI=f'http://127.0.0.1:{port}', ROS_HOME=ros_home,
               ROS_LOG_DIR=os.path.join(ros_home, 'log'), ROSCONSOLE_STDOUT_LINE_BUFFERED='1',
               PYTHONUNBUFFERED='1')
    os.environ.update(ROS_MASTER_URI=env['ROS_MASTER_URI'], ROS_HOME=ros_home,
                      ROS_LOG_DIR=env['ROS_LOG_DIR'])
    launch_args = ['launch_camera:=false', 'launch_segmentation:=false',
                   'launch_ov_msckf:=false', 'rviz:=false',
                   f'base_frame:={args.base_frame}', f'cloud_frame:={args.cloud_frame}']
    launch_args += args.launch_arg
    print(f'[smoke] out dir {out_dir}', flush=True)
    print(f'[smoke] master {env["ROS_MASTER_URI"]}', flush=True)
    print('[smoke] roslaunch hesfm helix.launch ' + ' '.join(launch_args), flush=True)

    expected_nodes = subprocess.run(
        ['roslaunch', '--nodes', 'hesfm', 'helix.launch'] + launch_args, env=env,
        capture_output=True, text=True, check=True).stdout.split()

    roscore = roslaunch = None
    roscore_log = open(os.path.join(out_dir, 'roscore.log'), 'w')
    launch_log_path = os.path.join(out_dir, 'roslaunch.log')
    launch_log = open(launch_log_path, 'w')
    checks = {}
    details = {'launch_args': launch_args, 'expected_nodes': expected_nodes}
    try:
        roscore = subprocess.Popen(['roscore', '-p', str(port)], env=env, stdout=roscore_log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        if not wait_for_master(20.0):
            raise RuntimeError('roscore did not come up')
        roslaunch = subprocess.Popen(['roslaunch', 'hesfm', 'helix.launch'] + launch_args,
                                     env=env, stdout=launch_log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

        import rospy
        import tf2_ros
        from geometry_msgs.msg import TransformStamped
        from hesfm.msg import HelixGoalArray, ObjectLandmarkArray
        from nav_msgs.msg import OccupancyGrid
        from sensor_msgs.msg import CameraInfo, Image, PointCloud2

        rospy.init_node('helix_live_smoke', anonymous=True, disable_signals=True)
        collector = Collector()
        for topic, msg_type in (('/semantic_cloud', PointCloud2),
                                ('/evidential_map', PointCloud2),
                                ('/object_landmarks', ObjectLandmarkArray),
                                ('/helix/goals', HelixGoalArray),
                                ('/costmap', OccupancyGrid)):
            rospy.Subscriber(topic, msg_type, lambda m, t=topic: collector.store(t, m),
                             queue_size=2)

        # The RealSense driver's part: camera_link -> optical frame.
        tf_static = tf2_ros.StaticTransformBroadcaster()
        mount = TransformStamped()
        mount.header.stamp = rospy.Time.now()
        mount.header.frame_id = args.base_frame
        mount.child_frame_id = args.cloud_frame
        (mount.transform.rotation.x, mount.transform.rotation.y,
         mount.transform.rotation.z, mount.transform.rotation.w) = OPTICAL_QUATERNION
        tf_static.sendTransform(mount)

        depth_mm, labels, uncertainty = render_room()
        valid = depth_mm > 0
        details['scene'] = {
            'pixels': int(depth_mm.size), 'with_depth': int(valid.sum()),
            'per_label': {str(int(k)): int((labels == k).sum()) for k in np.unique(labels)},
            'depth_m_min': float(depth_mm[valid].min()) / 1000.0,
            'depth_m_max': float(depth_mm[valid].max()) / 1000.0,
        }
        print(f'[smoke] scene {details["scene"]}', flush=True)

        pub_info = rospy.Publisher('/camera/aligned_depth_to_color/camera_info', CameraInfo,
                                   queue_size=2)
        pub_depth = rospy.Publisher('/camera/aligned_depth_to_color/image_raw', Image,
                                    queue_size=2)
        pub_label = rospy.Publisher('/semantic_segmentation_node/semantic_image', Image,
                                    queue_size=2)
        pub_unc = rospy.Publisher('/semantic_segmentation_node/uncertainty', Image,
                                  queue_size=2)

        def image(stamp, encoding, array):
            img = Image()
            img.header.stamp = stamp
            img.header.frame_id = args.cloud_frame
            img.height, img.width = array.shape
            img.encoding = encoding
            img.is_bigendian = 0
            img.step = array.strides[0]
            img.data = array.tobytes()
            return img

        info = CameraInfo()
        info.header.frame_id = args.cloud_frame
        info.width, info.height = WIDTH, HEIGHT
        info.distortion_model = 'plumb_bob'
        info.D = [0.0] * 5
        info.K = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        info.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.P = [FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]

        frames = 0
        start = time.time()
        while time.time() - start < args.duration:
            if roslaunch.poll() is not None:
                print('[smoke] roslaunch exited early', flush=True)
                break
            stamp = rospy.Time.now()
            info.header.stamp = stamp
            pub_info.publish(info)
            pub_depth.publish(image(stamp, '16UC1', depth_mm))
            pub_label.publish(image(stamp, 'mono8', labels))
            pub_unc.publish(image(stamp, 'mono8', uncertainty))
            frames += 1
            time.sleep(1.0 / args.rate)
        details['frames_published'] = frames
        time.sleep(1.0)  # last messages in flight

        # ---- checks on the collected messages --------------------------------
        with collector.lock:
            counts = dict(collector.count)
            last = dict(collector.last)
            first = dict(collector.first)
        details['message_counts'] = counts

        cloud = first.get('/semantic_cloud')
        checks['semantic_cloud'] = (
            cloud is not None and cloud.width > 0 and cloud.header.frame_id == args.cloud_frame)
        if cloud is not None:
            details['semantic_cloud'] = {
                'frame_id': cloud.header.frame_id, 'points': cloud.width * cloud.height,
                'fields': [f.name for f in cloud.fields]}

        ev = last.get('/evidential_map')
        field = None
        num_obs = None
        if ev is not None:
            field = {f.name: f for f in ev.fields}.get('num_obs')
            points = cloud_array(ev)
            details['evidential_map'] = {
                'cells': int(points.size), 'point_step': ev.point_step,
                'fields': [(f.name, f.offset, f.datatype) for f in ev.fields]}
            if field is not None:
                num_obs = points['num_obs'].astype(np.float64)
                details['evidential_map'].update(
                    num_obs_max=float(num_obs.max()), num_obs_mean=float(num_obs.mean()),
                    num_obs_zero=int((num_obs == 0).sum()))
            if args.save_map:
                np.savez_compressed(os.path.join(out_dir, 'evidential_map.npz'),
                                    **{name: points[name] for name in points.dtype.names})
        checks['num_obs_field'] = (field is not None and field.datatype == 7 and
                                   field.offset == 32 and ev.point_step == 48)
        checks['num_obs_counts'] = bool(
            num_obs is not None and num_obs.size > 0 and
            np.all(num_obs == np.round(num_obs)) and num_obs.min() >= 0 and
            num_obs.max() <= 65535 and num_obs.max() > 1)

        checks['landmarks'] = collector.max_landmarks >= 1
        details['landmarks'] = {'max_per_message': collector.max_landmarks,
                                'classes': sorted(collector.landmark_classes)}
        checks['goals'] = collector.max_goals >= 1
        details['goals'] = {'max_per_message': collector.max_goals,
                            'types': sorted(collector.goal_types)}

        # The map saver's own parser on the 48-byte cloud.
        checks['map_saver'] = False
        if ev is not None and num_obs is not None:
            spec = importlib.util.spec_from_file_location(
                'map_saver_node', os.path.join(PKG_DIR, 'scripts', 'map_saver_node.py'))
            saver_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(saver_module)
            saver = saver_module.MapSaverNode.__new__(saver_module.MapSaverNode)
            parsed = saver._parse_pointcloud(ev)
            points = cloud_array(ev)
            finite = np.isfinite(points['x']) & np.isfinite(points['y']) & np.isfinite(points['z'])
            ok = len(parsed) == int(finite.sum()) and len(parsed) > 0
            if ok:
                head = parsed[0]
                ok = (abs(head.vacuity - float(points['vacuity'][0])) < 1e-6 and
                      abs(head.nav_cost - float(points['nav_cost'][0])) < 1e-6 and
                      head.label == int(points['label'][0]))
            checks['map_saver'] = bool(ok)
            details['map_saver_points'] = len(parsed)

        costmap_ok = counts.get('/costmap', 0) > 0

        # ---- nodes alive -----------------------------------------------------
        import rosnode
        alive = {}
        for node in expected_nodes:
            try:
                alive[node] = bool(rosnode.rosnode_ping(node, max_count=1, verbose=False))
            except Exception:  # noqa: BLE001 - an unreachable node is a failure
                alive[node] = False
        details['nodes_alive'] = alive
        checks['nodes_alive'] = bool(alive) and all(alive.values())
        rospy.signal_shutdown('smoke test done')
    finally:
        details['roslaunch_exit'] = stop(roslaunch, 'roslaunch')
        details['roscore_exit'] = stop(roscore, 'roscore')
        launch_log.close()
        roscore_log.close()

    # ---- checks on the launch output ------------------------------------------
    with open(launch_log_path, errors='replace') as f:
        log = f.read()
    # The end of the log is roslaunch's own shutdown; crashes before it count.
    shutdown_at = log.find('shutting down processing monitor')
    running_log = log if shutdown_at < 0 else log[:shutdown_at]
    crashes = [line for line in running_log.splitlines() if CRASH_PATTERN.search(line)]
    checks['no_crash'] = not crashes
    details['crash_lines'] = crashes[:20]
    m = NUM_OBS_LOG.search(log)
    checks['num_obs_planner'] = bool(m) and int(m.group(1)) > 0
    details['planner_num_obs_log'] = m.group(0) if m else None
    m = OCCUPANCY_LOG.search(log)
    checks['occupancy'] = bool(m)
    details['planner_occupancy_log'] = m.group(0) if m else None
    checks['costmap'] = costmap_ok and bool(COSTMAP_LOG.search(log))

    order = ['semantic_cloud', 'num_obs_field', 'num_obs_counts', 'num_obs_planner',
             'occupancy', 'landmarks', 'goals', 'costmap', 'map_saver', 'nodes_alive',
             'no_crash']
    summary = {'checks': {k: bool(checks.get(k, False)) for k in order}, 'details': details}
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=str)

    print('\n[smoke] check            result', flush=True)
    for k in order:
        print(f'[smoke] {k:<16} {"PASS" if checks.get(k) else "FAIL"}')
    for key in ('frames_published', 'message_counts', 'semantic_cloud', 'evidential_map',
                'planner_num_obs_log', 'planner_occupancy_log', 'landmarks', 'goals',
                'map_saver_points', 'nodes_alive', 'crash_lines', 'roslaunch_exit',
                'roscore_exit'):
        print(f'[smoke] {key}: {details.get(key)}')
    passed = all(checks.get(k) for k in order)
    print(f'[smoke] {"ALL PASS" if passed else "FAILED"}; summary {out_dir}/summary.json',
          flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
