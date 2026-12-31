#!/usr/bin/env python3
"""
A recording of the rig (record.launch) -> frames that the tools of this repository read.

    process_recording.py <recording.bag> --out <folder> --seq 00000 [--voxel 0.2 indoors]

1. LiDAR-inertial odometry with FAST-LIO2 gives the pose of every scan and removes the motion inside a scan.
2. The gyroscope carries the pose from the end of a scan to the time of the nearest image.
3. The mean acceleration over the whole recording gives the vertical, so z points up in the map.

Writes the layout of the RELLIS-3D files of December 2026, one folder per recording:
    <out>/camera_info.txt, pylon_camera_info.yaml       camera matrix, size and lens
    <out>/<seq>/pylon_camera_node/frame000000-<s>_<ms>.jpg
    <out>/<seq>/os1_cloud_node_kitti_bin/000000.bin      points of a scan, x forward, y left, z up
    <out>/<seq>/poses_mid.txt, poses_image.txt           pose of the scan and pose at the time of its image
    <out>/<seq>/transforms.yaml                          camera in the frame of the scans
    <out>/<seq>/depth/000000.png                         depth image on the pixels of the photo, 16 bit in mm, if recorded (depth:=true)
    <out>/<seq>/check_*.jpg, path.jpg, summary.json      pictures and numbers to look at first
Needs ROS Noetic with fast_lio in the workspace, the image of scripts/rig/Dockerfile has both. README.md has the next steps.

Author: Anonymous Authors
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import yaml

# axes forward-left-up of a robot -> axes right-down-forward of a camera
OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
AHEAD = 12          # scans that wait in the odometry at the same time


# ── rotations ────────────────────────────────────────────────────────────────

def exp_so3(w):
    """Rotation matrices (..., 3, 3) of rotation vectors (..., 3)."""
    w = np.asarray(w, float)
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    o = np.zeros_like(x)
    K = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    s, c = np.where(a > 1e-9, np.sin(a) / np.maximum(a, 1e-12), 1.0), np.where(a > 1e-9, (1 - np.cos(a)) / np.maximum(a * a, 1e-12), 0.5)
    return np.eye(3) + s * K + c * (K @ K)


def log_so3(R):
    """Rotation vector of one rotation matrix below 180 degrees."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, a = np.linalg.norm(v), np.arctan2(np.linalg.norm(v), (np.trace(R) - 1) / 2)
    return v if s < 1e-9 else v * a / s


def from_quaternion(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_quaternion(R):
    """x, y, z, w."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(K)[1][:, -1]


def transform(R, t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


class Gyroscope:
    """Integrated gyroscope. between(a, b) is the rotation of the sensor from time a to time b."""

    def __init__(self, t, w):
        keep = np.r_[True, np.diff(t) > 0]
        self.t, self.w = t[keep], w[keep]
        step = exp_so3((self.w[1:] + self.w[:-1]) / 2 * np.diff(self.t)[:, None])
        self.G = np.empty((len(self.t), 3, 3))
        self.G[0] = np.eye(3)
        for i, s in enumerate(step):
            self.G[i + 1] = self.G[i] @ s

    def at(self, t):
        i = int(np.clip(np.searchsorted(self.t, t) - 1, 0, len(self.t) - 2))
        return self.G[i] @ exp_so3(self.w[i] * (t - self.t[i]))

    def between(self, a, b):
        return self.at(a).T @ self.at(b)


# ── the recording ────────────────────────────────────────────────────────────

def static_transform(msgs, parent, child):
    """Pose of frame child in frame parent from the static transforms, or None."""
    edges = {}
    for m in msgs:
        T = transform(from_quaternion([getattr(m.transform.rotation, k) for k in "xyzw"]),
                      [getattr(m.transform.translation, k) for k in "xyz"])
        a, b = m.header.frame_id.lstrip("/"), m.child_frame_id.lstrip("/")
        edges.setdefault(a, {})[b] = T
        edges.setdefault(b, {})[a] = np.linalg.inv(T)
    seen, todo = {parent: np.eye(4)}, [parent]
    while todo:
        a = todo.pop()
        for b, T in edges.get(a, {}).items():
            if b not in seen:
                seen[b] = seen[a] @ T
                todo.append(b)
    return seen.get(child)


def lidar_in_camera(rig):
    """Pose of the LiDAR in the optical frame of the camera from the measured numbers of rig.yaml."""
    s = rig["lidar"]
    turn, tilt, roll = np.radians([s["turn"], s["tilt"], s["roll"]])
    return transform(OPTICAL @ exp_so3([0, 0, turn]) @ exp_so3([0, tilt, 0]) @ exp_so3([roll, 0, 0]),
                     OPTICAL @ [s["forward"], s["left"], s["up"]])


def from_scan_start(m):
    """A scan of the Velodyne driver with times that count from its first point, whatever the driver was told."""
    dt = {f.name: f.offset for f in m.fields}.get("time")
    if dt is None or not m.width:
        return None
    raw = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step).copy()
    t = raw[:, dt:dt + 4].copy().view(np.float32)[:, 0]
    first = float(t.min())
    raw[:, dt:dt + 4] = (t - first).astype(np.float32)[:, None].view(np.uint8)
    order = np.argsort(t, kind="stable")                                    # the odometry reads the length of a scan from its last point
    m.data = raw[order].tobytes()
    m.height, m.width, m.row_step = 1, len(raw), len(raw) * m.point_step
    return first


def odometry(bag, rig, T_imu_lidar, voxel, scans_dir, work):
    """Runs FAST-LIO2 on the bag as fast as it can. Returns times (K,) and poses (K, 4, 4) of the IMU at the end of each scan
    and stores the points of each scan in the frame of the IMU at that time."""
    import rospy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, PointCloud2

    with socket.socket() as s:                                              # a master of our own, other ROS programs keep running
        s.bind(("", 0))
        port = s.getsockname()[1]
    os.environ.update(ROS_MASTER_URI=f"http://localhost:{port}", ROS_HOME=work)
    quiet = dict(stdout=open(os.path.join(work, "odometry.log"), "w"), stderr=subprocess.STDOUT)
    core = subprocess.Popen(["roscore", "-p", str(port)], **quiet)
    node = None
    poses, clouds = [], []
    try:
        while subprocess.call(["rosparam", "list"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL):
            time.sleep(0.2)
        rospy.init_node("process_recording", anonymous=True, disable_signals=True)
        for k, v in {"common": {"lid_topic": "/rig/points", "imu_topic": "/rig/imu", "time_sync_en": False, "time_offset_lidar_to_imu": 0.0},
                     "preprocess": {"lidar_type": 2, "scan_line": 16, "scan_rate": 10, "timestamp_unit": 0, "blind": 1.0},
                     "mapping": {"acc_cov": 0.1, "gyr_cov": 0.1, "b_acc_cov": 0.0001, "b_gyr_cov": 0.0001, "fov_degree": 180, "det_range": 100.0,
                                 "extrinsic_est_en": False, "extrinsic_T": T_imu_lidar[:3, 3].tolist(),
                                 "extrinsic_R": T_imu_lidar[:3, :3].ravel().tolist()},
                     "publish": {"path_en": False, "scan_publish_en": True, "dense_publish_en": True, "scan_bodyframe_pub_en": True},
                     "pcd_save": {"pcd_save_en": False}, "feature_extract_enable": False, "point_filter_num": 1, "max_iteration": 3,
                     "filter_size_surf": voxel, "filter_size_map": voxel, "cube_side_length": 1000.0}.items():
            rospy.set_param(k, v)

        def on_pose(m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            poses.append((m.header.stamp.to_sec(), transform(from_quaternion([q.x, q.y, q.z, q.w]), [p.x, p.y, p.z])))

        def on_cloud(m):
            o = {f.name: f.offset for f in m.fields}
            a = np.frombuffer(m.data, np.dtype({"names": ["x", "y", "z", "i"], "formats": ["f4"] * 4,
                                                "offsets": [o["x"], o["y"], o["z"], o["intensity"]], "itemsize": m.point_step}))
            np.save(os.path.join(scans_dir, f"{len(clouds):06d}.npy"), np.stack([a["x"], a["y"], a["z"], a["i"]], 1))
            clouds.append(m.header.stamp.to_sec())
        rospy.Subscriber("/Odometry", Odometry, on_pose, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber("/cloud_registered_body", PointCloud2, on_cloud, queue_size=1000, buff_size=1 << 26, tcp_nodelay=True)
        to_scan = rospy.Publisher("/rig/points", PointCloud2, queue_size=100)
        to_imu = rospy.Publisher("/rig/imu", Imu, queue_size=10000)
        node = subprocess.Popen(["rosrun", "fast_lio", "fastlio_mapping"], **quiet)
        while not (to_scan.get_num_connections() and to_imu.get_num_connections()):
            if node.poll() is not None:
                sys.exit(f"fast_lio stopped, see {work}/odometry.log")
            time.sleep(0.1)

        sent, moved, T = 0, time.time(), rig["topics"]
        for topic, m, _ in bag.read_messages(topics=[T["lidar"], T["imu"]]):
            if topic == T["imu"]:
                to_imu.publish(m)
                continue
            first = from_scan_start(m)
            if first is None:
                sys.exit("the scans have no field 'time', record with the point type of velodyne_pointcloud")
            m.header.stamp = rospy.Time.from_sec(m.header.stamp.to_sec() + first - rig["delay"]["lidar"])
            to_scan.publish(m)
            sent, n, moved = sent + 1, len(clouds), time.time()
            while sent - len(clouds) > AHEAD and time.time() - moved < 5:   # wait for the odometry, but not for scans that it leaves out
                time.sleep(0.001)
                if len(clouds) != n:
                    n, moved = len(clouds), time.time()
            if node.poll() is not None:
                sys.exit(f"fast_lio stopped, see {work}/odometry.log")
        n, moved = -1, time.time()
        while time.time() - moved < 3:
            time.sleep(0.1)
            if len(clouds) != n:
                n, moved = len(clouds), time.time()
    finally:
        for p in (node, core):
            if p is not None:
                p.terminate()
                p.wait()
    at = dict(poses)
    keep = [i for i, t in enumerate(clouds) if t in at]
    return np.array([clouds[i] for i in keep]), np.array([at[clouds[i]] for i in keep]), keep


def depth_images(bag, topic, times, delay, folder, most=0.02):
    """Keeps for each time the nearest depth image as it was recorded, 16 bit in mm. Returns how many there are."""
    best = {}
    for _, m, _ in bag.read_messages(topics=[topic]):
        s = m.header.stamp.to_sec() - delay
        i, start = int(np.argmin(np.abs(times - s))), m.data.find(b"\x89PNG")   # the transport puts a header before the image
        off = abs(times[i] - s)
        if start >= 0 and off <= min(most, best.get(i, most)):
            os.makedirs(folder, exist_ok=True)
            open(os.path.join(folder, f"{i:06d}.png"), "wb").write(m.data[start:])
            best[i] = off
    return len(best)


# ── what the user looks at first ─────────────────────────────────────────────

def overlay(image, points, T_cam, K, D):
    """Points of a scan on the image, red is near and blue is far."""
    p = points[:, :3] @ T_cam[:3, :3].T + T_cam[:3, 3]
    h, w = image.shape[:2]
    p = p[(p[:, 2] > 0.3) & (np.abs(p[:, 0]) < p[:, 2] * w / K[0, 0]) & (np.abs(p[:, 1]) < p[:, 2] * h / K[1, 1])]
    uv = cv2.projectPoints(p.astype(np.float64), np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    near = np.clip(np.log(np.maximum(p[ok, 2], 1.0) / 1.0) / np.log(30.0), 0, 1)
    color = cv2.applyColorMap(((1 - near) * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
    for (u, v), c in zip(uv[ok].astype(int), color):
        cv2.circle(image, (int(u), int(v)), max(1, w // 640), c.tolist(), -1)
    return image, int(ok.sum())


def top_view(points, path, cell=0.1, size=1600):
    """All points from above, brighter where more of them lie, and the path of the rig."""
    lo, hi = np.percentile(points[:, :2], 0.5, 0) - 1, np.percentile(points[:, :2], 99.5, 0) + 1
    cell = max(cell, (hi - lo).max() / size)
    n = np.ceil((hi - lo) / cell).astype(int)
    ij = ((points[:, :2] - lo) / cell).astype(int)
    ij = ij[((ij >= 0) & (ij < n)).all(1)]
    count = np.bincount(ij[:, 0] * n[1] + ij[:, 1], minlength=n[0] * n[1]).reshape(n)
    g = (np.log1p(count) / np.log1p(max(np.percentile(count[count > 0], 99), 1))).clip(0, 1)
    img = cv2.cvtColor((255 * (1 - 0.85 * g)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    line = ((path[:, :2] - lo) / cell).astype(np.int32)[:, ::-1]
    cv2.polylines(img, [line.reshape(-1, 1, 2)], False, (0, 94, 213), 2, cv2.LINE_AA)
    cv2.circle(img, tuple(int(v) for v in line[0]), 6, (0, 160, 0), -1, cv2.LINE_AA)
    return np.ascontiguousarray(img[::-1, ::-1])                            # forward is up, left is left


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--out", required=True, help="folder of all recordings of this rig")
    ap.add_argument("--seq", default="00000", help="name of this recording in the folder")
    ap.add_argument("--rig", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    ap.add_argument("--voxel", type=float, default=0.5, help="grid of the odometry in m, 0.2 indoors")
    ap.add_argument("--overwrite", action="store_true", help="replace what an earlier run wrote for this --seq")
    a = ap.parse_args()
    import rosbag
    rig, seq = yaml.safe_load(open(a.rig)), os.path.join(a.out, a.seq)
    if os.path.exists(seq):
        if not (a.overwrite and os.path.exists(os.path.join(seq, "path.jpg"))):
            sys.exit(f"{seq} exists, choose another --seq or add --overwrite")
        shutil.rmtree(seq)
    T = rig["topics"]

    # 1 one pass for the small messages and the times of the images
    bag = rosbag.Bag(a.bag)
    imu, shots, info, static = [], [], None, []
    for topic, m, _ in bag.read_messages(topics=[T["imu"], T["image"], T["camera_info"], "/tf_static"]):
        if topic == T["imu"]:
            w, f = m.angular_velocity, m.linear_acceleration
            imu.append((m.header.stamp.to_sec(), w.x, w.y, w.z, f.x, f.y, f.z))
            imu_frame = m.header.frame_id
        elif topic == T["image"]:
            shots.append(m.header.stamp.to_sec() - rig["delay"]["camera"])
        elif topic == "/tf_static":
            static += m.transforms
        else:
            info = m
    if not imu or not shots or info is None:
        sys.exit(f"the bag misses {T['imu']}, {T['image']} or {T['camera_info']}")
    imu, shots = np.array(imu), np.array(shots)
    T_imu_cam = static_transform(static, imu_frame.lstrip("/"), info.header.frame_id.lstrip("/"))
    if T_imu_cam is None:
        sys.exit(f"/tf_static does not connect {imu_frame} with {info.header.frame_id}")
    K, D = np.array(info.K).reshape(3, 3), np.r_[np.array(info.D, float), np.zeros(5)][:5]

    # 2 odometry
    os.makedirs(seq)
    work = tempfile.mkdtemp(prefix="rig_", dir=a.out)
    scans = os.path.join(work, "scans")
    os.makedirs(scans)
    t, P, files = odometry(bag, rig, T_imu_cam @ lidar_in_camera(rig), a.voxel, scans, work)
    if len(t) < 10:
        sys.exit(f"the odometry gave only {len(t)} poses, see {work}/odometry.log")

    # 3 poses at the time of the images. The gyroscope gives the shape of the rotation between two scans, the poses its ends
    gyro = Gyroscope(imu[:, 0], imu[:, 1:4])

    def pose_at(s):
        k = int(np.clip(np.searchsorted(t, s) - 1, 0, len(t) - 2))
        x = (s - t[k]) / (t[k + 1] - t[k])
        R0, R1 = P[k, :3, :3], P[k + 1, :3, :3]
        rest = log_so3((R0 @ gyro.between(t[k], t[k + 1])).T @ R1)
        return transform(R0 @ gyro.between(t[k], s) @ exp_so3(x * rest), (1 - x) * P[k, :3, 3] + x * P[k + 1, :3, 3])

    # 4 the vertical, and a frame of the scans that is level at the start and looks where the camera looks
    near = np.abs(t[np.clip(np.searchsorted(t, imu[:, 0]), 0, len(t) - 1)] - imu[:, 0]) < 0.2
    idx = np.clip(np.searchsorted(t, imu[near, 0]), 0, len(t) - 1)
    up = np.einsum("nij,nj->ni", P[idx, :3, :3], imu[near, 4:7]).mean(0)
    up = P[0, :3, :3].T @ up / np.linalg.norm(up)
    ahead = T_imu_cam[:3, 2] - up * (up @ T_imu_cam[:3, 2])
    ahead /= np.linalg.norm(ahead)
    R_imu_scan = np.stack([ahead, np.cross(up, ahead), up], 1)

    # 5 one frame per scan, with the nearest image
    img_dir, bin_dir = os.path.join(seq, "pylon_camera_node"), os.path.join(seq, "os1_cloud_node_kitti_bin")
    os.makedirs(img_dir), os.makedirs(bin_dir)
    pick = np.array([int(np.argmin(np.abs(shots - s))) for s in t])
    good = (np.abs(shots[pick] - t) < 0.1) & (shots[pick] >= t[0]) & (shots[pick] <= t[-1])
    good &= np.r_[True, np.diff(pick) > 0]                                  # an image belongs to one scan
    use = np.flatnonzero(good)
    first = {int(pick[k]): i for i, k in enumerate(use)}
    level = transform(R_imu_scan)
    base = np.linalg.inv(P[use[0]] @ level)
    mid = np.array([base @ P[k] @ level for k in use])
    at_image = np.array([base @ pose_at(shots[pick[k]]) @ level for k in use])
    T_cam_scan = np.linalg.inv(np.linalg.inv(level) @ T_imu_cam)
    show = set(np.linspace(0, len(use) - 1, 6).astype(int)[1:-1].tolist())
    cloud, seen, j = [], [], -1
    for _, m, _ in bag.read_messages(topics=[T["image"]]):
        j += 1
        if j not in first:
            continue
        i = first[j]
        jpg = bytes(m.data) if hasattr(m, "format") else None
        if jpg is None or b"\xff\xd8" != jpg[:2]:
            if jpg:
                px = cv2.imdecode(np.frombuffer(jpg, np.uint8), 1)
            else:
                px = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[..., ::-1 if m.encoding == "rgb8" else 1]
            jpg = cv2.imencode(".jpg", px, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        s = int(round(shots[j] * 1000))
        open(os.path.join(img_dir, f"frame{i:06d}-{s // 1000}_{s % 1000:03d}.jpg"), "wb").write(jpg)
        x = np.load(os.path.join(scans, f"{files[use[i]]:06d}.npy"))
        x[:, :3] = x[:, :3] @ R_imu_scan
        x.astype(np.float32).tofile(os.path.join(bin_dir, f"{i:06d}.bin"))
        cloud.append(x[::20, :3] @ mid[i][:3, :3].T + mid[i][:3, 3])
        if i in show:
            y = np.c_[x[:, :3] @ (np.linalg.inv(at_image[i]) @ mid[i])[:3, :3].T + (np.linalg.inv(at_image[i]) @ mid[i])[:3, 3]]
            pic, n = overlay(cv2.imdecode(np.frombuffer(jpg, np.uint8), 1), y, T_cam_scan, K, D)
            cv2.imwrite(os.path.join(seq, f"check_{i:06d}.jpg"), pic)
            seen.append(n)
    depth = depth_images(bag, T.get("depth", "/camera/aligned_depth_to_color/image_raw/compressedDepth"), shots[pick[use]], rig["delay"]["camera"],
                         os.path.join(seq, "depth"))
    for name, poses in (("poses_mid.txt", mid), ("poses_image.txt", at_image)):
        np.savetxt(os.path.join(seq, name), poses[:, :3].reshape(-1, 12), fmt="%.9f")
    q, c = to_quaternion(R_imu_scan.T @ T_imu_cam[:3, :3]), R_imu_scan.T @ T_imu_cam[:3, 3]
    yaml.safe_dump({"os1_cloud_node-pylon_camera_node": {"q": dict(zip("xyzw", map(float, q))), "t": dict(zip("xyz", map(float, c)))}},
                   open(os.path.join(seq, "transforms.yaml"), "w"))
    np.savetxt(os.path.join(a.out, "camera_info.txt"), [[K[0, 0], K[1, 1], K[0, 2], K[1, 2]]], fmt="%.6f")
    yaml.safe_dump({"image_width": int(info.width), "image_height": int(info.height), "distortion_model": "plumb_bob",
                    "distortion_coefficients": {"rows": 1, "cols": 5, "data": [float(v) for v in D]}},
                   open(os.path.join(a.out, "pylon_camera_info.yaml"), "w"))
    path = mid[:, :3, 3]
    cv2.imwrite(os.path.join(seq, "path.jpg"), top_view(np.concatenate(cloud), path))
    summary = {"recording": os.path.basename(a.bag), "frames": len(use), "seconds": round(float(t[use[-1]] - t[use[0]]), 1),
               "path_m": round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 1),
               "end_to_start_m": round(float(np.linalg.norm(path[-1] - path[0])), 2),
               "points_on_image": int(np.mean(seen)), "scans_without_image": int(len(t) - len(use)), "depth_images": depth, "lidar": rig["lidar"]}
    json.dump(summary, open(os.path.join(seq, "summary.json"), "w"), indent=1)
    shutil.rmtree(work)
    print("\n".join(f"{k:20s} {v}" for k, v in summary.items()))
    print(f"-> {seq}\nLook at check_*.jpg (points on the edges of the image) and path.jpg (sharp walls, closed loop).")


if __name__ == "__main__":
    main()
