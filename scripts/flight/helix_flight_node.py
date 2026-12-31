#!/usr/bin/env python3
"""Fly the motions of `helix_sim_benchmark run ... --flight-link <folder>` with the MRS UAV System (closed loop).

The benchmark writes motion_<n>.json, this node flies the motion, records what the camera saw at the ticks of the mission clock,
and answers with flown_<n>.json and flown_<n>.bin (see src/tools/helix_sim/flight_link.h). Straight motions and turns are sent as one
reference, as in the measurement of the flight clock. A path with bends is flown in one of two ways
  --bent path    the path service of the stack, which keeps its trajectory within --deviation of the path
  --bent chain   one reference per corner, the next one is sent when the vehicle is within --blend of the corner
A motion lasts from the command until the vehicle is within 0.10 m and 0.10 rad of the goal.

Needs a depth camera on the vehicle at --mount with the pitch of the benchmark camera (<camera>/depth/image_raw, 32FC1) and the true pose
of the vehicle (<camera>/base), both with time stamps, and a vehicle that is controlled on its true state (--frame). The constant offset
between that frame and the world is measured before the first motion.

usage: helix_flight_node.py <folder> [--uav uav1] [--camera /uav1/helix_cam] [--mount 0.15 0 -0.02] [--hfov-deg 90]
       [--frame ground_truth_origin] [--bent path|chain] [--deviation 0.1] [--blend 0.5]
       [--messages mrs_msgs]
Ends when the file <folder>/stop appears. Writes <folder>/flight_log.jsonl (one line per motion) and <folder>/truth.csv (10 Hz)."""
import argparse
import bisect
import importlib
import json
import math
import os
import threading
import time

import numpy as np
import rospy
import rosservice
import tf2_ros
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image

POS_TOL, YAW_TOL = 0.10, 0.10  # [m], [rad]: arrival, as in the measurement of the clock

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--uav", default="uav1")
ap.add_argument("--messages", default="mrs_msgs", help="package of the messages, for a port of the system")
ap.add_argument("--camera", default="/uav1/helix_cam")
ap.add_argument("--mount", type=float, nargs=3, default=[0.15, 0.0, -0.02], help="[m] camera in the frame of the vehicle")
ap.add_argument("--hfov-deg", type=float, default=90.0)
ap.add_argument("--frame", default="ground_truth_origin", help="frame of the state estimate in control")
ap.add_argument("--bent", choices=["path", "chain"], default="path")
ap.add_argument("--deviation", type=float, default=0.10, help="[m] --bent path: allowed distance to the path")
ap.add_argument("--blend", type=float, default=0.5, help="[m] --bent chain: distance to a corner at which the next reference is sent")
ap.add_argument("--straight", type=float, default=0.02, help="[m] a path this close to its chord is straight")
args = ap.parse_args()
msgs, srvs = (importlib.import_module(f"{args.messages}.{kind}") for kind in ("msg", "srv"))
ControlManagerDiagnostics, Reference, PathSrv, PathSrvRequest = msgs.ControlManagerDiagnostics, msgs.Reference, srvs.PathSrv, srvs.PathSrvRequest


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rotate(q, v):
    u = np.array(q[:3])
    return np.array(v) + 2 * np.cross(u, np.cross(u, v) + q[3] * np.array(v))


def simplify(way, tol):
    """Douglas-Peucker: the corners of a dense grid path."""
    if len(way) < 3:
        return way
    a, b, p = np.array(way[0]), np.array(way[-1]), np.array(way[1:-1])
    s = np.clip(((p - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
    d = np.linalg.norm(p - a - s[:, None] * (b - a), axis=1)
    k = int(d.argmax())
    return [way[0], way[-1]] if d[k] <= tol else simplify(way[:k + 2], tol)[:-1] + simplify(way[k + 1:], tol)


def yaw_of(q):
    return math.atan2(2 * (q[3] * q[2] + q[0] * q[1]), 1 - 2 * (q[1] * q[1] + q[2] * q[2]))


class Track:
    """Time-stamped poses (x y z qx qy qz qw), linear and slerp interpolation."""

    def __init__(self, topic, keep=400.0):
        self.t, self.p, self.lock, self.keep = [], [], threading.Lock(), keep
        rospy.Subscriber(topic, Odometry, self.add, queue_size=200)

    def add(self, m):
        o, q = m.pose.pose.position, m.pose.pose.orientation
        with self.lock:
            t = m.header.stamp.to_sec()
            if self.t and t <= self.t[-1]:
                return
            self.t.append(t)
            self.p.append((o.x, o.y, o.z, q.x, q.y, q.z, q.w))
            if self.t[-1] - self.t[0] > self.keep:
                n = len(self.t) // 4
                del self.t[:n], self.p[:n]

    def last(self):
        with self.lock:
            return (self.t[-1], self.p[-1]) if self.t else (None, None)

    def at(self, t):
        with self.lock:
            i = min(max(bisect.bisect_left(self.t, t), 1), len(self.t) - 1)
            t0, t1, a, b = self.t[i - 1], self.t[i], np.array(self.p[i - 1]), np.array(self.p[i])
        s = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        qa, qb = a[3:], b[3:] if np.dot(a[3:], b[3:]) >= 0 else -b[3:]
        q = (1 - s) * qa + s * qb  # 100 Hz: the normalised mean is the slerp
        return np.concatenate([(1 - s) * a[:3] + s * b[:3], q / np.linalg.norm(q)])

    def between(self, t0, t1):
        with self.lock:
            i, j = bisect.bisect_left(self.t, t0), bisect.bisect_right(self.t, t1)
            return list(zip(self.t[i:j], self.p[i:j]))


class Depth:
    """The depth images of the last seconds, resampled to the pixel rays of the benchmark camera (range along the ray)."""

    def __init__(self, topic, session, keep=60.0):
        self.s, self.keep, self.map, self.t, self.r, self.lock = session, keep, None, [], [], threading.Lock()
        rospy.Subscriber(topic, Image, self.add, queue_size=5, buff_size=2 ** 24)

    def rays(self, w, h):
        s = self.s
        x = (np.arange(s["width"]) + 0.5 - s["cx"]) / s["fx"]
        y = (np.arange(s["height"]) + 0.5 - s["cy"]) / s["fy"]
        f = 0.5 * w / math.tan(math.radians(args.hfov_deg) / 2)
        u, v = np.floor(0.5 * w + f * x).astype(int), np.floor(0.5 * h + f * y).astype(int)
        assert u.min() >= 0 and u.max() < w and v.min() >= 0 and v.max() < h, "the depth camera does not cover the benchmark camera"
        return np.ix_(v, u), np.sqrt(1 + x[None, :] ** 2 + y[:, None] ** 2).astype(np.float32)

    def add(self, m):
        assert m.encoding == "32FC1", m.encoding
        z = np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width]
        if self.map is None:
            self.map = self.rays(m.width, m.height)
        r = z[self.map[0]] * self.map[1]
        with self.lock:
            self.t.append(m.header.stamp.to_sec())
            self.r.append(r)
            while self.t[-1] - self.t[0] > self.keep:
                del self.t[0], self.r[0]

    def newest(self):
        with self.lock:
            return self.t[-1] if self.t else -1.0

    def nearest(self, t):
        with self.lock:
            i = min(range(len(self.t)), key=lambda k: abs(self.t[k] - t))
            return self.t[i], self.r[i]


rospy.init_node("helix_flight", anonymous=True)
owner = os.stat(args.folder)


def give(path):  # the container may run as root: hand the file to the owner of the folder
    os.chown(path, owner.st_uid, owner.st_gid)


while not os.path.exists(f"{args.folder}/session.json"):
    time.sleep(0.05)
session = json.load(open(f"{args.folder}/session.json"))
period = session["frame_period"]
base, depth = Track(f"{args.camera}/base"), Depth(f"{args.camera}/depth/image_raw", session)
diag = {}
rospy.Subscriber(f"/{args.uav}/control_manager/diagnostics", ControlManagerDiagnostics, lambda m: diag.update(ok=m.flying_normally), queue_size=5)
tfb = tf2_ros.Buffer()
tfl = tf2_ros.TransformListener(tfb)
ref_name = f"/{args.uav}/control_manager/reference"
rospy.wait_for_service(ref_name)
ref_cls = rosservice.get_service_class_by_name(ref_name)
ref = rospy.ServiceProxy(ref_name, ref_cls)
path_srv = rospy.ServiceProxy(f"/{args.uav}/trajectory_generation/path", PathSrv)
now = lambda: rospy.Time.now().to_sec()
offset = dict(dyaw=0.0, tx=0.0, ty=0.0, dz=0.0)
FRAME = f"{args.uav}/{args.frame}"


def estimate():
    """Pose of the vehicle in the frame of the references."""
    t = tfb.lookup_transform(FRAME, f"{args.uav}/fcu", rospy.Time(0), rospy.Duration(2.0)).transform
    q = t.rotation
    return t.translation.x, t.translation.y, t.translation.z, yaw_of((q.x, q.y, q.z, q.w))


def measure_offset():
    """World against estimate, while the vehicle stands still."""
    e, (_, g) = estimate(), base.last()
    d = wrap(yaw_of(g[3:]) - e[3])
    c, s = math.cos(d), math.sin(d)
    offset.update(dyaw=d, tx=g[0] - (c * e[0] - s * e[1]), ty=g[1] - (s * e[0] + c * e[1]), dz=g[2] - e[2])


def to_estimate(p):
    c, s, dx, dy = math.cos(offset["dyaw"]), math.sin(offset["dyaw"]), p[0] - offset["tx"], p[1] - offset["ty"]
    return c * dx + s * dy, -s * dx + c * dy, p[2] - offset["dz"], wrap(p[3] - offset["dyaw"])


def error(goal):
    """Distance of the vehicle to a goal in the world, position [m] and heading [rad]."""
    g = base.last()[1]
    return math.dist(g[:3], goal[:3]), abs(wrap(yaw_of(g[3:]) - goal[3]))


def still():
    a = base.between(now() - 0.3, now())
    if len(a) < 10:
        return False
    dt = a[-1][0] - a[0][0]
    return math.dist(a[0][1][:3], a[-1][1][:3]) / dt < 0.05 and abs(wrap(yaw_of(a[-1][1][3:]) - yaw_of(a[0][1][3:]))) / dt < 0.05


def send_reference(goal):
    r = ref_cls._request_class()
    r.header.frame_id = FRAME
    r.reference.position.x, r.reference.position.y, r.reference.position.z, r.reference.heading = to_estimate(goal)
    a = ref(r)
    return a.success, a.message


def send_path(points):
    r = PathSrvRequest()
    r.path.header.frame_id = FRAME
    r.path.use_heading = r.path.fly_now = True
    r.path.max_deviation_from_path = args.deviation
    for p in points:
        q = Reference()
        q.position.x, q.position.y, q.position.z, q.heading = to_estimate(p)
        r.path.points.append(q)
    a = path_srv(r)
    return a.success, a.message


def wait(goal, limit, settle=False):
    """Sim time at the arrival, or None after `limit` seconds."""
    t0 = now()
    while not rospy.is_shutdown() and now() - t0 < limit:
        d, a = error(goal)
        if d < POS_TOL and a < YAW_TOL and (not settle or still()):
            return now()
        time.sleep(0.004)
    return None


def frames_at(ticks, t0):
    """(range images, rows) of the depth images next to the ticks [s after t0]."""
    if not ticks:
        return [], []
    end = time.time() + 5.0
    while depth.newest() < t0 + ticks[-1] and time.time() < end:
        time.sleep(0.01)
    track, arc, k = base.between(t0, t0 + ticks[-1] + 0.1), 0.0, 0
    rows, images = [], []
    for tau in ticks:
        while k + 5 < len(track) and track[k + 5][0] <= t0 + tau:
            arc += math.dist(track[k][1][:2], track[k + 5][1][:2])
            k += 5
        t, r = depth.nearest(t0 + tau)
        p = base.at(t)
        rows.append([tau, arc] + [float(v) for v in p[:3] + rotate(p[3:], args.mount)] + [float(v) for v in p[3:]])
        images.append(r)
    return images, rows


def fly(m):
    way, z, yaw_end = m["waypoints"], m["z"], wrap(m["yaw_from"] + m["turn"])
    goal = (way[-1][0], way[-1][1], z, yaw_end)
    length = sum(math.dist(a, b) for a, b in zip(way, way[1:]))
    if m["kind"] == "start":
        ok, text = send_reference(goal)
        if not ok or wait(goal, 120.0, settle=True) is None:
            return {"ok": False, "message": f"start pose not reached: {text}"}, []
        t0 = now()
        images, rows = frames_at([0.0], t0)
        g = base.last()[1]
        return {"ok": True, "duration": 0.0, "length": 0.0, "turn": 0.0, "end": [g[0], g[1], g[2], yaw_of(g[3:])], "frames": rows}, images
    way = simplify(way, args.straight)
    bent = len(way) > 2
    t0 = now()
    if bent and args.bent == "path":
        s, points = 0.0, []
        for a, b in zip(way, way[1:]):
            s += math.dist(a, b)
            points.append((b[0], b[1], z, m["yaw_from"] + m["turn"] * s / length))
        ok, text = send_path(points)
    else:
        for c in way[1:-1]:
            ok, text = send_reference((c[0], c[1], z, yaw_end))
            while ok and math.dist(base.last()[1][:2], c) > args.blend and now() - t0 < 30.0 + 6.0 * length:
                time.sleep(0.004)
        ok, text = send_reference(goal)
    if not ok:
        return {"ok": False, "message": f"refused: {text}"}, []
    t1 = wait(goal, 30.0 + 6.0 * length)
    if t1 is None or not diag.get("ok", False):
        return {"ok": False, "message": "goal not reached in time" if t1 is None else "the vehicle does not fly normally"}, []
    duration, last = t1 - t0, m["max_time"] if m["max_time"] is not None else float("inf")
    k0 = math.floor(m["start_time"] / period + 1e-9) + 1
    ticks = [k * period - m["start_time"] for k in range(k0, k0 + int(duration / period) + 2) if k * period - m["start_time"] <= min(duration, last)]
    images, rows = frames_at(ticks, t0)
    track = np.array([p[:2] for _, p in base.between(t0, t1)[::5]])
    flown = float(np.linalg.norm(np.diff(track, axis=0), axis=1).sum())
    apart = np.full(len(track), np.inf)  # distance to the commanded path
    for a, b in zip(np.array(way), np.array(way[1:] if len(way) > 1 else way)):
        s = np.clip(((track - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
        apart = np.minimum(apart, np.linalg.norm(track - a - s[:, None] * (b - a), axis=1))
    g = base.at(t1)
    log.write(json.dumps({"id": m["id"], "kind": m["kind"], "bent": bent, "corners": max(len(way) - 2, 0), "path_m": round(length, 4), "turn_rad": round(m["turn"], 4), "model_s": round(m["model_time"], 4),
                          "measured_s": round(duration, 4), "flown_m": round(flown, 4), "off_path_m": round(float(apart.max()), 4), "start_time": round(m["start_time"], 4), "sim_time": round(t0, 3), "ticks": len(ticks)}) + "\n")
    log.flush()
    return {"ok": True, "duration": duration, "length": flown if m["kind"] == "path" else 0.0, "turn": abs(m["turn"]),
            "end": [g[0], g[1], g[2], yaw_of(g[3:])], "frames": rows}, images


log = open(f"{args.folder}/flight_log.jsonl", "w")
truth = open(f"{args.folder}/truth.csv", "w")
truth.write("sim_time,x,y,z,yaw,motion\n")
[give(f"{args.folder}/{f}") for f in ("flight_log.jsonl", "truth.csv")]
current = {"n": -1}


def write_truth(_):
    t, g = base.last()
    if t is not None:
        truth.write(f"{t:.3f},{g[0]:.4f},{g[1]:.4f},{g[2]:.4f},{yaw_of(g[3:]):.4f},{current['n']}\n")


while not rospy.is_shutdown() and (base.last()[0] is None or depth.newest() < 0 or not diag.get("ok", False)):
    time.sleep(0.1)
while not still():
    time.sleep(0.1)
measure_offset()
print("offset of the control frame", {k: round(v, 4) for k, v in offset.items()}, flush=True)
timer = rospy.Timer(rospy.Duration(0.1), write_truth)
print("ready", flush=True)
n = 0
while not rospy.is_shutdown():
    name = f"{args.folder}/motion_{n:04d}.json"
    if not os.path.exists(name):
        if os.path.exists(f"{args.folder}/stop"):
            break
        time.sleep(0.005)
        continue
    m = json.load(open(name))
    current["n"] = n
    try:
        answer, images = fly(m)
    except Exception as e:  # the benchmark must get an answer
        answer, images = {"ok": False, "message": f"{type(e).__name__}: {e}"}, []
    current["n"] = -1
    out = f"{args.folder}/flown_{n:04d}"
    with open(out + ".bin", "wb") as f:
        for r in images:
            f.write(np.ascontiguousarray(r, np.float32).tobytes())
    with open(out + ".json.part", "w") as f:
        json.dump(answer, f)
    give(out + ".bin")
    give(out + ".json.part")
    os.rename(out + ".json.part", out + ".json")
    print(n, m["kind"], answer.get("message", f"{answer.get('duration', 0):.2f} s, clock {m['model_time']:.2f} s, {len(images)} frames"), flush=True)
    n += 1
timer.shutdown()
log.close()
truth.close()
print("stopped", flush=True)
