#!/usr/bin/env python3
"""
Is this recording of the rig usable? Run it right after recording, while you are still at the place.

    check_recording.py <recording.bag> [--rig rig.yaml]

Prints PASS, WARN or FAIL for each check and exits with 1 if one fails. It also measures how much the stamps of the
LiDAR and of the camera are late against the IMU, by comparing the turns that scans and images show with the gyroscope.
Copy these delays into rig.yaml if they are above 10 ms.

Author: Anonymous Authors
"""
import argparse
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from process_recording import from_quaternion, lidar_in_camera, static_transform  # noqa: E402,F401

WINDOW = 40.0       # seconds with the most turns, used for the delays
SEARCH = 0.2        # largest delay in seconds
BINS = 900          # directions of a scan


def scan_grid(m):
    """The points of a scan, the normals of the surface there and their times since its start by ring and direction, its
    start, its length, the ranges of all returns and the number of rings."""
    o = {f.name: f.offset for f in m.fields}
    p = np.frombuffer(m.data, np.dtype({"names": list("xyzrt"), "formats": ["f4", "f4", "f4", "u2", "f4"],
                                        "offsets": [o["x"], o["y"], o["z"], o["ring"], o["time"]], "itemsize": m.point_step}))
    x, ring = np.stack([p["x"], p["y"], p["z"]], 1).astype(float), p["r"].astype(int)
    r = np.linalg.norm(x, axis=1)
    ok = np.isfinite(r) & (r > 1.0) & (ring < 16)
    G, when, first = np.full((16, BINS, 3), np.nan), np.zeros((16, BINS)), float(p["t"].min())
    G[ring[ok], direction(x[ok])], when[ring[ok], direction(x[ok])] = x[ok], p["t"][ok] - first
    side, up = np.roll(G, -2, 1) - np.roll(G, 2, 1), np.full_like(G, np.nan)
    up[1:-1], up[0], up[-1] = G[2:] - G[:-2], G[1] - G[0], G[-1] - G[-2]
    with np.errstate(invalid="ignore", divide="ignore"):
        N, far = np.cross(side, up), np.linalg.norm(G, axis=2)
        N /= np.linalg.norm(N, axis=2, keepdims=True)
        N[(np.linalg.norm(side, axis=2) > 0.15 * far) | (np.linalg.norm(up, axis=2) > 0.6 * far)] = np.nan
    return (G, N, when), m.header.stamp.to_sec() + first, float(np.ptp(p["t"])), r, int(ring.max()) + 1


def direction(x):
    return ((np.arctan2(x[:, 1], x[:, 0]) + np.pi) / (2 * np.pi) * BINS).astype(int) % BINS


def scan_motion(a, b, guess):
    """Rotation vector and translation that bring scan b onto scan a, point to plane, matched by ring and direction, and
    the mean time in the scan of the points that decide about the rotation."""
    (G, N, _), x, when = a, b[0][:, ::4].reshape(-1, 3), b[2][:, ::4].ravel()
    x, when = x[np.isfinite(x[:, 0])], when[np.isfinite(x[:, 0])]
    R, t = cv2.Rodrigues(guess[:3])[0], guess[3:].copy()
    for step in range(10):
        q = x @ R.T + t
        i, j = np.rint((np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1]))) + 15) / 2).astype(int), direction(q)
        ok = (i >= 0) & (i < 16)
        q, n, e, s = q[ok], N[i[ok], j[ok]], q[ok] - G[i[ok], j[ok]], when[ok]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(n[:, 0]) & (np.linalg.norm(e, axis=1) < (1.0 if step < 4 else 0.5))
        if ok.sum() < 150:
            return None
        q, n, e, s = q[ok], n[ok], (e[ok] * n[ok]).sum(1), s[ok]
        w = 1 / (1 + (e / max(3 * np.median(np.abs(e)), 0.02)) ** 2)
        J = np.c_[np.cross(q, n), n]
        d = np.linalg.solve((J * w[:, None]).T @ J + 1e-6 * np.eye(6), -(J * w[:, None]).T @ e)
        dR = cv2.Rodrigues(d[:3])[0]
        R, t = dR @ R, dR @ t + d[3:]
        if np.abs(d).max() < 1e-4:
            break
    w = w * (J[:, :3] ** 2).sum(1)
    return np.r_[cv2.Rodrigues(R)[0][:, 0], t], float((w * s).sum() / w.sum())


def image_turn(a, b, K, D):
    """Rotation vector of the camera between two gray images of a scene that is not close, or None."""
    p = cv2.goodFeaturesToTrack(a, 200, 0.01, 12)
    if p is None or len(p) < 30:
        return None
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(21, 21), maxLevel=4)
    ok = ok[:, 0] > 0
    x, y = (np.c_[cv2.undistortPoints(v[ok], K, D)[:, 0], np.ones(ok.sum())] for v in (p, q))
    x, y = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (x, y))
    keep = np.ones(len(x), bool)
    for _ in range(4):                                                      # fit, then drop what does not follow the turn
        if keep.sum() < 20:
            return None
        U, _, V = np.linalg.svd(x[keep].T @ y[keep])
        R = U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V                   # x = R y, turn of the camera from a to b
        e = np.linalg.norm(x - y @ R.T, axis=1)
        keep = e < max(2.5 * np.median(e), 1e-3)
    return cv2.Rodrigues(R)[0][:, 0]


def delay(start, end, turns, t, angle, blur=0.0):
    """Delay of the stamps in seconds and the correlation with the gyroscope there. turns (N, C) were seen between the
    stamps start and end, angle (M, C) is the integrated gyroscope at the times t, blur the length of a scan."""
    lags = np.arange(-SEARCH, SEARCH + 1e-9, 0.002)
    tau = np.linspace(-blur / 2, blur / 2, 5) if blur else np.zeros(1)

    def seen(lag):
        return np.stack([np.mean([np.interp(end - lag + s, t, a) - np.interp(start - lag + s, t, a) for s in tau], 0) for a in angle.T], 1)
    err = []
    for lag in lags:
        d = turns - seen(lag)
        d = np.abs(d - np.median(d, 0)).sum(1)                              # without the bias of the gyroscope
        err.append(np.mean(np.minimum(d, 4 * np.median(d) + 1e-9)))
    i = int(np.clip(np.argmin(err), 1, len(lags) - 2))
    c = err[i - 1] - 2 * err[i] + err[i + 1]
    best = lags[i] + (0.5 * (err[i - 1] - err[i + 1]) / c if c > 0 else 0) * 0.002
    x, y = turns.ravel(), seen(best).ravel()
    return float(best), float(np.corrcoef(x, y)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--rig", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rig.yaml"))
    a = ap.parse_args()
    import rosbag
    import rospy
    rig = yaml.safe_load(open(a.rig))
    T, bag = rig["topics"], rosbag.Bag(a.bag)
    rows = []

    def row(ok, name, value, advice="", warn=False):
        rows.append(("PASS" if ok else "WARN" if warn else "FAIL", name, value, "" if ok else advice))

    # stamps of every message, without decoding images
    stamp, arrival, imu, static, info = {k: [] for k in T}, {k: [] for k in T}, [], [], None
    name = {v: k for k, v in T.items()}
    for topic, m, at in bag.read_messages(topics=[T["imu"], T["camera_info"], T["image"], T["lidar"], "/tf_static"]):
        if topic == "/tf_static":
            static += m.transforms
            continue
        k = name[topic]
        stamp[k].append(m.header.stamp.to_sec())
        arrival[k].append(at.to_sec())
        if k == "imu":
            w, f = m.angular_velocity, m.linear_acceleration
            imu.append((stamp[k][-1], w.x, w.y, w.z, f.x, f.y, f.z))
            imu_frame = m.header.frame_id
        elif k == "camera_info":
            info = m
    for k, lo, gap, advice in (("lidar", 9.0, 0.25, "cable, power and address of the LiDAR"),
                               ("image", 9.0, 0.35, "USB 3 port and cable of the camera"),
                               ("imu", 150.0, 0.05, "unite_imu_method and the USB port of the camera")):
        s = np.array(stamp[k])
        if len(s) < 20:
            row(False, k, f"{len(s)} messages on {T[k]}", advice)
            continue
        d = np.diff(np.sort(s))
        row(1 / np.median(d) >= lo, f"{k} rate", f"{1 / np.median(d):.1f} Hz, {s[-1] - s[0]:.0f} s", advice)
        row(d.max() <= gap, f"{k} largest gap", f"{d.max():.2f} s, {np.mean(d > 1.5 * np.median(d)) * 100:.1f} % of the messages late",
            "record to the SSD, close other programs", warn=d.max() < 4 * gap)
        late = np.median(np.array(arrival[k]) - s)
        row(abs(late) < 0.2, f"{k} clock", f"arrives {late * 1000:.0f} ms after its stamp",
            "stamps are not in the time of the computer, set global_time_enabled of the camera", warn=True)
    if any(len(stamp[k]) < 20 for k in ("lidar", "image", "imu")) or info is None:
        report(rows)

    # stand still, turns, frames
    imu = np.array(imu)
    imu = imu[np.r_[True, np.diff(imu[:, 0]) > 0]]
    t, gyro, acc = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    begin = t < t[0] + 3
    turns = np.degrees(np.linalg.norm(gyro[begin] - gyro[begin].mean(0), axis=1)).mean()
    row(gyro[begin].std(0).max() < 0.03, "stands still at the start", f"turns {turns:.1f} deg/s in the first 3 s",
        "put the rig down for 5 s after the start", warn=True)
    g = np.linalg.norm(acc[begin], axis=1).mean()
    row(9.3 < g < 10.3, "acceleration at the start", f"{g:.2f} m/s2", "an acceleration in g or a moving start, the odometry needs m/s2")
    fast = np.degrees(np.percentile(np.linalg.norm(gyro, axis=1), 99))
    row(fast < 100, "speed of the turns", f"99 % below {fast:.0f} deg/s", "turn more slowly, images blur", warn=True)
    T_imu_cam = static_transform(static, imu_frame.lstrip("/"), info.header.frame_id.lstrip("/"))
    row(T_imu_cam is not None, "camera to IMU", "known from /tf_static" if T_imu_cam is not None else "missing", "record /tf_static")
    if T_imu_cam is None:
        report(rows)

    # the 40 s with the most turns, scans and images against the gyroscope
    speed = np.linalg.norm(gyro, axis=1)
    grid = np.arange(t[0], max(t[-1] - WINDOW, t[0]) + 1e-6, 5.0)
    total = np.r_[0, np.cumsum(speed[1:] ** 2 * np.diff(t))]
    lo = grid[int(np.argmax([np.interp(s + WINDOW, t, total) - np.interp(s, t, total) for s in grid]))]
    angle = np.r_[np.zeros((1, 3)), np.cumsum((gyro[1:] + gyro[:-1]) / 2 * np.diff(t)[:, None], 0)]
    R_imu_lidar, motion = (T_imu_cam @ lidar_in_camera(rig))[:3, :3], np.zeros(6)
    K, D = np.array(info.K).reshape(3, 3) * [[0.5], [0.5], [1]], np.r_[np.array(info.D, float), np.zeros(5)][:5]
    last, scans, near, rings, length, points = None, [], [], 0, [], []
    before, shots, sharp, light = None, [], [], []
    first, end = rospy.Time.from_sec(lo - 0.2), rospy.Time.from_sec(lo + WINDOW)
    for topic, m, _ in bag.read_messages(topics=[T["lidar"], T["image"]], start_time=first, end_time=end):
        if topic == T["lidar"]:
            if "time" not in [f.name for f in m.fields] or "ring" not in [f.name for f in m.fields]:
                row(False, "fields of the scans", " ".join(f.name for f in m.fields),
                    "record /velodyne_points of velodyne_pointcloud, with ring and time")
                report(rows)
            img, s, long, r, n = scan_grid(m)
            s -= rig["delay"]["lidar"]
            near.append(np.mean(r < 1.0)); rings = max(rings, n); length.append(long); points.append(len(r))
            if last is not None and 0 < s - last[1] < 0.25:
                found = scan_motion(last[0], img, motion)
                motion = found[0] if found else np.zeros(6)
                if found:
                    scans.append((last[1] + found[1], s + found[1], *(R_imu_lidar @ motion[:3])))
            last = img, s
        else:
            if hasattr(m, "format"):
                img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
            else:
                img = cv2.cvtColor(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3), cv2.COLOR_BGR2GRAY)[::2, ::2]
            s = m.header.stamp.to_sec() - rig["delay"]["camera"]
            sharp.append(cv2.Laplacian(img, cv2.CV_64F).var()); light.append(img.mean())
            if before is not None and 0 < s - before[1] < 0.25:
                w = image_turn(before[0], img, K, D)
                if w is not None:
                    shots.append((before[1], s, *(T_imu_cam[:3, :3] @ w)))
            before = img, s
    row(rings == 16, "rings of the LiDAR", str(rings), "the driver runs with another model")
    row(0.05 < np.median(length) < 0.21, "time inside a scan", f"{np.median(length) * 1000:.0f} ms from the first to the last point",
        "the field time is not in seconds")
    busy = np.mean(np.abs(np.array(length) - np.median(length)) > 0.005)
    row(busy < 0.05, "scans with late packets", f"{busy * 100:.0f} %",
        "the computer was too busy, close other programs and record again", warn=True)
    row(np.mean(near) < 0.35, "returns closer than 1 m", f"{np.mean(near) * 100:.0f} % of {np.mean(points):.0f} per scan",
        "the rig or the person hides the view", warn=True)
    row(40 < np.median(light) < 215, "brightness of the images", f"{np.median(light):.0f} of 255", "exposure of the camera", warn=True)
    row(np.median(sharp) > 60, "sharpness of the images", f"{np.median(sharp):.0f}", "more light, slower turns, clean lens", warn=True)
    for who, seen, blur in (("lidar", scans, float(np.median(length))), ("camera", shots, 0.0)):
        x = np.array(seen)
        rate = np.degrees(np.sqrt(np.mean((np.linalg.norm(x[:, 2:], axis=1) / (x[:, 1] - x[:, 0])) ** 2))) if len(x) > 50 else 0.0
        if rate < 3:
            row(False, f"{who} delay", "too few turns to measure it", "turn the rig left and right five times at the start", warn=True)
            continue
        d, c = delay(x[:, 0], x[:, 1], x[:, 2:], t, angle, blur)
        value = f"{1000 * (d + rig['delay'][who]):+.0f} ms against the IMU, {1000 * d:+.0f} ms after rig.yaml (correlation {c:.2f})"
        if c < 0.8:
            row(False, f"{who} delay", value, "not reliable, turn the rig left and right five times at the start", warn=True)
        else:
            row(abs(d) < 0.010, f"{who} delay", value, f"write {who}: {d + rig['delay'][who]:.3f} under delay in rig.yaml", warn=True)
    report(rows)


def report(rows):
    wide = max(len(r[1]) for r in rows)
    for verdict, name, value, advice in rows:
        print(f"{verdict}  {name:{wide}s}  {value}" + (f"\n      {'':{wide}s}  -> {advice}" if advice else ""))
    bad = [r for r in rows if r[0] == "FAIL"]
    print(f"\n{len(bad)} FAIL, {sum(r[0] == 'WARN' for r in rows)} WARN, {sum(r[0] == 'PASS' for r in rows)} PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
