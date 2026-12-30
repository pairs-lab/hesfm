#!/usr/bin/env python3
"""
The three angles between the LiDAR and the camera, from a processed recording and without a target.

    calibrate_rig.py <out>/<seq>

Where the reflectivity of a surface changes, its brightness in the image mostly changes too. The script gathers the scans
around some images, keeps the points that the camera can see, and turns the camera until the local contrast of the
reflectivity tells most about the local contrast of the image (normalized information distance). The shift stays as
measured with the ruler, because 1 cm of it is only 0.1 degrees at 5 m.

Prints the line for rig.yaml and writes calibration.jpg, before on the left and after on the right. Put the line into
rig.yaml and run process_recording.py again. Use a recording with trees, posts, curbs or lane marks within 20 m.

Author: Anonymous Authors
"""
import argparse
import json
import multiprocessing
import os
import re
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from process_recording import OPTICAL, exp_so3, from_quaternion, lidar_in_camera, overlay, transform  # noqa: E402

LIMIT = 3.0         # largest error of an angle in degrees
BINS = 8            # steps of brightness and of reflectivity
LOCAL = 40          # width of the image over the size of its neighborhoods


def load(seq):
    """Images, scans, poses and camera of a folder that process_recording.py wrote."""
    out = os.path.dirname(os.path.normpath(seq))
    images = sorted(os.listdir(os.path.join(seq, "pylon_camera_node")))
    images = {int(re.match(r"frame(\d+)-", n).group(1)): os.path.join(seq, "pylon_camera_node", n) for n in images}
    poses = []
    for name in ("poses_mid.txt", "poses_image.txt"):
        a = np.loadtxt(os.path.join(seq, name)).reshape(-1, 3, 4)
        poses.append(np.concatenate([a, np.tile([[[0, 0, 0, 1.0]]], (len(a), 1, 1))], 1))
    T = yaml.safe_load(open(os.path.join(seq, "transforms.yaml")))["os1_cloud_node-pylon_camera_node"]
    T_cam_scan = np.linalg.inv(transform(from_quaternion([T["q"][k] for k in "xyzw"]), [T["t"][k] for k in "xyz"]))
    fx, fy, cx, cy = np.loadtxt(os.path.join(out, "camera_info.txt"))[:4]
    lens = yaml.safe_load(open(os.path.join(out, "pylon_camera_info.yaml")))["distortion_coefficients"]["data"]
    return images, poses, T_cam_scan, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(lens, float)


def scan(seq, k):
    return np.fromfile(os.path.join(seq, "os1_cloud_node_kitti_bin", f"{k:06d}.bin"), np.float32).reshape(-1, 4)


def steps(x):
    """Values in BINS steps with the same number of values each."""
    return np.searchsorted(np.quantile(x.ravel()[::7], np.linspace(0, 1, BINS + 1)[1:-1]), x.ravel()).reshape(x.shape)


def gather(seq, i, images, poses, T_cam_scan, K, around, count):
    """Points around image i in the axes of the camera that it can see, and the contrast of their reflectivity and of the
    image against their neighborhood, in steps."""
    gray = cv2.imread(images[i], cv2.IMREAD_GRAYSCALE).astype(np.float32)
    h, w = gray.shape
    points = []
    for k in range(max(i - around // 4, 0), min(i + around, len(poses[0])), 2):
        x = scan(seq, k)
        r, T = np.linalg.norm(x[:, :3], axis=1), T_cam_scan @ np.linalg.inv(poses[1][i]) @ poses[0][k]
        x = x[(r > 1.5) & (r < 40)]
        points.append(np.c_[x[:, :3] @ T[:3, :3].T + T[:3, 3], x[:, 3]])
    p = np.concatenate(points)
    a, b = np.abs(p[:, 0]) * K[0, 0], np.abs(p[:, 1]) * K[1, 1]
    p = p[(p[:, 2] > 1) & (a < 0.7 * w * p[:, 2]) & (b < 0.7 * h * p[:, 2])]
    # nearest point within a small window. A turn about the center of the camera does not change what it sees
    cell = w / 160
    u, v = ((p[:, j] / p[:, 2] * K[j, j] / cell).astype(int) + 200 for j in (0, 1))
    near = np.full((400, 400), 1e6, np.float32)
    np.minimum.at(near, (v, u), p[:, 2].astype(np.float32))
    near = cv2.erode(near, np.ones((3, 3)))
    p = p[p[:, 2] < near[v, u] * 1.03 + 0.15]
    p = p[np.random.default_rng(i).permutation(len(p))[:count]]
    # contrast of the reflectivity, in cells of half a neighborhood
    r = np.argsort(np.argsort(p[:, 3], kind="stable")).astype(np.float32) / len(p)
    u, v = ((p[:, j] / p[:, 2] * K[j, j] / (w / LOCAL / 2)).astype(int) + 100 for j in (0, 1))
    sums = np.zeros((3, 200, 200), np.float32)
    for m, x in zip(sums, (np.ones_like(r), r, r * r)):
        np.add.at(m, (v, u), x)
    n, mean, square = (cv2.GaussianBlur(m, (0, 0), 2)[v, u] for m in sums)
    mean, square = mean / n, square / n
    r = (r - mean) / np.sqrt(np.maximum(square - mean ** 2, 1e-3))
    # contrast of the image
    gray = cv2.GaussianBlur(gray, (0, 0), w / 640)
    mean = cv2.GaussianBlur(gray, (0, 0), w / LOCAL)
    gray = (gray - mean) / np.sqrt(np.maximum(cv2.GaussianBlur((gray - mean) ** 2, (0, 0), w / LOCAL), 4))
    return p[:, :3].astype(np.float32), steps(r), steps(gray)


def distance(views, angles, K, D):
    """Mean normalized information distance of the views after a turn of the camera by the angles in degrees, 1 means that
    reflectivity and brightness have nothing in common."""
    R, total = exp_so3(np.radians(angles)).astype(np.float32), 0.0
    if np.abs(angles).max() > LIMIT:
        return 1.0
    k1, k2, p1, p2, k3 = D
    for x, step, gray in views:
        q = x @ R.T
        a, b = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
        r = a * a + b * b
        s = 1 + r * (k1 + r * (k2 + r * k3))
        u = np.rint(K[0, 0] * (a * s + 2 * p1 * a * b + p2 * (r + 2 * a * a)) + K[0, 2]).astype(int)
        v = np.rint(K[1, 1] * (b * s + p1 * (r + 2 * b * b) + 2 * p2 * a * b) + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < gray.shape[1]) & (v >= 0) & (v < gray.shape[0])
        n = np.bincount(step[ok] * BINS + gray[v[ok], u[ok]], minlength=BINS * BINS).reshape(BINS, BINS) / max(ok.sum(), 1)
        both, one, other = (-(m[m > 0] * np.log(m[m > 0])).sum() for m in (n.ravel(), n.sum(0), n.sum(1)))
        # few points always seem to have something in common, so take off what chance gives
        total += 1 - (one + other - both - (BINS - 1) ** 2 / (2 * max(ok.sum(), 1))) / max(both, 1e-9)
    return total / len(views)


def refine(views, start, K, D, step=0.25, end=0.03):
    """Walks to the best neighbor in a cube of angles and shrinks the cube when the center is the best."""
    best, value = np.array(start, float), distance(views, start, K, D)
    cube = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cube = cube[np.abs(cube).sum(1) > 0]
    while step > end:
        tried = [distance(views, best + step * c, K, D) for c in cube]
        if min(tried) < value - 1e-9:
            best, value = best + step * cube[int(np.argmin(tried))], min(tried)
        else:
            step /= 2
    return best, value


def search(views, K, D):
    """The best angles, their distance, their standard error, and the share of their gain that the best other angles reach."""
    half = np.arange(-LIMIT, LIMIT + 0.1, 0.5)
    grid = np.stack(np.meshgrid(half, half, half[::2], indexing="ij"), -1).reshape(-1, 3)
    with multiprocessing.Pool(min(4, os.cpu_count())) as pool:
        value = np.array(pool.starmap(distance, [(views[::2], g, K, D) for g in grid], 50))
        starts = []
        for g in grid[np.argsort(value)]:
            if all(np.abs(g - s).max() > 0.9 for s in starts):
                starts.append(g)
            if len(starts) == 6:
                break
        ends = sorted(pool.starmap(refine, [(views, s, K, D) for s in starts]), key=lambda r: r[1])
        found, best = ends[0]
        parts = np.array([r[0] for r in pool.starmap(refine, [(views[k::4], found, K, D) for k in range(4)])])
    others = [r[1] for r in ends if np.abs(r[0] - found).max() > 0.5]
    flat = np.median([distance(views, g, K, D) for g in grid[::40]])
    rival = max(flat - min(others, default=flat), 0) / max(flat - best, 1e-9)
    return found, best, np.linalg.norm(parts.std(0, ddof=1) / 2), rival     # the error is that of the mean of four groups


def angles_of(R):
    """tilt, turn and roll of rig.yaml in degrees from the rotation LiDAR -> camera."""
    R = OPTICAL.T @ R
    return {"tilt": -np.degrees(np.arcsin(R[2, 0])), "turn": np.degrees(np.arctan2(R[1, 0], R[0, 0])),
            "roll": np.degrees(np.arctan2(R[2, 1], R[2, 2]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq", help="folder of the recording that process_recording.py wrote")
    ap.add_argument("--views", type=int, default=24, help="images to use")
    ap.add_argument("--around", type=int, default=32, help="scans to gather for an image")
    a = ap.parse_args()
    images, poses, T_cam_scan, K, D = load(a.seq)
    used = json.load(open(os.path.join(a.seq, "summary.json")))["lidar"]
    index = sorted(images)
    chosen = [index[j] for j in np.linspace(a.around // 4, len(index) - 1 - a.around, a.views).astype(int)]
    views = [gather(a.seq, i, images, poses, T_cam_scan, K, a.around, 8000) for i in chosen]

    found, value, error, rival = search(views, K, D)
    sure = error < 0.3 and rival < 0.75 and np.abs(found).max() < LIMIT - 0.1

    R = exp_so3(np.radians(found)) @ lidar_in_camera({"lidar": used})[:3, :3]
    new = {**used, **{k: round(float(v), 2) for k, v in angles_of(R).items()}}
    print(f"distance        {distance(views, [0, 0, 0], K, D):.4f} -> {value:.4f} with {len(views)} images")
    for k in ("tilt", "turn", "roll"):
        print(f"{k:15s} {used[k]:.2f} -> {new[k]:.2f} degrees")
    print(f"standard error  {error:.2f} degrees, good below 0.3\nother angles    reach {100 * rival:.0f} % of the gain, good below 75 %")
    print("\nlidar: {" + ", ".join(f"{k}: {v}" for k, v in new.items()) + "}" if sure else
          "\nNOT RELIABLE, do not use it. Record a place with trees, posts, curbs or lane marks within 20 m, in good light.")

    T_new, rows = transform(exp_so3(np.radians(found))) @ T_cam_scan, []
    for i in chosen[len(chosen) // 6::max(len(chosen) // 3, 1)][:3]:
        x = scan(a.seq, i)
        T = np.linalg.inv(poses[1][i]) @ poses[0][i]
        x = x[:, :3] @ T[:3, :3].T + T[:3, 3]
        rows.append(np.hstack([overlay(cv2.imread(images[i]), x, M, K, D)[0] for M in (T_cam_scan, T_new)]))
    cv2.imwrite(os.path.join(a.seq, "calibration.jpg"), np.vstack(rows))
    print(f"\nLook at {os.path.join(a.seq, 'calibration.jpg')}, before on the left and after on the right.")
    return 0 if sure else 1


if __name__ == "__main__":
    sys.exit(main())
