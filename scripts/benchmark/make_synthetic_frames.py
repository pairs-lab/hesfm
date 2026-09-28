#!/usr/bin/env python3
"""
Write a small synthetic benchmark-frames directory (.hbf + index.json) for
smoke-testing `hesfm_benchmark` without any dataset.

Scene (world frame, metres): a ground plane at z=0 labelled grass (5) with a
paved strip (2) along the x axis (|y| < strip half-width), and a few
vegetation (6) ellipsoid blobs standing on the ground. The sensor origin moves
along +x by --step per frame. Every point carries a Dirichlet alpha that is
confidently one-hot on its true class, perturbed by --noise on the other
classes and by --flip-rate label flips (argmax moved to a random wrong class).
gt is the true class (255 on a small --ignore-rate subset).

Format: see the header comment of src/tools/hesfm_benchmark.cpp (HBF1).

Usage:
    python3 make_synthetic_frames.py --out /tmp/synth --frames 6 --points 3000
    python3 make_synthetic_frames.py --out /tmp/synth_flip --flip-rate 0.3
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from typing import List, Tuple

import numpy as np

OFFROAD7 = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
PALETTE = [(0, 0, 255), (255, 0, 0), (128, 128, 128), (160, 110, 60),
           (139, 90, 43), (0, 200, 0), (0, 100, 0)]
GRASS, PAVED, VEG = 5, 2, 6

HEADER = struct.Struct("<4sIIId3f")   # magic, N, C, frame_index, timestamp, origin[3]


def write_hbf(path: str, index: int, timestamp: float, origin: np.ndarray,
              xyz: np.ndarray, alpha: np.ndarray, gt: np.ndarray, rgb: np.ndarray) -> None:
    n, c = alpha.shape
    assert xyz.shape == (n, 3) and gt.shape == (n,) and rgb.shape == (n, 3)
    with open(path, "wb") as fh:
        fh.write(HEADER.pack(b"HBF1", n, c, index, float(timestamp),
                             float(origin[0]), float(origin[1]), float(origin[2])))
        fh.write(np.ascontiguousarray(xyz, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(alpha, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(gt, dtype=np.uint8).tobytes())
        fh.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def blob_centres(n_frames: int, step: float, rng: np.random.Generator) -> List[Tuple[float, float, float, float]]:
    """(cx, cy, radius_xy, height) for vegetation blobs spread along the path."""
    span = max(step * n_frames, 6.0)
    out = []
    for i in range(max(4, n_frames)):
        cx = -3.0 + span * (i + 0.5) / max(4, n_frames)
        cy = rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 6.0)
        out.append((cx, cy, rng.uniform(0.8, 1.6), rng.uniform(1.0, 2.5)))
    return out


def sample_frame(rng: np.random.Generator, origin: np.ndarray, n_points: int,
                 extent: float, strip: float, blobs, veg_frac: float):
    n_veg = int(n_points * veg_frac)
    n_ground = n_points - n_veg

    # Ground plane: uniform in a square around the sensor, small z jitter.
    gx = rng.uniform(origin[0] - extent, origin[0] + extent, n_ground)
    gy = rng.uniform(-extent, extent, n_ground)
    gz = rng.normal(0.0, 0.02, n_ground)
    g_cls = np.where(np.abs(gy) < strip, PAVED, GRASS).astype(np.int64)

    # Vegetation: points on ellipsoid shells of the blobs within range.
    in_range = [b for b in blobs if abs(b[0] - origin[0]) < extent]
    if not in_range:
        in_range = blobs[:1]
    pick = rng.integers(0, len(in_range), n_veg)
    vx = np.empty(n_veg); vy = np.empty(n_veg); vz = np.empty(n_veg)
    for k, (cx, cy, r, h) in enumerate(in_range):
        m = pick == k
        cnt = int(m.sum())
        if cnt == 0:
            continue
        u = rng.uniform(0, 2 * np.pi, cnt)
        v = rng.uniform(0, np.pi, cnt)
        rad = r * rng.uniform(0.85, 1.0, cnt)
        vx[m] = cx + rad * np.cos(u) * np.sin(v)
        vy[m] = cy + rad * np.sin(u) * np.sin(v)
        vz[m] = h * 0.5 + (h * 0.5) * np.cos(v)
    v_cls = np.full(n_veg, VEG, dtype=np.int64)

    xyz = np.concatenate([np.stack([gx, gy, gz], 1), np.stack([vx, vy, vz], 1)], 0)
    cls = np.concatenate([g_cls, v_cls], 0)
    perm = rng.permutation(len(cls))
    return xyz[perm].astype(np.float32), cls[perm]


def make_alpha(rng: np.random.Generator, cls: np.ndarray, num_classes: int,
               strength: float, noise: float, flip_rate: float):
    n = len(cls)
    ev = rng.uniform(0.0, noise, (n, num_classes))
    ev[np.arange(n), cls] += strength * rng.uniform(0.6, 1.2, n)
    if flip_rate > 0:
        flip = rng.uniform(size=n) < flip_rate
        idx = np.nonzero(flip)[0]
        wrong = (cls[idx] + rng.integers(1, num_classes, len(idx))) % num_classes
        # Move the dominant evidence onto a wrong class (keep the row's mass).
        true_ev = ev[idx, cls[idx]].copy()
        ev[idx, cls[idx]] = ev[idx, wrong]
        ev[idx, wrong] = true_ev
    return (ev + 1.0).astype(np.float32)   # alpha = evidence + 1 >= 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--points", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step", type=float, default=1.5, help="sensor motion along +x per frame (m)")
    ap.add_argument("--extent", type=float, default=8.0, help="half-size of the sampled square (m)")
    ap.add_argument("--strip", type=float, default=1.5, help="paved strip half-width (m)")
    ap.add_argument("--veg-frac", type=float, default=0.25)
    ap.add_argument("--strength", type=float, default=30.0, help="evidence on the true class")
    ap.add_argument("--noise", type=float, default=0.5, help="max uniform evidence on other classes")
    ap.add_argument("--flip-rate", type=float, default=0.0, help="fraction of points whose argmax is wrong")
    ap.add_argument("--ignore-rate", type=float, default=0.02, help="fraction of gt set to 255")
    ap.add_argument("--sensor-height", type=float, default=1.5)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    C = len(OFFROAD7)
    blobs = blob_centres(args.frames, args.step, rng)
    palette = np.asarray(PALETTE, dtype=np.uint8)

    entries = []
    for i in range(args.frames):
        origin = np.array([args.step * i, 0.0, args.sensor_height], dtype=np.float64)
        xyz, cls = sample_frame(rng, origin, args.points, args.extent, args.strip, blobs, args.veg_frac)
        alpha = make_alpha(rng, cls, C, args.strength, args.noise, args.flip_rate)
        gt = cls.astype(np.uint8)
        if args.ignore_rate > 0:
            gt[rng.uniform(size=len(gt)) < args.ignore_rate] = 255
        rgb = palette[cls]
        fname = f"{i:06d}.hbf"
        write_hbf(os.path.join(args.out, fname), i, i / 10.0, origin, xyz, alpha, gt, rgb)
        entries.append({"file": fname, "index": i, "n": int(len(cls))})

    index = {
        "sequence": "synthetic",
        "lidar": "synthetic",
        "num_classes": C,
        "class_names": OFFROAD7,
        "checkpoint": "none",
        "world_frame": "first-pose-of-sequence",
        "generator": {"seed": args.seed, "frames": args.frames, "points": args.points,
                      "strength": args.strength, "noise": args.noise,
                      "flip_rate": args.flip_rate, "ignore_rate": args.ignore_rate},
        "frames": entries,
    }
    with open(os.path.join(args.out, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    print(f"wrote {args.frames} frames x {args.points} pts (flip {args.flip_rate:.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
