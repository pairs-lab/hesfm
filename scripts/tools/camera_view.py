#!/usr/bin/env python3
"""Render a dumped map FROM A CAMERA'S VIEWPOINT, so it aligns with the RGB frame.

A top-down crop and a forward-looking photo share no orientation and no scale, so
putting them side by side in a figure asks the reader to do a mental registration
that nobody can do. The BKI mapping papers avoid this by showing the map in the
camera's own view. This does the same, reusing the project chain the precompute
already uses (rellis_lidar.project_points) so the geometry is identical to the one
every number in the paper was produced with, not a second implementation of it.

Pipeline, per frame: world map cells -> that frame's LiDAR frame (inverse pose)
-> camera frame -> pixels, painter-sorted by depth so near surfaces win.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from render_map import CLASS_RGB                                   # noqa: E402
import rellis_lidar as RL                                          # noqa: E402


def load_map(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    d = dict(xyz=a[:, :3], label=a[:, 3].astype(int), vac=a[:, 5])
    if a.shape[1] >= 10:
        d.update(trav=a[:, 7], nav=a[:, 9])
    return d


def render(cells: dict, calib, index: int, first_index: int = 0,
           mode: str = "semantic", hi: float = 1.0, voxel: float = 0.2,
           max_range: float = 0.0, cmap=None) -> np.ndarray:
    """Return an H x W x 3 image of the map as this camera sees it."""
    import cv2
    # Invert exactly the transform project_scan uses to put a scan into the world,
    # rather than rebuilding it from poses by hand: T_lidar_world(index, first) is
    # the sequence's own convention, including which frame counts as the origin.
    T_lw = calib.T_lidar_world(index, first_index)
    Tinv = np.linalg.inv(T_lw)
    xyz = cells["xyz"]
    h = np.c_[xyz, np.ones(len(xyz))]
    local = (Tinv @ h.T).T[:, :3]

    # T_lidar_cam, not T_os1_cam: for lidar='vel' the two differ by vel2os1, and
    # project_scan uses T_lidar_cam.
    uv, mask, depth = RL.project_points(local, calib.K, calib.T_lidar_cam,
                                        img_w=calib.img_w, img_h=calib.img_h)
    if not mask.any():
        return np.full((calib.img_h, calib.img_w, 3), 255, np.uint8)
    keep = depth <= max_range if max_range > 0 else np.ones(len(depth), bool)
    uv, depth = uv[keep], depth[keep]
    idx = np.nonzero(mask)[0][keep]

    if mode == "semantic":
        col = CLASS_RGB[np.clip(cells["label"][idx], 0, len(CLASS_RGB) - 1)]
    else:
        import matplotlib.pyplot as plt
        v = cells[{"vacuity": "vac", "trav": "trav", "cost": "nav"}[mode]][idx]
        cm = cmap or plt.get_cmap("inferno")
        col = cm(np.clip(v / max(hi, 1e-9), 0, 1))[:, :3]
    col = (np.asarray(col)[:, :3] * 255).astype(np.uint8)

    img = np.full((calib.img_h, calib.img_w, 3), 255, np.uint8)
    # Each cell is a CUBE of side `voxel` metres, so its projected side is
    # voxel * f / depth pixels. Drawing every cell at one fixed size is what made
    # the first version of this look empty: at 10 m a 0.2 m cell covers ~56 px and
    # was being drawn as 9. Size follows depth, and the painter's order is far
    # first so nearer surfaces overwrite the ones behind them.
    o = np.argsort(-depth)
    u = uv[o, 0].astype(np.int32)
    v = uv[o, 1].astype(np.int32)
    c = col[o]
    f = float(calib.K[0, 0])
    half = np.clip(voxel * f / np.maximum(depth[o], 1e-6) * 0.5,
                   0.5, max(calib.img_w, calib.img_h)).astype(np.int32)
    W, H = calib.img_w, calib.img_h
    for i in range(len(u)):
        h_ = half[i]
        y0, y1 = max(v[i] - h_, 0), min(v[i] + h_ + 1, H)
        x0, x1 = max(u[i] - h_, 0), min(u[i] + h_ + 1, W)
        if y0 < y1 and x0 < x1:
            img[y0:y1, x0:x1] = c[i]
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=2)
    ap.add_argument("--data-root",
                    default=os.path.expanduser("~/hesfm_dataset/Rellis-3D/Rellis-3D"))
    ap.add_argument("--map", required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--mode", default="semantic",
                    choices=["semantic", "vacuity", "trav", "cost"])
    ap.add_argument("--voxel", type=float, default=0.2,
                    help="map resolution in metres; each cell is drawn at its true "
                         "projected size, voxel*f/depth pixels")
    ap.add_argument("--max-range", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import cv2
    seq_dir = os.path.join(a.data_root, f"0000{a.seq}")
    calib = RL.load_sequence_calib(seq_dir, lidar="os1")
    cells = load_map(a.map)
    hi = float(np.percentile(cells["vac"], 99)) if a.mode == "vacuity" else 1.0
    if a.mode == "cost":
        hi = 100.0
    img = render(cells, calib, a.index, 0, a.mode, hi, a.voxel, a.max_range)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    cv2.imwrite(a.out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"-> {a.out}  ({img.shape[1]}x{img.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
