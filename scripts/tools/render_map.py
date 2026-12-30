#!/usr/bin/env python3
"""Render a dumped HESFM map as publication figures.

Input is the CSV written by `hesfm_benchmark --dump-map`:
    x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost,...

Produces a top-down orthographic view, which is what the BKI mapping papers show
for RELLIS (see E2-BKI's whole-view figure). Four panels are available:

    semantic   the class map, the thing every baseline shows
    vacuity    how uncertain each cell is, which the baselines cannot show
    conflict   where observations disagree, i.e. the class boundaries
    risk       what a planner reads, from green (free) to red (blocked)

Rendering is painter's-algorithm: cells are sorted by height so the topmost
surface wins, which for a ground vehicle gives a clean bird's-eye map without
needing a 3D engine. Matplotlib only, no display required.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# offroad7 palette, matching scripts/datasets/rellis_offroad.py OFFROAD7_PALETTE.
CLASS_NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
# Names as the paper's tables print them (RELLIS-3D's water is the paper's puddle), and the classes a
# legend shows: unpaved never occurs in RELLIS-3D, so it is left out of every key.
DISPLAY_NAMES = ["puddle", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
LEGEND_CLASSES = [0, 1, 2, 4, 5, 6]
CLASS_RGB = np.array([
    [0, 0, 255],        # water
    [204, 153, 255],    # object
    [255, 255, 0],      # paved
    [255, 153, 204],    # unpaved
    [153, 76, 0],       # dirt
    [111, 255, 74],     # grass
    [0, 102, 0],        # vegetation
], dtype=float) / 255.0


def load(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    d = dict(xyz=a[:, :3], label=a[:, 3].astype(int),
             conf=a[:, 4], vac=a[:, 5], conflict=a[:, 6])
    if a.shape[1] > 9:
        d["risk"] = a[:, 9] / 100.0
    return d


def _project(xyz: np.ndarray, view: str, elev: float, azim: float):
    """Return (u, v, depth) screen coordinates.

    `top` is orthographic from above. `iso` is the oblique view the BKI mapping
    papers use for RELLIS: it reads far better than top-down because the vertical
    structure (tree lines, banks) separates from the ground plane. Depth is the
    painter's-algorithm key, so cells nearer the camera are drawn last.
    """
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if view == "top":
        return x, y, z
    a = np.deg2rad(azim)
    e = np.deg2rad(elev)
    # rotate about z, then tilt: a standard oblique camera.
    xr = x * np.cos(a) - y * np.sin(a)
    yr = x * np.sin(a) + y * np.cos(a)
    u = xr
    v = yr * np.sin(e) + z * np.cos(e)
    depth = yr * np.cos(e) - z * np.sin(e)
    return u, v, depth


def topdown(ax, d: dict, mode: str, res: float, clip: float,
            view: str = "top", elev: float = 35.0, azim: float = 0.0) -> None:
    """Paint cells with a painter's algorithm so the visible surface wins."""
    u, v, depth = _project(d["xyz"], view, elev, azim)
    order = np.argsort(depth)
    x, y = u[order], v[order]

    if mode == "semantic":
        lab = np.clip(d["label"][order], 0, len(CLASS_RGB) - 1)
        c = CLASS_RGB[lab]
    elif mode == "vacuity":
        v = d["vac"][order]
        hi = np.percentile(v, clip) if clip < 100 else v.max()
        c = plt.get_cmap("inferno")(np.clip(v / max(hi, 1e-9), 0, 1))
    elif mode == "conflict":
        v = d["conflict"][order]
        hi = np.percentile(v, clip) if clip < 100 else v.max()
        c = plt.get_cmap("viridis")(np.clip(v / max(hi, 1e-9), 0, 1))
    elif mode == "risk":
        c = plt.get_cmap("RdYlGn_r")(np.clip(d["risk"][order], 0, 1))
    else:
        raise ValueError(mode)

    # Marker sized so neighbouring cells just touch at the chosen extent.
    span = max(x.max() - x.min(), y.max() - y.min())
    pts = ax.get_window_extent().width
    s = max((res / max(span, 1e-9) * pts) ** 2, 0.5)

    ax.scatter(x, y, c=c, s=s, marker="s", linewidths=0, rasterized=True)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main() -> int:
    global CLASS_NAMES, CLASS_RGB
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--classes", choices=["offroad7", "urban11"], default="offroad7",
                    help="classes of the network, urban11 is the one of KITTI-360")
    ap.add_argument("--max-height", type=float, default=None,
                    help="leave out cells more than this above the lowest cell below them (m), "
                         "so that tree crowns do not hide the ground")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--prefix", default="map")
    ap.add_argument("--modes", default="semantic,vacuity,conflict")
    ap.add_argument("--res", type=float, default=0.2, help="map resolution (m)")
    ap.add_argument("--clip", type=float, default=99.0,
                    help="percentile for the top of the heat scale")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--crop", default=None,
                    help="xmin,xmax,ymin,ymax in metres. The whole sequence is a "
                         "270 m corridor; a crop is what the BKI papers show.")
    ap.add_argument("--view", choices=["top", "iso"], default="top")
    ap.add_argument("--elev", type=float, default=35.0)
    ap.add_argument("--azim", type=float, default=0.0)
    ap.add_argument("--min-cells", type=int, default=0,
                    help="drop cells whose 0.2 m neighbourhood is emptier than this. "
                         "Removes the radial scan-line streaks that distant, sparsely "
                         "sampled returns leave behind; they are real map cells but "
                         "they dominate a top-down view and hide the structure.")
    a = ap.parse_args()

    d = load(a.csv)
    if a.classes == "urban11":
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from datasets.kitti360_urban11 import URBAN11_NAMES, URBAN11_PALETTE
        CLASS_NAMES, CLASS_RGB = list(URBAN11_NAMES), np.array(URBAN11_PALETTE, dtype=float) / 255.0

    if a.max_height is not None:
        ij = np.round(d["xyz"][:, :2] / a.res).astype(np.int64)
        _, column = np.unique(ij - ij.min(0), axis=0, return_inverse=True)
        lowest = np.full(column.max() + 1, np.inf)
        np.minimum.at(lowest, column, d["xyz"][:, 2])
        m = d["xyz"][:, 2] - lowest[column] <= a.max_height
        d = {k: v[m] for k, v in d.items()}

    if a.crop:
        x0, x1, y0, y1 = (float(v) for v in a.crop.split(","))
        m = ((d["xyz"][:, 0] >= x0) & (d["xyz"][:, 0] <= x1) &
             (d["xyz"][:, 1] >= y0) & (d["xyz"][:, 1] <= y1))
        d = {k: v[m] for k, v in d.items()}
        print(f"crop -> {len(d['label']):,} cells")

    if a.min_cells > 0:
        from scipy.spatial import cKDTree
        tree = cKDTree(d["xyz"][:, :2])
        n = tree.query_ball_point(d["xyz"][:, :2], a.res * 2.0, return_length=True)
        m = n >= a.min_cells
        print(f"density filter (>= {a.min_cells} neighbours in {a.res*2:.1f} m) -> "
              f"{int(m.sum()):,} of {len(m):,} cells kept")
        d = {k: v[m] for k, v in d.items()}
    print(f"{len(d['label']):,} cells  "
          f"x [{d['xyz'][:,0].min():.0f},{d['xyz'][:,0].max():.0f}] "
          f"y [{d['xyz'][:,1].min():.0f},{d['xyz'][:,1].max():.0f}] m")
    for i, n in enumerate(CLASS_NAMES):
        k = int((d["label"] == i).sum())
        if k:
            print(f"  {n:11} {k:>8,}  {100*k/len(d['label']):5.1f}%")

    os.makedirs(a.out_dir, exist_ok=True)
    _u, _v, _ = _project(d["xyz"], a.view, a.elev, a.azim)
    ex, ey = np.ptp(_u), np.ptp(_v)
    for mode in a.modes.split(","):
        fig, ax = plt.subplots(figsize=(a.width, a.width * ey / max(ex, 1e-9)))
        fig.subplots_adjust(0, 0, 1, 1)
        topdown(ax, d, mode, a.res, a.clip, a.view, a.elev, a.azim)
        if mode == "semantic" and a.legend:
            present = [i for i in range(len(CLASS_NAMES)) if (d["label"] == i).any()]
            ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", markersize=6,
                                          color=CLASS_RGB[i], label=CLASS_NAMES[i])
                               for i in present],
                      loc="lower right", fontsize=7, frameon=False)
        p = os.path.join(a.out_dir, f"{a.prefix}_{mode}.png")
        fig.savefig(p, dpi=a.dpi, bbox_inches="tight", pad_inches=0.01,
                    facecolor="white")
        plt.close(fig)
        print(f"  -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
