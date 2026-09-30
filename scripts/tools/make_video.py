#!/usr/bin/env python3
"""Render supplementary videos from HESFM map dumps.

Two kinds, both written as .mp4 through OpenCV so no ffmpeg binary is needed:

  build   the map accumulating over the sequence, from the per-bin snapshots
          `hesfm_benchmark --dump-map` writes under --accumulate. This is the
          standard mapping-paper supplementary: you watch the map grow as the
          vehicle drives.
  orbit   the final map rotating through 360 degrees. Shows the 3D structure,
          which a single still cannot.

Both accept --mode to pick what is coloured: the semantic labels, the vacuity, or
the conflict mass. The uncertainty views are the ones no baseline can produce, so
they are worth a panel of their own in the supplement.

Frames are rendered at a FIXED extent computed once from the final map, so the
camera does not drift between frames and the video is stable.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_map import CLASS_RGB, CLASS_NAMES, load, _project   # noqa: E402


def colours(d: dict, mode: str, hi: float) -> np.ndarray:
    if mode == "semantic":
        return CLASS_RGB[np.clip(d["label"], 0, len(CLASS_RGB) - 1)]
    v = d["vac"] if mode == "vacuity" else d["conflict"]
    cmap = "inferno" if mode == "vacuity" else "viridis"
    return plt.get_cmap(cmap)(np.clip(v / max(hi, 1e-9), 0, 1))[:, :3]


def render(d, mode, hi, extent, size, view, elev, azim, res, title=None):
    """One frame, as a BGR uint8 array ready for the writer."""
    w, h = size
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("white")

    if len(d["label"]):
        u, v, depth = _project(d["xyz"], view, elev, azim)
        o = np.argsort(depth)
        span = max(extent[1] - extent[0], extent[3] - extent[2])
        s = max((res / max(span, 1e-9) * w) ** 2, 0.5)
        ax.scatter(u[o], v[o], c=colours(d, mode, hi)[o], s=s, marker="s",
                   linewidths=0)

    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.text(0.015, 0.975, title, transform=ax.transAxes, va="top", ha="left",
                fontsize=11, color="black",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=2.5))

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return cv2.cvtColor(np.ascontiguousarray(buf), cv2.COLOR_RGB2BGR)


def extent_of(d, view, elev, azim, pad=0.02):
    u, v, _ = _project(d["xyz"], view, elev, azim)
    dx, dy = np.ptp(u) * pad, np.ptp(v) * pad
    return (u.min() - dx, u.max() + dx, v.min() - dy, v.max() + dy)


def crop_filter(d, crop, min_cells, res):
    if crop:
        x0, x1, y0, y1 = (float(t) for t in crop.split(","))
        m = ((d["xyz"][:, 0] >= x0) & (d["xyz"][:, 0] <= x1) &
             (d["xyz"][:, 1] >= y0) & (d["xyz"][:, 1] <= y1))
        d = {k: v[m] for k, v in d.items()}
    if min_cells > 0 and len(d["label"]):
        from scipy.spatial import cKDTree
        n = cKDTree(d["xyz"][:, :2]).query_ball_point(
            d["xyz"][:, :2], res * 2.0, return_length=True)
        d = {k: v[n >= min_cells] for k, v in d.items()}
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir", help="directory holding bin_*.csv and map_final.csv")
    ap.add_argument("--kind", choices=["build", "orbit"], default="build")
    ap.add_argument("--mode", default="semantic",
                    choices=["semantic", "vacuity", "conflict"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--view", choices=["top", "iso"], default="iso")
    ap.add_argument("--elev", type=float, default=28.0)
    ap.add_argument("--azim", type=float, default=20.0)
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument("--crop", default=None)
    ap.add_argument("--min-cells", type=int, default=0)
    ap.add_argument("--orbit-frames", type=int, default=180)
    ap.add_argument("--hold", type=int, default=12,
                    help="extra frames on the last snapshot, so the video ends on "
                         "the finished map rather than cutting away")
    ap.add_argument("--no-title", action="store_true")
    a = ap.parse_args()

    w, h = (int(t) for t in a.size.split("x"))
    final = crop_filter(load(os.path.join(a.dump_dir, "map_final.csv")),
                        a.crop, a.min_cells, a.res)
    hi = float(np.percentile(final["vac" if a.mode == "vacuity" else "conflict"], 99)) \
        if a.mode != "semantic" else 1.0

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    if not vw.isOpened():
        print("cannot open the video writer", file=sys.stderr)
        return 1

    if a.kind == "build":
        # Fixed extent from the FINAL map so the camera never moves.
        ext = extent_of(final, a.view, a.elev, a.azim)
        snaps = sorted(glob.glob(os.path.join(a.dump_dir, "bin_*.csv")))
        if not snaps:
            print("no bin_*.csv found: run hesfm_benchmark --dump-map with "
                  "--accumulate and a --bin-size", file=sys.stderr)
            return 1
        print(f"build: {len(snaps)} snapshots -> {a.out}")
        for i, s in enumerate(snaps):
            d = crop_filter(load(s), a.crop, a.min_cells, a.res)
            t = None if a.no_title else f"{len(d['label']):,} cells"
            vw.write(render(d, a.mode, hi, ext, (w, h), a.view, a.elev, a.azim, a.res, t))
            if (i + 1) % 10 == 0 or i + 1 == len(snaps):
                print(f"  {i+1}/{len(snaps)}")
        last = render(final, a.mode, hi, ext, (w, h), a.view, a.elev, a.azim, a.res,
                      None if a.no_title else f"{len(final['label']):,} cells")
        for _ in range(a.hold):
            vw.write(last)
    else:
        print(f"orbit: {a.orbit_frames} frames -> {a.out}")
        # One extent over the whole orbit, so the map does not breathe as it turns.
        ex = [extent_of(final, "iso", a.elev, az)
              for az in np.linspace(0, 360, 24, endpoint=False)]
        ext = (min(e[0] for e in ex), max(e[1] for e in ex),
               min(e[2] for e in ex), max(e[3] for e in ex))
        for i, az in enumerate(np.linspace(0, 360, a.orbit_frames, endpoint=False)):
            vw.write(render(final, a.mode, hi, ext, (w, h), "iso", a.elev, az, a.res,
                            None if a.no_title else a.mode))
            if (i + 1) % 30 == 0:
                print(f"  {i+1}/{a.orbit_frames}")

    vw.release()
    print(f"wrote {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
