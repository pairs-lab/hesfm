#!/usr/bin/env python3
"""
Teaser (Fig. 1): one oblique 3D view of our map in the teaser window, cut into three wedges of the
SAME view (classes, vacuity, cost) so one evidential state reads from pixel to plan, with the
driven path, the camera frustum of one frame and that frame's photo as an inset. No metric in the
figure (venue norm); the window comes from make_teaser_cmp.py's rule.

  make_teaser3d.py --map map_final.csv --box x0 x1 y0 y1 --seq-dir <RELLIS seq> --out fig.pdf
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

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
import render_voxels3d as R                       # noqa: E402
import rellis_lidar as RL                          # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES, LEGEND_CLASSES   # noqa: E402


def frustum(T_wc, K, img_wh, depth=5.0):
    Rm, t = T_wc[:3, :3], T_wc[:3, 3]
    c = -Rm.T @ t
    rays = []
    for u, v in ((0, 0), (img_wh[0], 0), (img_wh[0], img_wh[1]), (0, img_wh[1])):
        d = np.linalg.inv(K) @ np.array([u, v, 1.0])
        rays.append(c + depth * (Rm.T @ (d / d[2])))
    return c, rays


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--box", type=float, nargs=4, required=True)
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--azim", type=float, default=-60.0)
    ap.add_argument("--elev", type=float, default=40.0)
    ap.add_argument("--width-in", type=float, default=3.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    box = tuple(a.box)
    calib = RL.load_sequence_calib(a.seq_dir, lidar="os1")
    n = len(calib.poses)
    traj = np.array([calib.T_lidar_world(i, 0)[:3, 3] for i in range(n)])
    inb = (traj[:, 0] >= box[0]) & (traj[:, 0] < box[1]) & (traj[:, 1] >= box[2]) & (traj[:, 1] < box[3])
    idx = np.nonzero(inb)[0]
    pieces = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
    piece = max(pieces, key=len)
    frame = int(piece[len(piece) // 2])           # the inset frame: middle of the longest drive in the window
    print(f"window {box}, {len(pieces)} drive pieces, inset frame {frame}")
    T_wc = calib.T_lidar_cam @ np.linalg.inv(calib.T_lidar_world(frame, 0))
    c, corners = frustum(T_wc, calib.K, (calib.img_w, calib.img_h))
    LINK = (0.0, 0.447, 0.698)                    # Okabe-Ito blue: frustum and inset border share it
    fr_lines = [([c, q], LINK, 0.06) for q in corners] + [(corners + [corners[0]], LINK, 0.06)]
    m = R.crop(R.load_cells(a.map), box)
    path = [(traj[p] + np.array([0, 0, 0.6]), (0.05, 0.05, 0.05), 0.09) for p in pieces if len(p) > 1]
    view = R.View(azim=a.azim, elev=a.elev, dist=1.32, view_angle=33)
    cost = m["nav_cost"].astype(float)
    lo, hi = np.percentile(cost, [5, 95])
    big = R.render(m["xyz"], R.class_colors(m), box, view, size=(1500, 1000), ambient=0.55, diffuse=0.5,
                   lines=fr_lines + path)
    small = dict(size=(900, 600), lines=path)
    vac = R.render(m["xyz"], R.scalar_colors(m["vacuity"], cmap="viridis"), box, view, ambient=0.30, diffuse=0.65, **small)
    cst = R.render(m["xyz"], R.scalar_colors(cost, cmap="YlOrRd", lo=lo, hi=hi), box, view, ambient=0.30, diffuse=0.65, **small)

    imgs = sorted(glob.glob(os.path.join(a.seq_dir, "pylon_camera_node", "*.jpg")))
    photo = cv2.undistort(cv2.cvtColor(cv2.imread(imgs[min(frame, len(imgs) - 1)]), cv2.COLOR_BGR2RGB),
                          calib.K, RL.DIST_COEFF)
    # layout in inches: one dominant classes panel, then vacuity and cost of the same view
    wf = a.width_in
    h_big, h_leg, h_small, h_bar = wf * 2 / 3, 0.20, (wf / 2) * 2 / 3, 0.17
    Ht = h_big + h_leg + h_small + h_bar
    fig = plt.figure(figsize=(wf, Ht))
    fy = lambda y_in: y_in / Ht
    ax = fig.add_axes([0, fy(Ht - h_big), 1, fy(h_big)]); ax.imshow(big); ax.axis("off")
    ih = 0.36 * wf * calib.img_h / calib.img_w
    ins = fig.add_axes([0.008, fy(Ht - 0.02 - ih), 0.36, fy(ih)])
    ins.imshow(photo); ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(1.0); sp.set_color("#0072B2")
    handles = [plt.Line2D([], [], marker="s", ls="", markersize=4.5, color=CLASS_RGB[i], label=DISPLAY_NAMES[i])
               for i in LEGEND_CLASSES]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, fy(h_small + h_bar + h_leg / 2)),
               ncol=len(handles), fontsize=6.5, frameon=False, handletextpad=0.15, columnspacing=0.7)
    for k, (img, cmap, lab) in enumerate(((vac, "viridis", "vacuity"), (cst, "YlOrRd", "cost"))):
        axs = fig.add_axes([0.5 * k + 0.004, fy(h_bar), 0.492, fy(h_small)]); axs.imshow(img); axs.axis("off")
        axs.text(0.03, 0.95, lab, transform=axs.transAxes, ha="left", va="top", fontsize=7.5)
        cax = fig.add_axes([0.5 * k + 0.16, fy(0.05), 0.20, fy(0.055)])
        cax.imshow(np.linspace(0, 1, 128)[None, :], aspect="auto", cmap=cmap); cax.set_xticks([]); cax.set_yticks([])
        for sp in cax.spines.values():
            sp.set_linewidth(0.3)
        fig.text(0.5 * k + 0.152, fy(0.0775), "low", ha="right", va="center", fontsize=6.5)
        fig.text(0.5 * k + 0.368, fy(0.0775), "high", ha="left", va="center", fontsize=6.5)
    fig.savefig(a.out, dpi=400, facecolor="white")
    fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=400, facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
