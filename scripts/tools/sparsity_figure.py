#!/usr/bin/env python3
"""Show the sparsity crossover that Sec. V reports as a curve.

TOP-DOWN, deliberately, unlike Fig. 10. A camera-view render draws each cell at its
projected size, so cells overlap and the panel saturates: measured on this very
figure, the control's in-frame cell count falls 5x between 100 % and 5 % of frames
while its rendered coverage falls only 4.5 points. That view can show WHAT a map
contains but not HOW DENSE it is, and density is the entire point here. A top-down
raster at the map resolution does show it, one pixel per cell.

The headline of the sparsity sweep is that the no-kernel control is the better map
when every frame is available and the worse one when few are, because plain
accumulation leaves holes that kernel inference fills. A curve states that; this
shows it. Rows are the two ends of the sweep, columns are the reference, the
control and our map, all in the camera's own view so they align with the photo.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Text in the paper's font: Times-like serif with STIX math, fonts embedded as TrueType.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from render_map import CLASS_RGB, CLASS_NAMES, DISPLAY_NAMES, LEGEND_CLASSES          # noqa: E402
from camera_view import load_map                       # noqa: E402
from qualitative_grid import voxel_maps, draw, crop     # noqa: E402
import rellis_lidar as RL                               # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=2)
    ap.add_argument("--frames-root", default=os.path.expanduser("~/hesfm_benchmark"))
    ap.add_argument("--data-root",
                    default=os.path.expanduser("~/hesfm_dataset/Rellis-3D/Rellis-3D"))
    ap.add_argument("--index", type=int, default=None)
    ap.add_argument("--mvox", type=float, default=0.2)
    ap.add_argument("--win", type=float, default=25.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=450)
    ap.add_argument("--width-in", type=float, default=3.5, help="printed width: one IEEE column")
    a = ap.parse_args()

    k = a.seq
    seq_dir = os.path.join(a.data_root, f"0000{k}")
    calib = RL.load_sequence_calib(seq_dir, lidar="os1")
    fdir = os.path.join(a.frames_root, f"frames_0000{k}_ff_imggt")
    imgs = sorted(glob.glob(os.path.join(seq_dir, "pylon_camera_node", "*.jpg")))
    idx = a.index if a.index is not None else int(0.55 * min(len(imgs), len(calib.poses)))
    print(f"seq 0000{k}, camera frame {idx}")

    # one window, used for both densities so the comparison is like for like
    box = None
    rows = []
    for stride, avail in ((1, 100), (20, 5)):
        ours = load_map(os.path.join(a.frames_root,
                                     f"mapdump_s{stride}_f{k}/map_final.csv"))
        gt, ctl, _ = voxel_maps(fdir, stride, a.mvox)
        gtm = dict(xyz=gt["xyz"], label=gt["label"], vac=np.zeros(len(gt["label"])))
        ctm = dict(xyz=ctl["xyz"], label=ctl["label"], vac=np.zeros(len(ctl["label"])))
        if box is None:
            # densest window of the FULL-density map, reused at both densities
            x0, x1 = ours["xyz"][:, 0].min(), ours["xyz"][:, 0].max()
            y0, y1 = ours["xyz"][:, 1].min(), ours["xyz"][:, 1].max()
            best = (-1.0, None)
            for xa in np.arange(x0, max(x1 - a.win, x0) + 1e-9, a.win / 3):
                for ya in np.arange(y0, max(y1 - a.win, y0) + 1e-9, a.win / 3):
                    b = (xa, xa + a.win, ya, ya + a.win)
                    sel = ((ours["xyz"][:, 0] >= b[0]) & (ours["xyz"][:, 0] <= b[1]) &
                           (ours["xyz"][:, 1] >= b[2]) & (ours["xyz"][:, 1] <= b[3]))
                    if sel.sum() < 500:
                        continue
                    kk = np.floor(ours["xyz"][sel][:, :2] / a.mvox).astype(np.int64)
                    f = len(set(map(tuple, kk))) / ((a.win / a.mvox) ** 2)
                    if f > best[0]:
                        best = (f, b)
            box = best[1]
            print(f"  window {box[0]:.0f},{box[2]:.0f} .. {box[1]:.0f},{box[3]:.0f} m")
        def infill(m):
            s_ = ((m["xyz"][:, 0] >= box[0]) & (m["xyz"][:, 0] <= box[1]) &
                  (m["xyz"][:, 1] >= box[2]) & (m["xyz"][:, 1] <= box[3]))
            k_ = np.floor(m["xyz"][s_][:, :2] / a.mvox).astype(np.int64)
            return 100.0 * len(set(map(tuple, k_))) / ((a.win / a.mvox) ** 2)
        fc, fo = infill(ctm), infill(ours)
        print(f"  {avail:3d}% of frames: control {len(ctl['label']):,} cells "
              f"({fc:.0f}% of window), ours {len(ours['label']):,} ({fo:.0f}%)")
        rows.append(dict(avail=avail, gt=crop(gtm, box), ctl=crop(ctm, box),
                         ours=crop(ours, box), fc=fc, fo=fo))

    import cv2
    im = cv2.imread(imgs[min(idx, len(imgs) - 1)])
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im is not None else None

    cols = ["reference", "no-kernel control", "HESFM (ours)"]
    # drawn at its printed width, so the text prints at the sizes set here
    fig, ax = plt.subplots(2, 3, figsize=(a.width_in, 0.80 * a.width_in))
    for r, row in enumerate(rows):
        for c, (m, fill) in enumerate(((row["gt"], None), (row["ctl"], row["fc"]),
                                       (row["ours"], row["fo"]))):
            A = ax[r][c]
            draw(A, m, "semantic", box, a.mvox, fill_cells=0)
            if fill is not None:
                A.set_xlabel(f"{fill:.0f}% filled", fontsize=7, labelpad=1.0,
                             fontweight="bold" if c == 2 else "normal")
        ax[r][0].set_ylabel(f"{row['avail']}% of frames", fontsize=7.5, labelpad=2)
    for c, t in enumerate(cols):
        ax[0][c].set_title(t, fontsize=7.5, pad=2)
    # one scale bar, in the first panel only (panels are in metres via the imshow extent)
    x0b, y0b = box[0] + 1.2, box[2] + 1.4
    ax[0][0].plot([x0b, x0b + 5.0], [y0b, y0b], color="black", lw=1.6, solid_capstyle="butt")
    ax[0][0].text(x0b + 2.5, y0b + 0.6, "5 m", ha="center", va="bottom", fontsize=6.5,
                  bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    fig.subplots_adjust(wspace=0.04, hspace=0.16, left=0.06, right=0.995,
                        top=0.95, bottom=0.11)
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", markersize=4,
                                   color=CLASS_RGB[i], label=DISPLAY_NAMES[i])
                        for i in LEGEND_CLASSES],
               loc="upper center", ncol=len(LEGEND_CLASSES), fontsize=6.5, frameon=False,
               handletextpad=0.1, columnspacing=0.9, bbox_to_anchor=(0.5, 0.075))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
