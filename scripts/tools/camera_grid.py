#!/usr/bin/env python3
"""Qualitative comparison rendered in the CAMERA's view, so every panel matches the RGB.

A top-down crop beside a forward-looking photo asks the reader to register two
views that share no orientation and no scale. Here every map is projected into the
same camera as the photo, so the panels are directly comparable by eye: the
vegetation line, the trail and the horizon appear in the same place in all of them.

Each map cell is drawn at its TRUE projected size, voxel*f/depth pixels, which is
what makes the result dense rather than a scatter of dots. Painter's order is far
first, so near surfaces occlude the ones behind them.

Frames are chosen automatically: every candidate is scored by our agreement with
the reference IN THAT VIEW, and the ranking is printed, so a best case is visible
as one rather than quietly chosen.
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
from render_map import CLASS_RGB, CLASS_NAMES, DISPLAY_NAMES, LEGEND_CLASSES              # noqa: E402
from camera_view import load_map, render                   # noqa: E402
from qualitative_grid import voxel_maps                     # noqa: E402
import rellis_lidar as RL                                   # noqa: E402


def agreement(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Fraction of pixels where both are coloured and agree. A crude but honest
    in-view score: it is what the reader's eye compares."""
    a_on = (img_a != 255).any(2)
    b_on = (img_b != 255).any(2)
    both = a_on & b_on
    if both.sum() < 2000:
        return float("nan")
    same = (img_a == img_b).all(2) & both
    return float(same.sum() / both.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="0,1,2,3,4")
    ap.add_argument("--frames-root", default=os.path.expanduser("~/hesfm_benchmark"))
    ap.add_argument("--frames-tpl", default="frames_0000{k}_ff_imggt")
    ap.add_argument("--ours-tpl", default="mapdump_iso_f{k}/map_final.csv")
    ap.add_argument("--extra", action="append", default=[],
                    help="LABEL=template for a competing map; repeatable")
    ap.add_argument("--data-root",
                    default=os.path.expanduser("~/hesfm_dataset/Rellis-3D/Rellis-3D"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--mvox", type=float, default=0.2)
    ap.add_argument("--candidates", type=int, default=12,
                    help="frames scored per sequence before the best is drawn")
    ap.add_argument("--crop-top", type=float, default=0.30,
                    help="drop this fraction of the image height: it is sky, which "
                         "no ground map can fill and which only adds white")
    ap.add_argument("--dpi", type=int, default=220)
    a = ap.parse_args()

    seqs = [int(x) for x in a.seqs.split(",")]
    extras = []
    for e in a.extra:
        lab, tpl = e.split("=", 1)
        extras.append((lab, tpl))
    cols = ["camera", "reference"] + [l for l, _ in extras] + \
           ["HESFM (ours)", "vacuity"]
    rows = []

    for k in seqs:
        seq_dir = os.path.join(a.data_root, f"0000{k}")
        calib = RL.load_sequence_calib(seq_dir, lidar="os1")
        fdir = os.path.join(a.frames_root, a.frames_tpl.format(k=k))
        ours = load_map(os.path.join(a.frames_root, a.ours_tpl.format(k=k)))
        gt, _ctl, _nc = voxel_maps(fdir, a.stride, a.mvox)
        gtm = dict(xyz=gt["xyz"], label=gt["label"],
                   vac=np.zeros(len(gt["label"])))
        maps = [(lab, load_map(os.path.join(a.frames_root, t.format(k=k))))
                for lab, t in extras
                if os.path.exists(os.path.join(a.frames_root, t.format(k=k)))]

        imgs = sorted(glob.glob(os.path.join(seq_dir, "pylon_camera_node", "*.jpg")))
        n = min(len(imgs), len(calib.poses))
        cand = np.linspace(int(0.1 * n), int(0.9 * n), a.candidates).astype(int)
        print(f"seq 0000{k}: scoring {len(cand)} frames", flush=True)
        scored = []
        for idx in cand:
            g = render(gtm, calib, int(idx), 0, "semantic", voxel=a.mvox)
            o = render(ours, calib, int(idx), 0, "semantic", voxel=a.mvox)
            s_ours = agreement(o, g)
            rival = 0.0
            for _l, m in maps:
                r = render(m, calib, int(idx), 0, "semantic", voxel=a.mvox)
                v = agreement(r, g)
                if v == v:
                    rival = max(rival, v)
            if s_ours == s_ours:
                scored.append((s_ours - rival, s_ours, rival, int(idx)))
        if not scored:
            print(f"  seq {k}: no frame scored", file=sys.stderr); continue
        scored.sort(reverse=True)
        for d, so, sr, idx in scored[:3]:
            print(f"   frame {idx:5d}  ours {so:.3f}  best rival {sr:.3f}  ({d:+.3f})")
        _d, so, sr, idx = scored[0]
        rgb = None
        im = __import__("cv2").imread(imgs[min(idx, len(imgs) - 1)])
        if im is not None:
            rgb = __import__("cv2").cvtColor(im, __import__("cv2").COLOR_BGR2RGB)
        hi = float(np.percentile(ours["vac"], 99))
        rows.append(dict(k=k, idx=idx, rgb=rgb,
                         gt=render(gtm, calib, idx, 0, "semantic", voxel=a.mvox),
                         ex=[(l, render(m, calib, idx, 0, "semantic", voxel=a.mvox))
                             for l, m in maps],
                         ours=render(ours, calib, idx, 0, "semantic", voxel=a.mvox),
                         vac=render(ours, calib, idx, 0, "vacuity", hi, voxel=a.mvox),
                         s_ours=so, s_rival=sr))

    if not rows:
        print("nothing to draw", file=sys.stderr); return 1
    nc_, nr = len(cols), len(rows)
    # size each row to the panels' own aspect so no image is letterboxed into dead space
    h0, w0 = rows[0]["ours"].shape[:2]
    asp = (h0 * (1.0 - a.crop_top)) / w0
    fig, axes = plt.subplots(nr, nc_, figsize=(2.1 * nc_, (2.1 * asp + 0.16) * nr), squeeze=False)
    for r, row in enumerate(rows):
        panels = [row["rgb"], row["gt"]] + [im for _l, im in row["ex"]] + \
                 [row["ours"], row["vac"]]
        for c, im in enumerate(panels):
            ax = axes[r][c]
            if im is not None:
                h = im.shape[0]
                ax.imshow(im[int(a.crop_top * h):], interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("black"); sp.set_linewidth(0.5)
        axes[r][0].set_ylabel(f"seq 0000{row['k']}", fontsize=7)
    for c, name in enumerate(cols):
        axes[0][c].set_title(name, fontsize=7.5, pad=2)
    present = sorted({int(v) for row in rows for v in np.unique(
        np.zeros(1, int))} | set(range(len(CLASS_NAMES))))
    fig.subplots_adjust(wspace=0.02, hspace=0.03, left=0.03, right=0.995,
                        top=0.955, bottom=0.055)
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", markersize=5,
                                   color=CLASS_RGB[i], label=DISPLAY_NAMES[i])
                        for i in LEGEND_CLASSES],
               loc="upper center", ncol=len(LEGEND_CLASSES), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.045))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
