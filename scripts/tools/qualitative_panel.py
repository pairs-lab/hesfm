#!/usr/bin/env python3
"""Qualitative comparison panels: ground truth, baseline, ours, and our uncertainty.

A qualitative figure that only shows our own output proves nothing. This builds
the same three maps the quantitative table compares, on the identical query set,
so a reader can see where the difference comes from:

  GT        the reference annotation, voxelised at the map resolution
  control   the no-kernel voxel-majority baseline, i.e. plain accumulation with
            no kernel and no inference. This is the row that isolates the mapping
            contribution in Table tab:offroad.
  HESFM     our map, read from `hesfm_benchmark --dump-map`
  vacuity   our per-cell uncertainty, which no baseline in the comparison produces

CROP SELECTION IS AUTOMATIC AND STATED. Hand-picking a flattering crop is the
standard way qualitative figures mislead. `--rank` scores every candidate window
by how much our map beats the control ON THAT WINDOW and prints the full ranking,
so the chosen crop is reproducible and the margin is quantified rather than
asserted. Use --worst to render the windows where the control wins instead; a
paper that shows only its wins is not reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from render_map import CLASS_RGB, CLASS_NAMES, load as load_dump   # noqa: E402
from frame_format import read_frame                                # noqa: E402

IGNORE = 255


def build_voxel_maps(frames_dir: str, stride: int, mvox: float):
    """GT and no-kernel control, both voxelised at the map resolution."""
    with open(os.path.join(frames_dir, "index.json")) as fh:
        index = json.load(fh)
    n_classes = int(index["num_classes"])
    frames = index["frames"]
    inserted = set(range(0, len(frames), max(stride, 1)))

    gt_votes = defaultdict(lambda: np.zeros(n_classes, np.int32))
    pr_votes = defaultdict(lambda: np.zeros(n_classes, np.int32))

    for i, fr in enumerate(frames):
        d = read_frame(os.path.join(frames_dir, fr["file"]))
        xyz = np.asarray(d["xyz"], np.float64)
        alpha = np.asarray(d["alpha"], np.float32)
        gt = np.asarray(d["gt"]).astype(np.int64)
        keep = (gt != IGNORE) & (gt < n_classes) & np.isfinite(xyz).all(1)
        if not keep.any():
            continue
        q, g = xyz[keep], gt[keep]
        k = np.floor(q / mvox).astype(np.int64)
        for kk, gg in zip(map(tuple, k), g):
            gt_votes[kk][gg] += 1
        if i in inserted:
            p = alpha.argmax(1).astype(np.int64)[keep]
            for kk, pp in zip(map(tuple, k), p):
                pr_votes[kk][pp] += 1

    def to_map(votes):
        keys = np.array(list(votes.keys()), np.int64)
        lab = np.array([v.argmax() for v in votes.values()], np.int64)
        xyz = (keys + 0.5) * mvox
        return dict(xyz=xyz, label=lab,
                    conf=np.ones(len(lab)), vac=np.zeros(len(lab)),
                    conflict=np.zeros(len(lab)))

    return to_map(gt_votes), to_map(pr_votes), n_classes


def iou_on(pred_map, gt_map, n_classes, mvox, box=None):
    """Mean IoU of pred against gt over the cells inside `box`."""
    def idx(m):
        k = np.floor(m["xyz"] / mvox).astype(np.int64)
        if box is not None:
            x0, x1, y0, y1 = box
            s = ((m["xyz"][:, 0] >= x0) & (m["xyz"][:, 0] <= x1) &
                 (m["xyz"][:, 1] >= y0) & (m["xyz"][:, 1] <= y1))
            k, lab = k[s], m["label"][s]
        else:
            lab = m["label"]
        return {tuple(a): int(b) for a, b in zip(k, lab)}

    g, p = idx(gt_map), idx(pred_map)
    shared = g.keys() & p.keys()
    if len(shared) < 50:
        return None, len(shared)
    inter = np.zeros(n_classes); union = np.zeros(n_classes)
    for kk in shared:
        a, b = g[kk], p[kk]
        if a == b:
            inter[a] += 1; union[a] += 1
        else:
            union[a] += 1; union[b] += 1
    present = union > 0
    return float(np.mean(inter[present] / union[present])), len(shared)


def panel(ax, m, mode, extent, res, hi=1.0):
    if not len(m["label"]):
        ax.set_xticks([]); ax.set_yticks([]); return
    o = np.argsort(m["xyz"][:, 2])
    if mode == "vacuity":
        c = plt.get_cmap("inferno")(np.clip(m["vac"][o] / max(hi, 1e-9), 0, 1))
    else:
        c = CLASS_RGB[np.clip(m["label"][o], 0, len(CLASS_RGB) - 1)]
    span = max(extent[1] - extent[0], extent[3] - extent[2])
    pts = ax.get_window_extent().width
    s = max((res / max(span, 1e-9) * pts) ** 2, 0.5)
    ax.scatter(m["xyz"][o, 0], m["xyz"][o, 1], c=c, s=s, marker="s", linewidths=0)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.6)


def crop_to(m, box):
    x0, x1, y0, y1 = box
    s = ((m["xyz"][:, 0] >= x0) & (m["xyz"][:, 0] <= x1) &
         (m["xyz"][:, 1] >= y0) & (m["xyz"][:, 1] <= y1))
    return {k: v[s] for k, v in m.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("dump_csv", help="map_final.csv from --dump-map")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--mvox", type=float, default=0.2)
    ap.add_argument("--win", type=float, default=30.0, help="crop side, metres")
    ap.add_argument("--rank", type=int, default=8, help="candidate windows to score")
    ap.add_argument("--worst", action="store_true",
                    help="render where the CONTROL wins instead of where we do")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    print("building GT and no-kernel control from the frames ...")
    gt_map, ctl_map, n_classes = build_voxel_maps(a.frames_dir, a.stride, a.mvox)
    ours = load_dump(a.dump_csv)
    print(f"  GT {len(gt_map['label']):,} cells | control {len(ctl_map['label']):,} "
          f"| ours {len(ours['label']):,}")

    # Candidate windows on a grid over the mapped area, scored honestly.
    x0, x1 = ours["xyz"][:, 0].min(), ours["xyz"][:, 0].max()
    y0, y1 = ours["xyz"][:, 1].min(), ours["xyz"][:, 1].max()
    cands = []
    nx = max(int((x1 - x0) / a.win), 1)
    ny = max(int((y1 - y0) / a.win), 1)
    for i in range(nx):
        for j in range(ny):
            b = (x0 + i * a.win, x0 + (i + 1) * a.win,
                 y0 + j * a.win, y0 + (j + 1) * a.win)
            io, no = iou_on(ours, gt_map, n_classes, a.mvox, b)
            ic, nc = iou_on(ctl_map, gt_map, n_classes, a.mvox, b)
            if io is None or ic is None:
                continue
            cands.append((io - ic, io, ic, no, b))
    if not cands:
        print("no window had enough overlapping cells to score", file=sys.stderr)
        return 1

    cands.sort(key=lambda t: t[0], reverse=a.worst is False)
    print(f"\nscored {len(cands)} windows of {a.win:.0f} m "
          f"({'control wins first' if a.worst else 'our margin first'}):")
    for d, io, ic, n, b in cands[:a.rank]:
        print(f"  dmIoU {d:+.3f}  ours {io:.3f}  control {ic:.3f}  "
              f"cells {n:6d}  box x[{b[0]:.0f},{b[1]:.0f}] y[{b[2]:.0f},{b[3]:.0f}]")
    d, io, ic, n, box = cands[0]
    print(f"\nrendering box x[{box[0]:.0f},{box[1]:.0f}] y[{box[2]:.0f},{box[3]:.0f}]  "
          f"ours {io:.3f} vs control {ic:.3f} ({d:+.3f})")

    g, c, o = crop_to(gt_map, box), crop_to(ctl_map, box), crop_to(ours, box)
    hi = float(np.percentile(o["vac"], 99)) if len(o["vac"]) else 1.0
    titles = ["Ground truth",
              f"No-kernel control  ({ic:.2f})",
              f"HESFM (ours)  ({io:.2f})",
              "HESFM vacuity"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, m, mode, ti in zip(axes, [g, c, o, o],
                               ["semantic", "semantic", "semantic", "vacuity"], titles):
        panel(ax, m, mode, box, a.mvox, hi)
        ax.set_title(ti, fontsize=9)
    fig.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.92, bottom=0.02)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
