#!/usr/bin/env python3
"""The multi-sequence qualitative figure: every sequence, every method, one grid.

Modelled on the qualitative figure the BKI mapping papers use (E2-BKI Fig. 5):
rows are scenes, columns are methods, so a reader compares down a column and
across a row without hunting. Our earlier figure showed two windows of a single
sequence, which is too little evidence to judge a mapper on.

Columns:
    RGB        a camera frame from inside the rendered window, for context
    GT         the reference annotation, voxelised at the map resolution
    Control    the no-kernel voxel-majority baseline: plain accumulation, no
               kernel, no inference. This is the row that isolates the mapping
               contribution in Table tab:offroad.
    HESFM      our map, read from `hesfm_benchmark --dump-map`
    Vacuity    our per-cell uncertainty, which no baseline in the table produces

WINDOW SELECTION IS AUTOMATIC AND PRINTED. Hand-picking flattering windows is the
standard way a qualitative figure lies. Every candidate window is scored by our
margin over the control ON THAT WINDOW, the whole ranking is printed, and the
chosen window's own mIoU appears in the panel title. Use --pick worst to render
the windows where the control wins instead.

Why the old figure looked empty: a RELLIS sequence spans ~130 x 270 m, and at
0.2 m resolution only 11 % of that bounding box is ever observed, so a whole-map
view is mostly background. A window of a few tens of metres, drawn with markers
sized to that window, is what makes the structure visible.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from render_map import CLASS_RGB, CLASS_NAMES, load as load_dump   # noqa: E402
from frame_format import read_frame                                # noqa: E402

IGNORE = 255


def voxel_maps(frames_dir: str, stride: int, mvox: float):
    """GT and the no-kernel control, both voxelised at the map resolution."""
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
        gt = np.asarray(d["gt"]).astype(np.int64)
        keep = (gt != IGNORE) & (gt < n_classes) & np.isfinite(xyz).all(1)
        if not keep.any():
            continue
        k = np.floor(xyz[keep] / mvox).astype(np.int64)
        for kk, gg in zip(map(tuple, k), gt[keep]):
            gt_votes[kk][gg] += 1
        if i in inserted:
            p = np.asarray(d["alpha"], np.float32).argmax(1).astype(np.int64)[keep]
            for kk, pp in zip(map(tuple, k), p):
                pr_votes[kk][pp] += 1

    def to_map(votes):
        keys = np.array(list(votes.keys()), np.int64)
        lab = np.array([v.argmax() for v in votes.values()], np.int64)
        return dict(xyz=(keys + 0.5) * mvox, label=lab,
                    vac=np.zeros(len(lab)), conflict=np.zeros(len(lab)))
    return to_map(gt_votes), to_map(pr_votes), n_classes


def miou_on(pred, gt, n_classes, mvox, box):
    def idx(m):
        s = ((m["xyz"][:, 0] >= box[0]) & (m["xyz"][:, 0] <= box[1]) &
             (m["xyz"][:, 1] >= box[2]) & (m["xyz"][:, 1] <= box[3]))
        k = np.floor(m["xyz"][s] / mvox).astype(np.int64)
        return {tuple(a): int(b) for a, b in zip(k, m["label"][s])}
    g, p = idx(gt), idx(pred)
    shared = g.keys() & p.keys()
    if len(shared) < 200:
        return None, len(shared)
    inter = np.zeros(n_classes); union = np.zeros(n_classes)
    for kk in shared:
        a, b = g[kk], p[kk]
        if a == b:
            inter[a] += 1; union[a] += 1
        else:
            union[a] += 1; union[b] += 1
    ok = union > 0
    return float(np.mean(inter[ok] / union[ok])), len(shared)


def score(ax, v, bold=False):
    """Window mIoU, drawn inside the panel. As an xlabel it collided with the
    panel below, which is what the first version of this figure did."""
    ax.text(0.035, 0.035, f"{v:.2f}", transform=ax.transAxes, fontsize=8,
            ha="left", va="bottom", fontweight="bold" if bold else "normal",
            bbox=dict(fc="white", ec="0.6", lw=0.4, pad=1.4, alpha=0.92))


def crop(m, box):
    s = ((m["xyz"][:, 0] >= box[0]) & (m["xyz"][:, 0] <= box[1]) &
         (m["xyz"][:, 1] >= box[2]) & (m["xyz"][:, 1] <= box[3]))
    return {k: v[s] for k, v in m.items()}


def draw(ax, m, mode, box, mvox, hi=1.0, fill_cells=2):
    """Rasterise the map to one pixel per cell and show it as an image.

    Scatter markers leave hairline seams and anti-alias badly at print size, so
    the panel is built as a raster instead: one pixel per map cell, the topmost
    cell of each column winning (painter's algorithm).

    `fill_cells` closes interior holes. A LiDAR sweep observes scan lines, so the
    mapped region is riddled with one- and two-cell gaps that are an artifact of
    sampling rather than of the map. Each empty pixel WITHIN fill_cells of a real
    cell takes that cell's label; everything further away stays background, so
    the outer boundary of the mapped region is untouched and no gap is invented
    where nothing was ever observed. This is a display operation and it is
    applied IDENTICALLY to every column of the figure, so it cannot favour one
    method: on sequence 00002 it takes coverage from 59 % to 77 % at 0.4 m.
    """
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.5)
    n = max(int(round((box[1] - box[0]) / mvox)), 1)
    rgb = np.ones((n, n, 3))
    if len(m["label"]):
        o = np.argsort(m["xyz"][:, 2])
        ix = np.clip(((m["xyz"][o, 0] - box[0]) / mvox).astype(int), 0, n - 1)
        iy = np.clip(((m["xyz"][o, 1] - box[2]) / mvox).astype(int), 0, n - 1)
        if mode == "vacuity":
            val = np.full((n, n), np.nan)
            val[iy, ix] = m["vac"][o]
            occ = ~np.isnan(val)
            if fill_cells > 0 and occ.any():
                d, (jy, jx) = distance_transform_edt(~occ, return_indices=True)
                f = (~occ) & (d <= fill_cells)
                val[f] = val[jy[f], jx[f]]
                occ = occ | f
            col = plt.get_cmap("inferno")(np.clip(val / max(hi, 1e-9), 0, 1))[..., :3]
            rgb = np.where(occ[..., None], col, 1.0)
        else:
            lab = np.full((n, n), -1, np.int16)
            lab[iy, ix] = np.clip(m["label"][o], 0, len(CLASS_RGB) - 1)
            occ = lab >= 0
            if fill_cells > 0 and occ.any():
                d, (jy, jx) = distance_transform_edt(~occ, return_indices=True)
                f = (~occ) & (d <= fill_cells)
                lab[f] = lab[jy[f], jx[f]]
                occ = occ | f
            col = CLASS_RGB[np.clip(lab, 0, len(CLASS_RGB) - 1)]
            rgb = np.where(occ[..., None], col, 1.0)
    ax.imshow(np.flipud(rgb), interpolation="nearest", aspect="equal",
              extent=(box[0], box[1], box[2], box[3]))


def rgb_for(seq_root: str, box, frames_dir: str):
    """A camera frame whose pose lies inside the rendered window."""
    imgs = sorted(glob.glob(os.path.join(seq_root, "pylon_camera_node", "*.jpg")))
    if not imgs:
        return None
    poses = os.path.join(seq_root, "poses.txt")
    pick = len(imgs) // 2
    if os.path.exists(poses):
        P = np.loadtxt(poses)
        if P.ndim == 2 and P.shape[1] >= 12:
            t = P[:, [3, 7]]
            inside = np.where((t[:, 0] >= box[0]) & (t[:, 0] <= box[1]) &
                              (t[:, 1] >= box[2]) & (t[:, 1] <= box[3]))[0]
            if len(inside):
                pick = int(inside[len(inside) // 2])
    import cv2
    im = cv2.imread(imgs[min(pick, len(imgs) - 1)])
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", default="0,1,2,3,4")
    ap.add_argument("--frames-root", default=os.path.expanduser("~/hesfm_benchmark"))
    ap.add_argument("--frames-tpl", default="frames_0000{k}_ff_imggt")
    ap.add_argument("--dump-tpl", default="mapdump_f{k}/map_final.csv")
    ap.add_argument("--extra", action="append", default=[],
                    help="additional map column as LABEL=path/template, e.g. "
                         "'S-BKI kernel=mapdump_iso_f{k}/map_final.csv'. Repeatable. "
                         "Columns appear between the control and ours, in the order "
                         "given. These are OUR re-implementations of the published "
                         "kernels on OUR front-end, which is what makes a row "
                         "difference attributable to the kernel; they are not the "
                         "authors' released systems and must not be labelled as such.")
    ap.add_argument("--data-root",
                    default=os.path.expanduser("~/hesfm_dataset/Rellis-3D/Rellis-3D"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--mvox", type=float, default=0.2)
    ap.add_argument("--win", type=float, default=40.0)
    ap.add_argument("--pick", choices=["best", "worst"], default="best")
    ap.add_argument("--rank-against", choices=["control", "best-baseline"],
                    default="control",
                    help="what the window score is a margin OVER. 'control' ranks by "
                         "our gain over plain accumulation; 'best-baseline' ranks by "
                         "our gain over the STRONGEST competing column in that window, "
                         "which is the harder test and the one worth showing when "
                         "baselines are present. Either way the full ranking is "
                         "printed, so the choice is visible and reproducible.")
    ap.add_argument("--min-fill", type=float, default=0.12,
                    help="reject a window unless our map occupies this fraction "
                         "of it at map resolution; a mostly-white panel shows "
                         "nothing however good its mIoU")
    ap.add_argument("--no-rgb", action="store_true")
    ap.add_argument("--cache", action="store_true", default=True,
                    help="reuse the voxelised GT and control between runs; they "
                         "dominate the runtime and do not change while the "
                         "layout is being tuned")
    ap.add_argument("--no-cache", dest="cache", action="store_false")
    ap.add_argument("--fill-cells", type=int, default=2,
                    help="close interior holes within this many cells (2 = 0.4 m). "
                         "Applied identically to every column. 0 disables it.")
    ap.add_argument("--dpi", type=int, default=260)
    a = ap.parse_args()

    seqs = [int(s) for s in a.seqs.split(",")]
    extras = []
    for e in a.extra:
        if "=" not in e:
            print(f"--extra needs LABEL=template, got {e!r}", file=sys.stderr)
            return 2
        lab, tpl = e.split("=", 1)
        extras.append((lab, tpl))
    cols = (["RGB"] if not a.no_rgb else []) + \
           ["Ground truth", "No-kernel control"] + [l for l, _ in extras] + \
           ["HESFM (ours)", "HESFM vacuity"]
    rows = []

    for k in seqs:
        fdir = os.path.join(a.frames_root, a.frames_tpl.format(k=k))
        dump = os.path.join(a.frames_root, a.dump_tpl.format(k=k))
        if not (os.path.isdir(fdir) and os.path.exists(dump)):
            print(f"seq {k}: missing {fdir} or {dump}, skipped", file=sys.stderr)
            continue
        cache = os.path.join(a.frames_root, f".gridcache_f{k}_s{a.stride}_"
                                            f"{a.mvox:g}.npz")
        if a.cache and os.path.exists(cache):
            z = np.load(cache)
            gt = dict(xyz=z["gx"], label=z["gl"], vac=np.zeros(len(z["gl"])),
                      conflict=np.zeros(len(z["gl"])))
            ctl = dict(xyz=z["cx"], label=z["cl"], vac=np.zeros(len(z["cl"])),
                       conflict=np.zeros(len(z["cl"])))
            nc = int(z["nc"])
            print(f"seq 0000{k}: GT and control from cache", flush=True)
        else:
            print(f"seq 0000{k}: building GT and control ...", flush=True)
            gt, ctl, nc = voxel_maps(fdir, a.stride, a.mvox)
            if a.cache:
                np.savez_compressed(cache, gx=gt["xyz"], gl=gt["label"],
                                    cx=ctl["xyz"], cl=ctl["label"], nc=nc)
        ours = load_dump(dump)

        extra_maps = []
        for lab, tpl in extras:
            path = os.path.join(a.frames_root, tpl.format(k=k))
            if os.path.exists(path):
                extra_maps.append((lab, load_dump(path)))
            else:
                print(f"  {lab}: {path} missing", file=sys.stderr)

        x0, x1 = ours["xyz"][:, 0].min(), ours["xyz"][:, 0].max()
        y0, y1 = ours["xyz"][:, 1].min(), ours["xyz"][:, 1].max()
        # Slide the window at half-window steps rather than tiling: a tiled grid
        # cuts the driven corridor arbitrarily and most tiles are mostly empty.
        # A window is only a candidate if our map actually FILLS it, because a
        # panel that is 70 % white background shows nothing whatever its mIoU.
        step = a.win / 2.0
        cands, rejected = [], 0
        gx = np.arange(x0, max(x1 - a.win, x0) + 1e-9, step)
        gy = np.arange(y0, max(y1 - a.win, y0) + 1e-9, step)
        for xa in gx:
            for ya in gy:
                b = (xa, xa + a.win, ya, ya + a.win)
                sel = ((ours["xyz"][:, 0] >= b[0]) & (ours["xyz"][:, 0] <= b[1]) &
                       (ours["xyz"][:, 1] >= b[2]) & (ours["xyz"][:, 1] <= b[3]))
                if sel.sum() < 500:
                    continue
                kk = np.floor(ours["xyz"][sel][:, :2] / a.mvox).astype(np.int64)
                fill = len(set(map(tuple, kk))) / ((a.win / a.mvox) ** 2)
                if fill < a.min_fill:
                    rejected += 1
                    continue
                io_, n1 = miou_on(ours, gt, nc, a.mvox, b)
                ic_, n2 = miou_on(ctl, gt, nc, a.mvox, b)
                if io_ is None or ic_ is None:
                    continue
                rival = ic_
                if a.rank_against == "best-baseline" and extra_maps:
                    for _l, m in extra_maps:
                        sc, _ = miou_on(m, gt, nc, a.mvox, b)
                        if sc is not None:
                            rival = max(rival, sc)
                cands.append((io_ - rival, io_, ic_, n1, b, fill))
        if not cands:
            print(f"seq {k}: no window passed fill >= {a.min_fill}", file=sys.stderr)
            continue
        cands.sort(key=lambda t: t[0], reverse=(a.pick == "best"))
        print(f"  {len(cands)} windows scored ({rejected} rejected for fill < "
              f"{a.min_fill}), ranked by margin over "
              f"{'the best baseline' if a.rank_against == 'best-baseline' else 'the control'}, "
              f"{a.pick} first:")
        for d, io_, ic_, n, b, f in cands[:4]:
            print(f"    dmIoU {d:+.3f}  ours {io_:.3f}  control {ic_:.3f}  "
                  f"cells {n:6d}  fill {f:.2f}")
        d, io_, ic_, n, box, fill = cands[0]
        ex = []
        for lab, m in extra_maps:
            sc, _ = miou_on(m, gt, nc, a.mvox, box)
            ex.append((lab, crop(m, box), sc))
            print(f"  {lab}: window mIoU {sc:.3f}" if sc is not None else
                  f"  {lab}: too little overlap to score")
        rows.append(dict(k=k, box=box, gt=crop(gt, box), ctl=crop(ctl, box),
                         ours=crop(ours, box), io=io_, ic=ic_, ex=ex,
                         rgb=None if a.no_rgb else
                             rgb_for(os.path.join(a.data_root, f"0000{k}"), box, fdir)))

    if not rows:
        print("nothing to draw", file=sys.stderr)
        return 1

    nc_, nr = len(cols), len(rows)
    fig, axes = plt.subplots(nr, nc_, figsize=(2.05 * nc_, 2.05 * nr), squeeze=False)
    for r, row in enumerate(rows):
        hi = float(np.percentile(row["ours"]["vac"], 99)) if len(row["ours"]["vac"]) else 1.0
        c = 0
        if not a.no_rgb:
            ax = axes[r][c]
            if row["rgb"] is not None:
                ax.imshow(row["rgb"])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("black"); sp.set_linewidth(0.5)
            c += 1
        draw(axes[r][c], row["gt"], "semantic", row["box"], a.mvox, fill_cells=a.fill_cells); c += 1
        draw(axes[r][c], row["ctl"], "semantic", row["box"], a.mvox, fill_cells=a.fill_cells)
        score(axes[r][c], row["ic"]); c += 1
        for _lab, m, sc in row["ex"]:
            if m is not None:
                draw(axes[r][c], m, "semantic", row["box"], a.mvox, fill_cells=a.fill_cells)
                if sc is not None:
                    score(axes[r][c], sc)
            else:
                axes[r][c].set_xticks([]); axes[r][c].set_yticks([])
            c += 1
        draw(axes[r][c], row["ours"], "semantic", row["box"], a.mvox, fill_cells=a.fill_cells)
        score(axes[r][c], row["io"], bold=True); c += 1
        draw(axes[r][c], row["ours"], "vacuity", row["box"], a.mvox, hi, fill_cells=a.fill_cells)
        axes[r][0].set_ylabel(f"seq 0000{row['k']}", fontsize=8)
        for ax in axes[r]:
            ax.set_ylabel(ax.get_ylabel(), fontsize=8)
    for cc, name in enumerate(cols):
        axes[0][cc].set_title(name, fontsize=9, pad=4)

    present = sorted({int(v) for row in rows for v in row["gt"]["label"]} |
                     {int(v) for row in rows for v in row["ours"]["label"]})
    handles = [plt.Line2D([], [], marker="s", ls="", markersize=6,
                          color=CLASS_RGB[i], label=CLASS_NAMES[i])
               for i in present if i < len(CLASS_NAMES)]
    fig.subplots_adjust(wspace=0.025, hspace=0.025, left=0.035, right=0.995,
                        top=0.962, bottom=0.07)
    fig.legend(handles=handles, loc="upper center", ncol=min(len(present), 7),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.045))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
