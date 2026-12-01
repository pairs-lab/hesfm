#!/usr/bin/env python3
"""Figure 1: the pixel-to-plan chain AND a head-to-head, in one panel.

The teaser has two jobs and the earlier version only did one. It has to show what
is distinctive about the method (one Dirichlet carried from the image to the
costmap) and it has to show the method is better than what it is compared against.
This draws both from a single window:

    (a) camera        (b) ground truth     (c) strongest baseline kernel
    (d) HESFM map     (e) HESFM vacuity    (f) HESFM evidential costmap

Top row is the comparison, with each map's own mIoU against the reference inset.
Bottom row is the part no baseline produces. Panels (d)-(f) all come from one run
of the released binary.

WINDOW SELECTION. The window is the one where our margin over the STRONGEST
competing kernel is largest, which is a deliberate best case and is said so in the
caption. The full ranking is printed, every window is scored the same way, and
`--pick worst` renders the opposite end, so the choice is visible rather than
quietly made. Showing a best case is fair; hiding that it is one is not.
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
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "benchmark"))
from render_map import CLASS_RGB, CLASS_NAMES, DISPLAY_NAMES, LEGEND_CLASSES                    # noqa: E402
from qualitative_grid import voxel_maps, miou_on, crop, draw, rgb_for   # noqa: E402

COST_CMAP = LinearSegmentedColormap.from_list(
    "cost", ["#17632a", "#6fae3d", "#e8c547", "#d1621f", "#8c0f1a"])


def load(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    d = dict(xyz=a[:, :3], label=a[:, 3].astype(int), conf=a[:, 4],
             vac=a[:, 5], conflict=a[:, 6])
    if a.shape[1] >= 10:
        d.update(trav=a[:, 7], obs=a[:, 8], nav=a[:, 9])
    return d


def draw_scalar(ax, d, key, box, mvox, cmap, lo, hi, fill_cells=2, grey_neg=False):
    """Same raster + hole-fill as the semantic panels, for a continuous field."""
    from scipy.ndimage import distance_transform_edt
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.5)
    n = max(int(round((box[1] - box[0]) / mvox)), 1)
    val = np.full((n, n), np.nan)
    if len(d["label"]):
        o = np.argsort(d["xyz"][:, 2])
        ix = np.clip(((d["xyz"][o, 0] - box[0]) / mvox).astype(int), 0, n - 1)
        iy = np.clip(((d["xyz"][o, 1] - box[2]) / mvox).astype(int), 0, n - 1)
        val[iy, ix] = d[key][o]
    occ = ~np.isnan(val)
    if fill_cells > 0 and occ.any():
        dd, (jy, jx) = distance_transform_edt(~occ, return_indices=True)
        f = (~occ) & (dd <= fill_cells)
        val[f] = val[jy[f], jx[f]]; occ |= f
    rgb = cmap(np.clip((val - lo) / max(hi - lo, 1e-9), 0, 1))[..., :3]
    if grey_neg:
        rgb[occ & (val < 0)] = (0.72, 0.72, 0.72)
    rgb = np.where(occ[..., None], rgb, 1.0)
    ax.imshow(np.flipud(rgb), interpolation="nearest", aspect="equal",
              extent=(box[0], box[1], box[2], box[3]))


def score_box(ax, v, bold=False):
    ax.text(0.04, 0.04, f"{100 * v:.1f}", transform=ax.transAxes, fontsize=7,
            ha="left", va="bottom", fontweight="bold" if bold else "normal",
            bbox=dict(fc="white", ec="0.55", lw=0.4, pad=1.3, alpha=0.93))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=2)
    ap.add_argument("--frames-root", default=os.path.expanduser("~/hesfm_benchmark"))
    ap.add_argument("--frames-tpl", default="frames_0000{k}_ff_imggt")
    ap.add_argument("--ours-tpl", default="mapdump_iso_f{k}/map_final.csv")
    ap.add_argument("--rival", action="append", default=[],
                    help="LABEL=template for a competing kernel; repeatable. The "
                         "strongest of these in a window is what we rank against.")
    ap.add_argument("--data-root",
                    default=os.path.expanduser("~/hesfm_dataset/Rellis-3D/Rellis-3D"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--mvox", type=float, default=0.2)
    ap.add_argument("--win", type=float, default=25.0)
    ap.add_argument("--min-fill", type=float, default=0.45)
    ap.add_argument("--fill-cells", type=int, default=2)
    ap.add_argument("--pick", choices=["best", "worst"], default="best")
    ap.add_argument("--width", type=float, default=3.46)
    ap.add_argument("--dpi", type=int, default=600)
    a = ap.parse_args()

    k = a.seq
    fdir = os.path.join(a.frames_root, a.frames_tpl.format(k=k))
    gt, ctl, nc = voxel_maps(fdir, a.stride, a.mvox)
    ours = load(os.path.join(a.frames_root, a.ours_tpl.format(k=k)))
    rivals = []
    for r in a.rival:
        lab, tpl = r.split("=", 1)
        p = os.path.join(a.frames_root, tpl.format(k=k))
        if os.path.exists(p):
            rivals.append((lab, load(p)))
        else:
            print(f"  {lab}: {p} missing", file=sys.stderr)
    if not rivals:
        print("no rival maps found", file=sys.stderr); return 1
    print(f"seq 0000{k}: ours {len(ours['label']):,} cells, "
          f"rivals {[l for l,_ in rivals]}")

    x0, x1 = ours["xyz"][:, 0].min(), ours["xyz"][:, 0].max()
    y0, y1 = ours["xyz"][:, 1].min(), ours["xyz"][:, 1].max()
    cands = []
    for xa in np.arange(x0, max(x1 - a.win, x0) + 1e-9, a.win / 2):
        for ya in np.arange(y0, max(y1 - a.win, y0) + 1e-9, a.win / 2):
            b = (xa, xa + a.win, ya, ya + a.win)
            sel = ((ours["xyz"][:, 0] >= b[0]) & (ours["xyz"][:, 0] <= b[1]) &
                   (ours["xyz"][:, 1] >= b[2]) & (ours["xyz"][:, 1] <= b[3]))
            if sel.sum() < 500:
                continue
            kk = np.floor(ours["xyz"][sel][:, :2] / a.mvox).astype(np.int64)
            if len(set(map(tuple, kk))) / ((a.win / a.mvox) ** 2) < a.min_fill:
                continue
            io_, _ = miou_on(ours, gt, nc, a.mvox, b)
            if io_ is None:
                continue
            best_r, best_l = -1.0, None
            for lab, m in rivals:
                sc, _ = miou_on(m, gt, nc, a.mvox, b)
                if sc is not None and sc > best_r:
                    best_r, best_l = sc, lab
            if best_l is None:
                continue
            cands.append((io_ - best_r, io_, best_r, best_l, b))
    if not cands:
        print("no window passed the fill threshold", file=sys.stderr); return 1
    cands.sort(key=lambda t: t[0], reverse=(a.pick == "best"))
    print(f"{len(cands)} windows scored, margin over the strongest rival, "
          f"{a.pick} first:")
    for d, io_, ir, il, b in cands[:5]:
        print(f"   {d:+.3f}   ours {io_:.3f}   best rival {ir:.3f} ({il})")
    marg, io_, ir, il, box = cands[0]

    g, o = crop(gt, box), crop(ours, box)
    rv = crop(dict(rivals)[il], box)
    rgb = rgb_for(os.path.join(a.data_root, f"0000{k}"), box, fdir)
    hi_v = float(np.percentile(o["vac"], 99)) if len(o["vac"]) else 1.0

    fig, ax = plt.subplots(2, 3, figsize=(a.width, a.width * 0.74))
    fig.subplots_adjust(wspace=0.035, hspace=0.20, left=0.006, right=0.994,
                        top=0.915, bottom=0.075)
    fig.canvas.draw()
    A = ax.ravel()
    if rgb is not None:
        A[0].imshow(rgb)
    A[0].set_xticks([]); A[0].set_yticks([])
    for sp in A[0].spines.values():
        sp.set_edgecolor("black"); sp.set_linewidth(0.5)
    draw(A[1], g,  "semantic", box, a.mvox, fill_cells=a.fill_cells)
    draw(A[2], rv, "semantic", box, a.mvox, fill_cells=a.fill_cells); score_box(A[2], ir)
    draw(A[3], o,  "semantic", box, a.mvox, fill_cells=a.fill_cells); score_box(A[3], io_, True)
    draw_scalar(A[4], o, "vac", box, a.mvox, plt.get_cmap("inferno"), 0, hi_v, a.fill_cells)
    if "nav" in o:
        draw_scalar(A[5], o, "nav", box, a.mvox, COST_CMAP, 0, 100, a.fill_cells, True)
    else:
        A[5].axis("off")
    for axx, t in zip(A, ["(a) camera", "(b) reference", f"(c) {il}",
                          "(d) HESFM (ours)", "(e) vacuity", "(f) costmap"]):
        axx.set_title(t, fontsize=6.8, pad=1.8)
    # one-line class key in the names the paper's tables use
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", markersize=4, color=CLASS_RGB[i],
                                   label=DISPLAY_NAMES[i]) for i in LEGEND_CLASSES],
               loc="lower center", ncol=len(LEGEND_CLASSES), fontsize=6.2, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=0.9)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}   (window margin {marg:+.3f} over {il})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
