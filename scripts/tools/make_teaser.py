#!/usr/bin/env python3
"""Figure 1: one evidential signal carried from pixel to plan.

The teaser has to make the paper's claim in pictures, and the claim is that the
SAME Dirichlet state drives every stage, so nothing is ever thresholded to a hard
label until the plan. Four panels, left to right, all from one window of one real
sequence and all real system output:

    (a) the camera frame                     what the robot sees
    (b) the evidential semantic map          what prior evidential mappers stop at
    (c) the per-cell vacuity                 what no baseline in tab:offroad emits
    (d) the traversability field f_trav      what the planner consumes

Panel (d) is the differentiator and it is read straight from the dumped map's
`f_trav` column, i.e. from the shipped C++ functional layer (Eq. traversability),
not from a re-derivation in this script. That is why `--dump-map` was extended to
carry it: a teaser that drew a schematic costmap would be claiming something the
system was not shown to do.

The window is chosen by map density, not by eye: a teaser rendered over a whole
RELLIS sequence is 11 % occupied and reads as empty.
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
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_map import CLASS_RGB, CLASS_NAMES    # noqa: E402

TRAV_CMAP = LinearSegmentedColormap.from_list(
    "trav", ["#8c0f1a", "#d1621f", "#e8c547", "#5aa84f", "#1b6f2e"])


def load(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    if a.shape[1] < 10:
        raise SystemExit(f"{path} has {a.shape[1]} columns; this needs the "
                         "f_trav/f_obs/nav_cost dump. Re-run --dump-map with a "
                         "build that includes them.")
    return dict(xyz=a[:, :3], label=a[:, 3].astype(int), conf=a[:, 4],
                vac=a[:, 5], conflict=a[:, 6], trav=a[:, 7], obs=a[:, 8],
                nav=a[:, 9])


def densest_window(d: dict, win: float, res: float):
    x0, x1 = d["xyz"][:, 0].min(), d["xyz"][:, 0].max()
    y0, y1 = d["xyz"][:, 1].min(), d["xyz"][:, 1].max()
    best, bbox = -1.0, None
    for xa in np.arange(x0, max(x1 - win, x0) + 1e-9, win / 3):
        for ya in np.arange(y0, max(y1 - win, y0) + 1e-9, win / 3):
            b = (xa, xa + win, ya, ya + win)
            s = ((d["xyz"][:, 0] >= b[0]) & (d["xyz"][:, 0] <= b[1]) &
                 (d["xyz"][:, 1] >= b[2]) & (d["xyz"][:, 1] <= b[3]))
            if s.sum() < 500:
                continue
            k = np.floor(d["xyz"][s][:, :2] / res).astype(np.int64)
            fill = len(set(map(tuple, k))) / ((win / res) ** 2)
            if fill > best:
                best, bbox = fill, b
    return bbox, best


def crop(d, b):
    s = ((d["xyz"][:, 0] >= b[0]) & (d["xyz"][:, 0] <= b[1]) &
         (d["xyz"][:, 1] >= b[2]) & (d["xyz"][:, 1] <= b[3]))
    return {k: v[s] for k, v in d.items()}


COST_CMAP = LinearSegmentedColormap.from_list(
    "cost", ["#17632a", "#6fae3d", "#e8c547", "#d1621f", "#8c0f1a"])


def panel(ax, d, mode, box, res, hi=None):
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("0.25"); sp.set_linewidth(0.7)
    o = np.argsort(d["xyz"][:, 2])
    if mode == "semantic":
        c = CLASS_RGB[np.clip(d["label"][o], 0, len(CLASS_RGB) - 1)]
    elif mode == "vacuity":
        c = plt.get_cmap("inferno")(np.clip(d["vac"][o] / hi, 0, 1))
    elif mode == "trav":
        c = TRAV_CMAP(np.clip(d["trav"][o], 0, 1))
    elif mode == "cost":
        # nav_cost is the planner-facing occupancy cost the C++ functional layer
        # emits: -1 unknown, 0 free .. 100 lethal. Unknown cells are drawn grey
        # rather than coloured, since "we do not know" is not a cost.
        v = d["nav"][o]
        c = COST_CMAP(np.clip(v / 100.0, 0, 1))
        c[v < 0] = (0.72, 0.72, 0.72, 1.0)
    w_in = ax.get_window_extent().width / ax.figure.dpi
    s = max((1.18 * res * w_in * 72.0 / max(box[1] - box[0], 1e-9)) ** 2, 1.0)
    ax.scatter(d["xyz"][o, 0], d["xyz"][o, 1], c=c, s=s, marker="s",
               linewidths=0, rasterized=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.expanduser(
        "~/hesfm_benchmark/mapdump_func/map_final.csv"))
    ap.add_argument("--seq-root", default=os.path.expanduser(
        "~/hesfm_dataset/Rellis-3D/Rellis-3D/00002"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=float, default=35.0)
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--layout", choices=["1x4", "2x2"], default="1x4")
    ap.add_argument("--box", default=None,
                    help="xmin,xmax,ymin,ymax in metres, instead of the densest "
                         "window")
    a = ap.parse_args()

    d = load(a.dump)
    if a.box:
        box = tuple(float(v) for v in a.box.split(","))
        fill = float("nan")
    else:
        box, fill = densest_window(d, a.win, a.res)
    print(f"window x[{box[0]:.0f},{box[1]:.0f}] y[{box[2]:.0f},{box[3]:.0f}] "
          f"fill {fill:.2f}")
    c = crop(d, box)
    hi = float(np.percentile(c["vac"], 99))
    print(f"  {len(c['label']):,} cells | vacuity p99 {hi:.3f} | "
          f"f_trav med {np.median(c['trav']):.2f}")

    rgb = None
    imgs = sorted(glob.glob(os.path.join(a.seq_root, "pylon_camera_node", "*.jpg")))
    poses = os.path.join(a.seq_root, "poses.txt")
    if imgs:
        pick = len(imgs) // 2
        if os.path.exists(poses):
            P = np.loadtxt(poses)
            if P.ndim == 2 and P.shape[1] >= 12:
                t = P[:, [3, 7]]
                ins = np.where((t[:, 0] >= box[0]) & (t[:, 0] <= box[1]) &
                               (t[:, 1] >= box[2]) & (t[:, 1] <= box[3]))[0]
                if len(ins):
                    pick = int(ins[len(ins) // 2])
        import cv2
        im = cv2.imread(imgs[min(pick, len(imgs) - 1)])
        rgb = None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    titles = ["(a) camera", "(b) evidential semantic map",
              "(c) vacuity $u$", "(d) traversability $f_{trav}$",
              "(e) evidential costmap"]
    sub = ["what the robot sees", "where prior evidential mapping stops",
           "no baseline emits this", "read from $(\\mathbf{p},u,\\delta)$",
           "what the planner consumes"]
    # 2x2 fits an IEEE single column, which is the only way a float reaches page 1
    # in a two-column class; 1x4 has to be a figure* and lands on page 2.
    if a.layout == "2x2":
        # Six cells, five used: 3.46 in = IEEEtran \columnwidth, so printed point
        # sizes are the ones set here.
        fig, ax2 = plt.subplots(2, 3, figsize=(3.46, 2.42))
        axes = [ax2[0][0], ax2[0][1], ax2[0][2], ax2[1][0], ax2[1][1]]
        ax2[1][2].axis("off")
        fig.subplots_adjust(wspace=0.035, hspace=0.21, left=0.006, right=0.994,
                            top=0.925, bottom=0.085)
    else:
        fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.05))
        fig.subplots_adjust(wspace=0.05, left=0.006, right=0.994, top=0.90,
                            bottom=0.165)
    fig.canvas.draw()                      # settle the layout before sizing markers
    if rgb is not None:
        axes[0].imshow(rgb)
    axes[0].set_xticks([]); axes[0].set_yticks([])
    for sp in axes[0].spines.values():
        sp.set_edgecolor("0.25"); sp.set_linewidth(0.7)
    panel(axes[1], c, "semantic", box, a.res)
    panel(axes[2], c, "vacuity", box, a.res, hi)
    panel(axes[3], c, "trav", box, a.res)
    panel(axes[4], c, "cost", box, a.res)
    if a.layout == "2x2":
        for ax, t in zip(axes, titles):
            ax.set_title(t, fontsize=7.0, fontweight="bold", pad=2)
    else:
        for ax, t, u in zip(axes, titles, sub):
            ax.set_title(t, fontsize=9.5, fontweight="bold", pad=3)
            ax.set_xlabel(u, fontsize=7.6, color="0.3", labelpad=2)

    # the thread: one signal, left to right
    if a.layout == "2x2":
        fig.text(0.5, 0.018, "one evidential Dirichlet, pixel to plan",
                 ha="center", fontsize=6.6, style="italic", color="0.25")
    else:
        fig.text(0.5, 0.045, "one evidential Dirichlet, carried unthresholded "
                 "from pixel to plan", ha="center", fontsize=8.6, style="italic",
                 color="0.25")
        for x in (0.258, 0.504, 0.750):
            fig.patches.append(plt.Arrow(x, 0.085, 0.02, 0, width=0.03,
                                         transform=fig.transFigure,
                                         color="#c2690f", alpha=0.85))

    sm = plt.cm.ScalarMappable(cmap=TRAV_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes[3], fraction=0.045, pad=0.015)
    cbfs = 6.0 if a.layout == "2x2" else 7.0
    cb.set_ticks([0, 1]); cb.set_ticklabels(["0", "1"])
    cb.ax.tick_params(labelsize=cbfs)
    sm2 = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(0, hi))
    cb2 = fig.colorbar(sm2, ax=axes[2], fraction=0.035, pad=0.012)
    cb2.set_ticks([0, hi]); cb2.set_ticklabels(["0", f"{hi:.2f}"])
    cb2.ax.tick_params(labelsize=cbfs)
    sm3 = plt.cm.ScalarMappable(cmap=COST_CMAP, norm=plt.Normalize(0, 100))
    cb3 = fig.colorbar(sm3, ax=axes[4], fraction=0.045, pad=0.015)
    cb3.set_ticks([0, 100]); cb3.set_ticklabels(["free", "lethal"])
    cb3.ax.tick_params(labelsize=cbfs)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
