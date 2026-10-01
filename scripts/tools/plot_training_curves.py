#!/usr/bin/env python3
"""
Rebuild the appendix training-curve figure for the HESFM paper.

Reads the per-epoch CSVs that `results_to_appendix.py` writes from each run's
`train.log` (columns: epoch,miou,acc,ece,...) and renders a two-column
(`figure*`) panel grid in the style of E2-BKI Fig. 6:

  * one panel per metric, never a dual axis,
  * distinct colour AND marker AND line style per series,
  * light gridlines behind the data, bold axis labels,
  * ONE shared horizontal legend below all panels, outside the axes.

Panels are split by domain so that each has its own scale: the off-road runs
train 15 epochs with ECE in 0.01-0.10, the indoor run trains 30 epochs with ECE
in 0.18-0.30, and forcing them onto shared axes squashes one or the other.

  --style folds   the five RELLIS-3D leave-one-sequence-out folds are drawn as
                  a median line over a min-max envelope with the individual
                  folds faint inside it (they are one experiment), plus one
                  line each for offroad7_combined and sunrgbd37.    [default]
  --style runs    all seven runs as individual lines.
  --layout grid4  1x4 panels, ~2.3in tall.                          [default]
  --layout grid22 2x2 panels, ~4in tall, bigger but half a page.

Open rings mark the deployed checkpoint (best validation mIoU) in BOTH the mIoU
and the ECE panel, so the figure shows the calibration that is reported for the
shipped model. In --style folds each fold is ringed at its own epoch; the median
curve is not ringed, because the median epoch is not a checkpoint.

Usage:
    ~/.venvs/edl-train/bin/python scripts/tools/plot_training_curves.py \
        --results-dir paper/results --out-dir paper/results --style folds

Writes <out-dir>/curves_seg_runs.pdf and .png (same paths as the old figure,
so main.tex needs no path change). main.tex DOES need the float widened:
figure -> figure* and \\columnwidth -> \\textwidth. The PDF is 7.10in wide; at
\\columnwidth it would be scaled to half size and the labels become illegible.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- data model

# The five RELLIS-3D folds. `segformer_b2_rellis7` is fold 4 (train 00000-00003,
# test 00004) -- see paper/results/protocol_rellis.md lines 37 and 427.
FOLD_RUNS: List[Tuple[str, str]] = [
    ("segformer_b2_rellis7_fold0", "fold 0"),
    ("segformer_b2_rellis7_fold1", "fold 1"),
    ("segformer_b2_rellis7_fold2", "fold 2"),
    ("segformer_b2_rellis7_fold3", "fold 3"),
    ("segformer_b2_rellis7", "fold 4"),
]
OTHER_RUNS: List[Tuple[str, str]] = [
    ("segformer_b2_offroad7_combined", "RELLIS+RUGD, 7 cls"),
    ("segformer_b2_sunrgbd37", "SUN RGB-D, 37 cls"),
]

# Okabe-Ito, colourblind safe. Same hues as results_to_appendix.py.
C_FOLD = "#0072B2"   # blue     - RELLIS folds
C_OFFR = "#D55E00"   # vermilion- RELLIS+RUGD
C_SUN = "#009E73"    # green    - SUN RGB-D
FOLD_COLORS = ["#0072B2", "#56B4E9", "#7A5195", "#CC79A7", "#E69F00"]
FOLD_MARKERS = ["o", "s", "^", "D", "v"]
FOLD_STYLES = ["-", "--", "-.", (0, (3, 1, 1, 1, 1, 1)), ":"]

INK, MUTED, GRID = "#1a1a1a", "#555555", "#CFCFCF"


def read_curve(results_dir: str, run: str) -> Dict[str, np.ndarray]:
    """Read epoch/miou/acc/ece from results_<run>.csv."""
    path = os.path.join(results_dir, f"results_{run}.csv")
    ep, miou, acc, ece = [], [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            ep.append(int(row["epoch"]))
            miou.append(float(row["miou"]))
            acc.append(float(row["acc"]))
            ece.append(float(row["ece"]))
    if not ep:
        raise SystemExit(f"[fatal] no rows in {path}")
    return {"src": path, "epoch": np.array(ep), "miou": np.array(miou),
            "acc": np.array(acc), "ece": np.array(ece)}


# ------------------------------------------------------------------- styling

def set_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "legend.fontsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })


def dress(ax, xlabel: str, ylabel: str, tag: str, title: str) -> None:
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.grid(True, which="minor", color=GRID, linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"({tag}) {title}", fontsize=8.5, fontweight="bold", pad=4)


# -------------------------------------------------------------------- panels

def plot_series(ax, x, y, color, marker, style, label, lw=1.3, ms=3.2):
    return ax.plot(x, y, color=color, linestyle=style, linewidth=lw,
                   marker=marker, markersize=ms, markeredgewidth=0.0,
                   label=label, clip_on=True, zorder=3)[0]


def ring(ax, x, y, i, color, ms=6.5, mew=1.1, alpha=1.0):
    """Circle the point at index i (the epoch selected on mIoU)."""
    ax.plot(x[i], y[i], marker="o", markersize=ms, mfc="none", mec=color,
            mew=mew, alpha=alpha, zorder=5, clip_on=False)


def sel_idx(d) -> int:
    """Index of the deployed checkpoint: the best validation mIoU epoch."""
    return int(np.argmax(d["miou"]))


def _offroad_panels(curves, style, ax_m, ax_e):
    """Draw the six off-road runs (5 RELLIS folds + RELLIS+RUGD)."""
    handles = []
    if style == "runs":
        for (run, label), c, mk, ls in zip(FOLD_RUNS, FOLD_COLORS,
                                           FOLD_MARKERS, FOLD_STYLES):
            d = curves[run]
            h = plot_series(ax_m, d["epoch"], d["miou"], c, mk, ls, label)
            plot_series(ax_e, d["epoch"], d["ece"], c, mk, ls, label)
            i = sel_idx(d)
            ring(ax_m, d["epoch"], d["miou"], i, c)
            ring(ax_e, d["epoch"], d["ece"], i, c)
            handles.append(h)
    else:
        ep = curves[FOLD_RUNS[0][0]]["epoch"]
        for key, ax in (("miou", ax_m), ("ece", ax_e)):
            stack = np.vstack([curves[r][key] for r, _ in FOLD_RUNS])
            lo, med, hi = stack.min(0), np.median(stack, 0), stack.max(0)
            ax.fill_between(ep, lo, hi, color=C_FOLD, alpha=0.13, linewidth=0,
                            zorder=1)
            for row in stack:                       # every fold, faint
                ax.plot(ep, row, color=C_FOLD, linewidth=0.45, alpha=0.42,
                        zorder=2)
            h = plot_series(ax, ep, med, C_FOLD, "o", "-",
                            "RELLIS-3D, 5 folds (median, min\u2013max)")
            if key == "miou":
                handles.append(h)
            # Each fold selects its own epoch on mIoU; the median epoch is not
            # a checkpoint, so ring the folds themselves, not the median.
            for r, _ in FOLD_RUNS:
                d = curves[r]
                ring(ax, d["epoch"], d[key], sel_idx(d), C_FOLD, ms=4.4,
                     mew=0.9, alpha=0.8)
    d = curves[OTHER_RUNS[0][0]]
    h = plot_series(ax_m, d["epoch"], d["miou"], C_OFFR, "s", "--",
                    OTHER_RUNS[0][1])
    plot_series(ax_e, d["epoch"], d["ece"], C_OFFR, "s", "--", OTHER_RUNS[0][1])
    i = sel_idx(d)
    ring(ax_m, d["epoch"], d["miou"], i, C_OFFR)
    ring(ax_e, d["epoch"], d["ece"], i, C_OFFR)
    handles.append(h)
    return handles


def _indoor_panels(curves, ax_m, ax_e):
    d = curves[OTHER_RUNS[1][0]]
    h = plot_series(ax_m, d["epoch"], d["miou"], C_SUN, "^", "-.",
                    OTHER_RUNS[1][1])
    plot_series(ax_e, d["epoch"], d["ece"], C_SUN, "^", "-.", OTHER_RUNS[1][1])
    i = sel_idx(d)
    ring(ax_m, d["epoch"], d["miou"], i, C_SUN)
    ring(ax_e, d["epoch"], d["ece"], i, C_SUN)
    return [h]


def draw(curves: Dict[str, Dict], style: str, out_dir: str,
         basename: str = "curves_seg_runs", layout: str = "grid4") -> List[str]:
    set_style()
    if layout == "grid4":
        fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.30), dpi=300,
                                 gridspec_kw={"width_ratios":
                                              [1.18, 1.18, 1.0, 1.0]})
        (a_om, a_oe, a_im, a_ie) = axes
        legend_rect, legend_y = (0, 0.105, 1, 1), -0.018
    else:                                            # grid22
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.0), dpi=300)
        (a_om, a_oe), (a_im, a_ie) = axes
        legend_rect, legend_y = (0, 0.055, 1, 1), 0.008

    handles = _offroad_panels(curves, style, a_om, a_oe)
    handles += _indoor_panels(curves, a_im, a_ie)
    handles.append(Line2D([0], [0], marker="o", markersize=6.5, mfc="none",
                          mec=MUTED, mew=1.1, linestyle="none",
                          label="deployed checkpoint"))

    dress(a_om, "training epoch", "validation mIoU $\\uparrow$", "a",
          "Off-road: mIoU")
    dress(a_oe, "training epoch", "validation ECE $\\downarrow$", "b",
          "Off-road: ECE")
    dress(a_im, "training epoch", "validation mIoU $\\uparrow$", "c",
          "Indoor: mIoU")
    dress(a_ie, "training epoch", "validation ECE $\\downarrow$", "d",
          "Indoor: ECE")

    for ax in (a_om, a_oe):
        ax.set_xlim(-0.5, 14.5)
        ax.set_xticks([0, 5, 10, 14])
    for ax in (a_im, a_ie):
        ax.set_xlim(-1.0, 30.0)
        ax.set_xticks([0, 10, 20, 29])
    a_om.set_ylim(0.33, 0.75)
    a_om.set_yticks(np.arange(0.35, 0.751, 0.10))
    a_oe.set_ylim(0.0, 0.105)
    a_oe.set_yticks(np.arange(0.0, 0.101, 0.02))
    a_im.set_ylim(0.22, 0.47)
    a_im.set_yticks(np.arange(0.25, 0.451, 0.05))
    a_ie.set_ylim(0.17, 0.31)
    a_ie.set_yticks(np.arange(0.18, 0.301, 0.03))

    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, legend_y),
               handlelength=2.3, columnspacing=1.8, handletextpad=0.5)
    fig.tight_layout(rect=legend_rect, pad=0.5, w_pad=1.6, h_pad=1.6)

    os.makedirs(out_dir, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"{basename}.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
        out.append(p)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="paper/results")
    ap.add_argument("--out-dir", default="paper/results")
    ap.add_argument("--style", choices=("folds", "runs"), default="folds")
    ap.add_argument("--layout", choices=("grid4", "grid22"), default="grid4")
    ap.add_argument("--basename", default="curves_seg_runs")
    a = ap.parse_args()

    curves = {run: read_curve(a.results_dir, run)
              for run, _ in FOLD_RUNS + OTHER_RUNS}
    for run, _ in FOLD_RUNS + OTHER_RUNS:
        d = curves[run]
        b = int(np.argmax(d["miou"]))
        print(f"[data] {run:34s} {len(d['epoch']):2d} epochs  "
              f"best mIoU {d['miou'][b]:.4f} @ e{d['epoch'][b]:<2d} "
              f"(ECE {d['ece'][b]:.4f})  <- {d['src']}")
    for p in draw(curves, a.style, a.out_dir, a.basename, a.layout):
        print(f"[fig ] {p}")


if __name__ == "__main__":
    main()
