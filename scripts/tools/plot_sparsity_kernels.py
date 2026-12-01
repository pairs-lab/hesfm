#!/usr/bin/env python3
"""Robustness to input sparsity, one curve per KERNEL.

Mirrors E2-BKI's Fig. 6(a) but with every curve produced by our own pipeline on
identical evidential input, so a gap between curves is the kernel alone rather than
a difference of segmentation backbone.

Each series is checked against the kernel it claims to be before anything is drawn.
Twice during this project a curve was about to be plotted from runs made before the
shipped kernel changed, and the stored config_effective was the only thing that
showed it; plot_sparsity.kernel_signature reads that field and this script refuses
to draw a series whose runs disagree with its label.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# Text in the paper's font (Times-like serif, STIX math) and fonts embedded as TrueType:
# the default DejaVu Type 3 fonts fail the IEEE PDF check.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42})

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from plot_sparsity import kernel_signature, check_consistent, pool_ctl      # noqa: E402
PROTOCOL_CLASSES = [0, 1, 2, 4, 5, 6]     # water, object, paved, dirt, grass, vegetation (protocol mIoU set)

POOL = os.path.join(HERE, "..", "benchmark", "pool_folds.py")
STRIDES = ((1, 100), (2, 50), (4, 25), (10, 10), (20, 5))
# Okabe-Ito, colourblind safe; distinct colour AND marker AND dash per series. Ours keeps the
# vermilion it has in every figure and the video, solid and heavier; baselines take the rest.
OURS_STYLE = ("#D55E00", "o", "-")
STYLE = [("#0072B2", "s", "--"), ("#009E73", "^", "-."), ("#CC79A7", "D", ":"),
         ("#E69F00", "v", (0, (5, 1)))]


def pooled(paths):
    out = subprocess.run([sys.executable, POOL] +
                         [f"f{k}={p}" for k, p in enumerate(paths)],
                         capture_output=True, text=True).stdout
    row = [l.split() for l in out.splitlines() if l.startswith("pooled ")]
    if not row:
        return None
    return float(row[0][-2]), float(row[0][-1])


def brier(paths):
    tot = b = 0.0
    for p in paths:
        m = json.load(open(p))["aggregate"]["metrics"]
        n = m["n_points"]; tot += n; b += m["brier_1mu"] * n
    return 100 * b / tot if tot else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", default=os.path.expanduser(
        "~/hesfm_benchmark/results/figs"))
    ap.add_argument("--series", action="append", default=[],
                    help="LABEL=prefix[:expected-shape]; repeatable, ours last")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    series = []
    for spec in a.series:
        lab, rest = spec.split("=", 1)
        prefix, _, expect = rest.partition(":")
        pts = []
        for s, avail in STRIDES:
            paths = [f"{a.figs}/{prefix}_s{s}_f{k}.json" for k in range(a.folds)]
            if not all(os.path.exists(p) for p in paths):
                print(f"  {lab}: stride {s} incomplete, skipped", file=sys.stderr)
                continue
            if prefix == "ctl":
                # no-kernel voxel-majority control: its own record format, pooled by the same
                # sum-then-divide estimator (plot_sparsity.pool_ctl); no probabilities, so no Brier
                r = pool_ctl(paths, PROTOCOL_CLASSES, "voxel-control")
                if r:
                    pts.append((avail, r["miou"], r["acc"], float("nan")))
                sig = "no kernel (voxel-majority control)"
                continue
            sig = check_consistent(f"{lab} @ {avail}%", paths, expect or None)
            r = pooled(paths)
            if r:
                pts.append((avail, r[0], r[1], brier(paths)))
        if pts:
            print(f"  {lab:22s} {sig}")
            series.append((lab, pts))

    if not series:
        print("no complete series", file=sys.stderr); return 1

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35))
    panels = [("Acc $\\uparrow$ (%)", 2), ("mIoU $\\uparrow$ (%)", 1),
              ("Brier $\\downarrow$ (%)", 3)]
    for ax, (ylab, col) in zip(axes, panels):
        for i, (lab, pts) in enumerate(series):
            ours = lab.startswith("HESFM")
            control = lab.lower().startswith("no-kernel")
            c, mk, ls = OURS_STYLE if ours else (("#000000", "x", (0, (4, 2))) if control else STYLE[i % len(STYLE)])
            x = [p[0] for p in pts]; y = [p[col] for p in pts]
            ax.plot(x, y, linestyle=ls, color=c, marker=mk, ms=4.5 if ours else 3.5,
                    lw=2.2 if ours else 1.2, label=lab, zorder=3 if ours else 2)
        ax.set_xscale("log"); ax.set_xticks([5, 10, 25, 50, 100])
        ax.set_xticklabels(["5", "10", "25", "50", "100"])
        ax.set_ylabel(ylab, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color="#CFCFCF", lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.axvline(20, color="0.45", ls=":", lw=0.9, zorder=1)
    axes[1].set_xlabel("mapping data availability (%)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    # one shared legend row above the panels (venue norm), baselines first and ours last
    fig.legend(h, l, loc="upper center", ncol=len(series), fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print(f"-> {a.out}.pdf / .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
