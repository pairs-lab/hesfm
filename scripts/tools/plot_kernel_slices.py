#!/usr/bin/env python3
"""
Kernel figure from the shipped code: the kernel weight kappa that SemanticMap::update applies for
real primitives, on a ground slice through each centroid, under three kernel settings (isotropic
sphere of equal mean extent, raw covariance ellipsoid with the E2-BKI length-scale rule, ours).

Inputs are written by kernel_slices.cpp (one CSV per primitive: case,x,y,z,kappa) and the primitive
table of hesfm_benchmark --dump-primitives. Drawn at its printed width (one IEEE column).

  plot_kernel_slices.py --prims prims.csv --slice 41=slices_41.csv --slice 190=slices_190.csv --out fig.pdf
"""
from __future__ import annotations

import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5})

CASES = [("isotropic", "(a) isotropic"), ("raw", "(b) raw ellipsoid"), ("ours", "(c) ours, FA-gated")]
NAMES = {0: "puddle", 1: "object", 2: "paved", 3: "unpaved", 4: "dirt", 5: "grass", 6: "vegetation"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prims", required=True)
    ap.add_argument("--slice", action="append", required=True,
                    help="ID=csv[:half-window m], one per row of the figure")
    ap.add_argument("--half", type=float, default=1.5, help="half window in metres")
    ap.add_argument("--width-in", type=float, default=3.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = np.loadtxt(a.prims, delimiter=",", skiprows=1)
    rows = []
    for spec in a.slice:
        pid, rest = spec.split("=", 1)
        path, _, half = rest.partition(":")
        rows.append((int(pid), path, float(half) if half else a.half))
    fig, axes = plt.subplots(len(rows), 3, figsize=(a.width_in, 0.30 * a.width_in * len(rows) + 0.22),
                             squeeze=False)
    res = 0.05
    for r, (pid, path, half) in enumerate(rows):
        p = P[P[:, 0] == pid][0]
        c = p[1:4]
        C = np.array([[p[4], p[5], p[6]], [p[5], p[7], p[8]], [p[6], p[8], p[9]]])
        cls, fa = int(p[10]), p[13]
        d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
        for k, (case, title) in enumerate(CASES):
            ax = axes[r][k]
            s = d[d["case"] == case]
            # ground slice: the cell layer through the centroid
            zs = np.unique(np.round(s["z"] / res).astype(int))
            z0 = zs[np.argmin(np.abs(zs * res - c[2]))]
            s = s[np.round(s["z"] / res).astype(int) == z0]
            n = int(round(2 * half / res))
            img = np.zeros((n, n))
            ix = np.floor((s["x"] - (c[0] - half)) / res).astype(int)
            iy = np.floor((s["y"] - (c[1] - half)) / res).astype(int)
            ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
            img[iy[ok], ix[ok]] = np.clip(s["kappa"][ok], 0, 1)
            cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("white")      # zero weight reads as blank paper
            img = np.ma.masked_less_equal(img, 1e-3)
            im = ax.imshow(img, origin="lower", cmap=cmap, vmin=0, vmax=1,
                           extent=(-half, half, -half, half), interpolation="nearest")
            # the primitive's 1-sigma footprint in the ground plane
            w, V = np.linalg.eigh(C[:2, :2])
            ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
            ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(w[1]), 2 * np.sqrt(w[0]), angle=ang,
                                 fill=False, ls="--", lw=0.7, ec="#D55E00"))
            ax.plot(0, 0, "o", ms=2, color="#D55E00")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4); sp.set_color("0.6")
            if r == 0:
                ax.set_title(title, fontsize=7.5, pad=2)
            if k == 0:
                ax.set_ylabel(f"{NAMES.get(cls, cls)}, FA {fa:.2f}", fontsize=7.5, labelpad=2)
        bar = 1.0 if half >= 1.2 else 0.5
        a0 = axes[r][0]
        a0.plot([-half + 0.12 * half, -half + 0.12 * half + bar], [-half + 0.16 * half] * 2, color="k", lw=1.2)
        a0.text(-half + 0.12 * half + bar / 2, -half + 0.22 * half, f"{bar:g} m", ha="center", va="bottom", fontsize=6.5)
    fig.subplots_adjust(left=0.07, right=0.86, top=0.91, bottom=0.02, wspace=0.05, hspace=0.06)
    cax = fig.add_axes([0.88, 0.10, 0.025, 0.74])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"kernel weight $\kappa$", fontsize=7.5, labelpad=2)
    cb.ax.tick_params(labelsize=6.5, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
