#!/usr/bin/env python3
"""Render a dumped HESFM map as a DENSE raster figure (BKI-paper style).

Input is the CSV written by `hesfm_benchmark --dump-map`:
    x,y,z,label,conf,vacuity,conflict

Why this exists next to render_map.py
-------------------------------------
render_map.py draws one square scatter marker per map cell.  On the full
RELLIS map (129 x 268 m) that puts a 0.2 m cell at 0.39 pt when the figure is
printed at one RA-L column width, so every single-cell-wide structure becomes a
sub-hairline streak and the page reads as white.  No marker size can repair
that: the cell is smaller than the printer's dot.

This renderer instead:
  1. crops to a window of the scale the BKI papers actually show (40-60 m),
  2. reduces each x-y column to one visible surface cell,
  3. rasterises onto the map grid and draws it with imshow, so one map cell is
     an exact block of pixels and marker sizing cannot be wrong,
  4. optionally closes the small holes between returns, which is what makes
     road / grass / tree line read as solid regions instead of scan lines.

The fill is a rendering choice and must be stated in the caption.  `close` only
fills holes that are already enclosed by observed cells; `nn` also paints
unobserved cells within --fill-radius of an observation.  `none` is the raw map.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from scipy import ndimage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

# offroad7 palette, matching scripts/datasets/rellis_offroad.py OFFROAD7_PALETTE.
CLASS_NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
CLASS_RGB = np.array([
    [0, 0, 255],        # water
    [204, 153, 255],    # object
    [255, 255, 0],      # paved
    [255, 153, 204],    # unpaved
    [153, 76, 0],       # dirt
    [111, 255, 74],     # grass
    [0, 102, 0],        # vegetation
], dtype=float) / 255.0


def load(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    return dict(xyz=a[:, :3], label=a[:, 3].astype(int),
                conf=a[:, 4], vac=a[:, 5], conflict=a[:, 6])


def rasterise(d: dict, res: float, surface: str, crop):
    """Bin cells to the map grid, keeping one visible cell per x-y column.

    Returns (fields, occ, extent). `occ` is the observed mask; every field is
    already collapsed to the chosen surface, so nothing is drawn twice.
    """
    x, y, z = d["xyz"][:, 0], d["xyz"][:, 1], d["xyz"][:, 2]
    x0, x1, y0, y1 = crop
    nx = int(np.ceil((x1 - x0) / res))
    ny = int(np.ceil((y1 - y0) / res))
    ix = np.floor((x - x0) / res).astype(np.int64)
    iy = np.floor((y - y0) / res).astype(np.int64)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix, iy = ix[m], iy[m]
    key = ix * ny + iy
    zz = z[m]
    # one winner per column: highest cell for a bird's-eye surface, lowest for
    # the ground sheet under a canopy.
    sgn = -1.0 if surface == "top" else 1.0
    order = np.lexsort((sgn * zz, key))
    first = np.ones(len(order), bool)
    first[1:] = key[order][1:] != key[order][:-1]
    sel = order[first]

    occ = np.zeros((nx, ny), bool)
    occ[ix[sel], iy[sel]] = True
    fields = {}
    for name, src in (("label", d["label"]), ("vac", d["vac"]),
                      ("conflict", d["conflict"]), ("conf", d["conf"])):
        f = np.zeros((nx, ny), float)
        f[ix[sel], iy[sel]] = src[m][sel]
        fields[name] = f
    return fields, occ, (x0, x1, y0, y1)


def _disc(radius_px: int) -> np.ndarray:
    """True Euclidean disc, so --fill-radius means metres, not Chebyshev steps."""
    r = int(radius_px)
    g = np.arange(-r, r + 1)
    return (g[:, None] ** 2 + g[None, :] ** 2) <= r * r


def densify(fields: dict, occ: np.ndarray, mode: str, radius_px: int):
    """Grow the observed mask so regions read as areas, not scan lines.

    `nn`    paints every cell within --fill-radius of an observation, i.e. the
            support of the BKI kernel. It is the recipe that makes road, grass
            and tree line read as solid areas.
    `close` fills only gaps already enclosed by observations, so it never
            invents map outside the observed boundary.
    Occlusion shadows are larger than the radius either way and stay unobserved.
    """
    if mode == "none" or radius_px <= 0:
        return fields, occ
    dist = ndimage.distance_transform_edt(~occ)
    if mode == "nn":
        grown = dist <= radius_px
    elif mode == "close":
        grown = ndimage.binary_closing(occ, structure=_disc(radius_px))
    else:
        raise ValueError(mode)
    # carry every field outward with a nearest-observed-cell lookup
    _, idx = ndimage.distance_transform_edt(~occ, return_indices=True)
    out = {k: np.where(grown, v[idx[0], idx[1]], 0.0) for k, v in fields.items()}
    return out, grown


def paint(fields, mask, mode: str, clip: float, bg):
    """Turn a field into an RGB image, unobserved cells left as background.

    Returns (image, hi) where `hi` is the top of the heat scale, needed for the
    colour bar; it is None for the semantic panel.
    """
    hi = None
    if mode == "semantic":
        lab = np.clip(fields["label"].astype(int), 0, len(CLASS_RGB) - 1)
        rgb = CLASS_RGB[lab]
    else:
        v = fields["vac" if mode == "vacuity" else "conflict"]
        hi = np.percentile(v[mask], clip) if mask.any() and clip < 100 else max(v.max(), 1e-9)
        hi = max(float(hi), 1e-9)
        cmap = "inferno" if mode == "vacuity" else "viridis"
        rgb = plt.get_cmap(cmap)(np.clip(v / hi, 0, 1))[..., :3]
    rgb[~mask] = bg
    # imshow wants (row, col) = (y, x)
    return np.transpose(rgb, (1, 0, 2))[::-1], hi


def scalebar(ax, extent, metres, fs, colour="black"):
    """Thin bar with a contrasting halo so it reads on road, grass or canopy."""
    x0, x1, y0, y1 = extent
    w, h = x1 - x0, y1 - y0
    px = x0 + 0.04 * w
    py = y0 + 0.05 * h
    halo = "white" if colour == "black" else "black"
    bar = Rectangle((px, py), metres, 0.006 * h, fc=colour, ec=halo,
                    lw=0.5, zorder=6)
    ax.add_patch(bar)
    t = ax.text(px + metres / 2, py + 0.016 * h, f"{metres:g} m", ha="center",
                va="bottom", fontsize=fs, color=colour, zorder=6)
    t.set_path_effects([pe.withStroke(linewidth=1.6, foreground=halo)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--prefix", default="map")
    ap.add_argument("--modes", default="semantic,vacuity,conflict")
    ap.add_argument("--res", type=float, default=0.2, help="render bin size (m)")
    ap.add_argument("--clip", type=float, default=99.0)
    ap.add_argument("--width", type=float, default=3.5, help="figure width (in)")
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--crop", default=None, help="xmin,xmax,ymin,ymax in metres")
    ap.add_argument("--surface", choices=["top", "bottom"], default="top")
    ap.add_argument("--fill", choices=["none", "close", "nn"], default="close")
    ap.add_argument("--fill-radius", type=float, default=0.4,
                    help="metres; how far a region is grown to close scan-line gaps")
    ap.add_argument("--bg", default="auto",
                    help="colour for unobserved cells; `auto` = white on the "
                         "semantic panel, light grey on the heat panels so an "
                         "unobserved cell is never read as a high value")
    ap.add_argument("--legend-only", action="store_true",
                    help="also write <prefix>_legend.png: just the class key as a "
                         "slim strip, so several equal-size map panels can share "
                         "one legend and stay aligned in a LaTeX tabular")
    ap.add_argument("--legend-ncol", type=int, default=0,
                    help="columns in the legend row (0 = one row)")
    ap.add_argument("--colorbar", action="store_true",
                    help="add a horizontal colour bar to the vacuity / conflict panels")
    ap.add_argument("--legend", action="store_true")
    ap.add_argument("--legend-loc", choices=["inside", "below"], default="below",
                    help="`below` keeps the map itself clean, which is what the "
                         "BKI papers do; `inside` saves vertical space.")
    ap.add_argument("--scalebar", type=float, default=0.0, help="scale bar length (m); 0 = off")
    ap.add_argument("--label", default=None, help="panel label drawn top-left, e.g. (a)")
    ap.add_argument("--font", type=float, default=7.0, help="legend / scalebar font size (pt)")
    a = ap.parse_args()

    d = load(a.csv)
    if a.crop:
        crop = tuple(float(v) for v in a.crop.split(","))
    else:
        xy = d["xyz"]
        crop = (xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max())

    fields, occ, extent = rasterise(d, a.res, a.surface, crop)
    nb = occ.size
    print(f"crop {extent[0]:.0f},{extent[1]:.0f},{extent[2]:.0f},{extent[3]:.0f} m  "
          f"grid {occ.shape[0]}x{occ.shape[1]} @ {a.res} m")
    print(f"observed columns : {int(occ.sum()):,} / {nb:,} = {100*occ.mean():.1f}% of the crop")
    rpx = int(round(a.fill_radius / a.res))
    fields, mask = densify(fields, occ, a.fill, rpx)
    print(f"after fill={a.fill} r={a.fill_radius} m ({rpx} px): "
          f"{int(mask.sum()):,} = {100*mask.mean():.1f}% of the crop "
          f"({100*mask.sum()/max(occ.sum(),1):.0f}% of observed)")
    lab = fields["label"].astype(int)[mask]
    for i, n in enumerate(CLASS_NAMES):
        k = int((lab == i).sum())
        if k:
            print(f"  {n:11} {k:>8,} {100*k/max(len(lab),1):5.1f}%")

    os.makedirs(a.out_dir, exist_ok=True)
    ex, ey = extent[1] - extent[0], extent[3] - extent[2]
    for mode in a.modes.split(","):
        if a.bg == "auto":
            bg = np.array(matplotlib.colors.to_rgb(
                "white" if mode == "semantic" else "0.86"))
        else:
            bg = np.array(matplotlib.colors.to_rgb(a.bg))
        img, hi = paint(fields, mask, mode, a.clip, bg)
        show_leg = a.legend and mode == "semantic"
        show_cb = a.colorbar and mode != "semantic"
        below = show_leg and a.legend_loc == "below"
        maph = a.width * ey / max(ex, 1e-9)
        legh = (a.font + 6) / 72.0 if (below or show_cb) else 0.0
        fig = plt.figure(figsize=(a.width, maph + legh))
        ax = fig.add_axes([0, legh / (maph + legh), 1, maph / (maph + legh)])
        ax.imshow(img, extent=(extent[0], extent[1], extent[2], extent[3]),
                  interpolation="nearest", origin="upper", aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if a.scalebar > 0:
            scalebar(ax, extent, a.scalebar, a.font,
                     "black" if mode == "semantic" else "white")
        if a.label:
            t = ax.text(0.015, 0.985, a.label, transform=ax.transAxes, ha="left",
                        va="top", fontsize=a.font + 1.5, fontweight="bold",
                        color="black" if mode == "semantic" else "white", zorder=6)
            t.set_path_effects([pe.withStroke(
                linewidth=1.2, foreground="white" if mode == "semantic" else "black")])
        if show_leg:
            present = [i for i in range(len(CLASS_NAMES)) if (lab == i).any()]
            hs = [plt.Line2D([], [], marker="s", ls="", markersize=a.font * 0.8,
                             color=CLASS_RGB[i], mec="0.35", mew=0.4,
                             label=CLASS_NAMES[i]) for i in present]
            if below:
                fig.legend(handles=hs, loc="lower center",
                           ncol=a.legend_ncol or len(hs),
                           fontsize=a.font, frameon=False, handletextpad=0.25,
                           columnspacing=0.9, borderpad=0.1,
                           bbox_to_anchor=(0.5, 0.0))
            else:
                ax.legend(handles=hs, loc="lower right", fontsize=a.font,
                          frameon=True, framealpha=0.85, edgecolor="none",
                          handletextpad=0.35, borderpad=0.3, labelspacing=0.25)
        if show_cb:
            cax = fig.add_axes([0.30, 0.30 * legh / (maph + legh), 0.40,
                                0.22 * legh / (maph + legh)])
            cmap = "inferno" if mode == "vacuity" else "viridis"
            cb = fig.colorbar(plt.cm.ScalarMappable(
                norm=matplotlib.colors.Normalize(0, hi), cmap=cmap),
                cax=cax, orientation="horizontal")
            cb.set_ticks([0, hi])
            cb.set_ticklabels(["0", f"{hi:.2f}"])
            cb.ax.tick_params(labelsize=a.font, length=2, pad=1)
            cb.outline.set_linewidth(0.4)
            cb.set_label(mode, fontsize=a.font, labelpad=1)
        p = os.path.join(a.out_dir, f"{a.prefix}_{mode}.png")
        fig.savefig(p, dpi=a.dpi, bbox_inches="tight", pad_inches=0.012, facecolor="white")
        plt.close(fig)
        print(f"  -> {p}")

    if a.legend_only:
        present = [i for i in range(len(CLASS_NAMES))
                   if (fields["label"].astype(int)[mask] == i).any()]
        ncol = a.legend_ncol or len(present)
        rows = int(np.ceil(len(present) / ncol))
        fig = plt.figure(figsize=(a.width, rows * (a.font + 5) / 72.0))
        fig.legend(handles=[plt.Line2D([], [], marker="s", ls="",
                                       markersize=a.font * 0.8, color=CLASS_RGB[i],
                                       mec="0.35", mew=0.4, label=CLASS_NAMES[i])
                            for i in present],
                   loc="center", ncol=ncol, fontsize=a.font, frameon=False,
                   handletextpad=0.25, columnspacing=0.9, borderpad=0.1)
        p = os.path.join(a.out_dir, f"{a.prefix}_legend.png")
        fig.savefig(p, dpi=a.dpi, bbox_inches="tight", pad_inches=0.01, facecolor="white")
        plt.close(fig)
        print(f"  -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
