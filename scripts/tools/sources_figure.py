#!/usr/bin/env python3
"""Figure of the four sources of doubt: the situation behind each one, and the same place of a map below it.

    sources_figure.py --scene rellis/00000 --maps <folder with hesfm_<sequence>/map_final.csv> \\
        --window=-50,-18,46,34 --out paper/figures/qualitative/sources.pdf

The map comes from hesfm_benchmark --dump-map, whose columns point, space and time hold the three parts of the conflict.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Wedge

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import MAPS, open_scene                                    # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.5})
COLUMN = {"vacuity": 5, "point": 11, "space": 12, "time": 13}          # of map_final.csv
INK, SOIL, GRASS, PALE = "0.15", "#994C00", "#6FE04A", "#F2F2F2"
PIXEL = 0.2                                                           # of the map from above [m]


def from_above(xyz, keep, lower, size):
    """Per pixel the highest voxel that is at most 2.5 m above the lowest one, -1 where there is none."""
    w, h = (int(round(v / PIXEL)) for v in size)
    ij = np.floor((xyz[:, :2] - lower) / PIXEL + 1e-3).astype(int)
    ok = np.flatnonzero(keep & (ij >= 0).all(1) & (ij[:, 0] < w) & (ij[:, 1] < h))
    code = ij[ok, 1] * w + ij[ok, 0]
    ground = np.full(w * h, np.inf)
    np.minimum.at(ground, code, xyz[ok, 2])
    ok, code = ok[xyz[ok, 2] < ground[code] + 2.5], code[xyz[ok, 2] < ground[code] + 2.5]
    out = np.full(w * h, -1)
    order = np.argsort(xyz[ok, 2])
    out[code[order]] = ok[order]                                            # the highest one is written last
    return out.reshape(h, w)


def ground(ax, colors):
    """A strip of cells in a slanted view, one color per cell."""
    for k, c in enumerate(colors):
        x = 0.12 + 0.152 * k
        ax.add_patch(Polygon([[x, 0.10], [x + 0.152, 0.10], [x + 0.222, 0.30], [x + 0.07, 0.30]], fc=c, ec=INK, lw=0.5))


def eye(ax, x, y, target, color="0.35"):
    """A camera that looks at a cell."""
    d = np.array(target) - [x, y]
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    p = np.array([x, y])
    ax.add_patch(Polygon([p - 0.05 * d, p + 0.085 * d + 0.06 * n, p + 0.085 * d - 0.06 * n], fc=color, ec=INK, lw=0.4))
    ax.add_patch(FancyArrowPatch(p + 0.10 * d, np.array(target) - 0.05 * d, arrowstyle="-|>", mutation_scale=5, lw=0.6, color=color, shrinkA=0, shrinkB=0))


def dot(ax, x, y, share, first, second, r=0.052):
    """A point whose belief is split between two classes."""
    ax.add_patch(Circle((x, y), r, fc=second, ec=INK, lw=0.5, zorder=4))
    if share > 0:
        ax.add_patch(Wedge((x, y), r, 90, 90 + 360 * share, fc=first, ec=INK, lw=0.4, zorder=5))


def situation(ax, source):
    ax.set(xlim=(0, 1.16), ylim=(0.02, 0.98), aspect="equal")
    ax.axis("off")
    if source == "vacuity":                                            # the network has not learned this surface
        ground(ax, [PALE] * 6)
        eye(ax, 0.20, 0.80, (0.58, 0.28))
        ax.text(0.60, 0.40, "?", fontsize=13, ha="center", va="center", color=INK)
    elif source == "point":                                            # one point between two classes
        ground(ax, [PALE] * 6)
        eye(ax, 0.20, 0.80, (0.56, 0.34))
        dot(ax, 0.61, 0.27, 0.5, SOIL, GRASS, 0.095)
    elif source == "space":                                            # two surfaces within the reach of the kernel
        ground(ax, [PALE] * 6)
        for x, c in ((0.44, SOIL), (0.56, SOIL), (0.70, GRASS), (0.82, GRASS)):
            dot(ax, x, 0.20, 1.0, c, c, 0.052)
        ax.add_patch(matplotlib.patches.Ellipse((0.63, 0.20), 0.60, 0.27, fill=False, ec=INK, lw=0.7, ls=(0, (2.5, 1.5)), zorder=6))
        eye(ax, 0.20, 0.80, (0.52, 0.36))
    elif source == "wrong":                                            # the map and the annotation name two classes
        for x, c in ((0.30, GRASS), (0.72, SOIL)):
            ax.add_patch(Rectangle((x - 0.10, 0.22), 0.20, 0.20, fc=c, ec=INK, lw=0.5))
        ax.text(0.51, 0.32, "$\\neq$", fontsize=11, ha="center", va="center", color=INK)
        ax.text(0.30, 0.58, "$\\hat{y}$", fontsize=8.5, ha="center", va="center")
        ax.text(0.72, 0.58, "$y$", fontsize=8.5, ha="center", va="center")
    else:                                                              # two frames see one cell differently
        ground(ax, [PALE] * 6)
        ax.add_patch(Polygon([[0.576, 0.10], [0.728, 0.10], [0.798, 0.30], [0.646, 0.30]], fc="white", ec=INK, lw=0.9, zorder=3))
        eye(ax, 0.22, 0.76, (0.64, 0.28), SOIL)
        eye(ax, 1.02, 0.76, (0.72, 0.28), GRASS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="rellis/00000")
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--window", default="-50,-18,46,34", help="x,y,width,height [m]")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    x, y, w, h = (float(v) for v in a.window.split(","))

    scene = open_scene(a.scene)
    xyz, truth = scene.surface()
    near = ((xyz[:, :2] >= [x, y]) & (xyz[:, :2] < [x + w, y + h])).all(1)
    xyz, truth = xyz[near], truth[near]
    cells = scene.map("hesfm", a.maps)
    at = scene.answer(cells, xyz)
    cell, label = cells[at], cells[at][:, 3].astype(int)
    pick = from_above(xyz, at >= 0, np.array([x, y]), (w, h))

    def paint(rgb):
        image = rgb[np.maximum(pick, 0)]
        image[pick < 0] = 1.0
        return image[::-1]
    shown = pick[pick >= 0]
    viridis = plt.get_cmap("viridis")
    W, gap, icon, top, edge = 7.16, 0.05, 0.62, 0.13, 0.003             # inches, the last one keeps the outer frames inside the figure
    pw = (W - 2 * edge - 5 * gap) / 6
    ph = pw * h / w
    H = icon + top + ph + 0.30
    fig = plt.figure(figsize=(W, H))
    axes = [fig.add_axes([(edge + k * (pw + gap)) / W, 0.30 / H, pw / W, ph / H]) for k in range(6)]
    titles = ["label $\\hat{y}$", "vacuity $u$", "inside a point $\\delta_{\\mathrm{pt}}$", "between points $\\delta_{\\mathrm{sp}}$",
              "between frames $\\delta_{\\mathrm{tm}}$", "wrong labels"]
    axes[0].imshow(paint(scene.colors[label]), interpolation="nearest")
    axes[5].imshow(paint(np.where((label != truth)[:, None], [0.8, 0.1, 0.1], [0.88] * 3)), interpolation="nearest")
    for k, name in enumerate(("vacuity", "point", "space", "time"), 1):
        v = cell[:, COLUMN[name]]
        high = max(0.05, float(np.ceil(np.percentile(v[shown], 98) * 20) / 20))
        axes[k].imshow(paint(viridis(np.clip(v / high, 0, 1))[:, :3]), interpolation="nearest")
        left = edge + k * (pw + gap)
        situation(fig.add_axes([(left + pw / 2 - 0.36) / W, (0.30 + ph + top) / H, 0.72 / W, (icon - 0.01) / H]), name)
        bar = fig.add_axes([(left + pw / 2 - 0.25) / W, 0.13 / H, 0.5 / W, 0.075 / H])
        bar.imshow(np.linspace(0, 1, 64)[None], cmap=viridis, aspect="auto")
        bar.set(xticks=(), yticks=())
        fig.text((left + pw / 2 - 0.29) / W, 0.165 / H, "0", ha="right", va="center", fontsize=7)
        fig.text((left + pw / 2 + 0.29) / W, 0.165 / H, f"{high:g}", ha="left", va="center", fontsize=7)
        share = 100 * float(cell[shown][:, COLUMN[name]].mean())
        print(f"{name}: scale to {high:g}, mean {share:.1f} % of the mass")
    for ax, t in zip(axes, titles):
        ax.set(xticks=(), yticks=())
        ax.set_title(t, fontsize=8, pad=2.5)
        for s in ax.spines.values():
            s.set(lw=0.4, color="0.5")
    situation(fig.add_axes([(5 * (pw + gap) + pw / 2 - 0.32) / W, (0.30 + ph + top) / H, 0.72 / W, (icon - 0.01) / H]), "wrong")
    # Above the label the mass of one cell, below it the classes
    ax = fig.add_axes([0.0, (0.30 + ph + top) / H, pw / W, (icon - 0.01) / H])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    i = shown[np.argmin(np.abs(cell[shown][:, [5, 11, 12, 13]] - [0.2, 0.08, 0.10, 0.12]).sum(1))]     # a cell with every source
    parts = [1 - cell[i, 5] - cell[i, 11:14].sum(), cell[i, 5], *cell[i, 11:14]]
    left, tags = 0.03, ("$b^{\\hat{y}}$", "$u$", "$\\delta_{\\mathrm{pt}}$", "$\\delta_{\\mathrm{sp}}$", "$\\delta_{\\mathrm{tm}}$")
    for k, (v, c) in enumerate(zip(parts, (scene.colors[label[i]], "white", *viridis([0.35, 0.65, 0.95])))):
        ax.add_patch(Rectangle((left, 0.20), 0.94 * v, 0.24, fc=c, ec=INK, lw=0.5, hatch="////" if k == 1 else None))
        middle, at = left + 0.47 * v, (None, 0.56, 0.70, 0.845, 0.985)[k]
        ax.plot([middle, at or middle], [0.46, 0.55], lw=0.4, color=INK)
        ax.text(at or middle, 0.68, tags[k], ha="center", va="center", fontsize=8)
        left += 0.94 * v
    print("bar", np.round(parts, 3))
    classes = [k for k in scene.legend if ((label[shown] == k).mean() > 0.003) or ((truth[shown] == k).mean() > 0.003)]
    fig.legend([Rectangle((0, 0), 1, 1, fc=scene.colors[k], ec="0.3", lw=0.3) for k in classes], [scene.names[k] for k in classes], loc="center left",
               bbox_to_anchor=(-0.003, 0.125 / H), ncol=(len(classes) + 1) // 2, frameon=False, fontsize=6.5, handlelength=0.8, handleheight=0.8,
               columnspacing=0.6, handletextpad=0.25, labelspacing=0.15, borderpad=0)
    fig.savefig(a.out, dpi=450)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=250)


if __name__ == "__main__":
    main()
