#!/usr/bin/env python3
"""Figure of the hierarchical Gaussian representation.

(a) Gaussians of the cells that ONE scan measures, (b) of the same place in the finished map, both colored by the
shape of the points: line, plane or volume. (c) The classes that the map gives to the cells of each shape, by slope.

    shapes_figure.py --scene kitti360 --frames <network output of one recording> --map <folder of --dump-map> \\
        --patch 385.2,-82.06 --azim 180 --out paper/figures/qualitative/shapes.pdf

The Gaussians are computed here with the kernel of the map (semantic_map.cpp), because a dumped map has no moments.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "benchmark"), HERE]
import scenes                                                         # noqa: E402
from frame_format import read_frame                                   # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
CELL, SLOPE, LOWER, UPPER = 0.2, 0.04, 0.3, 1.0                       # of the outdoor maps
KINDS = ["line", "plane", "volume"]
COLORS = np.array([[0, 114, 178], [230, 159, 0], [0, 158, 115]]) / 255.0


def moments(frames, lower, shape):
    """Per cell of the patch the ten sums of its Gaussian (offsets from a point to the cell center) and whether a
    point fell into the cell."""
    total = int(np.prod(shape))
    sums, own = np.zeros((total, 10)), np.zeros(total, bool)
    upper, n = lower + CELL * np.array(shape), int(np.ceil(UPPER / CELL))
    grid = np.arange(-n, n + 1)
    around = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    for path in frames:
        frame = read_frame(path)
        xyz = frame["xyz"].astype(float)
        xyz = xyz[((xyz > lower - UPPER) & (xyz < upper + UPPER)).all(1)]
        if not len(xyz):
            continue
        ij = np.floor((xyz - lower) / CELL).astype(int) + 2 * n       # the points of one cell leave together
        _, back, count = np.unique((ij[:, 0] << 40) | (ij[:, 1] << 20) | ij[:, 2], return_inverse=True, return_counts=True)
        mean = np.stack([np.bincount(back, xyz[:, k]) / count for k in range(3)], 1)
        reach = np.clip(SLOPE * np.bincount(back, np.linalg.norm(xyz - frame["origin"], axis=1)) / count, LOWER, UPPER)
        home = np.floor((mean - lower) / CELL).astype(int)
        own[np.ravel_multi_index(home[((home >= 0) & (home < shape)).all(1)].T, shape)] = True
        for k in range(0, len(mean), 4000):
            part = slice(k, k + 4000)
            cell = home[part, None] + around[None]
            d = lower + (cell + 0.5) * CELL - mean[part, None]
            z = np.linalg.norm(d, axis=2) / reach[part, None]
            hit = (z < 1) & ((cell >= 0) & (cell < shape)).all(2)
            s = np.nonzero(hit)[0] + k
            w = count[s] * (LOWER / reach[s]) ** 2 * (1 - z[hit]) ** 4 * (4 * z[hit] + 1)
            x, y, z = d[hit].T
            at = np.ravel_multi_index(cell[hit].T, shape)
            for j, v in enumerate((1, x, y, z, x * x, x * y, x * z, y * y, y * z, z * z)):
                sums[:, j] += np.bincount(at, w * v, total)
    return sums, own


def gaussians(sums, own, lower, shape):
    """Mean, covariance and shape (0 line, 1 plane, 2 volume) of the measured cells."""
    i = np.flatnonzero(own & (sums[:, 0] > 0))
    n, q = sums[i, :1], sums[i, 4:] / sums[i, :1]
    d = sums[i, 1:4] / n
    cov = q[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3) - d[:, :, None] * d[:, None]
    s = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0))
    kind = np.stack([s[:, 2] - s[:, 1], s[:, 1] - s[:, 0], s[:, 0]], 1).argmax(1)
    index = np.stack(np.unravel_index(i, shape), 1)
    return lower + (index + 0.5) * CELL - d, cov, kind, index


def draw(ax, mean, cov, kind, azim, elev, size=1.0):
    """Outlines of the ellipsoids in an orthographic view, the nearest one on top."""
    a, e = np.radians(azim), np.radians(elev)
    ahead = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), -np.sin(e)])
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    view = np.stack([right, np.cross(right, ahead), ahead])
    p, flat = mean @ view.T, np.einsum("ij,njk,lk->nil", view, cov, view)[:, :2, :2]
    e, axes = np.linalg.eigh(flat)
    side = 2 * size * np.sqrt(np.maximum(e, 2e-4))
    o = np.argsort(-p[:, 2])
    ax.add_collection(EllipseCollection(side[o, 1], side[o, 0], np.degrees(np.arctan2(axes[o, 1, 1], axes[o, 0, 1])), units="xy",
                                        offsets=p[o, :2], transOffset=ax.transData, facecolors=COLORS[kind[o]],
                                        edgecolors=(0, 0, 0, 0.5), linewidths=0.08))
    ax.set_aspect("equal")
    ax.axis("off")
    return p[:, :2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", default="kitti360", choices=["rellis", "kitti360"])
    p.add_argument("--frames", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--patch", required=True, help="x,y of the lower corner")
    p.add_argument("--size", default="18,14,6", help="of the patch [m]")
    p.add_argument("--azim", type=float, default=180.0)
    p.add_argument("--elev", type=float, default=35.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    scene = {"rellis": scenes.Rellis, "kitti360": scenes.Kitti360}[a.scene]
    kept = os.path.join(a.map, "measured.npy")
    if not os.path.exists(kept):
        import pandas as pd
        cells = pd.read_csv(os.path.join(a.map, "map_final.csv"), usecols=["x", "y", "z", "label", "shape", "measured"], dtype=np.float32)
        np.save(kept, cells[cells["measured"] > 0].to_numpy()[:, :5])
    cells = np.load(kept)
    shape, label = cells[:, 4].astype(int), cells[:, 3].astype(int)
    count = np.zeros((19, len(scene.names)))
    np.add.at(count, (shape, label), 1)

    corner, size = np.array([float(v) for v in a.patch.split(",")]), np.array([float(v) for v in a.size.split(",")])
    inside = ((cells[:, :2] > corner) & (cells[:, :2] < corner + size[:2])).all(1)
    lower = np.r_[corner, np.percentile(cells[inside, 2], 1) - 0.3]
    grid = tuple(int(round(v / CELL)) for v in size)
    with open(os.path.join(a.frames, "index.json")) as fh:
        files = [os.path.join(a.frames, f["file"]) for f in json.load(fh)["frames"]][::a.stride]
    hits = []
    for path in files:                                                # cells of the patch that each scan measures
        xyz = read_frame(path)["xyz"]
        xyz = xyz[((xyz > lower) & (xyz < lower + size)).all(1)]
        hits.append(len(np.unique(np.floor((xyz - lower) / CELL).astype(int), axis=0)))
    hits = np.array(hits)
    use = [f for f, n in zip(files, hits) if n]
    print(f"{len(use)} scans of the patch, the best one measures {hits.max()} cells")

    W, H = 7.16, 1.86
    fig = plt.figure(figsize=(W, H))
    pw, x = 1.93, 0.0
    limits = None
    for title, frames in (("(b)", use), ("(a)", [files[int(hits.argmax())]])):
        mean, cov, kind, index = gaussians(*moments(frames, lower, grid), lower, grid)
        print(title, "line, plane, volume", np.bincount(kind, minlength=3))
        ax = fig.add_axes([(x + (pw + 0.05 if title == "(b)" else 0)) / W, 0.19 / H, pw / W, (H - 0.21) / H])
        some = index.sum(1) % 2 == 0 if title == "(b)" else np.ones(len(index), bool)
        q = draw(ax, mean[some], cov[some], kind[some], a.azim, a.elev)
        if limits is None:
            limits = np.r_[q.min(0) - 0.3, q.max(0) + 0.3]
        ax.set(xlim=limits[[0, 2]], ylim=limits[[1, 3]])
        ax.text(0.0, 1.0, title, transform=ax.transAxes, va="top", fontsize=8)
    y = 0.075 / H
    for k, name in enumerate(KINDS):
        at = (0.98 + 0.72 * k) / W
        fig.patches.append(matplotlib.patches.Ellipse((at, y), (0.22, 0.17, 0.12)[k] / W, (0.035, 0.09, 0.12)[k] / H, transform=fig.transFigure,
                                                      fc=COLORS[k], ec="0.2", lw=0.4))
        fig.text(at + 0.14 / W, y, name, va="center", ha="left", fontsize=7.5)

    x0, gap = 2 * pw + 0.42, 0.09
    bw = (W - x0 - 0.80 - 2 * gap) / 3
    shown = [k for k in range(len(scene.names)) if (count[:18, k] / np.maximum(count[:18].sum(1), 1)).max() > 0.05]
    for t, name in enumerate(KINDS):
        ax = fig.add_axes([(x0 + t * (bw + gap)) / W, 0.31 / H, bw / W, (H - 0.31 - 0.16) / H])
        share = 100 * count[t:18:3] / count[t:18:3].sum(1, keepdims=True)
        bottom = np.zeros(6)
        for k in shown:
            ax.bar(15 * np.arange(6) + 7.5, share[:, k], 14.2, bottom, color=scene.colors[k], lw=0)
            bottom += share[:, k]
        ax.bar(15 * np.arange(6) + 7.5, 100 - bottom, 14.2, bottom, color="0.9", lw=0)
        ax.set(xlim=(0, 90), ylim=(0, 100), xticks=(0, 45, 90), yticks=(0, 50, 100) if t == 0 else (),
               xticklabels=("0" if t == 0 else "", "45", "90"))
        ax.set_title(name, fontsize=8, pad=2, color=COLORS[t] * 0.85)
        ax.tick_params(labelsize=7, pad=1.5)
        if t == 0:
            ax.set_ylabel("cells (%)", fontsize=7.5, labelpad=0)
            ax.text(-0.50, 1.10, "(c)", transform=ax.transAxes, va="top", fontsize=8)
        if t == 1:
            ax.set_xlabel("slope (degrees)", fontsize=7.5, labelpad=1)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=scene.colors[k], ec="0.3", lw=0.3) for k in shown][::-1], [scene.names[k] for k in shown][::-1],
               loc="center left", bbox_to_anchor=((W - 0.80) / W, 0.53), frameon=False, fontsize=7, handlelength=0.9, handleheight=0.9,
               handletextpad=0.35, labelspacing=0.28, borderpad=0.2)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=450)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=250)


if __name__ == "__main__":
    main()
