#!/usr/bin/env python3
"""Does the map know where it is wrong? The confidence of the maps in one place per row, and on a whole dataset.

    doubt_figure.py rank scannet/scene0568_00 scannet/scene0549_00 ... --size 5:4
    doubt_figure.py draw scannet/scene0568_00:3.1:2.8:0:5:4 ... --out paper/figures/qualitative/doubt.pdf --json place.json

A row shows a photo of a place and the maps on the measured surface. A correct label is blue and a wrong one is red, the paler the
less the map is sure of it. So the best map is blue where it is correct and white where it is wrong. The ring marks the part of the
place that decides the comparison, in the photo and in every map. The curves compare, over all recordings of the dataset --curve,
the probability of a label with the share of correct labels. A place is named as in map_grid.py.

`rank` moves the place along each drive (or over each room) and lists where the first method lowers most, in percent of the best
of the others, the squared error between the probability of the label and its truth, one or zero. It takes the voxels that every
map knows.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from map_grid import RIGHT, UNKNOWN, WRONG, load, options, panel, photo_of, pictures, rank, save, split, verdict
from scenes import ACCENT, TITLES, crop, transform

RUNS = os.path.expanduser("~/hesfm_runs/final")
COLORS = {"s_bki_tuned": "#0072B2", "ebs_tuned": "#009E73", "hesfm": ACCENT}


def squared_error(truth, labels, sure, classes=None):
    """Of the confidence of every map, in percent and negative, so that more is better."""
    return [-100 * ((p - (q == truth)) ** 2).mean() for q, p in zip(labels, sure)]


def reliability(runs, dataset, method, bins=10):
    """Mean probability and share of right labels [%] of the labels in each bin of the probability, with all recordings in one."""
    wrong, right = 0, 0
    for path in glob.glob(os.path.join(runs, dataset, method, "*.json")):
        with open(path) as fh:
            h = json.load(fh)["aggregate"]["score_histograms"]["maxprob"]            # of the doubt, one minus the probability
        wrong, right = wrong + np.array(h["positive"], float)[::-1], right + np.array(h["negative"], float)[::-1]
    p = (np.arange(len(right)) + 0.5) / len(right)
    parts = [k for k in np.array_split(np.arange(len(p)), bins) if (wrong + right)[k].sum() > 0.005 * (wrong + right).sum()]
    n = [(wrong + right)[k].sum() for k in parts]
    return [100 * ((wrong + right) * p)[k].sum() / v for k, v in zip(parts, n)], [100 * right[k].sum() / v for k, v in zip(parts, n)]


def deciding(xyz, truth, labels, sure, voxel):
    """The largest connected part of the place in which the squared error of the first map is a quarter lower than that of the second."""
    ours, other = ((p - (q == truth)) ** 2 for q, p in zip(labels[:2], sure[:2]))
    at = np.flatnonzero((other - ours > 0.25) & (labels[1] >= 0))
    pairs = cKDTree(xyz[at]).query_pairs(2.5 * voxel, output_type="ndarray")
    part = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(at), len(at))))[1]
    return at[part == np.bincount(part).argmax()]


def ring(ax, uv, shape):
    """A dashed ellipse around pixels of an image of this shape, drawn on axes that show the whole image."""
    uv = (np.asarray(uv, float) + 0.5) * [ax.get_xlim()[1] - ax.get_xlim()[0], ax.get_ylim()[0] - ax.get_ylim()[1]] / [shape[1], shape[0]] - 0.5
    spread, axes = np.linalg.eigh(np.cov(uv.T))
    for color, lw, ls in (("w", 2.0, "-"), ("k", 0.9, (0, (3, 1.5)))):
        ax.add_patch(Ellipse(uv.mean(0), *(4.7 * np.sqrt(spread)), angle=np.degrees(np.arctan2(*axes[::-1, 0])), fill=False, color=color, lw=lw, ls=ls))


def describe(scene, truth, labels, sure, methods, part):
    """What the maps say in the whole place and in its deciding part."""
    count = lambda v: {scene.names[k]: round(100 * float((v == k).mean()), 1) for k in np.argsort(-np.bincount(v[v >= 0]))[:3] if (v == k).any()}
    return {m: dict(squared_error=-e, right=100 * float((q == truth).mean()), sure_wrong=100 * float(((q != truth) & (p > 0.5)).mean()),
                    unsure_right=100 * float(((q == truth) & (p <= 0.5)).mean()), confidence_of_right=100 * float(p[q == truth].mean()),
                    part_confidence=100 * float(p[part].mean()),
                    part_right=100 * float((q[part] == truth[part]).mean()), part_labels=count(q[part]), part_truth=count(truth[part]))
            for m, q, p, e in zip(methods, labels, sure, squared_error(truth, labels, sure))}


def draw(a, methods):
    rows, facts = [], {}
    for name in a.names:
        whole, (name, place, folder) = name, split(name)
        scene, xyz, truth, labels, sure = load(name, methods, os.path.join(a.maps, folder), place)
        part = deciding(xyz, truth, labels, sure, scene.voxel)
        frame = photo_of(scene, xyz[part])
        mask = np.isin(np.arange(len(xyz)), part)[:, None]
        *images, spot = pictures(scene, xyz, truth, place, [(verdict(q, truth, p), None, 0.6) for q, p in zip(labels, sure)] + [(1.0 - mask * np.ones(3), None, 0.0)])
        photo, (_, uv, _) = scene.photo(frame), scene.project(frame, transform(np.linalg.inv(scene.upright), xyz[part]))
        edge = [int(0.03 * v) for v in photo.shape[:2]]                              # the undistorted photo of a room has a black edge
        rows.append((photo[edge[0]:-edge[0], edge[1]:-edge[1]], np.asarray(uv) - edge[::-1], images, np.argwhere(spot[..., 0] < 128)[:, ::-1]))
        facts[whole] = dict(photo=int(frame), voxels=len(xyz), part=100 * len(part) / len(xyz), maps=describe(scene, truth, labels, sure, methods, part))
    facts["curves"] = {m: reliability(a.runs, a.curve, m) for m in methods}
    order = [methods.index(m) for m in methods[1:] + methods[:1]]                    # ours last
    gap, width, head, side = 0.05, 7.16, 0.17, 1.52                                  # inches, the last one for the curves
    pw = (width - side - gap * len(order)) / (1 + len(order))
    heights = [pw * r[2][0].shape[0] / r[2][0].shape[1] for r in rows]
    fig = plt.figure(figsize=(width, head + sum(h + gap for h in heights)))
    H = y = fig.get_figheight()
    y -= head
    for c, t in enumerate(["photo"] + [TITLES[methods[k]] for k in order]):
        fig.text((c * (pw + gap) + pw / 2) / width, 1 - 0.55 * head / H, t, ha="center", va="center", fontsize=8.5, color=ACCENT if c == len(order) else "k")
    for (photo, uv, images, spot), ph in zip(rows, heights):
        h = min(ph, pw * photo.shape[0] / photo.shape[1])
        photo, corner = crop(photo, pw / h)
        ring(panel(fig, 0, y - ph + (ph - h) / 2, pw, h, photo, frame=True), uv - corner, photo.shape)
        for c, k in enumerate(order, 1):
            ring(panel(fig, c * (pw + gap), y - ph, pw, ph, images[k]), spot, images[k].shape)
        y -= ph + gap
    s = 1.10
    x = width - s - 0.08
    ax = fig.add_axes([x / width, (H - head - s) / H, s / width, s / H])
    ax.plot([0, 100], [0, 100], color="0.5", lw=0.7, ls=(0, (4, 2)))
    for k, at in zip([methods.index(m) for m in ("ebs_tuned", "hesfm", "s_bki_tuned") if m in methods], (31, 19, 7)):       # from the upper to the lower curve
        ax.plot(*facts["curves"][methods[k]], "o-", ms=2, lw=1.1, color=COLORS[methods[k]])
        ax.text(96, at, TITLES[methods[k]], color=COLORS[methods[k]], fontsize=7.5, ha="right", va="center")
    ax.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 50, 100], yticks=[0, 50, 100])
    ax.set_xlabel("confidence (%)", fontsize=7.5, labelpad=1)
    ax.set_ylabel("correct labels (%)", fontsize=7.5, labelpad=-4)
    ax.tick_params(labelsize=7, length=2, width=0.5, pad=1.5)
    for q in ax.spines.values():
        q.set_linewidth(0.5)
    y = H - head - s - 0.48                                                          # the key of the colors, below the curves
    for k, (name, color) in enumerate((("correct label", RIGHT), ("wrong label", WRONG))):
        ramp = 1 - np.linspace(0, 1, 64)[None, :, None] * (1 - np.array(color))
        panel(fig, x + 0.30, y - 0.14 * k, s - 0.30, 0.09, np.rint(255 * ramp).astype(np.uint8))
        fig.text((x + 0.26) / width, (y - 0.14 * k + 0.04) / H, name, ha="right", va="center", fontsize=7.5)
    for at, t in ((0.30, "0"), (0.15 + s / 2, "confidence"), (s, "1")):
        fig.text((x + at) / width, (y - 0.24) / H, t, ha="center", va="center", fontsize=7)
    panel(fig, x + 0.30, y - 0.43, 0.14, 0.09, np.full((8, 8, 3), np.rint(255 * np.array(UNKNOWN)), np.uint8))
    fig.text((x + 0.26) / width, (y - 0.39) / H, "unknown", ha="right", va="center", fontsize=7.5)
    save(fig, a.out, facts, a.json)


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--runs", default=RUNS)
    p.add_argument("--curve", default="scannet", help="dataset of the curves")
    args = p.parse_args()
    if args.command == "rank":
        rank(args, args.methods.split(","), squared_error, known=True, relative=True)
    else:
        draw(args, args.methods.split(","))
