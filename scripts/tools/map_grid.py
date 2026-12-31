#!/usr/bin/env python3
"""Qualitative comparison of the maps of a place, all in the same oblique view.

    map_grid.py rank rellis/00000 rellis/00002@stride100 scannet/scene0217_00 ...
    map_grid.py draw rellis/00004:-150.2:-73.0:38@stride100 ... --labels "every 100th frame",... --out paper/figures/qualitative/maps.pdf

A place is a rectangle around x:y whose long side points along the drive, at the angle azimuth. Two more numbers change its
length and its depth. `@stride100` takes the maps from the folder stride100 below --maps.

Every place has two lines. The upper one shows a photo, the reference and the labels of the maps, where a voxel that a map does
not know is left out. The lower one compares every map with the reference, correct labels in blue, wrong ones in red and unknown
voxels in gray. The paler a color, the less sure the map is of its label. The number is the share of correct labels. The box marks
the part that the zoom enlarges, where the first method has the largest lead over the best of the others in correct labels.

`rank` moves the rectangle along each drive (or over each room) and lists the places by the margin of the first method over the
best of the others in mean IoU, over the classes that cover at least one percent of the place. An unknown voxel counts as wrong.
"""
import argparse
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import ACCENT, COLUMNS, MAPS, TITLES, aerial, crop, open_scene, orbit, transform       # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
# per dataset: length and depth of a place, step of the ranking, height shown above the ground [m], angle of the view
PLACE = {"rellis": (30.0, 15.0, 2.0, 4.0, 52.0), "kitti360": (44.0, 26.0, 3.0, 5.0, 52.0), "scannet": (6.0, 5.0, 0.5, 1.9, 62.0)}
RIGHT, WRONG, UNKNOWN = (0.13, 0.40, 0.67), (0.80, 0.07, 0.10), (0.90, 0.90, 0.90)
ZOOM = (0.28, 0.5, 0.54)                                                # width of the enlarged part and of its zoom, as shares of a map, and between them height to width of the part


def split(name):
    """dataset/sequence[:x:y:azimuth[:length:depth]][@folder]"""
    name, _, folder = name.partition("@")
    name, *numbers = name.split(":")
    return name, [float(v) for v in numbers], folder


def extent(scene, place):
    """Length and depth of a place."""
    return tuple(place[3:]) or PLACE[scene.dataset][:2]


def inside(xyz, x, y, azim, length, depth):
    """Which points lie in the place."""
    c, s = np.cos(np.radians(azim)), np.sin(np.radians(azim))
    d = xyz[:, :2] - [x, y]
    return (np.abs(d @ [c, s]) < length / 2) & (np.abs(d @ [-s, c]) < depth / 2)


def load(name, methods, maps, place=None):
    """The surface in an upright frame, its reference, and for every method its label there (-1 for unknown) and the
    probability of the label. With a place only what the figure shows of it."""
    scene = open_scene(name)
    xyz, truth = scene.surface()
    up = transform(scene.upright, xyz)
    if place:
        keep = inside(up, *place[:3], *extent(scene, place))
        keep &= up[:, 2] < np.percentile(up[keep, 2], 5) + PLACE[scene.dataset][3]
        xyz, up, truth = xyz[keep], up[keep], truth[keep]
    labels, sure = [], []
    for m in methods:
        cells = scene.map(m, maps)
        at = scene.answer(cells, xyz)
        labels.append(np.where(at >= 0, cells[at, 3], -1).astype(int))
        sure.append(np.where(at >= 0, cells[at, COLUMNS.index("conf")], 0.0))
    return scene, up, truth, labels, sure


def places(scene, xyz, length, depth):
    """Candidates: every few meters of the drive, or a grid over a room."""
    step = PLACE[scene.dataset][2]
    if scene.dataset == "scannet":
        lo, hi = np.percentile(xyz[:, :2], 1, axis=0), np.percentile(xyz[:, :2], 99, axis=0)
        axes = [np.arange(a + v / 2, max(b - v / 2, a + v / 2) + step, step) for a, b, v in zip(lo, hi, (length, depth))]
        return [(x, y, 0.0) for x in axes[0] for y in axes[1]]
    drive = np.array([scene.pose(i)[:2, 3] for i in scene.frames])
    way = np.r_[0, np.linalg.norm(np.diff(drive, axis=0), axis=1).cumsum()]
    out = []
    for at in np.arange(length / 2, way[-1] - length / 2, step):
        a, b, c = (np.array([np.interp(at + q, way, drive[:, k]) for k in (0, 1)]) for q in (-length / 3, 0, length / 3))
        angle = np.degrees(np.arctan2(*(c - a)[::-1]))
        out.append((*b, (angle + 90) % 180 - 90))                       # the drive runs to the right or to the left
    return out


def mean_iou(truth, labels, sure, classes):
    """Per map the mean IoU over these classes, in percent."""
    out = []
    for q in labels:
        hit = np.bincount(truth[q == truth], minlength=len(classes))
        union = np.bincount(truth, minlength=len(classes)) + np.bincount(q[q >= 0], minlength=len(classes)) - hit
        out.append(100 * (hit / np.maximum(union, 1))[classes].mean())
    return out


def rank(a, methods, score=mean_iou, known=False, relative=False):
    """List the places by the lead of the first method in a score, with `relative` in percent of the best of the others. With
    `known`, over the voxels that every map knows."""
    everything = []
    for name in a.names:
        name, _, folder = split(name)
        scene, xyz, truth, labels, sure = load(name, methods, os.path.join(a.maps, folder))
        some = np.random.default_rng(0).random(len(xyz)) < min(1.0, 2e6 / len(xyz))      # a part of the voxels ranks as well as all
        if known:
            some &= np.logical_and.reduce([q >= 0 for q in labels])
        xyz, truth, labels, sure = xyz[some], truth[some], [q[some] for q in labels], [p[some] for p in sure]
        length, depth = (float(v) for v in a.size.split(":")) if a.size else PLACE[scene.dataset][:2]
        tree, found = cKDTree(xyz[:, :2]), []
        for place in places(scene, xyz, length, depth):
            i = np.array(tree.query_ball_point(place[:2], np.hypot(length, depth) / 2), dtype=int)
            i = i[inside(xyz[i], *place, length, depth)] if len(i) else i
            if len(i):
                i = i[xyz[i, 2] < np.percentile(xyz[i, 2], 5) + PLACE[scene.dataset][3]]          # as in load, what a figure would show
                classes = np.bincount(truth[i], minlength=len(scene.names)) > 0.01 * len(i)
                q = score(truth[i], [q[i] for q in labels], [p[i] for p in sure], classes)
                found.append(((q[0] - max(q[1:])) * (100 / abs(max(q[1:])) if relative else 1), place, q, classes.sum(), len(i)))
        full = np.percentile([f[4] for f in found], 90)
        found = sorted((f for f in found if f[3] >= a.classes and f[4] > a.filled * full), reverse=True)
        tag = name + ("@" + folder if folder else "")
        if not found:
            print(f"{tag}: no place with {a.classes} classes")
            continue
        margin = np.array([f[0] for f in found])
        everything.append(margin)
        print(f"{tag}: {len(found)} places, first in {100 * (margin > 0).mean():.0f} %, median margin {np.median(margin):+.1f}")
        listed = []
        for gain, place, q, n, _ in found:
            if len(listed) < a.top and all(np.hypot(place[0] - p[0], place[1] - p[1]) > length / 2 for p in listed):
                listed.append(place)
                print(f"   {name}:{place[0]:.1f}:{place[1]:.1f}:{place[2]:.0f}{':' * bool(a.size)}{a.size or ''}{'@' * bool(folder)}{folder}"
                      f"  margin {gain:+5.1f}  {n} classes  " + "  ".join(f"{m} {v:.1f}" for m, v in zip(methods, q)), flush=True)
    if everything:
        m = np.concatenate(everything)
        print(f"all: {len(m)} places, first in {100 * (m > 0).mean():.0f} %, median margin {np.median(m):+.1f}")


def photo_of(scene, xyz, used=()):
    """The sharpest photo among those that show almost as much of the place as the best one, but none next to a photo in use."""
    world = transform(np.linalg.inv(scene.upright), xyz[np.random.default_rng(0).permutation(len(xyz))[:4000]])
    seen = {}
    for i in scene.frames[::3]:
        eye = scene.pose(i)[:3, 3]
        if np.linalg.norm(eye - world.mean(0)) < scene.reach / 2 and all(np.linalg.norm(eye - scene.pose(k)[:3, 3]) > 6 for k in used):
            _, uv, depth = scene.project(i, world)
            seen[i] = (depth < 0.6 * scene.reach).sum()
    good = [i for i in seen if seen[i] >= 0.8 * max(seen.values())]
    return max(good, key=lambda i: cv2.Laplacian(cv2.cvtColor(scene.photo(i), cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def verdict(label, truth, sure):
    """Blue where a label is right and red where it is wrong, the paler the less the map is sure of it. Gray where it knows none."""
    full = np.where((label == truth)[:, None], RIGHT, WRONG)
    return np.where((label < 0)[:, None], UNKNOWN, 1 - sure[:, None] * (1 - full))


def pictures(scene, xyz, truth, place, paints, size=(1500, 1000), fine=2):
    """The place in one oblique view per paint, cut to what they show. A paint is the color of every voxel, the voxels to
    draw (None for all) and the depth of the shade."""
    x, y, azim = place[:3]
    tall, elev = PLACE[scene.dataset][3:]
    ground = np.percentile(xyz[:, 2], 5)

    def look(azim, color, have=None, depth=1.0):
        have = np.arange(len(xyz)) if have is None else np.flatnonzero(have)
        camera = orbit((x, y, ground + 0.12 * tall), 2.0 * extent(scene, place)[0], azim, elev, view_angle=26.0)
        at, shade = aerial(xyz[have], camera, tuple(fine * v for v in size), scene.voxel)
        rgb = np.ones(at.shape + (3,))
        rgb[at >= 0] = np.asarray(color)[have[at[at >= 0]]] * (1 - depth + depth * shade[at >= 0, None])
        return cv2.resize(np.rint(255 * rgb).astype(np.uint8), size, interpolation=cv2.INTER_AREA), have[at[at >= 0]]
    low = xyz[:, 2] < ground + 0.15 * tall                              # look from the side that hides the least of the ground, a room has four sides
    sides = [azim + turn for turn in range(0, 360, 90 if scene.dataset == "scannet" else 180)]
    azim = max(sides, key=lambda v: low[look(v, scene.colors[truth])[1]].sum())
    images = [look(azim, *paint)[0] for paint in paints]
    ink = np.logical_or.reduce([(im < 250).any(2) for im in images])
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return [im[max(rows[0] - 4, 0):rows[-1] + 5, max(cols[0] - 4, 0):cols[-1] + 5] for im in images]


def panel(fig, x, y, w, h, image, frame=False, width=720):
    """An image in a rectangle [inches from the lower left corner]. A photo gets a frame inside this rectangle and loses what does not fit."""
    (W, H), e = fig.get_size_inches(), 0.003 * frame
    if frame:
        image, _ = crop(image, w / h, y=0.6)
    if image.shape[1] > width:
        image = cv2.resize(image, (width, int(round(width * image.shape[0] / image.shape[1]))), interpolation=cv2.INTER_AREA)
    ax = fig.add_axes([(x + e) / W, (y + e) / H, (w - 2 * e) / W, (h - 2 * e) / H])
    ax.imshow(image, interpolation="none", aspect="auto")
    ax.set(xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set(visible=frame, linewidth=0.4)
    return ax


def key(fig, x, y, colors, names, ncol=None, loc="center"):
    """Color patches with their names, around or beside a point [inches from the lower left corner]."""
    W, H = fig.get_size_inches()
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec="0.3", lw=0.3) for c in colors], names, loc=loc, bbox_to_anchor=(x / W, y / H),
               ncol=ncol or len(names), frameon=False, fontsize=7.5, handlelength=0.9, handleheight=0.9, columnspacing=1.0,
               handletextpad=0.3, borderpad=0, borderaxespad=0)


def zoomed(hits):
    """The box (column, row, width, height) in which the first map has the largest lead over the best of the others, from the share of
    correct labels at every pixel, one channel per map."""
    w = int(ZOOM[0] * hits.shape[1])
    h = int(ZOOM[1] * w)
    S = np.pad(hits.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    hits = S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w]
    row, col = np.unravel_index(int(np.argmax(hits[..., 0] - hits[..., 1:].max(-1))), hits.shape[:2])
    return int(col), int(row), w, h


def corner_for(ink, box, above):
    """The upper corner in which the zoom hides the least of the place and not the box, as the share of the width at which it starts. The
    zoom rises above the map by this share of the height of the map."""
    w = int(ZOOM[2] * ink.shape[1])
    h = int(w * box[3] / box[2] - above * ink.shape[0])
    hides = {u: ink[:h, u:u + w].mean() + (box[1] < h and u < box[0] + box[2] and box[0] < u + w) for u in (0, ink.shape[1] - w)}
    return min(hides, key=hides.get) / ink.shape[1]


def draw(a, methods):
    used, rows, facts = {}, [], {}
    for name in a.names:
        whole, (name, place, folder) = name, split(name)
        scene, xyz, truth, labels, sure = load(name, methods, os.path.join(a.maps, folder), place)
        frame = photo_of(scene, xyz, used.setdefault(name, []))
        used[name].append(frame)
        right, blank = np.stack([q == truth for q in labels], 1), np.stack([q < 0 for q in labels], 1)
        paints = [(scene.colors[truth],)] + [(scene.colors[np.maximum(q, 0)], q >= 0) for q in labels]
        *images, hits, holes = pictures(scene, xyz, truth, place, paints + [(verdict(q, truth, p), None, 0.5) for q, p in zip(labels, sure)] + [(1.0 - v, None, 0.0) for v in (right, blank)])
        box = zoomed(1 - hits / 255.0)
        share = 100 * right.mean(0)
        cut = slice(box[1], box[1] + box[3]), slice(box[0], box[0] + box[2])
        inside = [100 * (1 - v[cut] / 255.0).sum((0, 1)) / (images[0][cut] < 250).any(2).sum() for v in (hits, holes)]
        facts[whole] = dict(photo=int(frame), voxels=len(xyz), maps={m: dict(right=float(share[k]), unknown=100 * float(blank[:, k].mean())) for k, m in enumerate(methods)},
                            zoom=dict(box=box, maps={m: dict(right=float(inside[0][k]), unknown=float(inside[1][k])) for k, m in enumerate(methods)}))
        rows.append((scene, scene.photo(frame), images, box, share, [k for k in range(len(scene.names)) if max((q == k).mean() for q in [truth] + labels) > 0.004]))
    order = [methods.index(m) for m in methods[1:] + methods[:1]]       # ours last
    gap, width, head, line = 0.05, 7.16, 0.17, 0.153                    # inches, the last one from line to line of the keys
    left = 0.14 if a.labels else 0.0                                    # room for the name of a place
    pw = (width - left - gap * (1 + len(order))) / (2 + len(order))
    heights = [pw * r[2][0].shape[0] / r[2][0].shape[1] for r in rows]
    space, rise = 0.10, 0.14                                            # above the lower line for the shares and between two places, above the upper line for the zoom
    fig = plt.figure(figsize=(width, head + sum(2 * (h + gap + space) + rise for h in heights) - space - gap))
    H = y = fig.get_figheight()
    y -= head
    for c, t in enumerate(["photo", "reference"] + [TITLES[methods[k]] for k in order]):
        fig.text((left + c * (pw + gap) + pw / 2) / width, 1 - 0.55 * head / H, t, ha="center", va="center", fontsize=8.5,
                 color=ACCENT if c == 1 + len(order) else "k")
    for (scene, photo, images, box, share, shown), ph, tag in zip(rows, heights, (a.labels or "").split(",") + [""] * len(rows)):
        up, low = y - rise - ph, y - rise - 2 * ph - gap - space        # the two lines start here
        fig.text(0.5 * left / width, (y + low) / 2 / H, tag, rotation=90, ha="center", va="center", fontsize=7.5)
        panel(fig, left, up, pw, ph + rise, photo, frame=True)
        start, part = corner_for((images[0] < 250).any(2), box, rise / ph), [v / images[0].shape[1] for v in box]
        for c, k in enumerate([0] + [1 + k for k in order], 1):
            x = left + c * (pw + gap)
            lines = [(up, images[k])] + ([(low, images[k + len(methods)])] if k else [])
            for at, image in lines:
                ax = panel(fig, x, at, pw, ph, image)
                n = ax.get_xlim()[1] - ax.get_xlim()[0]
                ax.add_patch(plt.Rectangle([v * n - 0.5 for v in part[:2]], part[2] * n, part[3] * n, fill=False, ec="k", lw=0.7))
            enlarged = images[k][box[1]:box[1] + box[3], box[0]:box[0] + box[2]]
            zw, zh = ZOOM[2] * pw, ZOOM[2] * pw * box[3] / box[2]
            for s in panel(fig, x + min(start * pw, pw - zw - 0.005), y - zh, zw, zh, enlarged).spines.values():      # its line stays inside the figure
                s.set(visible=True, linewidth=0.7)
            if k:
                fig.text(x / width, (low + ph + 0.02) / H, f"{share[k - 1]:.0f} % correct", ha="left", va="center", fontsize=8)
        middle = low + ph / 2                                           # the keys fill the two free places of the lower line
        key(fig, left + pw / 2, middle, scene.colors[shown], [scene.names[k] for k in shown], ncol=2)
        fig.text((left + 1.5 * pw + gap) / width, (middle + 1.5 * line) / H, "compared with the reference", ha="center", va="center", fontsize=7.5)
        key(fig, left + 1.5 * pw + gap, middle - 0.5 * line, [RIGHT, WRONG, UNKNOWN], ["correct label", "wrong label", "unknown"], ncol=1)
        y = low - gap - space
    save(fig, a.out, facts, a.json)


def save(fig, out, facts, path):
    """The figure as PDF and PNG, and what it shows in numbers."""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=450)
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
    print(json.dumps(facts, indent=1), "\n->", out)
    if path:
        with open(path, "w") as fh:
            json.dump(facts, fh, indent=1)


def options(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rank", "draw"])
    p.add_argument("names", nargs="+", help="dataset/sequence[@folder], for draw with the place :x:y:azimuth[:length:depth]")
    p.add_argument("--methods", default="hesfm,s_bki_tuned,ebs_tuned", help="ours first")
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--size", help="length:depth of the places of the ranking")
    p.add_argument("--classes", type=int, default=4, help="fewest classes of a place in the ranking")
    p.add_argument("--filled", type=float, default=0.5, help="fewest voxels of a place, relative to a full one")
    p.add_argument("--top", type=int, default=4, help="places listed per sequence")
    p.add_argument("--labels", help="names of the places, separated by commas")
    p.add_argument("--out", help="PDF of the figure, a PNG is written beside it")
    p.add_argument("--json", help="file for the numbers behind the figure")
    return p


if __name__ == "__main__":
    args = options(__doc__).parse_args()
    {"rank": rank, "draw": draw}[args.command](args, args.methods.split(","))
