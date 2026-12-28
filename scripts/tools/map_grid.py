#!/usr/bin/env python3
"""Qualitative comparison: one place per row, in the same oblique view for the map of every method.

    map_grid.py rank rellis/00000 rellis/00002@stride50 scannet/scene0217_00 ...
    map_grid.py draw rellis/00000:-26:-11:20 rellis/00002:4:-60:85@stride50 ... --out paper/figures/qualitative/maps.pdf

A place is a rectangle around x:y whose long side points along the drive, at the angle azimuth. A row shows
a photo of the place, the reference and the maps, all drawn on the measured surface, as they are scored. A
voxel that a map does not know is left out. The inset enlarges the part where the first method has the
largest lead over the best of the others in right voxels, each weighted by one over the size of its class.
`@stride50` takes the maps from the folder stride50 below --maps.

`rank` moves the rectangle along each drive (or over each room) and lists the places by the margin of the
first method over the best of the others in mean IoU, over the classes that cover at least one percent of
the place. An unknown voxel counts as wrong.
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import ACCENT, MAPS, TITLES, aerial, open_scene, orbit, transform                    # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
# per dataset: length and depth of a place, step of the ranking, height shown above the ground [m], angle of the view
PLACE = {"rellis": (30.0, 15.0, 2.0, 4.0, 52.0), "kitti360": (44.0, 26.0, 3.0, 5.0, 52.0), "scannet": (6.0, 5.0, 0.5, 1.9, 62.0)}


def split(name):
    """dataset/sequence[:x:y:azimuth][@folder]"""
    name, _, folder = name.partition("@")
    name, *numbers = name.split(":")
    return name, [float(v) for v in numbers], folder


def load(name, methods, maps):
    """The surface in an upright frame, its reference, and the label of every method there (-1 for unknown)."""
    scene = open_scene(name)
    xyz, truth = scene.surface()
    labels = []
    for m in methods:
        cells = scene.map(m, maps)
        at = scene.answer(cells, xyz)
        labels.append(np.where(at >= 0, cells[at, 3], -1).astype(int))
    return scene, transform(scene.upright, xyz), truth, labels


def inside(xyz, x, y, azim, length, depth):
    """Which points lie in the place."""
    c, s = np.cos(np.radians(azim)), np.sin(np.radians(azim))
    d = xyz[:, :2] - [x, y]
    return (np.abs(d @ [c, s]) < length / 2) & (np.abs(d @ [-s, c]) < depth / 2)


def places(scene, xyz):
    """Candidates: every few meters of the drive, or a grid over a room."""
    length, depth, step, _, _ = PLACE[scene.dataset]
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


def rank(a, methods):
    everything = []
    for name in a.names:
        name, _, folder = split(name)
        scene, xyz, truth, labels = load(name, methods, os.path.join(a.maps, folder))
        length, depth, step, tall, _ = PLACE[scene.dataset]
        some = np.random.default_rng(0).random(len(xyz)) < min(1.0, 4e5 / len(xyz))      # a part of the voxels ranks as well as all
        xyz, truth, labels, K = xyz[some], truth[some], [q[some] for q in labels], len(scene.names)
        tree, found = cKDTree(xyz[:, :2]), []
        for place in places(scene, xyz):
            i = np.array(tree.query_ball_point(place[:2], np.hypot(length, depth) / 2), dtype=int)
            i = i[inside(xyz[i], *place, length, depth)] if len(i) else i
            if not len(i):
                continue
            want = np.bincount(truth[i], minlength=K)
            classes = np.flatnonzero(want > 0.01 * len(i))
            score = []
            for q in labels:
                hit = np.bincount(truth[i][q[i] == truth[i]], minlength=K)
                said = np.bincount(q[i][q[i] >= 0], minlength=K)
                score.append((hit / np.maximum(want + said - hit, 1))[classes].mean())
            found.append((score[0] - max(score[1:]), place, score, len(classes), len(i)))
        full = np.percentile([f[4] for f in found], 90)
        found = sorted((f for f in found if f[3] >= a.classes and f[4] > a.filled * full), reverse=True)
        tag = name + ("@" + folder if folder else "")
        if not found:
            print(f"{tag}: no place with {a.classes} classes")
            continue
        margin = np.array([f[0] for f in found])
        everything.append(margin)
        print(f"{tag}: {len(found)} places, first in {100 * (margin > 0).mean():.0f} %, median margin {100 * np.median(margin):+.1f}")
        listed = []
        for gain, place, score, n, _ in found:
            if len(listed) < a.top and all(np.hypot(place[0] - q[0], place[1] - q[1]) > length / 2 for q in listed):
                listed.append(place)
                print(f"   {name}:{place[0]:.1f}:{place[1]:.1f}:{place[2]:.0f}{'@' * bool(folder)}{folder}  margin {100 * gain:+5.1f}  {n} classes  " +
                      "  ".join(f"{m} {100 * v:.1f}" for m, v in zip(methods, score)), flush=True)
    if everything:
        m = np.concatenate(everything)
        print(f"all: {len(m)} places, first in {100 * (m > 0).mean():.0f} %, median margin {100 * np.median(m):+.1f}")


def photo_of(scene, xyz, used=()):
    """The photo that shows most of the place, and is not one that the figure already shows."""
    world = transform(np.linalg.inv(scene.upright), xyz[np.random.default_rng(0).permutation(len(xyz))[:4000]])
    best = (0, scene.frames[0])
    for i in scene.frames[::3]:
        eye = scene.pose(i)[:3, 3]
        if np.linalg.norm(eye - world.mean(0)) < scene.reach / 2 and all(np.linalg.norm(eye - scene.pose(k)[:3, 3]) > 6 for k in used):
            _, uv, depth = scene.project(i, world)
            best = max(best, (int((depth < 0.6 * scene.reach).sum()), i))
    return best[1]


def view(a, name, methods, used, size=(1500, 1000)):
    name, (x, y, azim), folder = split(name)
    scene, xyz, truth, labels = load(name, methods, os.path.join(a.maps, folder))
    length, depth, _, tall, elev = PLACE[scene.dataset]
    keep = inside(xyz, x, y, azim, length, depth)
    ground = np.percentile(xyz[keep, 2], 5)
    keep &= xyz[:, 2] < ground + tall
    xyz, truth, labels = xyz[keep], truth[keep], [q[keep] for q in labels]
    frame = photo_of(scene, xyz, used.setdefault(name, []))
    used[name].append(frame)
    print(f"{name}{'@' * bool(folder)}{folder}: {keep.sum()} voxels, photo {frame}, right labels " +
          ", ".join(f"{m} {100 * (q == truth).mean():.1f} %" for m, q in zip(methods, labels)), flush=True)
    fine, center = 2, (x, y, ground + 0.12 * tall)

    def look(azim, label):
        """One map, where a hole shows what lies behind it: its picture and the voxel at each pixel."""
        have = np.flatnonzero(label >= 0)
        camera = orbit(center, 2.0 * length, azim, elev, view_angle=26.0)
        at, shade = aerial(xyz[have], camera, tuple(fine * v for v in size), scene.voxel)
        at = np.where(at >= 0, have[at], -1)
        rgb = np.ones(at.shape + (3,))
        rgb[at >= 0] = scene.colors[label[at[at >= 0]]] * shade[at >= 0, None]
        return cv2.resize(np.rint(255 * rgb).astype(np.uint8), size, interpolation=cv2.INTER_AREA), at[::fine, ::fine]
    low = xyz[:, 2] < ground + 0.15 * tall                              # look from the side that hides less of the ground
    azim = max((azim, azim + 180), key=lambda v: (lambda at: low[at[at >= 0]].sum())(look(v, truth)[1]))
    images = [look(azim, label) for label in [truth] + labels]
    seen = np.logical_or.reduce([at >= 0 for _, at in images])
    rows, cols = np.flatnonzero(seen.any(1)), np.flatnonzero(seen.any(0))
    cut = (slice(max(rows[0] - 4, 0), rows[-1] + 5), slice(max(cols[0] - 4, 0), cols[-1] + 5))
    share = np.bincount(truth, minlength=len(scene.names)) / len(truth)
    weight = np.where(share > 0.01, 1 / np.maximum(share, 1e-9), 0)      # every class counts the same, as in the mean IoU
    right = [((at >= 0) * (label[at] == truth[at]) * weight[truth[at]])[cut] for (_, at), label in zip(images[1:], labels)]
    bw = int(0.2 * right[0].shape[1])
    bh = int(0.5 * bw)

    def windows(q):
        S = np.pad(q.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return S[bh:, bw:] - S[:-bh, bw:] - S[bh:, :-bw] + S[:-bh, :-bw]
    total = [windows(q) for q in right]
    lead = total[0] - np.maximum.reduce(total[1:])
    v, u = np.unravel_index(int(np.argmax(lead)), lead.shape)
    # the key names the classes of the place, and those that fill a part of an inset
    inset = [label[at[cut][v:v + bh, u:u + bw]][at[cut][v:v + bh, u:u + bw] >= 0] for (_, at), label in zip(images, [truth] + labels)]
    shown = sorted({int(k) for k in np.unique(truth) if (truth == k).mean() > 0.004} |
                   {int(k) for q in inset for k in np.unique(q) if (q == k).mean() > 0.02})
    return scene, scene.photo(frame), [im[cut] for im, _ in images], (u, v, bw, bh), shown, seen[cut]


def draw(a, methods):
    used = {}
    rows = [view(a, name, methods, used) for name in a.names]
    tags = (a.labels or "").split(",") + [""] * len(rows)
    order = [0] + [1 + methods.index(m) for m in methods[1:] + methods[:1]]             # ours last
    titles = ["photo", "reference"] + [TITLES.get(m, m) for m in methods[1:] + methods[:1]]
    gap, width, head, key = 0.05, 7.16, 0.17, 0.17                      # inches
    left = 0.14 if a.labels else 0.0                                    # room for the name of a row
    pw = (width - left - gap * (len(titles) - 1)) / len(titles)
    heights = [pw * r[2][0].shape[0] / r[2][0].shape[1] for r in rows]
    last = [k + 1 == len(rows) or rows[k + 1][0].dataset != r[0].dataset for k, r in enumerate(rows)]      # the key follows the dataset
    height = head + sum(heights) + gap * len(rows) + key * sum(last)
    fig = plt.figure(figsize=(width, height))
    y = height - head
    for c, t in enumerate(titles):
        fig.text((left + c * (pw + gap) + pw / 2) / width, 1 - 0.55 * head / height, t, ha="center", va="center", fontsize=8.5,
                 color=ACCENT if c == len(titles) - 1 else "k")
    for (scene, photo, images, box, _, seen), ph, end, tag in zip(rows, heights, last, tags):
        y -= ph
        fig.text(0.4 * left / width, (y + ph / 2) / height, tag, rotation=90, ha="center", va="center", fontsize=7.5)
        ih = min(pw * photo.shape[0] / photo.shape[1], ph)
        cut = int(round(photo.shape[1] * ih / pw))
        photo = photo[int(0.6 * (photo.shape[0] - cut)):][:cut]
        ax = fig.add_axes([left / width, (y + (ph - ih) / 2) / height, pw / width, ih / height])
        ax.imshow(cv2.resize(photo, (700, int(700 * photo.shape[0] / photo.shape[1])), interpolation=cv2.INTER_AREA), interpolation="none")
        ax.set_xticks([])
        ax.set_yticks([])
        for q in ax.spines.values():
            q.set_linewidth(0.4)
        iw = 0.44 * pw                                                  # the inset sits in the corner that hides the least of the place
        ih = iw * box[3] / box[2]
        fw, fh = int(iw / pw * seen.shape[1]), int(ih / ph * seen.shape[0])
        hides = {}
        for right in (0, 1):
            for low in (0, 1):
                x0, y0 = right * (seen.shape[1] - fw), low * (seen.shape[0] - fh)
                over = max(0, min(x0 + fw, box[0] + box[2]) - max(x0, box[0])) * max(0, min(y0 + fh, box[1] + box[3]) - max(y0, box[1]))
                hides[right, low] = seen[y0:y0 + fh, x0:x0 + fw].mean() + 10 * (over > 0)
        right, low = min(hides, key=hides.get)
        for c, k in enumerate(order, 1):
            x = left + c * (pw + gap)
            ax = fig.add_axes([x / width, y / height, pw / width, ph / height])
            ax.imshow(cv2.resize(images[k], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), interpolation="none",
                      extent=(0, seen.shape[1], seen.shape[0], 0))
            ax.add_patch(plt.Rectangle(box[:2], box[2], box[3], fill=False, ec="k", lw=0.6))
            ax.axis("off")
            inset = fig.add_axes([(x + right * (pw - iw)) / width, (y + (1 - low) * (ph - ih)) / height, iw / width, ih / height])
            inset.imshow(images[k][box[1]:box[1] + box[3], box[0]:box[0] + box[2]], interpolation="nearest")
            inset.set_xticks([])
            inset.set_yticks([])
            for q in inset.spines.values():
                q.set_linewidth(0.6)
        y -= gap
        if end:
            shown = sorted({k for r in rows if r[0].dataset == scene.dataset for k in r[4]})
            handles = [plt.Rectangle((0, 0), 1, 1, fc=scene.colors[k], ec="0.3", lw=0.3) for k in shown]
            fig.legend(handles, [scene.names[k] for k in shown], loc="center", bbox_to_anchor=(0.5, (y - key / 2 + 0.01) / height),
                       ncol=len(shown), frameon=False, fontsize=7.5, handlelength=0.9, handleheight=0.9, columnspacing=1.0,
                       handletextpad=0.3, borderpad=0)
            y -= key
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=450)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300)
    print("->", a.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rank", "draw"])
    p.add_argument("names", nargs="+", help="dataset/sequence[@folder], for draw with the place :x:y:azimuth")
    p.add_argument("--methods", default="hesfm,s_bki_tuned,ebs_tuned", help="ours first")
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--classes", type=int, default=4, help="fewest classes of a place in the ranking")
    p.add_argument("--filled", type=float, default=0.5, help="fewest voxels of a place, relative to a full one")
    p.add_argument("--top", type=int, default=4, help="places listed per sequence")
    p.add_argument("--labels", help="names of the rows, separated by commas")
    p.add_argument("--out")
    a = p.parse_args()
    {"rank": rank, "draw": draw}[a.command](a, a.methods.split(","))


if __name__ == "__main__":
    main()
