#!/usr/bin/env python3
"""Does the doubt of a map find its wrong labels, and its risk the hazards? One place from above, and a whole dataset in two curves.

    risk_figure.py rank rellis/00000 rellis/00001 rellis/00002 rellis/00003 rellis/00004
    risk_figure.py draw rellis/00001:-67.65:-24.25 --out paper/figures/qualitative/risk.pdf --json place.json

A place is a rectangle with its lower left corner at x:y. For every map the figure shows the doubt, 1 minus the probability of the label,
and below it the wrong labels. They are pale where they lie in the most doubtful fifth of the map there, and red where the map does not
doubt them. The number is the share that is doubted. The risk of the first map is drawn from above and into the photo, and dashed lines
bound what the photo shows. The curves are averages over the recordings of the dataset: the accuracy that remains when the most doubtful
places are left out, and the hazards found against false alarms.

`rank` moves the rectangle over each sequence and lists the places by the margin of the first map over the best of the others in the
share of its wrong labels that it doubts. It takes places that are seen almost everywhere and show enough classes and wrong labels.
"""
import argparse
import collections
import glob
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke

from map_grid import save                                                           # sets the fonts too
from scenes import ACCENT, COLUMNS, MAPS, TITLES, Splat, crop, lighter, open_scene
from frame_format import read_frame                                                 # scenes.py finds it

plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
COLORS = {"s_bki_tuned": "#0072B2", "ebs_tuned": "#009E73", "hesfm": ACCENT}
MISSED, FOUND, CORRECT = (0.80, 0.07, 0.10), (0.97, 0.70, 0.66), (0.90, 0.90, 0.90)
PIXEL, HIGH, BUDGET = 0.2, 2.5, 0.2                    # side of a pixel, highest surface shown above the ground [m], share of a place that is doubted


class Above:
    """A sequence from above: per pixel the highest voxel that every map knows and that is at most HIGH above the lowest one."""

    def __init__(self, name, methods, maps):
        self.scene = open_scene(name)
        self.xyz, truth = self.scene.surface()
        cells = [self.scene.map(m, maps) for m in methods]
        at = [self.scene.answer(c, self.xyz) for c in cells]
        self.low = self.xyz[:, :2].min(0)
        i = np.floor((self.xyz[:, :2] - self.low) / PIXEL + 1e-3).astype(int)
        w, h = i.max(0) + 1
        code, ground = i[:, 1] * w + i[:, 0], np.full(w * h, np.inf)
        ok = np.flatnonzero(np.logical_and.reduce([a >= 0 for a in at]))
        np.minimum.at(ground, code[ok], self.xyz[ok, 2])
        ok = ok[self.xyz[ok, 2] < ground[code[ok]] + HIGH]
        ok = ok[np.argsort(self.xyz[ok, 2], kind="stable")]
        top = np.full(w * h, -1)
        top[code[ok]] = ok                                                          # the highest one is written last
        self.top = top.reshape(h, w)
        self.known = self.top >= 0
        view = lambda c, a, name: c[a, COLUMNS.index(name)][np.maximum(self.top, 0)]
        self.truth = np.where(self.known, truth[np.maximum(self.top, 0)], -1).astype(int)
        self.label = [view(c, a, "label").astype(int) for c, a in zip(cells, at)]
        self.doubt = [1 - view(c, a, "conf") for c, a in zip(cells, at)]
        self.risk = [view(c, a, "nav_cost") / 100 for c, a in zip(cells, at)]
        self.cells, self.at = cells, at

    def cut(self, corner, size):
        """The pixels of a place."""
        x, y = np.rint((np.asarray(corner) - self.low) / PIXEL).astype(int)
        w, h = (int(round(v / PIXEL)) for v in size)
        return slice(max(y, 0), y + h), slice(max(x, 0), x + w)

    def found(self, cut):
        """Per map the wrong labels of a place, which of them lie in the most doubtful fifth of its known pixels, and their share."""
        known, out = self.known[cut], []
        for label, doubt in zip(self.label, self.doubt):
            wrong, d = known & (label[cut] != self.truth[cut]), doubt[cut]
            asked = known & (d >= np.sort(d[known])[int((1 - BUDGET) * known.sum())])
            out.append((wrong, asked, (wrong & asked).sum() / max(wrong.sum(), 1)))
        return out


def rank(a, methods):
    everything = []
    for name in a.names:
        view, places = Above(name, methods, a.maps), []
        w, h, step = (int(round(v / PIXEL)) for v in (*a.size, 2.0))
        S = np.pad(view.known.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        full = (S[h:, w:] - S[:-h, w:] - S[h:, :-w] + S[:-h, :-w])[::step, ::step] / (w * h)
        for r, c in np.argwhere(full > a.filled):
            cut = slice(r * step, r * step + h), slice(c * step, c * step + w)
            known, found = view.known[cut], view.found(cut)
            classes = int((np.bincount(view.truth[cut][known]) > 0.02 * known.sum()).sum())
            wrong = [100 * f[0].sum() / known.sum() for f in found]
            if classes >= a.classes and 5 < wrong[0] < 25:
                q = [100 * f[2] for f in found]
                places.append((q[0] - max(q[1:]), tuple(view.low + step * PIXEL * np.array([c, r])), q, wrong, classes))
        if not places:
            print(f"{name}: no place")
            continue
        margin, listed = np.array([e[0] for e in places]), []
        everything.append(margin)
        print(f"{name}: {len(margin)} places, first in {100 * (margin > 0).mean():.0f} %, median margin {np.median(margin):+.1f}")
        for gain, corner, q, wrong, classes in sorted(places, reverse=True):
            if len(listed) < a.top and all(np.hypot(corner[0] - c[0], corner[1] - c[1]) > 0.7 * a.size[0] for c in listed):
                listed.append(corner)
                print(f"   {name}:{corner[0]:.2f}:{corner[1]:.2f}  margin {gain:+5.1f}  {classes} classes  " +
                      "  ".join(f"{m} doubts {v:.0f} % of {e:.0f} % wrong labels" for m, v, e in zip(methods, q, wrong)))
    m = np.concatenate(everything)
    print(f"all: {len(m)} places, first in {100 * (m > 0).mean():.0f} %, median margin {np.median(m):+.1f}")


def photo_of(scene, corner, size):
    """The image whose own scan fills most of the place."""
    n, center, best = np.rint(np.array(size) / PIXEL).astype(int), corner + np.array(size) / 2, (0, None)
    for f in scene.index["frames"]:
        if np.linalg.norm(scene.pose(f["index"])[:2, 3] - center) < 40.0:
            i = np.floor((read_frame(os.path.join(scene.frames_dir, f["file"]))["xyz"][:, :2] - corner) / PIXEL).astype(int)
            i = i[((i >= 0) & (i < n)).all(1)]
            best = max(best, (len(np.unique(i[:, 1] * n[0] + i[:, 0])), f["index"]))
    return best[1], best[0] / n.prod()


def in_photo(scene, i, xyz, rgb, aspect, width=700, strength=0.55):
    """Part of photo i, the same part with the colors of the voxels over its gray values, and the two directions that bound it on the ground."""
    photo, (u, v) = crop(scene.photo(i), aspect)
    K, _, T = scene.camera(i)
    s = width / photo.shape[1]
    size = (width, int(round(s * photo.shape[0])))
    at, _ = Splat(xyz, scene.voxel)([[s * K[0, 0], 0, s * (K[0, 2] - u)], [0, s * K[1, 1], s * (K[1, 2] - v)], [0, 0, 1]], T, size)
    at = at.cpu().numpy()
    small = lighter(cv2.resize(photo, size, interpolation=cv2.INTER_AREA)) / 255.0
    over = np.where((at >= 0)[..., None], strength * rgb[np.maximum(at, 0)] + (1 - strength) * small.mean(2, keepdims=True), small)
    sides = [T[:3, :3].T @ np.linalg.solve(K, [c, K[1, 2], 1.0]) for c in (u, u + photo.shape[1])]
    return small, over, [d[:2] / np.linalg.norm(d[:2]) for d in sides]


def histograms(runs, method, name):
    """(positive, negative) counts per bin of a score, for every recording."""
    docs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(runs, method, "*.json")))]
    return [[np.array(d["aggregate"]["score_histograms"][name][s], float) for s in ("positive", "negative")] for d in docs]


def curves(runs, method):
    """Accuracy over the share of the map that is kept, and false alarms over the share of the hazards that is found, as means over the recordings."""
    share, accuracy, alarms = np.linspace(0, 1, 501), [], []
    for bad, good in histograms(runs, method, "maxprob"):                           # from the lowest doubt up
        kept = (bad + good).cumsum()
        accuracy.append(np.interp(share, kept / kept[-1], good.cumsum() / np.maximum(kept, 1)))
    for hit, false in histograms(runs, method, "hazard"):
        alarms.append(np.interp(share, np.r_[0, hit[::-1].cumsum() / hit.sum()], np.r_[0, false[::-1].cumsum() / false.sum()]))
    return share, np.mean(accuracy, 0), np.mean(alarms, 0)


def draw(a, methods):
    name, *corner = a.names[0].split(":")
    view, corner = Above(name, methods, a.maps), [float(v) for v in corner]
    cut, scene = view.cut(corner, a.size), view.scene
    corner = view.low + PIXEL * np.array([cut[1].start, cut[0].start])
    known, found = view.known[cut], view.found(cut)
    viridis, danger = plt.get_cmap("viridis"), plt.get_cmap("RdYlGn_r")

    def paint(rgb):
        return np.where(known[..., None], rgb, 1.0)
    order = [methods.index(m) for m in methods[1:] + methods[:1]]                   # ours last
    W, gap, top, foot, edge = 7.16, 0.05, 0.16, 0.20, 0.005                         # inches, the last one keeps the first frame inside the figure
    side, axis, right = 1.30, 0.36, 0.95                                            # width of a photo, of the labels of a curve and of the curve
    pw = (W - side - axis - right - 0.08 - 4 * gap) / (1 + len(order))
    ph = pw * a.size[1] / a.size[0]
    H = 2 * (ph + top) + foot
    frame, share = photo_of(scene, corner, a.size)
    answered = view.at[0] >= 0
    photo, over, sides = in_photo(scene, frame, view.xyz[answered], danger(view.cells[0][view.at[0][answered], COLUMNS.index("nav_cost")] / 100)[:, :3], (side - edge) / ph)
    eye = scene.pose(frame)[:2, 3]
    fig = plt.figure(figsize=(W, H))

    def panel(r, c, title, image):
        px, w = (edge, side - edge) if c == 0 else (side + gap + (c - 1) * (pw + gap), pw)
        ax = fig.add_axes([px / W, 1 - (r * (ph + top) + top + ph) / H, w / W, ph / H])
        ax.imshow(image, interpolation="none" if c == 0 else "nearest", aspect="auto", origin="upper" if c == 0 else "lower",
                  extent=None if c == 0 else (corner[0], corner[0] + a.size[0], corner[1], corner[1] + a.size[1]))
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, fontsize=8, pad=2.5, color=ACCENT if TITLES[methods[0]] in title else "k")
        return ax
    panel(0, 0, "photo", photo)
    panel(1, 0, "risk in the photo", over)
    for r, title, image in ((0, "reference", scene.colors[view.truth[cut]]), (1, "risk, " + TITLES[methods[0]], danger(view.risk[0][cut])[..., :3])):
        ax = panel(r, 1, title, paint(image))
        for d in sides:                                                             # what the photo shows
            ax.plot(*np.stack([eye, eye + 60 * d], 1), color="k", lw=0.8, ls=(0, (3, 1.5)), path_effects=[withStroke(linewidth=1.8, foreground="w")])
        ax.set(xlim=(corner[0], corner[0] + a.size[0]), ylim=(corner[1], corner[1] + a.size[1]))
    for c, k in enumerate(order, 2):
        wrong, asked, part = found[k]
        panel(0, c, "doubt, " + TITLES[methods[k]], paint(viridis(view.doubt[k][cut])[..., :3]))
        image = np.where(wrong[..., None], np.where(asked[..., None], FOUND, MISSED), CORRECT)
        ax = panel(1, c, "wrong labels, " + TITLES[methods[k]], paint(image))
        ax.text(0.03, 0.04, f"{100 * part:.0f} % doubted", transform=ax.transAxes, fontsize=7.5, ha="left", va="bottom",
                path_effects=[withStroke(linewidth=2.2, foreground="w")])

    level = 0.5 * foot / H                                                          # classes, scales and colors below the pictures
    shown = [k for k in range(len(scene.names)) if max((view.truth[cut][known] == k).mean(), (view.label[0][cut][known] == k).mean()) > 0.004]

    def key(at, colors, names, loc="center left"):
        fig.legend([plt.Rectangle((0, 0), 1, 1, fc=q, ec="0.3", lw=0.3) for q in colors], names, loc=loc, bbox_to_anchor=(at / W, level), ncol=len(names), frameon=False,
                   fontsize=7, handlelength=0.9, handleheight=0.9, columnspacing=0.8, handletextpad=0.3, borderpad=0, borderaxespad=0)

    def scale(at, title, cmap):
        bar = fig.add_axes([at / W, level - 0.0375 / H, 0.24 / W, 0.075 / H])
        bar.imshow(np.linspace(0, 1, 64)[None], cmap=cmap, aspect="auto")
        bar.set(xticks=[], yticks=[])
        fig.text((at - 0.03) / W, level, title + " 0", ha="right", va="center", fontsize=7)
        fig.text((at + 0.27) / W, level, "1", ha="left", va="center", fontsize=7)
    key(edge, scene.colors[shown], [scene.names[k] for k in shown])
    end = side + (1 + len(order)) * (pw + gap)
    scale(side + gap + pw - 0.34, "risk", danger)
    scale(side + 2 * gap + pw + 0.36, "doubt", viridis)
    key(end, [MISSED, FOUND, CORRECT], ["wrong and sure", "wrong but doubted", "correct"], loc="center right")

    x0 = end + axis
    axes = [fig.add_axes([x0 / W, 1 - (k * (ph + top) + top + ph - 0.13) / H, right / W, (ph - 0.13) / H]) for k in range(2)]
    facts = {a.names[0]: dict(photo=int(frame), filled=float(share), maps={}), "curves": {}}
    for k in order:
        m, (part, accuracy, alarms), (wrong, asked, share) = methods[k], curves(a.runs, methods[k]), found[k]
        axes[0].plot(100 * part, 100 * accuracy, color=COLORS[m], lw=1.1, label=TITLES[m])
        axes[1].plot(100 * alarms, 100 * part, color=COLORS[m], lw=1.1)
        mixed = collections.Counter(zip(view.label[k][cut][wrong], view.truth[cut][wrong])).most_common(3)
        facts[a.names[0]]["maps"][m] = dict(wrong=100 * float(wrong.sum() / known.sum()), doubted=100 * float(share),
                                            mixed={f"{scene.names[q]} for {scene.names[t]}": 100 * n / int(wrong.sum()) for (q, t), n in mixed})
        facts["curves"][m] = dict(kept=(100 * part[200::50]).tolist(), accuracy=(100 * accuracy[200::50]).tolist(), found=(100 * part[350:500:25]).tolist(), alarms=(100 * alarms[350:500:25]).tolist())
    axes[0].set(xlim=(40, 100), ylim=(87, 100), xlabel="map kept (%)", ylabel="accuracy (%)")
    axes[1].set(xlim=(0, 30), ylim=(70, 100), xlabel="false alarms (%)", ylabel="hazards found (%)")
    axes[0].legend(frameon=False, fontsize=7, handlelength=1.3, loc="lower left", borderpad=0.1, labelspacing=0.25)
    for ax in axes:
        ax.grid(lw=0.3, color="0.85")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7, pad=1.5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 1.5
    save(fig, a.out, facts, a.json)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rank", "draw"])
    p.add_argument("names", nargs="+", help="dataset/sequence, for draw one with the corner :x:y")
    p.add_argument("--methods", default="hesfm,s_bki_tuned,ebs_tuned", help="ours first")
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--runs", default=os.path.expanduser("~/hesfm_runs/final/rellis"), help="scores of hesfm_benchmark for the curves")
    p.add_argument("--size", type=lambda v: tuple(float(q) for q in v.split(":")), default=(12.0, 8.8), help="width:height of a place [m]")
    p.add_argument("--filled", type=float, default=0.75, help="share of a place that has a surface")
    p.add_argument("--classes", type=int, default=4, help="that cover at least 2 %% of a place each")
    p.add_argument("--top", type=int, default=4, help="places listed per sequence")
    p.add_argument("--out", help="PDF of the figure, a PNG is written beside it")
    p.add_argument("--json", help="file for the numbers behind the figure")
    a = p.parse_args()
    {"rank": rank, "draw": draw}[a.command](a, a.methods.split(","))


if __name__ == "__main__":
    main()
