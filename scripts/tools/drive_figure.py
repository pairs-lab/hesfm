#!/usr/bin/env python3
"""Drives in simulation: what the robot sees, the true ground from above, and the last map of every robot with its way.

    drive_figure.py Town01_3.npz Town05_7.npz --methods heights,s_bki_tuned,ebs_tuned,hesfm --out driving.pdf

One row per mission, from the files that ../benchmark/drive_eval.py --keep writes. A map shows the risk of every column, white where it
knows nothing. The line is the way of the robot from the first place where it decides on its own. The photo is the one that the robot with
HESFM takes after two thirds of its way (--at), and a blue fan on the true ground marks where. Without a file <name>_<mission>_photos.npz the
photos are left out.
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
from matplotlib.patches import Wedge
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import ACCENT, TITLES, crop, lighter                                                # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
SIDE, VIEW = 0.2, 103.7                                                                         # column [m], width of the view of the camera [deg]
GROUND = (("sidewalk", (1,), "#F4A6DC"), ("road", (0,), "#8C7A99"), ("lawn", (7,), "#A9DB9A"), ("other ground", (12,), "#E8E0D0"),
          ("obstacle", (), "#4D4D4D"))
MARKS = dict(contact=("X", "#D00000"), stopped=("s", "#1F4FFF"))
FAN = dict(fc="#35D0E8", ec="k", lw=0.5)
RISK = plt.get_cmap("RdYlGn_r")
NAMES = dict(TITLES, heights="heights only", true_labels="true classes")


def truth_image(d):
    out = np.ones(d["kind"].shape + (3,))
    for _, classes, color in GROUND:
        out[np.isin(d["kind"], classes)] = matplotlib.colors.to_rgb(color)
    out[d["block"]] = matplotlib.colors.to_rgb(GROUND[-1][2])
    return out


def risk_image(layer):
    known = np.isfinite(layer)
    out = np.ones(layer.shape + (3,))
    out[known] = RISK(np.clip(layer[known], 0, 1))[:, :3]
    return out


def ends_of(file, methods):
    """How every drive ended, from the result file next to the maps, <name>.json for <name>_<mission>.npz."""
    name, _, number = os.path.splitext(file)[0].rpartition("_")
    doc = json.load(open(name + ".json"))
    runs = doc["missions"][int(number) - doc.get("first", 0)]["runs"]
    return {m: runs[m]["end"] for m in methods}


def on_the_way(file, d, share, robot="hesfm"):
    """The photo that the robot takes after this share of its way, and its place and heading."""
    file, way, pose = file[:-4] + "_photos.npz", d["path_" + robot], d["pose_" + robot]
    if not os.path.exists(file):
        return None
    driven = np.r_[0, np.cumsum(np.hypot(*np.diff(way, axis=0).T))]
    at = [np.abs(way - p).sum(1).argmin() for p in pose[:, :2]]
    k = int(np.abs(driven[at] - share * driven[-1]).argmin())
    photos = np.load(file)                                                                      # first those on the way to the start
    return cv2.imdecode(photos[f"arr_{len(photos.files) - len(pose) + k}"], 1)[..., ::-1], pose[k]


def part(ways, shape, pad, aspect=0.0):
    """The part of the map around the ways. With an aspect it grows until its sides have this ratio, long to short."""
    lo, hi = np.maximum(ways.min(0) - pad, 0), np.minimum(ways.max(0) + pad + 1, shape)
    long = int((hi - lo)[1] >= (hi - lo)[0])
    size = hi - lo
    want = size.copy()
    if aspect:
        want[1 - long], want[long] = max(size[1 - long], round(size[long] / aspect)), max(size[long], round(size[1 - long] * aspect))
    lo = np.clip(lo - (want - size) // 2, 0, np.maximum(np.array(shape) - want, 0))
    return lo, np.minimum(lo + want, shape)


def draw(files, methods, out, around, labels, share):
    gap, width, head, key, left = 0.05, 7.16, 0.17, 0.20, 0.14 if labels else 0.0               # inches
    data = [np.load(file) for file in files]
    photos = [on_the_way(file, d, share) for file, d in zip(files, data)]
    side = 1.28 if all(photos) else 0.0                                                         # width of a photo
    first = left + side + gap * bool(side)                                                      # where the maps start
    pw = (width - 0.005 - first - gap * len(methods)) / (1 + len(methods))                      # the last frame stays inside the figure
    rows = []
    for file, d in zip(files, data):
        ways, shape, pad = np.concatenate([d["way"]] + [d["path_" + m] for m in methods]), d["block"].shape, int(around / SIDE)
        lo, hi = part(ways, shape, pad)
        ph = pw * min(hi - lo) / max(hi - lo)
        if side:                                                                                # not lower than a photo without its sky
            ph = float(np.clip(ph, 0.35 * side, 0.47 * side))
            lo, hi = part(ways, shape, pad, pw / ph)
        size, cut = hi - lo, (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        lying = size[0] > size[1]                                                               # a tall part is turned, it lies on its side
        images = [truth_image(d)] + [risk_image(d["map_" + m][:shape[0], :shape[1]]) for m in methods]

        def at(p, lo=lo, size=size, lying=lying):
            p = np.atleast_2d(p) - lo
            return np.stack([size[1] - 1 - p[:, 1], p[:, 0]], 1) if lying else p
        rows.append((ph, [np.rot90(im[cut], int(lying)) for im in images], [at(d["way"])] + [at(d["path_" + m]) for m in methods],
                     at(d["goal"])[0], [None] + [ends_of(file, methods)[m] for m in methods], at, -90.0 * lying))
    height = head + sum(r[0] + gap for r in rows) + key
    fig = plt.figure(figsize=(width, height))

    def picture(x, y, w, h):
        ax = fig.add_axes([x / width, y / height, w / width, h / height])
        ax.set_xticks([])
        ax.set_yticks([])
        for q in ax.spines.values():
            q.set_linewidth(0.4)
        return ax
    titles = [NAMES.get(m.partition("@")[0], m) for m in methods]
    for x, t in [(left + side / 2, "photo")] * bool(side) + [(first + c * (pw + gap) + pw / 2, t) for c, t in enumerate(["true ground"] + titles)]:
        fig.text(x / width, 1 - 0.55 * head / height, t, ha="center", va="center", fontsize=8.5, color=ACCENT if t == NAMES["hesfm"] else "k")
    y = height - head
    for (ph, images, ways, goal, ends, at, turned), seen, label in zip(rows, photos, (labels or "").split(",") + [""] * len(rows)):
        y -= ph
        fig.text(0.4 * left / width, (y + ph / 2) / height, label, rotation=90, ha="center", va="center", fontsize=7.5)
        if side:
            photo = lighter(crop(seen[0], side / ph)[0])
            picture(left, y, side, ph).imshow(cv2.resize(photo, (640, int(640 * ph / side)), interpolation=cv2.INTER_AREA), interpolation="none", aspect="auto")
        for c, (image, line, end) in enumerate(zip(images, ways, ends)):
            ax = picture(first + c * (pw + gap), y, pw, ph)
            ax.imshow(image, origin="lower", interpolation="nearest", aspect="auto")
            if side and c == 0:
                (row, col), to = at(seen[1][:2])[0], np.degrees(seen[1][2]) + turned
                ax.add_patch(Wedge((col, row), 6.5 / SIDE, to - VIEW / 2, to + VIEW / 2, **FAN, zorder=1.5))
            ax.plot(line[:, 1], line[:, 0], color="w", lw=2.0, solid_capstyle="round")
            ax.plot(line[:, 1], line[:, 0], color="k", lw=0.9, solid_capstyle="round")
            ax.plot(*goal[::-1], "*", ms=7.0, mfc="#FFD21F", mec="k", mew=0.5)
            if end in MARKS:
                ax.plot(*line[-1][::-1], MARKS[end][0], ms=5.5, mfc=MARKS[end][1], mec="w", mew=0.6)
            ax.plot(*line[0][::-1], "o", ms=3.6, mfc="w", mec="k", mew=0.8)
            ax.set_xlim(-0.5, image.shape[1] - 0.5)
            ax.set_ylim(-0.5, image.shape[0] - 0.5)
        y -= gap
    patches = [plt.Rectangle((0, 0), 1, 1, fc=color, ec="0.3", lw=0.3) for _, _, color in GROUND]
    dots = [plt.Line2D([], [], ls="", marker=m, ms=s, mfc=c, mec=e, mew=0.6) for m, s, c, e in
            (("o", 3.6, "w", "k"), ("*", 7.0, "#FFD21F", "k"), ("X", 5.5, "#D00000", "w"), ("s", 4.5, "#1F4FFF", "w"))]
    names = [g[0] for g in GROUND] + ["start", "goal", "contact", "stopped"]
    if side:
        dots.append(plt.Line2D([], [], ls="", marker=Path.wedge(-VIEW / 2, VIEW / 2), ms=7.5, mfc=FAN["fc"], mec=FAN["ec"], mew=FAN["lw"]))
        names.append("photo")
    fig.legend(patches + dots, names, loc="center left", bbox_to_anchor=(left / width, 0.45 * key / height), ncol=len(names), frameon=False,
               fontsize=7.5, handlelength=0.9, handleheight=0.9, columnspacing=0.9, handletextpad=0.3, borderpad=0, borderaxespad=0)
    bar = picture(width - 0.98, 0.28 * key, 0.62, 0.36 * key)
    bar.imshow(np.linspace(0, 1, 128)[None], cmap=RISK, aspect="auto")
    fig.text((width - 1.02) / width, 0.45 * key / height, "risk 0", ha="right", va="center", fontsize=7.5)
    fig.text((width - 0.33) / width, 0.45 * key / height, "1", ha="left", va="center", fontsize=7.5)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=450)
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300)
    print("->", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--methods", default="heights,s_bki_tuned,ebs_tuned,hesfm", help="ours last")
    p.add_argument("--around", type=float, default=6.0, help="ground shown around the ways [m]")
    p.add_argument("--labels", help="names of the rows, separated by commas")
    p.add_argument("--at", type=float, default=2 / 3, help="where the photo is taken, as a share of the way")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    draw(a.files, a.methods.split(","), a.out, a.around, a.labels, a.at)


if __name__ == "__main__":
    main()
