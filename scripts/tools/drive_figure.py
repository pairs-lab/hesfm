#!/usr/bin/env python3
"""Drives in simulation, seen from above: the true ground, and the last map of every robot with its way.

    drive_figure.py Town01_3.npz Town05_7.npz --methods heights,s_bki_tuned,ebs_tuned,hesfm --out driving.pdf

One row per mission, from the files that ../benchmark/drive_eval.py --keep writes. A map shows the risk of every column, white where it
knows nothing. The line is the way of the robot from the first place where it decides on its own.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import ACCENT, TITLES                                                               # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
SIDE = 0.2                                                                                      # column [m]
GROUND = (("sidewalk", (1,), "#F4A6DC"), ("road", (0,), "#8C7A99"), ("lawn", (7,), "#A9DB9A"), ("other ground", (12,), "#E8E0D0"),
          ("obstacle", (), "#4D4D4D"))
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


def draw(files, methods, out, around, labels):
    rows = []
    for file in files:
        d, ends = np.load(file), ends_of(file, methods)
        ways = np.concatenate([d["way"]] + [d["path_" + m] for m in methods])
        pad = int(around / SIDE)
        lo, hi = np.maximum(ways.min(0) - pad, 0), np.minimum(ways.max(0) + pad + 1, d["block"].shape)
        lying = (hi - lo)[0] > (hi - lo)[1]                                                     # a tall part is turned, it lies on its side
        cut = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        turned = (lambda im: np.rot90(im, 1, (0, 1))) if lying else (lambda im: im)
        size = hi - lo

        def at(p, size=size, lo=lo, lying=lying):
            p = np.atleast_2d(p) - lo
            return np.stack([size[1] - 1 - p[:, 1], p[:, 0]], 1) if lying else p
        images = [truth_image(d)] + [risk_image(d["map_" + m][:d["block"].shape[0], :d["block"].shape[1]]) for m in methods]
        rows.append(([turned(im[cut]) for im in images], at(d["way"]), at(d["goal"])[0], {m: at(d["path_" + m]) for m in methods}, ends))
    gap, width, head, key, left = 0.05, 7.16, 0.17, 0.20, 0.14 if labels else 0.0               # inches
    n = 1 + len(methods)
    pw = (width - left - gap * (n - 1)) / n
    heights = [pw * r[0][0].shape[0] / r[0][0].shape[1] for r in rows]
    height = head + sum(heights) + gap * len(rows) + key
    fig = plt.figure(figsize=(width, height))
    for c, t in enumerate(["true ground"] + [NAMES.get(m.partition("@")[0], m) for m in methods]):
        fig.text((left + c * (pw + gap) + pw / 2) / width, 1 - 0.55 * head / height, t, ha="center", va="center", fontsize=8.5,
                 color=ACCENT if t == NAMES["hesfm"] else "k")
    y = height - head
    for (images, way, goal, paths, ends), ph, label in zip(rows, heights, (labels or "").split(",") + [""] * len(rows)):
        y -= ph
        fig.text(0.4 * left / width, (y + ph / 2) / height, label, rotation=90, ha="center", va="center", fontsize=7.5)
        for c, image in enumerate(images):
            ax = fig.add_axes([(left + c * (pw + gap)) / width, y / height, pw / width, ph / height])
            ax.imshow(image, origin="lower", interpolation="nearest")
            line = way if c == 0 else paths[methods[c - 1]]
            ax.plot(line[:, 1], line[:, 0], color="w", lw=2.0, solid_capstyle="round")
            ax.plot(line[:, 1], line[:, 0], color="k", lw=0.9, solid_capstyle="round")
            ax.plot(*line[0][::-1], "o", ms=3.6, mfc="w", mec="k", mew=0.8)
            ax.plot(*goal[::-1], "*", ms=7.0, mfc="#FFD21F", mec="k", mew=0.5)
            if c and ends[methods[c - 1]] != "arrived":
                mark = dict(contact=("X", "#D00000"), stopped=("s", "#1F4FFF"))[ends[methods[c - 1]]]
                ax.plot(*line[-1][::-1], mark[0], ms=5.5, mfc=mark[1], mec="w", mew=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(-0.5, image.shape[1] - 0.5)
            ax.set_ylim(-0.5, image.shape[0] - 0.5)
            for q in ax.spines.values():
                q.set_linewidth(0.4)
        y -= gap
    patches = [plt.Rectangle((0, 0), 1, 1, fc=color, ec="0.3", lw=0.3) for _, _, color in GROUND]
    dots = [plt.Line2D([], [], ls="", marker=m, ms=s, mfc=c, mec=e, mew=0.6) for m, s, c, e in
            (("o", 3.6, "w", "k"), ("*", 7.0, "#FFD21F", "k"), ("X", 5.5, "#D00000", "w"), ("s", 4.5, "#1F4FFF", "w"))]
    fig.legend(patches + dots, [g[0] for g in GROUND] + ["start", "goal", "contact", "stopped"], loc="center left",
               bbox_to_anchor=(left / width, 0.45 * key / height), ncol=len(patches) + 4, frameon=False, fontsize=7.5, handlelength=0.9,
               handleheight=0.9, columnspacing=0.9, handletextpad=0.3, borderpad=0, borderaxespad=0)
    bar = fig.add_axes([(width - 0.98) / width, 0.28 * key / height, 0.62 / width, 0.36 * key / height])
    bar.imshow(np.linspace(0, 1, 128)[None], cmap=RISK, aspect="auto")
    bar.set_xticks([])
    bar.set_yticks([])
    for q in bar.spines.values():
        q.set_linewidth(0.4)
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
    p.add_argument("--out", required=True)
    a = p.parse_args()
    draw(a.files, a.methods.split(","), a.out, a.around, a.labels)


if __name__ == "__main__":
    main()
