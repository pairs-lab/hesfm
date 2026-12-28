#!/usr/bin/env python3
"""Does the map know where it is wrong? Doubt and risk of the maps on RELLIS-3D.

Left, one place from above: the label of HESFM, its wrong labels, the doubt of a baseline and of HESFM (1 minus
the probability of the label), and the risk. Right, averaged over the five folds: the accuracy that remains when the
most doubtful places are left out, and the hazards found against false alarms.

    doubt_figure.py --out paper/figures/qualitative/doubt.pdf [--window 00003:x:y]

The place is the window along the drives that shows the most classes. Among those with as many classes, the
doubt of HESFM ranks its wrong labels better than the doubt of the baseline by the largest margin of AUROC there.
The ranking is printed.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import ACCENT, COLUMNS, MAPS, RUNS, TITLES, open_scene                  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
COLORS = {"no_kernel": "0.6", "s_bki": "#0072B2", "s_bki_tuned": "#0072B2", "ebs": "#009E73", "ebs_tuned": "#009E73", "hesfm": ACCENT}
SIZE, PIXEL = (20.0, 14.6), 0.2                                             # of the place and of its picture [m]


def auroc(score, positive):
    """Area under the ROC curve, ties count half."""
    values, back = np.unique(score, return_inverse=True)
    pos = np.bincount(back, weights=positive, minlength=len(values))
    neg = np.bincount(back, weights=~positive, minlength=len(values))
    return float((pos * (neg.cumsum() - neg / 2)).sum() / (pos.sum() * neg.sum()))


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


def histograms(runs, method, name=None):
    """(positive, negative) counts per score bin of every fold. Without a name, of the doubt that finds the wrong
    labels of the method best."""
    if name is None:
        scores = json.load(open(os.path.join(runs, method + ".json")))["scores"]
        name = max(("vacuity", "conflict", "total", "maxprob"), key=lambda k: scores[k]["auroc"])
        print(f"{method}: doubt = {name}, AUROC {scores[name]['auroc']:.3f}")
    docs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(runs, method, "0000?.json")))]
    return [[np.array(d["aggregate"]["score_histograms"][name][s], float) for s in ("positive", "negative")] for d in docs]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--runs", default=os.path.join(RUNS, "rellis"))
    p.add_argument("--baselines", default="s_bki_tuned,ebs_tuned", help="in the curves, and the first one in the maps")
    p.add_argument("--window", default="", help="sequence:x:y of the lower left corner instead of the rule")
    p.add_argument("--seqs", default="00000,00001,00002,00003,00004")
    p.add_argument("--filled", type=float, default=0.75, help="share of the place that has a surface")
    p.add_argument("--classes", type=int, default=4, help="that cover at least 2 % of the place each")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    base = a.baselines.split(",")

    best = []
    for seq in [a.window.split(":")[0]] if a.window else a.seqs.split(","):
        scene = open_scene("rellis/" + seq)
        colors, K = scene.colors, len(scene.names)
        xyz, truth = scene.surface()
        cells = {m: scene.map(m, a.maps) for m in ("hesfm", base[0])}
        at = {m: scene.answer(cells[m], xyz) for m in cells}
        known = (at["hesfm"] >= 0) & (at[base[0]] >= 0)
        wrong = {m: cells[m][at[m], 3].astype(int) != truth for m in at}
        doubt = {m: 1 - cells[m][at[m], COLUMNS.index("conf")] for m in at}
        if a.window:
            corners = [np.array([float(v) for v in a.window.split(":")[1:]])]
        else:                                                               # windows whose ground is seen almost everywhere
            step = 3.0
            ij = np.floor((xyz[known, :2] - xyz[:, :2].min(0)) / PIXEL).astype(int)
            seen = np.zeros(ij.max(0) + 1, bool)
            seen[ij[:, 0], ij[:, 1]] = True
            S = np.pad(seen.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            w, h, n = (int(round(v / PIXEL)) for v in SIZE + (step,))
            full = (S[w:, h:] - S[:-w, h:] - S[w:, :-h] + S[:-w, :-h])[::n, ::n] / (w * h)
            corners = [xyz[:, :2].min(0) + step * np.array(k) for k in np.argwhere(full > a.filled)]
        for c in corners:
            inside = known & (xyz[:, 0] >= c[0]) & (xyz[:, 0] < c[0] + SIZE[0]) & (xyz[:, 1] >= c[1]) & (xyz[:, 1] < c[1] + SIZE[1])
            share = wrong["hesfm"][inside].mean()
            classes = int((np.bincount(truth[inside], minlength=8) > 0.02 * inside.sum()).sum())
            if not a.window and (classes < a.classes or not 0.05 < share < 0.25):
                continue
            some = np.flatnonzero(inside)[::1 if a.window else 5]           # every fifth voxel ranks as well as all
            q = {m: auroc(doubt[m][some], wrong[m][some]) for m in at}
            best.append((q["hesfm"] - q[base[0]], seq, tuple(c), q, share, classes))
        if a.window:
            break
    best.sort(key=lambda b: (-b[5], -b[0]))
    for b in best[:12]:
        print("AUROC margin %+.3f  %s  corner %.1f %.1f  hesfm %.3f baseline %.3f  wrong %.1f %%  %d classes"
              % (b[0], b[1], *b[2], b[3]["hesfm"], b[3][base[0]], 100 * b[4], b[5]))
    if not a.window:
        print(f"{len(best)} windows, HESFM ahead in {100 * np.mean([b[0] > 0 for b in best]):.0f} %")
        a.window = ":".join([best[0][1]] + [f"{v:.1f}" for v in best[0][2]])
        print("draw it with --window", a.window)
        return

    pick = from_above(xyz, known, best[0][2], SIZE)
    empty = pick < 0

    def paint(rgb):
        img = rgb[np.maximum(pick, 0)]
        img[empty] = 1.0
        return img[::-1]
    label = cells["hesfm"][at["hesfm"], 3].astype(int)
    grey = np.array([0.88, 0.88, 0.88])
    viridis, risk = plt.get_cmap("viridis"), plt.get_cmap("RdYlGn_r")
    panels = [("reference", colors[truth]), ("label, HESFM", colors[label]),
              ("wrong labels, HESFM", np.where(wrong["hesfm"][:, None], np.array([0.8, 0.1, 0.1]), grey)),
              ("doubt, " + TITLES[base[0]], viridis(doubt[base[0]])[:, :3]), ("doubt, HESFM", viridis(doubt["hesfm"])[:, :3]),
              ("risk, HESFM", risk(cells["hesfm"][at["hesfm"], 9] / 100)[:, :3])]

    W, gap, top, foot = 7.16, 0.05, 0.16, 0.20
    pw = 1.42
    ph = pw * SIZE[1] / SIZE[0]
    H = 2 * (ph + top) + foot
    fig = plt.figure(figsize=(W, H))
    for k, (title, rgb) in enumerate(panels):
        r, c = divmod(k, 3)
        ax = fig.add_axes([c * (pw + gap) / W, 1 - (r * (ph + top) + top + ph) / H, pw / W, ph / H])
        ax.imshow(paint(rgb), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8, pad=2.5)

    y = 0.035                                                               # classes and scales below the pictures
    shown = [k for k in range(K) if max((truth[inside] == k).mean(), (label[inside] == k).mean()) > 0.002]
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=colors[k], ec="0.3", lw=0.3) for k in shown], [scene.names[k] for k in shown],
               loc="lower left", bbox_to_anchor=(-0.004, -0.012), ncol=len(shown), frameon=False, fontsize=7, handlelength=0.9,
               handleheight=0.9, columnspacing=0.8, handletextpad=0.3, borderpad=0.3)
    for k, (name, cmap) in enumerate((("doubt", viridis), ("risk", risk))):
        x = (2 * (pw + gap) - 0.02 + k * 0.76)
        bar = fig.add_axes([(x + 0.37) / W, (y + 0.015) / H, 0.24 / W, 0.075 / H])
        bar.imshow(np.linspace(0, 1, 64)[None], cmap=cmap, aspect="auto")
        bar.set_xticks([])
        bar.set_yticks([])
        fig.text((x + 0.35) / W, (y + 0.05) / H, name + " 0", ha="right", va="center", fontsize=7)
        fig.text((x + 0.63) / W, (y + 0.05) / H, "1", ha="left", va="center", fontsize=7)

    x0 = 3 * (pw + gap) + 0.33
    cw = (W - x0 - 0.50) / 2
    axes = [fig.add_axes([(x0 + k * (cw + 0.40)) / W, 0.31 / H, cw / W, (H - 0.31 - top) / H]) for k in range(2)]
    share = np.linspace(0, 1, 501)                                          # of the map kept, of the hazards found
    for m in base + ["hesfm"]:
        accuracy, alarms = [], []                                           # one curve per fold, their mean is drawn
        for bad, good in histograms(a.runs, m):
            kept = (bad + good).cumsum()
            accuracy.append(np.interp(share, kept / kept[-1], good.cumsum() / np.maximum(kept, 1)))
        for hit, false in histograms(a.runs, m, "hazard"):
            alarms.append(np.interp(share, np.r_[0, hit[::-1].cumsum() / hit.sum()], np.r_[0, false[::-1].cumsum() / false.sum()]))
        axes[0].plot(100 * share, 100 * np.mean(accuracy, 0), color=COLORS[m], lw=1.1, label=TITLES[m])
        axes[1].plot(100 * np.mean(alarms, 0), 100 * share, color=COLORS[m], lw=1.1)
        print(f"{m}: accuracy of the whole map {100 * np.mean(accuracy, 0)[-1]:.1f}, false alarms at 95 % of the hazards {100 * np.mean(alarms, 0)[475]:.1f}")
    axes[0].set(xlim=(40, 100), ylim=(87, 100), xlabel="map kept (%)", ylabel="accuracy (%)")
    axes[1].set(xlim=(0, 30), ylim=(70, 100), xlabel="false alarms (%)", ylabel="hazards found (%)")
    axes[0].legend(frameon=False, fontsize=7, handlelength=1.3, loc="lower left", borderpad=0.1, labelspacing=0.25)
    for ax in axes:
        ax.grid(lw=0.3, color="0.85")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7, pad=1.5)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 1.5
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=450)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=250)


if __name__ == "__main__":
    main()
