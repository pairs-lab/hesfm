#!/usr/bin/env python3
"""mIoU and unknown share of the maps when only every n-th frame of RELLIS-3D is inserted.

    sparsity_curve.py --out paper/figures/results/sparsity.pdf

Reads the merged results that scripts/benchmark/reproduce.sh writes with STRIDE=10, 20, 50 and 100.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 7.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2})
METHODS = (("no_kernel", "no kernel", "0.6", "s", "-"), ("s_bki", "S-BKI", "#0072B2", "v", "-"),
           ("s_bki_tuned", "S-BKI, tuned", "#0072B2", "^", "--"), ("ebs", "EBS", "#009E73", "D", "-"),
           ("ebs_tuned", "EBS, tuned", "#009E73", "s", "--"),
           ("hesfm", "HESFM", "#D55E00", "o", "-"))
STRIDES = (100, 50, 20, 10, 5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=os.path.expanduser("~/hesfm_runs/paper/rellis"))
    p.add_argument("--out", required=True)
    a = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.68))
    for key, name, color, marker, dash in METHODS:
        docs = [json.load(open(os.path.join(a.runs, "" if s == 5 else f"stride{s}", key + ".json"))) for s in STRIDES]
        curves = [100 * d["miou"] for d in docs], [100 * d["scores"]["unobserved"] for d in docs]
        print(f"{key:12s} mIoU " + " ".join(f"{v:5.1f}" for v in curves[0]) + "   unknown " + " ".join(f"{v:5.1f}" for v in curves[1]))
        for ax, v in zip(axes, curves):
            ax.plot(range(len(STRIDES)), v, dash, color=color, marker=marker, ms=3.4 if key == "hesfm" else 2.8, lw=1.3 if key == "hesfm" else 0.9,
                    mfc="white" if dash == "--" else color, mew=0.7, label=name, clip_on=False, zorder=4 if key == "hesfm" else 3)
    for ax, title, top, step in zip(axes, ("mIoU (%)", "unknown (%)"), (62, 82), (20, 20)):
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xticks(range(len(STRIDES)))
        ax.set_xticklabels([str(s) for s in STRIDES])
        ax.set_xlabel("every $n$-th frame", labelpad=1.5)
        ax.set_ylim(0, top)
        ax.set_yticks(range(0, top, step))
        ax.set_xlim(-0.15, len(STRIDES) - 0.85)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, color="0.88")
        ax.tick_params(pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=6.8,
               handlelength=1.7, handletextpad=0.35, columnspacing=1.2, borderpad=0.1, labelspacing=0.25)
    fig.subplots_adjust(left=0.062, right=0.992, bottom=0.20, top=0.735, wspace=0.17)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out)
    print("->", a.out)


if __name__ == "__main__":
    main()
