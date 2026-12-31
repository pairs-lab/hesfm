#!/usr/bin/env python3
"""Figure of the range-following kernel: why the reach follows the range, and what it does to one scan.

(a) Distance from a visible surface to the nearest return of ONE frame, against range, for each sensor.
    The scans just before and after a frame sample the same surfaces from almost the same place, so
    their points tell how far the frame's own returns are from the surface.
(b) One photo, and its scan in the photo with the classes that the network gives to the returns.
(c)-(f) This scan mapped without a kernel and with the kernels of S-BKI, EBS and HESFM.

    kernel_figure.py rank [--seqs 00003] --out scans.json
    kernel_figure.py draw --scan 00003:10 --scores scans.json --out paper/figures/qualitative/kernel_reach.pdf

--runs is the folder of scripts/benchmark/reproduce.sh, which holds the network outputs. The
measurement and the one-scan maps are kept in --cache, so drawing again is fast. `rank` maps every
30th frame alone, scores it on the surface ahead of the robot, and lists the scans with the largest
margin of HESFM over the better baseline in correct labels. With --scores, the maps show their share.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(PKG, "scripts", "benchmark"), HERE]
from frame_format import read_frame                                   # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES, LEGEND_CLASSES       # noqa: E402
from scenes import ACCENT, crop, lighter, open_scene                  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8, "axes.linewidth": 0.6})

# name: sequences, frames per sequence, neighbours on each side, range shown [m], legend, color
SENSORS = {
    "rellis": (["00000", "00002"], 60, 5, (4, 40), "RELLIS-3D", "#0072B2"),
    "kitti360": (["2013_05_28_drive_0010_sync"], 60, 5, (8, 40), "KITTI-360", "#009E73"),
    "stone": (["scene-0003", "scene-0017", "scene-0039", "scene-0081", "scene-0087"], 16, 2, (4, 40), "STONE", "#CC79A7"),
    "scannet": (["scene0019_00", "scene0217_00", "scene0304_00", "scene0412_00", "scene0414_00", "scene0426_00"],
                25, 2, (0.6, 6), "ScanNet", "#E69F00"),
}
SLOPE, LOWER, UPPER = 0.04, 0.3, 1.0             # of HESFM at 0.2 m cells
S_BKI, EBS = 0.5, 0.6                            # best constant radii on the development folds of RELLIS-3D [m]
BOX, ZOOM = (2.4, 31.2, -8.6, 9.7), (3.0, 9.0, -3.2, 2.2)   # part of the scan in the maps and in their insets [m]


def fixed(length):
    return ["map.reach_slope=0", f"map.reach_min={length:.4f}", f"map.reach_max={length:.4f}",
            "kernel.use_paper_sparse_kernel=false"]


KERNELS = {"no kernel": ["map.reach_min=-1"], "S-BKI": fixed(S_BKI) + ["map.fusion=counts", "map.one_hot=true"],
           "EBS": fixed(EBS), "HESFM": []}
METHODS = dict(zip(KERNELS, ("no_kernel", "s_bki_tuned", "ebs_tuned", "hesfm")))


def sampling_gap(runs, name):
    """95th percentile of the distance from a visible surface to the nearest return, per range bin."""
    seqs, n_scans, half, (lo, hi), _, _ = SENSORS[name]
    edges = np.linspace(0, hi, 21)
    ranges, gaps = [], []
    for seq in seqs:
        folder = os.path.join(runs, name, "frames", seq)
        with open(os.path.join(folder, "index.json")) as fh:
            files = [os.path.join(folder, f["file"]) for f in json.load(fh)["frames"]]
        for t in np.linspace(half, len(files) - half - 1, n_scans).astype(int):
            scan = read_frame(files[t])
            others = np.concatenate([read_frame(files[k])["xyz"][::3] for k in range(t - half, t + half + 1) if k != t])
            r = np.linalg.norm(others - scan["origin"], axis=1)
            keep = (r < hi) & (r > 0.3)
            # Visible from this scan: a beam passes within 1 degree and is not stopped well before the point.
            ray = scan["xyz"] - scan["origin"]
            length = np.linalg.norm(ray, axis=1)
            angle, near = cKDTree(ray / length[:, None]).query((others - scan["origin"]) / np.maximum(r, 1e-6)[:, None],
                                                               distance_upper_bound=np.radians(1.0))
            hit = np.isfinite(angle)
            keep &= hit
            keep[hit] &= length[near[hit]] > 0.7 * r[hit]
            gap, _ = cKDTree(scan["xyz"]).query(others[keep], distance_upper_bound=3.0)
            ranges.append(r[keep])
            gaps.append(np.minimum(gap, 3.0))
    ranges, gaps = np.concatenate(ranges), np.concatenate(gaps)
    which = np.digitize(ranges, edges) - 1
    out = {"range": [], "gap95": [], "points": []}
    for i in range(len(edges) - 1):
        if edges[i] >= lo - 1e-9 and (which == i).sum() >= 1000:
            out["range"].append(float(edges[i] + edges[i + 1]) / 2)
            out["gap95"].append(float(np.percentile(gaps[which == i], 95)))
            out["points"].append(int((which == i).sum()))
    return out


def one_scan(a, seq, pos, kernels=KERNELS):
    """Maps of a single frame, one per kernel, and the frame itself."""
    src = os.path.join(a.runs, "rellis", "frames", seq)
    with open(os.path.join(src, "index.json")) as fh:
        index = json.load(fh)
    frame = index["frames"][pos]
    work = os.path.join(a.cache, f"scan_{seq}_{pos}")
    os.makedirs(os.path.join(work, "frames"), exist_ok=True)
    index["frames"] = [frame]
    with open(os.path.join(work, "frames", "index.json"), "w") as fh:
        json.dump(index, fh)
    link = os.path.join(work, "frames", frame["file"])
    if not os.path.lexists(link):
        os.symlink(os.path.realpath(os.path.join(src, frame["file"])), link)
    maps = {}
    for name, flags in kernels.items():
        reach = [f.split("=")[1] for f in flags if "reach_max" in f]
        folder = os.path.join(work, "_".join([name.replace(" ", "_")] + reach))
        csv = os.path.join(folder, "map_final.csv")
        if not os.path.exists(csv):
            os.makedirs(folder, exist_ok=True)
            subprocess.run([a.bin, "--frames", os.path.join(work, "frames"), "--config", "config/benchmark_rellis.yaml",
                            "--accumulate", "--query-voxel", "0", "--quiet", "--dump-map", folder, "--out", folder + ".json"]
                           + [x for kv in flags for x in ("--set", kv)], cwd=PKG, check=True, stdout=subprocess.DEVNULL)
        cells = np.loadtxt(csv, delimiter=",", skiprows=1)
        maps[name] = (cells[:, :3], cells[:, 3].astype(int))
    return read_frame(link), maps, frame["index"]


def score(truth, label):
    """Share of right labels, mIoU over the classes with at least one percent of the surface, and share without a label."""
    iou = [((truth == k) & (label == k)).sum() / ((truth == k) | (label == k)).sum() for k in np.unique(truth) if (truth == k).mean() > 0.01]
    return dict(right=float((truth == label).mean()), miou=float(np.mean(iou)), unknown=float((label < 0).mean()))


def rank(a):
    """Every --step-th frame alone in the map of each kernel, and the finished maps, scored on the surface ahead of the robot."""
    methods, found = METHODS, []

    def labels(scene, cells, xyz):
        at = scene.answer(cells, xyz)
        return np.where(at >= 0, cells[at, 3], -1).astype(int)
    for seq in a.seqs.split(","):
        scene = open_scene("rellis/" + seq)
        xyz, truth = scene.surface()
        order = np.argsort(xyz[:, 0])
        xyz, truth = xyz[order], truth[order]
        finished = {m: labels(scene, scene.map(m), xyz) for m in methods.values()}
        for pos in range(a.first, len(scene.index["frames"]), a.step):
            with tempfile.TemporaryDirectory() as a.cache:
                scan, maps, _ = one_scan(a, seq, pos)
            yaw, reach = heading(scan), np.hypot(BOX[1], BOX[3])
            i = np.arange(*np.searchsorted(xyz[:, 0], scan["origin"][0] + np.array([-reach, reach])))
            c, s = np.cos(yaw), np.sin(yaw)
            fwd, left = ((xyz[i, :2] - scan["origin"][:2]) @ np.array([[c, -s], [s, c]])).T
            ahead, near = ((fwd >= b[0]) & (fwd < b[1]) & (left >= b[2]) & (left < b[3]) for b in (BOX, ZOOM))
            if near.sum() < 200:
                continue
            one = {methods[m]: labels(scene, np.column_stack(cells), xyz[i]) for m, cells in maps.items()}
            found.append(dict(scan=f"{seq}:{pos}", **{m: dict(ahead=score(truth[i][ahead], one[m][ahead]), near=score(truth[i][near], one[m][near]),
                              near_finished=score(truth[i][near], finished[m][i][near])) for m in one}))
    with open(a.out, "w") as fh:
        json.dump(found, fh, indent=1)
    lead = {d["scan"]: [d["hesfm"][part]["right"] - max(d[m][part]["right"] for m in ("s_bki_tuned", "ebs_tuned")) for part in ("ahead", "near")] for d in found}
    for d in sorted(found, key=lambda d: -lead[d["scan"]][0])[:a.top]:
        print(f"{d['scan']}  margin {100 * lead[d['scan']][0]:+.1f} points ahead, {100 * lead[d['scan']][1]:+.1f} near,  right labels " +
              " ".join(f"{m} {100 * d[m]['ahead']['right']:.0f} %" for m in methods.values()))
    print(f"{len(found)} scans, HESFM first in {100 * np.mean([v[0] > 0 for v in lead.values()]):.0f} %")


def top_view(xyz, label, origin, yaw, box, cell=0.2, px=0.05):
    """The class of the highest cell of every column, -1 where empty, x forward pointing up. The columns
    keep the grid of the map, and only the finished image is turned into the frame of the robot."""
    ij = np.floor(xyz[:, :2] / cell).astype(int)
    lo = ij.min(0) - 1
    ij -= lo
    grid = np.full(ij.max(0) + 2, -1, int)
    order = np.argsort(xyz[:, 2], kind="stable")
    grid[ij[order, 0], ij[order, 1]] = label[order]
    fwd, left = np.meshgrid(np.arange(box[1], box[0], -px), np.arange(box[3], box[2], -px), indexing="ij")
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = origin[0] + c * fwd - s * left, origin[1] + s * fwd + c * left
    at = np.floor(np.stack([x, y]) / cell) - lo[:, None, None]
    return map_coordinates(grid, at, order=0, mode="constant", cval=-1)


def paint(lab):
    return np.where((lab >= 0)[..., None], CLASS_RGB[np.maximum(lab, 0)], 1.0)


def heading(scan):
    """Direction from above in which the camera of this scan looks. It points up in the maps."""
    ray = (scan["xyz"] - scan["origin"])[:, :2]
    return np.arctan2(*np.median(ray / np.linalg.norm(ray, axis=1)[:, None], axis=0)[::-1])


def panel(fig, rect, cells, scan):
    """One map from above with its inset, in the rectangle (x, y, w, h) of the figure. Returns the pixels of each class."""
    (x, y, w, h), (W, H), yaw = rect, fig.get_size_inches(), heading(scan)
    p = fig.add_axes(rect)
    view = top_view(*cells, scan["origin"], yaw, BOX)
    p.imshow(paint(view), interpolation="nearest", aspect="equal", extent=(BOX[3], BOX[2], BOX[0], BOX[1]))
    p.add_patch(plt.Rectangle((ZOOM[3], ZOOM[0]), ZOOM[2] - ZOOM[3], ZOOM[1] - ZOOM[0], fill=False, ec="k", lw=0.7))
    iw, gap = 0.45 * w, 0.015                                         # the gap to the frame in inches
    ih = iw * W / H * (ZOOM[1] - ZOOM[0]) / (ZOOM[3] - ZOOM[2])
    inset = fig.add_axes([x + gap / W, y + h - gap / H - ih, iw, ih])
    inset.imshow(paint(top_view(*cells, scan["origin"], yaw, ZOOM, px=0.02)), interpolation="nearest",
                 aspect="equal", extent=(ZOOM[3], ZOOM[2], ZOOM[0], ZOOM[1]))
    for q, width in ((p, 0.5), (inset, 0.8)):
        q.set_xticks([])
        q.set_yticks([])
        for spine in q.spines.values():
            spine.set_linewidth(width)
    return np.bincount(view[view >= 0], minlength=len(CLASS_RGB))


def in_photo(name, i, scan, aspect, width=700):
    """Part of photo i, and the same part with the returns of the scan in the colors of their classes."""
    scene = open_scene(name)
    photo, (u, v) = crop(scene.photo(i), aspect, y=0.9)
    s = width / photo.shape[1]
    small = lighter(cv2.resize(photo, (width, int(round(s * photo.shape[0]))), interpolation=cv2.INTER_AREA))
    fine = 4                                                          # dots are drawn larger and then made smaller, so their edges are smooth
    pale = 255 - 0.6 * (255 - 0.5 * small - 0.5 * small.mean(2, keepdims=True))
    big = cv2.resize(np.rint(pale).astype(np.uint8), None, fx=fine, fy=fine)
    seen, uv, depth = scene.project(i, scan["xyz"].astype(float))
    for k in np.argsort(-depth):                                      # the closest one on top
        color = 255 * CLASS_RGB[scan["alpha"][seen[k]].argmax()]
        cv2.circle(big, tuple(int(q) for q in np.rint(fine * s * (uv[k] - (u, v)))), int(2.5 * fine), tuple(float(c) for c in color), -1)
    return small, cv2.resize(big, small.shape[1::-1], interpolation=cv2.INTER_AREA)


def draw(a, gap, scan, maps, photos, share):
    W, top, foot, between = 7.16, 0.17, 0.17, 0.045                   # inches
    plot, wide, x0 = 1.50, 1.37, 0.33                                 # widths of (a) and of the photos, and where (a) starts
    first = x0 + plot + 0.10
    pw = (W - 0.005 - first - wide - 4 * between) / 4                 # the last frame stays inside the figure
    ph = pw * (BOX[1] - BOX[0]) / (BOX[3] - BOX[2])
    H = top + ph + foot
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([x0 / W, (foot + 0.10) / H, plot / W, (ph - 0.18) / H])
    for name, d in gap.items():
        ax.plot(d["range"], d["gap95"], lw=1.1, color=SENSORS[name][5], label=SENSORS[name][4])
    r = np.linspace(0, 40, 401)
    ax.plot(r, np.clip(SLOPE * r, LOWER, UPPER), color=ACCENT, lw=2.0, zorder=5)
    ax.plot(r[SLOPE * r < LOWER], SLOPE * r[SLOPE * r < LOWER], color=ACCENT, lw=0.9, ls=(0, (2, 1.5)), zorder=5)
    ax.axhline(S_BKI, color="0.45", lw=0.9, ls=(0, (4, 2)))
    ax.axhline(EBS, color="0.45", lw=0.9, ls=(0, (1, 1.5)))
    ax.text(39.5, S_BKI - 0.06, "S-BKI reach", ha="right", va="top", color="0.35", fontsize=7)
    ax.text(0.5, EBS + 0.02, "EBS reach", ha="left", va="bottom", color="0.35", fontsize=7)
    ax.text(24.5, UPPER + 0.03, "HESFM reach", ha="right", va="bottom", color=ACCENT, fontsize=7.5)
    ax.set(xlim=(0, 40), ylim=(0, 1.5), xlabel="range [m]", ylabel="distance [m]")
    ax.set_yticks([0, 0.5, 1.0, 1.5])
    ax.tick_params(length=2, width=0.5, pad=2)
    ax.xaxis.labelpad = 1
    ax.yaxis.labelpad = 2
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=((x0 - 0.05) / W, 1.0),
               handlelength=1.2, labelspacing=0.15, handletextpad=0.4, borderpad=0, borderaxespad=0.15, ncol=2, columnspacing=1.0)

    def title(x, tag, text="", color="k"):
        fig.text(x / W, 1 - 0.55 * top / H, f"({tag})", fontsize=8.5, fontweight="bold", va="center")
        fig.text((x + 0.19) / W, 1 - 0.55 * top / H, text, fontsize=8.5, va="center", color=color)
    title(0.03, "a")
    title(first, "b", "photo and scan")
    half = (ph - between) / 2
    for k, image in enumerate(in_photo("rellis/" + photos[0], photos[1], scan, wide / half)):
        p = fig.add_axes([first / W, (foot + (1 - k) * (half + between)) / H, wide / W, half / H])
        p.imshow(image, interpolation="none", aspect="auto")
        p.set_xticks([])
        p.set_yticks([])
        for q in p.spines.values():
            q.set_linewidth(0.5)
    seen = np.zeros(len(CLASS_RGB))
    for k, (name, cells) in enumerate(maps.items()):
        x = first + wide + between + k * (pw + between)
        seen += panel(fig, (x / W, foot / H, pw / W, ph / H), cells, scan)
        title(x, "cdef"[k], name, ACCENT if name == "HESFM" else "k")
        if share:
            fig.text((x + 0.03) / W, (foot + 0.03) / H, f"{share[METHODS[name]]['ahead']['right']:.0%}".replace("%", " %"), fontsize=8.5, va="bottom")
    shown = [c for c in LEGEND_CLASSES if seen[c] > 0.001 * seen.sum()]
    handles = [plt.Rectangle((0, 0), 1, 1, fc=CLASS_RGB[c], ec="0.3", lw=0.3) for c in shown]
    fig.legend(handles, [DISPLAY_NAMES[c] for c in shown], loc="lower center", bbox_to_anchor=((first + W) / 2 / W, -0.03), ncol=len(shown),
               frameon=False, fontsize=7.2, handlelength=0.9, handleheight=0.9, columnspacing=1.2, handletextpad=0.4)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=600)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=300)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["rank", "draw"])
    p.add_argument("--runs", default=os.path.expanduser("~/hesfm_runs/paper"))
    p.add_argument("--scan", default="00003:10", help="sequence:position of the RELLIS-3D frame of panels b to f")
    p.add_argument("--seqs", default="00000,00001,00002,00003,00004")
    p.add_argument("--first", type=int, default=10, help="position of the first frame in the ranking")
    p.add_argument("--step", type=int, default=30, help="frames from one to the next in the ranking")
    p.add_argument("--top", type=int, default=5, help="scans listed")
    p.add_argument("--scores", help="output of rank, for the share of the surface in the maps that is labeled correctly")
    p.add_argument("--bin", default=os.path.join(PKG, "..", "..", "devel", "lib", "hesfm", "hesfm_benchmark"))
    p.add_argument("--cache", default=os.path.expanduser("~/hesfm_runs/figures/kernel"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    a.runs, a.cache = os.path.abspath(a.runs), os.path.abspath(a.cache)
    if a.command == "rank":
        return rank(a)
    os.makedirs(a.cache, exist_ok=True)
    path = os.path.join(a.cache, "sampling_gap.json")
    gap = {}
    if os.path.exists(path):
        with open(path) as fh:
            gap = json.load(fh)
    for name in SENSORS:
        if name not in gap:
            gap[name] = sampling_gap(a.runs, name)
            with open(path, "w") as fh:
                json.dump(gap, fh, indent=1)
        ratio = np.array(gap[name]["gap95"]) / np.array(gap[name]["range"])
        near = np.array(gap[name]["range"]) <= 25
        print(f"{name}: the 95th percentile is {ratio[near].min():.3f} to {ratio[near].max():.3f} of the range up to 25 m")
    seq, pos = a.scan.split(":")
    scan, maps, image = one_scan(a, seq, int(pos))
    share = None
    if a.scores:
        with open(a.scores) as fh:
            share = next(d for d in json.load(fh) if d["scan"] == a.scan)
    draw(a, gap, scan, maps, (seq, image), share)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
