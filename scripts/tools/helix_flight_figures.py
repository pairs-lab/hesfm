#!/usr/bin/env python3
"""
Figures of the flight check of the HELIX benchmark clock in the lab UAV simulator
(Gazebo + PX4, a ScanNet scan as the world; see scannet_to_gazebo.py).

    clock   (a) the calibration flights: time measured until the UAV is inside
                0.10 m / 0.10 rad of its goal, against the fitted clock
                t = t0 + d / v + turn / w (calib CSV of clock_calibration.py);
            (b) whole replayed episodes: measured against modelled mission time
                (replay.json files of replay_motions.py).
    path    one replayed episode over the top-down render of its room: the path
            of the simulator episode (its frame poses) and the path the UAV flew
            (Gazebo ground truth, truth.csv of replay_motions.py).

Every plotted value is read from the input files; the values are also written
to a CSV next to each figure.

    helix_flight_figures.py clock --calib calib2.csv --replay-dir replay_v1 \\
        --t0 2.12 --v 2.32 --w 2.35 --out paper/results --name flight_clock
    helix_flight_figures.py path --episode <simulator episode dir> \\
        --truth <replay dir>/truth.csv --out paper/results --name flight_path
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix_results_to_paper as hrp  # noqa: E402  (house style)

PLANNED = "#0072B2"   # Okabe-Ito blue
FLOWN = "#D55E00"     # Okabe-Ito vermillion


def write_csv(path: str, header: List[str], rows: List[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cmd_clock(args: argparse.Namespace) -> None:
    plt = hrp.setup_matplotlib()
    moves = [r for r in csv.DictReader(open(args.calib)) if r["status"] == "ok" and r["time_inside_s"]]
    d = np.array([float(r["distance_m"]) for r in moves])
    turn = np.radians([float(r["turn_deg"]) for r in moves])
    measured = np.array([float(r["time_inside_s"]) for r in moves])
    model = args.t0 + d / args.v + turn / args.w
    rmse = float(np.sqrt(np.mean((model - measured) ** 2)))
    episodes = []
    for path in sorted(glob.glob(os.path.join(args.replay_dir, "*.json"))):
        r = json.load(open(path))
        episodes.append((os.path.basename(path)[:-5], r["policy"], r["model_total_s"], r["measured_total_s"],
                         len(r["motions"])))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(hrp.COLUMN_IN, 1.55))
    lo, hi = 1.5, max(model.max(), measured.max()) + 0.3
    ax1.plot([lo, hi], [lo, hi], color="#999999", linewidth=0.7, zorder=1)
    sc = ax1.scatter(model, measured, c=np.degrees(turn), cmap="viridis", s=7, linewidths=0, zorder=2)
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_aspect("equal")
    ax1.set_xlabel("model [s]")
    ax1.set_ylabel("measured [s]")
    ax1.set_title(f"(a) {len(moves)} moves, RMSE {rmse:.2f}\\,s", loc="left")
    cb = fig.colorbar(sc, ax=ax1, fraction=0.06, pad=0.03)
    cb.set_label(r"turn [$^\circ$]")
    cb.outline.set_linewidth(0.4)
    cb.set_ticks([0, 90, 180])
    if episodes:
        m = np.array([e[2] for e in episodes])
        f = np.array([e[3] for e in episodes])
        lo2, hi2 = 100.0, max(m.max(), f.max()) + 5.0
        xs = np.array([lo2, hi2])
        ax2.fill_between(xs, 0.9 * xs, 1.1 * xs, color="#dddddd", linewidth=0, zorder=0)
        ax2.plot(xs, xs, color="#999999", linewidth=0.7, zorder=1)
        ax2.scatter(m, f, s=9, color=FLOWN, linewidths=0, zorder=2)
        ax2.set_xlim(lo2, hi2)
        ax2.set_ylim(lo2, hi2)
        ax2.set_aspect("equal")
        rel = 100.0 * (f / m - 1.0)
        ax2.set_title(f"(b) {len(episodes)} episodes, {rel.mean():+.1f}\\,\\%", loc="left")
        ax2.set_xlabel("model [s]")
        ax2.set_ylabel("flown [s]")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, args.name)
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=300)
    plt.close(fig)
    write_csv(stem + "_moves.csv", ["distance_m", "turn_deg", "model_s", "measured_s"],
              [[f"{a:.3f}", f"{math.degrees(b):.1f}", f"{c:.4f}", f"{e:.4f}"] for a, b, c, e in zip(d, turn, model, measured)])
    write_csv(stem + "_episodes.csv", ["episode", "policy", "model_s", "measured_s", "motions"],
              [list(e) for e in episodes])
    print(f"wrote {stem}.pdf/.png (moves {len(moves)}, RMSE {rmse:.3f} s; episodes {len(episodes)})")


def cmd_path(args: argparse.Namespace) -> None:
    import helix_figures as hf
    steps = glob.glob(os.path.join(args.episode, "*.steps.jsonl"))
    if len(steps) != 1:
        raise SystemExit(f"{args.episode}: expected one .steps.jsonl")
    frames = [json.loads(line) for line in open(steps[0]) if line.strip()]
    result = json.load(open(steps[0][:-len(".steps.jsonl")] + ".json"))
    scan = result["scan"]
    planned = np.array([[f["pose"]["x"], f["pose"]["y"]] for f in frames])
    truth = [r for r in csv.DictReader(open(args.truth)) if int(r["motion"]) >= 0]
    flown = np.array([[float(r["x"]), float(r["y"])] for r in truth])
    scene = hf.Scene(args.scannet_root, args.cache_root, scan, args.px_per_m, 0.3, None)
    plt = hrp.setup_matplotlib()
    xr = scene.extent[1] - scene.extent[0]
    yr = scene.extent[3] - scene.extent[2]
    fig = plt.figure(figsize=(hrp.COLUMN_IN * args.width, hrp.COLUMN_IN * args.width * yr / xr))
    ax = fig.add_axes([0, 0, 1, 1])
    hf.map_axes(ax, scene, "mesh")
    ax.plot(planned[:, 0], planned[:, 1], color=PLANNED, linewidth=1.0, linestyle=(0, (3, 1.5)),
            label="simulator", zorder=4)
    # black, not the vermillion of (b): the room has orange objects
    ax.plot(flown[:, 0], flown[:, 1], color="black", linewidth=0.8, label="flown (Gazebo)", zorder=5)
    ax.plot(planned[0, 0], planned[0, 1], marker="o", markersize=3.5, color="black", zorder=6)
    hf.scale_bar(ax, scene)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, borderpad=0.3, handlelength=1.8)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, args.name)
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=300)
    plt.close(fig)
    # distance of every flown point to the planned polyline
    def dist_to_polyline(p, poly):
        a, b = poly[:-1], poly[1:]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        q = a + t[:, None] * ab
        return float(np.min(np.linalg.norm(q - p, axis=1)))
    dev = np.array([dist_to_polyline(p, planned) for p in flown])
    write_csv(stem + ".csv", ["what", "x", "y"],
              [["planned", f"{x:.4f}", f"{y:.4f}"] for x, y in planned] +
              [["flown", f"{x:.4f}", f"{y:.4f}"] for x, y in flown])
    print(f"wrote {stem}.pdf/.png: {scan}, {len(planned)} simulator frames, {len(flown)} flown poses; "
          f"distance of the flown path to the simulator path: median {np.median(dev):.3f} m, "
          f"p95 {np.percentile(dev, 95):.3f} m, max {dev.max():.3f} m")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clock")
    c.add_argument("--calib", required=True)
    c.add_argument("--replay-dir", required=True)
    c.add_argument("--t0", type=float, required=True)
    c.add_argument("--v", type=float, required=True)
    c.add_argument("--w", type=float, required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--name", required=True)
    c.set_defaults(func=cmd_clock)
    p = sub.add_parser("path")
    p.add_argument("--episode", required=True, help="simulator episode directory")
    p.add_argument("--truth", required=True, help="truth.csv of replay_motions.py")
    p.add_argument("--scannet-root", default=os.environ.get("HELIX_SIM_SCANNET_ROOT", ""),
                   help="default: $HELIX_SIM_SCANNET_ROOT")
    p.add_argument("--cache-root", default=os.environ.get("HELIX_SIM_CACHE_ROOT", ""),
                   help="default: $HELIX_SIM_CACHE_ROOT")
    p.add_argument("--px-per-m", type=float, default=150.0)
    p.add_argument("--width", type=float, default=0.6, help="share of the column width")
    p.add_argument("--out", required=True)
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_path)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
