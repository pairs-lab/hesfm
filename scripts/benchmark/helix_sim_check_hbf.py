#!/usr/bin/env python3
"""Independent check of the HELIX simulator's in-process mapper.

``helix_sim_benchmark dump-hbf`` writes the frames of a human replay as
``.hbf`` files and maps the written frames in-process. This script then runs
the *stock* ``hesfm_benchmark`` on the same frames with the same overrides and
compares the two maps:

1. the final cell count (``aggregate.cells`` of the stock results JSON against
   ``cells_stock_bounds`` of ``helix_sim_dump.json``);
2. every cell: the stock ``--dump-map`` CSV against the simulator's
   ``--dump-map`` CSV, as sorted rows (position, label, confidence, vacuity,
   conflict, f_trav, f_obs, nav_cost). Further columns of the stock file are left out;
3. the frames themselves, read with ``frame_format.read_frame`` (the Python
   side of the .hbf contract): point counts, class count, alpha >= 1, labels.

Exit code 0 when all three agree.

Example
-------
    python helix_sim_check_hbf.py --scan scene0019_00 \
        --sim-binary devel/lib/hesfm/helix_sim_benchmark \
        --stock-binary devel/lib/hesfm/hesfm_benchmark \
        --config config/helix_sim_scannet.yaml --out-dir $RUNS/dump/scene0019_00 \
        --json check.json
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import frame_format  # noqa: E402

DUMP_SUMMARY = "helix_sim_dump.json"
SIM_MAP = "map_inprocess.csv"
STOCK_DIR = "stock_map"
STOCK_RESULTS = "stock_results.json"


def stock_argv(stock_command: str, stock_binary: str, results: str, dump_dir: str) -> List[str]:
    """Turn the command line printed by dump-hbf into an argv for ``stock_binary``."""
    argv = shlex.split(stock_command)
    if not argv or os.path.basename(argv[0]) != "hesfm_benchmark":
        raise ValueError("not a hesfm_benchmark command: " + stock_command)
    return [stock_binary] + argv[1:] + ["--out", results, "--dump-map", dump_dir, "--quiet"]


def read_dump(path: str) -> List[str]:
    """Lines of a map CSV, the header first."""
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    if not lines or not lines[0].startswith("x,y,z,label"):
        raise ValueError(f"{path}: not a map dump")
    return lines


def compare_maps(sim_csv: str, stock_csv: str) -> Dict[str, Any]:
    a, b = read_dump(sim_csv), read_dump(stock_csv)
    if not (b[0] + ",").startswith(a[0] + ","):
        raise ValueError(f"{stock_csv}: other columns than {sim_csv}")
    n = a[0].count(",") + 1
    a, b = sorted(a[1:]), sorted(",".join(row.split(",")[:n]) for row in b[1:])
    first = None
    if a != b:
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else "<missing>"
            y = b[i] if i < len(b) else "<missing>"
            if x != y:
                first = {"row": i, "sim": x, "stock": y}
                break
    return {"rows_sim": len(a), "rows_stock": len(b), "identical": a == b,
            "first_difference": first}


def check_frames(frames_dir: str, expect_vacuity: Optional[float] = None) -> Dict[str, Any]:
    """Read every frame through frame_format (the Python reader of the contract)."""
    index = frame_format.read_index(frames_dir)
    c = int(index["num_classes"])
    points = 0
    bad: List[str] = []
    vac_min, vac_max = np.inf, -np.inf
    for entry in index["frames"]:
        fr = frame_format.read_frame(os.path.join(frames_dir, entry["file"]))
        if fr["n"] != entry["n"] or fr["c"] != c or fr["frame_index"] != entry["index"]:
            bad.append(entry["file"] + ": header differs from index.json")
            continue
        points += fr["n"]
        if fr["n"] == 0:
            continue
        if not np.isfinite(fr["xyz"]).all() or (fr["alpha"] < 1.0).any():
            bad.append(entry["file"] + ": non-finite point or alpha < 1")
        if (fr["gt"] >= c).any():
            bad.append(entry["file"] + ": a point without a class label")
        if (fr["alpha"].argmax(axis=1) != fr["gt"]).any() and index.get("is_oracle"):
            bad.append(entry["file"] + ": oracle alpha does not peak on the label")
        vac = c / fr["alpha"].astype(np.float64).sum(axis=1)
        vac_min, vac_max = min(vac_min, float(vac.min())), max(vac_max, float(vac.max()))
    if expect_vacuity is not None and points > 0 and (
            abs(vac_min - expect_vacuity) > 1e-6 or abs(vac_max - expect_vacuity) > 1e-6):
        bad.append(f"vacuity range [{vac_min}, {vac_max}] != {expect_vacuity}")
    return {"frames": len(index["frames"]), "points": int(points), "num_classes": c,
            "vacuity_min": None if points == 0 else vac_min,
            "vacuity_max": None if points == 0 else vac_max, "problems": bad}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    os.makedirs(args.out_dir, exist_ok=True)
    sim_map = os.path.join(args.out_dir, SIM_MAP)
    cmd = [args.sim_binary, "dump-hbf", "--scan", args.scan, "--config", args.config,
           "--out-dir", args.out_dir, "--seed", str(args.seed), "--dump-map", sim_map]
    if args.scannet_root:
        cmd += ["--scannet-root", args.scannet_root]
    if args.cache_root:
        cmd += ["--cache-root", args.cache_root]
    if args.budget_m is not None:
        cmd += ["--budget-m", str(args.budget_m)]
    if args.max_frames:
        cmd += ["--max-frames", str(args.max_frames)]
    subprocess.run(cmd, check=True, env=env)

    with open(os.path.join(args.out_dir, DUMP_SUMMARY), "r", encoding="utf-8") as f:
        dump = json.load(f)
    stock_dir = os.path.join(args.out_dir, STOCK_DIR)
    os.makedirs(stock_dir, exist_ok=True)
    results = os.path.join(args.out_dir, STOCK_RESULTS)
    argv = stock_argv(dump["stock_command"], args.stock_binary, results, stock_dir)
    subprocess.run(argv, check=True, env=env, stdout=subprocess.DEVNULL)
    with open(results, "r", encoding="utf-8") as f:
        stock = json.load(f)

    cells_stock = int(stock["aggregate"]["cells"])
    cells_sim = int(dump["cells_stock_bounds"])
    maps = compare_maps(sim_map, os.path.join(stock_dir, "map_final.csv"))
    frames = check_frames(args.out_dir, args.expect_vacuity)
    ok = (cells_stock == cells_sim and maps["identical"] and not frames["problems"] and
          frames["points"] == dump["points"] and
          int(stock["aggregate"]["frames"]) == dump["frames"])
    return {"scan": args.scan, "seed": args.seed, "ok": bool(ok),
            "cells_stock_hesfm_benchmark": cells_stock,
            "cells_in_process_same_bounds": cells_sim,
            "cells_in_process_protocol_bounds": int(dump["cells_protocol_bounds"]),
            "frames_dumped": dump["frames"], "frames_stock": int(stock["aggregate"]["frames"]),
            "points": dump["points"], "maps": maps, "frames": frames,
            "stock_command": " ".join(shlex.quote(a) for a in argv)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", required=True)
    ap.add_argument("--sim-binary", required=True, help="helix_sim_benchmark")
    ap.add_argument("--stock-binary", required=True, help="hesfm_benchmark")
    ap.add_argument("--config", required=True, help="config/helix_sim_scannet.yaml")
    ap.add_argument("--out-dir", required=True, help="frames directory (created)")
    ap.add_argument("--scannet-root", default=os.environ.get("HELIX_SIM_SCANNET_ROOT", ""))
    ap.add_argument("--cache-root", default=os.environ.get("HELIX_SIM_CACHE_ROOT", ""))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-m", type=float, default=None)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--expect-vacuity", type=float, default=None,
                    help="every dumped point must have this vacuity (0.1 for the oracle)")
    ap.add_argument("--json", default=None, help="write the report here")
    args = ap.parse_args(argv)
    report = run(args)
    text = json.dumps(report, indent=1)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
