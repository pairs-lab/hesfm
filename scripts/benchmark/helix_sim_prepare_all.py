#!/usr/bin/env python3
"""Run the HELIX simulator ``prepare`` mode for a set of ScanNet scans.

For every scan: export the real trajectory (helix_sim_export_poses), then run
``helix_sim_benchmark prepare``. Scans run in parallel processes, each with
OMP_NUM_THREADS=1. At the end the per-scan ``summary.json`` files are read
back and printed as one table (optionally saved as TSV).

Example
-------
    python helix_sim_prepare_all.py --scannet-root $HELIX_SIM_SCANNET_ROOT \
        --cache-root $HELIX_SIM_CACHE_ROOT --binary devel/lib/hesfm/helix_sim_benchmark \
        --starts-dir config/helix_sim --jobs 10 --table prepare_table.tsv
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import helix_sim_export_poses as export_poses  # noqa: E402

VAL_ROOMS = ("0019", "0426", "0549")
TEST_ROOMS = ("0217", "0304", "0412", "0414", "0488", "0568", "0575")

COLUMNS = ("scan", "split", "vertices", "vgt", "vobs", "vobs_ratio", "nav_area_m2", "nav_mode",
           "nav_components", "starts", "starts_from_trajectory", "min_start_sep_m",
           "ignore_share", "real_poses", "real_poses_skipped", "real_poses_in_nav", "seconds")


def split_of(scan: str) -> str:
    """VAL or TEST by room (rescans share the room), '-' if neither."""
    room = scan[len("scene"):len("scene") + 4]
    if room in VAL_ROOMS:
        return "VAL"
    if room in TEST_ROOMS:
        return "TEST"
    return "-"


def list_scans(scannet_root: str) -> List[str]:
    d = os.path.join(scannet_root, "scans")
    return sorted(s for s in os.listdir(d) if s.startswith("scene") and
                  os.path.isdir(os.path.join(d, s)))


def table_row(summary: Dict[str, Any]) -> Dict[str, Any]:
    """One table row from a summary.json dictionary."""
    return {
        "scan": summary["scan"],
        "split": split_of(summary["scan"]),
        "vertices": summary["vertices"],
        "vgt": summary["vgt"]["voxels"],
        "vobs": summary["vobs"]["voxels"],
        "vobs_ratio": summary["vobs"]["ratio"],
        "nav_area_m2": summary["nav"]["navigable_area"],
        "nav_mode": summary["nav"]["mode"],
        "nav_components": summary["nav"]["navigable_components"],
        "starts": summary["starts"]["count"],
        "starts_from_trajectory": summary["starts"]["from_trajectory"],
        "min_start_sep_m": summary["starts"]["min_separation"],
        "ignore_share": summary["vgt"]["ignore_share"],
        "real_poses": summary["real_poses"]["read"],
        "real_poses_skipped": summary["real_poses"]["skipped_nonfinite"],
        "real_poses_in_nav": summary["real_poses"]["in_navigable"],
        "seconds": summary["timing"]["total_s"],
    }


def format_cell(key: str, value: Any) -> str:
    if key in ("vobs_ratio", "ignore_share"):
        return f"{value:.4f}"
    if key in ("nav_area_m2", "min_start_sep_m"):
        return f"{value:.2f}"
    if key == "seconds":
        return f"{value:.1f}"
    return str(value)


def format_table(rows: Sequence[Dict[str, Any]], sep: str = "\t") -> str:
    lines = [sep.join(COLUMNS)]
    for row in rows:
        lines.append(sep.join(format_cell(k, row[k]) for k in COLUMNS))
    return "\n".join(lines) + "\n"


def prepare_one(scan: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Export poses and run the binary for one scan. Never raises."""
    out: Dict[str, Any] = {"scan": scan, "ok": False, "message": ""}
    cache_dir = os.path.join(args.cache_root, scan)
    poses_path = os.path.join(cache_dir, "real_poses.txt")
    try:
        os.makedirs(cache_dir, exist_ok=True)
        if args.force_poses or not os.path.exists(poses_path):
            export_poses.export(args.scannet_root, scan, poses_path, args.stride)
        cmd = [args.binary, "prepare", "--scan", scan, "--scannet-root", args.scannet_root,
               "--cache-root", args.cache_root, "--seed", str(args.seed)]
        if args.starts_dir:
            cmd += ["--starts-dir", args.starts_dir]
        env = dict(os.environ, OMP_NUM_THREADS="1")
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, check=False)
        out["message"] = proc.stdout.strip()
        out["returncode"] = proc.returncode
        if proc.returncode == 0:
            with open(os.path.join(cache_dir, "summary.json"), "r", encoding="utf-8") as f:
                out["summary"] = json.load(f)
            out["ok"] = True
    except Exception as exc:  # report the scan, keep the others going
        out["message"] = f"{type(exc).__name__}: {exc}"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scannet-root", default=os.environ.get("HELIX_SIM_SCANNET_ROOT", ""))
    ap.add_argument("--cache-root", default=os.environ.get("HELIX_SIM_CACHE_ROOT", ""))
    ap.add_argument("--binary", required=True, help="path of helix_sim_benchmark")
    ap.add_argument("--starts-dir", default="", help="directory of the frozen starts_<scan>.yaml")
    ap.add_argument("--scans", nargs="*", default=None, help="default: every scan under scans/")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--stride", type=int, default=10, help="real trajectory: every n-th frame")
    ap.add_argument("--force-poses", action="store_true", help="re-export existing pose files")
    ap.add_argument("--table", default="", help="also save the table as TSV")
    args = ap.parse_args(argv)
    if not args.scannet_root or not args.cache_root:
        ap.error("--scannet-root and --cache-root (or the HELIX_SIM_* variables) are required")

    scans = sorted(args.scans) if args.scans else list_scans(args.scannet_root)
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda s: prepare_one(s, args), scans))

    rows, failed = [], []
    for res in results:
        print(res["message"])
        if res["ok"]:
            rows.append(table_row(res["summary"]))
        else:
            failed.append(res["scan"])
    text = format_table(rows)
    print()
    print(text, end="")
    if args.table:
        with open(args.table, "w", encoding="utf-8") as f:
            f.write(text)
    if failed:
        print(f"FAILED ({len(failed)}): {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
