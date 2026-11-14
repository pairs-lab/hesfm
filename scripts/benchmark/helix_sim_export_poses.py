#!/usr/bin/env python3
"""Export the real camera trajectory of a ScanNet scan for the HELIX simulator.

Reads ``<scannet_root>/scans/<scan>/<scan>.sens`` (pose headers only, no image
is decoded), keeps every ``--stride``-th frame, moves each camera_to_world pose
into the axis-aligned frame of ``<scan>.txt`` and writes a text file:

    # helix_sim real poses v1
    # scan <scan>
    # stride <s> frames_total <n> frames_selected <m> poses_written <k> skipped_nonfinite <j>
    # columns: frame_index then the 4x4 camera_to_world matrix, row-major, axis-aligned frame
    <frame_index> <m00> <m01> ... <m33>

Poses with a non-finite value (ScanNet marks lost tracking with -inf) are
skipped and counted. The ``prepare`` mode of ``helix_sim_benchmark`` reads this
file from ``<cache>/<scan>/real_poses.txt``.

Example
-------
    python helix_sim_export_poses.py --scannet-root $HELIX_SIM_SCANNET_ROOT \
        --scan scene0019_00 --out $HELIX_SIM_CACHE/scene0019_00/real_poses.txt
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

HEADER_MAGIC = "# helix_sim real poses v1"


def read_axis_alignment(path: str) -> np.ndarray:
    """4x4 axisAlignment of <scan>.txt."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("axisAlignment"):
                vals = [float(x) for x in line.split("=", 1)[1].split()]
                if len(vals) != 16:
                    raise ValueError(f"{path}: axisAlignment needs 16 numbers")
                return np.asarray(vals, np.float64).reshape(4, 4)
    raise ValueError(f"{path}: no axisAlignment line")


def select_poses(poses: np.ndarray, alignment: np.ndarray,
                 stride: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Every ``stride``-th pose, axis-aligned, without the non-finite ones.

    Returns (frame indices, aligned (k, 4, 4) poses, number skipped).
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    poses = np.asarray(poses, np.float64).reshape(-1, 4, 4)
    index = np.arange(0, len(poses), stride)
    sel = poses[index]
    ok = np.isfinite(sel).all(axis=(1, 2))
    aligned = np.einsum("ij,njk->nik", np.asarray(alignment, np.float64), sel[ok])
    return index[ok], aligned, int((~ok).sum())


def write_poses(path: str, scan: str, stride: int, frames_total: int, frames_selected: int,
                index: np.ndarray, aligned: np.ndarray, skipped: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(HEADER_MAGIC + "\n")
        f.write(f"# scan {scan}\n")
        f.write(f"# stride {stride} frames_total {frames_total} frames_selected {frames_selected} "
                f"poses_written {len(index)} skipped_nonfinite {skipped}\n")
        f.write("# columns: frame_index then the 4x4 camera_to_world matrix, row-major, "
                "axis-aligned frame\n")
        for i, m in zip(index, aligned):
            f.write(str(int(i)) + " " + " ".join(f"{v:.9g}" for v in m.reshape(-1)) + "\n")
    os.replace(tmp, path)


def read_poses(path: str) -> Dict[str, Any]:
    """Read a file written by :func:`write_poses`."""
    meta: Dict[str, Any] = {}
    idx, mats = [], []
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().rstrip("\n")
        if first != HEADER_MAGIC:
            raise ValueError(f"{path}: not a helix_sim real pose file")
        for line in f:
            if line.startswith("#"):
                tok = line[1:].split()
                if tok and tok[0] == "scan":
                    meta["scan"] = tok[1]
                elif tok and tok[0] == "stride":
                    for k, v in zip(tok[0::2], tok[1::2]):
                        meta[k] = int(v)
                continue
            tok = line.split()
            if not tok:
                continue
            if len(tok) != 17:
                raise ValueError(f"{path}: a pose line needs 17 numbers")
            idx.append(int(tok[0]))
            mats.append([float(x) for x in tok[1:]])
    meta["frame_index"] = np.asarray(idx, np.int64)
    meta["poses"] = np.asarray(mats, np.float64).reshape(-1, 4, 4)
    return meta


def export(scannet_root: str, scan: str, out: str, stride: int) -> Dict[str, int]:
    from datasets.scannet_sens import SensReader

    d = os.path.join(scannet_root, "scans", scan)
    alignment = read_axis_alignment(os.path.join(d, scan + ".txt"))
    with SensReader(os.path.join(d, scan + ".sens")) as reader:
        poses = reader.scan_poses()
    index, aligned, skipped = select_poses(poses, alignment, stride)
    selected = len(range(0, len(poses), stride))
    write_poses(out, scan, stride, len(poses), selected, index, aligned, skipped)
    return {"frames_total": int(len(poses)), "frames_selected": int(selected),
            "poses_written": int(len(index)), "skipped_nonfinite": int(skipped)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scannet-root", default=os.environ.get("HELIX_SIM_SCANNET_ROOT", ""))
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True, help="output text file")
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args(argv)
    if not args.scannet_root:
        ap.error("--scannet-root or HELIX_SIM_SCANNET_ROOT is required")
    stats = export(args.scannet_root, args.scan, args.out, args.stride)
    print(f"{args.scan}: {stats['poses_written']} poses written "
          f"(stride {args.stride}, {stats['frames_total']} frames, "
          f"{stats['skipped_nonfinite']} skipped as non-finite)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
