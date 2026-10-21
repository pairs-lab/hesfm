#!/usr/bin/env python3
"""No-kernel voxel-majority control for STONE, the Table I control on Table II.

Table~\\ref{tab:offroad} isolates the mapping layer with a control that
"accumulates the identical evidential input by voxel-majority vote at the map
resolution, with no kernel and no inference".  This builds the same control for
STONE and writes it in the --dump-map CSV format, so stone_eval.py scores it with
the identical evaluator, grid and queries as the HESFM row.  A difference between
the two rows is therefore the kernel inference alone, not the front-end.

Each inserted frame contributes one argmax label per point; points are binned at
the map resolution and each voxel takes the majority label.  No kernel, no
extrapolation: a voxel with no point gets no cell.
"""
from __future__ import annotations
import argparse, glob, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark.frame_format import read_frame                      # noqa: E402

DUMP_HEADER = "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("frames", help="frames dir written by stone_precompute.py")
    p.add_argument("--out", required=True, help="map_final.csv to write")
    p.add_argument("--map-voxel", type=float, default=0.4,
                   help="map resolution; STONE's released grid is 0.4 m")
    p.add_argument("--input-stride", type=int, default=5,
                   help="insert every K-th frame, matching the benchmark protocol")
    a = p.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.frames, "*.hbf")))[::a.input_stride]
    if not files:
        print(f"no .hbf frames under {a.frames}", file=sys.stderr)
        return 2

    votes: dict = {}
    n_pts = 0
    for f in files:
        fr = read_frame(f)
        xyz, alpha = fr["xyz"], fr["alpha"]
        if xyz.shape[0] == 0:
            continue
        lab = alpha.argmax(1).astype(np.int64)        # the front-end's own call
        idx = np.floor(xyz / a.map_voxel).astype(np.int64)
        n_pts += xyz.shape[0]
        C = alpha.shape[1]
        # one bincount per voxel, accumulated in a dict keyed by the exact index
        keys = [tuple(int(v) for v in r) for r in idx]
        for k, c in zip(keys, lab.tolist()):
            v = votes.get(k)
            if v is None:
                v = votes[k] = np.zeros(C, dtype=np.int32)
            v[c] += 1

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write(DUMP_HEADER + "\n")
        for (ix, iy, iz), v in votes.items():
            c = int(v.argmax())
            # centre of the voxel; conf = vote share; vacuity low so the
            # evaluator's vacuity gate never drops a control cell.
            x = (ix + 0.5) * a.map_voxel
            y = (iy + 0.5) * a.map_voxel
            z = (iz + 0.5) * a.map_voxel
            conf = float(v[c]) / float(v.sum())
            fh.write(f"{x:.6f},{y:.6f},{z:.6f},{c},{conf:.4f},0.0,0.0,0.0,0.0,-1\n")
    print(f"[control] {len(files)} frames, {n_pts} points -> {len(votes)} voxels -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
