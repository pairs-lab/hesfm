#!/usr/bin/env python3
"""
STONE voxel ground truth -> per-image 2D traversability labels (point lists).

STONE publishes no 2D semantic annotation, only `gts/<scene>/<token>/labels.npz`
(200x200x16 uint8, 0.4 m, ego frame).  This derives the 2D supervision an RGB
front-end needs: label each LiDAR return by the voxel it falls in, project it
into each of the six cameras, drop occluded returns, and store the surviving
`(u, v, class)` triples -- one `.npz` per image, ~75 KiB.

A *point list* is stored, not a dense PNG, because the label has to survive
`--ds-factor` and scale jitter: resizing a sparse mask with nearest neighbour by
2 discards ~3/4 of the supervision, while the loader scatters the point list
**after** the geometric transform and keeps every point at every scale.

The geometry lives in `scripts/datasets/stone_traversability.py` and is shared
with the loader's on-the-fly path, so the two cannot drift.

    PY=~/.venvs/edl-train/bin/python
    # smoke test: 20 keyframes, 6 cameras, with a report
    $PY scripts/benchmark/stone_precompute_labels.py --split val --stride 1 \
        --max-keyframes 20 --out /tmp/stone_labels_probe --workers 8
    # the real thing: 1 Hz of the train split
    $PY scripts/benchmark/stone_precompute_labels.py --split train --stride 10 \
        --out ~/hesfm_dataset/STONE_labels/train_s10 --workers 20

Writes into `--out`:
    <scene>/<token>__<CAM>.npz    u (uint16), v (uint16), c (uint8), size (2x int32)
    index.json                    the fingerprint of the settings + the file list
    stats.json                    drop rates and per-class counts, for the report

`index.json` refuses an incompatible re-run into the same directory rather than
mixing two label definitions (`--overwrite` recomputes).

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from datasets import stone_traversability as st  # noqa: E402

DEFAULT_ROOT = "~/hesfm_dataset/STONE"
FINGERPRINT_KEYS = ("split", "stride", "cameras", "reject_occluded",
                    "occl_cell", "occl_margin", "min_depth", "grid", "voxel",
                    "pc_min", "class_names")

_CFG: Dict[str, Any] = {}


def _init(cfg: Dict[str, Any]) -> None:
    global _CFG
    _CFG = cfg


def _one(task: Tuple[int, str]) -> Dict[str, Any]:
    """Worker: derive and write one keyframe's six (or fewer) label files."""
    n, _ = task
    root = _CFG["root"]
    info = _CFG["infos"][n]
    out = _CFG["out"]
    rec: Dict[str, Any] = {"token": info["token"], "scene": info["scene_name"],
                           "cams": {}}
    xyz = st.load_scan(root, info)
    lab = st.point_labels(root, info, xyz)
    rec["n_points"] = int(len(xyz))
    rec["n_labelled"] = int((lab != st.STONE4_IGNORE_INDEX).sum())
    for cam in _CFG["cameras"]:
        entry = info["cams"][cam]
        from PIL import Image
        with Image.open(st.resolve(root, entry["data_path"])) as im:
            size = im.size
        u, v, depth, keep = st.project(xyz, entry, size, _CFG["min_depth"])
        keep &= lab != st.STONE4_IGNORE_INDEX
        n_in = int(keep.sum())
        n_occ = 0
        if _CFG["reject_occluded"] and n_in:
            occ = st.occlusion_mask(u[keep], v[keep], depth[keep], size,
                                    _CFG["occl_cell"], _CFG["occl_margin"])
            n_occ = int(occ.sum())
            idx = np.flatnonzero(keep)[occ]
            keep[idx] = False
        uu = u[keep].astype(np.uint16)
        vv = v[keep].astype(np.uint16)
        cc = lab[keep].astype(np.uint8)
        path = os.path.join(out, st.label_key(info, cam) + ".npz")
        st.save_points(path, uu, vv, cc, size)
        rec["cams"][cam] = {
            "size": list(size), "n_in_image": n_in, "n_occluded": n_occ,
            "n_kept": int(len(cc)),
            "counts": [int(x) for x in np.bincount(cc, minlength=4)[:4]],
            "bytes": int(os.path.getsize(path)),
        }
    return rec


def fingerprint(args, cameras: List[str]) -> Dict[str, Any]:
    return {
        "split": args.split, "stride": args.stride, "cameras": cameras,
        "reject_occluded": not args.no_occlusion_reject,
        "occl_cell": args.occl_cell, "occl_margin": args.occl_margin,
        "min_depth": args.min_depth,
        "grid": list(st.STONE_GRID), "voxel": st.STONE_VOXEL,
        "pc_min": [float(x) for x in st.STONE_PC_MIN],
        "class_names": list(st.STONE4_NAMES),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT, help="STONE dataset root")
    p.add_argument("--split", choices=sorted(st.SPLIT_PKL), default="train")
    p.add_argument("--stride", type=int, default=10,
                   help="keep every n-th keyframe per scene (raw rate 10.01 Hz)")
    p.add_argument("--cameras", nargs="+", default=list(st.STONE_CAMERAS))
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-keyframes", type=int, default=None)
    p.add_argument("--min-depth", type=float, default=0.5,
                   help="reject returns closer than this to the camera")
    p.add_argument("--no-occlusion-reject", action="store_true",
                   help="keep returns hidden behind a nearer surface (NOT advised: "
                        "4.9 %% of projected points on average, 18.6 %% at worst)")
    p.add_argument("--occl-cell", type=int, default=8,
                   help="pixel block for the nearest-depth test")
    p.add_argument("--occl-margin", type=float, default=1.0,
                   help="metres behind the block's nearest return before a point "
                        "counts as occluded")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    root = os.path.expanduser(args.root)
    out = os.path.expanduser(args.out)
    bad = [c for c in args.cameras if c not in st.STONE_CAMERAS]
    if bad:
        print(f"unknown cameras {bad}; have {list(st.STONE_CAMERAS)}", file=sys.stderr)
        return 2
    fp = fingerprint(args, list(args.cameras))

    idx_path = os.path.join(out, "index.json")
    if os.path.exists(idx_path) and not args.overwrite:
        old = json.load(open(idx_path))
        if {k: old.get("fingerprint", {}).get(k) for k in FINGERPRINT_KEYS} != fp:
            print(f"{idx_path} was written with different settings; refusing to "
                  f"mix label definitions. Use --overwrite or another --out.",
                  file=sys.stderr)
            return 3
        print(f"{idx_path} already matches these settings "
              f"({old.get('n_images')} images); nothing to do.")
        return 0

    infos = st.stride_infos(st.load_infos(root, args.split), args.stride)
    if args.max_keyframes:
        infos = infos[:args.max_keyframes]
    os.makedirs(out, exist_ok=True)
    cfg = dict(root=root, infos=infos, out=out, cameras=list(args.cameras),
               min_depth=args.min_depth,
               reject_occluded=not args.no_occlusion_reject,
               occl_cell=args.occl_cell, occl_margin=args.occl_margin)
    tasks = [(n, "") for n in range(len(infos))]
    print(f"== STONE labels | split {args.split} | stride {args.stride} | "
          f"{len(infos)} keyframes x {len(args.cameras)} cams = "
          f"{len(infos) * len(args.cameras)} images | {args.workers} workers ==")

    t0 = time.time()
    recs: List[Dict[str, Any]] = []
    if args.workers > 1:
        with Pool(args.workers, initializer=_init, initargs=(cfg,)) as pool:
            for k, rec in enumerate(pool.imap_unordered(_one, tasks, chunksize=4), 1):
                recs.append(rec)
                if k % 200 == 0 or k == len(tasks):
                    el = time.time() - t0
                    print(f"  {k}/{len(tasks)} keyframes  {el:.0f}s  "
                          f"{k / max(el, 1e-9):.1f} kf/s  "
                          f"eta {(len(tasks) - k) / max(k / max(el, 1e-9), 1e-9) / 60:.1f} min",
                          flush=True)
    else:
        _init(cfg)
        for k, t in enumerate(tasks, 1):
            recs.append(_one(t))
            if k % 20 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} keyframes {time.time() - t0:.0f}s", flush=True)
    wall = time.time() - t0

    n_img = sum(len(r["cams"]) for r in recs)
    n_in = sum(c["n_in_image"] for r in recs for c in r["cams"].values())
    n_occ = sum(c["n_occluded"] for r in recs for c in r["cams"].values())
    n_kept = sum(c["n_kept"] for r in recs for c in r["cams"].values())
    nbytes = sum(c["bytes"] for r in recs for c in r["cams"].values())
    counts = np.zeros(len(st.STONE4_NAMES), dtype=np.int64)
    for r in recs:
        for c in r["cams"].values():
            counts += np.asarray(c["counts"], dtype=np.int64)
    pts = sum(r["n_points"] for r in recs)
    labelled = sum(r["n_labelled"] for r in recs)
    stats = {
        "fingerprint": fp, "keyframes": len(recs), "images": n_img,
        "wall_seconds": wall, "keyframes_per_second": len(recs) / max(wall, 1e-9),
        "scan_points_total": int(pts),
        "scan_points_labelled_frac": float(labelled / max(pts, 1)),
        "projected_in_image_total": int(n_in),
        "occluded_frac_of_projected": float(n_occ / max(n_in, 1)),
        "kept_total": int(n_kept),
        "kept_per_image_mean": float(n_kept / max(n_img, 1)),
        "class_counts": [int(v) for v in counts],
        "class_share": [float(v) for v in (counts / max(counts.sum(), 1))],
        "class_names": list(st.STONE4_NAMES),
        "bytes_total": int(nbytes),
        "bytes_per_image_mean": float(nbytes / max(n_img, 1)),
    }
    with open(os.path.join(out, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    with open(idx_path, "w") as fh:
        json.dump({"fingerprint": fp, "n_images": n_img,
                   "files": sorted(st.label_key(i, c) + ".npz"
                                   for i in infos for c in args.cameras)}, fh)

    print(f"\n== {n_img} label files, {nbytes / 2**20:.1f} MiB "
          f"({stats['bytes_per_image_mean'] / 1024:.1f} KiB/image) in {wall:.0f}s "
          f"({stats['keyframes_per_second']:.1f} kf/s) ==")
    print(f"   scan points labelled by the voxel GT: "
          f"{stats['scan_points_labelled_frac'] * 100:.2f} %")
    print(f"   of the returns that project into an image, occluded and dropped: "
          f"{stats['occluded_frac_of_projected'] * 100:.2f} %")
    print(f"   kept per image: {stats['kept_per_image_mean']:.0f} points")
    print("   class share: " + "  ".join(
        f"{n}={s * 100:.2f}%" for n, s in zip(st.STONE4_NAMES, stats["class_share"])))
    print(f"   stats -> {os.path.join(out, 'stats.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
