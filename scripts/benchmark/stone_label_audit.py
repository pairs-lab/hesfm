#!/usr/bin/env python3
"""
Audit the STONE 2D-label derivation. Every claim about STONE label quality in
the run notes comes from this script; re-run it to re-measure.

    PY=~/.venvs/edl-train/bin/python
    $PY scripts/benchmark/stone_label_audit.py --keyframes 30 --json audit.json

Checks, in order:

  A  frame / axis order    which frame the released voxel grid lives in. The
                           ego-frame lookup with axis order (x, y, z) must leave
                           far fewer returns on 255 than the LiDAR frame or a
                           (y, x, z) transpose, or the whole derivation is wrong.
  B  yield                 share of a scan the voxel GT can label at all.
  C  projection model      whether the released JPEGs are rectified: compares a
                           plain pinhole projection with Brown-Conrady using
                           `v1.0-trainval/calibrated_sensor.json`
                           `distortion_coefficients`, scored by how much image
                           edge energy sits on projected label boundaries.
  D  occlusion             share of in-image returns hidden behind a nearer one.
  E  densification         hold-out test: seed 80 % of an image's label points,
                           fill nearest-seed, score the other 20 %. This is the
                           number that decides sparse-vs-dense training, and it
                           is OPTIMISTIC: it can only be measured where another
                           return exists, never on sky, glass or beyond 40 m.
  F  elevated ground       share of 'traversable' / 'potentially traversable'
                           returns sitting well above the lowest occupied voxel
                           of their own column. STONE's volume is a static
                           aggregate, so a person standing on a path is labelled
                           driveable surface head to toe; this bounds that error.

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from datasets import stone_traversability as st  # noqa: E402


def _grid(root: str, info: dict) -> np.ndarray:
    with np.load(os.path.join(root, "gts", info["scene_name"], info["token"],
                              "labels.npz")) as z:
        return z["label"]


def _voxel_index(root: str, info: dict, xyz: np.ndarray, frame: str):
    if frame == "ego":
        rot = st.quat_to_rot(info["lidar2ego_rotation"])
        trs = np.asarray(info["lidar2ego_translation"], np.float32)
        p = xyz @ rot.T + trs
    else:
        p = xyz
    idx = np.floor((p - st.STONE_PC_MIN) / st.STONE_VOXEL).astype(np.int32)
    ing = np.all((idx >= 0) & (idx < np.asarray(st.STONE_GRID, np.int32)), axis=1)
    return idx, ing


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="~/hesfm_dataset/STONE")
    ap.add_argument("--split", choices=sorted(st.SPLIT_PKL), default="train")
    ap.add_argument("--keyframes", type=int, default=30,
                    help="random keyframes, drawn one per scene first")
    ap.add_argument("--cameras", nargs="+",
                    default=["CAM_FRONT", "CAM_BACK_LEFT"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--viz", default=None,
                    help="write a pinhole-over-Brown-Conrady overlay of the first "
                         "keyframe here. Check C with your eyes as well as the "
                         "ratio: the wrong model lifts the whole cloud into the "
                         "sky and the silhouettes stop tracing objects.")
    a = ap.parse_args(argv)
    root = os.path.expanduser(a.root)
    random.seed(a.seed)

    infos = st.stride_infos(st.load_infos(root, a.split), 200)   # 1 per scene
    random.shuffle(infos)
    infos = infos[:a.keyframes]

    # distortion coefficients, keyed by channel
    sens = json.load(open(os.path.join(root, "v1.0-trainval", "sensor.json")))
    t2c = {s["token"]: s["channel"] for s in sens}
    calib = json.load(open(os.path.join(root, "v1.0-trainval",
                                        "calibrated_sensor.json")))
    dist = {t2c[r["sensor_token"]]: np.asarray(r["distortion_coefficients"], float)
            for r in calib if t2c.get(r["sensor_token"], "").startswith("CAM")}

    from scipy.ndimage import sobel

    out: Dict[str, Any] = {"keyframes": len(infos), "split": a.split,
                           "cameras": list(a.cameras)}
    A = {k: [] for k in ("ego_xyz", "ego_yxz", "lidar_xyz")}
    yield_ = []
    edge = {"pinhole": [], "brown_conrady": []}
    occl, dens_acc, dens_cov = [], [], []
    elev_tot = np.zeros(len(st.STONE4_NAMES), np.int64)
    elev_hi = np.zeros(len(st.STONE4_NAMES), np.int64)

    for n, info in enumerate(infos, 1):
        g = _grid(root, info)
        xyz = st.load_scan(root, info)
        # --- A, B
        for name, frame, grid in (("ego_xyz", "ego", g),
                                  ("ego_yxz", "ego", g.transpose(1, 0, 2)),
                                  ("lidar_xyz", "lidar", g)):
            idx, ing = _voxel_index(root, info, xyz, frame)
            v = grid[idx[ing, 0], idx[ing, 1], idx[ing, 2]]
            A[name].append(float((v == 255).mean()))
        lab = st.point_labels(root, info, xyz)
        yield_.append(float((lab != st.STONE4_IGNORE_INDEX).mean()))

        # --- F  elevated ground classes
        idx, ing = _voxel_index(root, info, xyz, "ego")
        occ = (g >= 1) & (g <= 3)
        first = np.where(occ.any(2), occ.argmax(2), 32767).astype(np.int32)
        ix = idx[ing]
        cls = lab[ing]
        above = ix[:, 2] - first[ix[:, 0], ix[:, 1]]
        for c in range(len(st.STONE4_NAMES)):
            m = cls == c
            elev_tot[c] += int(m.sum())
            elev_hi[c] += int((m & (above >= 2)).sum())      # >= 0.8 m

        for cam in a.cameras:
            c = info["cams"][cam]
            im = Image.open(st.resolve(root, c["data_path"])).convert("L")
            w, h = im.size
            gray = np.asarray(im, float)
            grad = np.hypot(sobel(gray, 0), sobel(gray, 1))

            # --- C  pinhole vs Brown-Conrady
            for name, dc in (("pinhole", None), ("brown_conrady", dist[cam])):
                u, v = _project(xyz, c, dc)
                z = _depth(xyz, c)
                m = (z > 0.5) & (u >= 0) & (u < w) & (v >= 0) & (v < h) \
                    & (lab != st.STONE4_IGNORE_INDEX)
                edge[name].append(_edge_ratio(grad, u[m], v[m], lab[m], w))

            # --- D  occlusion
            u, v, depth, keep = st.project(xyz, c, (w, h))
            keep &= lab != st.STONE4_IGNORE_INDEX
            if keep.sum():
                occ_m = st.occlusion_mask(u[keep], v[keep], depth[keep], (w, h))
                occl.append(float(occ_m.mean()))
                # --- E  densification hold-out, on the surviving points
                ui = u[keep][~occ_m].astype(np.int64)
                vi = v[keep][~occ_m].astype(np.int64)
                cc = lab[keep][~occ_m]
                acc, cov = _densify_holdout(ui, vi, cc, w, h)
                if acc is not None:
                    dens_acc.append(acc)
                    dens_cov.append(cov)
        if a.viz and n == 1:
            _write_viz(root, info, a.cameras[0], dist, lab, xyz, a.viz)
            print(f"  overlay -> {a.viz}")
        if n % 10 == 0:
            print(f"  {n}/{len(infos)} keyframes", flush=True)

    out["A_ignore255_share"] = {k: float(np.mean(v)) for k, v in A.items()}
    out["B_scan_labelled_share"] = float(np.mean(yield_))
    out["C_edge_ratio"] = {k: float(np.mean(v)) for k, v in edge.items()}
    out["D_occluded_share_of_in_image"] = float(np.mean(occl))
    out["E_densify_holdout_accuracy"] = float(np.mean(dens_acc))
    out["E_median_px_to_nearest_seed"] = float(np.mean(dens_cov))
    out["F_elevated_ground_share"] = {
        st.STONE4_NAMES[c]: float(elev_hi[c] / max(elev_tot[c], 1))
        for c in range(len(st.STONE4_NAMES)) if elev_tot[c]}

    print(f"\n== STONE label audit | {a.split} | {len(infos)} keyframes | "
          f"{len(a.cameras)} cameras ==")
    print("A  share of in-grid returns landing on 255 (lower = right frame):")
    for k, v in out["A_ignore255_share"].items():
        print(f"     {k:10s} {v * 100:6.2f} %")
    print(f"B  scan points the voxel GT labels: "
          f"{out['B_scan_labelled_share'] * 100:.2f} %")
    print("C  image edge energy on label boundaries / on all label cells "
          "(higher = the right projection):")
    for k, v in out["C_edge_ratio"].items():
        print(f"     {k:14s} {v:.4f}")
    print(f"D  in-image returns occluded by a nearer one: "
          f"{out['D_occluded_share_of_in_image'] * 100:.2f} %")
    print(f"E  nearest-seed densification, held-out 20 % of points: "
          f"{out['E_densify_holdout_accuracy'] * 100:.2f} % correct "
          f"(median {out['E_median_px_to_nearest_seed']:.1f} px from a filled "
          f"pixel to the point it copies; OPTIMISTIC -- unmeasurable where no "
          f"return exists at all)")
    print("F  ground-class returns >= 0.8 m above their column's lowest "
          "occupied voxel:")
    for k, v in out["F_elevated_ground_share"].items():
        print(f"     {k:24s} {v * 100:6.2f} %")
    if a.json:
        with open(os.path.expanduser(a.json), "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\n   -> {a.json}")
    return 0


def _write_viz(root, info, camera, dist, lab, xyz, path):
    """Pinhole (top) over Brown-Conrady (bottom), points coloured by class."""
    cam = info["cams"][camera]
    im = Image.open(st.resolve(root, cam["data_path"])).convert("RGB")
    w, h = im.size
    base = np.asarray(im).copy()
    pal = np.asarray(st.STONE4_PALETTE, np.uint8)
    tiles = []
    for dc in (None, dist[camera]):
        img = base.copy()
        u, v = _project(xyz, cam, dc)
        z = _depth(xyz, cam)
        m = ((z > 0.5) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
             & (lab != st.STONE4_IGNORE_INDEX))
        ui, vi, cl = u[m].astype(int), v[m].astype(int), lab[m]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                img[np.clip(vi + dy, 0, h - 1), np.clip(ui + dx, 0, w - 1)] = pal[cl]
        tiles.append(Image.fromarray(img).resize((w // 2, h // 2)))
    out = Image.new("RGB", (w // 2, h))
    out.paste(tiles[0], (0, 0))
    out.paste(tiles[1], (0, h // 2))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    out.save(path, quality=88)


def _depth(xyz, cam):
    rot = np.asarray(cam["sensor2lidar_rotation"], np.float32)
    trs = np.asarray(cam["sensor2lidar_translation"], np.float32)
    return ((xyz - trs) @ rot)[:, 2]


def _project(xyz, cam, dc):
    rot = np.asarray(cam["sensor2lidar_rotation"], np.float32)
    trs = np.asarray(cam["sensor2lidar_translation"], np.float32)
    k = np.asarray(cam["cam_intrinsic"], np.float32)
    pc = (xyz - trs) @ rot
    z = np.where(pc[:, 2] > 1e-6, pc[:, 2], 1e-6)
    x, y = pc[:, 0] / z, pc[:, 1] / z
    if dc is not None:
        k1, k2, p1, p2, k3 = dc
        # points behind / beside the camera give an enormous r2 whose cube
        # overflows float32; they are discarded by the in-image mask anyway.
        r2 = np.clip(x * x + y * y, 0.0, 1e4)
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        x, y = (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y)
    return k[0, 0] * x + k[0, 2], k[1, 1] * y + k[1, 2]


def _edge_ratio(grad, u, v, lab, w, cell: int = 16):
    """Mean edge energy at multi-class cells / at all occupied cells."""
    if len(u) < 100:
        return float("nan")
    cw = (w + cell - 1) // cell
    cid = (v.astype(np.int64) // cell) * cw + (u.astype(np.int64) // cell)
    order = np.argsort(cid)
    cid, cl = cid[order], lab[order]
    uniq, start = np.unique(cid, return_index=True)
    lo = np.minimum.reduceat(cl, start)
    hi = np.maximum.reduceat(cl, start)
    bnd = uniq[lo != hi]
    if not len(bnd):
        return float("nan")
    ay, ax = (uniq // cw) * cell + cell // 2, (uniq % cw) * cell + cell // 2
    by, bx = (bnd // cw) * cell + cell // 2, (bnd % cw) * cell + cell // 2
    return float(grad[by, bx].mean() / max(grad[ay, ax].mean(), 1e-9))


def _densify_holdout(ui, vi, cc, w, h, seed_frac: float = 0.8):
    from scipy.ndimage import distance_transform_edt
    if len(ui) < 5000:
        return None, None
    idx = np.random.permutation(len(ui))
    k = int(seed_frac * len(idx))
    s, p = idx[:k], idx[k:]
    mask = np.zeros((h, w), bool)
    lab = np.zeros((h, w), np.uint8)
    mask[vi[s], ui[s]] = True
    lab[vi[s], ui[s]] = cc[s]
    dist, (iy, ix) = distance_transform_edt(~mask, return_distances=True,
                                            return_indices=True)
    pred = lab[iy, ix][vi[p], ui[p]]
    # how far a filled pixel typically is from the point whose label it copies
    return float((pred == cc[p]).mean()), float(np.median(dist))


if __name__ == "__main__":
    raise SystemExit(main())
