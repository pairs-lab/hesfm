#!/usr/bin/env python3
"""
Does the KITTI-360 calibration chain actually place the LiDAR in the image?

KITTI-360 ships no per-point Velodyne semantic label, so the mapping reference
IS the 2-D annotation read at the projected pixel.  A wrong calibration chain
therefore cannot be caught by the usual "argmax vs LiDAR label" accuracy -- it
would silently relabel every point and the accuracy would stay high.  This
script tests the chain with signals that are independent of the annotation and
have a stated chance level, and re-runs each test with deliberately broken
chains to show the collapse.

Tests (a handful of frames, no model, no GPU):

A  pose redundancy   cam0_to_world.txt vs poses.txt @ cam_to_pose @ inv(R_rect).
                     The dataset states the same pose twice; the two readings
                     must agree.  Expected: mm and hundredths of a degree.
B  sky hit rate      fraction of in-image returns whose pixel is annotated
                     'sky' (id 23).  LiDAR returns never come from the sky, so
                     a correct chain gives ~0; chance = the sky pixel fraction
                     of the same images.
C  height AUC        area under the ROC of "-z in the LiDAR frame" as a
                     classifier of {road, sidewalk, terrain} against
                     {building, vegetation, pole, sign/light, fence}: ground
                     classes must be LOW and the rest HIGH.  Chance = 0.500.
                     This is the single-frame form of "the labels agree with
                     the image far better than chance".
D  road height       median and IQR of z for road-labelled returns; a correct
                     chain puts them on one plane ~1.7 m under the sensor.
E  cross-frame       the same 3-D points labelled from frame i and from a later
                     frame j.  Tests the camera chain AND the pose chain
                     together, because the points travel through
                     inv(T_velo_world[j]) @ T_velo_world[i].
                     Chance = sum_c p_c(i) p_c(j).
F  controls          B, C and E again with
                     (1) R_rect dropped (a 0.45 deg tilt),
                     (2) calib_cam_to_velo used un-inverted (sign error),
                     (3) a 2 deg yaw added to the extrinsic,
                     (4) the projection extrinsic inverted inside the
                         velo->world composition (an error that leaves every
                         single-frame test perfect and only breaks E),
                     (5) the image taken from a far-away frame (label shuffle).

Example
-------
  PY=~/.venvs/edl-train/bin/python
  $PY scripts/benchmark/kitti360_geometry_check.py --seq 10 --frames 8 \
      --stride 300 --viz-dir /tmp/k360_viz --json /tmp/k360_check.json

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import kitti360_lidar as kl  # noqa: E402
from datasets import kitti360_urban11 as k11  # noqa: E402

GROUND_CLASSES = [0, 1, 7]          # road, sidewalk, terrain
UPRIGHT_CLASSES = [2, 6, 4, 5, 3]   # building, vegetation, pole, sign/light, fence
SKY_ID = 23

# name -> (projection extrinsic T_velo_rect, invert it inside velo->world?)
CHAINS = ("shipped", "ctrl_no_rrect", "ctrl_cam2velo_not_inverted",
          "ctrl_yaw2deg", "ctrl_world_order_swapped")


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(a), 0.0, np.sin(a)],
                          [0.0, 1.0, 0.0],
                          [-np.sin(a), 0.0, np.cos(a)]])
    return T


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = np.array([[1.0, 0.0, 0.0],
                          [0.0, np.cos(a), -np.sin(a)],
                          [0.0, np.sin(a), np.cos(a)]])
    return T


def chain(calib: kl.SequenceCalib, name: str) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """(projection extrinsic, velo->world dict) for a named chain variant."""
    inv_cv = np.linalg.inv(calib.T_cam0_velo)
    if name == "shipped":
        T = calib.R_rect @ inv_cv
    elif name == "ctrl_no_rrect":
        T = inv_cv
    elif name == "ctrl_cam2velo_not_inverted":
        T = calib.R_rect @ calib.T_cam0_velo
    elif name == "ctrl_yaw2deg":
        T = rot_y(2.0) @ calib.R_rect @ inv_cv
    elif name == "ctrl_world_order_swapped":
        T = calib.R_rect @ inv_cv
    else:
        raise ValueError(name)
    right = np.linalg.inv(T) if name == "ctrl_world_order_swapped" else T
    velo_world = {i: P @ right for i, P in calib.T_rect_world.items()}
    return T, velo_world


def auc(scores: np.ndarray, positive: np.ndarray) -> float:
    """ROC AUC of ``scores`` for the boolean ``positive`` (ties averaged)."""
    n_pos = int(positive.sum())
    n_neg = int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i, r = 0, 1.0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (2.0 * r + (j - i)) / 2.0
        r += (j - i + 1)
        i = j + 1
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def read_semantic_ids(root: str, seq: str, frame: int) -> np.ndarray:
    import cv2
    path = k11.semantic_path(root, seq, frame)
    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if ids is None:
        raise ValueError(f"cannot read {path}")
    return ids[..., 0] if ids.ndim == 3 else ids


def gated_scan(root: str, seq: str, frame: int, min_range: float,
               max_range: float) -> Tuple[np.ndarray, int]:
    scan = kl.load_scan(kl.scan_path(root, seq, frame))
    xyz = scan[:, :3].astype(np.float64)
    rng = np.linalg.norm(xyz, axis=1)
    gate = rng >= min_range
    if max_range > 0:
        gate &= rng <= max_range
    return xyz[gate], int(scan.shape[0])


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_a_pose_redundancy(root: str, seq: str) -> Dict[str, Any]:
    calib_dir = os.path.join(root, "calibration")
    pers = kl.load_perspective(os.path.join(calib_dir, "perspective.txt"), 0)
    c2p = kl.load_cam_to_pose(os.path.join(calib_dir, "calib_cam_to_pose.txt"))
    sdir = kl.seq_dir(root, seq)
    poses = kl.load_indexed_poses(os.path.join(sdir, "poses.txt"))
    c2w = kl.load_indexed_poses(os.path.join(sdir, "cam0_to_world.txt"))
    common = sorted(set(poses) & set(c2w))
    R = pers["R_rect"]
    out: Dict[str, Any] = {
        "n_poses": len(poses), "n_cam0_to_world": len(c2w), "n_common": len(common),
        "frame_min": min(common), "frame_max": max(common),
        "R_rect_angle_deg": float(np.degrees(np.arccos(np.clip(
            (np.trace(R[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))}
    for name, M in (("poses@cam_to_pose", np.eye(4)),
                    ("poses@cam_to_pose@inv(R_rect)", np.linalg.inv(R))):
        dt, dr = [], []
        for f in common:
            A = poses[f] @ c2p["image_00"] @ M
            B = c2w[f]
            dt.append(np.linalg.norm(A[:3, 3] - B[:3, 3]))
            dr.append(np.degrees(np.arccos(np.clip(
                (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))))
        out[name] = {"max_translation_m": float(np.max(dt)),
                     "mean_translation_m": float(np.mean(dt)),
                     "max_rotation_deg": float(np.max(dr)),
                     "mean_rotation_deg": float(np.mean(dr))}
    return out


def per_frame_tests(calib: kl.SequenceCalib, root: str, seq: str, frame: int,
                    min_range: float, max_range: float, label_map: str,
                    zbuffer: bool) -> Dict[str, Dict[str, Any]]:
    """Tests B, C, D for every chain variant on one frame."""
    xyz_g, n_scan = gated_scan(root, seq, frame, min_range, max_range)
    ids_img = read_semantic_ids(root, seq, frame)
    sky_pixel_fraction = float((ids_img == SKY_ID).mean())

    res: Dict[str, Dict[str, Any]] = {}
    for name in CHAINS:
        T, _ = chain(calib, name)
        uv, mask, depth = kl.project_points(xyz_g, calib.P_rect, T,
                                            calib.img_w, calib.img_h)
        rec: Dict[str, Any] = {"n_scan": n_scan, "n_range": int(xyz_g.shape[0]),
                               "n_in_image": int(mask.sum()),
                               "sky_pixel_fraction": sky_pixel_fraction}
        if not mask.any():
            rec.update({"sky_hit_rate": float("nan"), "height_auc": float("nan")})
            res[name] = rec
            continue
        u, v = kl.pixel_indices(uv, calib.img_w, calib.img_h)
        z = xyz_g[mask][:, 2]
        if zbuffer:
            vis = kl.nearest_per_pixel(u, v, depth, calib.img_w)
            u, v, z = u[vis], v[vis], z[vis]
            rec["n_visible"] = int(vis.sum())
        raw = ids_img[v, u].astype(np.int64)
        lab = k11.semantic_to_urban11(raw, label_map)
        rec["sky_hit_rate"] = float((raw == SKY_ID).mean())
        g = np.isin(lab, GROUND_CLASSES)
        sel = g | np.isin(lab, UPRIGHT_CLASSES)
        rec["n_ground_or_upright"] = int(sel.sum())
        rec["height_auc"] = auc(-z[sel], g[sel]) if sel.any() else float("nan")
        road = lab == 0
        rec["n_road"] = int(road.sum())
        if road.any():
            zr = z[road]
            rec["road_z_median_m"] = float(np.median(zr))
            rec["road_z_iqr_m"] = float(np.percentile(zr, 75) - np.percentile(zr, 25))
        counts, n_ign = k11.class_histogram(lab)
        rec["label_counts"] = counts.tolist()
        rec["n_ignored"] = n_ign
        res[name] = rec
    return res


def cross_frame_test(calib: kl.SequenceCalib, root: str, seq: str, frame_i: int,
                     frame_j: int, min_range: float, max_range: float,
                     label_map: str, variant: str, zbuffer: bool,
                     shuffle_image: Optional[int] = None) -> Dict[str, Any]:
    """Test E: the same 3-D points labelled from frame i and from frame j."""
    T, velo_world = chain(calib, variant)
    xyz_g, _ = gated_scan(root, seq, frame_i, min_range, max_range)

    uv_i, mask_i, depth_i = kl.project_points(xyz_g, calib.P_rect, T,
                                              calib.img_w, calib.img_h)
    if not mask_i.any():
        return {"n_pair": 0}
    pts = xyz_g[mask_i]
    u_i, v_i = kl.pixel_indices(uv_i, calib.img_w, calib.img_h)
    if zbuffer:
        vis = kl.nearest_per_pixel(u_i, v_i, depth_i, calib.img_w)
        pts, u_i, v_i = pts[vis], u_i[vis], v_i[vis]
    lab_i = k11.semantic_to_urban11(
        read_semantic_ids(root, seq, frame_i)[v_i, u_i].astype(np.int64), label_map)

    T_ji = np.linalg.inv(velo_world[frame_j]) @ velo_world[frame_i]
    pts_j = kl.transform_points(T_ji, pts)
    uv_j, mask_j, depth_j = kl.project_points(pts_j, calib.P_rect, T,
                                             calib.img_w, calib.img_h)
    if not mask_j.any():
        return {"n_pair": 0}
    u_j, v_j = kl.pixel_indices(uv_j, calib.img_w, calib.img_h)
    li = lab_i[mask_j]
    if zbuffer:
        vis = kl.nearest_per_pixel(u_j, v_j, depth_j, calib.img_w)
        u_j, v_j, li = u_j[vis], v_j[vis], li[vis]
    img_frame = int(frame_j if shuffle_image is None else shuffle_image)
    lab_j = k11.semantic_to_urban11(
        read_semantic_ids(root, seq, img_frame)[v_j, u_j].astype(np.int64), label_map)

    ok = (li != 255) & (lab_j != 255)
    n = int(ok.sum())
    if n == 0:
        return {"n_pair": 0}
    a, b = li[ok].astype(np.int64), lab_j[ok].astype(np.int64)
    pa = np.bincount(a, minlength=11) / n
    pb = np.bincount(b, minlength=11) / n
    return {"frame_i": frame_i, "frame_j": frame_j, "image_frame": img_frame,
            "n_in_image_i": int(mask_i.sum()), "n_pair": n,
            "agreement": float((a == b).mean()), "chance": float(np.dot(pa, pb)),
            "baseline_distance_m": float(np.linalg.norm(T_ji[:3, 3]))}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=kl.DEFAULT_DATA_ROOT)
    p.add_argument("--seq", default="10")
    p.add_argument("--frames", type=int, default=8, help="annotated frames to test")
    p.add_argument("--stride", type=int, default=300,
                   help="spacing in the annotated-frame list between tested frames")
    p.add_argument("--pair-gap", type=int, default=10,
                   help="frames ahead for the cross-frame test (10 = ~1 s)")
    p.add_argument("--min-range", type=float, default=2.0)
    p.add_argument("--max-range", type=float, default=0.0)
    p.add_argument("--zbuffer", action="store_true",
                   help="keep only the nearest return per pixel before reading labels")
    p.add_argument("--label-map", choices=sorted(k11.LABEL_MAPS),
                   default=k11.DEFAULT_LABEL_MAP)
    p.add_argument("--pose-source", choices=kl.POSE_SOURCES, default="cam0_to_world")
    p.add_argument("--sweep", action="store_true",
                   help="perturb the extrinsic by +-2 deg and report the tests "
                        "at each angle (test G, sensitivity)")
    p.add_argument("--sweep-frames", type=int, default=4)
    p.add_argument("--viz-dir", default=None)
    p.add_argument("--json", default=None)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    root = os.path.expanduser(args.data_root)
    calib = kl.load_sequence_calib(root, args.seq, 0, args.pose_source)
    usable = kl.list_frames(root, args.seq, calib, annotated_only=True)
    if not usable:
        print("[check] no usable frames", file=sys.stderr)
        return 2
    sel = usable[::max(1, args.stride)][:args.frames]

    print(f"[check] seq={calib.seq} pose_source={args.pose_source} "
          f"image={calib.img_w}x{calib.img_h} label_map={args.label_map} "
          f"zbuffer={args.zbuffer}")
    print(f"[check] annotated frames with scan+image+pose: {len(usable)} "
          f"(first {usable[0]}, last {usable[-1]}); testing {len(sel)}: {sel}")

    out: Dict[str, Any] = {"seq": calib.seq, "pose_source": args.pose_source,
                           "label_map": args.label_map, "zbuffer": bool(args.zbuffer),
                           "frames": sel, "n_usable_frames": len(usable),
                           "min_range": args.min_range, "max_range": args.max_range}

    print("\n=== A  pose redundancy (whole sequence) ===")
    a = test_a_pose_redundancy(root, args.seq)
    out["A_pose_redundancy"] = a
    print(f"  poses.txt rows {a['n_poses']}, cam0_to_world rows "
          f"{a['n_cam0_to_world']}, common {a['n_common']} "
          f"(frames {a['frame_min']}..{a['frame_max']})")
    for k in ("poses@cam_to_pose", "poses@cam_to_pose@inv(R_rect)"):
        r = a[k]
        print(f"  {k:<32} max |dt| {r['max_translation_m']:.2e} m   "
              f"max dR {r['max_rotation_deg']:.4f} deg")
    print(f"  R_rect_00 own angle              {a['R_rect_angle_deg']:.4f} deg "
          "-> cam0_to_world is the RECTIFIED cam_0 frame")

    print("\n=== B/C/D  per-frame structure tests (mean over frames) ===")
    per_frame: Dict[str, List[Dict[str, Any]]] = {}
    for f in sel:
        for name, rec in per_frame_tests(calib, root, args.seq, f, args.min_range,
                                         args.max_range, args.label_map,
                                         args.zbuffer).items():
            per_frame.setdefault(name, []).append(dict(rec, frame=f))
    out["BCD_per_frame"] = per_frame
    print(f"  {'chain':<30}{'in-img':>8}{'sky%':>7}{'skyChance%':>12}"
          f"{'heightAUC':>11}{'roadZmed':>10}{'roadZiqr':>10}")
    summary: Dict[str, Dict[str, float]] = {}
    for name, recs in per_frame.items():
        def m(key: str) -> float:
            v = [r[key] for r in recs if key in r and not np.isnan(r[key])]
            return float(np.mean(v)) if v else float("nan")
        s = {k: m(k) for k in ("n_in_image", "sky_hit_rate", "sky_pixel_fraction",
                               "height_auc", "road_z_median_m", "road_z_iqr_m")}
        summary[name] = s
        print(f"  {name:<30}{s['n_in_image']:>8.0f}{100 * s['sky_hit_rate']:>7.2f}"
              f"{100 * s['sky_pixel_fraction']:>12.2f}{s['height_auc']:>11.3f}"
              f"{s['road_z_median_m']:>10.3f}{s['road_z_iqr_m']:>10.3f}")
    out["BCD_mean_over_frames"] = summary
    print("  (sky%: lower is better, chance = skyChance%.  heightAUC: 1.0 perfect, "
          "0.5 = chance.  roadZ in m in the LiDAR frame.)")

    print("\n=== E  cross-frame label consistency ===")
    uset = set(usable)
    pairs: List[Tuple[int, int]] = []
    for f in sel:
        j = next((g for g in usable if f + args.pair_gap <= g <= f + 3 * args.pair_gap),
                 None)
        if j is not None and j in uset:
            pairs.append((f, j))
    far = usable[len(usable) // 2]
    cross: Dict[str, List[Dict[str, Any]]] = {}
    for variant in list(CHAINS) + ["shuffled_image"]:
        recs = []
        for (i, j) in pairs:
            v = "shipped" if variant == "shuffled_image" else variant
            shuffle = None
            if variant == "shuffled_image":
                shuffle = far if abs(far - i) >= 500 else usable[0]
            r = cross_frame_test(calib, root, args.seq, i, j, args.min_range,
                                 args.max_range, args.label_map, v, args.zbuffer,
                                 shuffle)
            if r.get("n_pair"):
                recs.append(r)
        cross[variant] = recs
        if recs:
            ag = float(np.mean([r["agreement"] for r in recs]))
            ch = float(np.mean([r["chance"] for r in recs]))
            print(f"  {variant:<30} pairs {len(recs)}  n/pair "
                  f"{np.mean([r['n_pair'] for r in recs]):>7.0f}  baseline "
                  f"{np.mean([r['baseline_distance_m'] for r in recs]):>5.1f} m  "
                  f"agreement {100 * ag:>6.2f}%  chance {100 * ch:>6.2f}%  "
                  f"ratio {ag / max(ch, 1e-9):>5.2f}x")
    out["E_cross_frame"] = cross

    if args.sweep:
        print("\n=== G  sensitivity: perturb the extrinsic and watch the tests ===")
        print("  (if the shipped chain is right, every metric peaks at 0 deg)")
        angles = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
        base = chain(calib, "shipped")[0]
        sweep: Dict[str, List[Dict[str, Any]]] = {}
        fsub = sel[:args.sweep_frames]
        psub = pairs[:args.sweep_frames]
        for axis, rot in (("pitch_x", rot_x), ("yaw_y", rot_y)):
            rows = []
            for ang in angles:
                T = rot(ang) @ base
                sky, aucs = [], []
                for f in fsub:
                    xyz_g, _ = gated_scan(root, args.seq, f, args.min_range,
                                          args.max_range)
                    ids_img = read_semantic_ids(root, args.seq, f)
                    uv, mask, _ = kl.project_points(xyz_g, calib.P_rect, T,
                                                    calib.img_w, calib.img_h)
                    if not mask.any():
                        continue
                    u, v = kl.pixel_indices(uv, calib.img_w, calib.img_h)
                    raw = ids_img[v, u].astype(np.int64)
                    lab = k11.semantic_to_urban11(raw, args.label_map)
                    z = xyz_g[mask][:, 2]
                    sky.append(float((raw == SKY_ID).mean()))
                    g = np.isin(lab, GROUND_CLASSES)
                    s = g | np.isin(lab, UPRIGHT_CLASSES)
                    if s.any():
                        aucs.append(auc(-z[s], g[s]))
                vw = {i: P @ T for i, P in calib.T_rect_world.items()}
                ags = []
                for (i, j) in psub:
                    xyz_g, _ = gated_scan(root, args.seq, i, args.min_range,
                                          args.max_range)
                    uv_i, m_i, _ = kl.project_points(xyz_g, calib.P_rect, T,
                                                     calib.img_w, calib.img_h)
                    if not m_i.any():
                        continue
                    pts = xyz_g[m_i]
                    u_i, v_i = kl.pixel_indices(uv_i, calib.img_w, calib.img_h)
                    li = k11.semantic_to_urban11(
                        read_semantic_ids(root, args.seq, i)[v_i, u_i].astype(np.int64),
                        args.label_map)
                    T_ji = np.linalg.inv(vw[j]) @ vw[i]
                    uv_j, m_j, _ = kl.project_points(kl.transform_points(T_ji, pts),
                                                     calib.P_rect, T, calib.img_w,
                                                     calib.img_h)
                    if not m_j.any():
                        continue
                    u_j, v_j = kl.pixel_indices(uv_j, calib.img_w, calib.img_h)
                    lj = k11.semantic_to_urban11(
                        read_semantic_ids(root, args.seq, j)[v_j, u_j].astype(np.int64),
                        args.label_map)
                    a2 = li[m_j]
                    ok = (a2 != 255) & (lj != 255)
                    if ok.any():
                        ags.append(float((a2[ok] == lj[ok]).mean()))
                rows.append({"angle_deg": ang,
                             "sky_hit_rate": float(np.mean(sky)) if sky else None,
                             "height_auc": float(np.mean(aucs)) if aucs else None,
                             "cross_frame_agreement": float(np.mean(ags)) if ags else None})
            sweep[axis] = rows
            print(f"  {axis}: " + "  ".join(
                f"{r['angle_deg']:+.1f}deg sky {100 * r['sky_hit_rate']:.2f}% "
                f"auc {r['height_auc']:.3f} xf {100 * r['cross_frame_agreement']:.1f}%"
                for r in rows))
        out["G_sensitivity_sweep"] = sweep

    if args.viz_dir:
        import cv2
        os.makedirs(args.viz_dir, exist_ok=True)
        lut = k11.palette_bgr_lut()
        for f in sel[:3]:
            scan = kl.load_scan(kl.scan_path(root, args.seq, f))
            geom = kl.project_scan(calib, scan[:, :3], f, sel[0], args.min_range,
                                   args.max_range,
                                   "zbuffer" if args.zbuffer else "none")
            u, v = kl.pixel_indices(geom["uv"], calib.img_w, calib.img_h)
            lab = kl.gt_at_pixels(root, args.seq, f, u, v, args.label_map)
            bgr = cv2.imread(kl.image_path(root, args.seq, f), cv2.IMREAD_COLOR)
            order = np.argsort(-geom["depth"])
            col = lut[lab[order]]
            for dv in (-1, 0, 1):
                vv = np.clip(v[order] + dv, 0, calib.img_h - 1)
                for du in (-1, 0, 1):
                    uu = np.clip(u[order] + du, 0, calib.img_w - 1)
                    bgr[vv, uu] = col
            p = os.path.join(args.viz_dir, f"{f:010d}_proj.jpg")
            cv2.imwrite(p, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            print(f"[check] wrote {p}")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"[check] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
