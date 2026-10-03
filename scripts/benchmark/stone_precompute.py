#!/usr/bin/env python3
"""
STONE keyframes -> evidential traversability frames (.hbf) for tab:traversability.

The STONE twin of ``rellis_precompute.py`` / ``scannet_precompute.py``: same
``.hbf`` payload, same ``index.json`` schema, same fingerprint discipline, so
``src/tools/hesfm_benchmark.cpp`` consumes the output unchanged (it is
class-count agnostic -- it takes C and the class names from index.json).

Per keyframe of one scene:
  1. read the LiDAR sweep (``samples/LIDAR_TOP/*.pcd.bin``, float32 Nx5
     x,y,z,intensity,ring, ~230 k returns, in the LIDAR frame) and gate it by
     range (``--min-range`` 0.5 m removes the all-zero returns of the dense
     range image: 8 472 of 230 400 in the first keyframe of scene-0003);
  2. move every return into the keyframe's EGO frame with the info dict's
     ``lidar2ego_rotation`` (nuScenes quaternion, w,x,y,z) and
     ``lidar2ego_translation``;
  3. DERIVE the per-point label by looking the ego-frame point up in that
     keyframe's ``gts/<scene>/<token>/labels.npz`` voxel grid (see GRID below);
  4. attach a per-point Dirichlet alpha from ``--alpha-source`` (see ALPHA);
  5. write ``<out>/<ordinal>.hbf``; ``<out>/index.json`` lists the keyframes in
     playback order WITH their ego poses, and ``<out>/precompute_stats.json``
     holds the sanity statistics.

GRID (the one STONE actually released, not the one its paper describes)
----------------------------------------------------------------------
``labels.npz`` holds key ``label``, shape (200, 200, 16), uint8, indexed
[x, y, z] over the ego-frame box [-40, -40, -1] .. [40, 40, 5.4] at 0.4 m:

    ijk = floor((xyz_ego - [-40, -40, -1]) / 0.4),  valid in [0,200)x[0,200)x[0,16)

STONE's PAPER instead states 0.2 m over +-25.6 m. The two disagree; this script
uses the RELEASED grid and records it in index.json (``grid_origin``,
``voxel_size``, ``grid_dims``, ``released_grid_note``) so a table built from
these frames can say which grid it was scored on. Any claim about the 0.2 m /
+-25.6 m grid cannot be made from this data.

The frame and the axis order are not assumed, they are measured. Over the first
6 keyframes of val scene-0003 (1 382 400 returns, no range gate) the share of
returns whose voxel is 255 is:

    ego frame,   index [x,y,z]    9.10 %   <- used
    ego frame,   index [y,x,z]   36.22 %
    LIDAR frame, index [x,y,z]   58.51 %

so the ego frame with [x, y, z] indexing is the only reading that explains the
data (command and full output: see the verification log of the run report).

CLASSES (4, from ``v1.0-trainval/category.json``, checked at startup)
--------------------------------------------------------------------
    0  noise                   = free space / empty voxel   -> "free"
    1  flat.driveable_surface  = STONE fully traversable     -> "traversable"
    2  flat.other              = conditional traversable     -> "potentially_traversable"
    3  terrain.non_drivable    = non traversable / obstacle   -> "non_traversable"
    255 static.other           = ignored region              -> ignore

88.5 % of every released volume is 255, so most of the box is unscorable by
construction. A return is marked ignore (255) -- never dropped silently -- when

  * it falls outside the released box (counted as ``outside_grid``), or
  * its voxel carries 255 (counted as ``voxel_ignore``).

Class 0 is "free space / empty voxel (ignored in training)" per category.json,
yet 2.60 % of the returns of val scene-0003 land in a class-0 voxel (1 150 333 of
44 172 299 over all 200 keyframes, --min-range 0.5): a measurement and the
occupancy annotation disagreeing. ``--free-space keep`` (default) keeps
those points as class 0 so the disagreement stays visible and countable;
``--free-space ignore`` marks them 255. Either way C stays 4 in the payload.

ALPHA (``--alpha-source``)
-------------------------
STONE has no evidential segmentation checkpoint in this repo (``checkpoints/``
holds rellis7, offroad7 and sunrgbd37 heads only, none with 4 classes), so alpha
comes from a pluggable source:

  ``oracle``      alpha = 1 + evidence * onehot(derived label), evidence chosen
                  so the per-point vacuity C/S equals ``--oracle-vacuity``;
                  ignore points stay vacuous (alpha = 1, u = 1).
                  THIS IS A CEILING, NEVER A RESULT. The run stamps
                  ``is_oracle: true`` into index.json, sets ``checkpoint`` to
                  "oracle:gt-alpha" and writes an ``oracle_warning`` string, and
                  ``is_oracle`` is part of the fingerprint, so an oracle frame
                  set can never be extended by, or mistaken for, a checkpoint
                  run. Its point accuracy is 1.0 by construction.
  ``checkpoint``  the normal path: run an evidential segmentation checkpoint on
                  the keyframe's camera images, project every return into the
                  cameras (``cams[*].sensor2lidar_rotation/translation`` and
                  ``cam_intrinsic`` from the info dict), and gather alpha at the
                  pixel. UNTESTED END TO END: no 4-class STONE checkpoint
                  exists yet, so this path has only been smoke-tested with a
                  7-class RELLIS head under ``--allow-class-mismatch`` (which
                  exercises the geometry and the gather but produces alpha in
                  the wrong label space). It is refused by default when the
                  checkpoint's class count is not 4.
                  Occlusion IS rejected (fixed 2026-10-03): each camera's
                  projection is passed through the same
                  ``stone_traversability.occlusion_mask`` the 2-D label
                  generation uses, with the same (cell, margin) defaults, so a
                  return hidden behind a nearer surface does not take the alpha
                  of whatever that camera sees in front of it, and the training
                  labels and the inference gather cannot drift apart. A point
                  occluded in one camera can still be owned by another that sees
                  it. Worth 6.60 % of in-image returns on the train set. Disable
                  with ``--keep-occluded``; the choice is fingerprinted as
                  ``occlusion_filter`` and an absent key means "none".
  ``vacuous``     alpha = 1 everywhere (geometry / label check, no GPU, no
                  checkpoint, and no ground-truth leak).

WORLD FRAME (``--world-frame``)
------------------------------
``ego`` (default) writes xyz in each keyframe's OWN ego frame, which is the
frame the released labels live in, and puts the pose in index.json
(per-frame ``ego2global_rotation``/``ego2global_translation`` plus
``ego2world`` = a row-major 4x4 into the first keyframe's ego frame) so a mapper
can accumulate the scene itself. ``hesfm_benchmark.cpp`` does NOT apply poses --
it bins the .hbf payload as given -- so an ``ego`` frame set accumulated by that
tool today would stack all 200 keyframes on top of each other. ``first_ego``
pre-applies ``ego2world`` so the existing runner accumulates correctly; it sets
index.json ``world_frame`` to "first-pose-of-sequence", which is what the C++
provenance string already claims. The choice is fingerprinted.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  # ceiling frames for one val scene (what the VERIFY run below did):
  $PY scripts/benchmark/stone_precompute.py --scene scene-0003 \
      --alpha-source oracle --out /tmp/stone_scene0003_oracle
  # geometry / label check only, no GPU and no GT leak into alpha:
  $PY scripts/benchmark/stone_precompute.py --scene scene-0003 \
      --alpha-source vacuous --max-frames 5 --out /tmp/stone_vac
  # the normal path, once a 4-class STONE checkpoint exists:
  $PY scripts/benchmark/stone_precompute.py --scene scene-0003 \
      --alpha-source checkpoint --checkpoint checkpoints/<stone4>/last.pth \
      --fp16 --out frames/stone/scene-0003

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import rellis_precompute as rp              # noqa: E402
from datasets import stone_traversability as st           # noqa: E402
from benchmark.frame_format import (                       # noqa: E402
    frame_filename, index_path, make_index, read_frame, write_frame, write_index)

IGNORE = 255

# ---------------------------------------------------------------------------
# the grid STONE actually released
# ---------------------------------------------------------------------------
GRID_ORIGIN = (-40.0, -40.0, -1.0)
VOXEL_SIZE = 0.4
GRID_DIMS = (200, 200, 16)
GRID_EXTENT = tuple(GRID_ORIGIN[k] + VOXEL_SIZE * GRID_DIMS[k] for k in range(3))
RELEASED_GRID_NOTE = (
    "0.4 m voxels over [-40,-40,-1]..[40,40,5.4] in the keyframe EGO frame, "
    "as released in gts/<scene>/<token>/labels.npz (label, (200,200,16), uint8). "
    "STONE's paper states 0.2 m over +-25.6 m instead; the two disagree and "
    "these frames are the released grid.")

# ---------------------------------------------------------------------------
# classes
# ---------------------------------------------------------------------------
# The dataset's own category names for indices 0..3, in order, and the short
# names carried in index.json.  The order is the one thing that would silently
# invert the whole table, so it is checked against category.json at startup
# instead of being trusted.
STONE4_CATEGORY_NAMES = ("noise", "flat.driveable_surface", "flat.other",
                         "terrain.non_drivable")
STONE4_NAMES = ("free", "traversable", "potentially_traversable",
                "non_traversable")
NUM_STONE4 = len(STONE4_NAMES)
# free / traversable / potentially / non-traversable, for a BEV palette
STONE4_PALETTE = [[60, 60, 60], [0, 200, 0], [255, 200, 0], [220, 0, 0]]

GT_SOURCES = ("occ_voxel",)
ALPHA_SOURCES = ("oracle", "checkpoint", "vacuous")
WORLD_FRAMES = ("ego", "first_ego")
FREE_SPACE_MODES = ("keep", "ignore")
SPLITS = ("auto", "train", "val")
CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")

LIDAR_TAG = "lidar_top"          # index.json "lidar" slot

# index.json keys that describe how the .hbf payload was produced.  An existing
# frames dir may only be extended with identical values (same rule as
# rellis_precompute.FINGERPRINT_KEYS).  Keys that only select WHICH keyframes are
# written (--start/--stop/--step/--max-frames) are deliberately absent so that
# resuming a crashed run and extending a frame set still work.
FINGERPRINT_KEYS = ("sequence", "split", "lidar", "num_classes", "class_names",
                    "checkpoint", "checkpoint_sha256", "alpha_source",
                    "is_oracle", "oracle_vacuity", "scale", "fp16",
                    "min_range", "max_range", "keep_ignore", "free_space",
                    "gt_source", "pixel_gather", "world_frame_mode",
                    "world_pose_index", "grid_origin", "voxel_size",
                    "grid_dims", "cameras", "split_sha256", "category_sha256",
                    "semantic_transport", "occlusion_filter")

LEGACY_FINGERPRINT_DEFAULTS: Dict[str, Any] = {
    # Frame sets written before the occlusion filter existed were gathered with
    # no occlusion check at all, so that is what an absent key means.
    "occlusion_filter": "none",
}

DEFAULT_DATA_ROOT = os.environ.get("STONE_ROOT") or os.path.join(
    os.path.expanduser("~"), "hesfm_dataset", "STONE")

# path prefixes the released .pkl files carry; stripped before rebasing onto
# --data-root, which is where the data actually sits on this machine.
_PKL_PREFIXES = ("data/STONE_nus_dataset/", "data/stone/", "data/nuscenes/")


# ---------------------------------------------------------------------------
# dataset plumbing
# ---------------------------------------------------------------------------

def rebase(path: str, data_root: str) -> str:
    """A released-pkl path -> a path under ``data_root``.

    The .pkl files were written on the authors' machine and carry
    ``./data/STONE_nus_dataset/...`` prefixes; absolute paths pass through.
    """
    p = str(path).replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    for pref in _PKL_PREFIXES:
        if p.startswith(pref):
            p = p[len(pref):]
            break
    return p if os.path.isabs(p) else os.path.join(os.path.expanduser(data_root), p)


def split_pkl(data_root: str, split: str) -> str:
    return os.path.join(os.path.expanduser(data_root),
                        "bevdetv2-nuscenes_infos_{}.pkl".format(split))


def load_infos(data_root: str, split: str) -> List[Dict[str, Any]]:
    path = split_pkl(data_root, split)
    with open(path, "rb") as f:
        doc = pickle.load(f)
    if not isinstance(doc, dict) or "infos" not in doc:
        raise ValueError("{}: not a bevdetv2 infos pickle (no 'infos' key)".format(path))
    return list(doc["infos"])


def scene_keyframes(infos: Sequence[Dict[str, Any]], scene: str) -> List[Dict[str, Any]]:
    """The keyframes of one scene, in playback order (ascending timestamp)."""
    sel = [i for i in infos if str(i.get("scene_name")) == scene]
    sel.sort(key=lambda i: int(i["timestamp"]))
    return sel


def resolve_split(data_root: str, scene: str, want: str) -> Tuple[str, List[Dict[str, Any]]]:
    """(split, infos of that split) holding ``scene``.

    ``--split auto`` looks in val first (the benchmark split) and then train, so
    a scene name alone is enough and the resolved split is recorded.
    """
    order = (("val", "train") if want == "auto" else (want,))
    first_err = None
    for split in order:
        path = split_pkl(data_root, split)
        if not os.path.isfile(path):
            first_err = first_err or "missing split file {}".format(path)
            continue
        infos = load_infos(data_root, split)
        if any(str(i.get("scene_name")) == scene for i in infos):
            return split, infos
        first_err = first_err or "scene {} not in {}".format(scene, os.path.basename(path))
    raise ValueError(first_err or "scene {} not found".format(scene))


def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    """nuScenes quaternion (w, x, y, z) -> 3x3 rotation, normalised."""
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError("degenerate quaternion {!r}".format(list(q)))
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rt_to_mat4(rot: np.ndarray, trans: Sequence[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot
    m[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    return m


def ego2global_mat(info: Dict[str, Any]) -> np.ndarray:
    return rt_to_mat4(quat_to_rot(info["ego2global_rotation"]),
                      info["ego2global_translation"])


def load_sweep(path: str) -> np.ndarray:
    """``*.pcd.bin`` -> (N, 5) float32 x,y,z,intensity,ring in the LIDAR frame."""
    raw = np.fromfile(path, dtype=np.float32)
    if raw.size == 0 or raw.size % 5 != 0:
        raise ValueError("{}: {} float32 values, not a multiple of 5".format(path, raw.size))
    return raw.reshape(-1, 5)


def load_occ_labels(occ_dir: str) -> np.ndarray:
    """``<occ_path>/labels.npz`` -> the (200, 200, 16) uint8 ``label`` volume."""
    path = os.path.join(occ_dir, "labels.npz")
    with np.load(path) as z:
        if "label" not in z:
            raise ValueError("{}: no 'label' array (keys: {})".format(path, list(z.keys())))
        lab = np.asarray(z["label"])
    if lab.shape != GRID_DIMS:
        raise ValueError("{}: label shape {} != released grid {}".format(
            path, lab.shape, GRID_DIMS))
    if lab.dtype != np.uint8:
        lab = lab.astype(np.uint8)
    return lab


def load_category_names(data_root: str) -> Tuple[List[str], Dict[str, Any]]:
    """Short class names for 0..3 plus provenance, checked against category.json.

    The released ``v1.0-trainval/category.json`` is the authority on which index
    means which class.  A disagreement is fatal: a silently permuted class order
    would invert the traversability table rather than break it.
    """
    path = os.path.join(os.path.expanduser(data_root), "v1.0-trainval", "category.json")
    meta: Dict[str, Any] = {"category_json": path}
    if not os.path.isfile(path):
        warnings.warn("{}: absent; class order NOT verified".format(path))
        meta["category_sha256"] = "absent"
        meta["category_names_raw"] = list(STONE4_CATEGORY_NAMES)
        meta["category_verified"] = False
        return list(STONE4_NAMES), meta
    with open(path, "r") as f:
        rows = json.load(f)
    by_index: Dict[int, str] = {}
    for r in rows:
        by_index[int(r["index"])] = str(r["name"]).strip()
    for i, expect in enumerate(STONE4_CATEGORY_NAMES):
        got = by_index.get(i)
        if got != expect:
            raise ValueError(
                "{}: index {} is {!r}, this script's class order expects {!r}. "
                "The released class order changed; fix STONE4_CATEGORY_NAMES / "
                "STONE4_NAMES before producing any number.".format(path, i, got, expect))
    if IGNORE not in by_index:
        warnings.warn("{}: no index 255 entry; 255 is still treated as ignore".format(path))
    meta["category_sha256"] = rp.file_sha256(path)
    meta["category_names_raw"] = [by_index[i] for i in range(NUM_STONE4)]
    meta["category_ignore_name"] = by_index.get(IGNORE)
    meta["category_verified"] = True
    return list(STONE4_NAMES), meta


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def lidar_to_ego(xyz_lidar: np.ndarray, info: Dict[str, Any]) -> np.ndarray:
    """(N, 3) LIDAR-frame points -> (N, 3) float64 in the keyframe's EGO frame."""
    rot = quat_to_rot(info["lidar2ego_rotation"])
    trans = np.asarray(info["lidar2ego_translation"], dtype=np.float64).reshape(3)
    return np.asarray(xyz_lidar, dtype=np.float64) @ rot.T + trans


def range_gate(xyz_lidar: np.ndarray, min_range: float, max_range: float) -> np.ndarray:
    """Boolean keep-mask on the sensor-frame radius (finite points only).

    ``min_range`` 0.5 m is what removes the all-zero rows of STONE's dense
    range image (8 472 of 230 400 in the first keyframe of scene-0003); they
    would otherwise all be looked up in the voxel at the ego origin.
    """
    xyz = np.asarray(xyz_lidar, dtype=np.float64)
    keep = np.isfinite(xyz).all(axis=1)
    r = np.linalg.norm(xyz, axis=1)
    if min_range > 0.0:
        keep &= r >= float(min_range)
    if max_range and max_range > 0.0:
        keep &= r <= float(max_range)
    return keep


def voxel_lookup(xyz_ego: np.ndarray, label: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive the per-point label from the released ego-frame voxel grid.

    Returns ``(gt, inside, voxel_ignore)``:
      * ``gt`` (N,) uint8, 255 for every point that has no scorable voxel;
      * ``inside`` (N,) bool, the point is in [0,200)x[0,200)x[0,16);
      * ``voxel_ignore`` (N,) bool, inside the grid but the voxel carries 255.
    Nothing is dropped here -- the caller counts both reasons separately.
    """
    xyz = np.asarray(xyz_ego, dtype=np.float64)
    origin = np.asarray(GRID_ORIGIN, dtype=np.float64)
    dims = np.asarray(GRID_DIMS, dtype=np.int64)
    ijk = np.floor((xyz - origin) / VOXEL_SIZE).astype(np.int64)
    inside = np.all((ijk >= 0) & (ijk < dims), axis=1)
    gt = np.full(xyz.shape[0], IGNORE, dtype=np.uint8)
    sel = ijk[inside]
    gt[inside] = label[sel[:, 0], sel[:, 1], sel[:, 2]]
    voxel_ignore = inside & (gt == IGNORE)
    return gt, inside, voxel_ignore


def oracle_alpha(gt: np.ndarray, num_classes: int, vacuity: float) -> np.ndarray:
    """alpha = 1 + evidence * onehot(gt); ignore points stay vacuous.

    ``evidence`` is set so a labelled point's vacuity ``u = C / S`` equals
    ``vacuity``: S = C + evidence and u = C / S give evidence = C * (1/u - 1).
    This is a CEILING: the label is the answer the front-end is supposed to
    predict.
    """
    if not (0.0 < float(vacuity) <= 1.0):
        raise ValueError("--oracle-vacuity must be in (0, 1], got {}".format(vacuity))
    evidence = float(num_classes) * (1.0 / float(vacuity) - 1.0)
    alpha = np.ones((gt.shape[0], num_classes), dtype=np.float32)
    valid = (gt != IGNORE) & (gt < num_classes)
    if valid.any():
        alpha[valid, gt[valid].astype(np.int64)] += np.float32(evidence)
    return alpha


def oracle_evidence(num_classes: int, vacuity: float) -> float:
    return float(num_classes) * (1.0 / float(vacuity) - 1.0)


# ---------------------------------------------------------------------------
# camera projection (the --alpha-source checkpoint path)
# ---------------------------------------------------------------------------

def project_into_camera(xyz_lidar: np.ndarray, cam: Dict[str, Any],
                        width: int, height: int, min_depth: float = 0.5
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, ok, centrality, depth) of LIDAR-frame points in one STONE camera.

    ``sensor2lidar_rotation`` R and ``sensor2lidar_translation`` t map camera
    coordinates into the LiDAR frame (p_lidar = R p_cam + t), so the forward
    projection is p_cam = R^T (p_lidar - t) followed by ``cam_intrinsic``.
    ``centrality`` is max(|u-cx|/(w/2), |v-cy|/(h/2)); the caller gives a point
    to the camera that sees it most centrally, which is deterministic and keeps
    points away from lens edges when the FOVs overlap.  ``depth`` is z in the
    camera frame, which the caller needs for the occlusion test.
    """
    rot = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float64).reshape(3, 3)
    trans = np.asarray(cam["sensor2lidar_translation"], dtype=np.float64).reshape(3)
    k = np.asarray(cam["cam_intrinsic"], dtype=np.float64).reshape(3, 3)
    p = (np.asarray(xyz_lidar, dtype=np.float64) - trans) @ rot      # == rot.T @ (p - t)
    z = p[:, 2]
    ok = z > float(min_depth)
    zs = np.where(ok, z, 1.0)
    u = k[0, 0] * p[:, 0] / zs + k[0, 2]
    v = k[1, 1] * p[:, 1] / zs + k[1, 2]
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    ok &= (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    cx, cy = float(k[0, 2]), float(k[1, 2])
    centrality = np.maximum(np.abs(u - cx) / max(width * 0.5, 1.0),
                            np.abs(v - cy) / max(height * 0.5, 1.0))
    centrality = np.where(ok, centrality, np.inf)
    return (np.clip(ui, 0, width - 1), np.clip(vi, 0, height - 1), ok, centrality,
            z)


def alpha_from_cameras(seg: Any, info: Dict[str, Any], xyz_lidar: np.ndarray,
                       data_root: str, cameras: Sequence[str], num_classes: int,
                       reject_occluded: bool = True, occl_cell: int = 8,
                       occl_margin: float = 1.0,
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int], int]:
    """Run the checkpoint on each camera and gather alpha/RGB per point.

    Returns ``(alpha (N,C) f32, rgb (N,3) u8, seen (N,) bool, per-camera counts,
    n_occluded)``.  Points no camera sees keep alpha = 1 (vacuous) and rgb = 0;
    ``seen`` lets the caller count and report them instead of hiding them.

    ``reject_occluded`` applies ``stone_traversability.occlusion_mask`` per
    camera before ownership is decided, so a return hidden behind a nearer
    surface does not take the alpha of whatever that camera sees in front of it.
    A point occluded in one camera can still be owned by another that sees it,
    because the test runs inside each camera's own projection.  This is the same
    function and the same (cell, margin) the 2-D label generation uses, so the
    training labels and the inference gather cannot drift apart.  Measured at
    6.60 % of in-image returns on the STONE train set.
    """
    n = xyz_lidar.shape[0]
    alpha = np.ones((n, num_classes), dtype=np.float32)
    rgb = np.zeros((n, 3), dtype=np.uint8)
    best = np.full(n, np.inf)
    owner = np.full(n, -1, dtype=np.int64)
    uu = np.zeros(n, dtype=np.int64)
    vv = np.zeros(n, dtype=np.int64)
    sizes: Dict[int, Tuple[int, int]] = {}
    images: Dict[int, np.ndarray] = {}
    counts: Dict[str, int] = {}
    n_occluded = 0

    for ci, name in enumerate(cameras):
        cam = info["cams"].get(name)
        if cam is None:
            counts[name] = 0
            continue
        img = rp.load_image_rgb(rebase(cam["data_path"], data_root))
        if img is None:
            warnings.warn("cannot read {}".format(cam["data_path"]))
            counts[name] = 0
            continue
        h, w = img.shape[:2]
        images[ci] = img
        sizes[ci] = (w, h)
        u, v, ok, cen, depth = project_into_camera(xyz_lidar, cam, w, h)
        if reject_occluded and ok.any():
            occ = np.zeros_like(ok)
            occ[ok] = st.occlusion_mask(u[ok], v[ok], depth[ok], (w, h),
                                        cell=occl_cell, margin=occl_margin)
            n_occluded += int(occ.sum())
            ok = ok & ~occ
        take = ok & (cen < best)
        best[take] = cen[take]
        owner[take] = ci
        uu[take] = u[take]
        vv[take] = v[take]

    for ci, img in images.items():
        mine = owner == ci
        counts[cameras[ci]] = int(mine.sum())
        if not mine.any():
            continue
        a_full = seg.infer(img)
        alpha[mine] = seg.gather(a_full, uu[mine].astype(np.int64), vv[mine].astype(np.int64))
        rgb[mine] = img[vv[mine], uu[mine]]
        del a_full
    return alpha, rgb, owner >= 0, counts, n_occluded


# ---------------------------------------------------------------------------
# fingerprint (same rule as rellis_precompute, different key set)
# ---------------------------------------------------------------------------

def compare_fingerprint(old_index: Dict[str, Any], new_index: Dict[str, Any]
                        ) -> Tuple[List[str], List[str]]:
    """(mismatches, unknowns) between an existing index.json and this run."""
    mismatches: List[str] = []
    unknowns: List[str] = []
    for key in FINGERPRINT_KEYS:
        if key not in new_index:
            continue
        if key not in old_index:
            if key in LEGACY_FINGERPRINT_DEFAULTS:
                old = LEGACY_FINGERPRINT_DEFAULTS[key]
                if not rp._fingerprint_equal(old, new_index[key]):
                    mismatches.append("{}: {!r} (existing, assumed) != {!r} (requested)".format(
                        key, old, new_index[key]))
                continue
            unknowns.append(key)
            continue
        old, new = old_index[key], new_index[key]
        if rp._fingerprint_equal(old, new):
            continue
        if key == "checkpoint" and isinstance(old, str) and "/" not in old:
            if old == os.path.basename(str(new)):
                unknowns.append("checkpoint (legacy basename '%s')" % old)
                continue
        mismatches.append("{}: {!r} (existing) != {!r} (requested)".format(key, old, new))
    return mismatches, unknowns


def infos_fingerprint(path: str) -> str:
    """sha256 of a split .pkl: which keyframes exist is part of the provenance."""
    return rp.file_sha256(path)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------

class Stats(rp.Stats):
    """``rellis_precompute.Stats`` plus the grid-lookup counters.

    The parent keeps the confusion of argmax(alpha) vs the derived label; this
    adds the four numbers that say whether the lookup itself is sane: how many
    returns fell outside the released box, how many landed in a 255 voxel, how
    many landed in a class-0 (free space) voxel, and the full 256-bin histogram
    of the derived labels (255 included).
    """

    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.gt_hist = np.zeros(256, dtype=np.int64)
        self.n_outside = 0
        self.n_voxel_ignore = 0
        self.n_free = 0
        self.n_unseen = 0
        self.n_lookup = 0

    def add_frame(self, index: int, n_raw: Optional[int], n_range: Optional[int],
                  n_lookup: Optional[int], gt: np.ndarray, alpha: Optional[np.ndarray],
                  n_written: int, n_outside: Optional[int] = None,
                  n_voxel_ignore: Optional[int] = None, n_free: Optional[int] = None,
                  n_unseen: Optional[int] = None) -> Dict[str, Any]:
        self.gt_hist += np.bincount(np.asarray(gt, dtype=np.uint8), minlength=256)
        if n_lookup is not None:
            self.n_lookup += int(n_lookup)
            self.n_outside += int(n_outside or 0)
            self.n_voxel_ignore += int(n_voxel_ignore or 0)
            self.n_free += int(n_free or 0)
            self.n_unseen += int(n_unseen or 0)
        rec = super().add(index, n_raw, n_range, n_lookup, gt, alpha, n_written)
        rec.update({"n_outside_grid": n_outside, "n_voxel_ignore": n_voxel_ignore,
                    "n_free_space": n_free, "n_no_camera": n_unseen})
        return rec

    def summary(self, class_names: List[str],
                gt_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """``class_names`` names the alpha columns, ``gt_names`` the label ids.

        The two differ only under --allow-class-mismatch, where a foreign head's
        columns sit next to STONE's label ids on purpose, so each table is
        labelled with the space it actually lives in.
        """
        gt_names = list(gt_names if gt_names is not None else class_names)
        s = super().summary(class_names)
        # rename the parent's RELLIS-specific keys to what they mean here
        s["points_per_frame_lookup"] = s.pop("points_per_frame_in_image")
        s["fraction_gt_valid_lookup"] = s.pop("fraction_gt_valid_projected")
        nl = max(self.n_lookup, 1)
        nan = float("nan")
        s["points_looked_up"] = int(self.n_lookup)
        s["points_outside_grid"] = int(self.n_outside)
        s["points_voxel_ignore"] = int(self.n_voxel_ignore)
        s["points_free_space"] = int(self.n_free)
        s["points_no_camera"] = int(self.n_unseen)
        s["fraction_outside_grid"] = (self.n_outside / nl) if self.n_lookup else nan
        s["fraction_voxel_ignore"] = (self.n_voxel_ignore / nl) if self.n_lookup else nan
        s["fraction_ignored_total"] = (
            (self.n_outside + self.n_voxel_ignore) / nl) if self.n_lookup else nan
        s["fraction_free_space"] = (self.n_free / nl) if self.n_lookup else nan
        s["fraction_no_camera"] = (self.n_unseen / nl) if self.n_lookup else nan
        total = int(self.gt_hist.sum())
        s["gt_histogram"] = {
            (gt_names[i] if i < len(gt_names) else "id%d" % i): int(self.gt_hist[i])
            for i in range(256) if self.gt_hist[i] > 0 and i != IGNORE}
        s["gt_histogram"]["ignore(255)"] = int(self.gt_hist[IGNORE])
        s["gt_histogram_total"] = total
        s["gt_fraction"] = {k: (v / total if total else nan)
                            for k, v in s["gt_histogram"].items()}
        return s


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                   help="STONE root holding gts/, samples/, v1.0-trainval/ and the two "
                        "bevdetv2-nuscenes_infos_*.pkl (default: $STONE_ROOT or "
                        "~/hesfm_dataset/STONE)")
    p.add_argument("--scene", required=True, help="scene name, e.g. scene-0003")
    p.add_argument("--split", choices=SPLITS, default="auto",
                   help="which official split file to take the keyframes from "
                        "(default auto: val first, then train; the resolved split is "
                        "recorded in index.json and fingerprinted)")
    p.add_argument("--out", required=True, help="output frames dir (index.json + *.hbf)")

    p.add_argument("--alpha-source", choices=ALPHA_SOURCES, required=True,
                   help="oracle = alpha from the derived label (a CEILING, stamped "
                        "is_oracle=true); checkpoint = run an evidential segmentation "
                        "checkpoint on the keyframe's cameras (UNTESTED: no 4-class STONE "
                        "checkpoint exists yet); vacuous = alpha 1 (geometry check)")
    p.add_argument("--oracle-vacuity", type=float, default=0.1,
                   help="per-point vacuity C/S of an oracle point (default 0.1 -> "
                        "evidence 36 for C=4); ignore points stay fully vacuous")
    p.add_argument("--checkpoint", default=None,
                   help="evidential checkpoint for --alpha-source checkpoint")
    p.add_argument("--allow-class-mismatch", action="store_true",
                   help="let a checkpoint whose class count is not 4 write frames; the "
                        "alpha is then in the wrong label space and no number from those "
                        "frames means anything (smoke tests only)")
    p.add_argument("--keep-occluded", action="store_true",
                   help="do NOT reject returns hidden behind a nearer surface when "
                        "gathering alpha. Off by default: with a 360 deg six-camera "
                        "rig an occluded return otherwise takes the alpha of whatever "
                        "the camera sees in front of it (6.60 %% of in-image returns "
                        "on the train set). The choice is fingerprinted.")
    p.add_argument("--occl-cell", type=int, default=8,
                   help="occlusion test: pixel block over which the nearest return is "
                        "taken (default 8, same as the 2-D label generation)")
    p.add_argument("--occl-margin", type=float, default=1.0,
                   help="occlusion test: metres a return must sit behind its block's "
                        "nearest return to count as occluded (default 1.0)")
    p.add_argument("--cameras", default=",".join(CAMERAS),
                   help="comma-separated camera list for --alpha-source checkpoint")
    p.add_argument("--scale", type=float, default=0.5,
                   help="inference downscale (0.5 == training --ds-factor 2)")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="cuda:0")

    p.add_argument("--gt-source", choices=GT_SOURCES, default="occ_voxel",
                   help="only occ_voxel exists: the released ego-frame label volume read "
                        "at the point's own voxel (recorded in index.json and checked by "
                        "hesfm_benchmark against benchmark.gt_source)")
    p.add_argument("--free-space", choices=FREE_SPACE_MODES, default="keep",
                   help="what a return landing in a class-0 (free space / empty) voxel "
                        "becomes: keep = class 0 (default, keeps the disagreement "
                        "countable), ignore = 255")
    p.add_argument("--world-frame", choices=WORLD_FRAMES, default="ego",
                   help="ego (default) = each keyframe's own ego frame, the frame the "
                        "released labels live in, with the pose in index.json; first_ego "
                        "= pre-applied into the first keyframe's ego frame, which is what "
                        "hesfm_benchmark.cpp can accumulate today")

    p.add_argument("--start", type=int, default=0, help="first keyframe ordinal (0-based)")
    p.add_argument("--stop", type=int, default=None, help="exclusive keyframe ordinal bound")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--min-range", type=float, default=0.5,
                   help="drop returns closer than this (m); 0.5 kills the dense range "
                        "image's all-zero rows (default 0.5)")
    p.add_argument("--max-range", type=float, default=0.0,
                   help="drop returns farther than this (m); <= 0 = no limit")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keep-ignore", dest="keep_ignore", action="store_true", default=True,
                   help="keep gt==255 points, marked 255 (default; the runner decides)")
    g.add_argument("--drop-ignore", dest="keep_ignore", action="store_false",
                   help="drop gt==255 points before writing")
    p.add_argument("--overwrite", action="store_true",
                   help="recompute keyframes whose .hbf already exists (default: reuse "
                        "them when index.json says they were produced with these settings)")
    p.add_argument("--check-only", action="store_true",
                   help="validate <out>/index.json against these settings and the selected "
                        "keyframes, then exit (0 = usable as is, 3 = mismatch/incomplete)")
    p.add_argument("--index-every", type=int, default=20,
                   help="rewrite index.json every k keyframes (crash safety)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def select_keyframes(keyframes: List[Dict[str, Any]], start: int, stop: Optional[int],
                     step: int, max_frames: Optional[int]) -> List[Tuple[int, Dict[str, Any]]]:
    """[(ordinal, info)] after --start/--stop/--step/--max-frames.

    The ordinal is the keyframe's position in the full scene, so it is stable
    under subsetting: frame 000007.hbf is the eighth keyframe of the scene
    whether or not --step skipped the ones before it.
    """
    sel = [(i, info) for i, info in enumerate(keyframes)
           if i >= start and (stop is None or i < stop)]
    sel = sel[::max(1, step)]
    if max_frames is not None and max_frames >= 0:
        sel = sel[:max_frames]
    return sel


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    data_root = os.path.expanduser(args.data_root)

    if not os.path.isdir(data_root):
        print("[stone] data root not found: {}".format(data_root), file=sys.stderr)
        return 2
    try:
        split, infos = resolve_split(data_root, args.scene, args.split)
    except (OSError, ValueError) as e:
        print("[stone] {}".format(e), file=sys.stderr)
        return 2
    keyframes = scene_keyframes(infos, args.scene)
    if not keyframes:
        print("[stone] no keyframes for scene {} in split {}".format(args.scene, split),
              file=sys.stderr)
        return 2
    selected = select_keyframes(keyframes, args.start, args.stop, args.step, args.max_frames)
    if not selected:
        print("[stone] no keyframes selected", file=sys.stderr)
        return 2

    try:
        class_names, cat_meta = load_category_names(data_root)
    except (OSError, ValueError) as e:
        print("[stone] {}".format(e), file=sys.stderr)
        return 2

    # lidar2ego must be constant inside the scene, otherwise one index-level
    # extrinsic would misdescribe the frames it labels.
    l2e_rot = {tuple(np.round(np.asarray(i["lidar2ego_rotation"], dtype=np.float64), 12))
               for i in keyframes}
    l2e_tr = {tuple(np.round(np.asarray(i["lidar2ego_translation"], dtype=np.float64), 12))
              for i in keyframes}
    if len(l2e_rot) != 1 or len(l2e_tr) != 1:
        print("[stone] lidar2ego varies inside {} ({} rotations, {} translations); the "
              "per-point transform is still per-keyframe but index.json cannot carry one "
              "extrinsic for the scene.".format(args.scene, len(l2e_rot), len(l2e_tr)),
              file=sys.stderr)
        return 2

    cameras = [c.strip() for c in str(args.cameras).split(",") if c.strip()]
    unknown_cams = [c for c in cameras if c not in CAMERAS]
    if unknown_cams:
        print("[stone] unknown camera(s): {}".format(unknown_cams), file=sys.stderr)
        return 2

    # ---- provenance that needs no torch, so --check-only stays cheap --------
    is_oracle = args.alpha_source == "oracle"
    if args.alpha_source == "checkpoint":
        if not args.checkpoint:
            print("[stone] --alpha-source checkpoint needs --checkpoint", file=sys.stderr)
            return 2
        if not os.path.isfile(args.checkpoint):
            print("[stone] checkpoint not found: {}".format(args.checkpoint), file=sys.stderr)
            return 2
        prov = rp.checkpoint_provenance(args.checkpoint)
        if prov["checkpoint_kind"] == "best":
            print("[stone] NOTE: 'best.pth' is selected on a validation split; use last.pth "
                  "for numbers that go into a table.", file=sys.stderr)
        print("[stone] WARNING: --alpha-source checkpoint has never been run end to end on "
              "STONE (no 4-class STONE checkpoint exists in checkpoints/). Treat the first "
              "run as unvalidated.", file=sys.stderr)
    elif is_oracle:
        prov = {"checkpoint": "oracle:gt-alpha", "checkpoint_kind": "oracle",
                "checkpoint_sha256": "oracle"}
    else:
        prov = {"checkpoint": "none", "checkpoint_kind": "none", "checkpoint_sha256": "none"}

    semantic_transport = "oracle-onehot" if is_oracle else (
        "vacuous" if args.alpha_source == "vacuous" else "alpha")
    if args.alpha_source == "checkpoint":
        try:
            from evidential.ckpt_io import load_checkpoint as _lc
            if str(_lc(args.checkpoint).get("edl_mode", "vanilla")) == "flexible":
                semantic_transport = "alpha+tau*p"
        except Exception as exc:                       # pragma: no cover - provenance only
            print("[stone] WARNING: could not read edl_mode ({}); recording "
                  "semantic_transport='alpha'".format(exc), file=sys.stderr)

    num_classes = NUM_STONE4
    fingerprint: Dict[str, Any] = dict(prov)
    fingerprint.update({
        "sequence": args.scene, "split": split, "lidar": LIDAR_TAG,
        "num_classes": num_classes, "class_names": list(class_names),
        "alpha_source": args.alpha_source, "is_oracle": bool(is_oracle),
        "oracle_vacuity": (float(args.oracle_vacuity) if is_oracle else None),
        "scale": (float(args.scale) if args.alpha_source == "checkpoint" else None),
        "fp16": (bool(args.fp16) if args.alpha_source == "checkpoint" else None),
        "min_range": float(args.min_range), "max_range": float(args.max_range),
        "keep_ignore": bool(args.keep_ignore), "free_space": args.free_space,
        "gt_source": args.gt_source,
        "pixel_gather": ("round" if args.alpha_source == "checkpoint" else None),
        "world_frame_mode": args.world_frame, "world_pose_index": 0,
        "grid_origin": list(GRID_ORIGIN), "voxel_size": VOXEL_SIZE,
        "grid_dims": list(GRID_DIMS),
        "cameras": (cameras if args.alpha_source == "checkpoint" else None),
        "split_sha256": infos_fingerprint(split_pkl(data_root, split)),
        "category_sha256": cat_meta["category_sha256"],
        "semantic_transport": semantic_transport,
        # "none" == no occlusion rejection was applied to this frame set. That is
        # the truth for oracle and vacuous too: neither gathers from a camera, so
        # there is nothing to occlude. Keeping it a plain "none" rather than None
        # means a frame set written before this key existed (LEGACY default
        # "none") still compares equal to a new oracle/vacuous run, instead of
        # refusing to resume for a difference that does not exist.
        "occlusion_filter": (
            "zbuffer_cell{}_margin{:g}".format(args.occl_cell, args.occl_margin)
            if (args.alpha_source == "checkpoint" and not args.keep_occluded)
            else "none"),
    })

    old_index = rp.read_existing_index(args.out)
    if old_index is not None and args.overwrite:
        mism, _ = compare_fingerprint(old_index, fingerprint)
        stale = sorted({int(f.get("index", -1)) for f in old_index.get("frames", [])}
                       - {i for i, _ in selected})
        if mism and stale:
            print("[stone] --overwrite would leave {} keyframes of the previous settings "
                  "behind (first: {}) while index.json advertises the new ones. Select the "
                  "whole existing set (drop --max-frames/--start/--stop/--step) or write "
                  "into a fresh --out.".format(len(stale), stale[:5]), file=sys.stderr)
            for m in mism:
                print("[stone]   {}".format(m), file=sys.stderr)
            return 3
    if old_index is not None and not args.overwrite:
        mism, unknown = compare_fingerprint(old_index, fingerprint)
        if mism:
            print("[stone] REFUSING to mix frame sets: {} was written with different "
                  "settings:".format(index_path(args.out)), file=sys.stderr)
            for m in mism:
                print("[stone]   {}".format(m), file=sys.stderr)
            print("[stone] use a different --out, or --overwrite to recompute every "
                  "keyframe with the requested settings.", file=sys.stderr)
            return 3
        if unknown and not args.quiet:
            print("[stone] existing index.json predates these fields, cannot verify: "
                  + ", ".join(unknown), file=sys.stderr)

    if args.check_only:
        if old_index is None:
            print("[stone] --check-only: no index.json in {}".format(args.out), file=sys.stderr)
            return 3
        have = {int(f.get("index", -1)) for f in old_index.get("frames", [])}
        want = {i for i, _ in selected}
        missing, extra = sorted(want - have), sorted(have - want)
        print("[stone] --check-only: {} keyframes indexed, {} selected by these arguments "
              "({} missing, {} extra)".format(len(have), len(want), len(missing), len(extra)))
        if missing:
            print("[stone] index.json does not cover {} selected keyframes (first: {}); "
                  "rerun without --check-only.".format(len(missing), missing[:5]),
                  file=sys.stderr)
            return 3
        if extra and not args.quiet:
            print("[stone] note: index.json holds {} keyframes beyond the current "
                  "selection; the runner plays back the whole index.".format(len(extra)),
                  file=sys.stderr)
        return 0

    # ---- model -------------------------------------------------------------
    # What ends up in the payload. Equal to STONE's 4 classes unless a smoke test
    # forces a foreign head through --allow-class-mismatch, in which case
    # index.json must describe the columns that were actually written.
    payload_classes = num_classes
    payload_class_names = list(class_names)
    label_space_mismatch: Optional[str] = None

    seg = None
    if args.alpha_source == "checkpoint":
        seg = rp.EvidentialSegmenter(args.checkpoint, args.device, args.fp16, args.scale)
        prov["checkpoint_epoch"] = seg.ck.get("epoch")
        prov["checkpoint_val_miou"] = seg.ck.get("miou")
        prov["checkpoint_dataset"] = seg.ck.get("dataset")
        prov["checkpoint_backbone"] = seg.ck.get("backbone")
        prov["checkpoint_num_classes"] = int(seg.num_classes)
        prov["checkpoint_class_names"] = list(seg.class_names)
        if seg.num_classes != num_classes:
            msg = ("checkpoint has {} classes, STONE's released labels have {} "
                   "({}). The alpha columns would not be STONE classes and no number "
                   "from these frames would mean anything.".format(
                       seg.num_classes, num_classes, ", ".join(class_names)))
            if not args.allow_class_mismatch:
                print("[stone] REFUSING: {} Pass --allow-class-mismatch only for a smoke "
                      "test.".format(msg), file=sys.stderr)
                return 2
            print("[stone] WARNING (--allow-class-mismatch): {}".format(msg), file=sys.stderr)
            payload_classes = int(seg.num_classes)
            payload_class_names = list(seg.class_names)
            label_space_mismatch = (
                "alpha has {} columns from {} ({}) while gt holds STONE's {} ids ({}). "
                "Smoke test only: no metric from these frames means anything.".format(
                    payload_classes, prov["checkpoint"],
                    prov.get("checkpoint_dataset"), num_classes, ", ".join(class_names)))

    if is_oracle:
        ev = oracle_evidence(num_classes, args.oracle_vacuity)
        print("[stone] " + "=" * 68, file=sys.stderr)
        print("[stone] ORACLE ALPHA: alpha = 1 + {:.4g} * onehot(ground truth), per-point "
              "vacuity {:.4g}.".format(ev, args.oracle_vacuity), file=sys.stderr)
        print("[stone] This is a CEILING, not a measurement. index.json is stamped "
              "is_oracle=true; nothing downstream may report it as a result.",
              file=sys.stderr)
        print("[stone] " + "=" * 68, file=sys.stderr)

    os.makedirs(args.out, exist_ok=True)

    # ---- world frame -------------------------------------------------------
    # World = the ego frame of the scene's FIRST keyframe (ordinal 0), never of
    # the first *selected* keyframe, so a --max-frames subset lands in the same
    # frame as the full run.
    t_world_from_global = np.linalg.inv(ego2global_mat(keyframes[0]))

    index = make_index(args.scene, LIDAR_TAG, payload_classes, payload_class_names,
                       prov["checkpoint"], [],
                       dataset="STONE", split=split, scene_name=args.scene,
                       scene_keyframes=len(keyframes),
                       alpha_source=args.alpha_source, is_oracle=bool(is_oracle),
                       oracle_vacuity=fingerprint["oracle_vacuity"],
                       oracle_evidence=(oracle_evidence(num_classes, args.oracle_vacuity)
                                        if is_oracle else None),
                       gt_source=args.gt_source, free_space=args.free_space,
                       keep_ignore=bool(args.keep_ignore),
                       min_range=float(args.min_range), max_range=float(args.max_range),
                       grid_origin=list(GRID_ORIGIN), voxel_size=VOXEL_SIZE,
                       grid_dims=list(GRID_DIMS), grid_extent=list(GRID_EXTENT),
                       released_grid_note=RELEASED_GRID_NOTE,
                       world_frame_mode=args.world_frame, world_pose_index=0,
                       lidar2ego_rotation=[float(x) for x in keyframes[0]["lidar2ego_rotation"]],
                       lidar2ego_translation=[float(x) for x in keyframes[0]["lidar2ego_translation"]],
                       scale=fingerprint["scale"], fp16=fingerprint["fp16"],
                       pixel_gather=fingerprint["pixel_gather"],
                       cameras=fingerprint["cameras"],
                       split_sha256=fingerprint["split_sha256"],
                       category_sha256=cat_meta["category_sha256"],
                       category_names_raw=cat_meta["category_names_raw"],
                       category_verified=cat_meta["category_verified"],
                       semantic_transport=semantic_transport,
                       occlusion_filter=fingerprint["occlusion_filter"],
                       timestamps="keyframe-microseconds/1e6",
                       **{k: v for k, v in prov.items() if k != "checkpoint"})
    # make_index reduces `checkpoint` to a basename ("last.pth" for every model);
    # the run-dir-qualified tag is what makes a result traceable.
    index["checkpoint"] = prov["checkpoint"]
    if args.world_frame == "first_ego":
        index["world_frame"] = "first-pose-of-sequence"
    else:
        index["world_frame"] = "ego-per-frame"
        index["world_frame_warning"] = (
            "xyz is in each keyframe's own ego frame. hesfm_benchmark.cpp does not apply "
            "poses, so accumulating this frame set with that tool stacks every keyframe at "
            "the origin. Use --world-frame first_ego for it, or apply the per-frame "
            "'ego2world' 4x4 (row-major, world = ego of keyframe 0).")
    if is_oracle:
        index["oracle_warning"] = (
            "alpha was built from the ground-truth label. Every metric computed from these "
            "frames is a CEILING on what a front-end could deliver, not a measurement of "
            "any model. Do not put it in a results table as HESFM's number.")
    if label_space_mismatch:
        index["label_space_mismatch"] = label_space_mismatch
        index["gt_class_names"] = list(class_names)

    # Carry over the rows of a compatible existing index that this run does not
    # select.  Without this a casual re-run with --max-frames 3 rewrites
    # index.json down to 3 rows while 200 .hbf files stay on disk, and the mapper
    # silently plays back 3 of 200 keyframes.  (rellis_precompute.py and
    # scannet_precompute.py both still do that -- see the run report's open
    # issues; this script deliberately does not.)
    carried = 0
    if old_index is not None:
        chosen = {i for i, _ in selected}
        for row in old_index.get("frames", []):
            try:
                ridx = int(row.get("index", -1))
            except (TypeError, ValueError):
                continue
            if ridx in chosen:
                continue
            if not os.path.isfile(os.path.join(args.out, str(row.get("file", "")))):
                continue
            index["frames"].append(row)
            carried += 1
        if carried and not args.quiet:
            print("[stone] carried {} existing index rows this run does not select "
                  "(index.json keeps describing the whole frame set)".format(carried))

    stats = Stats(payload_classes)
    skipped: Dict[str, int] = {}
    cam_counts: Dict[str, int] = {}

    def skip(reason: str, msg: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        if not args.quiet:
            print("[stone] skip ({}): {}".format(reason, msg), file=sys.stderr)

    if not args.quiet:
        print("[stone] scene={} split={} keyframes={}/{} alpha={} checkpoint={} "
              "gt_source={} free_space={} world={} min_range={} max_range={} out={}".format(
                  args.scene, split, len(selected), len(keyframes), args.alpha_source,
                  prov["checkpoint"], args.gt_source, args.free_space, index["world_frame"],
                  args.min_range, args.max_range, args.out))

    t_loop = time.perf_counter()
    t_model = 0.0
    n_occluded_total = 0
    n_done = 0
    for k, (ordinal, info) in enumerate(selected):
        out_path = os.path.join(args.out, frame_filename(ordinal))
        if os.path.isfile(out_path) and not args.overwrite:
            try:
                fr = read_frame(out_path)
            except ValueError as e:
                skip("corrupt-existing", "{}: {}".format(out_path, e))
                continue
            stats.add_frame(ordinal, None, None, None, fr["gt"], fr["alpha"], fr["n"])
            index["frames"].append(_frame_record(
                os.path.basename(out_path), ordinal, fr["n"], info,
                t_world_from_global, None))
            skipped["reused-existing"] = skipped.get("reused-existing", 0) + 1
            continue

        lidar_path = rebase(info["lidar_path"], data_root)
        occ_dir = rebase(info["occ_path"], data_root)
        if not os.path.isfile(lidar_path):
            skip("missing-sweep", lidar_path)
            continue
        if not os.path.isfile(os.path.join(occ_dir, "labels.npz")):
            skip("missing-labels", os.path.join(occ_dir, "labels.npz"))
            continue
        try:
            sweep = load_sweep(lidar_path)
            label = load_occ_labels(occ_dir)
        except (OSError, ValueError) as e:
            skip("bad-input", str(e))
            continue

        n_raw = int(sweep.shape[0])
        xyz_lidar = sweep[:, :3].astype(np.float64)
        keep_range = range_gate(xyz_lidar, args.min_range, args.max_range)
        xyz_lidar = xyz_lidar[keep_range]
        n_range = int(xyz_lidar.shape[0])
        if n_range == 0:
            skip("empty-after-range-gate", "keyframe {} ({} raw returns)".format(ordinal, n_raw))
            continue

        xyz_ego = lidar_to_ego(xyz_lidar, info)
        gt, inside, voxel_ignore = voxel_lookup(xyz_ego, label)
        n_outside = int((~inside).sum())
        n_voxel_ignore = int(voxel_ignore.sum())
        n_free = int((gt == 0).sum())
        if args.free_space == "ignore":
            gt[gt == 0] = IGNORE

        n_unseen = None
        rgb = None
        if seg is not None:
            t0 = time.perf_counter()
            alpha, rgb, seen, counts, n_occ = alpha_from_cameras(
                seg, info, xyz_lidar, data_root, cameras, seg.num_classes,
                reject_occluded=not args.keep_occluded,
                occl_cell=args.occl_cell, occl_margin=args.occl_margin)
            n_occluded_total += n_occ
            if seg.device.type == "cuda":
                seg.torch.cuda.synchronize()
            t_model += time.perf_counter() - t0
            n_unseen = int((~seen).sum())
            for cname, cnt in counts.items():
                cam_counts[cname] = cam_counts.get(cname, 0) + int(cnt)
        elif is_oracle:
            alpha = oracle_alpha(gt, payload_classes, args.oracle_vacuity)
        else:
            alpha = np.ones((n_range, payload_classes), dtype=np.float32)

        if args.world_frame == "first_ego":
            t_w = t_world_from_global @ ego2global_mat(info)
            xyz_out = xyz_ego @ t_w[:3, :3].T + t_w[:3, 3]
            origin = (np.asarray(info["lidar2ego_translation"], dtype=np.float64)
                      @ t_w[:3, :3].T + t_w[:3, 3])
        else:
            xyz_out = xyz_ego
            origin = np.asarray(info["lidar2ego_translation"], dtype=np.float64)

        keep = np.ones(n_range, dtype=bool) if args.keep_ignore else (gt != IGNORE)
        n_written = int(keep.sum())
        if n_written == 0:
            skip("empty-after-ignore-drop", "keyframe {}".format(ordinal))
            continue
        write_frame(out_path, xyz_out[keep], alpha[keep], gt[keep],
                    None if rgb is None else rgb[keep], origin, ordinal,
                    float(info["timestamp"]) / 1e6)
        index["frames"].append(_frame_record(
            os.path.basename(out_path), ordinal, n_written, info, t_world_from_global,
            {"n_raw": n_raw, "n_after_range_gate": n_range,
             "n_outside_grid": n_outside, "n_voxel_ignore": n_voxel_ignore,
             "n_free_space": n_free, "n_no_camera": n_unseen}))
        rec = stats.add_frame(ordinal, n_raw, n_range, n_range, gt,
                             alpha if seg is not None or is_oracle else None,
                             n_written, n_outside, n_voxel_ignore, n_free, n_unseen)
        n_done += 1

        if not args.quiet and (n_done % 20 == 0 or k == len(selected) - 1):
            el = time.perf_counter() - t_loop
            print("[stone] {}/{} ord={} raw={} gated={} outside={} vox255={} "
                  "written={} acc={:.3f} | {:.2f} fr/s".format(
                      k + 1, len(selected), ordinal, n_raw, n_range, n_outside,
                      n_voxel_ignore, n_written, rec["acc"], n_done / max(el, 1e-9)))
        if args.index_every and n_done % args.index_every == 0:
            write_index(args.out, index)

    index["frames"].sort(key=lambda r: r["index"])
    write_index(args.out, index)

    summary = stats.summary(payload_class_names, class_names)
    summary["dataset"] = "STONE"
    summary["scene"] = args.scene
    summary["split"] = split
    summary["gt_source"] = args.gt_source
    summary["alpha_source"] = args.alpha_source
    summary["is_oracle"] = bool(is_oracle)
    summary["world_frame"] = index["world_frame"]
    summary["grid"] = {"origin": list(GRID_ORIGIN), "voxel_size": VOXEL_SIZE,
                       "dims": list(GRID_DIMS), "extent": list(GRID_EXTENT),
                       "note": RELEASED_GRID_NOTE}
    summary["provenance"] = prov
    summary["category"] = cat_meta
    summary["skipped"] = skipped
    if cam_counts:
        summary["points_per_camera"] = cam_counts
        summary["occlusion_filter"] = index.get("occlusion_filter", "none")
        summary["points_rejected_occluded"] = int(n_occluded_total)
        kept = sum(cam_counts.values())
        if n_occluded_total or kept:
            den = kept + n_occluded_total
            print("[stone] occlusion filter {}: rejected {} of {} in-image "
                  "returns ({:.2f} %)".format(
                      index.get("occlusion_filter", "none"), n_occluded_total, den,
                      100.0 * n_occluded_total / max(den, 1)))
    summary["seconds_total"] = time.perf_counter() - t_start
    summary["seconds_model"] = t_model
    summary["frames_per_second"] = n_done / max(time.perf_counter() - t_loop, 1e-9)
    summary["args"] = {k: v for k, v in vars(args).items()}
    if is_oracle:
        summary["oracle_warning"] = index["oracle_warning"]
    if label_space_mismatch:
        summary["label_space_mismatch"] = label_space_mismatch
    with open(os.path.join(args.out, "precompute_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)

    _report(summary, skipped, is_oracle)
    return 0


def _frame_record(file_name: str, ordinal: int, n: int, info: Dict[str, Any],
                  t_world_from_global: np.ndarray,
                  counts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One index.json frame row: the .hbf plus the pose a mapper needs.

    ``ego2global_*`` is the keyframe's own pose as the dataset stores it
    (quaternion w,x,y,z + metres) and ``ego2world`` is the row-major 4x4 that
    takes this keyframe's ego frame into the scene's world frame (= ego frame of
    keyframe 0), so a consumer can accumulate the scene without touching the
    .pkl files.
    """
    ego2world = t_world_from_global @ ego2global_mat(info)
    rec: Dict[str, Any] = {
        "file": file_name, "index": int(ordinal), "n": int(n),
        "token": str(info["token"]),
        "timestamp": float(info["timestamp"]) / 1e6,
        "ego2global_rotation": [float(x) for x in info["ego2global_rotation"]],
        "ego2global_translation": [float(x) for x in info["ego2global_translation"]],
        "ego2world": [float(x) for x in ego2world.reshape(-1)],
    }
    if counts:
        rec.update({k: v for k, v in counts.items() if v is not None})
    return rec


def _report(s: Dict[str, Any], skipped: Dict[str, int], is_oracle: bool) -> None:
    print("[stone] done: {} keyframes computed, {} reused, skipped={} in {:.1f}s "
          "({:.2f} fr/s)".format(s["frames_projected"], s["frames_reused"], skipped,
                                 s["seconds_total"], s["frames_per_second"]))
    print("[stone] points/keyframe (over the {} computed keyframes): raw={:.0f} "
          "after-range-gate={:.0f} looked-up={:.0f}; written={:.0f} (all {} keyframes)".format(
              s["frames_projected"], s["points_per_frame_scan"],
              s["points_per_frame_range"], s["points_per_frame_lookup"],
              s["points_per_frame_written"], s["frames"]))
    print("[stone] grid lookup over {} looked-up returns: outside the released box "
          "{:.4f} ({}), voxel==255 {:.4f} ({}), ignored either way {:.4f}; "
          "free-space(class 0) {:.4f} ({})".format(
              s["points_looked_up"], s["fraction_outside_grid"], s["points_outside_grid"],
              s["fraction_voxel_ignore"], s["points_voxel_ignore"],
              s["fraction_ignored_total"], s["fraction_free_space"], s["points_free_space"]))
    if s.get("points_no_camera"):
        print("[stone] returns no camera saw (vacuous alpha): {:.4f} ({})".format(
            s["fraction_no_camera"], s["points_no_camera"]))
    print("[stone] derived-label histogram over {} returns (every looked-up return of a "
          "computed keyframe, the written points of a reused one):".format(
              s["gt_histogram_total"]))
    for name, cnt in s["gt_histogram"].items():
        print("[stone]   {:<26}{:>12}  {:7.4f}".format(name, cnt, s["gt_fraction"][name]))
    tag = " (ORACLE: 1.0 by construction, NOT a measurement)" if is_oracle else ""
    print("[stone] argmax(alpha) vs the derived label: point accuracy={:.4f}{} "
          "mIoU(present)={:.4f}".format(s["point_accuracy"], tag, s["mean_iou_present"]))
    print("[stone] {:<26}{:>12}{:>12}{:>8}{:>8}".format("class", "gt", "pred", "recall", "iou"))
    for name, rec in s["per_class"].items():
        r = "-" if rec["recall"] is None else "{:.3f}".format(rec["recall"])
        i = "-" if rec["iou"] is None else "{:.3f}".format(rec["iou"])
        print("[stone] {:<26}{:>12}{:>12}{:>8}{:>8}".format(name, rec["gt"], rec["pred"], r, i))
    if is_oracle:
        print("[stone] REMINDER: alpha came from the ground truth. index.json carries "
              "is_oracle=true; this is a ceiling, not HESFM's number.")


if __name__ == "__main__":
    sys.exit(main())
