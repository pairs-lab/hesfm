#!/usr/bin/env python3
"""
ScanNet RGB-D -> evidential semantic frames (.hbf) for the INDOOR mapping
benchmark.  The indoor twin of ``rellis_precompute.py``: same ``.hbf`` payload,
same ``index.json`` schema, same fingerprint discipline, so
``src/tools/hesfm_benchmark.cpp`` consumes the output unchanged (it is
class-count agnostic -- it takes C and the class names from index.json).

Per selected frame i of a scan:
  1. run the evidential SegFormer checkpoint on the 1296x968 colour image
     (RGB, ImageNet mean/std, downscaled by --scale as in training, Dirichlet
     alpha bilinearly upsampled back to full resolution);
  2. back-project the 640x480 depth map with ``intrinsic_depth`` and the frame's
     ``camera_to_world`` pose (--depth-stride subsamples the depth grid), gate by
     range, and project each point into the COLOUR image with
     ``intrinsic_color`` to pick its pixel;
  3. gather alpha, RGB and the ground-truth label at that pixel, transform xyz
     into the benchmark world frame, and write ``<out>/<index>.hbf``;
     ``<out>/index.json`` lists the frames in playback order and
     ``<out>/precompute_stats.json`` holds the sanity statistics.

LABEL BRIDGE (ScanNet -> the front-end's 37 classes)
----------------------------------------------------
``<scene>_2d-label-filt.zip`` stores one uint16 PNG per frame at the COLOUR
resolution, holding raw ScanNet label ids (the ``id`` column of
``scannetv2-labels.combined.tsv``), with 0 = unannotated.  The front-end
(checkpoints/segformer_b2_sunrgbd37) emits the 37 SUN RGB-D classes, which are
*exactly* NYU40 ids 1..37 in order -- verified class by class against the TSV's
``nyu40class`` column; the only differences are two spellings
(nyu40 ``refridgerator`` = sun37 ``fridge``, nyu40 ``television`` = sun37 ``tv``).
The bridge is therefore exact and needs no hand-written synonym table:

    sun37 = nyu40id - 1     for nyu40id in 1..37
    sun37 = 255 (ignore)    for nyu40id in {38, 39, 40}
                            (otherstructure / otherfurniture / otherprop)
    sun37 = 255 (ignore)    for raw id 0 (unannotated pixel)

Cost of the three dropped NYU40 classes, measured on this copy of the data:
457 of the 607 raw ScanNet categories fall into 38/39/40, and over every 10th
frame of the 10 scans on disk (1549 frames, 1.94e9 pixels) 21.32 % of all pixels
become 255.  There is NO clean way to recover them: the head has no 38/39/40
logit, so those pixels are unscorable rather than mis-scorable, and marking them
255 is the honest option.  mIoU must then be restricted with
``benchmark.miou_classes``; see SCANNET20_IN_SUN37 below.

GROUND-TRUTH SOURCE
-------------------
ScanNet's 2-D reference *is* the image annotation, so the only available
gt_source is ``label_filt`` (the label PNG read at the point's own projected
pixel).  RELLIS's default ``lidar_label`` -- the label carried by the 3-D
measurement itself -- has no ScanNet equivalent in these files.  The string is
recorded in index.json and the C++ runner refuses to score frames whose
index.json disagrees with ``benchmark.gt_source``, so an indoor config must
declare ``gt_source: label_filt``.

COLOUR vs DEPTH FRAME
---------------------
``extrinsic_color`` and ``extrinsic_depth`` inside the .sens are both identity,
and the released depth is already registered to the colour camera, so one
``camera_to_world`` serves both and the depth->colour pixel map is the pure 2-D
rescale implied by the two intrinsics.  The separate ``colorToDepthExtrinsics``
line in ``<scene>.txt`` is the raw factory calibration and must NOT be applied a
second time.  That is measured, not assumed:

  * applying it moves a point at 2 m by 22.8 px in the 1296x968 image
    (85.99 px at 0.5 m, 11.92 px at 4 m), so it is not a detail;
  * cross-view label agreement on scene0019_00, 7 frame pairs 60 frames apart,
    occlusion-checked against the second frame's own depth map, restricted to
    pixels whose 9x9 neighbourhood is not label-uniform:
        ignore colorToDepthExtrinsics  86.34 % (1903/2204)
        apply  colorToDepthExtrinsics  72.34 % (1914/2646)
    Over all projected pixels: 99.64 % vs 99.01 %.
  * 5 of the 10 scans on disk do not ship the line at all, so a pipeline that
    needed it could not run uniformly.
``--color-extrinsic apply`` exists so the check can be repeated, and is
fingerprinted; it is not the default.

The two FOVs are not identical, so a thin border ring of depth pixels has no
colour pixel and is masked (never clamped).  Measured on a full 640x480 depth
map at 2 m: with fx_depth 577.871 (7 of the 10 scans on disk) 305 920/307 200 =
99.583 % project inside the 1296x968 image, the losses being depth rows 0 and
479 only; with fx_depth 570.727 (scene0217_00, scene0568_00; 570.924 in
scene0488_00) it is 97.104 %.  On real frames the loss is 0, because those
border pixels carry no depth return anyway.

WORLD FRAME
-----------
``first_pose`` (default) matches both frame_format.WORLD_FRAME_TAG and the
provenance string hard-coded in hesfm_benchmark.cpp, so it needs no C++ change.
Its z axis is the first camera's optical axis, i.e. NOT gravity -- fine for the
semantic metrics (map and queries come from the same .hbf) but wrong for any
gravity-dependent setting such as ``functional.normal_z_threshold``.
``--world-frame scannet`` keeps ScanNet's own reconstruction frame and
``axis_aligned`` additionally applies the scan's ``axisAlignment``; both are
gravity-up, and both make hesfm_benchmark.cpp's "conventions.world_frame"
string in the results JSON wrong until that string is updated and the tool
rebuilt.  The choice is fingerprinted either way.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  # geometry / label check with no GPU and no checkpoint (alpha = 1, vacuous):
  $PY scripts/benchmark/scannet_precompute.py --scene scene0019_00 --no-model \
      --out /tmp/sn19 --step 10 --max-frames 5 --viz-dir /tmp/sn19_viz
  # the real thing:
  $PY scripts/benchmark/scannet_precompute.py --scene scene0019_00 \
      --checkpoint checkpoints/segformer_b2_sunrgbd37/last.pth \
      --out frames/scannet/scene0019_00 --step 10 --depth-stride 4 --fp16

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import rellis_precompute as rp              # noqa: E402
from benchmark.frame_format import (                       # noqa: E402
    frame_filename, index_path, make_index, read_frame, write_frame, write_index)
from datasets.scannet_sens import SensReader               # noqa: E402
from datasets.sunrgbd_indoor import (                      # noqa: E402
    SUNRGBD37_IGNORE_INDEX, SUNRGBD37_NAMES)

IGNORE = int(SUNRGBD37_IGNORE_INDEX)                       # 255
NUM_SUN37 = len(SUNRGBD37_NAMES)                           # 37
GT_SOURCES = ("label_filt",)
WORLD_FRAMES = ("first_pose", "scannet", "axis_aligned")
COLOR_EXTRINSIC = ("ignore", "apply")

# The 20 NYU40 ids of the official ScanNet benchmark class set.
SCANNET20_NYU40 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33,
                   34, 36, 39)
# ... as sun37 indices.  19 of the 20 survive; 39 = otherfurniture has no
# counterpart, so a ScanNet-20 mIoU computed here is over 19 classes and is NOT
# comparable with the official 20-class leaderboard.  Use this as
# benchmark.miou_classes, and state the exclusion next to the number.
SCANNET20_IN_SUN37 = tuple(i - 1 for i in SCANNET20_NYU40 if i <= NUM_SUN37)

# index.json keys that describe how the .hbf payload was produced; an existing
# frames dir may only be extended with identical values (same rule as
# rellis_precompute.FINGERPRINT_KEYS).  Keys that only select WHICH frames are
# written (--start/--stop/--step/--max-frames) are deliberately absent so that
# resuming a crashed run still works.
FINGERPRINT_KEYS = ("sequence", "lidar", "num_classes", "checkpoint",
                    "checkpoint_sha256", "scale", "fp16", "min_range",
                    "max_range", "keep_ignore", "gt_source", "pixel_gather",
                    "world_frame_mode", "world_pose_index", "image_size",
                    "depth_size", "depth_stride", "color_extrinsic",
                    "label_space", "label_tsv_sha256", "semantic_transport")

LEGACY_FINGERPRINT_DEFAULTS: Dict[str, Any] = {}

DEFAULT_DATA_ROOT = os.environ.get("SCANNET_ROOT") or os.path.join(
    os.path.expanduser("~"), "hesfm_dataset", "ScanNet")

LIDAR_TAG = "rgbd"          # index.json "lidar" slot: the depth source, not a LiDAR


# ---------------------------------------------------------------------------
# label bridge
# ---------------------------------------------------------------------------

def load_label_lut(tsv_path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """ScanNet raw label id -> sun37 id (255 = ignore), plus provenance.

    Returns a 65536-entry uint8 LUT so a uint16 label PNG indexes it directly.
    """
    with open(tsv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or "nyu40id" not in rows[0]:
        raise ValueError(f"{tsv_path}: not a scannetv2-labels.combined.tsv "
                         f"(no nyu40id column)")
    lut = np.full(65536, IGNORE, dtype=np.uint8)
    nyu = np.zeros(65536, dtype=np.uint8)
    n_in, n_out = 0, 0
    for r in rows:
        sid = int(r["id"])
        nid = int(r["nyu40id"])
        if not 0 < sid < 65536:
            raise ValueError(f"{tsv_path}: raw id {sid} outside uint16")
        nyu[sid] = nid
        if 1 <= nid <= NUM_SUN37:
            lut[sid] = nid - 1
            n_in += 1
        else:
            n_out += 1
    lut[0] = IGNORE                               # 0 = unannotated pixel
    meta = {
        "label_space": "sun37",
        "label_rule": "scannet id -> nyu40id (scannetv2-labels.combined.tsv) "
                      "-> sun37 = nyu40id-1 for 1..37, else 255",
        "label_tsv": os.path.basename(tsv_path),
        "label_tsv_sha256": rp.file_sha256(tsv_path),
        "raw_categories": len(rows),
        "raw_categories_mapped": n_in,
        "raw_categories_ignored": n_out,
        "nyu40_ignored": sorted({int(r["nyu40id"]) for r in rows
                                 if int(r["nyu40id"]) > NUM_SUN37}),
    }
    return lut, meta


def check_name_alignment(tsv_path: str) -> List[str]:
    """nyu40id i must be sun37 class i-1.  Returns the spelling differences.

    A hard error on a real mismatch: silently mapping ScanNet `bed` onto the
    head's `chair` column would produce a plausible-looking table of nonsense.
    `refridgerator`/`fridge` and `television`/`tv` are the same class under two
    spellings and are returned, not raised.
    """
    with open(tsv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    by_id: Dict[int, set] = {}
    for r in rows:
        by_id.setdefault(int(r["nyu40id"]), set()).add(r["nyu40class"].strip())
    known_spellings = {"refridgerator": "fridge", "television": "tv"}
    diffs: List[str] = []
    for i in range(1, NUM_SUN37 + 1):
        names = by_id.get(i, set())
        if len(names) != 1:
            raise ValueError(f"{tsv_path}: nyu40id {i} carries {len(names)} "
                             f"nyu40class names {sorted(names)}; the bridge "
                             f"assumes one")
        nyu_name = next(iter(names))
        sun_name = SUNRGBD37_NAMES[i - 1]
        if nyu_name.replace(" ", "_").lower() == sun_name:
            continue
        if known_spellings.get(nyu_name) == sun_name:
            diffs.append(f"nyu40id {i}: '{nyu_name}' = sun37 '{sun_name}'")
            continue
        raise ValueError(
            f"{tsv_path}: nyu40id {i} is '{nyu_name}' but sun37 class {i-1} is "
            f"'{sun_name}'.  The 1:1 nyu40id-1 bridge does not hold for this "
            f"TSV; fix the bridge before producing any number.")
    return diffs


class LabelFiltZip:
    """Random access to ``<scene>_2d-label-filt.zip`` without extracting it."""

    def __init__(self, path: str):
        self.path = path
        self._zf = zipfile.ZipFile(path)
        self._by_index: Dict[int, str] = {}
        for n in self._zf.namelist():
            if not n.endswith(".png"):
                continue
            stem = os.path.splitext(os.path.basename(n))[0]
            if stem.isdigit():
                self._by_index[int(stem)] = n
        if not self._by_index:
            raise ValueError(f"{path}: no <int>.png entries")

    def __contains__(self, index: int) -> bool:
        return int(index) in self._by_index

    def __len__(self) -> int:
        return len(self._by_index)

    def indices(self) -> List[int]:
        return sorted(self._by_index)

    def read_ids(self, index: int) -> np.ndarray:
        import cv2
        buf = self._zf.read(self._by_index[int(index)])
        a = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"{self.path}: frame {index} label PNG undecodable")
        if a.ndim == 3:
            a = a[..., 0]
        return a

    def close(self):
        self._zf.close()


# ---------------------------------------------------------------------------
# scene metadata / geometry
# ---------------------------------------------------------------------------

def read_scene_txt(path: str) -> Dict[str, str]:
    """``key = value`` lines of ``<scene>.txt``; missing file -> {}."""
    out: Dict[str, str] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r") as f:
        for line in f:
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def mat4_from_txt(value: str) -> np.ndarray:
    a = np.asarray([float(x) for x in value.split()], dtype=np.float64)
    if a.size != 16:
        raise ValueError(f"expected 16 numbers, got {a.size}")
    return a.reshape(4, 4)


def first_valid_pose_index(poses: np.ndarray) -> int:
    for i in range(poses.shape[0]):
        if np.isfinite(poses[i]).all():
            return i
    raise ValueError("every pose in this scan is non-finite")


def world_transform(poses: np.ndarray, mode: str, align: Optional[np.ndarray],
                    first_index: int) -> np.ndarray:
    """4x4 that maps a ScanNet world point into the benchmark world frame."""
    if mode == "first_pose":
        return np.linalg.inv(poses[first_index])
    if mode == "scannet":
        return np.eye(4)
    if mode == "axis_aligned":
        if align is None:
            raise ValueError("--world-frame axis_aligned but <scene>.txt has no "
                             "axisAlignment line")
        return align
    raise ValueError(f"unknown world frame mode {mode!r}")


def backproject(depth_m: np.ndarray, k_depth: np.ndarray, stride: int,
                min_range: float, max_range: float
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Depth map (metres, 0 = no return) -> points in the CAMERA frame.

    Returns ``(xyz_cam (M,3) float64, n_before_range)``.  ``stride`` subsamples
    the depth grid: 640x480 at stride 1 is ~270 k points per frame, which at a
    5 cm voxel is redundant and makes every .hbf 44 MB at C=37.
    """
    s = max(1, int(stride))
    sub = depth_m[::s, ::s]
    hd, wd = sub.shape
    vv, uu = np.mgrid[0:hd, 0:wd]
    z = sub.astype(np.float64).ravel()
    uu = (uu.ravel() * s).astype(np.float64)
    vv = (vv.ravel() * s).astype(np.float64)
    finite = np.isfinite(z) & (z > 0.0)
    n_nonzero = int(finite.sum())
    keep = finite & (z >= float(min_range))
    if max_range and max_range > 0:
        keep &= z <= float(max_range)
    z = z[keep]
    x = (uu[keep] - k_depth[0, 2]) / k_depth[0, 0] * z
    y = (vv[keep] - k_depth[1, 2]) / k_depth[1, 1] * z
    return np.stack([x, y, z], axis=1), n_nonzero


def project_to_color(xyz_cam: np.ndarray, k_color: np.ndarray,
                     color_to_depth: Optional[np.ndarray], w: int, h: int
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-frame points -> integer colour pixels + in-image mask."""
    p = xyz_cam
    if color_to_depth is not None:
        hom = np.concatenate([p, np.ones((p.shape[0], 1))], axis=1)
        p = (np.linalg.inv(color_to_depth) @ hom.T).T[:, :3]
    z = p[:, 2]
    ok = z > 1e-3
    zs = np.where(ok, z, 1.0)
    u = k_color[0, 0] * p[:, 0] / zs + k_color[0, 2]
    v = k_color[1, 1] * p[:, 1] / zs + k_color[1, 2]
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    return np.clip(ui, 0, w - 1), np.clip(vi, 0, h - 1), ok


# ---------------------------------------------------------------------------
# fingerprint (same rule as rellis_precompute, different key set)
# ---------------------------------------------------------------------------

def compare_fingerprint(old_index: Dict[str, Any], new_index: Dict[str, Any]
                        ) -> Tuple[List[str], List[str]]:
    mismatches: List[str] = []
    unknowns: List[str] = []
    for key in FINGERPRINT_KEYS:
        if key not in new_index:
            continue
        if key not in old_index:
            if key in LEGACY_FINGERPRINT_DEFAULTS:
                old = LEGACY_FINGERPRINT_DEFAULTS[key]
                if not rp._fingerprint_equal(old, new_index[key]):
                    mismatches.append(
                        "{}: {!r} (existing, assumed) != {!r} (requested)".format(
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
        mismatches.append("{}: {!r} (existing) != {!r} (requested)".format(
            key, old, new))
    return mismatches, unknowns


# ---------------------------------------------------------------------------
# frame selection
# ---------------------------------------------------------------------------

def select_indices(all_indices: List[int], start: int, stop: Optional[int],
                   step: int, max_frames: Optional[int]) -> List[int]:
    sel = [i for i in all_indices if i >= start and (stop is None or i < stop)]
    sel = sel[::max(1, step)]
    if max_frames is not None and max_frames >= 0:
        sel = sel[:max_frames]
    return sel


def scene_paths(data_root: str, scene: str) -> Dict[str, str]:
    root = os.path.expanduser(data_root)
    for base in (os.path.join(root, "scans", scene), os.path.join(root, scene)):
        if os.path.isdir(base):
            return {"dir": base,
                    "sens": os.path.join(base, scene + ".sens"),
                    "labels": os.path.join(base, scene + "_2d-label-filt.zip"),
                    "txt": os.path.join(base, scene + ".txt")}
    base = os.path.join(root, "scans", scene)
    return {"dir": base, "sens": os.path.join(base, scene + ".sens"),
            "labels": os.path.join(base, scene + "_2d-label-filt.zip"),
            "txt": os.path.join(base, scene + ".txt")}


def label_tsv_path(data_root: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    return os.path.join(os.path.expanduser(data_root),
                        "scannetv2-labels.combined.tsv")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                   help="ScanNet root holding scans/<scene>/ and "
                        "scannetv2-labels.combined.tsv (default: $SCANNET_ROOT "
                        "or ~/hesfm_dataset/ScanNet)")
    p.add_argument("--scene", required=True, help="scan id, e.g. scene0019_00")
    p.add_argument("--label-tsv", default=None,
                   help="override the path to scannetv2-labels.combined.tsv")
    p.add_argument("--checkpoint", default=None,
                   help="evidential checkpoint (37-class, e.g. "
                        "checkpoints/segformer_b2_sunrgbd37/last.pth)")
    p.add_argument("--out", required=True, help="output frames dir (index.json + *.hbf)")
    p.add_argument("--gt-source", choices=GT_SOURCES, default="label_filt",
                   help="per-point reference label; ScanNet's 2-D reference is "
                        "the label-filt annotation at the projected pixel, and "
                        "it is the only source these files provide")
    p.add_argument("--world-frame", choices=WORLD_FRAMES, default="first_pose",
                   help="first_pose (default, matches frame_format and the "
                        "runner's hard-coded provenance string; z is the first "
                        "camera's optical axis, NOT gravity) | scannet (the "
                        "scan's own reconstruction frame) | axis_aligned "
                        "(scannet then axisAlignment from <scene>.txt)")
    p.add_argument("--color-extrinsic", choices=COLOR_EXTRINSIC, default="ignore",
                   help="colorToDepthExtrinsics from <scene>.txt: 'ignore' "
                        "(default; the released depth is already registered to "
                        "the colour camera -- measured, see the module "
                        "docstring) or 'apply' (to repeat that check)")
    p.add_argument("--depth-stride", type=int, default=4,
                   help="subsample the 640x480 depth grid by this factor "
                        "(default 4 -> 160x120 -> ~17 k points/frame; 1 keeps "
                        "every depth pixel and makes each .hbf ~44 MB at C=37)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None, help="exclusive frame index bound")
    p.add_argument("--step", type=int, default=1,
                   help="keep every k-th frame (ScanNet runs at 30 Hz, so 1 is "
                        "almost pure redundancy)")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--scale", type=float, default=0.5,
                   help="inference downscale (0.5 == training --ds-factor 2)")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-range", type=float, default=0.3,
                   help="drop returns closer than this (m); the Structure "
                        "sensor's near limit is ~0.4 m")
    p.add_argument("--max-range", type=float, default=0.0,
                   help="drop returns farther than this (m); <= 0 = no limit")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keep-ignore", dest="keep_ignore", action="store_true", default=True,
                   help="keep gt==255 points, marked 255 (default; the runner decides)")
    g.add_argument("--drop-ignore", dest="keep_ignore", action="store_false",
                   help="drop gt==255 points before writing")
    p.add_argument("--no-model", action="store_true",
                   help="skip inference, write vacuous alpha=1 (geometry/label "
                        "check only, no GPU, no checkpoint)")
    p.add_argument("--viz-dir", default=None,
                   help="write <index>_gt.jpg / <index>_pred.jpg overlays")
    p.add_argument("--viz-every", type=int, default=1)
    p.add_argument("--overwrite", action="store_true",
                   help="recompute frames whose .hbf already exists")
    p.add_argument("--check-only", action="store_true",
                   help="validate <out>/index.json against these settings and "
                        "the selected frame list, then exit (0 = usable, 3 = "
                        "mismatch/incomplete)")
    p.add_argument("--index-every", type=int, default=20)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    import cv2
    args = parse_args(argv)
    t_start = time.perf_counter()

    paths = scene_paths(args.data_root, args.scene)
    for key, what in (("sens", ".sens"), ("labels", "2d-label-filt.zip")):
        if not os.path.isfile(paths[key]):
            print(f"[precompute] missing {what}: {paths[key]}", file=sys.stderr)
            return 2
    tsv = label_tsv_path(args.data_root, args.label_tsv)
    if not os.path.isfile(tsv):
        print(f"[precompute] missing scannetv2-labels.combined.tsv: {tsv}",
              file=sys.stderr)
        return 2

    spelling = check_name_alignment(tsv)
    lut, label_meta = load_label_lut(tsv)
    if not args.quiet:
        print(f"[precompute] label bridge: {label_meta['raw_categories_mapped']}"
              f"/{label_meta['raw_categories']} raw ScanNet categories -> sun37; "
              f"{label_meta['raw_categories_ignored']} fall in nyu40 "
              f"{label_meta['nyu40_ignored']} and become 255")
        for d in spelling:
            print(f"[precompute]   spelling only: {d}")

    meta = read_scene_txt(paths["txt"])
    align = None
    if "axisAlignment" in meta:
        align = mat4_from_txt(meta["axisAlignment"])
    c2d = None
    if args.color_extrinsic == "apply":
        if "colorToDepthExtrinsics" not in meta:
            print(f"[precompute] --color-extrinsic apply but {paths['txt']} has "
                  f"no colorToDepthExtrinsics line", file=sys.stderr)
            return 2
        c2d = mat4_from_txt(meta["colorToDepthExtrinsics"])

    labels = LabelFiltZip(paths["labels"])
    reader = SensReader(paths["sens"])
    k_depth = np.asarray(reader.intrinsic_depth, dtype=np.float64)
    k_color = np.asarray(reader.intrinsic_color, dtype=np.float64)
    img_w, img_h = int(reader.color_width), int(reader.color_height)
    poses, offsets = reader.scan_index()
    n_bad_pose = int((~np.isfinite(poses).all(axis=(1, 2))).sum())
    try:
        first_idx = first_valid_pose_index(poses)
    except ValueError as e:
        print(f"[precompute] {args.scene}: {e}", file=sys.stderr)
        return 2
    try:
        t_world = world_transform(poses, args.world_frame, align, first_idx)
    except ValueError as e:
        print(f"[precompute] {e}", file=sys.stderr)
        return 2

    all_idx = [i for i in labels.indices() if i < poses.shape[0]]
    selected = select_indices(all_idx, args.start, args.stop, args.step,
                              args.max_frames)
    if not selected:
        print("[precompute] no frames selected", file=sys.stderr)
        return 2

    # Checkpoint identity first: part of the fingerprint, needs no torch.
    if args.no_model:
        prov: Dict[str, Any] = {"checkpoint": "none", "checkpoint_kind": "none",
                                "checkpoint_sha256": "none"}
    else:
        if not args.checkpoint:
            print("[precompute] --checkpoint is required unless --no-model",
                  file=sys.stderr)
            return 2
        if not os.path.isfile(args.checkpoint):
            print(f"[precompute] checkpoint not found: {args.checkpoint}",
                  file=sys.stderr)
            return 2
        prov = rp.checkpoint_provenance(args.checkpoint)
        if prov["checkpoint_kind"] == "best":
            print("[precompute] NOTE: 'best.pth' was selected on a validation "
                  "split; use last.pth for numbers that go into a table.",
                  file=sys.stderr)

    semantic_transport = "alpha"
    if args.checkpoint:
        try:
            from evidential.ckpt_io import load_checkpoint as _lc
            if str(_lc(args.checkpoint).get("edl_mode", "vanilla")) == "flexible":
                semantic_transport = "alpha+tau*p"
        except Exception as exc:                 # pragma: no cover - provenance only
            print(f"[precompute] WARNING: could not read edl_mode ({exc}); "
                  f"recording semantic_transport='alpha'", file=sys.stderr)

    fingerprint = dict(prov)
    fingerprint.update({
        "sequence": args.scene, "lidar": LIDAR_TAG,
        "image_size": [img_w, img_h],
        "depth_size": [int(reader.depth_width), int(reader.depth_height)],
        "depth_stride": int(args.depth_stride),
        "color_extrinsic": args.color_extrinsic,
        "scale": args.scale, "fp16": bool(args.fp16),
        "min_range": args.min_range, "max_range": args.max_range,
        "keep_ignore": bool(args.keep_ignore), "gt_source": args.gt_source,
        "pixel_gather": "round",
        "world_frame_mode": args.world_frame,
        "world_pose_index": int(first_idx if args.world_frame == "first_pose" else -1),
        "label_space": label_meta["label_space"],
        "label_tsv_sha256": label_meta["label_tsv_sha256"],
        "semantic_transport": semantic_transport,
    })

    old_index = rp.read_existing_index(args.out)
    if old_index is not None and args.overwrite:
        mism, _ = compare_fingerprint(old_index, fingerprint)
        stale = sorted({int(f.get("index", -1)) for f in old_index.get("frames", [])}
                       - set(selected))
        if mism and stale:
            print(f"[precompute] --overwrite would leave {len(stale)} frames of "
                  f"the previous settings behind (first: {stale[:5]}) while "
                  f"index.json advertises the new ones. Select the whole "
                  f"existing set or write into a fresh --out.", file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            return 3
    if old_index is not None and not args.overwrite:
        mism, unknown = compare_fingerprint(old_index, fingerprint)
        if mism:
            print("[precompute] REFUSING to mix frame sets: "
                  + index_path(args.out) + " was written with different settings:",
                  file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            print("[precompute] use a different --out, or --overwrite.",
                  file=sys.stderr)
            return 3
        if unknown and not args.quiet:
            print("[precompute] existing index.json predates these fields, "
                  "cannot verify: " + ", ".join(unknown), file=sys.stderr)

    if args.check_only:
        reader.close()
        labels.close()
        if old_index is None:
            print(f"[precompute] --check-only: no index.json in {args.out}",
                  file=sys.stderr)
            return 3
        have = {int(f.get("index", -1)) for f in old_index.get("frames", [])}
        want = set(selected)
        missing, extra = sorted(want - have), sorted(have - want)
        print(f"[precompute] --check-only: {len(have)} frames indexed, "
              f"{len(want)} selected ({len(missing)} missing, {len(extra)} extra)")
        if missing:
            print(f"[precompute] index.json does not cover {len(missing)} "
                  f"selected frames (first: {missing[:5]})", file=sys.stderr)
            return 3
        if extra and not args.quiet:
            print(f"[precompute] note: index.json holds {len(extra)} frames "
                  f"beyond the current selection", file=sys.stderr)
        return 0

    seg = None
    num_classes, class_names = NUM_SUN37, list(SUNRGBD37_NAMES)
    if not args.no_model:
        seg = rp.EvidentialSegmenter(args.checkpoint, args.device, args.fp16,
                                     args.scale)
        num_classes, class_names = seg.num_classes, seg.class_names
        prov["checkpoint_epoch"] = seg.ck.get("epoch")
        prov["checkpoint_val_miou"] = seg.ck.get("miou")
        prov["checkpoint_val_ece"] = seg.ck.get("ece")
        prov["checkpoint_dataset"] = seg.ck.get("dataset")
        prov["checkpoint_backbone"] = seg.ck.get("backbone")
        if num_classes != NUM_SUN37:
            print(f"[precompute] checkpoint has {num_classes} classes but the "
                  f"ScanNet ground truth is built in the {NUM_SUN37}-class sun37 "
                  f"space; the two do not line up and every metric would be "
                  f"meaningless.", file=sys.stderr)
            return 2
        if [c.lower() for c in class_names] != [c.lower() for c in SUNRGBD37_NAMES]:
            print("[precompute] checkpoint class_names differ from "
                  "SUNRGBD37_NAMES; the gt columns would not be the head's "
                  "columns.", file=sys.stderr)
            print(f"[precompute]   checkpoint: {class_names}", file=sys.stderr)
            return 2
    fingerprint["num_classes"] = num_classes

    palette = [[(37 * i + 60) % 256, (91 * i + 30) % 256, (151 * i + 90) % 256]
               for i in range(num_classes)]
    try:
        if seg is not None:
            from evidential.ckpt_io import palette_for
            palette = [list(c) for c in palette_for(seg.ck)]
    except Exception:                                   # pragma: no cover
        pass
    lut_bgr = rp.palette_bgr_lut(palette)

    os.makedirs(args.out, exist_ok=True)
    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    index = make_index(args.scene, LIDAR_TAG, num_classes, class_names,
                       prov["checkpoint"], [],
                       image_size=[img_w, img_h],
                       depth_size=[int(reader.depth_width), int(reader.depth_height)],
                       depth_stride=int(args.depth_stride),
                       color_extrinsic=args.color_extrinsic,
                       scale=args.scale, fp16=bool(args.fp16),
                       min_range=args.min_range, max_range=args.max_range,
                       keep_ignore=bool(args.keep_ignore),
                       gt_source=args.gt_source, pixel_gather="round",
                       world_frame_mode=args.world_frame,
                       world_pose_index=fingerprint["world_pose_index"],
                       frames_mode="label-filt",
                       timestamps="sens-timestamp-color",
                       dataset="scannet",
                       scene_type=meta.get("sceneType", ""),
                       num_frames_in_scan=int(reader.num_frames),
                       frames_with_invalid_pose=n_bad_pose,
                       semantic_transport=semantic_transport,
                       scannet20_miou_classes=list(SCANNET20_IN_SUN37),
                       **{k: v for k, v in label_meta.items()},
                       **{k: v for k, v in prov.items() if k != "checkpoint"})
    index["checkpoint"] = prov["checkpoint"]
    if args.world_frame == "first_pose":
        index["world_frame"] = "first-pose-of-sequence"
    else:
        index["world_frame"] = ("scannet-reconstruction" if args.world_frame == "scannet"
                                else "scannet-axis-aligned")

    stats = rp.Stats(num_classes)
    skipped: Dict[str, int] = {}
    n_depth_nonzero = 0

    def skip(reason: str, msg: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        if not args.quiet:
            print(f"[precompute] skip ({reason}): {msg}", file=sys.stderr)

    if not args.quiet:
        print(f"[precompute] scene={args.scene} ({meta.get('sceneType','?')}) "
              f"frames={len(selected)} of {len(all_idx)} annotated / "
              f"{reader.num_frames} in scan ({n_bad_pose} invalid poses) "
              f"checkpoint={prov['checkpoint']}[{prov['checkpoint_kind']}, sha "
              f"{prov['checkpoint_sha256'][:12]}] gt_source={args.gt_source} "
              f"world={index['world_frame']} depth_stride={args.depth_stride} "
              f"scale={args.scale} fp16={args.fp16} out={args.out}")

    t_loop = time.perf_counter()
    t_model = 0.0
    n_done = 0

    # Reuse pass first: an existing .hbf written with these settings is read
    # back (its counters are not stored, hence the Nones) and never recomputed.
    todo: List[int] = []
    for i in selected:
        out_path = os.path.join(args.out, frame_filename(i))
        if not (os.path.isfile(out_path) and not args.overwrite):
            todo.append(i)
            continue
        try:
            fr_old = read_frame(out_path)
        except ValueError as e:
            skip("corrupt-existing", f"{out_path}: {e}")
            todo.append(i)
            continue
        stats.add(i, None, None, None, fr_old["gt"], fr_old["alpha"], fr_old["n"])
        index["frames"].append({"file": os.path.basename(out_path), "index": i,
                                "n": fr_old["n"]})
        skipped["reused-existing"] = skipped.get("reused-existing", 0) + 1

    for i in todo:
        out_path = os.path.join(args.out, frame_filename(i))
        try:
            fr = reader.frame_at(i, int(offsets[i]))
        except ValueError as e:
            skip("bad-record", f"frame {i}: {e}")
            continue
        if not fr.pose_valid:
            skip("invalid-pose", f"frame {i}: camera_to_world is non-finite")
            continue
        try:
            depth = reader.decode_depth(fr)
            rgb = reader.decode_color(fr)
        except (ValueError, NotImplementedError) as e:
            skip("bad-payload", f"frame {i}: {e}")
            continue
        if rgb.shape[0] != img_h or rgb.shape[1] != img_w:
            skip("image-size", f"frame {i}: {rgb.shape[1]}x{rgb.shape[0]}")
            continue
        try:
            ids = labels.read_ids(i)
        except (KeyError, ValueError) as e:
            skip("missing-label", f"frame {i}: {e}")
            continue
        if ids.shape[0] != img_h or ids.shape[1] != img_w:
            skip("label-size", f"frame {i}: label {ids.shape[1]}x{ids.shape[0]} "
                               f"!= colour {img_w}x{img_h}")
            continue

        xyz_cam, n_nonzero = backproject(depth, k_depth, args.depth_stride,
                                         args.min_range, args.max_range)
        n_depth_nonzero += n_nonzero
        n_range = int(xyz_cam.shape[0])
        if n_range == 0:
            skip("empty-depth", f"frame {i}: no return inside the range gate")
            continue
        u, v, in_img = project_to_color(xyz_cam, k_color, c2d, img_w, img_h)
        xyz_cam = xyz_cam[in_img]
        u, v = u[in_img], v[in_img]
        n_img = int(xyz_cam.shape[0])
        if n_img == 0:
            skip("empty-projection", f"frame {i}: nothing inside the image")
            continue

        gt = lut[ids[v, u].astype(np.int64)]
        rgb_pts = rgb[v, u]

        if seg is not None:
            t0 = time.perf_counter()
            alpha_full = seg.infer(rgb)
            alpha = seg.gather(alpha_full, u, v)
            if seg.device.type == "cuda":
                seg.torch.cuda.synchronize()
            t_model += time.perf_counter() - t0
        else:
            alpha_full = None
            alpha = np.ones((n_img, num_classes), dtype=np.float32)

        t_frame = t_world @ np.asarray(fr.pose, dtype=np.float64)
        hom = np.concatenate([xyz_cam, np.ones((n_img, 1))], axis=1)
        xyz_world = (t_frame @ hom.T).T[:, :3].astype(np.float32)
        origin = t_frame[:3, 3].astype(np.float32)

        keep = (np.ones(n_img, dtype=bool) if args.keep_ignore
                else (gt != IGNORE))
        n_written = int(keep.sum())
        if n_written == 0:
            skip("all-ignore", f"frame {i}: every point has gt==255")
            continue
        stamp = fr.stamp if fr.stamp > 0 else i / 30.0
        write_frame(out_path, xyz_world[keep], alpha[keep], gt[keep],
                    rgb_pts[keep], origin, i, stamp)
        index["frames"].append({"file": os.path.basename(out_path), "index": i,
                                "n": n_written})
        rec = stats.add(i, n_nonzero, n_range, n_img, gt,
                        alpha if seg is not None else None, n_written)
        n_done += 1

        if args.viz_dir and (n_done - 1) % max(1, args.viz_every) == 0:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            depth_pts = xyz_cam[:, 2].astype(np.float64)
            cv2.imwrite(os.path.join(args.viz_dir, f"{i:06d}_gt.jpg"),
                        rp.overlay_points(bgr, u, v, gt, depth_pts, lut_bgr),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            if alpha_full is not None:
                pred_pts = np.argmax(alpha, axis=1).astype(np.uint8)
                pred_img = alpha_full.argmax(0).to("cpu").numpy().astype(np.uint8)
                blend = cv2.addWeighted(bgr, 0.55, lut_bgr[pred_img], 0.45, 0.0)
                cv2.imwrite(os.path.join(args.viz_dir, f"{i:06d}_pred.jpg"),
                            rp.overlay_points(blend, u, v, pred_pts, depth_pts,
                                              lut_bgr),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])

        if not args.quiet and (n_done % 10 == 0 or i == todo[-1]):
            el = time.perf_counter() - t_loop
            print(f"[precompute] {n_done}/{len(todo)} idx={i} "
                  f"depth={rec['n_scan']} range={rec['n_range']} img={n_img} "
                  f"valid={rec['n_valid']} acc={rec['acc']:.3f} | "
                  f"{n_done / max(el, 1e-9):.2f} fr/s "
                  f"(model {t_model / max(n_done, 1) * 1e3:.0f} ms/fr)")
        if args.index_every and n_done % args.index_every == 0:
            write_index(args.out, index)

    reader.close()
    labels.close()

    index["frames"].sort(key=lambda r: r["index"])
    write_index(args.out, index)
    summary = stats.summary(class_names)
    summary["gt_source"] = args.gt_source
    summary["provenance"] = prov
    summary["label_bridge"] = label_meta
    summary["label_spelling_differences"] = spelling
    summary["skipped"] = skipped
    summary["frames_with_invalid_pose_in_scan"] = n_bad_pose
    summary["world_frame"] = index["world_frame"]
    summary["seconds_total"] = time.perf_counter() - t_start
    summary["seconds_model"] = t_model
    summary["frames_per_second"] = n_done / max(time.perf_counter() - t_loop, 1e-9)
    summary["args"] = {k_: (os.path.basename(v) if k_ in ("data_root", "checkpoint",
                                                          "out", "viz_dir")
                            and isinstance(v, str) else v)
                       for k_, v in vars(args).items()}
    with open(os.path.join(args.out, "precompute_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"[precompute] done: {n_done} frames computed, "
          f"{skipped.get('reused-existing', 0)} reused, skipped={skipped} "
          f"in {summary['seconds_total']:.1f}s "
          f"({summary['frames_per_second']:.2f} fr/s)")
    print(f"[precompute] points/frame (over the {summary['frames_projected']} "
          f"projected frames): depth_nonzero={summary['points_per_frame_scan']:.0f} "
          f"range={summary['points_per_frame_range']:.0f} "
          f"in-image={summary['points_per_frame_in_image']:.0f}; "
          f"written={summary['points_per_frame_written']:.0f} (all "
          f"{summary['frames']} frames); gt!=255 fraction="
          f"{summary['fraction_gt_valid_projected']:.3f}")
    print(f"[precompute] argmax(alpha) vs {args.gt_source} gt: point accuracy="
          f"{summary['point_accuracy']:.3f} "
          f"mIoU(present)={summary['mean_iou_present']:.3f}")
    print(f"[precompute] {'class':<16}{'gt':>10}{'pred':>10}{'recall':>8}{'iou':>7}")
    for name, rec in summary["per_class"].items():
        r = "-" if rec["recall"] is None else f"{rec['recall']:.3f}"
        io = "-" if rec["iou"] is None else f"{rec['iou']:.3f}"
        print(f"[precompute] {name:<16}{rec['gt']:>10}{rec['pred']:>10}{r:>8}{io:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
