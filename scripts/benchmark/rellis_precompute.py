#!/usr/bin/env python3
"""
RELLIS-3D LiDAR -> evidential semantic frames (.hbf) for the outdoor mapping
benchmark (EBS / E2-BKI protocol).

Per selected camera frame i of a sequence:
  1. run the evidential SegFormer checkpoint on the 1920x1200 image
     (RGB, ImageNet mean/std, downscaled by --scale as in training, Dirichlet
     alpha bilinearly upsampled back to full resolution);
  2. load scan i (+ its SemanticKITTI-style label), gate by range, project into
     the image with the official RELLIS calibration (FOV pre-filter, Brown-Conrady
     distortion), keep in-image returns; Velodyne scans are first moved into the
     Ouster frame with vel2os1.yaml read directly (--vel2os1 direct, validated on
     seq 00004; 'inverted' = EvSemMap's reading, ~7 pts worse);
  3. gather alpha and RGB at the projected pixel (round(u), round(v)), take the
     per-point ground truth from --gt-source (255 = ignore), transform xyz into
     the benchmark world frame (frame of the sequence's FIRST pose, poses.txt
     row 0) and write <out>/<index>.hbf; <out>/index.json lists the frames in
     playback order and <out>/precompute_stats.json holds the sanity statistics.

Ground truth (``--gt-source``, recorded in index.json and checked by the C++
runner against ``benchmark.gt_source`` of the config):

  lidar_label       the scan's own SemanticKITTI-style .label mapped through the
                    RELLIS ontology (default, = config/benchmark_rellis.yaml):
                    the label of the queried point itself, which is what
                    "query the maps at ground truth point coordinates" asks for;
  image_projection  the image annotation (pylon_camera_node_label_id) read at
                    the projected pixel.  The two disagree on ~26 % of the
                    projected returns (rellis_lidar.load_vel2os1), so numbers
                    from the two sources are NOT comparable with each other;
  labeled_images    for recordings of our own rig (scripts/rig), of which few or
                    no images are labeled.  An annotated image holds the class
                    ids of the network, 255 = no label, and frames without one
                    are kept and carry no reference.

A frames directory is single-source: the settings that shape the .hbf payload
(checkpoint, scale, lidar, extrinsic convention, range gate, gt source) are
fingerprinted in index.json and an incompatible re-run is refused rather than
silently mixed (--overwrite recomputes, --check-only only validates).

Sanity number to look at: per-point accuracy of argmax(alpha) vs the ground
truth (printed at the end).  With a correct projection it lands roughly
in 0.6-0.85 for the rellis7 checkpoint; << 0.4 indicates a frame/axis bug.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  $PY scripts/benchmark/rellis_precompute.py --seq 00004 --lidar vel \
      --checkpoint checkpoints/segformer_b2_rellis7/best.pth \
      --out /tmp/frames_00004 --frames annotated --max-frames 40 --fp16 \
      --viz-dir /tmp/frames_00004_viz
  # projection-only check without a GPU / checkpoint (alpha = 1, vacuous):
  $PY scripts/benchmark/rellis_precompute.py --seq 00004 --lidar vel --no-model \
      --out /tmp/f --max-frames 5 --viz-dir /tmp/f_viz

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import rellis_lidar as rl  # noqa: E402
from benchmark.frame_format import (  # noqa: E402
    frame_filename, index_path, make_index, read_frame, write_frame, write_index)

GT_SOURCES = ("lidar_label", "image_projection", "labeled_images")

# index.json keys that describe how the .hbf payload was produced.  A frames
# directory may only be extended with identical values -- reusing frames that
# were written by a different checkpoint / scale / LiDAR / extrinsic convention
# while index.json advertises the new settings attributes results to a model
# that never ran.  Keys that only select WHICH frames are written (--frames,
# --start/--stop/--step/--max-frames) are deliberately absent, so resuming a
# crashed run and extending a frame set still work.
FINGERPRINT_KEYS = ("sequence", "lidar", "num_classes", "lidar_chain",
                    "vel2os1_convention", "checkpoint", "checkpoint_sha256",
                    "scale", "fp16", "min_range", "max_range", "keep_ignore",
                    "gt_source", "pixel_gather", "world_pose_index", "image_size",
                    "semantic_transport", "correction", "release")

# What the stored alpha column means. "alpha" is the head's raw concentration, which
# is the head's own uncertainty only for vanilla EDL; "alpha+tau*p" folds F-EDL's
# anchor in so the runner's C/S and alpha/S reproduce F-EDL's vacuity and mean.
# An index written before this field existed is treated as "alpha", which makes every
# pre-fix F-EDL frame set a MISMATCH rather than an unknown -- deliberately, because
# those frames carry F-EDL alpha read as vanilla vacuity and are invalid. Reusing them
# silently is exactly how the invalid numbers would come back wearing the fix's name.
LEGACY_FINGERPRINT_DEFAULTS = {"semantic_transport": "alpha", "correction": None, "release": None}

DEFAULT_DATA_ROOT = os.environ.get("RELLIS_ROOT") or os.path.join(
    os.path.expanduser("~"), "hesfm_dataset", "Rellis-3D", "Rellis-3D")


def resolve_seq_dir(data_root: str, seq: str) -> str:
    """``<root>/<seq>`` or, if the root is the download dir, ``<root>/Rellis-3D/<seq>``."""
    root = os.path.expanduser(data_root)
    for cand in (os.path.join(root, seq), os.path.join(root, "Rellis-3D", seq)):
        if os.path.isdir(cand):
            return cand
    return os.path.join(root, seq)


# ---------------------------------------------------------------------------
# 2-D evidential segmentation
# ---------------------------------------------------------------------------

class EvidentialSegmenter:
    """Runs a HESFM evidential SegFormer checkpoint on full RELLIS frames.

    Inference reproduces the training preprocessing (RGB, ImageNet mean/std,
    image downscaled by ``scale`` -- 0.5 == the trainer's ``--ds-factor 2``);
    the wrapper upsamples alpha from H/4 of the *scaled* input to
    ``target_size`` = the full frame.  Downscaling uses cv2.INTER_AREA
    (anti-aliased, closest to PIL's BILINEAR resize used by the loader).
    """

    def __init__(self, checkpoint: str, device: str = "cuda:0", fp16: bool = False,
                 scale: float = 0.5):
        import torch
        from evidential.ckpt_io import (IMAGENET_MEAN, IMAGENET_STD,
                                        build_model_from_checkpoint, load_checkpoint)

        self.torch = torch
        self.ck = load_checkpoint(checkpoint)
        if device.startswith("cuda") and not torch.cuda.is_available():
            warnings.warn("CUDA not available; falling back to CPU")
            device = "cpu"
        self.device = torch.device(device)
        self.model = build_model_from_checkpoint(self.ck, device=str(self.device))
        self.fp16 = bool(fp16) and self.device.type == "cuda"
        self.scale = float(scale)
        self.num_classes = int(self.ck["num_classes"])
        self.class_names = list(self.ck["class_names"])
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    def infer(self, rgb_u8: np.ndarray):
        """(H, W, 3) uint8 RGB -> alpha torch tensor (C, H, W) float32 on device."""
        import cv2
        torch = self.torch
        h, w = rgb_u8.shape[:2]
        if self.scale != 1.0:
            nw, nh = int(round(w * self.scale)), int(round(h * self.scale))
            interp = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
            small = cv2.resize(rgb_u8, (nw, nh), interpolation=interp)
        else:
            small = rgb_u8
        x = torch.from_numpy(np.ascontiguousarray(small)).to(self.device)
        x = x.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = (x - self.mean) / self.std
        ctx = (torch.autocast("cuda", dtype=torch.float16) if self.fp16
               else contextlib.nullcontext())
        with torch.no_grad(), ctx:
            out = self.model(x, target_size=(h, w))

        # F-EDL transport. The head emits (alpha, p, tau); the frame format carries
        # only alpha, and the C++ runner recomputes the map's vacuity as C/S and its
        # mean as alpha/S from it. For vanilla EDL that is exactly the head's own
        # uncertainty. For F-EDL it is not: the flexible part lives in tau and p, and
        # keeping alpha alone delivers "F-EDL's alpha read with vanilla vacuity",
        # which is neither method. Every F-EDL frame set written before this line
        # existed is invalid for that reason.
        #
        # Folding the anchor into the concentration fixes it with no format or C++
        # change, because the algebra collapses:
        #
        #   alpha_eff = mu * (C / u_fedl)                       (what we want stored)
        #             = ((alpha + tau*p)/(alpha0 + tau)) * (alpha0 + tau)
        #             = alpha + tau*p
        #
        # using C/u_fedl = alpha0 + tau. So the runner's own C/S reproduces F-EDL's
        # vacuity and its alpha/S reproduces F-EDL's mean, exactly.
        #
        # Write it additively, NOT as mu*(C/u). The two are algebraically identical
        # and numerically are not: mu*(C/u) lands below 1.0 for ~14% of entries in
        # fp64 and fp16, where frame_format.write_frame's clip at 1 fires and
        # silently corrupts both the mean and the vacuity. alpha + tau*p cannot:
        # alpha_c = softplus(.) + 1 >= 1 and tau*p_c > 0, so alpha_eff_c > 1 by
        # construction, and the clip is a provable no-op.
        #
        # Vanilla stays bit-identical: evidential_head sets tau = zeros for
        # flexible=False, so tau*p is exactly +0.0 and alpha + 0.0 == alpha bitwise.
        # That is what keeps the published off-road numbers and the three
        # ablation tables reproducible from the existing frame sets.
        a = out["alpha"][0].float()
        if "tau" in out and "p" in out:
            a = a + out["tau"][0].float() * out["p"][0].float()

        if not bool(torch.isfinite(a).all()) or float(a.min()) < 1.0:
            raise ValueError(
                "alpha_eff has a non-finite entry or one below 1.0; write_frame's "
                "clip would corrupt the stored mean and vacuity. This cannot happen "
                "for the shipped heads and means the evidence function changed."
            )
        return a

    def gather(self, alpha_chw, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """alpha (C,H,W) at integer pixels -> (M, C) float32 numpy."""
        torch = self.torch
        ut = torch.from_numpy(np.ascontiguousarray(u)).to(alpha_chw.device)
        vt = torch.from_numpy(np.ascontiguousarray(v)).to(alpha_chw.device)
        a = alpha_chw[:, vt, ut].t().contiguous()
        return a.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def indices_from_lst(path: str, seq: str) -> List[int]:
    """Scan indices of ``seq`` listed in a RELLIS lidar split .lst file."""
    idxs = set()
    with open(path, "r") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            parts = tok[0].replace("\\", "/").split("/")
            if len(parts) < 2 or parts[0] != seq:
                continue
            stem = os.path.splitext(parts[-1])[0]
            if stem.isdigit():
                idxs.add(int(stem))
    return sorted(idxs)


def select_frames(seq_dir: str, seq: str, mode: str, start: int, stop: Optional[int],
                  step: int, max_frames: Optional[int]) -> List[rl.FrameRef]:
    if mode == "annotated":
        frames = rl.list_image_frames(seq_dir, annotated_only=True)
    elif mode == "all":
        frames = rl.list_image_frames(seq_dir, annotated_only=False)
    else:
        if not os.path.isfile(mode):
            raise FileNotFoundError(f"--frames: not 'all'|'annotated' and not a file: {mode}")
        wanted = set(indices_from_lst(mode, seq))
        frames = [f for f in rl.list_image_frames(seq_dir) if f.index in wanted]
        if not frames:
            warnings.warn(f"{mode}: no indices for sequence {seq}")
    frames = [f for f in frames if f.index >= start and (stop is None or f.index < stop)]
    frames = frames[::max(1, step)]
    if max_frames is not None and max_frames >= 0:
        frames = frames[:max_frames]
    return frames


def checkpoint_tag(path: str) -> str:
    """``<run-dir>/<file>`` -- 'best.pth' alone is identical for every model."""
    p = str(path).rstrip("/")
    base, parent = os.path.basename(p), os.path.basename(os.path.dirname(p))
    return "{}/{}".format(parent, base) if parent else base


def file_sha256(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_kind(path: str) -> str:
    """'best' (selected on the validation split) | 'last' (final epoch) | other.

    The trainer's validation split IS the held-out benchmark sequence, so a
    'best' checkpoint is selected on the test sequence; benchmark numbers
    should come from 'last'.  Recorded so a result can say which it was.
    """
    stem = os.path.splitext(os.path.basename(str(path)))[0].lower()
    return stem if stem in ("best", "last") else "other:" + stem


def checkpoint_provenance(path: str) -> Dict[str, Any]:
    """Identity of a checkpoint file, independent of any torch import."""
    return {"checkpoint": checkpoint_tag(path),
            "checkpoint_kind": checkpoint_kind(path),
            "checkpoint_sha256": file_sha256(path)}


def _fingerprint_equal(old: Any, new: Any) -> bool:
    if isinstance(old, float) or isinstance(new, float):
        try:
            return abs(float(old) - float(new)) <= 1e-12
        except (TypeError, ValueError):
            return False
    if isinstance(old, list) and isinstance(new, list):
        return [str(x) for x in old] == [str(x) for x in new]
    return old == new


def compare_fingerprint(old_index: Dict[str, Any], new_index: Dict[str, Any],
                        keys: Tuple[str, ...] = FINGERPRINT_KEYS,
                        legacy_defaults: Optional[Dict[str, Any]] = None
                        ) -> Tuple[List[str], List[str]]:
    """(mismatches, unknowns) between an existing index.json and this run.

    ``keys`` / ``legacy_defaults`` default to the RELLIS fingerprint, so the
    RELLIS path is unchanged; ``kitti360_precompute.py`` passes its own sets
    rather than duplicating this function.

    A key the old index does not carry cannot be checked (it predates the
    field); it is reported separately so the caller can warn instead of abort.
    A legacy ``checkpoint`` recorded as a bare basename matches the basename of
    the new tag -- that is all the old format could distinguish.
    """
    if legacy_defaults is None:
        legacy_defaults = LEGACY_FINGERPRINT_DEFAULTS
    mismatches: List[str] = []
    unknowns: List[str] = []
    for key in keys:
        if key not in new_index:
            continue
        if key not in old_index:
            if key in legacy_defaults:
                old = legacy_defaults[key]
                if not _fingerprint_equal(old, new_index[key]):
                    mismatches.append(
                        "{}: {!r} (existing, assumed from a pre-{} index) != {!r} "
                        "(requested)".format(key, old, key, new_index[key]))
                continue
            unknowns.append(key)
            continue
        old, new = old_index[key], new_index[key]
        if _fingerprint_equal(old, new):
            continue
        if key == "checkpoint" and isinstance(old, str) and "/" not in old:
            old_cmp, new_cmp = old, os.path.basename(str(new))
            if old_cmp == new_cmp:
                unknowns.append("checkpoint (legacy basename '%s')" % old)
                continue
            mismatches.append("{}: {!r} (existing) != {!r} (requested)".format(key, old, new))
            continue
        mismatches.append("{}: {!r} (existing) != {!r} (requested)".format(key, old, new))
    return mismatches, unknowns


def read_existing_index(out_dir: str) -> Optional[Dict[str, Any]]:
    path = index_path(out_dir)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (ValueError, OSError) as e:
        warnings.warn("{}: unreadable ({}), treated as absent".format(path, e))
        return None


def gt_at_pixels(label_id_png: str, u: np.ndarray, v: np.ndarray,
                 num_classes: Optional[int] = None) -> np.ndarray:
    """gt of the image annotation at the projected pixels.  The files of RELLIS-3D
    store ontology ids, the same space the LiDAR .label uses, and give offroad7.
    With ``num_classes`` the file stores the class ids of the network itself."""
    import cv2
    ids = cv2.imread(label_id_png, cv2.IMREAD_UNCHANGED)
    if ids is None:
        raise ValueError("cannot read {}".format(label_id_png))
    if ids.ndim == 3:
        ids = ids[..., 0]
    if num_classes is not None:
        ids = ids[v, u]
        return np.where(ids < num_classes, ids, rl.OFFROAD7_IGNORE_INDEX).astype(np.uint8)
    return rl.ontology_to_offroad7(ids[v, u].astype(np.int64))


def palette_bgr_lut(palette_rgb: List[List[int]]) -> np.ndarray:
    lut = np.full((256, 3), 128, dtype=np.uint8)            # 255/unknown = grey
    for i, (r, g, b) in enumerate(palette_rgb):
        lut[i] = (b, g, r)
    return lut


def overlay_points(bgr: np.ndarray, u: np.ndarray, v: np.ndarray, labels: np.ndarray,
                   depth: np.ndarray, lut_bgr: np.ndarray, radius: int = 1) -> np.ndarray:
    """Stamp (2r+1)^2 squares coloured by ``labels`` (far points first)."""
    out = bgr.copy()
    h, w = out.shape[:2]
    order = np.argsort(-depth)
    u, v, col = u[order], v[order], lut_bgr[labels[order]]
    for dv in range(-radius, radius + 1):
        vv = np.clip(v + dv, 0, h - 1)
        for du in range(-radius, radius + 1):
            uu = np.clip(u + du, 0, w - 1)
            out[vv, uu] = col
    return out


def load_image_rgb(path: str) -> Optional[np.ndarray]:
    import cv2
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Stats:
    """Running sanity statistics (confusion of argmax(alpha) vs LiDAR gt)."""

    def __init__(self, num_classes: int):
        self.c = num_classes
        self.conf = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.frames = 0
        self.frames_projected = 0     # frames actually projected this run
        self.n_scan = 0
        self.n_range = 0
        self.n_img = 0
        self.n_valid = 0
        self.n_valid_projected = 0
        self.n_written = 0
        self.per_frame: List[Dict[str, Any]] = []

    def add(self, index: int, n_scan: Optional[int], n_range: Optional[int],
            n_img: Optional[int], gt: np.ndarray, alpha: np.ndarray,
            n_written: int) -> Dict[str, Any]:
        """Accumulate one frame.

        ``n_scan``/``n_range``/``n_img`` are the projection counters and are
        None for a frame read back from disk (they are not stored in the .hbf);
        they are then averaged over projected frames only, instead of being fed
        the written count -- which used to make points_per_frame_scan collapse
        to the written count and fraction_gt_valid jump to ~1.0 on any re-run.
        The written count and the confusion/accuracy are exact for a reused
        frame and stay over all frames.
        """
        valid = gt != rl.OFFROAD7_IGNORE_INDEX
        n_valid = int(valid.sum())
        acc = float("nan")
        if n_valid and alpha is not None:       # alpha None: --no-model (vacuous), no accuracy
            pred = np.argmax(alpha[valid], axis=1)
            g = gt[valid].astype(np.int64)
            self.conf += np.bincount(g * self.c + pred, minlength=self.c * self.c
                                     ).reshape(self.c, self.c)
            acc = float((pred == g).mean())
        self.frames += 1
        projected = n_img is not None
        if projected:
            self.frames_projected += 1
            self.n_scan += int(n_scan or 0)
            self.n_range += int(n_range or 0)
            self.n_img += int(n_img)
        self.n_valid += n_valid
        if projected:
            self.n_valid_projected += n_valid
        self.n_written += n_written
        rec = {"index": index, "n_scan": n_scan, "n_range": n_range, "n_img": n_img,
               "n_valid": n_valid, "n_written": n_written, "acc": acc,
               "projected": projected}
        self.per_frame.append(rec)
        return rec

    def summary(self, class_names: List[str]) -> Dict[str, Any]:
        conf = self.conf
        tp = np.diag(conf).astype(np.float64)
        gt_hist = conf.sum(1)
        pred_hist = conf.sum(0)
        union = gt_hist + pred_hist - tp
        iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
        total = conf.sum()
        f = max(self.frames, 1)
        # Projection counters average over projected frames only (see add()).
        fp = self.frames_projected
        nan = float("nan")
        return {
            "frames": self.frames,
            "frames_projected": self.frames_projected,
            "frames_reused": self.frames - self.frames_projected,
            "points_per_frame_scan": (self.n_scan / fp) if fp else nan,
            "points_per_frame_range": (self.n_range / fp) if fp else nan,
            "points_per_frame_in_image": (self.n_img / fp) if fp else nan,
            "points_per_frame_written": self.n_written / f,
            "fraction_gt_valid_projected": (self.n_valid_projected / self.n_img) if self.n_img else nan,
            "point_accuracy": float(tp.sum() / total) if total else float("nan"),
            "mean_iou_present": float(np.nanmean(iou[gt_hist > 0])) if (gt_hist > 0).any() else float("nan"),
            "per_class": {
                name: {"gt": int(gt_hist[i]), "pred": int(pred_hist[i]),
                       "iou": (None if np.isnan(iou[i]) else float(iou[i])),
                       "recall": (float(tp[i] / gt_hist[i]) if gt_hist[i] else None)}
                for i, name in enumerate(class_names)},
            "confusion_gt_rows_pred_cols": conf.tolist(),
        }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                   help="RELLIS-3D root holding 00000..00004, or the download dir that holds "
                        "Rellis-3D/ (default: $RELLIS_ROOT or ~/hesfm_dataset/Rellis-3D/Rellis-3D)")
    p.add_argument("--seq", required=True, help="sequence id, e.g. 00004")
    p.add_argument("--checkpoint", default=None, help="evidential checkpoint (best.pth)")
    p.add_argument("--out", required=True, help="output frames dir (index.json + *.hbf)")
    p.add_argument("--lidar", choices=sorted(rl.LIDAR_DIRS), default="os1",
                   help="os1 (protocol default) or vel (Velodyne, chained through vel2os1)")
    p.add_argument("--vel2os1", choices=("direct", "inverted"), default="direct",
                   help="reading of vel2os1.yaml: 'direct' (as stored, validated on seq 00004) "
                        "or 'inverted' (EvSemMap lidar2img convention); only matters for --lidar vel")
    p.add_argument("--frames", default="annotated",
                   help="all | annotated | path to a lidar split .lst (default: annotated)")
    p.add_argument("--gt-source", choices=GT_SOURCES, default="lidar_label",
                   help="per-point reference label: lidar_label = the scan's own "
                        ".label through the RELLIS ontology (default, = "
                        "config/benchmark_rellis.yaml benchmark.gt_source); "
                        "image_projection = pylon_camera_node_label_id at the "
                        "projected pixel; labeled_images = own recordings, the "
                        "png holds class ids of the network and may be missing. "
                        "The first two disagree on ~26%% of the returns "
                        "and are not comparable with each other; the choice is "
                        "recorded in index.json and checked by hesfm_benchmark.")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None, help="exclusive scan index bound")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--scale", type=float, default=0.5,
                   help="inference downscale (0.5 == training --ds-factor 2)")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-range", type=float, default=0.5,
                   help="drop returns closer than this (m); EBS used none, 0.5 kills zero returns")
    p.add_argument("--max-range", type=float, default=0.0,
                   help="drop returns farther than this (m); <= 0 = no limit (EBS default)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keep-ignore", dest="keep_ignore", action="store_true", default=True,
                   help="keep gt==255 points, marked 255 (default; the runner decides)")
    g.add_argument("--drop-ignore", dest="keep_ignore", action="store_false",
                   help="drop gt==255 points before writing")
    p.add_argument("--release", default=None,
                   help="folder with the calibration and the scan poses that the authors of RELLIS-3D published in "
                        "December 2026 (both archives unpacked); default: the files of 2021 in the sequence folder, "
                        "as in the published protocol")
    p.add_argument("--correction", default=None,
                   help="JSON file of hesfm_calibrate, its correction is put on the calibration of the sequence")
    p.add_argument("--no-model", action="store_true",
                   help="skip inference, write vacuous alpha=1 (projection/visual check only)")
    p.add_argument("--viz-dir", default=None,
                   help="write <index>_gt.jpg / <index>_pred.jpg overlays of projected points")
    p.add_argument("--viz-every", type=int, default=1, help="visualise every k-th processed frame")
    p.add_argument("--overwrite", action="store_true",
                   help="recompute frames whose .hbf already exists (default: reuse them "
                        "when index.json says they were produced with these settings)")
    p.add_argument("--check-only", action="store_true",
                   help="validate <out>/index.json against these settings and the selected "
                        "frame list, then exit (0 = usable as is, 3 = mismatch/incomplete); "
                        "loads no model and reads no .hbf payload")
    p.add_argument("--index-every", type=int, default=20,
                   help="rewrite index.json every k frames (crash safety)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    import cv2
    args = parse_args(argv)
    t_start = time.perf_counter()

    seq_dir = resolve_seq_dir(args.data_root, args.seq)
    if not os.path.isdir(seq_dir):
        print(f"[precompute] sequence dir not found: {seq_dir}", file=sys.stderr)
        return 2
    calib = rl.load_sequence_calib(seq_dir, args.lidar,
                                   vel2os1_invert=(args.vel2os1 == "inverted"), release=args.release)
    if args.correction:
        from benchmark.calibration_inputs import load_correction
        calib.T_os1_cam = load_correction(args.correction) @ calib.T_os1_cam
    frames = select_frames(seq_dir, args.seq, args.frames, args.start, args.stop,
                           args.step, args.max_frames)
    if not frames:
        print("[precompute] no frames selected", file=sys.stderr)
        return 2

    # Checkpoint identity first: it is part of the frames-dir fingerprint and
    # needs no torch, so --check-only stays cheap.
    if args.no_model:
        prov: Dict[str, Any] = {"checkpoint": "none", "checkpoint_kind": "none",
                                "checkpoint_sha256": "none"}
    else:
        if not args.checkpoint:
            print("[precompute] --checkpoint is required unless --no-model", file=sys.stderr)
            return 2
        if not os.path.isfile(args.checkpoint):
            print(f"[precompute] checkpoint not found: {args.checkpoint}", file=sys.stderr)
            return 2
        prov = checkpoint_provenance(args.checkpoint)
        if prov["checkpoint_kind"] == "best":
            print("[precompute] NOTE: 'best.pth' is selected on the validation split, which "
                  "for these folds IS the held-out benchmark sequence; use last.pth for "
                  "numbers that go into a table.", file=sys.stderr)

    # What the stored alpha column will mean, derived from the checkpoint's own head
    # rather than from a flag, so it cannot disagree with what was actually written.
    # A flexible head contributes tau*p; a vanilla one contributes exactly zero.
    semantic_transport = "alpha"
    if args.checkpoint:
        try:
            from evidential.ckpt_io import load_checkpoint as _lc
            if str(_lc(args.checkpoint).get("edl_mode", "vanilla")) == "flexible":
                semantic_transport = "alpha+tau*p"
        except Exception as exc:                      # pragma: no cover - provenance only
            print(f"[precompute] WARNING: could not read edl_mode ({exc}); recording "
                  f"semantic_transport='alpha'", file=sys.stderr)

    fingerprint = dict(prov)
    fingerprint.update({
        "sequence": args.seq, "lidar": args.lidar,
        "lidar_chain": ("vel->os1->cam" if args.lidar == "vel" else "os1->cam"),
        "vel2os1_convention": (args.vel2os1 if args.lidar == "vel" else None),
        "image_size": [calib.img_w, calib.img_h], "scale": args.scale,
        "fp16": bool(args.fp16), "min_range": args.min_range, "max_range": args.max_range,
        "keep_ignore": bool(args.keep_ignore), "gt_source": args.gt_source,
        "pixel_gather": "round", "world_pose_index": 0,
        "semantic_transport": semantic_transport,
        "correction": np.round(calib.T_os1_cam, 6).tolist() if args.correction else None,
        "release": os.path.basename(os.path.dirname(rl.find_in_release(args.release, "pylon_camera_info.yaml")))
        if args.release else None,
    })

    old_index = read_existing_index(args.out)
    if old_index is not None and args.overwrite:
        # --overwrite recomputes the SELECTED frames. Frames of the old set that
        # this run does not select keep the old settings, and the rewritten
        # index would then advertise the new ones over them, so a later run that
        # does select them would reuse stale payloads as if they were current.
        mism, _ = compare_fingerprint(old_index, fingerprint)
        stale = sorted({int(f.get("index", -1)) for f in old_index.get("frames", [])}
                       - {f.index for f in frames})
        if mism and stale:
            print(f"[precompute] --overwrite would leave {len(stale)} frames of the previous "
                  f"settings behind (first: {stale[:5]}) while index.json advertises the new "
                  "ones. Select the whole existing set (drop --max-frames/--start/--stop/--step) "
                  "or write into a fresh --out.", file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            return 3
    if old_index is not None and not args.overwrite:
        mism, unknown = compare_fingerprint(old_index, fingerprint)
        if mism:
            print("[precompute] REFUSING to mix frame sets: " + index_path(args.out)
                  + " was written with different settings:", file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            print("[precompute] use a different --out, or --overwrite to recompute "
                  "every frame with the requested settings.", file=sys.stderr)
            return 3
        if unknown and not args.quiet:
            print("[precompute] existing index.json predates these fields, cannot verify: "
                  + ", ".join(unknown), file=sys.stderr)

    if args.check_only:
        if old_index is None:
            print(f"[precompute] --check-only: no index.json in {args.out}", file=sys.stderr)
            return 3
        have = {int(f.get("index", -1)) for f in old_index.get("frames", [])}
        want = {f.index for f in frames}
        missing, extra = sorted(want - have), sorted(have - want)
        print(f"[precompute] --check-only: {len(have)} frames indexed, {len(want)} selected "
              f"by these arguments ({len(missing)} missing, {len(extra)} extra)")
        if missing:
            print(f"[precompute] index.json does not cover {len(missing)} selected frames "
                  f"(first: {missing[:5]}); rerun precompute without --check-only.",
                  file=sys.stderr)
            return 3
        if extra and not args.quiet:
            print(f"[precompute] note: index.json holds {len(extra)} frames beyond the "
                  "current selection; the runner plays back the whole index unless it is "
                  "told otherwise (--max-frames).", file=sys.stderr)
        return 0

    seg: Optional[EvidentialSegmenter] = None
    if args.no_model:
        num_classes, class_names = 7, list(rl.OFFROAD7_NAMES)
    else:
        seg = EvidentialSegmenter(args.checkpoint, args.device, args.fp16, args.scale)
        num_classes, class_names = seg.num_classes, seg.class_names
        prov["checkpoint_epoch"] = seg.ck.get("epoch")
        prov["checkpoint_val_miou"] = seg.ck.get("miou")
        prov["checkpoint_val_ece"] = seg.ck.get("ece")
        prov["checkpoint_dataset"] = seg.ck.get("dataset")
        prov["checkpoint_backbone"] = seg.ck.get("backbone")
        if num_classes != 7 and args.gt_source != "labeled_images":
            warnings.warn(f"checkpoint has {num_classes} classes; the gt is offroad7 -- "
                          "accuracy statistics will be meaningless")
    ckpt_name = prov["checkpoint"]
    palette = list(rl.OFFROAD7_PALETTE)
    if len(palette) != num_classes:
        try:
            from evidential.ckpt_io import palette_for
            palette = [list(c) for c in palette_for(seg.ck)]
        except Exception:  # pragma: no cover
            palette = [[int(255 * i / max(num_classes - 1, 1))] * 3 for i in range(num_classes)]
    lut_bgr = palette_bgr_lut(palette)

    os.makedirs(args.out, exist_ok=True)
    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    fingerprint["num_classes"] = num_classes
    index = make_index(args.seq, args.lidar, num_classes, class_names, ckpt_name, [],
                       world_pose_index=0, lidar_chain=fingerprint["lidar_chain"],
                       vel2os1_convention=fingerprint["vel2os1_convention"],
                       image_size=[calib.img_w, calib.img_h], scale=args.scale, fp16=bool(args.fp16),
                       min_range=args.min_range, max_range=args.max_range,
                       keep_ignore=bool(args.keep_ignore), frames_mode=os.path.basename(args.frames),
                       gt_source=args.gt_source, pixel_gather="round",
                       semantic_transport=semantic_transport,
                       timestamps="image-filename", **{k: v for k, v in prov.items()
                                                       if k != "checkpoint"})
    # make_index reduces `checkpoint` to a basename ("best.pth" for every model);
    # the run-dir-qualified tag is what makes a result traceable.
    index["checkpoint"] = ckpt_name
    # make_index does not know these; a missing key stands for the default.
    index.update({k: fingerprint[k] for k, default in LEGACY_FINGERPRINT_DEFAULTS.items()
                  if fingerprint[k] != default})
    stats = Stats(num_classes)
    skipped: Dict[str, int] = {}

    def skip(reason: str, msg: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        if not args.quiet:
            print(f"[precompute] skip ({reason}): {msg}", file=sys.stderr)

    if not args.quiet:
        print(f"[precompute] seq={args.seq} lidar={args.lidar} frames={len(frames)} "
              f"poses={calib.num_poses} checkpoint={ckpt_name}"
              f"[{prov['checkpoint_kind']}, sha {prov['checkpoint_sha256'][:12]}"
              f"{'' if prov.get('checkpoint_epoch') is None else ', epoch %s' % prov['checkpoint_epoch']}"
              f"] gt_source={args.gt_source} scale={args.scale} "
              f"fp16={args.fp16} min_range={args.min_range} max_range={args.max_range} "
              f"world=first-pose(row 0) out={args.out}")

    t_loop = time.perf_counter()
    t_model = 0.0
    n_done = 0
    for k, ref in enumerate(frames):
        idx = ref.index
        out_path = os.path.join(args.out, frame_filename(idx))
        if os.path.isfile(out_path) and not args.overwrite:
            try:
                fr = read_frame(out_path)
            except ValueError as e:
                skip("corrupt-existing", f"{out_path}: {e}")
                continue
            stats.add(idx, None, None, None, fr["gt"], fr["alpha"], fr["n"])
            index["frames"].append({"file": os.path.basename(out_path), "index": idx, "n": fr["n"]})
            skipped["reused-existing"] = skipped.get("reused-existing", 0) + 1
            continue
        if idx >= calib.num_poses:
            skip("no-pose", f"frame {idx} >= {calib.num_poses} poses")
            continue
        bin_path, lbl_path = rl.scan_paths(seq_dir, args.lidar, idx)
        if not os.path.isfile(bin_path):
            skip("missing-scan", bin_path)
            continue
        if args.gt_source == "lidar_label" and not os.path.isfile(lbl_path):
            skip("missing-label", lbl_path)
            continue
        if args.gt_source == "image_projection" and not (ref.label_id and os.path.isfile(ref.label_id)):
            skip("missing-image-label", f"frame {idx}: no {rl.LABEL_ID_DIR} png")
            continue
        rgb = load_image_rgb(ref.image)
        if rgb is None:
            skip("bad-image", ref.image)
            continue
        if rgb.shape[0] != calib.img_h or rgb.shape[1] != calib.img_w:
            skip("image-size", f"{ref.image}: {rgb.shape[1]}x{rgb.shape[0]}")
            continue
        gt_all = None
        try:
            scan = rl.load_scan(bin_path)
            if args.gt_source == "lidar_label":
                gt_all = rl.ontology_to_offroad7(rl.load_label(lbl_path))
        except ValueError as e:
            skip("bad-scan", str(e))
            continue
        if gt_all is not None and gt_all.shape[0] != scan.shape[0]:
            skip("label-size", f"{idx}: {scan.shape[0]} points vs {gt_all.shape[0]} labels")
            continue

        geom = rl.project_scan(calib, scan[:, :3], idx, 0, args.min_range, args.max_range)
        mask = geom["mask"]
        u, v = rl.pixel_indices(geom["uv"], calib.img_w, calib.img_h)
        n_img = int(mask.sum())
        if gt_all is not None:
            gt = gt_all[mask]
        elif args.gt_source == "labeled_images" and not ref.label_id:
            gt = np.full(n_img, rl.OFFROAD7_IGNORE_INDEX, dtype=np.uint8)
        else:
            try:
                gt = gt_at_pixels(ref.label_id, u, v, num_classes if args.gt_source == "labeled_images" else None)
            except ValueError as e:
                skip("bad-image-label", str(e))
                continue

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
        rgb_pts = rgb[v, u]
        xyz_world = geom["xyz_world"]
        depth = geom["depth"]

        keep = np.ones(n_img, dtype=bool) if args.keep_ignore else (gt != rl.OFFROAD7_IGNORE_INDEX)
        n_written = int(keep.sum())
        write_frame(out_path, xyz_world[keep], alpha[keep], gt[keep], rgb_pts[keep],
                    geom["origin"], idx, ref.stamp)
        index["frames"].append({"file": os.path.basename(out_path), "index": idx, "n": n_written})
        rec = stats.add(idx, int(scan.shape[0]), int(geom["n_range"]), n_img, gt,
                        alpha if seg is not None else None, n_written)
        n_done += 1

        if args.viz_dir and (n_done - 1) % max(1, args.viz_every) == 0:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(args.viz_dir, f"{idx:06d}_gt.jpg"),
                        overlay_points(bgr, u, v, gt, depth, lut_bgr), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if alpha_full is not None:
                pred_pts = np.argmax(alpha, axis=1).astype(np.uint8)
                pred_img = alpha_full.argmax(0).to("cpu").numpy().astype(np.uint8)
                seg_bgr = lut_bgr[pred_img]
                blend = cv2.addWeighted(bgr, 0.55, seg_bgr, 0.45, 0.0)
                cv2.imwrite(os.path.join(args.viz_dir, f"{idx:06d}_pred.jpg"),
                            overlay_points(blend, u, v, pred_pts, depth, lut_bgr),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])

        if not args.quiet and (n_done % 10 == 0 or k == len(frames) - 1):
            el = time.perf_counter() - t_loop
            print(f"[precompute] {k + 1}/{len(frames)} idx={idx} scan={rec['n_scan']} "
                  f"range={rec['n_range']} img={n_img} valid={rec['n_valid']} "
                  f"acc={rec['acc']:.3f} | {n_done / el:.2f} fr/s "
                  f"({stats.n_img / el / 1e3:.1f} kpts/s, model {t_model / max(n_done, 1) * 1e3:.0f} ms/fr)")
        if args.index_every and n_done % args.index_every == 0:
            write_index(args.out, index)

    index["frames"].sort(key=lambda r: r["index"])
    write_index(args.out, index)
    summary = stats.summary(class_names)
    summary["gt_source"] = args.gt_source
    summary["provenance"] = prov
    summary["skipped"] = skipped
    summary["seconds_total"] = time.perf_counter() - t_start
    summary["seconds_model"] = t_model
    summary["frames_per_second"] = n_done / max(time.perf_counter() - t_loop, 1e-9)
    paths = ("data_root", "checkpoint", "out", "viz_dir", "release", "correction")
    summary["args"] = {k: (os.path.basename(v) if k in paths and isinstance(v, str) else v)
                       for k, v in vars(args).items()}
    with open(os.path.join(args.out, "precompute_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"[precompute] done: {n_done} frames computed, "
          f"{skipped.get('reused-existing', 0)} reused, skipped={skipped} "
          f"in {summary['seconds_total']:.1f}s ({summary['frames_per_second']:.2f} fr/s)")
    print(f"[precompute] points/frame (over the {summary['frames_projected']} projected frames): "
          f"scan={summary['points_per_frame_scan']:.0f} "
          f"range={summary['points_per_frame_range']:.0f} in-image={summary['points_per_frame_in_image']:.0f}; "
          f"written={summary['points_per_frame_written']:.0f} (all {summary['frames']} frames); "
          f"gt!=255 fraction={summary['fraction_gt_valid_projected']:.3f}")
    print(f"[precompute] argmax(alpha) vs {args.gt_source} gt: point accuracy={summary['point_accuracy']:.3f} "
          f"mIoU(present)={summary['mean_iou_present']:.3f}")
    print(f"[precompute] {'class':<11}{'gt':>10}{'pred':>10}{'recall':>8}{'iou':>7}")
    for name, rec in summary["per_class"].items():
        r = "-" if rec["recall"] is None else f"{rec['recall']:.3f}"
        i = "-" if rec["iou"] is None else f"{rec['iou']:.3f}"
        print(f"[precompute] {name:<11}{rec['gt']:>10}{rec['pred']:>10}{r:>8}{i:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
