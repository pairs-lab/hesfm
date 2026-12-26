#!/usr/bin/env python3
"""
KITTI-360 Velodyne -> evidential semantic frames (.hbf) for the URBAN mapping
benchmark (E2-BKI protocol).

The KITTI-360 twin of ``rellis_precompute.py``: same ``.hbf`` container
(``benchmark/frame_format.py``), same fingerprint discipline on ``index.json``,
same ``--check-only`` / ``--overwrite`` semantics, and the shared
``EvidentialSegmenter`` is imported from ``rellis_precompute`` rather than
re-written, so the alpha written here is produced by exactly the same code path
(including the F-EDL ``alpha + tau*p`` transport) as every RELLIS frame set.

Per selected annotated frame i of a sequence:
  1. run the evidential checkpoint on the rectified image_00 frame
     (1408x376, RGB, ImageNet mean/std, ``--scale`` downscale, Dirichlet alpha
     bilinearly upsampled back to full resolution);
  2. load Velodyne scan i, gate by range, project into image_00 with the
     official KITTI-360 chain ``R_rect_00 @ inv(calib_cam_to_velo)`` and
     ``P_rect_00`` -- no distortion coefficients, the images are rectified
     (see ``benchmark/kitti360_lidar.py``);
  3. gather alpha and RGB at the projected pixel (round(u), round(v)), read the
     per-point reference from the 2-D annotation at the same pixel through the
     11-class map (``datasets/kitti360_urban11.py``), transform xyz into the
     benchmark world frame (the Velodyne frame of the sequence's first usable
     annotated frame) and write ``<out>/<index>.hbf``.

Ground truth
------------
``--gt-source image_projection`` is the ONLY option: KITTI-360 publishes no
per-point Velodyne semantic label.  The flag exists so ``index.json`` records
the choice and the C++ runner can check it against
``benchmark.gt_source`` of ``config/benchmark_kitti360.yaml``, exactly as on
RELLIS.  Because the reference and the model's input come from the same pixel,
the per-point "accuracy" printed at the end is a 2-D segmentation accuracy, NOT
a check on the projection -- the projection is checked separately and
independently by ``kitti360_geometry_check.py``.  Run that first on any new
sequence.

ALPHA (``--alpha-source``)
--------------------------
No 11-class KITTI-360 urban checkpoint exists in ``checkpoints/`` yet, so alpha
comes from a pluggable source, exactly as in ``stone_precompute.py``:

  ``checkpoint``  the normal path: run the evidential checkpoint on the
                  rectified image_00 frame and gather alpha at the projected
                  pixel.  Refused unless the head has 11 classes, because the
                  reference written into every .hbf is an urban11 id.
  ``oracle``      alpha = 1 + evidence * onehot(reference), evidence chosen so
                  the per-point vacuity C/S equals ``--oracle-vacuity``;
                  ignore points (gt == 255) stay vacuous (alpha = 1, u = 1).
                  THIS IS A CEILING, NEVER A RESULT.  The run stamps
                  ``is_oracle: true`` into index.json, sets ``checkpoint`` to
                  "oracle:gt-alpha" and writes an ``oracle_warning`` string, and
                  ``is_oracle`` is part of the fingerprint, so an oracle frame
                  set can never be extended by, or mistaken for, a checkpoint
                  run.  Its point accuracy is 1.0 by construction.  Its purpose
                  is to exercise the mapper and the metric code END TO END
                  before any checkpoint exists: a chain that cannot reach a high
                  mIoU on oracle alpha is broken independently of any model.
  ``vacuous``     alpha = 1 everywhere (projection / label check, no GPU, no
                  checkpoint, no ground-truth leak).  ``--no-model`` is kept as
                  a spelling of this.

Frame set and world frame
-------------------------
The frame list is the sequence's annotated frames that also have a scan, an
image and a pose (2,688 of 2,688 for sequence 0010, measured).  The benchmark
world frame is the Velodyne frame of the FIRST such frame of the WHOLE sequence
-- not of the current selection -- so that ``--max-frames`` / ``--step`` runs
and a full run share one frame and can be mixed.  The index records it as
``world_frame_index``.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  # projection-only check, no GPU and no checkpoint (alpha = 1, vacuous):
  $PY scripts/benchmark/kitti360_precompute.py --seq 10 --alpha-source vacuous \
      --out /tmp/k360_frames --max-frames 5 --viz-dir /tmp/k360_viz
  # CEILING frames that exercise the mapper and the metrics without a model:
  $PY scripts/benchmark/kitti360_precompute.py --seq 10 --alpha-source oracle \
      --out /tmp/k360_oracle --max-frames 5
  # the real thing, once an 11-class urban checkpoint exists:
  $PY scripts/benchmark/kitti360_precompute.py --seq 10 --alpha-source checkpoint \
      --checkpoint checkpoints/segformer_b2_kitti360_urban11/last.pth \
      --out ~/hesfm_benchmark/kitti360/seq10_frames --fp16

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import kitti360_lidar as kl  # noqa: E402
from benchmark.frame_format import (  # noqa: E402
    frame_filename, index_path, make_index, read_frame, write_frame, write_index)
# Shared with the RELLIS precompute on purpose: the segmenter (identical
# preprocessing and F-EDL transport), the checkpoint provenance helpers and the
# fingerprint comparison.  Duplicating any of them is how two frame sets start
# disagreeing about what a stored alpha means.
from benchmark.rellis_precompute import (  # noqa: E402
    EvidentialSegmenter, Stats, checkpoint_provenance, compare_fingerprint,
    load_image_rgb, overlay_points, read_existing_index)
from datasets import kitti360_urban11 as k11  # noqa: E402

GT_SOURCES = ("image_projection",)
# Same three sources, same names and same meaning as stone_precompute.ALPHA_SOURCES.
ALPHA_SOURCES = ("checkpoint", "oracle", "vacuous")

# index.json keys that describe HOW the .hbf payload was produced.  A frames
# directory may only be extended with identical values; see
# rellis_precompute.FINGERPRINT_KEYS for the reasoning.  Keys that only select
# WHICH frames are written (--frames/--start/--stop/--step/--max-frames) are
# deliberately absent so resuming a crashed run still works.
FINGERPRINT_KEYS = (
    "sequence", "num_classes", "checkpoint", "checkpoint_sha256", "scale",
    "fp16", "min_range", "max_range", "keep_ignore", "gt_source",
    "pixel_gather", "image_size", "semantic_transport", "label_map",
    "pose_source", "occlusion_filter", "world_frame_index", "camera",
    "correction", "compensate_motion",
    # alpha provenance: an oracle frame set may never be extended by, or
    # confused with, a checkpoint one (same rule as stone_precompute.py).
    "alpha_source", "is_oracle", "oracle_vacuity",
)
# Frame sets from before these options have the calibration of the dataset and raw scans.
LEGACY_FINGERPRINT_DEFAULTS: Dict[str, Any] = {"correction": None, "compensate_motion": False}


def semantic_transport_of(checkpoint: Optional[str]) -> str:
    """'alpha' (vanilla EDL) or 'alpha+tau*p' (F-EDL), read from the checkpoint.

    Derived from the checkpoint's own head rather than from a flag, so it cannot
    disagree with what was actually written (same rule as the RELLIS path).
    """
    if not checkpoint:
        return "alpha"
    try:
        from evidential.ckpt_io import load_checkpoint
        if str(load_checkpoint(checkpoint).get("edl_mode", "vanilla")) == "flexible":
            return "alpha+tau*p"
    except Exception as exc:                       # pragma: no cover - provenance
        print(f"[precompute] WARNING: could not read edl_mode ({exc}); recording "
              f"semantic_transport='alpha'", file=sys.stderr)
    return "alpha"


def indices_from_list_file(path: str) -> List[int]:
    """Frame indices from a plain text file (one index or filename per line)."""
    out = set()
    with open(path, "r") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            stem = os.path.splitext(os.path.basename(tok[-1].replace("\\", "/")))[0]
            if stem.isdigit():
                out.add(int(stem))
    return sorted(out)


def select_frames(usable: List[int], mode: str, start: int, stop: Optional[int],
                  step: int, max_frames: Optional[int]) -> List[int]:
    if mode in ("annotated", "all"):
        frames = list(usable)
    else:
        if not os.path.isfile(mode):
            raise FileNotFoundError(
                f"--frames: not 'annotated'|'all' and not a file: {mode}")
        wanted = set(indices_from_list_file(mode))
        frames = [i for i in usable if i in wanted]
        if not frames:
            warnings.warn(f"{mode}: no usable indices listed")
    frames = [i for i in frames if i >= start and (stop is None or i < stop)]
    frames = frames[::max(1, step)]
    if max_frames is not None and max_frames >= 0:
        frames = frames[:max_frames]
    return frames


def oracle_evidence(num_classes: int, vacuity: float) -> float:
    """Evidence mass that makes a one-hot point's vacuity u = C / S equal ``vacuity``.

    S = C + evidence and u = C / S give evidence = C * (1/u - 1).  Identical
    formula to ``stone_precompute.oracle_evidence``; kept here rather than
    imported because the two scripts must not acquire a shared mutable default.
    """
    if not (0.0 < float(vacuity) <= 1.0):
        raise ValueError(f"--oracle-vacuity must be in (0, 1], got {vacuity}")
    return float(num_classes) * (1.0 / float(vacuity) - 1.0)


def oracle_alpha(gt: np.ndarray, num_classes: int, vacuity: float) -> np.ndarray:
    """alpha = 1 + evidence * onehot(reference); ignore points stay vacuous.

    This is a CEILING: the reference is exactly the answer the front-end is
    supposed to predict.  It exists to drive the mapper and the metric code with
    a known-correct input, so that a low mIoU out of ``hesfm_benchmark`` proves a
    bug in the chain rather than a weak model.
    """
    evidence = oracle_evidence(num_classes, vacuity)
    alpha = np.ones((gt.shape[0], num_classes), dtype=np.float32)
    valid = (gt != k11.URBAN11_IGNORE_INDEX) & (gt < num_classes)
    if valid.any():
        alpha[valid, gt[valid].astype(np.int64)] += np.float32(evidence)
    return alpha


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=kl.DEFAULT_DATA_ROOT,
                   help="KITTI-360 root holding calibration/, data_2d_semantics/ "
                        "and the 2013_05_28_drive_*_sync dirs "
                        "(default: $KITTI360_ROOT or ~/hesfm_dataset/KITTI-360)")
    p.add_argument("--seq", default="10", help="sequence: '10' | '0010' | full dirname")
    p.add_argument("--checkpoint", default=None, help="evidential checkpoint (last.pth)")
    p.add_argument("--out", required=True, help="output frames dir (index.json + *.hbf)")
    p.add_argument("--frames", default="annotated",
                   help="annotated | all (identical here: only annotated frames carry "
                        "a reference) | path to a list file")
    p.add_argument("--label-map", choices=sorted(k11.LABEL_MAPS),
                   default=k11.DEFAULT_LABEL_MAP,
                   help="semanticId -> 11-class table (datasets/kitti360_urban11.py): "
                        "'strict' keeps only the 12 ids the 11 column headers name; "
                        "'folded' also folds wall/gate/garage/smallpole/rider/bus/"
                        "caravan/trailer into them. Different protocols, recorded in "
                        "index.json.")
    p.add_argument("--pose-source", choices=kl.POSE_SOURCES, default="cam0_to_world",
                   help="cam0_to_world.txt (default, the dataset's own product) or "
                        "poses.txt @ cam_to_pose @ inv(R_rect); they agree to "
                        "0.69 mm / 0.033 deg on seq 0010")
    p.add_argument("--correction", default=None,
                   help="JSON file of hesfm_calibrate, its correction is put on the calibration of the camera")
    p.add_argument("--compensate-motion", action="store_true",
                   help="move the points of each scan to the time of its image, off in the published protocol")
    p.add_argument("--occlusion-filter", choices=kl.OCCLUSION_FILTERS, default="none",
                   help="none (default, as RELLIS and E2-BKI) or zbuffer (keep only "
                        "the nearest return per pixel; removes returns that a 360 deg "
                        "LiDAR sees behind a building corner inside the camera frustum)")
    p.add_argument("--gt-source", choices=GT_SOURCES, default="image_projection",
                   help="the only reference KITTI-360 offers per point: the 2-D "
                        "annotation at the projected pixel")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=None, help="exclusive frame index bound")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--scale", type=float, default=1.0,
                   help="inference downscale. 1.0 here (not 0.5 as on RELLIS): the "
                        "rectified frame is already only 1408x376, and at 0.5 the "
                        "SegFormer feature map is 176x47.")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-range", type=float, default=2.0,
                   help="drop returns closer than this (m); 2.0 removes the ego-vehicle "
                        "roof/bonnet returns of the HDL-64E")
    p.add_argument("--max-range", type=float, default=0.0,
                   help="drop returns farther than this (m); <= 0 = no limit")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--keep-ignore", dest="keep_ignore", action="store_true", default=True,
                   help="keep gt==255 points, marked 255 (default; the runner decides)")
    g.add_argument("--drop-ignore", dest="keep_ignore", action="store_false",
                   help="drop gt==255 points before writing")
    p.add_argument("--alpha-source", choices=ALPHA_SOURCES, default=None,
                   help="checkpoint = run the evidential head (the normal path, needs "
                        "--checkpoint with 11 classes); oracle = alpha from the "
                        "reference label, a CEILING stamped is_oracle=true that exercises "
                        "the mapper and the metrics before any checkpoint exists; "
                        "vacuous = alpha 1 (projection check). Default: 'checkpoint' if "
                        "--checkpoint is given, else 'vacuous'.")
    p.add_argument("--oracle-vacuity", type=float, default=0.1,
                   help="per-point vacuity C/S of an oracle point (default 0.1 -> "
                        "evidence 99 for C=11); ignore points stay fully vacuous")
    p.add_argument("--no-model", action="store_true",
                   help="spelling of --alpha-source vacuous (kept for existing scripts)")
    p.add_argument("--viz-dir", default=None,
                   help="write <index>_gt.jpg / <index>_pred.jpg overlays")
    p.add_argument("--viz-every", type=int, default=1)
    p.add_argument("--overwrite", action="store_true",
                   help="recompute frames whose .hbf already exists")
    p.add_argument("--check-only", action="store_true",
                   help="validate <out>/index.json against these settings and the "
                        "selected frame list, then exit (0 = usable, 3 = mismatch)")
    p.add_argument("--index-every", type=int, default=20)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    # One resolved alpha_source for the rest of the script, so no branch has to
    # re-derive it from the flag combination.
    if args.alpha_source is None:
        args.alpha_source = "vacuous" if args.no_model else (
            "checkpoint" if args.checkpoint else "vacuous")
    elif args.no_model and args.alpha_source != "vacuous":
        p.error(f"--no-model means --alpha-source vacuous, not {args.alpha_source}")
    if args.alpha_source != "checkpoint" and args.checkpoint:
        p.error(f"--alpha-source {args.alpha_source} does not use a checkpoint; "
                "drop --checkpoint or ask for --alpha-source checkpoint")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    import cv2
    args = parse_args(argv)
    t_start = time.perf_counter()
    root = os.path.expanduser(args.data_root)

    sdir = kl.seq_dir(root, args.seq)
    if not os.path.isdir(sdir):
        print(f"[precompute] sequence dir not found: {sdir}", file=sys.stderr)
        return 2
    calib = kl.load_sequence_calib(root, args.seq, 0, args.pose_source)
    if args.correction:
        from benchmark.calibration_inputs import load_correction
        calib.correction = load_correction(args.correction)
    usable = kl.list_frames(root, args.seq, calib, annotated_only=True)
    if not usable:
        print(f"[precompute] no frame of {calib.seq} has annotation + scan + image "
              f"+ pose", file=sys.stderr)
        return 2
    world_frame_index = usable[0]
    frames = select_frames(usable, args.frames, args.start, args.stop, args.step,
                           args.max_frames)
    if not frames:
        print("[precompute] no frames selected", file=sys.stderr)
        return 2

    # Checkpoint identity first: part of the fingerprint, needs no torch, so
    # --check-only stays cheap.
    is_oracle = args.alpha_source == "oracle"
    if is_oracle:
        try:
            oracle_ev = oracle_evidence(k11.NUM_URBAN11_CLASSES, args.oracle_vacuity)
        except ValueError as e:
            print(f"[precompute] {e}", file=sys.stderr)
            return 2
        prov: Dict[str, Any] = {"checkpoint": "oracle:gt-alpha",
                                "checkpoint_kind": "oracle",
                                "checkpoint_sha256": "oracle"}
    elif args.alpha_source == "vacuous":
        oracle_ev = None
        prov = {"checkpoint": "none", "checkpoint_kind": "none",
                "checkpoint_sha256": "none"}
    else:
        oracle_ev = None
        if not args.checkpoint:
            print("[precompute] --alpha-source checkpoint needs --checkpoint",
                  file=sys.stderr)
            return 2
        if not os.path.isfile(args.checkpoint):
            print(f"[precompute] checkpoint not found: {args.checkpoint}",
                  file=sys.stderr)
            return 2
        prov = checkpoint_provenance(args.checkpoint)
        if prov["checkpoint_kind"] == "best":
            print("[precompute] NOTE: 'best.pth' is selected on the validation split. "
                  "On KITTI-360 that split is sequences 07+09, NOT the test sequence "
                  "10, so 'best' is admissible here -- unlike the RELLIS folds. Say "
                  "which one a table used.", file=sys.stderr)

    fingerprint = dict(prov)
    fingerprint.update({
        "sequence": calib.seq, "camera": "image_00_rect",
        "image_size": [calib.img_w, calib.img_h], "scale": args.scale,
        "fp16": bool(args.fp16), "min_range": args.min_range,
        "max_range": args.max_range, "keep_ignore": bool(args.keep_ignore),
        "gt_source": args.gt_source, "pixel_gather": "round",
        "label_map": args.label_map, "pose_source": args.pose_source,
        "occlusion_filter": args.occlusion_filter,
        "correction": np.round(calib.correction, 6).tolist() if args.correction else None,
        "compensate_motion": bool(args.compensate_motion),
        "world_frame_index": int(world_frame_index),
        "semantic_transport": ("oracle-onehot" if is_oracle else
                               "vacuous" if args.alpha_source == "vacuous" else
                               semantic_transport_of(args.checkpoint)),
        "alpha_source": args.alpha_source,
        "is_oracle": bool(is_oracle),
        "oracle_vacuity": (float(args.oracle_vacuity) if is_oracle else None),
    })

    old_index = read_existing_index(args.out)
    cmp_kw = dict(keys=FINGERPRINT_KEYS, legacy_defaults=LEGACY_FINGERPRINT_DEFAULTS)
    if old_index is not None and args.overwrite:
        mism, _ = compare_fingerprint(old_index, fingerprint, **cmp_kw)
        stale = sorted({int(f.get("index", -1)) for f in old_index.get("frames", [])}
                       - set(frames))
        if mism and stale:
            print(f"[precompute] --overwrite would leave {len(stale)} frames of the "
                  f"previous settings behind (first: {stale[:5]}) while index.json "
                  "advertises the new ones. Select the whole existing set or write "
                  "into a fresh --out.", file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            return 3
    if old_index is not None and not args.overwrite:
        mism, unknown = compare_fingerprint(old_index, fingerprint, **cmp_kw)
        if mism:
            print("[precompute] REFUSING to mix frame sets: " + index_path(args.out)
                  + " was written with different settings:", file=sys.stderr)
            for m in mism:
                print(f"[precompute]   {m}", file=sys.stderr)
            print("[precompute] use a different --out, or --overwrite to recompute "
                  "every frame with the requested settings.", file=sys.stderr)
            return 3
        if unknown and not args.quiet:
            print("[precompute] existing index.json predates these fields, cannot "
                  "verify: " + ", ".join(unknown), file=sys.stderr)

    if args.check_only:
        if old_index is None:
            print(f"[precompute] --check-only: no index.json in {args.out}",
                  file=sys.stderr)
            return 3
        have = {int(f.get("index", -1)) for f in old_index.get("frames", [])}
        want = set(frames)
        missing, extra = sorted(want - have), sorted(have - want)
        print(f"[precompute] --check-only: {len(have)} frames indexed, {len(want)} "
              f"selected ({len(missing)} missing, {len(extra)} extra)")
        if missing:
            print(f"[precompute] index.json does not cover {len(missing)} selected "
                  f"frames (first: {missing[:5]}); rerun without --check-only.",
                  file=sys.stderr)
            return 3
        if extra and not args.quiet:
            print(f"[precompute] note: index.json holds {len(extra)} frames beyond "
                  "the current selection; the runner plays back the whole index.",
                  file=sys.stderr)
        return 0

    seg: Optional[EvidentialSegmenter] = None
    if args.alpha_source != "checkpoint":
        num_classes = k11.NUM_URBAN11_CLASSES
        class_names = list(k11.URBAN11_NAMES)
    else:
        seg = EvidentialSegmenter(args.checkpoint, args.device, args.fp16, args.scale)
        num_classes, class_names = seg.num_classes, seg.class_names
        prov["checkpoint_epoch"] = seg.ck.get("epoch")
        prov["checkpoint_val_miou"] = seg.ck.get("miou")
        prov["checkpoint_val_ece"] = seg.ck.get("ece")
        prov["checkpoint_dataset"] = seg.ck.get("dataset")
        prov["checkpoint_backbone"] = seg.ck.get("backbone")
        if num_classes != k11.NUM_URBAN11_CLASSES:
            # Hard error, not a warning: the reference written into every .hbf is
            # an urban11 id in 0..10, so a C != 11 head cannot be scored against
            # it and the C++ runner would read the alpha column as a different
            # class set.  Use --alpha-source oracle/vacuous for a model-free set.
            print(f"[precompute] checkpoint has {num_classes} classes; the KITTI-360 "
                  f"reference is urban11 ({k11.NUM_URBAN11_CLASSES} classes). Train "
                  "an 11-class urban head, or use --alpha-source oracle (ceiling "
                  "frames that exercise the mapper and the metrics) / "
                  "--alpha-source vacuous (projection check only).", file=sys.stderr)
            return 2
    ckpt_name = prov["checkpoint"]
    palette = list(k11.URBAN11_PALETTE)
    if len(palette) != num_classes:
        palette = [[int(255 * i / max(num_classes - 1, 1))] * 3
                   for i in range(num_classes)]
    lut_bgr = k11.palette_bgr_lut(palette)

    os.makedirs(args.out, exist_ok=True)
    if args.viz_dir:
        os.makedirs(args.viz_dir, exist_ok=True)

    fingerprint["num_classes"] = num_classes
    index = make_index(calib.seq, "velodyne_hdl64e", num_classes, class_names,
                       ckpt_name, [], camera="image_00_rect",
                       image_size=[calib.img_w, calib.img_h], scale=args.scale,
                       fp16=bool(args.fp16), min_range=args.min_range,
                       max_range=args.max_range, keep_ignore=bool(args.keep_ignore),
                       frames_mode=os.path.basename(args.frames),
                       gt_source=args.gt_source, pixel_gather="round",
                       label_map=args.label_map, pose_source=args.pose_source,
                       occlusion_filter=args.occlusion_filter,
                       world_frame_index=int(world_frame_index),
                       semantic_transport=fingerprint["semantic_transport"],
                       alpha_source=args.alpha_source, is_oracle=bool(is_oracle),
                       oracle_vacuity=fingerprint["oracle_vacuity"],
                       oracle_evidence=oracle_ev,
                       timestamps="velodyne_points/timestamps.txt",
                       **{k: v for k, v in prov.items() if k != "checkpoint"})
    # make_index reduces `checkpoint` to a basename ("last.pth" for every model);
    # the run-dir-qualified tag is what makes a result traceable.
    index["checkpoint"] = ckpt_name
    # make_index does not know these; a missing key stands for the default.
    index.update({k: fingerprint[k] for k, default in LEGACY_FINGERPRINT_DEFAULTS.items()
                  if fingerprint[k] != default})
    # frame_format.make_index names the world frame "first-pose-of-sequence";
    # here it is the first ANNOTATED frame that also has scan+image+pose.
    index["world_frame"] = f"velodyne-frame-of-frame-{int(world_frame_index)}"
    if is_oracle:
        index["oracle_warning"] = (
            "alpha was built from the reference label. Every metric computed from these "
            "frames is a CEILING on what a front-end could deliver, not a measurement of "
            "any model. Do not put it in a results table as HESFM's number.")
        print("[precompute] " + "=" * 68, file=sys.stderr)
        print(f"[precompute] ORACLE ALPHA: alpha = 1 + {oracle_ev:.4g} * "
              f"onehot(reference), per-point vacuity {args.oracle_vacuity:.4g}.",
              file=sys.stderr)
        print("[precompute] This is a CEILING, not a measurement. index.json is "
              "stamped is_oracle=true; nothing downstream may report it as a result.",
              file=sys.stderr)
        print("[precompute] " + "=" * 68, file=sys.stderr)
    stats = Stats(num_classes)
    skipped: Dict[str, int] = {}

    def skip(reason: str, msg: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1
        if not args.quiet:
            print(f"[precompute] skip ({reason}): {msg}", file=sys.stderr)

    if not args.quiet:
        print(f"[precompute] seq={calib.seq} frames={len(frames)} of {len(usable)} "
              f"usable  checkpoint={ckpt_name}[{prov['checkpoint_kind']}, sha "
              f"{prov['checkpoint_sha256'][:12]}] label_map={args.label_map} "
              f"pose_source={args.pose_source} occlusion={args.occlusion_filter} "
              f"gt_source={args.gt_source} scale={args.scale} fp16={args.fp16} "
              f"range=[{args.min_range},{args.max_range}] "
              f"world=frame {world_frame_index} out={args.out}")

    t_loop = time.perf_counter()
    t_model = 0.0
    n_done = 0
    for k, idx in enumerate(frames):
        out_path = os.path.join(args.out, frame_filename(idx))
        if os.path.isfile(out_path) and not args.overwrite:
            try:
                fr = read_frame(out_path)
            except ValueError as e:
                skip("corrupt-existing", f"{out_path}: {e}")
                continue
            stats.add(idx, None, None, None, fr["gt"], fr["alpha"], fr["n"])
            index["frames"].append({"file": os.path.basename(out_path),
                                    "index": idx, "n": fr["n"]})
            skipped["reused-existing"] = skipped.get("reused-existing", 0) + 1
            continue
        rgb = load_image_rgb(kl.image_path(root, args.seq, idx))
        if rgb is None:
            skip("bad-image", kl.image_path(root, args.seq, idx))
            continue
        if rgb.shape[0] != calib.img_h or rgb.shape[1] != calib.img_w:
            skip("image-size", f"frame {idx}: {rgb.shape[1]}x{rgb.shape[0]} != "
                               f"{calib.img_w}x{calib.img_h}")
            continue
        try:
            scan = kl.load_scan(kl.scan_path(root, args.seq, idx))
        except (ValueError, OSError) as e:
            skip("bad-scan", str(e))
            continue

        if args.compensate_motion:
            scan[:, :3] = kl.compensate_motion(calib, scan[:, :3], idx)
        geom = kl.project_scan(calib, scan[:, :3], idx, world_frame_index,
                               args.min_range, args.max_range,
                               args.occlusion_filter)
        n_img = int(geom["mask"].sum())
        if n_img == 0:
            skip("no-projected-points", f"frame {idx}")
            continue
        u, v = kl.pixel_indices(geom["uv"], calib.img_w, calib.img_h)
        try:
            gt = kl.gt_at_pixels(root, args.seq, idx, u, v, args.label_map)
        except ValueError as e:
            skip("bad-annotation", str(e))
            continue

        if seg is not None:
            t0 = time.perf_counter()
            alpha_full = seg.infer(rgb)
            alpha = seg.gather(alpha_full, u, v)
            if seg.device.type == "cuda":
                seg.torch.cuda.synchronize()
            t_model += time.perf_counter() - t0
        elif is_oracle:
            alpha_full = None
            alpha = oracle_alpha(gt, num_classes, args.oracle_vacuity)
        else:
            alpha_full = None
            alpha = np.ones((n_img, num_classes), dtype=np.float32)

        rgb_pts = rgb[v, u]
        keep = (np.ones(n_img, dtype=bool) if args.keep_ignore
                else (gt != k11.URBAN11_IGNORE_INDEX))
        n_written = int(keep.sum())
        write_frame(out_path, geom["xyz_world"][keep], alpha[keep], gt[keep],
                    rgb_pts[keep], geom["origin"], idx, calib.stamp(idx))
        index["frames"].append({"file": os.path.basename(out_path), "index": idx,
                                "n": n_written})
        rec = stats.add(idx, int(scan.shape[0]), int(geom["n_range"]), n_img, gt,
                        alpha if (seg is not None or is_oracle) else None, n_written)
        n_done += 1

        if args.viz_dir and (n_done - 1) % max(1, args.viz_every) == 0:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(args.viz_dir, f"{idx:010d}_gt.jpg"),
                        overlay_points(bgr, u, v, gt, geom["depth"], lut_bgr),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            if alpha_full is not None:
                pred_pts = np.argmax(alpha, axis=1).astype(np.uint8)
                seg_bgr = lut_bgr[alpha_full.argmax(0).to("cpu").numpy().astype(np.uint8)]
                blend = cv2.addWeighted(bgr, 0.55, seg_bgr, 0.45, 0.0)
                cv2.imwrite(os.path.join(args.viz_dir, f"{idx:010d}_pred.jpg"),
                            overlay_points(blend, u, v, pred_pts, geom["depth"], lut_bgr),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])

        if not args.quiet and (n_done % 20 == 0 or k == len(frames) - 1):
            el = time.perf_counter() - t_loop
            print(f"[precompute] {k + 1}/{len(frames)} idx={idx} "
                  f"scan={rec['n_scan']} range={rec['n_range']} img={n_img} "
                  f"valid={rec['n_valid']} acc={rec['acc']:.3f} | "
                  f"{n_done / el:.2f} fr/s ({stats.n_img / el / 1e3:.1f} kpts/s, "
                  f"model {t_model / max(n_done, 1) * 1e3:.0f} ms/fr)")
        if args.index_every and n_done % args.index_every == 0:
            write_index(args.out, index)

    index["frames"].sort(key=lambda r: r["index"])
    write_index(args.out, index)
    summary = stats.summary(class_names)
    summary["gt_source"] = args.gt_source
    summary["label_map"] = args.label_map
    summary["pose_source"] = args.pose_source
    summary["occlusion_filter"] = args.occlusion_filter
    summary["world_frame_index"] = int(world_frame_index)
    summary["provenance"] = prov
    summary["alpha_source"] = args.alpha_source
    summary["is_oracle"] = bool(is_oracle)
    summary["oracle_vacuity"] = fingerprint["oracle_vacuity"]
    summary["oracle_evidence"] = oracle_ev
    if is_oracle:
        summary["oracle_warning"] = index["oracle_warning"]
    summary["skipped"] = skipped
    summary["seconds_total"] = time.perf_counter() - t_start
    summary["seconds_model"] = t_model
    summary["frames_per_second"] = n_done / max(time.perf_counter() - t_loop, 1e-9)
    summary["args"] = {kk: (os.path.basename(vv)
                            if kk in ("data_root", "checkpoint", "out", "viz_dir", "correction")
                            and isinstance(vv, str) else vv)
                       for kk, vv in vars(args).items()}
    with open(os.path.join(args.out, "precompute_stats.json"), "w") as f:
        json.dump(summary, f, indent=1)

    print(f"[precompute] done: {n_done} frames computed, "
          f"{skipped.get('reused-existing', 0)} reused, skipped={skipped} in "
          f"{summary['seconds_total']:.1f}s ({summary['frames_per_second']:.2f} fr/s)")
    print(f"[precompute] points/frame (over the {summary['frames_projected']} "
          f"projected frames): scan={summary['points_per_frame_scan']:.0f} "
          f"range={summary['points_per_frame_range']:.0f} "
          f"in-image={summary['points_per_frame_in_image']:.0f}; "
          f"written={summary['points_per_frame_written']:.0f} (all "
          f"{summary['frames']} frames); gt!=255 fraction="
          f"{summary['fraction_gt_valid_projected']:.3f}")
    tag = (" (ORACLE: 1.0 by construction, NOT a measurement)" if is_oracle else "")
    print(f"[precompute] argmax(alpha) vs {args.gt_source} reference: point "
          f"accuracy={summary['point_accuracy']:.3f} "
          f"mIoU(present)={summary['mean_iou_present']:.3f}{tag}  "
          "(a 2-D segmentation number: the reference comes from the same pixel. "
          "The projection is checked by kitti360_geometry_check.py.)")
    print(f"[precompute] {'class':<12}{'gt':>10}{'pred':>10}{'recall':>8}{'iou':>7}")
    for name, rec in summary["per_class"].items():
        r = "-" if rec["recall"] is None else f"{rec['recall']:.3f}"
        i = "-" if rec["iou"] is None else f"{rec['iou']:.3f}"
        print(f"[precompute] {name:<12}{rec['gt']:>10}{rec['pred']:>10}{r:>8}{i:>7}")
    if is_oracle:
        print("[precompute] " + index["oracle_warning"], file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
