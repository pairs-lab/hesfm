#!/usr/bin/env python3
"""
Train SegFormer (MiT-Bx) + EDL head for outdoor semantic mapping (RGB-only).

Recommended front-end for HESFM's evidential BKI map (see the backbone survey:
SegFormer wins on per-pixel calibration + domain-shift robustness while keeping
E2-BKI's exact EDL formulation). Reuses the backbone-agnostic EvidentialHead and
FEDLSegLoss already in scripts/evidential/.

Example (RELLIS-3D off-road, E2-BKI-style vanilla EDL, fold-4 holdout):

    python scripts/training/train_segformer_evidential.py \
        --data-root /data/Rellis-3D \
        --backbone nvidia/mit-b2 --num-classes 7 \
        --split-train -4 --split-val 4 \
        --epochs 15 --batch-size 8 --lr 6e-5 \
        --edl-mode vanilla --evidence softplus --edl-form log \
        --kl-max 0.5 --anneal-frac 0.5 --amp \
        --out-dir checkpoints/segformer_b2_offroad7

Round-two recipe knobs (all default to round-one behaviour, so a command line
that worked before behaves identically):

    --scale-jitter-min/--scale-jitter-max   random resize before the crop
    --class-weights {none,inv,inv_sqrt,effective} + --class-weight-beta/-cap
    --focal-gamma                            focal down-weighting of easy pixels
    --aux-dataset rugd --aux-weight W        PROTOCOL DEVIATION, see below
    --max-train-steps / --partial-train      short timing probes

⚠ **Protocol.** E2-BKI trains on RELLIS-3D only. `--aux-dataset rugd` (and
`--dataset rellis_rugd`) mix another corpus into a RELLIS fold; the resulting
checkpoint is stamped `protocol_deviation: True` and its numbers must be
reported as a separate, labelled row, never inside the five-fold protocol mean.

⚠ **Checkpoint selection.** What `best.pth` is selected on DEPENDS ON THE
DATASET, and the checkpoint records it (`selection_provenance`). On RELLIS the
validation split is the held-out fold, i.e. the test sequence, so `best.pth` is
test-selected and must never be quoted as a protocol number; judge RELLIS
recipes by `last.pth`. On STONE with `--stone-holdout-scenes` and on KITTI-360
the validation split is disjoint from the reported test set, so `best.pth` is
legitimately validation-selected.

Outputs a self-describing checkpoint dict (state_dict + every recipe argument)
re-keyable straight into the HESFM RGB inference node via
scripts/evidential/ckpt_io.py.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

# Make scripts/ importable whether run as a module or a file.
_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from evidential.segformer_evidential import build_segformer_evidential  # noqa: E402
from evidential.fedl_loss import FEDLSegLoss  # noqa: E402
from evidential.ckpt_io import build_model_from_checkpoint, load_checkpoint  # noqa: E402
from datasets.rellis_offroad import RellisOffroad  # noqa: E402
from datasets.rugd_offroad import RugdOffroad  # noqa: E402
from datasets.sunrgbd_indoor import SunRgbdIndoor  # noqa: E402
from datasets.stone_traversability import StoneTraversability  # noqa: E402
from datasets.kitti360_urban import Kitti360Urban  # noqa: E402
from datasets import class_stats  # noqa: E402


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _rugd_root(args) -> str:
    """Where RUGD lives: --aux-root, else a RUGD/ sibling of --data-root."""
    if args.aux_root:
        return os.path.expanduser(args.aux_root)
    guess = os.path.join(os.path.dirname(os.path.normpath(
        os.path.expanduser(args.data_root))), "RUGD")
    if os.path.isdir(guess):
        return guess
    raise SystemExit(
        f"--aux-dataset rugd needs RUGD; tried {guess}. Pass --aux-root.")


def selection_provenance(args) -> str:
    """What `best.pth` was actually selected on, per dataset.

    This is not cosmetic. On RELLIS the validation split IS the held-out test
    fold of the five-fold protocol, so `best.pth` is test-selected and quoting
    it leaks the test sequence. On STONE with --stone-holdout-scenes, and on
    KITTI-360, the validation split is disjoint from the reported test set, so
    `best.pth` is legitimately validation-selected. Hardcoding the RELLIS
    sentence for every dataset mislabels the other two in both directions.
    """
    if args.dataset in ("rellis", "rellis_rugd"):
        return ("best.pth is selected on the held-out RELLIS fold, which is the "
                "test sequence of the five-fold protocol: TEST-SELECTED, do not "
                "quote it as a protocol number")
    if args.dataset == "stone":
        if getattr(args, "stone_holdout_scenes", 0):
            return (f"best.pth is selected on {args.stone_holdout_scenes} scenes "
                    f"held out of TRAIN; STONE's official val split is untouched: "
                    f"VALIDATION-SELECTED")
        return ("best.pth is selected on STONE's official val split, which is "
                "also what is reported: TEST-SELECTED")
    if args.dataset == "kitti360":
        return ("best.pth is selected on KITTI-360 sequences 07 and 09; the "
                "reported test sequence is 10: VALIDATION-SELECTED")
    return f"best.pth is selected on the {args.dataset} val split"


def build_datasets(args, crop):
    """Return (train_set, val_set, num_classes, class_names, ignore_index, parts).

    ``parts`` lists the constituent training datasets in order, so the sampler
    and the class-frequency count can see the composition.
    """
    jit = dict(scale_min=args.scale_jitter_min, scale_max=args.scale_jitter_max)
    val_ds = (args.ds_factor if getattr(args, "val_ds_factor", None) in (None, 0)
              else args.val_ds_factor)
    if args.dataset == "rellis":
        tr = RellisOffroad(args.data_root, args.split_train, is_train=True,
                           crop_size=crop, ds_factor=args.ds_factor, **jit)
        va = RellisOffroad(args.data_root, args.split_val, is_train=False,
                           crop_size=crop, ds_factor=val_ds,
                           partial=args.partial_val, shuffle=False)
        meta = RellisOffroad
    elif args.dataset == "rugd":
        tr = RugdOffroad(args.data_root, "train", is_train=True, crop_size=crop,
                         **jit)
        va = RugdOffroad(args.data_root, "val", is_train=False, crop_size=crop,
                         partial=args.partial_val, shuffle=False)
        meta = RugdOffroad
    elif args.dataset == "rellis_rugd":
        # Concatenated 7-class off-road training; validate on the RELLIS fold.
        # Expects --data-root pointing to a dir with Rellis-3D/ and RUGD/.
        # PROTOCOL DEVIATION (see the module docstring).
        tr = [
            RellisOffroad(os.path.join(args.data_root, "Rellis-3D"),
                          args.split_train, is_train=True, crop_size=crop,
                          ds_factor=args.ds_factor, **jit),
            RugdOffroad(os.path.join(args.data_root, "RUGD"), "train",
                        is_train=True, crop_size=crop, **jit),
        ]
        va = RellisOffroad(os.path.join(args.data_root, "Rellis-3D"),
                           args.split_val, is_train=False, crop_size=crop,
                           ds_factor=val_ds,
                           partial=args.partial_val, shuffle=False)
        meta = RellisOffroad
    elif args.dataset == "stone":
        # STONE publishes train and val only. --stone-holdout-scenes carves a
        # recipe-selection split out of TRAIN so `val` is read once, at the end,
        # instead of being tuned against (the project's insight 5).
        from datasets.stone_traversability import holdout_scenes
        hold = holdout_scenes(args.data_root, args.stone_holdout_scenes)
        if hold and args.stone_val_stride % args.stone_stride:
            raise SystemExit(
                f"--stone-val-stride {args.stone_val_stride} must be a multiple "
                f"of --stone-stride {args.stone_stride} when validating on a "
                f"train holdout, or the precomputed labels will not cover it.")
        # STONE has NO 2D annotation: the labels are the released voxel GT
        # projected onto the image via the LiDAR (see
        # datasets/stone_traversability.py and
        # benchmark/stone_precompute_labels.py). Sparse by construction --
        # ~7 % of a 512x512 crop carries supervision against RELLIS' ~74 % --
        # so `ignore_index` covers the rest and the loss sees point labels.
        tr = StoneTraversability(
            args.data_root, "train", is_train=True, crop_size=crop,
            ds_factor=args.ds_factor, stride=args.stone_stride,
            cameras=args.stone_cameras, labels_dir=args.stone_labels_dir,
            reject_occluded=not args.stone_keep_occluded,
            exclude_scenes=hold,
            dilate=args.stone_dilate, **jit)
        va = StoneTraversability(
            args.data_root, "train" if hold else "val", is_train=False,
            crop_size=crop,
            ds_factor=val_ds, stride=args.stone_val_stride,
            cameras=args.stone_cameras,
            labels_dir=(args.stone_labels_dir if hold
                        else (args.stone_val_labels_dir or args.stone_labels_dir)),
            reject_occluded=not args.stone_keep_occluded,
            only_scenes=(hold or None),
            dilate=args.stone_dilate,
            partial=args.partial_val, shuffle=False)
        meta = StoneTraversability
    elif args.dataset == "kitti360":
        # E2-BKI's split: train 00 and 02-06, val 07 and 09, test 10. The test
        # sequence is read once, by the mapping benchmark, and never here.
        tr = Kitti360Urban(args.data_root, "train", is_train=True,
                           crop_size=crop, ds_factor=args.ds_factor,
                           label_map=args.kitti360_label_map,
                           stride=args.kitti360_stride, **jit)
        va = Kitti360Urban(args.data_root, "val", is_train=False,
                           crop_size=crop, ds_factor=val_ds,
                           label_map=args.kitti360_label_map,
                           stride=args.kitti360_val_stride,
                           partial=args.partial_val, shuffle=False)
        meta = Kitti360Urban
    elif args.dataset == "sunrgbd":
        tr = SunRgbdIndoor(args.data_root, "train", is_train=True, crop_size=crop)
        va = SunRgbdIndoor(args.data_root, "test", is_train=False, crop_size=crop,
                           partial=args.partial_val, shuffle=False)
        meta = SunRgbdIndoor
    else:
        raise ValueError(args.dataset)

    parts = list(tr) if isinstance(tr, list) else [tr]

    # --aux-dataset appends another corpus to whatever the primary set is.
    if args.aux_dataset == "rugd":
        if meta is not RellisOffroad and args.dataset != "rugd":
            raise SystemExit("--aux-dataset rugd only makes sense for the "
                             "7-class off-road datasets")
        parts.append(RugdOffroad(
            _rugd_root(args), "train", is_train=True, crop_size=crop,
            drop_classes=("unpaved",) if args.aux_drop_unpaved else (), **jit))

    if len(parts) == 1:
        train_set = parts[0]
    else:
        train_set = torch.utils.data.ConcatDataset(parts)
    return (train_set, va, meta.num_classes, meta.class_names,
            meta.ignore_index, parts)


def build_train_sampler(parts, aux_weight: float, generator=None):
    """
    Weighted sampler that makes the LAST dataset in ``parts`` ``aux_weight``x as
    likely per frame as a primary frame. Returns None when no reweighting is
    needed (then the loader shuffles uniformly, without replacement, as before).

    Note: per-*frame* sampling is not per-*pixel* sampling. RUGD frames are
    688x550 (0.38 MP) against RELLIS' 1920x1200 (2.30 MP), so at aux_weight 1.0
    RUGD already supplies ~47 % of frames while holding only ~16 % of the
    labelled pixels of a RELLIS fold.
    """
    if len(parts) < 2 or aux_weight == 1.0:
        return None
    from torch.utils.data import WeightedRandomSampler

    weights = []
    for i, p in enumerate(parts):
        w = float(aux_weight) if i == len(parts) - 1 else 1.0
        weights.extend([w] * len(p))
    n = sum(len(p) for p in parts)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=n, replacement=True,
                                 generator=generator)


# --------------------------------------------------------------------------- #
# Class frequencies -> loss weights
# --------------------------------------------------------------------------- #
def resolve_class_weights(args, n_classes, class_names):
    """
    Count the training split's class pixels (cached) and derive the weight
    vector. Returns (weights ndarray or None, stats dict or None).
    """
    if args.class_weights == "none" and args.focal_gamma <= 0:
        return None, None
    if args.dataset == "stone":
        if args.class_weights == "none":
            return None, None
        if not args.stone_labels_dir:
            raise SystemExit(
                "--class-weights on STONE counts the precomputed point lists; "
                "pass --stone-labels-dir (see scripts/benchmark/"
                "stone_precompute_labels.py) or use --class-weights none.")
        from datasets.stone_traversability import count_classes
        from datasets.stone_traversability import holdout_scenes
        stats = count_classes(args.data_root, "train", args.stone_stride,
                              args.stone_labels_dir, args.stone_cameras,
                              exclude_scenes=holdout_scenes(
                                  args.data_root, args.stone_holdout_scenes))
        weights = class_stats.class_weights_from_counts(
            stats["counts"], args.class_weights,
            args.class_weight_beta, args.class_weight_cap)
        print(class_stats.format_stats_table(
            stats, f"[class frequencies] {stats['source']}", weights))
        for m in class_stats.check_weight_spread(
                weights, args.class_weights, args.class_weight_beta):
            print(f"  WARNING: {m}")
        if weights is not None and len(weights) != n_classes:
            raise SystemExit(f"weight vector has {len(weights)} entries, "
                             f"model has {n_classes} classes")
        return weights, stats
    if args.dataset == "kitti360":
        # Same shape as the STONE branch: the dataset module counts the frames the trainer uses (train split,
        # --kitti360-stride, frames with an image) after the --kitti360-label-map remap, cached per sequence.
        if args.class_weights == "none":
            return None, None
        from datasets.kitti360_urban import count_classes as kitti360_count_classes
        stats = kitti360_count_classes(args.data_root, "train", args.kitti360_stride,
                                       args.kitti360_label_map, workers=args.stats_workers,
                                       force=args.force_class_stats)
        weights = class_stats.class_weights_from_counts(
            stats["counts"], args.class_weights,
            args.class_weight_beta, args.class_weight_cap)
        print(class_stats.format_stats_table(
            stats, f"[class frequencies] {stats['source']}", weights))
        for m in class_stats.check_weight_spread(
                weights, args.class_weights, args.class_weight_beta):
            print(f"  WARNING: {m}")
        if weights is not None and len(weights) != n_classes:
            raise SystemExit(f"weight vector has {len(weights)} entries, "
                             f"model has {n_classes} classes")
        return weights, stats
    if args.dataset == "sunrgbd":
        if args.class_weights != "none":
            raise SystemExit(
                "--class-weights has no frequency counter for sunrgbd (37-class); "
                "add one to datasets/class_stats.py first.")
        return None, None

    sw, force = args.stats_workers, args.force_class_stats
    parts = []
    if args.dataset == "rellis":
        parts.append(class_stats.rellis_split_stats(
            args.data_root, args.split_train, sw, force))
    elif args.dataset == "rugd":
        parts.append(class_stats.rugd_split_stats(args.data_root, "train", sw, force))
    elif args.dataset == "rellis_rugd":
        parts.append(class_stats.rellis_split_stats(
            os.path.join(args.data_root, "Rellis-3D"), args.split_train, sw, force))
        parts.append(class_stats.rugd_split_stats(
            os.path.join(args.data_root, "RUGD"), "train", sw, force))
    if args.aux_dataset == "rugd":
        parts.append(class_stats.rugd_split_stats(_rugd_root(args), "train", sw, force))

    stats = parts[0] if len(parts) == 1 else class_stats.combined_stats(parts)
    weights = class_stats.class_weights_from_counts(
        stats["counts"], args.class_weights,
        args.class_weight_beta, args.class_weight_cap)
    print(class_stats.format_stats_table(
        stats, f"[class frequencies] {stats.get('source', '')}", weights))
    for m in class_stats.check_weight_spread(
            weights, args.class_weights, args.class_weight_beta):
        print(f"  WARNING: {m}")
    if weights is not None and len(weights) != n_classes:
        raise SystemExit(f"weight vector has {len(weights)} entries, "
                         f"model has {n_classes} classes")
    return weights, stats


def build_criterion(args, n_classes, ignore_index, flexible, class_weights,
                    device, dry_run: bool = False):
    """
    Construct FEDLSegLoss, passing the frequency-aware arguments only if the
    installed loss accepts them.

    fedl_loss.py is owned by another agent this round. Rather than guess at its
    new signature, inspect it: pass whichever of the accepted alias names it
    exposes, and **fail loudly** if the user asked for weighting/focal terms
    that this copy of the loss cannot honour -- silently dropping them would
    write a checkpoint whose recorded recipe is a lie.
    """
    anneal_epochs = max(1, int(args.epochs * args.anneal_frac))
    kwargs = dict(
        num_classes=n_classes, flexible=flexible,
        edl_form=args.edl_form, lambda_kl_max=args.kl_max,
        anneal_epochs=anneal_epochs, ce_warmup_epochs=args.ce_warmup,
        lambda_p=args.lambda_p, ignore_index=ignore_index,
    )
    accepted = set(inspect.signature(FEDLSegLoss.__init__).parameters)
    wired, missing = [], []

    def offer(aliases, value, requested, label):
        for name in aliases:
            if name in accepted:
                kwargs[name] = value
                wired.append(f"{name}={label}")
                return
        if requested:
            missing.append(
                f"{label} (tried {'/'.join(aliases)}; FEDLSegLoss accepts "
                f"{sorted(accepted - {'self'})})")

    if class_weights is not None:
        w = torch.as_tensor(np.asarray(class_weights, dtype=np.float32),
                            device=device)
        offer(("class_weights", "class_weight", "weight"), w, True,
              f"class_weights[{args.class_weights}]")
        # datasets/class_stats.py is the single source of truth for the vector:
        # it already normalised to mean 1 over the present classes and applied
        # --class-weight-cap. The loss ships its own max/min-ratio cap (20) and a
        # mean renormalisation, which would rewrite the vector -- e.g. `inv` on
        # split -4 goes [0.97, 4.00, 0.43, 0, 0.55, 0.024, 0.025] ->
        # [1.50, 1.50, 1.35, 0, 1.50, 0.075, 0.079], collapsing the ordering
        # among the rare classes -- while the checkpoint recorded the vector we
        # asked for. Switch the loss-side rewrite off where the loss exposes it;
        # the *applied* vector is read back below and stored.
        if "weight_cap" in accepted:
            kwargs["weight_cap"] = None
        if "weight_normalise" in accepted:
            kwargs["weight_normalise"] = "none"
    if args.focal_gamma > 0:
        offer(("focal_gamma", "gamma"), float(args.focal_gamma), True,
              f"focal_gamma={args.focal_gamma}")

    if missing:
        raise SystemExit(
            "This copy of scripts/evidential/fedl_loss.py does not expose the "
            "frequency-aware arguments this run asked for:\n  - "
            + "\n  - ".join(missing)
            + "\nExpected interface: FEDLSegLoss(..., class_weights: "
              "Optional[Tensor[C]] = None, focal_gamma: float = 0.0). Either "
              "wait for that change or drop --class-weights/--focal-gamma."
    )
    if dry_run:
        return None
    if wired:
        print(f"[loss] frequency-aware terms wired: {', '.join(wired)}")
    return FEDLSegLoss(**kwargs)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class ConfusionMatrix:
    def __init__(self, n: int, ignore: int = 255):
        self.n, self.ignore = n, ignore
        self.mat = np.zeros((n, n), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        k = (gt != self.ignore) & (gt >= 0) & (gt < self.n)
        self.mat += np.bincount(
            self.n * gt[k].astype(int) + pred[k].astype(int),
            minlength=self.n ** 2,
        ).reshape(self.n, self.n)

    def scores(self):
        m = self.mat.astype(np.float64)
        tp = np.diag(m)
        denom = m.sum(1) + m.sum(0) - tp
        iou = np.where(denom > 0, tp / np.maximum(denom, 1e-9), np.nan)
        miou = np.nanmean(iou)
        acc = tp.sum() / max(m.sum(), 1e-9)
        return miou, acc, iou

    def support(self):
        """Ground-truth pixels per class in this evaluation (IoU denominators)."""
        return self.mat.sum(1)


class ECEMeter:
    """Expected Calibration Error over per-pixel max-probability confidence."""
    def __init__(self, n_bins: int = 15, ignore: int = 255):
        self.bins = np.linspace(0, 1, n_bins + 1)
        self.ignore = ignore
        self.conf_sum = np.zeros(n_bins)
        self.acc_sum = np.zeros(n_bins)
        self.count = np.zeros(n_bins)

    def update(self, conf: np.ndarray, pred: np.ndarray, gt: np.ndarray):
        k = gt != self.ignore
        conf, correct = conf[k], (pred[k] == gt[k]).astype(np.float64)
        idx = np.clip(np.digitize(conf, self.bins) - 1, 0, len(self.count) - 1)
        for b in range(len(self.count)):
            sel = idx == b
            if sel.any():
                self.conf_sum[b] += conf[sel].sum()
                self.acc_sum[b] += correct[sel].sum()
                self.count[b] += sel.sum()

    def ece(self):
        total = self.count.sum()
        if total == 0:
            return float("nan")
        acc = np.where(self.count > 0, self.acc_sum / np.maximum(self.count, 1), 0)
        conf = np.where(self.count > 0, self.conf_sum / np.maximum(self.count, 1), 0)
        return float((self.count / total * np.abs(acc - conf)).sum())


# --------------------------------------------------------------------------- #
# Eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(model, loader, device, num_classes, ignore):
    model.eval()
    cm = ConfusionMatrix(num_classes, ignore)
    ece = ECEMeter(ignore=ignore)
    for rgb, lbl in loader:
        rgb = rgb.to(device, non_blocking=True)
        out = model(rgb, target_size=lbl.shape[-2:])
        mu = out["mu"]
        conf, pred = mu.max(dim=1)
        pred = pred.cpu().numpy()
        gt = lbl.numpy()
        cm.update(pred, gt)
        ece.update(conf.cpu().numpy(), pred, gt)
    miou, acc, iou = cm.scores()
    support = cm.support()
    # mIoU over the classes this split can actually score. A class with zero
    # ground truth (RELLIS `unpaved` always; `paved` on sequence 00000) still
    # lands in `miou` as a hard 0.0 as soon as the model emits one false
    # positive, so the 7-class mean penalises recipes for classes it cannot
    # measure. Report both; compare recipes on this one.
    scored = support > 0
    miou_sup = (float(np.nanmean(iou[scored])) if scored.any() else float("nan"))
    return miou, acc, iou, ece.ece(), support, miou_sup


# --------------------------------------------------------------------------- #
# Train
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="SegFormer + EDL outdoor trainer")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", default="rellis",
                    choices=["rellis", "rugd", "rellis_rugd", "sunrgbd", "stone",
                             "kitti360"],
                    help="rellis/rugd/rellis_rugd = 7-class off-road; "
                         "sunrgbd = 37-class indoor; "
                         "stone = 3-class traversability from STONE's voxel GT; "
                         "kitti360 = 11-class urban, E2-BKI split")
    ap.add_argument("--backbone", default="nvidia/mit-b2")
    ap.add_argument("--num-classes", type=int, default=None,
                    help="derived from --dataset when omitted")
    ap.add_argument("--split-train", default="-4")
    ap.add_argument("--split-val", default="4")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="optimizer step every N batches (effective batch = N*batch-size)")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--crop-size", type=int, nargs=2, default=[540, 960])
    ap.add_argument("--ds-factor", type=float, default=2.0,
                    help="pre-downscale of the native frame; fused with the "
                         "scale jitter into ONE resampling step")
    ap.add_argument("--val-ds-factor", type=float, default=None,
                    help="pre-downscale used for the VALIDATION set only "
                         "(default: same as --ds-factor). The eval path is a "
                         "centre crop of the rescaled frame, so its query set "
                         "changes with ds-factor; pin this to compare a "
                         "higher-resolution training recipe against a "
                         "ds-factor 2.0 baseline on the same pixels.")
    # --- round-two augmentation ---
    ap.add_argument("--scale-jitter-min", type=float, default=1.0,
                    help="random-resize lower factor, applied BEFORE the crop "
                         "(1.0 = off, i.e. round-one behaviour)")
    ap.add_argument("--scale-jitter-max", type=float, default=1.0,
                    help="random-resize upper factor (1.0 = off). The standard "
                         "segmentation setting is 0.5-2.0.")
    # --- round-two loss plumbing ---
    ap.add_argument("--class-weights", default="none",
                    choices=list(class_stats.CLASS_WEIGHT_MODES),
                    help="frequency-aware weighting derived from the TRAINING "
                         "split's measured pixel counts (cached JSON)")
    ap.add_argument("--class-weight-beta", type=float, default=1.0 - 1e-8,
                    help="effective-number beta. Pixel counts are 1e7-1e9, so "
                         "any beta <= 0.999999 is a no-op; useful band is "
                         "1-1e-7 .. 1-1e-10.")
    ap.add_argument("--class-weight-cap", type=float, default=0.0,
                    help="clip the largest class weight (0 = off). Weights are "
                         "normalised to mean 1 over present classes, so at C=7 "
                         "with one absent class nothing can exceed 6.")
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="focal exponent on the data term (0 = off)")
    ap.add_argument("--stats-workers", type=int, default=12,
                    help="processes used when a class-frequency cache is cold")
    ap.add_argument("--force-class-stats", action="store_true",
                    help="recount class frequencies, ignoring the JSON cache")
    # --- round-two auxiliary corpus (PROTOCOL DEVIATION) ---
    ap.add_argument("--aux-dataset", default="none", choices=["none", "rugd"],
                    help="concatenate another corpus into the training set. "
                         "PROTOCOL DEVIATION: E2-BKI trains on RELLIS only, so "
                         "report such runs as a separate labelled row.")
    ap.add_argument("--aux-root", default=None,
                    help="root of the auxiliary corpus (default: a RUGD/ "
                         "sibling of --data-root)")
    ap.add_argument("--aux-weight", type=float, default=1.0,
                    help="per-frame sampling weight of auxiliary frames "
                         "relative to primary frames (1.0 = plain concat)")
    ap.add_argument("--aux-drop-unpaved", action="store_true",
                    help="map the auxiliary corpus' `unpaved` to ignore. RELLIS "
                         "has zero unpaved pixels, so teaching the class only "
                         "creates false positives under the RELLIS protocol.")
    # --- misc ---
    ap.add_argument("--edl-mode", choices=["vanilla", "flexible"], default="vanilla")
    ap.add_argument("--evidence", choices=["softplus", "exp", "relu"], default="softplus")
    ap.add_argument("--edl-form", choices=["log", "digamma", "mse"], default="log")
    ap.add_argument("--kl-max", type=float, default=0.5)
    ap.add_argument("--anneal-frac", type=float, default=0.5,
                    help="KL annealed to kl-max over this fraction of epochs")
    ap.add_argument("--ce-warmup", type=int, default=0)
    ap.add_argument("--lambda-p", type=float, default=1.0, help="flexible F-EDL only")
    # --- STONE only (ignored by every other dataset) ---
    ap.add_argument("--kitti360-label-map", default="strict",
                    choices=["strict", "folded"],
                    help="KITTI-360: which semanticId -> 11-class remap to use. "
                         "strict asserts only what E2-BKI's 11 column headers "
                         "literally say; folded additionally folds wall/gate "
                         "into fence, garage into building, etc. They are "
                         "DIFFERENT protocols, not variants: a run must use the "
                         "same map here and in kitti360_precompute.py.")
    ap.add_argument("--kitti360-stride", type=int, default=1,
                    help="KITTI-360: keep every n-th ANNOTATED frame per "
                         "sequence. 1 = the full 45,220-frame training split of "
                         "E2-BKI's Appendix A.")
    ap.add_argument("--kitti360-val-stride", type=int, default=1,
                    help="KITTI-360: stride over the validation sequences "
                         "(07, 09; 13,372 annotated frames at stride 1).")
    ap.add_argument("--stone-stride", type=int, default=10,
                    help="STONE: keep every n-th keyframe per scene. The raw "
                         "keyframe rate is 10.01 Hz and the platform moves "
                         "0.059 m between keyframes (median), so 10 = 1 Hz is a "
                         "redundancy cut, not a data cut.")
    ap.add_argument("--stone-val-stride", type=int, default=50,
                    help="STONE: keyframe stride for the val split (102,090 "
                         "images at stride 1 is far too many to score each epoch)")
    ap.add_argument("--stone-labels-dir", default=None,
                    help="STONE: precomputed projected-label dir from "
                         "scripts/benchmark/stone_precompute_labels.py. Omit to "
                         "derive labels on the fly (3x the CPU, same labels).")
    ap.add_argument("--stone-val-labels-dir", default=None,
                    help="STONE: label dir for the val split (defaults to "
                         "--stone-labels-dir)")
    ap.add_argument("--stone-cameras", nargs="+",
                    default=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                             "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
                    help="STONE: which of the six cameras to train on")
    ap.add_argument("--stone-holdout-scenes", type=int, default=0,
                    help="STONE: hold out the last N TRAIN scenes (by name) and "
                         "validate on them instead of on the official val split, "
                         "so recipe and epoch are not selected on the set the "
                         "table is scored on. 0 = validate on val (selection on "
                         "test). --stone-val-stride must then be a multiple of "
                         "--stone-stride.")
    ap.add_argument("--stone-dilate", type=int, default=0,
                    help="STONE: stamp each sparse label point as a (2d+1)^2 "
                         "square. 0 (sparse) is the recommended default; a "
                         "held-out test puts nearest-seed densification at "
                         "94.5 %% correct, and only where another return exists.")
    ap.add_argument("--stone-keep-occluded", action="store_true",
                    help="STONE: keep returns hidden behind a nearer surface "
                         "(6.5 %% of projected returns, measured over 181 scenes)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--val-every", type=int, default=1)
    ap.add_argument("--partial-val", type=int, default=None)
    ap.add_argument("--partial-train", type=int, default=None,
                    help="keep only the first N training pairs (probes only)")
    ap.add_argument("--max-train-steps", type=int, default=None,
                    help="stop each epoch after N batches (timing probes only)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint of the same classes instead of the ImageNet weights")
    ap.add_argument("--out-dir", default="checkpoints/segformer_evidential")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out_dir, exist_ok=True)
    crop = tuple(args.crop_size)

    # --- data ---
    train_set, val_set, n_classes, class_names, ignore_index, parts = \
        build_datasets(args, crop)
    if args.partial_train is not None:
        idx = list(range(min(args.partial_train, len(train_set))))
        train_set = torch.utils.data.Subset(train_set, idx)
        print(f"[probe] --partial-train {args.partial_train}: "
              f"{len(train_set)} training pairs")
    if args.num_classes is None:
        args.num_classes = n_classes
    elif args.num_classes != n_classes:
        raise SystemExit(f"--num-classes {args.num_classes} != dataset's {n_classes}")

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    sampler = (None if args.partial_train is not None
               else build_train_sampler(parts, args.aux_weight, gen))
    if sampler is not None:
        print(f"[data] weighted sampler: auxiliary frames x{args.aux_weight} "
              f"(with replacement, {len(train_set)} draws/epoch)")
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=(sampler is None), sampler=sampler,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_set, batch_size=max(1, args.batch_size // 2),
                            shuffle=False, num_workers=args.workers, pin_memory=True)

    # Report the geometry that will actually be fed to the network.
    for p in parts:
        if hasattr(p, "effective_scale_range"):
            lo, hi = p.effective_scale_range()
            native = getattr(p, "native_size", None)
            note = ""
            if native:
                note = (f" -> {int(native[0]*lo)}x{int(native[1]*lo)} .. "
                        f"{int(native[0]*hi)}x{int(native[1]*hi)}")
            print(f"[geom] {type(p).__name__}: one resample by {lo:.3f}-{hi:.3f}"
                  f"{note}, then {crop[0]}x{crop[1]} crop "
                  f"(short sides padded with ignore={ignore_index})")
            if native and (int(native[0] * hi) < crop[1]
                           or int(native[1] * hi) < crop[0]):
                print("       WARNING: even the largest scale is smaller than "
                      "the crop; every sample will be mostly ignore-padding.")

    _vds = args.ds_factor if args.val_ds_factor in (None, 0) else args.val_ds_factor
    if hasattr(val_set, "native_size"):
        nw, nh = val_set.native_size
        print(f"[geom] val: resample by {1.0/_vds:.3f} -> "
              f"{int(nw/_vds)}x{int(nh/_vds)}, centre {crop[0]}x{crop[1]} crop "
              f"= {100.0*crop[1]*_vds/nw:.0f}% of frame width x "
              f"{100.0*crop[0]*_vds/nh:.0f}% of height")
        if abs(_vds - args.ds_factor) > 1e-9:
            print(f"       (val ds-factor {_vds} pinned, train ds-factor "
                  f"{args.ds_factor}: val pixels match a ds-factor {_vds} run)")

    # --- class frequencies -> weights ---
    class_weights, freq_stats = resolve_class_weights(args, n_classes, class_names)
    # Fail on an incompatible loss BEFORE paying for the backbone download.
    build_criterion(args, n_classes, ignore_index, args.edl_mode == "flexible",
                    class_weights, "cpu", dry_run=True)

    # --- model ---
    flexible = args.edl_mode == "flexible"
    if args.init:
        ckpt = load_checkpoint(args.init)
        if (ckpt["num_classes"], ckpt["edl_mode"], ckpt["evidence"]) != (args.num_classes, args.edl_mode, args.evidence):
            raise SystemExit(f"--init {args.init} has other classes or another head")
        model = build_model_from_checkpoint(ckpt, device=device)
    else:
        model = build_segformer_evidential(
            backbone=args.backbone, num_classes=args.num_classes,
            flexible=flexible, evidence=args.evidence,
            pretrained=not args.no_pretrained,
        ).to(device)
    if device == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    fwd = (lambda *a, **k: model(*a, **k))

    # --- loss ---
    criterion = build_criterion(args, args.num_classes, ignore_index, flexible,
                                class_weights, device)
    # Record what the loss is *actually* using, not what we asked for.
    _cw = getattr(criterion, "class_weights", None)
    applied_class_weights = (None if _cw is None
                             else [float(v) for v in _cw.detach().cpu().tolist()])
    if applied_class_weights is not None:
        print(f"[loss] applied class weights: "
              f"{[round(v, 4) for v in applied_class_weights]}")
        if class_weights is not None and not np.allclose(
                np.asarray(applied_class_weights, dtype=np.float64),
                np.asarray(class_weights, dtype=np.float64), atol=1e-6):
            print("       WARNING: the loss rewrote the requested vector "
                  f"{[round(float(v), 4) for v in class_weights]}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    steps_per_epoch = len(train_loader)
    if args.max_train_steps is not None:
        steps_per_epoch = min(steps_per_epoch, args.max_train_steps)
    total_iters = args.epochs * steps_per_epoch

    protocol_deviation = (args.aux_dataset != "none"
                          or args.dataset == "rellis_rugd")
    print(f"== SegFormer+EDL | {args.dataset} | {args.backbone} | "
          f"classes={args.num_classes} | mode={args.edl_mode} "
          f"| device={device} | iters={total_iters} ==")
    if protocol_deviation:
        print("== PROTOCOL DEVIATION: training corpus is not RELLIS-only. "
              "Report this run as a separate, labelled row. ==")

    best_miou, it = -1.0, 0
    accum = max(1, args.grad_accum)
    epoch_seconds = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        model.train()
        t0, running, nrun = time.time(), 0.0, 0
        optim.zero_grad(set_to_none=True)
        for batch_idx, (rgb, lbl) in enumerate(train_loader):
            if args.max_train_steps is not None and batch_idx >= args.max_train_steps:
                break
            rgb = rgb.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            # poly LR
            lr = args.lr * (1 - it / max(1, total_iters)) ** 0.9
            for g in optim.param_groups:
                g["lr"] = lr

            with torch.cuda.amp.autocast(enabled=args.amp):
                out = fwd(rgb, target_size=lbl.shape[-2:])
                loss = criterion(out, lbl, epoch=epoch)["loss"] / accum
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad(set_to_none=True)

            running += loss.item() * accum
            nrun += 1
            it += 1
            if it % 50 == 0:
                print(f"  e{epoch} it{it}/{total_iters} lr{lr:.2e} "
                      f"loss {running / max(nrun, 1):.4f}")
                running, nrun = 0.0, 0

        dt = time.time() - t0
        epoch_seconds.append(dt)
        peak_alloc = peak_resv = 0
        if device == "cuda":
            peak_alloc = torch.cuda.max_memory_allocated()
            peak_resv = torch.cuda.max_memory_reserved()
        print(f"[epoch {epoch}] done in {dt:.0f}s "
              f"({dt / max(1, steps_per_epoch) * 1000:.0f} ms/step over "
              f"{steps_per_epoch} steps, batch {args.batch_size}) | "
              f"peak VRAM alloc {peak_alloc / 2**20:.0f} MiB / "
              f"reserved {peak_resv / 2**20:.0f} MiB")

        if (epoch + 1) % args.val_every == 0 or epoch == args.epochs - 1:
            miou, acc, iou, ece, support, miou_sup = evaluate(
                model, val_loader, device, args.num_classes, ignore_index)
            per_cls = ", ".join(f"{n}:{v:.3f}" for n, v in zip(class_names, iou))
            zero_sup = [n for n, s in zip(class_names, support) if s == 0]
            print(f"[eval e{epoch}] mIoU {miou:.4f} | mIoU_scored {miou_sup:.4f} "
                  f"({int((support > 0).sum())}/{args.num_classes} cls) | "
                  f"Acc {acc:.4f} | ECE {ece:.4f}\n            IoU[{per_cls}]")
            if zero_sup:
                print(f"            NOTE: no ground-truth pixels for "
                      f"{zero_sup} in this val split -- their IoU is 0 only if "
                      f"the model emits false positives, and nan otherwise; "
                      f"either way it measures nothing about those classes.")
            state = (model.module if hasattr(model, "module") else model).state_dict()
            ckpt = {
                # --- existing contract, read by evidential/ckpt_io.py ---
                "state_dict": state, "epoch": epoch,
                "num_classes": args.num_classes,
                "class_names": class_names,
                "dataset": args.dataset,
                "backbone": args.backbone, "edl_mode": args.edl_mode,
                "evidence": args.evidence, "miou": miou, "ece": ece,
                "miou_scored": miou_sup, "acc": acc,
                "per_class_iou": [float(v) for v in iou],
                "normalization": "imagenet_rgb",
                # --- round two: make the checkpoint self-describing ---
                "split_train": args.split_train, "split_val": args.split_val,
                "crop_size": list(crop), "ds_factor": args.ds_factor,
                "val_ds_factor": (args.ds_factor if args.val_ds_factor in (None, 0)
                                  else args.val_ds_factor),
                "scale_jitter": [args.scale_jitter_min, args.scale_jitter_max],
                "class_weight_mode": args.class_weights,
                "class_weight_beta": args.class_weight_beta,
                "class_weight_cap": args.class_weight_cap,
                "class_weights": applied_class_weights,
                "class_weights_requested": (None if class_weights is None
                                            else [float(v) for v in class_weights]),
                "class_pixel_counts": (None if freq_stats is None
                                       else list(freq_stats["counts"])),
                "class_stats_source": (None if freq_stats is None
                                       else freq_stats.get("source")),
                "focal_gamma": args.focal_gamma,
                "edl_form": args.edl_form, "kl_max": args.kl_max,
                "anneal_frac": args.anneal_frac, "ce_warmup": args.ce_warmup,
                "lambda_p": args.lambda_p,
                "lr": args.lr, "weight_decay": args.weight_decay,
                "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "epochs": args.epochs, "seed": args.seed, "amp": bool(args.amp),
                "pretrained": not args.no_pretrained,
                "aux_dataset": args.aux_dataset, "aux_weight": args.aux_weight,
                "aux_drop_unpaved": bool(args.aux_drop_unpaved),
                "protocol_deviation": protocol_deviation,
                "protocol_note": ("training corpus is not RELLIS-only; report "
                                  "separately from the five-fold protocol mean"
                                  if protocol_deviation else "RELLIS-only"),
                "val_class_support": [int(s) for s in support],
                "peak_vram_alloc_bytes": int(peak_alloc),
                "peak_vram_reserved_bytes": int(peak_resv),
                "sec_per_epoch": [float(s) for s in epoch_seconds],
                "steps_per_epoch": int(steps_per_epoch),
                "selection": ("last.pth = final epoch; "
                              + selection_provenance(args)),
            }
            torch.save(ckpt, os.path.join(args.out_dir, "last.pth"))
            if miou > best_miou:
                best_miou = miou
                torch.save(ckpt, os.path.join(args.out_dir, "best.pth"))
                print(f"            * new best mIoU {miou:.4f} -> best.pth "
                      f"({'test-selected' if args.dataset in ('rellis', 'rellis_rugd') else 'val-selected'})")

    med = float(np.median(epoch_seconds)) if epoch_seconds else float("nan")
    test_sel = args.dataset in ("rellis", "rellis_rugd")
    print(f"== done. best mIoU {best_miou:.4f} "
          f"({'test-selected' if test_sel else 'val-selected'}) | "
          f"median {med:.0f} s/epoch | ckpts in {args.out_dir} ==")
    print(f"== {selection_provenance(args)} ==")
    if test_sel:
        # Only true where the validation split IS the held-out test fold.
        print("== judge recipes by last.pth, not best.pth ==")
    summary = {
        "argv": sys.argv[1:], "sec_per_epoch": epoch_seconds,
        "median_sec_per_epoch": med, "steps_per_epoch": steps_per_epoch,
        "peak_vram_alloc_MiB": (torch.cuda.max_memory_allocated() / 2**20
                                if device == "cuda" else None),
        "peak_vram_reserved_MiB": (torch.cuda.max_memory_reserved() / 2**20
                                   if device == "cuda" else None),
        "best_miou_test_selected": best_miou,
        "protocol_deviation": protocol_deviation,
    }
    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
