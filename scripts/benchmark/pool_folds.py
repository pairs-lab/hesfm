#!/usr/bin/env python3
"""Pool several folds' confusion matrices into one set of per-class IoUs.

Why pooling rather than averaging per-fold mIoU
-----------------------------------------------
E2-BKI Table II reports ONE per-class IoU per dataset over its five
hold-one-sequence-out folds, not a mean of five per-fold mIoUs. The two differ,
and averaging is the worse estimator here for a concrete reason: a class can
have **no ground truth at all** in a particular sequence. RELLIS-3D sequence
00000 contains zero `paved` pixels, so fold 0's per-fold paved IoU is
`0 / (0 + FP + 0) = 0` the moment the model emits a single false positive — and
averaging that 0 into the mean penalises the method for a class the fold cannot
score. Pooling the confusion matrices first makes every TP, FP and FN count once
against the dataset, which is both what the reference reports and what a
zero-support fold requires.

The per-fold numbers are still worth printing: they show variance across
sequences, which a single pooled number hides.

Usage:
    pool_folds.py fold0=f0.json fold1=f1.json ... [--count-unobserved]
                  [--miou-classes 0,1,2,4,5,6] [--json OUT]

Each input is a results JSON from `hesfm_benchmark` carrying
`aggregate.metrics.confusion` (row-major gt*C+pred) and `unobserved_gt`.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def load(path: str):
    with open(path) as fh:
        doc = json.load(fh)
    m = doc["aggregate"]["metrics"]
    if "confusion" not in m:
        raise SystemExit(
            f"{path}: no confusion matrix. Re-run hesfm_benchmark with a build that "
            f"emits `confusion` (added 2026-09-28) — older JSONs cannot be pooled.")
    names = doc.get("class_names") or []
    C = int(round(len(m["confusion"]) ** 0.5))
    conf = np.asarray(m["confusion"], dtype=np.int64).reshape(C, C)
    unobs = np.asarray(m.get("unobserved_gt", [0] * C), dtype=np.int64)
    return doc, names, conf, unobs


def iou_from(conf: np.ndarray, unobs: np.ndarray, count_unobserved: bool):
    """Return (iou per class, acc, gt_support per class)."""
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(0) - np.diag(conf)
    fn = conf.sum(1) - np.diag(conf)
    gt_support = conf.sum(1) + unobs
    if count_unobserved:
        fn = fn + unobs
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    denom = conf.sum() + (unobs.sum() if count_unobserved else 0)
    acc = tp.sum() / denom if denom else float("nan")
    return iou, acc, gt_support


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path.json")
    ap.add_argument("--count-unobserved", action="store_true", default=True,
                    help="unobserved query counts as a miss (protocol default)")
    ap.add_argument("--observed-only", dest="count_unobserved", action="store_false")
    ap.add_argument("--miou-classes", default=None,
                    help="comma-separated class ids for the protocol mean "
                         "(default: every class with ground truth somewhere)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    per_fold, names, tot_conf, tot_unobs = [], None, None, None
    for spec in a.runs:
        name, _, path = spec.partition("=")
        if not path:
            name, path = path or spec, spec
        doc, nm, conf, unobs = load(path)
        if names is None:
            names, tot_conf, tot_unobs = nm, np.zeros_like(conf), np.zeros_like(unobs)
        tot_conf += conf
        tot_unobs += unobs
        iou, acc, sup = iou_from(conf, unobs, a.count_unobserved)
        per_fold.append((name, iou, acc, sup, doc))

    C = tot_conf.shape[0]
    if not names:
        names = [f"c{i}" for i in range(C)]
    if a.miou_classes:
        keep = [int(x) for x in a.miou_classes.split(",")]
    else:
        keep = [c for c in range(C) if (tot_conf.sum(1) + tot_unobs)[c] > 0]

    w = max(len(n) for n, *_ in per_fold) + 1
    print(f"convention: unobserved query counts as a miss = {a.count_unobserved}")
    print(f"protocol classes: {', '.join(names[c] for c in keep)}\n")

    print("PER FOLD (shows across-sequence variance; a class with no GT in that fold is 'n/a')")
    print(f"{'fold':<{w}} " + " ".join(f"{names[c][:6]:>7}" for c in keep) + f" {'mIoU':>7} {'Acc':>7}")
    for name, iou, acc, sup, _ in per_fold:
        cells = []
        vals = []
        for c in keep:
            if sup[c] == 0:
                cells.append("    n/a")
            else:
                cells.append(f"{iou[c]*100:7.1f}")
                vals.append(iou[c])
        mi = np.nanmean(vals) if vals else float("nan")
        print(f"{name:<{w}} " + " ".join(cells) + f" {mi*100:7.1f} {acc*100:7.1f}")

    piou, pacc, psup = iou_from(tot_conf, tot_unobs, a.count_unobserved)
    pm = np.nanmean([piou[c] for c in keep if psup[c] > 0])
    print("\nPOOLED over all folds (the E2-BKI Table II convention)")
    print(f"{'pooled':<{w}} " + " ".join(
        ("    n/a" if psup[c] == 0 else f"{piou[c]*100:7.1f}") for c in keep)
        + f" {pm*100:7.1f} {pacc*100:7.1f}")

    fold_mious = [np.nanmean([i[c] for c in keep if s[c] > 0])
                  for _, i, _, s, _ in per_fold]
    naive = float(np.nanmean(fold_mious))
    print(f"\nmean of per-fold mIoU (the weaker estimator): {naive*100:.1f}")
    print(f"pooled mIoU:                                  {pm*100:.1f}")
    print(f"difference:                                   {(pm-naive)*100:+.1f}")
    zero = [(n, names[c]) for n, _, _, s, _ in per_fold for c in keep if s[c] == 0]
    if zero:
        print("\nclasses with zero ground truth in a fold (why averaging misleads):")
        for n, cn in zero:
            print(f"  {n}: {cn}")

    print("\nE2-BKI Table II, RELLIS-3D: mIoU 47.3 / Acc 83.5 / BS 13.0; "
          "weakest baseline S-BKI 43.8 / 78.9")

    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(
                class_names=names, protocol_classes=keep,
                count_unobserved=a.count_unobserved,
                pooled_iou=[None if np.isnan(v) else float(v) for v in piou],
                pooled_miou=float(pm), pooled_acc=float(pacc),
                mean_of_per_fold_miou=float(naive),
                per_fold={n: dict(
                    miou=float(np.nanmean([i[c] for c in keep if s[c] > 0])),
                    acc=float(ac),
                    iou=[None if np.isnan(v) else float(v) for v in i],
                    gt_support=[int(x) for x in s],
                ) for n, i, ac, s, _ in per_fold},
            ), fh, indent=1)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
