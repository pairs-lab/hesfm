#!/usr/bin/env python3
"""Pool frontend_ceiling.py JSONs across folds, the same way pool_folds.py pools the map.

The per-fold mean of a per-class IoU is the wrong estimator when a class can have no ground truth
in a sequence (RELLIS seq 00000 has no `paved`). Pool the sufficient statistics -- sum intersection
and union per class, then divide once -- so the reference baselines are comparable to the pooled map
number. See paper/results/protocol_rellis.md section 5.

Usage: pool_reference.py fc_f0.json fc_f1.json ...
"""
from __future__ import annotations
import json, sys
import numpy as np

NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
K6 = [0, 1, 2, 4, 5, 6]
MODES = ["per-point", "query-matched", "voxel-control"]


def main(paths):
    agg = {m: dict(inter=None, union=None, gt=None, correct=0, total=0) for m in MODES}
    per_fold = {m: [] for m in MODES}
    for p in paths:
        doc = json.load(open(p))
        rec = doc[0] if isinstance(doc, list) else doc
        for m in MODES:
            r = rec["modes"].get(m)
            if r is None:
                continue
            a = agg[m]
            for k, key in (("inter", "inter"), ("union", "union"), ("gt", "gt_count")):
                v = np.asarray(r[key], dtype=np.int64)
                a[k] = v.copy() if a[k] is None else a[k] + v
            a["correct"] += int(r["correct"])
            a["total"] += int(r["total"])
            per_fold[m].append(r["miou_protocol"])

    hdr = f"{'source':<22} " + " ".join(f"{n[:6]:>7}" for n in (NAMES[c] for c in K6))
    print(hdr + f" {'mIoU':>7} {'Acc':>7}")
    print("-" * len(hdr))
    for m in MODES:
        a = agg[m]
        if a["inter"] is None:
            continue
        iou = np.where(a["union"] > 0, a["inter"] / np.maximum(a["union"], 1), np.nan)
        vals = [iou[c] for c in K6 if a["gt"][c] > 0]
        cells = " ".join(("    n/a" if a["gt"][c] == 0 else f"{iou[c]*100:7.1f}") for c in K6)
        print(f"{m + ' pooled':<22} {cells} {np.nanmean(vals)*100:7.1f} "
              f"{100.0*a['correct']/max(a['total'],1):7.1f}")
        print(f"{'  per-fold mean':<22} " + " " * (8 * len(K6)) +
              f" {np.mean(per_fold[m])*100:7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
