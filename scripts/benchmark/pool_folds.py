#!/usr/bin/env python3
"""Merge the result files of several folds or scenes into one row of a table.

    pool_folds.py 00000=a.json 00001=b.json ... --config config/benchmark_rellis.yaml --average [--json OUT]
    pool_folds.py --table a.json b.json ...     one line per merged result file

--average   The mean of the scores of the folds. E2-BKI reports RELLIS-3D this way ("report the average across
            folds", arXiv:2509.11964, page 12), so only these scores can stand beside the published ones. A class
            counts in the folds that contain it (sequence 00000 has no paved ground), and the mIoU is the mean of
            the class averages.
otherwise   The scores of the summed counts, for scenes that are parts of one test set (ScanNet). Every reference
            point weighs the same, so on RELLIS-3D this gives higher values than the average. The JSON always keeps
            them under "pooled".

Each input is a results JSON of hesfm_benchmark. err AP and err AUROC of the table say how well a map finds its
wrong labels. They belong to the best of its four signals, which are the vacuity, the conflict, their sum and one
minus the probability of the label.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np

SIGNALS = ("vacuity", "conflict", "total", "maxprob")          # by which a map can doubt its labels
SOURCES = ("conflict_point", "conflict_space", "conflict_time")  # the conflict by source


def load(path: str):
    with open(path) as fh:
        doc = json.load(fh)
    m = doc["aggregate"]["metrics"]
    if "confusion" not in m:
        raise SystemExit(f"{path}: no confusion matrix, map the sequence again with a current hesfm_benchmark")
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


def ranking(pos: np.ndarray, neg: np.ndarray) -> dict:
    """AP, AUROC and FPR at 95 % recall of a score, from its pooled histograms.

    AP is the sum of (recall step) x precision, so a constant score gets the positive rate.
    A tie between a positive and a negative counts one half in the AUROC.
    """
    tp, fp = np.cumsum(pos[::-1], dtype=float), np.cumsum(neg[::-1], dtype=float)
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return dict(ap=float("nan"), auroc=float("nan"), fpr95=float("nan"), rate=float("nan"))
    precision = tp / np.maximum(tp + fp, 1.0)
    ap = float(np.sum(pos[::-1] * precision) / P)
    auroc = float(np.trapz(np.r_[0.0, tp] / P, np.r_[0.0, fp] / N))
    return dict(ap=ap, auroc=auroc, fpr95=float(fp[np.argmax(tp >= 0.95 * P)] / N), rate=float(P / (P + N)))


def pooled_scores(docs: list, conf: np.ndarray, unobs: np.ndarray) -> dict:
    """Brier score, calibration and ranking metrics from the summed counts of the runs."""
    aggs = [d["aggregate"] for d in docs]
    ms = [a["metrics"] for a in aggs]
    seen = np.array([m["n_observed"] for m in ms], dtype=float)
    out = dict(brier=float(np.dot(seen, [m["brier_1mu"] for m in ms]) / seen.sum()),
               brier_maxprob=float(np.dot(seen, [m["brier_maxprob"] for m in ms]) / seen.sum()),
               error_rate=float(1.0 - np.trace(conf) / conf.sum()),
               unobserved=float(unobs.sum() / (conf.sum() + unobs.sum())))
    if all("ece_bins" in a for a in aggs):
        n, c, k = (sum(np.array(a["ece_bins"][key], dtype=float) for a in aggs)
                   for key in ("n", "confidence_sum", "correct"))
        out["ece"] = float(np.abs(k - c).sum() / n.sum())
    if not all("score_histograms" in a for a in aggs):
        return out
    hist = {}
    for name in aggs[0]["score_histograms"]:
        hist[name] = tuple(sum(np.array(a["score_histograms"][name][s], dtype=np.int64) for a in aggs)
                           for s in ("positive", "negative"))
        out[name] = ranking(*hist[name])
    # The label table of a planner that asks only for the class: every hazard it lets through, and
    # what the continuous risk lets through at the same rate of false alarms.
    free = set(docs[0]["config_effective"]["traversable_classes"])
    hz = np.array([c not in free for c in range(conf.shape[0])])
    P, N = conf[hz].sum() + unobs[hz].sum(), conf[~hz].sum() + unobs[~hz].sum()
    if P and N:
        miss, alarm = conf[hz][:, ~hz].sum() / P, (conf[~hz][:, hz].sum() + unobs[~hz].sum()) / N
        pos, neg = hist["hazard"]
        tpr, fpr = np.cumsum(pos[::-1]) / P, np.cumsum(neg[::-1]) / N
        out["label_table"] = dict(missed=float(miss), false_alarm=float(alarm),
                                  risk_missed=float(1.0 - np.interp(alarm, np.r_[0.0, fpr], np.r_[0.0, tpr])))
    return out


def mean_scores(rows: list) -> dict:
    """Mean over the folds of every value of the nested dicts of pooled_scores()."""
    return {k: mean_scores([r[k] for r in rows]) if isinstance(v, dict) else float(np.mean([r[k] for r in rows]))
            for k, v in rows[0].items() if all(k in r for r in rows)}


def print_table(paths: list) -> None:
    """One line per merged result, from --json files or from `stone_eval.py merge --json`. In percent."""
    for i, path in enumerate(paths):
        with open(path) as fh:
            d = json.load(fh)
        name = os.path.splitext(os.path.basename(path))[0]
        if "metrics" in d:                       # STONE, unobserved voxels count as free
            m = d["metrics"]["free"]
            head = ["mIoU", "IoU_occ", "trav", "potent", "non-trav"]
            row = [m["miou"], m["iou_occ"], *m["iou"][1:]]
        else:
            s = d["scores"]
            head = ["mIoU", "Acc", "Brier", "ECE", "unseen", "err AP", "err AUROC", "haz AP", "haz AUROC", "haz FPR95"]
            best = max((s[n] for n in SIGNALS if n in s), key=lambda r: r["auroc"], default={})
            row = [d["miou"], d["acc"], s["brier"], s.get("ece"), s["unobserved"], best.get("ap"), best.get("auroc"),
                   *(s.get("hazard", {}).get(k) for k in ("ap", "auroc", "fpr95"))]
        if i == 0:
            print(f"{'':<22}" + "".join(f"{h:>10}" for h in head))
        print(f"{name:<22}" + "".join(f"{'-':>10}" if v is None else f"{100 * v:10.1f}" for v in row))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=path.json, or merged result files with --table")
    ap.add_argument("--table", action="store_true", help="print one line per merged result file")
    ap.add_argument("--average", action="store_true", help="average the scores of the folds, as E2-BKI does")
    ap.add_argument("--config", default=None, help="take the scored classes from benchmark.miou_classes of this file")
    ap.add_argument("--observed-only", dest="count_unobserved", action="store_false",
                    help="leave out reference points without an answer, which count as misses otherwise")
    ap.add_argument("--miou-classes", default=None,
                    help="comma-separated class ids of the mean (default: every class of the reference)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.table:
        print_table(a.runs)
        return 0
    if a.config and not a.miou_classes:
        import yaml
        with open(a.config) as fh:
            a.miou_classes = ",".join(str(c) for c in yaml.safe_load(fh)["benchmark"]["miou_classes"])

    folds, docs = {}, []
    for spec in a.runs:
        name, _, path = spec.rpartition("=")
        doc, names, conf, unobs = load(path)
        folds[name or path] = (conf, unobs)
        docs.append(doc)
    total = sum(c for c, _ in folds.values()), sum(u for _, u in folds.values())
    C = len(total[1])
    names = names or [f"c{i}" for i in range(C)]
    keep = [int(x) for x in a.miou_classes.split(",")] if a.miou_classes else \
        [c for c in range(C) if total[0][c].sum() + total[1][c] > 0]

    def score(conf, unobs, runs):
        iou, acc, support = iou_from(conf, unobs, a.count_unobserved)
        iou = np.where(support > 0, iou, np.nan)              # a class without reference points has no score
        return dict(iou=iou, miou=float(np.nanmean(iou[keep])), acc=float(acc), scores=pooled_scores(runs, conf, unobs))

    per_fold = {n: score(*c, [d]) for (n, c), d in zip(folds.items(), docs)}
    pooled = score(*total, docs)
    result = pooled
    if a.average:
        rows = list(per_fold.values())
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # a class that no fold contains stays NaN
            iou = np.nanmean([r["iou"] for r in rows], 0)
        result = dict(iou=iou, miou=float(np.nanmean(iou[keep])), acc=float(np.mean([r["acc"] for r in rows])),
                      scores=mean_scores([r["scores"] for r in rows]))

    rule = "average" if a.average else "pooled"
    rows = {**per_fold, **({"average": result} if a.average else {}), "pooled": pooled}
    width = max(map(len, rows)) + 1
    print(f"scores of the {rule} rule; a reference point without an answer counts as a miss: {a.count_unobserved}")
    print(f"{'':<{width}} " + " ".join(f"{names[c][:7]:>7}" for c in keep) + f" {'mIoU':>7} {'Acc':>7}")
    for n, r in rows.items():
        print(f"{n:<{width}} " + " ".join("    n/a" if np.isnan(r["iou"][c]) else f"{100 * r['iou'][c]:7.1f}" for c in keep)
              + f" {100 * r['miou']:7.1f} {100 * r['acc']:7.1f}")
    s = result["scores"]
    print(f"\nBrier score of 1 - u {100 * s['brier']:.1f}, of the label probability {100 * s['brier_maxprob']:.1f}, "
          f"without an answer {100 * s['unobserved']:.2f} %" + (f", ECE {100 * s['ece']:.1f}" if "ece" in s else ""))
    if "total" in s:
        print(f"finding wrong labels (error rate {100 * s['error_rate']:.1f} %), AP / AUROC: "
              + ", ".join(f"{n} {100 * s[n]['ap']:.1f} / {100 * s[n]['auroc']:.1f}" for n in (*SIGNALS, *SOURCES) if n in s))
        h = s["hazard"]
        print(f"finding hazards (rate {100 * h['rate']:.1f} %): AP {100 * h['ap']:.1f}, AUROC {100 * h['auroc']:.1f}, "
              f"FPR95 {100 * h['fpr95']:.1f}")

    if a.json:
        def plain(r):
            return dict(r, iou=[None if np.isnan(v) else float(v) for v in r["iou"]])
        with open(a.json, "w") as fh:
            json.dump(dict(rule=rule, class_names=names, protocol_classes=keep, count_unobserved=a.count_unobserved,
                           **plain(result), pooled=plain(pooled), per_fold={n: plain(r) for n, r in per_fold.items()}), fh, indent=1)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
