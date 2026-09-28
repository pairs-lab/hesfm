#!/usr/bin/env python3
"""
Turn one or more `hesfm_benchmark` result JSONs into paper-appendix artifacts
(companion of scripts/tools/results_to_appendix.py, which handles the
segmentation training logs).

Writes, into --out (default paper/results/ of this package):

    results_<prefix>.csv   one row per run (aggregate) [+ one per bin with --per-bin]
    table_<prefix>.tex     booktabs LaTeX table: per-class IoU in the off-road
                           order, mIoU, Acc, ECE, AUPRC (vacuity)

Usage:
    python3 summarize_benchmark.py full=results/full.json avg=results/averaging.json \
        --prefix rellis04_ablation --out paper/results

A bare path is accepted too (the run name is then the file stem). --convention
selects which metric block is tabulated: 'primary' (what the runner was told
with --eval-ignore-unobserved), 'observed' or 'all'.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from typing import Any, Dict, List, Optional

OFFROAD7 = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUT = os.path.normpath(os.path.join(_HERE, "..", "..", "paper", "results"))


def _f(v: Any) -> float:
    return float("nan") if v is None else float(v)


def load_run(spec: str) -> Dict[str, Any]:
    if "=" in spec and not os.path.exists(spec):
        name, path = spec.split("=", 1)
    else:
        name, path = os.path.splitext(os.path.basename(spec))[0], spec
    with open(path) as fh:
        data = json.load(fh)
    return {"name": name, "path": path, "data": data}


def pick_block(node: Dict[str, Any], convention: str) -> Optional[Dict[str, Any]]:
    key = {"primary": "metrics", "observed": "metrics_observed", "all": "metrics_all"}[convention]
    return node.get(key)


def row_from(run: Dict[str, Any], node: Dict[str, Any], block: Dict[str, Any],
             bin_label: str, class_names: List[str]) -> Dict[str, Any]:
    d = run["data"]
    idx = d.get("frames_index") or {}
    row = {
        "run": run["name"], "bin": bin_label,
        "sequence": d.get("sequence", ""), "lidar": d.get("lidar", ""),
        "checkpoint": d.get("checkpoint", ""),
        "checkpoint_kind": idx.get("checkpoint_kind", ""),
        "checkpoint_sha256": str(idx.get("checkpoint_sha256", ""))[:12],
        "checkpoint_epoch": idx.get("checkpoint_epoch", ""),
        "checkpoint_val_miou": _f(idx.get("checkpoint_val_miou")) if idx.get("checkpoint_val_miou") is not None else "",
        "gt_source": d.get("gt_source", ""),
        "inference_scale": idx.get("scale", ""),
        "frames": node.get("frames", ""),
        "miou": _f(block.get("miou")), "miou6": _f(block.get("miou_excl_unpaved")),
        "miou_protocol": _f(block.get("miou_protocol")),
        "miou_protocol_complete": bool(block.get("miou_protocol_complete", False)),
        "miou_classes_averaged": block.get("n_classes_averaged", ""),
        "acc": _f(block.get("acc")), "ece": _f(block.get("ece")),
        "auprc_vacuity": _f(block.get("auprc_vacuity")),
        "auprc_conflict": _f(block.get("auprc_conflict")),
        "misclass_rate": _f(block.get("misclass_rate")),
        "n_points": block.get("n_points", ""), "n_observed": block.get("n_observed", ""),
        "n_unobserved": block.get("n_unobserved", ""),
        "ms_per_frame": _f(node.get("process_ms_mean")),
        "ms_max": _f(node.get("process_ms_max")),
        "primitives_per_frame": _f(node.get("primitives_per_frame")),
        "cells": node.get("cells", ""),
    }
    for i, cn in enumerate(class_names):
        iou = block.get("iou", [])
        row[f"iou_{cn}"] = _f(iou[i]) if i < len(iou) else float("nan")
    return row


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()})


def _fmt(v: float, percent: bool, best: bool) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = f"{100.0 * v:.1f}" if percent else f"{v:.3f}"
    return f"\\textbf{{{s}}}" if best else s


def _tex(v: Any) -> str:
    return str(v).replace("_", "\\_")


def mean_row(rows: List[Dict[str, Any]], class_names: List[str],
             name: str = "MEAN") -> Optional[Dict[str, Any]]:
    """Unweighted mean over the runs, i.e. E2-BKI Table II's 5-fold average.

    Only runs whose query set contains every protocol class are averaged: a
    partial run's mIoU has a different denominator, so folding it in would
    silently change what the mean means. Returns None if fewer than two runs
    qualify. `is_mean` marks the row so the LaTeX writer neither bolds it nor
    lets it win a column.
    """
    usable = [r for r in rows if r.get("miou_protocol_complete", True)]
    if len(usable) < 2:
        return None
    cols = [f"iou_{c}" for c in class_names] + [
        "miou", "miou6", "miou_protocol", "acc", "ece", "auprc_vacuity",
        "auprc_conflict", "misclass_rate", "ms_per_frame", "ms_max",
        "primitives_per_frame",
    ]
    out: Dict[str, Any] = {"run": name, "bin": "all", "is_mean": True,
                           "miou_protocol_complete": True,
                           "n_runs_averaged": len(usable)}
    for c in cols:
        vals = [r[c] for r in usable
                if isinstance(r.get(c), float) and not math.isnan(r[c])]
        out[c] = sum(vals) / len(vals) if vals else float("nan")
    for c in ("sequence", "lidar", "checkpoint", "checkpoint_kind", "gt_source"):
        vals = sorted({str(r.get(c, "")) for r in usable if r.get(c, "") != ""})
        out[c] = vals[0] if len(vals) == 1 else ",".join(vals)
    # Counts are totalled, not averaged: "how many queries did the five folds
    # cover" is the meaningful quantity, and a mean of them would be read as a
    # per-fold figure.
    for c in ("frames", "cells", "n_points", "n_observed", "n_unobserved"):
        out[c] = sum(int(r[c]) for r in usable if str(r.get(c, "")).isdigit())
    return out


def derive_caption(runs: List[Dict[str, Any]], convention: str) -> str:
    """Caption that describes THIS run instead of asserting RELLIS-3D defaults."""
    d = runs[0]["data"]
    p = d.get("protocol") or {}
    idx = d.get("frames_index") or {}
    seq = d.get("sequence") or "unknown sequence"
    lidar = d.get("lidar") or "unknown lidar"
    dataset = "RELLIS-3D" if str(seq).isdigit() else str(seq)
    ckpt = d.get("checkpoint") or "unknown checkpoint"
    kind = idx.get("checkpoint_kind")
    bits = []
    if p.get("reset_map_per_bin"):
        bits.append(f"{p.get('bin_size', '?')}-frame maps")
    else:
        bits.append(f"one map per sequence, inserted in {p.get('bin_size', '?')}-frame bins")
    if p.get("input_stride"):
        bits.append(f"every {p['input_stride']}th frame inserted")
    qv = p.get("query_voxel")
    if qv:
        bits.append(f"queries = {'label-consistent ' if p.get('query_consistent_only') else ''}"
                    f"{qv:g} m voxels")
    else:
        bits.append("queries = raw labelled points")
    bits.append("unobserved queries skipped" if p.get("eval_ignore_unobserved")
                else "an unobserved query counts as a miss")
    bits.append(f"GT = {d.get('gt_source', 'unspecified')}")
    bits.append(f"front-end {ckpt}" + (f" ({kind})" if kind else ""))
    partial = [r for r in runs
               if not ((pick_block(r["data"].get("aggregate", {}), convention) or {})
                       .get("miou_protocol_complete", True))]
    tail = ("" if not partial else
            " Runs marked $\\dagger$ do not contain every protocol class in their query set, "
            "so their mIoU is not comparable to published full-sequence numbers.")
    return (f"HESFM semantic mapping on {dataset} {seq} ({lidar}): per-class IoU, mIoU, Acc, "
            f"ECE of the cell confidence and AUPRC of misclassification detection with vacuity "
            f"as the score. Protocol: " + "; ".join(bits) + "." + tail)


def derive_label(prefix: str) -> str:
    slug = "".join(c if (c.isalnum() or c in "_-") else "_" for c in prefix)
    return f"tab:benchmark_{slug}"


def write_table(rows: List[Dict[str, Any]], path: str, class_names: List[str],
                percent: bool, caption: str, label: str, convention: str) -> None:
    iou_cols = [f"iou_{c}" for c in class_names]
    metric_cols = iou_cols + ["miou", "acc", "ece", "auprc_vacuity"]
    higher_better = {c: (c != "ece") for c in metric_cols}

    # Best value per column (ignoring NaN) for bolding; only when >1 run, and
    # never taken from a run whose query set is missing a protocol class -- its
    # mIoU/Acc are computed over a different denominator, so bolding it would
    # advertise an artefact as the winner.
    comparable = [r for r in rows if r.get("miou_protocol_complete", True)
                  and not r.get("is_mean")]
    bold_rows = comparable or [r for r in rows if not r.get("is_mean")] or rows
    best: Dict[str, Optional[float]] = {}
    for c in metric_cols:
        vals = [r[c] for r in bold_rows if not math.isnan(r[c])]
        if len(vals) > 1:
            best[c] = max(vals) if higher_better[c] else min(vals)
        else:
            best[c] = None

    head_cls = " & ".join(c.replace("_", "\\_") for c in class_names)
    unit = " (\\%)" if percent else ""
    lines = [
        "% Auto-generated by scripts/benchmark/summarize_benchmark.py -- do not edit.",
        f"% convention: {convention}; ECE and AUPRC are always over observed points.",
        "% mIoU column = mean over the classes PRESENT in the evaluated ground truth; "
        "the fixed-denominator protocol mean is the miou_protocol column of the CSV.",
        "\\begin{table*}[t]",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{l" + "c" * len(class_names) + "cccc}",
        "\\toprule",
        f"Run & {head_cls} & mIoU$\\uparrow${unit} & Acc$\\uparrow${unit} & ECE$\\downarrow$ & AUPRC$\\uparrow$ \\\\",
        "\\midrule",
    ]
    for r in rows:
        if r.get("is_mean"):
            continue
        cells = []
        bold_ok = r.get("miou_protocol_complete", True) or not comparable
        for c in iou_cols + ["miou", "acc"]:
            cells.append(_fmt(r[c], percent, bold_ok and best[c] is not None and r[c] == best[c]))
        for c in ["ece", "auprc_vacuity"]:
            cells.append(_fmt(r[c], False, bold_ok and best[c] is not None and r[c] == best[c]))
        name = _tex(r["run"]) + ("" if r.get("miou_protocol_complete", True) else "$\\dagger$")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    for r in rows:
        if not r.get("is_mean"):
            continue
        lines.append("\\midrule")
        cells = [_fmt(r[c], percent, False) for c in iou_cols + ["miou", "acc"]]
        cells += [_fmt(r[c], False, False) for c in ["ece", "auprc_vacuity"]]
        lines.append(f"\\textbf{{{_tex(r['run'])}}} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="name=path.json (or bare path)")
    ap.add_argument("--out", default=_DEFAULT_OUT)
    ap.add_argument("--prefix", default="benchmark")
    ap.add_argument("--convention", choices=["primary", "observed", "all"], default="primary")
    ap.add_argument("--per-bin", action="store_true", help="also emit one CSV row per bin")
    ap.add_argument("--mean-row", action="store_true",
                    help="append an unweighted MEAN row over the runs (E2-BKI Table II's "
                         "5-fold average); partial runs are excluded from it")
    ap.add_argument("--percent", action="store_true", help="IoU/mIoU/Acc in percent in the LaTeX table")
    ap.add_argument("--caption", default=None,
                    help="LaTeX caption (default: derived from the run's protocol block)")
    ap.add_argument("--label", default=None,
                    help="LaTeX label (default: tab:benchmark_<prefix>, unique per table file)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    runs = [load_run(s) for s in args.runs]
    class_names = runs[0]["data"].get("class_names") or OFFROAD7

    agg_rows, all_rows = [], []
    for run in runs:
        d = run["data"]
        node = d["aggregate"]
        row = row_from(run, node, pick_block(node, args.convention), "all", class_names)
        agg_rows.append(row)
        all_rows.append(row)
        if args.per_bin:
            for b in d.get("bins", []):
                block = pick_block(b, args.convention)
                if block is None:   # accumulate mode: bins carry timing only
                    continue
                all_rows.append(row_from(run, b, block, str(b["bin"]), class_names))
        flag = "" if row["miou_protocol_complete"] else "  [PARTIAL: a protocol class is absent " \
                                                          "from the query set, not comparable]"
        print(f"[run] {run['name']}: bins={node.get('bins')} frames={node.get('frames')} "
              f"mIoU(present over {row['miou_classes_averaged']}) {row['miou']:.4f} "
              f"mIoU(protocol) {row['miou_protocol']:.4f} Acc {row['acc']:.4f} "
              f"ECE {row['ece']:.4f} AUPRC {row['auprc_vacuity']:.4f} "
              f"({row['ms_per_frame']:.1f} ms/frame){flag}")

    if args.mean_row:
        mr = mean_row(agg_rows, class_names)
        if mr is None:
            print("[warn] --mean-row needs at least two complete runs; no MEAN row written")
        else:
            agg_rows.append(mr)
            all_rows.append(mr)
            print(f"[MEAN over {mr['n_runs_averaged']} runs] "
                  f"mIoU(present) {mr['miou']:.4f} mIoU(protocol) {mr['miou_protocol']:.4f} "
                  f"Acc {mr['acc']:.4f} ECE {mr['ece']:.4f} "
                  f"AUPRC {mr['auprc_vacuity']:.4f} ({mr['ms_per_frame']:.1f} ms/frame)")

    caption = args.caption or derive_caption(runs, args.convention)
    label = args.label or derive_label(args.prefix)
    csv_path = os.path.join(args.out, f"results_{args.prefix}.csv")
    tex_path = os.path.join(args.out, f"table_{args.prefix}.tex")
    write_csv(all_rows, csv_path)
    write_table(agg_rows, tex_path, class_names, args.percent, caption, label, args.convention)
    print(f"  csv: {csv_path}")
    print(f"  tex: {tex_path}")


if __name__ == "__main__":
    main()
