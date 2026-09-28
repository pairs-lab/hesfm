#!/usr/bin/env python3
"""Score the 2D front-end stored in a set of .hbf benchmark frames.

Each frame holds the per-point Dirichlet the segmentation network produced at
the projected pixel together with the LiDAR ground-truth label, so the network
can be scored directly -- before any kernel inference.

READ THIS BEFORE QUOTING A NUMBER AS A "CEILING".
-------------------------------------------------
The obvious score, argmax-per-projected-point over every annotated frame
(`--mode per-point`), is **not** an upper bound on the map, because it is
measured on a different query set. Every one of its queries is a point the
front-end predicted at, so it is observed by construction. The benchmark
instead queries the 0.05 m label-consistent voxels of the *whole* sequence
while inserting only every K-th frame, and counts an unobserved query as a
miss. Replaying the same front-end into that query set (`--mode query-matched`)
covers about 30 % of it and scores roughly a third of the per-point mIoU.

The number a Bayesian kernel map actually has to beat is `--mode voxel-control`:
the inserted frames' argmax labels majority-voted into voxels of the map's own
resolution, read off the voxel containing each query. That is plain
accumulation with no kernel, no inference and no extrapolation -- if the map
does not beat it, the kernel is not paying for itself.

Measured on RELLIS-3D seq 00004 (Ouster, last.pth frames, stride 5):
    per-point      --          mIoU 0.385  Acc 0.816
    query-matched  30.3 % obs  mIoU 0.131  Acc 0.245
    voxel-control  88.7 % obs  mIoU 0.326  Acc 0.717
    HESFM map      98.6 % obs  mIoU 0.320  Acc 0.775

Usage:
    frontend_ceiling.py <frames_dir> [more_frames_dirs ...]
                        [--mode all|per-point|query-matched|voxel-control]
                        [--input-stride K] [--query-voxel M] [--map-voxel M]
                        [--json OUT]

mIoU is reported under both benchmark conventions:
  * present   -- average over the classes that appear in this frame set
  * protocol  -- average over the six classes RELLIS-3D contains, an absent
                 dataset class counting 0 (E2-BKI's Table II denominator;
                 `unpaved` is dashed)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

try:                                    # run as a script from scripts/benchmark/
    from frame_format import read_frame as _read_hbf
except ImportError:                     # or as part of the package
    from .frame_format import read_frame as _read_hbf

OFFROAD7 = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
RELLIS6 = [0, 1, 2, 4, 5, 6]          # dataset classes; index 3 (`unpaved`) is dashed
IGNORE = 255


def read_frame(path: str):
    """Return (xyz [N,3] float32, alpha [N,C] float32, gt [N] uint8, C).

    Delegates to frame_format.read_frame so the .hbf layout lives in exactly
    one place and this tool inherits its magic/size validation.
    """
    f = _read_hbf(path)
    return f["xyz"], f["alpha"], f["gt"], f["c"]


class Tally:
    """Confusion accumulator shared by all three modes."""

    def __init__(self, n_classes: int):
        self.c = n_classes
        self.inter = np.zeros(n_classes, np.int64)
        self.union = np.zeros(n_classes, np.int64)
        self.gt_count = np.zeros(n_classes, np.int64)
        self.correct = 0
        self.total = 0
        self.unobserved = 0

    def add(self, pred: np.ndarray, gt: np.ndarray) -> None:
        """pred == -1 marks a query no evidence reached (counted as an error)."""
        self.unobserved += int((pred < 0).sum())
        self.correct += int((pred == gt).sum())
        self.total += int(gt.size)
        for k in range(self.c):
            p, g = pred == k, gt == k
            self.inter[k] += int((p & g).sum())
            self.union[k] += int((p | g).sum())
            self.gt_count[k] += int(g.sum())

    def result(self, names) -> dict:
        iou = [float(self.inter[k]) / self.union[k] if self.union[k] else None
               for k in range(self.c)]
        present = [iou[k] for k in range(self.c)
                   if self.gt_count[k] > 0 and iou[k] is not None]
        proto = [(iou[k] if iou[k] is not None else 0.0)
                 for k in RELLIS6 if k < self.c]
        return dict(
            n_queries=self.total,
            obs_pct=100.0 * (self.total - self.unobserved) / self.total if self.total else float("nan"),
            acc=self.correct / self.total if self.total else float("nan"),
            miou_present=sum(present) / len(present) if present else float("nan"),
            miou_protocol=sum(proto) / len(proto) if proto else float("nan"),
            missing=[names[k] for k in RELLIS6 if k < self.c and self.gt_count[k] == 0],
            iou=iou,
            # Raw sufficient statistics, so several folds can be POOLED into one
            # per-class IoU (sum inter, sum union, divide once) instead of
            # averaging per-fold mIoUs. That is the E2-BKI Table II convention and
            # the only correct treatment of a class with no ground truth in a
            # given sequence -- see scripts/benchmark/pool_folds.py and
            # paper/results/protocol_rellis.md section 5.
            inter=[int(v) for v in self.inter],
            union=[int(v) for v in self.union],
            gt_count=[int(v) for v in self.gt_count],
            correct=int(self.correct),
            total=int(self.total),
        )


def score(frames_dir: str, modes, stride: int, qvox: float, mvox: float) -> dict:
    with open(os.path.join(frames_dir, "index.json")) as fh:
        index = json.load(fh)
    n_classes = int(index["num_classes"])
    names = index.get("class_names") or OFFROAD7[:n_classes]
    frames = index["frames"]
    inserted = set(range(0, len(frames), max(stride, 1)))

    t_all = Tally(n_classes)          # per-point, every frame
    t_ins = Tally(n_classes)          # per-point, inserted frames only
    need_vox = ("query-matched" in modes) or ("voxel-control" in modes)

    qgt: dict = {}
    qmixed: set = set()
    qpred: dict = {}
    votes: dict = defaultdict(lambda: np.zeros(n_classes, np.int32))
    scale = int(round(mvox / qvox)) if need_vox else 1

    for i, frame in enumerate(frames):
        xyz, alpha, gt, _ = read_frame(os.path.join(frames_dir, frame["file"]))
        pred = alpha.argmax(1).astype(np.int64)
        keep = (gt != IGNORE) & (gt < n_classes) & np.isfinite(xyz).all(1)
        q, p, g = xyz[keep], pred[keep], gt[keep].astype(np.int64)

        t_all.add(p, g)
        if i in inserted:
            t_ins.add(p, g)
        if not need_vox:
            continue

        qk = np.floor(q / qvox).astype(np.int64)
        for kk, gg in zip(map(tuple, qk), g):
            prev = qgt.get(kk)
            if prev is None:
                qgt[kk] = int(gg)
            elif prev != gg:
                qmixed.add(kk)
        if i in inserted:
            for kk, pp in zip(map(tuple, qk), p):
                qpred.setdefault(kk, int(pp))
            mk = np.floor(q / mvox).astype(np.int64)
            for kk, pp in zip(map(tuple, mk), p):
                votes[kk][pp] += 1

    out = {
        "frames_dir": frames_dir,
        "checkpoint": index.get("checkpoint", "unspecified"),
        "lidar": index.get("lidar", "?"),
        "sequence": index.get("sequence", "?"),
        "n_frames": len(frames),
        "n_inserted": len(inserted),
        "input_stride": stride,
        "names": names,
        "modes": {},
    }
    if "per-point" in modes:
        out["modes"]["per-point"] = t_all.result(names)
        out["modes"]["per-point-inserted"] = t_ins.result(names)

    if need_vox:
        consistent = [(kk, gg) for kk, gg in qgt.items() if kk not in qmixed]
        gt_arr = np.array([gg for _, gg in consistent], np.int64)
        if "query-matched" in modes:
            pr = np.array([qpred.get(kk, -1) for kk, _ in consistent], np.int64)
            t = Tally(n_classes); t.add(pr, gt_arr)
            out["modes"]["query-matched"] = t.result(names)
        if "voxel-control" in modes:
            lab = {k: int(v.argmax()) for k, v in votes.items()}
            pr = np.array([lab.get((kk[0] // scale, kk[1] // scale, kk[2] // scale), -1)
                           for kk, _ in consistent], np.int64)
            t = Tally(n_classes); t.add(pr, gt_arr)
            r = t.result(names); r["n_map_voxels"] = len(lab); r["map_voxel_m"] = mvox
            out["modes"]["voxel-control"] = r
        out["n_query_voxels"] = len(consistent)
        out["n_query_voxels_mixed"] = len(qmixed)
        out["query_voxel_m"] = qvox
    return out


ORDER = ["per-point", "per-point-inserted", "query-matched", "voxel-control"]

MODE_LABEL = {
    "per-point": "2D front-end, per projected point (all frames)",
    "per-point-inserted": "2D front-end, per projected point (inserted frames)",
    "query-matched": "2D front-end replayed into the query set",
    "voxel-control": "no-kernel voxel-majority map",
}


def fold_label(r) -> str:
    """`frames_00003_os1_last3` -> `fold3`; anything else keeps its basename."""
    base = os.path.basename(r["frames_dir"].rstrip("/"))
    seq = str(r.get("sequence", ""))
    if seq.isdigit():
        return f"fold{int(seq)}"
    return base


def tex_escape(v) -> str:
    return str(v).replace("\\", "/").replace("_", "\\_").replace("%", "\\%")


def write_appendix(results, out_dir: str, prefix: str, percent: bool,
                   caption, label) -> None:
    """CSV + booktabs LaTeX, same contract as summarize_benchmark.py.

    One row per (frames set, mode), plus an unweighted MEAN row per mode --
    the five-fold average E2-BKI Table II reports. These are reference
    numbers, not HESFM runs; they belong beside the mapping table so the
    mapping numbers can be read against something.
    """
    import csv as _csv

    os.makedirs(out_dir, exist_ok=True)
    names = results[0]["names"]
    rows = []
    for r in results:
        for m in ORDER:
            v = r["modes"].get(m)
            if v is None:
                continue
            row = {
                "reference": MODE_LABEL.get(m, m), "mode": m,
                "fold": fold_label(r),
                "sequence": r["sequence"], "lidar": r["lidar"],
                "checkpoint": r["checkpoint"],
                "n_frames": r["n_frames"], "n_inserted": r["n_inserted"],
                "input_stride": r["input_stride"],
                "n_queries": v["n_queries"],
                "obs_pct": float("nan") if m.startswith("per-point") else v["obs_pct"],
                "miou_protocol": v["miou_protocol"], "miou_present": v["miou_present"],
                "acc": v["acc"],
            }
            for i, cn in enumerate(names):
                row[f"iou_{cn}"] = v["iou"][i] if v["iou"][i] is not None else float("nan")
            rows.append(row)

    means = []
    for m in ORDER:
        grp = [r for r in rows if r["mode"] == m]
        if len(grp) < 2:
            continue
        mr = {"reference": MODE_LABEL.get(m, m), "mode": m, "fold": "MEAN",
              "sequence": "5-fold", "lidar": grp[0]["lidar"],
              "checkpoint": grp[0]["checkpoint"],
              "n_frames": sum(g["n_frames"] for g in grp),
              "n_inserted": sum(g["n_inserted"] for g in grp),
              "input_stride": grp[0]["input_stride"],
              "n_queries": sum(g["n_queries"] for g in grp)}
        for c in ["obs_pct", "miou_protocol", "miou_present", "acc"] + \
                 [f"iou_{cn}" for cn in names]:
            vals = [g[c] for g in grp
                    if isinstance(g.get(c), float) and not np.isnan(g[c])]
            mr[c] = sum(vals) / len(vals) if vals else float("nan")
        means.append(mr)
    rows += means

    csv_path = os.path.join(out_dir, f"results_{prefix}.csv")
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and np.isnan(v) else v)
                        for k, v in r.items()})

    def f(v, pc=percent):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "--"
        return f"{100.0 * v:.1f}" if pc else f"{v:.3f}"

    cap = caption or (
        "Reference points for the RELLIS-3D mapping tables, five-fold "
        "hold-one-sequence-out, Ouster scans, \\texttt{last.pth} front-end. "
        "\\emph{Per projected point} scores the 2D network at the returns it "
        "predicted at, so every query is observed by construction and the "
        "figure is \\emph{not} an upper bound on a map evaluated over the whole "
        "sequence. \\emph{Replayed into the query set} is the same network "
        "scored at the benchmark's own queries using only the inserted frames. "
        "\\emph{No-kernel voxel-majority map} accumulates those frames' labels "
        "into voxels of the map resolution and reads each query off the "
        "containing voxel; it is the baseline Bayesian kernel inference has to "
        "beat. Obs\\% is the fraction of queries the reference observes.")
    lab = label or f"tab:{prefix}"
    head = " & ".join(c.replace("_", "\\_") for c in names)
    unit = " (\\%)" if percent else ""
    lines = [
        "% Auto-generated by scripts/benchmark/frontend_ceiling.py -- do not edit.",
        "\\begin{table*}[t]",
        f"\\caption{{{cap}}}",
        f"\\label{{{lab}}}",
        "\\centering\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{ll" + "c" * len(names) + "ccc}",
        "\\toprule",
        f"Reference & Fold & {head} & mIoU$\\uparrow${unit} & Acc$\\uparrow${unit} & Obs\\% \\\\",
        "\\midrule",
    ]
    for m in ORDER:
        grp = [r for r in rows if r["mode"] == m]
        if not grp:
            continue
        for j, r in enumerate(grp):
            first = MODE_LABEL.get(m, m) if j == 0 else ""
            cells = [f(r[f"iou_{cn}"]) for cn in names]
            cells += [f(r["miou_protocol"]), f(r["acc"]),
                      "--" if np.isnan(r["obs_pct"]) else f"{r['obs_pct']:.1f}"]
            name = ("\\textbf{MEAN}" if r["fold"] == "MEAN" else tex_escape(r["fold"]))
            lines.append(f"{tex_escape(first)} & {name} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table*}", ""]
    tex_path = os.path.join(out_dir, f"table_{prefix}.tex")
    with open(tex_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"  csv: {csv_path}")
    print(f"  tex: {tex_path}")




def main(argv) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dirs", nargs="*",
                    help="one or more <frames>/ directories (omit with --from-json)")
    ap.add_argument("--mode", default="all",
                    choices=["all", "per-point", "query-matched", "voxel-control"])
    ap.add_argument("--input-stride", type=int, default=5,
                    help="must match the benchmark's --input-stride (default 5)")
    ap.add_argument("--query-voxel", type=float, default=0.05,
                    help="must match benchmark.query_voxel (default 0.05 m)")
    ap.add_argument("--map-voxel", type=float, default=0.20,
                    help="must match map.resolution (default 0.20 m)")
    ap.add_argument("--json", default=None, help="also write the full result as JSON")
    ap.add_argument("--from-json", default=None,
                    help="reuse a previous --json instead of rescanning the frames "
                         "(only --out/--prefix/--caption/--label/--percent then apply)")
    ap.add_argument("--out", default=None,
                    help="directory for results_<prefix>.csv / table_<prefix>.tex "
                         "(paper/results/ of this package)")
    ap.add_argument("--prefix", default="frontend_reference")
    ap.add_argument("--caption", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--percent", action="store_true",
                    help="IoU/mIoU/Acc in percent in the LaTeX table")
    args = ap.parse_args(argv[1:])
    if not args.frames_dirs and not args.from_json:
        ap.error("give at least one frames directory, or --from-json")

    modes = (["per-point", "query-matched", "voxel-control"]
             if args.mode == "all" else [args.mode])
    if args.from_json:
        with open(args.from_json) as fh:
            results = json.load(fh)
        print(f"reusing {args.from_json} ({len(results)} frame sets); frames not rescanned")
    else:
        results = [score(d, modes, args.input_stride, args.query_voxel, args.map_voxel)
                   for d in args.frames_dirs]

    for r in results:
        base = os.path.basename(r["frames_dir"].rstrip("/"))
        print(f"\n{base}  seq {r['sequence']} {r['lidar']}  "
              f"{r['n_frames']} frames, {r['n_inserted']} inserted (stride {r['input_stride']})  "
              f"ckpt {r['checkpoint']}")
        print(f"  {'mode':<20} {'queries':>10} {'obs%':>6} {'mIoU_prot':>9} "
              f"{'mIoU_pres':>9} {'Acc':>7}")
        for m in ORDER:
            v = r["modes"].get(m)
            if v is None:
                continue
            obs = "  --  " if m.startswith("per-point") else f"{v['obs_pct']:6.1f}"
            print(f"  {m:<20} {v['n_queries']:>10} {obs} {v['miou_protocol']*100:9.1f} "
                  f"{v['miou_present']*100:9.1f} {v['acc']*100:7.1f}")
        print("    " + " ".join(f"{n[:6]:>7}" for n in r["names"]))
        for m in ORDER:
            v = r["modes"].get(m)
            if v is None:
                continue
            cells = ["    n/a" if x is None else f"{x*100:7.1f}" for x in v["iou"]]
            print("    " + " ".join(cells) + f"   <- {m}")
            if v["missing"]:
                print(f"      absent from this window, scored 0 in mIoU_prot: "
                      f"{', '.join(v['missing'])}")

    print("\nper-point is NOT a ceiling: its queries are the points the network")
    print("predicted at, so they are observed by construction. Compare the map")
    print("against voxel-control -- plain accumulation at the map resolution.")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"json: {args.json}")

    if args.out:
        write_appendix(results, args.out, args.prefix, args.percent,
                       args.caption, args.label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
