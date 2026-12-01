#!/usr/bin/env python3
"""Robustness to input sparsity: HESFM vs the no-kernel control, mirroring E2-BKI Fig. 6(a).

What this plots
---------------
Three panels side by side, all against *mapping data availability* on a log x
axis (ticks 5, 10, 25, 50, 100 %):

    Acc (all queries)  |  mIoU  |  Brier score

Availability is 100 / S for input stride S ("every S-th frame is inserted"), so
S = 1, 2, 4, 5, 10, 20  ->  100, 50, 25, 20, 10, 5 %. E2-BKI's primary setting is
every fifth frame = 20 % (paper/results/protocol_rellis.md section 1), which is
marked with a dashed rule.

Inputs (a partially finished sweep is fine -- only the strides present are drawn)
--------------------------------------------------------------------------------
    <figs>/sweep_s{S}_f{K}.json   HESFM, one hesfm_benchmark result per fold
    <figs>/ctl_s{S}_f{K}.json     no-kernel voxel-majority control, from
                                  scripts/benchmark/frontend_ceiling.py
                                  (a control file may hold several folds in one
                                  JSON list; every record in it is used)

POOLING -- the one thing that must not be got wrong
---------------------------------------------------
Folds are pooled by summing sufficient statistics and dividing once, NEVER by
averaging per-fold mIoUs. On RELLIS-3D the two differ by about 5 points, because
a class can have zero ground truth in a sequence and its per-fold IoU is then a
meaningless 0 (protocol_rellis.md section 5; scripts/benchmark/pool_folds.py).

  * HESFM: this script imports `pool_folds.load` and `pool_folds.iou_from` and
    uses them unchanged -- sum `aggregate.metrics.confusion` and
    `unobserved_gt` over folds, then compute IoU/Acc once. No reimplementation.
  * Control: `frontend_ceiling.py` does NOT emit a confusion matrix, so
    pool_folds cannot read it. It emits the sufficient statistics that matter
    (`inter`, `union`, `gt_count`, `correct`, `total`), and those are summed and
    divided once -- the identical estimator, and exactly what
    scripts/benchmark/pool_reference.py does for the same files.
  * Brier: a mean over observed queries, pooled as the n_observed-weighted mean.

CONTROL HAS NO BRIER SCORE. The no-kernel control is a hard voxel majority vote;
it emits no probability and no vacuity, so the Brier panel carries the HESFM line
only and says so in-panel. Acc, mIoU and coverage are fully comparable.

Which Brier. `--brier 1mu` (default) = `metrics.brier_1mu`, mean
(1_correct - (1 - vacuity))^2 over observed queries. That is E2-BKI's BS, whose
confidence is 1 - u (protocol_rellis.md section 5). `--brier maxprob` is HESFM's
own max-softmax variant and is NOT comparable to E2-BKI's published BS.

Usage
-----
    plot_sparsity.py --figs ~/hesfm_benchmark/results/figs \
                     --out  paper/results/sparsity

Writes <out>.pdf, <out>.png and <out>.json (the plotted values plus the exact
source file behind every point, so the figure is auditable).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import OrderedDict

import numpy as np

# ---------------------------------------------------------------- pooling reuse
_HERE = os.path.dirname(os.path.abspath(__file__))
_BENCH = os.path.join(os.path.dirname(_HERE), "benchmark")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
import pool_folds  # noqa: E402  (scripts/benchmark/pool_folds.py -- the pooling authority)

# RELLIS-3D's six scored classes; index 3 (`unpaved`) is absent from the dataset
# and is dashed in E2-BKI Table II.
RELLIS6 = [0, 1, 2, 4, 5, 6]
NAMES7 = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]

# House style (scripts/tools/results_to_appendix.py:31) -- Okabe-Ito, colour-blind safe.
_INK, _MUTED, _GRID = "#333333", "#666666", "#DDDDDD"
C_OURS, C_CTL = "#0072B2", "#D55E00"

PANELS = OrderedDict([
    ("acc",   dict(label="Acc $\\uparrow$ (\\%)",        key="acc",   better="up")),
    ("miou",  dict(label="mIoU $\\uparrow$ (\\%)",       key="miou",  better="up")),
    ("brier", dict(label="Brier score $\\downarrow$ (\\%)", key="brier", better="down")),
    ("cov",   dict(label="observed queries (\\%)",       key="cov",   better="up")),
])


def _warn(msg: str) -> None:
    print(f"  warning: {msg}", file=sys.stderr)


# ------------------------------------------------------------------- discovery
def discover(figs_dir: str, kind: str):
    """kind 'sweep' or 'ctl' -> {stride: [paths]} for whatever is on disk."""
    found: dict = {}
    pats = [f"{kind}_s*_f*.json", f"{kind}_s*.json"]
    seen = set()
    for pat in pats:
        for path in sorted(glob.glob(os.path.join(figs_dir, pat))):
            if path in seen:
                continue
            m = re.match(rf"^{kind}_s(\d+)(?:_f(\d+))?\.json$", os.path.basename(path))
            if not m:
                continue
            seen.add(path)
            found.setdefault(int(m.group(1)), []).append(path)
    return dict(sorted(found.items()))


def kernel_signature(path: str) -> str:
    """A short description of the KERNEL a result was produced with.

    Results accumulate over a project's life and silently go stale. Twice on this
    figure a curve was about to be drawn from runs made before the shipped kernel
    changed: once an override that had become a no-op, once simply old files. Both
    times the stored config_effective was the only thing that showed it. This reads
    that field so a mislabelled curve becomes an error rather than a picture.
    """
    try:
        cfg = json.dumps(json.load(open(path)).get("config_effective", {}))
    except Exception:
        return "unreadable"
    def g(k, d="?"):
        m = re.search(rf'"{k}":\s*("?\w+"?)', cfg)
        return m.group(1).strip('"') if m else d
    gate, iso, fa = g("anisotropy_gate", "absent"), g("force_isotropic"), g("use_fa_gating")
    # AdaptiveKernel::kernelCovariance() reads only use_fa_gating, so that alone sets the
    # kernel's SHAPE. anisotropy_gate and force_isotropic reach only gatedCovariance(),
    # i.e. the covariance the length scale is computed from. Labelling gate=none as
    # "isotropic" described a kernel the map never evaluated.
    shape = "raw-ellipsoid" if fa == "false" else "FA-gated"
    if fa == "false":
        reach = "raw"
    elif iso == "true" or gate == "none":
        reach = "sphere"
    else:
        reach = gate
    return f"{shape} shape, length scale from {reach} (gate={gate}, force_iso={iso}, fa={fa})"


def check_consistent(label: str, paths, expect: str = None) -> str:
    """Every fold of a series must share one kernel, and match `expect` if given."""
    sigs = {kernel_signature(p) for p in paths}
    if len(sigs) > 1:
        raise SystemExit(f"{label}: folds disagree on the kernel: {sorted(sigs)}. "
                         "Re-run the series rather than plotting a mixture.")
    sig = sigs.pop()
    if expect and expect not in sig:
        raise SystemExit(f"{label}: these runs are {sig}, but the series is labelled "
                         f"as {expect!r}. Plotting them would mislabel the figure.")
    return sig


def _miou_from_iou(iou, support, classes):
    """One mIoU rule, applied to BOTH methods so the curves are comparable.

    Average over `classes` that have pooled ground truth; a scored class whose
    union is zero counts 0, a class with no ground truth at all is dropped
    (E2-BKI's dataset-scope dash). Returns (miou, dropped_class_ids).
    """
    vals, dropped = [], []
    for c in classes:
        if c >= len(support) or support[c] <= 0:
            dropped.append(c)
            continue
        v = iou[c]
        vals.append(0.0 if (v is None or not np.isfinite(v)) else float(v))
    return (float(np.mean(vals)) if vals else float("nan")), dropped


# --------------------------------------------------------------------- pooling
def pool_ours(paths, classes, count_unobserved, brier_key):
    """Pool HESFM folds with pool_folds.load / pool_folds.iou_from (unchanged)."""
    tot_conf = tot_unobs = None
    br_num = br_den = 0.0
    n_obs = n_pts = 0
    per_fold, used, gt_src = [], [], set()
    for p in paths:
        try:
            doc, _names, conf, unobs = pool_folds.load(p)
        except (SystemExit, KeyError, ValueError, OSError, json.JSONDecodeError) as e:
            _warn(f"skipping {os.path.basename(p)}: {e}")
            continue
        m = doc["aggregate"]["metrics"]
        if tot_conf is None:
            tot_conf, tot_unobs = np.zeros_like(conf), np.zeros_like(unobs)
        tot_conf += conf
        tot_unobs += unobs
        nob = int(m.get("n_observed", 0))
        if brier_key in m and m[brier_key] is not None and nob:
            br_num += float(m[brier_key]) * nob
            br_den += nob
        n_obs += nob
        n_pts += int(m.get("n_points", 0))
        gt_src.add(doc.get("gt_source", "?"))
        f_iou, f_acc, f_sup = pool_folds.iou_from(conf, unobs, count_unobserved)
        f_miou, _ = _miou_from_iou(f_iou, f_sup, classes)
        # percent, to match the pooled values the band is drawn against
        per_fold.append(dict(path=p, seq=doc.get("sequence", "?"),
                             stride=(doc.get("protocol") or {}).get("input_stride"),
                             miou=100.0 * f_miou, acc=100.0 * float(f_acc)))
        used.append(p)
    if tot_conf is None:
        return None
    iou, acc, sup = pool_folds.iou_from(tot_conf, tot_unobs, count_unobserved)
    miou, dropped = _miou_from_iou(iou, sup, classes)
    return dict(miou=100.0 * miou, acc=100.0 * float(acc),
                brier=(100.0 * br_num / br_den) if br_den else None,
                cov=(100.0 * n_obs / n_pts) if n_pts else None,
                n_folds=len(used), files=used, dropped=dropped,
                per_fold=per_fold, gt_source=sorted(gt_src),
                iou=[None if not np.isfinite(v) else float(v) for v in iou])


def pool_ctl(paths, classes, mode):
    """Pool frontend_ceiling.py records: sum inter/union/correct/total, divide once.

    Same estimator as pool_folds (IoU = inter / (tp+fp+fn)); the control simply
    reports inter and union directly instead of a confusion matrix. Mirrors
    scripts/benchmark/pool_reference.py.
    """
    inter = union = gt = None
    correct = total = 0
    per_fold, used, dirs = [], [], set()
    for p in paths:
        try:
            with open(p) as fh:
                doc = json.load(fh)
        except (ValueError, OSError) as e:
            _warn(f"skipping {os.path.basename(p)}: {e}")
            continue
        recs = doc if isinstance(doc, list) else [doc]
        got = False
        for rec in recs:
            r = (rec.get("modes") or {}).get(mode)
            if r is None:
                continue
            if inter is None:
                n = len(r["inter"])
                inter, union, gt = (np.zeros(n, np.int64) for _ in range(3))
            inter += np.asarray(r["inter"], np.int64)
            union += np.asarray(r["union"], np.int64)
            gt += np.asarray(r["gt_count"], np.int64)
            correct += int(r["correct"])
            total += int(r["total"])
            dirs.add(os.path.basename(str(rec.get("frames_dir", "?")).rstrip("/")))
            per_fold.append(dict(path=p, seq=rec.get("sequence", "?"),
                                 stride=rec.get("input_stride"),
                                 miou=r.get("miou_protocol"), acc=r.get("acc"),
                                 obs_pct=r.get("obs_pct")))
            got = True
        if got:
            used.append(p)
        else:
            _warn(f"{os.path.basename(p)}: no '{mode}' mode, skipped")
    if inter is None:
        return None
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    miou, dropped = _miou_from_iou(iou, gt, classes)
    cov = [f["obs_pct"] for f in per_fold if f.get("obs_pct") is not None]
    return dict(miou=100.0 * miou, acc=100.0 * correct / max(total, 1),
                brier=None,                      # no probability -> no Brier
                cov=float(np.mean(cov)) if cov else None,
                n_folds=len(per_fold), files=used, dropped=dropped,
                per_fold=[dict(f, miou=(None if f["miou"] is None else 100.0 * f["miou"]),
                               acc=(None if f["acc"] is None else 100.0 * f["acc"]))
                          for f in per_fold],
                frames_dirs=sorted(dirs),
                iou=[None if not np.isfinite(v) else float(v) for v in iou])


# ---------------------------------------------------------------------- render
def render(series, args, out_prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "text.color": _INK, "axes.labelcolor": _INK,
        "xtick.color": _MUTED, "ytick.color": _MUTED,
        "axes.edgecolor": _MUTED, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.default": "regular",
    })

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(args.width, args.height), dpi=300)
    axes = np.atleast_1d(axes)

    styles = [
        ("ours", "HESFM (ours)", C_OURS, "o", "-"),
        ("ctl",  "no-kernel voxel control", C_CTL, "s", "--"),
    ]
    ticks = [5, 10, 25, 50, 100]
    letters = "abcdefgh"
    # a point is provisional if folds are still missing, or if a scored class had
    # no pooled ground truth (its mIoU denominator then differs from the others')
    provisional = {t: {av: (r["n_folds"] < args.folds or bool(r.get("dropped")))
                       for av, r in s.items()} for t, s in series.items()}

    for pi, (ax, pname) in enumerate(zip(axes, panels)):
        spec = PANELS[pname]
        key = spec["key"]
        drew_any = False
        for tag, _lbl, col, mk, ls in styles:
            pts = [(av, r[key], r["n_folds"]) for av, r in series[tag].items()
                   if r.get(key) is not None]
            if not pts:
                continue
            pts.sort()
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            ax.plot(x, y, color=col, linestyle=ls, linewidth=1.5, zorder=4,
                    solid_capstyle="round")
            # filled = complete fold set AND full mIoU denominator;
            # hollow = provisional (sweep still running, or a class had no
            # pooled ground truth so this point's denominator differs)
            for xi, yi, nf in pts:
                prov = provisional[tag].get(xi, False)
                ax.plot([xi], [yi], marker=mk, markersize=4.2, color=col,
                        mfc=("white" if prov else col), mec=col, mew=1.2, zorder=5)
            drew_any = True

            if args.fold_band and key in ("acc", "miou"):
                # nan where a stride has <2 folds, so `where=` breaks the polygon
                # instead of bridging a stride that has no spread to show
                bx, lo, hi = [], [], []
                for av, r in sorted(series[tag].items()):
                    vals = [f[key] for f in r.get("per_fold", [])
                            if f.get(key) is not None]
                    bx.append(av)
                    lo.append(min(vals) if len(vals) > 1 else np.nan)
                    hi.append(max(vals) if len(vals) > 1 else np.nan)
                lo, hi = np.array(lo, float), np.array(hi, float)
                if np.isfinite(lo).sum() > 1:
                    ax.fill_between(bx, lo, hi, where=np.isfinite(lo),
                                    interpolate=False, color=col, alpha=0.12,
                                    linewidth=0, zorder=2)

        # only claim the control has no Brier when a control is actually drawn
        if pname == "brier" and series["ctl"]:
            # loc="best" keeps the note off the data whatever shape the curve has
            note = ax.legend([Line2D([], [], linestyle="none")],
                             ["control: hard vote, no BS"],
                             loc="best", frameon=False, handlelength=0,
                             handletextpad=0, fontsize=6.2, borderpad=0.2)
            for t in note.get_texts():
                t.set_color(_MUTED)

        # dashed rule at the protocol's own setting; explained in the caption
        if args.mark_primary:
            ax.axvline(args.mark_primary, color=_MUTED, linestyle=(0, (1.5, 2)),
                       linewidth=0.7, zorder=1)

        ax.set_xscale("log")
        ax.set_xlim(4.1, 125)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xticks([], minor=True)
        lab = (spec["label"].replace("\\%", "%").replace("\\uparrow", "↑")
               .replace("\\downarrow", "↓").replace("$", ""))
        ax.set_ylabel(f"({letters[pi]})  {lab}", labelpad=2)
        ax.yaxis.set_major_locator(
            matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.9)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.margins(y=0.18)
        if not drew_any:
            ax.text(0.5, 0.5, "no data yet", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color=_MUTED)

    # top axis: the stride each availability corresponds to
    if args.stride_axis:
        for i, ax in enumerate(axes):
            sec = ax.secondary_xaxis("top")
            sec.set_xscale("log")
            sec.set_xticks(ticks)
            sec.set_xticklabels([f"{int(round(100 / t))}" for t in ticks])
            sec.set_xticks([], minor=True)
            sec.tick_params(labelsize=6.5, colors=_MUTED, length=2)
            sec.spines["top"].set_color(_MUTED)
            sec.spines["top"].set_linewidth(0.6)
            if i == len(axes) // 2:
                sec.set_xlabel("input stride $S$ (every $S$-th frame inserted)",
                               fontsize=7, color=_MUTED, labelpad=2)

    fig.supxlabel("mapping data availability (%)", fontsize=8, color=_INK, y=0.135)

    # a series that produced no point gets no legend entry
    handles = []
    if series["ours"]:
        handles.append(Line2D([], [], color=C_OURS, marker="o", markersize=4.2,
                              linestyle="-", linewidth=1.5, label="HESFM (ours)"))
    if series["ctl"]:
        handles.append(Line2D([], [], color=C_CTL, marker="s", markersize=4.2,
                              linestyle="--", linewidth=1.5,
                              label="no-kernel voxel control"))
    if args.fold_band:
        handles.append(Patch(facecolor="#808080", alpha=0.32, linewidth=0,
                             label="per-fold min–max"))
    if any(provisional[t].values() for t in provisional):
        handles.append(Line2D([], [], color=_MUTED, marker="o", markersize=4.2,
                              mfc="white", mec=_MUTED, linestyle="none",
                              label="provisional (incomplete)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, -0.015), columnspacing=1.6,
               handletextpad=0.5, borderaxespad=0.0)

    if args.watermark:
        fig.text(0.5, 0.5, args.watermark, ha="center", va="center",
                 fontsize=26, color="#D55E00", alpha=0.20, rotation=18,
                 zorder=99, fontweight="bold")

    fig.tight_layout(pad=0.3, rect=(0, 0.16, 1, 1.0), w_pad=1.6)
    out = []
    for ext in ("pdf", "png"):
        p = f"{out_prefix}.{ext}"
        fig.savefig(p, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs",
                    default=os.path.expanduser("~/hesfm_benchmark/results/figs"),
                    help="directory holding sweep_s*_f*.json and ctl_s*_f*.json")
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.dirname(_HERE)), "paper", "results", "sparsity_rellis"),
        help="output prefix; writes <out>.pdf, <out>.png, <out>.json")
    ap.add_argument("--panels", default="acc,miou,brier",
                    help="comma list from " + ",".join(PANELS))
    ap.add_argument("--brier", default="1mu", choices=["1mu", "maxprob"],
                    help="1mu = E2-BKI's BS (Conf = 1-u); maxprob is not comparable to it")
    ap.add_argument("--ctl-mode", default="voxel-control",
                    choices=["voxel-control", "query-matched", "per-point"],
                    help="which frontend_ceiling reference to draw as the control")
    ap.add_argument("--miou-classes", default=",".join(str(c) for c in RELLIS6),
                    help="class ids in the mIoU denominator (default: RELLIS-3D's six)")
    ap.add_argument("--observed-only", dest="count_unobserved", action="store_false",
                    default=True, help="do NOT count an unobserved query as a miss "
                                       "(the protocol default is to count it)")
    ap.add_argument("--folds", type=int, default=5,
                    help="folds expected per stride; fewer -> point drawn hollow")
    ap.add_argument("--no-fold-band", dest="fold_band", action="store_false",
                    default=True, help="hide the per-fold min-max band")
    ap.add_argument("--no-stride-axis", dest="stride_axis", action="store_false",
                    default=True, help="hide the stride axis on top")
    ap.add_argument("--mark-primary", type=float, default=20.0,
                    help="dashed rule at this availability (E2-BKI's setting); 0 = off")
    ap.add_argument("--width", type=float, default=7.16, help="inches (IEEE textwidth)")
    ap.add_argument("--height", type=float, default=2.35, help="inches")
    ap.add_argument("--watermark", default=None,
                    help="stamp this text across the figure (use for a partial sweep)")
    a = ap.parse_args(argv)

    for p in a.panels.split(","):
        if p.strip() not in PANELS:
            ap.error(f"unknown panel {p!r}; choose from {', '.join(PANELS)}")
    classes = [int(c) for c in a.miou_classes.split(",")]
    brier_key = f"brier_{a.brier}"

    ours_files = discover(a.figs, "sweep")
    ctl_files = discover(a.figs, "ctl")
    if not ours_files and not ctl_files:
        print(f"no sweep_s*_f*.json or ctl_s*_f*.json in {a.figs}\n"
              f"nothing to plot yet -- the sweep has not written any result. "
              f"Re-run this once it has.", file=sys.stderr)
        return 2

    print(f"figs dir: {a.figs}")
    print(f"pooling:  confusion/inter-union summed then divided once "
          f"(pool_folds.iou_from); unobserved counts as a miss = {a.count_unobserved}")
    print(f"mIoU denominator: {', '.join(NAMES7[c] for c in classes if c < len(NAMES7))}")
    print(f"Brier field: metrics.{brier_key}\n")

    series = {"ours": {}, "ctl": {}}
    for tag, files, fn in (("ours", ours_files,
                            lambda ps: pool_ours(ps, classes, a.count_unobserved, brier_key)),
                           ("ctl", ctl_files,
                            lambda ps: pool_ctl(ps, classes, a.ctl_mode))):
        for stride, paths in files.items():
            r = fn(paths)
            if r is None:
                _warn(f"{tag} stride {stride}: no usable record, dropped")
                continue
            avail = 100.0 / stride
            bad = [f for f in r["per_fold"]
                   if f.get("stride") not in (None, stride)]
            if bad:
                _warn(f"{tag} stride {stride}: file name says s{stride} but "
                      f"{len(bad)} record(s) recorded input_stride "
                      f"{sorted({f['stride'] for f in bad})} -- check the sweep runner")
            if r["dropped"]:
                _warn(f"{tag} stride {stride}: no pooled ground truth for "
                      f"{', '.join(NAMES7[c] for c in r['dropped'] if c < len(NAMES7))}"
                      f" -- dropped from mIoU")
            r["stride"], r["availability_pct"] = stride, avail
            series[tag][avail] = r

    gts = sorted({g for r in series["ours"].values() for g in r["gt_source"]})
    if len(gts) > 1:
        _warn(f"HESFM results mix gt_source {gts}; protocol_rellis.md section 5 says "
              f"numbers from different gt_source must never share a figure")

    # provenance table -- every plotted number with the files behind it
    hdr = (f"{'method':<24}{'avail%':>7}{'S':>4}{'folds':>6}"
           f"{'Acc':>8}{'mIoU':>8}{'BS':>8}{'obs%':>7}  files")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for tag, label in (("ours", "HESFM (ours)"), ("ctl", f"control {a.ctl_mode}")):
        for avail in sorted(series[tag], reverse=True):
            r = series[tag][avail]
            f = lambda v: "     --" if v is None else f"{v:7.2f}"  # noqa: E731
            print(f"{label:<24}{avail:7.1f}{r['stride']:>4}{r['n_folds']:>6}"
                  f"{f(r['acc'])}{f(r['miou'])}{f(r['brier'])}{f(r['cov'])}  "
                  + ", ".join(os.path.basename(p) for p in r["files"]))
            rows.append(dict(method=label, availability_pct=avail, stride=r["stride"],
                             n_folds=r["n_folds"], acc=r["acc"], miou=r["miou"],
                             brier=r["brier"], observed_pct=r["cov"],
                             source_files=[os.path.abspath(p) for p in r["files"]],
                             per_fold=r["per_fold"]))

    incomplete = [(t, r["stride"],
                   ("folds" if r["n_folds"] < a.folds else "") +
                   ("+" if r["n_folds"] < a.folds and r["dropped"] else "") +
                   ("mIoU denominator" if r["dropped"] else ""))
                  for t, s in series.items() for r in s.values()
                  if r["n_folds"] < a.folds or r["dropped"]]
    if incomplete:
        print(f"\n{len(incomplete)} point(s) are provisional and drawn hollow: "
              + ", ".join(f"{t} s{s} ({why})" for t, s, why in incomplete))
        print("Do not quote them until the sweep finishes. A point whose mIoU "
              "denominator lost a class is not comparable to one that kept it.")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    paths = render(series, a, a.out)

    side = f"{a.out}.json"
    with open(side, "w") as fh:
        json.dump(dict(
            generated_by="scripts/tools/plot_sparsity.py",
            figs_dir=os.path.abspath(a.figs),
            pooling="sum confusion / inter+union over folds, divide once "
                    "(scripts/benchmark/pool_folds.py:iou_from); never a mean of per-fold mIoU",
            count_unobserved_as_miss=a.count_unobserved,
            miou_classes=classes, miou_class_names=[NAMES7[c] for c in classes if c < 7],
            brier_field=f"metrics.{brier_key}",
            brier_note="control is a hard voxel majority vote and emits no "
                       "probability, so it has no Brier score",
            control_mode=a.ctl_mode, folds_expected=a.folds,
            points=rows), fh, indent=1)

    print("\nwrote " + "\n      ".join(paths + [side]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
