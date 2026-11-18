#!/usr/bin/env python3
"""
Turn HELIX simulator grid results into paper artifacts (tables and figures).

Every value comes from the result files. The table reads the CSVs written by
scripts/benchmark/helix_sim_summarize.py (--csv groups.csv --pairs-csv
pairs.csv), so its statistics are the summarizer's (Student t over per-room
means, the jackknife interval for pooled mIoU). The figures read the episode
step logs (<episode>.steps.jsonl) directly.

Methods are given in display order as LABEL=POLICY[:TAG]; an empty TAG means
the untagged group. One method is the reference of every paired difference.

    # table (booktabs tabular, to \\input inside a table environment)
    helix_results_to_paper.py table --groups groups.csv --pairs pairs.csv \\
        --method 'HELIX=helix_full:hx-rd07' --method 'Nearest frontier=nearest_frontier:nf-v-r1' \\
        --reference HELIX --out paper/results --name val_t1

    # coverage curves C_s(path), mean over rooms with a 95 % t band (df = rooms - 1)
    helix_results_to_paper.py curves --root <grid root> [--root ...] --method ... \\
        --out paper/results --name val_t1 [--axis path|time]

    # paired differences to the reference, with their 95 % intervals
    helix_results_to_paper.py pairs --pairs pairs.csv --method ... --reference HELIX \\
        --out paper/results --name val_t1

Figures are authored at the IEEE column width (3.5 in), with 8 pt LaTeX text in
Times and Computer Modern math (as IEEEtran without a math package), Okabe-Ito colours plus a line style or
marker per method, and exported as vector PDF (and a 300 dpi PNG preview).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

COLUMN_IN = 252.0 / 72.27   # IEEEtran journal \columnwidth = 252 pt
FONT_PT = 8.0
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442",
             "#000000"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)),
              (0, (6, 2))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

# One colour and line style per method in every figure and in the video
# (Okabe-Ito, in the order of the TEST figures). Unknown policies fall back to
# the index order.
METHOD_STYLES = {
    "helix_full": ("#0072B2", "-"),
    "entropy_ig": ("#D55E00", "--"),
    "nearest_frontier": ("#009E73", "-."),
    "fuel_style": ("#CC79A7", ":"),
    "random": ("#E69F00", (0, (5, 1, 1, 1))),
    "abl_p4": ("#56B4E9", (0, (3, 1, 1, 1, 1, 1))),
    "abl_p3p4": ("#F0E442", (0, (1, 1))),
    "abl_p2p3p4": ("#000000", (0, (6, 2))),
    "abl_p1p2p3": ("#999999", (0, (2, 2))),
}


# Experiment 2 labels share policies (the time-aware planner and the round-1
# planner are both helix_full), so its styles are keyed by the run label, with
# the "T-" / "t-" prefix of the test and tuning grids; the longest matching
# key wins.
LABEL_STYLES = {
    "h2": ("#0072B2", "-"),                       # the time-aware planner
    "h2-ent": ("#D55E00", "--"),                  # its entropy signal
    "h2-nt": ("#555555", (0, (1, 1))),            # without the landmark tiers
    "h2-nu": ("#999999", (0, (2, 2))),            # without the uncertainty part
    "h2-fp": ("#0072B2", (0, (1, 1))),            # frames along the path
    "hx1": ("#56B4E9", (0, (3, 1, 1, 1, 1, 1))),  # the planner of experiment 1
    "nf": ("#009E73", "-."),
    "fs": ("#CC79A7", ":"),
    "rnd": ("#E69F00", (0, (5, 1, 1, 1))),
    "lr": ("#000000", (0, (6, 2))),               # random order over the lattice
}


def label_style(tag: str):
    t = (tag or "").strip()
    for prefix in ("T-", "t-"):
        if t.startswith(prefix):
            t = t[len(prefix):]
            break
    else:
        return None
    best = None
    for key in LABEL_STYLES:
        if t == key or t.startswith(key + "-") or (key == "lr" and t.startswith("lr")):
            if best is None or len(key) > len(best):
                best = key
    return LABEL_STYLES[best] if best else None


def method_style(policy: str, index: int, tag: str = ""):
    """(colour, line style) of a method: by its experiment-2 label, else fixed per
    policy, else by display index."""
    by_label = label_style(tag)
    if by_label is not None:
        return by_label
    return METHOD_STYLES.get(policy, (OKABE_ITO[index % len(OKABE_ITO)],
                                      LINESTYLES[index % len(LINESTYLES)]))


# ----------------------------------------------------------------------------
# method specs
# ----------------------------------------------------------------------------

class Method:
    def __init__(self, label: str, policy: str, tag: str):
        self.label, self.policy, self.tag = label, policy, tag

    def __repr__(self) -> str:
        return f"{self.label}={self.policy}:{self.tag}"


def parse_methods(specs: Sequence[str]) -> List[Method]:
    out = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"bad --method {spec!r}: expected LABEL=POLICY[:TAG]")
        label, rest = spec.rsplit("=", 1)  # the label may contain '=' (LaTeX math); POLICY:TAG never does
        policy, _, tag = rest.partition(":")
        if not label or not policy:
            raise SystemExit(f"bad --method {spec!r}")
        out.append(Method(label, policy, tag))
    labels = [m.label for m in out]
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate method labels")
    return out


def find_reference(methods: List[Method], label: str) -> Method:
    for m in methods:
        if m.label == label:
            return m
    raise SystemExit(f"--reference {label!r} is not one of the --method labels")


def _tag(value: Optional[str]) -> str:
    value = (value or "").strip()
    return "" if value in ("-", "None") else value


# ----------------------------------------------------------------------------
# table
# ----------------------------------------------------------------------------

def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _f(row: Dict[str, str], key: str) -> Optional[float]:
    value = row.get(key, "")
    if value in ("", None, "nan", "NaN", "-"):
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def select_group(rows: List[Dict[str, str]], m: Method, model: str, drift: Optional[str]
                 ) -> Dict[str, str]:
    hits = [r for r in rows if r.get("policy") == m.policy and _tag(r.get("tag")) == m.tag
            and r.get("model") == model and (drift is None or r.get("drift_q_xy") == drift)]
    if len(hits) != 1:
        raise SystemExit(f"{m}: {len(hits)} matching group rows in the groups CSV "
                         f"(model {model}, drift {drift})")
    return hits[0]


def select_pair(rows: List[Dict[str, str]], m: Method, ref: Method, metric: str, model: str,
                drift: Optional[str]) -> Optional[Dict[str, str]]:
    hits = [r for r in rows if r.get("policy") == m.policy and _tag(r.get("tag")) == m.tag
            and r.get("reference") == ref.policy and _tag(r.get("reference_tag")) == ref.tag
            and r.get("metric") == metric and r.get("model") == model
            and (drift is None or r.get("drift_q_xy") == drift)]
    if len(hits) > 1:
        raise SystemExit(f"{m} vs {ref}, {metric}: {len(hits)} matching pair rows")
    return hits[0] if hits else None


def fmt(v: Optional[float], digits: int = 3, signed: bool = False) -> str:
    if v is None:
        return "--"
    # The sign is that of the unrounded value: an interval bound of -0.0005
    # prints as "-0.000", so a rounded bound never hides that zero is inside.
    s = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return s.replace("-", "$-$") if signed or v < 0 else s


def fmt_pm(mean: Optional[float], std: Optional[float], digits: int = 3) -> str:
    if mean is None:
        return "--"
    if std is None:
        return fmt(mean, digits)
    return f"{mean:.{digits}f}\\,$\\pm$\\,{std:.{digits}f}"


def fmt_ci(pair: Optional[Dict[str, str]], digits: int = 3) -> str:
    if pair is None:
        return "--"
    d, lo, hi = _f(pair, "diff_mean"), _f(pair, "ci_lo"), _f(pair, "ci_hi")
    if d is None:
        return "--"
    body = fmt(d, digits, signed=True)
    if lo is not None and hi is not None:
        body += f" [{fmt(lo, digits, signed=True)}, {fmt(hi, digits, signed=True)}]"
    if lo is not None and hi is not None and (lo > 0 or hi < 0):
        body = "\\textbf{" + body + "}"
    return body


def fmt_p(pair: Optional[Dict[str, str]]) -> str:
    """Holm-adjusted p of a family comparison, '--' outside the family."""
    p = None if pair is None else _f(pair, "p_holm")
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fmt_claim(pair: Optional[Dict[str, str]], digits: int = 3) -> str:
    """Difference [95 % CI]; bold when it decides: a family row needs p_Holm < 0.05,
    any other row an interval that excludes zero."""
    if pair is None:
        return "--"
    d, lo, hi, ph = _f(pair, "diff_mean"), _f(pair, "ci_lo"), _f(pair, "ci_hi"), _f(pair, "p_holm")
    if d is None:
        return "--"
    body = fmt(d, digits, signed=True)
    if lo is not None and hi is not None:
        body += f" [{fmt(lo, digits, signed=True)}, {fmt(hi, digits, signed=True)}]"
    decided = (ph < 0.05) if ph is not None else (lo is not None and hi is not None and (lo > 0 or hi < 0))
    return "\\textbf{" + body + "}" if decided else body


def cmd_table_time(args: argparse.Namespace) -> None:
    """Table of the mission-time protocol: (A) pooled mIoU and (B) CovTimeAUC, the paired
    differences to the reference with 95 % t intervals over rooms (jackknife for (A)) and the
    Holm-adjusted p of the family comparisons."""
    methods = parse_methods(args.method)
    ref = find_reference(methods, args.reference)
    groups = read_csv(args.groups)
    pairs = read_csv(args.pairs)
    rows = []
    for m in methods:
        g = select_group(groups, m, args.model, args.drift)
        is_ref = m is ref
        rows.append({
            "label": m.label, "policy": m.policy, "tag": m.tag, "n": g.get("n"), "rooms": g.get("rooms"),
            "miou": _f(g, "miou_pooled"), "auc": _f(g, "cov_time_auc_mean"), "auc_std": _f(g, "cov_time_auc_std"),
            "c_s": _f(g, "q120_c_s_mean"), "acc": _f(g, "acc_observed_mean"),
            "motions": _f(g, "motions_mean"), "turn": _f(g, "turn_rad_mean"),
            "d_miou": None if is_ref else select_pair(pairs, m, ref, "miou_pooled", args.model, args.drift),
            "d_auc": None if is_ref else select_pair(pairs, m, ref, "cov_time_auc", args.model, args.drift),
        })

    def best(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r[key] is not None]
        return max(vals) if vals else None

    best_miou, best_auc, best_cs = best("miou"), best("auc"), best("c_s")

    def bold_if(v: Optional[float], b: Optional[float], text: str) -> str:
        return "\\textbf{" + text + "}" if v is not None and b is not None and abs(v - b) < 5e-7 else text

    os.makedirs(args.out, exist_ok=True)
    tex = os.path.join(args.out, f"{args.name}_table.tex")
    with open(tex, "w") as f:
        f.write(f"% generated by scripts/tools/helix_results_to_paper.py table --protocol time from "
                f"{os.path.basename(args.groups)} and {os.path.basename(args.pairs)}; do not edit by hand\n")
        f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        f.write("Method & mIoU (A) $\\uparrow$ & $\\Delta$A [95\\,\\% CI] & $p_{\\mathrm{Holm}}$ & "
                "CovTimeAUC (B) $\\uparrow$ & $\\Delta$B [95\\,\\% CI] & $p_{\\mathrm{Holm}}$ \\\\\n\\midrule\n")
        for r in rows:
            label = r["label"] + (" (ref.)" if r["label"] == ref.label else "")
            f.write(" & ".join([
                label,
                bold_if(r["miou"], best_miou, fmt(r["miou"])),
                "--" if r["d_miou"] is None else fmt_claim(r["d_miou"]),
                fmt_p(r["d_miou"]),
                bold_if(r["auc"], best_auc, fmt_pm(r["auc"], r["auc_std"])),
                "--" if r["d_auc"] is None else fmt_claim(r["d_auc"]),
                fmt_p(r["d_auc"]),
            ]) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    out_csv = os.path.join(args.out, f"{args.name}_table.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "policy", "tag", "n", "rooms", "miou_pooled", "cov_time_auc", "cov_time_auc_std",
                    "c_s_120", "acc_observed", "motions", "turn_rad",
                    "d_miou", "d_miou_lo", "d_miou_hi", "d_miou_p_holm",
                    "d_auc", "d_auc_lo", "d_auc_hi", "d_auc_p_holm"])
        for r in rows:
            def four(p):
                return ["", "", "", ""] if p is None else [p.get("diff_mean"), p.get("ci_lo"), p.get("ci_hi"), p.get("p_holm", "")]
            w.writerow([r["label"], r["policy"], r["tag"], r["n"], r["rooms"], r["miou"], r["auc"], r["auc_std"],
                        r["c_s"], r["acc"], r["motions"], r["turn"]] + four(r["d_miou"]) + four(r["d_auc"]))
    print(f"wrote {tex}\nwrote {out_csv}")


def cmd_table(args: argparse.Namespace) -> None:
    if getattr(args, "protocol", "path") == "time":
        cmd_table_time(args)
        return
    methods = parse_methods(args.method)
    ref = find_reference(methods, args.reference)
    groups = read_csv(args.groups)
    pairs = read_csv(args.pairs)
    rows = []
    for m in methods:
        g = select_group(groups, m, args.model, args.drift)
        is_ref = m is ref
        rows.append({
            "label": m.label, "policy": m.policy, "tag": m.tag, "n": g.get("n"),
            "rooms": g.get("rooms"),
            "cov_rate": _f(g, "cov_rate_mean"), "cov_rate_std": _f(g, "cov_rate_std"),
            "check": _f(g, "cov_rate_no_zero_path_mean"),
            "c_s": _f(g, "c_s_mean"), "miou": _f(g, "miou_pooled"),
            "time_auc": _f(g, "time_auc_mean"), "floor": _f(g, "floor_mean"),
            "failed": g.get("failed"), "no_goal": g.get("no_goal"),
            "d_cov": None if is_ref else select_pair(pairs, m, ref, "cov_rate", args.model, args.drift),
            "d_check": None if is_ref else select_pair(pairs, m, ref, "cov_rate_no_zero_path",
                                                      args.model, args.drift),
            "d_miou": None if is_ref else select_pair(pairs, m, ref, "miou_pooled", args.model,
                                                     args.drift),
            "d_time": None if is_ref else select_pair(pairs, m, ref, "time_auc", args.model,
                                                     args.drift),
        })

    def best(key: str) -> Optional[float]:
        vals = [r[key] for r in rows if r[key] is not None]
        return max(vals) if vals else None

    best_cov, best_cs, best_miou = best("cov_rate"), best("c_s"), best("miou")

    def bold_if(v: Optional[float], b: Optional[float], text: str) -> str:
        return "\\textbf{" + text + "}" if v is not None and b is not None and abs(v - b) < 5e-7 else text

    os.makedirs(args.out, exist_ok=True)
    tex = os.path.join(args.out, f"{args.name}_table.tex")
    with open(tex, "w") as f:
        f.write(f"% generated by scripts/tools/helix_results_to_paper.py from {os.path.basename(args.groups)}"
                f" and {os.path.basename(args.pairs)}; do not edit by hand\n")
        f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        f.write("Method & Cov.Rate $\\uparrow$ & $\\Delta$Cov.Rate [95\\,\\% CI] & "
                "$\\Delta$ check & $C_s$ at 20\\,m $\\uparrow$ & mIoU $\\uparrow$ \\\\\n\\midrule\n")
        for r in rows:
            label = r["label"] + (" (ref.)" if r["label"] == ref.label else "")
            f.write(" & ".join([
                label,
                bold_if(r["cov_rate"], best_cov, fmt_pm(r["cov_rate"], r["cov_rate_std"])),
                "--" if r["d_cov"] is None else fmt_ci(r["d_cov"]),
                "--" if r["d_check"] is None else fmt(_f(r["d_check"], "diff_mean"), 3, signed=True),
                bold_if(r["c_s"], best_cs, fmt(r["c_s"])),
                bold_if(r["miou"], best_miou, fmt(r["miou"])),
            ]) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    out_csv = os.path.join(args.out, f"{args.name}_table.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "policy", "tag", "n", "rooms", "cov_rate", "cov_rate_std", "check",
                    "c_s", "miou_pooled", "time_auc", "floor", "failed", "no_goal",
                    "d_cov", "d_cov_lo", "d_cov_hi", "d_check", "d_check_lo", "d_check_hi",
                    "d_miou", "d_miou_lo", "d_miou_hi", "d_time", "d_time_lo", "d_time_hi"])
        for r in rows:
            def trio(p):
                return ["", "", ""] if p is None else [p.get("diff_mean"), p.get("ci_lo"), p.get("ci_hi")]
            w.writerow([r["label"], r["policy"], r["tag"], r["n"], r["rooms"], r["cov_rate"],
                        r["cov_rate_std"], r["check"], r["c_s"], r["miou"], r["time_auc"],
                        r["floor"], r["failed"], r["no_goal"]]
                       + trio(r["d_cov"]) + trio(r["d_check"]) + trio(r["d_miou"]) + trio(r["d_time"]))
    print(f"wrote {tex}\nwrote {out_csv}")


# ----------------------------------------------------------------------------
# episode curves
# ----------------------------------------------------------------------------

def room_of(scan: str) -> str:
    return re.sub(r"_\d+$", "", scan)


def load_episodes(roots: Sequence[str], m: Method, model: str, drift: Optional[float]
                  ) -> List[Tuple[str, str]]:
    """(scan, steps.jsonl path) of every result of method m under the roots."""
    out = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            if path.endswith(("grid_info.json",)):
                continue
            try:
                with open(path) as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if not isinstance(doc, dict) or "final" not in doc:
                continue
            policy = (doc.get("policy") or {}).get("name") if isinstance(doc.get("policy"), dict) else doc.get("policy")
            if policy != m.policy or _tag(doc.get("tag")) != m.tag:
                continue
            sem = doc.get("semantic_model") or {}
            if model and sem.get("model") not in (model, None):
                continue
            q = (doc.get("drift") or {}).get("q_xy")
            if drift is not None and (q is None or abs(float(q) - drift) > 1e-12):
                continue
            steps = path[:-len(".json")] + ".steps.jsonl"
            if not os.path.exists(steps):
                raise SystemExit(f"no step log next to {path}")
            out.append((doc.get("scan") or os.path.basename(path).split("_")[0], steps))
    return out


def episode_curve(steps_path: str, grid: np.ndarray, axis: str) -> np.ndarray:
    """C_s on the grid: linear between frames, the later value at equal x, held after the end
    (the convention of metrics.cpp pathAverage)."""
    xs, ys = [], []
    key = "path_length" if axis == "path" else "sim_time"
    with open(steps_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            xs.append(float(rec[key]))
            ys.append(float(rec["c_s"]))
    if not xs:
        raise SystemExit(f"empty step log {steps_path}")
    # keep the last sample at each x (a zero-width jump), keep x non-decreasing
    dx, dy = [], []
    for x, y in zip(xs, ys):
        x = max(x, dx[-1]) if dx else x
        if dx and x == dx[-1]:
            dy[-1] = y
        else:
            dx.append(x)
            dy.append(y)
    return np.interp(grid, np.asarray(dx), np.asarray(dy), left=0.0, right=dy[-1])


def t_quantile(df: int) -> float:
    from scipy.stats import t
    return float(t.ppf(0.975, df))


def method_curves(roots, m, grid, axis, model, drift):
    eps = load_episodes(roots, m, model, drift)
    if not eps:
        raise SystemExit(f"{m}: no episodes under {roots}")
    by_room: Dict[str, List[np.ndarray]] = {}
    for scan, steps in eps:
        by_room.setdefault(room_of(scan), []).append(episode_curve(steps, grid, axis))
    room_means = np.stack([np.mean(np.stack(v), axis=0) for _, v in sorted(by_room.items())])
    mean = room_means.mean(axis=0)
    k = room_means.shape[0]
    if k >= 2:
        half = t_quantile(k - 1) * room_means.std(axis=0, ddof=1) / math.sqrt(k)
    else:
        half = np.full_like(mean, np.nan)
    return mean, mean - half, mean + half, k, len(eps)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{times}",  # Times text, CM math: as IEEEtran without a math package
        "font.family": "serif",
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT,
        "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "savefig.dpi": 300,
    })
    return plt


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def cmd_curves(args: argparse.Namespace) -> None:
    methods = parse_methods(args.method)
    horizon = args.budget if args.axis == "path" else args.time_horizon
    grid = np.linspace(0.0, horizon, int(round(horizon / args.step)) + 1)
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(COLUMN_IN, args.height))
    rows = []
    for i, m in enumerate(methods):
        mean, lo, hi, k, n = method_curves(args.root, m, grid, args.axis, args.model, args.drift)
        color, style = method_style(m.policy, i, m.tag)
        ax.plot(grid, mean, color=color, linestyle=style,
                label=tex_escape(m.label))
        if np.all(np.isfinite(lo)):
            ax.fill_between(grid, lo, hi, color=color, alpha=0.15, linewidth=0)
        for x, a, b, c in zip(grid, mean, lo, hi):
            rows.append([m.label, m.policy, m.tag, args.axis, f"{x:.4f}", f"{a:.6f}", f"{b:.6f}",
                         f"{c:.6f}", k, n])
    ax.set_xlim(0, horizon)
    ax.set_xlabel(args.xlabel or ("path length [m]" if args.axis == "path" else "simulated time [s]"))
    ax.set_ylabel(r"surface coverage $C_s$")
    ax.grid(True, color="#DDDDDD", linewidth=0.4)
    ax.legend(frameon=False, loc="lower right", handlelength=2.2)
    fig.tight_layout(pad=0.3)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.name}_curves_{args.axis}")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "policy", "tag", "axis", "x", "mean", "ci_lo", "ci_hi", "rooms", "episodes"])
        w.writerows(rows)
    print(f"wrote {stem}.pdf, .png, .csv")


def cmd_pairs_time(args: argparse.Namespace) -> None:
    """Paired differences to the reference under the mission-time protocol: (A) pooled
    mIoU (jackknife interval) and (B) CovTimeAUC (t interval over rooms). A filled
    marker decides: p_Holm < 0.05 for a family comparison, an interval that
    excludes zero for any other row."""
    methods = parse_methods(args.method)
    ref = find_reference(methods, args.reference)
    pairs = read_csv(args.pairs)
    others = [m for m in methods if m is not ref]
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(COLUMN_IN, 0.27 * len(others) + 0.62))
    rows = []
    for ax, metric, title in ((axes[0], "miou_pooled", "(A) $\\Delta$mIoU"),
                              (axes[1], "cov_time_auc", "(B) $\\Delta$CovTimeAUC")):
        for j, m in enumerate(others):
            y = len(others) - 1 - j
            p = select_pair(pairs, m, ref, metric, args.model, args.drift)
            if p is None:
                continue
            d, lo, hi, ph = _f(p, "diff_mean"), _f(p, "ci_lo"), _f(p, "ci_hi"), _f(p, "p_holm")
            decided = (ph < 0.05) if ph is not None else (lo is not None and hi is not None and (lo > 0 or hi < 0))
            color = method_style(m.policy, methods.index(m), m.tag)[0]
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [y, y], color=color, linewidth=1.0)
            ax.plot([d], [y], marker="o", color=color, markerfacecolor=color if decided else "white",
                    markersize=4, linestyle="none")
            rows.append([m.label, metric, d, lo, hi, "" if ph is None else ph, int(decided), p.get("rooms"), p.get("pairs")])
        ax.axvline(0.0, color="#333333", linewidth=0.6)
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x", color="#DDDDDD", linewidth=0.4)
        ax.locator_params(axis="x", nbins=3)
    axes[0].set_yticks(range(len(others)))
    axes[0].set_yticklabels([tex_escape(m.label) for m in reversed(others)])
    fig.text(0.99, 0.005, "method $-$ " + tex_escape(ref.label) + ", 95\\,\\% CI", ha="right", va="bottom")
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.06, 1, 1))
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.name}_pairs")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "metric", "diff_mean", "ci_lo", "ci_hi", "p_holm", "decided", "rooms", "pairs"])
        w.writerows(rows)
    print(f"wrote {stem}.pdf, .png, .csv")


def cmd_pairs(args: argparse.Namespace) -> None:
    if getattr(args, "protocol", "path") == "time":
        cmd_pairs_time(args)
        return
    methods = parse_methods(args.method)
    ref = find_reference(methods, args.reference)
    pairs = read_csv(args.pairs)
    others = [m for m in methods if m is not ref]
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 0.32 * len(others) + 0.65))
    rows = []
    for j, m in enumerate(others):
        y = len(others) - 1 - j
        for metric, off, filled in (("cov_rate", 0.12, True), ("cov_rate_no_zero_path", -0.12, False)):
            p = select_pair(pairs, m, ref, metric, args.model, args.drift)
            if p is None:
                continue
            d, lo, hi = _f(p, "diff_mean"), _f(p, "ci_lo"), _f(p, "ci_hi")
            color = method_style(m.policy, methods.index(m), m.tag)[0]
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [y + off, y + off], color=color, linewidth=1.0)
            ax.plot([d], [y + off], marker="o" if filled else "s", color=color,
                    markerfacecolor=color if filled else "white", markersize=4, linestyle="none")
            rows.append([m.label, metric, d, lo, hi, p.get("rooms"), p.get("pairs")])
    ax.axvline(0.0, color="#333333", linewidth=0.6)
    ax.set_yticks(range(len(others)))
    ax.set_yticklabels([tex_escape(m.label) for m in reversed(others)])
    ax.set_xlabel(r"$\Delta$Cov.Rate vs.\ " + tex_escape(ref.label) + r" (95\,\% CI)")
    ax.plot([], [], marker="o", color="#333333", linestyle="none", markersize=4, label="Cov.Rate")
    ax.plot([], [], marker="s", color="#333333", markerfacecolor="white", linestyle="none",
            markersize=4, label="check (no 0\\,m frames)")
    ax.legend(frameon=False, loc="best", handlelength=1.0)
    ax.grid(True, axis="x", color="#DDDDDD", linewidth=0.4)
    fig.tight_layout(pad=0.3)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.name}_pairs")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "metric", "diff_mean", "ci_lo", "ci_hi", "rooms", "pairs"])
        w.writerows(rows)
    print(f"wrote {stem}.pdf, .png, .csv")


def read_pgm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:  # P5, width, height, maxval (no comments in our writer)
        while data[pos:pos + 1].isspace():
            pos += 1
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    if tokens[0] != b"P5":
        raise SystemExit(f"{path}: not a binary PGM")
    w, h = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data[pos + 1:pos + 1 + w * h], dtype=np.uint8).reshape(h, w)


def episode_track(roots: Sequence[str], m: Method, scan: str, start: int, seed: int, model: str):
    """(x, y) of every frame of one episode, and the panorama pose."""
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "**", f"{scan}_*.json"), recursive=True)):
            try:
                with open(path) as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            pol = doc.get("policy")
            name = pol.get("name") if isinstance(pol, dict) else pol
            if (name != m.policy or _tag(doc.get("tag")) != m.tag or doc.get("scan") != scan
                    or int(doc.get("start_index", -1)) != start or int(doc.get("seed", -1)) != seed
                    or (doc.get("semantic_model") or {}).get("model") != model):
                continue
            xs, ys = [], []
            with open(path[:-len(".json")] + ".steps.jsonl") as f:
                for line in f:
                    if line.strip():
                        pose = json.loads(line)["pose"]
                        xs.append(float(pose["x"]))
                        ys.append(float(pose["y"]))
            final = doc.get("final") or {}
            return np.asarray(xs), np.asarray(ys), final
    raise SystemExit(f"{m}: no episode {scan} start {start} seed {seed} under {roots}")


def cmd_trajectory(args: argparse.Namespace) -> None:
    methods = parse_methods(args.method)
    cache = os.path.join(args.cache_root, args.scan)
    with open(os.path.join(cache, "summary.json")) as f:
        summary = json.load(f)
    nav = summary["nav"]
    res = float(summary["config"]["resolution"])
    img = read_pgm(os.path.join(cache, "nav.pgm"))
    shade = np.full(img.shape, 1.0)          # outside the scan: white
    shade[img == 80] = 0.80                  # footprint, not navigable
    shade[img == 160] = 0.55                 # occupied at flight height
    shade[img == 255] = 0.95                 # navigable
    x0, y0 = nav["ix0"] * res, nav["iy0"] * res
    extent = [x0, x0 + nav["nx"] * res, y0, y0 + nav["ny"] * res]
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(COLUMN_IN, args.height), constrained_layout=True)
    ax.imshow(shade, cmap="gray", vmin=0.0, vmax=1.0, extent=extent, origin="upper",
              interpolation="nearest")
    rows = []
    for i, m in enumerate(methods):
        xs, ys, final = episode_track(args.root, m, args.scan, args.start, args.seed, args.model)
        color, style = method_style(m.policy, i, m.tag)
        label = tex_escape(m.label)
        if final.get("c_s") is not None:
            label += f" ($C_s$ {float(final['c_s']):.2f})"
        ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.0,
                marker=MARKERS[i % len(MARKERS)], markersize=1.8, markevery=max(1, len(xs) // 25),
                label=label)
        rows.extend([[m.label, k, f"{x:.4f}", f"{y:.4f}"] for k, (x, y) in enumerate(zip(xs, ys))])
    xs0, ys0, _ = episode_track(args.root, methods[0], args.scan, args.start, args.seed, args.model)
    ax.plot([xs0[0]], [ys0[0]], marker="*", color="#000000", markersize=6, linestyle="none",
            label="start")
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]")
    leg = ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
                    handlelength=1.8, columnspacing=1.0)
    leg.set_in_layout(True)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.name}_traj_{args.scan}_st{args.start}_s{args.seed}")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png")
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "frame", "x", "y"])
        w.writerows(rows)
    print(f"wrote {stem}.pdf, .png, .csv")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--method", action="append", required=True, help="LABEL=POLICY[:TAG], in display order")
        p.add_argument("--out", required=True)
        p.add_argument("--name", required=True)
        p.add_argument("--model", default="bank")

    t = sub.add_parser("table")
    common(t)
    t.add_argument("--groups", required=True)
    t.add_argument("--pairs", required=True)
    t.add_argument("--reference", required=True)
    t.add_argument("--drift", default=None, help="drift_q_xy column value to select, e.g. 0.0125")
    t.add_argument("--protocol", choices=("path", "time"), default="path",
                   help="time: the mission-time table, (A) pooled mIoU and (B) CovTimeAUC with Holm p")
    t.set_defaults(func=cmd_table)

    c = sub.add_parser("curves")
    common(c)
    c.add_argument("--root", action="append", required=True)
    c.add_argument("--axis", choices=("path", "time"), default="path")
    c.add_argument("--budget", type=float, default=20.0)
    c.add_argument("--time-horizon", type=float, default=120.0)
    c.add_argument("--step", type=float, default=0.05)
    c.add_argument("--height", type=float, default=2.1)
    c.add_argument("--drift", type=float, default=None)
    c.add_argument("--xlabel", default=None, help="x-axis label (default by --axis)")
    c.set_defaults(func=cmd_curves)

    p = sub.add_parser("pairs")
    common(p)
    p.add_argument("--pairs", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--drift", default=None)
    p.add_argument("--protocol", choices=("path", "time"), default="path")
    p.set_defaults(func=cmd_pairs)

    tr = sub.add_parser("trajectory", help="executed paths of one episode over the room's navigable grid")
    common(tr)
    tr.add_argument("--root", action="append", required=True)
    tr.add_argument("--cache-root", required=True, help="the simulator cache (HELIX_SIM_CACHE_ROOT)")
    tr.add_argument("--scan", required=True)
    tr.add_argument("--start", type=int, required=True)
    tr.add_argument("--seed", type=int, required=True)
    tr.add_argument("--height", type=float, default=2.8)
    tr.set_defaults(func=cmd_trajectory)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
