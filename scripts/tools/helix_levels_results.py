#!/usr/bin/env python3
"""
Results of the HELIX methods on the three Gazebo test worlds (easy, medium, hard), as paper
artifacts: one table (rows grouped by world) and one figure (coverage over the mission time, one
panel per world).

Input: the grid written by run_helix_sim_grid.sh, one root per world and run label
(<runs>/<world>/<label>/<episode>/<result>.json, the step log next to it), and per world the group
CSV of helix_sim_summarize.py (--csv) for the pooled mIoU. Every number comes from these files.

Statistics. A world is one scene, so the TEST-2 interval over rooms does not exist. The unit is a
start pose: the two seeds of a start are averaged first, and the paired difference to HELIX-T gets
a Student t interval over the 5 start means (df = 4) and a paired t test. The baselines of the
TEST-2 family (nearest frontier, FUEL-style, random walk) are Holm-adjusted per world; the other
rows carry no p. Higher is better for every metric.

    helix_levels_results.py --runs <r3_levels> --groups easy=<csv> --groups medium=<csv> \\
        --groups hard=<csv> --out paper/results --name levels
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
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helix_results_to_paper import (COLUMN_IN, episode_curve, label_style,  # noqa: E402
                                    setup_matplotlib, t_quantile)

WORLDS = (("easy", "Easy"), ("medium", "Medium"), ("hard", "Hard"))
ROOMS = {"easy": "one room", "medium": "three rooms", "hard": "eight rooms"}
# display label, run label, policy (the names of Table tab:test2). The entropy variant of TEST-2 is
# not run here: with ground-truth semantics the vacuity is flat (0.1 on every observed voxel), so
# vacuity vs entropy would not test the evidential signal; the Holm family keeps the other three.
METHODS = (("HELIX-T", "T-h2", "helix_full"),
           ("Nearest frontier", "T-nf", "nearest_frontier"),
           ("FUEL-style", "T-fs", "fuel_style"),
           ("Random walk (oracle)", "T-rnd", "random"),
           ("Random lattice", "T-lru", "abl_p3p4"),
           ("HELIX (exp.~1)", "T-hx1", "helix_full"),
           # post-hoc diagnostic, added after the hard results: the TEST-2 ablation without P1 and P2
           ("w/o landmark tiers (post-hoc)", "T-h2-nt", "abl_p3p4"))
REFERENCE = "T-h2"
FAMILY = ("T-nf", "T-fs", "T-rnd")
COMPLETED = ("budget_time", "no_goal")       # stops that are not a failure (summarizer convention)
GIT_HASH = ""                                 # --git-hash: every result must carry it (the frozen binary)


def load_episodes(runs: str, world: str, tag: str, policy: str) -> Dict[Tuple[int, int], dict]:
    """(start, seed) -> the metrics of one episode"""
    out = {}
    for path in sorted(glob.glob(os.path.join(runs, world, tag, "*", "*.json"))):
        with open(path) as f:
            doc = json.load(f)
        if doc.get("tag") != tag or (doc.get("policy") or {}).get("name") != policy:
            raise SystemExit(f"{path}: tag {doc.get('tag')} policy {doc.get('policy', {}).get('name')}, "
                             f"expected {tag} {policy}")
        if GIT_HASH and not str((doc.get("provenance") or {}).get("git_hash", "")).startswith(GIT_HASH):
            raise SystemExit(f"{path}: git hash {(doc.get('provenance') or {}).get('git_hash')}, expected {GIT_HASH}")
        final, ex = doc["final"], doc["executor"]
        code_file = os.path.join(os.path.dirname(path), "exit_code")
        code = ""
        if os.path.exists(code_file):
            with open(code_file) as f:
                code = f.read().strip()
        plans = []                                     # planning time of each cycle [ms]
        types: Dict[str, int] = {}                     # goal type (tier) of each cycle
        cycles = path[:-len(".json")] + ".cycles.jsonl"
        if os.path.exists(cycles):
            with open(cycles) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        ms = (rec.get("volatile") or {}).get("ms") or {}
                        if "plan" in ms:
                            plans.append(float(ms["plan"]))
                        types[str(rec.get("type"))] = types.get(str(rec.get("type")), 0) + 1
        wall = float("nan")                            # wall time of the episode [s] (grid log line)
        log = os.path.join(os.path.dirname(path), "episode.log")
        if os.path.exists(log):
            with open(log) as f:
                m = re.search(r"^# exit \S+ after ([0-9.]+) s", f.read(), flags=re.M)
            if m:
                wall = float(m.group(1))
        agg = (doc.get("aggregate") or {}).get("metrics") or {}
        out[(int(doc["start_index"]), int(doc["seed"]))] = {
            "auc": float(final["cov_time_auc"]), "c_s": float(final["c_s"]),
            "horizon": float(final["time_range_s"]), "stop": ex.get("stop_reason"),
            "motions": int(ex["motions"]), "path": float(ex["path_length"]), "turn": float(ex["turn"]),
            "exit": code, "plan_ms_median": float(np.median(plans)) if plans else float("nan"),
            "plan_ms_max": max(plans) if plans else float("nan"), "wall_s": wall, "goal_types": types,
            "map_box_ok": bool((final.get("snapshot_check") or {}).get("matches_map", True)),
            "confusion": agg.get("confusion"), "unobserved_gt": agg.get("unobserved_gt"),
            "scored": agg.get("miou_protocol_classes"), "classes": doc.get("class_names"),
            "steps": path[:-len(".json")] + ".steps.jsonl"}
    return out


def class_iou(eps: Dict[Tuple[int, int], dict]):
    """pooled IoU per scored class over a method's episodes (confusion matrices and unobserved
    ground truth summed, unobserved = wrong), its mean over the classes with ground truth, the
    class names and the ground-truth voxels per class; None without confusion matrices"""
    first = next(iter(eps.values()))
    if first["confusion"] is None or first["classes"] is None:
        return None
    n = len(first["classes"])
    conf, unobs = np.zeros((n, n)), np.zeros(n)
    for v in eps.values():
        conf += np.asarray(v["confusion"], float).reshape(n, n)
        unobs += np.asarray(v["unobserved_gt"], float)
    tp, gt = np.diag(conf), conf.sum(1) + unobs
    iou = tp / np.maximum(gt + conf.sum(0) - tp, 1.0)
    present = [c for c in first["scored"] if gt[c] > 0]
    return float(np.mean(iou[present])), {first["classes"][c]: (float(iou[c]), int(gt[c])) for c in present}


def start_means(values: Dict[Tuple[int, int], float]) -> np.ndarray:
    """mean over the seeds of each start, in start order"""
    by_start: Dict[int, List[float]] = {}
    for (start, _), v in values.items():
        by_start.setdefault(start, []).append(v)
    return np.array([np.mean(v) for _, v in sorted(by_start.items())])


def paired(ref: Dict, eps: Dict, key: str) -> dict:
    """paired difference eps - ref of one metric: mean, 95 % t interval and two-sided p over the
    start means; `ahead` = pairs in which the method is ahead of the reference"""
    from scipy.stats import t as student
    units = sorted(set(ref) & set(eps))
    diff = {u: eps[u][key] - ref[u][key] for u in units}
    m = start_means(diff)
    k = len(m)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(k)) if k >= 2 else float("nan")
    half = t_quantile(k - 1) * se if k >= 2 else float("nan")
    if k < 2:
        p = float("nan")
    elif se > 0:
        p = float(2 * student.sf(abs(mean / se), k - 1))
    else:                                         # the same difference at every start
        p = 1.0 if mean == 0 else 0.0
    return {"pairs": len(units), "starts": k, "mean": mean, "lo": mean - half, "hi": mean + half, "p": p,
            "ahead": sum(v > 0 for v in diff.values()), "behind": sum(v < 0 for v in diff.values())}


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p: sorted ascending, p(i) (m - i + 1), made monotone, capped at 1"""
    order = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, key in enumerate(order):
        run = max(run, min(1.0, ps[key] * (len(order) - i)))
        out[key] = run
    return out


def read_groups(path: str) -> Dict[Tuple[str, str], dict]:
    with open(path) as f:
        return {(r["policy"], r["tag"]): r for r in csv.DictReader(f)}


def fmt(v: float, digits: int = 3, signed: bool = False) -> str:
    if v is None or not math.isfinite(v):
        return "--"
    s = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return s.replace("-", "$-$")


def analyse(runs: str, groups: Dict[str, str], horizons: Dict[str, float]) -> List[dict]:
    rows = []
    for world, _ in WORLDS:
        eps = {tag: load_episodes(runs, world, tag, pol) for _, tag, pol in METHODS}
        grp = read_groups(groups[world])
        ref = eps[REFERENCE]
        pairs = {tag: paired(ref, eps[tag], "auc") for _, tag, _ in METHODS if tag != REFERENCE}
        adj = holm({tag: pairs[tag]["p"] for tag in FAMILY})
        for label, tag, pol in METHODS:
            e = eps[tag]
            if not e:
                raise SystemExit(f"{world} {tag}: no episodes under {runs}")
            bad = [h for h in (v["horizon"] for v in e.values()) if abs(h - horizons[world]) > 1e-6]
            if bad:
                raise SystemExit(f"{world} {tag}: time range {bad[0]} s, expected {horizons[world]} s")
            g = grp.get((pol, tag))
            if g is None:
                raise SystemExit(f"{world}: no group {pol}:{tag} in {groups[world]}")
            auc = np.array([v["auc"] for v in e.values()])
            # independent check: the summarizer's mean must match the result files read here
            if abs(float(g["cov_time_auc_mean"]) - auc.mean()) > 1e-5 or int(g["n"]) != len(e):
                raise SystemExit(f"{world} {tag}: summarizer {g['cov_time_auc_mean']} (n {g['n']}) "
                                 f"vs result files {auc.mean():.6f} (n {len(e)})")
            ci = class_iou(e)
            # and its pooled mIoU must match the one pooled here from the confusion matrices
            if ci is not None and abs(ci[0] - float(g["miou_pooled"])) > 1e-4:
                raise SystemExit(f"{world} {tag}: summarizer mIoU {g['miou_pooled']} vs {ci[0]:.6f} pooled here")
            pr = pairs.get(tag)
            rows.append({
                "class_iou": ci[1] if ci else {},
                "world": world, "label": label, "tag": tag, "policy": pol, "n": len(e),
                "horizon_s": horizons[world], "miou_pooled": float(g["miou_pooled"]),
                "cov_time_auc": float(auc.mean()), "cov_time_auc_std": float(auc.std(ddof=1)) if len(auc) > 1 else float("nan"),
                "c_s_end": float(np.mean([v["c_s"] for v in e.values()])),
                "motions": float(np.mean([v["motions"] for v in e.values()])),
                "path_m": float(np.mean([v["path"] for v in e.values()])),
                # the median over the episodes of each episode's median (as Sec. runtime of the paper)
                "plan_ms_median": float(np.median([v["plan_ms_median"] for v in e.values()])),
                "plan_s_max": float(max(v["plan_ms_max"] for v in e.values())) / 1000.0,
                "wall_s_mean": float(np.nanmean([v["wall_s"] for v in e.values()])),
                "early_stops": sum(v["stop"] != "budget_time" for v in e.values()),
                # a failure: a stop that is not a completion, a non-zero exit, or a map that the
                # planner view disagrees with (the binary's snapshot check: the map box too small)
                "failed": sum(v["stop"] not in COMPLETED or v["exit"] not in ("", "0") or not v["map_box_ok"]
                              for v in e.values()),
                "goals": sum(sum(v["goal_types"].values()) for v in e.values()),
                "loop_closure_share": (sum(v["goal_types"].get("loop_closure", 0) for v in e.values())
                                       / max(1, sum(sum(v["goal_types"].values()) for v in e.values()))),
                "d_auc": pr["mean"] if pr else None, "d_auc_lo": pr["lo"] if pr else None,
                "d_auc_hi": pr["hi"] if pr else None, "d_auc_p": pr["p"] if pr else None,
                "d_auc_p_holm": adj.get(tag), "ahead": pr["ahead"] if pr else None,
                "pairs": pr["pairs"] if pr else None, "starts": pr["starts"] if pr else None})
    return rows


def write_class_iou(rows: List[dict], out: str, name: str) -> None:
    """pooled IoU per class, world and method (the mIoU is their mean: every class weighs the same,
    while C_s weighs the surface, so walls and floors dominate it)"""
    path = os.path.join(out, f"{name}_class_iou.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["world", "label", "tag", "class", "gt_voxels", "iou"])
        for r in rows:
            for cls, (iou, gt) in r["class_iou"].items():
                w.writerow([r["world"], r["label"], r["tag"], cls, gt, f"{iou:.6f}"])
    print(f"wrote {path}")


def write_table(rows: List[dict], out: str, name: str) -> None:
    stem = os.path.join(out, f"{name}_main_table")
    cols = ["world", "label", "tag", "policy", "n", "horizon_s", "miou_pooled", "cov_time_auc", "cov_time_auc_std",
            "c_s_end", "motions", "path_m", "plan_ms_median", "plan_s_max", "wall_s_mean", "early_stops", "failed",
            "goals", "loop_closure_share",
            "d_auc", "d_auc_lo", "d_auc_hi", "d_auc_p",
            "d_auc_p_holm", "ahead", "pairs", "starts"]
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r[c] is None else (f"{r[c]:.6f}" if isinstance(r[c], float) else r[c]) for c in cols])
    lines = ["% generated by scripts/tools/helix_levels_results.py from the result files and the summarizer "
             "group CSVs; do not edit by hand",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r"World & Method & $C_s(T)$ $\uparrow$ & mIoU $\uparrow$ & CovTimeAUC $\uparrow$ & "
             r"$\Delta$AUC [95\,\% CI] & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for k, (world, title) in enumerate(WORLDS):
        wr = [r for r in rows if r["world"] == world]
        best = {key: max(r[key] for r in wr) for key in ("c_s_end", "miou_pooled", "cov_time_auc")}
        if k:
            lines.append(r"\midrule")
        for i, r in enumerate(wr):
            def b(key, text):
                return rf"\textbf{{{text}}}" if abs(r[key] - best[key]) < 5e-4 else text
            head = {0: title, 1: rf"$T = {int(r['horizon_s'])}$\,s"}.get(i, "")
            name = r["label"] + (" (ref.)" if r["tag"] == REFERENCE else "")
            if r["d_auc"] is None:
                diff, p = "--", "--"
            else:
                diff = f"{fmt(r['d_auc'], signed=True)} [{fmt(r['d_auc_lo'], signed=True)}, {fmt(r['d_auc_hi'], signed=True)}]"
                passes = (r["d_auc_p_holm"] is not None and r["d_auc_p_holm"] < 0.05) or \
                    (r["d_auc_p_holm"] is None and (r["d_auc_lo"] > 0 or r["d_auc_hi"] < 0))
                diff = rf"\textbf{{{diff}}}" if passes else diff
                ph = r["d_auc_p_holm"]
                p = "--" if ph is None else ("$<$0.001" if ph < 0.001 else fmt(ph))
            auc = f"{r['cov_time_auc']:.3f}\\,$\\pm$\\,{r['cov_time_auc_std']:.3f}"
            lines.append(f"{head} & {name} & {b('c_s_end', fmt(r['c_s_end']))} & {b('miou_pooled', fmt(r['miou_pooled']))} & "
                         f"{b('cov_time_auc', auc)} & {diff} & {p} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(stem + ".tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {stem}.tex, .csv")


def write_curves(runs: str, rows: List[dict], out: str, name: str, step: float = 1.0) -> None:
    plt = setup_matplotlib()
    width = 7.16                                  # IEEEtran \textwidth (516 pt)
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.25), sharey=True)
    out_rows = []
    for ax, (world, title) in zip(axes, WORLDS):
        horizon = next(r["horizon_s"] for r in rows if r["world"] == world)
        grid = np.linspace(0.0, horizon, int(round(horizon / step)) + 1)
        for label, tag, pol in METHODS:
            e = load_episodes(runs, world, tag, pol)
            curves = {u: episode_curve(v["steps"], grid, "time") for u, v in e.items()}
            by_start: Dict[int, List[np.ndarray]] = {}
            for (start, _), c in curves.items():
                by_start.setdefault(start, []).append(c)
            means = np.stack([np.mean(np.stack(v), axis=0) for _, v in sorted(by_start.items())])
            mean = means.mean(axis=0)
            k = means.shape[0]
            half = t_quantile(k - 1) * means.std(axis=0, ddof=1) / math.sqrt(k) if k >= 2 else np.zeros_like(mean)
            color, style = label_style(tag)
            ax.plot(grid, mean, color=color, linestyle=style, label=label.replace("~", " "))
            ax.fill_between(grid, mean - half, mean + half, color=color, alpha=0.12, linewidth=0)
            for x, a, lo, hi in zip(grid, mean, mean - half, mean + half):
                out_rows.append([world, label, tag, f"{x:.1f}", f"{a:.6f}", f"{lo:.6f}", f"{hi:.6f}", k, len(e)])
        ax.set_xlim(0, horizon)
        ax.set_xticks(np.linspace(0, horizon, 5))
        ax.set_title(f"{title}: {ROOMS[world]}")
        ax.set_xlabel("mission time [s]")
        ax.grid(True, color="#DDDDDD", linewidth=0.4)
    axes[0].set_ylabel(r"surface coverage $C_s$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, handlelength=2.6,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
    fig.tight_layout(pad=0.3, rect=(0, 0.17, 1, 1), w_pad=1.2)
    stem = os.path.join(out, f"{name}_curves_time")
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem + ".png", bbox_inches="tight", pad_inches=0.02)
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["world", "label", "tag", "t_s", "mean", "ci_lo", "ci_hi", "starts", "episodes"])
        w.writerows(out_rows)
    print(f"wrote {stem}.pdf, .png, .csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="root with <world>/<label>/<episode>/ results")
    ap.add_argument("--groups", action="append", required=True, metavar="WORLD=CSV",
                    help="group CSV of helix_sim_summarize.py --csv for one world")
    ap.add_argument("--horizon", action="append", default=[], metavar="WORLD=SECONDS",
                    help="mission time of a world (default easy 120, medium 240, hard 360)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="levels")
    ap.add_argument("--git-hash", default="", help="the git hash (prefix) every result must carry")
    args = ap.parse_args()
    global GIT_HASH
    GIT_HASH = args.git_hash
    groups = dict(g.split("=", 1) for g in args.groups)
    horizons = {"easy": 120.0, "medium": 240.0, "hard": 360.0}
    horizons.update({k: float(v) for k, v in (h.split("=", 1) for h in args.horizon)})
    os.makedirs(args.out, exist_ok=True)
    rows = analyse(args.runs, groups, horizons)
    write_table(rows, args.out, args.name)
    write_class_iou(rows, args.out, args.name)
    write_curves(args.runs, rows, args.out, args.name)
    for r in rows:
        d = "" if r["d_auc"] is None else (f"  d {r['d_auc']:+.3f} [{r['d_auc_lo']:+.3f}, {r['d_auc_hi']:+.3f}]"
                                           f" p {r['d_auc_p']:.3f} holm {r['d_auc_p_holm'] if r['d_auc_p_holm'] is None else round(r['d_auc_p_holm'], 3)}"
                                           f" ahead {r['ahead']}/{r['pairs']}")
        print(f"{r['world']:6s} {r['label']:22s} n {r['n']:2d} C_s {r['c_s_end']:.3f} mIoU {r['miou_pooled']:.3f} "
              f"AUC {r['cov_time_auc']:.3f}+-{r['cov_time_auc_std']:.3f} early {r['early_stops']} failed {r['failed']}{d}")


if __name__ == "__main__":
    main()
