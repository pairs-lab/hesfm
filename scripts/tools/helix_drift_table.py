#!/usr/bin/env python3
"""
Drift table of the HELIX paper: the planner with and without its landmark tiers
(P1 loop closure, P2 re-observation) at each simulated drift level.

Inputs are the episodes CSV of scripts/benchmark/helix_sim_summarize.py (run on
the grid roots of both methods at every drift level) and the grid roots
themselves (for the executed goals per tier, from each result's policy
counters). Pairs are (scan, start, seed); the interval is Student t over the
per-room means of the paired differences (df = rooms - 1), as in the
summarizer.

    helix_drift_table.py --episodes test_drift_episodes.csv --root runs/test \\
        --level 0:hx-q0:abl34-q0 --level 0.0125:hx:abl34 --level 0.025:hx-q025:abl34-q025 \\
        --out paper/results --name test_drift

Writes <name>_table.tex (booktabs tabular) and <name>_table.csv.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
from typing import Dict, List, Optional, Tuple

from scipy.stats import t as tdist


def room_of(scan: str) -> str:
    return re.sub(r"_\d+$", "", scan)


def load(episodes: str) -> Dict[str, Dict[Tuple[str, str, str], dict]]:
    by: Dict[str, Dict[Tuple[str, str, str], dict]] = {}
    with open(episodes, newline="") as f:
        for e in csv.DictReader(f):
            by.setdefault(e["tag"], {})[(e["scan"], e["start"], e["seed"])] = e
    return by


def num(e: dict, key: str) -> Optional[float]:
    v = e.get(key, "")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def mean_of(rows: Dict[Tuple[str, str, str], dict], key: str) -> Tuple[Optional[float], int]:
    vals = [num(e, key) for e in rows.values()]
    vals = [v for v in vals if v is not None]
    return (st.mean(vals) if vals else None), len(vals)


def paired(a: Dict, b: Dict, key: str):
    rooms: Dict[str, List[float]] = {}
    for k, ea in a.items():
        eb = b.get(k)
        if eb is None:
            continue
        va, vb = num(ea, key), num(eb, key)
        if va is None or vb is None:
            continue
        rooms.setdefault(room_of(k[0]), []).append(va - vb)
    diffs = [x for v in rooms.values() for x in v]
    if not diffs:
        return None
    means = [st.mean(v) for v in rooms.values()]
    k = len(means)
    point = st.mean(diffs)
    if k < 2:
        return point, None, None, len(diffs), k
    centre = st.mean(means)
    half = float(tdist.ppf(0.975, k - 1)) * st.stdev(means) / math.sqrt(k)
    return point, centre - half, centre + half, len(diffs), k


def tier_goals(root: str, tag: str) -> Tuple[Dict[str, float], int]:
    total: Dict[str, float] = {}
    n = 0
    for path in glob.glob(os.path.join(root, tag, "*", "*.json")):
        with open(path) as f:
            doc = json.load(f)
        if "final" not in doc:
            continue
        counters = ((doc.get("policy") or {}).get("parameters") or {}).get("counters") or {}
        n += 1
        for k, v in (counters.get("executed_by_tier") or {}).items():
            total[k] = total.get(k, 0.0) + float(v)
    return ({k: v / n for k, v in total.items()} if n else {}), n


def fmt(v: Optional[float], d: int = 3, signed: bool = False) -> str:
    if v is None:
        return "--"
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s.replace("-", "$-$")


def fmt_ci(p, d: int = 3) -> str:
    if p is None:
        return "--"
    point, lo, hi = p[0], p[1], p[2]
    s = fmt(point, d, True)
    if lo is not None:
        s += f" [{fmt(lo, d, True)}, {fmt(hi, d, True)}]"
        if lo > 0 or hi < 0:
            s = "\\textbf{" + s + "}"
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--root", required=True, help="grid root holding one directory per tag")
    ap.add_argument("--level", action="append", required=True,
                    help="Q:HELIX_TAG:ABLATION_TAG, in display order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    by = load(args.episodes)
    rows = []
    for spec in args.level:
        q, hx, ab = spec.split(":")
        goals, n_goals = tier_goals(args.root, hx)
        rows.append({
            "q": q,
            "episodes": len(by[hx]),
            "p1": goals.get("loop_closure", 0.0),
            "p2": goals.get("object_reobservation", 0.0),
            "cov_hx": mean_of(by[hx], "cov_rate")[0],
            "cov_ab": mean_of(by[ab], "cov_rate")[0],
            "d_cov": paired(by[hx], by[ab], "cov_rate"),
            "drift20_hx": mean_of(by[hx], "drift_at_20"),
            "drift20_ab": mean_of(by[ab], "drift_at_20"),
            "d_drift20": paired(by[hx], by[ab], "drift_at_20"),
            "d_ate": paired(by[hx], by[ab], "ate"),
        })
    os.makedirs(args.out, exist_ok=True)
    tex = os.path.join(args.out, f"{args.name}_table.tex")
    with open(tex, "w") as f:
        f.write(f"% generated by scripts/tools/helix_drift_table.py from {os.path.basename(args.episodes)}; do not edit by hand\n")
        f.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        f.write("$q_{xy}$ [m$^2$/m] & P1 / P2 goals & Cov.Rate & $\\Delta$Cov.Rate [95\\,\\% CI] & "
                "error at 20\\,m [m] & $\\Delta$error at 20\\,m [95\\,\\% CI] \\\\\n\\midrule\n")
        for r in rows:
            d20 = r["drift20_hx"]
            f.write(" & ".join([
                r["q"],
                f"{r['p1']:.2f} / {r['p2']:.2f}",
                fmt(r["cov_hx"]),
                fmt_ci(r["d_cov"]),
                fmt(d20[0]) + (f" [{d20[1]}/{r['episodes']}]" if d20[1] != r["episodes"] else ""),
                fmt_ci(r["d_drift20"]),
            ]) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    out_csv = os.path.join(args.out, f"{args.name}_table.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q_xy", "episodes", "p1_goals", "p2_goals", "cov_rate_helix", "cov_rate_ablation",
                    "d_cov", "d_cov_lo", "d_cov_hi", "drift20_helix", "drift20_n", "drift20_ablation",
                    "d_drift20", "d_drift20_lo", "d_drift20_hi", "d_ate", "d_ate_lo", "d_ate_hi"])
        for r in rows:
            def trio(p):
                return ["", "", ""] if p is None else [p[0], p[1], p[2]]
            w.writerow([r["q"], r["episodes"], r["p1"], r["p2"], r["cov_hx"], r["cov_ab"]]
                       + trio(r["d_cov"]) + [r["drift20_hx"][0], r["drift20_hx"][1], r["drift20_ab"][0]]
                       + trio(r["d_drift20"]) + trio(r["d_ate"]))
    print(f"wrote {tex}\nwrote {out_csv}")


if __name__ == "__main__":
    main()
