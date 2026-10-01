#!/usr/bin/env python3
"""Regenerate the measured LaTeX tables from result JSONs, with no hand-copying.

Every number in tab:offroad, tab:fa and tab:ablation is pooled from the same place
the benchmark wrote it, so the manuscript cannot drift from the measurements. Three
rules are enforced here rather than left to care:

  * folds are pooled by SUMMING CONFUSION MATRICES, never by averaging per-fold
    mIoU. On this dataset the two differ by about five points, because a class can
    be absent from a sequence entirely (00000 has no `paved`).
  * calibration metrics (ECE, Brier, AUPRC) are averaged across folds WEIGHTED BY
    QUERY COUNT, since folds differ in size.
  * every row must come from the SAME configuration as the headline. The script
    refuses to emit a table if the runs it is given disagree on ground truth or on
    the uncertainty-source overrides, which is exactly the drift that put three
    different systems into three tables of an earlier draft.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = os.path.join(HERE, "..", "benchmark", "pool_folds.py")
PROTO = [0, 1, 2, 4, 5, 6]          # unpaved (3) is absent from RELLIS


def folds(tpl: str, n: int = 5):
    return [tpl.format(k=k) for k in range(n)]


def config_of(path: str):
    d = json.load(open(path))
    return (d.get("gt_source", "ABSENT"),
            tuple(sorted(o for o in (d.get("overrides") or [])
                         if "use_" not in o and "fusion_mode" not in o
                         and "kernel." not in o and "primitives." not in o)))


def check_same_config(groups: dict):
    """Every run in every row must share ground truth and the repair overrides."""
    seen = {}
    for name, paths in groups.items():
        for p in paths:
            if not os.path.exists(p):
                raise SystemExit(f"missing result: {p}")
            seen.setdefault(config_of(p), []).append(name)
    if len(seen) > 1:
        print("REFUSING to emit: the runs do not share one configuration.",
              file=sys.stderr)
        for cfg, who in seen.items():
            print(f"  gt={cfg[0]} repairs={cfg[1]}\n    rows: {sorted(set(who))}",
                  file=sys.stderr)
        raise SystemExit(2)
    (gt, rep), = seen.items()
    return gt, rep


def pooled(paths):
    """mIoU/Acc from pool_folds (confusions summed); calibration query-weighted."""
    out = subprocess.run([sys.executable, POOL] +
                         [f"f{k}={p}" for k, p in enumerate(paths)],
                         capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.startswith("pooled ")]
    if not line:
        raise SystemExit(f"pool_folds produced no pooled row for {paths[0]}")
    f = line[0].split()
    per_class = f[1:-2]
    miou, acc = f[-2], f[-1]
    tot, w = 0.0, {}
    for p in paths:
        m = json.load(open(p))["aggregate"]["metrics"]
        n = m["n_points"]; tot += n
        for k in ("ece", "brier_1mu", "auprc_vacuity"):
            w[k] = w.get(k, 0.0) + m[k] * n
    return dict(per_class=per_class, miou=miou, acc=acc,
                ece=100 * w["ece"] / tot, bs=100 * w["brier_1mu"] / tot,
                auprc=100 * w["auprc_vacuity"] / tot)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.expanduser(
        "~/hesfm_benchmark/results/ship_iso"))
    ap.add_argument("--kernels", default=os.path.expanduser(
        "~/hesfm_benchmark/results/kernels"))
    ap.add_argument("--headline-dir", dest="headline_dir", default=os.path.expanduser(
        "~/hesfm_benchmark/results/unc_ablation"))
    ap.add_argument("--table", required=True, choices=["fa", "ablation", "offroad"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R, K = a.results, a.kernels

    if a.table == "ablation":
        rows = [("$u^{\\mathrm{evi}}$ only",           f"{R}/abl_evi_f{{k}}.json"),
                ("$+\\,u^{\\mathrm{coh}}$",            f"{R}/abl_evi_coh_f{{k}}.json"),
                ("$+\\,u^{\\mathrm{geo}}$",            f"{R}/abl_evi_coh_geo_f{{k}}.json"),
                ("$+\\,u^{\\mathrm{tem}}$ (full, shipped)", f"{R}/full_f{{k}}.json"),
                ("$u^{\\mathrm{coh}}$ only",           f"{R}/abl_coh_only_f{{k}}.json"),
                ("$u^{\\mathrm{geo}}$ only",           f"{R}/abl_geo_only_f{{k}}.json"),
                ("$u^{\\mathrm{tem}}$ only",           f"{R}/abl_tem_only_f{{k}}.json"),
                ("DST $\\to$ weighted averaging",      f"{R}/abl_avg_f{{k}}.json")]
        cols = ("miou", "acc", "ece", "bs", "auprc")
    elif a.table == "fa":
        rows = [("\\textbf{Full} (isotropic kernel, shipped)", f"{R}/full_f{{k}}.json"),
                ("w/o metric support bound",            f"{R}/nobound_f{{k}}.json"),
                ("w/o class-partitioned clustering",    f"{R}/nocp_f{{k}}.json"),
                ("w/o conflict-driven splitting",       f"{R}/nosplit_f{{k}}.json"),
                ("kernel gate $=c_p$ (planar)",         f"{K}/planar_f{{k}}.json"),
                ("kernel gate $=\\mathrm{FA}$",         f"{a.headline_dir}/f{{k}}_imggt.json"),
                ("kernel gate $=1$ (raw ellipsoid)",    f"{K}/e2bki_f{{k}}.json")]
        cols = ("miou", "acc")
    else:
        rows = [("\\textbf{HESFM (ours)}", f"{R}/full_f{{k}}.json")]
        cols = ("miou", "acc", "bs")

    groups = {n: folds(t) for n, t in rows}
    # The gate sweep deliberately varies the kernel, so only tab:fa's kernel rows
    # are exempt from the identical-config check.
    strict = {n: p for n, p in groups.items() if "kernel gate" not in n}
    gt, rep = check_same_config(strict)
    print(f"% all rows on gt={gt}, repairs={'on' if rep else 'OFF'}")
    print(f"% pooled by summed confusions; calibration query-weighted\n")

    for name, tpl in rows:
        r = pooled(folds(tpl))
        cells = " & ".join(
            (r["miou"] if c == "miou" else r["acc"] if c == "acc"
             else f"{r[c]:.1f}") for c in cols)
        pc = " & ".join(r["per_class"]) + " & " if a.table == "offroad" else ""
        print(f"{name:46s} & {pc}{cells} \\\\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
