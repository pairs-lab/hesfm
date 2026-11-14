#!/usr/bin/env python3
"""Read, compare and tabulate result files of ``helix_sim_benchmark``.

Every result JSON and every line of a step log keeps what can differ between
two runs of the same seed (timing, load average, wall clock, paths) under the
single key ``volatile``. Two runs are *identical* when the files are equal
byte for byte once that key is dropped.

Subcommands
-----------
compare A B        compare two result JSONs, or two step or cycle logs
                   (``.jsonl``). Exit code 0 if identical apart from
                   ``volatile``, else 1. By default the texts are compared byte
                   for byte. With ``--ignore PATH`` (a dotted path, repeatable)
                   or ``--new-keys`` the parsed values are compared instead:
                   the ignored paths are dropped from both sides, and with
                   ``--new-keys`` an object member that only B has is not a
                   difference (B was written by a newer tool).
table  R [R ...]   one row per result JSON: frames, path length, C_s, C_m, K (over
                   V_obs, and over its labelled voxels; K is a mean vacuity,
                   lower is better), Cov.Rate, EpAUC, mIoU (unobserved = wrong /
                   observed only), ECE, cells and ms per frame by stage; then
                   the chance level of the vacuity AUPRC (the misclassification
                   rate), the mean cell vacuity and the share of cells above
                   0.25, the primitive gate, the evidence-bank statistics of an
                   M2 run, the step-wise AP of the vacuity (ap_vac, chance =
                   the same misclassification rate) and the C_s right after the
                   start panorama (floor). ``--tsv`` saves it.

Example
-------
    python helix_sim_results.py compare run1/scene0019_00.json run2/scene0019_00.json
    python helix_sim_results.py compare old.json new.json --new-keys --ignore provenance
    python helix_sim_results.py table runs/*.json --tsv table.tsv
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import json

VOLATILE_KEY = "volatile"

COLUMNS = ("scan", "split", "method", "model", "seed", "frames", "path_m", "full_path_m",
           "stop", "c_s", "c_m", "k", "c_m_lab", "k_lab", "cov_rate", "ep_auc", "miou",
           "miou_observed",
           "classes", "acc", "ece", "brier_1mu", "auprc_vac", "cells", "ms_render",
           "ms_semantic", "ms_mapper", "ms_snapshot", "ms_metrics", "load_start",
           # appended: uncertainty of the map, the 10 % primitive gate, the evidence bank (M2)
           "chance", "cell_vac", "cell_vac_gt025", "obs_vox_vac", "drop_pct", "ms_frame",
           "bank_miss", "bank_fallback", "angle_mean_deg", "angle_p90_deg", "range_gap_m",
           # appended: the protocol amendments (step-wise AP, the start panorama)
           "ap_vac", "floor")


# -----------------------------------------------------------------------------
# volatile
# -----------------------------------------------------------------------------

def _volatile_span(text: str, start: int) -> Tuple[int, int]:
    """Span [begin, end) of the ``"volatile": {...}`` member that starts at
    ``start`` (the index of its opening quote), including the object."""
    brace = text.index("{", start)
    depth = 0
    in_string = False
    i = brace
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "\\":
                i += 1
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    raise ValueError("unterminated volatile object")


def strip_volatile_text(text: str) -> str:
    """Remove every ``"volatile": {...}`` member from a JSON text without
    reformatting anything else (so the rest is compared byte for byte)."""
    out = []
    pos = 0
    pattern = re.compile(r'"%s"\s*:' % VOLATILE_KEY)
    while True:
        m = pattern.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        begin, end = _volatile_span(text, m.start())
        # Also drop the separator before the member (", " or ",\n  ").
        head = text[pos:begin].rstrip()
        if head.endswith(","):
            head = head[:-1]
        out.append(head)
        pos = end
    return "".join(out)


def strip_volatile(doc: Any) -> Any:
    """Parsed-JSON variant: drop every ``volatile`` key, at any depth."""
    if isinstance(doc, dict):
        return {k: strip_volatile(v) for k, v in doc.items() if k != VOLATILE_KEY}
    if isinstance(doc, list):
        return [strip_volatile(v) for v in doc]
    return doc


def compare_texts(a: str, b: str) -> Dict[str, Any]:
    """Compare two result texts (a JSON document or JSON lines)."""
    sa, sb = strip_volatile_text(a), strip_volatile_text(b)
    report: Dict[str, Any] = {"identical": sa == sb, "bytes_a": len(sa), "bytes_b": len(sb),
                              "raw_identical": a == b, "first_difference": None}
    if sa != sb:
        la, lb = sa.splitlines(), sb.splitlines()
        for i in range(max(len(la), len(lb))):
            x = la[i] if i < len(la) else "<missing>"
            y = lb[i] if i < len(lb) else "<missing>"
            if x != y:
                col = next((c for c in range(min(len(x), len(y))) if x[c] != y[c]),
                           min(len(x), len(y)))
                report["first_difference"] = {"line": i + 1, "column": col + 1,
                                              "a": x[max(0, col - 40):col + 60],
                                              "b": y[max(0, col - 40):col + 60]}
                break
    return report


def drop_path(doc: Any, dotted: str) -> None:
    """Remove the member at ``dotted`` (``a.b.c``) from a parsed document, in
    place. A path that does not exist is left alone."""
    parts = dotted.split(".")
    cur = doc
    for key in parts[:-1]:
        if not isinstance(cur, dict) or key not in cur:
            return
        cur = cur[key]
    if isinstance(cur, dict):
        cur.pop(parts[-1], None)


def structural_differences(a: Any, b: Any, new_keys_ok: bool, path: str = "",
                           differences: Optional[List[str]] = None,
                           new_keys: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    """(paths where ``a`` and ``b`` differ, paths of members only ``b`` has).

    Values are compared exactly. A member only ``b`` has is a difference
    unless ``new_keys_ok``; a member only ``a`` has always is one.
    """
    differences = [] if differences is None else differences
    new_keys = [] if new_keys is None else new_keys
    if isinstance(a, dict) and isinstance(b, dict):
        for key in a:
            where = f"{path}.{key}" if path else key
            if key not in b:
                differences.append(where + " (missing in B)")
            else:
                structural_differences(a[key], b[key], new_keys_ok, where, differences, new_keys)
        for key in b:
            if key not in a:
                where = f"{path}.{key}" if path else key
                new_keys.append(where)
                if not new_keys_ok:
                    differences.append(where + " (missing in A)")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            differences.append(f"{path} (length {len(a)} vs {len(b)})")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                structural_differences(x, y, new_keys_ok, f"{path}[{i}]", differences, new_keys)
    elif type(a) is not type(b) or a != b:
        differences.append(f"{path} ({a!r} vs {b!r})")
    return differences, new_keys


def _documents(text: str) -> List[Any]:
    """The JSON documents of a text: one document, or one per line."""
    try:
        return [json.loads(text)]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def compare_structural(a: str, b: str, ignore: Sequence[str] = (),
                       new_keys_ok: bool = False) -> Dict[str, Any]:
    """Compare the parsed values of two result texts (a JSON document or JSON
    lines) apart from ``volatile``, the ``ignore`` paths and, with
    ``new_keys_ok``, the members only ``b`` has."""
    docs_a = [strip_volatile(d) for d in _documents(a)]
    docs_b = [strip_volatile(d) for d in _documents(b)]
    differences: List[str] = []
    new_keys: List[str] = []
    if len(docs_a) != len(docs_b):
        differences.append(f"documents ({len(docs_a)} vs {len(docs_b)})")
    for i, (x, y) in enumerate(zip(docs_a, docs_b)):
        for dotted in ignore:
            drop_path(x, dotted)
            drop_path(y, dotted)
        prefix = f"line {i + 1}: " if len(docs_a) > 1 else ""
        found, new = structural_differences(x, y, new_keys_ok)
        differences.extend(prefix + d for d in found)
        new_keys.extend(new)
    # One entry per new key, whatever the line or the list index.
    names = sorted({re.sub(r"\[\d+\]", "[]", k) for k in new_keys})
    return {"identical": not differences, "mode": "structural", "documents": len(docs_a),
            "ignored": list(ignore), "new_keys_ok": new_keys_ok,
            "num_differences": len(differences), "differences": differences[:20],
            "new_keys_in_b": names}


def compare_files(path_a: str, path_b: str, ignore: Sequence[str] = (),
                  new_keys_ok: bool = False) -> Dict[str, Any]:
    with open(path_a, "r", encoding="utf-8") as f:
        a = f.read()
    with open(path_b, "r", encoding="utf-8") as f:
        b = f.read()
    if ignore or new_keys_ok:
        report = compare_structural(a, b, ignore, new_keys_ok)
    else:
        report = compare_texts(a, b)
    report["a"] = path_a
    report["b"] = path_b
    return report


# -----------------------------------------------------------------------------
# table
# -----------------------------------------------------------------------------

def _get(doc: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = doc
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def row_of(doc: Dict[str, Any]) -> Dict[str, Any]:
    """One table row from a result document."""
    final = doc.get("final", {})
    ms = _get(doc, VOLATILE_KEY, "ms", default={}) or {}
    load = _get(doc, VOLATILE_KEY, "load_average_start", default=None)
    return {
        "scan": doc.get("scan"),
        "split": doc.get("split"),
        "method": doc.get("method"),
        "model": _get(doc, "semantic_model", "model"),
        "seed": _get(doc, "provenance", "seeds", "depth_noise"),
        "frames": final.get("frames"),
        "path_m": final.get("path_length"),
        "full_path_m": _get(doc, "budget", "full_path_length"),
        "stop": _get(doc, "budget", "stop_reason"),
        "c_s": final.get("c_s"),
        "c_m": final.get("c_m"),
        "k": final.get("k"),
        "c_m_lab": final.get("c_m_labelled"),
        "k_lab": final.get("k_labelled"),
        "cov_rate": final.get("cov_rate"),
        "ep_auc": final.get("ep_auc"),
        "miou": final.get("miou"),
        "miou_observed": final.get("miou_observed"),
        "classes": final.get("miou_classes_present"),
        "acc": final.get("acc"),
        "ece": final.get("ece"),
        "brier_1mu": final.get("brier_1mu"),
        "auprc_vac": final.get("auprc_vacuity"),
        "cells": final.get("cells"),
        "ms_render": _get(ms, "render", "mean"),
        "ms_semantic": _get(ms, "semantic", "mean"),
        "ms_mapper": _get(ms, "mapper", "mean"),
        "ms_snapshot": _get(ms, "snapshot", "mean"),
        "ms_metrics": _get(ms, "metrics", "mean"),
        "load_start": load[0] if isinstance(load, list) and load else None,
        "chance": final.get("misclass_rate"),
        "cell_vac": final.get("mean_cell_vacuity"),
        "cell_vac_gt025": final.get("cell_vacuity_above_025"),
        "obs_vox_vac": final.get("mean_observed_vacuity"),
        "drop_pct": _get(doc, "protocol", "mapper", "drop_top_uncertain_pct"),
        "ms_frame": _get(ms, "per_frame_mean"),
        "bank_miss": _get(doc, "semantic_model", "miss_rate"),
        "bank_fallback": _get(doc, "semantic_model", "fallback_vertex_rate"),
        "angle_mean_deg": _get(doc, "semantic_model", "angle_gap_mean_deg"),
        "angle_p90_deg": _get(doc, "semantic_model", "angle_gap_p90_deg"),
        "range_gap_m": _get(doc, "semantic_model", "range_gap_mean_m"),
        "ap_vac": final.get("ap_vacuity"),
        "floor": _get(doc, "panorama", "c_s_after"),
    }


def _fmt(key: str, value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if key.startswith("ms_"):
            return f"{value:.1f}"
        if key in ("path_m", "full_path_m", "load_start", "angle_mean_deg", "angle_p90_deg"):
            return f"{value:.2f}"
        return f"{value:.4f}"
    return str(value)


def format_table(rows: Sequence[Dict[str, Any]], columns: Sequence[str] = COLUMNS,
                 sep: str = "\t") -> str:
    lines = [sep.join(columns)]
    for r in rows:
        lines.append(sep.join(_fmt(c, r.get(c)) for c in columns))
    return "\n".join(lines) + "\n"


def load_rows(paths: Sequence[str]) -> List[Dict[str, Any]]:
    rows = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            rows.append(row_of(json.load(f)))
    return rows


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare", help="compare two results apart from the volatile key")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--ignore", action="append", default=[], metavar="PATH",
                   help="dotted path dropped from both sides before comparing (repeatable); "
                        "switches to a comparison of the parsed values")
    c.add_argument("--new-keys", action="store_true",
                   help="an object member that only B has is not a difference; switches to "
                        "a comparison of the parsed values")
    t = sub.add_parser("table", help="one row per result JSON")
    t.add_argument("results", nargs="+")
    t.add_argument("--tsv", default=None, help="also write the table to this file")
    args = ap.parse_args(argv)

    if args.command == "compare":
        report = compare_files(args.a, args.b, args.ignore, args.new_keys)
        print(json.dumps(report, indent=1))
        return 0 if report["identical"] else 1

    table = format_table(load_rows(args.results))
    sys.stdout.write(table)
    if args.tsv:
        with open(args.tsv, "w", encoding="utf-8") as f:
            f.write(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
