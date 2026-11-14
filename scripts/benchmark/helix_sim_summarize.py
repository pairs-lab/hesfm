#!/usr/bin/env python3
"""Summarize a grid of ``helix_sim_benchmark run`` results.

Reads every result JSON under one or more roots (the layout written by
``run_helix_sim_grid.sh``, or any directory of results) and prints

1. one row per group = (policy, semantic model, extra grouping keys found in
   the results, such as a drift level or the grid label): N, mean +- std of
   Cov.Rate, EpAUC, final C_s, path length and planning steps, the count of
   stuck / failed / missing episodes, and the POOLED mIoU;
2. when two policies share (scan, start, seed) inside the same model and
   extra keys: the paired difference ``policy - reference`` of Cov.Rate,
   EpAUC and final C_s with a hierarchical bootstrap 95 % interval.

Conventions
-----------
* Higher is better for Cov.Rate, EpAUC, C_s and mIoU.
* An episode that ended early (stuck, wall-clock cap) is NEVER dropped: its
  Cov.Rate and EpAUC already carry the last value forward to the end of the
  integration range (``helix_sim::pathAverage``), and it is counted under
  ``stuck`` / ``failed``. ``failed`` = every stop that is not a budget (it
  includes ``stuck``).
* An episode that is expected (a row of ``grid_manifest.tsv``) but has no
  result is listed and counted under ``missing``. It has no curve, so it
  cannot enter a mean; the count says how many a mean is short of.
* mIoU is pooled, never averaged: the confusion matrices
  (``aggregate.metrics.confusion``, row-major gt*C+pred over observed queries)
  and ``unobserved_gt`` of the group's episodes are summed, exactly the layout
  ``pool_folds.py`` pools, and the IoU is taken once over the sum. The primary
  number counts an unobserved query as wrong; the observed-only number is
  secondary. The mean is over the scored protocol classes that have ground
  truth in the pooled group.
* Hierarchical bootstrap: the unit is a start pose. Seeds of one (scan,
  start) are averaged first; a replicate resamples the rooms (``sceneXXXX``,
  rescans share a room) with replacement and then the starts inside each
  drawn room with replacement; the statistic is the mean over the drawn
  starts. The interval is the 2.5-97.5 percentile range. Seeded.

* Shared layers (results that carry a ``layers`` block): a second group table
  gives the mean ATE_sim (RMSE over frames of the planar distance between the
  estimated and the true position, lower is better), the confirmed landmarks,
  the loop-closure events, the robot corrections and the fallback rotations.
* ``--episode-table`` prints one row per episode: the executed goals by type,
  the goals the executor rejected by reason, the candidates the HELIX planner
  dropped as the robot's own pose (``at robot``), the clusters the target
  memory skipped summed over the planning steps (``blocked``), the free voxels
  of the free-space layer outside the floor footprint of the scan against all
  its free voxels (``free outside``, a ground-truth diagnostic), the fallback
  rotations, the landmark and drift numbers, and the median planner time per
  cycle (read from the ``.cycles.jsonl`` next to the result; volatile).

Usage
-----
    helix_sim_summarize.py ROOT [ROOT ...] [--csv groups.csv]
        [--episodes-csv episodes.csv] [--pairs-csv pairs.csv]
        [--reference helix_full] [--bootstrap 2000] [--seed 0]
        [--group-key dotted.path ...] [--episode-table]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pool_folds import iou_from  # noqa: E402

MANIFEST_NAME = "grid_manifest.tsv"
BUDGET_STOPS = ("budget_path", "budget_steps", "trajectory_end")
PAIR_METRICS = ("cov_rate", "ep_auc", "c_s")
# Per-episode numbers of the shared layers that get a group mean.
LAYER_METRICS = ("ate", "final_drift", "landmarks", "max_landmark_var", "lc_events",
                 "robot_corrections", "fallbacks", "plan_ms_median")

# Extra grouping keys looked for in a result: (column name, dotted path).
DEFAULT_GROUP_KEYS = (
    ("drift_q_xy", "drift.q_xy"),
    ("drift_q_xy", "drift_q_xy"),
    ("drift_q_xy", "executor_config.drift_q_xy"),
    ("drift_q_xy", "protocol.drift.q_xy"),
    ("tag", "tag"),
)


# -----------------------------------------------------------------------------
# reading
# -----------------------------------------------------------------------------

def _get(doc: Any, path: str, default: Any = None) -> Any:
    cur = doc
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def room_of(scan: str) -> str:
    """``scene0019_01`` -> ``scene0019`` (rescans share the room)."""
    return scan.rsplit("_", 1)[0] if "_" in scan else scan


def find_result_files(roots: Sequence[str]) -> List[str]:
    """Every ``*.json`` under the roots, sorted (a file given directly is kept)."""
    found = []
    for root in roots:
        if os.path.isfile(root):
            found.append(root)
            continue
        for directory, subdirs, files in os.walk(root):
            subdirs.sort()
            for name in sorted(files):
                if name.endswith(".json"):
                    found.append(os.path.join(directory, name))
    return sorted(set(found))


def load_result(path: str) -> Optional[Dict[str, Any]]:
    """The document if ``path`` is a simulator episode result, else None."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("tool") != "helix_sim_benchmark":
        return None
    if "final" not in doc or "method" not in doc:
        return None
    return doc


def median_plan_ms(result_path: str) -> Optional[float]:
    """Median planner time per cycle [ms] from the cycle log next to a result."""
    if not result_path.endswith(".json"):
        return None
    cycles = result_path[:-len(".json")] + ".cycles.jsonl"
    values = []
    try:
        with open(cycles, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    ms = _get(json.loads(line), "volatile.ms.plan")
                    if isinstance(ms, (int, float)):
                        values.append(float(ms))
    except (OSError, ValueError):
        return None
    return float(np.median(values)) if values else None


def at_robot_rejections(doc: Dict[str, Any]) -> Optional[int]:
    """Candidates a HELIX planner dropped as the robot's own pose, over all
    tiers and planning steps; None for a policy or a result without them."""
    tiers = _get(doc, "policy.parameters.counters.tiers")
    if not isinstance(tiers, dict):
        return None
    counts = [_get(t, "rejected.at_robot") for t in tiers.values()]
    counts = [c for c in counts if isinstance(c, (int, float))]
    return int(sum(counts)) if counts else None


def episode_of(doc: Dict[str, Any], path: str,
               group_keys: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """One flat episode record from a result document."""
    final = doc.get("final", {})
    stop = _get(doc, "executor.stop_reason") or _get(doc, "budget.stop_reason") or "unknown"
    stuck = bool(_get(doc, "executor.stuck", False)) or stop == "stuck"
    extras: Dict[str, Any] = {}
    for column, dotted in group_keys:
        if column in extras:
            continue
        value = _get(doc, dotted)
        if value is not None and not isinstance(value, (dict, list)):
            extras[column] = value
    exit_code = None
    exit_path = os.path.join(os.path.dirname(path), "exit_code")
    if os.path.isfile(exit_path):
        try:
            with open(exit_path, "r", encoding="utf-8") as f:
                exit_code = int(f.read().strip())
        except (OSError, ValueError):
            exit_code = None
    scan = str(doc.get("scan"))
    metrics = _get(doc, "aggregate.metrics", {}) or {}
    steps = _get(doc, "executor.steps")
    return {
        "path": path,
        "scan": scan,
        "room": room_of(scan),
        "split": doc.get("split"),
        "start": doc.get("start_index", -1),
        "seed": doc.get("seed", _get(doc, "provenance.seeds.depth_noise", -1)),
        "policy": str(doc.get("method")),
        "model": str(_get(doc, "semantic_model.model", "unknown")),
        "extras": extras,
        "cov_rate": final.get("cov_rate"),
        "ep_auc": final.get("ep_auc"),
        "c_s": final.get("c_s"),
        "path_m": final.get("path_length"),
        "steps": steps if steps is not None else final.get("frames"),
        "frames": final.get("frames"),
        "stop": stop,
        "stuck": stuck,
        "failed": stuck or stop not in BUDGET_STOPS,
        "exit_code": exit_code,
        "miou_episode": final.get("miou"),
        "wall_s": _get(doc, "volatile.wall_seconds"),
        "confusion": metrics.get("confusion"),
        "unobserved_gt": metrics.get("unobserved_gt"),
        "miou_classes": metrics.get("miou_protocol_classes"),
        # goals
        "goals_by_type": _get(doc, "executor.executed_by_type", {}) or {},
        "rejected": _get(doc, "executor.rejected_by_reason", {}) or {},
        # ground-truth diagnostic: why the not_navigable goals were not navigable
        "not_navigable_cause": _get(doc, "executor.not_navigable_cause", {}) or {},
        "fallbacks": _get(doc, "executor.fallback_rotations"),
        # hover fixes (absent in results written before them)
        "at_robot": at_robot_rejections(doc),
        "blocked_clusters": _get(doc, "policy.parameters.target_memory.blocked_clusters"),
        "blocked_targets": _get(doc, "policy.parameters.target_memory.blocked"),
        "carve_no_return": _get(doc, "layers.free_space.carve_no_return"),
        "free_voxels": _get(doc, "free_space_footprint.free_voxels"),
        "free_outside": _get(doc, "free_space_footprint.outside_footprint"),
        "band_free_voxels": _get(doc, "free_space_footprint.band_free_voxels"),
        "band_free_outside": _get(doc, "free_space_footprint.band_outside_footprint"),
        # shared layers (absent in results written before the layers existed)
        "has_layers": isinstance(doc.get("layers"), dict),
        "ate": _get(doc, "layers.drift.ate"),
        "final_drift": _get(doc, "layers.drift.final_position_error"),
        "landmarks": _get(doc, "layers.objects.landmarks"),
        "max_landmark_var": _get(doc, "layers.objects.max_landmark_variance"),
        "lc_events": _get(doc, "layers.objects.loop_closure_events"),
        "robot_corrections": _get(doc, "layers.objects.robot_corrections"),
        "landmark_matched": _get(doc, "layers.objects.landmark_error.matched"),
        "landmark_error": _get(doc, "layers.objects.landmark_error.mean_error"),
        "plan_ms_median": median_plan_ms(path),
    }


def read_manifests(roots: Sequence[str]) -> List[Dict[str, str]]:
    """Rows of every ``grid_manifest.tsv`` under the roots, with the episode
    directory resolved."""
    rows = []
    for root in roots:
        if os.path.isfile(root):
            continue
        for directory, subdirs, files in os.walk(root):
            subdirs.sort()
            if MANIFEST_NAME not in files:
                continue
            with open(os.path.join(directory, MANIFEST_NAME), "r", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    if not row.get("episode"):
                        continue
                    row = dict(row)
                    row["dir"] = os.path.join(directory, row["episode"])
                    rows.append(row)
    return rows


def missing_episodes(manifest: Sequence[Dict[str, str]],
                     result_paths: Sequence[str]) -> List[Dict[str, str]]:
    """Manifest rows whose directory holds no result."""
    have = {os.path.dirname(os.path.abspath(p)) for p in result_paths}
    return [row for row in manifest if os.path.abspath(row["dir"]) not in have]


def load_episodes(roots: Sequence[str],
                  group_keys: Sequence[Tuple[str, str]] = DEFAULT_GROUP_KEYS
                  ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(episodes, result paths, duplicate warnings)."""
    episodes, paths, warnings = [], [], []
    seen: Dict[Tuple, str] = {}
    for path in find_result_files(roots):
        doc = load_result(path)
        if doc is None:
            continue
        ep = episode_of(doc, path, group_keys)
        paths.append(path)
        key = (ep["scan"], ep["start"], ep["seed"], ep["policy"], ep["model"],
               tuple(sorted(ep["extras"].items())))
        if key in seen:
            warnings.append(f"duplicate episode, kept {seen[key]}, ignored {path}")
            continue
        seen[key] = path
        episodes.append(ep)
    return episodes, paths, warnings


# -----------------------------------------------------------------------------
# groups
# -----------------------------------------------------------------------------

def extra_columns(episodes: Sequence[Dict[str, Any]]) -> List[str]:
    """Extra grouping columns present in at least one episode, sorted."""
    return sorted({k for ep in episodes for k in ep["extras"]})


def group_key(ep: Dict[str, Any], extras: Sequence[str]) -> Tuple:
    return (ep["policy"], ep["model"]) + tuple(str(ep["extras"].get(k, "-")) for k in extras)


def mean_std(values: Sequence[Optional[float]]) -> Tuple[float, float, int]:
    """Mean, sample standard deviation (0 for one value) and count of the
    values that are present."""
    x = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), 0
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0, int(x.size)


def pooled_miou(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool the confusion matrices of the episodes (pool_folds.py layout)."""
    conf_sum = None
    unobs_sum = None
    classes: Optional[List[int]] = None
    used = 0
    for ep in episodes:
        if not ep.get("confusion"):
            continue
        n = int(round(len(ep["confusion"]) ** 0.5))
        conf = np.asarray(ep["confusion"], dtype=np.int64).reshape(n, n)
        unobs = np.asarray(ep.get("unobserved_gt") or [0] * n, dtype=np.int64)
        if conf_sum is None:
            conf_sum, unobs_sum = np.zeros_like(conf), np.zeros_like(unobs)
        if conf.shape != conf_sum.shape:
            raise ValueError(f"{ep['path']}: confusion matrix of another size")
        conf_sum += conf
        unobs_sum += unobs
        if classes is None and ep.get("miou_classes"):
            classes = [int(c) for c in ep["miou_classes"]]
        used += 1
    out = {"episodes_pooled": used, "miou": float("nan"), "miou_observed": float("nan"),
           "acc": float("nan"), "classes": 0}
    if conf_sum is None:
        return out
    if classes is None:
        classes = list(range(conf_sum.shape[0]))
    iou_all, acc_all, support = iou_from(conf_sum, unobs_sum, True)
    iou_obs, _, support_obs = iou_from(conf_sum, np.zeros_like(unobs_sum), False)
    keep = [c for c in classes if support[c] > 0]
    keep_obs = [c for c in classes if support_obs[c] > 0]
    if keep:
        out["miou"] = float(np.mean([iou_all[c] for c in keep]))
        out["classes"] = len(keep)
    if keep_obs:
        out["miou_observed"] = float(np.mean([iou_obs[c] for c in keep_obs]))
    out["acc"] = float(acc_all)
    return out


def summarize_groups(episodes: Sequence[Dict[str, Any]],
                     missing: Sequence[Dict[str, str]] = ()) -> List[Dict[str, Any]]:
    """One summary row per group, sorted by the group key."""
    extras = extra_columns(episodes)
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for ep in episodes:
        groups.setdefault(group_key(ep, extras), []).append(ep)
    missing_count: Dict[Tuple, int] = {}
    for row in missing:
        key = (row.get("policy", "?"), row.get("semantic", "?"))
        if "tag" in extras:
            key = key + tuple((row.get("label") or "-") if k == "tag" else "-" for k in extras)
        else:
            key = key + tuple("-" for _ in extras)
        missing_count[key] = missing_count.get(key, 0) + 1
    rows = []
    for key in sorted(set(groups) | set(missing_count)):
        eps = sorted(groups.get(key, []), key=lambda e: (e["scan"], e["start"], e["seed"]))
        row: Dict[str, Any] = {"policy": key[0], "model": key[1]}
        for name, value in zip(extras, key[2:]):
            row[name] = value
        row["n"] = len(eps)
        row["rooms"] = len({e["room"] for e in eps})
        for metric in ("cov_rate", "ep_auc", "c_s", "path_m", "steps", "wall_s") + LAYER_METRICS:
            mean, std, _ = mean_std([e.get(metric) for e in eps])
            row[metric + "_mean"] = mean
            row[metric + "_std"] = std
        row["has_layers"] = any(e.get("has_layers") for e in eps)
        row["stuck"] = sum(1 for e in eps if e["stuck"])
        row["failed"] = sum(1 for e in eps if e["failed"])
        row["bad_exit"] = sum(1 for e in eps if e["exit_code"] not in (None, 0))
        row["missing"] = missing_count.get(key, 0)
        pooled = pooled_miou(eps)
        row["miou_pooled"] = pooled["miou"]
        row["miou_pooled_observed"] = pooled["miou_observed"]
        row["acc_pooled"] = pooled["acc"]
        row["miou_classes"] = pooled["classes"]
        rows.append(row)
    return rows


# -----------------------------------------------------------------------------
# paired differences
# -----------------------------------------------------------------------------

def hierarchical_bootstrap(values_by_room: Dict[str, Dict[Any, float]], replicates: int,
                           seed: int) -> Tuple[float, float, float]:
    """(mean, lo, hi): mean over the start-level values, and the 95 %
    percentile interval of a two-level bootstrap (rooms, then starts within
    rooms). ``values_by_room[room][start] = value``. Rooms and starts are
    walked in sorted order, so the result depends only on the data and the
    seed."""
    rooms = sorted(values_by_room)
    per_room = [np.asarray([values_by_room[r][s] for s in sorted(values_by_room[r], key=str)],
                           dtype=np.float64) for r in rooms]
    per_room = [v for v in per_room if v.size > 0]
    if not per_room:
        return float("nan"), float("nan"), float("nan")
    point = float(np.concatenate(per_room).mean())
    if replicates <= 0:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(replicates, dtype=np.float64)
    for b in range(replicates):
        total = 0.0
        count = 0
        for r in rng.integers(0, len(per_room), size=len(per_room)):
            values = per_room[int(r)]
            draw = values[rng.integers(0, values.size, size=values.size)]
            total += float(draw.sum())
            count += int(draw.size)
        stats[b] = total / count
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def choose_reference(policies: Sequence[str], wanted: str) -> Optional[str]:
    """``wanted`` if present, else the first policy by name (None if < 2)."""
    names = sorted(set(policies))
    if len(names) < 2:
        return None
    return wanted if wanted in names else names[0]


def paired_differences(episodes: Sequence[Dict[str, Any]], reference: str = "helix_full",
                       replicates: int = 2000, seed: int = 0) -> List[Dict[str, Any]]:
    """Paired ``policy - reference`` rows per (model, extras, policy, metric)."""
    extras = extra_columns(episodes)
    blocks: Dict[Tuple, Dict[str, Dict[Tuple, Dict[str, Any]]]] = {}
    for ep in episodes:
        block = group_key(ep, extras)[1:]
        blocks.setdefault(block, {}).setdefault(ep["policy"], {})[
            (ep["scan"], ep["start"], ep["seed"])] = ep
    rows = []
    for block in sorted(blocks):
        by_policy = blocks[block]
        ref = choose_reference(list(by_policy), reference)
        if ref is None:
            continue
        for policy in sorted(by_policy):
            if policy == ref:
                continue
            shared = sorted(set(by_policy[policy]) & set(by_policy[ref]), key=str)
            if not shared:
                continue
            for metric in PAIR_METRICS:
                seeds: Dict[str, Dict[Any, List[float]]] = {}
                n_pairs = 0
                for unit in shared:
                    a = by_policy[policy][unit].get(metric)
                    b = by_policy[ref][unit].get(metric)
                    if a is None or b is None:
                        continue
                    scan, start, _ = unit
                    seeds.setdefault(room_of(scan), {}).setdefault((scan, start), []).append(a - b)
                    n_pairs += 1
                if n_pairs == 0:
                    continue
                values = {room: {start: float(np.mean(d)) for start, d in starts.items()}
                          for room, starts in seeds.items()}
                mean, lo, hi = hierarchical_bootstrap(values, replicates, seed)
                row: Dict[str, Any] = {"policy": policy, "reference": ref, "model": block[0]}
                for name, value in zip(extras, block[1:]):
                    row[name] = value
                row.update({"metric": metric, "pairs": n_pairs, "rooms": len(values),
                            "starts": sum(len(v) for v in values.values()),
                            "diff_mean": mean, "ci_lo": lo, "ci_hi": hi,
                            "replicates": replicates, "seed": seed})
                rows.append(row)
    return rows


# -----------------------------------------------------------------------------
# output
# -----------------------------------------------------------------------------

def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "-" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _pm(row: Dict[str, Any], metric: str, digits: int = 4) -> str:
    mean, std = row[metric + "_mean"], row[metric + "_std"]
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "-"
    return f"{mean:.{digits}f} +- {std:.{digits}f}"


def format_aligned(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [header] + list(body)) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()
             for r in [header] + list(body)]
    return "\n".join(lines) + "\n"


def format_groups(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    header = (["policy", "model"] + list(extras) +
              ["N", "rooms", "Cov.Rate", "EpAUC", "C_s", "path m", "steps", "stuck", "failed",
               "missing", "mIoU pooled", "mIoU pooled (obs)", "classes", "s/episode"])
    body = []
    for r in rows:
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), str(r["rooms"]), _pm(r, "cov_rate"), _pm(r, "ep_auc"),
                     _pm(r, "c_s"), _pm(r, "path_m", 2), _pm(r, "steps", 1), str(r["stuck"]),
                     str(r["failed"]), str(r["missing"]), _num(r["miou_pooled"]),
                     _num(r["miou_pooled_observed"]), str(r["miou_classes"]),
                     _pm(r, "wall_s", 1)])
    return format_aligned(header, body)


def format_layers(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    """Group means of the shared-layer numbers (groups that have them)."""
    header = (["policy", "model"] + list(extras) +
              ["N", "ATE_sim m", "final drift m", "landmarks", "max lm var m2", "LC events",
               "corrections", "fallbacks", "plan ms (median)"])
    body = []
    for r in rows:
        if not r.get("has_layers"):
            continue
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), _pm(r, "ate"), _pm(r, "final_drift"), _pm(r, "landmarks", 1),
                     _pm(r, "max_landmark_var", 3), _pm(r, "lc_events", 1),
                     _pm(r, "robot_corrections", 1), _pm(r, "fallbacks", 1),
                     _pm(r, "plan_ms_median", 1)])
    return format_aligned(header, body) if body else ""


def _counts(counts: Dict[str, Any]) -> str:
    """``{"frontier": 3, "stall": 0}`` -> ``frontier:3`` (zero entries dropped)."""
    parts = [f"{k}:{v}" for k, v in sorted(counts.items()) if v]
    return " ".join(parts) if parts else "-"


def format_episodes(episodes: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    """One row per episode: goals, rejections, layers and timing."""
    header = (["policy", "model"] + list(extras) +
              ["scan", "st", "seed", "steps", "path m", "C_s", "Cov.Rate", "EpAUC", "mIoU",
               "executed goals", "rejected goals", "not navigable because", "at robot",
               "blocked", "free outside", "fallb", "stop",
               "lmk", "max var", "LC",
               "corr", "ATE", "drift", "lmk ok", "lmk err", "s", "plan ms"])
    body = []
    for e in sorted(episodes, key=lambda e: (group_key(e, extras), e["scan"], e["start"],
                                             e["seed"])):
        body.append([e["policy"], e["model"]] + [str(e["extras"].get(k, "-")) for k in extras] +
                    [e["scan"], str(e["start"]), str(e["seed"]), str(e["steps"]),
                     _num(e["path_m"], 2), _num(e["c_s"]), _num(e["cov_rate"]),
                     _num(e["ep_auc"]), _num(e["miou_episode"]), _counts(e["goals_by_type"]),
                     _counts(e["rejected"]), _counts(e["not_navigable_cause"]),
                     "-" if e["at_robot"] is None else str(e["at_robot"]),
                     "-" if e["blocked_clusters"] is None else str(e["blocked_clusters"]),
                     "-" if e["free_outside"] is None
                     else f"{e['free_outside']}/{e['free_voxels']}",
                     "-" if e["fallbacks"] is None else str(e["fallbacks"]), e["stop"],
                     "-" if e["landmarks"] is None else str(e["landmarks"]),
                     _num(e["max_landmark_var"], 3),
                     "-" if e["lc_events"] is None else str(e["lc_events"]),
                     "-" if e["robot_corrections"] is None else str(e["robot_corrections"]),
                     _num(e["ate"], 3), _num(e["final_drift"], 3),
                     "-" if e["landmark_matched"] is None else str(e["landmark_matched"]),
                     _num(e["landmark_error"], 3), _num(e["wall_s"], 1),
                     _num(e["plan_ms_median"], 1)])
    return format_aligned(header, body)


def format_pairs(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    header = (["policy", "reference", "model"] + list(extras) +
              ["metric", "pairs", "rooms", "starts", "diff", "95% CI"])
    body = []
    for r in rows:
        body.append([r["policy"], r["reference"], r["model"]] +
                    [str(r.get(k, "-")) for k in extras] +
                    [r["metric"], str(r["pairs"]), str(r["rooms"]), str(r["starts"]),
                     f"{r['diff_mean']:+.4f}",
                     f"[{_num(r['ci_lo'])}, {_num(r['ci_hi'])}]"])
    return format_aligned(header, body)


GROUP_CSV = ("n", "rooms", "cov_rate_mean", "cov_rate_std", "ep_auc_mean", "ep_auc_std",
             "c_s_mean", "c_s_std", "path_m_mean", "path_m_std", "steps_mean", "steps_std",
             "stuck", "failed", "bad_exit", "missing", "miou_pooled", "miou_pooled_observed",
             "acc_pooled", "miou_classes", "wall_s_mean", "wall_s_std", "ate_mean", "ate_std",
             "final_drift_mean", "landmarks_mean", "max_landmark_var_mean", "lc_events_mean",
             "robot_corrections_mean", "fallbacks_mean", "plan_ms_median_mean")
EPISODE_CSV = ("scan", "room", "split", "start", "seed", "policy", "model", "cov_rate", "ep_auc",
               "c_s", "path_m", "steps", "frames", "stop", "stuck", "failed", "exit_code",
               "miou_episode", "wall_s", "fallbacks", "ate", "final_drift", "landmarks",
               "max_landmark_var", "lc_events", "robot_corrections", "landmark_matched",
               "landmark_error", "plan_ms_median", "at_robot", "blocked_clusters",
               "blocked_targets", "carve_no_return", "free_voxels", "free_outside",
               "band_free_voxels", "band_free_outside", "path")
PAIR_CSV = ("metric", "pairs", "rooms", "starts", "diff_mean", "ci_lo", "ci_hi", "replicates",
            "seed")


def _csv_value(value: Any) -> Any:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6f}"
    return "" if value is None else value


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([_csv_value(r.get(c)) for c in columns])


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("roots", nargs="+", help="directories of results (or result files)")
    ap.add_argument("--csv", default=None, help="write the group table here")
    ap.add_argument("--episodes-csv", default=None, help="write one row per episode here")
    ap.add_argument("--pairs-csv", default=None, help="write the paired differences here")
    ap.add_argument("--reference", default="helix_full",
                    help="reference policy of the paired differences (default helix_full; "
                         "the first policy by name if it is absent)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--group-key", action="append", default=[],
                    help="extra dotted path of the result to group on (repeatable); its "
                         "column is named after the last component")
    ap.add_argument("--episode-table", action="store_true",
                    help="also print one row per episode: goals by type, rejections, "
                         "landmarks, drift and timing")
    args = ap.parse_args(argv)

    group_keys = list(DEFAULT_GROUP_KEYS) + [(k.split(".")[-1], k) for k in args.group_key]
    episodes, paths, warnings = load_episodes(args.roots, group_keys)
    manifest = read_manifests(args.roots)
    missing = missing_episodes(manifest, paths)
    for w in warnings:
        print("warning: " + w, file=sys.stderr)
    if not episodes and not missing:
        print("error: no helix_sim_benchmark result under " + ", ".join(args.roots),
              file=sys.stderr)
        return 1

    extras = extra_columns(episodes)
    groups = summarize_groups(episodes, missing)
    print(f"episodes: {len(episodes)} results, {len(manifest)} expected by a manifest, "
          f"{len(missing)} missing")
    print("mean +- sample std over episodes; mIoU pooled over the summed confusion matrices "
          "(unobserved = wrong); higher is better\n")
    sys.stdout.write(format_groups(groups, extras))
    layers = format_layers(groups, extras)
    if layers:
        print("\nshared layers, mean +- sample std over episodes (ATE_sim: lower is better; "
              "plan ms is volatile)")
        sys.stdout.write(layers)
    if args.episode_table:
        print("\nper episode (mIoU: unobserved = wrong; executed goals by type; goals the "
              "executor rejected by reason; the not_navigable ones by cause: outside the "
              "floor footprint of the scan, too close to geometry, other; at robot = "
              "candidates the HELIX planner dropped as the robot's own pose; blocked = "
              "clusters the target memory skipped, summed over the planning steps; free "
              "outside = free voxels of the free-space layer outside the floor footprint / "
              "all its free voxels; "
              "lmk = confirmed landmarks, max var in m2, "
              "LC = loop-closure events, corr = robot corrections, ATE and final drift in m, "
              "lmk ok / err = landmarks within 1 m of a same-class instance and their mean "
              "error in m; s and plan ms are volatile)")
        sys.stdout.write(format_episodes(episodes, extras))
    if missing:
        print("\nmissing results (expected by a manifest, no result JSON):")
        for row in missing:
            print("  " + row["dir"])
    ended_early = [e for e in episodes if e["failed"]]
    if ended_early:
        print("\nepisodes that ended early (counted, curves carried forward):")
        for e in ended_early:
            print(f"  {e['stop']}: {e['path']}")

    pairs = paired_differences(episodes, args.reference, args.bootstrap, args.seed)
    if pairs:
        print(f"\npaired differences policy - reference, hierarchical bootstrap "
              f"(rooms, then starts; {args.bootstrap} replicates, seed {args.seed})")
        sys.stdout.write(format_pairs(pairs, extras))
        if any(r["rooms"] < 2 for r in pairs):
            print("note: with one room the interval reflects the spread over starts only")
    else:
        print("\nno paired differences: fewer than two policies share (scan, start, seed)")

    if args.csv:
        write_csv(args.csv, ["policy", "model"] + extras + list(GROUP_CSV), groups)
    if args.episodes_csv:
        flat = []
        for e in sorted(episodes, key=lambda e: (group_key(e, extras), e["scan"], e["start"],
                                                 e["seed"])):
            row = dict(e)
            row.update(e["extras"])
            flat.append(row)
        write_csv(args.episodes_csv, list(EPISODE_CSV[:7]) + extras + list(EPISODE_CSV[7:]), flat)
    if args.pairs_csv:
        write_csv(args.pairs_csv, ["policy", "reference", "model"] + extras + list(PAIR_CSV),
                  pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
