#!/usr/bin/env python3
"""Summarize a grid of ``helix_sim_benchmark run`` results.

Reads every result JSON under one or more roots (the layout written by
``run_helix_sim_grid.sh``, or any directory of results) and prints

1. one row per group = (policy, semantic model, extra grouping keys found in
   the results, such as a drift level or the grid label): N, mean +- std of
   Cov.Rate, EpAUC, final C_s, path length and planning steps, the count of
   stuck / no_goal / failed / wall_clock / missing episodes, the POOLED mIoU,
   the floor (C_s right after the start panorama), the coverage AUC over
   simulated time, the misclassification AP of the vacuity with its chance
   level, and Cov.Rate without zero-path frames with the C_s they gained;
2. when two policies share (scan, start, seed): the paired difference
   ``policy - reference`` of Cov.Rate, Cov.Rate without zero-path frames,
   EpAUC, final C_s, the time-axis AUC and the pooled mIoU, with a 95 %
   interval;
3. for results of the mission-time protocol (they carry
   ``final.cov_time_auc``): the two primary metrics of experiment 2, (A) the
   final pooled mIoU and (B) the coverage AUC over simulated time, per group
   and as paired rows with Holm-adjusted p-values, and the map-quality
   checkpoints (``final.quality_at_time``) as columns;
4. with ``--clock-sweep``: the coverage-time AUC of the saved episodes
   rescored under other clocks.

Conventions
-----------
* Higher is better for Cov.Rate, EpAUC, C_s, the time AUC, mIoU and AP_vac.
* An episode that ended early (stuck, no_goal, wall-clock cap) is NEVER
  dropped: its Cov.Rate and EpAUC already carry the last value forward to the
  end of the integration range (``helix_sim::pathAverage``). ``stuck`` = goals
  were offered and all refused; ``no_goal`` = the policy offered no goal in the
  last fallback steps, it has nothing left to explore: a COMPLETED episode,
  counted in its own column, not as failed. ``failed`` = every stop that is
  not a budget, the end of a replay or no_goal (it includes ``stuck`` and
  ``wall_clock``). A ``wall_clock`` stop is also printed as a WARNING: the
  protocol's cap is a safety net that a normal grid never reaches.
* An episode that is expected (a row of ``grid_manifest.tsv``) but has no
  result is listed and counted under ``missing`` of its group, matched on
  (policy, model, grid label); every group with missing episodes gets a
  WARNING line. It has no curve, so it cannot enter a mean; the count says
  how many a mean is short of. ``--common-units`` restricts every group, the
  pooled mIoU and the pairs to the (scan, start, seed) units that every group
  has.
* mIoU is pooled, never averaged: the confusion matrices
  (``aggregate.metrics.confusion``, row-major gt*C+pred over observed queries)
  and ``unobserved_gt`` of the group's episodes are summed, exactly the layout
  ``pool_folds.py`` pools, and the IoU is taken once over the sum. The primary
  number counts an unobserved query as wrong; the observed-only number is
  secondary. The mean is over the scored protocol classes that have ground
  truth in the pooled group.
* floor = ``panorama.c_s_after``, the coverage every method has before its
  first planning step (the do-nothing floor).
* Cov.Rate no 0-path = ``final.cov_rate_no_zero_path``: Cov.Rate of the C_s
  that leaves out the frames of planning steps that moved 0 m (fallback
  rotations, goals that only turn). Turning on the spot is free on the path
  axis, and only a method that runs out of goals gets fallback rotations (3 of
  them end every no_goal or stuck episode). 0-path gain =
  ``final.zero_path_c_s_gain``, the C_s gained on those frames. A selection or
  a claim on Cov.Rate should hold on both.
* A mean whose value is missing in some episodes of its group (a drift@L the
  path never reached, a result without a step log) is printed with the count
  behind it, ``[k/N]``.
* Results of different protocol versions (start panorama, step and path
  budget, no_goal stop, max-range and no-return carving) are never mixed: when
  the roots hold more than one, a ``protocol`` column splits the groups and the
  pairs, and a WARNING says so.
* time AUC = (1/T) integral of C_s over simulated time 0..T (``sim_time`` of
  the step log next to the result), the curve held after the episode ends,
  T = ``--time-horizon`` (120 s). Secondary: the primary axis is path length.
* AP_vac = ``final.ap_vacuity``, the step-wise average precision of
  misclassification ranked by vacuity; ``chance`` = ``final.misclass_rate``,
  what a constant score gets.
* Paired differences (``--ci t``, the default): the unit is (scan, start,
  seed). The point estimate is the mean over the paired units. The 95 %
  interval is a Student t interval over the per-room mean differences (rooms
  ``sceneXXXX``, rescans share a room; df = rooms - 1), centred on the mean of
  the room means (the point estimate when every room has as many pairs); with
  fewer than 2 rooms it is n/a. The pooled mIoU difference sums the confusion
  matrices of the paired units per method; its interval is centred on that
  difference, with the jackknife standard error over rooms (the difference
  re-pooled without each room in turn) and df = rooms - 1.
* ``--ci bootstrap`` keeps the earlier hierarchical bootstrap: the unit is a
  start pose, seeds of one (scan, start) are averaged first; a replicate
  resamples the rooms with replacement and then the starts inside each drawn
  room; the statistic is the mean over the drawn starts (for the pooled mIoU
  the confusion matrices of the drawn starts are re-summed). The interval is
  the 2.5-97.5 percentile range. Seeded. It under-covers with few rooms.
* Mission-time protocol. ``budget_time`` is a completed stop. CovTimeAUC =
  ``final.cov_time_auc``, the tool's (1/T) integral of C_s over the simulated
  time 0..T with T = the time budget of the result (``final.time_range_s``);
  it is the time AUC above when ``--time-horizon`` equals T. time s, turn rad
  and motions are ``executor.sim_time``, ``executor.turn`` and
  ``executor.motions``; acc obs is the mean of ``final.acc_observed``.
* Quality checkpoints: for every checkpoint time t of ``final.quality_at_time``
  the pooled mIoU of the maps at t (the confusion matrices of the checkpoint
  summed over the episodes, unobserved = wrong, and observed only), the mean
  accuracy on observed voxels, the mean vacuity (k: an unobserved voxel counts
  1) and the mean C_s at t (``final.c_s_at_time``).
* Holm (``--ci t`` only). Every paired row gets a two-sided p-value: the
  paired t test on the per-room mean differences (t = mean of the room means /
  its standard error, df = rooms - 1); for the pooled mIoU, t = the pooled
  difference / its jackknife standard error over rooms, df = rooms - 1 (the
  test that matches its interval). For each primary metric (miou_pooled,
  cov_time_auc) the rows that compare against the same reference group form
  one family, and their p-values are Holm-adjusted: sorted ascending, p(i)
  times (m - i + 1), made monotone, capped at 1. ``--holm POLICY[:TAG] ...``
  restricts the families to these comparisons (the baseline comparisons a
  protocol names); the output states every family.
* ``--clock-sweep [NAME:OVERHEAD_S:SPEED:YAW_RATE[:PLAN] ...]`` rescores the
  saved episodes under other clocks: the time of a frame becomes motions x
  OVERHEAD_S + path / SPEED + turn / YAW_RATE + planning cycles x PLAN, from
  the step and cycle logs (a frame's ``noise_key[0]`` is its planning step;
  motions = the turns of the start panorama, the executed goals and the
  fallback rotations). PLAN is seconds per planning cycle (default 0) or the
  word ``measured``: the episode's median measured planning time. The AUC is
  taken over 0..T of each result. The episodes are NOT flown again: they were
  flown and cut under the protocol clock, only their time axis changes.
  Without a list: none:0:2.32:2.35 still:2.92:3.92:1.16 first:0:0.5:0.6
  planning:2.12:2.32:2.35:measured. The column ``protocol`` of the sweep is
  the same rescoring with each result's own clock: it must reproduce
  CovTimeAUC, and the largest difference to the logged frame times is printed.
* The reference of a pair: ``--reference POLICY[:TAG]``. With a TAG (empty =
  untagged) every group is paired with POLICY of that grid label. Without
  one: POLICY with the group's own label if it exists (and is not the group
  itself), else POLICY untagged; if POLICY is absent, the first policy by
  name of the group's block. Default: helix_full.

* Shared layers (results that carry a ``layers`` block): a second group table
  gives the mean ATE_sim (RMSE over frames of the planar distance between the
  estimated and the true position, lower is better; it grows with the path
  length, so the position error at matched path lengths 5, 10, 20 m follows),
  the confirmed landmarks, the landmarks matched one to one to the seen
  ground-truth instances, the loop-closure events, the robot corrections and
  the fallback rotations.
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
        [--reference helix_full[:TAG]] [--ci t|bootstrap] [--bootstrap 2000]
        [--seed 0] [--common-units] [--time-horizon 120]
        [--group-key dotted.path ...] [--episode-table]
        [--holm POLICY[:TAG] ...]
        [--clock-sweep [NAME:OVERHEAD_S:SPEED:YAW_RATE[:PLAN] ...]]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pool_folds import iou_from  # noqa: E402

MANIFEST_NAME = "grid_manifest.tsv"
BUDGET_STOPS = ("budget_path", "budget_time", "budget_steps", "trajectory_end")
# Stops of a completed episode: a budget, the end of a replay, or nothing left
# to explore.
COMPLETED_STOPS = BUDGET_STOPS + ("no_goal",)
PAIR_METRICS = ("cov_rate", "cov_rate_no_zero_path", "ep_auc", "c_s", "time_auc",
                "cov_time_auc")
POOLED_METRIC = "miou_pooled"
# The two primary metrics of experiment 2 (the mission-time protocol): (A) the
# final pooled mIoU and (B) the coverage AUC over simulated time. Their paired
# rows get Holm-adjusted p-values.
PRIMARY_METRICS = (POOLED_METRIC, "cov_time_auc")
DEFAULT_TIME_HORIZON = 120.0
# --clock-sweep without a list (amendment R1): no per-motion term; the clock
# until the UAV is also still; the clock of the first protocol; the protocol
# clock with the measured planning time charged.
DEFAULT_CLOCK_SWEEP = ("none:0:2.32:2.35", "still:2.92:3.92:1.16", "first:0:0.5:0.6",
                       "planning:2.12:2.32:2.35:measured")
SWEEP_PREFIX = "sweep:"
# Per-episode numbers of the shared layers that get a group mean.
LAYER_METRICS = ("ate", "final_drift", "landmarks", "max_landmark_var", "lc_events",
                 "robot_corrections", "fallbacks", "plan_ms_median", "drift_at_5",
                 "drift_at_10", "drift_at_20", "lm_one_to_one", "instances_seen")
# Per-episode numbers of the protocol amendments that get a group mean.
EXTRA_METRICS = ("floor", "time_auc", "ap_vacuity", "misclass_rate", "cov_rate_no_zero_path",
                 "zero_path_c_s_gain",
                 # the mission-time protocol (absent in results written before it)
                 "cov_time_auc", "sim_time", "turn_rad", "motions", "acc_observed")
# The protocol switches of a result: (name, dotted path, value when absent =
# the behaviour before the switch existed, or None when unknown). Results that
# differ in one of them are never grouped or paired together.
PROTOCOL_KEYS = (
    ("pano", "executor_config.start_panorama_frames", 1),
    ("steps", "budget.max_steps", None),
    ("B", "budget.path_length_m", None),
    ("no_goal", "executor_config.no_goal_stop", False),
    ("max_range", "layers.free_space.carve_max_range", False),
    ("no_return", "layers.free_space.carve_no_return", None),
    # The time budget and the clock (absent = the first protocol: no time
    # budget, no per-motion overhead, 0.5 m/s, 0.6 rad/s, 2 s per plan).
    ("T", "budget.time_s", 0.0),
    ("overhead", "executor_config.goal_overhead", 0.0),
    ("v", "executor_config.speed", 0.5),
    ("w", "executor_config.yaw_rate", 0.6),
    ("plan", "executor_config.plan_time", 2.0),
)
# How many of them the label always prints; the rest (the time budget and the
# clock) only when they are not the first protocol's.
PROTOCOL_KEYS_ALWAYS = 6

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


def curve_average(xs: Sequence[float], ys: Sequence[float], horizon: float,
                  initial: float = 0.0) -> float:
    """(1/horizon) integral over [0, horizon] of the piecewise-linear curve
    through (xs[i], ys[i]): ``initial`` before the first sample, the last
    value held after the last one, cut at the horizon by interpolation; two
    samples at the same x are a jump of zero width. The rule of
    ``helix_sim::pathAverage`` (Cov.Rate), on any axis."""
    n = min(len(xs), len(ys))
    if n == 0 or not horizon > 0.0:
        return float(initial)
    area = 0.0
    if xs[0] > 0.0:
        area += initial * min(xs[0], horizon)
    for i in range(1, n):
        a = xs[i - 1]
        b = max(xs[i], a)
        if a >= horizon:
            break
        if b <= a:
            continue
        if b <= horizon:
            area += 0.5 * (ys[i - 1] + ys[i]) * (b - a)
        else:
            at = ys[i - 1] + (ys[i] - ys[i - 1]) * (horizon - a) / (b - a)
            area += 0.5 * (ys[i - 1] + at) * (horizon - a)
    if xs[n - 1] < horizon:
        area += ys[n - 1] * (horizon - max(xs[n - 1], 0.0))
    return area / horizon


def time_axis_auc(result_path: str, horizon: float = DEFAULT_TIME_HORIZON) -> Optional[float]:
    """Coverage AUC over simulated time from the step log next to a result:
    (1/T) integral of C_s over sim_time 0..T, held after the last frame."""
    if not result_path.endswith(".json"):
        return None
    steps = result_path[:-len(".json")] + ".steps.jsonl"
    times, values = [], []
    try:
        with open(steps, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                t, c = rec.get("sim_time"), rec.get("c_s")
                if isinstance(t, (int, float)) and isinstance(c, (int, float)):
                    times.append(float(t))
                    values.append(float(c))
    except (OSError, ValueError):
        return None
    if not times:
        return None
    return curve_average(times, values, horizon, 0.0)


def parse_clock_spec(text: str) -> Dict[str, Any]:
    """``name:overhead_s:speed:yaw_rate[:plan]`` -> a clock. ``plan`` is the
    charge per planning cycle [s] (default 0) or ``measured``. Raises
    ValueError for anything else."""
    parts = text.split(":")
    if len(parts) not in (4, 5) or not parts[0]:
        raise ValueError(f"clock spec {text!r}: want name:overhead_s:speed:yaw_rate[:plan]")
    try:
        overhead, speed, yaw_rate = (float(x) for x in parts[1:4])
        plan: Any = 0.0
        if len(parts) == 5:
            plan = "measured" if parts[4] == "measured" else float(parts[4])
    except ValueError:
        raise ValueError(f"clock spec {text!r}: overhead_s, speed, yaw_rate and plan are "
                         "numbers (plan may be the word measured)") from None
    numbers = [overhead, speed, yaw_rate] + ([plan] if plan != "measured" else [])
    if not all(math.isfinite(x) for x in numbers) or overhead < 0.0 or not speed > 0.0 or \
            not yaw_rate > 0.0 or (plan != "measured" and plan < 0.0):
        raise ValueError(f"clock spec {text!r}: want overhead_s >= 0, speed > 0, "
                         "yaw_rate > 0, plan >= 0")
    return {"name": parts[0], "overhead": overhead, "speed": speed, "yaw_rate": yaw_rate,
            "plan": plan}


def clock_label(clock: Dict[str, Any]) -> str:
    plan = clock["plan"]
    plan_text = "measured" if plan == "measured" else f"{plan:g} s"
    return (f"{clock['overhead']:g} s per motion + path / {clock['speed']:g} m/s + turn / "
            f"{clock['yaw_rate']:g} rad/s + {plan_text} per planning cycle")


def _read_jsonl(path: str) -> Optional[List[Dict[str, Any]]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return None


def frame_axes(frames: Sequence[Dict[str, Any]], cycles: Sequence[Dict[str, Any]]
               ) -> Tuple[List[float], List[float], List[int], List[int]]:
    """Per frame of a step log: the path [m], the turn [rad], the motions and
    the planning cycles that are on the clock when the frame is taken. A
    frame's ``noise_key[0]`` is its planning step (0 = the start panorama);
    inside a step the turn grows with the arc as the executor turns (a step
    that moves 0 m turns before its frame). The panorama of N > 1 frames is N
    motions that turn 2 pi in all: frame k has k of them behind it, the turn
    back to the start yaw is charged before the first planning step."""
    by_step = {int(c["step"]): c for c in cycles}
    order = sorted(by_step)
    panorama = sum(1 for f in frames if f.get("type") == "panorama")
    pano_turn = 2.0 * math.pi if panorama > 1 else 0.0
    pano_motions = panorama if panorama > 1 else 0
    turn_before: Dict[int, float] = {}
    path_before: Dict[int, float] = {}
    index: Dict[int, int] = {}
    turned, path_end = pano_turn, 0.0
    for i, step in enumerate(order):
        turn_before[step], path_before[step], index[step] = turned, path_end, i
        turned += abs(float(by_step[step].get("turn", 0.0)))
        path_end = float(by_step[step].get("path_length", path_end))
    path, turn, motions, planned = [], [], [], []
    k = 0
    for f in frames:
        if f.get("type") == "panorama":
            path.append(0.0)
            turn.append(k * (2.0 * math.pi / panorama) if panorama > 1 else 0.0)
            motions.append(k if panorama > 1 else 0)
            planned.append(0)
            k += 1
            continue
        step = int(f["noise_key"][0])
        cycle = by_step.get(step)
        if cycle is None:  # the start frame without a panorama
            path.append(float(f.get("path_length", 0.0)))
            turn.append(0.0)
            motions.append(0)
            planned.append(0)
            continue
        move = float(cycle.get("move_length", 0.0))
        arc = float(f["path_length"]) - path_before[step]
        share = min(max(arc / move, 0.0), 1.0) if move > 1e-9 else 1.0
        path.append(float(f["path_length"]))
        turn.append(turn_before[step] + share * abs(float(cycle.get("turn", 0.0))))
        motions.append(pano_motions + index[step] + 1)
        planned.append(index[step] + 1)
    return path, turn, motions, planned


def clock_times(axes: Tuple[Sequence[float], Sequence[float], Sequence[int], Sequence[int]],
                overhead: float, speed: float, yaw_rate: float, plan: float) -> List[float]:
    """Simulated time of every frame under a clock."""
    path, turn, motions, planned = axes
    return [m * overhead + p / speed + t / yaw_rate + n * plan
            for p, t, m, n in zip(path, turn, motions, planned)]


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def timed_frame_shares(frames: Sequence[Dict[str, Any]], cycles: Sequence[Dict[str, Any]],
                       own: Dict[str, Any]) -> Tuple[List[Dict[str, float]], List[Tuple[int, float]]]:
    """Frames in time (executor_config.frame_period > 0): every frame is taken at
    a share of its motion, and the robot moves evenly over a motion (executor.h,
    "Frames in time"). Returns the motions, in order, as {"pan": 0|1, "L": full
    path, "th": full turn, "done": executed share}, and per frame (motion index,
    share u of the full motion after its planning charge). The start panorama
    is N motions of 2 pi / N; a goal's full path is its planned length and its
    full turn the shortest turn to the requested yaw; a fallback rotation turns
    fallback_turn_deg; the step that the time budget cut has done < 1."""
    o, v, w, plan = own["overhead"], own["speed"], own["yaw_rate"], own["plan"]
    n_pan = int(own.get("panorama", 1) or 1)
    sector = 2.0 * math.pi / n_pan if n_pan > 1 else 0.0
    motions: List[Dict[str, float]] = []
    if n_pan > 1:
        motions += [{"pan": 1, "L": 0.0, "th": sector, "done": 1.0} for _ in range(n_pan)]
    index: Dict[int, int] = {}
    for c in sorted(cycles, key=lambda c: int(c["step"])):
        if c.get("type") == "fallback_rotation":
            length, turn = 0.0, math.radians(float(own.get("fallback_turn_deg", 90.0)))
        else:
            length = float(c.get("planned_length", c.get("move_length", 0.0)))
            req, before = c.get("requested") or {}, c.get("pose_before") or {}
            if "yaw" in req and "yaw" in before:
                turn = abs(_wrap(float(req["yaw"]) - float(before["yaw"])))
            else:
                turn = abs(float(c.get("turn", 0.0)))
        done = 1.0
        if c.get("cut_by") == "time":
            if length > 1e-9:
                done = float(c.get("move_length", 0.0)) / length
            elif turn > 1e-9:
                done = abs(float(c.get("turn", 0.0))) / turn
        index[int(c["step"])] = len(motions)
        motions.append({"pan": 0, "L": length, "th": turn, "done": min(max(done, 0.0), 1.0)})
    # the motions on the protocol clock: start times and full durations
    def full(m: Dict[str, float]) -> float:
        return o + m["L"] / v + m["th"] / w
    starts, t = [], 0.0
    for m in motions:
        starts.append(t)
        t += (0.0 if m["pan"] else plan) + m["done"] * full(m)
    shares: List[Tuple[int, float]] = []
    for f in frames:
        time = float(f["sim_time"])
        if f.get("type") == "panorama":
            if n_pan <= 1:
                shares.append((-1, 0.0))
                continue
            d = full(motions[0])
            j = min(int(time // d), n_pan - 1) if d > 0.0 else 0
            shares.append((j, (time - starts[j]) / d if d > 0.0 else 1.0))
            continue
        k = index.get(int(f["noise_key"][0]))
        if k is None:
            shares.append((-1, 0.0))
            continue
        d = full(motions[k])
        shares.append((k, (time - starts[k] - plan) / d if d > 0.0 else 1.0))
    return motions, shares


def timed_clock_times(motions: Sequence[Dict[str, float]], shares: Sequence[Tuple[int, float]],
                      overhead: float, speed: float, yaw_rate: float, plan: float) -> List[float]:
    """Frame times under a clock, every frame at its share of its motion."""
    def full(m: Dict[str, float]) -> float:
        return overhead + m["L"] / speed + m["th"] / yaw_rate
    starts, t = [], 0.0
    for m in motions:
        starts.append(t)
        t += (0.0 if m["pan"] else plan) + m["done"] * full(m)
    out = []
    for k, u in shares:
        if k < 0:
            out.append(0.0)
            continue
        m = motions[k]
        out.append(starts[k] + (0.0 if m["pan"] else plan) + u * full(m))
    return out


def clock_sweep_of(result_path: str, clocks: Sequence[Dict[str, Any]], horizon: float,
                   own_clock: Dict[str, float], plan_ms_median: Optional[float]
                   ) -> Optional[Dict[str, Any]]:
    """The coverage-time AUC of one saved episode under each clock, from its
    step and cycle logs: {SWEEP_PREFIX + name: AUC}, plus "sweep:protocol"
    (the same rescoring with the episode's own clock, a check) and
    "sweep_time_error" (the largest difference between that rescoring and the
    logged frame times [s]). None without the logs. A ``measured`` planning
    charge needs the measured planning times; without them that clock is
    None."""
    if not result_path.endswith(".json"):
        return None
    stem = result_path[:-len(".json")]
    frames = _read_jsonl(stem + ".steps.jsonl")
    cycles = _read_jsonl(stem + ".cycles.jsonl")
    if not frames or cycles is None:
        return None
    timed = float(own_clock.get("frame_period", 0.0) or 0.0) > 0.0
    try:
        c_s = [float(f["c_s"]) for f in frames]
        logged = [float(f["sim_time"]) for f in frames]
        if timed:
            motions, shares = timed_frame_shares(frames, cycles, own_clock)

            def times(o: float, v: float, w: float, p: float) -> List[float]:
                return timed_clock_times(motions, shares, o, v, w, p)
        else:
            axes = frame_axes(frames, cycles)

            def times(o: float, v: float, w: float, p: float) -> List[float]:
                return clock_times(axes, o, v, w, p)
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
        return None
    own = times(own_clock["overhead"], own_clock["speed"], own_clock["yaw_rate"], own_clock["plan"])
    out: Dict[str, Any] = {
        SWEEP_PREFIX + "protocol": curve_average(own, c_s, horizon, 0.0),
        "sweep_time_error": max(abs(a - b) for a, b in zip(own, logged)),
        "sweep_frames": len(frames),
    }
    for clock in clocks:
        plan = clock["plan"]
        if plan == "measured":
            plan = None if plan_ms_median is None else plan_ms_median / 1000.0
        out[SWEEP_PREFIX + clock["name"]] = None if plan is None else curve_average(
            times(clock["overhead"], clock["speed"], clock["yaw_rate"], plan),
            c_s, horizon, 0.0)
    return out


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
               group_keys: Sequence[Tuple[str, str]],
               time_horizon: float = DEFAULT_TIME_HORIZON) -> Dict[str, Any]:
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
    error_at = _get(doc, "layers.drift.error_at_m", {}) or {}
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
        "no_goal": stop == "no_goal",
        "wall_clock": stop == "wall_clock",
        "failed": stuck or stop not in COMPLETED_STOPS,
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
        # protocol amendments (absent in results written before them)
        "floor": _get(doc, "panorama.c_s_after"),
        "panorama_frames": _get(doc, "panorama.frames"),
        "time_auc": time_axis_auc(path, time_horizon),
        "ap_vacuity": final.get("ap_vacuity"),
        "auprc_vacuity": final.get("auprc_vacuity"),
        "misclass_rate": final.get("misclass_rate"),
        "drift_at_5": error_at.get("5") if isinstance(error_at, dict) else None,
        "drift_at_10": error_at.get("10") if isinstance(error_at, dict) else None,
        "drift_at_20": error_at.get("20") if isinstance(error_at, dict) else None,
        "lm_one_to_one": _get(doc, "layers.objects.landmark_assignment.matched_one_to_one"),
        "lm_one_to_one_error": _get(doc,
                                    "layers.objects.landmark_assignment.mean_error_one_to_one"),
        "instances_seen": _get(doc, "layers.objects.landmark_assignment.instances_seen"),
        "carve_max_range": _get(doc, "layers.free_space.carve_max_range"),
        "rays_beyond_range": _get(doc, "layers.free_space.rays_beyond_range"),
        "rays_no_hit": _get(doc, "layers.free_space.rays_no_hit"),
        "not_navigable": (_get(doc, "executor.rejected_by_reason", {}) or {}).get(
            "not_navigable"),
        "git_hash": _get(doc, "provenance.git_hash"),
        # free turns after the start panorama (absent in results written before)
        "cov_rate_no_zero_path": final.get("cov_rate_no_zero_path"),
        "zero_path_c_s_gain": final.get("zero_path_c_s_gain"),
        "zero_path_frames": final.get("zero_path_frames"),
        "protocol": protocol_of(doc),
        # the mission-time protocol (absent in results written before it)
        "cov_time_auc": final.get("cov_time_auc"),
        "time_range": final.get("time_range_s"),
        "c_s_at_time": final.get("c_s_at_time") or {},
        "quality": final.get("quality_at_time") or [],
        "sim_time": _get(doc, "executor.sim_time", final.get("sim_time")),
        "turn_rad": _get(doc, "executor.turn"),
        "motions": _get(doc, "executor.motions"),
        "acc_observed": final.get("acc_observed"),
        "budget_time_s": _get(doc, "budget.time_s"),
        "clock": {"overhead": _get(doc, "executor_config.goal_overhead", 0.0),
                  "speed": _get(doc, "executor_config.speed", 0.5),
                  "yaw_rate": _get(doc, "executor_config.yaw_rate", 0.6),
                  "plan": _get(doc, "executor_config.plan_time", 2.0),
                  # frames in time (> 0) and what their rescoring needs
                  "frame_period": _get(doc, "executor_config.frame_period", 0.0) or 0.0,
                  "panorama": _get(doc, "executor_config.start_panorama_frames", 1) or 1,
                  "fallback_turn_deg": _get(doc, "executor_config.fallback_turn_deg", 90.0)},
    }


def protocol_of(doc: Dict[str, Any]) -> Tuple:
    """The protocol switches of a result (PROTOCOL_KEYS), in order."""
    return tuple(_get(doc, path, default) for _, path, default in PROTOCOL_KEYS)


def protocol_label(protocol: Tuple) -> str:
    """``pano=4,steps=200,...``: a protocol as one table cell."""
    def text(value: Any) -> str:
        if isinstance(value, bool):
            return "on" if value else "off"
        if isinstance(value, float) and value == int(value):
            return str(int(value))
        return "?" if value is None else str(value)
    shown = list(zip(PROTOCOL_KEYS, protocol))
    # The time budget and the clock: only when they are not the first protocol's.
    if all(value == default for (_, _, default), value in shown[PROTOCOL_KEYS_ALWAYS:]):
        shown = shown[:PROTOCOL_KEYS_ALWAYS]
    return ",".join(f"{name}={text(v)}" for (name, _, _), v in shown)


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
                  group_keys: Sequence[Tuple[str, str]] = DEFAULT_GROUP_KEYS,
                  time_horizon: float = DEFAULT_TIME_HORIZON
                  ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """(episodes, result paths, warnings). Two results of one episode under
    different protocols are not duplicates: when the roots hold more than one
    protocol, every episode gets the extra grouping column ``protocol``."""
    episodes, paths, warnings = [], [], []
    seen: Dict[Tuple, str] = {}
    for path in find_result_files(roots):
        doc = load_result(path)
        if doc is None:
            continue
        ep = episode_of(doc, path, group_keys, time_horizon)
        paths.append(path)
        key = (ep["scan"], ep["start"], ep["seed"], ep["policy"], ep["model"],
               tuple(sorted(ep["extras"].items())), ep["protocol"])
        if key in seen:
            warnings.append(f"duplicate episode, kept {seen[key]}, ignored {path}")
            continue
        seen[key] = path
        episodes.append(ep)
    protocols = sorted({ep["protocol"] for ep in episodes}, key=str)
    if len(protocols) > 1:
        for ep in episodes:
            ep["extras"]["protocol"] = protocol_label(ep["protocol"])
        warnings.append(f"the results come from {len(protocols)} protocol versions: "
                        + "; ".join(protocol_label(p) for p in protocols)
                        + "; the column protocol keeps them apart (groups and pairs)")
    return episodes, paths, warnings


# -----------------------------------------------------------------------------
# groups
# -----------------------------------------------------------------------------

def extra_columns(episodes: Sequence[Dict[str, Any]],
                  missing: Sequence[Dict[str, str]] = ()) -> List[str]:
    """Extra grouping columns present in at least one episode, sorted; "tag"
    also when a missing episode (a manifest row) has a grid label."""
    columns = {k for ep in episodes for k in ep["extras"]}
    if any(row.get("label") for row in missing):
        columns.add("tag")
    return sorted(columns)


def group_key(ep: Dict[str, Any], extras: Sequence[str]) -> Tuple:
    return (ep["policy"], ep["model"]) + tuple(str(ep["extras"].get(k, "-")) for k in extras)


def unit_of(ep: Dict[str, Any]) -> Tuple:
    """The paired unit of an episode: (scan, start, seed)."""
    return (ep["scan"], ep["start"], ep["seed"])


def mean_std(values: Sequence[Optional[float]]) -> Tuple[float, float, int]:
    """Mean, sample standard deviation (0 for one value) and count of the
    values that are present."""
    x = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if x.size == 0:
        return float("nan"), float("nan"), 0
    return float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0, int(x.size)


def _pool(episodes: Sequence[Dict[str, Any]]):
    """(summed confusion, summed unobserved_gt, scored classes, episodes used)."""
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
    return conf_sum, unobs_sum, classes, used


def _miou_of_sums(conf_sum, unobs_sum, classes) -> Dict[str, Any]:
    out = {"miou": float("nan"), "miou_observed": float("nan"), "acc": float("nan"),
           "classes": 0}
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


def pooled_miou(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool the confusion matrices of the episodes (pool_folds.py layout)."""
    conf_sum, unobs_sum, classes, used = _pool(episodes)
    out = _miou_of_sums(conf_sum, unobs_sum, classes)
    out["episodes_pooled"] = used
    return out


def quality_times(episodes: Sequence[Dict[str, Any]]) -> List[float]:
    """The checkpoint times of ``final.quality_at_time`` in the episodes, sorted."""
    return sorted({float(q["t"]) for ep in episodes for q in ep.get("quality", [])
                   if isinstance(q, dict) and isinstance(q.get("t"), (int, float))})


def quality_key(t: float, name: str) -> str:
    """Column of a checkpoint number, e.g. ``q30_miou_pooled``."""
    return f"q{t:g}_{name}"


def quality_columns(times: Sequence[float]) -> List[str]:
    return [quality_key(t, name) for t in times
            for name in ("n", "miou_pooled", "miou_pooled_observed", "acc_observed_mean",
                         "vacuity_mean", "c_s_mean")]


def quality_of_group(episodes: Sequence[Dict[str, Any]], times: Sequence[float]
                     ) -> Dict[str, Any]:
    """The checkpoint columns of one group: at every time the pooled mIoU of
    the maps at the checkpoint (confusion matrices summed over the episodes),
    the mean accuracy on observed voxels, the mean vacuity and the mean C_s
    of the coverage curve at that time."""
    row: Dict[str, Any] = {}
    for t in times:
        at: List[Dict[str, Any]] = []
        acc, vacuity, c_s = [], [], []
        for ep in episodes:
            for q in ep.get("quality", []):
                if isinstance(q, dict) and q.get("t") is not None and float(q["t"]) == t:
                    at.append({"path": ep["path"], "confusion": q.get("confusion"),
                               "unobserved_gt": q.get("unobserved_gt"),
                               "miou_classes": ep.get("miou_classes")})
                    acc.append(q.get("acc_observed"))
                    vacuity.append(q.get("mean_vacuity"))
                    break
            # The curve at t, as the tool wrote it (keys with one decimal).
            c_s.append((ep.get("c_s_at_time") or {}).get(f"{t:.1f}"))
        pooled = pooled_miou(at)
        row[quality_key(t, "n")] = pooled["episodes_pooled"]
        row[quality_key(t, "miou_pooled")] = pooled["miou"]
        row[quality_key(t, "miou_pooled_observed")] = pooled["miou_observed"]
        row[quality_key(t, "acc_observed_mean")] = mean_std(acc)[0]
        row[quality_key(t, "vacuity_mean")] = mean_std(vacuity)[0]
        row[quality_key(t, "c_s_mean")] = mean_std(c_s)[0]
    return row


def _tag_of(key: Tuple, extras: Sequence[str]) -> str:
    """The grid label of a group key, "-" when untagged or without a tag column."""
    if "tag" not in extras:
        return "-"
    return key[2 + list(extras).index("tag")]


def summarize_groups(episodes: Sequence[Dict[str, Any]],
                     missing: Sequence[Dict[str, str]] = ()) -> List[Dict[str, Any]]:
    """One summary row per group, sorted by the group key. A missing episode
    (a manifest row without a result) is counted in every group of its
    (policy, model, grid label); the other extra columns (a drift level read
    from the results) cannot be known for it and are ignored."""
    extras = extra_columns(episodes, missing)
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for ep in episodes:
        groups.setdefault(group_key(ep, extras), []).append(ep)
    times = quality_times(episodes)
    sweep_names = sorted({k for ep in episodes for k in ep if k.startswith(SWEEP_PREFIX)})
    missing_count: Dict[Tuple, int] = {}
    for row in missing:
        policy, model = row.get("policy", "?"), row.get("semantic", "?")
        tag = row.get("label") or "-"
        matches = [k for k in groups
                   if k[0] == policy and k[1] == model and _tag_of(k, extras) == tag]
        if not matches:
            # A group with nothing but missing episodes still gets a row.
            matches = [(policy, model) + tuple(tag if k == "tag" else "-" for k in extras)]
        for key in matches:
            missing_count[key] = missing_count.get(key, 0) + 1
    rows = []
    for key in sorted(set(groups) | set(missing_count)):
        eps = sorted(groups.get(key, []), key=lambda e: (e["scan"], e["start"], e["seed"]))
        row: Dict[str, Any] = {"policy": key[0], "model": key[1]}
        for name, value in zip(extras, key[2:]):
            row[name] = value
        row["n"] = len(eps)
        row["rooms"] = len({e["room"] for e in eps})
        for metric in (("cov_rate", "ep_auc", "c_s", "path_m", "steps", "wall_s") +
                       LAYER_METRICS + EXTRA_METRICS + tuple(sweep_names)):
            mean, std, count = mean_std([e.get(metric) for e in eps])
            row[metric + "_mean"] = mean
            row[metric + "_std"] = std
            row[metric + "_n"] = count  # episodes behind the mean
        row["has_layers"] = any(e.get("has_layers") for e in eps)
        row["stuck"] = sum(1 for e in eps if e["stuck"])
        row["no_goal"] = sum(1 for e in eps if e.get("no_goal"))
        row["wall_clock"] = sum(1 for e in eps if e.get("wall_clock"))
        row["failed"] = sum(1 for e in eps if e["failed"])
        row["bad_exit"] = sum(1 for e in eps if e["exit_code"] not in (None, 0))
        row["missing"] = missing_count.get(key, 0)
        pooled = pooled_miou(eps)
        row["miou_pooled"] = pooled["miou"]
        row["miou_pooled_observed"] = pooled["miou_observed"]
        row["acc_pooled"] = pooled["acc"]
        row["miou_classes"] = pooled["classes"]
        row["budget_time"] = sum(1 for e in eps if e["stop"] == "budget_time")
        row.update(quality_of_group(eps, times))
        rows.append(row)
    return rows


def common_units(episodes: Sequence[Dict[str, Any]]) -> Tuple[set, int]:
    """(units present in every group, number of groups)."""
    extras = extra_columns(episodes)
    by_group: Dict[Tuple, set] = {}
    for ep in episodes:
        by_group.setdefault(group_key(ep, extras), set()).add(unit_of(ep))
    if not by_group:
        return set(), 0
    shared = set.intersection(*by_group.values())
    return shared, len(by_group)


# -----------------------------------------------------------------------------
# paired differences
# -----------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) +
                 a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """CDF of Student's t distribution with ``df`` degrees of freedom."""
    x = df / (df + t * t)
    tail = 0.5 * _betainc(0.5 * df, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Quantile of Student's t (bisection on the CDF, |error| < 1e-12)."""
    if not 0.0 < p < 1.0 or not df > 0:
        return float("nan")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_quantile(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def t_interval(room_values: Sequence[float], level: float = 0.95) -> Tuple[float, float]:
    """Student t interval of the mean of per-room values (df = rooms - 1);
    (nan, nan) with fewer than 2 rooms."""
    x = np.asarray(list(room_values), dtype=np.float64)
    if x.size < 2:
        return float("nan"), float("nan")
    centre = float(x.mean())
    half = t_quantile(0.5 + 0.5 * level, x.size - 1) * float(x.std(ddof=1)) / math.sqrt(x.size)
    return centre - half, centre + half


def jackknife_t_interval(point: float, leave_one_out: Sequence[float],
                         level: float = 0.95) -> Tuple[float, float]:
    """Student t interval centred on ``point`` with the jackknife standard
    error of the leave-one-room-out values (df = rooms - 1); (nan, nan) with
    fewer than 2 rooms. For a mean of room means it is the t interval of
    ``t_interval``."""
    x = np.asarray(list(leave_one_out), dtype=np.float64)
    if x.size < 2:
        return float("nan"), float("nan")
    se = math.sqrt((x.size - 1) / x.size * float(np.sum((x - x.mean()) ** 2)))
    half = t_quantile(0.5 + 0.5 * level, x.size - 1) * se
    return point - half, point + half


def t_test_p(t: float, df: float) -> float:
    """Two-sided p-value of a Student t statistic (nan when undefined)."""
    if df is None or df < 1 or t is None or math.isnan(t):
        return float("nan")
    if math.isinf(t):
        return 0.0
    return min(1.0, max(0.0, 2.0 * (1.0 - t_cdf(abs(t), df))))


def paired_t_test(room_values: Sequence[float]) -> Tuple[float, float]:
    """(t, two-sided p) of the paired t test on per-room mean differences:
    t = mean / (sample std / sqrt(rooms)), df = rooms - 1. (nan, nan) with
    fewer than 2 rooms; all rooms equal: (+-inf, 0) for a non-zero mean and
    (nan, nan) for zero."""
    x = np.asarray(list(room_values), dtype=np.float64)
    if x.size < 2:
        return float("nan"), float("nan")
    mean, se = float(x.mean()), float(x.std(ddof=1)) / math.sqrt(x.size)
    if se == 0.0:
        if mean == 0.0:
            return float("nan"), float("nan")
        return math.copysign(float("inf"), mean), 0.0
    t = mean / se
    return t, t_test_p(t, x.size - 1)


def jackknife_t_test(point: float, leave_one_out: Sequence[float]) -> Tuple[float, float]:
    """(t, two-sided p) of ``point`` against zero with the jackknife standard
    error of the leave-one-room-out values, df = rooms - 1: the test whose
    95 % acceptance region is ``jackknife_t_interval``."""
    x = np.asarray(list(leave_one_out), dtype=np.float64)
    if x.size < 2:
        return float("nan"), float("nan")
    se = math.sqrt((x.size - 1) / x.size * float(np.sum((x - x.mean()) ** 2)))
    if se == 0.0:
        if point == 0.0:
            return float("nan"), float("nan")
        return math.copysign(float("inf"), point), 0.0
    t = point / se
    return t, t_test_p(t, x.size - 1)


def holm(p_values: Sequence[float]) -> List[float]:
    """Holm-adjusted p-values, in the order given: with the p-values sorted
    ascending, p(i) (m - i + 1), i = 1 .. m, made non-decreasing and capped
    at 1."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def comparison_name(row: Dict[str, Any], extras: Sequence[str]) -> str:
    """``policy[:tag]`` of a paired row."""
    tag = row.get("tag") if "tag" in extras else None
    return row["policy"] + (f":{tag}" if tag not in (None, "-") else "")


def holm_adjust(pairs: List[Dict[str, Any]], extras: Sequence[str],
                metrics: Sequence[str] = PRIMARY_METRICS,
                only: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Holm-adjust the p-values of the paired rows of each metric in
    ``metrics``, per family = the rows that compare against the same
    reference group (reference policy and label, model, the other extra
    columns). ``only`` (``policy`` or ``policy:tag`` names) restricts the
    families to these comparisons. Sets ``p_holm``, ``holm_m`` and
    ``holm_family`` on the rows of a family; returns one record per family:
    metric, reference, the comparisons, m."""
    wanted = None if not only else set(only)
    families: Dict[Tuple, List[Dict[str, Any]]] = {}
    for row in pairs:
        if row["metric"] not in metrics:
            continue
        p = row.get("p_value")
        if p is None or (isinstance(p, float) and math.isnan(p)):
            continue
        name = comparison_name(row, extras)
        if wanted is not None and name not in wanted and row["policy"] not in wanted:
            continue
        block = tuple(str(row.get(k, "-")) for k in extras if k != "tag")
        key = (row["metric"], row["reference"], row.get("reference_tag", "-"), row["model"]) + block
        families.setdefault(key, []).append(row)
    records = []
    for key in sorted(families, key=str):
        rows = families[key]
        adjusted = holm([float(r["p_value"]) for r in rows])
        reference = key[1] + (f":{key[2]}" if key[2] not in (None, "-") else "")
        label = f"{key[0]} vs {reference}"
        for row, p in zip(rows, adjusted):
            row["p_holm"] = p
            row["holm_m"] = len(rows)
            row["holm_family"] = label
        records.append({"metric": key[0], "reference": reference, "model": key[3],
                        "block": key[4:], "m": len(rows),
                        "comparisons": [comparison_name(r, extras) for r in rows]})
    return records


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


def hierarchical_bootstrap_pooled(units_by_room: Dict[str, Dict[Any, List[Tuple]]],
                                  statistic: Callable[[List[Tuple]], float],
                                  replicates: int, seed: int) -> Tuple[float, float]:
    """95 % percentile interval of ``statistic`` (a function of a list of
    units) under the same two-level resampling as hierarchical_bootstrap:
    rooms, then the starts inside each drawn room; every unit (seed) of a
    drawn start goes in."""
    rooms = sorted(units_by_room)
    per_room = [[units_by_room[r][s] for s in sorted(units_by_room[r], key=str)] for r in rooms]
    per_room = [starts for starts in per_room if starts]
    if not per_room or replicates <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    stats = np.empty(replicates, dtype=np.float64)
    for b in range(replicates):
        drawn: List[Tuple] = []
        for r in rng.integers(0, len(per_room), size=len(per_room)):
            starts = per_room[int(r)]
            for s in rng.integers(0, len(starts), size=len(starts)):
                drawn.extend(starts[int(s)])
        stats[b] = statistic(drawn)
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def choose_reference(policies: Sequence[str], wanted: str) -> Optional[str]:
    """``wanted`` if present, else the first policy by name (None if < 2)."""
    names = sorted(set(policies))
    if len(names) < 2:
        return None
    return wanted if wanted in names else names[0]


def parse_reference(text: str) -> Tuple[str, Optional[str]]:
    """``helix_full`` -> (helix_full, None); ``helix_full:rd05`` -> (helix_full,
    rd05); ``helix_full:`` -> (helix_full, "-"), the untagged one."""
    if ":" in text:
        policy, tag = text.split(":", 1)
        return policy, (tag if tag else "-")
    return text, None


def resolve_reference(key: Tuple, groups: Dict[Tuple, Any], extras: Sequence[str],
                      policy: str, tag: Optional[str]) -> Optional[Tuple]:
    """The group a group is paired with (see the module docstring), or None."""
    extras = list(extras)
    tag_at = 2 + extras.index("tag") if "tag" in extras else None

    def with_tag(value: str) -> Optional[Tuple]:
        if tag_at is None:
            return (policy,) + key[1:] if value == "-" else None
        out = list(key)
        out[0] = policy
        out[tag_at] = value
        return tuple(out)

    if tag is not None:
        ref = with_tag(tag)
        return ref if ref is not None and ref in groups and ref != key else None
    same = (policy,) + key[1:]
    if same in groups:
        if same != key:
            return same
    untagged = with_tag("-")
    if untagged is not None and untagged in groups and untagged != key:
        return untagged
    if same in groups or (untagged is not None and untagged in groups):
        return None  # the group is the reference itself
    # The reference policy is absent: the first policy by name of the block.
    names = sorted({k[0] for k in groups if k[1:] == key[1:]})
    ref_name = choose_reference(names, policy)
    if ref_name is None or ref_name == key[0]:
        return None
    return (ref_name,) + key[1:]


def _pair_row(key: Tuple, ref_key: Tuple, extras: Sequence[str], metric: str,
              **fields: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {"policy": key[0], "reference": ref_key[0], "model": key[1]}
    for name, value in zip(extras, key[2:]):
        row[name] = value
    row["reference_tag"] = _tag_of(ref_key, extras)
    row["metric"] = metric
    row.update(fields)
    return row


def paired_differences(episodes: Sequence[Dict[str, Any]], reference: str = "helix_full",
                       replicates: int = 2000, seed: int = 0, ci: str = "t",
                       metrics: Sequence[str] = PAIR_METRICS,
                       pooled: bool = True) -> List[Dict[str, Any]]:
    """Paired ``policy - reference`` rows per (group, metric), and the pooled
    mIoU difference (``pooled``). ``reference`` is POLICY[:TAG]; ``ci`` is
    "t" (Student t over per-room means) or "bootstrap" (hierarchical)."""
    if ci not in ("t", "bootstrap"):
        raise ValueError("ci must be t or bootstrap")
    extras = extra_columns(episodes)
    groups: Dict[Tuple, Dict[Tuple, Dict[str, Any]]] = {}
    for ep in episodes:
        groups.setdefault(group_key(ep, extras), {})[unit_of(ep)] = ep
    ref_policy, ref_tag = parse_reference(reference)
    rows = []
    # Blocks (model and extra columns) first, then the policy, as before.
    for key in sorted(groups, key=lambda k: (k[1:], k[0])):
        ref_key = resolve_reference(key, groups, extras, ref_policy, ref_tag)
        if ref_key is None:
            continue
        mine, theirs = groups[key], groups[ref_key]
        shared = sorted(set(mine) & set(theirs), key=str)
        if not shared:
            continue
        for metric in metrics:
            diffs: Dict[Tuple, float] = {}
            for unit in shared:
                a, b = mine[unit].get(metric), theirs[unit].get(metric)
                if a is None or b is None:
                    continue
                diffs[unit] = float(a) - float(b)
            if not diffs:
                continue
            by_room: Dict[str, List[float]] = {}
            by_start: Dict[str, Dict[Tuple, List[float]]] = {}
            for (scan, start, s), d in diffs.items():
                by_room.setdefault(room_of(scan), []).append(d)
                by_start.setdefault(room_of(scan), {}).setdefault((scan, start), []).append(d)
            t_stat, p_value = None, None
            if ci == "bootstrap":
                values = {room: {st: float(np.mean(v)) for st, v in starts.items()}
                          for room, starts in by_start.items()}
                mean, lo, hi = hierarchical_bootstrap(values, replicates, seed)
            else:
                mean = float(np.mean(list(diffs.values())))
                room_means = [float(np.mean(v)) for v in by_room.values()]
                lo, hi = t_interval(room_means)
                t_stat, p_value = paired_t_test(room_means)
            rows.append(_pair_row(
                key, ref_key, extras, metric, pairs=len(diffs), rooms=len(by_room),
                starts=sum(len(v) for v in by_start.values()), diff_mean=mean, ci_lo=lo,
                ci_hi=hi, replicates=replicates if ci == "bootstrap" else None,
                seed=seed if ci == "bootstrap" else None, ci_method=ci,
                df=len(by_room) - 1 if ci == "t" and len(by_room) >= 2 else None,
                wins=sum(1 for d in diffs.values() if d > 0), t_stat=t_stat,
                p_value=p_value))
        if pooled:
            row = _pooled_pair(key, ref_key, extras, mine, theirs, shared, ci, replicates, seed)
            if row is not None:
                rows.append(row)
    return rows


def _pooled_pair(key, ref_key, extras, mine, theirs, shared, ci, replicates, seed):
    """The pooled mIoU difference over the paired units that have a confusion
    matrix in both groups."""
    units = [u for u in shared if mine[u].get("confusion") and theirs[u].get("confusion")]
    if not units:
        return None

    def difference(chosen: Sequence[Tuple]) -> float:
        a = pooled_miou([mine[u] for u in chosen])["miou"]
        b = pooled_miou([theirs[u] for u in chosen])["miou"]
        return a - b

    point = difference(units)
    rooms: Dict[str, List[Tuple]] = {}
    starts: Dict[str, Dict[Tuple, List[Tuple]]] = {}
    for unit in units:
        scan, start, _ = unit
        rooms.setdefault(room_of(scan), []).append(unit)
        starts.setdefault(room_of(scan), {}).setdefault((scan, start), []).append(unit)
    t_stat, p_value = None, None
    if ci == "bootstrap":
        lo, hi = hierarchical_bootstrap_pooled(starts, difference, replicates, seed)
    else:
        # Centred on the pooled difference (verifier V3): the jackknife over rooms.
        leave_one_out = [difference([u for u in units if room_of(u[0]) != room])
                         for room in rooms] if len(rooms) >= 2 else []
        lo, hi = jackknife_t_interval(point, leave_one_out)
        t_stat, p_value = jackknife_t_test(point, leave_one_out)
    return _pair_row(key, ref_key, extras, POOLED_METRIC, pairs=len(units), rooms=len(rooms),
                     starts=sum(len(v) for v in starts.values()), diff_mean=point, ci_lo=lo,
                     ci_hi=hi, replicates=replicates if ci == "bootstrap" else None,
                     seed=seed if ci == "bootstrap" else None, ci_method=ci,
                     df=len(rooms) - 1 if ci == "t" and len(rooms) >= 2 else None, wins=None,
                     t_stat=t_stat, p_value=p_value)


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
    """mean +- std, with ``[k/N]`` when only k of the N episodes have a value."""
    mean, std = row[metric + "_mean"], row[metric + "_std"]
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "-"
    count, n = row.get(metric + "_n"), row.get("n")
    short = f" [{count}/{n}]" if count is not None and n is not None and count < n else ""
    return f"{mean:.{digits}f} +- {std:.{digits}f}{short}"


def format_aligned(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(r[i])) for r in [header] + list(body)) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip()
             for r in [header] + list(body)]
    return "\n".join(lines) + "\n"


def format_groups(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    header = (["policy", "model"] + list(extras) +
              ["N", "rooms", "Cov.Rate", "Cov.Rate no 0-path", "EpAUC", "C_s", "path m", "steps",
               "stuck", "no_goal", "failed", "wall_clock", "missing", "mIoU pooled",
               "mIoU pooled (obs)", "classes", "floor", "0-path gain", "time AUC", "AP_vac",
               "chance", "s/episode"])
    body = []
    for r in rows:
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), str(r["rooms"]), _pm(r, "cov_rate"),
                     _pm(r, "cov_rate_no_zero_path"), _pm(r, "ep_auc"),
                     _pm(r, "c_s"), _pm(r, "path_m", 2), _pm(r, "steps", 1), str(r["stuck"]),
                     str(r["no_goal"]), str(r["failed"]), str(r["wall_clock"]),
                     str(r["missing"]), _num(r["miou_pooled"]),
                     _num(r["miou_pooled_observed"]), str(r["miou_classes"]),
                     _pm(r, "floor"), _pm(r, "zero_path_c_s_gain"), _pm(r, "time_auc"),
                     _pm(r, "ap_vacuity"), _num(r["misclass_rate_mean"]), _pm(r, "wall_s", 1)])
    return format_aligned(header, body)


def format_time_protocol(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    """The primary metrics of the mission-time protocol and its clock numbers
    (groups whose results carry ``final.cov_time_auc``)."""
    header = (["policy", "model"] + list(extras) +
              ["N", "rooms", "mIoU pooled (A)", "CovTimeAUC (B)", "C_s end", "acc obs",
               "time s", "path m", "turn rad", "motions", "steps", "budget_time", "no_goal",
               "stuck"])
    body = []
    for r in rows:
        if not r.get("cov_time_auc_n"):
            continue
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), str(r["rooms"]), _num(r["miou_pooled"]),
                     _pm(r, "cov_time_auc"), _pm(r, "c_s"), _pm(r, "acc_observed"),
                     _pm(r, "sim_time", 1), _pm(r, "path_m", 2), _pm(r, "turn_rad", 1),
                     _pm(r, "motions", 1), _pm(r, "steps", 1), str(r.get("budget_time", 0)),
                     str(r["no_goal"]), str(r["stuck"])])
    return format_aligned(header, body) if body else ""


def format_quality(rows: Sequence[Dict[str, Any]], extras: Sequence[str],
                   times: Sequence[float]) -> str:
    """The quality checkpoints as columns: per checkpoint time the pooled
    mIoU (unobserved = wrong), the mean accuracy on observed voxels, the mean
    vacuity and the mean C_s."""
    header = ["policy", "model"] + list(extras) + ["N"]
    for t in times:
        header += [f"mIoU@{t:g}s", f"acc obs@{t:g}s", f"vacuity@{t:g}s", f"C_s@{t:g}s"]
    body = []
    for r in rows:
        if not any(r.get(quality_key(t, "n")) for t in times):
            continue
        line = [r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] + [str(r["n"])]
        for t in times:
            line += [_num(r.get(quality_key(t, "miou_pooled"))),
                     _num(r.get(quality_key(t, "acc_observed_mean"))),
                     _num(r.get(quality_key(t, "vacuity_mean"))),
                     _num(r.get(quality_key(t, "c_s_mean")))]
        body.append(line)
    return format_aligned(header, body) if body else ""


def format_sweep(rows: Sequence[Dict[str, Any]], extras: Sequence[str],
                 names: Sequence[str]) -> str:
    """Coverage-time AUC per group under each clock of the sweep."""
    header = (["policy", "model"] + list(extras) + ["N", "CovTimeAUC (tool)"] +
              [name for name in names])
    body = []
    for r in rows:
        if not any(r.get(SWEEP_PREFIX + name + "_n") for name in names):
            continue
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), _pm(r, "cov_time_auc")] +
                    [_pm(r, SWEEP_PREFIX + name) for name in names])
    return format_aligned(header, body) if body else ""


def format_layers(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    """Group means of the shared-layer numbers (groups that have them)."""
    header = (["policy", "model"] + list(extras) +
              ["N", "ATE_sim m", "drift@5 m", "drift@10 m", "drift@20 m", "final drift m",
               "landmarks", "1:1 matched", "instances seen", "max lm var m2", "LC events",
               "corrections", "fallbacks", "plan ms (median)"])
    body = []
    for r in rows:
        if not r.get("has_layers"):
            continue
        body.append([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras] +
                    [str(r["n"]), _pm(r, "ate"), _pm(r, "drift_at_5"), _pm(r, "drift_at_10"),
                     _pm(r, "drift_at_20"), _pm(r, "final_drift"), _pm(r, "landmarks", 1),
                     _pm(r, "lm_one_to_one", 1), _pm(r, "instances_seen", 1),
                     _pm(r, "max_landmark_var", 3), _pm(r, "lc_events", 1),
                     _pm(r, "robot_corrections", 1), _pm(r, "fallbacks", 1),
                     _pm(r, "plan_ms_median", 1)])
    return format_aligned(header, body) if body else ""


def _counts(counts: Dict[str, Any]) -> str:
    """``{"frontier": 3, "stall": 0}`` -> ``frontier:3`` (zero entries dropped)."""
    parts = [f"{k}:{v}" for k, v in sorted(counts.items()) if v]
    return " ".join(parts) if parts else "-"


def _ap_and_chance(e: Dict[str, Any]) -> str:
    if e.get("ap_vacuity") is None:
        return "-"
    return f"{_num(e['ap_vacuity'])}/{_num(e.get('misclass_rate'))}"


def format_episodes(episodes: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    """One row per episode: goals, rejections, layers and timing."""
    header = (["policy", "model"] + list(extras) +
              ["scan", "st", "seed", "steps", "path m", "C_s", "Cov.Rate", "EpAUC", "mIoU",
               "executed goals", "rejected goals", "not navigable because", "at robot",
               "blocked", "free outside", "fallb", "stop",
               "lmk", "max var", "LC",
               "corr", "ATE", "drift", "lmk ok", "lmk err", "s", "plan ms",
               "floor", "time AUC", "AP_vac/chance", "lmk 1:1", "drift@5/10/20",
               "0-path frames/gain", "Cov.Rate no 0-path"])
    body = []
    for e in sorted(episodes, key=lambda e: (group_key(e, extras), e["scan"], e["start"],
                                             e["seed"])):
        drift_at = "/".join(_num(e.get(k), 3) for k in ("drift_at_5", "drift_at_10",
                                                         "drift_at_20"))
        one_to_one = ("-" if e.get("lm_one_to_one") is None
                      else f"{e['lm_one_to_one']}/{e.get('instances_seen')}")
        zero_path = ("-" if e.get("zero_path_frames") is None
                     else f"{e['zero_path_frames']}/{_num(e.get('zero_path_c_s_gain'))}")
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
                     _num(e["plan_ms_median"], 1), _num(e.get("floor")),
                     _num(e.get("time_auc")), _ap_and_chance(e), one_to_one, drift_at,
                     zero_path, _num(e.get("cov_rate_no_zero_path"))])
    return format_aligned(header, body)


def _interval(r: Dict[str, Any]) -> str:
    lo, hi = r.get("ci_lo"), r.get("ci_hi")
    if lo is None or hi is None or (isinstance(lo, float) and math.isnan(lo)) or \
            (isinstance(hi, float) and math.isnan(hi)):
        return "n/a"
    return f"[{lo:+.4f}, {hi:+.4f}]"


def _p(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.4f}" if value >= 0.0001 else f"{value:.1e}"


def format_pairs(rows: Sequence[Dict[str, Any]], extras: Sequence[str]) -> str:
    header = (["policy", "reference", "ref tag", "model"] + list(extras) +
              ["metric", "pairs", "rooms", "starts", "wins", "diff", "95% CI", "ci", "p",
               "p Holm", "m"])
    body = []
    for r in rows:
        body.append([r["policy"], r["reference"], r.get("reference_tag", "-"), r["model"]] +
                    [str(r.get(k, "-")) for k in extras] +
                    [r["metric"], str(r["pairs"]), str(r["rooms"]), str(r["starts"]),
                     "-" if r.get("wins") is None else str(r["wins"]),
                     f"{r['diff_mean']:+.4f}", _interval(r), r.get("ci_method", "-"),
                     _p(r.get("p_value")), _p(r.get("p_holm")),
                     "-" if r.get("holm_m") is None else str(r["holm_m"])])
    return format_aligned(header, body)


GROUP_CSV = ("n", "rooms", "cov_rate_mean", "cov_rate_std", "ep_auc_mean", "ep_auc_std",
             "c_s_mean", "c_s_std", "path_m_mean", "path_m_std", "steps_mean", "steps_std",
             "stuck", "failed", "bad_exit", "missing", "miou_pooled", "miou_pooled_observed",
             "acc_pooled", "miou_classes", "wall_s_mean", "wall_s_std", "ate_mean", "ate_std",
             "final_drift_mean", "landmarks_mean", "max_landmark_var_mean", "lc_events_mean",
             "robot_corrections_mean", "fallbacks_mean", "plan_ms_median_mean",
             # protocol amendments
             "no_goal", "wall_clock", "floor_mean", "floor_std", "time_auc_mean",
             "time_auc_std", "ap_vacuity_mean", "ap_vacuity_std", "misclass_rate_mean",
             "drift_at_5_mean", "drift_at_10_mean", "drift_at_20_mean", "lm_one_to_one_mean",
             "instances_seen_mean",
             # free turns, and the episodes behind the drift@L means
             "cov_rate_no_zero_path_mean", "cov_rate_no_zero_path_std",
             "zero_path_c_s_gain_mean", "drift_at_5_n", "drift_at_10_n", "drift_at_20_n",
             # the mission-time protocol
             "cov_time_auc_mean", "cov_time_auc_std", "cov_time_auc_n", "sim_time_mean",
             "sim_time_std", "turn_rad_mean", "turn_rad_std", "motions_mean", "motions_std",
             "acc_observed_mean", "acc_observed_std", "budget_time")
EPISODE_CSV = ("scan", "room", "split", "start", "seed", "policy", "model", "cov_rate", "ep_auc",
               "c_s", "path_m", "steps", "frames", "stop", "stuck", "failed", "exit_code",
               "miou_episode", "wall_s", "fallbacks", "ate", "final_drift", "landmarks",
               "max_landmark_var", "lc_events", "robot_corrections", "landmark_matched",
               "landmark_error", "plan_ms_median", "at_robot", "blocked_clusters",
               "blocked_targets", "carve_no_return", "free_voxels", "free_outside",
               "band_free_voxels", "band_free_outside", "path",
               # protocol amendments
               "no_goal", "wall_clock", "floor", "panorama_frames", "time_auc", "ap_vacuity",
               "auprc_vacuity", "misclass_rate", "drift_at_5", "drift_at_10", "drift_at_20",
               "lm_one_to_one", "lm_one_to_one_error", "instances_seen", "carve_max_range",
               "rays_beyond_range", "rays_no_hit", "not_navigable", "git_hash",
               # free turns
               "cov_rate_no_zero_path", "zero_path_c_s_gain", "zero_path_frames",
               # the mission-time protocol
               "cov_time_auc", "time_range", "sim_time", "turn_rad", "motions", "acc_observed",
               "budget_time_s")
PAIR_CSV = ("metric", "pairs", "rooms", "starts", "diff_mean", "ci_lo", "ci_hi", "replicates",
            "seed", "ci_method", "df", "wins", "reference_tag",
            # the paired test and the Holm adjustment of the primary metrics
            "t_stat", "p_value", "p_holm", "holm_m", "holm_family")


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
                    help="reference of the paired differences, POLICY[:TAG] (default "
                         "helix_full: the group's own grid label if it has one, else "
                         "untagged; 'POLICY:' = untagged, 'POLICY:TAG' = that label)")
    ap.add_argument("--ci", choices=("t", "bootstrap"), default="t",
                    help="interval of the paired differences: t (Student t over per-room "
                         "mean differences, df = rooms - 1; the default) or bootstrap (the "
                         "earlier hierarchical bootstrap)")
    ap.add_argument("--bootstrap", type=int, default=2000, help="bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--common-units", action="store_true",
                    help="restrict every group, the pooled mIoU and the pairs to the "
                         "(scan, start, seed) units present in every group")
    ap.add_argument("--time-horizon", type=float, default=DEFAULT_TIME_HORIZON,
                    help="T of the coverage AUC over simulated time [s] (default 120)")
    ap.add_argument("--group-key", action="append", default=[],
                    help="extra dotted path of the result to group on (repeatable); its "
                         "column is named after the last component")
    ap.add_argument("--episode-table", action="store_true",
                    help="also print one row per episode: goals by type, rejections, "
                         "landmarks, drift and timing")
    ap.add_argument("--holm", nargs="*", default=None, metavar="POLICY[:TAG]",
                    help="restrict the Holm families of the primary metrics (miou_pooled, "
                         "cov_time_auc) to these comparisons; default: every comparison "
                         "against the same reference group")
    ap.add_argument("--clock-sweep", nargs="*", default=None,
                    metavar="NAME:OVERHEAD_S:SPEED:YAW_RATE[:PLAN]",
                    help="rescore the coverage-time AUC of the saved episodes under these "
                         "clocks (PLAN = seconds per planning cycle or 'measured'); without "
                         "a list: " + " ".join(DEFAULT_CLOCK_SWEEP))
    args = ap.parse_args(argv)
    if not args.time_horizon > 0.0:
        ap.error("--time-horizon must be > 0")
    clocks: List[Dict[str, Any]] = []
    if args.clock_sweep is not None:
        try:
            clocks = [parse_clock_spec(text) for text in
                      (args.clock_sweep or DEFAULT_CLOCK_SWEEP)]
        except ValueError as e:
            ap.error(str(e))
        names = [c["name"] for c in clocks]
        if len(set(names)) != len(names) or "protocol" in names:
            ap.error("--clock-sweep: the clock names must differ, and 'protocol' is taken")

    group_keys = list(DEFAULT_GROUP_KEYS) + [(k.split(".")[-1], k) for k in args.group_key]
    episodes, paths, warnings = load_episodes(args.roots, group_keys, args.time_horizon)
    manifest = read_manifests(args.roots)
    missing = missing_episodes(manifest, paths)
    for w in warnings:
        print("warning: " + w, file=sys.stderr)
    if not episodes and not missing:
        print("error: no helix_sim_benchmark result under " + ", ".join(args.roots),
              file=sys.stderr)
        return 1

    if clocks:
        for ep in episodes:
            ep.update(clock_sweep_of(ep["path"], clocks,
                                     ep.get("time_range") or args.time_horizon, ep["clock"],
                                     ep.get("plan_ms_median")) or {})

    loaded = len(episodes)
    if args.common_units:
        shared, n_groups = common_units(episodes)
        all_units = {unit_of(e) for e in episodes}
        episodes = [e for e in episodes if unit_of(e) in shared]
        print(f"common units: {len(shared)} of {len(all_units)} (scan, start, seed) units are "
              f"in all {n_groups} groups; {loaded - len(episodes)} episodes left out")

    extras = extra_columns(episodes, missing)
    groups = summarize_groups(episodes, missing)
    print(f"episodes: {loaded} results, {len(manifest)} expected by a manifest, "
          f"{len(missing)} missing")
    if "protocol" in extras:
        print("WARNING: the results come from more than one protocol version; the column "
              "protocol keeps them apart in the groups and the pairs")
    for r in groups:
        if r["missing"] > 0:
            label = " ".join([r["policy"], r["model"]] + [str(r.get(k, "-")) for k in extras])
            print(f"WARNING: group {label}: {r['missing']} expected episode(s) have no result; "
                  f"its means, pooled mIoU and pairs use the {r['n']} that do "
                  f"(--common-units restricts every group to the shared units)")
    wall = [e for e in episodes if e.get("wall_clock")]
    if wall:
        print(f"WARNING: {len(wall)} episode(s) stopped on the wall-clock cap (a safety net a "
              f"normal grid never reaches; counted as failed):")
        for e in wall:
            print("  " + e["path"])
    print("mean +- sample std over episodes ([k/N]: only k of the N have the value); mIoU "
          "pooled over the summed confusion matrices (unobserved = wrong); Cov.Rate no 0-path "
          "= Cov.Rate without the coverage of the planning steps that moved 0 m (fallback "
          "rotations, goals that only turn), a check a Cov.Rate claim must also pass; floor = "
          "C_s after the start panorama; 0-path gain = C_s gained on those steps; time AUC = "
          f"coverage over simulated time 0-{args.time_horizon:g} s; AP_vac = misclassification "
          "AP of the vacuity, chance = its misclassification rate; higher is better\n")
    sys.stdout.write(format_groups(groups, extras))
    if any(r["policy"] == "random" for r in groups):
        print("random = oracle-feasible random (amendment A12): its goals are drawn around the "
              "true pose and filtered on the ground-truth navigable grid")
    time_table = format_time_protocol(groups, extras)
    if time_table:
        print("\nmission-time protocol: the primary metrics of experiment 2 are (A) the final "
              "pooled mIoU (unobserved = wrong) and (B) CovTimeAUC = (1/T) integral of C_s over "
              "the simulated time 0..T (the tool's final.cov_time_auc); acc obs = accuracy on "
              "observed voxels; time, path, turn, motions and steps are per episode (motions = "
              "the turns of the start panorama, the executed goals and the fallback "
              "rotations); budget_time = episodes the time budget ended; higher is better "
              "for A, B, C_s and acc obs")
        sys.stdout.write(time_table)
    times = quality_times(episodes)
    quality_table = format_quality(groups, extras, times)
    if quality_table:
        print("\nquality checkpoints (the map after the first frame at or after t, the final "
              "map when the episode ended before): mIoU = pooled over the episodes, "
              "unobserved = wrong; acc obs = mean accuracy on observed voxels; vacuity = "
              "mean map vacuity, an unobserved voxel counts 1 (lower is better); C_s = mean "
              "of the coverage curve at t")
        sys.stdout.write(quality_table)
    layers = format_layers(groups, extras)
    if layers:
        print("\nshared layers, mean +- sample std over episodes (ATE_sim and drift@L m: lower "
              "is better, drift@L = position error when the path first reaches L m, [k/N] = "
              "only k of the N episodes reached L; 1:1 "
              "matched = landmarks assigned one to one to seen object instances within 0.5 m; "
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
              "error in m; s and plan ms are volatile; floor = C_s after the start panorama; "
              "lmk 1:1 = landmarks matched one to one / object instances seen)")
        sys.stdout.write(format_episodes(episodes, extras))
    if missing:
        print("\nmissing results (expected by a manifest, no result JSON):")
        for row in missing:
            print("  " + row["dir"])
    ended_early = [e for e in episodes if e["failed"] or e.get("no_goal")]
    if ended_early:
        print("\nepisodes that ended early (counted, curves carried forward; no_goal is a "
              "completed episode):")
        for e in ended_early:
            print(f"  {e['stop']}: {e['path']}")

    pairs = paired_differences(episodes, args.reference, args.bootstrap, args.seed, args.ci)
    families = holm_adjust(pairs, extras, PRIMARY_METRICS, args.holm)
    if pairs:
        if args.ci == "t":
            print("\npaired differences policy - reference over shared (scan, start, seed); "
                  "point = mean over the pairs; 95 % CI = Student t over the per-room mean "
                  "differences (df = rooms - 1), n/a with fewer than 2 rooms; miou_pooled = "
                  "difference of the pooled mIoUs of the paired units, its CI centred on it "
                  "with the jackknife error over rooms; wins = pairs with a positive "
                  "difference; a cov_rate claim must also hold on cov_rate_no_zero_path")
        else:
            print(f"\npaired differences policy - reference, hierarchical bootstrap "
                  f"(rooms, then starts; {args.bootstrap} replicates, seed {args.seed})")
        sys.stdout.write(format_pairs(pairs, extras))
        if args.ci == "t":
            print("p = two-sided paired t test on the per-room mean differences (df = rooms - "
                  "1); for miou_pooled, t = the pooled difference / its jackknife standard "
                  "error over rooms. p Holm = Holm-adjusted over the m comparisons of its "
                  "family, for the primary metrics " + ", ".join(PRIMARY_METRICS) + " only")
            for fam in families:
                block = "".join(f", {k}={v}" for k, v in
                                zip([k for k in extras if k != "tag"], fam["block"]))
                print(f"Holm family: {fam['metric']} against {fam['reference']} "
                      f"(model {fam['model']}{block}), m = {fam['m']}: "
                      + ", ".join(fam["comparisons"]))
            if not families:
                print("Holm: no family (a p-value needs at least 2 rooms)")
        else:
            print("no p-values and no Holm adjustment with --ci bootstrap")
        if any(r["rooms"] < 2 for r in pairs):
            if args.ci == "t":
                print("note: with one room there is no interval (n/a)")
            else:
                print("note: with one room the interval reflects the spread over starts only")
    else:
        print("\nno paired differences: fewer than two policies share (scan, start, seed)")

    sweep_pairs: List[Dict[str, Any]] = []
    if clocks:
        names = ["protocol"] + [c["name"] for c in clocks]
        print("\nclock sweep: the saved episodes are RESCORED, not flown again. They were "
              "flown and cut under the protocol clock; only the time axis of their frames "
              "changes: time = motions x overhead + path / speed + turn / yaw rate + "
              "planning cycles x plan, from the step and cycle logs. AUC of C_s over 0..T "
              "(T = the time range of each result, else --time-horizon), the curve held "
              "after the last frame. mean +- sample std over episodes")
        print("  protocol: each result's own clock (a check: it must reproduce CovTimeAUC)")
        for c in clocks:
            print(f"  {c['name']}: {clock_label(c)}")
        table = format_sweep(groups, extras, names)
        if table:
            sys.stdout.write(table)
        errors = [e["sweep_time_error"] for e in episodes if e.get("sweep_time_error") is not None]
        frames = sum(e.get("sweep_frames", 0) for e in episodes)
        if errors:
            auc_gap = [abs(e[SWEEP_PREFIX + "protocol"] - e["cov_time_auc"]) for e in episodes
                       if e.get(SWEEP_PREFIX + "protocol") is not None
                       and e.get("cov_time_auc") is not None]
            print(f"check: frame times rescored with the protocol clock differ from the logged "
                  f"sim_time by at most {max(errors):.4f} s ({len(errors)} episodes, {frames} "
                  f"frames)" + (f"; AUC differs from CovTimeAUC by at most {max(auc_gap):.6f}"
                                if auc_gap else ""))
        without = [e["path"] for e in episodes if e.get("sweep_time_error") is None]
        if without:
            print(f"WARNING: {len(without)} episode(s) have no step or cycle log and are not "
                  f"in the sweep")
        sweep_pairs = paired_differences(episodes, args.reference, args.bootstrap, args.seed,
                                         args.ci, metrics=[SWEEP_PREFIX + n for n in names],
                                         pooled=False)
        if sweep_pairs:
            print("paired differences policy - reference of the rescored AUC (the same "
                  "pairing and interval as above)")
            sys.stdout.write(format_pairs(sweep_pairs, extras))

    if args.csv:
        sweep_columns = [SWEEP_PREFIX + n + suffix for n in
                         (["protocol"] + [c["name"] for c in clocks] if clocks else [])
                         for suffix in ("_mean", "_std")]
        write_csv(args.csv, ["policy", "model"] + extras + list(GROUP_CSV) +
                  quality_columns(times) + sweep_columns, groups)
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
                  pairs + sweep_pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
