#!/usr/bin/env python3
"""
Flies the explorer alone and HELIX in a building of recording_to_building.py, in simulation.

    explore_building.py <folder> <name> [--starts 3] [--drift medium] [--tolerance 0.05]

<folder> is the --out of recording_to_building.py. The first call also finds the surface that a robot can see at all and picks the
places to start, which takes a minute or two. Prints how much of this surface is seen and how much is usable, and draws the paths.

The robot is the simulated quadrotor of the HELIX tests: depth camera with 87 x 58 degrees and 4.5 m, 1.2 m above the floor, pitched
down 20 degrees, 2.3 m/s. Its odometry drifts as chosen, and the pose graph closes loops by registering the depth images. Every flown
path is replayed with 8 other draws of the drift. A surface is usable if it is seen and placed within the tolerance.

A narrow spot can stop a flight early, because the robot needs 0.6 m of free width. Such flights are marked.
Needs the built workspace (helix_sim_benchmark), numpy, opencv and trimesh.

Author: Anonymous Authors
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "..", "config")
FILES = ("helix_sim_scannet_time.yaml", "helix_sim_mapper.yaml", "helix_params.yaml", "helix_objects.yaml")
DRIFT = {"low": (2e-4, 7.5e-6, 1.97e-5), "medium": (3e-4, 2.5e-5, 6.58e-5), "high": (1.25e-2, 1.875e-4, 4.93e-4)}   # m2/m, rad2/m, rad2/rad
EXPLORER = ["enable_lattice=true", "rate_utility=true", "path_frame_period=1.0", "unknown_decay=0.5", "bonus_vacuity=0", "w_risk=0", "w_3d=0",
            "body_collision=lethal_only", "lattice_hit_weight=0.15", "lattice_novelty=0.1", "lattice_cache=true",
            "lattice_refine=400"]   # goals offered per decision, 40 in the paper. A scan has holes, behind them many goals are out of reach
RULES = {"explorer": "passive", "HELIX": "usable"}


def settings(folder, half):
    """The settings of the simulator with a map that is large enough for the building."""
    d = os.path.join(folder, "config")
    os.makedirs(d, exist_ok=True)
    for f in FILES:
        shutil.copy(os.path.join(CONFIG, f), d)
    path = os.path.join(d, FILES[0])
    lines = open(path).read().split("\n")
    i, = [k for k, line in enumerate(lines) if line.strip().startswith("margin_xy:")]
    lines[i] = f"    margin_xy: {half:.1f}"
    open(path, "w").write("\n".join(lines))
    return path


def picture(mesh, flights, file, cell=0.04):
    """The paths of the first start over the walls, side by side. A ring marks where HELIX looked back."""
    m = np.asarray(mesh.vertices)[np.asarray(mesh.faces)].mean(1)
    walls = m[np.abs(m[:, 2] - 1.2) < 0.3][:, :2]
    lo, n = walls.min(0) - 0.5, np.ceil((np.ptp(walls, axis=0) + 1) / cell).astype(int)
    views = []
    for name, (steps, cycles) in flights.items():
        img = np.full((n[1], n[0], 3), 255, np.uint8)
        at = lambda p: np.c_[(p[:, 0] - lo[0]) / cell, n[1] - 1 - (p[:, 1] - lo[1]) / cell].astype(np.int32)
        u = at(walls)
        img[u[:, 1], u[:, 0]] = 60
        color = (123, 137, 0) if name == "HELIX" else (150, 90, 40)
        cv2.polylines(img, [at(steps).reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in at(steps[:1])[0]), 6, color, -1, cv2.LINE_AA)
        for p in at(cycles) if len(cycles) else []:
            cv2.circle(img, tuple(int(v) for v in p), 6, (28, 122, 236), 2, cv2.LINE_AA)
        views.append(cv2.copyMakeBorder(img, 40, 0, 0, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        cv2.putText(views[-1], name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    cv2.imwrite(file, np.hstack(views))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("name")
    ap.add_argument("--starts", type=int, default=3, help="places to start, at most 5")
    ap.add_argument("--drift", default="medium", choices=DRIFT)
    ap.add_argument("--tolerance", type=float, default=0.05, choices=(0.05, 0.1, 0.2), help="m, how exact the map must be")
    ap.add_argument("--time", type=float, default=0, help="s, length of a mission, 0 = by the size of the building")
    ap.add_argument("--jobs", type=int, default=6, help="flights side by side")
    ap.add_argument("--bin", default=os.path.join(HERE, *[".."] * 4, "devel", "lib", "hesfm", "helix_sim_benchmark"))
    a = ap.parse_args()
    import trimesh
    root, cache, name = os.path.join(a.folder, "root"), os.path.join(a.folder, "cache"), a.name
    mesh = trimesh.load(os.path.join(root, "scans", name, f"{name}_vh_clean_2.ply"), process=False)
    where = ["--scan", name, "--scannet-root", root, "--cache-root", cache]
    config = settings(a.folder, float(np.hypot(*np.ptp(np.asarray(mesh.vertices)[:, :2], axis=0))) + 1)
    if not os.path.exists(os.path.join(cache, name, "summary.json")):
        r = subprocess.run([a.bin, "prepare", *where, "--config", config], capture_output=True, text=True)
        if r.returncode:
            sys.exit((r.stdout + r.stderr)[-2000:])
    area = json.load(open(os.path.join(cache, name, "summary.json")))["nav"]["navigable_area"]
    time = a.time or 30 * math.ceil(120 * math.sqrt(area / 33) / 30)
    print(f"{name}: {area:.0f} m2 free for the robot, missions of {time:.0f} s, {a.drift} drift")

    def fly(job):
        rule, start = job
        out = os.path.join(a.folder, "flights", name, rule)
        os.makedirs(out, exist_ok=True)
        stem = os.path.join(out, f"{name}_abl_p3p4_oracle_st{start}_s1_{a.drift}")
        q = DRIFT[a.drift]
        cmd = [a.bin, "run", *where, "--start-index", str(start), "--seed", "1", "--policy", "abl_p3p4", "--semantic", "oracle", "--out", out,
               "--config", config, "--starts", os.path.join(cache, name, "starts.yaml"), "--tag", a.drift, "--budget-time-s", str(time),
               "--wall-cap-s", "0", "--mapper-set", "benchmark.light_map=true", "--estimated-map",
               "--loc", f"q_xy={q[0]};q_psi={q[1]};q_turn={q[2]};draw={1000 + start};replays=8",
               "--goal-rule", f"rule={RULES[rule]}" + (f";tolerance={a.tolerance}" if rule == "HELIX" else "")]
        for s in EXPLORER:
            cmd += ["--set", "helix." + s]
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
        if r.returncode:
            sys.exit((r.stdout + r.stderr)[-2000:])
        return json.load(open(stem + ".json")), stem

    jobs = [(rule, s) for s in range(min(a.starts, 5)) for rule in RULES]
    with ThreadPoolExecutor(a.jobs) as pool:
        done = dict(zip(jobs, pool.map(fly, jobs)))
    k = done[jobs[0]][0]["localization"]["eps"].index(a.tolerance)
    print(f"\n{'start':6s}{'rule':10s}{'seen at the end':>16s}{'usable at the end':>19s}{'usable, mean over the mission':>31s}{'looks back':>12s}")
    for rule, s in jobs:
        j, stem = done[rule, s]
        R = j["localization"]["replays"]
        back = sum('"type": "loop_closure"' in line for line in open(stem + ".cycles.jsonl"))
        early = "" if j["executor"]["stop_reason"] == "budget_time" else f"   stopped after {j['executor']['sim_time']:.0f} s"
        print(f"{s:<6d}{rule:10s}{100 * j['final']['c_s']:14.0f} %{100 * np.mean([r['placed_end'][k] for r in R]):17.0f} %"
              f"{100 * np.mean([r['placed_auc'][k] for r in R]):29.0f} %{back:12d}{early}")
    flights = {}
    for rule in RULES:
        stem = done[rule, 0][1]
        P = [json.loads(line)["pose"] for line in open(stem + ".steps.jsonl")]
        C = [json.loads(line) for line in open(stem + ".cycles.jsonl")]
        flights[rule] = (np.array([[p["x"], p["y"]] for p in P]),
                         np.array([[c["pose_after"]["x"], c["pose_after"]["y"]] for c in C if c["type"] == "loop_closure"]))
    file = os.path.join(a.folder, f"{name}_flights.png")
    picture(mesh, flights, file)
    print(f"\npaths of the first start -> {file}")


if __name__ == "__main__":
    main()
