#!/usr/bin/env python3
"""
Search-and-rescue victims for the generated HELIX buildings (gazebo_world_gen.py): adds lying people to a
built level without changing anything else, so a seed gives the same building with or without victims.

Victim model: victim_lying (Rescue Randy by Open Robotics, CC-BY 4.0, rolled onto its back): a footprint
of 1.364 m (arms, model x) by 1.822 m (body, model y), 0.357 m high, below the UAV flight band, so the
navigable grid, the route and the starts do not change.

Placement rule (fixed before any run of round 5). Per building, drawn from numpy default_rng([seed, 5150])
in this order:
  under   2 victims with the upper body under a table or desk of a room (top >= 0.6 m): the point
          halfway between head and hips (0.48 m from the body centre towards the head) lies at the
          furniture centre +- 0.15 m, the body along or across its longer side (one of 4 headings), so the
          legs may reach out into the room; chairs and carpets may overlap
  beside  2 victims along one side of a bed, sofa, bookshelf, shelf, cabinet, counter, desk, table or
          refrigerator of a room (gap 0.05-0.30 m, body parallel to that side, centre anywhere along it)
  open    2 victims on the bare floor of a room (uniform cell, uniform heading)
Every victim lies inside the building, touches no wall, no other victim and no furniture (except the
overlaps allowed above), and its centre is at least 1.0 m from the UAV start. A host is used once. A kind
that cannot be placed in 500 draws falls back (under -> beside -> open) and the victim records it.

Output, per level, in --out: <level>_sar.json (the level with the victims appended to "items" with
"class": "person" and "victim": kind, plus "victims" and "victim_rule"), <level>_sar.world, and
models/ (links to the level's models and the victim model). Export with
gazebo_level_to_scan.py --worlds <out> --level <level> --json <out>/<level>_sar.json --scan <level>_sar.

usage: gazebo_victims.py --worlds <built worlds dir> --levels corridor_1001 ring_1003 \\
           --victim-model <dir of victim_lying> --out <dir>
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
from typing import List, Optional, Tuple

import numpy as np

HALF = (0.682, 0.911)            # victim footprint half extents [m]: model x (arms), model y (body)
TOP = 0.357
MODEL = "victim_lying"
STREAM = 5150
TRIES = 500
COUNTS = (("under", 2), ("beside", 2), ("open", 2))
UNDER_HOSTS = ("table", "desk")
BESIDE_HOSTS = ("bed", "sofa", "bookshelf", "shelves", "cabinet", "counter", "desk", "table", "refrigerator")
OVERLAP_OK = ("floor mat",)
UNDER_OVERLAP_OK = ("floor mat", "chair")
JITTER = 0.15
TORSO = 0.48                     # [m] body centre -> point halfway between head and hips (towards the head, -y)
GAP = (0.05, 0.30)
START_DIST = 1.0
FALLBACK = {"under": "beside", "beside": "open", "open": None}


class Level:
    """the cells of a built level (its _grid.npz) and the cell masks of its furniture"""

    def __init__(self, lv: dict, grid: dict):
        self.lv = lv
        self.res = float(grid["resolution"])
        self.x0, self.y0 = (float(v) for v in grid["origin"])
        self.walls = np.asarray(grid["walls"], bool)
        self.interior = (np.asarray(grid["free"], bool) | np.asarray(grid["occupied"], bool) |
                         np.asarray(grid["furniture"], bool)) & ~self.walls
        self.nj, self.ni = self.walls.shape
        ys = self.y0 + (np.arange(self.nj) + 0.5) * self.res
        xs = self.x0 + (np.arange(self.ni) + 0.5) * self.res
        self.X, self.Y = np.meshgrid(xs, ys)
        self.item_masks = [self.rect_mask(it["rect"]) for it in lv["items"]]
        self.room = np.full((self.nj, self.ni), "", dtype=object)
        for r in lv["rooms"]:
            self.room[self.rect_mask(r["cell"])] = r["room"]
        self.taken = np.zeros((self.nj, self.ni), bool)

    def rect_mask(self, rect) -> np.ndarray:
        x0, y0, x1, y1 = rect
        return (self.X >= x0) & (self.X <= x1) & (self.Y >= y0) & (self.Y <= y1)

    def victim_mask(self, cx: float, cy: float, yaw: float) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.X - cx, self.Y - cy
        return (np.abs(c * dx + s * dy) <= HALF[0]) & (np.abs(-s * dx + c * dy) <= HALF[1])

    def room_of(self, x: float, y: float) -> str:
        i = int(math.floor((x - self.x0) / self.res))
        j = int(math.floor((y - self.y0) / self.res))
        if 0 <= j < self.nj and 0 <= i < self.ni and self.room[j, i]:
            return str(self.room[j, i])
        return "corridor"

    def valid(self, m: np.ndarray, cx: float, cy: float, allowed: Tuple[str, ...], exempt: Optional[int]) -> bool:
        """inside the building, off the walls and the other victims, away from the start, and off every piece
        of furniture except the classes in `allowed` and the item `exempt` (the table a victim lies under)"""
        if not m.any() or (m & ~self.interior).any() or (m & self.walls).any() or (m & self.taken).any():
            return False
        # the victim must lie fully inside the grid: its footprint area in cells matches the rectangle area
        if m.sum() < 0.9 * (4 * HALF[0] * HALF[1]) / self.res ** 2:
            return False
        sx, sy = self.lv["start"][:2]
        if math.hypot(cx - sx, cy - sy) < START_DIST:
            return False
        for k, (it, im) in enumerate(zip(self.lv["items"], self.item_masks)):
            if k == exempt or it["class"] in allowed:
                continue
            if (m & im).any():
                return False
        return True


def aabb(cx: float, cy: float, yaw: float) -> List[float]:
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    hx, hy = c * HALF[0] + s * HALF[1], s * HALF[0] + c * HALF[1]
    return [round(cx - hx, 3), round(cy - hy, 3), round(cx + hx, 3), round(cy + hy, 3)]


def propose(kind: str, L: Level, rng: np.random.Generator, used: set):
    """one random proposal of a kind: (cx, cy, yaw, host, allowed) or None when the kind has no host left"""
    items = L.lv["items"]
    if kind == "open":
        cells = np.argwhere((L.room != "") & L.interior & ~L.taken)
        if len(cells) == 0:
            return None
        j, i = cells[int(rng.integers(len(cells)))]
        cx = L.x0 + (i + rng.uniform(0, 1)) * L.res
        cy = L.y0 + (j + rng.uniform(0, 1)) * L.res
        return cx, cy, float(rng.uniform(0, 2 * math.pi)), None, OVERLAP_OK
    hosts = [k for k, it in enumerate(items) if k not in used and it.get("room") != "corridor" and
             it["class"] in (UNDER_HOSTS if kind == "under" else BESIDE_HOSTS) and it["class"] != "person"]
    if kind == "under":
        hosts = [k for k in hosts if items[k].get("top", 0.0) >= 0.6]
    if not hosts:
        return None
    k = hosts[int(rng.integers(len(hosts)))]
    x0, y0, x1, y1 = items[k]["rect"]
    flip = math.pi * int(rng.integers(2))
    if kind == "under":
        tx = (x0 + x1) / 2 + rng.uniform(-JITTER, JITTER)          # the upper body lies here
        ty = (y0 + y1) / 2 + rng.uniform(-JITTER, JITTER)
        along = -math.pi / 2 if (x1 - x0) >= (y1 - y0) else 0.0    # body along the longer side
        yaw = along + (math.pi / 2) * int(rng.integers(4))
        # body centre = upper-body point + R(yaw) (0, TORSO): the head (model -y) points into the furniture
        return tx - math.sin(yaw) * TORSO, ty + math.cos(yaw) * TORSO, yaw, k, UNDER_OVERLAP_OK
    side = int(rng.integers(4))
    gap = rng.uniform(*GAP)
    if side in (0, 1):                                    # along the x- / x+ side: body along world y
        cx = x0 - gap - HALF[0] if side == 0 else x1 + gap + HALF[0]
        cy = rng.uniform(y0, y1)
        yaw = 0.0 + flip
    else:                                                 # along the y- / y+ side: body along world x
        cy = y0 - gap - HALF[0] if side == 2 else y1 + gap + HALF[0]
        cx = rng.uniform(x0, x1)
        yaw = -math.pi / 2 + flip
    return cx, cy, yaw, k, OVERLAP_OK


def place_victims(lv: dict, grid: dict, seed: int) -> List[dict]:
    L = Level(lv, grid)
    rng = np.random.default_rng([seed, STREAM])
    used: set = set()
    out = []
    for kind, n in COUNTS:
        for _ in range(n):
            want, got = kind, None
            while want is not None and got is None:
                for _ in range(TRIES):
                    p = propose(want, L, rng, used)
                    if p is None:
                        break
                    cx, cy, yaw, host, allowed = p
                    m = L.victim_mask(cx, cy, yaw)
                    if L.valid(m, cx, cy, allowed, host if want == "under" else None):
                        got = (cx, cy, yaw, host, m)
                        break
                if got is None:
                    want = FALLBACK[want]
            if got is None:
                raise SystemExit(f"{lv['level']}: cannot place a victim of kind {kind}")
            cx, cy, yaw, host, m = got
            L.taken |= m
            if host is not None:
                used.add(host)
            yaw = math.atan2(math.sin(yaw), math.cos(yaw))
            out.append({"model": MODEL, "class": "person", "room": L.room_of(cx, cy),
                        "pose": [round(cx, 3), round(cy, 3), 0.0, round(yaw, 4)], "rect": aabb(cx, cy, yaw),
                        "top": TOP, "obstacle": False, "victim": want, "wanted": kind,
                        "host": None if host is None else {"index": host, "class": lv["items"][host]["class"]}})
    return out


def with_victims(lv: dict, victims: List[dict], seed: int) -> dict:
    out = copy.deepcopy(lv)
    out["items"] = out["items"] + victims
    out["victims"] = [{"index": len(lv["items"]) + k, "kind": v["victim"], "wanted": v["wanted"],
                       "pose": v["pose"], "host": v["host"]} for k, v in enumerate(victims)]
    out["victim_rule"] = {"seed": seed, "stream": STREAM, "counts": dict(COUNTS), "model": MODEL,
                          "half_extent_m": list(HALF), "top_m": TOP, "jitter_m": JITTER, "gap_m": list(GAP),
                          "start_dist_m": START_DIST, "tries": TRIES}
    return out


def world_with_victims(world: str, level: str, victims: List[dict]) -> str:
    body = "".join(f'\n    <include><uri>model://{MODEL}</uri><name>{level}_victim_{k}</name><static>true</static>'
                   f'<pose>{v["pose"][0]:.3f} {v["pose"][1]:.3f} 0.000 0 0 {v["pose"][3]:.4f}</pose></include>'
                   for k, v in enumerate(victims))
    if "</world>" not in world:
        raise ValueError("no </world> in the world file")
    return re.sub(r"(\s*)</world>", body + r"\1</world>", world, count=1)


def link_models(src_models: str, dst_models: str, victim_model: str) -> None:
    os.makedirs(dst_models, exist_ok=True)
    if os.path.abspath(src_models) != os.path.abspath(dst_models):
        for name in sorted(os.listdir(src_models)):
            dst = os.path.join(dst_models, name)
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(os.path.join(src_models, name)), dst)
    dst = os.path.join(dst_models, MODEL)
    if not os.path.lexists(dst):
        os.symlink(os.path.abspath(victim_model), dst)


def seed_of(worlds: str, level: str) -> int:
    spec = os.path.join(worlds, level + "_spec.json")
    if not os.path.exists(spec):
        raise SystemExit(f"{spec} missing: the victims are drawn from the building seed")
    return int(json.load(open(spec))["seed"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--levels", nargs="+", required=True)
    ap.add_argument("--victim-model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    link_models(os.path.join(args.worlds, "models"), os.path.join(args.out, "models"), args.victim_model)
    for level in args.levels:
        lv = json.load(open(os.path.join(args.worlds, level + ".json")))
        grid = dict(np.load(os.path.join(args.worlds, level + "_grid.npz")))
        seed = seed_of(args.worlds, level)
        victims = place_victims(lv, grid, seed)
        json.dump(with_victims(lv, victims, seed), open(os.path.join(args.out, level + "_sar.json"), "w"), indent=1)
        world = open(os.path.join(args.worlds, level + ".world")).read()
        open(os.path.join(args.out, level + "_sar.world"), "w").write(world_with_victims(world, level + "_sar", victims))
        kinds = ", ".join(f"{v['victim']}" + (f" (wanted {v['wanted']})" if v["victim"] != v["wanted"] else "") +
                          (f" {v['host']['class']}" if v["host"] else "") for v in victims)
        print(f"{level}_sar: seed {seed}, {len(victims)} victims: {kinds}", flush=True)


if __name__ == "__main__":
    main()
