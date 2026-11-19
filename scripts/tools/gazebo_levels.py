#!/usr/bin/env python3
"""
Gazebo (classic) worlds of three difficulty levels built from ScanNet rooms, for a simulated UAV
(for example PX4 SITL).

    easy    one room in its own walled cell, no door
    medium  three rooms on a straight 2.0 m corridor, one 1.2 m door each
    hard    eight rooms around a loop corridor (1.6 m wide); every room has a door to the corridor and
            neighbouring rooms open into each other; 1.0 m doors, a 4 m dead end, shelves that narrow
            the corridor to 1.0 m, one dim room and one textureless room

The rooms keep their scanned mesh as the picture (colours baked into a texture, see
scannet_to_gazebo.py). Collision comes from the navigable grid of `helix_sim_benchmark prepare`
(<cache>/<scan>/nav.pgm): every cell with geometry in the flight band (1.2 +- 0.3 m) becomes part
of a box from the floor to 2.5 m. Thin walls close every room and corridor. A door goes where the
room's free space comes closest to the corridor; the wall, the occupied cells and the mesh faces
(above the floor) in the door's slab are removed.

The x500 spans 0.77 m tip to tip (rotors 0.256 m from the centre, 0.127 m propellers), so the
narrowest passage of the hard level (1.0 m) leaves 0.12 m on each side.

Output in --out, for every level L:
    models/<scan>/, <scan>_visual/  a room without doors, as written by scannet_to_gazebo.py
    models/L_<scan>/                a room with its door cut (and its dim or textureless variant)
    L.world        the base world, the rooms and one static model with the walls, the shelves
                   and the collision boxes
    L.json         rooms and their poses, doors, shelves, start pose, a route through every door,
                   safety box
    L_grid.npz     5 cm grid at flight height: free cells, obstacles, clearance [m]
    L_top.png      top-down preview; levels_top.png shows all levels at one scale

Usage:
    gazebo_levels.py --out ~/hesfm_runs/pairs_sim/worlds --base-world grass_plane_base.world
    gazebo_levels.py --out ... --base-world ... --level hard --no-models   # layout only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix_figures as hf  # noqa: E402  (read_mesh, default data paths)
import scannet_to_gazebo as s2g  # noqa: E402  (texture atlas, OBJ, SDF, world)

RES = 0.05              # grid cell [m]; the cell of the navigable grids of helix_sim_benchmark prepare
MARGIN = 2              # cells between a room's bounding box and its walls
WALL = 2                # wall thickness [cells]
WALL_H = 2.6            # wall height [m]
OCC_H = 2.5             # height of the collision boxes of a room's occupied cells [m]
SHELF_H = 1.8           # shelf height [m]
Z_FLIGHT = 1.2          # flight height of the route [m]
UAV_RADIUS = 0.38       # x500: rotors 0.256 m from the centre plus 0.127 m propellers
PATH_CLEARANCE = 0.45   # least clearance of every route segment [m]: the UAV radius + 7 cm
SHORTCUT_CLEARANCE = 0.6  # a straightened route keeps the planned path's clearance up to this [m]
NAV_CLEARANCE = 0.30    # clearance of the navigable cells (the HELIX benchmark's clearance) [m]
DIM = 0.3               # brightness of the dim room's texture
FLOOR_KEEP = 0.08       # mesh faces lower than this stay when a door is cut [m]
WALL_RGB = "0.88 0.87 0.84"     # corridor side of the walls
ROOM_RGB = [(0.93, 0.78, 0.55), (0.70, 0.85, 0.78), (0.95, 0.89, 0.58), (0.74, 0.81, 0.93),
            (0.91, 0.74, 0.79), (0.81, 0.89, 0.68), (0.84, 0.79, 0.92), (0.78, 0.88, 0.88)]  # room side, per room
FLOOR_RGB = "0.86 0.86 0.84"    # corridor floor
SHELF_RGB = "0.50 0.33 0.18"
GREY_RGB = (0.72, 0.72, 0.72)

# easy, medium: rooms as (scan, edge of the room with the corridor door, picture).
# hard: the rooms on each side of the loop (north and south: west to east, east: south to north);
# neighbours on a side also open into each other.
LEVELS: Dict[str, dict] = {
    "easy": {"layout": "single", "rooms": [("scene0549_00", None, "normal")]},
    "medium": {"layout": "corridor", "corridor": 2.0, "door": 1.2,
               "rooms": [("scene0647_00", "south", "normal"), ("scene0690_00", "south", "normal"),
                         ("scene0019_00", "north", "normal")]},
    "hard": {"layout": "ring", "corridor": 1.6, "door": 1.0, "dead_end": (4.0, 1.4), "shelf": (1.4, 0.6),
             "north": [("scene0644_00", "normal"), ("scene0131_00", "textureless"), ("scene0019_00", "normal")],
             "south": [("scene0316_00", "normal"), ("scene0426_00", "dim"), ("scene0690_00", "normal")],
             "east": [("scene0647_00", "normal"), ("scene0549_00", "normal")]},
}
NORMAL = {"south": (0, 1), "north": (0, -1), "west": (1, 0), "east": (-1, 0)}  # into the room


def level_rooms(cfg: dict) -> List[Tuple[str, Optional[str], str]]:
    """(scan, edge with the corridor door, picture) of every room of a level"""
    if cfg["layout"] != "ring":
        return cfg["rooms"]
    return ([(s, "south", pic) for s, pic in cfg["north"]] + [(s, "north", pic) for s, pic in cfg["south"]]
            + [(s, "west", pic) for s, pic in cfg["east"]])


def cells(m: float) -> int:
    return int(round(m / RES))


class Room:
    """A prepared scan: navigable grid (room frame, cells of RES) and the axis-aligned mesh."""

    def __init__(self, scan: str, cache: str, scannet_root: str, mesh: bool = True):
        d = os.path.join(cache, scan)
        s = json.load(open(os.path.join(d, "summary.json")))
        if abs(s["config"]["resolution"] - RES) > 1e-9:
            raise SystemExit(f"{scan}: grid resolution {s['config']['resolution']} != {RES}")
        n = s["nav"]
        raw = open(os.path.join(d, "nav.pgm"), "rb").read().split(b"\n", 3)
        nx, ny = (int(v) for v in raw[1].split())
        if raw[0] != b"P5" or (nx, ny) != (n["nx"], n["ny"]):
            raise SystemExit(f"{scan}: unexpected nav.pgm header")
        img = np.frombuffer(raw[3][:nx * ny], np.uint8).reshape(ny, nx)[::-1]   # row 0 = smallest y
        self.scan, self.ix0, self.iy0 = scan, n["ix0"], n["iy0"]
        self.occ = img == 160                     # geometry in the flight band
        jj, ii = np.nonzero(img > 0)
        # room-frame cells [a0, a1) x [b0, b1) of the room's cell, MARGIN cells around the scan
        self.box = (int(ii.min()) + self.ix0 - MARGIN, int(jj.min()) + self.iy0 - MARGIN,
                    int(ii.max()) + 1 + self.ix0 + MARGIN, int(jj.max()) + 1 + self.iy0 + MARGIN)
        self.starts = []
        sy = os.path.join(d, "starts.yaml")
        if os.path.exists(sy):
            import yaml
            self.starts = yaml.safe_load(open(sy))["starts"]
        self.xyz = self.rgb = self.faces = None
        if mesh:
            self.xyz, self.rgb, self.faces = hf.read_mesh(scannet_root, scan)
        self.floor = float(np.percentile(self.xyz[:, 2], 1)) if mesh else 0.0

    @property
    def size(self) -> Tuple[int, int]:
        return self.box[2] - self.box[0], self.box[3] - self.box[1]


class Placed:
    def __init__(self, room: Room, edge: Optional[str], picture: str, i0: int, j0: int):
        self.room, self.edge, self.picture = room, edge, picture
        self.t = (i0 - room.box[0], j0 - room.box[1])               # room-frame cell -> world cell
        w, h = room.size
        self.rect = (i0, j0, i0 + w, j0 + h)                        # world cells [I0, I1) x [J0, J1)
        self.slabs: List[Tuple[int, int, int, int]] = []           # door slabs, world cells
        self.model = room.scan + "_visual"


# ----------------------------------------------------------------------------
# layouts (world cells)
# ----------------------------------------------------------------------------

def layout(name: str, cfg: dict, rooms: Dict[str, Room]) -> dict:
    placed: List[Placed] = []
    out: dict = {"corridors": [], "extra": [], "along": {}, "targets": []}
    if cfg["layout"] == "single":
        scan, _, pic = cfg["rooms"][0]
        r = rooms[scan]
        placed.append(Placed(r, None, pic, r.box[0], r.box[1]))     # the room's own frame
        st = r.starts[0] if r.starts else None
        out["start"] = (st["x"], st["y"], st["yaw"]) if st else None
    elif cfg["layout"] == "corridor":
        cw = cells(cfg["corridor"])
        north = [x for x in cfg["rooms"] if x[1] == "south"]
        south = [x for x in cfg["rooms"] if x[1] == "north"]
        i = 0
        for scan, edge, pic in north:
            p = Placed(rooms[scan], edge, pic, i, cw + WALL)
            placed.append(p)
            i = p.rect[2] + WALL
        length_n = i - WALL
        length_s = sum(rooms[s].size[0] for s, _, _ in south) + WALL * (len(south) - 1)
        length = max(length_n, length_s)
        i = (length - length_s) // 2
        for scan, edge, pic in south:
            p = Placed(rooms[scan], edge, pic, i, -WALL - rooms[scan].size[1])
            placed.append(p)
            i = p.rect[2] + WALL
        out["corridors"] = [(0, 0, length, cw)]
        for p in placed:
            out["along"][p.room.scan] = (0, length)
        y = cw * RES / 2
        out["start"] = (0.8, y, 0.0)
        out["end"] = ((length * RES) - 0.8, y)
        out["cw"] = cw
    elif cfg["layout"] == "ring":
        cw = cells(cfg["corridor"])
        he = sum(rooms[s].size[1] for s, _ in cfg["east"]) + WALL * (len(cfg["east"]) - 1)
        ring_h = max(he, 2 * cw + 40)

        def row(side: str, edge: str, j_of) -> Tuple[List[Placed], int]:
            got, i = [], 0
            for scan, pic in cfg[side]:
                q = Placed(rooms[scan], edge, pic, i, j_of(rooms[scan]))
                got.append(q)
                i = q.rect[2] + WALL
            return got, i - WALL

        north, length_n = row("north", "south", lambda r: ring_h + WALL)
        south, length_s = row("south", "north", lambda r: -WALL - r.size[1])
        ring_w = max(length_n, length_s)
        east, j = [], (ring_h - he) // 2
        for scan, pic in cfg["east"]:
            q = Placed(rooms[scan], "west", pic, ring_w + WALL, j)
            east.append(q)
            j = q.rect[3] + WALL
        placed += north + south + east
        out["sides"] = {"south": south, "east": east, "north": north}
        # inner doors between neighbours: (room, its edge, neighbour, the neighbour's edge)
        out["inner"] = ([(a, "east", b, "west") for a, b in zip(north[:-1], north[1:])]
                        + [(a, "east", b, "west") for a, b in zip(south[:-1], south[1:])]
                        + [(a, "north", b, "south") for a, b in zip(east[:-1], east[1:])])
        out["corridors"] = [(0, 0, ring_w, cw), (0, ring_h - cw, ring_w, ring_h),
                            (0, 0, cw, ring_h), (ring_w - cw, 0, ring_w, ring_h)]
        dl, dw = cells(cfg["dead_end"][0]), cells(cfg["dead_end"][1])
        jd = ring_h // 2 - dw // 2
        out["extra"] = [(-dl, jd, 0, jd + dw)]
        for q in placed:
            out["along"][q.room.scan] = (0, ring_h) if q.edge == "west" else (0, ring_w)
        out["ring"] = (ring_w, ring_h)
        out["dead_end_cells"] = (dl, dw, jd)
        out["start"] = (cw * RES / 2, cw * RES / 2, 0.0)
        out["cw"] = cw
    out["placed"] = placed
    return out


# ----------------------------------------------------------------------------
# grid helpers
# ----------------------------------------------------------------------------

class Grid:
    def __init__(self, rects: List[Tuple[int, int, int, int]], pad: int):
        self.i0 = min(r[0] for r in rects) - pad
        self.j0 = min(r[1] for r in rects) - pad
        self.ni = max(r[2] for r in rects) + pad - self.i0
        self.nj = max(r[3] for r in rects) + pad - self.j0

    def zeros(self, dtype=bool) -> np.ndarray:
        return np.zeros((self.nj, self.ni), dtype=dtype)

    def sl(self, r: Tuple[int, int, int, int]):
        return slice(r[1] - self.j0, r[3] - self.j0), slice(r[0] - self.i0, r[2] - self.i0)

    def cell_of(self, x: float, y: float) -> Tuple[int, int]:
        """array (row, col) of a point in metres"""
        return int(math.floor(y / RES)) - self.j0, int(math.floor(x / RES)) - self.i0

    def xy_of(self, row: int, col: int) -> Tuple[float, float]:
        return (col + self.i0 + 0.5) * RES, (row + self.j0 + 0.5) * RES

    def extent(self) -> Tuple[float, float, float, float]:
        return self.i0 * RES, (self.i0 + self.ni) * RES, self.j0 * RES, (self.j0 + self.nj) * RES


def rectangles(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Cover a boolean grid with axis-aligned rectangles (col0, row0, col1, row1): runs of every row,
    merged with the rows below while the run stays the same."""
    out, active = [], {}
    for j in range(mask.shape[0] + 1):
        runs = set()
        if j < mask.shape[0]:
            d = np.diff(np.concatenate([[0], mask[j].astype(np.int8), [0]]))
            runs = set(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))
        for key in [k for k in active if k not in runs]:
            out.append((key[0], active.pop(key), key[1], j))
        for key in runs:
            active.setdefault(key, j)
    return out


def orient(a: np.ndarray, edge: str) -> np.ndarray:
    """rows = depth from the door edge, columns = position along it"""
    return {"south": a, "north": a[::-1, :], "west": a.T, "east": a.T[::-1, :]}[edge]


def door_options(g: Grid, p: Placed, occ: np.ndarray, edge: str, width: int) -> Dict[int, Tuple[int, int]]:
    """Door positions on `edge` of room p: {first wall cell along the edge (world): (rows to cut, row of
    the point behind the door)}, rows counted from the edge into the room. A position counts when the
    door's centre line reaches half the door width of clearance and then, without getting tighter than
    the UAV needs, the room's largest region that is clear for the UAV (the door's wall counted as an
    obstacle: along it the UAV cannot pass)."""
    i0, j0, i1, j1 = p.rect
    a = orient(occ[g.sl(p.rect)], edge)
    nv, nu = a.shape
    d = ndimage.distance_transform_edt(~a) if a.any() else np.full(a.shape, 1e9)
    u = np.arange(nu)[None, :] + 0.5
    v = np.arange(nv)[:, None] + 0.5
    clr = np.minimum(np.minimum(d - 0.5, u), np.minimum(nu - u, nv - v))     # cells; the door edge is open
    need, fit = width / 2.0, PATH_CLEARANCE / RES
    lab, n = ndimage.label(np.minimum(clr, v) >= fit, structure=np.ones((3, 3), bool))
    main = 1 + int(np.argmax(np.bincount(lab.ravel())[1:])) if n else -1
    base = i0 if edge in ("south", "north") else j0
    out = {}
    for s in range(4, nu - 4 - width + 1):
        c1, c2 = s + width // 2 - 1, s + width // 2
        col = np.minimum(clr[:, c1], clr[:, c2])
        inmain = (lab[:, c1] == main) | (lab[:, c2] == main)
        ok = np.nonzero(col >= need)[0]
        if not len(ok):
            continue
        depth = k = int(ok[0])
        while k < nv and col[k] >= fit and not inmain[k]:
            k += 1
        if k >= nv or col[k] < fit:
            continue
        win = np.arange(depth + cells(0.6), min(nv, depth + cells(1.6)))   # most open point 0.6-1.6 m in
        win = win[inmain[win] & (col[win] >= fit)]
        out[base + s] = (depth + 1, int(win[np.argmax(col[win])]) if len(win) else k)
    return out


def make_door(p: Placed, edge: str, start: int, width: int, cut: int, v_in: int) -> dict:
    """the door of room p on `edge` covering wall cells [start, start + width) along the edge"""
    i0, j0, i1, j1 = p.rect
    lo, hi = start, start + width
    if edge in ("south", "north"):
        wall = (lo, j0 - WALL, hi, j0) if edge == "south" else (lo, j1, hi, j1 + WALL)
        slab = (lo, j0, hi, j0 + cut) if edge == "south" else (lo, j1 - cut, hi, j1)
        across = (j0 - WALL / 2) if edge == "south" else (j1 + WALL / 2)
        inside = (j0 + v_in + 0.5) if edge == "south" else (j1 - v_in - 0.5)
        centre = ((lo + width / 2) * RES, across * RES)
        inside_xy = (centre[0], inside * RES)
    else:
        wall = (i0 - WALL, lo, i0, hi) if edge == "west" else (i1, lo, i1 + WALL, hi)
        slab = (i0, lo, i0 + cut, hi) if edge == "west" else (i1 - cut, lo, i1, hi)
        across = (i0 - WALL / 2) if edge == "west" else (i1 + WALL / 2)
        inside = (i0 + v_in + 0.5) if edge == "west" else (i1 - v_in - 0.5)
        centre = (across * RES, (lo + width / 2) * RES)
        inside_xy = (inside * RES, centre[1])
    return {"kind": "corridor", "room": p.room.scan, "edge": edge, "width_m": round(width * RES, 3),
            "centre": centre, "normal": NORMAL[edge], "cut_depth_m": round(cut * RES, 3), "wall_cells": wall,
            "slab_cells": slab, "inside": inside_xy, "room_cells": p.rect}


def place_door(g: Grid, p: Placed, occ: np.ndarray, width: int, along: Tuple[int, int]) -> dict:
    """Corridor door on p.edge: the shallowest cut, then the one nearest the middle of the edge."""
    opts = door_options(g, p, occ, p.edge, width)
    mid = (p.rect[0] + p.rect[2]) / 2 if p.edge in ("south", "north") else (p.rect[1] + p.rect[3]) / 2
    cand = [(cut, abs(s + width / 2 - mid), s, v_in) for s, (cut, v_in) in opts.items()
            if s >= along[0] + 4 and s + width <= along[1] - 4]
    if not cand:
        raise SystemExit(f"{p.room.scan}: no door position on the {p.edge} edge")
    cut, _, s, v_in = min(cand)
    return make_door(p, p.edge, s, width, cut, v_in)


def place_inner_door(g: Grid, a: Placed, ea: str, occ_a: np.ndarray, b: Placed, eb: str, occ_b: np.ndarray,
                     width: int) -> Tuple[dict, dict]:
    """Door through the wall between neighbours a and b: both cuts as shallow as possible."""
    oa, ob = door_options(g, a, occ_a, ea, width), door_options(g, b, occ_b, eb, width)
    both = sorted(set(oa) & set(ob))
    if not both:
        raise SystemExit(f"no door between {a.room.scan} and {b.room.scan}")
    mid = (both[0] + both[-1] + width) / 2
    s = min(both, key=lambda s: (max(oa[s][0], ob[s][0]), oa[s][0] + ob[s][0], abs(s + width / 2 - mid)))
    da, db = make_door(a, ea, s, width, *oa[s]), make_door(b, eb, s, width, *ob[s])
    da.update(kind="inner", other=b.room.scan, other_inside=db["inside"], other_slab_cells=db["slab_cells"],
              other_cut_depth_m=db["cut_depth_m"])
    return da, db


def free_interval(lo: int, hi: int, blocked: List[Tuple[int, int]], length: int) -> Optional[int]:
    """start of a run of `length` cells inside [lo, hi) that misses every blocked interval,
    centred in the longest free gap"""
    cuts = sorted((max(lo, a), min(hi, b)) for a, b in blocked if b > lo and a < hi)
    gaps, x = [], lo
    for a, b in cuts:
        if a > x:
            gaps.append((x, a))
        x = max(x, b)
    if hi > x:
        gaps.append((x, hi))
    gaps = [gp for gp in gaps if gp[1] - gp[0] >= length]
    if not gaps:
        return None
    a, b = max(gaps, key=lambda gp: gp[1] - gp[0])
    return (a + b - length) // 2


# ----------------------------------------------------------------------------
# route through every door
# ----------------------------------------------------------------------------

class Planner:
    """Shortest paths on the cells with clearance >= PATH_CLEARANCE that are connected to the
    start, kept away from obstacles."""

    def __init__(self, g: Grid, clr: np.ndarray, start: Tuple[float, float]):
        self.g, self.clr = g, clr
        ok = clr >= PATH_CLEARANCE
        lab, _ = ndimage.label(ok, structure=np.ones((3, 3), bool))
        r, c = g.cell_of(*start)
        if lab[r, c] == 0:
            raise SystemExit(f"start ({start[0]:.2f}, {start[1]:.2f}) has less than {PATH_CLEARANCE} m clearance")
        ok = lab == lab[r, c]
        idx = -np.ones(ok.shape, dtype=np.int64)
        idx[ok] = np.arange(int(ok.sum()))
        self.idx, self.ok = idx, ok
        rows, cols, w = [], [], []
        nj, ni = ok.shape
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):           # cell (j, i) -> (j + dj, i + di)
            i_lo, i_hi = max(0, -di), ni - max(0, di)
            a = ok[0:nj - dj, i_lo:i_hi] & ok[dj:nj, i_lo + di:i_hi + di]
            ja, ia = np.nonzero(a)
            ia = ia + i_lo
            jb, ib = ja + dj, ia + di
            c = np.minimum(clr[ja, ia], clr[jb, ib])
            step = math.hypot(dj, di) * RES
            rows.append(idx[ja, ia]); cols.append(idx[jb, ib])
            w.append(step * (1.0 + 2.0 * np.clip((0.8 - c) / 0.8, 0.0, None)))
        n = int(ok.sum())
        r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        self.graph = coo_matrix((np.concatenate([ww, ww]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                                shape=(n, n)).tocsr()
        self.cells = np.argwhere(ok)                    # node -> (row, col)

    def snap(self, x: float, y: float) -> int:
        r, c = self.g.cell_of(x, y)
        if 0 <= r < self.ok.shape[0] and 0 <= c < self.ok.shape[1] and self.ok[r, c]:
            return int(self.idx[r, c])
        d = np.hypot(self.cells[:, 0] - r, self.cells[:, 1] - c)
        k = int(np.argmin(d))
        if d[k] * RES > 0.5:
            raise SystemExit(f"route target ({x:.2f}, {y:.2f}) is {d[k] * RES:.2f} m from the free space")
        return k

    def los(self, a: Tuple[float, float], b: Tuple[float, float], need: float = PATH_CLEARANCE) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (RES / 2)))
        for k in range(n + 1):
            x, y = a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n
            r, c = self.g.cell_of(x, y)
            if not (0 <= r < self.ok.shape[0] and 0 <= c < self.ok.shape[1]) or self.clr[r, c] < need:
                return False
        return True

    def path(self, a: Tuple[float, float], b: Tuple[float, float]) -> List[Tuple[float, float]]:
        s, t = self.snap(*a), self.snap(*b)
        _, pred = dijkstra(self.graph, indices=s, return_predecessors=True)
        if pred[t] < 0 and s != t:
            raise SystemExit(f"no path from ({a[0]:.2f}, {a[1]:.2f}) to ({b[0]:.2f}, {b[1]:.2f})")
        nodes = [t]
        while nodes[-1] != s:
            nodes.append(int(pred[nodes[-1]]))
        pts = [self.g.xy_of(*self.cells[k]) for k in nodes[::-1]]
        cp = [float(self.clr[tuple(self.cells[k])]) for k in nodes[::-1]]
        # keep the farthest point in line of sight; a shortcut keeps the clearance of the path it
        # replaces (up to SHORTCUT_CLEARANCE)
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.los(pts[i], pts[j], max(PATH_CLEARANCE, min(SHORTCUT_CLEARANCE, min(cp[i:j + 1])))):
                j -= 1
            out.append(pts[j])
            i = j
        return out


def route_targets(name: str, lay: dict, doors: List[dict], planner: Planner, clr: np.ndarray,
                  g: Grid) -> List[Tuple[float, float]]:
    def visit(dr):
        n = dr["normal"]
        k = WALL / 2 * RES + lay["cw"] * RES / 2
        front = (dr["centre"][0] - n[0] * k, dr["centre"][1] - n[1] * k)
        return [front, tuple(dr["inside"]), front]

    start = lay["start"][:2]
    # by layout family (single room: neither "end" nor "ring"; corridor: "end"; ring: "ring"), so that
    # generated worlds (gazebo_world_gen.py) get the route of their family
    if "end" not in lay and "ring" not in lay:
        # a tour of the room: farthest-point samples of the open cells (clearance >= 0.6 m)
        ok = np.argwhere(planner.ok & (clr >= 0.6))
        pts = [np.array(g.cell_of(*start))]
        for _ in range(5):
            d = np.min([np.hypot(*(ok - q).T) for q in pts], axis=0)
            pts.append(ok[int(np.argmax(d))])
        tour, rest = [pts[0]], pts[1:]
        while rest:
            k = int(np.argmin([np.hypot(*(q - tour[-1])) for q in rest]))
            tour.append(rest.pop(k))
        return [start] + [g.xy_of(*q) for q in tour[1:]] + [start]
    if "end" in lay:
        out = [start]
        for dr in sorted(doors, key=lambda d: d["centre"][0]):
            out += visit(dr)
        return out + [lay["end"]]
    # hard: once around the loop (south side west to east, east side south to north, north side east
    # to west). On each side: in through the first room's door, through the inner doors to the last
    # room, out of its door, then in and out of every middle room's own door. Then the dead end and
    # back to the start.
    rw, rh = lay["ring"]
    h = lay["cw"] * RES / 2
    nw = (h, rh * RES - h)
    dl, dw, jd = lay["dead_end_cells"]
    junction = (h, (jd + dw / 2) * RES)
    end = (-dl * RES + 0.7, (jd + dw / 2) * RES)
    cor = {d["room"]: d for d in doors if d["kind"] == "corridor"}
    inn = {(d["room"], d["other"]): d for d in doors if d["kind"] == "inner"}

    def front(scan):
        return visit(cor[scan])[0]

    def through(a, b):
        if (a, b) in inn:
            return [tuple(inn[(a, b)]["inside"]), tuple(inn[(a, b)]["other_inside"])]
        return [tuple(inn[(b, a)]["other_inside"]), tuple(inn[(b, a)]["inside"])]

    out = [start]
    for side in ("south", "east", "north"):
        rs = [p.room.scan for p in lay["sides"][side]]
        rs = rs[::-1] if side == "north" else rs
        out += [front(rs[0]), tuple(cor[rs[0]]["inside"])]
        for a, b in zip(rs[:-1], rs[1:]):
            out += through(a, b)
        out += [tuple(cor[rs[-1]]["inside"]), front(rs[-1])]
        for r in rs[1:-1]:
            out += [front(r), tuple(cor[r]["inside"]), front(r)]
    return out + [nw, junction, end, junction, start]


def door_json(d: dict, cw: int) -> dict:
    """a door for the level file, in metres; a corridor door also gets the corridor point in front"""
    out = {k: v for k, v in d.items() if not k.endswith("_cells")}
    out["centre"] = [round(v, 3) for v in d["centre"]]
    out["inside"] = [round(v, 3) for v in d["inside"]]
    out["wall"] = [round(v * RES, 3) for v in d["wall_cells"]]
    out["slab"] = [round(v * RES, 3) for v in d["slab_cells"]]
    if d["kind"] == "inner":
        out["other_inside"] = [round(v, 3) for v in d["other_inside"]]
        out["other_slab"] = [round(v * RES, 3) for v in d["other_slab_cells"]]
    else:
        k = WALL / 2 * RES + cw * RES / 2
        out["front"] = [round(d["centre"][0] - d["normal"][0] * k, 3), round(d["centre"][1] - d["normal"][1] * k, 3)]
    return out


def segment_clearance(planner: Planner, a, b) -> float:
    """least clearance [m] along the straight segment a-b, sampled every 2.5 cm"""
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (RES / 2)))
    return float(min(planner.clr[planner.g.cell_of(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)]
                     for k in range(n + 1)))


def build_route(targets: List[Tuple[float, float]], planner: Planner, start_yaw: float) -> List[List[float]]:
    pts = [targets[0]]
    for a, b in zip(targets[:-1], targets[1:]):
        seg = planner.path(a, b)
        pts += [q for q in seg[1:] if math.hypot(q[0] - pts[-1][0], q[1] - pts[-1][1]) > 1e-6]
    route = [[pts[0][0], pts[0][1], Z_FLIGHT, start_yaw]]
    for q in pts[1:]:
        p = route[-1]
        yaw = math.atan2(q[1] - p[1], q[0] - p[0])
        route.append([q[0], q[1], Z_FLIGHT, yaw])
    return [[round(v, 3) for v in r] for r in route]


# ----------------------------------------------------------------------------
# models and world
# ----------------------------------------------------------------------------

def compact(xyz: np.ndarray, rgb: np.ndarray, faces: np.ndarray):
    used = np.unique(faces)
    remap = np.full(len(xyz), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return xyz[used], rgb[used], remap[faces]


def room_config(name: str, text: str) -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>{text}</description>
</model>
"""


def write_plain_room(out: str, room: Room) -> None:
    """<scan>/ and <scan>_visual/ exactly as scannet_to_gazebo.py writes them, if missing"""
    from PIL import Image
    mdir = os.path.join(out, "models", room.scan)
    if not os.path.exists(os.path.join(mdir, "meshes", room.scan + ".obj")):
        atlas, uv = s2g.bake_atlas(room.rgb, room.faces)
        os.makedirs(os.path.join(mdir, "meshes"), exist_ok=True)
        Image.fromarray(atlas).save(os.path.join(mdir, "meshes", room.scan + ".png"))
        with open(os.path.join(mdir, "meshes", room.scan + ".mtl"), "w") as f:
            f.write(f"newmtl {room.scan}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {room.scan}.png\n")
        s2g.write_obj(os.path.join(mdir, "meshes", room.scan + ".obj"), room.scan, room.xyz, room.faces, uv)
        open(os.path.join(mdir, "model.sdf"), "w").write(s2g.model_sdf(room.scan, room.scan, True))
        open(os.path.join(mdir, "model.config"), "w").write(s2g.model_config(room.scan, ""))
    vis = room.scan + "_visual"
    vdir = os.path.join(out, "models", vis)
    if not os.path.exists(os.path.join(vdir, "model.sdf")):
        os.makedirs(vdir, exist_ok=True)
        open(os.path.join(vdir, "model.sdf"), "w").write(s2g.model_sdf(vis, room.scan, False))
        open(os.path.join(vdir, "model.config"), "w").write(s2g.model_config(vis, ", no collision geometry"))


def kept_faces(p: Placed) -> np.ndarray:
    """faces of the room that stay: inside the room's cell, not in a door slab (above the floor)"""
    r = p.room
    cen = r.xyz[r.faces].mean(axis=1)
    x, y = cen[:, 0] / RES + p.t[0], cen[:, 1] / RES + p.t[1]               # world cells
    i0, j0, i1, j1 = p.rect
    keep = (x >= i0) & (x < i1) & (y >= j0) & (y < j1)
    for (a0, b0, a1, b1) in p.slabs:
        keep &= ~((x >= a0) & (x < a1) & (y >= b0) & (y < b1) & (cen[:, 2] > FLOOR_KEEP))
    return keep


def write_cut_room(out: str, name: str, p: Placed) -> Tuple[int, int]:
    from PIL import Image
    r = p.room
    keep = kept_faces(p)
    xyz, rgb, faces = compact(r.xyz, r.rgb, r.faces[keep])
    mdir = os.path.join(out, "models", name)
    os.makedirs(os.path.join(mdir, "meshes"), exist_ok=True)
    obj = os.path.join(mdir, "meshes", name + ".obj")
    if p.picture == "textureless":
        nrm = np.cross(xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        with open(obj, "w") as f:
            f.write(f"mtllib {name}.mtl\no {name}\n")
            f.writelines(f"v {q[0]:.5f} {q[1]:.5f} {q[2]:.5f}\n" for q in xyz)
            f.writelines(f"vn {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n" for q in nrm)
            f.write(f"usemtl {name}\ns off\n")
            f.writelines(f"f {a + 1}//{k + 1} {b + 1}//{k + 1} {c + 1}//{k + 1}\n" for k, (a, b, c) in enumerate(faces))
        g = " ".join(f"{v:.2f}" for v in GREY_RGB)
        with open(os.path.join(mdir, "meshes", name + ".mtl"), "w") as f:
            f.write(f"newmtl {name}\nKa {g}\nKd {g}\nKs 0 0 0\nd 1\nillum 1\n")
        uri = f"model://{name}/meshes/{name}.obj"
        sdf = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>{uri}</uri></mesh></geometry>
        <material><ambient>0.55 0.55 0.55 1</ambient><diffuse>{g} 1</diffuse><specular>0 0 0 1</specular></material>
      </visual>
    </link>
  </model>
</sdf>
"""
        text = "ScanNet scan without its colours: one grey, lit material (a textureless room)"
    else:
        atlas, uv = s2g.bake_atlas(rgb, faces)
        if p.picture == "dim":
            atlas = np.clip(np.rint(atlas * DIM), 0, 255).astype(np.uint8)
        Image.fromarray(atlas).save(os.path.join(mdir, "meshes", name + ".png"))
        with open(os.path.join(mdir, "meshes", name + ".mtl"), "w") as f:
            f.write(f"newmtl {name}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {name}.png\n")
        s2g.write_obj(obj, name, xyz, faces, uv)
        sdf = s2g.model_sdf(name, name, False)
        text = ("ScanNet scan, colours baked into a texture" + (f" and dimmed to {DIM:.0%}" if p.picture == "dim" else "")
                + ", door cut, no collision geometry")
    open(os.path.join(mdir, "model.sdf"), "w").write(sdf)
    open(os.path.join(mdir, "model.config"), "w").write(room_config(name, text))
    return int(keep.sum()), int(len(keep))


def box_xml(name: str, box: Tuple[float, ...], rgb: Optional[str], collision: bool = True) -> str:
    x0, y0, z0, x1, y1, z1 = box
    pose = f"{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {(z0 + z1) / 2:.3f} 0 0 0"
    geo = f"<geometry><box><size>{x1 - x0:.3f} {y1 - y0:.3f} {z1 - z0:.3f}</size></box></geometry>"
    s = f'\n        <collision name="{name}"><pose>{pose}</pose>{geo}</collision>' if collision else ""
    if rgb:
        s += (f'\n        <visual name="{name}"><pose>{pose}</pose><cast_shadows>false</cast_shadows>{geo}'
              f'<material><ambient>{rgb} 1</ambient><diffuse>{rgb} 1</diffuse></material></visual>')
    return s


def world_body(level: str, placed: List[Placed], boxes: Dict[str, List[Tuple[float, ...]]]) -> str:
    s = []
    for p in placed:
        s.append(f'<include><uri>model://{p.model}</uri><name>{p.model}</name>'
                 f'<pose>{p.t[0] * RES:.3f} {p.t[1] * RES:.3f} 0 0 0 0</pose></include>')
    parts = [box_xml(f"wall_{k}", b, None) for k, b in enumerate(boxes["wall"])]           # collision
    parts += [box_xml(f"paint_{k}", b, rgb, collision=False) for k, (b, rgb) in enumerate(boxes["paint"])]
    parts += [box_xml(f"floor_{k}", b, FLOOR_RGB, collision=False) for k, b in enumerate(boxes["floor"])]
    parts += [box_xml(f"shelf_{k}", b, SHELF_RGB) for k, b in enumerate(boxes["shelf"])]
    parts += [box_xml(f"occupied_{k}", b, None) for k, b in enumerate(boxes["occupied"])]
    s.append(f'<model name="{level}_structure">\n      <static>true</static>\n      <link name="link">'
             + "".join(parts) + "\n      </link>\n    </model>")
    return "\n    ".join(s)


# ----------------------------------------------------------------------------
# preview
# ----------------------------------------------------------------------------

def top_image(placed: List[Placed], g: Grid, px: float = 0.025) -> np.ndarray:
    """top-down picture of the rooms: the highest mesh point below 2 m in every pixel"""
    x0, x1, y0, y1 = g.extent()
    w, h = int(math.ceil((x1 - x0) / px)), int(math.ceil((y1 - y0) / px))
    img = np.ones((h, w, 3))
    zbest = np.full(h * w, -np.inf)
    for p in placed:
        r = p.room
        f = r.faces if p.model == r.scan + "_visual" else r.faces[kept_faces(p)]
        pts = np.concatenate([r.xyz[f].mean(axis=1), r.xyz[np.unique(f)]])
        col = np.concatenate([r.rgb[f].mean(axis=1), r.rgb[np.unique(f)]]) / 255.0
        if p.picture == "dim":
            col = col * DIM
        elif p.picture == "textureless":
            col = np.repeat((0.55 + 0.3 * np.clip(pts[:, 2:3] / 2.0, 0, 1)), 3, axis=1)
        sel = pts[:, 2] < 2.0
        pts, col = pts[sel], col[sel]
        c = ((pts[:, 0] + p.t[0] * RES - x0) / px).astype(int)
        rr = ((y1 - (pts[:, 1] + p.t[1] * RES)) / px).astype(int)
        ok = (c >= 0) & (c < w) & (rr >= 0) & (rr < h)
        lin, z, col = rr[ok] * w + c[ok], pts[ok, 2], col[ok]
        order = np.lexsort((z, lin))
        lin, z, col = lin[order], z[order], col[order]
        last = np.r_[lin[1:] != lin[:-1], True]
        lin, z, col = lin[last], z[last], col[last]
        better = z > zbest[lin]
        zbest[lin[better]] = z[better]
        img.reshape(-1, 3)[lin[better]] = col[better]
    return img


def draw_level(ax, lv: dict, img: np.ndarray, g: Grid, title: str) -> None:
    from matplotlib.patches import Rectangle
    x0, x1, y0, y1 = g.extent()
    ax.imshow(img, extent=(x0, x1, y0, y1), interpolation="bilinear", zorder=1)
    wall = np.zeros(lv["walls"].shape + (4,))
    wall[lv["walls"]] = (0.25, 0.25, 0.25, 1.0)
    wall[lv["shelves"]] = (0.55, 0.36, 0.20, 1.0)
    ax.imshow(wall, extent=(x0, x1, y0, y1), origin="lower", interpolation="nearest", zorder=2)
    for d in lv["doors"]:
        a0, b0, a1, b1 = d["wall_cells"]
        ax.add_patch(Rectangle((a0 * RES, b0 * RES), (a1 - a0) * RES, (b1 - b0) * RES, color="#009E73", zorder=3, lw=0))
    r = np.array(lv["route"])
    ax.plot(r[:, 0], r[:, 1], color="#0072B2", lw=0.9, zorder=4)
    ax.plot(r[0, 0], r[0, 1], marker="o", ms=4, color="black", zorder=5)
    for p in lv["placed"]:
        i0, j0, i1, j1 = p.rect
        tag = {"dim": "\ndim", "textureless": "\ntextureless"}.get(p.picture, "")
        ax.text(i0 * RES + 0.15, j1 * RES - 0.15, p.room.scan[5:9] + tag, ha="left", va="top", fontsize=6, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def build(name: str, args, cache_rooms: Dict[str, Room]) -> dict:
    cfg = LEVELS[name]
    rooms = {}
    for scan, _, _ in level_rooms(cfg):
        if scan not in cache_rooms:
            cache_rooms[scan] = Room(scan, args.cache, args.scannet_root, mesh=True)
        rooms[scan] = cache_rooms[scan]
    lay = layout(name, cfg, rooms)
    placed: List[Placed] = lay["placed"]
    g = Grid([p.rect for p in placed] + lay["corridors"] + lay["extra"], pad=WALL + 4)
    open_ = g.zeros()
    for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"]:
        open_[g.sl(r)] = True
    occ = []
    for p in placed:
        o = g.zeros()
        rr = p.room
        jj, ii = np.nonzero(rr.occ)
        o[jj + rr.iy0 + p.t[1] - g.j0, ii + rr.ix0 + p.t[0] - g.i0] = True
        occ.append(o)
    doors, cuts = [], []                          # cuts: (room, slab) of every door side
    for p, o in zip(placed, occ):
        if p.edge is None:
            continue
        d = place_door(g, p, o, cells(cfg["door"]), lay["along"][p.room.scan])
        doors.append(d)
        cuts.append((p, d["slab_cells"]))
    for a, ea, b, eb in lay.get("inner", []):
        da, db = place_inner_door(g, a, ea, occ[placed.index(a)], b, eb, occ[placed.index(b)], cells(cfg["door"]))
        doors.append(da)
        cuts += [(a, da["slab_cells"]), (b, db["slab_cells"])]
    for d in doors:
        open_[g.sl(d["wall_cells"])] = True
    for p, slab in cuts:
        occ[placed.index(p)][g.sl(slab)] = False
        p.slabs.append(slab)
    shelves = []
    if cfg["layout"] == "ring":
        rw, rh = lay["ring"]
        cw = lay["cw"]
        sl, sd = cells(cfg["shelf"][0]), cells(cfg["shelf"][1])
        pad = 6
        span = {e: [(d["wall_cells"][0] - pad, d["wall_cells"][2] + pad) if e != "west"
                    else (d["wall_cells"][1] - pad, d["wall_cells"][3] + pad)
                    for d in doors if d["edge"] == e and d["kind"] == "corridor"]
                for e in ("north", "south", "west")}
        a = free_interval(cw, rw - cw, span["north"], sl)                  # south strip, inner side
        if a is not None:
            shelves.append((a, cw - sd, a + sl, cw))
        a = free_interval(cw, rw - cw, span["south"], sl)                  # north strip, inner side
        if a is not None:
            shelves.append((a, rh - cw, a + sl, rh - cw + sd))
        a = free_interval(cw, rh - cw, span["west"], sl)                   # east strip, inner side
        if a is not None:
            shelves.append((rw - cw, a, rw - cw + sd, a + sl))
    shelf = g.zeros()
    for s in shelves:
        shelf[g.sl(s)] = True
    walls = ndimage.binary_dilation(open_, structure=np.ones((2 * WALL + 1, 2 * WALL + 1), bool)) & ~open_
    occ_all = np.logical_or.reduce(occ) & open_
    free = open_ & ~occ_all & ~shelf
    clr = np.where(free, (ndimage.distance_transform_edt(free) - 0.5) * RES, 0.0)
    sr, sc = g.cell_of(*lay["start"][:2])
    lab, _ = ndimage.label(free & (clr >= NAV_CLEARANCE), structure=np.ones((3, 3), bool))
    if lab[sr, sc] == 0:
        raise SystemExit(f"{name}: the start is not navigable")
    nav = lab == lab[sr, sc]
    planner = Planner(g, clr, lay["start"][:2])
    reach = {p.room.scan: (round(float(planner.ok[g.sl(p.rect)].sum()) * RES ** 2, 2),        # reachable from the start
                           round(float((clr[g.sl(p.rect)] >= PATH_CLEARANCE).sum()) * RES ** 2, 2))  # clear for the UAV
             for p in placed}
    targets = route_targets(name, lay, doors, planner, clr, g)
    route = build_route(targets, planner, lay["start"][2])

    def nearest(q):
        dist = [math.hypot(r[0] - q[0], r[1] - q[1]) for r in route]
        k = int(np.argmin(dist))
        if dist[k] > 0.1:
            raise SystemExit(f"the route misses ({q[0]:.2f}, {q[1]:.2f}) behind a door")
        return k
    for d in doors:            # the route waypoint behind the door (inner doors: on the far side)
        d["route_index"] = nearest(d["inside"]) if d["kind"] == "corridor" else \
            max(nearest(d["inside"]), nearest(d["other_inside"]))
    # collision boxes, metres
    zg = min(p.room.floor for p in placed) - 0.05
    def boxes_of(mask, top):
        return [((c0 + g.i0) * RES, (r0 + g.j0) * RES, zg, (c1 + g.i0) * RES, (r1 + g.j0) * RES, top)
                for c0, r0, c1, r1 in rectangles(mask)]
    # wall paint: every wall cell takes the colour of the nearest room (its own colour; darker for the
    # dim room, grey for the textureless one) or corridor
    region = g.zeros(np.int32)
    for r in lay["corridors"] + lay["extra"]:
        region[g.sl(r)] = 1
    for k, p in enumerate(placed):
        region[g.sl(p.rect)] = k + 2
    _, (ri, ci) = ndimage.distance_transform_edt(region == 0, return_indices=True)
    near = region[ri, ci]
    paint = []
    for k in range(1, len(placed) + 2):
        if k == 1:
            rgb = WALL_RGB
        else:
            pic = placed[k - 2].picture
            c = ROOM_RGB[(k - 2) % len(ROOM_RGB)]
            c = tuple(v * DIM * 1.5 for v in c) if pic == "dim" else (GREY_RGB if pic == "textureless" else c)
            rgb = " ".join(f"{v:.2f}" for v in c)
        paint += [(b, rgb) for b in boxes_of(walls & (near == k), WALL_H)]
    corridor_floor = (region == 1) | (open_ & (region == 0))         # corridors and door openings
    boxes = {"wall": boxes_of(walls, WALL_H), "paint": paint,
             "floor": [b[:2] + (zg + 0.002,) + b[3:5] + (zg + 0.012,) for b in boxes_of(corridor_floor, 0.0)],
             "shelf": [(s[0] * RES, s[1] * RES, zg, s[2] * RES, s[3] * RES, SHELF_H) for s in shelves],
             "occupied": boxes_of(occ_all, OCC_H)}
    faces = {}
    for p in placed:                      # a door in an opening of the scan removes no face: plain model
        keep = kept_faces(p)
        faces[p.room.scan] = (int(keep.sum()), int(len(keep)))
        if p.picture != "normal" or not keep.all():
            p.model = f"{name}_{p.room.scan}"
    if not args.no_models:
        for p in placed:
            if p.model.endswith("_visual"):
                write_plain_room(args.out, p.room)
            else:
                write_cut_room(args.out, p.model, p)
        world = s2g.make_world(args.base_world, name, zg + 0.05, body=world_body(name, placed, boxes))
        x0, x1, y0, y1 = g.extent()
        cx, cy, span = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        world = re.sub(r"(<gui>\s*<camera name=\"[^\"]*\">\s*<pose>)[^<]*(</pose>)",
                       rf"\g<1>{cx:.1f} {cy - 0.9 * span:.1f} {0.75 * span:.1f} 0 0.65 1.5708\g<2>", world, count=1)
        open(os.path.join(args.out, name + ".world"), "w").write(world)
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(route[:-1], route[1:]))
    ox0, ox1 = min(r[0] for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"]), max(r[2] for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"])
    oy0, oy1 = min(r[1] for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"]), max(r[3] for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"])
    route_clr = min(segment_clearance(planner, a, b) for a, b in zip(route[:-1], route[1:]))
    spec = {
        "level": name, "resolution": RES, "z_flight": Z_FLIGHT, "uav_radius": UAV_RADIUS,
        "path_clearance": PATH_CLEARANCE, "ground_z": round(zg, 3),
        "rooms": [{"scan": p.room.scan, "model": p.model, "picture": p.picture, "door_edge": p.edge,
                   "pose": [round(p.t[0] * RES, 3), round(p.t[1] * RES, 3), 0.0, 0.0],
                   "cell": [round(v * RES, 3) for v in p.rect],
                   "faces_kept": faces[p.room.scan][0], "faces": faces[p.room.scan][1],
                   "reachable_m2": reach[p.room.scan][0], "clear_m2": reach[p.room.scan][1]}
                  for p in placed],
        "doors": [door_json(d, lay.get("cw", 0)) for d in doors],
        "corridors": [[round(v * RES, 3) for v in r] for r in lay["corridors"] + lay["extra"]],
        "shelves": [[round(v * RES, 3) for v in s] + [SHELF_H] for s in shelves],
        "start": [round(v, 3) for v in (lay["start"][0], lay["start"][1], Z_FLIGHT, lay["start"][2])],
        "spawn": f"{lay['start'][0]:.2f} {lay['start'][1]:.2f} 0.25 {lay['start'][2]:.3f}",
        "safety_box": [round(ox0 * RES - 0.3, 2), round(oy0 * RES - 0.3, 2), round(ox1 * RES + 0.3, 2), round(oy1 * RES + 0.3, 2)],
        "route": route,
        "stats": {"extent_m": [round((ox1 - ox0) * RES, 2), round((oy1 - oy0) * RES, 2)],
                  "free_m2": round(float(free.sum()) * RES ** 2, 2), "navigable_m2": round(float(nav.sum()) * RES ** 2, 2),
                  "wall_boxes": len(boxes["wall"]), "occupied_boxes": len(boxes["occupied"]),
                  "route_waypoints": len(route), "route_m": round(length, 2), "route_min_clearance_m": round(float(route_clr), 3),
                  "narrowest_door_m": min((d["width_m"] for d in doors), default=None)},
    }
    json.dump(spec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out, name + "_grid.npz"), free=free, navigable=nav, walls=walls,
                        occupied=occ_all, shelves=shelf, clearance=clr.astype(np.float32),
                        origin=np.array([g.i0 * RES, g.j0 * RES]), resolution=RES)
    return {"spec": spec, "grid": g, "walls": walls, "shelves": shelf, "doors": doors, "route": route, "placed": placed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-world", required=True, help="a world file of the UAV simulator to copy")
    ap.add_argument("--level", choices=list(LEVELS) + ["all"], default="all")
    ap.add_argument("--scannet-root", default=hf.DEFAULT_SCANNET)
    ap.add_argument("--cache", default=hf.DEFAULT_CACHE, help="helix_sim_benchmark prepare cache (nav.pgm per scan)")
    ap.add_argument("--no-models", action="store_true", help="write the layout, grid and preview only")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    names = list(LEVELS) if args.level == "all" else [args.level]
    rooms: Dict[str, Room] = {}
    built = {}
    titles = {"easy": "Easy\none room", "medium": "Medium\nthree rooms, a corridor, 1.2\\,m doors",
              "hard": "Hard\neight joined rooms, a loop, 1.0\\,m doors, a dead end"}
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import helix_results_to_paper as hrp
    plt = hrp.setup_matplotlib()
    for name in names:
        lv = build(name, args, rooms)
        built[name] = lv
        s = lv["spec"]["stats"]
        print(f"{name}: {s['extent_m'][0]} x {s['extent_m'][1]} m, free {s['free_m2']} m2, navigable {s['navigable_m2']} m2, "
              f"{len(lv['doors'])} doors, {len(lv['spec']['shelves'])} shelves, {s['wall_boxes']} wall + "
              f"{s['occupied_boxes']} occupied boxes, route {s['route_waypoints']} waypoints {s['route_m']} m, "
              f"least clearance {s['route_min_clearance_m']} m", flush=True)
        for d in lv["doors"]:
            two = f" to {d['other']} (cut {d['other_cut_depth_m']:.2f} m there)" if d["kind"] == "inner" else ""
            print(f"   {d['kind']} door {d['room']} {d['edge']} edge at ({d['centre'][0]:.2f}, {d['centre'][1]:.2f}), "
                  f"cut {d['cut_depth_m']:.2f} m deep{two}", flush=True)
        for r in lv["spec"]["rooms"]:
            print(f"   room {r['scan']}: {r['reachable_m2']} of {r['clear_m2']} m2 clear for the UAV "
                  f"(clearance >= {PATH_CLEARANCE} m) reachable from the start", flush=True)
        lv["img"] = top_image(lv["placed"], lv["grid"])
        g = lv["grid"]
        x0, x1, y0, y1 = g.extent()
        fig, ax = plt.subplots(figsize=(3.4 * (x1 - x0) / max(x1 - x0, y1 - y0) + 0.2, 3.4 * (y1 - y0) / max(x1 - x0, y1 - y0) + 0.3))
        draw_level(ax, lv, lv["img"], g, titles[name])
        fig.savefig(os.path.join(args.out, name + "_top.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)
    if len(built) == len(LEVELS):
        ext = [built[n]["grid"].extent() for n in LEVELS]
        widths = [e[1] - e[0] for e in ext]
        height = max(e[3] - e[2] for e in ext)
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 7.0 * height / sum(widths) + 0.5),
                                gridspec_kw={"width_ratios": widths})
        for ax, n in zip(axs, LEVELS):
            lv = built[n]
            draw_level(ax, lv, lv["img"], lv["grid"], titles[n])
            e = lv["grid"].extent()
            mid = (e[2] + e[3]) / 2
            ax.set_ylim(mid - height / 2, mid + height / 2 + 0.8)          # room for the labels on top
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        axs[1].legend(handles=[Line2D([], [], color="#0072B2", lw=1.2, label="check route"),
                               Line2D([], [], color="black", marker="o", ms=4, lw=0, label="start"),
                               Patch(color="#009E73", label="door"), Patch(color=(0.55, 0.36, 0.20), label="shelf"),
                               Patch(color=(0.25, 0.25, 0.25), label="wall")],
                      loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(os.path.join(args.out, "levels_top.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {os.path.join(args.out, 'levels_top.png')}")


if __name__ == "__main__":
    main()
