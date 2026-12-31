#!/usr/bin/env python3
"""
Gazebo (classic) worlds of three difficulty levels built from 3D models: furnished rooms with
textured floors and painted or textured walls, for flights with a simulated UAV.

    easy    one furnished living room
    medium  three rooms (office, living room, bedroom) on a straight 2.0 m corridor, 1.2 m doors
    hard    eight rooms around a loop corridor (1.65 m wide): office, library, meeting room on the
            north side, kitchen, bedroom, gym on the south side, living room and storage on the east
            side. Every room opens onto the corridor and neighbours open into each other; 1.0 m doors,
            a 4 m dead end, wardrobes that narrow the corridor to 1.0 m, a dim room (the bedroom) and a
            textureless room (the library)

Furniture comes from Gazebo models with COLLADA meshes, e.g. the AWS RoboMaker small house,
bookstore and small warehouse worlds (MIT-0; clone their ros1 branches). Simple rules per room type
place it: against a wall with the back to it, in a corner, in the middle, chairs around a table or
in front of a desk, a TV on its cabinet; never in front of a door. Floors and walls are textured
meshes. The dim room uses darkened copies of its textures and furniture, the textureless room plain
colours and flat-coloured copies.

Layout, doors, collision walls, the check route and the grid come from gazebo_levels.py (the
variant with scanned ScanNet rooms). The grid's obstacles are the walls and every piece of
furniture that reaches into the flight band (1.2 +- 0.3 m).

Output in --out, for every level L:
    models/<furniture>/, models/<furniture>_dim|_flat/   the furniture used (copied)
    models/L_structure/      floors and walls (textured meshes) and the wall collision boxes
    L.world   L.json (rooms, furniture with classes and poses, doors, route, start, safety box)
    L_grid.npz   L_top.png, and levels_top.png with all levels at one scale

Usage:
    gazebo_model_levels.py --assets <models dir> [<models dir> ...] \\
        --textures <asset dirs> /usr/share/gazebo-11/media/materials/textures \\
        --out ~/hesfm_runs/pairs_sim/model_worlds --base-world grass_plane_base.world
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gazebo_assets as ga  # noqa: E402
import gazebo_levels as gl  # noqa: E402
import scannet_to_gazebo as s2g  # noqa: E402

RES, WALL, WALL_H, Z_FLIGHT = gl.RES, gl.WALL, gl.WALL_H, gl.Z_FLIGHT
BAND = (Z_FLIGHT - 0.3, Z_FLIGHT + 0.3)     # furniture reaching into it is an obstacle for the UAV
DIM = 0.3

M = {  # short names of the models used
    "carpet": "aws_robomaker_residential_Carpet_01", "sofa_l": "aws_robomaker_residential_Sofa_01",
    "armchair": "aws_robomaker_residential_SofaB_01", "coffee": "aws_robomaker_residential_CoffeeTable_01",
    "tv_cabinet": "aws_robomaker_residential_TVCabinet_01", "tv": "aws_robomaker_residential_TV_01",
    "bookshelf_long": "aws_robomaker_retail_BookshelfB_01", "bookshelf": "aws_robomaker_retail_BookshelfA_01",
    "bookshelf_low": "aws_robomaker_retail_BookshelfC_01", "aircon": "aws_robomaker_residential_AirconditionerB_01",
    "desk": "aws_robomaker_residential_ReadingDesk_01", "chair": "aws_robomaker_residential_ChairA_01",
    "chair_d": "aws_robomaker_residential_ChairD_01", "chair_b": "aws_robomaker_retail_ChairB_01",
    "computer": "aws_robomaker_retail_Computer_01", "trash": "aws_robomaker_residential_Trash_01",
    "bed": "aws_robomaker_residential_Bed_01", "nightstand": "aws_robomaker_residential_NightStand_01",
    "wardrobe": "aws_robomaker_residential_Wardrobe_01", "kitchen": "aws_robomaker_residential_KitchenCabinet_01",
    "fridge": "aws_robomaker_residential_Refrigerator_01", "table": "aws_robomaker_residential_KitchenTable_01",
    "fitness": "aws_robomaker_residential_FitnessEquipment_01", "dumbbell": "aws_robomaker_residential_Dumbbell_01",
    "shoerack": "aws_robomaker_residential_ShoeRack_01",
    "shelf": "aws_robomaker_warehouse_ShelfE_01", "clutter_a": "aws_robomaker_warehouse_ClutteringA_01",
    "clutter_c": "aws_robomaker_warehouse_ClutteringC_01", "palletjack": "aws_robomaker_warehouse_PalletJackB_01",
    "dumpster": "aws_robomaker_warehouse_TrashCanC_01",
}
# floor and wall look per room type: (texture file, tile size [m]) or an RGB colour
FLOOR = {"living": ("hardwood_floor.jpg", 2.0), "office": ("aws_Carpet_01.png", 2.0), "bedroom": ("wood.jpg", 1.6),
         "kitchen": ("ceiling_tiled.jpg", 1.2), "gym": ("aws_robomaker_warehouse_GroundB_01.png", 4.0),
         "library": ("aws_FloorB_01.png", 1.6), "meeting": ("aws_Carpet_01.png", 2.0),
         "storage": ("aws_robomaker_warehouse_GroundB_01.png", 4.0), "corridor": ("granite.jpg", 1.0)}
PAINT = {"living": (0.93, 0.82, 0.66), "office": (0.76, 0.84, 0.93), "bedroom": (0.85, 0.91, 0.76),
         "kitchen": (0.97, 0.91, 0.64), "gym": ("bricks.png", 1.5), "library": (0.88, 0.83, 0.93),
         "meeting": (0.80, 0.89, 0.89), "storage": ("aws_RoomWall_01.png", 2.0), "corridor": ("beigeWall.jpg", WALL_H)}

LEVELS: Dict[str, dict] = {
    "easy": {"layout": "single", "rooms": [("living", None, "normal")], "sizes": {"living": (7.2, 6.0)}},
    "medium": {"layout": "corridor", "corridor": 2.0, "door": 1.2,
               "rooms": [("office", "south", "normal"), ("living", "south", "normal"), ("bedroom", "north", "normal")],
               "sizes": {"office": (5.6, 6.6), "living": (6.0, 5.6), "bedroom": (5.4, 6.0)}},
    "hard": {"layout": "ring", "corridor": 1.65, "door": 1.0, "dead_end": (4.0, 1.4), "shelf": (2.0, 0.64),
             "north": [("office", "normal"), ("library", "textureless"), ("meeting", "normal")],
             "south": [("kitchen", "normal"), ("bedroom", "dim"), ("gym", "normal")],
             "east": [("living", "normal"), ("storage", "normal")],
             "sizes": {"office": (6.0, 7.0), "library": (4.6, 6.4), "meeting": (5.4, 6.0), "kitchen": (4.6, 5.2),
                       "bedroom": (4.6, 5.2), "gym": (5.4, 5.2), "living": (7.0, 6.4), "storage": (5.6, 7.0)}},
}
OUT = {"south": (0, -1), "north": (0, 1), "west": (-1, 0), "east": (1, 0)}       # wall -> outward
SIDE = {"x+": (1, 0), "x-": (-1, 0), "y+": (0, 1), "y-": (0, -1)}
OPPOSITE = {"south": "north", "north": "south", "west": "east", "east": "west"}


class ModelRoom:
    """A furnished room: its own frame has the room's lower-left corner at the origin."""

    def __init__(self, key: str, w_m: float, h_m: float):
        self.scan = key                      # the key gazebo_levels uses for rooms
        w, h = gl.cells(w_m), gl.cells(h_m)
        self.box, self.ix0, self.iy0 = (0, 0, w, h), 0, 0
        self.occ = np.zeros((h, w), bool)
        self.starts, self.floor, self.items = [], 0.0, []

    @property
    def size(self) -> Tuple[int, int]:
        return self.box[2], self.box[3]


# ----------------------------------------------------------------------------
# furniture placement (room frame, metres)
# ----------------------------------------------------------------------------

def _yaw(v) -> float:
    return math.atan2(v[1], v[0])


def quarter(a: float) -> float:
    """the multiple of 90 deg nearest to a, in [0, 2 pi)"""
    return (round(a / (math.pi / 2)) % 4) * math.pi / 2


class Furnisher:
    def __init__(self, cat: Dict[str, dict], w: float, h: float, keepout: List[Tuple[float, float, float, float]]):
        self.cat, self.w, self.h, self.keep, self.items, self.failed = cat, w, h, list(keepout), [], []

    def footprint(self, name: str, yaw: float):
        x0, y0, z0, x1, y1, z1 = self.cat[name]["box"]
        c, s = round(math.cos(yaw)), round(math.sin(yaw))
        xs = [c * x - s * y for x in (x0, x1) for y in (y0, y1)]
        ys = [s * x + c * y for x in (x0, x1) for y in (y0, y1)]
        return min(xs), min(ys), max(xs), max(ys), z0, z1

    def free(self, r, gap: float = 0.06) -> bool:
        if r[0] < 0.02 - 1e-6 or r[1] < 0.02 - 1e-6 or r[2] > self.w - 0.02 + 1e-6 or r[3] > self.h - 0.02 + 1e-6:
            return False
        for b in self.keep + [i["rect"] for i in self.items if i["solid"]]:
            if r[0] < b[2] + gap and b[0] < r[2] + gap and r[1] < b[3] + gap and b[1] < r[3] + gap:
                return False
        return True

    def put(self, name: str, yaw: float, x0: float, y0: float, z: float = 0.0, solid: bool = True,
            check: bool = True) -> Optional[dict]:
        if name not in self.cat:
            return None
        fx0, fy0, fx1, fy1, z0, z1 = self.footprint(name, yaw)
        r = (x0, y0, x0 + fx1 - fx0, y0 + fy1 - fy0)
        if check and not self.free(r):
            return None
        it = {"model": name, "yaw": yaw, "pose": (x0 - fx0, y0 - fy0, z - z0), "rect": r, "bottom": z,
              "top": z + z1 - z0, "solid": solid, "cls": self.cat[name]["cls"]}
        self.items.append(it)
        return it

    def yaw_back_to(self, name: str, out) -> float:
        backs = self.cat[name]["backs"]
        if backs:
            return quarter(_yaw(out) - _yaw(SIDE[backs[0]]))
        x0, y0, _, x1, y1, _ = self.cat[name]["box"]
        along_x = out[1] != 0                                  # a south or north wall runs along x
        return 0.0 if ((x1 - x0) >= (y1 - y0)) == along_x else math.pi / 2

    def wall(self, name: str, walls=None, at: str = "middle", step: float = 0.1) -> Optional[dict]:
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        order = walls or sorted(OUT, key=lambda wl: -(self.w if wl in ("south", "north") else self.h))
        for wl in order:
            yaw = self.yaw_back_to(name, OUT[wl])
            fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
            fw, fd = fx1 - fx0, fy1 - fy0
            length = self.w if wl in ("south", "north") else self.h
            size = fw if wl in ("south", "north") else fd
            pos = list(np.arange(0.02, length - size - 0.02 + 1e-9, step))
            if at == "middle":
                pos.sort(key=lambda a: abs(a + size / 2 - length / 2))
            elif at == "end":
                pos.reverse()
            for a in pos:
                x0, y0 = {"south": (a, 0.02), "north": (a, self.h - 0.02 - fd),
                          "west": (0.02, a), "east": (self.w - 0.02 - fw, a)}[wl]
                it = self.put(name, yaw, x0, y0)
                if it:
                    it["wall"] = wl
                    return it
        self.failed.append(name)
        return None

    def corner(self, name: str) -> Optional[dict]:
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        backs = self.cat[name]["backs"]
        for wa, wb in (("south", "west"), ("north", "east"), ("south", "east"), ("north", "west")):
            if len(backs) == 2:
                yaws = [quarter(_yaw(OUT[wa]) - _yaw(SIDE[backs[0]])), quarter(_yaw(OUT[wb]) - _yaw(SIDE[backs[0]]))]
                yaws = [y for y in yaws if {(round(math.cos(y) * SIDE[b][0] - math.sin(y) * SIDE[b][1]),
                                             round(math.sin(y) * SIDE[b][0] + math.cos(y) * SIDE[b][1])) for b in backs}
                        == {OUT[wa], OUT[wb]}]
            else:
                yaws = [self.yaw_back_to(name, OUT[wa]), self.yaw_back_to(name, OUT[wb])]
            for yaw in yaws:
                fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
                x0 = 0.02 if "west" in (wa, wb) else self.w - 0.02 - (fx1 - fx0)
                y0 = 0.02 if "south" in (wa, wb) else self.h - 0.02 - (fy1 - fy0)
                it = self.put(name, yaw, x0, y0)
                if it:
                    it["wall"] = wa
                    return it
        self.failed.append(name)
        return None

    def centre(self, name: str, solid: bool = True) -> Optional[dict]:
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        x0, y0, _, x1, y1, _ = self.cat[name]["box"]
        yaws = [0.0, math.pi / 2] if ((x1 - x0) >= (y1 - y0)) == (self.w >= self.h) else [math.pi / 2, 0.0]
        cands = []
        for yaw in yaws:
            fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
            for cx in np.arange(0.5, self.w - 0.5, 0.1):
                for cy in np.arange(0.5, self.h - 0.5, 0.1):
                    cands.append((math.hypot(cx - self.w / 2, cy - self.h / 2), yaw, cx - (fx1 - fx0) / 2, cy - (fy1 - fy0) / 2))
        for _, yaw, x0_, y0_ in sorted(cands)[:4000]:
            it = self.put(name, yaw, x0_, y0_, solid=solid)
            if it:
                return it
        self.failed.append(name)
        return None

    def around(self, table: Optional[dict], name: str, per_side: int = 2) -> None:
        """chairs on the long sides of a table, facing it"""
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        if not table:
            return
        tx0, ty0, tx1, ty1 = table["rect"]
        long_x = (tx1 - tx0) >= (ty1 - ty0)
        sides = (("south", "north") if long_x else ("west", "east"))
        for sd in sides:
            out = OUT[sd]
            yaw = self.yaw_back_to(name, out)
            fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
            fw, fd = fx1 - fx0, fy1 - fy0
            for k in range(per_side):
                if long_x:
                    cx = tx0 + (k + 0.5) * (tx1 - tx0) / per_side
                    x0 = cx - fw / 2
                    y0 = ty0 - 0.08 - fd if sd == "south" else ty1 + 0.08
                else:
                    cy = ty0 + (k + 0.5) * (ty1 - ty0) / per_side
                    y0 = cy - fd / 2
                    x0 = tx0 - 0.08 - fw if sd == "west" else tx1 + 0.08
                if not self.put(name, yaw, x0, y0):
                    self.failed.append(name)

    def in_front(self, desk: Optional[dict], name: str) -> Optional[dict]:
        """a chair in front of a desk that stands at a wall, its back to the room"""
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        if not desk or "wall" not in desk:
            return None
        out = tuple(-v for v in OUT[desk["wall"]])
        yaw = self.yaw_back_to(name, out)
        fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
        fw, fd = fx1 - fx0, fy1 - fy0
        dx0, dy0, dx1, dy1 = desk["rect"]
        x0, y0 = {"south": ((dx0 + dx1 - fw) / 2, dy1 + 0.08), "north": ((dx0 + dx1 - fw) / 2, dy0 - 0.08 - fd),
                  "west": (dx1 + 0.08, (dy0 + dy1 - fd) / 2), "east": (dx0 - 0.08 - fw, (dy0 + dy1 - fd) / 2)}[desk["wall"]]
        it = self.put(name, yaw, x0, y0)
        if not it:
            self.failed.append(name)
        return it

    def beside(self, item: Optional[dict], name: str) -> None:
        """the same wall as item, right next to it on both sides (night stands at a bed)"""
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        if not item or "wall" not in item:
            return
        wl = item["wall"]
        yaw = self.yaw_back_to(name, OUT[wl])
        fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
        fw, fd = fx1 - fx0, fy1 - fy0
        ix0, iy0, ix1, iy1 = item["rect"]
        if wl in ("south", "north"):
            y0 = 0.02 if wl == "south" else self.h - 0.02 - fd
            for x0 in (ix0 - 0.08 - fw, ix1 + 0.08):
                if not self.put(name, yaw, x0, y0):
                    self.failed.append(name)
        else:
            x0 = 0.02 if wl == "west" else self.w - 0.02 - fw
            for y0 in (iy0 - 0.08 - fd, iy1 + 0.08):
                if not self.put(name, yaw, x0, y0):
                    self.failed.append(name)

    def on(self, base: Optional[dict], name: str) -> None:
        """an item standing on another one (a TV on its cabinet, a computer on a desk), back to the wall"""
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        if not base:
            return
        out = OUT[base["wall"]] if "wall" in base else (0, 1)
        yaw = self.yaw_back_to(name, out)
        fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
        bx0, by0, bx1, by1 = base["rect"]
        it = self.put(name, yaw, (bx0 + bx1 - (fx1 - fx0)) / 2, (by0 + by1 - (fy1 - fy0)) / 2, z=base["top"],
                      solid=False, check=False)
        base["top"] = max(base["top"], it["top"])            # the stack counts as one obstacle

    def floor_item(self, name: str) -> None:
        if name not in self.cat:                       # not among the assets
            self.failed.append(name)
            return None
        x0, y0, _, x1, y1, _ = self.cat[name]["box"]
        yaw = 0.0 if ((x1 - x0) >= (y1 - y0)) == (self.w >= self.h) else math.pi / 2
        fx0, fy0, fx1, fy1, _, _ = self.footprint(name, yaw)
        if fx1 - fx0 < self.w - 1.0 and fy1 - fy0 < self.h - 1.0:
            self.put(name, yaw, (self.w - (fx1 - fx0)) / 2, (self.h - (fy1 - fy0)) / 2, solid=False, check=False)


def furnish(theme: str, f: Furnisher) -> None:
    if theme == "living":
        f.floor_item(M["carpet"])
        sofa = f.corner(M["sofa_l"])
        tv = (f.wall(M["tv_cabinet"], walls=[OPPOSITE[sofa["wall"]]]) if sofa else None) or f.wall(M["tv_cabinet"])
        f.on(tv, M["tv"])
        f.centre(M["coffee"])
        f.wall(M["bookshelf_long"], at="end")
        f.corner(M["aircon"])
        f.wall(M["armchair"], at="end")
    elif theme == "office":
        for _ in range(3):
            d = f.wall(M["desk"], at="start")
            f.in_front(d, M["chair"])
            f.on(d, M["computer"])
        f.wall(M["bookshelf"], at="end")
        f.wall(M["bookshelf_long"], at="middle")
        f.corner(M["aircon"])
        f.wall(M["trash"], at="end")
    elif theme == "bedroom":
        bed = f.wall(M["bed"], at="middle")
        f.beside(bed, M["nightstand"])
        f.wall(M["wardrobe"], at="start")
        f.wall(M["wardrobe"], at="start")
        d = f.wall(M["desk"], at="end")
        f.in_front(d, M["chair_d"])
    elif theme == "kitchen":
        f.corner(M["kitchen"])
        f.wall(M["fridge"], at="end")
        t = f.centre(M["table"])
        f.around(t, M["chair"], 2)
        f.wall(M["trash"], at="end")
    elif theme == "gym":
        f.wall(M["fitness"], at="start")
        f.wall(M["fitness"], at="end")
        f.wall(M["dumbbell"], at="middle")
        f.wall(M["shoerack"], at="end")
        f.corner(M["aircon"])
    elif theme == "library":
        f.wall(M["bookshelf_long"], at="start")
        f.wall(M["bookshelf_long"], at="end")
        f.wall(M["bookshelf"], at="start")
        f.wall(M["bookshelf"], at="end")
        f.centre(M["bookshelf_low"])
        d = f.wall(M["desk"], at="middle")
        f.in_front(d, M["chair_b"])
    elif theme == "meeting":
        t = f.centre(M["table"])
        f.around(t, M["chair_b"], 2)
        tv = f.wall(M["tv_cabinet"], at="middle")
        f.on(tv, M["tv"])
        f.corner(M["aircon"])
        f.wall(M["bookshelf"], at="end")
    elif theme == "storage":
        f.wall(M["shelf"], at="start")
        f.wall(M["shelf"], at="end")
        f.corner(M["clutter_a"])
        f.corner(M["clutter_c"])
        f.wall(M["dumpster"], at="middle")
        f.centre(M["palletjack"])


# ----------------------------------------------------------------------------
# textured floors and walls
# ----------------------------------------------------------------------------

def look_of(theme: str, picture: str, part: str):
    """(key, texture file or None, tile, rgb) of a room's floor or walls"""
    spec = (FLOOR if part == "floor" else PAINT)[theme]
    if picture == "textureless":
        return (f"{part}_plain", None, 1.0, (0.80, 0.80, 0.80) if part == "floor" else (0.94, 0.94, 0.94))
    if isinstance(spec[0], str):
        tex, tile = spec
        return (f"{part}_{os.path.splitext(tex)[0]}" + ("_dim" if picture == "dim" else ""), tex, tile, (1.0, 1.0, 1.0))
    rgb = tuple(v * (DIM if picture == "dim" else 1.0) for v in spec)
    return (f"{part}_{theme}" + ("_dim" if picture == "dim" else ""), None, 1.0, rgb)


def find_texture(folders: List[str], name: str) -> str:
    """the first file called `name` under any of the folders (searched recursively)"""
    for d in folders:
        for root, _, files in os.walk(d):
            if name in files:
                return os.path.join(root, name)
    raise SystemExit(f"texture {name} not found under {folders}")


def write_structure(out: str, name: str, textures: List[str], floor_rects, wall_rects, wall_boxes) -> str:
    """models/<name>/: floor.obj and walls.obj (one material per look, UVs in metres), textures, and
    the wall collision boxes. floor_rects / wall_rects: [(look, (x0, y0, x1, y1))]"""
    from PIL import Image
    mdir = os.path.join(out, "models", name)
    meshes = os.path.join(mdir, "meshes")
    os.makedirs(meshes, exist_ok=True)
    looks = {lk[0]: lk for lk, _ in floor_rects + wall_rects}
    with open(os.path.join(meshes, "levels.mtl"), "w") as f:
        for key, tex, _, rgb in looks.values():
            f.write(f"newmtl {key}\nKa {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\nKd {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\n"
                    f"Ks 0 0 0\nd 1\nillum 1\n")
            if tex:
                dst = key + os.path.splitext(tex)[1]
                im = Image.open(find_texture(textures, tex)).convert("RGB")
                if key.endswith("_dim"):
                    im = Image.fromarray(np.clip(np.asarray(im) * DIM, 0, 255).astype(np.uint8))
                im.save(os.path.join(meshes, dst))
                f.write(f"map_Kd {dst}\n")
            f.write("\n")

    def write_obj(path, quads_by_look):
        v, vt, vn, faces = [], [], [], {}
        for key, quads in quads_by_look.items():
            for corners, uv, n in quads:
                b = len(v)
                v += corners
                vt += uv
                vn.append(n)
                k = len(vn)
                faces.setdefault(key, []).append(
                    f"f {b + 1}/{b + 1}/{k} {b + 2}/{b + 2}/{k} {b + 3}/{b + 3}/{k} {b + 4}/{b + 4}/{k}")
        with open(path, "w") as f:
            f.write("mtllib levels.mtl\n")
            f.writelines(f"v {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n" for p in v)
            f.writelines(f"vt {t[0]:.4f} {t[1]:.4f}\n" for t in vt)
            f.writelines(f"vn {n[0]} {n[1]} {n[2]}\n" for n in vn)
            for key, fl in faces.items():
                f.write(f"usemtl {key}\n" + "\n".join(fl) + "\n")

    fq: Dict[str, list] = {}
    for (key, _, tile, _), (x0, y0, x1, y1) in floor_rects:
        fq.setdefault(key, []).append(([(x0, y0, 0.0), (x1, y0, 0.0), (x1, y1, 0.0), (x0, y1, 0.0)],
                                       [(x0 / tile, y0 / tile), (x1 / tile, y0 / tile), (x1 / tile, y1 / tile), (x0 / tile, y1 / tile)],
                                       (0, 0, 1)))
    wq: Dict[str, list] = {}
    h = WALL_H
    for (key, _, tile, _), (x0, y0, x1, y1) in wall_rects:
        th = tile if tile != WALL_H else WALL_H        # a full-height texture (skirting) spans the wall once
        q = wq.setdefault(key, [])
        q.append(([(x0, y0, 0), (x1, y0, 0), (x1, y0, h), (x0, y0, h)], [(x0 / tile, 0), (x1 / tile, 0), (x1 / tile, h / th), (x0 / tile, h / th)], (0, -1, 0)))
        q.append(([(x1, y1, 0), (x0, y1, 0), (x0, y1, h), (x1, y1, h)], [(x1 / tile, 0), (x0 / tile, 0), (x0 / tile, h / th), (x1 / tile, h / th)], (0, 1, 0)))
        q.append(([(x0, y1, 0), (x0, y0, 0), (x0, y0, h), (x0, y1, h)], [(y1 / tile, 0), (y0 / tile, 0), (y0 / tile, h / th), (y1 / tile, h / th)], (-1, 0, 0)))
        q.append(([(x1, y0, 0), (x1, y1, 0), (x1, y1, h), (x1, y0, h)], [(y0 / tile, 0), (y1 / tile, 0), (y1 / tile, h / th), (y0 / tile, h / th)], (1, 0, 0)))
        q.append(([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)], [(x0 / tile, y0 / tile), (x1 / tile, y0 / tile), (x1 / tile, y1 / tile), (x0 / tile, y1 / tile)], (0, 0, 1)))
    write_obj(os.path.join(meshes, "floor.obj"), fq)
    write_obj(os.path.join(meshes, "walls.obj"), wq)
    cols = "".join(gl.box_xml(f"wall_{k}", b, None) for k, b in enumerate(wall_boxes))
    open(os.path.join(mdir, "model.sdf"), "w").write(f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">{cols}
      <visual name="floor"><cast_shadows>false</cast_shadows><geometry><mesh><uri>model://{name}/meshes/floor.obj</uri></mesh></geometry></visual>
      <visual name="walls"><cast_shadows>false</cast_shadows><geometry><mesh><uri>model://{name}/meshes/walls.obj</uri></mesh></geometry></visual>
    </link>
  </model>
</sdf>
""")
    open(os.path.join(mdir, "model.config"), "w").write(gl.room_config(name, "Floors and walls of a Gazebo level: textured meshes and wall collision boxes"))
    return name


# ----------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------

def keepouts(p: gl.Placed, doors: List[dict]) -> List[Tuple[float, float, float, float]]:
    """room-frame rectangles in front of every door of room p (door width + 0.2 m a side, 1.1 m deep)"""
    out = []
    i0, j0, i1, j1 = p.rect
    w, h = (i1 - i0) * RES, (j1 - j0) * RES
    side, deep = 0.2, 1.1
    for d in doors:
        sides = []
        if d["room"] == p.room.scan:
            sides.append(d["edge"])
        if d.get("other") == p.room.scan:
            sides.append(OPPOSITE[d["edge"]])
        for e in sides:
            a0, b0, a1, b1 = d["wall_cells"]
            if e in ("south", "north"):
                lo, hi = (a0 - i0) * RES - side, (a1 - i0) * RES + side
                out.append((lo, 0.0, hi, deep) if e == "south" else (lo, h - deep, hi, h))
            else:
                lo, hi = (b0 - j0) * RES - side, (b1 - j0) * RES + side
                out.append((0.0, lo, deep, hi) if e == "west" else (w - deep, lo, w, hi))
    return out


def inside_point(clr: np.ndarray, g: gl.Grid, centre, normal, lo: float = 0.6, hi: float = 1.8):
    """the most open point on the door's centre line, lo-hi m into the room"""
    best = None
    for t in np.arange(lo, hi, RES):
        x, y = centre[0] + normal[0] * t, centre[1] + normal[1] * t
        r, c = g.cell_of(x, y)
        if 0 <= r < clr.shape[0] and 0 <= c < clr.shape[1] and (best is None or clr[r, c] > best[0] + 1e-9):
            best = (float(clr[r, c]), (round(x, 3), round(y, 3)))
    return best[1]


def build(name: str, args, cat: Dict[str, dict]) -> dict:
    cfg = LEVELS[name]
    rooms = {k: ModelRoom(k, *cfg["sizes"][k]) for k, _, _ in gl.level_rooms(cfg)}
    theme = {k: k.split(".")[0] for k in rooms}          # a room's key is its type (type.2: the second one)
    lay = gl.layout(name, cfg, rooms)
    placed: List[gl.Placed] = lay["placed"]
    g = gl.Grid([p.rect for p in placed] + lay["corridors"] + lay["extra"], pad=WALL + 4)
    open_ = g.zeros()
    for r in [p.rect for p in placed] + lay["corridors"] + lay["extra"]:
        open_[g.sl(r)] = True
    empty = [g.zeros() for _ in placed]
    doors = []
    for p, o in zip(placed, empty):
        if p.edge is not None:
            doors.append(gl.place_door(g, p, o, gl.cells(cfg["door"]), lay["along"][p.room.scan]))
    for a, ea, b, eb in lay.get("inner", []):
        doors.append(gl.place_inner_door(g, a, ea, empty[placed.index(a)], b, eb, empty[placed.index(b)],
                                         gl.cells(cfg["door"]))[0])
    for d in doors:
        open_[g.sl(d["wall_cells"])] = True
    # furniture, room frame -> world
    items = []
    for p in placed:
        f = Furnisher(cat, p.room.size[0] * RES, p.room.size[1] * RES, keepouts(p, doors))
        furnish(theme[p.room.scan], f)
        if f.failed:
            print(f"   {name}/{p.room.scan}: no room for {', '.join(n.split('_', 3)[-1] for n in f.failed)}", flush=True)
        ox, oy = p.rect[0] * RES, p.rect[1] * RES
        for it in f.items:
            x, y, z = it["pose"]
            r = it["rect"]
            items.append({**it, "room": p.room.scan, "picture": p.picture, "pose": (x + ox, y + oy, z),
                          "rect": (r[0] + ox, r[1] + oy, r[2] + ox, r[3] + oy)})
    # corridor cabinets (hard): where gazebo_levels puts its shelves, two wardrobes side by side
    if cfg["layout"] == "ring":
        rw, rh = lay["ring"]
        cw = lay["cw"]
        sl, sd = gl.cells(cfg["shelf"][0]), gl.cells(cfg["shelf"][1])
        span = {e: [(d["wall_cells"][0] - 6, d["wall_cells"][2] + 6) if e != "west"
                    else (d["wall_cells"][1] - 6, d["wall_cells"][3] + 6)
                    for d in doors if d["edge"] == e and d["kind"] == "corridor"] for e in ("north", "south", "west")}
        f = Furnisher(cat, 1e3, 1e3, [])
        for strip, lo_hi, blocked in (("south", (cw, rw - cw), span["north"]), ("north", (cw, rw - cw), span["south"]),
                                      ("east", (cw, rh - cw), span["west"])):
            a = gl.free_interval(lo_hi[0], lo_hi[1], blocked, sl)
            if a is None:
                continue
            yaw = 0.0 if strip != "east" else math.pi / 2
            fx0, fy0, fx1, fy1, _, _ = f.footprint(M["wardrobe"], yaw)
            for k in range(2):
                if strip == "south":
                    x0, y0 = a * RES + k * (fx1 - fx0), cw * RES - (fy1 - fy0)
                elif strip == "north":
                    x0, y0 = a * RES + k * (fx1 - fx0), (rh - cw) * RES
                else:
                    x0, y0 = (rw - cw) * RES, a * RES + k * (fy1 - fy0)
                it = f.put(M["wardrobe"], yaw, x0, y0, check=False)
                items.append({**it, "room": "corridor", "picture": "normal"})
    # grid: walls and furniture in the flight band are obstacles
    walls = ndimage.binary_dilation(open_, structure=np.ones((2 * WALL + 1, 2 * WALL + 1), bool)) & ~open_
    occ = g.zeros()
    under = g.zeros()                                       # any furniture (not a carpet): no spawn there
    for it in items:
        x0, y0, x1, y1 = it["rect"]
        sl_ = (slice(int(math.floor(y0 / RES)) - g.j0, int(math.ceil(y1 / RES)) - g.j0),
               slice(int(math.floor(x0 / RES)) - g.i0, int(math.ceil(x1 / RES)) - g.i0))
        if it["solid"] and it["top"] > BAND[0] and it["bottom"] < BAND[1]:
            occ[sl_] = True
        if it["cls"] != "floor mat":
            under[sl_] = True
    occ &= open_
    free = open_ & ~occ
    clr = np.where(free, (ndimage.distance_transform_edt(free) - 0.5) * RES, 0.0)
    if lay["start"] is None:                                # one room: the most open spot on bare floor
        cand = np.where(free & ~under, clr, -1.0)
        r, c = np.unravel_index(int(np.argmax(cand)), cand.shape)
        x, y = g.xy_of(r, c)
        lay["start"] = (round(x, 3), round(y, 3), 0.0)
    sr, sc = g.cell_of(*lay["start"][:2])
    if under[sr, sc]:
        raise SystemExit(f"{name}: the start is under furniture")
    lab, _ = ndimage.label(free & (clr >= gl.NAV_CLEARANCE), structure=np.ones((3, 3), bool))
    nav = lab == lab[sr, sc]
    planner = gl.Planner(g, clr, lay["start"][:2])
    for d in doors:                                          # points behind the doors, now with furniture
        d["inside"] = inside_point(clr, g, d["centre"], d["normal"])
        if d["kind"] == "inner":
            d["other_inside"] = inside_point(clr, g, d["centre"], tuple(-v for v in d["normal"]))
    targets = gl.route_targets(name, lay, doors, planner, clr, g)
    route = gl.build_route(targets, planner, lay["start"][2])

    def nearest(q):
        dist = [math.hypot(r_[0] - q[0], r_[1] - q[1]) for r_ in route]
        k = int(np.argmin(dist))
        if dist[k] > 0.1:
            raise SystemExit(f"{name}: the route misses ({q[0]:.2f}, {q[1]:.2f}) behind a door")
        return k
    for d in doors:
        d["route_index"] = nearest(d["inside"]) if d["kind"] == "corridor" else \
            max(nearest(d["inside"]), nearest(d["other_inside"]))
    reach = {p.room.scan: (round(float(planner.ok[g.sl(p.rect)].sum()) * RES ** 2, 2),
                           round(float((clr[g.sl(p.rect)] >= gl.PATH_CLEARANCE).sum()) * RES ** 2, 2)) for p in placed}
    # looks: floors per room (corridors and door openings: corridor), walls per nearest room or corridor
    region = g.zeros(np.int32)
    for r in lay["corridors"] + lay["extra"]:
        region[g.sl(r)] = 1
    for k, p in enumerate(placed):
        region[g.sl(p.rect)] = k + 2
    looks = {1: ("corridor", "normal")}
    looks.update({k + 2: (theme[p.room.scan], p.picture) for k, p in enumerate(placed)})
    _, (ri, ci) = ndimage.distance_transform_edt(region == 0, return_indices=True)
    near = region[ri, ci]
    floor_region = np.where(open_ & (region == 0), 1, region)
    floor_rects, wall_rects = [], []
    for k, (th, pic) in looks.items():
        fl, pa = look_of(th, pic, "floor"), look_of(th, pic, "paint")
        floor_rects += [(fl, ((c0 + g.i0) * RES, (r0 + g.j0) * RES, (c1 + g.i0) * RES, (r1 + g.j0) * RES))
                        for c0, r0, c1, r1 in gl.rectangles(open_ & (floor_region == k))]
        wall_rects += [(pa, ((c0 + g.i0) * RES, (r0 + g.j0) * RES, (c1 + g.i0) * RES, (r1 + g.j0) * RES))
                       for c0, r0, c1, r1 in gl.rectangles(walls & (near == k))]
    wall_boxes = [((c0 + g.i0) * RES, (r0 + g.j0) * RES, -0.01, (c1 + g.i0) * RES, (r1 + g.j0) * RES, WALL_H)
                  for c0, r0, c1, r1 in gl.rectangles(walls)]
    # models: copies of the furniture (dim and flat variants per room look) and the structure
    if not args.no_models:
        mroot = os.path.join(args.out, "models")
        os.makedirs(mroot, exist_ok=True)
        for it in items:
            src = cat[it["model"]]["dir"]
            if it["picture"] == "normal":
                ga.install(src, mroot)
                it["include"] = it["model"]
            else:
                suffix = "_dim" if it["picture"] == "dim" else "_flat"
                it["include"] = it["model"] + suffix
                if not os.path.exists(os.path.join(mroot, it["include"])):
                    ga.copy_variant(ga.install(src, mroot), mroot, it["include"], "dim" if suffix == "_dim" else "flat", DIM)
        struct = write_structure(args.out, f"{name}_structure", args.textures, floor_rects, wall_rects, wall_boxes)
        body = [f'<include><uri>model://{struct}</uri><name>{struct}</name><pose>0 0 0 0 0 0</pose></include>']
        for k, it in enumerate(items):
            x, y, z = it["pose"]
            body.append(f'<include><uri>model://{it["include"]}</uri><name>{name}_item_{k}</name><static>true</static>'
                        f'<pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {it["yaw"]:.4f}</pose></include>')
        world = s2g.make_world(args.base_world, name, 0.04, body="\n    ".join(body))   # ground plane at -0.01 m
        x0, x1, y0, y1 = g.extent()
        cx, cy, span_ = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
        world = re.sub(r"(<gui>\s*<camera name=\"[^\"]*\">\s*<pose>)[^<]*(</pose>)",
                       rf"\g<1>{cx - 0.6 * span_:.1f} {cy - 0.6 * span_:.1f} {0.7 * span_:.1f} 0 0.6 0.785\g<2>", world, count=1)
        open(os.path.join(args.out, name + ".world"), "w").write(world)
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(route[:-1], route[1:]))
    allr = [p.rect for p in placed] + lay["corridors"] + lay["extra"]
    ox0, oy0 = min(r[0] for r in allr), min(r[1] for r in allr)
    ox1, oy1 = max(r[2] for r in allr), max(r[3] for r in allr)
    spec = {
        "level": name, "kind": "models", "resolution": RES, "z_flight": Z_FLIGHT, "uav_radius": gl.UAV_RADIUS,
        "path_clearance": gl.PATH_CLEARANCE, "ground_z": -0.01,
        "rooms": [{"room": p.room.scan, "type": theme[p.room.scan], "picture": p.picture,
                   "cell": [round(v * RES, 3) for v in p.rect], "door_edge": p.edge,
                   "floor": look_of(theme[p.room.scan], p.picture, "floor")[0],
                   "walls": look_of(theme[p.room.scan], p.picture, "paint")[0],
                   "reachable_m2": reach[p.room.scan][0], "clear_m2": reach[p.room.scan][1]} for p in placed],
        "items": [{"model": it.get("include", it["model"]), "class": it["cls"], "room": it["room"],
                   "pose": [round(v, 3) for v in it["pose"]] + [round(it["yaw"], 4)],
                   "rect": [round(v, 3) for v in it["rect"]], "top": round(it["top"], 3),
                   "obstacle": bool(it["solid"] and it["top"] > BAND[0] and it["bottom"] < BAND[1])} for it in items],
        "doors": [gl.door_json(d, lay.get("cw", 0)) for d in doors],
        "corridors": [[round(v * RES, 3) for v in r] for r in lay["corridors"] + lay["extra"]],
        "start": [round(v, 3) for v in (lay["start"][0], lay["start"][1], Z_FLIGHT, lay["start"][2])],
        "spawn": f"{lay['start'][0]:.2f} {lay['start'][1]:.2f} 0.25 {lay['start'][2]:.3f}",
        "safety_box": [round(ox0 * RES - 0.3, 2), round(oy0 * RES - 0.3, 2), round(ox1 * RES + 0.3, 2), round(oy1 * RES + 0.3, 2)],
        "route": route,
        "stats": {"extent_m": [round((ox1 - ox0) * RES, 2), round((oy1 - oy0) * RES, 2)],
                  "free_m2": round(float(free.sum()) * RES ** 2, 2), "navigable_m2": round(float(nav.sum()) * RES ** 2, 2),
                  "items": len(items), "obstacle_items": int(sum(1 for it in items if it["solid"] and it["top"] > BAND[0])),
                  "wall_boxes": len(wall_boxes), "route_waypoints": len(route), "route_m": round(length, 2),
                  "route_min_clearance_m": round(min(gl.segment_clearance(planner, a, b) for a, b in zip(route[:-1], route[1:])), 3),
                  "narrowest_door_m": min((d["width_m"] for d in doors), default=None)},
    }
    json.dump(spec, open(os.path.join(args.out, name + ".json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out, name + "_grid.npz"), free=free, navigable=nav, walls=walls,
                        occupied=occ, furniture=under, clearance=clr.astype(np.float32),
                        origin=np.array([g.i0 * RES, g.j0 * RES]), resolution=RES)
    return {"spec": spec, "grid": g, "walls": walls, "doors": doors, "route": route, "placed": placed,
            "items": items, "open": open_, "floor_region": floor_region, "looks": looks}


# ----------------------------------------------------------------------------
# preview
# ----------------------------------------------------------------------------

CLASS_RGB = {"bed": "#CC79A7", "sofa": "#E69F00", "chair": "#56B4E9", "table": "#D55E00", "desk": "#D55E00",
             "bookshelf": "#009E73", "shelves": "#009E73", "cabinet": "#8C6D31", "refrigerator": "#999999",
             "tv": "#000000", "counter": "#8C6D31", "box": "#B07AA1", "fitness equipment": "#0072B2"}


def mean_rgb(look, textures: List[str]):
    key, tex, _, rgb = look
    if tex:
        from PIL import Image
        a = np.asarray(Image.open(find_texture(textures, tex)).convert("RGB")).reshape(-1, 3).mean(axis=0) / 255.0
        return tuple(a * (DIM if key.endswith("_dim") else 1.0))
    return rgb


def draw(ax, lv: dict, textures: List[str], title: str) -> None:
    from matplotlib.patches import Rectangle
    g = lv["grid"]
    x0, x1, y0, y1 = g.extent()
    img = np.ones(lv["open"].shape + (4,))
    img[..., 3] = 0.0
    for k, (th, pic) in lv["looks"].items():
        img[lv["open"] & (lv["floor_region"] == k)] = (*mean_rgb(look_of(th, pic, "floor"), textures), 1.0)
    img[lv["walls"]] = (0.25, 0.25, 0.25, 1.0)
    ax.imshow(img, extent=(x0, x1, y0, y1), origin="lower", interpolation="nearest", zorder=1)
    for it in lv["items"]:
        if it["cls"] == "floor mat" or not it["solid"]:
            continue
        r = it["rect"]
        ax.add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fc=CLASS_RGB.get(it["cls"], "#777777"),
                               ec="black", lw=0.3, alpha=0.85, zorder=2))
    for d in lv["doors"]:
        a0, b0, a1, b1 = d["wall_cells"]
        ax.add_patch(Rectangle((a0 * RES, b0 * RES), (a1 - a0) * RES, (b1 - b0) * RES, color="#009E73", zorder=3, lw=0))
    r = np.array(lv["route"])
    ax.plot(r[:, 0], r[:, 1], color="#0072B2", lw=0.9, zorder=4)
    ax.plot(r[0, 0], r[0, 1], marker="o", ms=4, color="black", zorder=5)
    for p in lv["placed"]:
        i0, j0, i1, j1 = p.rect
        tag = {"dim": "\ndim", "textureless": "\ntextureless"}.get(p.picture, "")
        ax.text(i0 * RES + 0.15, j1 * RES - 0.15, p.room.scan + tag, ha="left", va="top", fontsize=6, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", required=True, help="folders that contain model folders")
    ap.add_argument("--textures", nargs="+", required=True,
                    help="folders searched for the floor and wall textures, e.g. the asset folders and Gazebo's "
                         "media/materials/textures")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-world", required=True, help="a world file of the UAV simulator to copy")
    ap.add_argument("--level", choices=list(LEVELS) + ["all"], default="all")
    ap.add_argument("--no-models", action="store_true", help="layout, grid and preview only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cat = ga.catalogue(args.assets)
    missing = sorted(set(M.values()) - set(cat))
    if missing:
        print(f"not under --assets, left out: {', '.join(missing)}", flush=True)
    import helix_results_to_paper as hrp
    plt = hrp.setup_matplotlib()
    titles = {"easy": "Easy\none room", "medium": "Medium\nthree rooms, a corridor",
              "hard": "Hard\neight joined rooms, a loop, a dead end"}
    names = list(LEVELS) if args.level == "all" else [args.level]
    built = {}
    for name in names:
        lv = build(name, args, cat)
        built[name] = lv
        s = lv["spec"]["stats"]
        print(f"{name}: {s['extent_m'][0]} x {s['extent_m'][1]} m, free {s['free_m2']} m2, navigable {s['navigable_m2']} m2, "
              f"{len(lv['doors'])} doors, {s['items']} pieces of furniture ({s['obstacle_items']} reach the flight band), "
              f"route {s['route_waypoints']} waypoints {s['route_m']} m, least clearance {s['route_min_clearance_m']} m", flush=True)
        for r in lv["spec"]["rooms"]:
            got = [i["class"] for i in lv["spec"]["items"] if i["room"] == r["room"]]
            print(f"   {r['room']:8s} {r['picture']:11s} {r['reachable_m2']:6.2f} of {r['clear_m2']:6.2f} m2 clear for the UAV "
                  f"reachable; {len(got)} items: {', '.join(sorted(set(got)))}", flush=True)
        fig, ax = plt.subplots(figsize=(3.6, 3.6))
        draw(ax, lv, args.textures, titles[name])
        fig.savefig(os.path.join(args.out, name + "_top.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)
    if len(built) == len(LEVELS):
        ext = [built[n]["grid"].extent() for n in LEVELS]
        widths = [e[1] - e[0] for e in ext]
        height = max(e[3] - e[2] for e in ext)
        fig, axs = plt.subplots(1, 3, figsize=(7.0, 7.0 * height / sum(widths) + 0.5), gridspec_kw={"width_ratios": widths})
        for ax, n in zip(axs, LEVELS):
            draw(ax, built[n], args.textures, titles[n])
            e = built[n]["grid"].extent()
            mid = (e[2] + e[3]) / 2
            ax.set_ylim(mid - height / 2, mid + height / 2 + 0.8)
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        axs[1].legend(handles=[Line2D([], [], color="#0072B2", lw=1.2, label="check route"),
                               Line2D([], [], color="black", marker="o", ms=4, lw=0, label="start"),
                               Patch(color="#009E73", label="door"), Patch(color=(0.25, 0.25, 0.25), label="wall"),
                               Patch(fc="#E69F00", ec="black", lw=0.3, label="furniture")],
                      loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
        fig.savefig(os.path.join(args.out, "levels_top.png"), dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {os.path.join(args.out, 'levels_top.png')}")


if __name__ == "__main__":
    main()
