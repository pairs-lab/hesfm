#!/usr/bin/env python3
"""
Export a furnished Gazebo level (gazebo_model_levels.py) as a ScanNet-like scan, so that the HELIX
teleport benchmark (`helix_sim_benchmark prepare` and `run`) can explore it: one mesh of the walls,
floors and furniture with a ScanNet label per vertex, one instance per piece of furniture (walls and
floors one instance each), and camera positions along the level's check route that seed the
navigable space and the start poses.

Output:
    <root>/scans/<scan>/<scan>_vh_clean_2.ply, _vh_clean_2.labels.ply, _vh_clean_2.0.010000.segs.json,
                        <scan>.aggregation.json, <scan>.txt (identity axis alignment)
    <root>/scannetv2-labels.combined.tsv      a copy of ScanNet's label table
    <cache-root>/<scan>/real_poses.txt        the check-route waypoints as camera poses

usage: gazebo_level_to_scan.py --worlds <model worlds dir> --level hard --root <dir> --cache-root <dir> \\
           --tsv <ScanNet>/scannetv2-labels.combined.tsv [--scan level_hard] [--json <level json>]

--json reads the level from another file than <worlds>/<level>.json, e.g. the same building with
search-and-rescue victims (gazebo_victims.py); the structure model stays <worlds>/models/<level>_structure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gazebo_assets as ga  # noqa: E402

# ScanNet raw category of a furniture class (gazebo_assets.CLASSES), then of single models
RAW = {"bookshelf": "bookshelf", "shelves": "shelf", "cabinet": "cabinet", "refrigerator": "refrigerator",
       "sofa": "couch", "chair": "chair", "bed": "bed", "desk": "desk", "table": "table", "counter": "kitchen counter",
       "tv": "tv", "floor mat": "rug", "trash can": "trash can", "bucket": "bucket", "box": "box", "pallet": "cart",
       "computer": "monitor", "fitness equipment": "machine", "air conditioner": "heater", "shoe rack": "shoe rack",
       "range hood": "range hood", "lamp": "lamp", "vase": "vase", "person": "person"}
RAW_MODEL = {"Wardrobe": "wardrobe", "NightStand": "nightstand", "KitchenCabinet": "kitchen cabinets",
             "TVCabinet": "tv stand", "SofaB": "armchair", "CoffeeTable": "coffee table"}
GREY = {"wall": (205, 200, 190), "floor": (150, 150, 150)}


def raw_label(model: str, cls: str) -> str:
    base = re.sub(r"_(dim|flat)$", "", model)
    for key, raw in RAW_MODEL.items():
        if f"_{key}_" in base:
            return raw
    return RAW.get(cls, "object")


def wall_boxes(structure_sdf: str):
    """(centre, size) of the wall collision boxes of a level's structure model"""
    out = []
    for col in ET.parse(structure_sdf).getroot().iter("collision"):
        if not col.get("name", "").startswith("wall_"):
            continue
        pose = [float(v) for v in col.find("pose").text.split()]
        size = [float(v) for v in col.find("geometry/box/size").text.split()]
        out.append((np.array(pose[:3]), np.array(size)))
    return out


def box_mesh(c: np.ndarray, s: np.ndarray):
    """8 corners and 10 triangles (no bottom) of an axis-aligned box"""
    h = s / 2
    v = np.array([[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]]
                  for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
    # corners: 0..3 bottom (x-,y-), (x+,y-), (x-,y+), (x+,y+); 4..7 top
    f = np.array([[4, 5, 7], [4, 7, 6],                    # top
                  [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],  # y- and y+ sides
                  [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])  # x- and x+ sides
    return v, f


def obj_mesh(path: str):
    """vertices and triangles of an OBJ file (polygons fan-triangulated)"""
    v, f = [], []
    for line in open(path):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            f += [[idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1)]
    return np.array(v, float), np.array(f, np.int64)


def write_ply(path: str, xyz: np.ndarray, faces: np.ndarray, rgb: np.ndarray = None, label: np.ndarray = None) -> None:
    n = len(xyz)
    props = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if rgb is not None:
        props += [("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1")]
    if label is not None:
        props += [("label", "<u2")]
    vert = np.zeros(n, dtype=[(k, t) for k, t in props])
    vert["x"], vert["y"], vert["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        vert["red"], vert["green"], vert["blue"], vert["alpha"] = rgb[:, 0], rgb[:, 1], rgb[:, 2], 255
    if label is not None:
        vert["label"] = label
    names = {"f4": "float", "u1": "uchar", "<u2": "ushort"}
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    head += [f"property {names[t]} {k}" for k, t in props]
    head += [f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header"]
    fa = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    fa["n"], fa["i"] = 3, faces
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        f.write(vert.tobytes())
        f.write(fa.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worlds", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--scan", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    scan = args.scan or f"level_{args.level}"
    lv = json.load(open(args.json or os.path.join(args.worlds, args.level + ".json")))
    models = os.path.join(args.worlds, "models")
    tsv = {}
    for line in open(args.tsv):
        f = line.rstrip("\n").split("\t")
        if len(f) > 4 and f[4].isdigit():
            tsv[f[1]] = int(f[4])
    parts = []                                        # (vertices, triangles, nyu40, raw label, rgb)
    for c, s in wall_boxes(os.path.join(models, f"{args.level}_structure", "model.sdf")):
        v, f = box_mesh(c, s)
        parts.append((v, f, "wall"))
    fv, ff = obj_mesh(os.path.join(models, f"{args.level}_structure", "meshes", "floor.obj"))
    parts.append((fv, ff, "floor"))
    cache = {}
    items = []
    for it in lv["items"]:
        if it["model"] not in cache:
            cache[it["model"]] = ga.model_mesh(os.path.join(models, it["model"]))
        v, f = cache[it["model"]]
        x, y, z, yaw = it["pose"]
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.c_[c * v[:, 0] - s * v[:, 1] + x, s * v[:, 0] + c * v[:, 1] + y, v[:, 2] + z]
        items.append((w, f, raw_label(it["model"], it["class"])))
    # one instance (= one segment) for all walls, one for all floors, one per piece of furniture
    groups = [("wall", [p for p in parts if p[2] == "wall"]), ("floor", [p for p in parts if p[2] == "floor"])]
    groups += [(raw, [(w, f, raw)]) for w, f, raw in items]
    xyz, faces, seg, labels, rgb = [], [], [], [], []
    n = 0
    palette = np.random.default_rng(0).integers(60, 230, (64, 3))
    agg = []
    for k, (raw, meshes) in enumerate(groups):
        nyu = tsv.get(raw, 0)
        colour = GREY.get(raw, tuple(palette[nyu % 64]))
        for v, f, _ in meshes:
            xyz.append(v)
            faces.append(f + n)
            seg.append(np.full(len(v), k))
            labels.append(np.full(len(v), nyu))
            rgb.append(np.tile(colour, (len(v), 1)))
            n += len(v)
        agg.append({"id": k, "objectId": k, "segments": [k], "label": raw})
    xyz, faces = np.concatenate(xyz), np.concatenate(faces)
    seg, labels, rgb = np.concatenate(seg), np.concatenate(labels), np.concatenate(rgb).astype(np.uint8)
    d = os.path.join(args.root, "scans", scan)
    os.makedirs(d, exist_ok=True)
    write_ply(os.path.join(d, f"{scan}_vh_clean_2.ply"), xyz, faces, rgb=rgb)
    write_ply(os.path.join(d, f"{scan}_vh_clean_2.labels.ply"), xyz, faces, rgb=rgb, label=labels)
    json.dump({"sceneId": scan, "segIndices": seg.tolist()}, open(os.path.join(d, f"{scan}_vh_clean_2.0.010000.segs.json"), "w"))
    json.dump({"sceneId": scan, "segGroups": agg}, open(os.path.join(d, f"{scan}.aggregation.json"), "w"))
    open(os.path.join(d, f"{scan}.txt"), "w").write("axisAlignment = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n")
    if not os.path.exists(os.path.join(args.root, "scannetv2-labels.combined.tsv")):
        shutil.copy(args.tsv, os.path.join(args.root, "scannetv2-labels.combined.tsv"))
    cd = os.path.join(args.cache_root, scan)
    os.makedirs(cd, exist_ok=True)
    with open(os.path.join(cd, "real_poses.txt"), "w") as f:
        f.write(f"# check-route waypoints of {args.level} as camera poses (camera x right, y down, z forward)\n")
        for k, (x, y, z, yaw) in enumerate(lv["route"]):
            fwd, right = (math.cos(yaw), math.sin(yaw), 0.0), (math.sin(yaw), -math.cos(yaw), 0.0)
            m = [[right[0], 0.0, fwd[0], x], [right[1], 0.0, fwd[1], y], [0.0, -1.0, 0.0, z], [0, 0, 0, 1]]
            f.write(f"{k} " + " ".join(f"{m[r][c]:.6f}" for r in range(4) for c in range(4)) + "\n")
    unknown = sorted({raw for raw, _ in groups if raw not in tsv})
    print(f"{scan}: {len(xyz)} vertices, {len(faces)} triangles, {len(groups)} instances "
          f"({len(items)} pieces of furniture), {len(lv['route'])} route poses; raw labels not in the tsv: {unknown or 'none'}")


if __name__ == "__main__":
    main()
