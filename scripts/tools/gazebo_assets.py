#!/usr/bin/env python3
"""
Furniture models for the Gazebo levels (gazebo_levels.py): their size, which side is their back,
their semantic class, and dimmed or flat-coloured copies.

The models are Gazebo (classic) models with COLLADA meshes, for example those of the AWS RoboMaker
small house, bookstore and small warehouse worlds (MIT-0 licence). A model's box is read from the
vertices of its visual meshes, with the COLLADA node transforms, the unit, and the SDF poses and scales.

    gazebo_assets.py <models dir> [<models dir> ...]     # print the catalogue
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

# semantic class of a model, by the first keyword its name contains (ScanNet class names)
CLASSES = [("bookshelf", "bookshelf"), ("shelf", "shelves"), ("wardrobe", "cabinet"), ("cabinet", "cabinet"),
           ("refrigerator", "refrigerator"), ("sofa", "sofa"), ("chair", "chair"), ("bed", "bed"),
           ("nightstand", "cabinet"), ("desk", "desk"), ("table", "table"), ("bench", "counter"),
           ("tv", "tv"), ("carpet", "floor mat"), ("trash", "trash can"), ("bucket", "bucket"),
           ("cluttering", "box"), ("pallet", "pallet"), ("computer", "computer"), ("fitness", "fitness equipment"),
           ("dumbbell", "fitness equipment"), ("ball", "ball"), ("vase", "vase"), ("lamp", "lamp"),
           ("shoerack", "shoe rack"), ("rangehood", "range hood"), ("airconditioner", "air conditioner")]


def semantic_class(name: str) -> str:
    low = name.lower().replace("_", "")
    for key, cls in CLASSES:
        if key in low:
            return cls
    return "object"


def _matrix(node, ns: str) -> np.ndarray:
    m = np.eye(4)
    for t in node:
        tag = t.tag[len(ns):]
        v = np.array(t.text.split(), float) if t.text else None
        if tag == "matrix":
            m = m @ v.reshape(4, 4)
        elif tag == "translate":
            a = np.eye(4)
            a[:3, 3] = v
            m = m @ a
        elif tag == "scale":
            m = m @ np.diag([v[0], v[1], v[2], 1.0])
        elif tag == "rotate":
            ax = v[:3] / (np.linalg.norm(v[:3]) or 1.0)
            c, s = np.cos(np.radians(v[3])), np.sin(np.radians(v[3]))
            k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            a = np.eye(4)
            a[:3, :3] = np.eye(3) * c + s * k + (1 - c) * np.outer(ax, ax)
            m = m @ a
    return m


def dae_points(path: str) -> np.ndarray:
    """vertices of a COLLADA file in metres, in its scene frame (node transforms and unit applied)"""
    root = ET.parse(path).getroot()
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    unit = root.find(f"{ns}asset/{ns}unit")
    scale = float(unit.get("meter")) if unit is not None and unit.get("meter") else 1.0
    geoms = {}
    for g in root.iter(f"{ns}geometry"):
        mesh = g.find(f"{ns}mesh")
        if mesh is None:
            continue
        vin = mesh.find(f"{ns}vertices/{ns}input[@semantic='POSITION']")
        src = {s.get("id"): s for s in mesh.findall(f"{ns}source")}.get(vin.get("source")[1:]) if vin is not None else None
        if src is None or src.find(f"{ns}float_array") is None:
            continue
        geoms[g.get("id")] = np.array(src.find(f"{ns}float_array").text.split(), float).reshape(-1, 3)
    library = {n.get("id"): n for n in root.iter(f"{ns}node") if n.get("id")}
    pts: List[np.ndarray] = []

    def walk(node, m):
        m = m @ _matrix(node, ns)
        for ig in node.findall(f"{ns}instance_geometry"):
            p = geoms.get(ig.get("url", "#")[1:])
            if p is not None:
                pts.append((np.c_[p, np.ones(len(p))] @ m.T)[:, :3])
        for inode in node.findall(f"{ns}instance_node"):
            if inode.get("url", "#")[1:] in library:
                walk(library[inode.get("url")[1:]], m)
        for child in node.findall(f"{ns}node"):
            walk(child, m)

    scene = root.find(f"{ns}library_visual_scenes/{ns}visual_scene")
    for n in scene.findall(f"{ns}node") if scene is not None else []:
        walk(n, np.eye(4))
    return np.concatenate(pts) * scale if pts else np.zeros((0, 3))


def dae_mesh(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices (N, 3) in metres in the scene frame, triangles (M, 3)) of a COLLADA file:
    triangles, polylist and polygons primitives (polygons fan-triangulated)"""
    root = ET.parse(path).getroot()
    ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
    unit = root.find(f"{ns}asset/{ns}unit")
    scale = float(unit.get("meter")) if unit is not None and unit.get("meter") else 1.0
    geoms = {}
    for g in root.iter(f"{ns}geometry"):
        mesh = g.find(f"{ns}mesh")
        if mesh is None:
            continue
        vin = mesh.find(f"{ns}vertices/{ns}input[@semantic='POSITION']")
        src = {s.get("id"): s for s in mesh.findall(f"{ns}source")}.get(vin.get("source")[1:]) if vin is not None else None
        if src is None or src.find(f"{ns}float_array") is None:
            continue
        pos = np.array(src.find(f"{ns}float_array").text.split(), float).reshape(-1, 3)
        tris = []
        for prim in list(mesh):
            kind = prim.tag[len(ns):]
            if kind not in ("triangles", "polylist", "polygons"):
                continue
            inputs = prim.findall(f"{ns}input")
            stride = 1 + max(int(i.get("offset", 0)) for i in inputs) if inputs else 1
            off = next((int(i.get("offset", 0)) for i in inputs if i.get("semantic") == "VERTEX"), 0)
            ps = [np.array(p.text.split(), np.int64) for p in prim.findall(f"{ns}p") if p.text]
            if kind == "triangles":
                for p in ps:
                    tris.append(p[off::stride].reshape(-1, 3))
            else:
                if kind == "polylist":
                    vc = prim.find(f"{ns}vcount")
                    counts = np.array(vc.text.split(), np.int64) if vc is not None and vc.text else np.zeros(0, np.int64)
                    idx = ps[0][off::stride] if ps else np.zeros(0, np.int64)
                    polys = np.split(idx, np.cumsum(counts)[:-1]) if len(counts) else []
                else:
                    polys = [p[off::stride] for p in ps]
                for poly in polys:
                    if len(poly) >= 3:
                        tris.append(np.stack([np.full(len(poly) - 2, poly[0]), poly[1:-1], poly[2:]], axis=1))
        if tris:
            geoms[g.get("id")] = (pos, np.concatenate(tris))
    library = {n.get("id"): n for n in root.iter(f"{ns}node") if n.get("id")}
    vs: List[np.ndarray] = []
    fs: List[np.ndarray] = []
    count = [0]

    def walk(node, m):
        m = m @ _matrix(node, ns)
        for ig in node.findall(f"{ns}instance_geometry"):
            got = geoms.get(ig.get("url", "#")[1:])
            if got is not None:
                p, f = got
                vs.append((np.c_[p, np.ones(len(p))] @ m.T)[:, :3])
                fs.append(f + count[0])
                count[0] += len(p)
        for inode in node.findall(f"{ns}instance_node"):
            if inode.get("url", "#")[1:] in library:
                walk(library[inode.get("url")[1:]], m)
        for child in node.findall(f"{ns}node"):
            walk(child, m)

    scene = root.find(f"{ns}library_visual_scenes/{ns}visual_scene")
    for n in scene.findall(f"{ns}node") if scene is not None else []:
        walk(n, np.eye(4))
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(vs) * scale, np.concatenate(fs)


def model_mesh(model_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """(vertices, triangles) of all visual meshes of a model, in the model frame"""
    root = ET.parse(os.path.join(model_dir, "model.sdf")).getroot()
    models_root = os.path.dirname(os.path.abspath(model_dir))
    vs, fs, n = [], [], 0
    for link in root.iter("link"):
        ml = _pose(link.find("pose"))
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            uri = mesh.find("uri").text.strip()
            path = os.path.join(models_root, re.sub(r"^(model://|file://models/)", "", uri))
            if not os.path.exists(path) or not path.lower().endswith(".dae"):
                continue
            p, f = dae_mesh(path)
            sc = mesh.find("scale")
            if sc is not None and sc.text:
                p = p * np.array([float(v) for v in sc.text.split()])
            m = ml @ _pose(vis.find("pose"))
            vs.append((np.c_[p, np.ones(len(p))] @ m.T)[:, :3])
            fs.append(f + n)
            n += len(p)
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(vs), np.concatenate(fs)


def _pose(el) -> np.ndarray:
    v = [float(x) for x in el.text.split()] if el is not None and el.text else [0.0] * 6
    x, y, z, r, p, w = (v + [0.0] * 6)[:6]
    cr, sr, cp, sp, cw, sw = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(w), np.sin(w)
    m = np.eye(4)
    m[:3, :3] = np.array([[cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr],
                          [sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr],
                          [-sp, cp * sr, cp * cr]])
    m[:3, 3] = [x, y, z]
    return m


def model_points(model_dir: str) -> np.ndarray:
    """vertices of all visual meshes of a model, in the model frame"""
    root = ET.parse(os.path.join(model_dir, "model.sdf")).getroot()
    models_root = os.path.dirname(os.path.abspath(model_dir))
    out = []
    for link in root.iter("link"):
        ml = _pose(link.find("pose"))
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            uri = mesh.find("uri").text.strip()
            path = os.path.join(models_root, re.sub(r"^(model://|file://models/)", "", uri))
            if not os.path.exists(path) or not path.lower().endswith(".dae"):
                continue
            p = dae_points(path)
            sc = mesh.find("scale")
            if sc is not None and sc.text:
                p = p * np.array([float(v) for v in sc.text.split()])
            m = ml @ _pose(vis.find("pose"))
            out.append((np.c_[p, np.ones(len(p))] @ m.T)[:, :3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def back_sides(p: np.ndarray, band: float = 0.15) -> List[str]:
    """the footprint sides ('x-', 'x+', 'y-', 'y+') where the model is clearly taller than on the
    opposite side: a sofa's or chair's back, a bed's head; two adjacent sides for an L-shaped sofa"""
    lo, hi = p.min(axis=0), p.max(axis=0)
    size = hi - lo
    tall = {}
    for k, ax in ((0, "x"), (1, "y")):
        if size[k] < 1e-6:
            continue
        near_lo = p[p[:, k] <= lo[k] + band * size[k]]
        near_hi = p[p[:, k] >= hi[k] - band * size[k]]
        if len(near_lo) and len(near_hi):
            tall[ax + "-"] = np.percentile(near_lo[:, 2] - lo[2], 95)
            tall[ax + "+"] = np.percentile(near_hi[:, 2] - lo[2], 95)
    out = []
    for side, h in sorted(tall.items(), key=lambda kv: -kv[1]):
        opposite = side[0] + ("+" if side[1] == "-" else "-")
        if h > 1.25 * max(tall[opposite], 0.05):
            out.append(side)
    if not out and size[0] > 1.2 and size[1] > 1.2:
        # L shape (corner sofa): one footprint quadrant is nearly empty; the opposite corner is the
        # outer one, so its two sides are the back
        c = (lo + hi) / 2
        q = {(sx, sy): int(np.sum(((p[:, 0] < c[0]) == (sx == "-")) & ((p[:, 1] < c[1]) == (sy == "-"))))
             for sx in "-+" for sy in "-+"}
        (ex, ey), most = min(q, key=q.get), max(q.values())
        if q[(ex, ey)] < 0.15 * most:
            out = ["x" + ("+" if ex == "-" else "-"), "y" + ("+" if ey == "-" else "-")]
    return out


def back_side(p: np.ndarray) -> Optional[str]:
    s = back_sides(p)
    return s[0] if s else None


def catalogue(roots: List[str]) -> Dict[str, dict]:
    """name -> {dir, box (x0, y0, z0, x1, y1, z1) in the model frame, back, cls} of every model under roots"""
    out = {}
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, "*", "model.sdf"))):
            md = os.path.dirname(d)
            try:
                p = model_points(md)
            except ET.ParseError as e:
                print(f"skipped {os.path.basename(md)}: unreadable mesh ({e})", file=sys.stderr)
                continue
            if not len(p):
                continue
            name = os.path.basename(md)
            lo, hi = p.min(axis=0), p.max(axis=0)
            out[name] = {"dir": md, "box": [round(float(v), 3) for v in (*lo, *hi)], "backs": back_sides(p),
                         "back": back_side(p), "cls": semantic_class(name)}
    return out


def install(src_dir: str, dst_root: str) -> str:
    """copy a model into dst_root (once); mesh URIs of the form file://models/... become model://..."""
    dst = os.path.join(dst_root, os.path.basename(os.path.normpath(src_dir)))
    if not os.path.exists(dst):
        shutil.copytree(src_dir, dst)
        f = os.path.join(dst, "model.sdf")
        with open(f) as fh:
            text = fh.read().replace("file://models/", "model://")
        with open(f, "w") as fh:
            fh.write(text)
    return dst


def copy_variant(src_dir: str, dst_root: str, new_name: str, mode: str, factor: float = 0.3) -> str:
    """Copy a model under a new name: 'dim' darkens its textures and colours by `factor`, 'flat'
    replaces every texture by its mean colour (a textureless look). Returns the new model dir."""
    from PIL import Image
    old = os.path.basename(os.path.normpath(src_dir))
    dst = os.path.join(dst_root, new_name)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src_dir, dst)
    for f in glob.glob(os.path.join(dst, "**", "*"), recursive=True):
        low = f.lower()
        if low.endswith((".png", ".jpg", ".jpeg", ".tga", ".bmp")):
            im = Image.open(f)
            mode_in = im.mode
            a = np.asarray(im.convert("RGBA")).astype(np.float32)
            if mode == "dim":
                a[..., :3] *= factor
            else:
                a[..., :3] = a[..., :3].reshape(-1, 3).mean(axis=0)
            out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
            out.convert(mode_in if mode_in in ("RGB", "RGBA", "L") else "RGBA").save(f)
        elif low.endswith((".sdf", ".config", ".dae", ".material")):
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read().replace(old, new_name)
            if low.endswith(".dae") and mode == "dim":     # darken constant colours too
                def dim(m):
                    v = [float(x) for x in m.group(2).split()]
                    return m.group(1) + " ".join(f"{x * factor:.4f}" if i < 3 else f"{x:.4f}" for i, x in enumerate(v)) + m.group(3)
                text = re.sub(r"(<color[^>]*>)([^<]+)(</color>)", dim, text)
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(text)
    return dst


if __name__ == "__main__":
    cat = catalogue(sys.argv[1:])
    for n, c in cat.items():
        b = c["box"]
        print(f"{n:52s} {b[3] - b[0]:5.2f} x {b[4] - b[1]:5.2f} x {b[5] - b[2]:5.2f} m  z {b[2]:+.2f}  "
              f"centre ({(b[0] + b[3]) / 2:+.2f}, {(b[1] + b[4]) / 2:+.2f})  back {c['back']}  {c['cls']}")
