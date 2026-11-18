#!/usr/bin/env python3
"""
Turn a ScanNet scan into a Gazebo (classic) model and world, so that a simulated
UAV can fly inside the scanned room.

Input: <scannet-root>/scans/<scan>/<scan>_vh_clean_2.ply (vertex colours) and
<scan>.txt (axisAlignment). The mesh is moved to the axis-aligned, gravity-up
frame, the frame of the HELIX exploration benchmark, so ground-truth labels and
start poses of the benchmark apply unchanged.

Gazebo classic ignores per-vertex colours, so the colours are baked into one
texture: every triangle gets its own small patch of an atlas, filled with the
barycentric blend of its three vertex colours. The visual is unlit (the scan's
colours already contain the real lighting). The same mesh is the collision
geometry.

Output (in --out):
    models/<scan>/model.config, model.sdf, meshes/<scan>.obj, .mtl, .png
    models/<scan>_visual/ the same room without collision geometry (it uses the
                          mesh of models/<scan>), for flights that only need
                          the picture and the flight dynamics
    <scan>.world, <scan>_visual.world
                          copies of --base-world with the room added and the
                          ground plane moved just below the scan's floor

Usage:
    scannet_to_gazebo.py --scan scene0549_00 --out ~/hesfm_runs/pairs_sim/worlds \\
        --base-world grass_plane.world
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import helix_figures as hf  # noqa: E402  (read_mesh: axis-aligned xyz, rgb, faces)

CELL = 6          # atlas cell edge in pixels (one triangle per cell)
MARGIN = 1.5      # distance of the triangle's corners from the cell border, in pixels


def bake_atlas(rgb: np.ndarray, faces: np.ndarray):
    """(atlas image uint8, uv per face corner (F, 3, 2) with v up)."""
    f = faces.shape[0]
    n = int(math.ceil(math.sqrt(f)))                 # cells per row and column
    size = n * CELL
    # weights of the three corners at every pixel centre of a cell
    c = np.arange(CELL) + 0.5
    x, y = np.meshgrid(c, c)                          # x to the right, y down
    wb = (x - MARGIN) / (CELL - 2 * MARGIN)
    wc = (y - MARGIN) / (CELL - 2 * MARGIN)
    wa = 1.0 - wb - wc
    w = np.clip(np.stack([wa, wb, wc], axis=-1), 0.0, None)
    w /= w.sum(axis=-1, keepdims=True)                # (CELL, CELL, 3)
    col = rgb[faces].astype(np.float32)               # (F, 3 corners, 3 channels)
    cells = np.einsum("ijk,fkc->fijc", w.astype(np.float32), col)
    full = np.zeros((n * n, CELL, CELL, 3), dtype=np.float32)
    full[:f] = cells
    atlas = full.reshape(n, n, CELL, CELL, 3).transpose(0, 2, 1, 3, 4).reshape(size, size, 3)
    idx = np.arange(f)
    row, colm = idx // n, idx % n
    px = np.stack([colm * CELL + MARGIN, colm * CELL + CELL - MARGIN, colm * CELL + MARGIN], axis=1)
    py = np.stack([row * CELL + MARGIN, row * CELL + MARGIN, row * CELL + CELL - MARGIN], axis=1)
    uv = np.stack([px / size, 1.0 - py / size], axis=-1)   # image y is down, texture v is up
    return np.clip(np.rint(atlas), 0, 255).astype(np.uint8), uv


def write_obj(path: str, name: str, xyz: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(f"mtllib {name}.mtl\no {name}\n")
        for p in xyz:
            f.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        for t in uv.reshape(-1, 2):
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        f.write(f"usemtl {name}\ns off\n")
        for i, tri in enumerate(faces):
            a, b, c = (int(v) + 1 for v in tri)
            k = 3 * i + 1
            f.write(f"f {a}/{k} {b}/{k + 1} {c}/{k + 2}\n")


def model_sdf(name: str, mesh: str, collision: bool) -> str:
    """SDF of the model `name` showing the mesh of the model `mesh`."""
    uri = f"model://{mesh}/meshes/{mesh}.obj"
    col = f"""
      <collision name="collision">
        <geometry><mesh><uri>{uri}</uri></mesh></geometry>
      </collision>""" if collision else ""
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">{col}
      <visual name="visual">
        <cast_shadows>false</cast_shadows>
        <geometry><mesh><uri>{uri}</uri></mesh></geometry>
        <material><lighting>false</lighting></material>
      </visual>
    </link>
  </model>
</sdf>
"""


def model_config(name: str, note: str) -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{name}</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>ScanNet scan in its axis-aligned frame, colours baked into a texture{note}.</description>
</model>
"""


def make_world(base: str, name: str, floor_z: float, body: str = "") -> str:
    """the base world with the ground plane just below floor_z, then `body` (default: the model
    `name` at the origin)"""
    world = open(base).read()
    body = body or f"<include><uri>model://{name}</uri><pose>0 0 0 0 0 0</pose></include>"
    # move the ground plane just below the scan's floor and make it plain grey
    ground = re.search(r'<model name="ground_plane">.*?</model>', world, flags=re.S)
    if ground is None:
        raise SystemExit(f"{base}: no ground_plane model")
    z = floor_z - 0.05
    plain = f"""<model name="ground_plane">
      <static>true</static>
      <pose>0 0 {z:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>250 250</size></plane></geometry>
          <surface><contact><ode><min_depth>0.01</min_depth><max_vel>0.0</max_vel></ode></contact></surface>
        </collision>
        <visual name="plain">
          <cast_shadows>false</cast_shadows>
          <geometry><plane><normal>0 0 1</normal><size>250 250</size></plane></geometry>
          <material><ambient>0.5 0.5 0.5 1</ambient><diffuse>0.5 0.5 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>
    {body}"""
    return world[:ground.start()] + plain + world[ground.end():]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--scannet-root", default=hf.DEFAULT_SCANNET)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-world", required=True, help="a world file of the UAV simulator to copy")
    args = ap.parse_args()

    from PIL import Image
    xyz, rgb, faces = hf.read_mesh(args.scannet_root, args.scan)
    atlas, uv = bake_atlas(rgb, faces)
    mdir = os.path.join(args.out, "models", args.scan)
    os.makedirs(os.path.join(mdir, "meshes"), exist_ok=True)
    Image.fromarray(atlas).save(os.path.join(mdir, "meshes", args.scan + ".png"))
    with open(os.path.join(mdir, "meshes", args.scan + ".mtl"), "w") as f:
        f.write(f"newmtl {args.scan}\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\nmap_Kd {args.scan}.png\n")
    write_obj(os.path.join(mdir, "meshes", args.scan + ".obj"), args.scan, xyz, faces, uv)
    open(os.path.join(mdir, "model.sdf"), "w").write(model_sdf(args.scan, args.scan, True))
    open(os.path.join(mdir, "model.config"), "w").write(model_config(args.scan, ""))
    visual = args.scan + "_visual"
    vdir = os.path.join(args.out, "models", visual)
    os.makedirs(vdir, exist_ok=True)
    open(os.path.join(vdir, "model.sdf"), "w").write(model_sdf(visual, args.scan, False))
    open(os.path.join(vdir, "model.config"), "w").write(model_config(visual, ", no collision geometry"))
    floor_z = float(np.percentile(xyz[:, 2], 1))
    for name in (args.scan, visual):
        open(os.path.join(args.out, name + ".world"), "w").write(make_world(args.base_world, name, floor_z))
    print(f"{args.scan}: {xyz.shape[0]} vertices, {faces.shape[0]} faces, atlas {atlas.shape[1]}x{atlas.shape[0]} px, "
          f"z from {xyz[:, 2].min():.2f} to {xyz[:, 2].max():.2f} m (1st percentile {floor_z:.3f}), "
          f"x {xyz[:, 0].min():.2f}..{xyz[:, 0].max():.2f}, y {xyz[:, 1].min():.2f}..{xyz[:, 1].max():.2f}")
    print(f"wrote {mdir} and {os.path.join(args.out, args.scan + '.world')}")


if __name__ == "__main__":
    main()
