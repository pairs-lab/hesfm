#!/usr/bin/env python3
"""
Figures of the HELIX paper and README, drawn from simulator and dataset files.

Every plotted value is read from a file: the ScanNet mesh and colour frames,
the map dump of ``helix_sim_benchmark run --dump-map``, the episode logs
(``<stem>.json``, ``.steps.jsonl``, ``.cycles.jsonl``), the simulator cache
and the evidential network checkpoint. No number is typed into a figure.

Subcommands
-----------
topdown   (a) a top-down orthographic render of a ScanNet mesh with its vertex
          colours; (b) with ``--map`` the evidential map over it (``--layer
          semantic``: the arg-max class in the SUN RGB-D 37 palette, lightened
          by ``CLASS_TINT`` so a path over it stays visible, or
          ``--layer vacuity``: a sequential colour map, colour bar in the PDF);
          (c) with ``--episode`` the executed trajectory of an episode. Writes
          the raster as PNG and a PDF figure (raster image, vector path and
          legend).
frame     (d) the real colour frame of the scan nearest to the start pose of an
          episode (among the frames of the evidence bank, cache
          ``real_poses.txt``), the network's arg-max classes and vacuity on it,
          and the simulated noise-free range image at the start pose
          (``helix_sim_benchmark render-check --dump``). The network runs on
          the GPU, or on the CPU when the GPU has no memory left. Writes the
          arrays (``frame.npz``) and ``frame.json`` (what was selected and how,
          the device); ``overview`` turns them into thumbnails.
teaser    the paper teaser at the IEEE column width: (a) the map with the path
          coloured by tier, (b) the sensor coverage C_s over the path length of
          the episode and of baselines on the same room, start and seed. Also
          a wide PNG of panel (a) for a README.
overview  the thumbnails of the overview figure (paper figures/fig_system.tex)
          as PNG/PDF files plus a TikZ legend snippet, all read by the figure.

Geometry
--------
The mesh is ``<scan>_vh_clean_2.ply`` moved into the axis-aligned frame with
``axisAlignment`` of ``<scan>.txt``, the frame of the simulator, its map and its
logs. The view is the navigable grid of the simulator cache (``summary.json``:
``nav.ix0``, ``nav.iy0``, ``nav.nx``, ``nav.ny``, ``config.resolution``), so every
render of one scan has the same extent and lies on the 0.05 m map lattice.

Ceiling removal: a face is dropped when its highest vertex lies above
``z_cut = z_flight + margin``, with ``z_flight`` the flight height of the
simulator (``config.z_flight`` of the cache summary) and ``margin`` =
``--ceiling-margin`` (0.3 m). The cut keeps what a camera at the flight height
looks down on and removes ceilings and upper walls; the log line prints the
mesh height range and how many faces it dropped. The same cut drops map cells
above ``z_cut``.

Painter's order: the kept faces are drawn in the order of their mean height,
lowest first, so the highest surface of a pixel wins; a face is filled with the
mean colour of its three vertices. The map is drawn the same way: of the cells
of one (x, y) column below the cut, the highest is shown, as a square of the
map resolution.

Trajectory
----------
The executed path is the polyline through the sensor positions of the step log
(``pose.x``, ``pose.y`` of every frame; the executor takes a frame every 0.5 m
of path and one at the goal). A frame belongs to the planning step of its noise
key (``noise_key[0]``; 0 is the start panorama), and the segment that ends at a
frame takes the tier of that step's executed goal (``type`` of the cycle log:
loop_closure P1, object_reobservation P2, semantic_uncertainty P3, frontier P4,
or fallback_rotation). Each executed goal viewpoint is a camera wedge with the
horizontal field of view of the protocol camera (``protocol.camera.hfov_deg``)
at the pose after its step (``pose_after``; hollow when the path budget cut the
move), the start is a star at the first frame.

Example (one VAL episode, as in the paper)
------------------------------------------
    PY=~/.venvs/edl-train/bin/python
    EP=<run dir>/scene0549_00_helix_full_bank_st0_s1_s-final.json
    MAP=<run dir>/map/scene0549_00_helix_full_st0_s1.csv     # run --dump-map
    $PY scripts/tools/helix_figures.py frame --episode $EP --out-dir <frames>
    $PY scripts/tools/helix_figures.py teaser --episode $EP --map $MAP \\
        --baseline 'Nearest frontier=<nf episode>.json' \\
        --baseline 'FUEL-style=<fs episode>.json' \\
        --out-pdf paper/figures/fig_teaser.pdf --data-csv <dir>/teaser_coverage.csv \\
        --out-png docs/images/helix_teaser.png --png-copy <other repo>/docs/images/helix_teaser.png
    $PY scripts/tools/helix_figures.py overview --episode $EP --map $MAP \\
        --frame-dir <frames> --out-dir paper/figures/img
    $PY scripts/tools/helix_figures.py topdown --episode $EP --map $MAP \\
        --layer vacuity --out-dir <dir>

Text uses LaTeX (Times, Computer Modern math) at 8 pt at the print size, colours
are Okabe-Ito with a second cue (line style, marker), plots are vector PDF.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
for _p in (_HERE, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import helix_results_to_paper as hrp  # noqa: E402  (style, C_s curve convention)

COLUMN_IN = hrp.COLUMN_IN            # IEEE column 252 pt
FONT_PT = hrp.FONT_PT                # 8 pt

# SUN RGB-D 37 classes in class-id order (0 = wall ... 36 = bag), the ESANet
# CLASS_COLORS without void, as in scripts/semantic_segmentation_node.py.
SUN37_RGB = np.array([
    [119, 119, 119], [244, 243, 131], [137, 28, 157], [150, 255, 255], [54, 114, 113],
    [0, 0, 176], [255, 69, 0], [87, 112, 255], [0, 163, 33], [255, 150, 255],
    [255, 180, 10], [101, 70, 86], [38, 230, 0], [255, 120, 70], [117, 41, 121],
    [150, 255, 0], [132, 0, 255], [24, 209, 255], [191, 130, 35], [219, 200, 109],
    [154, 62, 86], [255, 190, 190], [255, 0, 255], [152, 163, 55], [192, 79, 212],
    [230, 230, 230], [53, 130, 64], [155, 249, 152], [87, 64, 34], [214, 209, 175],
    [170, 0, 59], [255, 0, 0], [193, 195, 234], [70, 72, 115], [255, 255, 0],
    [52, 57, 131], [12, 83, 45]], dtype=np.uint8)

VACUITY_CMAP = "magma"     # sequential, perceptually uniform; vacuity in [0, 1]
CLASS_TINT = 0.45          # share of white mixed into the class colours of a map
RANGE_CMAP = "viridis"     # simulated range image

# Goal tiers of the cycle log: (type, label, Okabe-Ito colour, line style).
TIERS = [
    ("loop_closure", "P1 loop closure", "#D55E00", (0, (6, 1.5, 1.5, 1.5))),
    ("object_reobservation", "P2 re-observation", "#CC79A7", (0, (3.5, 1.5))),
    ("semantic_uncertainty", "P3 high vacuity", "#0072B2", "-"),
    ("frontier", "P4 frontier", "#009E73", (0, (1.2, 1.2))),
    ("fallback_rotation", "fallback turn", "#F0E442", "-"),
]
TIER = {t[0]: t for t in TIERS}

# Methods of the coverage panel: colour, line style, marker (HELIX first).
METHOD_STYLE = [("#000000", "-", "o"), ("#E69F00", (0, (4, 1.5)), "s"),
                ("#56B4E9", (0, (5, 1.5, 1.5, 1.5)), "^"), ("#CC79A7", ":", "D")]

DEFAULT_SCANNET = os.environ.get("HELIX_SIM_SCANNET_ROOT",
                                 os.path.expanduser("~/hesfm_dataset/ScanNet"))
DEFAULT_CACHE = os.environ.get("HELIX_SIM_CACHE_ROOT",
                               os.path.expanduser("~/hesfm_runs/helix_sim/cache"))
DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(_SCRIPTS), "checkpoints",
                                  "segformer_b2_sunrgbd37", "last.pth")
DEFAULT_BINARY = os.environ.get(
    "HELIX_SIM_BINARY",
    os.path.normpath(os.path.join(os.path.dirname(_SCRIPTS), "..", "..", "devel", "lib",
                                  "hesfm", "helix_sim_benchmark")))


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[helix_figures] {msg}", flush=True)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tex(s: str) -> str:
    return hrp.tex_escape(s)


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def save_pdf(fig, path: str) -> None:
    """A PDF without a creation date, so a rerun on the same files is byte-identical."""
    fig.savefig(path, metadata={"CreationDate": None})


def save_png(rgb: np.ndarray, path: str) -> None:
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb)).save(path, optimize=True)


def resize(img: np.ndarray, width: int, nearest: bool) -> np.ndarray:
    from PIL import Image
    h, w = img.shape[:2]
    height = int(round(h * width / float(w)))
    im = Image.fromarray(np.ascontiguousarray(img))
    return np.asarray(im.resize((width, height), Image.NEAREST if nearest else Image.LANCZOS))


def colormap_rgb(values: np.ndarray, cmap: str, lo: float, hi: float) -> np.ndarray:
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    t = np.clip((np.asarray(values, np.float64) - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
    return (cm(t)[..., :3] * 255.0 + 0.5).astype(np.uint8)


# ----------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


class Episode:
    """One simulator episode: the result, its step log and its cycle log."""

    def __init__(self, result_path: str):
        if not result_path.endswith(".json"):
            raise SystemExit(f"{result_path}: expected the result .json of an episode")
        self.path = result_path
        stem = result_path[:-len(".json")]
        with open(result_path) as f:
            self.result = json.load(f)
        self.steps = read_jsonl(stem + ".steps.jsonl")
        cycles_path = stem + ".cycles.jsonl"
        self.cycles = read_jsonl(cycles_path) if os.path.exists(cycles_path) else []
        if not self.steps:
            raise SystemExit(f"{stem}.steps.jsonl is empty")
        self.scan = self.result["scan"]
        self.cycle_of_step = {int(c["step"]): c for c in self.cycles}

    @property
    def method(self) -> str:
        pol = self.result.get("policy")
        return pol.get("name") if isinstance(pol, dict) else str(pol)

    def frames_xy(self) -> np.ndarray:
        return np.array([[s["pose"]["x"], s["pose"]["y"]] for s in self.steps], np.float64)

    def frame_plan_steps(self) -> np.ndarray:
        return np.array([int(s["noise_key"][0]) for s in self.steps], np.int64)

    def hfov_deg(self) -> float:
        return float(self.result["protocol"]["camera"]["hfov_deg"])

    def class_names(self) -> List[str]:
        return list(self.result["class_names"])


def scene_dir(scannet_root: str, scan: str) -> str:
    return os.path.join(scannet_root, "scans", scan)


def read_axis_alignment(txt_path: str) -> np.ndarray:
    with open(txt_path) as f:
        for line in f:
            if line.startswith("axisAlignment"):
                vals = [float(v) for v in line.split("=", 1)[1].split()]
                if len(vals) != 16:
                    raise SystemExit(f"{txt_path}: axisAlignment needs 16 numbers")
                return np.array(vals, np.float64).reshape(4, 4)
    raise SystemExit(f"{txt_path}: no axisAlignment line")


_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4",
              "uint": "<u4", "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1",
              "int16": "<i2", "uint16": "<u2", "int32": "<i4", "uint32": "<u4",
              "float32": "<f4", "float64": "<f8"}


def read_mesh(scannet_root: str, scan: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz (N, 3) axis-aligned, rgb (N, 3) uint8, faces (F, 3)) of <scan>_vh_clean_2.ply."""
    d = scene_dir(scannet_root, scan)
    path = os.path.join(d, scan + "_vh_clean_2.ply")
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise SystemExit(f"{path}: not a PLY file")
        elements: List[Tuple[str, int, List[Tuple[str, str]]]] = []
        fmt = None
        while True:
            tok = f.readline().decode("ascii", "replace").split()
            if not tok or tok[0] == "comment":
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                elements.append((tok[1], int(tok[2]), []))
            elif tok[0] == "property":
                elements[-1][2].append((tok[-1], " ".join(tok[1:-1])))
        if fmt != "binary_little_endian" or [e[0] for e in elements] != ["vertex", "face"]:
            raise SystemExit(f"{path}: expected a binary little-endian vertex + face PLY")
        _, nv, vprops = elements[0]
        vdtype = np.dtype([(name, _PLY_TYPES[t]) for name, t in vprops])
        vert = np.frombuffer(f.read(nv * vdtype.itemsize), dtype=vdtype, count=nv)
        _, nf, fprops = elements[1]
        if len(fprops) != 1 or not fprops[0][1].startswith("list"):
            raise SystemExit(f"{path}: unexpected face properties {fprops}")
        _, count_t, index_t = fprops[0][1].split()
        fdtype = np.dtype([("n", _PLY_TYPES[count_t]), ("i", _PLY_TYPES[index_t], (3,))])
        face = np.frombuffer(f.read(nf * fdtype.itemsize), dtype=fdtype, count=nf)
    if not np.all(face["n"] == 3):
        raise SystemExit(f"{path}: only triangle meshes are supported")
    align = read_axis_alignment(os.path.join(d, scan + ".txt"))
    xyz = np.stack([vert["x"], vert["y"], vert["z"]], axis=1).astype(np.float64)
    xyz = xyz @ align[:3, :3].T + align[:3, 3]
    rgb = np.stack([vert["red"], vert["green"], vert["blue"]], axis=1).astype(np.uint8)
    return xyz, rgb, face["i"].astype(np.int64)


class View:
    """Top-down view of one scan: the navigable grid extent of the cache."""

    def __init__(self, cache_root: str, scan: str, px_per_m: float, ceiling_margin: float):
        path = os.path.join(cache_root, scan, "summary.json")
        with open(path) as f:
            summary = json.load(f)
        nav, cfg = summary["nav"], summary["config"]
        self.res = float(cfg["resolution"])
        self.z_flight = float(cfg["z_flight"])
        self.z_cut = self.z_flight + float(ceiling_margin)
        self.x0 = nav["ix0"] * self.res
        self.y0 = nav["iy0"] * self.res
        self.x1 = self.x0 + nav["nx"] * self.res
        self.y1 = self.y0 + nav["ny"] * self.res
        # whole pixels per map cell, so the map squares land on pixel edges
        self.px_per_cell = max(1, int(round(px_per_m * self.res)))
        self.px_per_m = self.px_per_cell / self.res
        self.width = int(nav["nx"]) * self.px_per_cell
        self.height = int(nav["ny"]) * self.px_per_cell
        self.summary_path = path

    @property
    def extent(self) -> List[float]:
        return [self.x0, self.x1, self.y0, self.y1]


def read_map_csv(path: str) -> Dict[str, np.ndarray]:
    """The CSV of helix_sim_benchmark --dump-map / hesfm_benchmark --dump-map."""
    with open(path) as f:
        header = f.readline().strip().split(",")
    need = ["x", "y", "z", "label", "conf", "vacuity"]
    if header[:len(need)] != need:
        raise SystemExit(f"{path}: header {header} is not the --dump-map layout")
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    out = {name: a[:, i] for i, name in enumerate(header)}
    out["label"] = out["label"].astype(np.int64)
    return out


def map_top_cells(cells: Dict[str, np.ndarray], view: View) -> Dict[str, np.ndarray]:
    """The highest cell of every (x, y) column below the cut, as view-grid indices."""
    keep = cells["z"] <= view.z_cut
    x, y, z = cells["x"][keep], cells["y"][keep], cells["z"][keep]
    ix = np.floor((x - view.x0) / view.res + 1e-9).astype(np.int64)
    iy = np.floor((y - view.y0) / view.res + 1e-9).astype(np.int64)
    nx = int(round((view.x1 - view.x0) / view.res))
    ny = int(round((view.y1 - view.y0) / view.res))
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    idx = np.nonzero(keep)[0][inside]
    ix, iy, z = ix[inside], iy[inside], z[inside]
    col = iy * nx + ix
    order = np.lexsort((z, col))                  # by column, then height
    last = np.r_[col[order][1:] != col[order][:-1], True]
    top = order[last]                             # highest cell of each column
    src = idx[top]
    return {"ix": ix[top], "iy": iy[top], "label": cells["label"][src],
            "vacuity": cells["vacuity"][src], "z": cells["z"][src], "nx": nx, "ny": ny,
            "cells_below_cut": int(keep.sum()), "cells": int(len(cells["z"]))}


# ----------------------------------------------------------------------------
# (a) mesh render, (b) map over it
# ----------------------------------------------------------------------------

def render_mesh(xyz: np.ndarray, rgb: np.ndarray, faces: np.ndarray, view: View
                ) -> Tuple[np.ndarray, Dict[str, Any]]:
    """RGBA uint8 (H, W, 4) top-down render; alpha 0 where no face projects."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    fz = xyz[faces, 2]
    keep = fz.max(axis=1) <= view.z_cut
    kept = faces[keep]
    order = np.argsort(xyz[kept, 2].mean(axis=1), kind="stable")   # painter: low first
    kept = kept[order]
    tris = xyz[kept][:, :, :2]
    colors = rgb[kept].astype(np.float64).mean(axis=1) / 255.0
    stats = {"faces": int(len(faces)), "faces_dropped_above_cut": int((~keep).sum()),
             "z_cut": view.z_cut, "z_flight": view.z_flight,
             "mesh_z_p1": float(np.percentile(xyz[:, 2], 1)),
             "mesh_z_p99": float(np.percentile(xyz[:, 2], 99)),
             "mesh_z_max": float(xyz[:, 2].max())}
    dpi = 100.0
    # A hair over the pixel count: the canvas truncates width x dpi, and
    # w / dpi * dpi can land just below w.
    fig = plt.figure(figsize=((view.width + 1e-3) / dpi, (view.height + 1e-3) / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(view.x0, view.x1)
    ax.set_ylim(view.y0, view.y1)
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    # Edges in the face colour close the hairline cracks between triangles.
    ax.add_collection(PolyCollection(tris, facecolors=colors, edgecolors=colors,
                                     linewidths=0.25, antialiaseds=False))
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    if img.shape[:2] != (view.height, view.width):
        raise SystemExit(f"mesh render is {img.shape[:2]}, expected {(view.height, view.width)}")
    return img, stats


def flatten(rgba: np.ndarray, background=(255, 255, 255)) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float64) / 255.0
    out = rgba[..., :3].astype(np.float64) * a + np.asarray(background, np.float64) * (1 - a)
    return (out + 0.5).astype(np.uint8)


def muted(rgba: np.ndarray, keep: float = 0.35, light: float = 0.55) -> np.ndarray:
    """The mesh as context: grey-ish and light, so the map colours stand out."""
    rgb = rgba[..., :3].astype(np.float64)
    lum = rgb @ np.array([0.299, 0.587, 0.114])
    grey = np.repeat(lum[..., None], 3, axis=2)
    mix = keep * rgb + (1 - keep) * grey
    mix = light * 255.0 + (1 - light) * mix
    out = rgba.copy()
    out[..., :3] = (mix + 0.5).astype(np.uint8)
    return out


def class_rgb(ids: np.ndarray, tint: float = CLASS_TINT) -> np.ndarray:
    """SUN RGB-D colours of class ids, mixed with `tint` white (lighter, so a path
    drawn over a map stays visible); the same mix everywhere a class is drawn."""
    rgb = SUN37_RGB[np.clip(np.asarray(ids), 0, len(SUN37_RGB) - 1)].astype(np.float64)
    return (rgb * (1.0 - tint) + 255.0 * tint + 0.5).astype(np.uint8)


def map_layer_rgba(top: Dict[str, np.ndarray], layer: str, view: View) -> np.ndarray:
    """RGBA (H, W, 4) of the map cells, transparent where no cell."""
    nx, ny = top["nx"], top["ny"]
    grid = np.zeros((ny, nx, 4), np.uint8)
    if layer == "semantic":
        rgb = class_rgb(top["label"])
    elif layer == "vacuity":
        rgb = colormap_rgb(top["vacuity"], VACUITY_CMAP, 0.0, 1.0)
    else:
        raise SystemExit(f"unknown layer {layer}")
    rows = ny - 1 - top["iy"]                    # image row 0 is the top (max y)
    grid[rows, top["ix"], :3] = rgb
    grid[rows, top["ix"], 3] = 255
    k = view.px_per_cell
    return np.repeat(np.repeat(grid, k, axis=0), k, axis=1)


def composite(mesh_rgba: np.ndarray, layer_rgba: Optional[np.ndarray], mute: bool
              ) -> np.ndarray:
    base = muted(mesh_rgba) if (mute and layer_rgba is not None) else mesh_rgba
    out = flatten(base)
    if layer_rgba is not None:
        a = layer_rgba[..., 3:4].astype(np.float64) / 255.0
        out = (layer_rgba[..., :3] * a + out * (1 - a) + 0.5).astype(np.uint8)
    return out


def crop_box(images: Sequence[np.ndarray], view: View, pad_m: float = 0.15
             ) -> Tuple[int, int, int, int]:
    """Pixel box (r0, r1, c0, c1) around everything drawn, plus a margin."""
    mask = np.zeros(images[0].shape[:2], bool)
    for im in images:
        mask |= im[..., 3] > 0
    rows, cols = np.nonzero(mask)
    pad = int(round(pad_m * view.px_per_m))
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + 1 + pad, mask.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + 1 + pad, mask.shape[1])
    return int(r0), int(r1), int(c0), int(c1)


def box_extent(box: Tuple[int, int, int, int], view: View) -> List[float]:
    r0, r1, c0, c1 = box
    s = 1.0 / view.px_per_m
    return [view.x0 + c0 * s, view.x0 + c1 * s, view.y1 - r1 * s, view.y1 - r0 * s]


class Scene:
    """Mesh render + map layers of one scan, cropped to the drawn content."""

    def __init__(self, scannet_root: str, cache_root: str, scan: str, px_per_m: float,
                 ceiling_margin: float, map_csv: Optional[str]):
        self.view = View(cache_root, scan, px_per_m, ceiling_margin)
        xyz, rgb, faces = read_mesh(scannet_root, scan)
        self.mesh, self.mesh_stats = render_mesh(xyz, rgb, faces, self.view)
        log(f"{scan}: {self.mesh_stats['faces']} faces, mesh z p1 {self.mesh_stats['mesh_z_p1']:.3f}"
            f" p99 {self.mesh_stats['mesh_z_p99']:.3f} max {self.mesh_stats['mesh_z_max']:.3f} m;"
            f" cut z > {self.view.z_cut:.3f} m (z_flight {self.view.z_flight:.3f} + margin)"
            f" dropped {self.mesh_stats['faces_dropped_above_cut']} faces;"
            f" {self.view.px_per_m:.0f} px/m")
        self.top = None
        self.layers: Dict[str, np.ndarray] = {}
        if map_csv:
            cells = read_map_csv(map_csv)
            self.top = map_top_cells(cells, self.view)
            for layer in ("semantic", "vacuity"):
                self.layers[layer] = map_layer_rgba(self.top, layer, self.view)
            log(f"map {map_csv}: {self.top['cells']} cells, {self.top['cells_below_cut']} below"
                f" the cut, {len(self.top['ix'])} columns drawn")
        drawn = [self.mesh] + list(self.layers.values())
        self.box = crop_box(drawn, self.view)
        self.extent = box_extent(self.box, self.view)

    def image(self, layer: str) -> np.ndarray:
        r0, r1, c0, c1 = self.box
        lay = None if layer == "mesh" else self.layers[layer]
        img = composite(self.mesh, lay, mute=True)
        return img[r0:r1, c0:c1]

    def top_classes(self, n: int) -> List[Tuple[int, int]]:
        """(class id, columns) of the n classes that cover most map columns."""
        ids, counts = np.unique(self.top["label"], return_counts=True)
        order = np.argsort(-counts, kind="stable")[:n]
        return [(int(ids[i]), int(counts[i])) for i in order]


# ----------------------------------------------------------------------------
# (c) trajectory
# ----------------------------------------------------------------------------

def tier_runs(ep: Episode) -> List[Tuple[str, np.ndarray]]:
    """[(tier type, (k, 2) polyline)] of the executed path, one run per tier change."""
    xy = ep.frames_xy()
    plan = ep.frame_plan_steps()
    runs: List[Tuple[str, List[np.ndarray]]] = []
    for i in range(1, len(xy)):
        step = int(plan[i])
        if step == 0:
            continue                                 # start panorama: no motion
        cyc = ep.cycle_of_step.get(step)
        if cyc is None:
            raise SystemExit(f"{ep.path}: frame {i} belongs to step {step}, not in the cycle log")
        kind = str(cyc["type"])
        if kind not in TIER:
            raise SystemExit(f"{ep.path}: unknown goal type {kind!r} in step {step}")
        if np.allclose(xy[i], xy[i - 1]):
            continue                                 # a turn in place
        if runs and runs[-1][0] == kind and np.allclose(runs[-1][1][-1], xy[i - 1]):
            runs[-1][1].append(xy[i])
        else:
            runs.append((kind, [xy[i - 1], xy[i]]))
    return [(k, np.asarray(p)) for k, p in runs]


def goal_poses(ep: Episode) -> List[Dict[str, Any]]:
    out = []
    for c in ep.cycles:
        pose = c["pose_after"]
        out.append({"step": int(c["step"]), "type": str(c["type"]), "x": float(pose["x"]),
                    "y": float(pose["y"]), "yaw": float(pose["yaw"]),
                    "truncated": bool(c.get("truncated", False))})
    return out


def wedge(x: float, y: float, yaw: float, hfov_deg: float, length: float) -> np.ndarray:
    h = math.radians(hfov_deg) / 2.0
    a = np.linspace(yaw - h, yaw + h, 9)
    pts = [(x, y)] + [(x + length * math.cos(t), y + length * math.sin(t)) for t in a]
    return np.asarray(pts)


def draw_trajectory(ax, ep: Episode, scale: float = 1.0, glyph_m: float = 0.32,
                    halo: bool = True) -> List[str]:
    """Path by tier, goal wedges and the start star. Returns the tiers drawn."""
    import matplotlib.patheffects as pe
    from matplotlib.patches import Polygon
    lw = 1.3 * scale
    effects = [pe.Stroke(linewidth=lw + 1.6 * scale, foreground="white"), pe.Normal()] \
        if halo else None
    used: List[str] = []
    for kind, pts in tier_runs(ep):
        _, _, color, style = TIER[kind]
        ax.plot(pts[:, 0], pts[:, 1], color=color, linestyle=style, linewidth=lw,
                solid_capstyle="round", dash_capstyle="butt", zorder=4, path_effects=effects)
        if kind not in used:
            used.append(kind)
    hfov = ep.hfov_deg()
    for g in goal_poses(ep):
        _, _, color, _ = TIER[g["type"]]
        poly = wedge(g["x"], g["y"], g["yaw"], hfov, glyph_m)
        ax.add_patch(Polygon(poly, closed=True, facecolor="white" if g["truncated"] else color,
                             edgecolor="black" if not g["truncated"] else color,
                             linewidth=0.45 * scale, zorder=5, joinstyle="round"))
        if g["type"] not in used:
            used.append(g["type"])
    x0, y0 = ep.frames_xy()[0]
    ax.plot([x0], [y0], marker="*", markersize=9 * scale, color="black",
            markeredgecolor="white", markeredgewidth=0.6 * scale, linestyle="none", zorder=6)
    return used


def tier_legend_handles(used: Sequence[str], scale: float = 1.0, include_start: bool = True,
                        include_goal: bool = True):
    from matplotlib.lines import Line2D
    handles = []
    for kind, label, color, style in TIERS:
        if kind in used:
            handles.append(Line2D([0], [0], color=color, linestyle=style, linewidth=1.3 * scale,
                                  label=label))
    if include_goal:
        handles.append(Line2D([0], [0], marker=(3, 0, -90), markersize=6 * scale,
                              markerfacecolor="#BBBBBB", markeredgecolor="black",
                              markeredgewidth=0.45 * scale, linestyle="none",
                              label="goal view (fill = tier)"))
    if include_start:
        handles.append(Line2D([0], [0], marker="*", markersize=8 * scale, color="black",
                              markeredgecolor="white", linestyle="none", label="start"))
    return handles


def class_legend_handles(scene: Scene, names: Sequence[str], n: int):
    from matplotlib.patches import Patch
    out = []
    for cid, _ in scene.top_classes(n):
        out.append(Patch(facecolor=class_rgb([cid])[0] / 255.0, edgecolor="#555555", linewidth=0.3,
                         label=tex(names[cid].replace("_", " "))))
    return out


# ----------------------------------------------------------------------------
# (d) real frame, network output, simulated range
# ----------------------------------------------------------------------------

def read_real_poses(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """(frame index (K,), camera_to_world (K, 4, 4)) of the cache's real_poses.txt."""
    idx, mats = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            tok = line.split()
            idx.append(int(tok[0]))
            mats.append([float(v) for v in tok[1:17]])
    return np.asarray(idx), np.asarray(mats).reshape(-1, 4, 4)


def nearest_real_frame(ep: Episode, cache_root: str, metres_per_rad: float
                       ) -> Dict[str, Any]:
    """The bank frame nearest to the start: min of xy distance + w * |yaw difference|."""
    path = os.path.join(cache_root, ep.scan, "real_poses.txt")
    idx, mats = read_real_poses(path)
    pos = mats[:, :3, 3]
    fwd = mats[:, :3, 2]                       # ScanNet camera: +z is the optical axis
    yaw = np.arctan2(fwd[:, 1], fwd[:, 0])
    pitch_down = -np.degrees(np.arcsin(np.clip(fwd[:, 2], -1.0, 1.0)))
    s = ep.result["start"]
    dxy = np.hypot(pos[:, 0] - s["x"], pos[:, 1] - s["y"])
    dyaw = np.abs(wrap_angle(yaw - s["yaw"]))
    score = dxy + metres_per_rad * dyaw
    k = int(np.argmin(score))
    return {"frame_index": int(idx[k]), "poses_file": path, "candidates": int(len(idx)),
            "rule": f"argmin over the poses file of |xy - start xy| + {metres_per_rad} m/rad "
                    f"* |yaw - start yaw|",
            "xy_distance_m": float(dxy[k]), "yaw_difference_deg": float(np.degrees(dyaw[k])),
            "camera_height_m": float(pos[k, 2]), "camera_pitch_down_deg": float(pitch_down[k]),
            "start": {key: s[key] for key in ("id", "x", "y", "z", "yaw")}}


def run_network(rgb: np.ndarray, checkpoint: str, device: str, scale: float, threads: int
                ) -> Tuple[np.ndarray, str, List[str]]:
    """alpha (C, H, W) float32 of the evidential SegFormer on one RGB frame.

    The same preprocessing as the evidence bank (benchmark.rellis_precompute.
    EvidentialSegmenter, scale 0.5, fp32, deterministic cuDNN). Falls back to
    the CPU when the GPU has no memory left; the device is reported.
    """
    import torch
    from benchmark.rellis_precompute import EvidentialSegmenter
    torch.set_num_threads(max(1, threads))
    devices = [device] + (["cpu"] if device != "cpu" else [])
    last_error = None
    for dev in devices:
        try:
            seg = EvidentialSegmenter(checkpoint, dev, False, scale)
            if seg.device.type == "cuda":
                seg.torch.backends.cudnn.benchmark = False
                seg.torch.backends.cudnn.deterministic = True
            alpha = seg.infer(rgb).float().cpu().numpy()
            return alpha, str(seg.device), list(seg.class_names)
        except RuntimeError as e:                 # torch.OutOfMemoryError is one
            last_error = e
            log(f"network on {dev} failed ({type(e).__name__}); trying the next device")
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    raise SystemExit(f"the network could not run: {last_error}")


def read_render_dump(path: str) -> Dict[str, Any]:
    """The file of helix_sim_benchmark render-check --dump (one or more poses)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:7] != b"HSIMRC1":
        raise SystemExit(f"{path}: not a render-check dump")
    w, h, n, _ = np.frombuffer(data, "<i4", 4, 8)
    hfov, vfov, pitch, rmin, rmax = np.frombuffer(data, "<f8", 5, 24)
    off = 64
    frames = []
    for _ in range(int(n)):
        pose = np.frombuffer(data, "<f8", 4, off)
        off += 32
        rng = np.frombuffer(data, "<f4", int(w * h), off).reshape(int(h), int(w))
        off += 4 * int(w * h)
        tri = np.frombuffer(data, "<i4", int(w * h), off).reshape(int(h), int(w))
        off += 4 * int(w * h)
        frames.append({"pose": pose.copy(), "range": rng.copy(), "triangle": tri.copy()})
    return {"width": int(w), "height": int(h), "hfov_deg": float(hfov), "vfov_deg": float(vfov),
            "pitch_deg": float(pitch), "range_min": float(rmin), "range_max": float(rmax),
            "frames": frames}


def simulated_range(ep: Episode, scannet_root: str, binary: str, workdir: str
                    ) -> Dict[str, Any]:
    s = ep.result["start"]
    cam = ep.result["protocol"]["camera"]
    dump = os.path.join(workdir, "start_view.rcd")
    cmd = [binary, "render-check", "--scan", ep.scan, "--scannet-root", scannet_root,
           "--poses", f"{s['x']},{s['y']},{s['z']},{math.degrees(s['yaw'])}",
           "--pitch-deg", str(cam["mount_pitch_deg"]), "--no-noise", "--dump", dump]
    log("render: " + " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ,
                                                                        OMP_NUM_THREADS="1"))
    if res.returncode != 0:
        raise SystemExit(f"render-check failed:\n{res.stdout}\n{res.stderr}")
    out = read_render_dump(dump)
    same = ((out["width"], out["height"]) == (cam["width"], cam["height"])
            and abs(out["hfov_deg"] - cam["hfov_deg"]) < 1e-9
            and abs(out["vfov_deg"] - cam["vfov_deg"]) < 1e-9
            and abs(out["range_max"] - cam["range_max"]) < 1e-9)
    if not same:
        raise SystemExit(f"the render-check camera differs from the protocol camera {cam}")
    out["command"] = cmd
    return out


def cmd_frame(args: argparse.Namespace) -> None:
    ep = Episode(args.episode)
    os.makedirs(args.out_dir, exist_ok=True)
    pick = nearest_real_frame(ep, args.cache_root, args.metres_per_rad)
    log(f"frame {pick['frame_index']} of {ep.scan}: {pick['xy_distance_m']:.3f} m and "
        f"{pick['yaw_difference_deg']:.1f} deg from start {pick['start']['id']}")
    from datasets.scannet_sens import SensReader
    sens = os.path.join(scene_dir(args.scannet_root, ep.scan), ep.scan + ".sens")
    reader = SensReader(sens)
    _, offsets = reader.scan_index()
    fr = reader.frame_at(pick["frame_index"], int(offsets[pick["frame_index"]]))
    rgb = reader.decode_color(fr)
    reader.close()
    alpha, device, names = run_network(rgb, args.checkpoint, args.device, args.scale, args.threads)
    if names != ep.class_names():
        raise SystemExit("the checkpoint's class names differ from the episode's class names")
    strength = alpha.sum(axis=0)
    vacuity = (alpha.shape[0] / strength).astype(np.float32)
    classes = alpha.argmax(axis=0).astype(np.uint8)
    rng = simulated_range(ep, args.scannet_root, args.binary, args.out_dir)
    frame0 = rng["frames"][0]["range"]
    valid = np.isfinite(frame0) & (frame0 >= rng["range_min"]) & (frame0 <= rng["range_max"])
    np.savez_compressed(os.path.join(args.out_dir, "frame.npz"), rgb=rgb, classes=classes,
                        vacuity=vacuity, sim_range=frame0, sim_valid=valid)
    ids, counts = np.unique(classes, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    meta = {"scan": ep.scan, "episode": os.path.abspath(args.episode), "sens": sens,
            "selection": pick, "checkpoint": os.path.abspath(args.checkpoint),
            "checkpoint_sha256": sha256_of(args.checkpoint), "device": device,
            "scale": args.scale, "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "num_classes": int(alpha.shape[0]),
            "class_share": [{"id": int(ids[i]), "name": names[ids[i]],
                             "share": float(counts[i] / classes.size)} for i in order],
            "vacuity_percentiles": {str(p): float(np.percentile(vacuity, p))
                                    for p in (5, 25, 50, 75, 95)},
            "sim_range": {"command": rng["command"], "width": rng["width"],
                          "height": rng["height"], "range_min": rng["range_min"],
                          "range_max": rng["range_max"], "valid_share": float(valid.mean())}}
    with open(os.path.join(args.out_dir, "frame.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"device {device}; wrote {args.out_dir}/frame.npz and frame.json")


# ----------------------------------------------------------------------------
# thumbnails
# ----------------------------------------------------------------------------

def frame_images(frame_dir: str, width: int) -> Dict[str, np.ndarray]:
    d = np.load(os.path.join(frame_dir, "frame.npz"))
    with open(os.path.join(frame_dir, "frame.json")) as f:
        meta = json.load(f)
    rgb = resize(d["rgb"], width, nearest=False)
    classes = resize(class_rgb(d["classes"]), width, nearest=True)
    vac = resize(colormap_rgb(d["vacuity"], VACUITY_CMAP, 0.0, 1.0), width, nearest=False)
    rng = d["sim_range"].astype(np.float64)
    valid = d["sim_valid"]
    lo, hi = meta["sim_range"]["range_min"], meta["sim_range"]["range_max"]
    rimg = colormap_rgb(np.where(valid, rng, hi), RANGE_CMAP, lo, hi)
    rimg[~valid] = 255                            # no return: white
    k = max(1, int(round(width / rimg.shape[1])))
    rimg = np.repeat(np.repeat(rimg, k, axis=0), k, axis=1)
    return {"rgb": rgb, "classes": classes, "vacuity": vac, "sim_range": rimg, "meta": meta}


def tikz_dash(style, line_width_pt: float) -> str:
    """A matplotlib line style as a TikZ dash pattern (matplotlib scales the
    dashes by the line width, so the pattern is given for that width)."""
    if style in ("-", "solid"):
        return "solid"
    _, seq = style
    parts = []
    for i, v in enumerate(seq):
        parts.append(("on " if i % 2 == 0 else "off ") + f"{v * line_width_pt:.2f}pt")
    return "dash pattern=" + " ".join(parts)


def colourbar_strip(cmap: str, width: int = 256, height: int = 12) -> np.ndarray:
    t = np.linspace(0.0, 1.0, width)
    row = colormap_rgb(t, cmap, 0.0, 1.0)
    return np.repeat(row[None, :, :], height, axis=0)


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------

def setup():
    plt = hrp.setup_matplotlib()
    plt.rcParams.update({"axes.spines.top": True, "axes.spines.right": True})
    return plt


def map_axes(ax, scene: Scene, layer: str) -> None:
    ax.imshow(scene.image(layer), extent=scene.extent, origin="upper",
              interpolation="nearest", zorder=1)
    ax.set_xlim(scene.extent[0], scene.extent[1])
    ax.set_ylim(scene.extent[2], scene.extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
        sp.set_color("#666666")


def scale_bar(ax, scene: Scene, metres: float = 1.0, scale: float = 1.0) -> None:
    x0, x1, y0, y1 = scene.extent
    pad = 0.04 * (x1 - x0)
    xs, ys = x1 - pad - metres, y0 + pad
    ax.plot([xs, xs + metres], [ys, ys], color="black", linewidth=1.6 * scale,
            solid_capstyle="butt", zorder=7)
    ax.text(xs + metres / 2.0, ys + 0.012 * (y1 - y0), f"{metres:g}\\,m", ha="center",
            va="bottom", zorder=7)


def coverage_axes(ax, curves: Sequence[Tuple[str, Episode]], scale: float = 1.0) -> List[list]:
    budget = float(curves[0][1].result["budget"]["path_length_m"])
    grid = np.linspace(0.0, budget, int(round(budget / 0.05)) + 1)
    rows = []
    for i, (label, ep) in enumerate(curves):
        if float(ep.result["budget"]["path_length_m"]) != budget:
            raise SystemExit(f"{ep.path}: another path budget")
        stem = ep.path[:-len(".json")]
        cs = hrp.episode_curve(stem + ".steps.jsonl", grid, "path")
        pol = ep.result.get("policy")
        policy = pol.get("name") if isinstance(pol, dict) else str(pol)
        color, style = hrp.method_style(policy, i)  # the colours of every other figure
        marker = METHOD_STYLE[i % len(METHOD_STYLE)][2]
        every = max(1, int(round(2.5 / 0.05)))
        ax.plot(grid, cs, color=color, linestyle=style, linewidth=1.1 * scale, marker=marker,
                markersize=3.0 * scale, markevery=(i * every // 4, every),
                markerfacecolor="white" if i else color, markeredgewidth=0.7 * scale,
                label=r"\textsc{Helix}" if label == "HELIX" else tex(label),
                zorder=3 + (len(curves) - i))
        rows += [[label, os.path.basename(ep.path), f"{x:.2f}", f"{y:.6f}"]
                 for x, y in zip(grid, cs)]
    ax.set_xlim(0.0, budget)
    ax.set_xticks(np.arange(0.0, budget + 1e-9, 5.0))
    ax.set_xlabel("path length [m]")
    ax.set_ylabel(r"coverage $C_s$")
    ax.grid(True, color="#DDDDDD", linewidth=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return rows


def parse_baselines(specs: Sequence[str]) -> List[Tuple[str, Episode]]:
    out = []
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"bad --baseline {spec!r}: expected LABEL=RESULT.json")
        label, path = spec.rsplit("=", 1)
        out.append((label, Episode(path)))
    return out


def check_same_episode(ep: Episode, others: Sequence[Tuple[str, Episode]]) -> None:
    for label, o in others:
        for key in ("scan", "start_index", "seed"):
            if o.result.get(key) != ep.result.get(key):
                raise SystemExit(f"{label}: {key} {o.result.get(key)} differs from the episode's "
                                 f"{ep.result.get(key)}")
        sem_a = (ep.result.get("semantic_model") or {}).get("model")
        sem_b = (o.result.get("semantic_model") or {}).get("model")
        if sem_a != sem_b:
            raise SystemExit(f"{label}: semantic model {sem_b} differs from {sem_a}")


def write_csv(path: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def teaser_legends(leg_ax, scene: Scene, used: Sequence[str], names: Sequence[str],
                   layer: str, n_classes: int, scale: float, tier_title: str,
                   class_title: str) -> None:
    leg1 = leg_ax.legend(handles=tier_legend_handles(used, scale=scale), loc="upper left",
                         bbox_to_anchor=(0.0, 1.0), frameon=False, handlelength=1.9,
                         borderaxespad=0.0, labelspacing=0.3, handletextpad=0.45,
                         title=tier_title, alignment="left")
    leg_ax.add_artist(leg1)
    if layer == "semantic":
        leg_ax.legend(handles=class_legend_handles(scene, names, n_classes), loc="lower left",
                      bbox_to_anchor=(0.0, 0.0), frameon=False, handlelength=1.0,
                      handleheight=0.9, borderaxespad=0.0, labelspacing=0.22,
                      handletextpad=0.45, title=class_title, alignment="left")
    else:
        import matplotlib as mpl
        cb_ax = leg_ax.inset_axes([0.0, 0.02, 0.85, 0.05])
        cb = leg_ax.figure.colorbar(
            mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=VACUITY_CMAP),
            cax=cb_ax, orientation="horizontal")
        cb.set_label(r"cell vacuity $\kappa$")
        cb.outline.set_linewidth(0.4)


def cmd_teaser(args: argparse.Namespace) -> None:
    ep = Episode(args.episode)
    baselines = parse_baselines(args.baseline)
    check_same_episode(ep, baselines)
    scene = Scene(args.scannet_root, args.cache_root, ep.scan, args.px_per_m,
                  args.ceiling_margin, args.map)
    names = ep.class_names()
    plt = setup()
    xr = scene.extent[1] - scene.extent[0]
    yr = scene.extent[3] - scene.extent[2]

    # ---- paper version: one column; (a) map + legends, (b) coverage below ----
    W = COLUMN_IN
    map_w = args.map_width
    map_h = map_w * yr / xr
    gap, left, bottom, top_pad, right_pad = 0.06, 0.40, 0.385, 0.20, 0.10
    curve_h = args.curve_height
    H = map_h + gap + curve_h
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, (H - map_h) / H, map_w / W, map_h / H])
    map_axes(ax, scene, args.layer)
    used = draw_trajectory(ax, ep)
    scale_bar(ax, scene)
    ax.text(0.025, 0.975, "(a)", transform=ax.transAxes, ha="left", va="top", zorder=8)
    leg_ax = fig.add_axes([(map_w + 0.07) / W, (H - map_h) / H, (W - map_w - 0.07) / W,
                           map_h / H])
    leg_ax.axis("off")
    teaser_legends(leg_ax, scene, used, names, args.layer, args.classes, 1.0,
                   r"goal tier", "map class")
    cax = fig.add_axes([left / W, bottom / H, (W - left - right_pad) / W,
                        (curve_h - bottom - top_pad) / H])
    rows = coverage_axes(cax, [("HELIX", ep)] + baselines)
    cax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=3,
               handlelength=2.2, borderaxespad=0.0, columnspacing=1.0, handletextpad=0.4)
    cax.text(0.015, 0.97, "(b)", transform=cax.transAxes, ha="left", va="top")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pdf)), exist_ok=True)
    save_pdf(fig, args.out_pdf)
    if args.preview_png:
        fig.savefig(args.preview_png, dpi=300)
    log(f"wrote {args.out_pdf} ({W:.2f} x {H:.2f} in)")
    plt.close(fig)
    if args.data_csv:
        write_csv(args.data_csv, ["method", "episode", "path_length_m", "c_s"], rows)

    # ---- README version: panel (a) only, wide, text and lines scaled by k ----
    if args.out_png:
        k = args.png_scale
        plt.rcParams.update({"font.size": FONT_PT * k, "legend.fontsize": FONT_PT * k,
                             "legend.title_fontsize": FONT_PT * k})
        W2 = 8.0
        map_w2 = args.png_map_width
        map_h2 = map_w2 * yr / xr
        fig = plt.figure(figsize=(W2, map_h2))
        ax = fig.add_axes([0.0, 0.0, map_w2 / W2, 1.0])
        map_axes(ax, scene, args.layer)
        used = draw_trajectory(ax, ep, scale=k, glyph_m=0.30)
        scale_bar(ax, scene, scale=k)
        leg_ax = fig.add_axes([(map_w2 + 0.25) / W2, 0.04, (W2 - map_w2 - 0.25) / W2, 0.92])
        leg_ax.axis("off")
        teaser_legends(leg_ax, scene, used, names, args.layer, args.classes, k,
                       "goal tier of the path", "evidential map: most likely class")
        os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
        fig.savefig(args.out_png, dpi=args.png_width / W2)
        plt.close(fig)
        for extra in args.png_copy or []:
            os.makedirs(os.path.dirname(os.path.abspath(extra)), exist_ok=True)
            with open(args.out_png, "rb") as src, open(extra, "wb") as dst:
                dst.write(src.read())
        log(f"wrote {args.out_png}" + "".join(f", {p}" for p in args.png_copy or []))


def cmd_topdown(args: argparse.Namespace) -> None:
    ep = Episode(args.episode) if args.episode else None
    scan = args.scan or (ep.scan if ep else None)
    if not scan:
        raise SystemExit("--scan or --episode is required")
    layer = args.layer if args.map else "mesh"
    scene = Scene(args.scannet_root, args.cache_root, scan, args.px_per_m, args.ceiling_margin,
                  args.map)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"{scan}_{layer}")
    save_png(scene.image(layer), stem + ".png")
    png = stem + ".png"
    plt = setup()
    xr = scene.extent[1] - scene.extent[0]
    yr = scene.extent[3] - scene.extent[2]
    fig = plt.figure(figsize=(COLUMN_IN, COLUMN_IN * yr / xr + (0.35 if layer == "vacuity" else 0)))
    ax = fig.add_axes([0.0, 0.1 if layer == "vacuity" else 0.0, 1.0,
                       0.9 if layer == "vacuity" else 1.0])
    map_axes(ax, scene, layer)
    if ep is not None:
        draw_trajectory(ax, ep)
        stem += "_traj"
    scale_bar(ax, scene)
    if layer == "vacuity":
        import matplotlib as mpl
        cax = fig.add_axes([0.25, 0.045, 0.5, 0.025])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1),
                                                cmap=VACUITY_CMAP), cax=cax,
                          orientation="horizontal")
        cb.set_label(r"cell vacuity $\kappa$")
        cb.outline.set_linewidth(0.4)
    save_pdf(fig, stem + ".pdf")
    plt.close(fig)
    log(f"wrote {png} and {stem}.pdf")


def cmd_overview(args: argparse.Namespace) -> None:
    ep = Episode(args.episode)
    os.makedirs(args.out_dir, exist_ok=True)
    fr = frame_images(args.frame_dir, args.thumb_width)
    for key in ("rgb", "classes", "vacuity", "sim_range"):
        save_png(fr[key], os.path.join(args.out_dir, f"overview_{key}.png"))
    save_png(colourbar_strip(VACUITY_CMAP), os.path.join(args.out_dir, "overview_vacuity_bar.png"))
    scene = Scene(args.scannet_root, args.cache_root, ep.scan, args.px_per_m,
                  args.ceiling_margin, args.map)
    for layer in ("semantic", "vacuity"):
        img = scene.image(layer)
        save_png(resize(img, args.thumb_width, nearest=False),
                 os.path.join(args.out_dir, f"overview_map_{layer}.png"))
    # ranked goals: the executed goals of the episode by tier, over the muted mesh
    plt = setup()
    xr = scene.extent[1] - scene.extent[0]
    yr = scene.extent[3] - scene.extent[2]
    size = args.goals_width_in
    fig = plt.figure(figsize=(size, size * yr / xr))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(flatten(muted(scene.mesh))[scene.box[0]:scene.box[1], scene.box[2]:scene.box[3]],
              extent=scene.extent, origin="upper", interpolation="nearest")
    ax.set_xlim(scene.extent[0], scene.extent[1])
    ax.set_ylim(scene.extent[2], scene.extent[3])
    ax.set_aspect("equal")
    ax.axis("off")
    used = draw_trajectory(ax, ep, scale=0.7, glyph_m=0.38, halo=True)
    save_pdf(fig, os.path.join(args.out_dir, "overview_goals.pdf"))
    plt.close(fig)
    # TikZ legend snippet: the classes of the frame and of the map, the tiers drawn
    names = ep.class_names()
    frame_ids = [c["id"] for c in fr["meta"]["class_share"]
                 if c["share"] >= args.min_class_share][:args.classes]
    map_ids = [cid for cid, _ in scene.top_classes(args.classes)]
    ids = []
    for cid in frame_ids + map_ids:
        if cid not in ids:
            ids.append(cid)
    lines = ["% generated by the figure script (overview step) from the episode files; do not edit",
             f"% classes: the {args.classes} largest of the frame (share >= "
             f"{args.min_class_share}) and of the map, SUN RGB-D 37 palette"]
    for cid in ids:
        r, g, b = (int(v) for v in class_rgb([cid])[0])
        lines.append(f"\\definecolor{{sunc{cid}}}{{RGB}}{{{r},{g},{b}}}")
    for kind, label, color, _ in TIERS:
        lines.append(f"\\definecolor{{tier{kind.replace('_', '')}}}{{HTML}}{{{color[1:]}}}")
    items = [f"\\ovclass{{sunc{cid}}}{{{names[cid].replace('_', ' ')}}}" for cid in ids]
    lines.append("\\newcommand{\\ovclasslegend}{" + "\\ ".join(items) + "}")
    tiers = [f"\\ovtier{{tier{k.replace('_', '')}}}{{{tikz_dash(TIER[k][3], 1.1)}}}"
             f"{{{TIER[k][1]}}}" for k, *_ in TIERS if k in used]
    lines.append("\\newcommand{\\ovtierlegend}{" + "\\\\".join(tiers) + "}")
    with open(os.path.join(args.out_dir, "overview_legend.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # Provenance without absolute paths (this file may sit next to a manuscript).
    selection = dict(fr["meta"]["selection"])
    selection["poses_file"] = os.path.basename(selection["poses_file"])
    meta = {"scan": ep.scan, "episode": os.path.basename(args.episode),
            "episode_sha256": sha256_of(args.episode), "map": os.path.basename(args.map),
            "map_sha256": sha256_of(args.map), "frame": selection,
            "network_device": fr["meta"]["device"],
            "checkpoint_sha256": fr["meta"]["checkpoint_sha256"],
            "classes_in_legend": [names[c] for c in ids], "tiers_drawn": used,
            "mesh": scene.mesh_stats, "ceiling_margin_m": args.ceiling_margin,
            "px_per_m": scene.view.px_per_m, "thumb_width_px": args.thumb_width}
    with open(os.path.join(args.out_dir, "overview_sources.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"wrote the overview thumbnails to {args.out_dir}")


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, episode_required=True):
        p.add_argument("--episode", required=episode_required,
                       help="result .json of a helix_sim_benchmark run")
        p.add_argument("--scannet-root", default=DEFAULT_SCANNET)
        p.add_argument("--cache-root", default=DEFAULT_CACHE)
        p.add_argument("--px-per-m", type=float, default=200.0,
                       help="render resolution (rounded to whole pixels per map cell)")
        p.add_argument("--ceiling-margin", type=float, default=0.3,
                       help="faces and cells above z_flight + this [m] are dropped")

    t = sub.add_parser("topdown", help="(a)-(c): mesh, map and trajectory from above")
    common(t, episode_required=False)
    t.add_argument("--scan", default=None)
    t.add_argument("--map", default=None, help="map CSV of --dump-map")
    t.add_argument("--layer", choices=("semantic", "vacuity"), default="semantic")
    t.add_argument("--out-dir", required=True)
    t.set_defaults(func=cmd_topdown)

    f = sub.add_parser("frame", help="(d): real frame, network classes and vacuity, sim range")
    common(f)
    f.add_argument("--out-dir", required=True)
    f.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--scale", type=float, default=0.5, help="inference scale (the bank's)")
    f.add_argument("--threads", type=int, default=4, help="CPU threads of torch")
    f.add_argument("--metres-per-rad", type=float, default=0.5,
                   help="weight of the yaw difference in the frame choice")
    f.add_argument("--binary", default=DEFAULT_BINARY, help="helix_sim_benchmark")
    f.set_defaults(func=cmd_frame)

    s = sub.add_parser("teaser", help="paper teaser and README image")
    common(s)
    s.add_argument("--map", required=True)
    s.add_argument("--baseline", action="append", default=[],
                   help="LABEL=RESULT.json of a baseline on the same scan, start and seed")
    s.add_argument("--layer", choices=("semantic", "vacuity"), default="semantic")
    s.add_argument("--classes", type=int, default=6, help="classes in the map legend")
    s.add_argument("--map-width", type=float, default=2.0, help="width of panel (a) [in]")
    s.add_argument("--curve-height", type=float, default=1.2, help="height of panel (b) [in]")
    s.add_argument("--out-pdf", required=True)
    s.add_argument("--data-csv", default=None, help="also write the C_s curves of (b)")
    s.add_argument("--preview-png", default=None, help="also write a 300 dpi PNG of the PDF")
    s.add_argument("--out-png", default=None, help="wide PNG of panel (a)")
    s.add_argument("--png-copy", action="append", default=[], help="more copies of the PNG")
    s.add_argument("--png-width", type=int, default=1600)
    s.add_argument("--png-scale", type=float, default=1.75, help="text and line scale of the PNG")
    s.add_argument("--png-map-width", type=float, default=4.7, help="map width of the PNG [in]")
    s.set_defaults(func=cmd_teaser)

    o = sub.add_parser("overview", help="thumbnails of the overview figure")
    common(o)
    o.add_argument("--map", required=True)
    o.add_argument("--frame-dir", required=True, help="--out-dir of the frame subcommand")
    o.add_argument("--out-dir", required=True)
    o.add_argument("--thumb-width", type=int, default=420)
    o.add_argument("--goals-width-in", type=float, default=1.1)
    o.add_argument("--classes", type=int, default=5)
    o.add_argument("--min-class-share", type=float, default=0.02)
    o.set_defaults(func=cmd_overview)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
