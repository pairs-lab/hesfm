#!/usr/bin/env python3
"""
Real-evidence bank for the offline HELIX exploration benchmark.

The benchmark simulator renders views at arbitrary poses from the ScanNet
``<scan>_vh_clean_2.ply`` meshes.  To keep the semantic input honest, a rendered
pixel does not get a hand-made label: it takes the Dirichlet evidence that the
REAL network produced on a REAL colour frame that saw the same surface point.
This script builds that lookup table, one file per scan.

Two bank formats exist (``--format``, default 2):

  version 1  the round-1 SECTOR bank: one real look per 45 deg azimuth sector
             (the nearest one), at most 8 per vertex, from every 10th frame.
  version 2  the round-2 MULTI-LOOK bank: up to K = 16 real looks per vertex,
             chosen from ALL frames by farthest-point sampling in view space,
             so that a second simulated look at a surface can return other
             evidence than the first.

Both versions share the first steps.  Per scan:
  1. read the mesh vertices and move them into the axis-aligned (gravity-up)
     world frame with the ``axisAlignment`` 4x4 of ``<scan>.txt``;
  2. for every ``--frame-step``-th colour frame of ``<scan>.sens`` with a valid
     pose: project all vertices with the frame's ``camera_to_world`` and the
     .sens intrinsics, keep a vertex only if it lands inside the colour image
     AND inside the depth image AND agrees with the real depth map there
     (valid depth, ``|z_vertex - z_depth| < --depth-tol``).  Such a (vertex,
     frame) pair is a LOOK: its view direction is the unit vector camera centre
     -> vertex and its range is the camera-to-vertex distance;
  3. run the evidential SegFormer on the frame (same preprocessing as
     ``scannet_precompute.py``: its ``EvidentialSegmenter`` is reused by
     import) and read alpha (C = 37) at the vertex's colour pixel;
  4. write ``<scan>.bank`` and ``<scan>.bank.json`` atomically.

VERSION 1: SLOT POLICY
----------------------
The viewing direction (camera centre -> vertex, axis-aligned frame) is binned
by its azimuth ``atan2(dy, dx)`` in the world xy-plane into K = 8 sectors of
45 deg (sector s covers ``[45 s, 45 (s + 1))`` deg, azimuth taken in
``[0, 360)``).  Within a sector the view with the smallest camera-to-vertex
range wins; on an exact tie the earlier frame stays.  At the end the filled
sectors are compacted to the front in ascending sector order.

VERSION 2: LOOK SELECTION
-------------------------
View distance between two looks a, b at one vertex (``view_distance``):

    d(a, b) = angle between the unit view directions [deg]
              + 45 * abs(log2(range_a / range_b))

so one octave of range counts like 45 deg of direction; a range below 1 mm
counts as 1 mm.  Per vertex the looks are ordered by greedy farthest-point
sampling (``fps_order``): the first is the look with the smallest range (ties:
the earlier frame); every next one is the look whose distance to the nearest
already chosen look is largest (ties: the earlier frame).  The first K looks
of that order are stored, in that order; a vertex with at most K looks keeps
them all.  The build makes two passes so that memory stays bounded:

  pass 1  no network: collect the (vertex, frame) pairs of every look, compute
          direction and range from the vertex and the camera centre, select;
  pass 2  run the network once per frame that owns a selected look and store
          alpha of the selected (vertex, frame) pairs.  A frame whose colour
          image cannot be decoded loses its looks; the other looks of those
          vertices move up (order kept) and the frame is counted under
          ``frames_skipped["bad-color"]``.

BANK FILE (little-endian)
-------------------------
    bytes 0-3 : magic "HXBK"
    uint32    : version, 1 or 2
    uint32    : N, the vertex count, in the vertex order of <scan>_vh_clean_2.ply
    uint32    : C, classes (37, SUN RGB-D 37)
    uint32    : K, look slots per vertex (version 1: 8; version 2: 1..64,
                16 by default)
    uint32    : T = 4, top classes kept per look
    uint8   count[N]        filled look slots of the vertex (0..K)
    int8    dir[N*K*3]      unit vector camera centre -> vertex, axis-aligned
                            world frame, times 127, rounded
    uint16  range_mm[N*K]   camera-to-vertex distance in mm, clamped to 65535
                            (version 2: also at least 1)
    uint8   cls[N*K*T]      class ids of the T largest alpha values of the
                            look, descending by alpha (ties: lower id first)
    float32 alpha[N*K*T]    those alpha values
    float32 resid[N*K]      the sum of alpha over the other C-T classes
    uint32  frame[N*K]      VERSION 2 ONLY: index of the colour frame in
                            <scan>.sens that the look comes from (provenance)
Filled slots come first (slots 0..count-1); unused slots are all zero.  The
Dirichlet strength of a stored look is ``S = sum(alpha[slot]) + resid[slot]``
and its vacuity is ``C / S``.  File size: ``24 + N (1 + 29 K)`` bytes for
version 1 (= 24 + 233 N) and ``24 + N (1 + 33 K)`` for version 2
(= 24 + 529 N at K = 16), with T = 4.

``<scan>.bank.json`` carries: scan, version, checkpoint_sha256, frame_step,
frames_used, N, C, K, T, frac_vertices_with_view, mean_views_per_vertex (mean
of ``count`` over ALL N vertices), world_frame = "axis_aligned", plus
provenance extras (bank_sha256, bank_bytes, frames_selected, frames_skipped,
scale, fp16, ...).  Version 2 adds: view_metric, selection, looks_per_vertex
and real_looks_per_vertex (mean, median, p10, p90, max over the vertices with
at least one look: stored looks, and all real looks before the selection),
looks_stored, looks_total, frames_with_looks and device.  There frames_used
counts the frames whose network output is stored in at least one look.

The build is deterministic on one machine and device: inference runs with
deterministic cuDNN and the selection uses only element-wise float64
arithmetic, so rebuilding a scan reproduces the file bit for bit.  A CPU build
and a GPU build differ in the last bits of alpha.

DEVICE
------
``--device auto`` (the default) asks nvidia-smi for the free memory of GPU 0
and uses ``cuda:0`` when at least ``--min-free-gb`` (3) are free, otherwise the
CPU (with ``--cpu-threads`` threads); the choice is printed and written to the
version-2 JSON.  ``--device cuda:0`` or ``--device cpu`` force one.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  # multi-look banks (version 2) of some scans, into ~/hesfm_runs/helix_sim/bank2:
  $PY scripts/benchmark/helix_sim_bank.py --checkpoint <ckpt>/last.pth \
      --scenes scene0019_00 scene0426_00
  # the round-1 sector bank (version 1), into ~/hesfm_runs/helix_sim/bank:
  $PY scripts/benchmark/helix_sim_bank.py --format 1 --checkpoint <ckpt>/last.pth \
      --scenes scene0019_00
  # sanity statistics of existing banks, either version (no GPU, no checkpoint):
  $PY scripts/benchmark/helix_sim_bank.py --check --scenes scene0019_00
  $PY scripts/benchmark/helix_sim_bank.py --check --format 1 --scenes scene0019_00

An existing bank is never rebuilt without ``--force``, and a bank of the other
format is never overwritten at all: each format has its own directory.

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import scannet_precompute as sp             # noqa: E402

MAGIC = b"HXBK"
VERSION = 1                                                # the sector bank
VERSION_MULTI_LOOK = 2                                     # the multi-look bank
VERSIONS = (VERSION, VERSION_MULTI_LOOK)
K_SLOTS = 8                                                # version 1: sectors
K_LOOKS = 16                                               # version 2: default looks
K_LOOKS_MAX = 64                                           # version 2: reader limit
T_TOP = 4
HEADER = struct.Struct("<4s5I")                            # 24 bytes
WORLD_FRAME = "axis_aligned"

# View space of the multi-look bank: one octave of range counts like this
# many degrees of direction; a range below VIEW_MIN_RANGE_M counts as that.
VIEW_RANGE_WEIGHT_DEG = 45.0
VIEW_MIN_RANGE_M = 1e-3
VIEW_METRIC = "angle_deg(dir_a, dir_b) + 45 * abs(log2(range_a / range_b))"
SELECTION = ("greedy farthest-point sampling in view space, starting from the "
             "look with the smallest range; ties: the earlier frame")
# Looks handled at once by the selection (bounds its working memory).
FPS_BATCH_LOOKS = 1 << 20

_RUNS_DIR = os.path.join(os.path.expanduser("~"), "hesfm_runs", "helix_sim")
DEFAULT_BANK_DIR = os.environ.get("HELIX_SIM_BANK") or os.path.join(
    _RUNS_DIR, "bank")


def default_bank_dir(version: int) -> str:
    """$HELIX_SIM_BANK when set, else one directory per format."""
    if os.environ.get("HELIX_SIM_BANK"):
        return os.environ["HELIX_SIM_BANK"]
    return os.path.join(_RUNS_DIR, "bank" if version == VERSION else "bank2")


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
              "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
              "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
              "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


# ---------------------------------------------------------------------------
# mesh
# ---------------------------------------------------------------------------

def read_ply_vertices(path: str) -> np.ndarray:
    """Vertex table of a binary little-endian PLY as a structured array.

    Only the vertex element is read (it comes first in every ScanNet mesh);
    faces are not needed, the bank is indexed by vertex.
    """
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        fmt = None
        n_vertex = None
        fields: List[Tuple[str, str]] = []
        element = None
        first_element = None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: PLY header has no end_header")
            tok = line.decode("ascii", "replace").split()
            if not tok or tok[0] == "comment":
                continue
            if tok[0] == "end_header":
                break
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                element = tok[1]
                if first_element is None:
                    first_element = element
                if element == "vertex":
                    n_vertex = int(tok[2])
            elif tok[0] == "property" and element == "vertex":
                if tok[1] == "list":
                    raise ValueError(f"{path}: list property in the vertex element")
                if tok[1] not in _PLY_TYPES:
                    raise ValueError(f"{path}: unknown PLY type {tok[1]!r}")
                fields.append((tok[2], _PLY_TYPES[tok[1]]))
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: PLY format {fmt!r}, expected "
                             f"binary_little_endian")
        if n_vertex is None or first_element != "vertex":
            raise ValueError(f"{path}: the vertex element is missing or not first")
        dtype = np.dtype(fields)
        buf = f.read(n_vertex * dtype.itemsize)
    if len(buf) != n_vertex * dtype.itemsize:
        raise ValueError(f"{path}: vertex block truncated")
    return np.frombuffer(buf, dtype=dtype, count=n_vertex)


def vertex_xyz(table: np.ndarray) -> np.ndarray:
    """(N, 3) float64 xyz of a :func:`read_ply_vertices` table."""
    return np.stack([table["x"], table["y"], table["z"]], axis=1).astype(np.float64)


def transform_points(t: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N, 3) points."""
    t = np.asarray(t, dtype=np.float64)
    return xyz @ t[:3, :3].T + t[:3, 3]


# ---------------------------------------------------------------------------
# geometry: projection + depth-consistency filter, viewing direction, sector
# ---------------------------------------------------------------------------

def project_vertices(xyz_world: np.ndarray, cam_to_world: np.ndarray,
                     k_color: np.ndarray, k_depth: np.ndarray,
                     depth_m: np.ndarray, color_wh: Tuple[int, int],
                     depth_tol: float = 0.05
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices a real frame actually observed.

    ``xyz_world`` (N, 3) and ``cam_to_world`` (4x4, rigid) share one world
    frame.  A vertex is kept only if it is in front of the camera, rounds to a
    pixel inside the colour image (``color_wh`` = (width, height)) and inside
    the depth image, the depth there is valid (finite, > 0), and
    ``|z_vertex - z_depth| < depth_tol``.  The released ScanNet depth is
    registered to the colour camera, so both images share the camera frame and
    differ only by their intrinsics (see ``scannet_precompute.py``).

    Returns ``(idx, u, v)``: indices into ``xyz_world`` and the integer colour
    pixel of each kept vertex.
    """
    world_to_cam = np.linalg.inv(np.asarray(cam_to_world, dtype=np.float64))
    xyz_cam = transform_points(world_to_cam, np.asarray(xyz_world, np.float64))
    w, h = int(color_wh[0]), int(color_wh[1])
    hd, wd = depth_m.shape
    u, v, ok = sp.project_to_color(xyz_cam, k_color, None, w, h)
    ud, vd, ok_d = sp.project_to_color(xyz_cam, k_depth, None, wd, hd)
    z_depth = depth_m[vd, ud].astype(np.float64)
    z = xyz_cam[:, 2]
    ok &= ok_d & np.isfinite(z_depth) & (z_depth > 0.0)
    ok &= np.abs(z - z_depth) < float(depth_tol)
    idx = np.nonzero(ok)[0]
    return idx, u[idx], v[idx]


def view_dirs(xyz_world: np.ndarray, cam_center: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray]:
    """Unit vectors camera centre -> vertex and their lengths (metres)."""
    d = np.asarray(xyz_world, np.float64) - np.asarray(cam_center, np.float64)
    rng = np.linalg.norm(d, axis=1)
    return d / np.maximum(rng, 1e-12)[:, None], rng


def sector_of(dirs: np.ndarray, k: int = K_SLOTS) -> np.ndarray:
    """Azimuth sector (0..k-1) of viewing directions in the world xy-plane."""
    az = np.arctan2(dirs[:, 1], dirs[:, 0])
    az = np.where(az < 0.0, az + 2.0 * np.pi, az)
    s = np.floor(az / (2.0 * np.pi / k)).astype(np.int64)
    return np.clip(s, 0, k - 1)


def top_t(alpha: np.ndarray, t: int = T_TOP
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(M, C) alpha -> the T largest per row and the sum of the rest.

    Returns ``(cls (M,T) uint8, top (M,T) float32, resid (M,) float32)``, the
    classes in descending alpha order; equal alphas keep the lower class id
    first (np.argmax returns the first maximum), so the result is deterministic.
    """
    a = np.array(alpha, dtype=np.float32, copy=True)
    m, c = a.shape
    if not 0 < t <= c:
        raise ValueError(f"T={t} outside 1..C={c}")
    rows = np.arange(m)
    cls = np.zeros((m, t), dtype=np.uint8)
    top = np.zeros((m, t), dtype=np.float32)
    for j in range(t):
        i = a.argmax(axis=1)
        cls[:, j] = i
        top[:, j] = a[rows, i]
        a[rows, i] = -np.inf
    resid = np.where(np.isneginf(a), 0.0, a).sum(axis=1, dtype=np.float64)
    return cls, top, resid.astype(np.float32)


# ---------------------------------------------------------------------------
# view space (version 2): distance between two looks, farthest-point order
# ---------------------------------------------------------------------------

def _angle_deg(dot: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))


def _log2_range(rng: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(np.asarray(rng, np.float64), VIEW_MIN_RANGE_M))


def view_distance(dir_a: np.ndarray, rng_a: np.ndarray, dir_b: np.ndarray,
                  rng_b: np.ndarray) -> np.ndarray:
    """View distance between looks at one surface point (broadcasting).

    ``d = angle(dir_a, dir_b) [deg] + 45 * |log2(rng_a / rng_b)|`` for unit
    view directions ``(..., 3)`` and ranges in metres.  The simulator's lookup
    (EvidenceBank::lookup in src/tools/helix_sim/bank.cpp) uses the same
    formula.
    """
    a = np.asarray(dir_a, np.float64)
    b = np.asarray(dir_b, np.float64)
    dot = a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
    return _angle_deg(dot) + VIEW_RANGE_WEIGHT_DEG * np.abs(
        _log2_range(rng_a) - _log2_range(rng_b))


def fps_order_batch(dirs: np.ndarray, rng: np.ndarray, count: np.ndarray,
                    k: int) -> np.ndarray:
    """Greedy farthest-point order of the looks of many vertices at once.

    ``dirs`` (B, M, 3) unit view directions, ``rng`` (B, M) ranges in metres,
    ``count`` (B,) the number of real looks of each row: its first ``count``
    entries, in ascending frame order; the rest is padding.  Returns (B, k)
    int32 look indices in selection order, -1 where a row has fewer looks.

    Rule (the same for every row): the first look has the smallest range; each
    next one has the largest distance (:func:`view_distance`) to its nearest
    already chosen look.  Every tie goes to the lowest index, i.e. the earlier
    frame.  Only element-wise float64 operations are used, so the result of a
    row does not depend on what else is in the batch.
    """
    rng = np.asarray(rng, np.float64)
    count = np.asarray(count, np.int64)
    b, m = rng.shape
    out = np.full((b, int(k)), -1, dtype=np.int32)
    steps = min(int(k), m)
    if b == 0 or steps == 0:
        return out
    rows = np.arange(b)
    valid = np.arange(m)[None, :] < count[:, None]
    dx = np.asarray(dirs[..., 0], np.float64)
    dy = np.asarray(dirs[..., 1], np.float64)
    dz = np.asarray(dirs[..., 2], np.float64)
    lr = _log2_range(rng)
    # Distance to the nearest chosen look; -inf marks padding and chosen looks.
    nearest = np.where(valid, np.inf, -np.inf)
    cur = np.where(valid, rng, np.inf).argmin(axis=1)
    for j in range(steps):
        active = count > j
        out[active, j] = cur[active]
        if j + 1 == steps:
            break
        nearest[rows, cur] = -np.inf
        dot = (dx * dx[rows, cur][:, None] + dy * dy[rows, cur][:, None]
               + dz * dz[rows, cur][:, None])
        d = _angle_deg(dot) + VIEW_RANGE_WEIGHT_DEG * np.abs(
            lr - lr[rows, cur][:, None])
        np.minimum(nearest, d, out=nearest)
        cur = nearest.argmax(axis=1)
    return out


def fps_order(dirs: np.ndarray, rng: np.ndarray, k: int) -> np.ndarray:
    """Farthest-point order of ONE vertex's looks: up to ``k`` look indices.

    ``dirs`` (M, 3), ``rng`` (M,), the looks in ascending frame order.  See
    :func:`fps_order_batch` for the rule.
    """
    rng = np.asarray(rng, np.float64).reshape(-1)
    m = rng.shape[0]
    order = fps_order_batch(np.asarray(dirs, np.float64).reshape(1, m, 3),
                            rng[None, :], np.array([m]), k)[0]
    return order[order >= 0]


# ---------------------------------------------------------------------------
# accumulator (sector layout) -> compacted bank arrays
# ---------------------------------------------------------------------------

class BankAccumulator:
    """Per-vertex, per-sector nearest view."""

    def __init__(self, n: int, c: int, k: int = K_SLOTS, t: int = T_TOP):
        self.n, self.c, self.k, self.t = int(n), int(c), int(k), int(t)
        self.best = np.full((self.n, self.k), np.inf, dtype=np.float64)
        self.dir = np.zeros((self.n, self.k, 3), dtype=np.int8)
        self.cls = np.zeros((self.n, self.k, self.t), dtype=np.uint8)
        self.alpha = np.zeros((self.n, self.k, self.t), dtype=np.float32)
        self.resid = np.zeros((self.n, self.k), dtype=np.float32)

    def update(self, idx: np.ndarray, dirs: np.ndarray, rng: np.ndarray,
               alpha: np.ndarray) -> int:
        """Offer one frame's views; returns how many slots it took.

        ``idx`` (M,) vertex ids, unique within the call; ``dirs`` (M, 3) unit
        viewing directions; ``rng`` (M,) ranges in metres; ``alpha`` (M, C).
        """
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return 0
        if alpha.shape != (idx.size, self.c):
            raise ValueError(f"alpha shape {alpha.shape}, expected "
                             f"({idx.size}, {self.c})")
        sec = sector_of(dirs, self.k)
        rng = np.asarray(rng, dtype=np.float64)
        win = rng < self.best[idx, sec]
        if not win.any():
            return 0
        vi, si = idx[win], sec[win]
        cls, top, resid = top_t(alpha[win], self.t)
        self.best[vi, si] = rng[win]
        self.dir[vi, si] = np.clip(
            np.rint(np.asarray(dirs, np.float64)[win] * 127.0), -127, 127)
        self.cls[vi, si] = cls
        self.alpha[vi, si] = top
        self.resid[vi, si] = resid
        return int(win.sum())

    def finalize(self) -> Dict[str, np.ndarray]:
        """Compact the filled sectors to the front; unused slots stay zero."""
        filled = np.isfinite(self.best)
        count = filled.sum(axis=1).astype(np.uint8)
        order = np.argsort(~filled, axis=1, kind="stable")      # filled first
        rng_mm = np.where(filled, np.minimum(np.rint(self.best * 1000.0), 65535.0),
                          0.0).astype(np.uint16)
        o3 = order[:, :, None]
        return {
            "count": count,
            "dir": np.take_along_axis(self.dir, o3, axis=1),
            "range_mm": np.take_along_axis(rng_mm, order, axis=1),
            "cls": np.take_along_axis(self.cls, o3, axis=1),
            "alpha": np.take_along_axis(self.alpha, o3, axis=1),
            "resid": np.take_along_axis(self.resid, order, axis=1),
        }


# ---------------------------------------------------------------------------
# version 2: look collector (pass 1) -> selection -> stored looks (pass 2)
# ---------------------------------------------------------------------------

class LookSelection:
    """The looks a version-2 bank stores, and their evidence once pass 2 ran.

    ``frame``, ``dir`` and ``range_mm`` are final after the selection; ``cls``,
    ``alpha`` and ``resid`` are filled by :meth:`store`, one frame at a time.
    """

    def __init__(self, n: int, c: int, k: int, t: int = T_TOP):
        self.n, self.c, self.k, self.t = int(n), int(c), int(k), int(t)
        self.count = np.zeros(self.n, dtype=np.uint8)        # selected looks
        self.real_count = np.zeros(self.n, dtype=np.int64)   # all real looks
        self.frame = np.zeros((self.n, self.k), dtype=np.uint32)
        self.dir = np.zeros((self.n, self.k, 3), dtype=np.int8)
        self.range_mm = np.zeros((self.n, self.k), dtype=np.uint16)
        self.cls = np.zeros((self.n, self.k, self.t), dtype=np.uint8)
        self.alpha = np.zeros((self.n, self.k, self.t), dtype=np.float32)
        self.resid = np.zeros((self.n, self.k), dtype=np.float32)
        self.stored = np.zeros((self.n, self.k), dtype=bool)

    def selected(self) -> np.ndarray:
        """(N, K) bool: the slots that hold a selected look."""
        return np.arange(self.k)[None, :] < self.count[:, None]

    def frame_groups(self) -> List[Tuple[int, np.ndarray, np.ndarray]]:
        """``(frame, vertices, slots)`` per frame that owns a selected look.

        Frames ascend; within a frame the vertices ascend (a frame holds at
        most one look of a vertex).
        """
        vv, ss = np.nonzero(self.selected())
        if vv.size == 0:
            return []
        ff = self.frame[vv, ss]
        order = np.argsort(ff, kind="stable")
        vv, ss, ff = vv[order], ss[order], ff[order]
        starts = np.nonzero(np.r_[True, ff[1:] != ff[:-1]])[0]
        ends = np.r_[starts[1:], ff.size]
        return [(int(ff[a]), vv[a:b], ss[a:b]) for a, b in zip(starts, ends)]

    def store(self, vertices: np.ndarray, slots: np.ndarray,
              alpha: np.ndarray) -> None:
        """Keep the network output of one frame for its selected looks."""
        vertices = np.asarray(vertices, dtype=np.int64)
        slots = np.asarray(slots, dtype=np.int64)
        if alpha.shape != (vertices.size, self.c):
            raise ValueError(f"alpha shape {alpha.shape}, expected "
                             f"({vertices.size}, {self.c})")
        cls, top, resid = top_t(alpha, self.t)
        self.cls[vertices, slots] = cls
        self.alpha[vertices, slots] = top
        self.resid[vertices, slots] = resid
        self.stored[vertices, slots] = True

    def finalize(self) -> Dict[str, np.ndarray]:
        """The bank arrays.  A selected look that pass 2 never stored is
        dropped; the looks behind it move up, their order kept."""
        keep = self.stored & self.selected()
        order = np.argsort(~keep, axis=1, kind="stable")       # kept first
        count = keep.sum(axis=1).astype(np.uint8)
        filled = np.arange(self.k)[None, :] < count[:, None]
        o3 = order[:, :, None]

        def pack(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
            moved = np.take_along_axis(a, idx, axis=1)
            mask = filled if moved.ndim == 2 else filled[:, :, None]
            return np.where(mask, moved, 0).astype(a.dtype)

        return {
            "count": count,
            "dir": pack(self.dir, o3),
            "range_mm": pack(self.range_mm, order),
            "cls": pack(self.cls, o3),
            "alpha": pack(self.alpha, o3),
            "resid": pack(self.resid, order),
            "frame": pack(self.frame, order),
        }


class LookCollector:
    """Pass 1 of the version-2 build: every real look, without the network.

    A look is a (vertex, frame) pair that passed :func:`project_vertices`.
    Per look only the vertex id and its colour pixel are kept (8 bytes); the
    view direction and the range are recomputed from the vertex and the
    camera centre of the frame when the looks are selected.
    """

    def __init__(self, n: int):
        self.n = int(n)
        self.frames: List[int] = []                 # frame ids, ascending
        self.centres: List[np.ndarray] = []         # camera centre per frame
        self.vertices: List[np.ndarray] = []        # int32 vertex ids, ascending
        self.pixels: List[np.ndarray] = []          # uint16 (M, 2): u, v

    def add(self, frame: int, cam_center: np.ndarray, idx: np.ndarray,
            u: np.ndarray, v: np.ndarray) -> None:
        """One frame's looks: vertex ids ``idx`` (ascending, unique) and their
        integer colour pixels.  Frames must be added in ascending order (the
        tie rule of the selection relies on it)."""
        if self.frames and int(frame) <= self.frames[-1]:
            raise ValueError("frames must be added in ascending order")
        idx = np.asarray(idx)
        if idx.size == 0:
            return
        if idx.size > 1 and not (np.diff(idx) > 0).all():
            raise ValueError("vertex ids must be ascending and unique")
        u, v = np.asarray(u), np.asarray(v)
        if (u.shape != idx.shape or v.shape != idx.shape or u.min() < 0
                or v.min() < 0 or u.max() > 65535 or v.max() > 65535):
            raise ValueError("pixels must match the vertices and fit uint16")
        self.frames.append(int(frame))
        self.centres.append(np.asarray(cam_center, np.float64).reshape(3))
        self.vertices.append(idx.astype(np.int32))
        self.pixels.append(np.stack([u, v], axis=1).astype(np.uint16))

    def pixels_of(self, frame: int, vertices: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """Colour pixels ``(u, v)`` of some looks of one frame, exactly as
        pass 1 projected them."""
        ordinal = int(np.searchsorted(self.frames, int(frame)))
        if ordinal >= len(self.frames) or self.frames[ordinal] != int(frame):
            raise KeyError(f"frame {frame} has no looks")
        seen = self.vertices[ordinal]
        vertices = np.asarray(vertices, dtype=np.int64)
        pos = np.searchsorted(seen, vertices)
        if (pos >= seen.size).any() or not np.array_equal(seen[pos], vertices):
            raise KeyError(f"frame {frame} does not see every asked vertex")
        px = self.pixels[ordinal][pos].astype(np.int64)
        return px[:, 0], px[:, 1]

    @property
    def num_looks(self) -> int:
        return int(sum(v.size for v in self.vertices))

    def select(self, xyz_world: np.ndarray, c: int, k: int = K_LOOKS,
               t: int = T_TOP, batch_looks: int = FPS_BATCH_LOOKS
               ) -> LookSelection:
        """Order every vertex's looks by farthest-point sampling in view
        space and keep the first ``k`` (see the module docstring)."""
        if not 1 <= int(k) <= K_LOOKS_MAX:
            raise ValueError(f"K={k} outside 1..{K_LOOKS_MAX}")
        sel = LookSelection(self.n, c, k, t)
        if not self.frames:
            return sel
        xyz_world = np.asarray(xyz_world, np.float64)
        frame_ids = np.asarray(self.frames, dtype=np.int64)
        centres = np.stack(self.centres)                     # (F, 3)

        # Looks grouped by vertex, each group in ascending frame order.
        for v in self.vertices:
            sel.real_count[v] += 1
        offsets = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(sel.real_count, out=offsets[1:])
        look_frame = np.empty(int(offsets[-1]), dtype=np.int32)   # ordinals
        fill = offsets[:-1].copy()
        for ordinal, v in enumerate(self.vertices):
            look_frame[fill[v]] = ordinal
            fill[v] += 1

        # Batches of vertices with similar look counts (padding stays small).
        todo = np.nonzero(sel.real_count > 0)[0]
        todo = todo[np.argsort(-sel.real_count[todo], kind="stable")]
        start = 0
        while start < todo.size:
            m = int(sel.real_count[todo[start]])              # widest row
            rows = max(1, int(batch_looks) // m)
            vb = todo[start:start + rows]
            start += rows
            cnt = sel.real_count[vb]
            cols = np.arange(m)[None, :]
            valid = cols < cnt[:, None]
            ordinal = look_frame[np.where(valid, offsets[vb][:, None] + cols, 0)]
            d = xyz_world[vb][:, None, :] - centres[ordinal]
            rng = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]
                          + d[..., 2] * d[..., 2])
            dirs = d / np.maximum(rng, 1e-12)[..., None]
            order = fps_order_batch(dirs, rng, cnt, k)        # (B, k)
            got = order >= 0
            bi, si = np.nonzero(got)
            li = order[bi, si]
            vi = vb[bi]
            sel.count[vb] = got.sum(axis=1)
            sel.frame[vi, si] = frame_ids[ordinal[bi, li]]
            sel.dir[vi, si] = np.clip(np.rint(dirs[bi, li] * 127.0), -127, 127)
            sel.range_mm[vi, si] = np.clip(np.rint(rng[bi, li] * 1000.0),
                                           1.0, 65535.0)
        return sel


# ---------------------------------------------------------------------------
# file I/O
# ---------------------------------------------------------------------------

def _atomic_write(path: str, write: Callable[[Any], None], mode: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, mode) as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _array_layout(n: int, k: int, t: int, version: int
                  ) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """(name, dtype, shape) of the arrays behind the header, in file order."""
    layout: List[Tuple[str, str, Tuple[int, ...]]] = [
        ("count", "u1", (n,)),
        ("dir", "i1", (n, k, 3)),
        ("range_mm", "<u2", (n, k)),
        ("cls", "u1", (n, k, t)),
        ("alpha", "<f4", (n, k, t)),
        ("resid", "<f4", (n, k)),
    ]
    if version == VERSION_MULTI_LOOK:
        layout.append(("frame", "<u4", (n, k)))
    return layout


def write_bank(path: str, arrays: Dict[str, np.ndarray], c: int,
               version: int = VERSION) -> None:
    """Write a bank atomically (temp file, then rename).

    ``version`` 1 takes the six arrays of :meth:`BankAccumulator.finalize`;
    version 2 also takes ``frame`` (:meth:`LookSelection.finalize`).
    """
    if version not in VERSIONS:
        raise ValueError(f"bank version {version}, expected one of {VERSIONS}")
    count = np.ascontiguousarray(arrays["count"], dtype=np.uint8)
    n = int(count.shape[0])
    k = int(arrays["range_mm"].shape[1])
    t = int(arrays["cls"].shape[2])
    if version == VERSION_MULTI_LOOK and not 1 <= k <= K_LOOKS_MAX:
        raise ValueError(f"K={k} outside 1..{K_LOOKS_MAX}")
    parts = [np.ascontiguousarray(arrays[name], dtype=dtype).reshape(shape)
             for name, dtype, shape in _array_layout(n, k, t, version)]
    if int(count.max(initial=0)) > k:
        raise ValueError("count exceeds K")

    def _w(f):
        f.write(HEADER.pack(MAGIC, version, n, int(c), k, t))
        for a in parts:
            f.write(a.tobytes(order="C"))

    _atomic_write(path, _w, "wb")


def bank_file_size(n: int, k: int = K_SLOTS, t: int = T_TOP,
                   version: int = VERSION) -> int:
    """Exact size in bytes of a bank with N vertices."""
    per_look = 3 + 2 + t + t * 4 + 4 + (4 if version == VERSION_MULTI_LOOK else 0)
    return HEADER.size + n * (1 + k * per_look)


def read_bank(path: str) -> Dict[str, Any]:
    """Read a bank of either version back: the header fields plus the arrays,
    shaped (``frame`` only for version 2)."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < HEADER.size:
        raise ValueError(f"{path}: shorter than the bank header")
    magic, version, n, c, k, t = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version not in VERSIONS:
        raise ValueError(f"{path}: version {version}, expected one of {VERSIONS}")
    if version == VERSION_MULTI_LOOK and not 1 <= k <= K_LOOKS_MAX:
        raise ValueError(f"{path}: K = {k}, expected 1..{K_LOOKS_MAX}")
    if len(buf) != bank_file_size(n, k, t, version):
        raise ValueError(f"{path}: {len(buf)} bytes, expected "
                         f"{bank_file_size(n, k, t, version)} for version "
                         f"{version} N={n} K={k} T={t}")
    out: Dict[str, Any] = {"version": version, "N": n, "C": c, "K": k, "T": t}
    off = HEADER.size
    for name, dtype, shape in _array_layout(n, k, t, version):
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        out[name] = np.frombuffer(buf, dtype=dtype, count=int(np.prod(shape)),
                                  offset=off).reshape(shape)
        off += size
    return out


def write_json(path: str, obj: Dict[str, Any]) -> None:
    _atomic_write(path, lambda f: json.dump(obj, f, indent=1, sort_keys=True),
                  "w")


def bank_paths(bank_dir: str, scan: str) -> Tuple[str, str]:
    base = os.path.join(os.path.expanduser(bank_dir), scan)
    return base + ".bank", base + ".bank.json"


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def accumulate_frame(acc: BankAccumulator, xyz_world: np.ndarray,
                     cam_to_world: np.ndarray, k_color: np.ndarray,
                     k_depth: np.ndarray, depth_m: np.ndarray,
                     color_wh: Tuple[int, int], depth_tol: float,
                     alpha_at: Callable[[np.ndarray, np.ndarray], np.ndarray]
                     ) -> Tuple[int, int]:
    """Offer one real frame to the accumulator.

    ``alpha_at(u, v)`` returns the (M, C) alpha at integer colour pixels; it is
    called only when at least one vertex passes the filter, so the network does
    not run on a frame that sees none of the mesh.  Returns
    ``(vertices_seen, slots_taken)``.
    """
    idx, u, v = project_vertices(xyz_world, cam_to_world, k_color, k_depth,
                                 depth_m, color_wh, depth_tol)
    if idx.size == 0:
        return 0, 0
    dirs, rng = view_dirs(xyz_world[idx], np.asarray(cam_to_world)[:3, 3])
    return int(idx.size), acc.update(idx, dirs, rng, alpha_at(u, v))


def mesh_paths(data_root: str, scan: str) -> Dict[str, str]:
    p = sp.scene_paths(data_root, scan)
    p["mesh"] = os.path.join(p["dir"], scan + "_vh_clean_2.ply")
    p["mesh_labels"] = os.path.join(p["dir"], scan + "_vh_clean_2.labels.ply")
    return p


def load_axis_alignment(txt_path: str) -> np.ndarray:
    meta = sp.read_scene_txt(txt_path)
    if "axisAlignment" not in meta:
        raise ValueError(f"{txt_path}: no axisAlignment line; the bank is "
                         f"defined in the axis-aligned frame only")
    return sp.mat4_from_txt(meta["axisAlignment"])


def build_scan(scan: str, data_root: str, bank_dir: str, seg: Any,
               ckpt_sha256: str, frame_step: int, depth_tol: float,
               max_frames: Optional[int] = None, quiet: bool = False
               ) -> Dict[str, Any]:
    """Build and write the bank of one scan; returns its JSON summary."""
    t0 = time.perf_counter()
    paths = mesh_paths(data_root, scan)
    for key in ("sens", "mesh", "txt"):
        if not os.path.isfile(paths[key]):
            raise FileNotFoundError(f"{scan}: missing {paths[key]}")
    align = load_axis_alignment(paths["txt"])
    xyz = transform_points(align, vertex_xyz(read_ply_vertices(paths["mesh"])))
    n = int(xyz.shape[0])
    acc = BankAccumulator(n, int(seg.num_classes))

    reader = sp.SensReader(paths["sens"])
    k_color = np.asarray(reader.intrinsic_color, dtype=np.float64)
    k_depth = np.asarray(reader.intrinsic_depth, dtype=np.float64)
    wh = (int(reader.color_width), int(reader.color_height))
    poses, offsets = reader.scan_index()
    selected = list(range(0, poses.shape[0], max(1, int(frame_step))))
    if max_frames is not None and max_frames >= 0:
        selected = selected[:max_frames]

    frames_used = 0
    skipped: Dict[str, int] = {}
    for j, i in enumerate(selected):
        if not np.isfinite(poses[i]).all():
            skipped["invalid-pose"] = skipped.get("invalid-pose", 0) + 1
            continue
        try:
            fr = reader.frame_at(i, int(offsets[i]))
            depth = reader.decode_depth(fr)
        except (ValueError, NotImplementedError) as e:
            skipped["bad-payload"] = skipped.get("bad-payload", 0) + 1
            print(f"[bank] {scan} frame {i}: {e}", file=sys.stderr)
            continue

        def alpha_at(u: np.ndarray, v: np.ndarray, _fr=fr) -> np.ndarray:
            rgb = reader.decode_color(_fr)
            if (rgb.shape[1], rgb.shape[0]) != wh:
                raise ValueError(f"colour image {rgb.shape[1]}x{rgb.shape[0]} "
                                 f"!= header {wh[0]}x{wh[1]}")
            return seg.gather(seg.infer(rgb), u, v)

        try:
            seen, _ = accumulate_frame(acc, xyz, align @ poses[i], k_color,
                                       k_depth, depth, wh, depth_tol, alpha_at)
        except ValueError as e:
            skipped["bad-payload"] = skipped.get("bad-payload", 0) + 1
            print(f"[bank] {scan} frame {i}: {e}", file=sys.stderr)
            continue
        if seen == 0:
            skipped["no-vertex"] = skipped.get("no-vertex", 0) + 1
            continue
        frames_used += 1
        if not quiet and (j + 1) % 50 == 0:
            print(f"[bank] {scan}: {j + 1}/{len(selected)} frames, "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    frames_in_scan = int(reader.num_frames)
    reader.close()

    arrays = acc.finalize()
    bank_path, json_path = bank_paths(bank_dir, scan)
    os.makedirs(os.path.dirname(bank_path), exist_ok=True)
    write_bank(bank_path, arrays, acc.c)
    count = arrays["count"]
    summary = {
        "scan": scan,
        "checkpoint_sha256": ckpt_sha256,
        "frame_step": int(frame_step),
        "frames_used": int(frames_used),
        "N": n, "C": acc.c, "K": acc.k, "T": acc.t,
        "frac_vertices_with_view": float((count > 0).mean()) if n else 0.0,
        "mean_views_per_vertex": float(count.mean()) if n else 0.0,
        "world_frame": WORLD_FRAME,
        # provenance extras (not part of the reader contract)
        "version": VERSION,
        "frames_selected": len(selected),
        "frames_in_scan": frames_in_scan,
        "frames_skipped": {k_: skipped[k_] for k_ in sorted(skipped)},
        "depth_tol_m": float(depth_tol),
        "scale": float(seg.scale),
        "fp16": bool(seg.fp16),
        "bank_bytes": bank_file_size(n, acc.k, acc.t),
        "bank_sha256": sp.rp.file_sha256(bank_path),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_json(json_path, summary)
    return summary


# ---------------------------------------------------------------------------
# build, version 2
# ---------------------------------------------------------------------------

def collect_frame(collector: LookCollector, frame: int, xyz_world: np.ndarray,
                  cam_to_world: np.ndarray, k_color: np.ndarray,
                  k_depth: np.ndarray, depth_m: np.ndarray,
                  color_wh: Tuple[int, int], depth_tol: float) -> int:
    """Pass 1 for one real frame: record the vertices it sees and their
    colour pixels (no network).  Returns how many."""
    idx, u, v = project_vertices(xyz_world, cam_to_world, k_color, k_depth,
                                 depth_m, color_wh, depth_tol)
    collector.add(frame, np.asarray(cam_to_world)[:3, 3], idx, u, v)
    return int(idx.size)


def store_frame(selection: LookSelection, collector: LookCollector,
                frame: int, vertices: np.ndarray, slots: np.ndarray,
                alpha_at: Callable[[np.ndarray, np.ndarray], np.ndarray]
                ) -> None:
    """Pass 2 for one real frame: read ``alpha_at(u, v)`` at the colour pixels
    that pass 1 found for the selected ``vertices`` and keep it in their
    ``slots``."""
    u, v = collector.pixels_of(frame, vertices)
    selection.store(vertices, slots, alpha_at(u, v))


def _spread(values: np.ndarray) -> Dict[str, float]:
    """mean, median, p10, p90 and max of a 1-D sample (zeros when empty)."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        return {"mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0, "max": 0.0}
    p10, p50, p90 = np.percentile(x, [10.0, 50.0, 90.0])
    return {"mean": float(x.mean()), "median": float(p50), "p10": float(p10),
            "p90": float(p90), "max": float(x.max())}


def build_scan_v2(scan: str, data_root: str, bank_dir: str, seg: Any,
                  ckpt_sha256: str, frame_step: int, depth_tol: float,
                  k_looks: int = K_LOOKS, max_frames: Optional[int] = None,
                  quiet: bool = False) -> Dict[str, Any]:
    """Build and write the multi-look bank of one scan; returns its JSON
    summary.  Two passes over the frames, see the module docstring."""
    t0 = time.perf_counter()
    paths = mesh_paths(data_root, scan)
    for key in ("sens", "mesh", "txt"):
        if not os.path.isfile(paths[key]):
            raise FileNotFoundError(f"{scan}: missing {paths[key]}")
    align = load_axis_alignment(paths["txt"])
    xyz = transform_points(align, vertex_xyz(read_ply_vertices(paths["mesh"])))
    n = int(xyz.shape[0])

    reader = sp.SensReader(paths["sens"])
    try:
        k_color = np.asarray(reader.intrinsic_color, dtype=np.float64)
        k_depth = np.asarray(reader.intrinsic_depth, dtype=np.float64)
        wh = (int(reader.color_width), int(reader.color_height))
        poses, offsets = reader.scan_index()
        selected = list(range(0, poses.shape[0], max(1, int(frame_step))))
        if max_frames is not None and max_frames >= 0:
            selected = selected[:max_frames]
        skipped: Dict[str, int] = {}

        def skip(reason: str, frame: int, why: Any = None) -> None:
            skipped[reason] = skipped.get(reason, 0) + 1
            if why is not None:
                print(f"[bank] {scan} frame {frame}: {why}", file=sys.stderr)

        # ---- pass 1: which vertices does every frame see? (no network) ----
        collector = LookCollector(n)
        for j, i in enumerate(selected):
            if not np.isfinite(poses[i]).all():
                skip("invalid-pose", i)
                continue
            try:
                fr = reader.frame_at(i, int(offsets[i]))
                depth = reader.decode_depth(fr)
                seen = collect_frame(collector, i, xyz, align @ poses[i],
                                     k_color, k_depth, depth, wh, depth_tol)
            except (ValueError, NotImplementedError,
                    np.linalg.LinAlgError) as e:
                skip("bad-payload", i, e)
                continue
            if seen == 0:
                skip("no-vertex", i)
            if not quiet and (j + 1) % 200 == 0:
                print(f"[bank] {scan}: pass 1 {j + 1}/{len(selected)} frames, "
                      f"{collector.num_looks} looks, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        frames_with_looks = len(collector.frames)
        looks_total = collector.num_looks

        # ---- selection: farthest-point sampling in view space ----
        sel = collector.select(xyz, int(seg.num_classes), k_looks)
        groups = sel.frame_groups()
        if not quiet:
            print(f"[bank] {scan}: {looks_total} looks in {frames_with_looks} "
                  f"frames, {int(sel.count.sum(dtype=np.int64))} selected in "
                  f"{len(groups)} frames, {time.perf_counter() - t0:.0f}s",
                  flush=True)

        # ---- pass 2: the network, once per frame with a selected look ----
        frames_used = 0
        for j, (i, vertices, slots) in enumerate(groups):
            def alpha_at(u: np.ndarray, v: np.ndarray, _i=i) -> np.ndarray:
                rgb = reader.decode_color(reader.frame_at(_i, int(offsets[_i])))
                if (rgb.shape[1], rgb.shape[0]) != wh:
                    raise ValueError(f"colour image {rgb.shape[1]}x"
                                     f"{rgb.shape[0]} != header {wh[0]}x{wh[1]}")
                return seg.gather(seg.infer(rgb), u, v)

            try:
                store_frame(sel, collector, i, vertices, slots, alpha_at)
            except (ValueError, NotImplementedError) as e:
                skip("bad-color", i, e)
                continue
            frames_used += 1
            if not quiet and (j + 1) % 200 == 0:
                print(f"[bank] {scan}: pass 2 {j + 1}/{len(groups)} frames, "
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        frames_in_scan = int(reader.num_frames)
    finally:
        reader.close()

    arrays = sel.finalize()
    bank_path, json_path = bank_paths(bank_dir, scan)
    os.makedirs(os.path.dirname(bank_path), exist_ok=True)
    write_bank(bank_path, arrays, sel.c, VERSION_MULTI_LOOK)
    count = arrays["count"]
    seen_v = count > 0
    summary = {
        "scan": scan,
        "checkpoint_sha256": ckpt_sha256,
        "frame_step": int(frame_step),
        "frames_used": int(frames_used),
        "N": n, "C": sel.c, "K": sel.k, "T": sel.t,
        "frac_vertices_with_view": float(seen_v.mean()) if n else 0.0,
        "mean_views_per_vertex": float(count.mean()) if n else 0.0,
        "world_frame": WORLD_FRAME,
        # provenance extras (not part of the reader contract)
        "version": VERSION_MULTI_LOOK,
        "view_metric": {"formula": VIEW_METRIC,
                        "range_weight_deg_per_octave": VIEW_RANGE_WEIGHT_DEG,
                        "min_range_m": VIEW_MIN_RANGE_M},
        "selection": SELECTION,
        "looks_per_vertex": _spread(count[seen_v]),
        "real_looks_per_vertex": _spread(sel.real_count[sel.real_count > 0]),
        "looks_stored": int(count.sum(dtype=np.int64)),
        "looks_total": int(looks_total),
        "frames_with_looks": int(frames_with_looks),
        "frames_selected": len(selected),
        "frames_in_scan": frames_in_scan,
        "frames_skipped": {k_: skipped[k_] for k_ in sorted(skipped)},
        "depth_tol_m": float(depth_tol),
        "scale": float(seg.scale),
        "fp16": bool(seg.fp16),
        "device": str(seg.device),
        "bank_bytes": bank_file_size(n, sel.k, sel.t, VERSION_MULTI_LOOK),
        "bank_sha256": sp.rp.file_sha256(bank_path),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_json(json_path, summary)
    return summary


# ---------------------------------------------------------------------------
# sanity statistics of an existing bank
# ---------------------------------------------------------------------------

def view_strength(bank: Dict[str, Any]) -> np.ndarray:
    """Dirichlet strength S of every FILLED view, flattened."""
    filled = np.arange(bank["K"])[None, :] < bank["count"][:, None]
    s = bank["alpha"].sum(axis=2, dtype=np.float64) + bank["resid"]
    return s[filled]


def _quantiles(values: np.ndarray) -> Optional[Dict[str, float]]:
    """median, p10 and p90 of a 1-D sample; None when it is empty."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        return None
    p10, p50, p90 = np.percentile(x, [10.0, 50.0, 90.0])
    return {"median": float(p50), "p10": float(p10), "p90": float(p90)}


def look_spread(bank: Dict[str, Any], chunk: int = 16384) -> Dict[str, Any]:
    """How far apart the stored looks of a vertex are in view space.

    Over the vertices with at least two stored looks (median, p10, p90):
      diameter_d       largest view distance between two of its looks;
      nearest_look_d   mean over its looks of the view distance to the
                       nearest other stored look;
      angle_max_deg    largest angle between two stored view directions;
      range_ratio_max  largest stored range / smallest stored range.
    """
    count = bank["count"].astype(np.int64)
    k = int(bank["K"])
    rows = np.nonzero(count >= 2)[0]
    diameter, nearest, angle_max, ratio = [], [], [], []
    eye = np.eye(k, dtype=bool)
    for a in range(0, rows.size, max(1, int(chunk))):
        r = rows[a:a + chunk]
        filled = np.arange(k)[None, :] < count[r][:, None]
        d = bank["dir"][r].astype(np.float64)
        d /= np.maximum(np.sqrt((d * d).sum(axis=2)), 1e-12)[:, :, None]
        rng = bank["range_mm"][r].astype(np.float64) * 1e-3
        dot = (d[:, :, None, :] * d[:, None, :, :]).sum(axis=3)
        ang = _angle_deg(dot)
        lr = _log2_range(rng)
        dist = ang + VIEW_RANGE_WEIGHT_DEG * np.abs(lr[:, :, None] - lr[:, None, :])
        pair = filled[:, :, None] & filled[:, None, :] & ~eye[None, :, :]
        diameter.append(np.where(pair, dist, -np.inf).max(axis=(1, 2)))
        angle_max.append(np.where(pair, ang, -np.inf).max(axis=(1, 2)))
        nn = np.where(pair, dist, np.inf).min(axis=2)               # (n, K)
        nearest.append(np.where(filled, nn, 0.0).sum(axis=1) / count[r])
        hi = np.where(filled, rng, -np.inf).max(axis=1)
        lo = np.where(filled, rng, np.inf).min(axis=1)
        ratio.append(hi / np.maximum(lo, VIEW_MIN_RANGE_M))
    cat = (lambda parts: np.concatenate(parts) if parts else np.zeros(0))
    return {"vertices": int(rows.size),
            "diameter_d": _quantiles(cat(diameter)),
            "nearest_look_d": _quantiles(cat(nearest)),
            "angle_max_deg": _quantiles(cat(angle_max)),
            "range_ratio_max": _quantiles(cat(ratio))}


def multi_look_accuracy(bank: Dict[str, Any], gt: np.ndarray,
                        min_looks: int = 8, ks: Sequence[int] = (2, 4, 8)
                        ) -> Dict[str, Any]:
    """Does fusing the stored looks beat one look?  Against vertex labels.

    Over the vertices with a valid label (``gt != 255``) and at least
    ``min_looks`` stored looks, the accuracy of the arg-max of
      nearest_look   the stored look with the smallest range;
      look_mean      each stored look on its own (mean over all of them);
      fused_<k>      the first k stored looks fused, k in ``ks``;
      fused_all      all stored looks fused.
    Fusion is the sum of the evidence ``alpha - 1`` over the looks, alpha as
    the simulator rebuilds it: the T stored values, and resid / (C - T) on
    every other class.  Stored order = selection order (version 2: slot 0 is
    the nearest look, then farthest-point order).
    """
    count = bank["count"].astype(np.int64)
    n_cls, k, t = int(bank["C"]), int(bank["K"]), int(bank["T"])
    gt = np.asarray(gt, dtype=np.int64)
    rows = np.nonzero((count >= int(min_looks)) & (gt != sp.IGNORE))[0]
    out: Dict[str, Any] = {"min_looks": int(min_looks),
                           "vertices": int(rows.size)}
    names = ["nearest_look", "look_mean"] + [f"fused_{j}" for j in ks] + [
        "fused_all"]
    if rows.size == 0:
        out.update({name: None for name in names})
        return out
    g = gt[rows]
    cnt = count[rows]
    filled = np.arange(k)[None, :] < cnt[:, None]
    cls = bank["cls"][rows].astype(np.int64)
    top = bank["alpha"][rows].astype(np.float64)
    other = bank["resid"][rows].astype(np.float64) / float(n_cls - t)
    nearest = np.where(filled, bank["range_mm"][rows].astype(np.int64),
                       1 << 30).argmin(axis=1)
    idx = np.arange(rows.size)
    out["nearest_look"] = float((cls[idx, nearest, 0] == g).mean())
    out["look_mean"] = float((cls[:, :, 0] == g[:, None])[filled].mean())
    evidence = np.zeros((rows.size, n_cls), dtype=np.float64)
    for j in range(k):
        m = np.nonzero(cnt > j)[0]
        if m.size == 0:
            break
        evidence[m] += (other[m, j] - 1.0)[:, None]
        for i in range(t):                     # the T classes are distinct
            evidence[m, cls[m, j, i]] += top[m, j, i] - other[m, j]
        if (j + 1) in ks:
            out[f"fused_{j + 1}"] = float((evidence.argmax(axis=1) == g).mean())
    for j in ks:
        out.setdefault(f"fused_{j}", None)     # k above min_looks and K
    out["fused_all"] = float((evidence.argmax(axis=1) == g).mean())
    return out


def check_scan(scan: str, data_root: str, bank_dir: str) -> Dict[str, Any]:
    """Coverage, vacuity distribution and arg-max agreement with the mesh GT;
    for a version-2 bank also the looks per vertex, their spread in view
    space and the accuracy of fused looks."""
    bank_path, json_path = bank_paths(bank_dir, scan)
    bank = read_bank(bank_path)
    with open(json_path, "r") as f:
        meta = json.load(f)
    count = bank["count"]
    multi = bank["version"] == VERSION_MULTI_LOOK
    filled = np.arange(bank["K"])[None, :] < count[:, None]
    nonzero_unused = int((bank["range_mm"][~filled] != 0).sum()
                         + (bank["alpha"][~filled] != 0).sum()
                         + (bank["resid"][~filled] != 0).sum())
    vac = bank["C"] / view_strength(bank)
    out: Dict[str, Any] = {
        "scan": scan, "N": bank["N"], "frames_used": meta.get("frames_used"),
        "version": bank["version"], "K": bank["K"],
        "frac_vertices_with_view": float((count > 0).mean()),
        "mean_views_per_vertex": float(count.mean()),
        "views": int(filled.sum()),
        "vacuity_min": float(vac.min()) if vac.size else None,
        "vacuity_median": float(np.median(vac)) if vac.size else None,
        "vacuity_max": float(vac.max()) if vac.size else None,
        "nonzero_values_in_unused_slots": nonzero_unused,
        "json_matches_bank": bool(
            meta.get("N") == bank["N"]
            and abs(meta.get("frac_vertices_with_view", -1)
                    - float((count > 0).mean())) < 1e-9
            and abs(meta.get("mean_views_per_vertex", -1)
                    - float(count.mean())) < 1e-9),
    }
    if multi:
        out["looks_per_vertex"] = _spread(count[count > 0])
        out["frac_vertices_with_k_looks"] = float((count == bank["K"]).mean())
        out["frames_stored"] = int(np.unique(bank["frame"][filled]).size)
        out["view_spread"] = look_spread(bank)
    paths = mesh_paths(data_root, scan)
    if not os.path.isfile(paths["mesh_labels"]):
        out["gt"] = "no labels.ply"
        return out
    lab = read_ply_vertices(paths["mesh_labels"])
    mesh = read_ply_vertices(paths["mesh"])
    if lab.shape[0] != bank["N"] or not np.array_equal(vertex_xyz(lab),
                                                      vertex_xyz(mesh)):
        out["gt"] = "labels.ply vertex order differs from the mesh"
        return out
    nyu = lab["label"].astype(np.int64)
    # Same bridge as scannet_precompute: sun37 = nyu40id - 1 for 1..37.
    gt = np.where((nyu >= 1) & (nyu <= sp.NUM_SUN37), nyu - 1, sp.IGNORE)
    valid = gt != sp.IGNORE
    pred = bank["cls"][:, :, 0].astype(np.int64)
    v_all = filled & valid[:, None]
    seen = (count > 0) & valid
    nearest = np.where(filled, bank["range_mm"].astype(np.int64),
                       1 << 30).argmin(axis=1)
    pred_near = pred[np.arange(bank["N"]), nearest]
    hist = np.bincount(gt[seen], minlength=sp.NUM_SUN37)
    out.update({
        "gt": "vh_clean_2.labels.ply (nyu40 -> sun37 = id - 1, 38..40 and 0 ignored)",
        "frac_vertices_gt_valid": float(valid.mean()),
        "argmax_agreement_all_views": float(
            (pred == gt[:, None])[v_all].mean()) if v_all.any() else None,
        "argmax_agreement_nearest_view": float(
            (pred_near == gt)[seen].mean()) if seen.any() else None,
        "vertices_scored": int(seen.sum()),
        "views_scored": int(v_all.sum()),
        "chance_uniform": 1.0 / bank["C"],
        "chance_majority_class": float(hist.max() / max(1, hist.sum())),
    })
    if multi:
        out["multi_look_accuracy"] = multi_look_accuracy(bank, gt)
    return out


# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------

def gpu_free_mib(index: int = 0) -> Optional[int]:
    """Free memory of one GPU in MiB as nvidia-smi reports it, None when it
    cannot be asked.  No CUDA context is created."""
    try:
        text = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits", "-i", str(int(index))],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30,
            check=True, universal_newlines=True).stdout
        return int(text.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def pick_device(requested: str, min_free_gb: float,
                free_mib: Optional[int]) -> Tuple[str, str]:
    """``(device, why)``.  ``auto`` means cuda:0 when the GPU has at least
    ``min_free_gb`` GiB free and the CPU otherwise (also when the free memory
    is unknown); anything else is taken as given."""
    if requested != "auto":
        return requested, "as requested"
    if free_mib is None:
        return "cpu", "the free GPU memory is unknown (nvidia-smi failed)"
    need = float(min_free_gb) * 1024.0
    if free_mib >= need:
        return "cuda:0", f"{free_mib} MiB free on GPU 0, at least {need:.0f} needed"
    return "cpu", f"only {free_mib} MiB free on GPU 0, {need:.0f} needed"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def list_scans(data_root: str) -> List[str]:
    root = os.path.join(os.path.expanduser(data_root), "scans")
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if os.path.isfile(os.path.join(root, d, d + ".sens")))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=sp.DEFAULT_DATA_ROOT,
                   help="ScanNet root holding scans/<scan>/ (default: "
                        "$SCANNET_ROOT or ~/hesfm_dataset/ScanNet)")
    p.add_argument("--format", type=int, choices=VERSIONS,
                   default=VERSION_MULTI_LOOK,
                   help="bank version to build: 1 = sector bank (round 1), "
                        "2 = multi-look bank (default)")
    p.add_argument("--bank-dir", default=None,
                   help="bank directory (default: $HELIX_SIM_BANK, else "
                        "~/hesfm_runs/helix_sim/bank for --format 1 and "
                        "~/hesfm_runs/helix_sim/bank2 for --format 2)")
    p.add_argument("--scenes", nargs="+", required=True,
                   help="scan ids, or 'all' for every scan under scans/")
    p.add_argument("--checkpoint", default=None,
                   help="evidential SegFormer checkpoint (37-class)")
    p.add_argument("--frame-step", type=int, default=None,
                   help="use every k-th colour frame (default: 10 for "
                        "--format 1, 1 = all frames for --format 2)")
    p.add_argument("--looks", type=int, default=K_LOOKS,
                   help=f"--format 2: looks kept per vertex, 1..{K_LOOKS_MAX} "
                        f"(default {K_LOOKS})")
    p.add_argument("--depth-tol", type=float, default=0.05,
                   help="depth-consistency tolerance in metres (default 0.05)")
    p.add_argument("--scale", type=float, default=0.5,
                   help="inference downscale (0.5 == training --ds-factor 2)")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="auto",
                   help="auto (default): cuda:0 when GPU 0 has --min-free-gb "
                        "free, else cpu; or a torch device such as cuda:0, cpu")
    p.add_argument("--min-free-gb", type=float, default=3.0,
                   help="--device auto: free GPU memory needed to use the GPU "
                        "(default 3)")
    p.add_argument("--cpu-threads", type=int, default=6,
                   help="torch threads when the network runs on the CPU "
                        "(default 6)")
    p.add_argument("--max-frames", type=int, default=None,
                   help="debug: stop after this many selected frames")
    p.add_argument("--force", action="store_true",
                   help="rebuild a scan whose bank already exists (never a "
                        "bank of the other format)")
    p.add_argument("--check", action="store_true",
                   help="print the sanity statistics of existing banks and "
                        "exit (no GPU, no checkpoint)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    if args.bank_dir is None:
        args.bank_dir = default_bank_dir(args.format)
    if args.frame_step is None:
        args.frame_step = 10 if args.format == VERSION else 1
    if not 1 <= args.looks <= K_LOOKS_MAX:
        p.error(f"--looks must be in 1..{K_LOOKS_MAX}")
    return args


def _bank_file_version(bank_path: str) -> Optional[int]:
    """Version field of a bank file, None when it has no bank header."""
    try:
        with open(bank_path, "rb") as f:
            head = f.read(HEADER.size)
    except OSError:
        return None
    if len(head) < HEADER.size or head[:4] != MAGIC:
        return None
    return int(struct.unpack_from("<I", head, 4)[0])


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    scans = (list_scans(args.data_root) if args.scenes == ["all"]
             else list(args.scenes))
    if not scans:
        print(f"[bank] no scans under {args.data_root}", file=sys.stderr)
        return 2

    if args.check:
        rc = 0
        for scan in scans:
            try:
                res = check_scan(scan, args.data_root, args.bank_dir)
            except (OSError, ValueError) as e:
                print(f"[bank] {scan}: check failed: {e}", file=sys.stderr)
                rc = 3
                continue
            print("[bank-check] " + json.dumps(res, sort_keys=True))
        return rc

    if not args.checkpoint or not os.path.isfile(args.checkpoint):
        print(f"[bank] checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2
    ckpt_sha = sp.rp.file_sha256(args.checkpoint)
    multi = args.format == VERSION_MULTI_LOOK

    rc = 0
    todo: List[str] = []
    for scan in scans:
        bank_path, json_path = bank_paths(args.bank_dir, scan)
        if os.path.isfile(bank_path):
            on_disk = _bank_file_version(bank_path)
            if on_disk != args.format:
                # Never replace a bank of the other format, not even with
                # --force: the round-1 bank must stay as it is.
                print(f"[bank] {scan}: {bank_path} is a version-{on_disk} "
                      f"bank; a --format {args.format} build does not "
                      f"overwrite it, choose another --bank-dir",
                      file=sys.stderr)
                rc = 3
                continue
        if (os.path.isfile(bank_path) and os.path.isfile(json_path)
                and not args.force):
            with open(json_path, "r") as f:
                old = json.load(f)
            stale = (old.get("checkpoint_sha256") != ckpt_sha
                     or old.get("frame_step") != args.frame_step
                     or (multi and old.get("K") != args.looks))
            print(f"[bank] {scan}: bank exists, skipped (--force rebuilds)"
                  + ("; WARNING: it was built with a different checkpoint, "
                     "frame step or number of looks" if stale else ""))
            continue
        todo.append(scan)
    if not todo:
        return rc

    device, why = pick_device(args.device, args.min_free_gb,
                              gpu_free_mib() if args.device == "auto" else None)
    print(f"[bank] device {device}: {why}", flush=True)
    seg = sp.rp.EvidentialSegmenter(args.checkpoint, device, args.fp16,
                                    args.scale)
    # The segmenter turns cudnn.benchmark on, which picks convolution
    # algorithms by timing: two builds of one scan then differ in ~7 % of the
    # stored alpha values (up to 2e-3 relative, measured on scene0019_00).
    # Deterministic cuDNN makes a rebuild bit-identical.
    if seg.device.type == "cuda":
        seg.torch.backends.cudnn.benchmark = False
        seg.torch.backends.cudnn.deterministic = True
    else:
        seg.torch.set_num_threads(max(1, int(args.cpu_threads)))
        print(f"[bank] the network runs on the CPU with "
              f"{seg.torch.get_num_threads()} threads (slow)", flush=True)
    if seg.num_classes != sp.NUM_SUN37:
        print(f"[bank] checkpoint has {seg.num_classes} classes; the bank "
              f"contract is C = {sp.NUM_SUN37} (sun37)", file=sys.stderr)
        return 2
    print(f"[bank] format {args.format} checkpoint sha256 {ckpt_sha[:12]} "
          f"scale={args.scale} fp16={seg.fp16} frame_step={args.frame_step} "
          f"depth_tol={args.depth_tol}"
          + (f" looks={args.looks}" if multi else "")
          + f" device={seg.device} scans={len(todo)}", flush=True)

    t_all = time.perf_counter()
    total_bytes = 0
    built = 0
    for scan in todo:
        try:
            if multi:
                s = build_scan_v2(scan, args.data_root, args.bank_dir, seg,
                                  ckpt_sha, args.frame_step, args.depth_tol,
                                  args.looks, args.max_frames, args.quiet)
            else:
                s = build_scan(scan, args.data_root, args.bank_dir, seg,
                               ckpt_sha, args.frame_step, args.depth_tol,
                               args.max_frames, args.quiet)
        except (OSError, ValueError, RuntimeError) as e:
            # RuntimeError covers a CUDA failure (out of memory on a shared
            # GPU): this scan has no file, the next one is still tried.
            print(f"[bank] {scan}: FAILED: {type(e).__name__}: {e}",
                  file=sys.stderr)
            if seg.device.type == "cuda":
                seg.torch.cuda.empty_cache()
            rc = 3
            continue
        built += 1
        total_bytes += s["bank_bytes"]
        line = (f"[bank] {scan}: frames_used={s['frames_used']} "
                f"frac_vertices_with_view={s['frac_vertices_with_view']:.4f} "
                f"mean_views_per_vertex={s['mean_views_per_vertex']:.3f} "
                f"N={s['N']} seconds={s['seconds']:.1f}")
        if multi:
            lv = s["looks_per_vertex"]
            line += (f" looks_per_vertex mean={lv['mean']:.2f} "
                     f"median={lv['median']:.0f} p10={lv['p10']:.0f} "
                     f"p90={lv['p90']:.0f} looks_total={s['looks_total']} "
                     f"sha256={s['bank_sha256'][:12]}")
        print(line, flush=True)
    print(f"[bank] done: {built}/{len(todo)} scans, {total_bytes / 1e6:.1f} MB "
          f"written, {time.perf_counter() - t_all:.0f}s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
