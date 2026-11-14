#!/usr/bin/env python3
"""
Real-evidence bank for the offline HELIX exploration benchmark.

The benchmark simulator renders views at arbitrary poses from the ScanNet
``<scan>_vh_clean_2.ply`` meshes.  To keep the semantic input honest, a rendered
pixel does not get a hand-made label: it takes the Dirichlet evidence that the
REAL network produced on a REAL colour frame that saw the same surface point.
This script builds that lookup table, one file per scan.

Per scan:
  1. read the mesh vertices and move them into the axis-aligned (gravity-up)
     world frame with the ``axisAlignment`` 4x4 of ``<scan>.txt``;
  2. for every ``--frame-step``-th colour frame of ``<scan>.sens`` with a valid
     pose: project all vertices with the frame's ``camera_to_world`` and the
     .sens intrinsics, keep a vertex only if it lands inside the colour image
     AND inside the depth image AND agrees with the real depth map there
     (valid depth, ``|z_vertex - z_depth| < --depth-tol``);
  3. run the evidential SegFormer on the frame (same preprocessing as
     ``scannet_precompute.py``: its ``EvidentialSegmenter`` is reused by
     import), read alpha (C = 37) at the vertex's colour pixel, and offer that
     view to the vertex's sector slot;
  4. write ``<scan>.bank`` and ``<scan>.bank.json`` atomically.

SLOT POLICY
-----------
The viewing direction (camera centre -> vertex, axis-aligned frame) is binned
by its azimuth ``atan2(dy, dx)`` in the world xy-plane into K = 8 sectors of
45 deg (sector s covers ``[45 s, 45 (s + 1))`` deg, azimuth taken in
``[0, 360)``).  Within a sector the view with the smallest camera-to-vertex
range wins; on an exact tie the earlier frame stays.  At the end the filled
sectors are compacted to the front in ascending sector order.

BANK FILE (little-endian, version 1)
------------------------------------
    bytes 0-3 : magic "HXBK"
    uint32    : version = 1
    uint32    : N, the vertex count, in the vertex order of <scan>_vh_clean_2.ply
    uint32    : C, classes (37, SUN RGB-D 37)
    uint32    : K = 8, view slots per vertex
    uint32    : T = 4, top classes kept per view
    uint8   count[N]        filled view slots of the vertex (0..K)
    int8    dir[N*K*3]      unit vector camera centre -> vertex, axis-aligned
                            world frame, times 127, rounded
    uint16  range_mm[N*K]   camera-to-vertex distance in mm, clamped to 65535
    uint8   cls[N*K*T]      class ids of the T largest alpha values of the
                            view, descending by alpha (ties: lower id first)
    float32 alpha[N*K*T]    those alpha values
    float32 resid[N*K]      the sum of alpha over the other C-T classes
Filled slots come first (slots 0..count-1); unused slots are all zero.  The
Dirichlet strength of a stored view is ``S = sum(alpha[slot]) + resid[slot]``
and its vacuity is ``C / S``.

``<scan>.bank.json`` carries: scan, checkpoint_sha256, frame_step, frames_used,
N, C, K, T, frac_vertices_with_view, mean_views_per_vertex (mean of ``count``
over ALL N vertices), world_frame = "axis_aligned", plus provenance extras
(bank_sha256, bank_bytes, frames_selected, frames_skipped, scale, fp16, ...).

The build is deterministic on one machine: inference runs with deterministic
cuDNN, so rebuilding a scan reproduces the file bit for bit.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  $PY scripts/benchmark/helix_sim_bank.py --checkpoint <ckpt>/last.pth \
      --scenes scene0019_00
  $PY scripts/benchmark/helix_sim_bank.py --checkpoint <ckpt>/last.pth --scenes all
  # sanity statistics of an existing bank (no GPU, no checkpoint):
  $PY scripts/benchmark/helix_sim_bank.py --check --scenes scene0019_00

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.dirname(_HERE)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from benchmark import scannet_precompute as sp             # noqa: E402

MAGIC = b"HXBK"
VERSION = 1
K_SLOTS = 8
T_TOP = 4
HEADER = struct.Struct("<4s5I")                            # 24 bytes
WORLD_FRAME = "axis_aligned"

DEFAULT_BANK_DIR = os.environ.get("HELIX_SIM_BANK") or os.path.join(
    os.path.expanduser("~"), "hesfm_runs", "helix_sim", "bank")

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


def write_bank(path: str, arrays: Dict[str, np.ndarray], c: int) -> None:
    """Write a version-1 bank atomically (temp file, then rename)."""
    count = np.ascontiguousarray(arrays["count"], dtype=np.uint8)
    n = int(count.shape[0])
    k = int(arrays["range_mm"].shape[1])
    t = int(arrays["cls"].shape[2])
    parts = [
        count,
        np.ascontiguousarray(arrays["dir"], dtype=np.int8).reshape(n, k, 3),
        np.ascontiguousarray(arrays["range_mm"], dtype="<u2").reshape(n, k),
        np.ascontiguousarray(arrays["cls"], dtype=np.uint8).reshape(n, k, t),
        np.ascontiguousarray(arrays["alpha"], dtype="<f4").reshape(n, k, t),
        np.ascontiguousarray(arrays["resid"], dtype="<f4").reshape(n, k),
    ]
    if int(count.max(initial=0)) > k:
        raise ValueError("count exceeds K")

    def _w(f):
        f.write(HEADER.pack(MAGIC, VERSION, n, int(c), k, t))
        for a in parts:
            f.write(a.tobytes(order="C"))

    _atomic_write(path, _w, "wb")


def bank_file_size(n: int, k: int = K_SLOTS, t: int = T_TOP) -> int:
    """Exact size in bytes of a version-1 bank with N vertices."""
    return HEADER.size + n * (1 + k * 3 + k * 2 + k * t + k * t * 4 + k * 4)


def read_bank(path: str) -> Dict[str, Any]:
    """Read a bank back: header fields plus the six arrays, shaped."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < HEADER.size:
        raise ValueError(f"{path}: shorter than the bank header")
    magic, version, n, c, k, t = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version != VERSION:
        raise ValueError(f"{path}: version {version}, expected {VERSION}")
    if len(buf) != bank_file_size(n, k, t):
        raise ValueError(f"{path}: {len(buf)} bytes, expected "
                         f"{bank_file_size(n, k, t)} for N={n} K={k} T={t}")
    out: Dict[str, Any] = {"version": version, "N": n, "C": c, "K": k, "T": t}
    off = HEADER.size
    for name, dtype, shape in (("count", "u1", (n,)),
                               ("dir", "i1", (n, k, 3)),
                               ("range_mm", "<u2", (n, k)),
                               ("cls", "u1", (n, k, t)),
                               ("alpha", "<f4", (n, k, t)),
                               ("resid", "<f4", (n, k))):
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
# sanity statistics of an existing bank
# ---------------------------------------------------------------------------

def view_strength(bank: Dict[str, Any]) -> np.ndarray:
    """Dirichlet strength S of every FILLED view, flattened."""
    filled = np.arange(bank["K"])[None, :] < bank["count"][:, None]
    s = bank["alpha"].sum(axis=2, dtype=np.float64) + bank["resid"]
    return s[filled]


def check_scan(scan: str, data_root: str, bank_dir: str) -> Dict[str, Any]:
    """Coverage, vacuity distribution and arg-max agreement with the mesh GT."""
    bank_path, json_path = bank_paths(bank_dir, scan)
    bank = read_bank(bank_path)
    with open(json_path, "r") as f:
        meta = json.load(f)
    count = bank["count"]
    filled = np.arange(bank["K"])[None, :] < count[:, None]
    nonzero_unused = int((bank["range_mm"][~filled] != 0).sum()
                         + (bank["alpha"][~filled] != 0).sum()
                         + (bank["resid"][~filled] != 0).sum())
    vac = bank["C"] / view_strength(bank)
    out: Dict[str, Any] = {
        "scan": scan, "N": bank["N"], "frames_used": meta.get("frames_used"),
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
    return out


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
    p.add_argument("--bank-dir", default=DEFAULT_BANK_DIR,
                   help="output directory (default: $HELIX_SIM_BANK or "
                        "~/hesfm_runs/helix_sim/bank)")
    p.add_argument("--scenes", nargs="+", required=True,
                   help="scan ids, or 'all' for every scan under scans/")
    p.add_argument("--checkpoint", default=None,
                   help="evidential SegFormer checkpoint (37-class)")
    p.add_argument("--frame-step", type=int, default=10,
                   help="use every k-th colour frame (default 10)")
    p.add_argument("--depth-tol", type=float, default=0.05,
                   help="depth-consistency tolerance in metres (default 0.05)")
    p.add_argument("--scale", type=float, default=0.5,
                   help="inference downscale (0.5 == training --ds-factor 2)")
    p.add_argument("--fp16", action="store_true", help="autocast fp16 on CUDA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-frames", type=int, default=None,
                   help="debug: stop after this many selected frames")
    p.add_argument("--force", action="store_true",
                   help="rebuild a scan whose bank already exists")
    p.add_argument("--check", action="store_true",
                   help="print the sanity statistics of existing banks and "
                        "exit (no GPU, no checkpoint)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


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

    todo: List[str] = []
    for scan in scans:
        bank_path, json_path = bank_paths(args.bank_dir, scan)
        if (os.path.isfile(bank_path) and os.path.isfile(json_path)
                and not args.force):
            with open(json_path, "r") as f:
                old = json.load(f)
            stale = (old.get("checkpoint_sha256") != ckpt_sha
                     or old.get("frame_step") != args.frame_step)
            print(f"[bank] {scan}: bank exists, skipped (--force rebuilds)"
                  + ("; WARNING: it was built with a different checkpoint "
                     "or frame step" if stale else ""))
            continue
        todo.append(scan)
    if not todo:
        return 0

    seg = sp.rp.EvidentialSegmenter(args.checkpoint, args.device, args.fp16,
                                    args.scale)
    # The segmenter turns cudnn.benchmark on, which picks convolution
    # algorithms by timing: two builds of one scan then differ in ~7 % of the
    # stored alpha values (up to 2e-3 relative, measured on scene0019_00).
    # Deterministic cuDNN makes a rebuild bit-identical.
    if seg.device.type == "cuda":
        seg.torch.backends.cudnn.benchmark = False
        seg.torch.backends.cudnn.deterministic = True
    if seg.num_classes != sp.NUM_SUN37:
        print(f"[bank] checkpoint has {seg.num_classes} classes; the bank "
              f"contract is C = {sp.NUM_SUN37} (sun37)", file=sys.stderr)
        return 2
    print(f"[bank] checkpoint sha256 {ckpt_sha[:12]} scale={args.scale} "
          f"fp16={seg.fp16} frame_step={args.frame_step} "
          f"depth_tol={args.depth_tol} scans={len(todo)}", flush=True)

    rc = 0
    t_all = time.perf_counter()
    total_bytes = 0
    for scan in todo:
        try:
            s = build_scan(scan, args.data_root, args.bank_dir, seg, ckpt_sha,
                           args.frame_step, args.depth_tol, args.max_frames,
                           args.quiet)
        except (OSError, ValueError) as e:
            print(f"[bank] {scan}: FAILED: {e}", file=sys.stderr)
            rc = 3
            continue
        total_bytes += s["bank_bytes"]
        print(f"[bank] {scan}: frames_used={s['frames_used']} "
              f"frac_vertices_with_view={s['frac_vertices_with_view']:.4f} "
              f"mean_views_per_vertex={s['mean_views_per_vertex']:.3f} "
              f"N={s['N']} seconds={s['seconds']:.1f}", flush=True)
    print(f"[bank] done: {len(todo)} scans, {total_bytes / 1e6:.1f} MB written, "
          f"{time.perf_counter() - t_all:.0f}s", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
