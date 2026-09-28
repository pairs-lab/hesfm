"""
``.hbf`` benchmark frame binary format (HESFM Benchmark Frame, v1).

This is the contract between the Python precompute (writer) and the C++
runner ``src/tools/hesfm_benchmark.cpp`` (reader).  Little-endian, no padding:

    char[4]   magic = "HBF1"
    uint32    N            points
    uint32    C            classes (7 for off-road)
    uint32    frame_index  scan index
    float64   timestamp    seconds (frame_index / 10 if unknown)
    float32   origin[3]    sensor origin in the WORLD frame of the sequence
    float32   xyz[N][3]    points in the WORLD frame
    float32   alpha[N][C]  Dirichlet concentration at the projected pixel (>= 1)
    uint8     gt[N]        offroad7 ground-truth id (255 = ignore/void)
    uint8     rgb[N][3]    colour sampled from the image (0 if unknown)

Header = 36 bytes; body = N * (12 + 4C + 1 + 3) bytes.

Directory sidecar ``<frames_dir>/index.json``::

    {"sequence": "00004", "lidar": "os1"|"vel", "num_classes": 7,
     "class_names": [...], "checkpoint": "<basename>",
     "world_frame": "first-pose-of-sequence",
     "frames": [{"file": "000104.hbf", "index": 104, "n": 12345}, ...]}

``frames`` is in playback order.  World frame = coordinate frame of the first
pose (row 0 of poses.txt) of the sequence, i.e. points were multiplied by
``inv(pose[0]) @ pose[i]``; the runner may re-centre per bin.

Author: Anonymous Authors
"""

from __future__ import annotations

import json
import os
import struct
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

MAGIC = b"HBF1"
_HEADER = struct.Struct("<4sIIId3f")   # 36 bytes
HEADER_SIZE = _HEADER.size
INDEX_NAME = "index.json"
WORLD_FRAME_TAG = "first-pose-of-sequence"


def frame_filename(index: int) -> str:
    return f"{int(index):06d}.hbf"


def body_size(n: int, c: int) -> int:
    return int(n) * (12 + 4 * int(c) + 1 + 3)


def _atomic_write(path: str, payload: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(payload)
    os.replace(tmp, path)


def write_frame(path: str, xyz: np.ndarray, alpha: np.ndarray, gt: np.ndarray,
                rgb: Optional[np.ndarray], origin: Sequence[float],
                frame_index: int, timestamp: float) -> int:
    """Write one ``.hbf`` frame atomically; returns the number of bytes.

    ``alpha`` is clipped to >= 1 (fp16 inference can produce 0.9995).
    ``rgb`` may be None (written as zeros).
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)
    gt = np.asarray(gt)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must be (N, 3), got {xyz.shape}")
    n = xyz.shape[0]
    if alpha.ndim != 2 or alpha.shape[0] != n:
        raise ValueError(f"alpha must be (N={n}, C), got {alpha.shape}")
    c = alpha.shape[1]
    if gt.shape != (n,):
        raise ValueError(f"gt must be (N={n},), got {gt.shape}")
    if gt.size and (gt.min() < 0 or gt.max() > 255):
        raise ValueError("gt ids must fit in uint8")
    if rgb is None:
        rgb = np.zeros((n, 3), dtype=np.uint8)
    rgb = np.asarray(rgb)
    if rgb.shape != (n, 3):
        raise ValueError(f"rgb must be (N={n}, 3), got {rgb.shape}")
    origin = np.asarray(origin, dtype=np.float32).reshape(3)
    if not np.isfinite(alpha).all():
        raise ValueError("alpha contains non-finite values")
    alpha = np.maximum(alpha, 1.0)

    header = _HEADER.pack(MAGIC, n, c, int(frame_index), float(timestamp),
                          float(origin[0]), float(origin[1]), float(origin[2]))
    parts = [header,
             np.ascontiguousarray(xyz, dtype="<f4").tobytes(),
             np.ascontiguousarray(alpha, dtype="<f4").tobytes(),
             np.ascontiguousarray(gt, dtype=np.uint8).tobytes(),
             np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()]
    payload = b"".join(parts)
    _atomic_write(path, payload)
    return len(payload)


def read_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
    if len(head) != HEADER_SIZE:
        raise ValueError(f"{path}: truncated header")
    magic, n, c, idx, ts, ox, oy, oz = _HEADER.unpack(head)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r} (expected {MAGIC!r})")
    return {"n": int(n), "c": int(c), "frame_index": int(idx), "timestamp": float(ts),
            "origin": np.array([ox, oy, oz], dtype=np.float32)}


def read_frame(path: str) -> Dict[str, Any]:
    """Read one ``.hbf`` frame -> dict(n, c, frame_index, timestamp, origin,
    xyz (N,3) f32, alpha (N,C) f32, gt (N,) u8, rgb (N,3) u8)."""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"{path}: truncated header")
    magic, n, c, idx, ts, ox, oy, oz = _HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r} (expected {MAGIC!r})")
    expected = HEADER_SIZE + body_size(n, c)
    if len(buf) != expected:
        raise ValueError(f"{path}: size {len(buf)} != expected {expected} (N={n}, C={c})")
    off = HEADER_SIZE
    xyz = np.frombuffer(buf, dtype="<f4", count=n * 3, offset=off).reshape(n, 3); off += n * 12
    alpha = np.frombuffer(buf, dtype="<f4", count=n * c, offset=off).reshape(n, c); off += n * 4 * c
    gt = np.frombuffer(buf, dtype=np.uint8, count=n, offset=off); off += n
    rgb = np.frombuffer(buf, dtype=np.uint8, count=n * 3, offset=off).reshape(n, 3)
    return {"n": int(n), "c": int(c), "frame_index": int(idx), "timestamp": float(ts),
            "origin": np.array([ox, oy, oz], dtype=np.float32),
            "xyz": xyz.copy(), "alpha": alpha.copy(), "gt": gt.copy(), "rgb": rgb.copy()}


def make_index(sequence: str, lidar: str, num_classes: int, class_names: Sequence[str],
               checkpoint: str, frames: Optional[List[Dict[str, Any]]] = None,
               **extra: Any) -> Dict[str, Any]:
    """Build the ``index.json`` dict (contract keys first, extras appended)."""
    idx: Dict[str, Any] = {
        "sequence": str(sequence),
        "lidar": str(lidar),
        "num_classes": int(num_classes),
        "class_names": [str(c) for c in class_names],
        "checkpoint": os.path.basename(str(checkpoint)),
        "world_frame": WORLD_FRAME_TAG,
        "frames": list(frames or []),
    }
    for k, v in extra.items():
        idx.setdefault(k, v)
    return idx


def index_path(frames_dir: str) -> str:
    return frames_dir if frames_dir.endswith(".json") else os.path.join(frames_dir, INDEX_NAME)


def write_index(frames_dir: str, index: Dict[str, Any]) -> str:
    path = index_path(frames_dir)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _atomic_write(path, json.dumps(index, indent=1).encode("utf-8"))
    return path


def read_index(frames_dir: str) -> Dict[str, Any]:
    path = index_path(frames_dir)
    with open(path, "r") as f:
        index = json.load(f)
    for key in ("sequence", "lidar", "num_classes", "class_names", "frames"):
        if key not in index:
            raise ValueError(f"{path}: missing key '{key}'")
    return index
