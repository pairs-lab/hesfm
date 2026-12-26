"""
KITTI-360 Velodyne loaders and camera-projection geometry for the urban
mapping benchmark (E2-BKI protocol).

This is the KITTI-360 counterpart of ``benchmark/rellis_lidar.py`` and keeps the
same contract: torch-free, and the benchmark world frame is the sensor frame of
the FIRST selected pose.  Transforms follow the naming already used in
``rellis_lidar`` (``T_os1_cam`` = Ouster -> camera), i.e. **T_<from>_<to>**, so
``T_velo_rect`` maps points FROM the Velodyne frame TO the rectified cam_0
frame and composes as ``p_rect = T_velo_rect @ p_velo``.

Calibration chain
-----------------
KITTI-360 ships the chain in four files:

* ``calibration/perspective.txt``      ``P_rect_00`` (3x4), ``R_rect_00`` (3x3),
                                       ``S_rect_00`` = 1408 x 376.
* ``calibration/calib_cam_to_velo.txt`` one 3x4 rigid transform,
                                       **cam_0 (raw) -> velodyne** = ``T_cam0_velo``.
* ``calibration/calib_cam_to_pose.txt`` ``image_00..image_03``, each 3x4,
                                       **cam_i (raw) -> pose (GPS/IMU)**.
* ``<seq>/poses.txt``                  ``frame  T_pose_world`` (3x4 row-major).
* ``<seq>/cam0_to_world.txt``          ``frame  T_rect_world`` (4x4 row-major).

Projection into the rectified image_00::

    T_velo_rect = R_rect_00 @ inv(T_cam0_velo)
    p_rect      = T_velo_rect @ p_velo
    [u w, v w, w]^T = P_rect_00 @ [p_rect, 1]^T
    keep w > 0 and 0 <= u/w < 1408, 0 <= v/w < 376

``data_rect`` images are already undistorted, so there are NO distortion
coefficients and no FOV pre-filter: RELLIS needs both only to stop the
Brown-Conrady polynomial folding far-off-axis points back into the frame
(``rellis_lidar.fov_mask``).  A plain ``w > 0`` + bounds test is exact here.

Placing a scan::

    T_velo_world[i] = T_rect_world[i] @ T_velo_rect          (dataset world frame)
    T_velo_bench[i] = inv(T_velo_world[first]) @ T_velo_world[i]

Note the order: the camera-to-world pose is applied to points already expressed
in the rectified camera frame, so the projection extrinsic is the RIGHT factor.
Using its inverse there is a silent error -- it leaves the single-frame
projection perfect (it never enters it) and destroys only the agreement between
frames, which is exactly what the mapping benchmark accumulates.  Measured by
``kitti360_geometry_check.py`` on sequence 0010, 8 frame pairs ~11.2 m apart:
cross-frame label agreement 84.47 % with this order against 28.65 % with the
inverse, chance 26.45 % and 20.11 % respectively.  This file had the inverse
in its first revision and every single-frame test still passed.

Pose chain, and why ``cam0_to_world.txt`` is the default
-------------------------------------------------------
``cam0_to_world.txt`` is the pose of the **rectified** cam_0 frame, not the raw
one.  Measured on sequence 0010 (3,026 common frames, this machine):

    cam0_to_world  vs  poses @ T_cam0_pose                 -> 0.452 deg rotation
    cam0_to_world  vs  poses @ T_cam0_pose @ inv(R_rect_00) -> 0.033 deg
    R_rect_00's own rotation angle                           = 0.451 deg

so the 0.452 deg discrepancy IS ``R_rect_00`` and the residual 0.033 deg is the
6-significant-digit rounding of ``cam0_to_world.txt``; translations agree to
0.69 mm under both readings.  Mixing the two conventions tilts every scan by
0.45 deg, so the choice is part of the frame-set fingerprint
(``pose_source``: ``cam0_to_world`` | ``poses``).

Ground truth
------------
KITTI-360 publishes no per-point Velodyne semantic label (``data_3d_semantics``
holds accumulated, differently-sampled clouds and is not downloaded here), so
the only per-point reference is the 2-D annotation at the projected pixel:
``gt_source = image_projection``.  That is also what E2-BKI projects ("The 2D
semantic predictions are projected onto 3D point clouds", p.12), but it means
the reference inherits every projection error -- hence
``kitti360_geometry_check.py``.

Author: Anonymous Authors
"""

from __future__ import annotations

import datetime
import glob
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from datasets.kitti360_urban11 import (  # noqa: E402
    DEFAULT_LABEL_MAP, NUM_URBAN11_CLASSES, URBAN11_IGNORE_INDEX, URBAN11_NAMES,
    URBAN11_PALETTE, annotated_frames, semantic_path, semantic_to_urban11,
    sequence_dirname)

DEFAULT_DATA_ROOT = os.environ.get("KITTI360_ROOT") or os.path.join(
    os.path.expanduser("~"), "hesfm_dataset", "KITTI-360")

IMG_W, IMG_H = 1408, 376            # S_rect_00; overridden by perspective.txt
FRAME_RATE_HZ = 10.0                # fallback when timestamps.txt is absent
POSE_SOURCES = ("cam0_to_world", "poses")
OCCLUSION_FILTERS = ("none", "zbuffer")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def seq_dir(data_root: str, seq: str) -> str:
    """``<root>/2013_05_28_drive_<seq>_sync`` for '10' | '0010' | the full name."""
    return os.path.join(os.path.expanduser(data_root), sequence_dirname(seq))


def load_scan(path: str) -> np.ndarray:
    """Velodyne .bin -> (N, 4) float32 [x, y, z, intensity] in the LiDAR frame."""
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size % 4 != 0:
        raise ValueError(f"{path}: size {arr.size} is not a multiple of 4")
    return arr.reshape(-1, 4)


def scan_path(data_root: str, seq: str, frame: int) -> str:
    return os.path.join(seq_dir(data_root, seq), "velodyne_points", "data",
                        f"{int(frame):010d}.bin")


def image_path(data_root: str, seq: str, frame: int) -> str:
    return os.path.join(seq_dir(data_root, seq), "image_00", "data_rect",
                        f"{int(frame):010d}.png")


def load_timestamps(path: str) -> Dict[int, float]:
    """``velodyne_points/timestamps.txt`` -> {frame index: POSIX seconds}.

    One line per frame, 0-based, ``YYYY-MM-DD HH:MM:SS.nnnnnnnnn``.  ``%f``
    takes 6 digits at most, so the fraction is parsed by hand to keep the
    nanoseconds.
    """
    out: Dict[int, float] = {}
    epoch = datetime.datetime(1970, 1, 1)
    with open(path, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            head, _, frac = line.partition(".")
            t = datetime.datetime.strptime(head, "%Y-%m-%d %H:%M:%S")
            secs = (t - epoch).total_seconds()
            if frac:
                secs += float("0." + frac)
            out[i] = secs
    return out


def _parse_rigid_3x4(values: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :4] = np.asarray(values, dtype=np.float64).reshape(3, 4)
    return T


def load_perspective(path: str, cam_id: int = 0) -> Dict[str, np.ndarray]:
    """``perspective.txt`` -> {'P_rect': 3x4, 'R_rect': 4x4, 'size': (W, H)}."""
    raw: Dict[str, np.ndarray] = {}
    with open(path, "r") as f:
        for line in f:
            key, _, rest = line.partition(":")
            key = key.strip()
            try:
                raw[key] = np.array([float(x) for x in rest.split()],
                                    dtype=np.float64)
            except ValueError:
                continue
    need = [f"P_rect_{cam_id:02d}", f"R_rect_{cam_id:02d}", f"S_rect_{cam_id:02d}"]
    missing = [k for k in need if k not in raw]
    if missing:
        raise KeyError(f"{path}: missing {missing}")
    r_rect = np.eye(4, dtype=np.float64)
    r_rect[:3, :3] = raw[need[1]].reshape(3, 3)
    w, h = (int(round(float(x))) for x in raw[need[2]][:2])
    return {"P_rect": raw[need[0]].reshape(3, 4), "R_rect": r_rect, "size": (w, h)}


def load_cam_to_velo(path: str) -> np.ndarray:
    """``calib_cam_to_velo.txt`` -> 4x4 ``T_cam0_velo`` (raw cam_0 -> velodyne)."""
    with open(path, "r") as f:
        vals = [float(x) for x in f.read().split()]
    if len(vals) != 12:
        raise ValueError(f"{path}: expected 12 numbers, got {len(vals)}")
    return _parse_rigid_3x4(np.asarray(vals))


def load_cam_to_pose(path: str) -> Dict[str, np.ndarray]:
    """``calib_cam_to_pose.txt`` -> {'image_00': ``T_cam0_pose`` 4x4, ...}."""
    out: Dict[str, np.ndarray] = {}
    with open(path, "r") as f:
        for line in f:
            key, _, rest = line.partition(":")
            vals = [float(x) for x in rest.split()]
            if len(vals) == 12:
                out[key.strip()] = _parse_rigid_3x4(np.asarray(vals))
    if not out:
        raise ValueError(f"{path}: no 3x4 entries")
    return out


def load_indexed_poses(path: str) -> Dict[int, np.ndarray]:
    """``poses.txt`` / ``cam0_to_world.txt`` -> {frame index: 4x4}.

    Both files are ``frame_index`` followed by 12 (3x4) or 16 (4x4) numbers and
    both are SPARSE: sequence 0010 has 3,026 rows covering frame indices
    1..3743 out of 3,836 frames, so a dict (not an array) is the right
    container and every consumer must check ``has_pose``.
    """
    data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if data.shape[1] not in (13, 17):
        raise ValueError(f"{path}: expected 13 or 17 columns, got {data.shape[1]}")
    out: Dict[int, np.ndarray] = {}
    for row in data:
        idx = int(round(row[0]))
        out[idx] = (_parse_rigid_3x4(row[1:13]) if data.shape[1] == 13
                    else row[1:17].reshape(4, 4).copy())
    return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def transform_points(T: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to (N, >=3) points -> (N, 3) float64."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("xyz must be (N, >=3)")
    return xyz[:, :3] @ T[:3, :3].T + T[:3, 3]


def project_points(xyz_velo: np.ndarray, P_rect: np.ndarray,
                   T_velo_rect: np.ndarray, img_w: int = IMG_W,
                   img_h: int = IMG_H
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project LiDAR-frame points into the rectified image.

    Returns ``(uv, mask, depth)``: ``uv`` (M, 2) float64 pixel coordinates of
    the kept points, ``mask`` (N,) bool selecting them in input order, ``depth``
    (M,) the homogeneous divisor w (= rectified-camera z for ``P_rect_00``,
    whose fourth column is zero).  No distortion model and no FOV pre-filter --
    see the module docstring.
    """
    xyz = np.asarray(xyz_velo, dtype=np.float64)[:, :3]
    n = xyz.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return np.zeros((0, 2)), mask, np.zeros(0)
    p_rect = transform_points(T_velo_rect, xyz)
    hom = p_rect @ P_rect[:, :3].T + P_rect[:, 3]
    w = hom[:, 2]
    idx = np.flatnonzero(w > 1e-6)
    if idx.size == 0:
        return np.zeros((0, 2)), mask, np.zeros(0)
    uv = hom[idx, :2] / w[idx, None]
    inside = (np.isfinite(uv).all(axis=1)
              & (uv[:, 0] >= 0) & (uv[:, 0] < img_w)
              & (uv[:, 1] >= 0) & (uv[:, 1] < img_h))
    mask[idx[inside]] = True
    return uv[inside], mask, w[idx[inside]]


def pixel_indices(uv: np.ndarray, img_w: int = IMG_W, img_h: int = IMG_H
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Float pixel -> (u_int, v_int) int64 via round-to-nearest, clipped."""
    u = np.clip(np.rint(uv[:, 0]), 0, img_w - 1).astype(np.int64)
    v = np.clip(np.rint(uv[:, 1]), 0, img_h - 1).astype(np.int64)
    return u, v


def nearest_per_pixel(u: np.ndarray, v: np.ndarray, depth: np.ndarray,
                      img_w: int) -> np.ndarray:
    """Boolean mask keeping only the closest return in each integer pixel.

    A 360 deg LiDAR sees through the camera frustum: a return behind a building
    corner still lands inside the image and would take that building's label.
    Keeping the nearest return per pixel removes exactly those cases at pixel
    resolution.  OFF by default (``--occlusion-filter none``) because neither
    E2-BKI nor the RELLIS precompute applies one; the choice is recorded in the
    frame-set fingerprint.  Measured effect: see the run report.
    """
    keys = v.astype(np.int64) * int(img_w) + u.astype(np.int64)
    order = np.lexsort((depth, keys))          # by pixel, then increasing depth
    first = np.ones(order.size, dtype=bool)
    if order.size:
        first[1:] = keys[order][1:] != keys[order][:-1]
    keep = np.zeros(order.size, dtype=bool)
    keep[order[first]] = True
    return keep


def world_transform(T_sensor_world: Dict[int, np.ndarray], index: int,
                    first_index: int) -> np.ndarray:
    """T_velo_bench[i] = inv(T_velo_world[first]) @ T_velo_world[i]."""
    return np.linalg.inv(T_sensor_world[first_index]) @ T_sensor_world[index]


# ---------------------------------------------------------------------------
# Sequence calibration
# ---------------------------------------------------------------------------

@dataclass
class SequenceCalib:
    """Everything needed to project and to place one KITTI-360 sequence.

    ``T_rect_world`` is the per-frame pose of the RECTIFIED cam_0 frame (the
    content of ``cam0_to_world.txt``, or the rebuild from ``poses.txt``);
    ``T_velo_world`` is it composed with the projection extrinsic and is what
    places a scan.  Both are sparse dicts keyed by frame index.
    """
    data_root: str
    seq: str
    P_rect: np.ndarray
    R_rect: np.ndarray
    T_cam0_velo: np.ndarray
    T_cam0_pose: np.ndarray
    pose_source: str
    T_rect_world: Dict[int, np.ndarray]
    T_velo_world: Dict[int, np.ndarray]
    img_w: int = IMG_W
    img_h: int = IMG_H
    timestamps: Dict[int, float] = field(default_factory=dict)
    correction: np.ndarray = field(default_factory=lambda: np.eye(4))   # of the camera only, the scans keep their place

    @property
    def T_velo_rect(self) -> np.ndarray:
        """Projection extrinsic: Velodyne -> rectified cam_0."""
        return self.correction @ self.R_rect @ np.linalg.inv(self.T_cam0_velo)

    @property
    def K(self) -> np.ndarray:
        return self.P_rect[:3, :3]

    def has_pose(self, index: int) -> bool:
        return int(index) in self.T_velo_world

    def T_velo_bench(self, index: int, first_index: int) -> np.ndarray:
        """Velodyne frame at ``index`` -> benchmark world frame."""
        return world_transform(self.T_velo_world, index, first_index)

    def stamp(self, index: int) -> float:
        return self.timestamps.get(int(index), float(index) / FRAME_RATE_HZ)


def load_sequence_calib(data_root: str, seq: str, cam_id: int = 0,
                        pose_source: str = "cam0_to_world") -> SequenceCalib:
    """Load the full calibration + pose chain of one sequence.

    ``pose_source``:
      ``cam0_to_world`` (default) reads ``<seq>/cam0_to_world.txt``, the
        dataset's own product, which is the pose of the RECTIFIED cam_0 frame.
      ``poses`` rebuilds it as ``poses.txt @ T_cam0_pose @ inv(R_rect)``.
    The two agree to 0.69 mm / 0.033 deg on sequence 0010 (module docstring).
    """
    if pose_source not in POSE_SOURCES:
        raise ValueError(f"pose_source must be one of {POSE_SOURCES}")
    root = os.path.expanduser(data_root)
    calib_dir = os.path.join(root, "calibration")
    pers = load_perspective(os.path.join(calib_dir, "perspective.txt"), cam_id)
    T_cam0_velo = load_cam_to_velo(os.path.join(calib_dir, "calib_cam_to_velo.txt"))
    cam_to_pose = load_cam_to_pose(os.path.join(calib_dir, "calib_cam_to_pose.txt"))
    T_cam0_pose = cam_to_pose["image_00"]
    sdir = seq_dir(root, seq)

    R_rect = pers["R_rect"]
    T_velo_rect = R_rect @ np.linalg.inv(T_cam0_velo)

    if pose_source == "cam0_to_world":
        T_rect_world = load_indexed_poses(os.path.join(sdir, "cam0_to_world.txt"))
    else:
        poses = load_indexed_poses(os.path.join(sdir, "poses.txt"))
        inv_rect = np.linalg.inv(R_rect)
        T_rect_world = {i: T @ T_cam0_pose @ inv_rect for i, T in poses.items()}
    # p_world = T_rect_world @ (T_velo_rect @ p_velo): the projection extrinsic
    # is the RIGHT factor.  See the module docstring.
    T_velo_world = {i: T @ T_velo_rect for i, T in T_rect_world.items()}

    ts_path = os.path.join(sdir, "velodyne_points", "timestamps.txt")
    timestamps = load_timestamps(ts_path) if os.path.isfile(ts_path) else {}

    w, h = pers["size"]
    return SequenceCalib(data_root=root, seq=sequence_dirname(seq),
                         P_rect=pers["P_rect"], R_rect=R_rect,
                         T_cam0_velo=T_cam0_velo, T_cam0_pose=T_cam0_pose,
                         pose_source=pose_source, T_rect_world=T_rect_world,
                         T_velo_world=T_velo_world, img_w=w, img_h=h,
                         timestamps=timestamps)


def compensate_motion(calib: SequenceCalib, xyz_velo: np.ndarray, index: int) -> np.ndarray:
    """Points of a raw scan at the time of its image.

    KITTI-360 stores the scans as measured. A turn takes one frame interval, the LiDAR turns clockwise and the image is
    taken when it looks straight ahead, so a point at azimuth a (to the left) was measured a / (2 pi) intervals earlier.
    The motion of the interval comes from the poses of the frame and the next one, or of the one before.
    """
    from scipy.spatial.transform import Rotation
    a, b = (index, index + 1) if calib.has_pose(index + 1) else (index - 1, index)
    xyz = np.asarray(xyz_velo, dtype=np.float64)
    if not (calib.has_pose(a) and calib.has_pose(b)):
        return xyz
    step = np.linalg.inv(calib.T_velo_world[a]) @ calib.T_velo_world[b]
    when = -np.arctan2(xyz[:, 1:2], xyz[:, :1]) / (2.0 * np.pi)
    return Rotation.from_rotvec(when * Rotation.from_matrix(step[:3, :3]).as_rotvec()).apply(xyz) + when * step[:3, 3]


def list_frames(data_root: str, seq: str, calib: Optional[SequenceCalib] = None,
                annotated_only: bool = True) -> List[int]:
    """Frame indices usable for the benchmark: annotation + scan + image + pose."""
    root = os.path.expanduser(data_root)
    if annotated_only:
        cand = annotated_frames(root, seq)
    else:
        cand = sorted(
            int(os.path.splitext(os.path.basename(p))[0])
            for p in glob.glob(os.path.join(seq_dir(root, seq),
                                            "velodyne_points", "data", "*.bin")))
    out = []
    for i in cand:
        if not os.path.isfile(scan_path(root, seq, i)):
            continue
        if not os.path.isfile(image_path(root, seq, i)):
            continue
        if calib is not None and not calib.has_pose(i):
            continue
        out.append(i)
    return out


def project_scan(calib: SequenceCalib, xyz_velo: np.ndarray, index: int,
                 first_index: int, min_range: float = 0.0,
                 max_range: float = 0.0, occlusion_filter: str = "none"
                 ) -> Dict[str, np.ndarray]:
    """Range gate -> projection -> (optional) z-buffer -> benchmark world frame.

    Returns ``mask`` (N,) bool of kept returns, ``uv`` (M, 2), ``depth`` (M,),
    ``xyz_world`` (M, 3) float32 in the benchmark world frame, ``origin`` (3,)
    float32 sensor origin in that frame, and the ``n_range`` / ``n_image``
    counters (``n_image`` = before the occlusion filter).
    """
    if occlusion_filter not in OCCLUSION_FILTERS:
        raise ValueError(f"occlusion_filter must be one of {OCCLUSION_FILTERS}")
    xyz = np.asarray(xyz_velo, dtype=np.float64)[:, :3]
    rng = np.linalg.norm(xyz, axis=1)
    keep = rng >= float(min_range)
    if max_range and max_range > 0:
        keep &= rng <= float(max_range)
    n_range = int(keep.sum())
    uv, m_sub, depth = project_points(xyz[keep], calib.P_rect, calib.T_velo_rect,
                                      calib.img_w, calib.img_h)
    n_image = int(m_sub.sum())
    if occlusion_filter == "zbuffer" and n_image:
        u, v = pixel_indices(uv, calib.img_w, calib.img_h)
        vis = nearest_per_pixel(u, v, depth, calib.img_w)
        m_sub = m_sub.copy()
        m_sub[np.flatnonzero(m_sub)[~vis]] = False
        uv, depth = uv[vis], depth[vis]
    mask = np.zeros(xyz.shape[0], dtype=bool)
    mask[np.flatnonzero(keep)[m_sub]] = True
    T_bw = calib.T_velo_bench(index, first_index)
    xyz_world = transform_points(T_bw, xyz[mask]).astype(np.float32)
    return {"mask": mask, "uv": uv, "depth": depth, "xyz_world": xyz_world,
            "origin": T_bw[:3, 3].astype(np.float32),
            "n_range": n_range, "n_image": n_image}


def gt_at_pixels(data_root: str, seq: str, frame: int, u: np.ndarray,
                 v: np.ndarray, label_map: str = DEFAULT_LABEL_MAP) -> np.ndarray:
    """urban11 reference label at the projected pixels (255 = ignore)."""
    import cv2

    path = semantic_path(os.path.expanduser(data_root), seq, frame)
    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if ids is None:
        raise ValueError(f"cannot read {path}")
    if ids.ndim == 3:
        ids = ids[..., 0]
    return semantic_to_urban11(ids[v, u].astype(np.int64), label_map)


__all__ = [
    "DEFAULT_DATA_ROOT", "FRAME_RATE_HZ", "IMG_H", "IMG_W",
    "NUM_URBAN11_CLASSES", "OCCLUSION_FILTERS", "POSE_SOURCES",
    "URBAN11_IGNORE_INDEX", "URBAN11_NAMES", "URBAN11_PALETTE",
    "SequenceCalib", "gt_at_pixels", "image_path", "list_frames",
    "load_cam_to_pose", "load_cam_to_velo", "load_indexed_poses",
    "load_perspective", "load_scan", "load_sequence_calib", "load_timestamps",
    "nearest_per_pixel", "pixel_indices", "project_points", "project_scan",
    "scan_path", "seq_dir", "transform_points", "world_transform",
]
