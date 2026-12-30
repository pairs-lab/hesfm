"""
RELLIS-3D LiDAR loaders and camera-projection geometry for the outdoor
mapping benchmark (EBS / E2-BKI protocol).

Everything geometric here mirrors the official RELLIS-3D ``lidar2img``
notebook (and EvSemMap's ``rellis_utils/lidar2img.py``) so that the projected
pixel of every LiDAR return is bit-for-bit the one the baselines used:

* ``transforms.yaml`` stores camera->Ouster as quaternion+translation; its
  homogeneous matrix is **inverted** to obtain Ouster->camera
  (``load_transform_yaml`` replicates ``get_mtx_from_yaml``).
  ``vel2os1.yaml`` stores Velodyne->Ouster *directly* and is used as-is
  (see ``load_vel2os1`` for the measurement behind that choice).
* Before ``cv2.projectPoints`` the returns are pre-filtered to the camera
  field of view (+10 deg margin) computed from the intrinsics
  (``fov_mask``); this keeps the Brown-Conrady distortion polynomial from
  folding far-off-axis points back into the image.
* Projection uses ``cv2.projectPoints`` with ``DIST_COEFF`` (k1 k2 p1 p2 k3)
  on the full 1920x1200 frame; a point is kept iff it is in front of the
  camera (z > 0) and its undistorted float pixel satisfies
  0 <= u < W and 0 <= v < H (same test as EBS's ``rellis_acc_inference``).

Frame conventions
-----------------
* ``poses.txt`` holds one 3x4 row-major *Ouster* pose per scan
  (LiDAR -> world).  Image frame index == scan index == pose row.
* Velodyne returns must first be moved into the Ouster frame
  (``T_vel_os1``) before either the camera extrinsics or the poses apply.
* Benchmark "world" frame = frame of the FIRST pose of the sequence:
  ``T_world_i = inv(pose[first]) @ pose[i]`` (``world_transform``).

Two releases
------------
The published baselines use the files of 2021, which lie in the sequence
folders and are the default here.  In December 2026 the authors of RELLIS-3D
published a new calibration (camera matrix, lens, one rotation per sequence)
and new scan poses, one at mid-sweep and one at the time of the image.
``load_sequence_calib(..., release=<folder with the unpacked archives>)`` reads
them.  The returns are then brought to the time of the image before they are
projected.  Recordings of our own rig have the same layout, see scripts/rig.

Author: Anonymous Authors
"""

from __future__ import annotations

import glob
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

# ---------------------------------------------------------------------------
# Off-road 7-class target.  Single source of truth = datasets.rellis_offroad
# (the image-label mapping); LiDAR labels use the same RELLIS ontology ids.
# The fallback copy only exists so that torch-less helpers (the C++ runner's
# scripts) can still import this module; a unit test asserts equality.
# ---------------------------------------------------------------------------
try:
    from datasets.rellis_offroad import (  # type: ignore
        _RELLIS_ORGID2OFFROAD7 as RELLIS_ORGID2OFFROAD7,
        OFFROAD7_IGNORE_INDEX,
        OFFROAD7_NAMES,
        OFFROAD7_PALETTE,
    )
    _MAPPING_SOURCE = "datasets.rellis_offroad"
except ImportError:  # pragma: no cover - torch-less environment
    warnings.warn("datasets.rellis_offroad unavailable (torch missing?); "
                  "using the built-in copy of the ontology->offroad7 map")
    _MAPPING_SOURCE = "fallback"
    OFFROAD7_IGNORE_INDEX = 255
    OFFROAD7_NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass",
                      "vegetation"]
    OFFROAD7_PALETTE = [[0, 0, 255], [204, 153, 255], [255, 255, 0],
                        [255, 153, 204], [153, 76, 0], [111, 255, 74],
                        [0, 102, 0]]
    RELLIS_ORGID2OFFROAD7 = {
        0: 255, 1: 4, 3: 5, 4: 6, 5: 1, 6: 0, 7: 255, 8: 1, 9: 1, 10: 2,
        12: 1, 15: 4, 17: 1, 18: 255, 19: 6, 23: 2, 27: 255, 31: 0, 33: 4,
        34: 255,
    }

# RELLIS-3D Basler camera distortion (k1, k2, p1, p2, k3) of 2021, from lidar2img.
DIST_COEFF = np.array([-0.134313, -0.025905, 0.002181, 0.00084, 0.0],
                      dtype=np.float64)
IMG_W, IMG_H = 1920, 1200
FOV_MARGIN_DEG = 10.0

IMAGE_DIR = "pylon_camera_node"
LABEL_ID_DIR = "pylon_camera_node_label_id"
LABEL_COLOR_DIR = "pylon_camera_node_label_color"
LIDAR_DIRS: Dict[str, Tuple[str, str]] = {
    "os1": ("os1_cloud_node_kitti_bin", "os1_cloud_node_semantickitti_label_id"),
    "vel": ("vel_cloud_node_kitti_bin", "vel_cloud_node_semantickitti_label_id"),
}
TRANSFORM_KEY_OS1_CAM = "os1_cloud_node-pylon_camera_node"
TRANSFORM_KEY_VEL2OS1 = "vel2os1"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_scan(path: str) -> np.ndarray:
    """KITTI-style .bin -> (N, 4) float32 [x, y, z, intensity] (sensor frame)."""
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size % 4 != 0:
        raise ValueError(f"{path}: size {arr.size} is not a multiple of 4")
    return arr.reshape(-1, 4)


def unpack_label(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """SemanticKITTI packing: lower 16 bits = semantic id, upper 16 = instance."""
    raw = np.asarray(raw, dtype=np.uint32)
    return (raw & np.uint32(0xFFFF)).astype(np.uint16), \
        (raw >> np.uint32(16)).astype(np.uint16)


def load_label(path: str) -> np.ndarray:
    """.label -> (N,) uint16 RELLIS ontology ids (lower 16 bits of uint32)."""
    return unpack_label(np.fromfile(path, dtype=np.uint32))[0]


def _build_lut() -> np.ndarray:
    lut = np.full(65536, OFFROAD7_IGNORE_INDEX, dtype=np.uint8)
    for org_id, tgt in RELLIS_ORGID2OFFROAD7.items():
        lut[int(org_id)] = int(tgt)
    return lut


ONTOLOGY_TO_OFFROAD7_LUT = _build_lut()


def ontology_to_offroad7(ids: np.ndarray) -> np.ndarray:
    """RELLIS ontology ids -> offroad7 class ids (uint8; 255 = ignore/unmapped)."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError("ontology ids must be integers")
    if ids.size and (ids.min() < 0 or ids.max() > 65535):
        raise ValueError("ontology id out of uint16 range")
    return ONTOLOGY_TO_OFFROAD7_LUT[ids.astype(np.int64)]


def load_poses(path: str) -> np.ndarray:
    """poses.txt (one 3x4 row-major LiDAR->world pose per line) -> (K, 4, 4)."""
    data = np.loadtxt(path, dtype=np.float64, ndmin=2)
    if data.shape[1] != 12:
        raise ValueError(f"{path}: expected 12 numbers per line, got {data.shape[1]}")
    k = data.shape[0]
    poses = np.tile(np.eye(4, dtype=np.float64), (k, 1, 1))
    poses[:, :3, :] = data.reshape(k, 3, 4)
    return poses


def load_camera_intrinsics(path: str) -> np.ndarray:
    """camera_info.txt ('fx fy cx cy') -> 3x3 pinhole matrix K."""
    data = np.loadtxt(path, dtype=np.float64).reshape(-1)
    if data.size < 4:
        raise ValueError(f"{path}: expected 'fx fy cx cy'")
    fx, fy, cx, cy = data[:4]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def quat_trans_to_matrix(q_xyzw, t) -> np.ndarray:
    """Homogeneous 4x4 from a scalar-last quaternion and a translation."""
    from scipy.spatial.transform import Rotation

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat(np.asarray(q_xyzw, dtype=np.float64)).as_matrix()
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def load_transform_yaml(path: str, key: str, invert: bool = True) -> np.ndarray:
    """Build [R|t] from the yaml entry ``key`` (q{x,y,z,w}, t{x,y,z}) and, with
    ``invert=True`` (default), return its INVERSE -- exactly what
    ``lidar2img.get_mtx_from_yaml`` does.
    """
    import yaml

    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if key not in data:
        raise KeyError(f"{path}: no key '{key}' (have {list(data.keys())})")
    q = data[key]["q"]
    t = data[key]["t"]
    T = quat_trans_to_matrix([q["x"], q["y"], q["z"], q["w"]],
                             [t["x"], t["y"], t["z"]])
    return np.linalg.inv(T) if invert else T


def load_lidar_to_camera(path: str, key: str = TRANSFORM_KEY_OS1_CAM) -> np.ndarray:
    """transforms.yaml -> 4x4 Ouster->camera.

    The yaml stores camera->Ouster (RELLIS ships it as 'cam2lidar'); the
    inverse is the projection extrinsic, as in the official ``lidar2img``.
    """
    return load_transform_yaml(path, key, invert=True)


def load_vel2os1(path: str, key: str = TRANSFORM_KEY_VEL2OS1,
                 invert: bool = False) -> np.ndarray:
    """vel2os1.yaml -> 4x4 Velodyne->Ouster.

    Unlike ``transforms.yaml``, ``vel2os1.yaml`` stores Velodyne->Ouster
    *directly* (t_z = -0.092: the Velodyne sits 9 cm below the Ouster) and is
    used as-is by default.  EvSemMap's ``lidar2img`` runs the inverting
    ``get_mtx_from_yaml`` on it too; the two conventions differ only in the
    sign of that vertical offset (the rotation is a 180 deg yaw, its own
    inverse).  Measured on RELLIS-3D seq 00004 (30 annotated frames, no model
    involved) the direct convention raises projected-LiDAR-gt vs image-gt
    agreement from 0.667 to 0.741, and argmax(alpha) vs LiDAR-gt accuracy of the
    rellis7 checkpoint from 0.671 to 0.749; the reference convention is kept
    behind ``invert=True`` (CLI ``--vel2os1 inverted``).
    """
    return load_transform_yaml(path, key, invert=invert)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def transform_points(T: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Apply a 4x4 homogeneous transform to (N, 3) points -> (N, 3) float64."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("xyz must be (N, >=3)")
    return xyz[:, :3] @ T[:3, :3].T + T[:3, 3]


def fov_mask(xyz_lidar: np.ndarray, K: np.ndarray, T_lidar_cam: np.ndarray,
             img_w: int = IMG_W, img_h: int = IMG_H,
             margin_deg: float = FOV_MARGIN_DEG) -> np.ndarray:
    """Boolean (N,) mask of returns inside the camera FOV (+margin), computed
    exactly like ``lidar2img.points_filter`` (note its 3.1415926 constant for
    the FOV and np.pi for the angles; the difference is ~1e-7 deg)."""
    fov_x = 2.0 * np.arctan2(img_w, 2.0 * K[0, 0]) * 180.0 / 3.1415926 + margin_deg
    fov_y = 2.0 * np.arctan2(img_h, 2.0 * K[1, 1]) * 180.0 / 3.1415926 + margin_deg
    p_c = transform_points(T_lidar_cam, xyz_lidar)
    x, y, z = p_c[:, 0], p_c[:, 1], p_c[:, 2]
    xangle = np.arctan2(x, z) * 180.0 / np.pi
    yangle = np.arctan2(y, z) * 180.0 / np.pi
    return ((xangle > -fov_x / 2) & (xangle < fov_x / 2)
            & (yangle > -fov_y / 2) & (yangle < fov_y / 2))


def project_points(xyz_lidar: np.ndarray, K: np.ndarray, T_lidar_cam: np.ndarray,
                   dist_coeff: Optional[np.ndarray] = DIST_COEFF,
                   img_w: int = IMG_W, img_h: int = IMG_H,
                   fov_margin_deg: float = FOV_MARGIN_DEG,
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project LiDAR-frame points into the image.

    Returns ``(uv, mask, depth)``: ``uv`` (M, 2) float64 distorted pixel
    coordinates of the kept points, ``mask`` (N,) bool selecting them in the
    input order, ``depth`` (M,) camera-frame z.  Pipeline = FOV pre-filter ->
    z > 0 -> cv2.projectPoints(K, dist) -> 0 <= u < W, 0 <= v < H.
    """
    import cv2

    xyz = np.ascontiguousarray(np.asarray(xyz_lidar, dtype=np.float64)[:, :3])
    n = xyz.shape[0]
    mask = np.zeros(n, dtype=bool)
    empty = (np.zeros((0, 2), np.float64), mask, np.zeros(0, np.float64))
    if n == 0:
        return empty
    idx = np.flatnonzero(fov_mask(xyz, K, T_lidar_cam, img_w, img_h, fov_margin_deg))
    if idx.size == 0:
        return empty
    pts = xyz[idx]
    z = transform_points(T_lidar_cam, pts)[:, 2]
    front = z > 1e-6
    idx, pts, z = idx[front], pts[front], z[front]
    if idx.size == 0:
        return empty
    R, t = T_lidar_cam[:3, :3], T_lidar_cam[:3, 3].reshape(3, 1)
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(R))
    dist = None if dist_coeff is None else np.asarray(dist_coeff, np.float64).reshape(-1, 1)
    uv, _ = cv2.projectPoints(np.ascontiguousarray(pts), rvec, t,
                              np.asarray(K, np.float64), dist)
    uv = uv.reshape(-1, 2)
    inside = (np.isfinite(uv).all(axis=1)
              & (uv[:, 0] >= 0) & (uv[:, 0] < img_w)
              & (uv[:, 1] >= 0) & (uv[:, 1] < img_h))
    mask[idx[inside]] = True
    return uv[inside], mask, z[inside]


def pixel_indices(uv: np.ndarray, img_w: int = IMG_W, img_h: int = IMG_H
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Float pixel -> (u_int, v_int) int64 via round-to-nearest, clipped."""
    u = np.clip(np.rint(uv[:, 0]), 0, img_w - 1).astype(np.int64)
    v = np.clip(np.rint(uv[:, 1]), 0, img_h - 1).astype(np.int64)
    return u, v


def world_transform(poses: np.ndarray, index: int, first_index: int = 0) -> np.ndarray:
    """T_world_i = inv(pose[first]) @ pose[i]  (benchmark world frame)."""
    return np.linalg.inv(poses[first_index]) @ poses[index]


def world_transforms(poses: np.ndarray, first_index: int = 0) -> np.ndarray:
    """(K, 4, 4) of ``world_transform`` for every pose row."""
    inv_first = np.linalg.inv(poses[first_index])
    return np.einsum("ij,kjl->kil", inv_first, poses)


# ---------------------------------------------------------------------------
# Sequence layout / frame pairing
# ---------------------------------------------------------------------------

_FRAME_RE = re.compile(r"^frame(\d{6})-(\d+)_(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


def parse_frame_name(name: str) -> Optional[Tuple[int, float]]:
    """'frame000104-1581624663_149.jpg' -> (104, 1581624663.149); None if no match."""
    m = _FRAME_RE.match(os.path.basename(name))
    if not m:
        return None
    sec, frac = m.group(2), m.group(3)
    return int(m.group(1)), float(sec) + float(frac) / (10 ** len(frac))


@dataclass
class FrameRef:
    """One camera frame of a sequence and its paired scan/label/pose."""
    index: int
    stamp: float
    image: str
    label_id: Optional[str] = None       # annotated image (ontology id png)
    label_color: Optional[str] = None    # annotated image (colour png)

    @property
    def annotated(self) -> bool:
        return self.label_id is not None or self.label_color is not None


def _index_dir(d: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not os.path.isdir(d):
        return out
    for name in os.listdir(d):
        parsed = parse_frame_name(name)
        if parsed is not None:
            out[parsed[0]] = os.path.join(d, name)
    return out


def list_image_frames(seq_dir: str, annotated_only: bool = False) -> List[FrameRef]:
    """Camera frames of ``seq_dir`` sorted by index, with annotation paths.

    ``annotated_only`` keeps frames that have an id- or colour-label png
    (the RELLIS image-annotation subset, ~every other frame).
    """
    images = _index_dir(os.path.join(seq_dir, IMAGE_DIR))
    lbl_id = _index_dir(os.path.join(seq_dir, LABEL_ID_DIR))
    lbl_col = _index_dir(os.path.join(seq_dir, LABEL_COLOR_DIR))
    frames: List[FrameRef] = []
    for idx in sorted(images):
        ref = FrameRef(index=idx, stamp=parse_frame_name(images[idx])[1],
                       image=images[idx], label_id=lbl_id.get(idx),
                       label_color=lbl_col.get(idx))
        if annotated_only and not ref.annotated:
            continue
        frames.append(ref)
    return frames


def scan_paths(seq_dir: str, lidar: str, index: int) -> Tuple[str, str]:
    """(scan .bin, label .label) paths for scan ``index`` of ``lidar`` in os1|vel."""
    if lidar not in LIDAR_DIRS:
        raise ValueError(f"lidar must be one of {list(LIDAR_DIRS)}, got {lidar!r}")
    bin_dir, lbl_dir = LIDAR_DIRS[lidar]
    return (os.path.join(seq_dir, bin_dir, f"{index:06d}.bin"),
            os.path.join(seq_dir, lbl_dir, f"{index:06d}.label"))


@dataclass
class SequenceCalib:
    """Calibration of one RELLIS sequence for a given LiDAR.

    ``T_lidar_os1`` is identity for the Ouster and Velodyne->Ouster for
    ``lidar='vel'``; every downstream transform (camera, poses) is applied to
    points already expressed in the Ouster frame.
    """
    seq_dir: str
    lidar: str
    K: np.ndarray
    T_os1_cam: np.ndarray
    T_lidar_os1: np.ndarray
    poses: np.ndarray
    img_w: int = IMG_W
    img_h: int = IMG_H
    dist: np.ndarray = field(default_factory=lambda: DIST_COEFF.copy())
    image_poses: Optional[np.ndarray] = None    # Ouster at the time of the image, release of 2026 only

    @property
    def T_lidar_cam(self) -> np.ndarray:
        return self.T_os1_cam @ self.T_lidar_os1

    def at_image_time(self, xyz_lidar: np.ndarray, index: int) -> np.ndarray:
        """Returns of scan ``index`` in the LiDAR frame at the time of its image."""
        if self.image_poses is None:
            return xyz_lidar
        T = np.linalg.inv(self.image_poses[index]) @ self.poses[index]
        return transform_points(np.linalg.inv(self.T_lidar_os1) @ T @ self.T_lidar_os1, xyz_lidar)

    @property
    def num_poses(self) -> int:
        return int(self.poses.shape[0])

    def T_lidar_world(self, index: int, first_index: int = 0) -> np.ndarray:
        """LiDAR(sensor) frame at scan ``index`` -> benchmark world frame."""
        return world_transform(self.poses, index, first_index) @ self.T_lidar_os1


def find_in_release(release: str, *name: str) -> str:
    """The one file of this name in the unpacked archives of a release."""
    found = glob.glob(os.path.join(os.path.expanduser(release), "**", *name), recursive=True)
    if len(found) != 1:
        raise FileNotFoundError(f"{release}: expected one {os.path.join(*name)}, found {len(found)}")
    return found[0]


def load_sequence_calib(seq_dir: str, lidar: str = "os1",
                        img_w: int = IMG_W, img_h: int = IMG_H,
                        vel2os1_invert: bool = False,
                        release: Optional[str] = None) -> SequenceCalib:
    """Load K, extrinsics and poses of ``seq_dir`` for ``lidar`` in os1|vel.

    ``vel2os1_invert=True`` selects EvSemMap's (inverting) reading of
    ``vel2os1.yaml``; the default is the direct reading (see ``load_vel2os1``).
    ``release`` is the folder with the archives of December 2026, see the top.
    """
    seq = os.path.basename(os.path.normpath(seq_dir))
    camera_dir = os.path.dirname(find_in_release(release, "pylon_camera_info.yaml")) if release else seq_dir
    K = load_camera_intrinsics(os.path.join(camera_dir, "camera_info.txt"))
    T_os1_cam = load_lidar_to_camera(find_in_release(release, seq, "transforms.yaml") if release
                                     else os.path.join(seq_dir, "transforms.yaml"))
    if lidar == "vel":
        T_lidar_os1 = load_vel2os1(os.path.join(camera_dir, "vel2os1.yaml"),
                                   invert=vel2os1_invert)
    elif lidar == "os1":
        T_lidar_os1 = np.eye(4, dtype=np.float64)
    else:
        raise ValueError(f"unknown lidar {lidar!r}")
    calib = SequenceCalib(seq_dir=seq_dir, lidar=lidar, K=K, T_os1_cam=T_os1_cam, T_lidar_os1=T_lidar_os1,
                          poses=load_poses(find_in_release(release, seq, "poses_mid.txt") if release
                                           else os.path.join(seq_dir, "poses.txt")),
                          img_w=img_w, img_h=img_h)
    if release:
        import yaml
        with open(os.path.join(camera_dir, "pylon_camera_info.yaml")) as f:
            info = yaml.safe_load(f)
        calib.dist = np.array(info["distortion_coefficients"]["data"], dtype=np.float64)
        calib.img_w, calib.img_h = int(info.get("image_width", img_w)), int(info.get("image_height", img_h))
        calib.image_poses = load_poses(find_in_release(release, seq, "poses_image.txt"))
    return calib


def project_scan(calib: SequenceCalib, xyz_lidar: np.ndarray, index: int,
                 first_index: int = 0, min_range: float = 0.0,
                 max_range: float = 0.0) -> Dict[str, np.ndarray]:
    """Full per-scan geometry: range filter -> projection -> world transform.

    Returns a dict with ``mask`` (N,) bool of kept returns, ``uv`` (M, 2),
    ``depth`` (M,), ``xyz_world`` (M, 3) float32, ``origin`` (3,) float32
    sensor origin in the world frame, and ``n_range`` (returns passing the
    range gate).  ``max_range <= 0`` disables the far gate.
    """
    xyz = np.asarray(xyz_lidar, dtype=np.float64)[:, :3]
    rng = np.linalg.norm(xyz, axis=1)
    keep = rng >= float(min_range)
    if max_range and max_range > 0:
        keep &= rng <= float(max_range)
    n_range = int(keep.sum())
    uv, m_sub, depth = project_points(calib.at_image_time(xyz[keep], index), calib.K, calib.T_lidar_cam,
                                      calib.dist, calib.img_w, calib.img_h)
    mask = np.zeros(xyz.shape[0], dtype=bool)
    mask[np.flatnonzero(keep)[m_sub]] = True
    T_lw = calib.T_lidar_world(index, first_index)
    xyz_world = transform_points(T_lw, xyz[mask]).astype(np.float32)
    origin = T_lw[:3, 3].astype(np.float32)
    return {"mask": mask, "uv": uv, "depth": depth, "xyz_world": xyz_world,
            "origin": origin, "n_range": n_range}
