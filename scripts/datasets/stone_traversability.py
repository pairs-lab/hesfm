"""
STONE traversability: camera RGB -> 3-class traversability labels, derived from
the released voxel ground truth (no 2D annotation exists in STONE).

STONE ships six 1920x1200 cameras (CAM_BACK is 1904x1200), a 128-beam LiDAR and
a per-keyframe occupancy volume `gts/<scene>/<token>/labels.npz['label']`,
200x200x16 uint8 on a **0.4 m** grid over [-40,-40,-1]..[40,40,5.4] in the
**ego** frame.  There are no image labels, so 2D supervision is *derived*:

    LiDAR point (lidar frame)
      --lidar2ego-->  ego frame  --voxel lookup-->  class in {0,1,2,3,255}
      --sensor2lidar^-1, cam_intrinsic-->  pixel (u, v)

Verified on this release (see the run notes), not assumed:

* the grid is in the **ego** frame with axis order (x, y, z): the ego-frame
  lookup leaves 1.6-28.8 % of in-grid returns on `255`, the lidar-frame lookup
  leaves 51-77 %, and a (y, x, z) transpose leaves 21-54 %;
* 9.9 % of a scan gets no usable label (out of grid, `255` ignore, or `0` free);
* a scan is 230,400 points and ~41 k of them land inside one image with a
  label in {1,2,3}, i.e. **~1.8 % of the pixels** of that image.

Class ids are STONE's OWN voxel ids, so the head plugs into
`benchmark/stone_precompute.py` (4-class `.hbf`) and `benchmark/stone_eval.py`
(mIoU over {1,2,3}, free excluded -- STONE's Table II convention) with no remap:

    0 noise / free            NEVER supervised from an image; see below
    1 flat.driveable_surface  traversable
    2 flat.other              potentially traversable
    3 terrain.non_drivable    non-traversable
    255                       ignore (out of grid, GT 255, free, occluded)

Two label sources, same geometry, selected by `labels_dir`:

* **precomputed** (recommended): `scripts/benchmark/stone_precompute_labels.py`
  writes one `.npz` per image holding the projected point list `(u, v, c)` as
  (uint16, uint16, uint8), ~75 KiB per image.  A *point list* is stored rather
  than a sparse PNG because the label must survive `ds_factor` and scale
  jitter: nearest-neighbour resizing a sparse mask by 2 throws away ~3/4 of the
  supervision, while scattering the point list **after** the geometric
  transform keeps every point at every scale.
* **on the fly** (`labels_dir=None`): derive per sample.  Measured 23 ms to read
  the 4.6 MB scan + 3 ms for the npz + 11 ms to project, so it keeps up with the
  GPU, but it re-reads 4.6 MB per sample (~114 GB per epoch at stride 10) and
  re-derives the same labels every epoch.  Use it for smoke tests.

Geometry/augmentation helpers are imported from `rellis_offroad` rather than
re-implemented, so STONE and RELLIS get bit-identical crop/flip/jitter
behaviour.
"""

from __future__ import annotations

import os
import pickle
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils import data
import torchvision.transforms.functional as TF

try:  # package-relative when imported as datasets.stone_traversability
    from .rellis_offroad import (
        _IMAGENET_MEAN, _IMAGENET_STD, photometric_jitter, sample_scale,
    )
except ImportError:  # direct execution / sys.path-style import
    from rellis_offroad import (  # type: ignore
        _IMAGENET_MEAN, _IMAGENET_STD, photometric_jitter, sample_scale,
    )


# --------------------------------------------------------------------------- #
# Released grid + taxonomy
# --------------------------------------------------------------------------- #
# The RELEASED grid (gts/*/labels.npz is (200,200,16) uint8 on every one of the
# 50,878 frames).  STONE's *paper* says 0.2 m over +-25.6 m, i.e. 256x256x32;
# the two disagree and the released files decide it.  Anything reported from
# this loader must say "released grid".
STONE_PC_MIN = np.array([-40.0, -40.0, -1.0], dtype=np.float32)
STONE_VOXEL = 0.4
STONE_GRID = (200, 200, 16)

# The class ids are STONE's OWN voxel ids, deliberately: `benchmark/
# stone_precompute.py` writes a 4-class `.hbf` payload and `benchmark/
# stone_eval.py` scores with CLASS_NAMES = [free, traversable, potentially,
# non_traversable] and mIoU over {1,2,3}.  A 3-class head would need an index
# remap in between, which stone_precompute refuses by default; a 4-class head
# whose ids ARE the voxel ids drops straight in.
#
# Class 0 (free) is NEVER supervised: a LiDAR return means a surface, so a
# return whose voxel reads `0` is a GT contradiction, not evidence of free
# space (1.2-2.8 % of in-grid returns, measured).  Those go to ignore, class 0
# gets zero training pixels, and the trainer handles a zero-support class
# already -- exactly as it does for RELLIS' `unpaved`.
STONE4_IGNORE_INDEX = 255
STONE4_NAMES = ["free", "traversable", "potentially_traversable",
                "non_traversable"]
STONE4_PALETTE = [
    [60, 60, 60],      # 0 free -- never predicted from an image
    [0, 200, 0],       # 1 traversable
    [255, 200, 0],     # 2 potentially traversable
    [220, 0, 0],       # 3 non-traversable
]
# voxel id -> class id (identity on 1..3; 0 free and 255 both -> ignore)
VOXEL2STONE4 = np.full(256, STONE4_IGNORE_INDEX, dtype=np.uint8)
VOXEL2STONE4[1] = 1
VOXEL2STONE4[2] = 2
VOXEL2STONE4[3] = 3

# Backwards-compatible aliases (the module was briefly 3-class).
TRAV3_IGNORE_INDEX = STONE4_IGNORE_INDEX
TRAV3_NAMES = STONE4_NAMES
TRAV3_PALETTE = STONE4_PALETTE

STONE_CAMERAS = (
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
)
SPLIT_PKL = {
    "train": "bevdetv2-nuscenes_infos_train.pkl",
    "val": "bevdetv2-nuscenes_infos_val.pkl",
}
_PATH_PREFIXES = ("./data/STONE_nus_dataset/", "data/STONE_nus_dataset/", "./")


# --------------------------------------------------------------------------- #
# Paths, poses, projection
# --------------------------------------------------------------------------- #
def resolve(root: str, path: str) -> str:
    """Turn an info-dict path ('data/STONE_nus_dataset/samples/...') into a file."""
    p = path
    for pref in _PATH_PREFIXES:
        if p.startswith(pref):
            p = p[len(pref):]
            break
    return os.path.join(os.path.expanduser(root), p)


def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    """nuScenes (w, x, y, z) unit quaternion -> 3x3 rotation."""
    w, x, y, z = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def load_infos(root: str, split: str) -> List[dict]:
    """The official split list (`infos` of the bevdetv2 pkl), in file order."""
    if split not in SPLIT_PKL:
        raise ValueError(f"split must be one of {sorted(SPLIT_PKL)}, got {split!r}")
    with open(os.path.join(os.path.expanduser(root), SPLIT_PKL[split]), "rb") as fh:
        return pickle.load(fh)["infos"]


def scene_names(infos: Sequence[dict]) -> List[str]:
    """Sorted, unique scene names of an info list."""
    return sorted({i["scene_name"] for i in infos})


def holdout_scenes(root: str, n: int, split: str = "train") -> List[str]:
    """
    The last `n` scene names of a split, as a recipe-selection holdout.

    STONE publishes only train and val, so tuning on `val` is selection on the
    set the table is scored on.  Carve this holdout out of **train** instead,
    pick the recipe and the epoch on it, and read `val` once at the end.
    Deterministic (sorted by name), so two runs agree without a seed.
    """
    return scene_names(load_infos(root, split))[-int(n):] if n > 0 else []


def stride_infos(infos: Sequence[dict], stride: int) -> List[dict]:
    """
    Keep every `stride`-th keyframe **within each scene**, in timestamp order.

    STONE's keyframes are 10.01 Hz and the platform moves 0.059 m between them
    (median), so consecutive keyframes are near-duplicates: a stride is a
    redundancy cut, not a data cut.  Striding per scene (not over the flat list)
    keeps every scene represented.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    by_scene: Dict[str, List[dict]] = {}
    for i in infos:
        by_scene.setdefault(i["scene_name"], []).append(i)
    out: List[dict] = []
    for scene in sorted(by_scene):
        rows = sorted(by_scene[scene], key=lambda r: r["timestamp"])
        out.extend(rows[::stride])
    return out


def point_labels(root: str, info: dict, xyz: np.ndarray) -> np.ndarray:
    """
    Per-point contiguous traversability class (uint8, 255 = ignore).

    `xyz` is Nx3 in the **LiDAR** frame; the lookup happens in the ego frame.
    """
    npz = os.path.join(os.path.expanduser(root), "gts", info["scene_name"],
                       info["token"], "labels.npz")
    with np.load(npz) as z:
        grid = z["label"]
    if grid.shape != STONE_GRID:
        raise ValueError(f"{npz}: expected {STONE_GRID}, got {grid.shape}")
    rot = quat_to_rot(info["lidar2ego_rotation"])
    trs = np.asarray(info["lidar2ego_translation"], dtype=np.float32)
    ego = xyz @ rot.T + trs
    idx = np.floor((ego - STONE_PC_MIN) / STONE_VOXEL).astype(np.int32)
    inside = np.all((idx >= 0) & (idx < np.asarray(STONE_GRID, np.int32)), axis=1)
    raw = np.zeros(len(xyz), dtype=np.uint8)          # outside -> 0 -> ignore
    raw[inside] = grid[idx[inside, 0], idx[inside, 1], idx[inside, 2]]
    return VOXEL2STONE4[raw]


def load_scan(root: str, info: dict) -> np.ndarray:
    """The keyframe's LiDAR sweep as Nx3 float32 (x, y, z) in the LiDAR frame."""
    raw = np.fromfile(resolve(root, info["lidar_path"]), dtype=np.float32)
    return raw.reshape(-1, 5)[:, :3]


def project(xyz: np.ndarray, cam: dict, size: Tuple[int, int],
            min_depth: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project LiDAR points into one camera.

    `cam` is an entry of `info['cams']`: `sensor2lidar_rotation` (3x3, camera ->
    LiDAR) and `sensor2lidar_translation` give the inverse transform, then
    `cam_intrinsic`.  `size` is (W, H) of that camera's image -- read it from the
    file, do not assume 1920: CAM_BACK is 1904 wide.

    Returns (u, v, depth, keep) with u/v float32 at full image resolution and
    `keep` the boolean in-front-of-and-inside-the-image mask.
    """
    w, h = size
    rot = np.asarray(cam["sensor2lidar_rotation"], dtype=np.float32)
    trs = np.asarray(cam["sensor2lidar_translation"], dtype=np.float32)
    k = np.asarray(cam["cam_intrinsic"], dtype=np.float32)
    # p_lidar = R p_cam + t  ->  p_cam = R^T (p_lidar - t); R orthonormal.
    pc = (xyz - trs) @ rot
    depth = pc[:, 2].copy()
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    uvw = pc @ k.T
    u = (uvw[:, 0] / safe).astype(np.float32)
    v = (uvw[:, 1] / safe).astype(np.float32)
    keep = (depth > min_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, depth, keep


def occlusion_mask(u: np.ndarray, v: np.ndarray, depth: np.ndarray,
                   size: Tuple[int, int], cell: int = 8,
                   margin: float = 1.0) -> np.ndarray:
    """
    True where a projected point is **behind** the nearest return in its pixel
    cell by more than `margin` metres, i.e. occluded.

    A single camera ray can receive two LiDAR returns at different ranges (a
    point on a wall and a point on the ground behind it), and without this the
    far one paints its class onto the near surface's pixel.  Measured on 72
    images: 4.9 % of projected points are occluded on average, 18.6 % at worst,
    so this is a real error source, not a formality.  Implemented as a
    scatter-min over `cell` x `cell` pixel blocks (O(N), no 2.3 M-pixel
    `minimum_filter`).
    """
    w, h = size
    cw = (w + cell - 1) // cell
    ch = (h + cell - 1) // cell
    flat = (v.astype(np.int64) // cell) * cw + (u.astype(np.int64) // cell)
    near = np.full(cw * ch, np.inf, dtype=np.float64)
    np.minimum.at(near, flat, depth.astype(np.float64))
    return depth > near[flat] + margin


def derive_image_points(root: str, info: dict, camera: str,
                        size: Optional[Tuple[int, int]] = None,
                        reject_occluded: bool = True, occl_cell: int = 8,
                        occl_margin: float = 1.0,
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """
    One image's labelled projected points: (u uint16, v uint16, c uint8, (W, H)).

    This is the single definition of STONE 2D supervision; the precompute script
    and the on-the-fly loader path both call it, so they cannot drift apart.
    """
    cam = info["cams"][camera]
    if size is None:
        with Image.open(resolve(root, cam["data_path"])) as im:
            size = im.size
    xyz = load_scan(root, info)
    lab = point_labels(root, info, xyz)
    u, v, depth, keep = project(xyz, cam, size)
    keep &= lab != TRAV3_IGNORE_INDEX
    if reject_occluded and keep.any():
        occ = np.zeros(len(u), dtype=bool)
        occ[keep] = occlusion_mask(u[keep], v[keep], depth[keep], size,
                                   occl_cell, occl_margin)
        keep &= ~occ
    return (u[keep].astype(np.uint16), v[keep].astype(np.uint16),
            lab[keep].astype(np.uint8), size)


# --------------------------------------------------------------------------- #
# Precomputed label files
# --------------------------------------------------------------------------- #
def label_key(info: dict, camera: str) -> str:
    """Relative path (without extension) of one image's precomputed labels."""
    return os.path.join(info["scene_name"], f"{info['token']}__{camera}")


def save_points(path: str, u: np.ndarray, v: np.ndarray, c: np.ndarray,
                size: Tuple[int, int]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, u=u, v=v, c=c,
                        size=np.asarray(size, dtype=np.int32))


def load_points(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    with np.load(path) as z:
        return z["u"], z["v"], z["c"], tuple(int(x) for x in z["size"])


# --------------------------------------------------------------------------- #
# Scatter: point list -> dense label image, applied AFTER the geometry
# --------------------------------------------------------------------------- #
def scatter_label(u: np.ndarray, v: np.ndarray, c: np.ndarray,
                  shape: Tuple[int, int],
                  ignore_index: int = STONE4_IGNORE_INDEX,
                  dilate: int = 0) -> np.ndarray:
    """
    Paint a point list into a `shape` = (H, W) uint8 label, ignore elsewhere.

    `dilate` > 0 stamps each point as a (2d+1)^2 square instead of one pixel.
    That is the cheapest form of densification and it is **off by default**: a
    held-out test on 40 images (80 % of the points as seeds, 20 % probed) put
    nearest-seed fill at 94.5 % correct on the probe points, i.e. a 5.5 % label
    error, and that figure is optimistic because it can only be measured where
    another LiDAR return exists -- sky, glass, beyond 40 m and above 5.4 m carry
    no reference at all.  Our mapper reads the front-end only at projected LiDAR
    points, so dense labels buy supervision on pixels that are never queried, at
    the price of fabricated boundaries in the evidence the map fuses.  Keep it at
    0 unless the sparse-vs-dilated comparison is the thing being measured.
    """
    h, w = shape
    out = np.full((h, w), ignore_index, dtype=np.uint8)
    ui = np.rint(u).astype(np.int64)
    vi = np.rint(v).astype(np.int64)
    m = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, cc = ui[m], vi[m], c[m]
    if dilate <= 0:
        out[vi, ui] = cc
        return out
    for dy in range(-dilate, dilate + 1):
        for dx in range(-dilate, dilate + 1):
            yy, xx = vi + dy, ui + dx
            k = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            out[yy[k], xx[k]] = cc[k]
    return out


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class StoneTraversability(data.Dataset):
    """
    STONE RGB -> 3-class traversability, one sample per (keyframe, camera).

    Implements exactly the contract
    `train_segformer_evidential.build_datasets` relies on: the class attributes
    `num_classes` / `ignore_index` / `class_names` / `palette` / `native_size`,
    the instance method `effective_scale_range()`, and `__getitem__` returning
    `(float32 3xHxW ImageNet-normalised, int64 HxW label)`.

    Args:
        root:        STONE root holding `samples/`, `gts/`, the infos pkls.
        split:       'train' or 'val' (the official, scene-disjoint split).
        is_train:    train-time augmentation (scale jitter / flip / crop / colour).
        crop_size:   (H, W) fed to the network.
        ds_factor:   pre-downscale of the native frame (2.0 = 960x600), fused
                     with the scale jitter into one resample, as in RELLIS.
        stride:      keep every n-th keyframe per scene (10.01 Hz raw).
        cameras:     which of the six to use.
        labels_dir:  directory of precomputed point lists; None = derive on the fly.
        only_scenes / exclude_scenes: scene-name filter, applied before the
                     stride. Use `holdout_scenes()` to carve a recipe-selection
                     split out of `train` instead of tuning on `val`.
        dilate:      stamp each label point as a (2d+1)^2 square (0 = sparse,
                     recommended; see `scatter_label`).
        partial:     keep only the first N samples.
        shuffle:     shuffle the sample list at construction.
    """

    num_classes = 4
    ignore_index = STONE4_IGNORE_INDEX
    class_names = STONE4_NAMES
    palette = STONE4_PALETTE
    native_size = (1920, 1200)        # CAM_BACK is 1904 wide; see `project`

    def __init__(
        self,
        root: str,
        split: str = "train",
        is_train: bool = True,
        crop_size: Tuple[int, int] = (512, 512),
        ds_factor: Optional[float] = 2.0,
        stride: int = 10,
        cameras: Sequence[str] = STONE_CAMERAS,
        labels_dir: Optional[str] = None,
        only_scenes: Optional[Sequence[str]] = None,
        exclude_scenes: Optional[Sequence[str]] = None,
        partial: Optional[int] = None,
        shuffle: bool = True,
        jitter: float = 0.3,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
        reject_occluded: bool = True,
        dilate: int = 0,
    ) -> None:
        if not (0.0 < scale_min <= scale_max):
            raise ValueError(
                f"need 0 < scale_min <= scale_max, got {scale_min}/{scale_max}")
        bad = [c for c in cameras if c not in STONE_CAMERAS]
        if bad:
            raise ValueError(f"unknown cameras {bad}; have {list(STONE_CAMERAS)}")
        self.root = os.path.expanduser(root)
        self.split = split
        self.is_train = is_train
        self.crop_size = tuple(crop_size)
        self.ds_factor = ds_factor
        self.stride = int(stride)
        self.cameras = list(cameras)
        self.labels_dir = (None if labels_dir is None
                           else os.path.expanduser(labels_dir))
        self.jitter = jitter
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.reject_occluded = bool(reject_occluded)
        self.dilate = int(dilate)

        rows = load_infos(self.root, split)
        if only_scenes is not None:
            keep = set(only_scenes)
            rows = [r for r in rows if r["scene_name"] in keep]
        if exclude_scenes:
            drop = set(exclude_scenes)
            rows = [r for r in rows if r["scene_name"] not in drop]
        if not rows:
            raise RuntimeError(
                f"scene filter left no keyframes in split {split!r} "
                f"(only={only_scenes}, exclude={exclude_scenes})")
        infos = stride_infos(rows, self.stride)
        self.infos = infos
        self.samples: List[Tuple[int, str]] = [
            (n, cam) for n in range(len(infos)) for cam in self.cameras]
        if not self.samples:
            raise RuntimeError(f"no samples for split {split!r} stride {stride}")
        if shuffle:
            random.shuffle(self.samples)
        if partial is not None:
            self.samples = self.samples[:partial]
        scenes = len({i["scene_name"] for i in infos})
        lo, hi = self.effective_scale_range()
        print(f"[StoneTraversability] {split}: {len(infos)} keyframes "
              f"(stride {self.stride} of 10.01 Hz) x {len(self.cameras)} cams "
              f"= {len(self.samples)} images over {scenes} scenes")
        print(f"[StoneTraversability] labels: "
              f"{'precomputed ' + self.labels_dir if self.labels_dir else 'derived on the fly'}"
              f", occlusion rejection {'on' if self.reject_occluded else 'OFF'}, "
              f"dilate {self.dilate} px, "
              f"effective scale {lo:.3f}-{hi:.3f}, crop {self.crop_size}")

    # -- geometry (same contract as RellisOffroad) --------------------------- #
    @property
    def _base_scale(self) -> float:
        if not self.ds_factor or self.ds_factor == 1.0:
            return 1.0
        return 1.0 / float(self.ds_factor)

    def effective_scale_range(self) -> Tuple[float, float]:
        b = self._base_scale
        if not self.is_train:
            return b, b
        return b * self.scale_min, b * self.scale_max

    def __len__(self) -> int:
        return len(self.samples)

    # -- label source ------------------------------------------------------- #
    def _points(self, info: dict, camera: str):
        if self.labels_dir is None:
            return derive_image_points(self.root, info, camera,
                                       reject_occluded=self.reject_occluded)
        path = os.path.join(self.labels_dir, label_key(info, camera) + ".npz")
        u, v, c, size = load_points(path)
        return u.astype(np.float32), v.astype(np.float32), c, size

    def __getitem__(self, idx: int):
        n, camera = self.samples[idx]
        info = self.infos[n]
        img = Image.open(resolve(self.root,
                                 info["cams"][camera]["data_path"])).convert("RGB")
        u, v, c, size = self._points(info, camera)
        u = np.asarray(u, dtype=np.float32)
        v = np.asarray(v, dtype=np.float32)
        if tuple(size) != img.size:
            raise ValueError(f"label size {tuple(size)} != image {img.size} "
                             f"for {info['token']} {camera}")

        # 1. ONE resample (ds_factor fused with the jitter), image only; the
        #    point list is scaled, never resampled, so no point is ever lost.
        scale = self._base_scale
        if self.is_train:
            scale *= sample_scale(self.scale_min, self.scale_max)
        w, h = img.size
        if scale != 1.0:
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img = img.resize((nw, nh), Image.BILINEAR)
            u = u * (nw / w)
            v = v * (nh / h)
            w, h = nw, nh

        # 2. horizontal flip
        if self.is_train and random.random() < 0.5:
            img = TF.hflip(img)
            u = (w - 1) - u

        # 3. crop (pad the image with black where it is short; the label is
        #    ignore there by construction, since no point maps into the pad)
        ch, cw = self.crop_size
        if w < cw or h < ch:
            img = TF.pad(img, [0, 0, max(0, cw - w), max(0, ch - h)], fill=0)
            w, h = img.size
        if self.is_train:
            top = random.randint(0, h - ch)
            left = random.randint(0, w - cw)
        else:
            top, left = (h - ch) // 2, (w - cw) // 2
        img = img.crop((left, top, left + cw, top + ch))
        u = u - left
        v = v - top

        if self.is_train:
            img = photometric_jitter(img, self.jitter)

        lbl = scatter_label(u, v, c, (ch, cw), self.ignore_index, self.dilate)
        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t


# --------------------------------------------------------------------------- #
# Class frequencies (for --class-weights); counts points, not pixels
# --------------------------------------------------------------------------- #
def count_classes(root: str, split: str, stride: int, labels_dir: str,
                  cameras: Sequence[str] = STONE_CAMERAS,
                  exclude_scenes: Optional[Sequence[str]] = None,
                  ) -> Dict[str, object]:
    """
    Per-class **labelled point** counts over a strided split, from the
    precomputed point lists.  Points, not pixels: a STONE 2D label is a point
    list, and the supervision the loss sees is one pixel per point.
    """
    rows = load_infos(root, split)
    if exclude_scenes:
        drop = set(exclude_scenes)
        rows = [r for r in rows if r["scene_name"] not in drop]
    infos = stride_infos(rows, stride)
    counts = np.zeros(len(STONE4_NAMES), dtype=np.int64)
    n_img = 0
    all_px = 0
    for info in infos:
        for cam in cameras:
            path = os.path.join(os.path.expanduser(labels_dir),
                                label_key(info, cam) + ".npz")
            with np.load(path) as z:
                counts += np.bincount(z["c"],
                                      minlength=len(STONE4_NAMES))[:len(STONE4_NAMES)]
                w, h = (int(x) for x in z["size"])
            all_px += w * h
            n_img += 1
    return {
        "counts": [int(v) for v in counts],
        "frames": n_img,
        "labelled_pixels": int(counts.sum()),
        # Sparse labels: "ignored" is every pixel no return landed on, at the
        # NATIVE resolution. The share the loss actually sees depends on
        # ds_factor and the crop; the loader prints that per run.
        "ignored_pixels": int(all_px - counts.sum()),
        "class_names": list(STONE4_NAMES),
        "source": (f"stone:{split}:stride{stride}:{len(cameras)}cams"
                   + (f":-{len(exclude_scenes)}scenes" if exclude_scenes else "")),
    }
