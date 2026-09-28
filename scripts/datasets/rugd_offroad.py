"""
RUGD off-road RGB dataset -> the same 7-class off-road label set as RELLIS-3D.

RUGD (Wigness et al., IROS 2019) ships color-PNG annotations only; the id/name/
color table is `RUGD_annotation-colormap.txt` inside the annotations zip. We
read that table at runtime and chain it through the unified v3_v1 remap
(EvSemMap ground truth) onto the contiguous off-road 7-class set shared with
`rellis_offroad.py`, so RELLIS and RUGD can be concatenated for training.

Expected layout (as extracted from the official zips):
    <root>/RUGD_frames-with-annotations/<scene>/<frame>.png   (RGB)
    <root>/RUGD_annotations/<scene>/<frame>.png               (color labels)
    <root>/RUGD_annotations/RUGD_annotation-colormap.txt

Splits follow the GANav convention (scene-disjoint); override via `scenes=`.

⚠ **Protocol note.** E2-BKI trains on RELLIS-3D only. Any run that mixes RUGD
into a RELLIS fold's training set is a protocol deviation and must be reported
as a separate, clearly-labelled row — never folded into the five-fold protocol
number. The trainer's `--aux-dataset rugd` is off by default for that reason.
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils import data
import torchvision.transforms.functional as TF

from .rellis_offroad import (
    OFFROAD7_IGNORE_INDEX,
    OFFROAD7_NAMES,
    OFFROAD7_PALETTE,
    centre_crop_pair,
    packed_rgb_lut,
    pack_rgb,
    photometric_jitter,
    random_crop_pair,
    resize_pair,
    sample_scale,
)

# RUGD class id (0..24, per RUGD_annotation-colormap.txt order) -> off-road 7
# id. Derived from EvSemMap v3_v1.txt (org_id -> unified id) composed with the
# unified -> contiguous-7 mapping used in rellis_offroad.py.
_RUGD_ID2OFFROAD7 = {
    0: 255,   # void
    1: 4,     # dirt
    2: 3,     # sand      -> unpaved
    3: 5,     # grass
    4: 6,     # tree      -> vegetation
    5: 1,     # pole      -> object
    6: 0,     # water
    7: 255,   # sky
    8: 1,     # vehicle   -> object
    9: 1,     # object
    10: 2,    # asphalt   -> paved
    11: 3,    # gravel    -> unpaved
    12: 1,    # building  -> object
    13: 4,    # mulch     -> dirt
    14: 3,    # rock-bed  -> unpaved
    15: 4,    # log       -> dirt
    16: 1,    # bicycle   -> object
    17: 1,    # person    -> object
    18: 255,  # fence
    19: 6,    # bush      -> vegetation
    20: 1,    # sign      -> object
    21: 255,  # rock
    22: 1,    # bridge    -> object
    23: 2,    # concrete  -> paved
    24: 1,    # picnic-table -> object
}

# GANav-convention scene splits (verify against rayguan97/GANav-offroad if you
# need exact parity with published numbers).
RUGD_SPLITS: Dict[str, Sequence[str]] = {
    "train": ["park-2", "trail", "trail-3", "trail-4", "trail-6", "trail-9",
              "trail-10", "trail-11", "trail-12", "trail-14", "trail-15",
              "village"],
    "val":   ["park-8", "trail-5"],
    "test":  ["creek", "park-1", "trail-7", "trail-13"],
}

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_IMG_SUBDIR = "RUGD_frames-with-annotations"
_LBL_SUBDIR = "RUGD_annotations"
_CMAP_NAME = "RUGD_annotation-colormap.txt"


def _load_colormap(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Parse RUGD_annotation-colormap.txt -> (colors[N,3] uint8, target[N])."""
    colors, targets = [], []
    with open(path, "r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            r, g, b = (int(v) for v in parts[-3:])
            colors.append([r, g, b])
            targets.append(_RUGD_ID2OFFROAD7.get(cid, OFFROAD7_IGNORE_INDEX))
    return np.asarray(colors, dtype=np.uint8), np.asarray(targets, dtype=np.int16)


def rugd_colormap_path(root: str) -> str:
    """Path to RUGD's colormap table under ``root`` (raises if missing)."""
    p = os.path.join(os.path.expanduser(root), _LBL_SUBDIR, _CMAP_NAME)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"Missing {p}. Extract RUGD_annotations.zip under {root}.")
    return p


def rugd_label_paths(root: str, scene: str) -> List[str]:
    """Sorted label PNGs of one RUGD scene that have a matching RGB frame."""
    root = os.path.expanduser(root)
    lbl_dir = os.path.join(root, _LBL_SUBDIR, scene)
    img_dir = os.path.join(root, _IMG_SUBDIR, scene)
    if not (os.path.isdir(lbl_dir) and os.path.isdir(img_dir)):
        raise FileNotFoundError(f"Missing scene {scene} under {root}")
    return [os.path.join(lbl_dir, f) for f in sorted(os.listdir(lbl_dir))
            if f.endswith(".png") and os.path.exists(os.path.join(img_dir, f))]


# Packed-RGB LUTs keyed by colormap file, so forked workers and the class-stats
# pool each build the 16 MiB table at most once.
_PACKED_LUTS: Dict[str, np.ndarray] = {}


def _packed_lut_for(key: str) -> np.ndarray:
    """LUT for a cache key. A plain colormap path is built on demand; composite
    keys (``<path>|drop=...``) are pre-seeded by ``RugdOffroad.__init__``."""
    lut = _PACKED_LUTS.get(key)
    if lut is None:
        if "|drop=" in key:
            raise KeyError(f"no pre-built LUT for {key!r}")
        colors, targets = _load_colormap(key)
        lut = packed_rgb_lut(colors, targets)
        _PACKED_LUTS[key] = lut
    return lut


def label_from_color_png(png_path: str, cmap_path: str) -> np.ndarray:
    """Read a RUGD colour-annotation PNG straight to a uint8 off-road-7 label."""
    ann = np.array(Image.open(png_path).convert("RGB"))
    return _packed_lut_for(cmap_path)[pack_rgb(ann)]


class RugdOffroad(data.Dataset):
    """RUGD RGB -> 7-class off-road labels (concat-compatible with RellisOffroad)."""

    num_classes = 7
    ignore_index = OFFROAD7_IGNORE_INDEX
    class_names = OFFROAD7_NAMES
    palette = OFFROAD7_PALETTE
    native_size = (688, 550)          # every RUGD frame, (W, H)

    def __init__(
        self,
        root: str,
        split: str = "train",
        is_train: bool = True,
        crop_size: Tuple[int, int] = (512, 512),
        scenes: Optional[Sequence[str]] = None,
        partial: Optional[int] = None,
        shuffle: bool = True,
        jitter: float = 0.3,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
        drop_classes: Sequence[str] = (),
    ) -> None:
        if not (0.0 < scale_min <= scale_max):
            raise ValueError(
                f"need 0 < scale_min <= scale_max, got {scale_min}/{scale_max}")
        self.root = root
        self.split = split
        self.is_train = is_train
        self.crop_size = crop_size
        self.jitter = jitter
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.cmap_path = rugd_colormap_path(root)
        self._colors, self._targets = _load_colormap(self.cmap_path)
        # `unpaved` has no RELLIS source, so teaching it from RUGD can only
        # produce false positives under the RELLIS protocol -- allow dropping.
        for c in drop_classes:
            if c not in OFFROAD7_NAMES:
                raise ValueError(
                    f"drop_classes: unknown class {c!r}; "
                    f"choose from {OFFROAD7_NAMES}")
        self.drop_ids = tuple(sorted(
            OFFROAD7_NAMES.index(c) for c in drop_classes))
        self._lut_key = self.cmap_path + "|drop=" + ",".join(
            str(i) for i in self.drop_ids)
        if self.drop_ids:
            tgt = self._targets.copy()
            for cid in self.drop_ids:
                tgt[tgt == cid] = OFFROAD7_IGNORE_INDEX
            _PACKED_LUTS.setdefault(self._lut_key,
                                    packed_rgb_lut(self._colors, tgt))
        else:
            self._lut_key = self.cmap_path

        use_scenes = list(scenes) if scenes is not None else list(RUGD_SPLITS[split])
        self.images: List[str] = []
        self.labels: List[str] = []
        img_root = os.path.join(os.path.expanduser(root), _IMG_SUBDIR)
        for scene in use_scenes:
            paths = rugd_label_paths(root, scene)
            for lbl_path in paths:
                self.labels.append(lbl_path)
                self.images.append(os.path.join(
                    img_root, scene, os.path.basename(lbl_path)))
            print(f"[RugdOffroad] scene {scene}: {len(paths)} frames")

        assert self.images, f"no RUGD pairs found under {root} for split={split}"
        if shuffle:
            z = list(zip(self.images, self.labels))
            random.shuffle(z)
            self.images, self.labels = map(list, zip(*z))
        if partial is not None:
            self.images, self.labels = self.images[:partial], self.labels[:partial]
        dropped = (" dropped=" + ",".join(OFFROAD7_NAMES[i] for i in self.drop_ids)
                   if self.drop_ids else "")
        print(f"[RugdOffroad] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'}), crop {crop_size}, "
              f"scale jitter {self.scale_min:.2f}-{self.scale_max:.2f}{dropped}")

    def __len__(self) -> int:
        return len(self.images)

    def effective_scale_range(self) -> Tuple[float, float]:
        """RUGD frames are used at native resolution; only the jitter scales them."""
        if not self.is_train:
            return 1.0, 1.0
        return self.scale_min, self.scale_max

    def _colormap_to_label(self, ann: np.ndarray) -> np.ndarray:
        """Kept for callers that already hold a decoded RGB annotation."""
        return _packed_lut_for(self._lut_key)[pack_rgb(ann)].astype(np.int64)

    def _augment(self, img, lbl: np.ndarray):
        if random.random() < 0.5:
            img = TF.hflip(img)
            lbl = lbl[:, ::-1].copy()
        img, lbl = random_crop_pair(img, lbl, self.crop_size, self.ignore_index)
        img = photometric_jitter(img, self.jitter)
        return img, lbl

    def __getitem__(self, idx: int):
        img = Image.open(self.images[idx]).convert("RGB")
        lbl = _packed_lut_for(self._lut_key)[pack_rgb(
            np.array(Image.open(self.labels[idx]).convert("RGB")))]     # uint8

        if self.is_train:
            img, lbl = resize_pair(img, lbl,
                                   sample_scale(self.scale_min, self.scale_max))
            img, lbl = self._augment(img, lbl)
        else:
            img, lbl = centre_crop_pair(img, lbl, self.crop_size, self.ignore_index)

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
