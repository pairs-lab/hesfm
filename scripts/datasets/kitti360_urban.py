"""
KITTI-360 urban RGB -> the 11-class urban label set of ``kitti360_urban11``.

This is the 2-D trainer branch that ``datasets/kitti360_urban11.py`` was written
to feed: the remap table, the split and the ignore index all come from that
module, so the front-end is trained on exactly the label space the mapping
benchmark (``benchmark/kitti360_precompute.py``) later evaluates.  Nothing about
the class definition lives here.

Expected layout (as extracted from the official zips):
    <root>/<seq>/image_00/data_rect/<frame:010d>.png                 (RGB, rectified)
    <root>/data_2d_semantics/train/<seq>/image_00/semantic/<...>.png (uint8 semanticId)

Only frames carrying a 2-D annotation are used, which is what the E2-BKI split
counts (45,220 train / 13,372 val / 2,688 test).  A frame whose annotation
exists but whose image is missing is skipped and counted, never silently
dropped: the released image zips and the semantics zip are separate downloads
and can disagree.

Geometry.  The frame is 1408x376, which is already short in height, so the
default is NO downsampling and a crop that spans the full width.  Unlike RELLIS
and STONE the aspect ratio is extreme (3.74:1), so a square crop would throw
away most of the width; ``--crop-size 376 1408`` keeps the frame whole.

Label sparsity.  Unlike STONE the supervision is dense: the 2-D annotation
covers 84.3 % of pixels under ``strict`` (sky alone is 8.7 % of the ignored
remainder), so the loss behaves like RELLIS, not like a point-list dataset.
"""

from __future__ import annotations

import os
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils import data
import torchvision.transforms.functional as TF

from .rellis_offroad import (
    centre_crop_pair,
    photometric_jitter,
    random_crop_pair,
    resize_pair,
    sample_scale,
)
from .kitti360_urban11 import (
    DEFAULT_LABEL_MAP,
    KITTI360_SPLIT,
    NUM_URBAN11_CLASSES,
    URBAN11_IGNORE_INDEX,
    URBAN11_NAMES,
    URBAN11_PALETTE,
    annotated_frames,
    build_lut,
    sequence_dirname,
)

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def image_path(root: str, seq: str, frame: int) -> str:
    return os.path.join(os.path.expanduser(root), sequence_dirname(seq),
                        "image_00", "data_rect", f"{int(frame):010d}.png")


def semantic_label_path(root: str, seq: str, frame: int) -> str:
    return os.path.join(os.path.expanduser(root), "data_2d_semantics", "train",
                        sequence_dirname(seq), "image_00", "semantic",
                        f"{int(frame):010d}.png")


class Kitti360Urban(data.Dataset):
    """KITTI-360 rectified RGB -> 11-class urban labels."""

    num_classes = NUM_URBAN11_CLASSES
    ignore_index = URBAN11_IGNORE_INDEX
    class_names = URBAN11_NAMES
    palette = URBAN11_PALETTE
    native_size = (1408, 376)          # (W, H) of data_rect

    def __init__(
        self,
        root: str,
        split: str = "train",
        is_train: bool = True,
        crop_size: Tuple[int, int] = (376, 1408),
        sequences: Optional[Sequence[str]] = None,
        label_map: str = DEFAULT_LABEL_MAP,
        ds_factor: float = 1.0,
        stride: int = 1,
        partial: Optional[int] = None,
        shuffle: bool = True,
        jitter: float = 0.3,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
    ) -> None:
        if not (0.0 < scale_min <= scale_max):
            raise ValueError(
                f"need 0 < scale_min <= scale_max, got {scale_min}/{scale_max}")
        if ds_factor <= 0:
            raise ValueError(f"ds_factor must be > 0, got {ds_factor}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.root = os.path.expanduser(root)
        self.split = split
        self.is_train = is_train
        self.crop_size = crop_size
        self.label_map = label_map
        self.ds_factor = float(ds_factor)
        self.stride = int(stride)
        self.jitter = jitter
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self._lut = build_lut(label_map)

        if sequences is not None:
            use_seqs = [str(s) for s in sequences]
        else:
            if split not in KITTI360_SPLIT:
                raise ValueError(f"split must be one of "
                                 f"{sorted(KITTI360_SPLIT)}, got {split!r}")
            use_seqs = list(KITTI360_SPLIT[split])

        self.images: List[str] = []
        self.labels: List[str] = []
        missing_total = 0
        for seq in use_seqs:
            frames = annotated_frames(self.root, seq)
            if not frames:
                raise FileNotFoundError(
                    f"no 2-D semantic annotation found for sequence {seq} under "
                    f"{self.root}/data_2d_semantics/train -- is the semantics "
                    f"zip extracted?")
            frames = frames[::self.stride]
            kept = missing = 0
            for f in frames:
                ip = image_path(self.root, seq, f)
                if not os.path.exists(ip):
                    missing += 1
                    continue
                self.images.append(ip)
                self.labels.append(semantic_label_path(self.root, seq, f))
                kept += 1
            missing_total += missing
            note = f", {missing} annotated frames have no image" if missing else ""
            print(f"[Kitti360Urban] seq {seq}: {kept} frames{note}")

        if not self.images:
            raise FileNotFoundError(
                f"no (image, annotation) pairs for split={split!r} under "
                f"{self.root}. The image zips are a separate download from the "
                f"semantics zip; {missing_total} annotated frames had no image.")
        if missing_total:
            print(f"[Kitti360Urban] WARNING: {missing_total} annotated frames "
                  f"across {len(use_seqs)} sequences have no image on disk and "
                  f"are excluded. The split counts will not match the paper's.")

        if shuffle:
            z = list(zip(self.images, self.labels))
            random.shuffle(z)
            self.images, self.labels = map(list, zip(*z))
        if partial is not None:
            self.images, self.labels = self.images[:partial], self.labels[:partial]

        print(f"[Kitti360Urban] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'}), crop {crop_size}, "
              f"label_map {label_map}, ds_factor {self.ds_factor:g}, "
              f"stride {self.stride}, scale jitter "
              f"{self.scale_min:.2f}-{self.scale_max:.2f}")

    def __len__(self) -> int:
        return len(self.images)

    def effective_scale_range(self) -> Tuple[float, float]:
        """Scale actually applied to a native frame, jitter and ds_factor both."""
        base = 1.0 / self.ds_factor
        if not self.is_train:
            return base, base
        return base * self.scale_min, base * self.scale_max

    def _read_label(self, path: str) -> np.ndarray:
        ids = np.array(Image.open(path))
        if ids.ndim == 3:
            ids = ids[..., 0]
        return self._lut[ids.astype(np.int64)]

    def _augment(self, img, lbl: np.ndarray):
        if random.random() < 0.5:
            img = TF.hflip(img)
            lbl = lbl[:, ::-1].copy()
        img, lbl = random_crop_pair(img, lbl, self.crop_size, self.ignore_index)
        img = photometric_jitter(img, self.jitter)
        return img, lbl

    def __getitem__(self, idx: int):
        img = Image.open(self.images[idx]).convert("RGB")
        lbl = self._read_label(self.labels[idx])

        lo, hi = self.effective_scale_range()
        scale = sample_scale(lo, hi) if self.is_train else lo
        if abs(scale - 1.0) > 1e-9:
            img, lbl = resize_pair(img, lbl, scale)

        if self.is_train:
            img, lbl = self._augment(img, lbl)
        else:
            img, lbl = centre_crop_pair(img, lbl, self.crop_size,
                                        self.ignore_index)

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
