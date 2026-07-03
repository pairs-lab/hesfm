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


class RugdOffroad(data.Dataset):
    """RUGD RGB -> 7-class off-road labels (concat-compatible with RellisOffroad)."""

    num_classes = 7
    ignore_index = OFFROAD7_IGNORE_INDEX
    class_names = OFFROAD7_NAMES
    palette = OFFROAD7_PALETTE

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
    ) -> None:
        self.root = root
        self.is_train = is_train
        self.crop_size = crop_size
        self.jitter = jitter

        img_root = os.path.join(root, "RUGD_frames-with-annotations")
        lbl_root = os.path.join(root, "RUGD_annotations")
        cmap_path = os.path.join(lbl_root, "RUGD_annotation-colormap.txt")
        if not os.path.isfile(cmap_path):
            raise FileNotFoundError(
                f"Missing {cmap_path}. Extract RUGD_annotations.zip under {root}.")
        self._colors, self._targets = _load_colormap(cmap_path)

        use_scenes = list(scenes) if scenes is not None else list(RUGD_SPLITS[split])
        self.images: List[str] = []
        self.labels: List[str] = []
        for scene in use_scenes:
            img_dir = os.path.join(img_root, scene)
            lbl_dir = os.path.join(lbl_root, scene)
            if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
                raise FileNotFoundError(f"Missing scene {scene} under {root}")
            for f in sorted(os.listdir(lbl_dir)):
                if not f.endswith(".png"):
                    continue
                img = os.path.join(img_dir, f)
                if os.path.exists(img):
                    self.images.append(img)
                    self.labels.append(os.path.join(lbl_dir, f))
            print(f"[RugdOffroad] scene {scene}: "
                  f"{sum(1 for l in self.labels if f'/{scene}/' in l)} frames")

        assert self.images, f"no RUGD pairs found under {root} for split={split}"
        if shuffle:
            z = list(zip(self.images, self.labels))
            random.shuffle(z)
            self.images, self.labels = map(list, zip(*z))
        if partial is not None:
            self.images, self.labels = self.images[:partial], self.labels[:partial]
        print(f"[RugdOffroad] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'})")

    def __len__(self) -> int:
        return len(self.images)

    def _colormap_to_label(self, ann: np.ndarray) -> np.ndarray:
        h, w = ann.shape[:2]
        out = np.full((h, w), OFFROAD7_IGNORE_INDEX, dtype=np.int64)
        for color, tgt in zip(self._colors, self._targets):
            mask = np.all(ann == color, axis=-1)
            if mask.any():
                out[mask] = int(tgt)
        return out

    def _augment(self, img: Image.Image, lbl: np.ndarray):
        ch, cw = self.crop_size
        w, h = img.size
        if random.random() < 0.5:
            img = TF.hflip(img)
            lbl = lbl[:, ::-1].copy()
        if h < ch or w < cw:
            img = img.resize((max(w, cw), max(h, ch)))
            lbl = np.array(Image.fromarray(lbl.astype(np.int32)).resize(
                (max(w, cw), max(h, ch)), Image.NEAREST))
            w, h = img.size
        top = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
        img = img.crop((left, top, left + cw, top + ch))
        lbl = lbl[top:top + ch, left:left + cw]
        if self.jitter > 0:
            j = self.jitter
            img = TF.adjust_brightness(img, 1 + random.uniform(-j, j))
            img = TF.adjust_contrast(img, 1 + random.uniform(-j, j))
            img = TF.adjust_saturation(img, 1 + random.uniform(-j, j))
        return img, lbl

    def __getitem__(self, idx: int):
        img = Image.open(self.images[idx]).convert("RGB")
        ann = np.array(Image.open(self.labels[idx]).convert("RGB"))
        lbl = self._colormap_to_label(ann)

        if self.is_train:
            img, lbl = self._augment(img, lbl)
        else:
            ch, cw = self.crop_size
            w, h = img.size
            if h >= ch and w >= cw:
                top, left = (h - ch) // 2, (w - cw) // 2
                img = img.crop((left, top, left + cw, top + ch))
                lbl = lbl[top:top + ch, left:left + cw]

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
