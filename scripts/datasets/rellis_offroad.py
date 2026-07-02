"""
RELLIS-3D off-road RGB dataset for EDL semantic segmentation (self-contained).

Maps RELLIS-3D's colour-PNG annotations to the E2-BKI/EBS unified off-road
class set. We use the "v3_v1" unified taxonomy (EvSemMap), which collapses
RELLIS' 20 raw classes into 9 (void, sky, water, object, paved, unpaved,
brown/dirt, green/grass, vegetation). Dropping void+sky (ignore) yields exactly
E2-BKI's 7 evaluated off-road classes. Note `unpaved` (sand/gravel/rock-bed) has
no RELLIS source id, so it is absent in RELLIS — matching E2-BKI Table II where
RELLIS' unpaved column is dashed.

Ground-truth maps below are derived from:
- RELLIS palette: EvSemMap/EvSemSeg/datasets/loader_util.py
- unified remap:  EvSemMap/EvSemSeg/datasets/v3_v1.txt + v3_v1_colormap_paper_unified.txt

Unlike EvSemMap's loader this has NO hardcoded root / relative-path CSVs and
uses ImageNet-RGB normalisation (SegFormer's pretrained contract), not
Caffe-BGR. The ROS inference node must reproduce the same normalisation.
"""

from __future__ import annotations

import os
import random
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from torch.utils import data
import torchvision.transforms.functional as TF


# --- RELLIS-3D raw palette (org_id -> RGB) ----------------------------------
_RELLIS_ORG_ID = [
    0, 1, 3, 4, 5, 6, 7, 8, 9, 10,
    12, 15, 17, 18, 19, 23, 27, 31, 33, 34,
]
_RELLIS_ORG_PALETTE = [
    [0, 0, 0], [108, 64, 20], [0, 102, 0], [0, 255, 0], [0, 153, 153],
    [0, 128, 255], [0, 0, 255], [255, 255, 0], [255, 0, 127], [64, 64, 64],
    [255, 0, 0], [102, 0, 0], [204, 153, 255], [102, 0, 204], [255, 153, 204],
    [170, 170, 170], [41, 121, 255], [134, 255, 239], [99, 66, 34], [110, 22, 138],
]
RELLIS_ORGID2COLOR = dict(zip(_RELLIS_ORG_ID, _RELLIS_ORG_PALETTE))

# --- off-road 7-class target (contiguous 0..6; void/sky/unlabelled -> 255) ---
OFFROAD7_IGNORE_INDEX = 255
OFFROAD7_NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]
OFFROAD7_PALETTE = [
    [0, 0, 255],      # 0 water  (water + puddle)
    [204, 153, 255],  # 1 object (pole, vehicle, object, building, person, ...)
    [255, 255, 0],    # 2 paved  (asphalt, concrete)
    [255, 153, 204],  # 3 unpaved (sand, gravel, rock-bed) — absent in RELLIS
    [153, 76, 0],     # 4 dirt   (dirt, mulch, log, mud)
    [111, 255, 74],   # 5 grass
    [0, 102, 0],      # 6 vegetation (tree, bush)
]

# RELLIS raw org_id -> off-road 7-class id (255 = ignore). Ground-truth from v3_v1.
_RELLIS_ORGID2OFFROAD7 = {
    0:  255,  # void   -> ignore
    1:  4,    # dirt   -> dirt
    3:  5,    # grass  -> grass
    4:  6,    # tree   -> vegetation
    5:  1,    # pole   -> object
    6:  0,    # water  -> water
    7:  255,  # sky    -> ignore
    8:  1,    # vehicle-> object
    9:  1,    # object -> object
    10: 2,    # asphalt-> paved
    12: 1,    # building-> object
    15: 4,    # log    -> dirt
    17: 1,    # person -> object
    18: 255,  # fence  -> ignore
    19: 6,    # bush   -> vegetation
    23: 2,    # concrete-> paved
    27: 255,  # barrier-> ignore
    31: 0,    # puddle -> water
    33: 4,    # mud    -> dirt
    34: 255,  # rubble -> ignore
}

# Sequence -> split membership (5-fold; hold one out). Matches EvSemMap's scheme.
RELLIS_FOLDS = {
    "-0": ["00001", "00002", "00003", "00004"],
    "-1": ["00000", "00002", "00003", "00004"],
    "-2": ["00000", "00001", "00003", "00004"],
    "-3": ["00000", "00001", "00002", "00004"],
    "-4": ["00000", "00001", "00002", "00003"],
    "0": ["00000"], "1": ["00001"], "2": ["00002"],
    "3": ["00003"], "4": ["00004"],
}

_RGB_SUBDIR = "pylon_camera_node"
_LBL_SUBDIR = "pylon_camera_node_label_color"
# Corrupted label frames (per EvSemMap notes).
_CORRUPTED = {"frame001774-1581623967_749", "frame002177-1581797368_109"}

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_color_lut() -> Tuple[np.ndarray, np.ndarray]:
    """Return (colors[N,3] uint8, target_ids[N] int16) for vectorised remap."""
    colors, targets = [], []
    for org_id, color in RELLIS_ORGID2COLOR.items():
        colors.append(color)
        targets.append(_RELLIS_ORGID2OFFROAD7.get(org_id, OFFROAD7_IGNORE_INDEX))
    return np.asarray(colors, dtype=np.uint8), np.asarray(targets, dtype=np.int16)


_LUT_COLORS, _LUT_TARGETS = _build_color_lut()


def colormap_to_offroad7(annotation_rgb: np.ndarray) -> np.ndarray:
    """Map an HxWx3 RELLIS colour annotation to an HxW int label in {0..6, 255}."""
    h, w = annotation_rgb.shape[:2]
    out = np.full((h, w), OFFROAD7_IGNORE_INDEX, dtype=np.int64)
    for color, tgt in zip(_LUT_COLORS, _LUT_TARGETS):
        mask = np.all(annotation_rgb == color, axis=-1)
        if mask.any():
            out[mask] = int(tgt)
    return out


class RellisOffroad(data.Dataset):
    """
    RELLIS-3D RGB -> 7-class off-road labels.

    Args:
        root:        RELLIS-3D root holding sequence dirs 00000..00004.
        split:       a key of RELLIS_FOLDS (e.g. '-4' train, '4' val/test).
        is_train:    apply train-time augmentation (flip/crop/jitter) if True.
        crop_size:   (H, W) random/centre crop fed to the network.
        ds_factor:   optional pre-downscale of the full 1920x1200 image.
        partial:     keep only the first N pairs (quick val/debug).
        shuffle:     shuffle the file list at construction.
    """

    num_classes = 7
    ignore_index = OFFROAD7_IGNORE_INDEX
    class_names = OFFROAD7_NAMES
    palette = OFFROAD7_PALETTE

    def __init__(
        self,
        root: str,
        split: str = "-4",
        is_train: bool = True,
        crop_size: Tuple[int, int] = (540, 960),
        ds_factor: Optional[float] = 2.0,
        partial: Optional[int] = None,
        shuffle: bool = True,
        jitter: float = 0.3,
    ) -> None:
        if split not in RELLIS_FOLDS:
            raise ValueError(f"Unknown split {split!r}; choose from {list(RELLIS_FOLDS)}")
        self.root = root
        self.is_train = is_train
        self.crop_size = crop_size
        self.ds_factor = ds_factor
        self.jitter = jitter

        self.images: List[str] = []
        self.labels: List[str] = []
        for seq in RELLIS_FOLDS[split]:
            img_dir = os.path.join(root, seq, _RGB_SUBDIR)
            lbl_dir = os.path.join(root, seq, _LBL_SUBDIR)
            if not (os.path.isdir(img_dir) and os.path.isdir(lbl_dir)):
                raise FileNotFoundError(
                    f"Missing {img_dir} or {lbl_dir}. Set --data-root to the "
                    f"RELLIS-3D root containing 00000..00004/."
                )
            keys = sorted(
                f[:-4] for f in os.listdir(lbl_dir)
                if f.endswith(".png") and f[:-4] not in _CORRUPTED
            )
            for k in keys:
                img = os.path.join(img_dir, k + ".jpg")
                if os.path.exists(img):
                    self.images.append(img)
                    self.labels.append(os.path.join(lbl_dir, k + ".png"))
            print(f"[RellisOffroad] seq {seq}: {len(keys)} labelled frames")

        assert len(self.images) == len(self.labels) and self.images, "no pairs found"
        if shuffle:
            z = list(zip(self.images, self.labels))
            random.shuffle(z)
            self.images, self.labels = map(list, zip(*z))
        if partial is not None:
            self.images, self.labels = self.images[:partial], self.labels[:partial]
        print(f"[RellisOffroad] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'})")

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, img: Image.Image, lbl: np.ndarray) -> Tuple[Image.Image, np.ndarray]:
        ch, cw = self.crop_size
        w, h = img.size
        # random horizontal flip
        if random.random() < 0.5:
            img = TF.hflip(img)
            lbl = lbl[:, ::-1].copy()
        # random crop (pad if smaller)
        if h < ch or w < cw:
            img = img.resize((max(w, cw), max(h, ch)))
            lbl = np.array(Image.fromarray(lbl.astype(np.int32)).resize(
                (max(w, cw), max(h, ch)), Image.NEAREST))
            w, h = img.size
        top = random.randint(0, h - ch)
        left = random.randint(0, w - cw)
        img = img.crop((left, top, left + cw, top + ch))
        lbl = lbl[top:top + ch, left:left + cw]
        # mild colour jitter
        if self.jitter > 0:
            j = self.jitter
            img = TF.adjust_brightness(img, 1 + random.uniform(-j, j))
            img = TF.adjust_contrast(img, 1 + random.uniform(-j, j))
            img = TF.adjust_saturation(img, 1 + random.uniform(-j, j))
        return img, lbl

    def __getitem__(self, idx: int):
        img = Image.open(self.images[idx]).convert("RGB")
        ann = np.array(Image.open(self.labels[idx]).convert("RGB"))

        if self.ds_factor and self.ds_factor != 1.0:
            w, h = img.size
            nw, nh = int(w / self.ds_factor), int(h / self.ds_factor)
            img = img.resize((nw, nh), Image.BILINEAR)
            ann = np.array(Image.fromarray(ann).resize((nw, nh), Image.NEAREST))

        lbl = colormap_to_offroad7(ann)

        if self.is_train:
            img, lbl = self._augment(img, lbl)
        else:
            # centre-crop to a network-friendly, fixed eval size
            ch, cw = self.crop_size
            w, h = img.size
            if h >= ch and w >= cw:
                top, left = (h - ch) // 2, (w - cw) // 2
                img = img.crop((left, top, left + cw, top + ch))
                lbl = lbl[top:top + ch, left:left + cw]

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
