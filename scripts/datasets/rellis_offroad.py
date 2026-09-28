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

Round-two additions (front-end recipe work):
- `colormap_to_offroad7_u8` — dense packed-RGB LUT label decode, ~47x faster
  than the 20-mask scan it replaces and bit-identical to it.
- Random-**scale** jitter composed with `ds_factor` into a SINGLE resampling
  step (see `RellisOffroad.effective_scale_range`), padding short sides with
  `ignore_index` rather than class 0.
- `rellis_label_paths` / `label_from_color_png` for `class_stats.py`.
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

# Dense packed-RGB -> class LUT, 2^24 uint8 = 16 MiB, built on first use (so
# importing this module only for its constants stays cheap). One fancy-index
# gather replaces 20 full-image `np.all` scans: measured 0.011 s vs 0.51 s per
# 1920x1200 frame, so the label decode stops dominating the data loader.
_PACKED_LUT = None  # type: Optional[np.ndarray]


def packed_rgb_lut(colors: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Build a 2^24 uint8 LUT mapping (r<<16|g<<8|b) -> class id (255 = ignore)."""
    lut = np.full(1 << 24, OFFROAD7_IGNORE_INDEX, dtype=np.uint8)
    for color, tgt in zip(colors, targets):
        key = (int(color[0]) << 16) | (int(color[1]) << 8) | int(color[2])
        lut[key] = int(tgt) & 0xFF
    return lut


def pack_rgb(annotation_rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> HxW uint32 packed as r<<16|g<<8|b."""
    a = np.ascontiguousarray(annotation_rgb[..., :3])
    return ((a[..., 0].astype(np.uint32) << 16)
            | (a[..., 1].astype(np.uint32) << 8)
            | a[..., 2].astype(np.uint32))


def colormap_to_offroad7_u8(annotation_rgb: np.ndarray) -> np.ndarray:
    """Fast HxWx3 RELLIS colour annotation -> HxW **uint8** label in {0..6, 255}."""
    global _PACKED_LUT
    if _PACKED_LUT is None:
        _PACKED_LUT = packed_rgb_lut(_LUT_COLORS, _LUT_TARGETS)
    return _PACKED_LUT[pack_rgb(annotation_rgb)]


def colormap_to_offroad7(annotation_rgb: np.ndarray) -> np.ndarray:
    """Map an HxWx3 RELLIS colour annotation to an HxW int64 label in {0..6, 255}."""
    return colormap_to_offroad7_u8(annotation_rgb).astype(np.int64)


def label_from_color_png(png_path: str) -> np.ndarray:
    """Read a RELLIS colour-annotation PNG straight to a uint8 off-road-7 label."""
    return colormap_to_offroad7_u8(np.array(Image.open(png_path).convert("RGB")))


def rellis_label_paths(root: str, seq: str) -> List[str]:
    """Sorted, corruption-filtered label PNGs of one RELLIS sequence."""
    lbl_dir = os.path.join(os.path.expanduser(root), seq, _LBL_SUBDIR)
    if not os.path.isdir(lbl_dir):
        raise FileNotFoundError(f"Missing {lbl_dir}")
    return [os.path.join(lbl_dir, f + ".png") for f in sorted(
        f[:-4] for f in os.listdir(lbl_dir)
        if f.endswith(".png") and f[:-4] not in _CORRUPTED)]


# --------------------------------------------------------------------------- #
# Shared geometric augmentation (RELLIS and RUGD use the same implementation)
# --------------------------------------------------------------------------- #
def resize_pair(img, lbl: np.ndarray, scale: float):
    """
    Resize an (image, label) pair by ``scale`` in ONE resampling step.

    Bilinear for the image, nearest for the label, so no label id is ever
    interpolated into existence. ``scale == 1.0`` is a no-op.
    """
    if scale == 1.0:
        return img, lbl
    w, h = img.size
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    if (nw, nh) == (w, h):
        return img, lbl
    img = img.resize((nw, nh), Image.BILINEAR)
    lbl = np.array(Image.fromarray(lbl.astype(np.uint8), mode="L")
                   .resize((nw, nh), Image.NEAREST))
    return img, lbl


def pad_to_crop(img, lbl: np.ndarray, crop_size: Tuple[int, int],
                ignore_index: int = OFFROAD7_IGNORE_INDEX):
    """
    Bottom/right-pad a pair so both dimensions reach ``crop_size``.

    The **label is padded with ``ignore_index``**, never with class 0: padding
    with 0 would inject `water` supervision over black filler. The image is
    padded with 0 (black, before ImageNet normalisation).
    """
    ch, cw = crop_size
    w, h = img.size
    pad_w, pad_h = max(0, cw - w), max(0, ch - h)
    if not (pad_w or pad_h):
        return img, lbl
    img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
    lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)),
                 mode="constant", constant_values=ignore_index)
    return img, lbl


def random_crop_pair(img, lbl: np.ndarray, crop_size: Tuple[int, int],
                     ignore_index: int = OFFROAD7_IGNORE_INDEX):
    """Pad-if-needed, then take a uniformly random ``crop_size`` window."""
    ch, cw = crop_size
    img, lbl = pad_to_crop(img, lbl, crop_size, ignore_index)
    w, h = img.size
    top = random.randint(0, h - ch)
    left = random.randint(0, w - cw)
    return (img.crop((left, top, left + cw, top + ch)),
            lbl[top:top + ch, left:left + cw])


def centre_crop_pair(img, lbl: np.ndarray, crop_size: Tuple[int, int],
                     ignore_index: int = OFFROAD7_IGNORE_INDEX):
    """Pad-if-needed, then take the centre ``crop_size`` window (eval path)."""
    ch, cw = crop_size
    img, lbl = pad_to_crop(img, lbl, crop_size, ignore_index)
    w, h = img.size
    top, left = (h - ch) // 2, (w - cw) // 2
    return (img.crop((left, top, left + cw, top + ch)),
            lbl[top:top + ch, left:left + cw])


def sample_scale(scale_min: float, scale_max: float) -> float:
    """Draw a random-resize factor; exactly 1.0 when jitter is disabled."""
    if not (0.0 < scale_min <= scale_max):
        raise ValueError(
            f"need 0 < scale_min <= scale_max, got {scale_min}/{scale_max}")
    if scale_min == scale_max:
        return float(scale_min)
    return random.uniform(scale_min, scale_max)


def photometric_jitter(img, jitter: float):
    """Mild brightness/contrast/saturation jitter (unchanged from round one)."""
    if jitter <= 0:
        return img
    img = TF.adjust_brightness(img, 1 + random.uniform(-jitter, jitter))
    img = TF.adjust_contrast(img, 1 + random.uniform(-jitter, jitter))
    img = TF.adjust_saturation(img, 1 + random.uniform(-jitter, jitter))
    return img


class RellisOffroad(data.Dataset):
    """
    RELLIS-3D RGB -> 7-class off-road labels.

    Args:
        root:        RELLIS-3D root holding sequence dirs 00000..00004.
        split:       a key of RELLIS_FOLDS (e.g. '-4' train, '4' val/test).
        is_train:    apply train-time augmentation (scale/flip/crop/jitter).
        crop_size:   (H, W) random/centre crop fed to the network.
        ds_factor:   optional pre-downscale of the full 1920x1200 image.
        partial:     keep only the first N pairs (quick val/debug).
        shuffle:     shuffle the file list at construction.
        jitter:      photometric jitter amplitude (0 disables).
        scale_min/scale_max: random-resize range, applied **before** the crop.
                     Both 1.0 (the default) reproduces round-one behaviour
                     exactly. The jitter factor is multiplied into the
                     `ds_factor` rescale so a sample is resampled ONCE, never
                     downscaled twice (see `effective_scale_range`).
    """

    num_classes = 7
    ignore_index = OFFROAD7_IGNORE_INDEX
    class_names = OFFROAD7_NAMES
    palette = OFFROAD7_PALETTE
    native_size = (1920, 1200)        # every RELLIS pylon frame, (W, H)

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
        scale_min: float = 1.0,
        scale_max: float = 1.0,
    ) -> None:
        if split not in RELLIS_FOLDS:
            raise ValueError(f"Unknown split {split!r}; choose from {list(RELLIS_FOLDS)}")
        if not (0.0 < scale_min <= scale_max):
            raise ValueError(
                f"need 0 < scale_min <= scale_max, got {scale_min}/{scale_max}")
        self.root = root
        self.split = split
        self.is_train = is_train
        self.crop_size = crop_size
        self.ds_factor = ds_factor
        self.jitter = jitter
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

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
        lo, hi = self.effective_scale_range()
        print(f"[RellisOffroad] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'}), crop {crop_size}, "
              f"effective scale {lo:.3f}-{hi:.3f} of 1920x1200 "
              f"(ds_factor {self.ds_factor}, jitter "
              f"{self.scale_min:.2f}-{self.scale_max:.2f})")

    # -- geometry ----------------------------------------------------------- #
    @property
    def _base_scale(self) -> float:
        """The `ds_factor` rescale expressed as a multiplicative scale."""
        if not self.ds_factor or self.ds_factor == 1.0:
            return 1.0
        return 1.0 / float(self.ds_factor)

    def effective_scale_range(self) -> Tuple[float, float]:
        """
        The single resampling factor actually applied, as (min, max).

        `ds_factor` and the scale jitter are **composed into one** resize, so
        `--ds-factor 2.0 --scale-jitter-min 0.5 --scale-jitter-max 2.0` samples
        a factor in [0.25, 1.0] of the native resolution in a single step
        rather than downscaling twice. On the eval path only `ds_factor`
        applies, so the range collapses to a point.
        """
        b = self._base_scale
        if not self.is_train:
            return b, b
        return b * self.scale_min, b * self.scale_max

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, img, lbl: np.ndarray):
        """Flip, then pad-if-needed + random crop, then photometric jitter.

        The scale jitter itself happens in `__getitem__`, fused with the
        `ds_factor` rescale.
        """
        if random.random() < 0.5:
            img = TF.hflip(img)
            lbl = lbl[:, ::-1].copy()
        img, lbl = random_crop_pair(img, lbl, self.crop_size, self.ignore_index)
        img = photometric_jitter(img, self.jitter)
        return img, lbl

    def __getitem__(self, idx: int):
        img = Image.open(self.images[idx]).convert("RGB")
        lbl = label_from_color_png(self.labels[idx])          # uint8, full res

        # One resampling step: ds_factor and the random scale jitter fused.
        scale = self._base_scale
        if self.is_train:
            scale *= sample_scale(self.scale_min, self.scale_max)
        img, lbl = resize_pair(img, lbl, scale)

        if self.is_train:
            img, lbl = self._augment(img, lbl)
        else:
            img, lbl = centre_crop_pair(img, lbl, self.crop_size, self.ignore_index)

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
