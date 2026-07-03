"""
SUN RGB-D indoor RGB dataset (37 classes) for EDL segmentation.

Reads the flat layout produced by `prepare_sunrgbd.py`:
    <root>/{train,test}/rgb/XXXXX.jpg
    <root>/{train,test}/label37/XXXXX.png   (uint8: 0..36, 255 = void)

RGB-only on purpose: the outdoor pipeline is RGB, and keeping one modality
gives a single SegFormer+EDL trainer across domains. (The HESFM ROS pipeline
can still consume depth at mapping time — depth is not needed by the 2D head.)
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

SUNRGBD37_IGNORE_INDEX = 255
SUNRGBD37_NAMES = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door",
    "window", "bookshelf", "picture", "counter", "blinds", "desk", "shelves",
    "curtain", "dresser", "pillow", "mirror", "floor_mat", "clothes",
    "ceiling", "books", "fridge", "tv", "paper", "towel", "shower_curtain",
    "box", "whiteboard", "person", "night_stand", "toilet", "sink", "lamp",
    "bathtub", "bag",
]

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class SunRgbdIndoor(data.Dataset):
    num_classes = 37
    ignore_index = SUNRGBD37_IGNORE_INDEX
    class_names = SUNRGBD37_NAMES
    palette = None  # use any 37-color palette at visualisation time

    def __init__(
        self,
        root: str,
        split: str = "train",
        is_train: bool = True,
        crop_size: Tuple[int, int] = (480, 640),
        partial: Optional[int] = None,
        shuffle: bool = True,
        jitter: float = 0.2,
    ) -> None:
        assert split in ("train", "test")
        self.is_train = is_train
        self.crop_size = crop_size
        self.jitter = jitter

        rgb_dir = os.path.join(root, split, "rgb")
        lbl_dir = os.path.join(root, split, "label37")
        if not (os.path.isdir(rgb_dir) and os.path.isdir(lbl_dir)):
            raise FileNotFoundError(
                f"Missing {rgb_dir} or {lbl_dir}. Run prepare_sunrgbd.py first.")

        stems = sorted(f[:-4] for f in os.listdir(lbl_dir) if f.endswith(".png"))
        self.images: List[str] = [os.path.join(rgb_dir, s + ".jpg") for s in stems]
        self.labels: List[str] = [os.path.join(lbl_dir, s + ".png") for s in stems]
        if shuffle:
            z = list(zip(self.images, self.labels))
            random.shuffle(z)
            self.images, self.labels = map(list, zip(*z))
        if partial is not None:
            self.images, self.labels = self.images[:partial], self.labels[:partial]
        print(f"[SunRgbdIndoor] split {split}: {len(self.images)} pairs "
              f"({'train' if is_train else 'eval'})")

    def __len__(self) -> int:
        return len(self.images)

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
        lbl = np.array(Image.open(self.labels[idx])).astype(np.int64)

        if self.is_train:
            img, lbl = self._augment(img, lbl)
        else:
            ch, cw = self.crop_size
            w, h = img.size
            if h < ch or w < cw:   # up-size small frames, then centre-crop
                img = img.resize((max(w, cw), max(h, ch)))
                lbl = np.array(Image.fromarray(lbl.astype(np.int32)).resize(
                    (max(w, cw), max(h, ch)), Image.NEAREST)).astype(np.int64)
                w, h = img.size
            top, left = (h - ch) // 2, (w - cw) // 2
            img = img.crop((left, top, left + cw, top + ch))
            lbl = lbl[top:top + ch, left:left + cw]

        img_t = TF.normalize(TF.to_tensor(img), _IMAGENET_MEAN, _IMAGENET_STD)
        lbl_t = torch.from_numpy(np.ascontiguousarray(lbl)).long()
        return img_t, lbl_t
