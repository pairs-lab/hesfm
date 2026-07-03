#!/usr/bin/env python3
"""
One-time converter: raw SUN RGB-D release -> flat 37-class 2D segmentation set.

Input (as extracted from the official zips):
    <raw>/SUNRGBD/            from SUNRGBD.zip      (kv1/, kv2/, realsense/, xtion/)
    <raw>/SUNRGBDtoolbox/     from SUNRGBDtoolbox.zip

Each scene directory holds image/*.jpg and seg.mat, where seg.mat contains
`seglabel` (HxW indices into `names`) and `names` (instance label strings).
We map names -> the standard 37 classes via the toolbox's seg37list.mat and
write:
    <out>/{train,test}/rgb/XXXXX.jpg
    <out>/{train,test}/label37/XXXXX.png   (uint8: 0..36 = class, 255 = void)

The official train/test split comes from toolbox traintestSUNRGBD/allsplit.mat
(paths are recorded under '/n/fs/sun3d/data/SUNRGBD/'; we match on the relative
scene path). Run:
    python3 prepare_sunrgbd.py --raw <raw> --out <out>
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image
import scipy.io as sio


def load_seg37(toolbox: str) -> dict:
    """name (lower) -> class id 0..36 from seg37list.mat."""
    m = sio.loadmat(os.path.join(toolbox, "Metadata", "seg37list.mat"),
                    squeeze_me=True)
    seg37 = [str(s).strip().lower() for s in m["seg37list"]]
    return {name: i for i, name in enumerate(seg37)}


# Common alias spellings in per-scene `names` that differ from seg37list.
_ALIASES = {
    "bookshelf": "shelves", "book_shelf": "shelves",
    "nightstand": "night_stand", "night stand": "night_stand",
    "floormat": "floor_mat", "floor mat": "floor_mat",
    "tv": "television", "monitor": "television",
    "whiteboard": "whiteboard", "white_board": "whiteboard",
}


def load_split(toolbox: str) -> dict:
    """relative scene path -> 'train' | 'test' from allsplit.mat."""
    m = sio.loadmat(os.path.join(toolbox, "traintestSUNRGBD", "allsplit.mat"),
                    squeeze_me=True)

    def rel(p):
        p = str(p)
        key = "/SUNRGBD/"
        i = p.find(key)
        return p[i + len(key):].strip("/") if i >= 0 else p.strip("/")

    split = {}
    for p in np.atleast_1d(m["alltrain"]):
        split[rel(p)] = "train"
    for p in np.atleast_1d(m["alltest"]):
        split[rel(p)] = "test"
    return split


def find_scenes(sunrgbd_root: str):
    """Yield scene dirs: any directory containing both image/ and seg.mat."""
    for dirpath, dirnames, filenames in os.walk(sunrgbd_root):
        if "seg.mat" in filenames and "image" in dirnames:
            yield dirpath


def convert_scene(scene: str, name2id: dict):
    """Return (rgb_path, label_array uint8 HxW) or None on failure."""
    img_dir = os.path.join(scene, "image")
    jpgs = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png"))]
    if not jpgs:
        return None
    rgb_path = os.path.join(img_dir, sorted(jpgs)[0])

    try:
        seg = sio.loadmat(os.path.join(scene, "seg.mat"), squeeze_me=True)
    except Exception:
        return None
    seglabel = np.asarray(seg["seglabel"])
    names = [str(s).strip().lower() for s in np.atleast_1d(seg["names"])]

    # instance index (1-based into names) -> 37-class id (255 = void)
    lut = np.full(len(names) + 1, 255, dtype=np.uint8)
    for idx, name in enumerate(names, start=1):
        name = _ALIASES.get(name, name)
        cid = name2id.get(name)
        if cid is not None:
            lut[idx] = cid
    label = lut[np.clip(seglabel.astype(np.int64), 0, len(names))]
    return rgb_path, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="dir containing SUNRGBD/ and SUNRGBDtoolbox/")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sun_root = os.path.join(args.raw, "SUNRGBD")
    toolbox = os.path.join(args.raw, "SUNRGBDtoolbox")
    for p in (sun_root, toolbox):
        if not os.path.isdir(p):
            sys.exit(f"missing {p} — extract SUNRGBD.zip / SUNRGBDtoolbox.zip first")

    name2id = load_seg37(toolbox)
    split = load_split(toolbox)
    counts = {"train": 0, "test": 0, "skipped": 0, "unsplit": 0}

    for split_name in ("train", "test"):
        os.makedirs(os.path.join(args.out, split_name, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(args.out, split_name, "label37"), exist_ok=True)

    for scene in sorted(find_scenes(sun_root)):
        rel = os.path.relpath(scene, sun_root)
        which = split.get(rel)
        if which is None:
            counts["unsplit"] += 1
            continue
        res = convert_scene(scene, name2id)
        if res is None:
            counts["skipped"] += 1
            continue
        rgb_path, label = res
        idx = counts[which]
        stem = f"{idx:05d}"
        img = Image.open(rgb_path).convert("RGB")
        lbl = Image.fromarray(label)
        if lbl.size != img.size:
            lbl = lbl.resize(img.size, Image.NEAREST)
        img.save(os.path.join(args.out, which, "rgb", stem + ".jpg"), quality=95)
        lbl.save(os.path.join(args.out, which, "label37", stem + ".png"))
        counts[which] += 1
        if (counts["train"] + counts["test"]) % 500 == 0:
            print(f"  converted {counts['train']} train / {counts['test']} test ...")

    print(f"done: {counts['train']} train / {counts['test']} test "
          f"(skipped {counts['skipped']}, unsplit {counts['unsplit']})")
    print(f"expected ≈ 5285 train / 5050 test")


if __name__ == "__main__":
    main()
