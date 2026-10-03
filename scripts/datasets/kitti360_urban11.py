"""
KITTI-360 urban 11-class label space for the E2-BKI urban mapping protocol
(paper Table ``tab:kitti``).  Single source of truth for the
Cityscapes/KITTI-360 ``semanticId`` -> 11-class remap, shared by
``scripts/benchmark/kitti360_precompute.py`` (the mapping benchmark) and by a
future 2-D trainer branch, exactly as ``datasets/rellis_offroad.py`` is shared
by the RELLIS precompute and trainer.

No torch import: the benchmark scripts must be able to read labels in a
torch-less environment (same constraint as ``benchmark/rellis_lidar.py``).

Label space on disk
-------------------
``data_2d_semantics/train/<seq>/image_00/semantic/<frame>.png`` is a single
channel uint8 PNG at the RECTIFIED image size (1408x376) holding the
KITTI-360 ``semanticId``, i.e. the Cityscapes ``id`` space extended with
ids 34..44.  Verified on disk for 2013_05_28_drive_0010_sync by decoding
``semantic`` against ``semantic_rgb`` on 68 frames: every id maps to exactly
one RGB and each RGB is the Cityscapes/KITTI-360 palette entry for that id
(see the run report for the printed table).  ids 0..33 are the Cityscapes
``id`` space; 34..44 are the KITTI-360 extension.  The *names* of 34..44 come
from the KITTI-360 label definition (``kitti360scripts/helpers/labels.py``),
which is NOT on this machine; the ids and their colours are from the data.

Target classes (E2-BKI Table III column order)
----------------------------------------------
    0 road   1 sidewalk  2 building  3 fence  4 pole  5 sign/light
    6 vegetation  7 terrain  8 person  9 car   10 truck

``sign/light`` is the ONLY many-to-one merge: both ``traffic light`` (19) and
``traffic sign`` (20) map to index 5.  E2-BKI prints that column as
"sign/light" and reports 11 classes while KITTI-360 annotates the two
separately, so the column has to be their union.  Every other target class is
fed by exactly one source id.

Ids that map to none of the 11 become ``URBAN11_IGNORE_INDEX`` (255): they are
excluded from the 2-D loss and from the mapping reference, exactly as RELLIS'
void/sky/fence/barrier/rubble are in ``rellis_offroad``.  The Dirichlet head
has C = 11 outputs and no "ignore" logit, so a wall or a bus still receives
some 11-way prediction; it is the *reference* that drops it.

Two label maps are provided because E2-BKI does not state its remap table:

``strict``  (default, ``ID2URBAN11``)
    only the 12 ids listed above are kept.
``folded``  (``ID2URBAN11_FOLDED``)
    additionally folds the ids that KITTI-360's own label definition gives a
    train id inside one of our 11 classes, plus the obvious semantic parents:
    wall(12) and gate(35) -> fence, garage(34) -> building,
    smallpole(37) -> pole, rider(25) -> person,
    bus(28)/caravan(29)/trailer(30) -> truck.
    This grows the labelled pixel share and changes several IoUs, so it is a
    different protocol, not a cosmetic variant: the choice is recorded in the
    frame set's ``index.json`` fingerprint and in the results JSON.

Which one E2-BKI used is unknown; ``strict`` is the default because it only
asserts what the 11 column headers literally say.

Author: Anonymous Authors
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

# --- target class set -------------------------------------------------------
URBAN11_IGNORE_INDEX = 255
URBAN11_NAMES = ["road", "sidewalk", "building", "fence", "pole", "sign/light",
                 "vegetation", "terrain", "person", "car", "truck"]
NUM_URBAN11_CLASSES = len(URBAN11_NAMES)

# Cityscapes colours of the source id that defines each target class, so a
# visualisation of our 11-class map is readable next to KITTI-360's own
# semantic_rgb.  sign/light takes the traffic-sign yellow.
URBAN11_PALETTE = [
    [128, 64, 128],    # 0  road        (id 7)
    [244, 35, 232],    # 1  sidewalk    (id 8)
    [70, 70, 70],      # 2  building    (id 11)
    [190, 153, 153],   # 3  fence       (id 13)
    [153, 153, 153],   # 4  pole        (id 17)
    [220, 220, 0],     # 5  sign/light  (ids 19 + 20)
    [107, 142, 35],    # 6  vegetation  (id 21)
    [152, 251, 152],   # 7  terrain     (id 22)
    [220, 20, 60],     # 8  person      (id 24)
    [0, 0, 142],       # 9  car         (id 26)
    [0, 0, 70],        # 10 truck       (id 27)
]

# --- source ids -------------------------------------------------------------
# name of every KITTI-360 semanticId, for reporting only.  ids 0..33 are
# Cityscapes; 34..44 are the KITTI-360 extension (names from the KITTI-360
# label definition, colours verified against semantic_rgb on disk).
KITTI360_ID_NAMES: Dict[int, str] = {
    0: "unlabeled", 1: "ego vehicle", 2: "rectification border", 3: "out of roi",
    4: "static", 5: "dynamic", 6: "ground", 7: "road", 8: "sidewalk",
    9: "parking", 10: "rail track", 11: "building", 12: "wall", 13: "fence",
    14: "guard rail", 15: "bridge", 16: "tunnel", 17: "pole", 18: "polegroup",
    19: "traffic light", 20: "traffic sign", 21: "vegetation", 22: "terrain",
    23: "sky", 24: "person", 25: "rider", 26: "car", 27: "truck", 28: "bus",
    29: "caravan", 30: "trailer", 31: "train", 32: "motorcycle", 33: "bicycle",
    34: "garage", 35: "gate", 36: "stop", 37: "smallpole", 38: "lamp",
    39: "trash bin", 40: "vending machine", 41: "box",
    42: "unknown construction", 43: "unknown vehicle", 44: "unknown object",
}

# strict map: exactly the 12 ids the 11 column headers name.
ID2URBAN11: Dict[int, int] = {
    7: 0,    # road
    8: 1,    # sidewalk
    11: 2,   # building
    13: 3,   # fence
    17: 4,   # pole
    19: 5,   # traffic light -> sign/light
    20: 5,   # traffic sign  -> sign/light
    21: 6,   # vegetation
    22: 7,   # terrain
    24: 8,   # person
    26: 9,   # car
    27: 10,  # truck
}

# folded map: strict + the ids KITTI-360's own label definition folds into one
# of these classes, + the obvious semantic parents (see the module docstring).
ID2URBAN11_FOLDED: Dict[int, int] = dict(ID2URBAN11)
ID2URBAN11_FOLDED.update({
    12: 3,   # wall      -> fence
    35: 3,   # gate      -> fence
    34: 2,   # garage    -> building
    37: 4,   # smallpole -> pole
    25: 8,   # rider     -> person
    28: 10,  # bus       -> truck
    29: 10,  # caravan   -> truck
    30: 10,  # trailer   -> truck
})

LABEL_MAPS: Dict[str, Dict[int, int]] = {"strict": ID2URBAN11,
                                         "folded": ID2URBAN11_FOLDED}
DEFAULT_LABEL_MAP = "strict"


def build_lut(label_map: str = DEFAULT_LABEL_MAP) -> np.ndarray:
    """256-entry uint8 LUT ``semanticId -> urban11 id`` (255 = ignore)."""
    if label_map not in LABEL_MAPS:
        raise ValueError(f"label_map must be one of {sorted(LABEL_MAPS)}, "
                         f"got {label_map!r}")
    lut = np.full(256, URBAN11_IGNORE_INDEX, dtype=np.uint8)
    for src, tgt in LABEL_MAPS[label_map].items():
        lut[int(src)] = int(tgt)
    return lut


_LUTS: Dict[str, np.ndarray] = {k: build_lut(k) for k in LABEL_MAPS}


def semantic_to_urban11(ids: np.ndarray,
                        label_map: str = DEFAULT_LABEL_MAP) -> np.ndarray:
    """KITTI-360 semanticId array -> urban11 ids (uint8, 255 = ignore)."""
    ids = np.asarray(ids)
    if ids.dtype.kind not in "iu":
        raise TypeError("semanticId must be integer")
    if ids.size and (ids.min() < 0 or ids.max() > 255):
        raise ValueError("semanticId out of uint8 range")
    return _LUTS[label_map][ids.astype(np.int64)]


def ignored_ids(label_map: str = DEFAULT_LABEL_MAP) -> List[int]:
    """Source ids present in ``KITTI360_ID_NAMES`` that map to ignore."""
    keep = LABEL_MAPS[label_map]
    return [i for i in sorted(KITTI360_ID_NAMES) if i not in keep]


def read_semantic_png(path: str, label_map: str = DEFAULT_LABEL_MAP
                      ) -> np.ndarray:
    """Read one ``semantic/<frame>.png`` and remap it to urban11 ids."""
    import cv2

    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if ids is None:
        raise ValueError(f"cannot read {path}")
    if ids.ndim == 3:
        ids = ids[..., 0]
    return semantic_to_urban11(ids.astype(np.int64), label_map)


# --- official E2-BKI split (Appendix A, p.12) --------------------------------
# "we split the dataset into sequences 00 and 02-06 for training (45,220
# frames); 07 and 09 for validation (13,372); and 10 for testing (2,688)".
# Verified on this machine: counting the annotated image_00 frames per sequence
# under data_2d_semantics/train reproduces 45,220 / 13,372 / 2,688 exactly, so
# "frames" means "all annotated frames of the sequence" and nothing else.
KITTI360_SPLIT: Dict[str, List[str]] = {
    "train": ["0000", "0002", "0003", "0004", "0005", "0006"],
    "val": ["0007", "0009"],
    "test": ["0010"],
}
SEQ_TEMPLATE = "2013_05_28_drive_{:04d}_sync"


def sequence_dirname(seq: str) -> str:
    """'0010' | '10' | '2013_05_28_drive_0010_sync' -> the on-disk dirname."""
    s = str(seq)
    if s.startswith("2013_05_28_drive_"):
        return s
    return SEQ_TEMPLATE.format(int(s))


def semantic_dir(root: str, seq: str) -> str:
    return os.path.join(os.path.expanduser(root), "data_2d_semantics", "train",
                        sequence_dirname(seq), "image_00", "semantic")


def annotated_frames(root: str, seq: str) -> List[int]:
    """Sorted frame indices with a 2-D semantic annotation for ``seq``."""
    out = []
    for p in glob.glob(os.path.join(semantic_dir(root, seq), "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.isdigit():
            out.append(int(stem))
    return sorted(out)


def semantic_path(root: str, seq: str, frame: int) -> str:
    return os.path.join(semantic_dir(root, seq), f"{int(frame):010d}.png")


def palette_bgr_lut(palette: Optional[List[List[int]]] = None) -> np.ndarray:
    """256x3 BGR LUT for cv2 overlays; unmapped/255 -> grey."""
    pal = URBAN11_PALETTE if palette is None else palette
    lut = np.full((256, 3), 128, dtype=np.uint8)
    for i, (r, g, b) in enumerate(pal):
        lut[i] = (b, g, r)
    return lut


def class_histogram(labels: np.ndarray) -> Tuple[np.ndarray, int]:
    """(counts over the 11 classes, number of ignored entries)."""
    labels = np.asarray(labels).ravel()
    valid = labels != URBAN11_IGNORE_INDEX
    counts = np.bincount(labels[valid].astype(np.int64),
                         minlength=NUM_URBAN11_CLASSES)
    return counts[:NUM_URBAN11_CLASSES], int((~valid).sum())
