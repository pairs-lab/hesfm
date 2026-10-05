#!/usr/bin/env python3
"""
Score a HESFM map against STONE's voxel ground truth, on the grid STONE
ACTUALLY RELEASED.

Which grid
----------
STONE's paper says 0.2 m voxels over +-25.6 m.  The released ``gts`` do not:
every ``gts/<scene>/<token>/labels.npz`` holds key ``label`` of shape
(200, 200, 16) uint8, which is 0.4 m voxels over
``[-40, -40, -1] .. [40, 40, 5.4]`` in the keyframe's EGO frame (the usual
Occ3D-nuScenes layout, axis order [x][y][z]).  The two disagree; this script
uses the RELEASED grid and says so in every report it writes.  Verified here
rather than assumed: LiDAR returns of a keyframe, moved into the ego frame with
``lidar2ego_*`` and binned on this grid, land on a labelled (non-255) voxel
92.8 % of the time, while swapping the x and y axes drops that to 65.4 %.

Classes (``v1.0-trainval/category.json``)
-----------------------------------------
======  ==========================  ======================================
id      category.json name          meaning
======  ==========================  ======================================
0       noise                       free space / empty voxel
1       flat.driveable_surface      Traversable
2       flat.other                  Potentially traversable
3       terrain.non_drivable        Non-traversable
255     static.other                ignore -- excluded from every count
======  ==========================  ======================================

89.3 % of all voxels are 255.  Of the rest, free dominates and class 1 is rare:
free 82.6 %, traversable 0.7 %, potentially 6.6 %, non-traversable 10.1 %.
Measured over 300 of the 50,878 released volumes, reproducible with::

  fs = sorted(glob.glob(f"{root}/gts/*/*/labels.npz")); random.seed(0)
  tot = sum(np.bincount(np.load(f)["label"].ravel(), minlength=256)
            for f in random.sample(fs, 300))

Class 1 being this rare is why per-frame IoU must never be averaged (see
Pooling): a keyframe with no class-1 voxel at all is common.

What is scored
--------------
Input is the CSV ``hesfm_benchmark --dump-map`` writes --- columns
``x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost`` --- which holds
*only the occupied cells* of the map (``SemanticMap::getCellViews``).  Per
keyframe:

1. map cells are moved into that keyframe's EGO frame by inverting
   ``ego2global_{rotation,translation}`` of its info dict
   (``ego = R_e2g^T (global - t_e2g)``, quaternion in nuScenes ``w,x,y,z``
   order);
2. binned onto the released 200x200x16 grid;
3. several map cells can land in one GT voxel, so f_trav / vacuity are reduced
   per voxel (``--reduce mean|min|max``);
4. the reduced f_trav is turned into a STONE class.  Our semantic ontology is
   not STONE's, so f_trav in [0, 1] is the quantity thresholded, and the
   thresholds are a DECISION, exposed as flags and sweepable:

       f_trav >= --trav-hi            -> 1 Traversable
       --trav-lo <= f_trav < --trav-hi-> 2 Potentially traversable
       f_trav <  --trav-lo            -> 3 Non-traversable

   A voxel with no map cell is predicted FREE (class 0) --- the map only
   carries occupied cells, so absence is the free prediction.  ``--max-vacuity``
   additionally treats a voxel whose reduced vacuity exceeds the bound as if it
   had no cell (HESFM's uncertainty gate); thresholds are applied to the
   per-voxel *reduced* values, which is also what the sweep does, so the sweep
   and the primary path agree exactly.
5. the confusion matrix is accumulated against ``labels.npz`` with 255
   excluded.

Reported: IoU for Traversable / Potentially / Non-traversable, mIoU over those
three (STONE's convention --- free is EXCLUDED from mIoU), free IoU for
reference, and IoU_occ for occupied ({1,2,3}) vs free.

Pooling
-------
Confusion matrices are pooled over keyframes and scenes and IoU is computed
ONCE at the end, never by averaging per-frame IoU --- the same discipline as
``pool_folds.py``, and for the same reason: a keyframe can contain zero voxels
of a class, and class 1 is rare enough that this is common, so a per-frame IoU
of ``0/(0+FP+0)`` would be averaged in as a real zero.  ``--json`` writes the
pooled matrix and the sweep histogram; ``merge`` sums several of those and
recomputes, so scenes can be run separately and pooled afterwards.

Unobserved ground truth is never dropped.  Two conventions are always printed
side by side:

``unobserved=free``  a GT voxel with no map cell is a free prediction (the
                     dense-volume convention: a miss for 1/2/3, a hit for 0);
``unobserved=miss``  it is added to that class's false negatives and can never
                     be a true positive (``pool_folds.py --count-unobserved``).

Counters printed for every run: map cells outside the grid, and GT voxels with
no map cell at all, per class.

Usage
-----
::

  PY=~/.venvs/edl-train/bin/python
  # score a dumped map for one scene
  $PY scripts/benchmark/stone_eval.py eval --map /path/map_final.csv \
      --scene scene-0003 --json /path/stone_scene0003.json

  # threshold sweep from the same single pass
  $PY scripts/benchmark/stone_eval.py eval --map /path/map_final.csv \
      --scene scene-0003 --sweep-trav --sweep-vacuity

  # pool several scenes scored separately
  $PY scripts/benchmark/stone_eval.py merge a.json b.json --json pooled.json

  # end-to-end check of the evaluator with no map: GT fed back as a perfect
  # prediction (must give mIoU 100), then deliberately corrupted
  $PY scripts/benchmark/stone_eval.py selftest --scene scene-0003

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# the grid STONE released (NOT the 0.2 m / +-25.6 m grid of STONE's paper)
# --------------------------------------------------------------------------- #
PC_MIN = np.array([-40.0, -40.0, -1.0], dtype=np.float64)
PC_MAX = np.array([40.0, 40.0, 5.4], dtype=np.float64)
GRID_SHAPE = (200, 200, 16)            # [x][y][z]
VOXEL = 0.4
GRID_TAG = "released: 0.4 m over [-40,-40,-1]..[40,40,5.4], 200x200x16, ego frame"
PAPER_TAG = "STONE's paper instead says 0.2 m over +-25.6 m; the two disagree"

IGNORE = 255
NUM_CLASSES = 4
CLASS_NAMES = ["free", "traversable", "potentially", "non_traversable"]
MIOU_CLASSES = (1, 2, 3)               # STONE convention: free excluded
OCC_CLASSES = (1, 2, 3)

DEFAULT_ROOT = os.environ.get("STONE_ROOT") or os.path.join(
    os.path.expanduser("~"), "hesfm_dataset", "STONE")
DUMP_HEADER = "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost"
DUMP_COLS = DUMP_HEADER.split(",")

# horizontal half-diagonal of the grid box is sqrt(40^2+40^2) = 56.57 m; a map
# cell farther than this from the ego origin cannot be inside the box.
PREFILTER_RADIUS = 57.0


def _check_grid() -> None:
    step = (PC_MAX - PC_MIN) / np.asarray(GRID_SHAPE, dtype=np.float64)
    if not np.allclose(step, VOXEL):
        raise AssertionError(f"grid constants inconsistent: step {step} != {VOXEL}")


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    """nuScenes quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n == 0.0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def ego_from_global(xyz_global: np.ndarray, R_e2g: np.ndarray,
                    t_e2g: np.ndarray) -> np.ndarray:
    """ego = R_e2g^T (global - t_e2g)."""
    return (xyz_global - t_e2g) @ R_e2g


def global_from_ego(xyz_ego: np.ndarray, R_e2g: np.ndarray,
                    t_e2g: np.ndarray) -> np.ndarray:
    return xyz_ego @ R_e2g.T + t_e2g


def voxel_centers_ego(idx: np.ndarray) -> np.ndarray:
    """(N,3) integer voxel indices -> ego-frame centres."""
    return PC_MIN + (idx.astype(np.float64) + 0.5) * VOXEL


# --------------------------------------------------------------------------- #
# STONE metadata
# --------------------------------------------------------------------------- #
def infos_path(root: str, split: str) -> str:
    return os.path.join(root, f"bevdetv2-nuscenes_infos_{split}.pkl")


def load_infos(root: str, splits: Sequence[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for sp in splits:
        p = infos_path(root, sp)
        if not os.path.isfile(p):
            raise SystemExit(f"missing split file {p}")
        with open(p, "rb") as fh:
            doc = pickle.load(fh)
        if "infos" not in doc:
            raise SystemExit(f"{p}: no 'infos' key (keys: {sorted(doc)})")
        for info in doc["infos"]:
            info = dict(info)
            info["_split"] = sp
            out.append(info)
    return out


def keyframes_for(root: str, split: str, scenes: Optional[Sequence[str]],
                  tokens: Optional[Sequence[str]], every: int,
                  max_keyframes: Optional[int]) -> List[Dict[str, Any]]:
    splits = ["val", "train"] if split == "auto" else [split]
    infos = load_infos(root, splits)
    want_scenes = set(scenes) if scenes else None
    want_tokens = set(tokens) if tokens else None
    sel = [i for i in infos
           if (want_scenes is None or i.get("scene_name") in want_scenes)
           and (want_tokens is None or i.get("token") in want_tokens)]
    if not sel:
        raise SystemExit(
            f"no keyframes matched (scenes={scenes}, tokens={tokens}, split={split}). "
            f"loaded {len(infos)} infos from {splits}")
    if want_tokens is None and split == "auto":
        # one scene lives in exactly one split; keep the split that has it
        by_split: Dict[str, int] = {}
        for i in sel:
            by_split[i["_split"]] = by_split.get(i["_split"], 0) + 1
        if len(by_split) > 1:
            print(f"[warn] requested scenes span splits {by_split}; keeping all",
                  file=sys.stderr)
    sel.sort(key=lambda i: (str(i.get("scene_name")), int(i.get("timestamp", 0))))
    if every > 1:
        sel = sel[::every]
    if max_keyframes:
        sel = sel[:max_keyframes]
    return sel


def gt_path(root: str, info: Dict[str, Any]) -> str:
    """Local path of the keyframe's labels.npz.

    ``occ_path`` in the pkl is the authors' training path
    (``./data/STONE_nus_dataset/gts/<scene>/<token>``); the local layout is
    ``<root>/gts/<scene>/<token>/labels.npz``.
    """
    p = os.path.join(root, "gts", str(info["scene_name"]), str(info["token"]),
                     "labels.npz")
    if os.path.isfile(p):
        return p
    occ = str(info.get("occ_path", ""))
    if occ:
        tail = occ.replace("\\", "/").split("/gts/", 1)
        if len(tail) == 2:
            alt = os.path.join(root, "gts", tail[1], "labels.npz")
            if os.path.isfile(alt):
                return alt
    raise SystemExit(f"missing ground truth for {info.get('token')}: {p}")


def load_gt(path: str) -> np.ndarray:
    with np.load(path) as d:
        if "label" not in d:
            raise SystemExit(f"{path}: no 'label' array (keys {list(d.keys())})")
        lab = d["label"]
    if lab.shape != GRID_SHAPE:
        raise SystemExit(f"{path}: shape {lab.shape} != released grid {GRID_SHAPE}")
    return np.ascontiguousarray(lab)


# --------------------------------------------------------------------------- #
# map CSV
# --------------------------------------------------------------------------- #
class MapCells:
    """Occupied cells of a dumped HESFM map, in the GLOBAL frame."""

    def __init__(self, xyz: np.ndarray, f_trav: np.ndarray, vacuity: np.ndarray,
                 source: str, label: Optional[np.ndarray] = None):
        self.xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        self.f_trav = np.ascontiguousarray(f_trav, dtype=np.float64)
        self.vacuity = np.ascontiguousarray(vacuity, dtype=np.float64)
        self.source = source
        self.n = int(self.xyz.shape[0])
        if not (self.f_trav.shape == self.vacuity.shape == (self.n,)):
            raise ValueError("column length mismatch in map dump")
        # The map's OWN argmax class, written by dumpMap as `label`
        # (src/tools/hesfm_benchmark.cpp). For a 4-class STONE payload this IS
        # a STONE class id, so it is the thing to score. Older dumps may lack
        # the column, hence Optional.
        self.label = None
        if label is not None:
            lab = np.ascontiguousarray(label).round().astype(np.int64)
            if lab.shape != (self.n,):
                raise ValueError("column length mismatch in map dump")
            self.label = lab


def resolve_map_path(path: str) -> str:
    if os.path.isdir(path):
        cand = os.path.join(path, "map_final.csv")
        if os.path.isfile(cand):
            return cand
        raise SystemExit(f"{path} is a directory with no map_final.csv in it")
    if not os.path.isfile(path):
        raise SystemExit(f"missing map dump {path}")
    return path


def read_map_csv(path: str) -> Dict[str, np.ndarray]:
    path = resolve_map_path(path)
    with open(path, "r") as fh:
        head = fh.readline().strip()
    cols = [c.strip() for c in head.split(",")]
    if cols[:3] != ["x", "y", "z"]:
        raise SystemExit(
            f"{path}: header is {head!r}; expected the --dump-map header "
            f"{DUMP_HEADER!r}")
    missing = [c for c in ("f_trav", "vacuity") if c not in cols]
    if missing:
        raise SystemExit(
            f"{path}: columns {missing} absent (header {head!r}). Re-run "
            f"hesfm_benchmark --dump-map with a build that writes "
            f"{DUMP_HEADER!r}.")
    try:
        import pandas as pd
        df = pd.read_csv(path)
        data = {c: df[c].to_numpy(dtype=np.float64) for c in cols if c in df}
    except ImportError:
        arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
        data = {c: arr[:, i] for i, c in enumerate(cols)}
    data["_path"] = path  # type: ignore[assignment]
    return data


def load_map(path: str, map_frame: str, origin_info: Optional[Dict[str, Any]]
             ) -> MapCells:
    data = read_map_csv(path)
    src = str(data.pop("_path"))
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1)
    if map_frame == "ego":
        if origin_info is None:
            raise SystemExit("--map-frame ego needs a keyframe to define the frame")
        R = quat_to_rot(origin_info["ego2global_rotation"])
        t = np.asarray(origin_info["ego2global_translation"], dtype=np.float64)
        xyz = global_from_ego(xyz, R, t)
    elif map_frame != "global":
        raise SystemExit(f"unknown --map-frame {map_frame}")
    bad = ~np.isfinite(xyz).all(1)
    if bad.any():
        print(f"[warn] {int(bad.sum())} map cells have non-finite xyz: dropped",
              file=sys.stderr)
        keep = ~bad
        xyz, data = xyz[keep], {k: v[keep] for k, v in data.items()}
    warn_text_precision(xyz, map_frame)
    return MapCells(xyz, data["f_trav"], data["vacuity"], src,
                    label=data.get("label"))


def warn_text_precision(xyz: np.ndarray, map_frame: str) -> float:
    """Warn when the dump's TEXT precision is coarse against the 0.4 m voxel.

    ``dumpMap`` (``src/tools/hesfm_benchmark.cpp``) writes ``dump << v.x`` with
    no precision call, so std::ostream's default 6 SIGNIFICANT digits apply.
    That is harmless in a sequence-local frame but not in nuScenes global
    coordinates, where |x| ~ 18,600 m leaves a 0.1 m step (so up to 0.05 m of
    error, 12.5 % of a voxel).  Measured on a stand-in perfect map whose cells
    sit at random
    positions inside their voxel: mIoU 100.00 at full precision, 92.36 after
    rounding the same coordinates to 6 significant digits in the global frame,
    100.00 in the ego frame or at 8 significant digits.  Returns the quantum.
    """
    if xyz.shape[0] == 0:
        return 0.0
    mag = float(np.abs(xyz[:, :2]).max())
    if mag <= 0.0:
        return 0.0
    quantum = 10.0 ** (np.floor(np.log10(mag)) - 5)   # 6 significant digits
    looks_rounded = bool(np.all(
        np.abs(xyz[:, 0] - np.round(xyz[:, 0] / quantum) * quantum) < quantum * 1e-6))
    if quantum > 0.01 * VOXEL and looks_rounded:
        print(f"[warn] the map dump carries only ~6 significant digits and "
              f"|x| reaches {mag:.0f} m, so its text quantum is {quantum:g} m "
              f"= {quantum / VOXEL * 100:.1f} % of a {VOXEL} m voxel. Measured "
              f"cost on a perfect stand-in map: mIoU 100.00 -> 92.36. Dump the "
              f"map in a sequence-local frame and pass --map-frame ego, or "
              f"raise the precision in dumpMap "
              f"(src/tools/hesfm_benchmark.cpp).", file=sys.stderr)
    elif quantum > 0.01 * VOXEL and map_frame == "global":
        print(f"[note] |x| reaches {mag:.0f} m; at 6 significant digits a dump "
              f"at this scale would quantise to {quantum:g} m "
              f"({quantum / VOXEL * 100:.1f} % of a voxel). This dump carries "
              f"more digits than that, so nothing is lost.", file=sys.stderr)
    return float(quantum)


class CellHash:
    """Coarse 2-D bucket index over global x/y, so a keyframe only touches the
    map cells that can possibly fall inside its 80 x 80 m box."""

    def __init__(self, xy: np.ndarray, bin_size: float = 20.0):
        self.bin = float(bin_size)
        self.empty = np.zeros(0, dtype=np.int64)
        if xy.shape[0] == 0:
            self.table: Dict[int, Tuple[int, int]] = {}
            self.order = self.empty
            self.kx0 = self.ky0 = 0
            self.nx = self.ny = 0
            return
        key = np.floor(xy / self.bin).astype(np.int64)
        self.kx0, self.ky0 = int(key[:, 0].min()), int(key[:, 1].min())
        self.nx = int(key[:, 0].max()) - self.kx0 + 1
        self.ny = int(key[:, 1].max()) - self.ky0 + 1
        lin = (key[:, 0] - self.kx0) * self.ny + (key[:, 1] - self.ky0)
        self.order = np.argsort(lin, kind="stable")
        lin_s = lin[self.order]
        uniq, start = np.unique(lin_s, return_index=True)
        stop = np.append(start[1:], lin_s.size)
        self.table = {int(u): (int(a), int(b)) for u, a, b in zip(uniq, start, stop)}

    def query(self, cx: float, cy: float, radius: float) -> np.ndarray:
        if not self.table:
            return self.empty
        # Clamp to the index range before forming the linear key: an
        # out-of-range iy would alias onto a different (ix, iy) bucket and the
        # same cell would be returned twice.
        ix0 = max(int(np.floor((cx - radius) / self.bin)), self.kx0)
        ix1 = min(int(np.floor((cx + radius) / self.bin)), self.kx0 + self.nx - 1)
        iy0 = max(int(np.floor((cy - radius) / self.bin)), self.ky0)
        iy1 = min(int(np.floor((cy + radius) / self.bin)), self.ky0 + self.ny - 1)
        chunks = []
        for ix in range(ix0, ix1 + 1):
            base = (ix - self.kx0) * self.ny - self.ky0
            for iy in range(iy0, iy1 + 1):
                rng = self.table.get(base + iy)
                if rng is not None:
                    chunks.append(self.order[rng[0]:rng[1]])
        if not chunks:
            return self.empty
        return np.concatenate(chunks)


# --------------------------------------------------------------------------- #
# accumulator  (pooled; IoU is computed ONCE, at the end)
# --------------------------------------------------------------------------- #
class Accumulator:
    """Everything that must be summed before any IoU is formed."""

    def __init__(self, n_trav_bins: int = 100, n_vac_bins: int = 100):
        self.nt = int(n_trav_bins)
        self.nv = int(n_vac_bins)
        # gt x pred, for GT voxels that got a prediction from a (gated) map cell
        self.conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        # GT voxels with no map cell at all  (never dropped)
        self.nocell_nomap = np.zeros(NUM_CLASSES, dtype=np.int64)
        # GT voxels whose only map cells were rejected by --max-vacuity
        self.nocell_gated = np.zeros(NUM_CLASSES, dtype=np.int64)
        # gt x f_trav bin x vacuity bin, over every non-ignore voxel with a cell;
        # ungated, so a vacuity sweep can reconstruct any gate.
        self.hist = np.zeros((NUM_CLASSES, self.nt, self.nv), dtype=np.int64)
        self.gt_voxels = np.zeros(NUM_CLASSES, dtype=np.int64)   # non-ignore GT
        self.gt_ignored = 0
        self.n_keyframes = 0
        self.scenes: Dict[str, int] = {}
        self.map_cells = 0            # cells in the dump (per map, max over maps)
        self.cell_placements = 0      # keyframes x map cells (outside denominator)
        self.cells_in_grid = 0        # (cell, keyframe) pairs inside the box
        self.cells_gated = 0          # cells in voxels rejected by --max-vacuity
        self.voxels_with_cells = 0    # non-ignore voxels holding >=1 cell

    # -- merging ---------------------------------------------------------- #
    def add(self, other: "Accumulator") -> None:
        if (self.nt, self.nv) != (other.nt, other.nv):
            raise SystemExit(
                f"histogram bin counts differ ({self.nt}x{self.nv} vs "
                f"{other.nt}x{other.nv}); cannot pool")
        self.conf += other.conf
        self.nocell_nomap += other.nocell_nomap
        self.nocell_gated += other.nocell_gated
        self.hist += other.hist
        self.gt_voxels += other.gt_voxels
        self.gt_ignored += other.gt_ignored
        self.n_keyframes += other.n_keyframes
        for k, v in other.scenes.items():
            self.scenes[k] = self.scenes.get(k, 0) + v
        self.map_cells = max(self.map_cells, other.map_cells)
        self.cell_placements += other.cell_placements
        self.cells_in_grid += other.cells_in_grid
        self.cells_gated += other.cells_gated
        self.voxels_with_cells += other.voxels_with_cells

    @property
    def nocell(self) -> np.ndarray:
        """GT voxels with no usable prediction = no cell at all + gated away."""
        return self.nocell_nomap + self.nocell_gated

    # -- serialisation ---------------------------------------------------- #
    def to_dict(self) -> Dict[str, Any]:
        return dict(
            grid=dict(tag=GRID_TAG, paper_note=PAPER_TAG, voxel=VOXEL,
                      shape=list(GRID_SHAPE), pc_min=PC_MIN.tolist(),
                      pc_max=PC_MAX.tolist()),
            class_names=CLASS_NAMES, miou_classes=list(MIOU_CLASSES),
            n_trav_bins=self.nt, n_vac_bins=self.nv,
            confusion=self.conf.ravel().tolist(),
            nocell_nomap=self.nocell_nomap.tolist(),
            nocell_gated=self.nocell_gated.tolist(),
            hist=self.hist.ravel().tolist(),
            gt_voxels=self.gt_voxels.tolist(), gt_ignored=int(self.gt_ignored),
            n_keyframes=int(self.n_keyframes), scenes=self.scenes,
            map_cells=int(self.map_cells),
            cell_placements=int(self.cell_placements),
            cells_in_grid=int(self.cells_in_grid),
            cells_gated=int(self.cells_gated),
            voxels_with_cells=int(self.voxels_with_cells),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Accumulator":
        a = cls(int(d["n_trav_bins"]), int(d["n_vac_bins"]))
        a.conf = np.asarray(d["confusion"], dtype=np.int64).reshape(
            NUM_CLASSES, NUM_CLASSES)
        a.nocell_nomap = np.asarray(d["nocell_nomap"], dtype=np.int64)
        a.nocell_gated = np.asarray(d["nocell_gated"], dtype=np.int64)
        a.hist = np.asarray(d["hist"], dtype=np.int64).reshape(
            NUM_CLASSES, a.nt, a.nv)
        a.gt_voxels = np.asarray(d["gt_voxels"], dtype=np.int64)
        a.gt_ignored = int(d["gt_ignored"])
        a.n_keyframes = int(d["n_keyframes"])
        a.scenes = dict(d.get("scenes", {}))
        a.map_cells = int(d.get("map_cells", 0))
        a.cell_placements = int(d.get("cell_placements", 0))
        a.cells_in_grid = int(d.get("cells_in_grid", 0))
        a.cells_gated = int(d.get("cells_gated", 0))
        a.voxels_with_cells = int(d.get("voxels_with_cells", 0))
        return a


# --------------------------------------------------------------------------- #
# metrics  (pooled matrix in, numbers out -- no per-frame IoU anywhere)
# --------------------------------------------------------------------------- #
def classify(f_trav: np.ndarray, trav_lo: float, trav_hi: float) -> np.ndarray:
    """f_trav -> STONE class 1/2/3 (never 0: these voxels hold a map cell)."""
    pred = np.full(f_trav.shape, 3, dtype=np.int64)
    pred[f_trav >= trav_lo] = 2
    pred[f_trav >= trav_hi] = 1
    return pred


def metrics_from(conf: np.ndarray, nocell: np.ndarray,
                 unobserved: str) -> Dict[str, Any]:
    """IoU / mIoU / IoU_occ from a POOLED confusion matrix.

    ``unobserved='free'``  nocell is folded into the free prediction column;
    ``unobserved='miss'``  nocell is added to false negatives only, so an
                           unobserved voxel can never be a true positive.
    """
    conf = conf.astype(np.float64)
    nocell = nocell.astype(np.float64)
    if unobserved == "free":
        c = conf.copy()
        c[:, 0] += nocell
        extra_fn = np.zeros(NUM_CLASSES)
    elif unobserved == "miss":
        c = conf.copy()
        extra_fn = nocell
    else:
        raise ValueError(unobserved)

    tp = np.diag(c).copy()
    fp = c.sum(0) - np.diag(c)
    fn = c.sum(1) - np.diag(c) + extra_fn
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1.0), np.nan)
    support = conf.sum(1) + nocell
    scored = [k for k in MIOU_CLASSES if support[k] > 0]
    miou = float(np.nanmean([iou[k] for k in scored])) if scored else float("nan")

    occ = list(OCC_CLASSES)
    tp_occ = c[np.ix_(occ, occ)].sum()
    fp_occ = c[0, occ].sum()
    fn_occ = c[np.ix_(occ, [0])].sum() + extra_fn[occ].sum()
    den_occ = tp_occ + fp_occ + fn_occ
    iou_occ = float(tp_occ / den_occ) if den_occ > 0 else float("nan")

    total = c.sum() + extra_fn.sum()
    acc = float(np.diag(c).sum() / total) if total > 0 else float("nan")
    return dict(
        unobserved=unobserved,
        iou=[None if not np.isfinite(v) else float(v) for v in iou],
        miou=miou, miou_classes=scored, iou_occ=iou_occ, acc=acc,
        support=[int(v) for v in support],
        tp=[int(v) for v in tp], fp=[int(v) for v in fp], fn=[int(v) for v in fn],
    )


def hist_confusion(hist: np.ndarray, nocell_nomap: np.ndarray, t_lo_bin: int,
                   t_hi_bin: int, vac_bin: int) -> Tuple[np.ndarray, np.ndarray]:
    """Confusion matrix + nocell implied by bin-edge thresholds.

    ``vac_bin`` is exclusive: bins [0, vac_bin) are kept, the rest are gated
    away and become 'no usable cell'.  Used only by the sweep (and by the
    self-consistency check against the exact matrix).
    """
    nt = hist.shape[1]
    kept = hist[:, :, :vac_bin].sum(2)                  # (4, nt)
    gated = hist[:, :, vac_bin:].sum(axis=(1, 2))       # (4,)
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    conf[:, 1] = kept[:, t_hi_bin:nt].sum(1)
    conf[:, 2] = kept[:, t_lo_bin:t_hi_bin].sum(1)
    conf[:, 3] = kept[:, 0:t_lo_bin].sum(1)
    return conf, nocell_nomap + gated


def bin_of(value: float, nbins: int) -> int:
    return int(min(max(int(round(value * nbins)), 0), nbins))


# --------------------------------------------------------------------------- #
# the per-keyframe core
# --------------------------------------------------------------------------- #
def reduce_per_voxel(flat: np.ndarray, vals: Sequence[np.ndarray], how: str
                     ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Group ``vals`` by voxel id ``flat``; returns (uniq ids, counts, reduced)."""
    if flat.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, [np.zeros(0, dtype=np.float64) for _ in vals]
    order = np.argsort(flat, kind="stable")
    fs = flat[order]
    uniq, start, counts = np.unique(fs, return_index=True, return_counts=True)
    out = []
    for v in vals:
        vo = np.ascontiguousarray(v[order], dtype=np.float64)
        if how == "mean":
            out.append(np.add.reduceat(vo, start) / counts)
        elif how == "min":
            out.append(np.minimum.reduceat(vo, start))
        elif how == "max":
            out.append(np.maximum.reduceat(vo, start))
        else:
            raise ValueError(f"unknown --reduce {how}")
    return uniq, counts, out


def majority_per_voxel(flat: np.ndarray, labels: np.ndarray,
                       uniq: np.ndarray, n_bins: int) -> np.ndarray:
    """Most common ``labels`` value inside each voxel of ``uniq``.

    A categorical column cannot be averaged, so the scalar reductions of
    ``reduce_per_voxel`` do not apply to it. Ties go to the HIGHER class id,
    which on STONE's ordinal scale (1 traversable, 2 potentially, 3 non-
    traversable) is the more hazardous answer, the safe direction for a
    traversability map.
    """
    if flat.size == 0:
        return np.zeros(0, dtype=np.int64)
    rank = np.searchsorted(uniq, flat)
    lin = rank * n_bins + labels
    cnt = np.bincount(lin, minlength=uniq.size * n_bins).reshape(uniq.size, n_bins)
    return n_bins - 1 - cnt[:, ::-1].argmax(1)


def accumulate_keyframe(acc: Accumulator, cells: MapCells, chash: CellHash,
                        info: Dict[str, Any], lab: np.ndarray, args) -> None:
    R = quat_to_rot(info["ego2global_rotation"])
    t = np.asarray(info["ego2global_translation"], dtype=np.float64)

    acc.n_keyframes += 1
    scene = str(info.get("scene_name", "?"))
    acc.scenes[scene] = acc.scenes.get(scene, 0) + 1
    acc.map_cells = max(acc.map_cells, cells.n)
    acc.cell_placements += cells.n

    lab_flat = lab.reshape(-1)
    gt_all = np.bincount(lab_flat, minlength=256).astype(np.int64)
    acc.gt_voxels += gt_all[:NUM_CLASSES]
    acc.gt_ignored += int(gt_all[IGNORE])

    cand = chash.query(float(t[0]), float(t[1]), PREFILTER_RADIUS)
    if cand.size:
        ego = ego_from_global(cells.xyz[cand], R, t)
        idx = np.floor((ego - PC_MIN) / VOXEL).astype(np.int64)
        inside = ((idx >= 0).all(1)
                  & (idx[:, 0] < GRID_SHAPE[0])
                  & (idx[:, 1] < GRID_SHAPE[1])
                  & (idx[:, 2] < GRID_SHAPE[2]))
        idx = idx[inside]
        sub = cand[inside]
    else:
        idx = np.zeros((0, 3), dtype=np.int64)
        sub = np.zeros(0, dtype=np.int64)
    acc.cells_in_grid += int(idx.shape[0])

    flat = (idx[:, 0] * GRID_SHAPE[1] + idx[:, 1]) * GRID_SHAPE[2] + idx[:, 2]
    uniq, counts, (t_red, v_red) = reduce_per_voxel(
        flat, [cells.f_trav[sub], cells.vacuity[sub]], args.reduce)
    lab_red = (majority_per_voxel(flat, cells.label[sub], uniq, NUM_CLASSES)
               if (getattr(args, "predict", "label") == "label"
                   and cells.label is not None
                   and uniq.size) else None)

    if uniq.size == 0:
        acc.nocell_nomap += gt_all[:NUM_CLASSES]
        return

    gt = lab_flat[uniq].astype(np.int64)
    keep = gt != IGNORE                              # 255 excluded everywhere
    gt_k, t_k, v_k, n_k = gt[keep], t_red[keep], v_red[keep], counts[keep]
    l_k = lab_red[keep] if lab_red is not None else None
    acc.voxels_with_cells += int(gt_k.size)

    # sweep histogram: every non-ignore voxel with a cell, ungated
    if gt_k.size:
        tb = np.clip((t_k * acc.nt).astype(np.int64), 0, acc.nt - 1)
        vb = np.clip((v_k * acc.nv).astype(np.int64), 0, acc.nv - 1)
        lin = (gt_k * acc.nt + tb) * acc.nv + vb
        acc.hist += np.bincount(
            lin, minlength=NUM_CLASSES * acc.nt * acc.nv
        ).astype(np.int64).reshape(NUM_CLASSES, acc.nt, acc.nv)

    gated = v_k > args.max_vacuity
    acc.cells_gated += int(n_k[gated].sum())
    acc.nocell_gated += np.bincount(gt_k[gated], minlength=NUM_CLASSES)[:NUM_CLASSES]

    obs = ~gated
    if obs.any():
        # The map's own argmax when we have it. Thresholding f_trav cannot
        # express STONE's 3-way decision: f_trav is a single traversability
        # score, so "potentially traversable" and "non-traversable" both sit
        # at its low end and no pair of thresholds separates them. Measured:
        # an ORACLE map (per-point accuracy 1.000) scored 16.70 mIoU with
        # IoU_P exactly 0.00 through the f_trav path.
        pred = (l_k[obs] if l_k is not None
                else classify(t_k[obs], args.trav_lo, args.trav_hi))
        lin = gt_k[obs] * NUM_CLASSES + pred
        acc.conf += np.bincount(
            lin, minlength=NUM_CLASSES * NUM_CLASSES
        ).astype(np.int64).reshape(NUM_CLASSES, NUM_CLASSES)

    seen = np.bincount(gt_k, minlength=NUM_CLASSES)[:NUM_CLASSES]
    acc.nocell_nomap += gt_all[:NUM_CLASSES] - seen


def read_provenance(frames_dir: Optional[str]) -> Dict[str, Any]:
    """Carry the frame set's own account of itself into the score.

    stone_precompute.py stamps is_oracle=true when alpha came from the ground
    truth, and prints that such a run is a CEILING rather than a measurement. If
    the evaluator ignores that stamp, an oracle run's score is byte-identical to a
    real one in the output, and nothing downstream can tell them apart. This repo
    has already shipped a paper describing vanilla-EDL checkpoints as F-EDL in
    eight places, so the stamp is read here and refusing to pass it on is not an
    option.
    """
    if not frames_dir:
        return dict(frames_dir=None, is_oracle=None,
                    provenance="UNKNOWN: --frames was not given, so this score "
                               "carries no evidence about where alpha came from")
    ip = os.path.join(frames_dir, "index.json")
    if not os.path.exists(ip):
        return dict(frames_dir=frames_dir, is_oracle=None,
                    provenance=f"UNKNOWN: no index.json under {frames_dir}")
    with open(ip) as fh:
        idx = json.load(fh)
    out = dict(frames_dir=frames_dir,
               is_oracle=bool(idx.get("is_oracle", False)),
               alpha_source=idx.get("alpha_source"),
               checkpoint=idx.get("checkpoint"),
               checkpoint_sha256=idx.get("checkpoint_sha256"),
               gt_source=idx.get("gt_source"),
               world_frame=idx.get("world_frame"))
    out["provenance"] = ("ORACLE CEILING, NOT A MEASUREMENT: alpha was taken from "
                         "the ground truth. This number must never be reported as "
                         "a result." if out["is_oracle"] else
                         f"measurement from checkpoint {out.get('checkpoint')}")
    return out


def run_eval(args) -> Accumulator:
    _check_grid()
    kfs = keyframes_for(args.root, args.split, args.scene, args.tokens,
                        args.every, args.max_keyframes)
    prov = read_provenance(getattr(args, "frames", None))
    args._provenance = prov
    # Record which keyframes this run actually scored, so pooling can refuse to
    # count one twice. Without it `merge` silently inflates: pooling a one-frame
    # run with itself turned mIoU 4.69 into 41.55 with no warning.
    def _tok(k):
        if isinstance(k, dict):
            return k.get("token") or k.get("sample_token") or repr(k)[:40]
        return getattr(k, "token", None) or repr(k)[:40]
    args._tokens = sorted({_tok(k) for k in kfs})
    if prov.get("is_oracle"):
        print("!" * 72)
        print("!! " + prov["provenance"])
        print("!" * 72)
    elif prov.get("is_oracle") is None:
        print(f"provenance: {prov['provenance']}")
    # The precompute defines world as the ego frame of the scene's FIRST keyframe
    # (ordinal 0), never of the first SELECTED one. Taking kfs[0] after filtering
    # silently shifts the origin whenever --tokens or --every skips keyframe 0.
    origin = None
    if args.map_frame == "ego":
        allk = keyframes_for(args.root, args.split, args.scene, None, 1, None)
        if not allk:
            raise SystemExit(f"no keyframes for scene {args.scene}")
        origin = allk[0]
        if kfs and allk[0] is not kfs[0]:
            print("note: --map-frame ego uses the scene's first keyframe as the "
                  "origin, not the first selected one")
    cells = load_map(args.map, args.map_frame, origin)
    chash = CellHash(cells.xyz[:, :2])
    acc = Accumulator(args.trav_bins, args.vac_bins)

    print(f"grid: {GRID_TAG}")
    print(f"      {PAPER_TAG}")
    print(f"map:  {cells.source}  ({cells.n} occupied cells, frame={args.map_frame})")
    print(f"keyframes: {len(kfs)} over {len(set(k['scene_name'] for k in kfs))} "
          f"scene(s), split={args.split}, every={args.every}")
    print(f"thresholds: trav_hi={args.trav_hi} trav_lo={args.trav_lo} "
          f"max_vacuity={args.max_vacuity} reduce={args.reduce}")

    t0 = time.time()
    for n, info in enumerate(kfs, 1):
        lab = load_gt(gt_path(args.root, info))
        accumulate_keyframe(acc, cells, chash, info, lab, args)
        if args.progress and (n % args.progress == 0 or n == len(kfs)):
            print(f"  [{n}/{len(kfs)}] {time.time() - t0:.1f}s", flush=True)
    return acc


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def fmt_pct(v: Optional[float]) -> str:
    return "    n/a" if v is None or not np.isfinite(v) else f"{v * 100:7.2f}"


def report(acc: Accumulator, args, title: str = "") -> Dict[str, Any]:
    if title:
        print(f"\n=== {title} ===")
    print("\nPOOLED over all keyframes and scenes; IoU formed ONCE at the end "
          "(never a mean of per-frame IoU).")
    print(f"keyframes {acc.n_keyframes} | scenes {len(acc.scenes)} "
          f"({', '.join(sorted(acc.scenes)[:6])}"
          f"{' ...' if len(acc.scenes) > 6 else ''})")

    outside = acc.cell_placements - acc.cells_in_grid
    frac_out = outside / acc.cell_placements if acc.cell_placements else float("nan")
    print("\nmap-cell bookkeeping (a 'placement' is one cell tested against one "
          "keyframe's grid)")
    print(f"  map cells in the dump            {acc.map_cells}")
    print(f"  placements (cells x keyframes)   {acc.cell_placements}")
    print(f"  placements inside the grid       {acc.cells_in_grid}")
    print(f"  placements OUTSIDE the grid      {outside}  ({frac_out * 100:.2f} %)")
    print(f"  cells gated away by vacuity>{args.max_vacuity:<5g} {acc.cells_gated}")

    nocell = acc.nocell
    print("\nground-truth bookkeeping (255 excluded; an unobserved voxel is "
          "NEVER dropped)")
    print(f"  GT voxels with label 255 (ignored) {acc.gt_ignored}")
    print(f"  {'class':<16}{'GT voxels':>12}{'with a map cell':>18}"
          f"{'no map cell':>13}{'gated':>9}")
    for c in range(NUM_CLASSES):
        got = int(acc.gt_voxels[c] - nocell[c])
        print(f"  {CLASS_NAMES[c]:<16}{int(acc.gt_voxels[c]):>12}{got:>18}"
              f"{int(acc.nocell_nomap[c]):>13}{int(acc.nocell_gated[c]):>9}")
    tot = int(acc.gt_voxels.sum())
    if tot:
        print(f"  unobserved fraction of non-ignore GT: "
              f"{nocell.sum() / tot * 100:.2f} %")
    occ_gt = int(acc.gt_voxels[list(OCC_CLASSES)].sum())
    if occ_gt:
        print(f"  unobserved fraction of OCCUPIED GT:   "
              f"{nocell[list(OCC_CLASSES)].sum() / occ_gt * 100:.2f} %")

    print("\nconfusion matrix, rows = ground truth, cols = prediction "
          "(voxels that got a usable map cell)")
    print(f"  {'':<16}" + "".join(f"{n[:9]:>12}" for n in CLASS_NAMES)
          + f"{'nocell':>12}")
    for g in range(NUM_CLASSES):
        print(f"  {CLASS_NAMES[g]:<16}"
              + "".join(f"{int(acc.conf[g, p]):>12}" for p in range(NUM_CLASSES))
              + f"{int(nocell[g]):>12}")

    out: Dict[str, Any] = {}
    print("\nmetrics (IoU %, mIoU over Traversable/Potentially/Non-traversable "
          "-- free EXCLUDED, STONE's convention)")
    hdr = (f"  {'convention':<18}{'Trav':>8}{'Potent':>8}{'NonTrav':>8}"
           f"{'mIoU':>8}{'IoU_occ':>9}{'free':>8}{'Acc':>8}")
    print(hdr)
    for conv in ("free", "miss"):
        m = metrics_from(acc.conf, nocell, conv)
        out[conv] = m
        iou = m["iou"]
        print(f"  unobserved={conv:<8}"
              + "".join(f"{fmt_pct(iou[c]):>8}" for c in MIOU_CLASSES)
              + f"{fmt_pct(m['miou']):>8}{fmt_pct(m['iou_occ']):>9}"
              + f"{fmt_pct(iou[0]):>8}{fmt_pct(m['acc']):>8}")
    primary = out[args.unobserved]
    print(f"\n  PRIMARY (--unobserved {args.unobserved}): "
          f"mIoU {primary['miou'] * 100:.2f} | IoU_occ "
          f"{primary['iou_occ'] * 100:.2f} | Acc {primary['acc'] * 100:.2f}")
    if primary["miou_classes"] != list(MIOU_CLASSES):
        missing = [CLASS_NAMES[c] for c in MIOU_CLASSES
                   if c not in primary["miou_classes"]]
        print(f"  [warn] no ground truth for {missing}: excluded from mIoU")

    # self-consistency: the sweep histogram must reproduce the exact matrix
    hb = hist_confusion(acc.hist, acc.nocell_nomap,
                        bin_of(args.trav_lo, acc.nt), bin_of(args.trav_hi, acc.nt),
                        bin_of(args.max_vacuity, acc.nv))
    d_conf = int(np.abs(hb[0] - acc.conf).max()) if acc.conf.size else 0
    d_noc = int(np.abs(hb[1] - nocell).max())
    n_tot = max(int(acc.conf.sum() + nocell.sum()), 1)
    print(f"\n  sweep-histogram vs exact matrix: max |diff| {d_conf} voxels in "
          f"the matrix, {d_noc} in nocell ({(d_conf + d_noc) / n_tot * 100:.4f} % "
          f"of all voxels; nonzero only where a value sits exactly on a "
          f"1/{acc.nt} bin edge)")
    return out


def sweep(acc: Accumulator, args) -> List[Dict[str, Any]]:
    """Threshold sweep straight off the pooled histogram (single data pass)."""
    rows: List[Dict[str, Any]] = []
    if args.sweep_trav:
        los = [float(x) for x in args.sweep_trav_lo.split(",")]
        his = [float(x) for x in args.sweep_trav_hi.split(",")]
        print("\nSWEEP over f_trav thresholds (from the pooled histogram, "
              f"resolution 1/{acc.nt}; max_vacuity={args.max_vacuity})")
        print(f"  {'lo':>6}{'hi':>6}{'Trav':>8}{'Potent':>8}{'NonTrav':>8}"
              f"{'mIoU':>8}{'IoU_occ':>9}{'Acc':>8}")
        vb = bin_of(args.max_vacuity, acc.nv)
        for lo in los:
            for hi in his:
                if hi < lo:
                    continue
                c, nc = hist_confusion(acc.hist, acc.nocell_nomap,
                                       bin_of(lo, acc.nt), bin_of(hi, acc.nt), vb)
                m = metrics_from(c, nc, args.unobserved)
                rows.append(dict(trav_lo=lo, trav_hi=hi,
                                 max_vacuity=args.max_vacuity, **m))
                iou = m["iou"]
                print(f"  {lo:6.2f}{hi:6.2f}"
                      + "".join(f"{fmt_pct(iou[c2]):>8}" for c2 in MIOU_CLASSES)
                      + f"{fmt_pct(m['miou']):>8}{fmt_pct(m['iou_occ']):>9}"
                      + f"{fmt_pct(m['acc']):>8}")
    if args.sweep_vacuity:
        vals = [float(x) for x in args.sweep_vacuity_vals.split(",")]
        print(f"\nSWEEP over --max-vacuity (trav_lo={args.trav_lo} "
              f"trav_hi={args.trav_hi})")
        print(f"  {'max_vac':>8}{'Trav':>8}{'Potent':>8}{'NonTrav':>8}{'mIoU':>8}"
              f"{'IoU_occ':>9}{'Acc':>8}{'gated_vox':>11}")
        lb, hb_ = bin_of(args.trav_lo, acc.nt), bin_of(args.trav_hi, acc.nt)
        for v in vals:
            vb = bin_of(v, acc.nv)
            c, nc = hist_confusion(acc.hist, acc.nocell_nomap, lb, hb_, vb)
            m = metrics_from(c, nc, args.unobserved)
            rows.append(dict(trav_lo=args.trav_lo, trav_hi=args.trav_hi,
                             max_vacuity=v, **m))
            iou = m["iou"]
            gated = int(acc.hist[:, :, vb:].sum())
            print(f"  {v:8.2f}"
                  + "".join(f"{fmt_pct(iou[c2]):>8}" for c2 in MIOU_CLASSES)
                  + f"{fmt_pct(m['miou']):>8}{fmt_pct(m['iou_occ']):>9}"
                  + f"{fmt_pct(m['acc']):>8}{gated:>11}")
    return rows


def write_json(path: str, acc: Accumulator, args, metrics: Dict[str, Any],
               sweep_rows: List[Dict[str, Any]]) -> None:
    doc = dict(
        tool="scripts/benchmark/stone_eval.py",
        settings=dict(map=getattr(args, "map", None), root=args.root,
                      split=args.split, scene=args.scene, every=args.every,
                      max_keyframes=args.max_keyframes, reduce=args.reduce,
                      trav_lo=args.trav_lo, trav_hi=args.trav_hi,
                      max_vacuity=args.max_vacuity, unobserved=args.unobserved,
                      map_frame=getattr(args, "map_frame", None)),
        provenance=getattr(args, "_provenance", dict(
            is_oracle=None, provenance="UNKNOWN: evaluator did not record it")),
        evaluated_tokens=getattr(args, "_tokens", None),
        accumulator=acc.to_dict(), metrics=metrics, sweep=sweep_rows,
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"\nwrote {path}")


# --------------------------------------------------------------------------- #
# selftest: no map exists yet, so feed the ground truth back as the prediction
# --------------------------------------------------------------------------- #
SELFTEST_FTRAV = {1: 0.90, 2: 0.50, 3: 0.10}   # inside the default thresholds


def gt_to_map_csv(root: str, kfs: Sequence[Dict[str, Any]], out_csv: str,
                  corrupt: str = "none", shift_voxels: int = 2,
                  drop_frac: float = 0.5, seed: int = 0) -> int:
    """Write a dump-map CSV whose cells are the GT occupied voxels themselves.

    ``corrupt``:
      none  exact GT -> the evaluator must return mIoU 100 on a single keyframe;
      shift translate every cell by ``shift_voxels`` voxels in ego +x;
      swap  exchange the f_trav of Traversable and Non-traversable;
      drop  delete a random ``drop_frac`` of the cells.
    """
    rng = np.random.default_rng(seed)
    rows: List[np.ndarray] = []
    for info in kfs:
        lab = load_gt(gt_path(root, info))
        occ = np.argwhere(np.isin(lab, list(OCC_CLASSES)))
        if occ.size == 0:
            continue
        cls = lab[occ[:, 0], occ[:, 1], occ[:, 2]].astype(np.int64)
        ego = voxel_centers_ego(occ)
        if corrupt == "shift":
            ego[:, 0] += shift_voxels * VOXEL
        src = dict(SELFTEST_FTRAV)
        if corrupt == "swap":
            src[1], src[3] = src[3], src[1]
        f_trav = np.array([src[int(c)] for c in cls], dtype=np.float64)
        if corrupt == "drop":
            keep = rng.random(cls.size) >= drop_frac
            ego, f_trav, cls = ego[keep], f_trav[keep], cls[keep]
        R = quat_to_rot(info["ego2global_rotation"])
        t = np.asarray(info["ego2global_translation"], dtype=np.float64)
        g = global_from_ego(ego, R, t)
        n = g.shape[0]
        rows.append(np.column_stack([
            g, cls.astype(np.float64),            # label column: the STONE id
            np.full(n, 0.9), np.zeros(n), np.zeros(n),   # conf, vacuity, conflict
            f_trav, 1.0 - f_trav, np.full(n, 50.0),      # f_trav, f_obs, nav_cost
        ]))
    arr = (np.concatenate(rows, 0) if rows
           else np.zeros((0, len(DUMP_COLS)), dtype=np.float64))
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    with open(out_csv, "w") as fh:
        fh.write(DUMP_HEADER + "\n")
        np.savetxt(fh, arr, delimiter=",", fmt="%.6f")
    return int(arr.shape[0])


def run_selftest(args) -> int:
    _check_grid()
    kfs = keyframes_for(args.root, args.split, args.scene, args.tokens,
                        args.every, args.keyframes)
    out_dir = args.out_dir or os.path.join(
        os.environ.get("TMPDIR", "/tmp"), "stone_eval_selftest")
    os.makedirs(out_dir, exist_ok=True)
    print(f"selftest: {len(kfs)} keyframe(s) of "
          f"{sorted(set(k['scene_name'] for k in kfs))}, work dir {out_dir}")
    print(f"grid: {GRID_TAG}")
    print(f"      {PAPER_TAG}")
    print(f"GT occupied class -> f_trav written into the stand-in map: "
          f"{SELFTEST_FTRAV} (default thresholds "
          f"lo={args.trav_lo} hi={args.trav_hi})")

    cases = [("perfect", "none"), ("shift+%dvox" % args.shift_voxels, "shift"),
             ("swap_1_3", "swap"), ("drop_%g" % args.drop_frac, "drop")]
    results = []
    for name, mode in cases:
        csv = os.path.join(out_dir, f"map_{mode}.csv")
        n = gt_to_map_csv(args.root, kfs, csv, corrupt=mode,
                          shift_voxels=args.shift_voxels,
                          drop_frac=args.drop_frac, seed=args.seed)
        sub = argparse.Namespace(**vars(args))
        sub.map, sub.map_frame, sub.max_keyframes = csv, "global", args.keyframes
        sub.progress = 0
        acc = run_eval(sub)
        m = report(acc, sub, title=f"selftest case: {name} ({n} cells)")
        results.append((name, m))
        if args.json_dir:
            write_json(os.path.join(args.json_dir, f"selftest_{mode}.json"),
                       acc, sub, m, [])

    print("\n=== SELFTEST SUMMARY (primary convention "
          f"--unobserved {args.unobserved}) ===")
    print(f"  {'case':<16}{'Trav':>8}{'Potent':>8}{'NonTrav':>8}{'mIoU':>8}"
          f"{'IoU_occ':>9}{'free':>8}")
    for name, m in results:
        p = m[args.unobserved]
        print(f"  {name:<16}"
              + "".join(f"{fmt_pct(p['iou'][c]):>8}" for c in MIOU_CLASSES)
              + f"{fmt_pct(p['miou']):>8}{fmt_pct(p['iou_occ']):>9}"
              + f"{fmt_pct(p['iou'][0]):>8}")

    ok = True
    perfect = results[0][1]
    base = perfect[args.unobserved]["miou"]
    single = len(kfs) == 1
    if single:
        # One keyframe: the stand-in map IS that keyframe's ground truth, so the
        # evaluator must return exactly 100 -- anything else is an evaluator bug.
        for conv in ("free", "miss"):
            mi = perfect[conv]["miou"]
            if not (np.isfinite(mi) and abs(mi - 1.0) < 1e-12):
                ok = False
                print(f"  FAIL: perfect case mIoU is {mi} under "
                      f"unobserved={conv}, expected exactly 1.0")
        must_drop = [n for n, _ in results[1:]]
    else:
        # Several keyframes: the stand-in map is the UNION of their ground
        # truths, and STONE's per-keyframe volumes disagree with each other, so
        # < 100 is expected here and is a property of the data, not of the
        # evaluator. Only the 1-keyframe case can prove correctness. `drop` is
        # not asserted: deleting cells also deletes cross-frame false
        # positives, so it can raise mIoU.
        print(f"  note: {len(kfs)} keyframes -> the map is the union of their "
              f"GT volumes, which disagree with each other; mIoU < 100 is "
              f"expected. Run with --keyframes 1 for the exact check.")
        must_drop = [n for n, mode in zip([r[0] for r in results[1:]],
                                          ["shift", "swap", "drop"])
                     if mode in ("shift", "swap")]
    for name, m in results[1:]:
        if name not in must_drop:
            continue
        mi = m[args.unobserved]["miou"]
        if not (np.isfinite(mi) and mi < base - 1e-9):
            ok = False
            print(f"  FAIL: corrupted case {name} mIoU {mi} did not drop below "
                  f"{base}")
    if ok:
        print(f"  PASS: perfect map scores mIoU "
              f"{'100 exactly under both conventions' if single else f'{base * 100:.2f}'}"
              f" and {', '.join(must_drop)} drop below it")
    else:
        print("  SELFTEST FAILED")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--root", default=DEFAULT_ROOT, help="STONE dataset root")
    p.add_argument("--split", choices=("auto", "train", "val"), default="auto",
                   help="which bevdetv2-nuscenes_infos_*.pkl to read "
                        "(auto = val + train)")
    p.add_argument("--scene", action="append", default=None,
                   help="scene_name, repeatable or comma separated "
                        "(default: every scene in the split)")
    p.add_argument("--tokens", default=None,
                   help="comma-separated sample tokens, or a file with one per line")
    p.add_argument("--every", type=int, default=1,
                   help="keep every k-th keyframe")
    p.add_argument("--predict", choices=("label", "f_trav"), default="label",
                   help="what the map's prediction for a voxel IS. "
                        "label (default) = the map's own argmax class, the "
                        "`label` column of --dump-map, combined over the cells "
                        "in a voxel by majority vote. f_trav = the legacy path, "
                        "which bands the scalar f_trav with --trav-lo/--trav-hi; "
                        "it CANNOT express STONE's 3 classes, because "
                        "potentially- and non-traversable both sit at the low "
                        "end of a single traversability score, and it scored an "
                        "ORACLE map at 16.70 mIoU with IoU_P exactly 0.00. Kept "
                        "only to reproduce earlier numbers.")
    p.add_argument("--reduce", choices=("mean", "min", "max"), default="mean",
                   help="how to combine several map cells inside one GT voxel "
                        "(f_trav and vacuity only; the label uses a majority "
                        "vote, ties to the more hazardous class)")
    p.add_argument("--trav-hi", type=float, default=0.65,
                   help="f_trav >= this -> Traversable (DECISION, sweepable)")
    p.add_argument("--trav-lo", type=float, default=0.35,
                   help="f_trav >= this -> Potentially traversable "
                        "(DECISION, sweepable)")
    p.add_argument("--max-vacuity", type=float, default=1.0,
                   help="a voxel whose reduced vacuity exceeds this is treated "
                        "as having no map cell (1.0 = keep everything)")
    p.add_argument("--unobserved", choices=("free", "miss"), default="free",
                   help="primary convention for a GT voxel with no map cell; "
                        "BOTH are always printed")
    p.add_argument("--trav-bins", type=int, default=100,
                   help="f_trav bins of the sweep histogram")
    p.add_argument("--vac-bins", type=int, default=100,
                   help="vacuity bins of the sweep histogram")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="score a dumped map against STONE GT")
    e.add_argument("--frames", default=None,
                   help="the frame set this map was built from. Its index.json "
                        "says whether alpha came from a checkpoint or from the "
                        "ground truth; without it the score carries no evidence "
                        "of its own provenance and must not be put in a table.")
    e.add_argument("--map", required=True,
                   help="CSV from hesfm_benchmark --dump-map (or a dir holding "
                        "map_final.csv)")
    e.add_argument("--map-frame", choices=("global", "ego"), default="global",
                   help="frame of the x,y,z in the dump: 'global' (nuScenes "
                        "global) or 'ego' = ego frame of the FIRST selected "
                        "keyframe, the RELLIS 'first pose' convention")
    e.add_argument("--max-keyframes", type=int, default=None)
    e.add_argument("--progress", type=int, default=50,
                   help="print progress every k keyframes (0 = never)")
    e.add_argument("--json", default=None, help="write pooled counts + metrics")
    e.add_argument("--sweep-trav", action="store_true")
    e.add_argument("--sweep-trav-lo", default="0.2,0.3,0.35,0.4,0.5")
    e.add_argument("--sweep-trav-hi", default="0.5,0.6,0.65,0.7,0.8")
    e.add_argument("--sweep-vacuity", action="store_true")
    e.add_argument("--sweep-vacuity-vals", default="0.2,0.4,0.6,0.8,1.0")
    add_common(e)

    m = sub.add_parser("merge", help="pool several --json outputs, recompute IoU")
    m.add_argument("inputs", nargs="+")
    m.add_argument("--json", default=None)
    m.add_argument("--unobserved", choices=("free", "miss"), default="free")
    m.add_argument("--sweep-trav", action="store_true")
    m.add_argument("--sweep-trav-lo", default="0.2,0.3,0.35,0.4,0.5")
    m.add_argument("--sweep-trav-hi", default="0.5,0.6,0.65,0.7,0.8")
    m.add_argument("--sweep-vacuity", action="store_true")
    m.add_argument("--sweep-vacuity-vals", default="0.2,0.4,0.6,0.8,1.0")

    s = sub.add_parser(
        "selftest",
        help="no map yet: feed the GT back as a perfect prediction (must give "
             "mIoU 100), then corrupt it")
    s.add_argument("--keyframes", type=int, default=1,
                   help="how many keyframes to build the stand-in map from; 1 "
                        "is the only case that can be exactly perfect")
    s.add_argument("--shift-voxels", type=int, default=2)
    s.add_argument("--drop-frac", type=float, default=0.5)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", default=None, help="where to write the CSVs")
    s.add_argument("--json-dir", default=None)
    add_common(s)

    a = ap.parse_args(argv)
    if getattr(a, "scene", None):
        flat: List[str] = []
        for v in a.scene:
            flat.extend(x.strip() for x in str(v).split(",") if x.strip())
        a.scene = flat or None
    if getattr(a, "tokens", None):
        if os.path.isfile(a.tokens):
            with open(a.tokens) as fh:
                a.tokens = [ln.strip() for ln in fh if ln.strip()]
        else:
            a.tokens = [x.strip() for x in a.tokens.split(",") if x.strip()]
    if a.cmd in ("eval", "selftest"):
        if not 0.0 <= a.trav_lo <= a.trav_hi <= 1.0:
            raise SystemExit(
                f"need 0 <= --trav-lo ({a.trav_lo}) <= --trav-hi ({a.trav_hi}) <= 1")
    return a


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    if a.cmd == "eval":
        acc = run_eval(a)
        metrics = report(acc, a)
        rows = sweep(acc, a)
        if a.json:
            write_json(a.json, acc, a, metrics, rows)
        return 0
    if a.cmd == "merge":
        acc: Optional[Accumulator] = None
        settings: List[Any] = []
        provs: List[Any] = []
        seen_tokens: Dict[str, str] = {}
        for p in a.inputs:
            with open(p) as fh:
                doc = json.load(fh)
            part = Accumulator.from_dict(doc["accumulator"])
            settings.append((p, doc.get("settings")))
            if acc is None:
                acc = part
                base = doc.get("settings", {})
            else:
                cur = doc.get("settings", {})
                for k in ("trav_lo", "trav_hi", "max_vacuity", "reduce"):
                    if base.get(k) != cur.get(k):
                        raise SystemExit(
                            f"{p}: setting {k}={cur.get(k)} differs from "
                            f"{base.get(k)}; pooling runs with different "
                            f"thresholds would be meaningless")
                acc.add(part)
            # Keep the provenance and the covered keyframes of every part.
            provs.append((p, doc.get("provenance") or {}))
            toks = doc.get("evaluated_tokens")
            if toks is None:
                raise SystemExit(
                    f"{p}: written by an older stone_eval with no "
                    "evaluated_tokens, so overlap cannot be checked. Re-run it.")
            for t in toks:
                if t in seen_tokens:
                    raise SystemExit(
                        f"{p}: keyframe {str(t)[:16]} was already scored by "
                        f"{seen_tokens[t]}. Pooling it again would count the "
                        "same ground truth twice and inflate the result.")
                seen_tokens[t] = os.path.basename(p)
        assert acc is not None
        oracle = [os.path.basename(q) for q, pr in provs if pr.get("is_oracle")]
        unknown = [os.path.basename(q) for q, pr in provs
                   if pr.get("is_oracle") is None]
        if oracle and len(oracle) != len(provs):
            raise SystemExit(
                "refusing to pool: " + ", ".join(oracle) + " are ORACLE ceilings "
                "and the rest are measurements. Mixing them produces a number "
                "that is neither.")
        if oracle:
            print("!" * 72)
            print("!! every input is an ORACLE CEILING; this pooled number is "
                  "not a result")
            print("!" * 72)
        if unknown:
            print(f"warning: {len(unknown)} input(s) carry no provenance "
                  "(evaluated without --frames): " + ", ".join(unknown))
        shim = argparse.Namespace(
            root=base.get("root"), split=base.get("split"),
            scene=base.get("scene"), every=base.get("every"),
            max_keyframes=base.get("max_keyframes"),
            reduce=base.get("reduce"), trav_lo=base.get("trav_lo"),
            trav_hi=base.get("trav_hi"), max_vacuity=base.get("max_vacuity"),
            unobserved=a.unobserved, map=None, map_frame=None,
            _provenance=dict(
                is_oracle=(True if oracle else (None if unknown else False)),
                provenance=("pooled from %d runs" % len(a.inputs)) +
                           (" (ALL ORACLE CEILINGS)" if oracle else "")),
            _tokens=sorted(seen_tokens),
            sweep_trav=a.sweep_trav, sweep_trav_lo=a.sweep_trav_lo,
            sweep_trav_hi=a.sweep_trav_hi, sweep_vacuity=a.sweep_vacuity,
            sweep_vacuity_vals=a.sweep_vacuity_vals)
        print(f"pooling {len(a.inputs)} run(s): "
              + ", ".join(os.path.basename(p) for p in a.inputs))
        metrics = report(acc, shim, title="MERGED")
        rows = sweep(acc, shim)
        if a.json:
            write_json(a.json, acc, shim, metrics, rows)
        return 0
    if a.cmd == "selftest":
        return run_selftest(a)
    raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
