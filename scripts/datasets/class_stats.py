"""
Off-road 7-class pixel-frequency statistics for the EDL training splits.

Why this exists: the RELLIS-3D front-end's whole remaining mIoU deficit sits in
the four minority classes (`water`, `paved`, `dirt`, `object`), and no
frequency-aware term can be justified without first *measuring* the imbalance.
This module counts labelled pixels per class over a split, caches the counts as
JSON so the count is paid once, and derives the class-weight vectors the trainer
passes to the loss.

Counting is done **per sequence / per scene**, never per fold: RELLIS' five folds
are the five leave-one-sequence-out unions of the same five sequences, so five
per-sequence counts answer all five folds (and both directions of every fold)
for one fifth of the work.

Cache layout (JSON, one file per sequence/scene plus one per named split)::

    <root>/.hesfm_class_stats/rellis_seq00002_offroad7.json
    <root>/.hesfm_class_stats/rellis_split-2_offroad7.json

Each file holds ``{"counts": [...7 ints...], "frames": N, "labelled_pixels": M,
"ignored_pixels": K, "class_names": [...], "source": ...}``. Delete the
directory (or pass ``force=True`` / ``--force``) to recount.

CLI::

    python -m datasets.class_stats --dataset rellis \
        --data-root ~/hesfm_dataset/Rellis-3D/Rellis-3D --splits -0 -1 -2 -3 -4
    python -m datasets.class_stats --dataset rugd --data-root ~/hesfm_dataset/RUGD
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # package-relative when imported as datasets.class_stats
    from .rellis_offroad import (
        OFFROAD7_IGNORE_INDEX,
        OFFROAD7_NAMES,
        RELLIS_FOLDS,
        label_from_color_png,
    )
except ImportError:  # direct execution / sys.path-style import
    from rellis_offroad import (  # type: ignore
        OFFROAD7_IGNORE_INDEX,
        OFFROAD7_NAMES,
        RELLIS_FOLDS,
        label_from_color_png,
    )

NUM_OFFROAD7 = len(OFFROAD7_NAMES)
_CACHE_DIRNAME = ".hesfm_class_stats"

# Weighting schemes exposed on the trainer as --class-weights.
CLASS_WEIGHT_MODES = ("none", "inv", "inv_sqrt", "effective")


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #
def _count_one(args) -> Tuple[np.ndarray, int]:
    """Worker: (per-class counts over 0..C-1, ignored-pixel count) for one PNG."""
    png, decoder_kind, cmap_path = args
    if decoder_kind == "rellis":
        lbl = label_from_color_png(png)
    else:
        try:
            from .rugd_offroad import label_from_color_png as rugd_label
        except ImportError:
            from rugd_offroad import label_from_color_png as rugd_label  # type: ignore
        lbl = rugd_label(png, cmap_path)
    flat = lbl.reshape(-1)
    counts = np.bincount(flat, minlength=256)
    ignored = int(counts[OFFROAD7_IGNORE_INDEX])
    return counts[:NUM_OFFROAD7].astype(np.int64), ignored


def count_pixels(
    label_paths: Sequence[str],
    decoder_kind: str = "rellis",
    cmap_path: Optional[str] = None,
    workers: int = 8,
    progress_every: int = 250,
) -> Dict[str, object]:
    """Count 7-class pixels over ``label_paths``. Returns a stats dict."""
    jobs = [(p, decoder_kind, cmap_path) for p in label_paths]
    total = np.zeros(NUM_OFFROAD7, dtype=np.int64)
    ignored = 0
    n = len(jobs)
    if workers > 1 and n > 1:
        import multiprocessing as mp

        # 'fork' so the 16 MB packed-RGB LUT is shared copy-on-write.
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(workers, n)) as pool:
            for i, (c, ig) in enumerate(
                pool.imap_unordered(_count_one, jobs, chunksize=8), 1
            ):
                total += c
                ignored += ig
                if progress_every and i % progress_every == 0:
                    print(f"    counted {i}/{n} frames", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            c, ig = _count_one(job)
            total += c
            ignored += ig
            if progress_every and i % progress_every == 0:
                print(f"    counted {i}/{n} frames", flush=True)
    return {
        "counts": [int(v) for v in total],
        "frames": int(n),
        "labelled_pixels": int(total.sum()),
        "ignored_pixels": int(ignored),
        "class_names": list(OFFROAD7_NAMES),
    }


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _cache_dir(root: str, cache_dir: Optional[str] = None) -> Optional[str]:
    """Writable cache directory next to the dataset root, or None."""
    if cache_dir is not None:
        d = os.path.expanduser(cache_dir)
    else:
        d = os.path.join(os.path.expanduser(root), _CACHE_DIRNAME)
    try:
        os.makedirs(d, exist_ok=True)
        probe = os.path.join(d, ".writable")
        with open(probe, "w") as fh:
            fh.write("")
        os.remove(probe)
        return d
    except OSError:
        return None


def _cache_load(path: Optional[str]) -> Optional[Dict[str, object]]:
    if path is None or not os.path.isfile(path):
        return None
    try:
        with open(path, "r") as fh:
            st = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(st, dict) or len(st.get("counts", [])) != NUM_OFFROAD7:
        return None
    return st


def _cache_store(path: Optional[str], stats: Dict[str, object]) -> None:
    if path is None:
        return
    try:
        with open(path, "w") as fh:
            json.dump(stats, fh, indent=2, sort_keys=True)
    except OSError:
        pass


def _sum_stats(parts: Sequence[Dict[str, object]], source: str) -> Dict[str, object]:
    total = np.zeros(NUM_OFFROAD7, dtype=np.int64)
    frames = ignored = 0
    for st in parts:
        total += np.asarray(st["counts"], dtype=np.int64)
        frames += int(st["frames"])
        ignored += int(st["ignored_pixels"])
    return {
        "counts": [int(v) for v in total],
        "frames": frames,
        "labelled_pixels": int(total.sum()),
        "ignored_pixels": ignored,
        "class_names": list(OFFROAD7_NAMES),
        "source": source,
    }


# --------------------------------------------------------------------------- #
# RELLIS
# --------------------------------------------------------------------------- #
def rellis_sequence_stats(
    root: str,
    seq: str,
    workers: int = 8,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Counts for one RELLIS sequence dir (cached)."""
    from .rellis_offroad import rellis_label_paths

    cdir = _cache_dir(root, cache_dir)
    cpath = None if cdir is None else os.path.join(
        cdir, f"rellis_seq{seq}_offroad7.json")
    if not force:
        st = _cache_load(cpath)
        if st is not None:
            return st
    paths = rellis_label_paths(root, seq)
    print(f"  [class_stats] counting RELLIS seq {seq}: {len(paths)} frames")
    st = count_pixels(paths, "rellis", workers=workers)
    st["source"] = f"rellis:{seq}"
    _cache_store(cpath, st)
    return st


def rellis_split_stats(
    root: str,
    split: str,
    workers: int = 8,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Counts for a RELLIS_FOLDS split key, summed from its per-sequence caches."""
    if split not in RELLIS_FOLDS:
        raise ValueError(f"Unknown RELLIS split {split!r}")
    parts = [rellis_sequence_stats(root, s, workers, force, cache_dir)
             for s in RELLIS_FOLDS[split]]
    st = _sum_stats(parts, f"rellis:split{split}={'+'.join(RELLIS_FOLDS[split])}")
    cdir = _cache_dir(root, cache_dir)
    if cdir is not None:
        _cache_store(os.path.join(cdir, f"rellis_split{split}_offroad7.json"), st)
    return st


# --------------------------------------------------------------------------- #
# RUGD
# --------------------------------------------------------------------------- #
def rugd_scene_stats(
    root: str,
    scene: str,
    workers: int = 8,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Counts for one RUGD scene dir (cached)."""
    from .rugd_offroad import rugd_colormap_path, rugd_label_paths

    cdir = _cache_dir(root, cache_dir)
    cpath = None if cdir is None else os.path.join(
        cdir, f"rugd_scene{scene}_offroad7.json")
    if not force:
        st = _cache_load(cpath)
        if st is not None:
            return st
    cmap = rugd_colormap_path(root)
    paths = rugd_label_paths(root, scene)
    print(f"  [class_stats] counting RUGD scene {scene}: {len(paths)} frames")
    st = count_pixels(paths, "rugd", cmap_path=cmap, workers=workers)
    st["source"] = f"rugd:{scene}"
    _cache_store(cpath, st)
    return st


def rugd_split_stats(
    root: str,
    split: str = "train",
    workers: int = 8,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Counts for a RUGD_SPLITS key, summed from its per-scene caches."""
    from .rugd_offroad import RUGD_SPLITS

    if split not in RUGD_SPLITS:
        raise ValueError(f"Unknown RUGD split {split!r}")
    scenes = list(RUGD_SPLITS[split])
    parts = [rugd_scene_stats(root, s, workers, force, cache_dir) for s in scenes]
    st = _sum_stats(parts, f"rugd:split{split}={'+'.join(scenes)}")
    cdir = _cache_dir(root, cache_dir)
    if cdir is not None:
        _cache_store(os.path.join(cdir, f"rugd_split{split}_offroad7.json"), st)
    return st


def combined_stats(parts: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Sum stats dicts from several datasets (e.g. a RELLIS fold + RUGD train)."""
    src = "+".join(str(p.get("source", "?")) for p in parts)
    return _sum_stats(parts, src)


# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #
def class_weights_from_counts(
    counts: Sequence[int],
    mode: str = "none",
    beta: float = 0.9999,
    cap: float = 10.0,
) -> Optional[np.ndarray]:
    """
    Derive a per-class loss weight vector from pixel counts.

    Modes:
      ``none``       -> None (caller leaves the loss unweighted)
      ``inv``        -> w_c proportional to 1 / f_c
      ``inv_sqrt``   -> w_c proportional to 1 / sqrt(f_c)   (gentler)
      ``effective``  -> w_c proportional to (1-beta)/(1-beta^n_c), the
                        effective-number scheme of Cui et al., CVPR 2019.

    Classes with zero pixels in the split (``unpaved`` on RELLIS) get weight 0:
    they never appear in a target, so any finite weight is arbitrary, and 1/0
    would be inf. Weights are normalised to **mean 1 over the present classes**
    so the data term keeps the same magnitude as the unweighted loss and the KL
    anneal schedule stays comparable across runs. ``cap`` then clips the maximum
    weight and the vector is renormalised (two passes; 0 or negative disables
    the clip). Because renormalisation follows the clip, the realised maximum
    can sit slightly above ``cap`` -- the trainer logs and stores the realised
    vector, so the effective weights are never implicit.

    ⚠ ``effective`` and pixel counts: Cui et al. tune beta on *image* counts
    (1e2-1e4). Class pixel counts here are 1e7-4e9, so beta^n underflows and
    every beta <= 0.999999 collapses the scheme to a flat vector of ones --
    measured on RELLIS split -4: beta 0.9 .. 0.999999 all give max/min = 1.0,
    beta = 1-1e-8 gives 4.5, beta = 1-1e-9 gives 40, and beta -> 1-1/N
    converges on ``inv`` (167). The useful band is beta in [1-1e-7, 1-1e-10];
    ``check_weight_spread`` warns outside it.
    """
    if mode == "none":
        return None
    if mode not in CLASS_WEIGHT_MODES:
        raise ValueError(f"unknown class-weight mode {mode!r}; "
                         f"choose from {CLASS_WEIGHT_MODES}")
    n = np.asarray(counts, dtype=np.float64)
    present = n > 0
    if not present.any():
        raise ValueError("all class counts are zero; cannot derive weights")

    w = np.zeros_like(n)
    if mode == "inv":
        w[present] = 1.0 / n[present]
    elif mode == "inv_sqrt":
        w[present] = 1.0 / np.sqrt(n[present])
    else:  # effective number of samples
        if not 0.0 < beta < 1.0:
            raise ValueError(f"--class-weight-beta must be in (0,1), got {beta}")
        # (1-beta)/(1-beta^n) computed in log space: beta^n underflows for n~1e9.
        log_beta = np.log(beta)
        eff = -np.expm1(n[present] * log_beta)          # 1 - beta^n, stable
        w[present] = (1.0 - beta) / np.maximum(eff, 1e-300)

    w[present] /= w[present].mean()
    if cap and cap > 0:
        for _ in range(2):
            w = np.minimum(w, float(cap))
            w[present] /= max(w[present].mean(), 1e-12)
    return w


def check_weight_spread(
    weights: Optional[np.ndarray], mode: str, beta: float
) -> List[str]:
    """Return human-readable warnings about a degenerate weight vector."""
    msgs: List[str] = []
    if weights is None:
        return msgs
    w = np.asarray(weights, dtype=np.float64)
    present = w > 0
    if present.sum() < 2:
        return msgs
    spread = float(w[present].max() / w[present].min())
    if spread < 1.05:
        msgs.append(
            f"--class-weights {mode} produced an essentially FLAT vector "
            f"(max/min {spread:.3f}): it is doing nothing."
            + (f" For pixel counts, --class-weight-beta {beta:g} underflows; "
               "try 1-1e-8 .. 1-1e-10." if mode == "effective" else ""))
    elif mode == "effective" and spread > 50.0:
        msgs.append(
            f"--class-weights effective with beta {beta:g} has collapsed onto "
            f"inverse frequency (max/min {spread:.1f}); use a smaller beta if "
            "you wanted something gentler.")
    if spread > 200.0:
        msgs.append(
            f"class-weight spread is {spread:.0f}x: the majority classes are "
            "nearly unsupervised. Consider inv_sqrt or --class-weight-cap.")
    return msgs


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def format_stats_table(
    stats: Dict[str, object],
    title: str = "",
    weights: Optional[np.ndarray] = None,
) -> str:
    counts = np.asarray(stats["counts"], dtype=np.float64)
    tot = counts.sum()
    # The table used to hardcode the off-road 7 names. A dataset that carries its
    # own `class_names` (STONE's 3 traversability classes) now prints its own.
    names = list(stats.get("class_names") or OFFROAD7_NAMES)
    lines = []
    if title:
        lines.append(title)
    hdr = f"  {'class':<12}{'pixels':>16}{'share%':>10}{'1/f':>12}"
    if weights is not None:
        hdr += f"{'weight':>10}"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for i, name in enumerate(names):
        share = 100.0 * counts[i] / max(tot, 1.0)
        invf = (tot / counts[i]) if counts[i] > 0 else float("inf")
        row = (f"  {name:<12}{int(counts[i]):>16,d}{share:>10.4f}"
               f"{invf:>12.1f}" if counts[i] > 0 else
               f"  {name:<12}{0:>16,d}{0.0:>10.4f}{'-':>12}")
        if weights is not None:
            row += f"{weights[i]:>10.3f}"
        lines.append(row)
    lines.append(f"  {'TOTAL':<12}{int(tot):>16,d}{100.0:>10.4f}")
    ign = stats.get("ignored_pixels")
    if ign is None:
        lines.append(f"  frames {stats['frames']}, ignored-pixel count not "
                     f"recorded for this dataset")
    else:
        lines.append(f"  frames {stats['frames']}, ignored pixels "
                     f"{int(ign):,d} "
                     f"({100.0 * ign / max(tot + ign, 1):.2f}% "
                     f"of all pixels)")
    return "\n".join(lines)


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Count off-road 7-class pixel frequencies over a split")
    ap.add_argument("--dataset", default="rellis", choices=["rellis", "rugd"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits", nargs="+", default=None,
                    help="RELLIS fold keys (default all five training splits) "
                         "or RUGD split names (default train)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="recount, ignore cache")
    ap.add_argument("--cache-dir", default=None,
                    help="override the cache location (default <root>/"
                         + _CACHE_DIRNAME + ")")
    ap.add_argument("--class-weights", default="none", choices=CLASS_WEIGHT_MODES)
    ap.add_argument("--class-weight-beta", type=float, default=1.0 - 1e-8,
                    help="effective-number beta; see the module docstring, "
                         "anything <= 0.999999 is a no-op on pixel counts")
    ap.add_argument("--class-weight-cap", type=float, default=0.0,
                    help="clip the max weight (0 = off). At C=7 with one absent "
                         "class the largest possible weight is 6, so any cap "
                         "above 6 is inert.")
    ap.add_argument("--json-out", default=None,
                    help="also write every split's stats to this JSON file")
    args = ap.parse_args()

    if args.dataset == "rellis":
        splits = args.splits or ["-0", "-1", "-2", "-3", "-4"]
        getter = rellis_split_stats
    else:
        splits = args.splits or ["train"]
        getter = rugd_split_stats

    out = {}
    for sp in splits:
        st = getter(args.data_root, sp, args.workers, args.force, args.cache_dir)
        w = class_weights_from_counts(
            st["counts"], args.class_weights,
            args.class_weight_beta, args.class_weight_cap)
        for m in check_weight_spread(w, args.class_weights, args.class_weight_beta):
            print(f"  [class_stats] WARNING: {m}")
        print()
        print(format_stats_table(
            st, f"[{args.dataset} split {sp}]  {st.get('source', '')}", w))
        if w is not None:
            st = dict(st)
            st["class_weights"] = [float(v) for v in w]
            st["class_weight_mode"] = args.class_weights
        out[sp] = st
    if args.json_out:
        with open(os.path.expanduser(args.json_out), "w") as fh:
            json.dump(out, fh, indent=2, sort_keys=True)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    _main()
