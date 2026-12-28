"""End-to-end tests of the program hesfm_benchmark on small frames, skipped when it is not built.

  BIN=<program> python scripts/benchmark/tests/test_hesfm_benchmark.py
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import frame_format as ff  # noqa: E402

PKG = os.path.dirname(_SCRIPTS)
BIN = os.environ.get("BIN", os.path.join(PKG, "../../devel/lib/hesfm/hesfm_benchmark"))
METHODS = {"hesfm": [], "votes": ["map.fusion=counts", "map.one_hot=true", "map.base_rate=uniform"],
           "gate": ["map.base_rate=uniform", "drop=0.1"], "own cell": ["map.reach_min=-1", "map.base_rate=uniform"]}


def _frames(folder, blind):
    """Three frames of a street with two classes. `blind` points per frame carry no evidence."""
    rs = np.random.RandomState(3)
    os.makedirs(folder)
    entries = []
    for i in range(3):
        xyz = np.column_stack([rs.uniform(2, 12, 900), rs.uniform(-4, 4, 900), rs.normal(0, 0.03, 900)])
        alpha = 1.0 + rs.gamma(1.0, 1.0, (900, 4))
        alpha[np.arange(900), np.where(xyz[:, 1] > 0, 1, 2)] += 6.0
        at = np.sort(np.random.RandomState(i).randint(0, 901, blind))
        # in cells above the ground, but inside the box of the other points, which sets the origin of the grid
        extra = np.random.RandomState(i).uniform([3, -3, 0.6], [11, 3, 1.4], (blind, 3))
        xyz = np.insert(xyz, at, extra, axis=0).astype(np.float32)
        alpha = np.insert(alpha, at, 1.0, axis=0).astype(np.float32)
        n = len(xyz)
        ff.write_frame(os.path.join(folder, ff.frame_filename(i)), xyz, alpha, np.full(n, 1, np.uint8),
                       np.zeros((n, 3), np.uint8), [0, 0, 1.5], i, 0.1 * i)
        entries.append({"file": ff.frame_filename(i), "index": i, "n": n})
    ff.write_index(folder, ff.make_index("street", "none", 4, ["free", "road", "walk", "wall"], "none", entries))


def _map(folder, options):
    os.makedirs(folder + ".map")
    args = [BIN, "--frames", folder, "--config", os.path.join(PKG, "config/benchmark_stone.yaml"), "--accumulate",
            "--dump-map", folder + ".map", "--out", folder + ".json", "--set", "map.occupied_weight=0"]
    for o in options:
        args += ["--drop-top-uncertain-pct", o[5:]] if o.startswith("drop=") else ["--set", o]
    run = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                         env=dict(os.environ, OMP_NUM_THREADS="2"))
    assert run.returncode == 0, run.stdout[-2000:]
    with open(os.path.join(folder + ".map", "map_final.csv")) as f:
        return {(c["x"], c["y"], c["z"]): c for c in csv.DictReader(f)}


def test_points_without_evidence_never_change_a_label():
    for name, options in METHODS.items():
        with tempfile.TemporaryDirectory() as d:
            _frames(os.path.join(d, "clean"), 0)
            _frames(os.path.join(d, "blind"), 150)
            clean, blind = (_map(os.path.join(d, x), options) for x in ("clean", "blind"))
        assert len(clean) > 100 and set(clean) < set(blind), name
        for at, cell in clean.items():
            assert blind[at]["label"] == cell["label"], (name, at)
            assert float(blind[at]["weight"]) >= float(cell["weight"]), (name, at)
        # without a kernel a point reaches no other cell
        assert name == "own cell" or any(float(blind[at]["weight"]) > float(clean[at]["weight"]) for at in clean), name
        for at in set(blind) - set(clean):
            assert blind[at]["label"] == "0" and float(blind[at]["vacuity"]) == 1.0, (name, at)


def _main() -> int:
    if not os.path.exists(BIN):
        print(f"SKIPPED, not built: {BIN}")
        return 0
    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
