"""Tests for the KITTI-360 -> .hbf precompute's non-GPU parts.

Covers the oracle alpha source added so that the urban mapping chain
(precompute -> hesfm_benchmark -> per-class IoU / mIoU / Acc / Brier) can be
driven by a known-correct front-end before any 11-class checkpoint exists: the
vacuity the oracle alpha claims, the one-hot it writes, the .hbf round trip and
the fingerprint guard that keeps an oracle frame set from being extended by, or
confused with, a checkpoint run.  Mirrors ``test_stone_precompute.py``.
Needs no GPU, no checkpoint and no KITTI-360 data.

Run it directly:
  ~/.venvs/edl-train/bin/python scripts/benchmark/tests/test_kitti360_precompute.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import kitti360_precompute as kp             # noqa: E402
from benchmark.frame_format import read_frame, write_frame  # noqa: E402
from datasets import kitti360_urban11 as k11               # noqa: E402

C = k11.NUM_URBAN11_CLASSES
IGNORE = k11.URBAN11_IGNORE_INDEX


# ---------------------------------------------------------------------------
# oracle alpha
# ---------------------------------------------------------------------------

def test_oracle_evidence_matches_the_requested_vacuity():
    # u = C / S with S = C + evidence  ->  evidence = C * (1/u - 1)
    assert abs(kp.oracle_evidence(C, 0.1) - 99.0) < 1e-12
    assert abs(kp.oracle_evidence(C, 1.0) - 0.0) < 1e-12
    for bad in (0.0, -0.1, 1.5):
        try:
            kp.oracle_evidence(C, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("oracle_evidence accepted vacuity %r" % bad)


def test_oracle_alpha_hits_the_requested_vacuity_and_leaves_ignore_vacuous():
    gt = np.array([0, 5, 10, IGNORE], dtype=np.uint8)
    for u in (0.02, 0.1, 0.5):
        a = kp.oracle_alpha(gt, C, u)
        assert a.shape == (4, C) and a.dtype == np.float32
        s = a.sum(axis=1)
        labelled = gt != IGNORE
        # vacuity C/S is exactly u on a labelled point ...
        assert np.allclose(C / s[labelled], u, atol=1e-5), (u, s[labelled])
        # ... and 1.0 (fully vacuous, alpha = 1) on an ignore point.
        assert np.allclose(a[~labelled], 1.0)
        # one-hot: argmax is the reference class, every other column stays 1.
        assert np.array_equal(a[labelled].argmax(axis=1), gt[labelled])
        off = a[labelled].sum(axis=1) - a[labelled].max(axis=1)
        assert np.allclose(off, C - 1)
    # u = 1 means "no evidence at all", so alpha stays 1 everywhere.
    assert np.allclose(kp.oracle_alpha(gt, C, 1.0), 1.0)


def test_oracle_alpha_ignores_out_of_range_labels():
    # A label >= C would index past the alpha columns; it must stay vacuous
    # rather than raise or wrap around.
    gt = np.array([C, C + 7, 200], dtype=np.uint8)
    assert np.allclose(kp.oracle_alpha(gt, C, 0.1), 1.0)


def test_oracle_frame_round_trips_through_frame_format():
    gt = np.array([0, 3, 9, IGNORE], dtype=np.uint8)
    alpha = kp.oracle_alpha(gt, C, 0.1)
    xyz = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [0, 0, 1]], dtype=np.float32)
    rgb = np.zeros((4, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "000010.hbf")
        write_frame(p, xyz, alpha, gt, rgb, np.zeros(3, dtype=np.float32), 10, 0.0)
        fr = read_frame(p)
    assert fr["n"] == 4 and fr["alpha"].shape == (4, C)
    assert np.allclose(fr["alpha"], alpha)
    assert np.array_equal(fr["gt"], gt)
    labelled = gt != IGNORE
    assert np.array_equal(fr["alpha"][labelled].argmax(axis=1), gt[labelled])


# ---------------------------------------------------------------------------
# the fingerprint guard
# ---------------------------------------------------------------------------

def _index(**over):
    base = {"sequence": "2013_05_28_drive_0010_sync", "num_classes": C,
            "checkpoint": "oracle:gt-alpha", "checkpoint_sha256": "oracle",
            "alpha_source": "oracle", "is_oracle": True, "oracle_vacuity": 0.1,
            "semantic_transport": "oracle-onehot", "label_map": "strict",
            "gt_source": "image_projection", "pose_source": "cam0_to_world",
            "occlusion_filter": "none", "world_frame_index": 10,
            "camera": "image_00_rect", "pixel_gather": "round",
            "scale": 1.0, "fp16": False, "min_range": 2.0, "max_range": 0.0,
            "keep_ignore": True, "image_size": [1408, 376]}
    base.update(over)
    return base


def _cmp(old, new):
    return kp.compare_fingerprint(
        old, new, keys=kp.FINGERPRINT_KEYS,
        legacy_defaults=kp.LEGACY_FINGERPRINT_DEFAULTS)


def test_alpha_provenance_is_fingerprinted():
    for key in ("alpha_source", "is_oracle", "oracle_vacuity"):
        assert key in kp.FINGERPRINT_KEYS, key


def test_fingerprint_refuses_an_oracle_set_for_a_checkpoint_run():
    oracle = _index()
    ckpt = _index(alpha_source="checkpoint", is_oracle=False, oracle_vacuity=None,
                  checkpoint="segformer_b2_kitti360_urban11/last.pth",
                  checkpoint_sha256="deadbeef", semantic_transport="alpha")
    mism, unknown = _cmp(oracle, ckpt)
    assert mism and not unknown
    assert any("is_oracle" in m for m in mism)
    assert any("alpha_source" in m for m in mism)
    # ... and the reverse direction is refused too.
    mism, _ = _cmp(ckpt, oracle)
    assert any("is_oracle" in m for m in mism)


def test_fingerprint_refuses_a_vacuous_set_for_an_oracle_run():
    vac = _index(alpha_source="vacuous", is_oracle=False, oracle_vacuity=None,
                 checkpoint="none", checkpoint_sha256="none",
                 semantic_transport="vacuous")
    mism, _ = _cmp(vac, _index())
    assert any("is_oracle" in m for m in mism)
    assert any("semantic_transport" in m for m in mism)


def test_fingerprint_separates_two_oracle_vacuities():
    mism, _ = _cmp(_index(), _index(oracle_vacuity=0.2))
    assert any("oracle_vacuity" in m for m in mism)


def test_fingerprint_accepts_an_identical_oracle_set():
    mism, unknown = _cmp(_index(), _index())
    assert not mism and not unknown


# ---------------------------------------------------------------------------
# CLI wiring: the resolved alpha_source
# ---------------------------------------------------------------------------

def test_alpha_source_defaults_and_aliases():
    a = kp.parse_args(["--out", "/tmp/x"])
    assert a.alpha_source == "vacuous"                       # no checkpoint given
    a = kp.parse_args(["--out", "/tmp/x", "--no-model"])
    assert a.alpha_source == "vacuous"                       # the kept spelling
    a = kp.parse_args(["--out", "/tmp/x", "--checkpoint", "/tmp/c.pth"])
    assert a.alpha_source == "checkpoint"                    # inferred
    a = kp.parse_args(["--out", "/tmp/x", "--alpha-source", "oracle"])
    assert a.alpha_source == "oracle" and a.oracle_vacuity == 0.1


def test_alpha_source_rejects_contradictory_flags():
    for argv in (["--out", "/tmp/x", "--no-model", "--alpha-source", "oracle"],
                 ["--out", "/tmp/x", "--alpha-source", "oracle",
                  "--checkpoint", "/tmp/c.pth"],
                 ["--out", "/tmp/x", "--alpha-source", "vacuous",
                  "--checkpoint", "/tmp/c.pth"]):
        try:
            # argparse prints its usage to stderr before exiting; swallow it so
            # a passing run stays readable.
            with contextlib.redirect_stderr(io.StringIO()):
                kp.parse_args(argv)
        except SystemExit as e:
            assert e.code == 2, (argv, e.code)
        else:
            raise AssertionError("accepted contradictory flags: %r" % (argv,))


def test_frames_of_two_settings_are_not_mixed():
    """An interrupted run continues, and the index says what was done to the calibration and the scans."""
    import cv2
    from benchmark import kitti360_lidar as kl
    with tempfile.TemporaryDirectory() as d:
        data = os.path.join(d, "data")
        rows = {"perspective.txt": "S_rect_00: 64 48\nR_rect_00: 1 0 0 0 1 0 0 0 1\nP_rect_00: 40 0 32 0 0 40 24 0 0 0 1 0\n",
                "calib_cam_to_velo.txt": "0 0 1 0 -1 0 0 0 0 -1 0 0\n",                  # camera looks along x
                "calib_cam_to_pose.txt": "image_00: 1 0 0 0 0 1 0 0 0 0 1 0\n"}
        os.makedirs(os.path.join(data, "calibration"))
        for name, text in rows.items():
            with open(os.path.join(data, "calibration", name), "w") as f:
                f.write(text)
        for i in range(2):
            for path in (kl.scan_path(data, "10", i), kl.image_path(data, "10", i), k11.semantic_path(data, "10", i)):
                os.makedirs(os.path.dirname(path), exist_ok=True)
            np.array([[8, 0.1 * k, 0.1, 1] for k in range(5)], dtype=np.float32).tofile(kl.scan_path(data, "10", i))
            cv2.imwrite(kl.image_path(data, "10", i), np.zeros((48, 64, 3), np.uint8))
            cv2.imwrite(k11.semantic_path(data, "10", i), np.full((48, 64), 7, np.uint8))
        with open(os.path.join(kl.seq_dir(data, "10"), "cam0_to_world.txt"), "w") as f:
            f.write("".join("%d 1 0 0 0 0 1 0 0 0 0 1 %d 0 0 0 1\n" % (i, i) for i in range(2)))
        found = os.path.join(d, "found.json")
        with open(found, "w") as f:
            f.write('{"correction": [0.5, 0, 0, 0, 0, 0], "accepted": true}')

        def run(out, frames, *options):
            return kp.main(["--data-root", data, "--seq", "10", "--no-model", "--quiet", "--out", os.path.join(d, out),
                            "--max-frames", str(frames), *options])

        for out, options, key in (("plain", (), None), ("moved", ("--compensate-motion",), "compensate_motion"),
                                  ("found", ("--correction", found), "correction")):
            assert run(out, 1, *options) == 0 and run(out, 2, *options) == 0, out
            assert run(out, 2, "--check-only", *options) == 0, out
            with open(os.path.join(d, out, "index.json")) as f:
                index = json.load(f)
            assert [r["index"] for r in index["frames"]] == [0, 1] and all(r["n"] == 5 for r in index["frames"])
            assert [k for k in ("compensate_motion", "correction") if k in index] == ([key] if key else []), out
            with open(os.path.join(d, out, "precompute_stats.json")) as f:
                assert d not in f.read()                    # no path of this computer in the output
            for other in ((), ("--compensate-motion",), ("--correction", found)):
                if other != options:
                    assert run(out, 2, *other) == 3, (out, other)


def _main() -> int:
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in fns:
        try:
            fn()
            print("PASS %s" % name)
        except Exception:
            failed += 1
            print("FAIL %s" % name)
            traceback.print_exc()
    print("%d/%d passed" % (len(fns) - failed, len(fns)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
