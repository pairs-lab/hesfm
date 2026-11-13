#!/usr/bin/env python3
"""Tests of helix_sim_export_poses.py and helix_sim_prepare_all.py (no dataset needed)."""

import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import helix_sim_export_poses as exp  # noqa: E402
import helix_sim_prepare_all as prep  # noqa: E402


def write_fake_sens(path, poses):
    """Minimal .sens (version 4) with empty colour and depth payloads."""
    with open(path, "wb") as f:
        f.write(struct.pack("I", 4))
        f.write(struct.pack("Q", 4))
        f.write(b"fake")
        for _ in range(4):                      # intrinsics / extrinsics
            f.write(struct.pack("f" * 16, *np.eye(4, dtype=np.float32).reshape(-1)))
        f.write(struct.pack("ii", 2, 1))        # compression types
        f.write(struct.pack("IIII", 4, 4, 4, 4))
        f.write(struct.pack("f", 1000.0))
        f.write(struct.pack("Q", len(poses)))
        for p in poses:
            f.write(struct.pack("f" * 16, *np.asarray(p, np.float32).reshape(-1)))
            f.write(struct.pack("QQ", 0, 0))
            f.write(struct.pack("Q", 3))
            f.write(struct.pack("Q", 2))
            f.write(b"abcde")


class SelectPoses(unittest.TestCase):
    def setUp(self):
        self.poses = np.tile(np.eye(4), (25, 1, 1))
        self.poses[:, 0, 3] = np.arange(25)
        self.poses[10] = -np.inf                 # lost tracking on a selected frame
        self.poses[11] = -np.inf                 # ... and on a frame the stride skips
        self.align = np.eye(4)
        self.align[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        self.align[:3, 3] = [1.0, 2.0, 3.0]

    def test_stride_and_nonfinite(self):
        index, aligned, skipped = exp.select_poses(self.poses, self.align, 10)
        self.assertEqual(index.tolist(), [0, 20])
        self.assertEqual(skipped, 1)
        self.assertEqual(aligned.shape, (2, 4, 4))
        # camera centre (20, 0, 0) -> R * c + t = (0, 20, 0) + (1, 2, 3)
        np.testing.assert_allclose(aligned[1][:3, 3], [1.0, 22.0, 3.0])
        np.testing.assert_allclose(aligned[1][:3, :3], self.align[:3, :3])
        np.testing.assert_allclose(aligned[1][3], [0, 0, 0, 1])

    def test_stride_one_and_bad_stride(self):
        index, _, skipped = exp.select_poses(self.poses, self.align, 1)
        self.assertEqual(len(index), 23)
        self.assertEqual(skipped, 2)
        with self.assertRaises(ValueError):
            exp.select_poses(self.poses, self.align, 0)

    def test_file_round_trip(self):
        index, aligned, skipped = exp.select_poses(self.poses, self.align, 5)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "real_poses.txt")
            exp.write_poses(path, "scene_test", 5, 25, 5, index, aligned, skipped)
            back = exp.read_poses(path)
            self.assertEqual(back["scan"], "scene_test")
            self.assertEqual(back["stride"], 5)
            self.assertEqual(back["frames_total"], 25)
            self.assertEqual(back["poses_written"], 4)
            self.assertEqual(back["skipped_nonfinite"], 1)
            self.assertEqual(back["frame_index"].tolist(), [0, 5, 15, 20])
            np.testing.assert_allclose(back["poses"], aligned, rtol=1e-8, atol=1e-8)
            with open(path) as f:
                self.assertEqual(f.readline().rstrip("\n"), exp.HEADER_MAGIC)
            bad = os.path.join(d, "bad.txt")
            with open(bad, "w") as f:
                f.write("something else\n")
            with self.assertRaises(ValueError):
                exp.read_poses(bad)


class ExportFromSens(unittest.TestCase):
    def test_export_reads_sens_and_axis_alignment(self):
        poses = np.tile(np.eye(4), (21, 1, 1))
        poses[:, 1, 3] = 0.1 * np.arange(21)
        poses[20] = -np.inf
        with tempfile.TemporaryDirectory() as d:
            scan = "scene9999_00"
            sd = os.path.join(d, "scans", scan)
            os.makedirs(sd)
            write_fake_sens(os.path.join(sd, scan + ".sens"), poses)
            with open(os.path.join(sd, scan + ".txt"), "w") as f:
                f.write("axisAlignment = 1 0 0 5 0 1 0 6 0 0 1 7 0 0 0 1\nnumColorFrames = 21\n")
            out = os.path.join(d, "cache", scan, "real_poses.txt")
            stats = exp.export(d, scan, out, 10)
            self.assertEqual(stats, {"frames_total": 21, "frames_selected": 3,
                                     "poses_written": 2, "skipped_nonfinite": 1})
            back = exp.read_poses(out)
            self.assertEqual(back["frame_index"].tolist(), [0, 10])
            np.testing.assert_allclose(back["poses"][1][:3, 3], [5.0, 7.0, 7.0], atol=1e-6)
            self.assertEqual(exp.main(["--scannet-root", d, "--scan", scan, "--out", out]), 0)

    def test_missing_axis_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "scene.txt")
            with open(path, "w") as f:
                f.write("numColorFrames = 3\n")
            with self.assertRaises(ValueError):
                exp.read_axis_alignment(path)


class PrepareTable(unittest.TestCase):
    SUMMARY = {
        "scan": "scene0426_02", "vertices": 100,
        "vgt": {"voxels": 50, "ignore_share": 0.12345},
        "vobs": {"voxels": 40, "ratio": 0.8},
        "nav": {"navigable_area": 3.14159, "mode": "seeded", "navigable_components": 1},
        "starts": {"count": 5, "from_trajectory": 2, "min_separation": 1.23456},
        "real_poses": {"read": 60, "skipped_nonfinite": 4, "in_navigable": 30},
        "timing": {"total_s": 12.345},
    }

    def test_split_by_room(self):
        self.assertEqual(prep.split_of("scene0019_01"), "VAL")
        self.assertEqual(prep.split_of("scene0426_02"), "VAL")
        self.assertEqual(prep.split_of("scene0549_00"), "VAL")
        for room in ("0217", "0304", "0412", "0414", "0488", "0568", "0575"):
            self.assertEqual(prep.split_of(f"scene{room}_00"), "TEST")
        self.assertEqual(prep.split_of("scene0000_00"), "-")

    def test_row_and_table(self):
        row = prep.table_row(self.SUMMARY)
        self.assertEqual(set(row), set(prep.COLUMNS))
        text = prep.format_table([row])
        lines = text.splitlines()
        self.assertEqual(lines[0].split("\t"), list(prep.COLUMNS))
        self.assertEqual(lines[1].split("\t"),
                         ["scene0426_02", "VAL", "100", "50", "40", "0.8000", "3.14", "seeded",
                          "1", "5", "2", "1.23", "0.1235", "60", "4", "30", "12.3"])

    def test_failed_scan_is_reported_not_raised(self):
        import argparse
        with tempfile.TemporaryDirectory() as d:
            args = argparse.Namespace(scannet_root=d, cache_root=os.path.join(d, "cache"),
                                      binary="/nonexistent/helix_sim_benchmark", starts_dir="",
                                      seed=1, stride=10, force_poses=False)
            res = prep.prepare_one("scene9999_00", args)
            self.assertFalse(res["ok"])
            self.assertTrue(res["message"])


if __name__ == "__main__":
    unittest.main()
