#!/usr/bin/env python3
"""Tests of helix_sim_check_render.py (no Open3D, no dataset needed)."""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import helix_sim_check_render as chk  # noqa: E402

HEADER = {"width": 8, "height": 6, "hfov_deg": 87.0, "vfov_deg": 58.0,
          "mount_pitch_deg": 20.0, "range_min": 0.4, "range_max": 4.5}


def floor_mesh():
    """Two triangles covering z = 0 on [-50, 50]^2."""
    xyz = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    return xyz, faces


class DumpRoundTrip(unittest.TestCase):
    def test_write_then_read(self):
        n = HEADER["width"] * HEADER["height"]
        rs = np.random.RandomState(0)
        poses = rs.uniform(-1, 1, (3, 4))
        rng = rs.uniform(0.5, 4.0, (3, n)).astype(np.float32)
        rng[0, 5] = np.inf
        tri = rs.randint(0, 10, (3, n)).astype(np.int32)
        tri[0, 5] = -1
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "dump.bin")
            chk.write_dump(path, HEADER, poses, rng, tri)
            back = chk.read_dump(path)
            self.assertEqual(back["num_poses"], 3)
            self.assertEqual((back["width"], back["height"]), (8, 6))
            np.testing.assert_array_equal(back["poses"], poses)
            np.testing.assert_array_equal(back["range"], rng)
            np.testing.assert_array_equal(back["triangle"], tri)
            with open(path, "ab") as f:
                f.write(b"\0")
            with self.assertRaises(ValueError):
                chk.read_dump(path)


class CameraModel(unittest.TestCase):
    def test_rays_are_unit_and_inside_the_frustum(self):
        d = chk.sensor_rays(212, 120, 87.0, 58.0)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, atol=1e-12)
        self.assertTrue((d[:, 0] > 0).all())
        self.assertLess(np.degrees(np.arctan2(np.abs(d[:, 1]), d[:, 0])).max(), 43.5)
        self.assertLess(np.degrees(np.arctan2(np.abs(d[:, 2]), d[:, 0])).max(), 29.0)
        # First pixel is top-left: left is +y, up is +z.
        self.assertGreater(d[0, 1], 0)
        self.assertGreater(d[0, 2], 0)

    def test_mount_pitch_tilts_the_boresight_down(self):
        bore = chk.sensor_rotation(0.0, 20.0) @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(bore, [np.cos(np.radians(20)), 0, -np.sin(np.radians(20))],
                                   atol=1e-12)
        bore = chk.sensor_rotation(np.pi / 2, 20.0) @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(bore, [0, np.cos(np.radians(20)), -np.sin(np.radians(20))],
                                   atol=1e-12)


class BruteForce(unittest.TestCase):
    def test_floor_range_is_analytic(self):
        xyz, faces = floor_mesh()
        pose = np.array([0.3, -0.2, 1.2, 0.7])
        o, d = chk.world_rays(HEADER, pose)
        t, tri = chk.brute_force_cast(xyz, faces, o, d)
        down = d[:, 2] < 0
        self.assertTrue(down.any() and (~down).any())
        np.testing.assert_allclose(t[down], -1.2 / d[down, 2], rtol=1e-9)
        self.assertTrue(np.isinf(t[~down]).all())
        self.assertTrue((tri[~down] == -1).all())
        self.assertTrue((tri[down] >= 0).all())


class Compare(unittest.TestCase):
    def test_identical_inputs_agree(self):
        t = np.array([1.0, 2.0, np.inf, 5.0])
        tri = np.array([0, 1, -1, 2])
        r = chk.compare(t, tri, t, tri, 0.4, 4.5)
        self.assertEqual(r["hit_miss_agreement"], 1.0)
        self.assertEqual(r["common_hits"], 3)
        self.assertEqual(r["depth_rmse_m"], 0.0)
        self.assertEqual(r["triangle_agreement"], 1.0)
        self.assertAlmostEqual(r["in_range_fraction_sim"], 0.5)

    def test_differences_are_counted(self):
        t_sim = np.array([1.0, 2.0, np.inf, 3.0])
        t_ref = np.array([1.0, 2.1, 3.0, np.inf])
        r = chk.compare(t_sim, np.array([0, 1, -1, 2]), t_ref, np.array([0, 5, 2, -1]), 0.4, 4.5)
        self.assertEqual(r["hit_miss_disagreements"], 2)
        self.assertEqual(r["sim_hit_ref_miss"], 1)
        self.assertEqual(r["sim_miss_ref_hit"], 1)
        self.assertEqual(r["common_hits"], 2)
        self.assertAlmostEqual(r["depth_rmse_m"], np.sqrt(0.01 / 2))
        self.assertAlmostEqual(r["triangle_agreement"], 0.5)


if __name__ == "__main__":
    unittest.main()
