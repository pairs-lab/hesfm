#!/usr/bin/env python3
"""path_eval.py on a made-up field with a wall of bushes and one gate: the planner must take the gate when the map marks the wall."""
import argparse
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import path_eval                                                                            # noqa: E402

NAMES = ["water", "object", "paved", "unpaved", "dirt", "grass", "vegetation"]


class Field:
    """A meadow of 40 x 40 m. A hedge at x = 20 m is open between y = 30 and 34 m."""
    dataset, names, upright = "rellis", NAMES, np.eye(4)
    frames = list(range(40))

    def __init__(self):
        x, y = np.meshgrid(np.arange(0.05, 40, 0.1), np.arange(0.05, 40, 0.1), indexing="ij")
        ground = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
        hedge = (np.abs(ground[:, 0] - 20) < 0.5) & ~((ground[:, 1] > 30) & (ground[:, 1] < 34))
        bushes = np.concatenate([ground[hedge] + [0, 0, h] for h in np.arange(0.1, 1.5, 0.1)])
        self.xyz = np.concatenate([ground, bushes])
        self.truth = np.r_[np.full(len(ground), 5), np.full(len(bushes), 6)]

    def surface(self):
        return self.xyz, self.truth

    def pose(self, i):
        T = np.eye(4)
        T[:3, 3] = [i, 20.0, 1.0]
        return T

    def map(self, method, folder):
        """One row per voxel. `knows` marks the bushes, `blind` does not, and `closed` marks the gate as well."""
        cells = np.zeros((len(self.xyz), 16))
        cells[:, :3] = self.xyz
        risk = np.where(self.truth == 6, 0.0 if method == "blind" else 1.0, 0.02)
        if method == "closed":
            risk = np.where(np.abs(self.xyz[:, 0] - 20) < 0.5, 1.0, risk)
        cells[:, 9] = 100 * risk
        return cells

    def answer(self, cells, xyz):
        have, want = (np.rint(20 * p).astype(np.int64) @ [1, 10 ** 4, 10 ** 8] for p in (self.xyz, xyz))
        order = np.argsort(have)
        return order[np.searchsorted(have[order], want)]


def run(methods, **options):
    a = argparse.Namespace(methods=methods, maps="", near=20.0, seed=0, starts=6, goals=4, margin=10.0)
    vars(a).update(options)
    return path_eval.evaluate(a, "field")


class PathEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.open_scene, field = path_eval.open_scene, Field()
        path_eval.open_scene = lambda name: field
        cls.result = run("blind,knows")

    @classmethod
    def tearDownClass(cls):
        path_eval.open_scene = cls.open_scene

    def test_reference_never_touches_a_hazard(self):
        self.assertEqual(max(r[3] for r in self.result["paths"]["reference"]), 0)

    def test_right_map_plans_like_the_reference(self):
        ours, ref = (np.array(self.result["paths"][m]) for m in ("knows", "reference"))
        self.assertEqual(ours[:, 3].max(), 0)
        np.testing.assert_allclose(ours[:, 2], ref[:, 2], rtol=0.02)

    def test_blind_map_drives_through_the_hedge(self):
        blind, ref = (np.array(self.result["paths"][m]) for m in ("blind", "reference"))
        self.assertGreater((blind[:, 3] > 0).mean(), 0.2)
        self.assertLessEqual(blind[:, 2].sum(), ref[:, 2].sum() + 1e-6)
        through = blind[blind[:, 3] > 0, 3]                                                 # 1 m of hedge and the radius of the robot on both sides
        self.assertGreater(np.median(through), 1.8)

    def test_contact_is_silent_only_without_a_warning(self):
        paths = run("blind,closed")["paths"]
        blind, closed = (np.array(paths[m]) for m in ("blind", "closed"))
        np.testing.assert_allclose(blind[:, 4], blind[:, 3])
        self.assertGreater((closed[:, 3] > 0).mean(), 0.2)                                  # a closed gate leaves only ways through the hedge
        self.assertEqual(closed[:, 4].max(), 0)

    def test_gate_of_the_width_of_the_robot_leaves_no_space(self):
        self.assertTrue(all(self.result["space"]))                                          # the gate of 4 m
        for columns, space in ((1, False), (2, False), (3, True)):                          # free places of the robot in a gate between two rooms
            danger = np.pad(np.zeros((29, 19)), 1, constant_values=1.0)
            danger[15] = 1.0
            danger[15, 10:10 + columns] = 0.0
            wide = path_eval.roomy(danger)
            self.assertEqual(bool(path_eval.around(wide, (5, 3)) & path_eval.around(wide, (25, 16))), space)
            self.assertTrue(path_eval.around(wide, (5, 3)) & path_eval.around(wide, (1, 1)))        # a place at the border of the same room

    def test_interval_is_drawn_over_the_recordings(self):
        def recording(ours, other):                                                         # 20 starts with two goals each, all paths alike
            rows = {m: [[0, 1, 10.0, hit, hit]] * 40 for m, hit in (("other", other), ("ours", ours), ("reference", 0.0))}
            return dict(starts=20, goals=2, space=[True] * 40, paths=rows)
        split = path_eval.table([recording(0.0, 1.0), recording(1.0, 0.0)])["other"]["ours_minus"]      # each map wins one recording
        for score in ("contact", "contact_space", "silent"):
            self.assertEqual(split[score], [0, -100, 100])
        alike = path_eval.table([recording(0.0, 1.0)] * 2)["other"]["ours_minus"]
        self.assertEqual(alike["contact"], [-100, -100, -100])
        self.assertAlmostEqual(alike["meters"][1], -10)

    def test_same_pairs_for_every_map(self):
        pairs = [[r[:2] for r in rows] for rows in self.result["paths"].values()]
        self.assertTrue(all(p == pairs[0] for p in pairs))

    def test_steps_cost_their_length(self):
        g = path_eval.graph(np.ones((3, 3)), 0.2)
        self.assertAlmostEqual(g[0, 1], 0.2)
        self.assertAlmostEqual(g[0, 3], 0.2)
        self.assertAlmostEqual(g[0, 4], 0.2 * np.sqrt(2))
        self.assertAlmostEqual(g[1, 3], 0.2 * np.sqrt(2))
        self.assertEqual(g[0, 2], 0)

    def test_disc_and_unmeasured_columns(self):
        layer = np.zeros((9, 9))
        layer[4, 4] = np.nan
        wide = path_eval.under(layer, path_eval.disc(0.4, 0.2))
        self.assertEqual(wide[4, 2], 1)
        self.assertEqual(wide[2, 2], 0)
        self.assertEqual(wide[0, 0], 1)                                                     # the end of the map


if __name__ == "__main__":
    unittest.main()
