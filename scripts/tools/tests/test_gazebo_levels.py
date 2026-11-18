#!/usr/bin/env python3
"""Tests of gazebo_levels.py on small synthetic grids (no dataset, no simulator)."""

import os
import sys
import unittest

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import gazebo_levels as gl  # noqa: E402


def fake_room(occ: np.ndarray) -> gl.Room:
    """a Room whose grid is `occ` (row 0 = smallest y), cell (0, 0) at the room-frame origin"""
    r = gl.Room.__new__(gl.Room)
    r.scan, r.ix0, r.iy0, r.occ, r.starts = "fake", 0, 0, occ, []
    r.box = (-gl.MARGIN, -gl.MARGIN, occ.shape[1] + gl.MARGIN, occ.shape[0] + gl.MARGIN)
    return r


class TestGazeboLevels(unittest.TestCase):
    def test_rectangles_cover_the_mask_exactly_once(self):
        rng = np.random.default_rng(0)
        mask = rng.random((40, 50)) < 0.4
        cover = np.zeros(mask.shape, int)
        for c0, r0, c1, r1 in gl.rectangles(mask):
            cover[r0:r1, c0:c1] += 1
        np.testing.assert_array_equal(cover, mask.astype(int))

    def test_free_interval_avoids_blocked_spans(self):
        self.assertEqual(gl.free_interval(0, 100, [(10, 30), (60, 70)], 20), 35)   # centred in 30..60
        self.assertIsNone(gl.free_interval(0, 30, [(5, 25)], 10))

    def test_door_goes_to_the_gap_of_the_scanned_wall(self):
        occ = np.zeros((60, 80), bool)
        occ[0:2, :] = True                       # scanned south wall ...
        occ[0:2, 50:72] = False                  # ... with a 1.1 m opening at x = 2.5..3.6 m
        p = gl.Placed(fake_room(occ), "south", "normal", 0, 10)
        g = gl.Grid([p.rect, (0, 0, p.rect[2], 8)], pad=6)
        o = g.zeros()                            # room cell (a, b) -> world (a + t0, b + t1)
        o[g.sl((p.t[0], p.t[1], p.t[0] + 80, p.t[1] + 60))] = occ
        d = gl.place_door(g, p, o, 20, (0, p.rect[2]))
        lo, hi = d["wall_cells"][0], d["wall_cells"][2]
        self.assertEqual(hi - lo, 20)
        self.assertTrue(50 + gl.MARGIN <= lo and hi <= 72 + gl.MARGIN, (lo, hi))   # inside the opening
        self.assertEqual(d["normal"], (0, 1))

    def test_route_passes_a_1m_door_with_the_least_clearance(self):
        free = np.ones((80, 80), bool)
        free[[0, -1], :] = free[:, [0, -1]] = False
        free[39:41, :] = False                   # a wall across the middle ...
        free[39:41, 30:50] = True                # ... with a 1.0 m door
        g = gl.Grid([(0, 0, 80, 80)], pad=0)
        clr = np.where(free, (ndimage.distance_transform_edt(free) - 0.5) * gl.RES, 0.0)
        planner = gl.Planner(g, clr, (1.0, 1.0))
        route = gl.build_route([(1.0, 1.0), (3.0, 3.0)], planner, 0.0)
        for a, b in zip(route[:-1], route[1:]):
            self.assertGreaterEqual(gl.segment_clearance(planner, a, b), gl.PATH_CLEARANCE)
        self.assertEqual(route[-1][:2], [3.025, 3.025])


if __name__ == "__main__":
    unittest.main()
