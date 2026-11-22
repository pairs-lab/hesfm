#!/usr/bin/env python3
"""Tests of the victim placement rule of gazebo_victims.py on a synthetic room (no assets, no simulator)."""

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import gazebo_victims as gv  # noqa: E402

RES = 0.05


def room_level():
    """one 8 x 6 m room (walls 0.1 m thick around it), a desk, a bed, a carpet, the start in a corner"""
    x0, y0 = -0.5, -0.5
    ni, nj = int(9 / RES), int(7 / RES)
    xs = x0 + (np.arange(ni) + 0.5) * RES
    ys = y0 + (np.arange(nj) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    inside = (X > 0) & (X < 8) & (Y > 0) & (Y < 6)
    walls = (X > -0.1) & (X < 8.1) & (Y > -0.1) & (Y < 6.1) & ~inside
    items = [
        {"model": "desk", "class": "desk", "room": "office", "pose": [5.0, 1.0, 0.0, 0.0],
         "rect": [4.0, 0.5, 6.0, 1.5], "top": 0.75, "obstacle": False},
        {"model": "bed", "class": "bed", "room": "office", "pose": [2.0, 4.5, 0.0, 0.0],
         "rect": [1.0, 3.7, 3.0, 5.3], "top": 0.5, "obstacle": False},
        {"model": "carpet", "class": "floor mat", "room": "office", "pose": [5.0, 4.0, 0.0, 0.0],
         "rect": [4.0, 3.0, 6.0, 5.0], "top": 0.002, "obstacle": False},
    ]
    furniture = np.zeros_like(inside)
    for it in items[:2]:
        a, b, c, d = it["rect"]
        furniture |= (X >= a) & (X <= c) & (Y >= b) & (Y <= d)
    lv = {"level": "room", "rooms": [{"room": "office", "cell": [0.0, 0.0, 8.0, 6.0]}], "items": items,
          "start": [0.6, 0.6, 1.2, 0.0]}
    grid = {"resolution": RES, "origin": np.array([x0, y0]), "walls": walls, "free": inside & ~furniture,
            "occupied": np.zeros_like(inside), "furniture": furniture & inside}
    return lv, grid


class TestVictims(unittest.TestCase):
    def setUp(self):
        self.lv, self.grid = room_level()

    def test_same_seed_same_victims_other_seed_other_victims(self):
        a = gv.place_victims(self.lv, self.grid, 7)
        b = gv.place_victims(self.lv, self.grid, 7)
        c = gv.place_victims(self.lv, self.grid, 8)
        self.assertEqual(a, b)
        self.assertNotEqual([v["pose"] for v in a], [v["pose"] for v in c])

    def test_kinds_hosts_and_fallback(self):
        v = gv.place_victims(self.lv, self.grid, 7)
        self.assertEqual(len(v), 6)
        self.assertEqual([x["wanted"] for x in v], ["under", "under", "beside", "beside", "open", "open"])
        # one desk: the first victim lies under it, the second falls back to beside
        self.assertEqual(v[0]["victim"], "under")
        self.assertEqual(v[0]["host"]["class"], "desk")
        self.assertEqual(v[1]["victim"], "beside")
        # the upper body (0.48 m from the centre towards the head, model -y) lies under the desk
        x0, y0, x1, y1 = self.lv["items"][0]["rect"]
        cx, cy, _, yaw = v[0]["pose"]
        tx, ty = cx + math.sin(yaw) * gv.TORSO, cy - math.cos(yaw) * gv.TORSO
        self.assertTrue(x0 <= tx <= x1 and y0 <= ty <= y1, (tx, ty))
        # the heading is along or across the desk
        self.assertAlmostEqual(math.sin(2 * yaw), 0.0, places=3)
        for x in v:
            self.assertEqual(x["class"], "person")
            self.assertEqual(x["model"], gv.MODEL)

    def test_footprints_inside_apart_and_off_furniture(self):
        v = gv.place_victims(self.lv, self.grid, 11)
        L = gv.Level(self.lv, self.grid)
        masks = [L.victim_mask(x["pose"][0], x["pose"][1], x["pose"][3]) for x in v]
        for k, (x, m) in enumerate(zip(v, masks)):
            self.assertFalse((m & ~L.interior).any())
            self.assertGreaterEqual(math.hypot(x["pose"][0] - 0.6, x["pose"][1] - 0.6), gv.START_DIST)
            for j in range(k):
                self.assertFalse((m & masks[j]).any())
            for it, im in zip(self.lv["items"], L.item_masks):
                if it["class"] == "floor mat" or (x["victim"] == "under" and x["host"]["class"] == it["class"]):
                    continue
                self.assertFalse((m & im).any(), (x, it["class"]))

    def test_aabb_and_world(self):
        self.assertEqual(gv.aabb(0.0, 0.0, 0.0), [-0.682, -0.911, 0.682, 0.911])
        self.assertEqual(gv.aabb(0.0, 0.0, math.pi / 2), [-0.911, -0.682, 0.911, 0.682])
        w = gv.world_with_victims("<sdf><world name='w'>\n  <x/>\n</world></sdf>", "room_sar",
                                  [{"pose": [1.0, 2.0, 0.0, 0.5]}])
        self.assertIn("<uri>model://victim_lying</uri><name>room_sar_victim_0</name>", w)
        self.assertLess(w.index("room_sar_victim_0"), w.index("</world>"))

    def test_with_victims_keeps_the_level(self):
        v = gv.place_victims(self.lv, self.grid, 7)
        out = gv.with_victims(self.lv, v, 7)
        self.assertEqual(out["items"][:3], self.lv["items"])
        self.assertEqual([x["index"] for x in out["victims"]], [3, 4, 5, 6, 7, 8])
        self.assertEqual(out["victim_rule"]["stream"], gv.STREAM)
        self.assertEqual(len(self.lv["items"]), 3)                    # the input is not changed


if __name__ == "__main__":
    unittest.main()
