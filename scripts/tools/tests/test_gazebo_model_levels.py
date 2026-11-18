#!/usr/bin/env python3
"""Tests of gazebo_assets.py and the furnishing rules of gazebo_model_levels.py (no assets, no simulator)."""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import gazebo_assets as ga  # noqa: E402
import gazebo_model_levels as gml  # noqa: E402

DAE = """<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit meter="0.01" name="centimeter"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="g"><mesh>
    <source id="p"><float_array id="pa" count="6">0 0 0 10 20 30</float_array></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="s"><node id="n">
    <matrix>1 0 0 100 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#g"/>
  </node></visual_scene></library_visual_scenes>
</COLLADA>
"""


def box_points(x0, y0, z0, x1, y1, z1, n=6):
    g = np.linspace(0, 1, n)
    return np.array([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * b, z0 + (z1 - z0) * c) for a in g for b in g for c in g])


class TestAssets(unittest.TestCase):
    def test_dae_points_apply_node_matrix_and_unit(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.dae")
            open(path, "w").write(DAE)
            np.testing.assert_allclose(ga.dae_points(path), [[1.0, 0.0, 0.0], [1.1, 0.2, 0.3]])

    def test_install_keeps_the_model_and_rewrites_file_uris(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src", "chair")
            os.makedirs(src)
            open(os.path.join(src, "model.sdf"), "w").write("<uri>file://models/chair/meshes/c.dae</uri>")
            dst = ga.install(src, os.path.join(d, "out"))
            self.assertEqual(open(os.path.join(dst, "model.sdf")).read(), "<uri>model://chair/meshes/c.dae</uri>")

    def test_back_sides_of_a_chair_and_an_l_sofa(self):
        chair = np.concatenate([box_points(0, 0, 0, 0.5, 0.5, 0.45), box_points(0.4, 0, 0, 0.5, 0.5, 0.9)])
        self.assertEqual(ga.back_sides(chair), ["x+"])
        sofa = np.concatenate([box_points(0, 1.6, 0, 2.4, 2.4, 0.9), box_points(0, 0, 0, 0.8, 2.4, 0.9)])
        self.assertEqual(sorted(ga.back_sides(sofa)), ["x-", "y+"])     # outer corner at (x-, y+)


class TestFurnisher(unittest.TestCase):
    def setUp(self):
        self.cat = {"desk": {"box": [-0.3, -0.6, 0, 0.3, 0.6, 0.75], "backs": [], "cls": "desk"},
                    "chair": {"box": [-0.22, -0.22, 0, 0.22, 0.22, 0.9], "backs": ["x+"], "cls": "chair"}}

    def test_wall_placement_stays_in_the_room_and_out_of_the_door_zone(self):
        f = gml.Furnisher(self.cat, 4.0, 3.0, [(1.4, 0.0, 2.6, 1.1)])      # a door zone on the south wall
        for _ in range(4):
            f.wall("desk", walls=["south"])
        self.assertGreaterEqual(len(f.items), 2)
        for it in f.items:
            r = it["rect"]
            self.assertTrue(r[0] >= 0.02 - 1e-9 and r[2] <= 4.0 - 0.02 + 1e-9 and r[1] >= 0.02 - 1e-9)
            self.assertTrue(r[2] <= 1.4 or r[0] >= 2.6, r)                  # not in front of the door
            self.assertAlmostEqual(r[3] - r[1], 0.6, places=6)               # long side along the wall

    def test_chair_in_front_of_a_desk_faces_it(self):
        f = gml.Furnisher(self.cat, 4.0, 3.0, [])
        desk = f.wall("desk", walls=["north"])
        chair = f.in_front(desk, "chair")
        self.assertIsNotNone(chair)
        self.assertLess(chair["rect"][3], desk["rect"][1])                  # below the desk on the room side
        back = (round(math.cos(chair["yaw"])), round(math.sin(chair["yaw"])))
        self.assertEqual(back, (0, -1))                                     # its back (x+) points into the room


if __name__ == "__main__":
    unittest.main()
