"""Tests of the simulated town that need no simulator: the true ground, its gaps, and the readings of a robot.

  python scripts/benchmark/tests/test_carla_world.py
"""

from __future__ import annotations

import os
import sys
import traceback
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
try:
    import carla_world as cw
except ImportError as e:
    print(f"SKIPPED, the Python package of CARLA is missing: {e}")
    sys.exit(0)

SHAPE = (30, 40)


def _hits(*things):
    """Rays that hit things, each as rows, columns, heights [m] and class."""
    out = []
    for rows, cols, heights, kind in things:
        for h in heights:
            i, j = np.meshgrid(rows, cols, indexing="ij")
            out.append((((i * SHAPE[1] + j).ravel().astype(np.int64) << 14 | int(round((h + 100) / cw.LAYER))) << 4) | kind)
    return np.unique(np.concatenate(out))


def test_the_ground_of_a_column_and_what_stands_on_it():
    floor, left, right = 0.3, (range(30), range(30)), (range(30), range(35, 40))
    t = cw.columns(_hits((*left, [floor], 1), (*right, [floor], 1), (range(20), range(30, 35), [floor], 1), (range(25, 30), range(30, 35), [floor], 1),
                         ([5], range(40), [0.0], 0),                                       # rays that slipped below the sidewalk
                         ([10], [10], [0.6, 1.2], 11), ([10], [20], [2.6], 6),             # a thing, and a branch above the robot
                         (range(14, 17), range(10, 13), [0.35, 0.4], 11),                  # a grate
                         (range(20, 25), range(30, 35), [0.9], 1),                         # a platform hides the floor below it
                         (range(30), range(5), [0.1], 0)), SHAPE)                          # a road below the edge of the sidewalk
    assert np.allclose(t["ground"][5], floor) and (t["kind"][5] == 1).all() and not t["block"][5].any()
    assert t["block"][10, 10] and not t["block"][10, 20] and not t["hangs"].any()
    assert t["block"][20, 30] and t["block"][24, 34] and not t["block"][22, 32] and not t["block"][19, 30]
    assert (t["kind"][15, 10:13] == cw.PAVED).all() and not t["block"][14:17].any()
    t["kind"][14:17, 10:13] = 1
    assert (t["kind"] == 1).all()                                                          # the highest ground within half a meter counts


def test_rays_that_slip_below_the_town_do_not_count():
    walk, bed = (range(30), range(20), [0.2], 1), 7
    sparse = (range(30), range(20, 40), [0.2], 1)
    t = cw.columns(_hits(walk, sparse, (range(5, 25), range(22, 38, 2), [-1.8], bed)), SHAPE)              # half of the columns, below a tile
    assert np.allclose(t["ground"], 0.2) and (t["kind"] == 1).all() and not t["block"].any()
    hits = _hits(walk, (range(30), range(22, 40), [0.2], 1), (range(30), [20], [-1.8], bed), (range(30), [21], [-0.6, 1.0], 2))
    t = cw.columns(hits, SHAPE)                                                            # a seam, and a wall with a hole below it
    assert (t["kind"][:, 20] == 255).all() and (t["kind"][:, 21] == 2).all() and (t["ground"][:, 21] == 1.0).all()
    assert (t["kind"][:, [19, 22]] == 1).all() and not t["block"][:, 19].any()


def test_the_level_of_the_street_tells_a_bridge_from_the_ground_below_it():
    deck = (range(10, 20), range(40), [6.0], 0)
    t = cw.columns(_hits((range(30), range(40), [0.2], 1), deck), SHAPE)
    assert np.allclose(t["ground"], 0.2) and not t["block"].any()
    t = cw.columns(_hits((range(30), range(40), [0.2], 1), deck, (range(20, 30), range(40), [6.0], 0)), SHAPE, np.full(SHAPE, 6.0))
    assert np.allclose(t["ground"][12:], 6.0) and (t["kind"][:9] == 1).all()


def test_a_bridge_and_what_goes_on_from_it_is_left_out():
    line = lambda *at: np.concatenate([np.linspace(a, b, 31) for a, b in zip(at, at[1:])])           # noqa: E731
    street, deck = line((0, 0, 0), (60, 0, 0)), line((30, -30, 6), (30, 30, 6))
    assert cw.bridges(np.r_[street, deck]).tolist() == [False] * 31 + [True] * 31
    assert not cw.bridges(np.r_[street, deck - [0, 0, 5]]).any()                           # one meter is no bridge
    assert not cw.bridges(np.r_[street, deck, line((30, 30, 6), (60, 30, 0), (60, 0, 0))]).any()     # it comes down to the street


def test_water_is_flat_and_no_ground():
    t = cw.columns(_hits((range(30), range(20), [0.0], 1), (range(30), range(20, 30), [-0.1], cw.WATER), (range(30), range(30, 40), [0.0], cw.HAZARD)), SHAPE)
    assert (t["kind"][:, 20:30] == cw.WATER).all() and (t["kind"][:, 30:] == cw.PAVED).all() and not t["block"].any()


def test_a_doorstep_is_paved_and_a_stair_is_an_obstacle():
    house = cw.NAMES.index("building")
    t = cw.columns(_hits((range(30), range(20), [0.0], 1), (range(10), range(20, 40), [0.05], house), (range(10, 30), range(20, 40), [0.2], house)), SHAPE)
    assert (t["kind"][:10, 20:] == cw.PAVED).all() and not t["block"][:10].any()
    assert (t["kind"][10:, 20:] == house).all() and t["block"][10:, 20:].all() and not t["block"][:, :20].any()
    t = cw.columns(_hits((range(30), range(20), [0.0], 0), (range(30), range(20, 40), [0.15], 1), ([5], range(20, 25), [0.15], cw.HAZARD)), SHAPE)
    assert not t["block"].any()                                                            # a flat thing next to a curb
    hits = _hits((range(30), range(20), [0.0], 0), (range(30), range(23, 40), [0.15], 1), (range(30), range(20, 23), [0.15], cw.HAZARD))
    t = cw.columns(hits, SHAPE)                                                            # the same without the sidewalk below it
    assert (t["kind"][:, 20:23] == cw.PAVED).all() and not t["block"].any()


def test_a_low_wall_is_an_obstacle_even_if_it_is_tagged_as_ground():
    rise = np.arange(0.2, 0.7, cw.LAYER)
    t = cw.columns(_hits((range(30), range(40), [0.2], 1), (range(30), [20], rise, cw.PAVED), (range(0, 30, 2), [20], [-0.1], cw.PAVED),
                         (range(30), [30], [0.45], cw.PAVED)), SHAPE)                      # half of the wall goes on below the sidewalk
    assert t["block"][:, 20].all() and t["block"].sum() == 30                              # a rise of a quarter of a meter is none


def test_twigs_that_hang_over_a_sidewalk_give_way():
    leaf, thing = cw.NAMES.index("vegetation"), cw.HAZARD
    t = cw.columns(_hits((range(30), range(40), [0.0], 1), ([5], [5], [0.6, 1.5], leaf), ([5], [10], [0.2, 1.5], leaf), ([5], [15], [0.6], thing),
                         ([5], [20], [1.9], thing), ([5], [25], [2.1], thing)), SHAPE)
    assert t["block"][5, [5, 10, 15, 20, 25]].tolist() == [False, True, True, False, False]
    assert t["hangs"][5, [5, 10, 15, 20, 25]].tolist() == [True, False, False, True, False] and t["hangs"].sum() == 2


def test_what_is_above_a_robot_is_no_obstacle_even_if_no_ray_has_hit_the_ground():
    leaf, wall, holes = cw.NAMES.index("vegetation"), cw.NAMES.index("building"), [10, 20, 30]
    ground = ([r for r in range(30) if r != 5], range(40), [0.0], 1), ([5], [c for c in range(40) if c not in holes], [0.0], 1)
    t = cw.columns(_hits(*ground, ([5], [10], [2.5, 4.0], leaf), ([5], [20], [0.6, 1.2], leaf), ([5], [30], [0.6, 3.0], wall)), SHAPE)
    assert t["kind"][5, holes].tolist() == [255, 255, wall]                                # a crown, a twig and a wall
    assert t["block"][5, 30] and t["block"].sum() == 1 and t["hangs"][5, 20] and t["hangs"].sum() == 1
    m = cw.mend(t)
    assert m["kind"][5, holes].tolist() == [1, 1, wall] and m["block"].sum() == 1 and m["hangs"][5, 20] and m["hangs"].sum() == 1


def test_columns_without_a_hit_are_unseen_until_they_are_mended():
    t = dict(cw.columns(_hits((range(30), range(20), [0.0], 1)), SHAPE), x0=0.0, y0=0.0)
    assert (t["kind"][:, 20:] == 255).all() and np.isnan(t["ground"][:, 20:]).all()
    m = cw.mend(t)
    assert (m["kind"][:, 20:22] == 1).all() and (m["kind"][:, 22:] == 255).all()


def test_gaps_are_where_a_robot_can_go():
    side = cw.SIDE
    hits = _hits((range(30), range(20), [0.0], 0), (range(0, 12), [19], [0.5, 1.0], 2), (range(18, 30), [19], [0.5, 1.0], 2))
    t = dict(cw.columns(hits, SHAPE), x0=0.0, y0=0.0)                                      # a wall with a door, and nothing seen behind it
    street, far = np.array([[1.0, 3.0, 0.0]]), np.array([[-50.0, -50.0, 0.0]])
    g = cw.gaps(t, street, far)
    assert len(g) and (g[:, 0] > 19 * side - 0.5).all() and (g[:, 1] > 12 * side).all() and (g[:, 1] < 18 * side).all(), g
    assert not len(cw.gaps(t, street, g)) and not len(cw.gaps(t, np.array([[7.0, 3.0, 0.0]]), far))


def test_a_new_sweep_starts_above_the_ground():
    seen = [c for c in range(40) if not 25 <= c < 32]                                      # a shadow on the sidewalk
    hits = _hits((range(30), seen, [0.4], 1), ([15], [28], [-1.2], 0))                      # and one ray that slipped through it
    t = dict(cw.columns(hits, SHAPE), x0=0.0, y0=0.0)
    g = cw.gaps(t, np.array([[1.0, 3.0, 0.0]]), np.array([[-50.0, -50.0, 0.0]]))
    assert len(g) and np.allclose(g[:, 2], 0.4), g


def test_the_rings_count_from_the_top():
    ring = np.array([0, 7, 32, 60])
    up = np.radians(cw.TOP - ring * (cw.TOP - cw.BOTTOM) / (cw.RINGS - 1))
    p = np.zeros(4, np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("thing", "<u4"), ("tag", "<u4")]))
    p["x"], p["z"], p["tag"] = 9 * np.cos(up), 9 * np.sin(up), 2
    photo = SimpleNamespace(raw_data=bytes(cw.HEIGHT * cw.WIDTH * 4), height=cw.HEIGHT, width=cw.WIDTH)
    seen = cw.view(3.0, 4.0, 0.0, 0.0, dict(lidar=SimpleNamespace(raw_data=p.tobytes()), photo=photo), seed=1)
    assert seen["ring"].tolist() == ring.tolist() and (seen["label"] == 1).all() and np.abs(np.linalg.norm(seen["xyz"] - seen["origin"], axis=1) - 9).max() < 0.1


def test_broken_reflections_are_noticed():
    photo = np.full((50, 100, 3), 120, np.uint8)
    photo[:5] = (10, 90, 200)                                                              # a blue car
    assert not cw.glows(photo)
    photo[10, :20] = (10, 250, 30)                                                         # a green edge
    assert cw.glows(photo)


def _main() -> int:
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
