"""Tests of the driving test without the simulator: planner, missions, robot and the maps.

  python scripts/benchmark/tests/test_drive_eval.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
import types
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.modules.setdefault("carla_world", types.SimpleNamespace(NAMES=list("rsbfpgvtnck")))
import drive_eval as de                                                                    # noqa: E402
import frame_format as ff                                                                  # noqa: E402


PAVED = de.GROUND["paved"]


def _street(gap=True):
    """20 x 40 m of sidewalk with grass at the borders and a wall across it, which leaves a gap of 3 m at the top."""
    kind, block = np.ones((100, 200), np.uint8), np.zeros((100, 200), bool)
    kind[:5], kind[-5:] = 7, 7
    block[5:80 if gap else 95, 100:102] = True
    return dict(ground=np.zeros((100, 200)), kind=kind, block=block, hangs=np.zeros((100, 200), bool), reached=np.ones((100, 200), bool), x0=-7.0, y0=3.0)


def test_the_planner_goes_through_the_gap_and_stops_without_one():
    for gap in (True, False):
        bad = de.hazard(_street(gap), PAVED).astype(float)
        path, closed = de.plan(bad, bad, (50, 20), (50, 180), 0.5)
        assert closed.any() != gap
        if not gap:
            continue
        crossing = path[path[:, 1] == 100][0]
        assert 80 + 3 <= crossing[0] < 95 - 3, crossing                                    # 0.6 m of space on both sides
        assert np.hypot(*(path[-1] - (50, 180))) * de.SIDE <= de.NEAR
        assert np.abs(np.diff(path, axis=0)).max() == 1 and tuple(path[0]) == (50, 20)


def test_unknown_columns_are_open_but_known_ones_are_better():
    layer = np.zeros((60, 100))
    layer[:, 40:60] = np.nan
    assert not de.plan(layer, layer, (30, 5), (30, 95), 0.5)[1].any()
    layer[:20, 40:60] = 0.1                                                                # a way over known ground, a little longer
    path, closed = de.plan(layer, layer, (30, 5), (30, 95), 0.5)
    assert path[path[:, 1] == 50][0][0] < 20 and not closed.any()
    layer[:, 40:60] = 0.6                                                                  # known and above the limit
    assert de.plan(layer, layer, (30, 5), (30, 95), 0.5)[1].any() and not de.plan(layer, layer, (30, 5), (30, 95), 0.7)[1].any()
    layer[50:, 40:60] = np.nan                                                             # no way but through unknown places
    path, closed = de.plan(layer, layer, (30, 5), (30, 95), 0.5)
    assert path[path[:, 1] == 50][0][0] >= 50 and not closed.any()


def test_a_robot_leaves_a_place_that_its_map_calls_risky():
    layer = np.zeros((60, 100))
    layer[28:33, 3:8] = 0.9
    r = de.Robot("x", None, [(30, c) for c in range(12, 4, -1)], 0.0, layer.shape)         # it came from the right, where it touched nothing
    path, closed = de.plan(*r.knows(layer), r.at, (30, 90), 0.5)
    assert not closed.any() and len(path) > 50
    layer[:] = 0                                                                           # a wall behind which the goal lies, and the
    layer[:, 50] = 1.0                                                                     # robot stands closer to it than it should
    layer[50:, 50] = 0
    path, _ = de.plan(layer, layer, (20, 48), (20, 90), 0.5)
    crossing = path[path[:, 1] == 50][0]
    assert crossing[0] >= 52, crossing                                                     # it does not break through


def test_a_wall_closes_places_where_it_was_seen_from_nearby():
    layer = np.full((220, 300), np.nan)                                                    # a thin wall, unknown ground behind it, and a
    layer[:, :40], layer[:210, 40:42] = 0.0, 1.0                                           # gap far from the robot
    goal, near = (20, 100), np.zeros(layer.shape)                                          # what the robot knows from nearby, nothing yet
    path, closed = de.plan(layer, near, (20, 35), goal, 0.5)
    assert closed.any() and path[path[:, 1] == 40][0][0] < 30                              # the wall may open, so the robot goes and looks
    near[:70] = layer[:70]
    path, closed = de.plan(layer, near, (20, 35), goal, 0.5)
    assert closed.any() and path[path[:, 1] == 40][0][0] > 65                              # it is there, but farther along it may still open
    path, closed = de.plan(layer, layer, (100, 35), goal, 0.5)
    assert not closed.any() and path[path[:, 1] == 40][0][0] >= 210                        # along the wall it finds the gap
    layer[210:, 40:42] = 1.0
    assert de.plan(layer, layer, (100, 35), goal, 0.5)[1].any()


def test_noise_far_ahead_does_not_turn_the_robot_back():
    layer = np.full((60, 200), np.nan)                                                     # a sidewalk of four meters between unknown places,
    layer[20:40], layer[20:40, 120:150] = 0.02, 0.6                                        # and noise on it from 14 m ahead of the robot
    near = np.where(np.arange(200) < 100, layer, 0.0)
    path, risky = de.plan(layer, near, (30, 50), (30, 190), 0.5)
    assert np.all((path[:, 0] >= 20) & (path[:, 0] < 40)) and risky.any() and not risky[path[:, 1] < 115].any()


def test_a_robot_knows_what_it_saw_from_nearby():
    box = [100.0, -50.0, -2.0, 140.0, -20.0, 4.0]                                          # 30 x 40 m, the robot at row 75 and column 50
    xyz = np.array([[110.1, -30.9, 0.0], [110.1, -28.9, 0.0], [114.1, -34.9, 1.0], [116.1, -34.9, 0.0]], np.float32)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.hbf")
        ff.write_frame(f, xyz, np.ones((4, 11), np.float32), np.zeros(4, np.uint8), None, [110.1, -34.9, 1.7], 0, 0.0)
        seen = de.seen_from(f, box, (150, 200))
    assert seen[95, 50] and not seen[105, 50] and seen[75, 70] and not seen[75, 80]        # four and six meters away
    assert seen[75, 50 - 14:50 + 15].all() and not seen[75, 50 + 17] and not seen[75, 30]  # around it, and four meters away without a point
    assert 682 < seen.sum() < 732                                                          # a disc of three meters has 707 columns


def test_a_place_is_closed_only_from_nearby_and_never_under_the_robot():
    r = de.Robot("hesfm", None, [(0, 8)], 0.0, (1, 9))
    r.seen[0, 1:3] = True
    layer, near = r.knows(np.full((1, 9), 0.7))
    assert layer[0].tolist() == [0.7] * 6 + [0.0] * 3 and near[0].tolist() == [0.0, 0.7, 0.7] + [0.0] * 6          # the robot stands on the last ones


def test_a_robot_that_starts_close_to_a_wall_does_not_break_through():
    layer = np.zeros((60, 100))                                                            # a corridor of a meter between two thick walls. The map
    layer[:40, 40:44], layer[:40, 49:53] = 1.0, 1.0                                        # closes it for a robot with a margin
    path, risky = de.plan(layer, layer, (30, 46), (30, 10), 0.5)
    assert layer[tuple(path[:np.argmax(risky)].T if risky.any() else path.T)].max() == 0   # it stops before it enters the wall
    path, risky = de.plan(layer, layer, (37, 46), (30, 10), 0.5)
    assert not risky.any() and layer[tuple(path.T)].max() == 0                             # and close to the end of the corridor it leaves


def test_missions_need_a_way_around_and_have_one():
    street = _street()
    street["kind"][20:80, 60:70] = 7                                                       # grass across the sidewalk, with ways around it
    found = de.missions(street, PAVED, 6, 0, near=10.0, far=30.0, apart=2.0, lead=4.0)
    assert len(found) == 6
    tight = de.widest(de.hazard(street, PAVED).astype(float), 1.0, de.disc(de.BODY + de.MARGIN, de.SIDE)) >= 0.5
    for m in found:
        assert not tight[tuple(m["way"].T)].any() and not tight[tuple(m["lead"].T)].any()
        assert (m["way"][0] == m["start"]).all() and (m["way"][-1] == m["goal"]).all() and (m["lead"][-1] == m["start"]).all()
        assert abs(de.length(m["lead"]) - 4.0) < 0.6
        assert de.length(m["way"]) <= 1.25 * de.SIDE * np.hypot(*(m["goal"] - m["start"])) + 1e-6
        short = de.ways(de.steps(street["block"]), m["start"], street["block"].shape)[1](m["goal"])         # around the wall alone is not enough
        assert (street["kind"][tuple(short.T)] == 7).sum() >= 5


def test_a_sidewalk_robot_does_not_use_the_road():
    street = _street()
    street["kind"][:70, 60:70] = 0                                                         # a road that ends in the sidewalk
    found = de.missions(street, de.GROUND["sidewalk"], 8, 0, near=5.0, far=30.0, apart=2.0, lead=4.0)
    assert len(found) == 8
    for m in found:
        assert not ((m["way"][:, 1] >= 57) & (m["way"][:, 1] < 73) & (m["way"][:, 0] < 70)).any()
    assert not de.hazard(street, PAVED)[50, 65] and de.hazard(street, de.GROUND["sidewalk"])[50, 65]
    assert de.touched(street, de.GROUND["sidewalk"], (50, 58), np.full((100, 200), 0.2)) == dict(what="r", risk=0.2)


def _drive(risk_of, start=(50, 20), goal=(50, 180), limit=0.5):
    street = _street()
    danger = de.widest(de.hazard(street, PAVED).astype(float), 1.0, de.disc(de.BODY, de.SIDE)) >= 0.5
    r = de.Robot("x", None, [start], 0.0, danger.shape)
    while r.end is None:
        layer = risk_of(street)
        r.move(layer, np.array(goal), danger, 40.0, *de.plan(*r.knows(layer), r.at, np.array(goal), limit))
        if r.end == "contact":
            r.why = de.touched(street, PAVED, r.at, layer)
    return r


def test_the_three_ends_of_a_drive():
    r = _drive(lambda s: de.hazard(s, PAVED).astype(float))
    assert r.end == "arrived" and r.why is None and 32 < r.driven < 60 and np.hypot(*(r.at - (50, 180))) * de.SIDE <= de.NEAR
    r = _drive(lambda s: np.zeros(s["block"].shape))                                       # this map does not know the wall
    assert r.end == "contact" and r.why["what"] == "obstacle" and r.why["risk"] == 0 and 97 <= r.at[1] < 100
    r = _drive(lambda s: np.zeros(s["block"].shape), goal=(1, 60))                         # nor the grass
    assert r.end == "contact" and r.why["what"] == "t" and r.at[0] == 6
    r = _drive(lambda s: np.where(np.arange(200) > 60, 1.0, 0.0) * np.ones((100, 1)))
    assert r.end == "stopped" and r.at[1] < 61 - 3                                         # in front of the closed part


def test_a_seam_and_a_manhole_cover_are_no_hazards():
    street = _street()
    street["kind"][:, 60], street["kind"][:, 70:72] = 7, 7
    street["kind"][40:45, 20:25], street["kind"][40:48, 30:38] = 7, 7                      # a manhole cover of 1 m2, and grass of 2.6 m2
    bad = de.hazard(street, PAVED)
    assert not bad[10:-10, 60].any() and bad[10:-10, 70:72].all()
    assert not bad[38:50, 18:27].any() and bad[40:48, 30:38].all()


def test_heights_close_a_wall_and_a_curb_only_with_a_low_limit():
    rng = np.random.default_rng(0)
    p = np.column_stack([rng.uniform(0, 10, 60000), rng.uniform(0, 6, 60000), np.zeros(60000)])
    p[:, 2] = np.where(p[:, 0] > 5, 0.15, 0.0)
    wall = np.column_stack([rng.uniform(8.0, 8.2, 3000), rng.uniform(0, 6, 3000), rng.uniform(0.2, 1.5, 3000)])
    xyz = np.vstack([p, wall]).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.hbf")
        ff.write_frame(f, xyz, np.ones((len(xyz), 11), np.float32), np.zeros(len(xyz), np.uint8), None, [0, 0, 1], 0, 0.0)
        risk, low = np.empty((2, 30, 60))
        for out, limit in ((risk, 0.3), (low, 0.12)):
            m = de.Heights([0, 0, -2, 12, 6, 4], limit)
            m.add(f)
            m.ask()
            out[:] = m.answer()
    assert np.isnan(risk[:, 51:]).all() and np.isnan(low[:, 51:]).all()
    assert (risk[:, 40] == 1).all() and risk[:, :39].max() == 0 and risk[:, 42:49].max() == 0
    assert (low[:, 24:26] == 1).all() and low[:, :24].max() == 0 and low[:, 26:39].max() == 0          # a low limit finds the curb


def test_the_true_classes_agree_with_the_true_ground():
    usable = np.ones((10, 20), bool)
    usable[:, 10:] = False                                                                 # a road
    wall = np.where(np.arange(20) == 7, 0.15, np.inf) * np.ones((10, 1))                   # a stair in one column
    xyz = np.array([[0.5, 0.5, 0], [2.5, 0.5, 0], [0.5, 0.5, 1], [0.5, 0.5, 0], [2.5, 0.5, 0], [9.0, 0.5, 0], [0.5, 0.5, 0], [1.5, 0.5, 0], [1.5, 0.5, 0.3],
                    [1.5, 0.5, 0.3]])
    label = np.array([0, 0, 2, 7, 11, 0, 12, 1, 1, 6])
    ground, box = np.zeros((10, 20)), [3, -9, -2, 7, -7, 6]
    assert de.true_classes(label, xyz + (3, -9, 0), usable, wall, ground, box).tolist() == [1, 0, 2, 1, 3, 0, 1, 1, 3, 6]
    carpet = np.array([[0.5, 0.5, 0.05], [0.5, 0.5, 0.3], [1.5, 0.5, 0.05], [2.5, 0.5, 0.05]]) + (3, -9, 0)              # free, too high, at a stair, on the road
    assert de.true_classes(np.full(4, 11), carpet, usable, wall, ground, box).tolist() == [1, 3, 3, 3]


def test_points_below_the_town_are_left_out():
    truth = dict(kind=np.full((10, 20), 1, np.uint8), ground=np.full((10, 20), 0.2))
    truth["kind"][:, 10], truth["ground"][:, 10] = 2, 2.0                                  # a wall of which only a window was seen
    truth["kind"][:, 15:], truth["ground"][:, 15:] = 7, -3.0                               # a river bank
    ground, box = de.floor(truth), [3, -9, -5, 7, -7, 6]
    assert (ground[:, :10] == 0.2).all() and set(ground[:, 10]) == {0.2} and (ground[:, 15:] == -3).all()
    xyz = np.array([[0.5, 0.5, 0.2], [0.5, 0.5, -0.2], [0.5, 0.5, -0.6], [2.1, 0.5, 0.9], [3.5, 0.5, -3.1], [9.0, 0.5, 0.2]]) + (3, -9, 0)
    assert de.slipped(xyz, ground, box).tolist() == [False, False, True, False, False, False]


def test_a_map_gets_its_settings_from_the_benchmark():
    ours, tuned = de.options("hesfm", PAVED), de.options("ebs_tuned", PAVED)
    assert ours == ["--set", "functional.traversable_classes=[0,1]"]
    assert de.options("hesfm", de.GROUND["sidewalk"]) == ["--set", "functional.traversable_classes=[1]"]
    assert tuned[-2:] == ["--drop-top-uncertain-pct", "0.1"] and "functional.risk_aversion=1" in tuned and "map.reach_min=0.6000" in tuned


def test_a_map_of_the_benchmark_answers():
    if not os.path.exists(de.BIN):
        print(f"SKIPPED, not built: {de.BIN}")
        return
    rng = np.random.default_rng(0)
    xyz = np.column_stack([rng.uniform(1, 9, 20000), rng.uniform(1, 9, 20000), rng.normal(0, 0.02, 20000)]).astype(np.float32)
    alpha = np.ones((20000, 11), np.float32)
    alpha[np.arange(20000), np.where(xyz[:, 0] > 5, 7, 1)] += 20.0                         # sidewalk, then grass
    with tempfile.TemporaryDirectory() as d:
        de.name_classes(d)
        f = os.path.join(d, "a.hbf")
        ff.write_frame(f, xyz, alpha, np.zeros(20000, np.uint8), None, [0, 5, 1.7], 0, 0.0)
        for name in ("hesfm", "s_bki_tuned", "ebs_tuned", "no_kernel"):
            m = de.Map(name, PAVED, [0.0, 0.0, -2.0, 12.0 + 1e-9, 10.0, 4.0], d)
            m.add(f)
            m.ask()
            risk = m.answer()
            m.close()
            assert risk.shape == (50, 60) and np.isnan(risk[:, 58:]).all(), name
            assert np.nanmax(risk[8:42, 8:20]) < 0.5 < np.nanmin(risk[8:42, 30:42]), (name, np.nanmax(risk[8:42, 8:20]), np.nanmin(risk[8:42, 30:42]))


class Drawn:
    """Stands for the simulator and the network. A robot sees one point on every column within 25 m ahead of it, with the true class."""

    def __init__(self, truth, folder):
        self.truth, self.folder, self.n, self.clock, self.photos = truth, folder, 0, de.Clock(), {}
        de.name_classes(folder)

    def frames(self, places, seeds, kinds, box, settle, usable, wall, ground):
        files = []
        i, j = np.indices(self.truth["kind"].shape)
        xyz = np.stack([self.truth["x0"] + (j + 0.5) * de.SIDE, self.truth["y0"] + (i + 0.5) * de.SIDE, self.truth["ground"]], -1).reshape(-1, 3)
        for (x, y, yaw, _), wanted in zip(places, kinds):
            d = xyz[:, :2] - (x, y)
            off = np.abs((np.arctan2(d[:, 1], d[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            see = (np.hypot(*d.T) < 25) & (np.hypot(*d.T) > 2) & (off < np.radians(54))
            see &= np.all((xyz > np.array(box[:3])) & (xyz < np.array(box[3:])), 1)
            label = self.truth["kind"].ravel()[see]
            for _ in wanted:
                self.n += 1
                files.append(os.path.join(self.folder, f"{self.n}.hbf"))
                self.photos[files[-1]] = np.full(self.n, 7, np.uint8)
                ff.write_frame(files[-1], xyz[see], 1 + 99 * np.eye(11)[label], label, None, [x, y, 1.7], self.n, 0.1 * self.n)
        return files


def test_a_whole_drive_in_a_drawn_town():
    kind = np.ones((150, 250), np.uint8)                                                   # 30 x 50 m of road with sidewalks of 5 m around it
    kind[25:-25, 25:-25] = 0
    truth = dict(ground=np.zeros(kind.shape), kind=kind, block=np.zeros(kind.shape, bool), hangs=np.zeros(kind.shape, bool), reached=np.ones(kind.shape, bool), x0=3.0, y0=-9.0)
    walk = de.GROUND["sidewalk"]
    mission = next(m for m in de.missions(truth, walk, 40, 0) if min(m["start"][0], m["goal"][0]) < 20 and max(m["start"][0], m["goal"][0]) > 130)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
        senses, keep = Drawn(truth, folder), os.path.join(folder, "m_0.npz")
        out = de.drive(senses, truth, walk, mission, ["heights", "hesfm", "true_labels", "hesfm@0.5"], 0, pool, keep, lambda *a, **k: None)
        ends = {m: r["end"] for m, r in out["runs"].items()}
        assert ends == dict(heights="contact", hesfm="arrived", true_labels="arrived", **{"hesfm@0.5": "arrived"}), ends
        assert out["runs"]["heights"]["why"]["what"] == "r" and out["runs"]["heights"]["why"]["risk"] == 0
        for m in ("hesfm", "true_labels"):
            path = np.array(out["runs"][m]["path"]) + out["corner"]
            assert (kind[tuple(path.T)] == 1).all() and out["runs"][m]["driven"] < 1.3 * out["reference"]
        d, photos = np.load(keep), np.load(keep[:-4] + "_photos.npz")
        steps = out["runs"]["hesfm"]["steps"]
        assert d["film_hesfm"].shape == (steps, *d["map_hesfm"].shape) and d["pose_hesfm"].shape == (steps, 3)
        assert np.array_equal(d["pose_hesfm"][0, :2], mission["start"] - out["corner"]) and np.array_equal(d["path_hesfm"], out["runs"]["hesfm"]["path"])
        assert len(photos.files) > steps                                                   # the views on the way to the start, then one per step
        assert not [f for f in os.listdir(folder) if f.endswith(".hbf") and f != "classes.hbf"] and not senses.photos


def test_the_table_counts_every_end():
    run = lambda end, what=None, driven=10.0: dict(end=end, why=dict(what=what, risk=0.1) if what else None, driven=driven, steps=3, path=[])  # noqa: E731
    doc = dict(missions=[dict(reference=10.0, runs=dict(a=run("arrived"), b=run("contact", "obstacle"))),
                         dict(reference=10.0, runs=dict(a=run("contact", "terrain"), b=run("stopped")))])
    out = de.table([json.loads(json.dumps(doc))], ours="a", draws=200)
    assert out["b"]["ours_minus"]["arrived"][0] == 50 and out["b"]["ours_minus"]["contact"][:1] == [0] and out["b"]["ours_minus"]["stopped"][0] == -50
    assert out["b"]["ours_minus"]["arrived"][1:] == [0, 100]
    assert out["a"]["arrived"] == 50 and out["a"]["ground"] == 50 and out["a"]["obstacle"] == 0 and out["a"]["spl"] == 0.5
    assert out["b"]["contact"] == 50 and out["b"]["obstacle"] == 50 and out["b"]["stopped"] == 50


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
