"""Unit tests for benchmark.kitti360_lidar and datasets.kitti360_urban11
(pytest-style, plain-python runnable; no dataset on disk required).

    ~/.venvs/edl-train/bin/python scripts/benchmark/tests/test_kitti360_lidar.py
    pytest scripts/benchmark/tests
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import kitti360_lidar as kl  # noqa: E402
from datasets import kitti360_urban11 as k11  # noqa: E402

# The real sequence-0010 calibration, so the tests exercise the shipped numbers.
PERSPECTIVE = """calib_time: 17-Feb-2016 14:23:48
S_rect_00: 1408.000000 376.000000
R_rect_00: 0.999974 -0.007141 -0.000089 0.007141 0.999969 -0.003247 0.000112 0.003247 0.999995
P_rect_00: 552.554261 0.000000 682.049453 0.000000 0.000000 552.554261 238.769549 0.000000 0.000000 0.000000 1.000000 0.000000
"""
CAM_TO_VELO = ("0.04307104361 -0.08829286498 0.995162929 0.8043914418 "
               "-0.999004371 0.007784614041 0.04392796942 0.2993489574 "
               "-0.01162548558 -0.9960641394 -0.08786966659 -0.1770225824\n")
CAM_TO_POSE = ("image_00: 0.0371783278 -0.0986182135 0.9944306009 1.5752681039 "
               "0.9992675562 -0.0053553387 -0.0378902567 0.0043914093 "
               "0.0090621821 0.9951109327 0.0983468786 -0.6500000000\n")


# --- label mapping -----------------------------------------------------------

def test_label_map_targets():
    assert k11.URBAN11_NAMES[5] == "sign/light"
    assert k11.NUM_URBAN11_CLASSES == 11
    ids = np.array([7, 8, 11, 13, 17, 19, 20, 21, 22, 24, 26, 27], dtype=np.int64)
    got = k11.semantic_to_urban11(ids)
    assert got.tolist() == [0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10], got
    # 19 (traffic light) and 20 (traffic sign) are the only merge.
    pairs = [(a, b) for a in k11.ID2URBAN11 for b in k11.ID2URBAN11
             if a < b and k11.ID2URBAN11[a] == k11.ID2URBAN11[b]]
    assert pairs == [(19, 20)], pairs


def test_label_map_ignores_everything_else():
    other = [i for i in range(256) if i not in k11.ID2URBAN11]
    got = k11.semantic_to_urban11(np.array(other, dtype=np.int64))
    assert (got == 255).all()
    assert 23 in other and 12 in other and 0 in other        # sky, wall, unlabeled


def test_folded_map_is_a_superset():
    for src, tgt in k11.ID2URBAN11.items():
        assert k11.ID2URBAN11_FOLDED[src] == tgt
    assert k11.ID2URBAN11_FOLDED[12] == 3                     # wall -> fence
    assert k11.ID2URBAN11_FOLDED[25] == 8                     # rider -> person
    assert 23 not in k11.ID2URBAN11_FOLDED                    # sky stays ignored
    assert set(k11.ID2URBAN11_FOLDED.values()) <= set(range(11))


def test_lut_and_histogram():
    lut = k11.build_lut("strict")
    assert lut.shape == (256,) and lut.dtype == np.uint8
    assert lut[7] == 0 and lut[23] == 255
    counts, n_ign = k11.class_histogram(np.array([0, 0, 10, 255, 255, 5]))
    assert counts[0] == 2 and counts[10] == 1 and counts[5] == 1 and n_ign == 2


def test_sequence_dirname():
    for s in ("10", "0010", "2013_05_28_drive_0010_sync"):
        assert k11.sequence_dirname(s) == "2013_05_28_drive_0010_sync"


# --- calibration loaders -----------------------------------------------------

def _write_calib(d: str) -> str:
    cal = os.path.join(d, "calibration")
    os.makedirs(cal)
    open(os.path.join(cal, "perspective.txt"), "w").write(PERSPECTIVE)
    open(os.path.join(cal, "calib_cam_to_velo.txt"), "w").write(CAM_TO_VELO)
    open(os.path.join(cal, "calib_cam_to_pose.txt"), "w").write(CAM_TO_POSE)
    return cal


def test_load_perspective():
    with tempfile.TemporaryDirectory() as d:
        cal = _write_calib(d)
        p = kl.load_perspective(os.path.join(cal, "perspective.txt"), 0)
    assert p["size"] == (1408, 376)
    assert p["P_rect"].shape == (3, 4) and abs(p["P_rect"][0, 0] - 552.554261) < 1e-9
    assert p["R_rect"].shape == (4, 4) and abs(p["R_rect"][3, 3] - 1.0) < 1e-12
    ang = np.degrees(np.arccos((np.trace(p["R_rect"][:3, :3]) - 1.0) / 2.0))
    assert 0.44 < ang < 0.46, ang          # R_rect_00 is a ~0.45 deg rotation


def test_load_rigid_files():
    with tempfile.TemporaryDirectory() as d:
        cal = _write_calib(d)
        T = kl.load_cam_to_velo(os.path.join(cal, "calib_cam_to_velo.txt"))
        c2p = kl.load_cam_to_pose(os.path.join(cal, "calib_cam_to_pose.txt"))
    for M in (T, c2p["image_00"]):
        assert M.shape == (4, 4)
        assert np.allclose(M[3], [0, 0, 0, 1])
        assert abs(np.linalg.det(M[:3, :3]) - 1.0) < 1e-6      # proper rotation


def test_load_indexed_poses_both_widths():
    with tempfile.TemporaryDirectory() as d:
        p12 = os.path.join(d, "poses.txt")
        p16 = os.path.join(d, "cam0_to_world.txt")
        open(p12, "w").write("1 " + " ".join(["1", "0", "0", "5",
                                              "0", "1", "0", "6",
                                              "0", "0", "1", "7"]) + "\n")
        open(p16, "w").write("9 1 0 0 5 0 1 0 6 0 0 1 7 0 0 0 1\n")
        a = kl.load_indexed_poses(p12)
        b = kl.load_indexed_poses(p16)
    assert list(a) == [1] and list(b) == [9]
    assert np.allclose(a[1], b[9])
    assert np.allclose(a[1][:3, 3], [5, 6, 7])


# --- geometry ----------------------------------------------------------------

def _calib(pose_rows=3) -> kl.SequenceCalib:
    P = np.array([[552.554261, 0.0, 682.049453, 0.0],
                  [0.0, 552.554261, 238.769549, 0.0],
                  [0.0, 0.0, 1.0, 0.0]])
    R = np.eye(4)
    T_cam0_velo = np.eye(4)
    # a Velodyne 0.3 m behind and 0.9 m above the camera, camera looking +z
    T_cam0_velo[:3, 3] = [0.0, -0.9, -0.3]
    T_velo_rect = R @ np.linalg.inv(T_cam0_velo)
    T_rect_world = {i: np.eye(4) for i in range(pose_rows)}
    for i in T_rect_world:
        T_rect_world[i][:3, 3] = [0.0, 0.0, 2.0 * i]        # drive forward in +z
    return kl.SequenceCalib(
        data_root="/nonexistent", seq="2013_05_28_drive_0010_sync", P_rect=P,
        R_rect=R, T_cam0_velo=T_cam0_velo, T_cam0_pose=np.eye(4),
        pose_source="cam0_to_world", T_rect_world=T_rect_world,
        T_velo_world={i: T @ T_velo_rect for i, T in T_rect_world.items()},
        img_w=1408, img_h=376)


def test_projection_centre_and_bounds():
    c = _calib()
    # a point straight ahead of the CAMERA, expressed in the Velodyne frame
    cam_pt = np.array([0.0, 0.0, 10.0])
    velo_pt = kl.transform_points(np.linalg.inv(c.T_velo_rect), cam_pt[None])
    uv, mask, depth = kl.project_points(velo_pt, c.P_rect, c.T_velo_rect,
                                        c.img_w, c.img_h)
    assert mask.tolist() == [True]
    assert np.allclose(uv[0], [682.049453, 238.769549], atol=1e-6)
    assert abs(depth[0] - 10.0) < 1e-9
    # behind the camera and far off-axis are both rejected
    behind = kl.transform_points(np.linalg.inv(c.T_velo_rect),
                                 np.array([[0.0, 0.0, -10.0]]))
    assert not kl.project_points(behind, c.P_rect, c.T_velo_rect,
                                 c.img_w, c.img_h)[1].any()
    side = kl.transform_points(np.linalg.inv(c.T_velo_rect),
                               np.array([[100.0, 0.0, 10.0]]))
    assert not kl.project_points(side, c.P_rect, c.T_velo_rect,
                                 c.img_w, c.img_h)[1].any()


def test_world_transform_composition_order():
    """The projection extrinsic is the RIGHT factor of T_velo_world.

    p_world = T_rect_world[i] @ (T_velo_rect @ p_velo).  Composing the inverse
    there passes every single-frame projection test and only breaks the
    agreement BETWEEN frames, which is what the mapping benchmark accumulates;
    that bug was in the first revision of kitti360_lidar.py and is what this
    test exists for (measured effect on real data: cross-frame label agreement
    84.5 % -> 28.7 %, kitti360_geometry_check.py on sequence 0010).
    """
    c = _calib()
    p_velo = np.array([[0.7, -0.2, 14.0]])
    for i in (0, 1, 2):
        want = kl.transform_points(c.T_rect_world[i],
                                   kl.transform_points(c.T_velo_rect, p_velo))
        got = kl.transform_points(c.T_velo_world[i], p_velo)
        assert np.allclose(got, want, atol=1e-12), (i, got, want)
    # the bench frame of the first index is the identity
    assert np.allclose(c.T_velo_bench(0, 0), np.eye(4), atol=1e-12)
    # a point fixed in the world lands on one bench coordinate from every frame
    world_pt = np.array([[1.0, -0.5, 12.0]])
    places = [kl.transform_points(
        c.T_velo_bench(i, 0),
        kl.transform_points(np.linalg.inv(c.T_velo_world[i]), world_pt))[0]
        for i in (0, 1, 2)]
    assert np.allclose(places[0], places[1], atol=1e-9)
    assert np.allclose(places[0], places[2], atol=1e-9)
    # and the inverted order really is a different, wrong transform
    bad = c.T_rect_world[1] @ np.linalg.inv(c.T_velo_rect)
    assert not np.allclose(bad, c.T_velo_world[1], atol=1e-6)


def test_nearest_per_pixel():
    u = np.array([5, 5, 7, 7, 7])
    v = np.array([2, 2, 2, 2, 3])
    depth = np.array([9.0, 3.0, 4.0, 1.0, 8.0])
    keep = kl.nearest_per_pixel(u, v, depth, img_w=10)
    assert keep.tolist() == [False, True, False, True, True]


def test_project_scan_range_gate_and_origin():
    c = _calib()
    pts = np.array([[0.0, 0.0, 0.5],      # dropped by min_range
                    [0.3, 0.9, 10.0],     # in front of the camera
                    [0.3, 0.9, 200.0]])   # dropped by max_range
    g = kl.project_scan(c, pts, 1, 0, min_range=2.0, max_range=100.0)
    assert g["n_range"] == 1
    assert g["mask"].tolist() == [False, True, False]
    assert np.allclose(g["origin"], c.T_velo_bench(1, 0)[:3, 3])
    assert g["xyz_world"].dtype == np.float32 and g["xyz_world"].shape == (1, 3)


def test_timestamps_keep_nanoseconds():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "timestamps.txt")
        open(p, "w").write("2013-05-28 12:01:27.751830311\n"
                           "2013-05-28 12:01:27.856097196\n")
        ts = kl.load_timestamps(p)
    assert set(ts) == {0, 1}
    # float64 holding a 1.37e9 POSIX time resolves ~2.4e-7 s, so the
    # nanoseconds survive to about a microsecond -- enough for the .hbf
    # float64 timestamp, not enough for an exact ns comparison.
    assert abs((ts[1] - ts[0]) - 0.104266885) < 1e-6
    assert ts[0] > 1.36e9                                   # a 2013 POSIX time


def test_stamp_falls_back_to_frame_rate():
    c = _calib()
    assert abs(c.stamp(30) - 3.0) < 1e-12
    c.timestamps[30] = 1234.5
    assert c.stamp(30) == 1234.5


def test_compensate_motion():
    """A point on the left was measured a quarter turn before the image, a point ahead with it."""
    c = _calib()                                            # moves 2 m along z of the Velodyne per frame
    pts = np.array([[8.0, 0.0, 1.0], [0.0, 8.0, 1.0], [0.0, -8.0, 1.0]])
    want = pts + np.array([[0, 0, 0.0], [0, 0, -0.5], [0, 0, 0.5]])
    assert np.allclose(kl.compensate_motion(c, pts, 0), want)
    assert np.allclose(kl.compensate_motion(c, pts, 2), want)        # the last pose uses the interval before
    assert np.allclose(kl.compensate_motion(c, pts, 40), pts)        # no pose, no change


def test_correction_moves_the_camera_only():
    from benchmark.calibration_inputs import load_correction
    c, before = _calib(), _calib()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "correction.json")
        open(p, "w").write('{"correction": [0, 90, 0, 0.1, 0, 0], "accepted": true}')
        c.correction = load_correction(p)
        open(p, "w").write('{"correction": [0, 90, 0, 0.1, 0, 0], "accepted": false}')
        try:
            load_correction(p)
        except ValueError:
            pass
        else:
            raise AssertionError("a rejected search was used")
    x = np.array([[0.0, 0.0, 5.0]])
    y = kl.transform_points(before.T_velo_rect, x)[0]
    assert np.allclose(kl.transform_points(c.T_velo_rect, x)[0], [y[2] + 0.1, y[1], -y[0]])
    assert np.allclose(c.T_velo_bench(2, 0), before.T_velo_bench(2, 0))


# --- plain-python runner -----------------------------------------------------

def _main() -> int:
    fns = [(n, f) for n, f in sorted(globals().items())
           if n.startswith("test_") and callable(f)]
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
