"""Tests for the STONE -> .hbf precompute's non-GPU parts.

Covers the places where a silent error would produce a plausible-looking but
meaningless traversability table: the ego transform, the voxel lookup (frame,
axis order, grid bounds, nothing dropped silently), the oracle alpha's vacuity,
the fingerprint's oracle guard, and the camera projection.  Needs no GPU, no
checkpoint and no STONE data; the checks that want the real dataset skip
themselves when it is absent.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import stone_precompute as sp          # noqa: E402
from benchmark.frame_format import read_frame, write_frame  # noqa: E402

REAL_ROOT = sp.DEFAULT_DATA_ROOT


# ---------------------------------------------------------------------------
# the released grid
# ---------------------------------------------------------------------------

def test_released_grid_constants():
    assert sp.GRID_DIMS == (200, 200, 16)
    assert sp.VOXEL_SIZE == 0.4
    assert sp.GRID_ORIGIN == (-40.0, -40.0, -1.0)
    # 0.4 m * 200 = 80 m span in x and y, 16 * 0.4 = 6.4 m in z from -1
    assert sp.GRID_EXTENT == (40.0, 40.0, 5.4)
    assert sp.NUM_STONE4 == 4 and len(sp.STONE4_NAMES) == 4
    assert sp.IGNORE == 255


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def test_quat_to_rot_is_a_rotation():
    for q in ([1, 0, 0, 0], [0.7071067811865476, 0.0, 0.0, -0.7071067811865475],
              [0.5, 0.5, 0.5, 0.5], [2, 0, 0, 0]):
        r = sp.quat_to_rot(q)
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(r) - 1.0) < 1e-12
    assert np.allclose(sp.quat_to_rot([1, 0, 0, 0]), np.eye(3))
    # STONE's lidar2ego quaternion is a -90 deg turn about z: +x_lidar -> -y_ego
    r = sp.quat_to_rot([0.7071067811865476, 0.0, 0.0, -0.7071067811865475])
    assert np.allclose(r @ np.array([1.0, 0, 0]), [0, -1, 0], atol=1e-9)
    assert np.allclose(r @ np.array([0, 1.0, 0]), [1, 0, 0], atol=1e-9)
    for bad in ([0, 0, 0, 0], [float("nan"), 0, 0, 0]):
        try:
            sp.quat_to_rot(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a degenerate quaternion was accepted: %r" % (bad,))


def test_lidar_to_ego_applies_rotation_then_translation():
    info = {"lidar2ego_rotation": [0.7071067811865476, 0.0, 0.0, -0.7071067811865475],
            "lidar2ego_translation": [0.16, 0.12, 0.54]}
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    ego = sp.lidar_to_ego(pts, info)
    assert np.allclose(ego[0], [0.16, 0.12, 0.54])          # origin -> the offset
    assert np.allclose(ego[1], [0.16, -0.88, 0.54], atol=1e-9)   # +x -> -y
    assert np.allclose(ego[2], [2.16, 0.12, 0.54], atol=1e-9)    # +y -> +x
    assert ego.dtype == np.float64


def test_range_gate_removes_zero_and_far_returns():
    pts = np.array([[0.0, 0.0, 0.0],          # the dense range image's empty rows
                    [0.3, 0.0, 0.0],          # inside min_range
                    [3.0, 4.0, 0.0],          # r = 5
                    [30.0, 40.0, 0.0],        # r = 50
                    [np.nan, 0.0, 0.0]])
    keep = sp.range_gate(pts, 0.5, 0.0)
    assert keep.tolist() == [False, False, True, True, False]
    keep = sp.range_gate(pts, 0.5, 10.0)
    assert keep.tolist() == [False, False, True, False, False]
    keep = sp.range_gate(pts, 0.0, 0.0)       # no gate but still finite-only
    assert keep.tolist() == [True, True, True, True, False]


# ---------------------------------------------------------------------------
# the voxel lookup: frame, axis order, bounds, nothing dropped
# ---------------------------------------------------------------------------

def _label_volume():
    """A volume whose value encodes its own index, so a transpose shows up."""
    lab = np.full(sp.GRID_DIMS, sp.IGNORE, dtype=np.uint8)
    lab[0, 0, 0] = 1
    lab[199, 199, 15] = 3
    lab[10, 20, 2] = 2            # asymmetric in x/y: [20,10,2] stays 255
    lab[100, 100, 5] = 0
    return lab


def test_voxel_lookup_indexes_x_y_z_in_that_order():
    lab = _label_volume()
    eps = sp.VOXEL_SIZE * 0.5
    pts = np.array([
        [-40.0, -40.0, -1.0],                                   # voxel [0,0,0]
        [40.0 - eps, 40.0 - eps, 5.4 - eps],                    # voxel [199,199,15]
        [-40.0 + 10 * 0.4 + eps, -40.0 + 20 * 0.4 + eps, -1.0 + 2 * 0.4 + eps],
        [-40.0 + 20 * 0.4 + eps, -40.0 + 10 * 0.4 + eps, -1.0 + 2 * 0.4 + eps],
        [0.0, 0.0, 1.0],                                        # voxel [100,100,5]
    ])
    gt, inside, vox_ign = sp.voxel_lookup(pts, lab)
    assert inside.all()
    assert gt.tolist() == [1, 3, 2, sp.IGNORE, 0]
    # the 4th point is the x/y swap of the 3rd: a transposed lookup would
    # return 2 for it as well.
    assert vox_ign.tolist() == [False, False, False, True, False]


def test_voxel_lookup_marks_out_of_box_points_and_drops_nothing():
    lab = np.zeros(sp.GRID_DIMS, dtype=np.uint8)
    pts = np.array([
        [0.0, 0.0, 0.0],            # inside
        [-40.0001, 0.0, 0.0],       # just left of the box
        [40.0, 0.0, 0.0],           # the exclusive upper face
        [0.0, 0.0, -1.0001],        # below the floor
        [0.0, 0.0, 5.4],            # the exclusive ceiling
        [1e6, 0.0, 0.0],            # far away
    ])
    gt, inside, vox_ign = sp.voxel_lookup(pts, lab)
    assert gt.shape == (pts.shape[0],) and gt.dtype == np.uint8   # nothing dropped
    assert inside.tolist() == [True, False, False, False, False, False]
    assert gt.tolist() == [0] + [sp.IGNORE] * 5
    assert not vox_ign.any()        # these 255s are out-of-box, not 255 voxels


def test_voxel_lookup_separates_the_two_ignore_reasons():
    lab = np.full(sp.GRID_DIMS, sp.IGNORE, dtype=np.uint8)
    pts = np.array([[0.0, 0.0, 0.0], [1e6, 0.0, 0.0]])
    gt, inside, vox_ign = sp.voxel_lookup(pts, lab)
    assert gt.tolist() == [sp.IGNORE, sp.IGNORE]
    assert vox_ign.tolist() == [True, False]       # voxel 255 vs outside the box
    assert (~inside).sum() == 1


# ---------------------------------------------------------------------------
# oracle alpha
# ---------------------------------------------------------------------------

def test_oracle_alpha_hits_the_requested_vacuity_and_leaves_ignore_vacuous():
    gt = np.array([0, 1, 2, 3, sp.IGNORE], dtype=np.uint8)
    for u in (0.5, 0.1, 0.01):
        a = sp.oracle_alpha(gt, 4, u)
        assert a.shape == (5, 4) and a.dtype == np.float32
        s = a.sum(1)
        lab = gt != sp.IGNORE
        assert np.allclose(4.0 / s[lab], u, rtol=1e-5)          # vacuity C/S
        assert (a[lab].argmax(1) == gt[lab]).all()
        assert np.allclose(a[~lab], 1.0)                        # ignore stays vacuous
        assert (4.0 / s[~lab] == 1.0).all()
        assert (a >= 1.0).all()        # write_frame's clip at 1 is a provable no-op
    assert np.allclose(sp.oracle_alpha(gt, 4, 1.0), 1.0)        # u = 1 -> no evidence
    assert abs(sp.oracle_evidence(4, 0.1) - 36.0) < 1e-12
    for bad in (0.0, -1.0, 1.5):
        try:
            sp.oracle_alpha(gt, 4, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("vacuity %r was accepted" % bad)


def test_oracle_frame_round_trips_through_frame_format():
    gt = np.array([0, 1, 2, 3, sp.IGNORE], dtype=np.uint8)
    alpha = sp.oracle_alpha(gt, 4, 0.1)
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "000007.hbf")
        write_frame(p, xyz, alpha, gt, None, [0.16, 0.12, 0.54], 7, 1756199234.493105)
        fr = read_frame(p)
    assert fr["n"] == 5 and fr["c"] == 4 and fr["frame_index"] == 7
    assert abs(fr["timestamp"] - 1756199234.493105) < 1e-6
    assert np.array_equal(fr["gt"], gt)                 # 255 survives the uint8 field
    assert np.allclose(fr["alpha"], alpha)              # no clipping happened
    assert np.allclose(fr["xyz"], xyz)
    assert np.allclose(fr["origin"], [0.16, 0.12, 0.54])


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_refuses_an_oracle_set_for_a_checkpoint_run():
    oracle = {"sequence": "scene-0003", "alpha_source": "oracle", "is_oracle": True,
              "semantic_transport": "oracle-onehot", "free_space": "keep",
              "voxel_size": 0.4, "num_classes": 4}
    ckpt = dict(oracle, alpha_source="checkpoint", is_oracle=False,
                semantic_transport="alpha")
    mism, unknown = sp.compare_fingerprint(oracle, ckpt)
    assert not unknown
    assert any("is_oracle" in m for m in mism)
    assert any("alpha_source" in m for m in mism)
    mism, unknown = sp.compare_fingerprint(oracle, dict(oracle))
    assert not mism and not unknown
    # a grid change must also refuse: the same scene scored on another grid
    mism, _ = sp.compare_fingerprint(oracle, dict(oracle, voxel_size=0.2))
    assert any("voxel_size" in m for m in mism)
    # a key the old index never carried is "unknown", not a mismatch
    mism, unknown = sp.compare_fingerprint(
        {k: v for k, v in oracle.items() if k != "free_space"}, oracle)
    assert not mism and unknown == ["free_space"]


# ---------------------------------------------------------------------------
# camera projection (the --alpha-source checkpoint path)
# ---------------------------------------------------------------------------

def test_project_into_camera_pinhole_and_rejections():
    cam = {"sensor2lidar_rotation": np.eye(3),
           "sensor2lidar_translation": np.zeros(3),
           "cam_intrinsic": np.array([[1000.0, 0.0, 960.0],
                                      [0.0, 1000.0, 640.0],
                                      [0.0, 0.0, 1.0]])}
    pts = np.array([
        [0.0, 0.0, 10.0],      # on the optical axis -> the principal point
        [1.0, 0.0, 10.0],      # +100 px in u
        [0.0, 0.0, -10.0],     # behind the camera
        [0.0, 0.0, 0.1],       # closer than min_depth
        [100.0, 0.0, 10.0],    # way off the right edge
    ])
    u, v, ok, cen, depth = sp.project_into_camera(pts, cam, 1920, 1280)
    assert ok.tolist() == [True, True, False, False, False]
    assert (u[0], v[0]) == (960, 640) and cen[0] == 0.0
    assert (u[1], v[1]) == (1060, 640)
    assert np.isinf(cen[2:]).all()          # rejected points never win the owner race
    # depth is z in the camera frame, which the occlusion test consumes; it is
    # reported for every point, rejected ones included.
    assert depth.shape == (pts.shape[0],)
    assert np.allclose(depth, [10.0, 10.0, -10.0, 0.1, 10.0])
    # a translated camera: the same world point lands on the axis again
    cam2 = dict(cam, sensor2lidar_translation=np.array([1.0, 0.0, 0.0]))
    u2, v2, ok2, _, d2 = sp.project_into_camera(
        np.array([[1.0, 0.0, 10.0]]), cam2, 1920, 1280)
    assert ok2.all() and (u2[0], v2[0]) == (960, 640)
    assert np.allclose(d2, [10.0])


# ---------------------------------------------------------------------------
# keyframe selection and path rebasing
# ---------------------------------------------------------------------------

def test_select_keyframes_keeps_scene_ordinals():
    kfs = [{"timestamp": i} for i in range(10)]
    assert [o for o, _ in sp.select_keyframes(kfs, 0, None, 1, None)] == list(range(10))
    assert [o for o, _ in sp.select_keyframes(kfs, 0, None, 1, 3)] == [0, 1, 2]
    # --start keeps the scene position, it does not renumber
    assert [o for o, _ in sp.select_keyframes(kfs, 4, None, 1, 2)] == [4, 5]
    assert [o for o, _ in sp.select_keyframes(kfs, 0, None, 3, None)] == [0, 3, 6, 9]
    assert [o for o, _ in sp.select_keyframes(kfs, 2, 5, 1, None)] == [2, 3, 4]


def test_scene_keyframes_sorts_by_timestamp():
    infos = [{"scene_name": "a", "timestamp": 3}, {"scene_name": "b", "timestamp": 1},
             {"scene_name": "a", "timestamp": 1}, {"scene_name": "a", "timestamp": 2}]
    got = sp.scene_keyframes(infos, "a")
    assert [i["timestamp"] for i in got] == [1, 2, 3]
    assert sp.scene_keyframes(infos, "nope") == []


def test_rebase_strips_the_released_pkl_prefix():
    assert sp.rebase("./data/STONE_nus_dataset/gts/scene-0003/tok", "/R") == "/R/gts/scene-0003/tok"
    assert sp.rebase("data/STONE_nus_dataset/samples/LIDAR_TOP/x.pcd.bin", "/R") == \
        "/R/samples/LIDAR_TOP/x.pcd.bin"
    assert sp.rebase("/abs/path.bin", "/R") == "/abs/path.bin"
    assert sp.rebase("gts/scene-0001/tok", "/R") == "/R/gts/scene-0001/tok"


# ---------------------------------------------------------------------------
# class order (the one error that would invert the table instead of breaking it)
# ---------------------------------------------------------------------------

def _write_category(root, rows):
    d = os.path.join(root, "v1.0-trainval")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "category.json"), "w") as f:
        json.dump(rows, f)


def test_category_json_order_is_enforced():
    good = [{"name": n, "index": i} for i, n in enumerate(sp.STONE4_CATEGORY_NAMES)]
    good.append({"name": "static.other", "index": 255})
    with tempfile.TemporaryDirectory() as d:
        _write_category(d, good)
        names, meta = sp.load_category_names(d)
        assert names == list(sp.STONE4_NAMES)
        assert meta["category_verified"] is True
        assert len(meta["category_sha256"]) == 64
        assert meta["category_names_raw"] == list(sp.STONE4_CATEGORY_NAMES)
        assert meta["category_ignore_name"] == "static.other"
    # traversable and non-traversable swapped: must be fatal, not silent
    swapped = [dict(r) for r in good]
    swapped[1]["name"], swapped[3]["name"] = swapped[3]["name"], swapped[1]["name"]
    with tempfile.TemporaryDirectory() as d:
        _write_category(d, swapped)
        try:
            sp.load_category_names(d)
        except ValueError as e:
            assert "class order" in str(e)
        else:
            raise AssertionError("a permuted class order was accepted")


# ---------------------------------------------------------------------------
# checks that want the real dataset
# ---------------------------------------------------------------------------

def test_real_category_json_matches_this_script():
    if not os.path.isfile(os.path.join(REAL_ROOT, "v1.0-trainval", "category.json")):
        print("SKIP (no STONE data at %s)" % REAL_ROOT)
        return
    names, meta = sp.load_category_names(REAL_ROOT)
    assert names == list(sp.STONE4_NAMES) and meta["category_verified"] is True


def test_real_keyframe_lookup_prefers_the_ego_frame():
    """The ego frame must explain the released labels better than the LiDAR frame.

    This is the measurement the frame choice rests on: if a future STONE release
    moved the grid into the sensor frame, this test fails instead of the numbers
    quietly getting worse.
    """
    pkl = sp.split_pkl(REAL_ROOT, "val")
    if not os.path.isfile(pkl):
        print("SKIP (no STONE data at %s)" % REAL_ROOT)
        return
    infos = sp.load_infos(REAL_ROOT, "val")
    info = sp.scene_keyframes(infos, "scene-0003")[0]
    sweep = sp.load_sweep(sp.rebase(info["lidar_path"], REAL_ROOT))
    assert sweep.shape[1] == 5
    label = sp.load_occ_labels(sp.rebase(info["occ_path"], REAL_ROOT))
    assert label.shape == sp.GRID_DIMS and label.dtype == np.uint8
    xyz = sweep[:, :3].astype(np.float64)
    ego = sp.lidar_to_ego(xyz, info)
    ign_ego = (sp.voxel_lookup(ego, label)[0] == sp.IGNORE).mean()
    ign_lidar = (sp.voxel_lookup(xyz, label)[0] == sp.IGNORE).mean()
    ign_swap = (sp.voxel_lookup(ego[:, [1, 0, 2]], label)[0] == sp.IGNORE).mean()
    print("    ignore share: ego %.4f | lidar frame %.4f | x/y swapped %.4f"
          % (ign_ego, ign_lidar, ign_swap))
    assert ign_ego < ign_lidar - 0.1
    assert ign_ego < ign_swap - 0.1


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
