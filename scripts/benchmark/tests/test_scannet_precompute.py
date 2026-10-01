"""Tests for the ScanNet -> .hbf precompute's non-GPU parts.

Covers the three places where a silent error would produce a plausible-looking
but meaningless indoor table: the label bridge, the depth back-projection, and
the depth->colour pixel map.  Needs no GPU, no checkpoint and no ScanNet data;
the two tests that want the real TSV skip themselves when it is absent.
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import scannet_precompute as sp  # noqa: E402

REAL_TSV = os.path.join(os.path.expanduser("~"), "hesfm_dataset", "ScanNet",
                        "scannetv2-labels.combined.tsv")

_FIELDS = ["id", "raw_category", "category", "count", "nyu40id", "eigen13id",
           "nyuClass", "nyu40class", "eigen13class"]


def _write_tsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS, delimiter="\t",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _row(sid, nyu40id, nyu40class, raw=None):
    return {"id": sid, "raw_category": raw or nyu40class, "category": nyu40class,
            "count": 1, "nyu40id": nyu40id, "eigen13id": 0, "nyuClass": nyu40class,
            "nyu40class": nyu40class, "eigen13class": nyu40class}


def test_class_set_sizes():
    assert sp.NUM_SUN37 == 37
    assert len(sp.SCANNET20_NYU40) == 20
    # NYU40 39 (otherfurniture) is the one ScanNet-20 class with no sun37 column.
    assert len(sp.SCANNET20_IN_SUN37) == 19
    assert 38 not in sp.SCANNET20_IN_SUN37
    assert max(sp.SCANNET20_IN_SUN37) < sp.NUM_SUN37
    assert sorted(set(sp.SCANNET20_IN_SUN37)) == list(sp.SCANNET20_IN_SUN37)


def test_lut_maps_nyu40_minus_one_and_ignores_the_rest():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "labels.tsv")
        _write_tsv(p, [_row(1, 1, "wall"), _row(2, 5, "chair"),
                       _row(7, 24, "refridgerator"), _row(1357, 40, "otherprop"),
                       _row(9, 38, "otherstructure"), _row(11, 39, "otherfurniture")])
        lut, meta = sp.load_label_lut(p)
    assert lut.shape == (65536,) and lut.dtype == np.uint8
    assert lut[1] == 0                         # wall      -> sun37 0
    assert lut[2] == 4                         # chair     -> sun37 4
    assert lut[7] == 23                        # fridge    -> sun37 23
    assert lut[0] == sp.IGNORE                 # unannotated pixel
    for sid in (9, 11, 1357):                  # nyu40 38/39/40
        assert lut[sid] == sp.IGNORE
    assert lut[3] == sp.IGNORE                 # id absent from the TSV
    assert meta["raw_categories"] == 6
    assert meta["raw_categories_mapped"] == 3
    assert meta["raw_categories_ignored"] == 3
    assert meta["nyu40_ignored"] == [38, 39, 40]
    assert meta["label_space"] == "sun37"
    assert len(meta["label_tsv_sha256"]) == 64


def test_name_alignment_rejects_a_shifted_bridge():
    """A TSV where nyu40id 5 is not `chair` must be refused, not mapped."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "shifted.tsv")
        rows = [_row(i, i, sp.SUNRGBD37_NAMES[i - 1].replace("_", " "))
                for i in range(1, 38)]
        rows[4] = _row(5, 5, "bed")             # nyu40id 5 claims to be `bed`
        _write_tsv(p, rows)
        try:
            sp.check_name_alignment(p)
        except ValueError as e:
            assert "nyu40id 5" in str(e)
        else:
            raise AssertionError("a shifted nyu40 <-> sun37 bridge was accepted")


def test_name_alignment_accepts_the_two_known_spellings():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ok.tsv")
        rows = []
        for i in range(1, 38):
            name = sp.SUNRGBD37_NAMES[i - 1].replace("_", " ")
            if i == 24:
                name = "refridgerator"
            if i == 25:
                name = "television"
            rows.append(_row(i, i, name))
        _write_tsv(p, rows)
        diffs = sp.check_name_alignment(p)
    assert len(diffs) == 2
    assert any("fridge" in d for d in diffs) and any("'tv'" in d for d in diffs)


def test_real_tsv_bridge():
    if not os.path.isfile(REAL_TSV):
        print("  SKIP (no scannetv2-labels.combined.tsv on this machine)")
        return
    diffs = sp.check_name_alignment(REAL_TSV)
    assert len(diffs) == 2, diffs                 # fridge and tv spellings only
    lut, meta = sp.load_label_lut(REAL_TSV)
    assert meta["raw_categories"] == 607
    assert meta["raw_categories_mapped"] == 150
    assert meta["raw_categories_ignored"] == 457
    assert lut[1] == 0 and lut[2] == 4            # wall, chair
    assert lut[0] == sp.IGNORE


def test_backprojection_recovers_the_pixel_it_came_from():
    k = np.array([[525.0, 0, 319.5, 0], [0, 525.0, 239.5, 0],
                  [0, 0, 1, 0], [0, 0, 0, 1]])
    depth = np.zeros((480, 640), np.float32)
    want = [(100, 200, 1.5), (0, 0, 0.8), (479, 639, 4.0), (240, 320, 2.25)]
    for v, u, z in want:
        depth[v, u] = z
    xyz, n_nonzero = sp.backproject(depth, k, stride=1, min_range=0.0, max_range=0.0)
    assert n_nonzero == len(want)
    assert xyz.shape == (len(want), 3)
    # re-project with the SAME intrinsics: must land back on the source pixel
    u_r = k[0, 0] * xyz[:, 0] / xyz[:, 2] + k[0, 2]
    v_r = k[1, 1] * xyz[:, 1] / xyz[:, 2] + k[1, 2]
    got = sorted(zip(np.rint(v_r).astype(int).tolist(),
                     np.rint(u_r).astype(int).tolist(),
                     np.round(xyz[:, 2], 6).tolist()))
    assert got == sorted((v, u, float(z)) for v, u, z in want), got


def test_backprojection_range_gate_and_stride():
    k = np.array([[525.0, 0, 319.5, 0], [0, 525.0, 239.5, 0],
                  [0, 0, 1, 0], [0, 0, 0, 1]])
    depth = np.zeros((480, 640), np.float32)
    depth[100, 200] = 0.1        # below min_range
    depth[100, 204] = 2.0        # kept
    depth[100, 208] = 20.0       # above max_range
    depth[101, 201] = 2.0        # dropped by stride 4 (odd row and column)
    xyz, n_nonzero = sp.backproject(depth, k, stride=1, min_range=0.3, max_range=10.0)
    assert n_nonzero == 4 and xyz.shape[0] == 2
    xyz4, n4 = sp.backproject(depth, k, stride=4, min_range=0.3, max_range=10.0)
    assert n4 == 3 and xyz4.shape[0] == 1
    assert abs(xyz4[0, 2] - 2.0) < 1e-6
    # max_range <= 0 means no far limit
    xyz_all, _ = sp.backproject(depth, k, stride=1, min_range=0.0, max_range=0.0)
    assert xyz_all.shape[0] == 4


def test_depth_to_colour_is_the_intrinsic_rescale():
    """With identity colour<->depth extrinsics the map is a pure 2-D rescale.

    Numbers are ScanNet's own (scene0019_00.txt): the depth is 640x480 at
    f=577.87 and the colour 1296x968 at f=1170.19.
    """
    kd = np.array([[577.870605, 0, 319.5, 0], [0, 577.870605, 239.5, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    kc = np.array([[1170.187988, 0, 647.75, 0], [0, 1170.187988, 483.75, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    depth = np.zeros((480, 640), np.float32)
    px = [(1, 0), (239, 319), (478, 639), (100, 500)]
    for v, u in px:
        depth[v, u] = 2.0
    xyz, _ = sp.backproject(depth, kd, stride=1, min_range=0.0, max_range=0.0)
    u_c, v_c, ok = sp.project_to_color(xyz, kc, None, 1296, 968)
    assert ok.all()
    for x, uu, vv in zip(xyz, u_c, v_c):
        u_d = kd[0, 0] * x[0] / x[2] + kd[0, 2]
        v_d = kd[1, 1] * x[1] / x[2] + kd[1, 2]
        exp_u = kc[0, 0] / kd[0, 0] * (u_d - kd[0, 2]) + kc[0, 2]
        exp_v = kc[1, 1] / kd[1, 1] * (v_d - kd[1, 2]) + kc[1, 2]
        assert abs(uu - round(exp_u)) <= 1 and abs(vv - round(exp_v)) <= 1


def test_depth_border_falls_outside_the_colour_image():
    """The depth FOV is slightly WIDER than the colour FOV, so a border ring of
    depth pixels has no colour/label pixel and must be masked, not clamped.

    Measured on a full 640x480 depth map at 2 m:
      fx_depth 577.871 (7 of the 10 scans): 305 920/307 200 = 99.583 % inside,
        the only losses being depth rows 0 and 479;
      fx_depth 570.727 (scene0217_00, scene0568_00; 570.924 in scene0488_00):
        97.104 % inside, a few border rows and columns on every side.
    """
    kd = np.array([[577.870605, 0, 319.5, 0], [0, 577.870605, 239.5, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    kc = np.array([[1170.187988, 0, 647.75, 0], [0, 1170.187988, 483.75, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    depth = np.full((480, 640), 2.0, np.float32)
    xyz, _ = sp.backproject(depth, kd, stride=1, min_range=0.0, max_range=0.0)
    _, _, ok = sp.project_to_color(xyz, kc, None, 1296, 968)
    assert int(ok.sum()) == 305920, int(ok.sum())
    v_depth = np.repeat(np.arange(480), 640)
    assert np.array_equal(np.unique(v_depth[~ok]), np.array([0, 479]))


def test_colour_extrinsic_shifts_the_pixel_by_the_published_amount():
    """Applying colorToDepthExtrinsics is not a detail: ~23 px at 2 m."""
    kc = np.array([[1170.187988, 0, 647.75, 0], [0, 1170.187988, 483.75, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    c2d = sp.mat4_from_txt(
        "0.999999 0.001589 -0.000662 -0.037792 -0.001590 0.999999 -0.000655 "
        "-0.003775 0.000661 0.000656 1.000000 -0.022027 0 0 0 1")
    p = np.array([[0.0, 0.0, 2.0]])
    u0, v0, _ = sp.project_to_color(p, kc, None, 1296, 968)
    u1, v1, _ = sp.project_to_color(p, kc, c2d, 1296, 968)
    shift = float(np.hypot(u1[0] - u0[0], v1[0] - v0[0]))
    assert 20.0 < shift < 26.0, shift


def test_project_to_color_masks_what_leaves_the_image():
    kc = np.array([[1170.187988, 0, 647.75, 0], [0, 1170.187988, 483.75, 0],
                   [0, 0, 1, 0], [0, 0, 0, 1]])
    pts = np.array([[0.0, 0.0, 2.0],        # centre, in
                    [0.0, 0.0, -2.0],       # behind the camera
                    [10.0, 0.0, 2.0],       # far right of the image
                    [0.0, 0.0, 0.0]])       # degenerate
    u, v, ok = sp.project_to_color(pts, kc, None, 1296, 968)
    assert ok.tolist() == [True, False, False, False]
    assert (u >= 0).all() and (u < 1296).all() and (v >= 0).all() and (v < 968).all()


def test_world_transform_modes():
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[0, :3, 3] = [1.0, 2.0, 3.0]
    poses[1, :3, 3] = [4.0, 2.0, 3.0]
    t = sp.world_transform(poses, "first_pose", None, 0)
    assert np.allclose((t @ poses[0])[:3, 3], 0.0)
    assert np.allclose((t @ poses[1])[:3, 3], [3.0, 0.0, 0.0])
    assert np.allclose(sp.world_transform(poses, "scannet", None, 0), np.eye(4))
    align = np.eye(4)
    align[:3, 3] = [-1.0, 0.0, 0.0]
    assert np.allclose(sp.world_transform(poses, "axis_aligned", align, 0), align)
    try:
        sp.world_transform(poses, "axis_aligned", None, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("axis_aligned without an axisAlignment was accepted")


def test_first_valid_pose_index_skips_non_finite():
    poses = np.stack([np.full((4, 4), np.inf), np.full((4, 4), np.inf), np.eye(4)])
    assert sp.first_valid_pose_index(poses) == 2
    try:
        sp.first_valid_pose_index(np.full((2, 4, 4), np.inf))
    except ValueError:
        pass
    else:
        raise AssertionError("an all-inf scan was accepted")


def test_select_indices():
    idx = list(range(0, 50))
    assert sp.select_indices(idx, 0, None, 10, None) == [0, 10, 20, 30, 40]
    assert sp.select_indices(idx, 5, 25, 10, None) == [5, 15]
    assert sp.select_indices(idx, 0, None, 10, 3) == [0, 10, 20]
    assert sp.select_indices(idx, 0, None, 0, None) == idx      # step 0 -> 1


def test_fingerprint_refuses_a_changed_payload_setting():
    old = {"sequence": "scene0019_00", "depth_stride": 4, "scale": 0.5,
           "gt_source": "label_filt", "color_extrinsic": "ignore"}
    same = dict(old)
    mism, unknown = sp.compare_fingerprint(old, same)
    assert mism == []
    mism, unknown = sp.compare_fingerprint(old, dict(old, depth_stride=8))
    assert len(mism) == 1 and "depth_stride" in mism[0]
    mism, unknown = sp.compare_fingerprint(old, dict(old, color_extrinsic="apply"))
    assert len(mism) == 1 and "color_extrinsic" in mism[0]
    # a key the old index never carried cannot be checked, only reported
    mism, unknown = sp.compare_fingerprint(old, dict(old, label_tsv_sha256="ab"))
    assert mism == [] and "label_tsv_sha256" in unknown


def test_read_scene_txt_and_mat4():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "scene.txt")
        with open(p, "w") as f:
            f.write("colorHeight = 968\nsceneType = Hallway\n"
                    "axisAlignment = 1 0 0 2 0 1 0 3 0 0 1 4 0 0 0 1\n"
                    "junk line without equals\n")
        meta = sp.read_scene_txt(p)
    assert meta["colorHeight"] == "968" and meta["sceneType"] == "Hallway"
    m = sp.mat4_from_txt(meta["axisAlignment"])
    assert m.shape == (4, 4) and np.allclose(m[:3, 3], [2.0, 3.0, 4.0])
    assert sp.read_scene_txt(os.path.join("/nonexistent", "scene.txt")) == {}
    try:
        sp.mat4_from_txt("1 2 3")
    except ValueError:
        pass
    else:
        raise AssertionError("a short matrix was accepted")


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
