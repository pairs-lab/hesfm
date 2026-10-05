"""Unit tests for benchmark.stone_eval (pytest-style, plain-python runnable).

    ~/.venvs/edl-train/bin/python scripts/benchmark/tests/test_stone_eval.py
    pytest scripts/benchmark/tests

Tests that need the STONE dataset skip themselves when it is not mounted; the
rest are synthetic and always run.  The end-to-end check against real data is
``stone_eval.py selftest --scene scene-0003 --keyframes 1``, which must print
mIoU 100.00 for the perfect case.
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

from benchmark import stone_eval as se  # noqa: E402


ROOT = os.environ.get("STONE_ROOT", se.DEFAULT_ROOT)


def _no_dataset() -> bool:
    """Repo idiom (see test_scannet_precompute.test_real_tsv_bridge): print SKIP
    and return, so the file passes under plain python and under pytest alike."""
    if os.path.isdir(os.path.join(ROOT, "gts")):
        return False
    print(f"  SKIP (no STONE dataset at {ROOT})")
    return True


# --------------------------------------------------------------------------- #
# grid and geometry
# --------------------------------------------------------------------------- #
def test_grid_constants_are_the_released_grid():
    se._check_grid()
    assert se.GRID_SHAPE == (200, 200, 16)
    assert se.VOXEL == 0.4
    assert np.allclose(se.PC_MIN, [-40, -40, -1])
    assert np.allclose(se.PC_MAX, [40, 40, 5.4])


def test_quat_to_rot_matches_known_cases():
    assert np.allclose(se.quat_to_rot([1, 0, 0, 0]), np.eye(3))
    # 90 deg about +z
    R = se.quat_to_rot([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(R @ np.array([1.0, 0, 0]), [0, 1, 0], atol=1e-12)
    for q in ([0.47, 0.009, 0.0106, -0.882], [2, 0, 0, 0]):
        R = se.quat_to_rot(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(R) - 1.0) < 1e-12


def test_ego_global_roundtrip():
    rs = np.random.RandomState(3)
    R = se.quat_to_rot(rs.normal(size=4))
    t = rs.uniform(-20000, 20000, 3)
    ego = rs.uniform(-40, 40, (500, 3))
    back = se.ego_from_global(se.global_from_ego(ego, R, t), R, t)
    assert np.abs(back - ego).max() < 1e-8


def test_voxel_centers_are_inside_their_own_voxel():
    idx = np.array([[0, 0, 0], [199, 199, 15], [100, 7, 9]])
    c = se.voxel_centers_ego(idx)
    back = np.floor((c - se.PC_MIN) / se.VOXEL).astype(np.int64)
    assert np.array_equal(back, idx)


# --------------------------------------------------------------------------- #
# CellHash: must never return a cell twice and never miss one in the box
# --------------------------------------------------------------------------- #
def test_cellhash_no_duplicates_and_no_misses():
    rs = np.random.RandomState(1)
    for _ in range(100):
        n = rs.randint(1, 400)
        xy = (rs.rand(n, 2) - 0.5) * rs.choice([5.0, 80.0, 4000.0]) \
            + rs.choice([-20000.0, 0.0, 20000.0])
        h = se.CellHash(xy, bin_size=20.0)
        cx, cy = (rs.rand(2) - 0.5) * 200 + xy.mean(0)
        got = h.query(float(cx), float(cy), se.PREFILTER_RADIUS)
        assert len(got) == len(set(got.tolist())), "query returned duplicates"
        must = np.where((np.abs(xy[:, 0] - cx) <= se.PREFILTER_RADIUS)
                        & (np.abs(xy[:, 1] - cy) <= se.PREFILTER_RADIUS))[0]
        assert set(must.tolist()) <= set(got.tolist()), "query missed a cell"


def test_cellhash_empty():
    h = se.CellHash(np.zeros((0, 2)))
    assert h.query(0.0, 0.0, 57.0).size == 0


# --------------------------------------------------------------------------- #
# thresholding and per-voxel reduction
# --------------------------------------------------------------------------- #
def test_classify_boundaries_are_closed_below():
    f = np.array([0.0, 0.34, 0.35, 0.5, 0.64, 0.65, 1.0])
    assert np.array_equal(se.classify(f, 0.35, 0.65), [3, 3, 2, 2, 2, 1, 1])
    # lo == hi collapses class 2 away, never emits 0
    out = se.classify(f, 0.5, 0.5)
    assert set(out.tolist()) <= {1, 3}


def test_majority_per_voxel_takes_the_modal_class():
    # voxel 3 -> labels [2,2,1] -> 2 ; voxel 7 -> [3,3] -> 3 ; voxel 9 -> [1] -> 1
    flat = np.array([3, 7, 3, 7, 9, 3])
    lab = np.array([2, 3, 2, 3, 1, 1])
    uniq = np.array([3, 7, 9])
    out = se.majority_per_voxel(flat, lab, uniq, se.NUM_CLASSES)
    assert np.array_equal(out, [2, 3, 1]), out


def test_majority_per_voxel_breaks_ties_to_the_more_hazardous_class():
    # one cell each of class 1 and class 3 in the same voxel: a tie. STONE's
    # scale is ordinal, so the tie must go to 3 (non-traversable), never to 1.
    flat = np.array([5, 5])
    lab = np.array([1, 3])
    out = se.majority_per_voxel(flat, lab, np.array([5]), se.NUM_CLASSES)
    assert np.array_equal(out, [3]), out
    # and the same when the order is reversed
    out = se.majority_per_voxel(flat, np.array([3, 1]), np.array([5]),
                                se.NUM_CLASSES)
    assert np.array_equal(out, [3]), out


def test_majority_per_voxel_empty():
    out = se.majority_per_voxel(np.zeros(0, np.int64), np.zeros(0, np.int64),
                                np.zeros(0, np.int64), se.NUM_CLASSES)
    assert out.size == 0


def test_reduce_per_voxel():
    flat = np.array([7, 3, 7, 3, 9])
    vals = np.array([0.1, 1.0, 0.9, 0.0, 0.5])
    for how, want in (("mean", [0.5, 0.5, 0.5]), ("min", [0.0, 0.1, 0.5]),
                      ("max", [1.0, 0.9, 0.5])):
        u, c, (r,) = se.reduce_per_voxel(flat, [vals], how)
        assert np.array_equal(u, [3, 7, 9])
        assert np.array_equal(c, [2, 2, 1])
        assert np.allclose(r, want), (how, r)
    u, c, (r,) = se.reduce_per_voxel(np.zeros(0, np.int64), [np.zeros(0)], "mean")
    assert u.size == c.size == r.size == 0


# --------------------------------------------------------------------------- #
# metrics: pooled matrix in, numbers out
# --------------------------------------------------------------------------- #
def test_identity_confusion_scores_one():
    conf = np.diag([10, 20, 30, 40]).astype(np.int64)
    for conv in ("free", "miss"):
        m = se.metrics_from(conf, np.zeros(4, np.int64), conv)
        assert m["miou"] == 1.0 and m["iou_occ"] == 1.0 and m["acc"] == 1.0


def test_free_is_excluded_from_miou():
    """A perfect free column with the occupied classes wrong must not rescue mIoU."""
    conf = np.zeros((4, 4), np.int64)
    conf[0, 0] = 1000
    conf[1, 3] = conf[2, 3] = conf[3, 1] = 10
    m = se.metrics_from(conf, np.zeros(4, np.int64), "free")
    assert m["iou"][0] == 1.0
    assert m["miou"] < 0.2, m["miou"]


def test_iou_occ_ignores_which_occupied_class_was_picked():
    conf = np.zeros((4, 4), np.int64)
    conf[3, 1] = 100           # every non-traversable called traversable
    m = se.metrics_from(conf, np.zeros(4, np.int64), "free")
    assert m["iou_occ"] == 1.0 and m["miou"] == 0.0


def test_unobserved_is_a_miss_not_a_drop():
    conf = np.zeros((4, 4), np.int64)
    conf[1, 1] = 50
    nocell = np.array([0, 50, 0, 0], np.int64)
    dropped = se.metrics_from(conf, np.zeros(4, np.int64), "free")
    for conv in ("free", "miss"):
        m = se.metrics_from(conf, nocell, conv)
        assert abs(m["iou"][1] - 0.5) < 1e-12, (conv, m["iou"][1])
        assert m["support"][1] == 100
    assert dropped["iou"][1] == 1.0, "dropping unobserved GT must look better"


def test_class_with_no_ground_truth_is_left_out_of_miou():
    conf = np.zeros((4, 4), np.int64)
    conf[3, 3] = 100
    conf[3, 1] = 1                      # false positive on a class with no GT
    m = se.metrics_from(conf, np.zeros(4, np.int64), "free")
    assert m["miou_classes"] == [3]
    assert m["iou"][1] == 0.0           # reported
    assert m["miou"] > 0.9              # but not averaged in


def test_unobserved_free_vs_miss_differ_on_free_iou():
    conf = np.zeros((4, 4), np.int64)
    conf[3, 3] = 10
    nocell = np.array([100, 0, 0, 0], np.int64)
    assert se.metrics_from(conf, nocell, "free")["iou"][0] == 1.0
    assert se.metrics_from(conf, nocell, "miss")["iou"][0] == 0.0


# --------------------------------------------------------------------------- #
# sweep histogram must reproduce the exact matrix
# --------------------------------------------------------------------------- #
def test_hist_confusion_matches_direct_thresholding():
    rs = np.random.RandomState(7)
    nt = nv = 100
    n = 5000
    gt = rs.randint(0, 4, n)
    ftrav = rs.rand(n)
    vac = rs.rand(n)
    hist = np.zeros((4, nt, nv), np.int64)
    tb = np.clip((ftrav * nt).astype(np.int64), 0, nt - 1)
    vb = np.clip((vac * nv).astype(np.int64), 0, nv - 1)
    np.add.at(hist, (gt, tb, vb), 1)
    lo, hi, mv = 0.35, 0.65, 0.5
    c, nc = se.hist_confusion(hist, np.zeros(4, np.int64), se.bin_of(lo, nt),
                              se.bin_of(hi, nt), se.bin_of(mv, nv))
    keep = vb < se.bin_of(mv, nv)
    direct = np.zeros((4, 4), np.int64)
    pred = se.classify(ftrav[keep], lo, hi)
    np.add.at(direct, (gt[keep], pred), 1)
    assert np.array_equal(c, direct)
    assert np.array_equal(nc, np.bincount(gt[~keep], minlength=4))
    assert c.sum() + nc.sum() == n


# --------------------------------------------------------------------------- #
# accumulator pooling
# --------------------------------------------------------------------------- #
def test_accumulator_add_and_json_roundtrip():
    rs = np.random.RandomState(11)
    a, b = se.Accumulator(10, 10), se.Accumulator(10, 10)
    for acc in (a, b):
        acc.conf += rs.randint(0, 50, (4, 4))
        acc.nocell_nomap += rs.randint(0, 50, 4)
        acc.hist += rs.randint(0, 5, (4, 10, 10))
        acc.gt_voxels += rs.randint(0, 99, 4)
        acc.n_keyframes += 3
        acc.scenes["scene-0003"] = 3
    want_conf = a.conf + b.conf
    want_kf = a.n_keyframes + b.n_keyframes
    a.add(b)
    assert np.array_equal(a.conf, want_conf) and a.n_keyframes == want_kf
    assert a.scenes["scene-0003"] == 6
    back = se.Accumulator.from_dict(a.to_dict())
    assert np.array_equal(back.conf, a.conf)
    assert np.array_equal(back.hist, a.hist)
    assert np.array_equal(back.nocell, a.nocell)
    assert back.scenes == a.scenes


def test_pooling_is_not_the_mean_of_per_part_miou():
    """Why IoU is formed once at the end: the two estimators differ, and a part
    with no ground truth for a class makes the mean the wrong one."""
    p = se.Accumulator(10, 10)
    p.conf[1, 1] = 1
    p.conf[3, 1] = 99          # a keyframe with almost no class-1 GT
    q = se.Accumulator(10, 10)
    q.conf[1, 1] = 900
    q.conf[1, 3] = 100
    m_p = se.metrics_from(p.conf, p.nocell, "free")["miou"]
    m_q = se.metrics_from(q.conf, q.nocell, "free")["miou"]
    p.add(q)
    pooled = se.metrics_from(p.conf, p.nocell, "free")["miou"]
    assert abs(pooled - (m_p + m_q) / 2) > 1e-6, "pooling must differ from averaging"


def test_add_refuses_mismatched_bin_counts():
    try:
        se.Accumulator(10, 10).add(se.Accumulator(20, 10))
    except SystemExit:
        return
    raise AssertionError("pooling histograms of different shapes must fail")


# --------------------------------------------------------------------------- #
# CLI guards
# --------------------------------------------------------------------------- #
def test_cli_rejects_inverted_thresholds():
    try:
        se.parse_args(["eval", "--map", "/dev/null", "--trav-lo", "0.8",
                       "--trav-hi", "0.2"])
    except SystemExit:
        return
    raise AssertionError("--trav-lo > --trav-hi must be rejected")


def test_read_map_csv_rejects_a_dump_without_f_trav():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "old.csv")
        with open(p, "w") as fh:
            fh.write("x,y,z,label,conf,vacuity,conflict\n0,0,0,1,0.9,0.1,0.0\n")
        try:
            se.read_map_csv(p)
        except SystemExit as e:
            assert "f_trav" in str(e)
            return
    raise AssertionError("a dump without f_trav must be refused, not guessed")


def test_scene_and_token_parsing():
    a = se.parse_args(["eval", "--map", "/dev/null", "--scene", "scene-0003,scene-0012",
                       "--scene", "scene-0015", "--tokens", "aa, bb"])
    assert a.scene == ["scene-0003", "scene-0012", "scene-0015"]
    assert a.tokens == ["aa", "bb"]


def test_text_precision_warning_fires_only_when_digits_are_missing():
    """dumpMap writes `dump << v.x` at std::ostream's default 6 significant
    digits; at nuScenes global scale that is 0.1 m, a quarter of a voxel."""
    rs = np.random.RandomState(5)
    full = np.column_stack([
        rs.uniform(-18620, -18550, 400), rs.uniform(-8400, -8340, 400),
        rs.uniform(-1, 5, 400)])
    q = se.warn_text_precision(full, "global")
    assert abs(q - 0.1) < 1e-9, q                      # the step at |x| ~ 1.9e4
    assert q > 0.2 * se.VOXEL                          # a quarter of a voxel
    rounded = np.array([[float("%.6g" % v) for v in row] for row in full])
    assert abs(rounded[:, 0] - full[:, 0]).max() <= q / 2 + 1e-12
    # a sequence-local frame loses nothing at the same 6 digits
    local = np.column_stack([rs.uniform(-40, 40, 400), rs.uniform(-40, 40, 400),
                             rs.uniform(-1, 5, 400)])
    assert se.warn_text_precision(local, "ego") < 0.01 * se.VOXEL
    assert se.warn_text_precision(np.zeros((0, 3)), "global") == 0.0


# --------------------------------------------------------------------------- #
# real data
# --------------------------------------------------------------------------- #
def test_released_gt_shape_and_label_set():
    if _no_dataset():
        return
    root = ROOT
    kfs = se.keyframes_for(root, "val", ["scene-0003"], None, 1, 3)
    for info in kfs:
        lab = se.load_gt(se.gt_path(root, info))
        assert lab.shape == se.GRID_SHAPE and lab.dtype == np.uint8
        assert set(np.unique(lab).tolist()) <= {0, 1, 2, 3, 255}


def test_lidar_lands_on_labelled_voxels_on_this_grid():
    """Independent evidence that the released grid is the one assumed here:
    LiDAR returns of a keyframe, moved into the ego frame, must mostly land on
    non-255 voxels, and swapping x/y must make that clearly worse."""
    if _no_dataset():
        return
    root = ROOT
    info = se.keyframes_for(root, "val", ["scene-0003"], None, 1, 1)[0]
    lp = os.path.join(root, "samples", "LIDAR_TOP",
                      os.path.basename(info["lidar_path"]))
    if not os.path.isfile(lp):
        print(f"  SKIP (no LiDAR sample at {lp})")
        return
    pts = np.fromfile(lp, dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    ego = pts @ se.quat_to_rot(info["lidar2ego_rotation"]).T \
        + np.asarray(info["lidar2ego_translation"], float)
    lab = se.load_gt(se.gt_path(root, info))
    idx = np.floor((ego - se.PC_MIN) / se.VOXEL).astype(np.int64)
    ok = (idx >= 0).all(1) & (idx[:, 0] < 200) & (idx[:, 1] < 200) & (idx[:, 2] < 16)
    idx = idx[ok]
    hit = (lab[idx[:, 0], idx[:, 1], idx[:, 2]] != 255).mean()
    swap = (lab[idx[:, 1], idx[:, 0], idx[:, 2]] != 255).mean()
    print(f"  returns on a labelled voxel: {hit * 100:.1f} % "
          f"(x/y swapped: {swap * 100:.1f} %)")
    assert hit > 0.85, f"only {hit:.3f} of returns hit a labelled voxel"
    assert hit > swap + 0.2, f"x/y order is not distinguishable ({hit:.3f} vs {swap:.3f})"


def test_perfect_stand_in_map_scores_one_on_a_single_keyframe():
    """The evaluator's end-to-end check: GT fed back as the prediction."""
    import argparse
    if _no_dataset():
        return
    root = ROOT
    kfs = se.keyframes_for(root, "val", ["scene-0003"], None, 1, 1)
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "perfect.csv")
        n = se.gt_to_map_csv(root, kfs, csv)
        assert n > 0
        args = argparse.Namespace(
            root=root, split="val", scene=["scene-0003"],
            tokens=[kfs[0]["token"]], every=1, max_keyframes=None,
            reduce="mean", trav_hi=0.65, trav_lo=0.35, max_vacuity=1.0,
            unobserved="free", trav_bins=100, vac_bins=100, map=csv,
            map_frame="global", progress=0)
        acc = se.run_eval(args)
    assert acc.cell_placements == acc.cells_in_grid == n, "bookkeeping lost cells"
    for conv in ("free", "miss"):
        m = se.metrics_from(acc.conf, acc.nocell, conv)
        assert m["miou"] == 1.0, (conv, m["miou"])
        assert m["iou_occ"] == 1.0, (conv, m["iou_occ"])
    assert acc.nocell[1:].sum() == 0, "no occupied GT voxel may be unobserved here"
    assert acc.nocell[0] == acc.gt_voxels[0], "every free voxel must have no cell"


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
