"""Unit tests for benchmark.multiscan_door_eval (pytest-style, plain-python runnable).

    ~/.venvs/edl-train/bin/python scripts/benchmark/tests/test_multiscan_door_eval.py
    pytest scripts/benchmark/tests

The point of these tests is PARITY: the evaluator re-implements three shipped
C++ functions in Python, so every assertion of ``test/test_functional.cpp``'s
``DoorwayReasoner`` suite is repeated here against the Python port.  If the two
ever disagree, the MultiScan numbers stop being a measurement of the shipped
code.  The tests that need the MultiScan zips skip themselves when the dataset
is not on disk; the rest are synthetic and always run.
"""

from __future__ import annotations

import math
import os
import sys
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import multiscan_door_eval as md  # noqa: E402

CFG = md.load_config(md.DEFAULT_HEADER)
SCANS = os.environ.get(
    "MULTISCAN_SCANS", os.path.expanduser("~/hesfm_dataset/MultiScan/scans"))


def _state(normal, center, vacuity=0.1):
    """State of a leaf in front of the wall x = -1."""
    n, c = np.asarray(normal, float), np.asarray(center, float)
    n = n / np.linalg.norm(n)
    wall = (np.array([1.0, 0.0, 0.0]), 1.0)
    return md.estimate_door_state((n, -n @ c), c, wall, vacuity, CFG)[0]


def test_config_matches_shipped_header():
    """The thresholds must come from config.h, not from the fallbacks."""
    assert CFG["door_theta_thresh"] == 0.0873, CFG
    assert CFG["door_dist_thresh"] == 0.30, CFG
    assert CFG["door_vacuity_thresh"] == 0.7, CFG
    assert (CFG["door_width_min"], CFG["door_width_max"]) == (0.7, 1.2), CFG
    assert (CFG["door_height_min"], CFG["door_height_max"]) == (1.8, 2.5), CFG


def test_door_state_matches_cpp_unit_test():
    """test/test_functional.cpp :: DoorwayReasoner.DoorStateClassification."""
    assert _state([1, 0, 0], [-1.0, 2, 1]) == "closed"
    assert _state([1, 1, 0], [-1.0, 2, 1]) == "open"
    assert _state([1, 0, 0], [-1.4, 2, 1]) == "open"
    assert _state([1, 0, 0], [-1.0, 2, 1], 0.9) == "unknown"
    assert _state([-1, 0, 0], [-1.0, 2, 1]) == "closed"
    for x in (-0.75, -1.25):
        assert _state([1, 0, 0], [x, 2, 1]) == "closed"


def test_door_state_does_not_depend_on_the_origin():
    """test/test_functional.cpp :: DoorwayReasoner.TheStateOfADoorDoesNotDependOnTheOrigin."""
    turn = math.radians(1.3)
    for y in (0.0, 10.0, 20.0, -20.0):
        assert _state([math.cos(turn), math.sin(turn), 0], [-0.86, y, 1]) == "closed", y


def test_geometric_opening_matches_cpp_unit_test():
    """test/test_functional.cpp :: DoorwayReasoner.GeometricOpeningDimensions."""
    assert md.validate_geometric_opening(0.9, 2.0, CFG) is True
    assert md.validate_geometric_opening(0.3, 2.0, CFG) is False
    assert md.validate_geometric_opening(0.9, 1.0, CFG) is False
    # the shipped test is inclusive at both ends
    assert md.validate_geometric_opening(0.7, 1.8, CFG) is True
    assert md.validate_geometric_opening(1.2, 2.5, CFG) is True


def test_fit_plane_matches_cpp_contract():
    """DoorwayReasoner::fitPlane: PCA plane, +z orientation, degeneracy guard."""
    patch = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    n, d = md.fit_plane(patch)
    assert np.allclose(n, [0, 0, 1]), n
    assert abs(d) < 1e-12, d
    # a vertical plane has n_z = 0, so the sign tie breaks towards +x
    vert = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]], float)
    n, d = md.fit_plane(vert)
    assert np.allclose(n, [1, 0, 0]), n
    # fewer than three points, and collinear points, determine no plane
    assert md.fit_plane(np.array([[0, 0, 0], [1, 0, 0]], float)) is None
    assert md.fit_plane(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]], float)) is None


def test_fit_plane_area_weighting_follows_the_surface():
    """Large faces on z=0 plus tiny ones on z=1: the weighting must win.

    Without the weights the same point set fits a plane tilted away from z=0,
    which is what an unweighted mesh fit does when the triangulation is dense
    in a corner and coarse over the panel.
    """
    big = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [4, 4, 0]], float)
    small = np.array([[0, 0, 1.0], [1, 0, 1.0], [0, 1, 1.0]], float)
    pts = np.vstack([big, small])
    w = np.concatenate([np.full(len(big), 8.0), np.full(len(small), 1e-4)])
    n, d = md.fit_plane(pts, w)
    assert abs(float(n @ np.array([0, 0, 1.0]))) > 0.999, n
    assert abs(d) < 0.01, d
    n2, d2 = md.fit_plane(pts)  # unweighted, same points
    assert abs(d2) > abs(d), (d, d2)


def test_obb_width_height_uses_the_up_axis():
    obb = dict(axesLengths=[0.9, 2.1, 0.04],
               normalizedAxes=[1, 0, 0, 0, 0, 1, 0, -1, 0],
               up=[0, 0, 1])
    w, h, t = md.obb_width_height(obb)
    assert (round(w, 3), round(h, 3), round(t, 3)) == (0.9, 2.1, 0.04)


def test_leaf_label_excludes_knobs_and_frames():
    for lab in ("door.1", "sliding_door.2", "bifold_door.1", "glass_door.1"):
        assert md.is_leaf_label(lab), lab
    for lab in ("knob.1", "door_frame.1", "door_sill.1", "sticker.2",
                "door_curtain.1", "paper.1"):
        assert not md.is_leaf_label(lab), lab


def test_door_family_separates_sliding_and_bifold():
    assert md.door_family("door", "door") == "hinged_door"
    assert md.door_family("sliding_door", "door") == "sliding_door"
    assert md.door_family("door", "bifold_door") == "bifold_door"


def test_balanced_accuracy_definition():
    rows = [dict(gt_closed=False, theta_deg=40.0, wall_dist=1.0),   # open, right
            dict(gt_closed=False, theta_deg=0.1, wall_dist=0.01),   # open, wrong
            dict(gt_closed=True, theta_deg=0.1, wall_dist=0.01),    # closed, right
            dict(gt_closed=True, theta_deg=0.1, wall_dist=0.01),
            dict(gt_closed=True, theta_deg=0.1, wall_dist=0.01)]
    bal, acc_open, acc_closed = md.balanced_from(rows, math.radians(5.0), 0.05)
    assert acc_open == 0.5 and acc_closed == 1.0
    assert abs(bal - 0.75) < 1e-12
    # raw accuracy would be 4/5 = 0.8 on this 40/60 split: the point of
    # reporting the balanced number instead
    rep = md.class_report(
        [dict(gt_closed=r["gt_closed"], pred=("closed" if (
            math.radians(r["theta_deg"]) < 0.0873 and r["wall_dist"] < 0.05)
            else "open"), correct=True) for r in rows], "t")
    assert rep["n"] == 5 and abs(rep["raw_acc"] - 0.8) < 1e-12
    assert abs(rep["balanced_acc"] - 0.75) < 1e-12


def _one_scan():
    if not os.path.isdir(SCANS):
        return None
    zips = sorted(f for f in os.listdir(SCANS) if f.endswith(".zip"))
    return os.path.join(SCANS, zips[0]) if zips else None


def test_ply_reader_on_a_real_scan():
    zp = _one_scan()
    if zp is None:
        print("    SKIP: MultiScan scans not found at", SCANS)
        return
    scan = os.path.basename(zp)[:-4]
    xyz, faces = md.parse_ply(md.zip_member(zp, f"{scan}.ply"))
    assert len(xyz) > 1000 and len(faces) > 1000
    assert faces["vi"].max() < len(xyz), "face index out of range"
    assert faces["objectId"].max() > 0 and faces["partId"].max() > 0


def test_obb_axes_agree_with_the_mesh_on_a_real_scan():
    """Independent check of the OBB convention: project the object's own
    vertices onto the annotated axes and compare with axesLengths."""
    zp = _one_scan()
    if zp is None:
        print("    SKIP: MultiScan scans not found at", SCANS)
        return
    import json
    scan = os.path.basename(zp)[:-4]
    ann = json.loads(md.zip_member(zp, ".annotations.json"))
    xyz, faces = md.parse_ply(md.zip_member(zp, f"{scan}.ply"))
    worst = 0.0
    checked = 0
    for obj in ann["objects"]:
        if "obb" not in obj:
            continue
        m = (faces["objectId"] == int(obj["objectId"]))
        if m.sum() < 500:
            continue
        pts = xyz[np.unique(faces["vi"][m].reshape(-1))]
        axes = np.asarray(obj["obb"]["normalizedAxes"], float).reshape(3, 3)
        lengths = np.asarray(obj["obb"]["axesLengths"], float)
        proj = pts @ axes.T
        ext = proj.max(0) - proj.min(0)
        worst = max(worst, float(np.abs(ext - lengths).max()))
        checked += 1
    assert checked > 5, checked
    assert worst < 0.05, f"OBB extents disagree with the mesh by {worst:.3f} m"
    print(f"    OBB extents vs mesh: worst disagreement {worst * 1000:.1f} mm "
          f"over {checked} objects")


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
