"""Unit tests for benchmark.rellis_lidar (pytest-style, plain-python runnable).

    ~/.venvs/edl-train/bin/python scripts/benchmark/tests/test_rellis_lidar.py
    pytest scripts/benchmark/tests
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

from benchmark import rellis_lidar as rl       # noqa: E402
from benchmark import rellis_precompute as rp  # noqa: E402
from benchmark.frame_format import read_frame  # noqa: E402


# --- fixtures ----------------------------------------------------------------

def _synthetic_calib():
    """RELLIS-like axis convention: cam x = -lidar y, cam y = -lidar z, cam z = lidar x."""
    K = np.array([[1000.0, 0, 960.0], [0, 1000.0, 600.0], [0, 0, 1.0]])
    R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
    t = np.array([0.05, -0.10, 0.20])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return K, T


def _brown_conrady(p_cam, K, d):
    k1, k2, p1, p2, k3 = d
    x, y = p_cam[0] / p_cam[2], p_cam[1] / p_cam[2]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.array([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])


# --- labels ------------------------------------------------------------------

def test_label_unpacking_lower16():
    raw = (np.array([7, 3, 34, 0], np.uint32) | (np.array([1, 2, 3, 4], np.uint32) << 16))
    sem, inst = rl.unpack_label(raw)
    assert sem.dtype == np.uint16 and inst.dtype == np.uint16
    assert sem.tolist() == [7, 3, 34, 0] and inst.tolist() == [1, 2, 3, 4]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.label")
        raw.tofile(p)
        assert rl.load_label(p).tolist() == [7, 3, 34, 0]


def test_ontology_to_offroad7_lut():
    ids = np.array([0, 1, 3, 4, 5, 6, 7, 10, 18, 23, 31, 33, 34, 99, 65535], np.uint16)
    out = rl.ontology_to_offroad7(ids)
    assert out.dtype == np.uint8
    assert out.tolist() == [255, 4, 5, 6, 1, 0, 255, 2, 255, 2, 0, 4, 255, 255, 255]
    # the fallback copy (if ever used) must equal the dataset loader's mapping
    try:
        from datasets.rellis_offroad import _RELLIS_ORGID2OFFROAD7
    except ImportError:
        return
    assert dict(rl.RELLIS_ORGID2OFFROAD7) == dict(_RELLIS_ORGID2OFFROAD7)


def test_load_scan_roundtrip():
    pts = np.random.RandomState(0).randn(50, 4).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.bin")
        pts.tofile(p)
        got = rl.load_scan(p)
        assert got.shape == (50, 4) and got.dtype == np.float32
        assert np.array_equal(got, pts)


# --- poses / calibration -----------------------------------------------------

def test_load_poses_two_line_fixture():
    txt = ("1 0 0 10  0 1 0 20  0 0 1 30\n"
           "0 -1 0 1.5  1 0 0 -2.5  0 0 1 0.25\n")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "poses.txt")
        with open(p, "w") as f:
            f.write(txt)
        poses = rl.load_poses(p)
    assert poses.shape == (2, 4, 4)
    assert np.allclose(poses[0][:3, 3], [10, 20, 30])
    assert np.allclose(poses[1][:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(poses[1][:3, 3], [1.5, -2.5, 0.25])
    assert np.allclose(poses[:, 3, :], [[0, 0, 0, 1]] * 2)
    # world frame = first pose; T_world_i = inv(pose0) @ pose_i
    W = rl.world_transforms(poses, 0)
    assert np.allclose(W[0], np.eye(4))
    assert np.allclose(W[1], rl.world_transform(poses, 1, 0))
    assert np.allclose(W[1][:3, 3], [1.5 - 10, -2.5 - 20, 0.25 - 30])


def test_load_camera_intrinsics():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "camera_info.txt")
        with open(p, "w") as f:
            f.write("2813.643275 2808.326079 969.285772 624.049972\n")
        K = rl.load_camera_intrinsics(p)
    assert np.allclose(K, [[2813.643275, 0, 969.285772], [0, 2808.326079, 624.049972], [0, 0, 1]])


def test_transform_yaml_is_inverted():
    """Replicates lidar2img.get_mtx_from_yaml: matrix from (q,t) then inverse."""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_euler("z", 90, degrees=True).as_quat()  # x y z w
    t = [1.0, 2.0, 3.0]
    yml = ("os1_cloud_node-pylon_camera_node:\n"
           f"  q:\n    w: {q[3]}\n    x: {q[0]}\n    y: {q[1]}\n    z: {q[2]}\n"
           f"  t:\n    x: {t[0]}\n    y: {t[1]}\n    z: {t[2]}\n"
           "vel2os1:\n  q:\n    w: 1.0\n    x: 0.0\n    y: 0.0\n    z: 0.0\n"
           "  t:\n    x: -0.25\n    y: 0.0\n    z: -0.09\n")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "transforms.yaml")
        with open(p, "w") as f:
            f.write(yml)
        T = rl.load_lidar_to_camera(p)
        V = rl.load_vel2os1(p)                    # default: direct reading
        V_inv = rl.load_vel2os1(p, invert=True)   # EvSemMap convention
        assert np.allclose(rl.load_transform_yaml(p, "vel2os1", invert=False), V)
    fwd = np.eye(4)
    fwd[:3, :3] = Rotation.from_quat(q).as_matrix()
    fwd[:3, 3] = t
    assert np.allclose(T, np.linalg.inv(fwd))
    assert np.allclose(T @ fwd, np.eye(4))
    # vel2os1 is used as stored; the inverted reading negates the translation
    assert np.allclose(V[:3, :3], np.eye(3)) and np.allclose(V[:3, 3], [-0.25, 0.0, -0.09])
    assert np.allclose(V_inv[:3, 3], [0.25, 0.0, 0.09]) and np.allclose(V @ V_inv, np.eye(4))


# --- projection --------------------------------------------------------------

def test_projection_known_pixels_no_distortion():
    K, T = _synthetic_calib()
    p_cam = np.array([[0.5, 0.2, 10.0],      # in image
                      [-1.0, -0.3, 8.0],     # in image
                      [0.0, 0.0, 3.0],       # principal point
                      [0.1, 0.1, -5.0],      # behind camera -> dropped
                      [5.0, 0.0, 3.0],       # u = 2626 -> outside -> dropped
                      [0.0, 0.0, 0.0]])      # degenerate at origin -> dropped
    p_lidar = rl.transform_points(np.linalg.inv(T), p_cam)
    uv, mask, depth = rl.project_points(p_lidar, K, T, dist_coeff=None,
                                        img_w=1920, img_h=1200)
    assert mask.tolist() == [True, True, True, False, False, False]
    exp = np.array([[1000 * 0.05 + 960, 1000 * 0.02 + 600],
                    [1000 * -0.125 + 960, 1000 * -0.0375 + 600],
                    [960.0, 600.0]])
    assert np.allclose(uv, exp, atol=1e-6), (uv, exp)
    assert np.allclose(depth, [10.0, 8.0, 3.0])
    u, v = rl.pixel_indices(uv, 1920, 1200)
    assert u.tolist() == [1010, 835, 960] and v.tolist() == [620, 562, 600]


def test_projection_matches_brown_conrady():
    K, T = _synthetic_calib()
    rs = np.random.RandomState(1)
    p_cam = np.column_stack([rs.uniform(-3, 3, 200), rs.uniform(-2, 2, 200),
                             rs.uniform(4, 40, 200)])
    p_lidar = rl.transform_points(np.linalg.inv(T), p_cam)
    uv, mask, _ = rl.project_points(p_lidar, K, T, dist_coeff=rl.DIST_COEFF,
                                    img_w=1920, img_h=1200)
    assert mask.sum() == uv.shape[0] > 50
    ref = np.array([_brown_conrady(p, K, rl.DIST_COEFF) for p in p_cam[mask]])
    assert np.allclose(uv, ref, atol=1e-4)
    # everything kept is inside the image and in front
    assert (uv[:, 0] >= 0).all() and (uv[:, 0] < 1920).all()
    assert (uv[:, 1] >= 0).all() and (uv[:, 1] < 1200).all()
    # and everything dropped would have been outside (or behind)
    dropped = p_cam[~mask]
    for p in dropped:
        if p[2] <= 0:
            continue
        px = _brown_conrady(p, K, rl.DIST_COEFF)
        outside = not (0 <= px[0] < 1920 and 0 <= px[1] < 1200)
        fov_x = 2 * np.degrees(np.arctan2(1920, 2 * K[0, 0])) + 10
        fov_y = 2 * np.degrees(np.arctan2(1200, 2 * K[1, 1])) + 10
        out_fov = abs(np.degrees(np.arctan2(p[0], p[2]))) >= fov_x / 2 or \
            abs(np.degrees(np.arctan2(p[1], p[2]))) >= fov_y / 2
        assert outside or out_fov


def test_fov_mask_matches_reference_points_filter():
    """Bit-for-bit replica of lidar2img.points_filter (inlined here)."""
    K, T = _synthetic_calib()
    rs = np.random.RandomState(2)
    pts = rs.uniform(-30, 30, (5000, 3))
    fov_x = 2 * np.arctan2(1920, 2 * K[0, 0]) * 180 / 3.1415926 + 10
    fov_y = 2 * np.arctan2(1200, 2 * K[1, 1]) * 180 / 3.1415926 + 10
    p_l = np.ones((pts.shape[0], 4))
    p_l[:, :3] = pts
    p_c = (T @ p_l.T).T
    xangle = np.arctan2(p_c[:, 0], p_c[:, 2]) * 180 / np.pi
    yangle = np.arctan2(p_c[:, 1], p_c[:, 2]) * 180 / np.pi
    ref = ((xangle > -fov_x / 2) & (xangle < fov_x / 2)
           & (yangle > -fov_y / 2) & (yangle < fov_y / 2))
    got = rl.fov_mask(pts, K, T, 1920, 1200)
    assert np.array_equal(got, ref) and 0 < ref.sum() < len(ref)


def test_project_scan_world_transform_and_range():
    K, T = _synthetic_calib()
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[0][:3, 3] = [100.0, 0.0, 0.0]
    poses[2][:3, 3] = [104.0, 1.0, 0.0]      # 4 m ahead, 1 m left of the first pose
    T_vel_os1 = np.eye(4)
    T_vel_os1[:3, 3] = [-0.25, 0.0, -0.09]
    calib = rl.SequenceCalib(seq_dir="", lidar="vel", K=K, T_os1_cam=T,
                             T_lidar_os1=T_vel_os1, poses=poses, img_w=1920, img_h=1200, dist=None)
    assert np.allclose(calib.T_lidar_cam, T @ T_vel_os1)
    p_cam = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 0.3], [0.0, 0.0, 80.0]])
    p_lidar = rl.transform_points(np.linalg.inv(calib.T_lidar_cam), p_cam)
    g = rl.project_scan(calib, p_lidar, index=2, first_index=0, min_range=0.5, max_range=50.0)
    assert g["mask"].tolist() == [True, False, False] and g["n_range"] == 1
    # world = inv(pose0) @ pose2 @ T_vel_os1 @ p_lidar
    T_lw = np.linalg.inv(poses[0]) @ poses[2] @ T_vel_os1
    assert np.allclose(g["xyz_world"], rl.transform_points(T_lw, p_lidar[:1]), atol=1e-5)
    assert np.allclose(g["origin"], T_lw[:3, 3], atol=1e-6)
    assert np.allclose(g["origin"], [4.0 - 0.25, 1.0, -0.09], atol=1e-6)
    assert np.allclose(g["uv"], [[960.0, 600.0]])
    # The robot is 0.5 m ahead when the image is taken: same place in the world, 0.5 m nearer in the image
    calib.image_poses = poses.copy()
    calib.image_poses[2][:3, 3] += [0.5, 0.0, 0.0]
    side = rl.transform_points(np.linalg.inv(calib.T_lidar_cam), np.array([[0.5, 0.0, 5.0]]))
    late = rl.project_scan(calib, side, index=2, min_range=0.5)
    assert np.allclose(late["xyz_world"], rl.transform_points(T_lw, side), atol=1e-5)
    ahead = (T @ np.array([1.0, 0.0, 0.0, 0.0]))[:3]
    moved = np.array([0.5, 0.0, 5.0]) - 0.5 * ahead
    assert np.allclose(late["uv"], [[960.0 + K[0, 0] * moved[0] / moved[2], 600.0 + K[1, 1] * moved[1] / moved[2]]])


def _two_releases(d):
    """The files of 2021 of a sequence in d/data and those of 2026 in d/new."""
    old = os.path.join(d, "data", "00002")
    rig, poses = os.path.join(d, "new", "calibration"), os.path.join(d, "new", "Rellis-3D", "00002")
    for folder in (old, os.path.join(rig, "00002"), poses):
        os.makedirs(folder)
    text = "%s:\n  q: {w: 0.5, x: -0.5, y: 0.5, z: -0.5}\n  t: {x: %f, y: 0.0, z: 0.0}\n"      # camera looks along x
    row = "1 0 0 %f 0 1 0 0 0 0 1 0\n"
    for path, content in ((os.path.join(old, "camera_info.txt"), "2800 2801 960 600"),
                          (os.path.join(old, "transforms.yaml"), text % (rl.TRANSFORM_KEY_OS1_CAM, 1.0)),
                          (os.path.join(old, "poses.txt"), row % 0.0 + row % 1.0),
                          (os.path.join(rig, "camera_info.txt"), "2825 2822 908 633"),
                          (os.path.join(rig, "pylon_camera_info.yaml"),
                           "distortion_coefficients: {rows: 1, cols: 5, data: [-0.1, -0.07, 0.001, -0.003, 0.0]}"),
                          (os.path.join(rig, "00002", "transforms.yaml"), text % (rl.TRANSFORM_KEY_OS1_CAM, 2.0)),
                          (os.path.join(poses, "poses_mid.txt"), row % 0.1 + row % 1.1),
                          (os.path.join(poses, "poses_image.txt"), row % 0.2 + row % 1.2)):
        with open(path, "w") as f:
            f.write(content)
    return old, os.path.join(d, "new")


def test_release_of_2026():
    with tempfile.TemporaryDirectory() as d:
        old, new = _two_releases(d)
        a = rl.load_sequence_calib(old)
        assert a.K[0, 0] == 2800 and np.array_equal(a.dist, rl.DIST_COEFF) and a.image_poses is None
        assert np.array_equal(a.at_image_time(np.ones((1, 3)), 1), np.ones((1, 3)))
        b = rl.load_sequence_calib(old, release=new)
        assert (b.img_w, b.img_h) == (rl.IMG_W, rl.IMG_H)                       # the file of the test names no size
        with open(rl.find_in_release(new, "pylon_camera_info.yaml"), "a") as f:
            f.write("\nimage_width: 1280\nimage_height: 800\n")
        c = rl.load_sequence_calib(old, release=new)
        assert (c.img_w, c.img_h) == (1280, 800) and np.array_equal(b.dist, c.dist)
        assert b.K[0, 0] == 2825 and b.K[1, 2] == 633 and np.allclose(b.dist, [-0.1, -0.07, 0.001, -0.003, 0.0])
        for calib, place in ((a, 1.0), (b, 2.0)):          # the file holds the place of the camera
            assert np.allclose(rl.transform_points(calib.T_os1_cam, np.array([[place, 0.0, 0.0]])), 0.0)
        assert np.isclose(b.poses[1, 0, 3], 1.1)
        assert np.allclose(b.at_image_time(np.zeros((1, 3)), 1), [[-0.1, 0.0, 0.0]])
        try:
            rl.load_sequence_calib(old, release=os.path.join(d, "data"))
            raise AssertionError("a folder without the release was accepted")
        except FileNotFoundError:
            pass


def test_frames_of_two_calibrations_are_not_mixed():
    """An interrupted run continues, and the index says which calibration was used."""
    import cv2
    with tempfile.TemporaryDirectory() as d:
        old, new = _two_releases(d)
        for folder in (rl.IMAGE_DIR, rl.LABEL_ID_DIR, rl.LIDAR_DIRS["os1"][0], rl.LIDAR_DIRS["os1"][1]):
            os.makedirs(os.path.join(old, folder), exist_ok=True)
        for i in range(2):
            name = f"frame{i:06d}-158179167{i}_408"
            cv2.imwrite(os.path.join(old, rl.IMAGE_DIR, name + ".jpg"), np.zeros((rl.IMG_H, rl.IMG_W, 3), np.uint8))
            cv2.imwrite(os.path.join(old, rl.LABEL_ID_DIR, name + ".png"), np.full((rl.IMG_H, rl.IMG_W), 3, np.uint8))
            scan, _ = rl.scan_paths(old, "os1", i)
            np.array([[8, 0.1 * k, 0.1, 1] for k in range(5)], dtype=np.float32).tofile(scan)
        found = os.path.join(d, "found.json")
        with open(found, "w") as f:
            f.write('{"correction": [0.5, 0, 0, 0, 0, 0], "accepted": true}')

        def run(out, frames, *options):
            return rp.main(["--data-root", os.path.join(d, "data"), "--seq", "00002", "--no-model", "--quiet",
                            "--gt-source", "image_projection", "--out", os.path.join(d, out),
                            "--max-frames", str(frames), *options])

        for out, options, key in (("plain", (), None), ("new_files", ("--release", new), "release"),
                                  ("found", ("--correction", found), "correction")):
            assert run(out, 1, *options) == 0 and run(out, 2, *options) == 0, out
            assert run(out, 2, "--check-only", *options) == 0, out
            with open(os.path.join(d, out, "index.json")) as f:
                index = json.load(f)
            assert [r["index"] for r in index["frames"]] == [0, 1] and all(r["n"] == 5 for r in index["frames"])
            assert [k for k in ("release", "correction") if k in index] == ([key] if key else []), out
            with open(os.path.join(d, out, "precompute_stats.json")) as f:
                assert d not in f.read()                    # no path of this computer in the output
            for other in ((), ("--release", new), ("--correction", found)):
                if other != options:
                    assert run(out, 2, *other) == 3, (out, other)


def test_frames_without_labels_are_kept_for_own_recordings():
    """Only the second image is annotated. Both frames go into the map, one of them has a reference."""
    import cv2
    with tempfile.TemporaryDirectory() as d:
        old, _ = _two_releases(d)
        for folder in (rl.IMAGE_DIR, rl.LABEL_ID_DIR, rl.LIDAR_DIRS["os1"][0]):
            os.makedirs(os.path.join(old, folder), exist_ok=True)
        for i in range(2):
            name = f"frame{i:06d}-158179167{i}_408"
            cv2.imwrite(os.path.join(old, rl.IMAGE_DIR, name + ".jpg"), np.zeros((rl.IMG_H, rl.IMG_W, 3), np.uint8))
            if i:
                cv2.imwrite(os.path.join(old, rl.LABEL_ID_DIR, name + ".png"), np.full((rl.IMG_H, rl.IMG_W), 3, np.uint8))
            np.array([[8, 0.1 * k, 0.1, 1] for k in range(5)], dtype=np.float32).tofile(rl.scan_paths(old, "os1", i)[0])
        for source, frames in (("image_projection", [1]), ("labeled_images", [0, 1])):
            out = os.path.join(d, source)
            assert rp.main(["--data-root", os.path.join(d, "data"), "--seq", "00002", "--no-model", "--quiet",
                            "--frames", "all", "--gt-source", source, "--out", out]) == 0
            with open(os.path.join(out, "index.json")) as f:
                index = json.load(f)
            assert [r["index"] for r in index["frames"]] == frames and index["gt_source"] == source
            for r in index["frames"]:
                gt = read_frame(os.path.join(out, r["file"]))["gt"]
                # id 3 is grass (5) in the files of RELLIS-3D and class 3 in our own
                want = rl.OFFROAD7_IGNORE_INDEX if r["index"] == 0 else 5 if source == "image_projection" else 3
                assert len(gt) == 5 and (gt == want).all()


# --- frame pairing -----------------------------------------------------------

def test_parse_frame_name_and_listing():
    assert rl.parse_frame_name("frame000104-1581624663_149.jpg") == (104, 1581624663.149)
    assert rl.parse_frame_name("/x/y/frame002177-1581797368_109.png") == (2177, 1581797368.109)
    assert rl.parse_frame_name("000104.bin") is None
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, rl.IMAGE_DIR))
        os.makedirs(os.path.join(d, rl.LABEL_ID_DIR))
        for i, s in [(0, "1581791678_408"), (1, "1581791678_508"), (2, "1581791678_608")]:
            open(os.path.join(d, rl.IMAGE_DIR, f"frame{i:06d}-{s}.jpg"), "w").close()
        open(os.path.join(d, rl.LABEL_ID_DIR, "frame000002-1581791678_608.png"), "w").close()
        open(os.path.join(d, rl.IMAGE_DIR, "README.txt"), "w").close()
        allf = rl.list_image_frames(d)
        ann = rl.list_image_frames(d, annotated_only=True)
    assert [f.index for f in allf] == [0, 1, 2]
    assert [f.index for f in ann] == [2] and ann[0].label_id.endswith(".png")
    assert abs(allf[1].stamp - 1581791678.508) < 1e-6
    b, l = rl.scan_paths(d, "vel", 2)
    assert b.endswith("vel_cloud_node_kitti_bin/000002.bin")
    assert l.endswith("vel_cloud_node_semantickitti_label_id/000002.label")
    b, l = rl.scan_paths(d, "os1", 104)
    assert b.endswith("os1_cloud_node_kitti_bin/000104.bin")


# --- plain-python runner -----------------------------------------------------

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
