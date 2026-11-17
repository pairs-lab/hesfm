"""Tests for the HELIX simulator's real-evidence bank (helix_sim_bank.py).

Needs no GPU, no checkpoint and no ScanNet data.  Groups:

* the file contract of version 1 (the sector bank): a synthetic bank is written
  and read back by a reference reader that is written here from the format
  description alone (explicit byte offsets, no code shared with the writer),
  covering the header, the array offsets, slot compaction, the
  nearest-view-per-sector policy, the top-T ordering and the residual;
* the geometry: projection and depth-consistency filter on a synthetic plane;
* version 2 (the multi-look bank): the view distance, the farthest-point
  selection (hand-made known answer, tie rules, a naive reference), the file
  contract, the two-pass build on synthetic frames, the check statistics, the
  device choice, and the fixture that the C++ reader test
  (test/test_helix_bank2.cpp) reads.
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import traceback

import numpy as np

_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from benchmark import helix_sim_bank as hb  # noqa: E402

C = 37


# ---------------------------------------------------------------------------
# reference reader: the contract, byte by byte
# ---------------------------------------------------------------------------

def _reference_read(path):
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[0:4] == b"HXBK"
    version, n, c, k, t = struct.unpack_from("<5I", raw, 4)
    off = 24
    count = np.frombuffer(raw, np.uint8, n, off)
    off += n
    dirs = np.frombuffer(raw, np.int8, n * k * 3, off)
    off += n * k * 3
    range_mm = np.frombuffer(raw, "<u2", n * k, off)
    off += n * k * 2
    cls = np.frombuffer(raw, np.uint8, n * k * t, off)
    off += n * k * t
    alpha = np.frombuffer(raw, "<f4", n * k * t, off)
    off += n * k * t * 4
    resid = np.frombuffer(raw, "<f4", n * k, off)
    off += n * k * 4
    assert off == len(raw), f"{len(raw) - off} trailing bytes"
    return {"version": version, "N": n, "C": c, "K": k, "T": t, "count": count,
            "dir": dirs, "range_mm": range_mm, "cls": cls, "alpha": alpha,
            "resid": resid}


def _dir(az_deg, elev_deg=0.0):
    az, el = np.deg2rad(az_deg), np.deg2rad(elev_deg)
    return np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                     np.sin(el)])


def _alpha_row(pairs, base=1.0):
    """A C-vector equal to ``base`` except at the given (class, value) pairs."""
    a = np.full(C, base, dtype=np.float32)
    for cls, val in pairs:
        a[cls] = val
    return a


def _offer(acc, vertex, az_deg, rng, alpha, elev_deg=0.0):
    return acc.update(np.array([vertex]), _dir(az_deg, elev_deg)[None, :],
                      np.array([rng]), alpha[None, :])


def _write(acc):
    d = tempfile.mkdtemp(prefix="hxbk_test_")
    path = os.path.join(d, "scene.bank")
    hb.write_bank(path, acc.finalize(), acc.c)
    return d, path


# ---------------------------------------------------------------------------
# file contract
# ---------------------------------------------------------------------------

def test_header_and_array_offsets():
    n = 5
    acc = hb.BankAccumulator(n, C)
    _offer(acc, 3, 10.0, 1.5, _alpha_row([(7, 9.0)]))
    d, path = _write(acc)
    r = _reference_read(path)
    assert (r["version"], r["N"], r["C"], r["K"], r["T"]) == (1, n, 37, 8, 4)
    # 24-byte header, then 1 + 24 + 16 + 32 + 128 + 32 = 233 bytes per vertex.
    assert os.path.getsize(path) == 24 + n * 233 == hb.bank_file_size(n)
    assert hb.HEADER.size == 24
    # A marker in every array of vertex 3, slot 0, found at the stated offsets.
    with open(path, "rb") as f:
        raw = f.read()
    k, t = 8, 4
    o_count = 24
    o_dir = o_count + n
    o_rng = o_dir + n * k * 3
    o_cls = o_rng + n * k * 2
    o_alpha = o_cls + n * k * t
    o_resid = o_alpha + n * k * t * 4
    assert raw[o_count + 3] == 1
    assert struct.unpack_from("<3b", raw, o_dir + 3 * k * 3) == (125, 22, 0)
    assert struct.unpack_from("<H", raw, o_rng + 3 * k * 2)[0] == 1500
    assert raw[o_cls + 3 * k * t] == 7
    assert struct.unpack_from("<f", raw, o_alpha + 3 * k * t * 4)[0] == 9.0
    assert struct.unpack_from("<f", raw, o_resid + 3 * k * 4)[0] == 33.0
    # No temp file is left behind by the atomic write.
    assert os.listdir(d) == ["scene.bank"]


def test_reader_matches_reference_reader():
    rs = np.random.RandomState(0)
    n = 40
    acc = hb.BankAccumulator(n, C)
    for _ in range(6):
        idx = rs.permutation(n)[:25]
        dirs = rs.randn(25, 3)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        acc.update(idx, dirs, rs.uniform(0.4, 6.0, 25),
                   1.0 + rs.gamma(0.5, 4.0, (25, C)).astype(np.float32))
    _, path = _write(acc)
    ref, got = _reference_read(path), hb.read_bank(path)
    for key in ("version", "N", "C", "K", "T"):
        assert ref[key] == got[key]
    for key in ("count", "dir", "range_mm", "cls", "alpha", "resid"):
        assert np.array_equal(ref[key], got[key].ravel()), key
    assert got["dir"].shape == (n, 8, 3) and got["alpha"].shape == (n, 8, 4)


def test_sector_boundaries():
    az = [0.0, 44.9, 45.0, 89.9, 90.0, 179.9, 180.0, 269.9, 270.0, 359.9, -0.1,
          -45.1]
    dirs = np.stack([_dir(a) for a in az])
    assert hb.sector_of(dirs).tolist() == [0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 6]
    # The elevation does not change the sector: only the xy azimuth counts.
    assert hb.sector_of(_dir(100.0, 60.0)[None, :]).tolist() == [2]
    assert hb.sector_of(_dir(100.0, -60.0)[None, :]).tolist() == [2]


def test_sector_keeps_the_nearest_view():
    acc = hb.BankAccumulator(2, C)
    assert _offer(acc, 0, 100.0, 2.0, _alpha_row([(1, 5.0)])) == 1
    assert _offer(acc, 0, 130.0, 1.0, _alpha_row([(2, 6.0)])) == 1   # nearer
    assert _offer(acc, 0, 110.0, 3.0, _alpha_row([(3, 7.0)])) == 0   # farther
    assert _offer(acc, 0, 95.0, 1.0, _alpha_row([(4, 8.0)])) == 0    # tie: first stays
    _, path = _write(acc)
    r = hb.read_bank(path)
    assert r["count"].tolist() == [1, 0]
    assert r["range_mm"][0, 0] == 1000
    assert r["cls"][0, 0, 0] == 2 and r["alpha"][0, 0, 0] == 6.0
    want = np.rint(_dir(130.0) * 127).astype(np.int8)
    assert np.array_equal(r["dir"][0, 0], want)


def test_slot_compaction_and_zero_padding():
    acc = hb.BankAccumulator(3, C)
    # vertex 1: sectors 5, 2 and 7, offered out of order.
    _offer(acc, 1, 5 * 45 + 10.0, 2.5, _alpha_row([(10, 4.0)]))
    _offer(acc, 1, 2 * 45 + 10.0, 1.25, _alpha_row([(11, 5.0)]))
    _offer(acc, 1, 7 * 45 + 10.0, 0.75, _alpha_row([(12, 6.0)]))
    _, path = _write(acc)
    r = hb.read_bank(path)
    assert r["count"].tolist() == [0, 3, 0]
    # Filled sectors are compacted to the front in ascending sector order.
    assert r["range_mm"][1].tolist() == [1250, 2500, 750, 0, 0, 0, 0, 0]
    assert r["cls"][1, :3, 0].tolist() == [11, 10, 12]
    for s, az in enumerate((2 * 45 + 10.0, 5 * 45 + 10.0, 7 * 45 + 10.0)):
        assert np.array_equal(r["dir"][1, s],
                              np.rint(_dir(az) * 127).astype(np.int8))
    # Unused slots and unseen vertices are all zero.
    for key in ("dir", "range_mm", "cls", "alpha", "resid"):
        assert not r[key][1, 3:].any(), key
        assert not r[key][0].any() and not r[key][2].any(), key


def test_top_t_order_and_residual():
    rs = np.random.RandomState(1)
    alpha = (1.0 + rs.gamma(0.7, 5.0, (200, C))).astype(np.float32)
    cls, top, resid = hb.top_t(alpha, 4)
    assert cls.dtype == np.uint8 and top.dtype == np.float32
    for i in range(alpha.shape[0]):
        order = np.argsort(-alpha[i], kind="stable")[:4]
        assert cls[i].tolist() == order.tolist()
        assert np.array_equal(top[i], alpha[i][order])
        assert np.all(np.diff(top[i]) <= 0)                       # descending
        total = float(alpha[i].astype(np.float64).sum())
        assert abs(float(resid[i]) - (total - float(top[i].astype(np.float64).sum()))) \
            < 1e-4 * total
        rest = np.delete(alpha[i], order).astype(np.float64).sum()
        assert abs(float(resid[i]) - rest) <= 1e-6 * rest
    # Ties keep the lower class id first; a vacuous view stores 1,1,1,1 | 33.
    cls, top, resid = hb.top_t(np.ones((1, C), np.float32), 4)
    assert cls[0].tolist() == [0, 1, 2, 3] and top[0].tolist() == [1.0] * 4
    assert resid[0] == 33.0
    cls, _, _ = hb.top_t(_alpha_row([(30, 5.0), (4, 5.0), (20, 9.0)])[None, :], 4)
    assert cls[0].tolist() == [20, 4, 30, 0]


def test_stored_view_keeps_strength_through_the_file():
    acc = hb.BankAccumulator(1, C)
    a = _alpha_row([(5, 40.0), (0, 12.5), (36, 3.0), (17, 2.0), (9, 1.5)])
    _offer(acc, 0, 200.0, 0.9, a)
    _, path = _write(acc)
    r = _reference_read(path)
    assert r["cls"][:4].tolist() == [5, 0, 36, 17]
    assert r["alpha"][:4].tolist() == [40.0, 12.5, 3.0, 2.0]
    assert r["resid"][0] == np.float32(1.5 + 32.0)
    s = float(r["alpha"][:4].sum() + r["resid"][0])
    assert abs(s - float(a.astype(np.float64).sum())) < 1e-4
    assert abs(hb.view_strength(hb.read_bank(path))[0] - s) < 1e-6


def test_range_clamp_and_direction_quantisation():
    acc = hb.BankAccumulator(2, C)
    _offer(acc, 0, 30.0, 70.0, _alpha_row([]))                  # > 65.535 m
    _offer(acc, 1, 250.0, 1.2344, _alpha_row([]), elev_deg=-35.0)
    _, path = _write(acc)
    r = hb.read_bank(path)
    assert r["range_mm"][0, 0] == 65535
    assert r["range_mm"][1, 0] == 1234
    d = r["dir"][1, 0].astype(np.float64) / 127.0
    assert abs(np.linalg.norm(d) - 1.0) < 0.02
    assert np.abs(d - _dir(250.0, -35.0)).max() <= 0.5 / 127 + 1e-9


def test_read_bank_rejects_damaged_files():
    acc = hb.BankAccumulator(2, C)
    _offer(acc, 0, 30.0, 1.0, _alpha_row([]))
    d, path = _write(acc)
    with open(path, "rb") as f:
        raw = f.read()
    for name, blob in (("magic", b"XXXX" + raw[4:]),
                       ("version", raw[:4] + struct.pack("<I", 2) + raw[8:]),
                       ("truncated", raw[:-1])):
        bad = os.path.join(d, name + ".bank")
        with open(bad, "wb") as f:
            f.write(blob)
        try:
            hb.read_bank(bad)
        except ValueError:
            continue
        raise AssertionError(f"a bank with a bad {name} was accepted")


def test_read_ply_vertices_round_trip():
    d = tempfile.mkdtemp(prefix="hxbk_ply_")
    path = os.path.join(d, "m.ply")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"),
                   ("green", "u1"), ("blue", "u1"), ("alpha", "u1"),
                   ("label", "<u2")])
    v = np.zeros(3, dtype=dt)
    v["x"], v["y"], v["z"] = [1, 2, 3], [4, 5, 6], [7, 8, 9]
    v["label"] = [1, 40, 0]
    header = ("ply\nformat binary_little_endian 1.0\ncomment test\n"
              "element vertex 3\nproperty float x\nproperty float y\n"
              "property float z\nproperty uchar red\nproperty uchar green\n"
              "property uchar blue\nproperty uchar alpha\n"
              "property ushort label\nelement face 1\n"
              "property list uchar int vertex_indices\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(v.tobytes())
        f.write(struct.pack("<B3i", 3, 0, 1, 2))
    got = hb.read_ply_vertices(path)
    assert got.shape == (3,) and got["label"].tolist() == [1, 40, 0]
    assert np.array_equal(hb.vertex_xyz(got),
                          np.array([[1, 4, 7], [2, 5, 8], [3, 6, 9]], float))


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

# Principal points chosen so that no test point projects onto an exact
# half-pixel, where np.rint would depend on the last float bit.
K_COLOR = np.array([[1170.0, 0, 647.75, 0], [0, 1170.0, 483.75, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1]])
K_DEPTH = np.array([[577.0, 0, 319.3, 0], [0, 577.0, 239.3, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1]])
COLOR_WH = (1296, 968)
DEPTH_HW = (480, 640)


def _camera_pose():
    """A camera that is neither at the origin nor axis-aligned."""
    yaw, pitch = np.deg2rad(35.0), np.deg2rad(-20.0)
    rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0],
                   [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                   [0, np.sin(pitch), np.cos(pitch)]])
    # optical frame (x right, y down, z forward) -> world (z up)
    opt = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    pose = np.eye(4)
    pose[:3, :3] = rz @ opt @ rx
    pose[:3, 3] = [1.5, -0.7, 1.3]
    return pose


def _to_world(pose, xyz_cam):
    return xyz_cam @ pose[:3, :3].T + pose[:3, 3]


def test_projection_and_depth_filter_on_a_plane():
    pose = _camera_pose()
    z0 = 2.0
    # A fronto-parallel plane at z = 2 m in the camera frame.  Its half extent
    # at that depth: colour 647.75/1170*2 = 1.107 m, 483.75/1170*2 = 0.827 m.
    xs = np.linspace(-1.5, 1.5, 31)
    ys = np.linspace(-1.2, 1.2, 25)
    gx, gy = np.meshgrid(xs, ys)
    plane_cam = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0)], axis=1)
    depth = np.full(DEPTH_HW, z0, dtype=np.float32)

    u_exp = np.rint(K_COLOR[0, 0] * plane_cam[:, 0] / z0 + K_COLOR[0, 2])
    v_exp = np.rint(K_COLOR[1, 1] * plane_cam[:, 1] / z0 + K_COLOR[1, 2])
    ud_exp = np.rint(K_DEPTH[0, 0] * plane_cam[:, 0] / z0 + K_DEPTH[0, 2])
    vd_exp = np.rint(K_DEPTH[1, 1] * plane_cam[:, 1] / z0 + K_DEPTH[1, 2])
    inside = ((u_exp >= 0) & (u_exp < 1296) & (v_exp >= 0) & (v_exp < 968)
              & (ud_exp >= 0) & (ud_exp < 640) & (vd_exp >= 0) & (vd_exp < 480))
    assert 0 < inside.sum() < inside.size       # the grid straddles the border

    idx, u, v = hb.project_vertices(_to_world(pose, plane_cam), pose, K_COLOR,
                                    K_DEPTH, depth, COLOR_WH, 0.05)
    assert np.array_equal(idx, np.nonzero(inside)[0])
    assert np.array_equal(u, u_exp[inside].astype(np.int64))
    assert np.array_equal(v, v_exp[inside].astype(np.int64))

    # Occluded: a second sheet 0.5 m behind the plane fails the depth test;
    # a sheet 0.5 m in front of it fails too (the depth map does not see it).
    for dz in (0.5, -0.5):
        sheet = plane_cam + [0.0, 0.0, dz]
        i2, _, _ = hb.project_vertices(_to_world(pose, sheet), pose, K_COLOR,
                                       K_DEPTH, depth, COLOR_WH, 0.05)
        assert i2.size == 0, dz

    # The tolerance is |dz| < 0.05 m: 4 cm passes, 6 cm fails.
    centre = np.array([[0.0, 0.0, z0]])
    for dz, want in ((0.04, 1), (-0.04, 1), (0.06, 0), (-0.06, 0)):
        i3, _, _ = hb.project_vertices(_to_world(pose, centre + [0, 0, dz]),
                                       pose, K_COLOR, K_DEPTH, depth, COLOR_WH,
                                       0.05)
        assert i3.size == want, dz

    # Invalid depth (0 and NaN) rejects the vertex that lands on that pixel.
    for bad in (0.0, np.nan):
        hole = depth.copy()
        hole[int(round(K_DEPTH[1, 2])), int(round(K_DEPTH[0, 2]))] = bad
        i4, _, _ = hb.project_vertices(_to_world(pose, centre), pose, K_COLOR,
                                       K_DEPTH, hole, COLOR_WH, 0.05)
        assert i4.size == 0

    # Behind the camera: never kept, even where the depth map would agree.
    behind = np.array([[0.0, 0.0, -z0]])
    i5, _, _ = hb.project_vertices(_to_world(pose, behind), pose, K_COLOR,
                                   K_DEPTH, depth, COLOR_WH, 0.05)
    assert i5.size == 0


def test_view_dirs_are_world_frame_unit_vectors():
    pose = _camera_pose()
    pts_cam = np.array([[0.0, 0.0, 2.0], [0.3, -0.2, 1.0], [-1.0, 0.5, 4.0]])
    world = _to_world(pose, pts_cam)
    dirs, rng = hb.view_dirs(world, pose[:3, 3])
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    assert np.allclose(rng, np.linalg.norm(pts_cam, axis=1))
    assert np.allclose(pose[:3, 3] + dirs * rng[:, None], world)
    # The optical axis of this camera points 35 deg + 90 deg in azimuth.
    az = np.rad2deg(np.arctan2(dirs[0, 1], dirs[0, 0]))
    assert abs(az - 125.0) < 1e-6
    assert hb.sector_of(dirs[:1]).tolist() == [2]


def test_accumulate_frame_two_cameras_end_to_end():
    """Two synthetic frames of one plane: slot = sector, nearer camera wins."""
    # World plane z = 0 (a floor); vertices on a small grid around the origin.
    gx, gy = np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(-0.3, 0.3, 7))
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    n = verts.shape[0]

    def look_at(eye):
        eye = np.asarray(eye, float)
        z = -eye / np.linalg.norm(eye)                 # towards the origin
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        pose = np.eye(4)
        pose[:3, :3] = np.stack([x, y, z], axis=1)
        pose[:3, 3] = eye
        return pose

    def render_depth(pose):
        """Analytic depth map of the plane z = 0 for the depth intrinsics."""
        vv, uu = np.mgrid[0:DEPTH_HW[0], 0:DEPTH_HW[1]].astype(float)
        rays = np.stack([(uu - K_DEPTH[0, 2]) / K_DEPTH[0, 0],
                         (vv - K_DEPTH[1, 2]) / K_DEPTH[1, 1],
                         np.ones_like(uu)], axis=-1)
        rw = rays @ pose[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -pose[2, 3] / rw[..., 2]
        return np.where(np.isfinite(s) & (s > 0), s, 0.0).astype(np.float32)

    acc = hb.BankAccumulator(n, C)
    calls = []

    def alpha_fn(cls_id):
        def f(u, v):
            calls.append(cls_id)
            a = np.ones((u.size, C), np.float32)
            a[:, cls_id] = 10.0 + cls_id
            return a
        return f

    # Camera A from the +x side (views travel towards -x: azimuth ~180 deg,
    # sectors 3/4), camera B from the -y side (towards +y: ~90 deg, sectors
    # 1/2), camera A2 on A's ray but twice as far.
    pose_a, pose_b = look_at([1.5, 0.0, 1.5]), look_at([0.0, -1.5, 1.5])
    pose_a2 = look_at([3.0, 0.0, 3.0])
    for pose, cls_id in ((pose_a2, 3), (pose_a, 1), (pose_b, 2)):
        seen, _ = hb.accumulate_frame(acc, verts, pose, K_COLOR, K_DEPTH,
                                      render_depth(pose), COLOR_WH, 0.05,
                                      alpha_fn(cls_id))
        assert seen == n, (cls_id, seen)
    # A frame that sees nothing must not run the network at all.
    away = look_at([1.5, 0.0, 1.5])
    away[:3, :3] = away[:3, :3] @ np.diag([1.0, -1.0, -1.0])     # look away
    seen, took = hb.accumulate_frame(acc, verts, away, K_COLOR, K_DEPTH,
                                     np.zeros(DEPTH_HW, np.float32), COLOR_WH,
                                     0.05, alpha_fn(9))
    assert (seen, took) == (0, 0) and calls == [3, 1, 2]

    _, path = _write(acc)
    r = hb.read_bank(path)
    centre = n // 2                                   # the vertex at the origin
    assert np.allclose(verts[centre], 0.0)
    assert r["count"][centre] == 2
    # slot 0 = the lower sector = camera B (azimuth 90 deg -> sector 2),
    # slot 1 = camera A (azimuth 180 deg -> sector 4); the far camera A2 lost.
    assert r["cls"][centre, 0, 0] == 2 and r["cls"][centre, 1, 0] == 1
    assert r["alpha"][centre, 0, 0] == 12.0 and r["alpha"][centre, 1, 0] == 11.0
    assert r["resid"][centre, 0] == 33.0
    want_mm = int(round(np.hypot(1.5, 1.5) * 1000))
    assert r["range_mm"][centre, :2].tolist() == [want_mm, want_mm]
    s = np.sqrt(0.5)
    assert np.array_equal(r["dir"][centre, 0],
                          np.rint(np.array([0, s, -s]) * 127).astype(np.int8))
    assert np.array_equal(r["dir"][centre, 1],
                          np.rint(np.array([-s, 0, -s]) * 127).astype(np.int8))
    # Every vertex is seen by both near cameras; none keeps the far camera.
    assert (r["count"] >= 2).all()
    filled = np.arange(8)[None, :] < r["count"][:, None]
    assert not (r["cls"][:, :, 0][filled] == 3).any()


def test_axis_alignment_moves_vertices_and_camera_together():
    """The filter result is invariant to the rigid axis alignment."""
    pose = _camera_pose()
    rs = np.random.RandomState(3)
    pts_cam = np.column_stack([rs.uniform(-0.8, 0.8, 50),
                               rs.uniform(-0.6, 0.6, 50), np.full(50, 2.0)])
    depth = np.full(DEPTH_HW, 2.0, dtype=np.float32)
    world = _to_world(pose, pts_cam)
    th = np.deg2rad(111.0)
    align = np.eye(4)
    align[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0],
                     [0, 0, 1]]
    align[:3, 3] = [-1.77, 6.5, -0.07]
    i0, u0, v0 = hb.project_vertices(world, pose, K_COLOR, K_DEPTH, depth,
                                     COLOR_WH, 0.05)
    i1, u1, v1 = hb.project_vertices(hb.transform_points(align, world),
                                     align @ pose, K_COLOR, K_DEPTH, depth,
                                     COLOR_WH, 0.05)
    assert i0.size == 50
    assert np.array_equal(i0, i1) and np.array_equal(u0, u1) and np.array_equal(v0, v1)
    d0, r0 = hb.view_dirs(world, pose[:3, 3])
    d1, r1 = hb.view_dirs(hb.transform_points(align, world), (align @ pose)[:3, 3])
    assert np.allclose(r0, r1) and np.allclose(d0 @ align[:3, :3].T, d1)


# ---------------------------------------------------------------------------
# version 2: view space
# ---------------------------------------------------------------------------

def test_view_distance_known_values():
    x, y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    assert hb.view_distance(x, 2.0, x, 2.0) == 0.0
    assert abs(hb.view_distance(x, 1.0, y, 1.0) - 90.0) < 1e-12
    assert abs(hb.view_distance(x, 1.0, -x, 1.0) - 180.0) < 1e-12
    # One octave of range counts like 45 deg, in either order.
    assert abs(hb.view_distance(x, 1.0, x, 2.0) - 45.0) < 1e-12
    assert abs(hb.view_distance(x, 2.0, x, 1.0) - 45.0) < 1e-12
    assert abs(hb.view_distance(x, 0.5, x, 2.0) - 90.0) < 1e-12
    # Both terms add up: 60 deg and half the range.
    assert abs(hb.view_distance(_dir(0.0), 3.0, _dir(60.0), 1.5) - 105.0) < 1e-9
    # A range below 1 mm counts as 1 mm.
    assert hb.view_distance(x, 0.0, x, 1e-3) == 0.0
    assert abs(hb.view_distance(x, 1e-9, x, 1.024) - 450.0) < 1e-9
    # Broadcasting: one look against many.
    dirs = np.stack([_dir(a) for a in (0.0, 30.0, 90.0)])
    d = hb.view_distance(dirs, np.array([1.0, 2.0, 4.0]), _dir(0.0), 1.0)
    assert np.allclose(d, [0.0, 75.0, 180.0])
    assert hb.VIEW_RANGE_WEIGHT_DEG == 45.0 and hb.K_LOOKS == 16


def _naive_fps(dirs, rng, k):
    """Farthest-point order with plain Python loops (the rule, restated)."""
    m = len(rng)
    first = min(range(m), key=lambda i: (rng[i], i))
    chosen = [first]
    while len(chosen) < min(k, m):
        best, best_d = None, None
        for i in range(m):
            if i in chosen:
                continue
            d = min(float(hb.view_distance(dirs[i], rng[i], dirs[c], rng[c]))
                    for c in chosen)
            if best_d is None or d > best_d:           # ties: the lowest index
                best, best_d = i, d
        chosen.append(best)
    return chosen


def test_fps_known_answer_on_a_hand_made_set():
    # Six looks in the horizontal plane: azimuth [deg], range [m].
    az = [0.0, 10.0, 20.0, 90.0, 20.0, 180.0]
    rng = np.array([2.0, 2.0, 1.0, 2.0, 4.0, 1.0])
    dirs = np.stack([_dir(a) for a in az])
    # Start: the smallest range is 1.0 at looks 2 and 5 -> the earlier one, 2.
    # From look 2 (20 deg, 1 m): 0 -> 20 + 45 = 65, 1 -> 10 + 45 = 55,
    #   3 -> 70 + 45 = 115, 4 -> 0 + 90 = 90, 5 -> 160 + 0 = 160: take 5.
    # Nearest of {2, 5}: 0 -> 65, 1 -> 55, 3 -> min(115, 135) = 115,
    #   4 -> min(90, 250) = 90: take 3.
    # Nearest of {2, 5, 3}: 0 -> min(65, 90) = 65, 1 -> min(55, 80) = 55,
    #   4 -> min(90, 115) = 90: take 4.
    # Nearest of {2, 5, 3, 4}: 0 -> min(65, 20 + 45) = 65, 1 -> 55: take 0, then 1.
    assert hb.fps_order(dirs, rng, 16).tolist() == [2, 5, 3, 4, 0, 1]
    assert hb.fps_order(dirs, rng, 4).tolist() == [2, 5, 3, 4]
    assert hb.fps_order(dirs, rng, 1).tolist() == [2]
    assert _naive_fps(dirs, rng, 16) == [2, 5, 3, 4, 0, 1]
    # One look, and no look at all.
    assert hb.fps_order(dirs[:1], rng[:1], 16).tolist() == [0]
    assert hb.fps_order(np.zeros((0, 3)), np.zeros(0), 16).tolist() == []


def test_fps_tie_rules():
    # Equal ranges: the earlier look starts.  Looks 1 and 2 are mirror images
    # (30 deg either side of look 0): an exact tie, the earlier one wins.
    dirs = np.stack([_dir(0.0), _dir(30.0), _dir(-30.0)])
    rng = np.array([1.5, 1.5, 1.5])
    assert hb.fps_order(dirs, rng, 3).tolist() == [0, 1, 2]
    assert hb.fps_order(dirs[[0, 2, 1]], rng, 3).tolist() == [0, 1, 2]
    # An exact copy of a chosen look has distance 0: it comes last, and a
    # chosen look is never taken twice.
    dirs = np.stack([_dir(0.0), _dir(0.0), _dir(50.0), _dir(0.0)])
    rng = np.array([1.0, 1.0, 1.0, 1.0])
    assert hb.fps_order(dirs, rng, 4).tolist() == [0, 2, 1, 3]
    # The nearest look starts even when it is the last frame.
    rng = np.array([3.0, 2.0, 2.5, 0.7])
    assert hb.fps_order(dirs, rng, 2).tolist()[0] == 3


def test_fps_batch_matches_a_naive_reference():
    rs = np.random.RandomState(4)
    b, m, k = 60, 23, 16
    count = rs.randint(1, m + 1, b)
    count[:3] = [1, m, k]                           # edge rows
    dirs = rs.randn(b, m, 3)
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    rng = rs.uniform(0.4, 6.0, (b, m))
    out = hb.fps_order_batch(dirs, rng, count, k)
    assert out.shape == (b, k) and out.dtype == np.int32
    for i in range(b):
        want = _naive_fps(dirs[i, :count[i]], rng[i, :count[i]], k)
        assert out[i, :len(want)].tolist() == want, i
        assert (out[i, len(want):] == -1).all()
        # The padding of a row never changes its result.
        assert hb.fps_order(dirs[i, :count[i]], rng[i, :count[i]], k).tolist() == want


# ---------------------------------------------------------------------------
# version 2: file contract
# ---------------------------------------------------------------------------

def _reference_read_v2(path):
    """Version-2 layout from the format description, byte by byte."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[0:4] == b"HXBK"
    version, n, c, k, t = struct.unpack_from("<5I", raw, 4)
    assert version == 2
    off = 24
    out = {"version": version, "N": n, "C": c, "K": k, "T": t}
    for name, dtype, per_vertex in (("count", np.uint8, 1), ("dir", np.int8, k * 3),
                                    ("range_mm", "<u2", k), ("cls", np.uint8, k * t),
                                    ("alpha", "<f4", k * t), ("resid", "<f4", k),
                                    ("frame", "<u4", k)):
        out[name] = np.frombuffer(raw, dtype, n * per_vertex, off)
        off += n * per_vertex * np.dtype(dtype).itemsize
    assert off == len(raw), f"{len(raw) - off} trailing bytes"
    return out


def _fixture_arrays():
    """The synthetic version-2 bank that the C++ reader test reads.

    Integer formulas only, restated in test/test_helix_bank2.cpp (fixtureLook):
    vertex i, slot j < count[i], top class t.
    """
    n, k, t = 3, 16, 4
    count = np.array([16, 5, 0], dtype=np.uint8)
    arrays = {"count": count,
              "dir": np.zeros((n, k, 3), np.int8),
              "range_mm": np.zeros((n, k), np.uint16),
              "cls": np.zeros((n, k, t), np.uint8),
              "alpha": np.zeros((n, k, t), np.float32),
              "resid": np.zeros((n, k), np.float32),
              "frame": np.zeros((n, k), np.uint32)}
    for i in range(n):
        for j in range(int(count[i])):
            arrays["dir"][i, j] = [(37 * j + 11 * i) % 201 - 100,
                                   (53 * j + 29 * i + 7) % 201 - 100,
                                   (71 * j + 5 * i + 60) % 201 - 100]
            arrays["range_mm"][i, j] = 400 + 137 * j + 1000 * i
            arrays["resid"][i, j] = 33.0 + 0.125 * j + i
            arrays["frame"][i, j] = 70000 * i + 17 * j + 3
            for c in range(t):
                arrays["cls"][i, j, c] = (5 * i + 3 * j + 7 * c) % 37
                arrays["alpha"][i, j, c] = 20.5 - 2.25 * c + 0.5 * j + i
    return arrays


def _write_v2(arrays):
    d = tempfile.mkdtemp(prefix="hxbk2_test_")
    path = os.path.join(d, "scene.bank")
    hb.write_bank(path, arrays, C, hb.VERSION_MULTI_LOOK)
    return d, path


def test_v2_header_and_array_offsets():
    arrays = _fixture_arrays()
    n, k, t = 3, 16, 4
    d, path = _write_v2(arrays)
    with open(path, "rb") as f:
        raw = f.read()
    assert struct.unpack_from("<4s5I", raw, 0) == (b"HXBK", 2, n, 37, k, t)
    # 24-byte header, then 1 + 16 * (3 + 2 + 4 + 16 + 4 + 4) = 529 bytes per vertex.
    assert len(raw) == 24 + n * 529
    assert hb.bank_file_size(n, k, t, 2) == len(raw)
    assert hb.bank_file_size(78769, 16, 4, 2) == 24 + 529 * 78769
    assert hb.bank_file_size(n) == 24 + n * 233               # version 1 default
    o_count = 24
    o_dir = o_count + n
    o_rng = o_dir + n * k * 3
    o_cls = o_rng + n * k * 2
    o_alpha = o_cls + n * k * t
    o_resid = o_alpha + n * k * t * 4
    o_frame = o_resid + n * k * 4
    assert o_frame + n * k * 4 == len(raw)
    i, j = 1, 4                                               # vertex 1, slot 4
    v = i * k + j
    assert raw[o_count:o_count + n] == bytes([16, 5, 0])
    assert struct.unpack_from("<3b", raw, o_dir + v * 3) == (
        (37 * j + 11 * i) % 201 - 100, (53 * j + 29 * i + 7) % 201 - 100,
        (71 * j + 5 * i + 60) % 201 - 100)
    assert struct.unpack_from("<H", raw, o_rng + v * 2)[0] == 400 + 137 * j + 1000
    assert list(raw[o_cls + v * t:o_cls + v * t + t]) == [
        (5 + 3 * j + 7 * c) % 37 for c in range(t)]
    assert struct.unpack_from("<4f", raw, o_alpha + v * t * 4) == tuple(
        20.5 - 2.25 * c + 0.5 * j + 1 for c in range(t))
    assert struct.unpack_from("<f", raw, o_resid + v * 4)[0] == 33.0 + 0.125 * j + 1
    assert struct.unpack_from("<I", raw, o_frame + v * 4)[0] == 70000 + 17 * j + 3
    assert os.listdir(d) == ["scene.bank"]


def test_v2_reader_round_trip_and_version_detection():
    arrays = _fixture_arrays()
    _, path = _write_v2(arrays)
    got, ref = hb.read_bank(path), _reference_read_v2(path)
    assert (got["version"], got["N"], got["C"], got["K"], got["T"]) == (2, 3, 37, 16, 4)
    for key in ("count", "dir", "range_mm", "cls", "alpha", "resid", "frame"):
        assert np.array_equal(got[key], arrays[key]), key
        assert np.array_equal(got[key].ravel(), ref[key]), key
    assert got["frame"].dtype == np.dtype("<u4") and got["frame"][2].max() == 0
    # A version-1 file has no frame array and reads as version 1.
    acc = hb.BankAccumulator(2, C)
    _offer(acc, 0, 30.0, 1.0, _alpha_row([(3, 9.0)]))
    _, path1 = _write(acc)
    one = hb.read_bank(path1)
    assert one["version"] == 1 and one["K"] == 8 and "frame" not in one
    # The writer takes K from the arrays (1..64 for version 2).
    small = {k_: (v if k_ == "count" else v[:, :4]) for k_, v in arrays.items()}
    small["count"] = np.minimum(arrays["count"], 4).astype(np.uint8)
    _, path4 = _write_v2(small)
    four = hb.read_bank(path4)
    assert four["K"] == 4 and os.path.getsize(path4) == 24 + 3 * (1 + 33 * 4)
    assert np.array_equal(four["frame"], arrays["frame"][:, :4])


def test_v1_bytes_are_what_the_format_says():
    """The version-1 writer still produces the round-1 layout, bit for bit."""
    acc = hb.BankAccumulator(2, C)
    _offer(acc, 1, 100.0, 2.5, _alpha_row([(7, 9.0), (2, 3.0)]))
    arrays = acc.finalize()
    _, path = _write(acc)
    want = struct.pack("<4s5I", b"HXBK", 1, 2, 37, 8, 4)
    for name, dtype in (("count", "u1"), ("dir", "i1"), ("range_mm", "<u2"),
                        ("cls", "u1"), ("alpha", "<f4"), ("resid", "<f4")):
        want += np.ascontiguousarray(arrays[name], dtype=dtype).tobytes()
    with open(path, "rb") as f:
        assert f.read() == want
    assert "frame" not in arrays


def test_read_bank_rejects_damaged_v2_files():
    d, path = _write_v2(_fixture_arrays())
    with open(path, "rb") as f:
        raw = f.read()
    cases = (("version3", raw[:4] + struct.pack("<I", 3) + raw[8:]),
             ("as_version1", raw[:4] + struct.pack("<I", 1) + raw[8:]),
             ("k0", raw[:16] + struct.pack("<I", 0) + raw[20:]),
             ("k65", raw[:16] + struct.pack("<I", 65) + raw[20:]),
             ("truncated", raw[:-4]), ("longer", raw + b"\0"))
    for name, blob in cases:
        bad = os.path.join(d, name + ".bank")
        with open(bad, "wb") as f:
            f.write(blob)
        try:
            hb.read_bank(bad)
        except ValueError:
            continue
        raise AssertionError(f"a damaged version-2 bank ({name}) was accepted")
    for version, k in ((3, 16), (2, 65), (2, 0)):
        arrays = _fixture_arrays()
        if k != 16:
            arrays = {k_: (v if k_ == "count" else np.zeros(
                (3, k) + v.shape[2:], v.dtype)) for k_, v in arrays.items()}
            arrays["count"] = np.zeros(3, np.uint8)
        try:
            hb.write_bank(os.path.join(d, "w.bank"), arrays, C, version)
        except ValueError:
            continue
        raise AssertionError(f"write_bank took version {version} K {k}")


# ---------------------------------------------------------------------------
# version 2: the two-pass build on synthetic frames
# ---------------------------------------------------------------------------

def _look_at(eye):
    eye = np.asarray(eye, float)
    z = -eye / np.linalg.norm(eye)                     # towards the origin
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, y, z], axis=1)
    pose[:3, 3] = eye
    return pose


def _floor_depth(pose):
    """Analytic depth map of the plane z = 0 for the depth intrinsics."""
    vv, uu = np.mgrid[0:DEPTH_HW[0], 0:DEPTH_HW[1]].astype(float)
    rays = np.stack([(uu - K_DEPTH[0, 2]) / K_DEPTH[0, 0],
                     (vv - K_DEPTH[1, 2]) / K_DEPTH[1, 1],
                     np.ones_like(uu)], axis=-1)
    rw = rays @ pose[:3, :3].T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -pose[2, 3] / rw[..., 2]
    return np.where(np.isfinite(s) & (s > 0), s, 0.0).astype(np.float32)


def _floor_scene():
    """A small floor patch and three cameras: frame id -> pose.

    Frame 5 looks from the +x side, frame 9 from the -y side at the same
    distance, frame 3 from the +x side again but twice as far.
    """
    gx, gy = np.meshgrid(np.linspace(-0.3, 0.3, 7), np.linspace(-0.3, 0.3, 7))
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    poses = {3: _look_at([3.0, 0.0, 3.0]), 5: _look_at([1.5, 0.0, 1.5]),
             9: _look_at([0.0, -1.5, 1.5])}
    return verts, poses


def _frame_alpha(frame, u, v):
    """Fake network: the class tells the frame, the value tells the pixel."""
    a = np.ones((u.size, C), np.float32)
    a[:, frame] = 100.0 + (u % 64) + (v % 64) / 64.0
    return a


def _build_v2(verts, poses, k, batch_looks=hb.FPS_BATCH_LOOKS, drop=()):
    """collect -> select -> store, as build_scan_v2 does it."""
    col = hb.LookCollector(verts.shape[0])
    for frame in sorted(poses):
        seen = hb.collect_frame(col, frame, verts, poses[frame], K_COLOR, K_DEPTH,
                                _floor_depth(poses[frame]), COLOR_WH, 0.05)
        assert seen == verts.shape[0], (frame, seen)
    sel = col.select(verts, C, k, batch_looks=batch_looks)
    calls = []
    for frame, vertices, slots in sel.frame_groups():
        calls.append(frame)
        if frame in drop:
            continue
        hb.store_frame(sel, col, frame, vertices, slots,
                       lambda u, v, _f=frame: _frame_alpha(_f, u, v))
    return col, sel, calls


def test_two_pass_build_end_to_end():
    verts, poses = _floor_scene()
    n = verts.shape[0]
    col, sel, calls = _build_v2(verts, poses, 3)
    assert col.frames == [3, 5, 9] and col.num_looks == 3 * n
    assert calls == [3, 5, 9]                          # one network run per frame
    assert sel.real_count.tolist() == [3] * n
    d, path = _write_v2(sel.finalize())
    r = hb.read_bank(path)
    assert (r["version"], r["K"]) == (2, 3) and r["count"].tolist() == [3] * n

    # The vertex at the origin: frames 5 and 9 are equally near (the earlier
    # one starts), frame 9 is 60 deg away from frame 5 and frame 3 only one
    # octave (45), so the order is 5, 9, 3.
    centre = n // 2
    assert np.allclose(verts[centre], 0.0)
    assert r["frame"][centre].tolist() == [5, 9, 3]
    assert r["cls"][centre, :, 0].tolist() == [5, 9, 3]
    near = int(round(np.hypot(1.5, 1.5) * 1000))
    far = int(round(np.hypot(3.0, 3.0) * 1000))
    assert r["range_mm"][centre].tolist() == [near, near, far]
    s = np.sqrt(0.5)
    for slot, want in enumerate(([-s, 0, -s], [0, s, -s], [-s, 0, -s])):
        assert np.array_equal(r["dir"][centre, slot],
                              np.rint(np.array(want) * 127).astype(np.int8))

    # Every stored look: direction and range of ITS frame, alpha read at the
    # pixel where that frame sees the vertex, slot 0 the nearest look.
    for frame, pose in poses.items():
        idx, u, v = hb.project_vertices(verts, pose, K_COLOR, K_DEPTH,
                                        _floor_depth(pose), COLOR_WH, 0.05)
        assert np.array_equal(idx, np.arange(n))
        dirs, rng = hb.view_dirs(verts, pose[:3, 3])
        vi, si = np.nonzero(r["frame"] == frame)
        assert vi.size == n                            # every vertex keeps it
        assert np.array_equal(r["cls"][vi, si, 0], np.full(n, frame))
        assert np.array_equal(r["alpha"][vi, si, 0],
                              (100.0 + (u[vi] % 64) + (v[vi] % 64) / 64.0
                               ).astype(np.float32))
        assert np.array_equal(r["resid"][vi, si], np.full(n, 33.0, np.float32))
        assert np.array_equal(r["range_mm"][vi, si],
                              np.rint(rng[vi] * 1000).astype(np.uint16))
        assert np.array_equal(r["dir"][vi, si],
                              np.rint(dirs[vi] * 127).astype(np.int8))
    assert (r["range_mm"][:, 0] == r["range_mm"].min(axis=1)).all()

    # K = 2 keeps the first two looks of the same order; K = 1 the nearest.
    _, sel2, _ = _build_v2(verts, poses, 2)
    two = sel2.finalize()
    assert np.array_equal(two["frame"], r["frame"][:, :2])
    assert np.array_equal(two["alpha"], r["alpha"][:, :2])
    _, sel1, calls1 = _build_v2(verts, poses, 1)
    assert np.array_equal(sel1.finalize()["frame"], r["frame"][:, :1])
    assert set(calls1) <= {5, 9}                       # frame 3 is never nearest

    # The selection is the documented rule on every vertex.
    for vertex in range(n):
        looks = [hb.view_dirs(verts[vertex][None, :], poses[f][:3, 3])
                 for f in (3, 5, 9)]
        order = _naive_fps(np.stack([d_[0] for d_, _ in looks]),
                           np.array([r_[0] for _, r_ in looks]), 3)
        assert r["frame"][vertex].tolist() == [(3, 5, 9)[o] for o in order], vertex


def test_two_pass_build_is_deterministic():
    verts, poses = _floor_scene()
    blobs = []
    for batch in (hb.FPS_BATCH_LOOKS, hb.FPS_BATCH_LOOKS, 7, 1):
        _, sel, _ = _build_v2(verts, poses, 16, batch_looks=batch)
        _, path = _write_v2(sel.finalize())
        with open(path, "rb") as f:
            blobs.append(f.read())
    # Same bytes on a rebuild, and for any batch size of the selection.
    assert blobs[0] == blobs[1] == blobs[2] == blobs[3]
    r = hb.read_bank(path)
    assert r["K"] == 16 and r["count"].tolist() == [3] * verts.shape[0]
    filled = np.arange(16)[None, :] < r["count"][:, None]
    for key in ("dir", "range_mm", "cls", "alpha", "resid", "frame"):
        assert not r[key][~filled].any(), key          # unused slots are zero


def test_frame_without_colour_loses_its_looks():
    verts, poses = _floor_scene()
    n = verts.shape[0]
    _, full, _ = _build_v2(verts, poses, 3)
    _, sel, calls = _build_v2(verts, poses, 3, drop=(9,))
    assert calls == [3, 5, 9]
    a, b = full.finalize(), sel.finalize()
    assert b["count"].tolist() == [2] * n
    centre = n // 2
    assert a["frame"][centre].tolist() == [5, 9, 3]
    assert b["frame"][centre].tolist() == [5, 3, 0]    # the others move up
    assert b["cls"][centre, :, 0].tolist() == [5, 3, 0]
    for key in ("dir", "range_mm", "cls", "alpha", "resid", "frame"):
        assert not b[key][:, 2].any(), key
    keep = a["frame"] != 9
    assert np.array_equal(b["alpha"][:, :2].reshape(n, -1),
                          a["alpha"][keep].reshape(n, -1))


def test_collector_input_rules():
    col = hb.LookCollector(10)
    col.add(4, [0, 0, 1], np.array([1, 3]), np.array([10, 11]), np.array([20, 21]))
    col.add(6, [0, 0, 1], np.array([], dtype=np.int64), np.array([]), np.array([]))
    assert col.frames == [4] and col.num_looks == 2    # an empty frame is no frame
    u, v = col.pixels_of(4, np.array([3]))
    assert (u.tolist(), v.tolist()) == ([11], [21])
    for args in ((4, [1, 2]), (3, [1, 2]),             # frames must ascend
                 (7, [2, 1]), (7, [2, 2])):            # vertices ascending, unique
        try:
            col.add(args[0], [0, 0, 1], np.array(args[1]), np.array([1, 2]),
                    np.array([1, 2]))
        except ValueError:
            continue
        raise AssertionError(f"LookCollector.add accepted {args}")
    for frame, vertices in ((5, [1]), (4, [2]), (4, [9])):
        try:
            col.pixels_of(frame, np.array(vertices))
        except KeyError:
            continue
        raise AssertionError(f"pixels_of answered {frame} {vertices}")
    try:
        col.select(np.zeros((10, 3)), C, 65)
    except ValueError:
        pass
    else:
        raise AssertionError("K = 65 was accepted")
    assert hb.LookCollector(4).select(np.zeros((4, 3)), C).count.tolist() == [0] * 4


# ---------------------------------------------------------------------------
# version 2: check statistics, device, command line
# ---------------------------------------------------------------------------

def _bank_dict(count, k=16):
    n = len(count)
    return {"version": 2, "N": n, "C": C, "K": k, "T": 4,
            "count": np.asarray(count, np.uint8),
            "dir": np.zeros((n, k, 3), np.int8),
            "range_mm": np.zeros((n, k), np.uint16),
            "cls": np.zeros((n, k, 4), np.uint8),
            "alpha": np.zeros((n, k, 4), np.float32),
            "resid": np.zeros((n, k), np.float32),
            "frame": np.zeros((n, k), np.uint32)}


def _set_look(bank, vertex, slot, top_class, top_alpha, range_mm=1000,
              direction=(127, 0, 0)):
    others = [c for c in range(C) if c != top_class][:3]
    bank["cls"][vertex, slot] = [top_class] + others
    bank["alpha"][vertex, slot] = [top_alpha, 1.0, 1.0, 1.0]
    bank["resid"][vertex, slot] = 33.0                 # 33 classes at alpha 1
    bank["range_mm"][vertex, slot] = range_mm
    bank["dir"][vertex, slot] = direction


def test_multi_look_accuracy_known_answer():
    bank = _bank_dict([8, 8, 3, 8, 9])
    gt = np.array([5, 2, 5, 255, 4])
    # Vertex 0: the nearest look is wrong and weak, the seven others agree.
    _set_look(bank, 0, 0, 7, 2.0, range_mm=900)
    for slot in range(1, 8):
        _set_look(bank, 0, slot, 5, 3.0, range_mm=1000 + slot)
    # Vertex 1: the nearest look is right and strong, the others wrong and weak.
    _set_look(bank, 1, 0, 2, 50.0, range_mm=500)
    for slot in range(1, 8):
        _set_look(bank, 1, slot, 9, 2.0, range_mm=600 + slot)
    # Vertex 2 has too few looks, vertex 3 no label: both are left out.
    for slot in range(3):
        _set_look(bank, 2, slot, 5, 9.0)
    for slot in range(8):
        _set_look(bank, 3, slot, 1, 9.0)
    # Vertex 4: nine looks, right only from the fifth on, each stronger; the
    # nearest look is slot 6, not slot 0.
    for slot in range(9):
        _set_look(bank, 4, slot, 4 if slot >= 4 else 6, 2.0 + slot,
                  range_mm=2000 - 100 * slot if slot <= 6 else 3000)
    res = hb.multi_look_accuracy(bank, gt)
    assert res["min_looks"] == 8 and res["vertices"] == 3
    assert abs(res["nearest_look"] - 2.0 / 3.0) < 1e-12        # vertices 1 and 4
    assert abs(res["look_mean"] - (7 + 1 + 5) / 25.0) < 1e-12
    # Evidence = alpha - 1.  Vertex 0: 1 on class 7 against 2 per look on 5.
    # Vertex 1: 49 on class 2 against 1 per look on 9.  Vertex 4: class 6 gets
    # 1 + 2 + 3 + 4 = 10 from the first four looks, class 4 gets 5, 6, 7, 8
    # from the next four (26 after eight looks) and 9 more from the ninth.
    assert abs(res["fused_2"] - 2.0 / 3.0) < 1e-12
    assert abs(res["fused_4"] - 2.0 / 3.0) < 1e-12
    assert res["fused_8"] == 1.0 and res["fused_all"] == 1.0
    # Nobody qualifies: every value is None.
    none = hb.multi_look_accuracy(bank, gt, min_looks=10)
    assert none["vertices"] == 0 and none["fused_all"] is None
    # A k above the looks a bank can hold is reported as None.
    wide = hb.multi_look_accuracy(bank, gt, min_looks=8, ks=(2, 32))
    assert wide["fused_32"] is None and wide["fused_2"] is not None


def test_look_spread_known_answer():
    bank = _bank_dict([2, 3, 1, 0])
    # Vertex 0: 90 deg apart, 1 m and 2 m: 90 + 45 = 135 either way.
    _set_look(bank, 0, 0, 1, 5.0, range_mm=1000, direction=(127, 0, 0))
    _set_look(bank, 0, 1, 1, 5.0, range_mm=2000, direction=(0, 127, 0))
    # Vertex 1: one direction, ranges 1, 2 and 4 m: 45, 45, 90.
    for slot, mm in enumerate((1000, 2000, 4000)):
        _set_look(bank, 1, slot, 1, 5.0, range_mm=mm, direction=(0, 0, -127))
    _set_look(bank, 2, 0, 1, 5.0)                      # a single look: no spread
    res = hb.look_spread(bank, chunk=1)
    assert res["vertices"] == 2
    assert np.allclose([res["diameter_d"]["p10"], res["diameter_d"]["p90"]],
                       [90.0 + 4.5, 135.0 - 4.5])
    assert abs(res["diameter_d"]["median"] - 112.5) < 1e-9
    # Nearest other look: 135 at vertex 0, (45 + 45 + 45) / 3 at vertex 1.
    assert abs(res["nearest_look_d"]["median"] - 90.0) < 1e-9
    assert abs(res["angle_max_deg"]["median"] - 45.0) < 1e-9   # 90 and 0
    assert abs(res["range_ratio_max"]["median"] - 3.0) < 1e-9  # 2 and 4
    empty = hb.look_spread(_bank_dict([1, 0]))
    assert empty["vertices"] == 0 and empty["diameter_d"] is None


def test_pick_device():
    assert hb.pick_device("cuda:0", 3.0, None) == ("cuda:0", "as requested")
    assert hb.pick_device("cpu", 3.0, 9000)[0] == "cpu"
    assert hb.pick_device("auto", 3.0, 3072)[0] == "cuda:0"    # exactly 3 GiB
    assert hb.pick_device("auto", 3.0, 3071)[0] == "cpu"
    assert hb.pick_device("auto", 3.0, 0)[0] == "cpu"
    device, why = hb.pick_device("auto", 3.0, None)
    assert device == "cpu" and "unknown" in why
    assert hb.pick_device("auto", 0.5, 600)[0] == "cuda:0"


def test_command_line_defaults_per_format():
    saved = os.environ.pop("HELIX_SIM_BANK", None)
    try:
        two = hb.parse_args(["--scenes", "s"])
        assert (two.format, two.frame_step, two.looks, two.device) == (2, 1, 16, "auto")
        assert two.bank_dir.endswith(os.path.join("helix_sim", "bank2"))
        one = hb.parse_args(["--scenes", "s", "--format", "1"])
        assert (one.format, one.frame_step) == (1, 10)
        assert one.bank_dir.endswith(os.path.join("helix_sim", "bank"))
        given = hb.parse_args(["--scenes", "s", "--frame-step", "4", "--bank-dir",
                               "/x/y", "--looks", "8", "--device", "cpu"])
        assert (given.frame_step, given.bank_dir, given.looks, given.device) == (
            4, "/x/y", 8, "cpu")
        os.environ["HELIX_SIM_BANK"] = "/some/where"
        assert hb.parse_args(["--scenes", "s"]).bank_dir == "/some/where"
        assert hb.parse_args(["--scenes", "s", "--format", "1"]).bank_dir == "/some/where"
    finally:
        os.environ.pop("HELIX_SIM_BANK", None)
        if saved is not None:
            os.environ["HELIX_SIM_BANK"] = saved


def test_build_never_overwrites_a_bank_of_the_other_format():
    d, path = _write_v2(_fixture_arrays())
    os.rename(path, os.path.join(d, "sceneX.bank"))
    acc = hb.BankAccumulator(2, C)
    _offer(acc, 0, 30.0, 1.0, _alpha_row([]))
    hb.write_bank(os.path.join(d, "sceneY.bank"), acc.finalize(), C)
    before = {name: open(os.path.join(d, name), "rb").read()
              for name in ("sceneX.bank", "sceneY.bank")}
    ckpt = os.path.join(d, "fake.pth")                 # only its hash is taken
    with open(ckpt, "wb") as f:
        f.write(b"not a checkpoint")
    # Refused before any model is built, with and without --force.
    for fmt, scan in (("1", "sceneX"), ("2", "sceneY")):
        for force in ([], ["--force"]):
            rc = hb.main(["--format", fmt, "--scenes", scan, "--bank-dir", d,
                          "--checkpoint", ckpt] + force)
            assert rc == 3, (fmt, scan, force)
    for name, blob in before.items():
        with open(os.path.join(d, name), "rb") as f:
            assert f.read() == blob, name


def test_cpp_fixture_matches_the_python_writer():
    """test/test_helix_bank2.cpp embeds the bytes of this very bank: the C++
    reader test is a round trip from the Python writer."""
    _, path = _write_v2(_fixture_arrays())
    with open(path, "rb") as f:
        mine = f.read().hex()
    cpp = os.path.join(os.path.dirname(_SCRIPTS), "test", "test_helix_bank2.cpp")
    if not os.path.isfile(cpp):
        print("  (no test/test_helix_bank2.cpp next to scripts/: not compared)")
        return
    with open(cpp, "r") as f:
        text = f.read()
    begin = text.index("// BEGIN PYTHON FIXTURE")
    end = text.index("// END PYTHON FIXTURE")
    embedded = "".join(part for line in text[begin:end].splitlines()
                       for part in line.split('"')[1::2])
    assert embedded == mine, "regenerate the fixture in test/test_helix_bank2.cpp"


def fixture_hex_lines(width: int = 96):
    """The C++ string pieces of the fixture (for regenerating the test)."""
    _, path = _write_v2(_fixture_arrays())
    with open(path, "rb") as f:
        text = f.read().hex()
    return ['    "%s"' % text[i:i + width] for i in range(0, len(text), width)]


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
    if sys.argv[1:] == ["--print-fixture"]:
        print("\n".join(fixture_hex_lines()))
        sys.exit(0)
    sys.exit(_main())
