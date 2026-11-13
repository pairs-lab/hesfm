"""Tests for the HELIX simulator's real-evidence bank (helix_sim_bank.py).

Needs no GPU, no checkpoint and no ScanNet data.  Two groups:

* the file contract: a synthetic bank is written and read back by a reference
  reader that is written here from the format description alone (explicit byte
  offsets, no code shared with the writer), covering the header, the array
  offsets, slot compaction, the nearest-view-per-sector policy, the top-T
  ordering and the residual;
* the geometry: projection and depth-consistency filter on a synthetic plane.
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
