"""Round-trip tests for the .hbf frame format and index.json."""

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

from benchmark import frame_format as ff  # noqa: E402


def _random_frame(n=1234, c=7, seed=0):
    rs = np.random.RandomState(seed)
    xyz = rs.uniform(-50, 50, (n, 3)).astype(np.float32)
    alpha = (1.0 + rs.gamma(2.0, 3.0, (n, c))).astype(np.float32)
    gt = rs.randint(0, c, n).astype(np.uint8)
    gt[::13] = 255
    rgb = rs.randint(0, 256, (n, 3)).astype(np.uint8)
    return xyz, alpha, gt, rgb


def test_roundtrip():
    xyz, alpha, gt, rgb = _random_frame()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, ff.frame_filename(104))
        nbytes = ff.write_frame(p, xyz, alpha, gt, rgb, origin=[1.5, -2.0, 0.25],
                                frame_index=104, timestamp=1581624663.149)
        assert os.path.getsize(p) == nbytes == ff.HEADER_SIZE + ff.body_size(1234, 7)
        assert not os.path.exists(p + ".tmp")
        h = ff.read_header(p)
        fr = ff.read_frame(p)
    assert h["n"] == 1234 and h["c"] == 7 and h["frame_index"] == 104
    assert fr["n"] == 1234 and fr["c"] == 7 and fr["frame_index"] == 104
    assert abs(fr["timestamp"] - 1581624663.149) < 1e-9
    assert np.allclose(fr["origin"], np.float32([1.5, -2.0, 0.25]))
    assert np.array_equal(fr["xyz"], xyz) and fr["xyz"].dtype == np.float32
    assert np.array_equal(fr["alpha"], alpha) and fr["alpha"].dtype == np.float32
    assert np.array_equal(fr["gt"], gt) and np.array_equal(fr["rgb"], rgb)


def test_header_layout_is_36_bytes_little_endian():
    assert ff.HEADER_SIZE == 36
    xyz, alpha, gt, rgb = _random_frame(n=2, c=3)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.hbf")
        ff.write_frame(p, xyz, alpha, gt, rgb, [0, 0, 0], 7, 0.7)
        with open(p, "rb") as f:
            raw = f.read()
    assert raw[:4] == b"HBF1"
    n, c, idx = struct.unpack_from("<III", raw, 4)
    ts, = struct.unpack_from("<d", raw, 16)
    assert (n, c, idx) == (2, 3, 7) and abs(ts - 0.7) < 1e-12
    # xyz starts right after the 36-byte header, as float32 LE
    assert np.frombuffer(raw, "<f4", 3, 36).tolist() == xyz[0].tolist()


def test_alpha_clipped_and_rgb_optional():
    xyz, alpha, gt, _ = _random_frame(n=10)
    alpha[0, 0] = 0.9995
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.hbf")
        ff.write_frame(p, xyz, alpha, gt, None, [0, 0, 0], 0, 0.0)
        fr = ff.read_frame(p)
    assert fr["alpha"][0, 0] == 1.0 and (fr["alpha"] >= 1).all()
    assert fr["rgb"].shape == (10, 3) and not fr["rgb"].any()


def test_empty_frame():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.hbf")
        ff.write_frame(p, np.zeros((0, 3)), np.zeros((0, 7)), np.zeros(0, np.uint8),
                       None, [0, 0, 0], 3, 0.3)
        fr = ff.read_frame(p)
    assert fr["n"] == 0 and fr["xyz"].shape == (0, 3) and fr["alpha"].shape == (0, 7)


def test_bad_inputs_raise():
    xyz, alpha, gt, rgb = _random_frame(n=5)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.hbf")
        for bad in (dict(alpha=alpha[:4]), dict(gt=gt[:4]), dict(rgb=rgb[:4]),
                    dict(xyz=xyz[:, :2])):
            kw = dict(xyz=xyz, alpha=alpha, gt=gt, rgb=rgb)
            kw.update(bad)
            try:
                ff.write_frame(p, origin=[0, 0, 0], frame_index=0, timestamp=0.0, **kw)
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {list(bad)}")
        with open(p, "wb") as f:
            f.write(b"XXXX" + b"\0" * 40)
        try:
            ff.read_frame(p)
        except ValueError as e:
            assert "magic" in str(e)
        else:
            raise AssertionError("bad magic accepted")
        ff.write_frame(p, xyz, alpha, gt, rgb, [0, 0, 0], 0, 0.0)
        with open(p, "ab") as f:
            f.write(b"\0")
        try:
            ff.read_frame(p)
        except ValueError:
            pass
        else:
            raise AssertionError("size mismatch accepted")


def test_index_roundtrip():
    frames = [{"file": "000104.hbf", "index": 104, "n": 12345},
              {"file": "000106.hbf", "index": 106, "n": 12000}]
    idx = ff.make_index("00004", "vel", 7, ["a"] * 7, "/x/y/best.pth", frames,
                        scale=0.5, min_range=0.5)
    assert idx["checkpoint"] == "best.pth" and idx["world_frame"] == "first-pose-of-sequence"
    assert list(idx)[:7] == ["sequence", "lidar", "num_classes", "class_names",
                             "checkpoint", "world_frame", "frames"]
    with tempfile.TemporaryDirectory() as d:
        path = ff.write_index(d, idx)
        assert path == os.path.join(d, "index.json")
        got = ff.read_index(d)
        assert ff.read_index(path) == got
    assert got == idx and got["frames"][1]["index"] == 106 and got["scale"] == 0.5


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
