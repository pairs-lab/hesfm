#!/usr/bin/env python3
"""Reader for ScanNet's .sens container.

ScanNet ships each scan as one binary .sens holding the RGB stream, the depth
stream, the per-frame camera poses and the intrinsics. Nothing else in this repo
could read it, which is what blocked the indoor mapping table.

Layout, little-endian, from the official SensReader:

    uint32   version (4)
    uint64   strlen, char[strlen]   sensor name
    float[16] intrinsic_color       row-major 4x4
    float[16] extrinsic_color
    float[16] intrinsic_depth
    float[16] extrinsic_depth
    uint32   color_compression      0 raw, 1 png, 2 jpeg
    uint32   depth_compression      0 raw_ushort, 1 zlib_ushort, 2 occi_ushort
    uint32   color_width, color_height
    uint32   depth_width, depth_height
    float    depth_shift            depth units per metre (1000 = mm)
    uint64   num_frames
    then per frame:
        float[16] camera_to_world   row-major 4x4
        uint64    timestamp_color
        uint64    timestamp_depth
        uint64    color_size_bytes
        uint64    depth_size_bytes
        byte[color_size_bytes]
        byte[depth_size_bytes]

A pose row of all-inf marks a frame the ScanNet reconstruction failed to
localise. Those frames are unusable for mapping and are reported, never silently
kept, because a bad pose corrupts the map rather than just adding noise.
"""
from __future__ import annotations

import os
import struct
import zlib
from typing import Iterator, Optional

import numpy as np

# The two enums DIFFER, and they are easy to confuse: code 1 means png for colour
# but zlib for depth. Verified against a real file, whose depth payload carries a
# zlib header (0x78 0x5e) and inflates to exactly depth_width*depth_height*2 bytes
# while the header reports compression code 1.
COMPRESSION_COLOR = {0: "raw", 1: "png", 2: "jpeg"}
COMPRESSION_DEPTH = {0: "raw_ushort", 1: "zlib_ushort", 2: "occi_ushort"}


class SensFrame:
    __slots__ = ("pose", "color_bytes", "depth_bytes", "index",
                 "stamp_color_us", "stamp_depth_us")

    def __init__(self, index, pose, color_bytes, depth_bytes,
                 stamp_color_us=0, stamp_depth_us=0):
        self.index = index
        self.pose = pose
        self.color_bytes = color_bytes
        self.depth_bytes = depth_bytes
        # Capture time in MICROSECONDS, as stored. Real on the files checked
        # (scene0019_00: 40696845025, 40696878363, ... i.e. 33338 us steps =
        # 30.0 Hz), so a consumer does not have to invent index/30.
        self.stamp_color_us = stamp_color_us
        self.stamp_depth_us = stamp_depth_us

    @property
    def pose_valid(self) -> bool:
        return bool(np.isfinite(self.pose).all())

    @property
    def stamp(self) -> float:
        """Colour capture time in SECONDS (0 if the file stores none)."""
        return float(self.stamp_color_us) * 1e-6


class SensReader:
    """Streaming reader: frames are decoded on demand, not held in memory.

    A single ScanNet scan is 1-2 GB and a few thousand frames, so materialising
    the whole stream would cost more RAM than the mapping run itself.
    """

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        r = self._f

        (self.version,) = struct.unpack("I", r.read(4))
        if self.version != 4:
            raise ValueError(f"{path}: .sens version {self.version}, expected 4")
        (n,) = struct.unpack("Q", r.read(8))
        self.sensor_name = r.read(n).decode("utf-8", "replace")

        def mat4():
            return np.asarray(struct.unpack("f" * 16, r.read(64)),
                              np.float32).reshape(4, 4)

        self.intrinsic_color = mat4()
        self.extrinsic_color = mat4()
        self.intrinsic_depth = mat4()
        self.extrinsic_depth = mat4()

        (cc,) = struct.unpack("i", r.read(4))
        (dc,) = struct.unpack("i", r.read(4))
        self.color_compression = COMPRESSION_COLOR.get(cc, f"unknown({cc})")
        self.depth_compression = COMPRESSION_DEPTH.get(dc, f"unknown({dc})")

        self.color_width, self.color_height = struct.unpack("II", r.read(8))
        self.depth_width, self.depth_height = struct.unpack("II", r.read(8))
        (self.depth_shift,) = struct.unpack("f", r.read(4))
        (self.num_frames,) = struct.unpack("Q", r.read(8))

        self._data_start = r.tell()

    def close(self):
        if self._f and not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __len__(self) -> int:
        return int(self.num_frames)

    def frames(self, stride: int = 1, limit: Optional[int] = None) -> Iterator[SensFrame]:
        """Yield frames in order. `stride` skips without decoding the payloads."""
        r = self._f
        r.seek(self._data_start)
        yielded = 0
        for i in range(int(self.num_frames)):
            pose = np.asarray(struct.unpack("f" * 16, r.read(64)),
                              np.float32).reshape(4, 4)
            tc, td = struct.unpack("QQ", r.read(16))      # the two timestamps, us
            (cs,) = struct.unpack("Q", r.read(8))
            (ds,) = struct.unpack("Q", r.read(8))
            if i % stride:
                r.seek(cs + ds, os.SEEK_CUR)             # skip without decoding
                continue
            cb = r.read(cs)
            db = r.read(ds)
            yield SensFrame(i, pose, cb, db, tc, td)
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    def scan_index(self) -> tuple:
        """One pass over the record headers -> (poses, offsets).

        ``poses`` is (num_frames, 4, 4) float64 and ``offsets`` is (num_frames,)
        int64 holding the byte offset of each frame record, so a caller can then
        read an arbitrary subset with :meth:`frame_at` instead of streaming the
        whole 0.2-2 GB file.  No payload is decoded here.

        Both are needed before the frame loop: the benchmark world frame is the
        frame of the first *valid* pose, and a scan whose frame 0 failed to
        localise (scene0414_00: 391 of 1161 frames) would otherwise anchor the
        map on an inf matrix.
        """
        r = self._f
        r.seek(self._data_start)
        n = int(self.num_frames)
        poses = np.empty((n, 4, 4), dtype=np.float64)
        offsets = np.empty(n, dtype=np.int64)
        for i in range(n):
            offsets[i] = r.tell()
            poses[i] = np.asarray(struct.unpack("f" * 16, r.read(64)),
                                  np.float64).reshape(4, 4)
            r.read(16)
            (cs,) = struct.unpack("Q", r.read(8))
            (ds,) = struct.unpack("Q", r.read(8))
            r.seek(cs + ds, os.SEEK_CUR)
        return poses, offsets

    def scan_poses(self) -> np.ndarray:
        """(num_frames, 4, 4) float64 poses, read WITHOUT decoding any payload."""
        return self.scan_index()[0]

    def frame_at(self, index: int, offset: int) -> SensFrame:
        """Read one frame given its record ``offset`` from :meth:`scan_index`."""
        r = self._f
        r.seek(int(offset))
        pose = np.asarray(struct.unpack("f" * 16, r.read(64)),
                          np.float32).reshape(4, 4)
        tc, td = struct.unpack("QQ", r.read(16))
        (cs,) = struct.unpack("Q", r.read(8))
        (ds,) = struct.unpack("Q", r.read(8))
        cb = r.read(cs)
        db = r.read(ds)
        if len(cb) != cs or len(db) != ds:
            raise ValueError(f"{self.path}: frame {index} truncated at offset "
                             f"{offset}")
        return SensFrame(int(index), pose, cb, db, tc, td)

    def decode_color(self, fr: SensFrame) -> np.ndarray:
        import cv2
        if self.color_compression in ("jpeg", "png"):
            a = cv2.imdecode(np.frombuffer(fr.color_bytes, np.uint8), cv2.IMREAD_COLOR)
            if a is None:
                raise ValueError(f"frame {fr.index}: colour decode failed")
            return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
        raise NotImplementedError(f"colour compression {self.color_compression}")

    def decode_depth(self, fr: SensFrame) -> np.ndarray:
        """Return depth in METRES as float32, with 0 meaning no return."""
        if self.depth_compression == "zlib_ushort":
            raw = zlib.decompress(fr.depth_bytes)
            want = self.depth_width * self.depth_height * 2
            if len(raw) != want:
                raise ValueError(f"frame {fr.index}: depth inflated to {len(raw)} "
                                 f"bytes, expected {want}; the stream offset is wrong")
            d = np.frombuffer(raw, np.uint16).reshape(self.depth_height,
                                                      self.depth_width)
        elif self.depth_compression == "png":
            import cv2
            d = cv2.imdecode(np.frombuffer(fr.depth_bytes, np.uint8),
                             cv2.IMREAD_UNCHANGED)
            if d is None:
                raise ValueError(f"frame {fr.index}: depth decode failed")
        elif self.depth_compression == "raw_ushort":
            d = np.frombuffer(fr.depth_bytes, np.uint16).reshape(self.depth_height,
                                                                 self.depth_width)
        else:
            raise NotImplementedError(f"depth compression {self.depth_compression}")
        return d.astype(np.float32) / float(self.depth_shift)

    def summary(self) -> str:
        return (f"{os.path.basename(self.path)}: {self.num_frames} frames, "
                f"colour {self.color_width}x{self.color_height} "
                f"({self.color_compression}), depth "
                f"{self.depth_width}x{self.depth_height} "
                f"({self.depth_compression}), shift {self.depth_shift:.0f}/m")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="inspect a ScanNet .sens")
    ap.add_argument("sens")
    ap.add_argument("--stride", type=int, default=100)
    ap.add_argument("--limit", type=int, default=5)
    a = ap.parse_args()

    with SensReader(a.sens) as r:
        print(r.summary())
        print("intrinsic_depth:\n", r.intrinsic_depth)
        bad = 0
        for fr in r.frames(stride=a.stride, limit=a.limit):
            c = r.decode_color(fr)
            d = r.decode_depth(fr)
            v = d[d > 0]
            bad += (not fr.pose_valid)
            print(f"  frame {fr.index:6d} pose_valid={fr.pose_valid} "
                  f"rgb {c.shape} depth {d.shape} "
                  f"valid {100*len(v)/d.size:.1f}% "
                  f"range [{v.min():.2f},{v.max():.2f}] m" if len(v) else "  empty depth")
        if bad:
            print(f"  WARNING: {bad} of the sampled frames have an invalid pose")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
