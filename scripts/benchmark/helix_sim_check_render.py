#!/usr/bin/env python3
"""Independent check of the HELIX simulator's depth renderer.

``helix_sim_benchmark render-check --dump <file>`` writes, for every rendered
pose, the body pose and the noise-free range and triangle id of every pixel.
This script rebuilds the same rays with its own implementation of the camera
model (protocol constants read from the dump header), casts them with
Open3D's ``RaycastingScene`` (Embree) on the same axis-aligned mesh, and
compares:

  * hit or miss per pixel,
  * the range of the pixels both sides hit (RMSE, max),
  * the triangle id.

Nothing is shared with the C++ code except the dump file: the PLY reader, the
axis alignment and the camera model are re-implemented here in numpy.

``--brute-force K`` additionally tests K random rays against every triangle
with a double-precision Moller-Trumbore in numpy (no Open3D involved); with
``--no-open3d`` only that check runs.

Dump layout (little-endian)
---------------------------
    char[8]  magic "HSIMRC1\\0"
    int32    width, height, num_poses, reserved
    float64  hfov_deg, vfov_deg, mount_pitch_deg (positive = down),
             range_min, range_max
    per pose:
        float64  x, y, z, yaw [rad]       body pose, axis-aligned frame
        float32  range[height * width]    row-major, +inf = no hit
        int32    triangle[height * width] mesh face id, -1 = no hit

Usage
-----
    python helix_sim_check_render.py --dump poses.bin --scannet-root <dir> \\
        --scan scene0568_00 [--json out.json] [--brute-force 2000]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from typing import Any, Dict, Tuple

import numpy as np

MAGIC = b"HSIMRC1\x00"
_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


# ---------------------------------------------------------------------------
# input
# ---------------------------------------------------------------------------

def read_dump(path: str) -> Dict[str, Any]:
    """Read a render-check dump. Returns header fields, poses, range, triangle."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:8] != MAGIC:
        raise ValueError(f"{path}: not a helix_sim render-check dump")
    width, height, num_poses, _ = struct.unpack_from("<4i", buf, 8)
    hfov, vfov, pitch, rmin, rmax = struct.unpack_from("<5d", buf, 24)
    n = width * height
    rec = np.dtype([("pose", "<f8", (4,)), ("range", "<f4", (n,)), ("tri", "<i4", (n,))])
    expected = 64 + num_poses * rec.itemsize
    if len(buf) != expected:
        raise ValueError(f"{path}: size {len(buf)} != expected {expected}")
    data = np.frombuffer(buf, dtype=rec, count=num_poses, offset=64)
    return {
        "width": width, "height": height, "num_poses": num_poses,
        "hfov_deg": hfov, "vfov_deg": vfov, "mount_pitch_deg": pitch,
        "range_min": rmin, "range_max": rmax,
        "poses": data["pose"].copy(), "range": data["range"].copy(),
        "triangle": data["tri"].copy(),
    }


def write_dump(path: str, header: Dict[str, Any], poses: np.ndarray, rng: np.ndarray,
               tri: np.ndarray) -> None:
    """Write a dump in the layout of the C++ tool (used by the tests)."""
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4i", header["width"], header["height"], len(poses), 0))
        f.write(struct.pack("<5d", header["hfov_deg"], header["vfov_deg"],
                            header["mount_pitch_deg"], header["range_min"],
                            header["range_max"]))
        for k in range(len(poses)):
            f.write(np.asarray(poses[k], "<f8").tobytes())
            f.write(np.asarray(rng[k], "<f4").tobytes())
            f.write(np.asarray(tri[k], "<i4").tobytes())


def read_ply_mesh(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Vertices (N,3) float32 and triangles (M,3) int64 of a binary PLY."""
    with open(path, "rb") as f:
        buf = f.read()
    end = buf.find(b"end_header\n")
    if not buf.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = buf[:end].decode("ascii").splitlines()
    off = end + len(b"end_header\n")
    if not any(h.split()[:2] == ["format", "binary_little_endian"] for h in header):
        raise ValueError(f"{path}: only binary_little_endian PLY is supported")
    props, nv, nf, cur, face_types = [], 0, 0, None, None
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "element":
            cur = t[1]
            if cur == "vertex":
                nv = int(t[2])
            elif cur == "face":
                nf = int(t[2])
        elif t[0] == "property" and cur == "vertex":
            props.append((t[2], _PLY_TYPES[t[1]]))
        elif t[0] == "property" and cur == "face":
            face_types = (_PLY_TYPES[t[2]], _PLY_TYPES[t[3]])
    if face_types is None:
        raise ValueError(f"{path}: no face element")
    vdt = np.dtype(props)
    v = np.frombuffer(buf, dtype=vdt, count=nv, offset=off)
    fdt = np.dtype([("n", face_types[0]), ("vi", face_types[1], (3,))])
    f = np.frombuffer(buf, dtype=fdt, count=nf, offset=off + nv * vdt.itemsize)
    if not (f["n"] == 3).all():
        raise ValueError(f"{path}: non-triangle faces")
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    return xyz, f["vi"].astype(np.int64)


def read_axis_alignment(path: str) -> np.ndarray:
    """4x4 axisAlignment of <scan>.txt."""
    with open(path, "r") as f:
        for line in f:
            if line.startswith("axisAlignment"):
                vals = [float(x) for x in line.split("=", 1)[1].split()]
                if len(vals) != 16:
                    raise ValueError(f"{path}: axisAlignment needs 16 numbers")
                return np.asarray(vals, np.float64).reshape(4, 4)
    raise ValueError(f"{path}: no axisAlignment line")


def load_aligned_mesh(scannet_root: str, scan: str) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned vertices (float32, rounded like the C++ loader) and faces."""
    d = os.path.join(scannet_root, "scans", scan)
    xyz, faces = read_ply_mesh(os.path.join(d, scan + "_vh_clean_2.ply"))
    a = read_axis_alignment(os.path.join(d, scan + ".txt"))
    aligned = xyz.astype(np.float64) @ a[:3, :3].T + a[:3, 3]
    return aligned.astype(np.float32), faces


# ---------------------------------------------------------------------------
# camera model (independent re-implementation of the protocol)
# ---------------------------------------------------------------------------

def sensor_rays(width: int, height: int, hfov_deg: float, vfov_deg: float) -> np.ndarray:
    """Unit pixel rays in the sensor frame (x boresight, y left, z up), row-major."""
    fx = 0.5 * width / np.tan(np.radians(hfov_deg) / 2.0)
    fy = 0.5 * height / np.tan(np.radians(vfov_deg) / 2.0)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    d = np.stack([np.ones_like(u), -(u - 0.5 * width) / fx, -(v - 0.5 * height) / fy], -1)
    d = d.reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def sensor_rotation(yaw: float, mount_pitch_deg: float) -> np.ndarray:
    """Sensor -> world rotation: yaw about z, then the mount pitch (down) about y."""
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    p = np.radians(mount_pitch_deg)
    ry = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]])
    return rz @ ry


def world_rays(header: Dict[str, Any], pose: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Origins and unit directions (float64) of every pixel for one body pose."""
    rays = sensor_rays(header["width"], header["height"], header["hfov_deg"],
                       header["vfov_deg"])
    d = rays @ sensor_rotation(float(pose[3]), header["mount_pitch_deg"]).T
    o = np.broadcast_to(np.asarray(pose[:3], np.float64), d.shape)
    return o, d


# ---------------------------------------------------------------------------
# reference casters
# ---------------------------------------------------------------------------

def brute_force_cast(xyz: np.ndarray, faces: np.ndarray, origins: np.ndarray,
                     directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closest hit of each ray against every triangle (float64 Moller-Trumbore)."""
    v0 = xyz[faces[:, 0]].astype(np.float64)
    e1 = xyz[faces[:, 1]].astype(np.float64) - v0
    e2 = xyz[faces[:, 2]].astype(np.float64) - v0
    t_out = np.full(len(origins), np.inf)
    tri_out = np.full(len(origins), -1, np.int64)
    for k in range(len(origins)):
        o, d = origins[k], directions[k]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / det
            s = o - v0
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = (q @ d) * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
        ok = (det != 0.0) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
        if ok.any():
            cand = np.where(ok, t, np.inf)
            i = int(np.argmin(cand))
            t_out[k], tri_out[k] = cand[i], i
    return t_out, tri_out


def open3d_cast(xyz: np.ndarray, faces: np.ndarray, origins: np.ndarray,
                directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """Closest hits from Open3D RaycastingScene. Returns t, triangle id, version."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(xyz, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    rays = np.concatenate([origins, directions], 1).astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy().astype(np.float64)
    tri = ans["primitive_ids"].numpy().astype(np.int64)
    tri[~np.isfinite(t)] = -1
    return t, tri, o3d.__version__


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def compare(t_sim: np.ndarray, tri_sim: np.ndarray, t_ref: np.ndarray, tri_ref: np.ndarray,
            range_min: float, range_max: float) -> Dict[str, Any]:
    """Agreement statistics between the simulator and a reference caster."""
    t_sim = np.asarray(t_sim, np.float64).ravel()
    t_ref = np.asarray(t_ref, np.float64).ravel()
    tri_sim = np.asarray(tri_sim).ravel()
    tri_ref = np.asarray(tri_ref).ravel()
    hit_sim, hit_ref = np.isfinite(t_sim), np.isfinite(t_ref)
    both = hit_sim & hit_ref
    in_sim = hit_sim & (t_sim >= range_min) & (t_sim <= range_max)
    in_ref = hit_ref & (t_ref >= range_min) & (t_ref <= range_max)
    diff = t_sim[both] - t_ref[both]
    out: Dict[str, Any] = {
        "rays": int(t_sim.size),
        "hit_fraction_sim": float(hit_sim.mean()),
        "hit_fraction_ref": float(hit_ref.mean()),
        "hit_miss_agreement": float((hit_sim == hit_ref).mean()),
        "hit_miss_disagreements": int((hit_sim != hit_ref).sum()),
        "sim_hit_ref_miss": int((hit_sim & ~hit_ref).sum()),
        "sim_miss_ref_hit": int((~hit_sim & hit_ref).sum()),
        "in_range_fraction_sim": float(in_sim.mean()),
        "in_range_fraction_ref": float(in_ref.mean()),
        "in_range_agreement": float((in_sim == in_ref).mean()),
        "common_hits": int(both.sum()),
    }
    if both.any():
        a = np.abs(diff)
        same_tri = tri_sim[both] == tri_ref[both]
        out.update({
            "depth_rmse_m": float(np.sqrt(np.mean(diff ** 2))),
            "depth_mean_abs_m": float(a.mean()),
            "depth_max_abs_m": float(a.max()),
            "depth_abs_p999_m": float(np.quantile(a, 0.999)),
            "fraction_within_1mm": float((a <= 1e-3).mean()),
            "depth_rmse_within_1mm_m": float(np.sqrt(np.mean(diff[a <= 1e-3] ** 2)))
            if (a <= 1e-3).any() else None,
            "triangle_agreement": float(same_tri.mean()),
            "depth_rmse_same_triangle_m": float(np.sqrt(np.mean(diff[same_tri] ** 2)))
            if same_tri.any() else None,
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True, help="file written by render-check --dump")
    ap.add_argument("--scannet-root", default=os.environ.get("HELIX_SIM_SCANNET_ROOT", ""))
    ap.add_argument("--scan", required=True)
    ap.add_argument("--json", default="", help="also write the result here")
    ap.add_argument("--brute-force", type=int, default=0,
                    help="check this many random rays against every triangle in numpy")
    ap.add_argument("--no-open3d", action="store_true",
                    help="skip Open3D (brute force only)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the brute-force ray sample")
    args = ap.parse_args(argv)
    if not args.scannet_root:
        ap.error("--scannet-root or HELIX_SIM_SCANNET_ROOT is required")
    if args.no_open3d and args.brute_force <= 0:
        ap.error("--no-open3d needs --brute-force K")

    dump = read_dump(args.dump)
    xyz, faces = load_aligned_mesh(args.scannet_root, args.scan)
    origins, directions = [], []
    for pose in dump["poses"]:
        o, d = world_rays(dump, pose)
        origins.append(o)
        directions.append(d)
    origins = np.concatenate(origins)
    directions = np.concatenate(directions)
    t_sim = dump["range"].reshape(-1).astype(np.float64)
    tri_sim = dump["triangle"].reshape(-1).astype(np.int64)
    if tri_sim.max(initial=-1) >= len(faces):
        raise ValueError("dump triangle ids exceed the mesh: wrong scan?")

    result: Dict[str, Any] = {
        "scan": args.scan, "poses": int(dump["num_poses"]),
        "width": dump["width"], "height": dump["height"],
        "mount_pitch_deg": dump["mount_pitch_deg"],
        "range_min": dump["range_min"], "range_max": dump["range_max"],
        "vertices": int(len(xyz)), "faces": int(len(faces)),
    }
    if not args.no_open3d:
        t_ref, tri_ref, version = open3d_cast(xyz, faces, origins, directions)
        result["open3d_version"] = version
        result["open3d"] = compare(t_sim, tri_sim, t_ref, tri_ref, dump["range_min"],
                                   dump["range_max"])
    if args.brute_force > 0:
        rs = np.random.RandomState(args.seed)
        pick = np.sort(rs.choice(len(t_sim), min(args.brute_force, len(t_sim)), replace=False))
        t_bf, tri_bf = brute_force_cast(xyz, faces, origins[pick], directions[pick])
        result["brute_force"] = compare(t_sim[pick], tri_sim[pick], t_bf, tri_bf,
                                        dump["range_min"], dump["range_max"])
    text = json.dumps(result, indent=1, sort_keys=True)
    print(text)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
