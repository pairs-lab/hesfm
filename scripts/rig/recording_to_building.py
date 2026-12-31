#!/usr/bin/env python3
"""
A recorded place -> a building in which HELIX flies in simulation.

    recording_to_building.py <recording> --name my_floor --out <folder>

<recording> is one of
    a folder of process_recording.py         LiDAR scans, and depth images if they were recorded (depth:=true)
    a folder with depth/*.png, poses.txt     16 bit images in mm, one line "time x y z qx qy qz qw" per image in the order of the
             and camera.txt                  names, the pose of the camera (x right, y down, z ahead) in a frame with z up, and
                                             "fx fy cx cy" with the lens behind it if it bends the image ("k1 k2 p1 p2 k3")
    a mesh (.ply .obj .glb), metric, z up    for example from a survey scanner or a phone, --y-up if y points up

1. All looks are fused into one surface (truncated signed distances, VDBFusion).
2. What later looks saw through is taken out, for example people who walked by.
3. The space that a robot can reach is the free space around the path of the recording. Surfaces far from it are left out, they were
   seen through windows. A camera at 1.2 m rarely sees the floor at its feet, so the floor is completed below that space.
4. The result is written like a scan of ScanNet, which helix_sim_benchmark reads, with the path of the recording as places to start.

Writes <out>/root/scans/<name>, <out>/cache/<name>, and <out>/<name>.png to look at first. Needs numpy, scipy, opencv, trimesh, vdbfusion.

Author: Anonymous Authors
"""
import argparse
import glob
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                      # the matrices are small, more threads only wait for each other
import cv2
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from gazebo_level_to_scan import write_ply  # noqa: E402

CELL = 0.1                  # m, grid of the free space
FLIGHT, REACH = 1.2, 0.3    # m, height of the robot and the half height of its band, as in the simulator
ANY = 200000                # rays of a look that are fused


# ── readers, each gives (origin, points) in a frame with z up ────────────────

def rotation(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@lru_cache(4)
def rays(height, width, every, K):
    """Directions of the used pixels at depth 1. K is fx fy cx cy and the lens k1 k2 p1 p2 k3, which bends a wall at 3.5 m by up to 4 cm."""
    v, u = np.mgrid[every // 2:height:every, every // 2:width:every]
    M = np.array([[K[0], 0, K[2]], [0, K[1], K[3]], [0, 0, 1]])
    xy = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2).astype(float), M, np.array(K[4:]) if len(K) > 4 else None)
    return np.concatenate([xy.reshape(*u.shape, 2), np.ones((*u.shape, 1))], -1)


def depth_points(path, K, a):
    """Points of a depth image in the frame of the camera, without the returns that hang between a near and a far surface."""
    reach, every = a.depth_range, max(1, int(a.voxel * K[0] / a.depth_range / 1.5))    # pixels that fall into the same cell are left out
    full = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    d = full[every // 2::every, every // 2::every].astype(np.float32) / 1000
    ok = (d > 0.4) & (d < reach) & (np.abs(d - cv2.medianBlur(d, 5)) < 0.04 * d)
    return rays(*full.shape, every, tuple(K))[ok] * d[ok][:, None]


def rig_looks(folder, a):
    """A folder of process_recording.py. The person who carries the rig is behind it, so near points behind it are left out."""
    import yaml
    lens = yaml.safe_load(open(os.path.join(folder, "..", "pylon_camera_info.yaml")))["distortion_coefficients"]["data"]
    K = np.r_[np.loadtxt(os.path.join(folder, "..", "camera_info.txt")).ravel(), lens]          # the depth images lie on the pixels of the photos
    T = next(iter(yaml.safe_load(open(os.path.join(folder, "transforms.yaml"))).values()))
    Rc, tc = rotation([T["q"][k] for k in "xyzw"]), np.array([T["t"][k] for k in "xyz"])
    scans, images = [np.loadtxt(os.path.join(folder, f)).reshape(-1, 3, 4) for f in ("poses_mid.txt", "poses_image.txt")]
    for i in range(0, len(scans), a.every):
        depth, scan = os.path.join(folder, "depth", f"{i:06d}.png"), os.path.join(folder, "os1_cloud_node_kitti_bin", f"{i:06d}.bin")
        if not a.no_depth and os.path.exists(depth):
            R, t = images[i][:, :3], images[i][:, 3]
            yield R @ tc + t, depth_points(depth, K, a) @ (R @ Rc).T + R @ tc + t
        if not a.no_lidar and os.path.exists(scan):
            p = np.fromfile(scan, np.float32).reshape(-1, 4)[:, :3].astype(float)
            r = np.linalg.norm(p, axis=1)
            carrier = (p[:, 0] < 0) & (np.hypot(p[:, 0], p[:, 1]) < 1.2)
            yield scans[i][:, 3], p[(r > 0.5) & (r < a.lidar_range) & ~carrier] @ scans[i][:, :3].T + scans[i][:, 3]


def folder_looks(folder, a):
    """depth/*.png, poses.txt, camera.txt."""
    K = np.loadtxt(os.path.join(folder, "camera.txt")).ravel()
    P, files = np.loadtxt(os.path.join(folder, "poses.txt"), ndmin=2), sorted(glob.glob(os.path.join(folder, "depth", "*.png")))
    if len(P) != len(files):
        sys.exit(f"{len(files)} depth images but {len(P)} poses")
    use = range(0, len(files), a.every)
    with ThreadPoolExecutor(8) as pool:
        for k in range(0, len(use), 32):                                    # few at a time, so that they fit into the memory
            for i, p in zip(use[k:k + 32], pool.map(lambda i: depth_points(files[i], K, a), use[k:k + 32])):
                yield P[i, 1:4], p @ rotation(P[i, 4:8]).T + P[i, 1:4]


# ── from looks to a surface ──────────────────────────────────────────────────

def cells(p):
    """The cells that hold a point, each of them once."""
    c = np.floor(p / CELL).astype(np.int32)
    lo = c.min(0)
    there = np.zeros(c.max(0) + 1 - lo, bool)
    there[tuple((c - lo).T)] = True
    return np.argwhere(there) + lo


def fuse(looks, voxel):
    """One surface of all looks, how many looks hit each cell and how many saw through it, and the path."""
    import vdbfusion
    volume, path, votes = vdbfusion.VDBVolume(voxel_size=voxel, sdf_trunc=4 * voxel, space_carving=False), [], []
    rng = np.random.default_rng(0)
    for o, p in looks:
        if len(p) < 100:
            continue
        if len(p) > ANY:
            p = p[rng.choice(len(p), ANY, replace=False)]
        E = np.eye(4)
        E[:3, 3] = o
        volume.integrate(p, E)
        path.append(o)
        few = p[rng.choice(len(p), min(len(p), 3000), replace=False)]
        d = np.linalg.norm(few - o, axis=1)
        s = np.arange(0.2, d.max(), CELL)
        on = s[None] < d[:, None] - 0.25                                    # up to 25 cm in front of the surface
        q = o + ((few - o) / d[:, None])[:, None] * s[None, :, None]
        votes.append((cells(q[on]), cells(p)))
    if not path:
        sys.exit("no look with points, check the folder")
    V, F = volume.extract_triangle_mesh(fill_holes=True, min_weight=3.0)
    lo = np.min([v.min(0) for pair in votes for v in pair], 0) - 2
    n = np.max([v.max(0) for pair in votes for v in pair], 0) + 3 - lo
    through, hit = np.zeros(n, np.int32), np.zeros(n, np.int32)
    for grid, k in ((through, 0), (hit, 1)):
        for pair in votes:
            v = pair[k] - lo
            grid[v[:, 0], v[:, 1], v[:, 2]] += 1
    return np.asarray(V), np.asarray(F), through, hit, lo, np.array(path)


def normals_areas(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], a / 2


def floor_height(V, F):
    """The height with the most area that looks up, in the lowest third."""
    n, a = normals_areas(V, F)
    z = V[F].mean(1)[:, 2]
    lo = np.percentile(z, 0.1)
    use = (n[:, 2] > 0.9) & (z < lo + (np.percentile(z, 99.9) - lo) / 3)
    h, e = np.histogram(z[use], np.arange(lo - 0.05, z[use].max() + 0.1, 0.05), weights=a[use])
    near = use & (np.abs(z - e[h.argmax()] - 0.025) < 0.08)
    return float(np.average(z[near], weights=a[near]))


def reachable(through, hit, lo, floor, path, inside):
    """The cells of the plan that the robot can reach from the path of the recording, and those of them where the floor is open."""
    gone = (through >= 5) & (through > 3 * ndimage.maximum_filter(hit, 3))  # something was there, but most looks saw through it
    solid = (hit >= 3) & ~gone
    z = (np.arange(through.shape[2]) + lo[2] + 0.5) * CELL - floor
    band, low = np.abs(z - FLIGHT) <= REACH, (z > 0.15) & (z < FLIGHT - REACH)
    free = (through[:, :, band] > 0).any(2) & ~solid[:, :, band].any(2)     # nothing at the height of the robot
    below = solid[:, :, low].any(2)
    furniture = ndimage.binary_opening(below, np.ones((5, 5)))              # tables and beds, but not the wall below a window
    way = free & (~below | furniture) & inside
    ij = np.floor(path[:, :2] / CELL).astype(int) - lo[:2]
    seeds = np.zeros_like(way)
    seeds[ij[:, 0], ij[:, 1]] = True
    seeds = ndimage.binary_dilation(seeds, iterations=2) & inside
    parts, _ = ndimage.label(way | seeds)
    way = np.isin(parts, np.unique(parts[seeds & (parts > 0)]))
    return gone, way, way & ~below


def fence(space, inside, lo, floor, high=2.0):
    """Walls that look into the space where the box cuts through it, four corners each."""
    walls = []
    for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        a = (np.argwhere(space & inside & ~np.roll(inside, -step, axis)) + lo[:2]) * CELL
        a[:, axis] += CELL * (step > 0)
        b = a.copy()
        b[:, 1 - axis] += CELL
        if (axis == 0) == (step > 0):
            a, b = b, a
        z = np.full(len(a), floor)
        walls.append(np.stack([np.c_[a, z], np.c_[b, z], np.c_[b, z + high], np.c_[a, z + high]], 1))
    return np.concatenate(walls)


def add_quads(V, F, quads):
    q = np.arange(len(quads))[:, None] * 4 + len(V)
    return np.concatenate([V, quads.reshape(-1, 3)]), np.concatenate([F, q + [0, 1, 2], q + [0, 2, 3]])


def clean(V, F, through, hit, lo, path, floor, box=None):
    """Only what stands around the reachable space, with a floor below it and a fence where the box cuts it off."""
    inside = np.ones(through.shape[:2], bool)
    if box:
        x, y = [(np.arange(n) + l + 0.5) * CELL for n, l in zip(through.shape[:2], lo)]
        inside = ((x > box[0]) & (x < box[2]))[:, None] & ((y > box[1]) & (y < box[3]))[None]
    inside[[0, -1]] = inside[:, [0, -1]] = False
    gone, way, walk = reachable(through, hit, lo, floor, path, inside)
    c = np.floor(V[F].mean(1) / CELL).astype(int) - lo
    c = np.clip(c, 0, np.array(gone.shape) - 1)
    around = ndimage.binary_dilation(way, iterations=5) & inside
    keep = around[c[:, 0], c[:, 1]] & ~gone[c[:, 0], c[:, 1], c[:, 2]] & (V[F].mean(1)[:, 2] > floor - 0.15)
    F = F[keep]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, :2], F[:, 1:]])
    _, part = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    size = np.bincount(part[F[:, 0]], minlength=part.max() + 1)
    F = F[size[part[F[:, 0]]] > 150]                                        # crumbs that hang in the air
    used = np.unique(F)
    new = np.full(len(V), -1)
    new[used] = np.arange(len(used))
    V, F = V[used], new[F]
    n, _ = normals_areas(V, F)
    m = V[F].mean(1)
    there = np.zeros(way.shape, bool)
    f = (np.abs(m[:, 2] - floor) < 0.3) & (n[:, 2] > 0.8)
    ij = np.floor(m[f, :2] / CELL).astype(int) - lo[:2]
    there[ij[:, 0], ij[:, 1]] = True
    ij = np.argwhere(walk & ~there)
    x = (ij + lo[:2]) * CELL
    V, F = add_quads(V, F, np.stack([np.c_[x + np.array(s) * CELL, np.full(len(x), floor)] for s in ((0, 0), (1, 0), (1, 1), (0, 1))], 1))
    if box:
        V, F = add_quads(V, F, fence(around, inside, lo, floor))
    return V, F, way, len(ij) * CELL ** 2


# ── the building ─────────────────────────────────────────────────────────────

def write_building(V, F, seeds, name, out):
    """The files of a scan. V has the floor at z = 0. Labels are only wall, floor and ceiling, HELIX does not use them."""
    n, _ = normals_areas(V, F)
    z = V[F].mean(1)[:, 2]
    label, part = np.ones(len(V), int), np.zeros(len(V), int)
    for faces, l, k in (((n[:, 2] < -0.9) & (z > 2.2), 22, 2), ((n[:, 2] > 0.9) & (np.abs(z) < 0.15), 2, 1)):
        label[F[faces]], part[F[faces]] = l, k
    d, c = os.path.join(out, "root", "scans", name), os.path.join(out, "cache", name)
    for f in (d, c):
        shutil.rmtree(f, ignore_errors=True)
        os.makedirs(f)
    rgb = np.full((len(V), 3), 170, np.uint8)
    write_ply(f"{d}/{name}_vh_clean_2.ply", V, F, rgb=rgb)
    write_ply(f"{d}/{name}_vh_clean_2.labels.ply", V, F, rgb=rgb, label=label)
    json.dump({"sceneId": name, "segIndices": part.tolist()}, open(f"{d}/{name}_vh_clean_2.0.010000.segs.json", "w"))
    json.dump({"sceneId": name, "segGroups": [{"id": k, "objectId": k, "segments": [k], "label": l} for k, l in enumerate(("wall", "floor", "ceiling"))]},
              open(f"{d}/{name}.aggregation.json", "w"))
    open(f"{d}/{name}.txt", "w").write("axisAlignment = 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n")
    table = os.path.join(out, "root", "scannetv2-labels.combined.tsv")      # the simulator looks up the three names here
    if not os.path.exists(table):
        open(table, "w").write("raw_category\tnyu40id\nwall\t1\nfloor\t2\nceiling\t22\n")
    with open(f"{c}/real_poses.txt", "w") as g:
        g.write("# places to start, on the path of the recording (camera x right, y down, z forward)\n")
        for i, (x, y) in enumerate(seeds):
            g.write(f"{i} 0 0 1 {x:.4f} -1 0 0 {y:.4f} 0 -1 0 {FLIGHT} 0 0 0 1\n")


def picture(V, F, way, lo, path, file, cell=0.03):
    """Walls at the height of the robot in black, the space that it can reach in green, the path of the recording in blue."""
    a, b = way.shape
    img = np.full((a, b, 3), 255, np.uint8)
    img[way] = (222, 240, 222)
    img = cv2.resize(img, None, fx=CELL / cell, fy=CELL / cell, interpolation=cv2.INTER_NEAREST)
    m = V[F].mean(1)
    m = m[np.abs(m[:, 2] - FLIGHT) < REACH]
    at = lambda p: np.clip(((p[:, :2] - lo[:2] * CELL) / cell).astype(int), 0, np.array(img.shape[:2]) - 1)
    ij = at(m)
    img[ij[:, 0], ij[:, 1]] = (40, 40, 40)
    jumps = np.flatnonzero(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1) > 1.0) + 1      # between two recordings
    for part in np.split(at(path)[:, ::-1].astype(np.int32), jumps):
        cv2.polylines(img, [part.reshape(-1, 1, 2)], False, (178, 114, 0), 2, cv2.LINE_AA)
    cv2.imwrite(file, np.ascontiguousarray(np.rot90(img)))


def mesh_seeds(V, F):
    """Without a path, up to 25 free places at the height of the robot with a floor below."""
    m = V[F].mean(1)
    lo = np.floor(V[:, :2].min(0) / CELL).astype(int) - 2
    wall, floor = [np.zeros(np.ceil(V[:, :2].max(0) / CELL).astype(int) + 3 - lo, bool) for _ in range(2)]
    corners = V[F].reshape(-1, 3)
    for grid, ok, p in ((wall, np.abs(corners[:, 2] - FLIGHT) < 0.4, corners), (floor, np.abs(m[:, 2]) < 0.1, m)):
        ij = np.floor(p[ok, :2] / CELL).astype(int) - lo
        grid[ij[:, 0], ij[:, 1]] = True
    far = ndimage.distance_transform_edt(~wall) * CELL
    part, _ = ndimage.label(ndimage.binary_closing(floor, iterations=3) & (far > 0.6))
    c = np.argwhere(part == 1 + np.bincount(part.ravel())[1:].argmax())
    return (c[::max(1, len(c) // 25)][:25] + lo + 0.5) * CELL


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=3, help="use every n-th look")
    ap.add_argument("--voxel", type=float, default=0.04, help="m, grid of the surface")
    ap.add_argument("--depth-range", type=float, default=3.5, help="m, a RealSense gets noisy beyond")
    ap.add_argument("--lidar-range", type=float, default=15.0, help="m")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="m, use only this part of the recording and close it with a fence of 2 m")
    ap.add_argument("--y-up", action="store_true", help="the mesh has y up, as glTF files do")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(a.recording):
        import trimesh
        m = trimesh.load(a.recording, process=False)
        m = m.to_geometry() if isinstance(m, trimesh.Scene) else m
        V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
        if a.y_up:
            V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
        V = V - [0, 0, floor_height(V, F)]
        write_building(V, F, mesh_seeds(V, F), a.name, a.out)
        print(f"{a.name}: {len(F)} faces, size {np.ptp(V, axis=0).round(1).tolist()} m")
        return
    rig = os.path.exists(os.path.join(a.recording, "poses_mid.txt"))
    V, F, through, hit, lo, path = fuse((rig_looks if rig else folder_looks)(a.recording, a), a.voxel)
    floor = floor_height(V, F)
    V, F, way, added = clean(V, F, through, hit, lo, path, floor, a.box)
    V[:, 2] -= floor
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
    seeds = path[np.unique(np.searchsorted(s, np.arange(0, s[-1], max(1.0, s[-1] / 60)))), :2]
    write_building(V, F, seeds, a.name, a.out)
    picture(V, F, way, lo, path, os.path.join(a.out, f"{a.name}.png"))
    print(f"{a.name}: {len(path)} looks on {s[-1]:.0f} m, {way.sum() * CELL ** 2:.0f} m2 can be reached, {added:.0f} m2 of the floor completed, "
          f"camera {np.median(path[:, 2]) - floor:.2f} m above the floor, {len(F)} faces, size {np.ptp(V, axis=0).round(1).tolist()} m")


if __name__ == "__main__":
    main()
