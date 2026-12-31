#!/usr/bin/env python3
"""Sequences as the figures and the video draw them: camera, photo, measured surface and maps.

    scene = open_scene("rellis/00000")            # or kitti360/<sequence>, scannet/<scene>
    K, size, T = scene.camera(320)                # intrinsics, image size, world -> camera
    photo = scene.photo(320)                      # undistorted RGB image
    xyz, reference = scene.surface()              # voxels with a return, and their annotation
    cells = scene.map("hesfm")                    # one row per cell with the columns COLUMNS
    row = scene.answer(cells, xyz)                # the row of `cells` at each position, -1 if unknown

A map also fills cells above and below the ground. A figure therefore asks the map only at the voxels
that a sensor has measured, which is also where the maps are scored.

Folders: network outputs under $RUNS (~/hesfm_runs/paper), maps as hesfm_benchmark --dump-map writes them
in $MAPS/<method>_<sequence>/map_final.csv (~/hesfm_runs/final/maps), datasets in $DATA (~/hesfm_dataset).
"""
import glob
import heapq
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [p for p in (os.path.join(HERE, "..", "benchmark"), os.path.join(HERE, ".."), HERE) if p not in sys.path]
from frame_format import read_frame                                                      # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES, LEGEND_CLASSES                          # noqa: E402

RUNS = os.path.expanduser(os.environ.get("RUNS", "~/hesfm_runs/paper"))
MAPS = os.path.expanduser(os.environ.get("MAPS", "~/hesfm_runs/final/maps"))
DATA = os.path.expanduser(os.environ.get("DATA", "~/hesfm_dataset"))
CACHE = os.path.join(os.path.dirname(MAPS), "surface")
# S-BKI and EBS are the maps with the best constant radius on the development data
TITLES = {"no_kernel": "no kernel", "s_bki": "S-BKI, released radius", "s_bki_tuned": "S-BKI", "ebs": "EBS, released radius", "ebs_tuned": "EBS",
          "hesfm": "HESFM"}
ACCENT = "#D55E00"                                                                       # the color of HESFM
COLUMNS = ["x", "y", "z", "label", "conf", "vacuity", "conflict", "f_trav", "f_obs", "nav_cost", "weight",
           "point", "space", "time", "shape", "measured"]


def keys(xyz, size, origin=0.0):
    """One integer per voxel, 19 bits per axis, so that 6 bits remain for a class."""
    i = np.floor((xyz - origin) / size + 1e-6).astype(np.int64) + (1 << 18)
    return (i[:, 0] << 38) | (i[:, 1] << 19) | i[:, 2]


def transform(T, xyz):
    return xyz @ T[:3, :3].T + T[:3, 3]


def crop(photo, aspect, x=0.5, y=0.5):
    """The largest part of a photo with this ratio of width to height, and its first column and row. Of what is cut, the share x lies on
    the left and the share y at the top."""
    h, w = photo.shape[:2]
    cw, ch = min(w, int(round(h * aspect))), min(h, int(round(w / aspect)))
    u, v = int(round(x * (w - cw))), int(round(y * (h - ch)))
    return photo[v:v + ch, u:u + cw], (u, v)


def lighter(photo):
    """A little brighter, as print makes dark photos darker."""
    return np.rint(255 * (photo / 255.0) ** 0.8).astype(np.uint8)


def orbit(center, distance, azim, elev, view_angle=33.0):
    """A camera that looks at a point from this distance [m], with 0 = from -y and positive = from +x."""
    a, e = np.radians(azim), np.radians(elev)
    eye = np.asarray(center, float) + distance * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
    return dict(position=eye, focal=np.asarray(center, float), up=(0.0, 0.0, 1.0), view_angle=view_angle, center=(0.0, 0.0))


def pixels(camera, xyz, size):
    """Where points land in a picture that `orbit` took."""
    ahead = camera["focal"] - camera["position"]
    ahead = ahead / np.linalg.norm(ahead)
    right = np.cross(ahead, camera["up"])
    right /= np.linalg.norm(right)
    p = np.asarray(xyz, float) - camera["position"]
    f = size[1] / 2 / np.tan(np.radians(camera["view_angle"]) / 2) / (p @ ahead)
    return np.stack([size[0] / 2 + f * (p @ right), size[1] / 2 + f * (p @ np.cross(ahead, right))], 1)


def aerial(xyz, camera, size, voxel):
    """The voxel at each pixel of a picture that `orbit` took, -1 for none, and its shade from 0 to 1."""
    z = camera["focal"] - camera["position"]
    z /= np.linalg.norm(z)
    x = np.cross(z, camera["up"])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z])
    T[:3, 3] = -T[:3, :3] @ camera["position"]
    f = size[1] / 2 / np.tan(np.radians(camera["view_angle"]) / 2)
    at, shade = Splat(xyz, voxel)([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], T, size)
    return at.cpu().numpy(), shade.cpu().numpy()


class Splat:
    """Voxels as squares of their projected size, the nearest one on top. A square has a bright upper part and a
    darker lower part, as the top and the side of a cube, and the picture is darker where the depth jumps."""

    def __init__(self, xyz, voxel, grow=1.25):
        import torch
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0           # other programs may fill the GPU
        self.torch, self.device = torch, "cuda" if free > 1.5e9 else "cpu"
        self.xyz, self.side = torch.as_tensor(np.asarray(xyz), dtype=torch.float32, device=self.device), voxel * grow

    def __call__(self, *args, **options):
        """(voxel at each pixel or -1, shade) for the camera matrix K and the pose T, world -> camera."""
        try:
            return self.draw(*args, **options)
        except RuntimeError as e:
            if self.device == "cpu" or "out of memory" not in str(e):
                raise
            self.device, self.xyz = "cpu", self.xyz.cpu()
            return self.draw(*args, **options)

    def draw(self, K, T, size, keep=None, strength=22.0, radii=(2, 6), nearest=0.6):
        torch, device, (w, h) = self.torch, self.device, size
        T = torch.as_tensor(np.asarray(T), dtype=torch.float32, device=device)
        p = self.xyz @ T[:3, :3].T + T[:3, 3]
        ok = p[:, 2] > nearest
        if keep is not None:
            ok = ok & torch.as_tensor(keep, device=device)
        i = torch.nonzero(ok)[:, 0]
        z = p[i, 2]
        u, v = K[0][0] * p[i, 0] / z + K[0][2], K[1][1] * p[i, 1] / z + K[1][2]
        n = torch.clamp(torch.ceil(K[0][0] * self.side / z), 1, 80).long()                # side of the square in pixels
        ok = (u > -n) & (u < w + n) & (v > -n) & (v < h + n)
        i, z, u, v, n = i[ok], z[ok], u[ok], v[ok], n[ok]
        key = ((z * 1000).long() << 32) | i                                              # depth in mm, then the voxel
        x0, y0 = torch.round(u - n / 2).long(), torch.round(v - n / 2).long()
        down = -float(T[2, 2])                                                           # sine of the angle at which the camera looks down
        top = max(down, 0.0) / (max(down, 0.0) + np.sqrt(max(1 - down * down, 1e-6)))    # share of the top in the outline of a cube
        none = 1 << 62
        best = torch.full((h * w,), none, dtype=torch.int64, device=device)
        for s in torch.unique(n).tolist():
            step = torch.arange(s, device=device)
            side = ((step >= round(s * top)) & (s > 2)).long() << 31
            for part in torch.split(torch.nonzero(n == s)[:, 0], max(1, 6_000_000 // (s * s))):
                x = (x0[part, None, None] + step[None, None, :]).expand(-1, s, s).reshape(-1)
                y = (y0[part, None, None] + step[None, :, None]).expand(-1, s, s).reshape(-1)
                k = (key[part, None, None] | side[None, :, None]).expand(-1, s, s).reshape(-1)
                inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                best.scatter_reduce_(0, (y * w + x)[inside], k[inside], "amin")
        best = best.view(h, w)
        hit = best < none
        depth = torch.log2(torch.where(hit, (best >> 32).float() / 1000, torch.tensor(1e6, device=device)))
        dark = torch.zeros_like(depth)
        for r in radii:                                                                  # eye-dome lighting
            for shift in ((r, 0), (-r, 0), (0, r), (0, -r)):
                dark += torch.clamp(depth - torch.roll(depth, shift, (0, 1)), 0, 0.12) / (4 * len(radii))
        shade = torch.exp(-strength * dark) * torch.where((best >> 31) & 1 > 0, 0.78, 1.0)
        return torch.where(hit, best & 0x7FFFFFFF, -1), shade


class Scene:
    dataset, cell, voxel, reach, crop = "", 0.2, 0.1, 60.0, (0.0, 1.0)                   # reach: how far a picture shows [m]
    upright = np.eye(4)                                                                  # map frame -> a frame with z up
    colors, names, legend = CLASS_RGB, DISPLAY_NAMES, LEGEND_CLASSES

    def __init__(self, sequence):
        self.sequence = sequence
        self.frames_dir = os.path.join(RUNS, self.dataset, "frames", sequence)
        with open(os.path.join(self.frames_dir, "index.json")) as fh:
            self.index = json.load(fh)
        self.frames = [f["index"] for f in self.index["frames"]]
        self.open()

    def surface(self):
        """Voxels with a return of any frame, and the annotation that most of their returns carry."""
        kept = os.path.join(CACHE, f"{self.sequence}.npz")
        if not os.path.exists(kept):
            K, voxel, count = len(self.names), [], []
            for f in self.index["frames"]:
                frame = read_frame(os.path.join(self.frames_dir, f["file"]))
                ok = frame["gt"] < K
                v, n = np.unique(keys(frame["xyz"][ok].astype(float), self.voxel) * 64 + frame["gt"][ok], return_counts=True)
                voxel.append(v)
                count.append(n)
            code, back = np.unique(np.concatenate(voxel), return_inverse=True)
            count = np.bincount(back, weights=np.concatenate(count))
            order = np.lexsort((-count, code >> 6))
            best = code[order][np.unique(code[order] >> 6, return_index=True)[1]]
            k = best >> 6
            i = np.stack([k >> 38, (k >> 19) & 0x7FFFF, k & 0x7FFFF], 1)
            os.makedirs(CACHE, exist_ok=True)
            np.savez(kept, xyz=((i - (1 << 18) + 0.5) * self.voxel).astype(np.float32), label=(best & 63).astype(np.uint8))
        z = np.load(kept)
        return z["xyz"].astype(np.float64), z["label"].astype(int)

    def map(self, method, folder=MAPS):
        path = os.path.join(folder, f"{method}_{self.sequence}", "map_final.csv")
        kept = path[:-4] + ".npy"                                                        # the text is read once and may then be deleted
        if not os.path.exists(kept) or (os.path.exists(path) and os.path.getmtime(kept) < os.path.getmtime(path)):
            import pandas as pd
            np.save(kept, pd.read_csv(path, dtype=np.float32).to_numpy())
        return np.load(kept)

    def answer(self, cells, xyz):
        origin = np.mod(cells[0, :3].astype(float) - self.cell / 2, self.cell)           # a map starts its grid at the first pose
        near = np.flatnonzero(((cells[:, :3] > xyz.min(0) - self.cell) & (cells[:, :3] < xyz.max(0) + self.cell)).all(1))
        if not len(near):
            return np.full(len(xyz), -1)
        have = keys(cells[near, :3].astype(float), self.cell, origin)
        order = np.argsort(have)
        want = keys(xyz, self.cell, origin)
        at = order[np.minimum(np.searchsorted(have[order], want), len(have) - 1)]
        return np.where(have[at] == want, near[at], -1)

    def project(self, i, xyz):
        """Indices of the points inside image i, their pixels and their depths."""
        K, (w, h), T = self.camera(i)
        p = transform(T, xyz)
        front = np.flatnonzero(p[:, 2] > 0.1)
        uv = (p[front] / p[front, 2:]) @ K[:2].T
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= self.crop[0] * h) & (uv[:, 1] < self.crop[1] * h)
        return front[inside], uv[inside], p[front[inside], 2]

    def plan(self, cells, start, goal, height=2.0):
        """Shortest path over the columns of the map, where a step costs its length times (0.05 + risk)."""
        m = dict(zip(COLUMNS, cells.T))
        lo = cells[:, :2].min(0)
        ij = np.rint((cells[:, :2] - lo) / self.cell).astype(int)
        shape = ij.max(0) + 1
        ground = np.full(shape, np.inf)
        solid = m["weight"] > 1
        np.minimum.at(ground, tuple(ij[solid].T), m["z"][solid])
        risk = np.full(shape, -1.0)
        low = solid & (m["z"] < ground[tuple(ij.T)] + height)
        np.maximum.at(risk, tuple(ij[low].T), m["nav_cost"][low] / 100)
        risk[risk < 0] = 1.0
        a, b = (tuple(np.rint((np.asarray(p[:2]) - lo) / self.cell).astype(int)) for p in (start, goal))
        best, back, queue = {a: 0.0}, {}, [(0.0, a)]
        while queue:
            cost, n = heapq.heappop(queue)
            if n == b:
                break
            if cost > best[n]:
                continue
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    k = (n[0] + dx, n[1] + dy)
                    if (dx or dy) and 0 <= k[0] < shape[0] and 0 <= k[1] < shape[1]:
                        c = cost + np.hypot(dx, dy) * self.cell * (0.05 + risk[k])
                        if c < best.get(k, np.inf):
                            best[k], back[k] = c, n
                            heapq.heappush(queue, (c, k))
        path = [b]
        while path[-1] != a:
            path.append(back[path[-1]])
        path = np.array(path[::-1])
        z = ground[tuple(path.T)]
        z = np.where(np.isfinite(z), z, np.median(z[np.isfinite(z)]))
        return np.column_stack([path * self.cell + lo, z + 0.15]), risk[tuple(path.T)]


class Rellis(Scene):
    dataset, crop = "rellis", (0.22, 1.0)

    def open(self):
        import rellis_lidar
        self.lib, self.folder = rellis_lidar, os.path.join(DATA, "Rellis-3D", "Rellis-3D", self.sequence)
        self.calib = rellis_lidar.load_sequence_calib(self.folder, lidar="os1")

    def pose(self, i):
        """Sensor -> world."""
        return self.calib.T_lidar_world(i, 0)

    def camera(self, i):
        return self.calib.K, (self.calib.img_w, self.calib.img_h), self.calib.T_lidar_cam @ np.linalg.inv(self.pose(i))

    def photo(self, i, raw=False):
        import cv2
        image = cv2.imread(glob.glob(os.path.join(self.folder, "pylon_camera_node", f"frame{i:06d}-*.jpg"))[0])
        return (image if raw else cv2.undistort(image, self.calib.K, self.lib.DIST_COEFF))[:, :, ::-1]


class Kitti360(Scene):
    dataset, crop = "kitti360", (0.0, 1.0)
    # Colors of the Cityscapes labels
    colors = np.array([[128, 64, 128], [244, 35, 232], [70, 70, 70], [190, 153, 153], [153, 153, 153], [220, 220, 0], [107, 142, 35],
                       [152, 251, 152], [220, 20, 60], [0, 0, 142], [0, 0, 70]]) / 255.0
    names = ["road", "sidewalk", "building", "fence", "pole", "sign", "vegetation", "terrain", "person", "car", "truck"]
    legend = list(range(11))

    def open(self):
        import kitti360_lidar
        self.lib, self.folder = kitti360_lidar, os.path.join(DATA, "KITTI-360")
        self.calib = kitti360_lidar.load_sequence_calib(self.folder, self.sequence)

    def pose(self, i):
        return self.calib.T_velo_bench(i, self.index["world_frame_index"])

    def camera(self, i):
        return self.calib.K, (self.calib.img_w, self.calib.img_h), self.calib.T_velo_rect @ np.linalg.inv(self.pose(i))

    def photo(self, i):
        import cv2
        return cv2.imread(self.lib.image_path(self.folder, self.sequence, i))[:, :, ::-1]


class ScanNet(Scene):
    dataset, cell, voxel, reach = "scannet", 0.05, 0.025, 10.0
    # Colors of the ScanNet benchmark by the 37 classes of SUN RGB-D. Of the classes that it leaves out, shelves and tv get a color, the others are gray
    names = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture", "counter", "blinds",
             "desk", "shelves", "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling", "books", "fridge", "tv",
             "paper", "towel", "shower curtain", "box", "whiteboard", "person", "night stand", "toilet", "sink", "lamp", "bathtub", "bag"]
    colors = np.full((37, 3), 0.62)
    for _k, _rgb in {0: (174, 199, 232), 1: (152, 223, 138), 2: (31, 119, 180), 3: (255, 187, 120), 4: (188, 189, 34), 5: (140, 86, 75),
                     6: (255, 152, 150), 7: (214, 39, 40), 8: (197, 176, 213), 9: (148, 103, 189), 10: (196, 156, 148), 11: (23, 190, 207),
                     13: (247, 182, 210), 15: (219, 219, 141), 23: (255, 127, 14), 27: (158, 218, 229), 32: (44, 160, 44),
                     33: (112, 128, 144), 35: (227, 119, 194), 14: (96, 207, 209), 24: (70, 70, 70)}.items():
        colors[_k] = np.array(_rgb) / 255.0
    legend = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15]

    def open(self):
        from datasets.scannet_sens import SensReader
        self.reader = SensReader(os.path.join(DATA, "ScanNet", "scans", self.sequence, self.sequence + ".sens"))
        self.poses, self.offsets = self.reader.scan_index()
        self.upright = self.poses[self.index["world_pose_index"]]
        self.world = np.linalg.inv(self.upright)

    def pose(self, i):
        return self.world @ self.poses[i]

    def camera(self, i):
        size = (int(self.reader.color_width), int(self.reader.color_height))
        return np.asarray(self.reader.intrinsic_color, float)[:3, :3], size, np.linalg.inv(self.pose(i))

    def photo(self, i):
        return self.reader.decode_color(self.reader.frame_at(i, int(self.offsets[i])))


def open_scene(name):
    dataset, sequence = name.split("/")
    return {"rellis": Rellis, "kitti360": Kitti360, "scannet": ScanNet}[dataset](sequence)
