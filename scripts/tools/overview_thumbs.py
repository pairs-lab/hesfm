#!/usr/bin/env python3
"""Pictures and numbers of the overview figure: one RELLIS-3D scene at every stage of HESFM.

    MAPS=<folder with hesfm_00000/map_final.csv> overview_thumbs.py --out paper/figures/overview/img

The camera sees the photo, the returns of the scan, the label and the vacuity of the network, and the path that
is planned on the risk. A view from behind the robot shows the map at its levels: the measurements of three
frames, the cells with their labels and with their Gaussians, the four sources of doubt, the base rate of
traversable ground and the risk. opinions.tex holds the opinions of these measurements and of the map cell --cell
that they reach, recomputed from the frames with the equations of the paper. map_data.tex holds the classes that
the map gives to the cells of each surface shape, and the driven way.
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "benchmark"), HERE]
from scenes import COLUMNS, aerial, open_scene, orbit, pixels          # noqa: E402
import rellis_lidar as RL                                              # noqa: E402
from frame_format import read_frame                                    # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES as NAMES               # noqa: E402
from shapes_figure import CELL, COLORS, LOWER, SLOPE, UPPER, gaussians, moments          # noqa: E402

PKG = os.path.dirname(os.path.dirname(HERE))
CORRELATION, STRIDE = 0.4, 5                                           # of two frames, and of the frames in the map
PUDDLE, OBJECT, DIRT, GRASS, VEGETATION, DRIVABLE = 0, 1, 4, 5, 6, [2, 3, 4, 5]
BEHIND, AHEAD, HALF = 1.5, 27.0, 7.5                                    # the place that the view from behind shows [m]
DISTANCE, ELEVATION = 30.0, 38.0                                       # of this view
TALL, SHORT, FINE = (420, 689), (420, 640), 2                          # its pictures, drawn FINE times larger


def colormap(name, v, lo=0.0, hi=1.0):
    return plt.get_cmap(name)(np.clip((np.asarray(v, float) - lo) / (hi - lo), 0, 1))[..., :3]


def cached(path, make):
    if not os.path.exists(path):
        np.savez(path, **make())
    return dict(np.load(path))


def network(checkpoint, rgb, undistort):
    from evidential.segformer_infer import SegFormerInfer
    out = SegFormerInfer(checkpoint, device="cpu", scale=0.5).infer(rgb)          # one image needs no GPU
    return dict(label=undistort(out["label"], cv2.INTER_NEAREST), vacuity=undistort(out["unc"], cv2.INTER_LINEAR))


def shape_counts(cells):
    """Measured cells per surface shape and label."""
    m = dict(zip(COLUMNS, cells.T))
    seen = m["measured"] > 0
    count = np.zeros((19, len(NAMES)))
    np.add.at(count, (m["shape"][seen].astype(int), m["label"][seen].astype(int)), 1)
    return count


def base_rate(cells, count):
    """Share of the drivable classes among the measured cells of the same shape, for every cell."""
    m, K = dict(zip(COLUMNS, cells.T)), len(NAMES)
    prior = (count.sum(0) + 1) / (count.sum() + K)
    rate = (count + K * prior) / (count.sum(1, keepdims=True) + K)
    know = m["nav_cost"] < 100                                         # a cell without a measurement has the largest risk
    share = rate[:, DRIVABLE].sum(1)[m["shape"].astype(int)]
    risk = 1 - m["f_trav"] - share * m["vacuity"]                      # must agree with the risk that the map stores
    print(f"risk from the base rate against the map: largest difference {np.abs(risk - m['nav_cost'] / 100)[know].max():.3f}")
    return share


def around(scene, origin, radius=45.0):
    """The map cells and the measured surface around the robot."""
    xyz, cells = scene.surface()[0], scene.map("hesfm")
    count = shape_counts(cells)
    cells = np.c_[cells, base_rate(cells, count)]
    near = [np.linalg.norm(q[:, :2] - origin[:2], axis=1) < radius for q in (xyz, cells)]
    return dict(surface=xyz[near[0]], cells=cells[near[1]], count=count)


def ellipsoids(scene, frame, ahead=24.0, half=11.0, height=(-2.6, 2.4)):
    """Gaussians of the measured cells in front of the camera, from all frames of the map that pass by."""
    R, eye = scene.camera(frame)[2][:3, :3], scene.pose(frame)[:3, 3]          # rows of R: right, down and forward
    center = eye + 0.5 * ahead * R[2]
    size = np.array([ahead + 2, ahead + 2, height[1] - height[0]])
    lower = np.r_[center[:2] - size[:2] / 2, eye[2] + height[0]]
    near = [f for f in scene.index["frames"][::STRIDE] if np.linalg.norm(scene.pose(f["index"])[:2, 3] - center[:2]) < 45]
    print(f"{len(near)} frames for the Gaussians")
    shape = tuple(int(round(v / CELL)) for v in size)
    mean, cov, kind, _ = gaussians(*moments([os.path.join(scene.frames_dir, f["file"]) for f in near], lower, shape), lower, shape)
    side = np.abs((mean - eye) @ R[0]) < half
    return dict(mean=mean[side], cov=cov[side], kind=kind[side])


class FromBehind:
    """Pictures of the place in front of the robot, seen from above and behind it."""

    def __init__(self, scene, frame, surface, cells, cell):
        forward = scene.camera(frame)[2][2, :3] * (1, 1, 0)
        self.forward, self.eye = forward / np.linalg.norm(forward), scene.pose(frame)[:3, 3]
        self.side = np.array([self.forward[1], -self.forward[0], 0])
        center = self.eye + self.forward * (AHEAD + BEHIND) / 2 - (0, 0, 1.2)
        self.camera = orbit(center, DISTANCE, np.degrees(np.arctan2(-self.forward[0], self.forward[1])), ELEVATION)
        surface = surface[self.inside(surface)]
        at = scene.answer(cells, surface)
        self.surface, self.at, self.voxel = surface[at >= 0], at[at >= 0], scene.voxel
        square = np.array([(-1, -1), (-1, 1), (1, 1), (1, -1)])
        self.square = np.asarray(cell) + 0.42 * square @ np.stack([self.forward, self.side]) + (0, 0, 0.15)
        self.shown = {}

    def inside(self, xyz):
        d = xyz - self.eye
        return (d @ self.forward > BEHIND) & (d @ self.forward < AHEAD) & (np.abs(d @ self.side) < HALF) & (d[:, 2] < 2.6) & (d[:, 2] > -3.5)

    def canvas(self, size):
        return np.full((FINE * size[1], FINE * size[0], 3), 255, np.uint8)

    def line(self, img, xyz, size, closed, widths):
        uv = [np.rint(16 * FINE * pixels(self.camera, xyz, size)).astype(np.int32)]
        for color, width in zip((0, 255), widths):
            cv2.polylines(img, uv, closed, (color,) * 3, width * FINE, cv2.LINE_AA, 4)

    def finish(self, img, size):
        """Marks the example cell and brings the picture to its size."""
        self.line(img, self.square, size, True, (6, 3))
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    def cells(self, color, size, path=None):
        """The surface in the color of its cells."""
        if size not in self.shown:
            self.shown[size] = aerial(self.surface, self.camera, tuple(FINE * v for v in size), self.voxel)
        at, shade = self.shown[size]
        img, hit = self.canvas(size), at >= 0
        img[hit] = 255 * color[self.at[at[hit]]] * shade[hit, None]
        if path is not None:
            self.line(img, path[(path - self.eye) @ self.forward > 2.0], size, False, (13, 8))
        return self.finish(img, size)

    def seen(self, size=SHORT):
        """The cell at each pixel."""
        at = self.shown[size][0]
        return self.at[at[at >= 0]]

    def points(self, xyz, color, size, radius=0.055):
        focal = FINE * size[1] / 2 / np.tan(np.radians(self.camera["view_angle"]) / 2)
        keep = self.inside(xyz)
        uv, color = FINE * pixels(self.camera, xyz[keep], size), color[keep]
        view = self.camera["focal"] - self.camera["position"]
        depth = (xyz[keep] - self.camera["position"]) @ view / np.linalg.norm(view)
        img = self.canvas(size)
        for i in np.argsort(-depth):
            cv2.circle(img, (int(uv[i, 0]), int(uv[i, 1])), max(2, int(round(radius * focal / depth[i]))),
                       tuple(float(v) for v in 255 * color[i]), -1, cv2.LINE_AA)
        return self.finish(img, size)

    def gaussians(self, g, size, grow=1.15):
        ahead = self.camera["focal"] - self.camera["position"]
        ahead = ahead / np.linalg.norm(ahead)
        right = np.cross(ahead, self.camera["up"])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(ahead, right), ahead])
        f = FINE * size[1] / 2 / np.tan(np.radians(self.camera["view_angle"]) / 2)
        keep = self.inside(g["mean"])
        p, cov, kind = (g["mean"][keep] - self.camera["position"]) @ R.T, R @ g["cov"][keep] @ R.T, g["kind"][keep].astype(int)
        img = self.canvas(size)
        for i in np.argsort(-p[:, 2]):
            x, y, z = p[i]
            J = np.array([[f / z, 0, -f * x / z ** 2], [0, f / z, -f * y / z ** 2]])
            w, v = np.linalg.eigh(J @ cov[i] @ J.T)
            axes = 2 * grow * np.sqrt(np.maximum(w, 0.8))
            box = ((float(f * x / z + FINE * size[0] / 2), float(f * y / z + FINE * size[1] / 2)), (float(axes[1]), float(axes[0])),
                   float(np.degrees(np.arctan2(v[1, 1], v[0, 1]))))
            cv2.ellipse(img, box, tuple(float(c) for c in 255 * COLORS[kind[i]]), -1, cv2.LINE_AA)
            cv2.ellipse(img, box, (45, 45, 45), 1, cv2.LINE_AA)
        return self.finish(img, size)


def cell_opinion(folder, frames, cell):
    """Opinion of a cell with its sources of doubt, and the measurements behind it."""
    M, V, W, Qpt, Qfr, N, told = 0.0, 0.0, 0.0, 0.0, 0.0, 0, []
    for f in frames:
        d = read_frame(os.path.join(folder, f["file"]))
        near = np.linalg.norm(d["xyz"] - cell, axis=1) < UPPER + CELL
        if not near.any():
            continue
        xyz, alpha = d["xyz"][near].astype(float), d["alpha"][near].astype(float)
        strength = alpha.sum(1)
        b, u = (alpha - 1) / strength[:, None], alpha.shape[1] / strength
        r = np.linalg.norm(xyz - d["origin"], axis=1)
        _, group = np.unique(np.floor((xyz - cell) / CELL + 0.5 + 1e-6), axis=0, return_inverse=True)
        m = np.zeros(alpha.shape[1])
        for g in range(group.max() + 1):                     # the points of one cell and frame leave together
            q = group == g
            reach = float(np.clip(SLOPE * r[q].mean(), LOWER, UPPER))
            z = np.linalg.norm(xyz[q].mean(0) - cell) / reach
            if z >= 1:
                continue
            w = (LOWER / reach) ** 2 * (1 - z) ** 4 * (4 * z + 1)
            m, V, W = m + w * b[q].sum(0), V + w * u[q].sum(), W + w * q.sum()
            Qpt += w * (b[q].sum(1) - b[q].max(1)).sum()
            told.append(dict(frame=f["index"], range=r[q].mean(), reach=reach, weight=w, b=b[q].mean(0), u=u[q].mean()))
        if m.sum() > 0:
            M, Qfr, N = M + m, Qfr + m.sum() - m.max(), N + 1
    views = N / (1 + (N - 1) * CORRELATION)
    total = views * M.sum() + V
    parts = views * np.array([Qpt, Qfr - Qpt, M.sum() - M.max() - Qfr]) / total
    return views * M / total, V / total, parts, N, views, told


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="00000")
    p.add_argument("--frame", type=int, default=799)
    p.add_argument("--cell", type=float, nargs=3, default=(-69.226, 19.098, 2.056), help="map cell of the bars")
    p.add_argument("--told", type=int, nargs="+", default=(799, 739, 570), help="frames of the three measurements")
    p.add_argument("--goal", type=float, default=20.0, help="metres ahead of the robot")
    p.add_argument("--cache", default=os.path.expanduser("~/hesfm_runs/figures/overview"))
    p.add_argument("--crop", type=float, nargs=2, default=(0.30, 1.0), help="part of the image height that is shown")
    p.add_argument("--aspect", type=float, default=20 / 13.35, help="of the pictures of the camera, which lose their sides")
    p.add_argument("--size", type=int, nargs=2, default=(1200, 750))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    scene = open_scene("rellis/" + a.seq)
    calib, folder, rgb = scene.calib, scene.frames_dir, scene.photo(a.frame, raw=True)
    size = tuple(a.size)
    top, bottom = (int(round(f * size[1])) for f in a.crop)
    scale = size[0] / calib.img_w
    mx, my = cv2.initUndistortRectifyMap(calib.K, RL.DIST_COEFF, None, calib.K, (calib.img_w, calib.img_h), cv2.CV_32FC1)
    origin = calib.T_lidar_world(a.frame, 0)[:3, 3]
    T = calib.T_lidar_cam @ np.linalg.inv(calib.T_lidar_world(a.frame, 0))

    def undistort(img, how):
        return cv2.remap(img, mx, my, how)

    def on_photo(xyz):
        """Pixels in the resized photo and depths of world points."""
        q = np.c_[xyz, np.ones(len(xyz))] @ T.T
        uv = q[:, :3] @ calib.K.T
        return uv[:, :2] / uv[:, 2:] * scale, q[:, 2]

    def write(name, img):
        cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

    def save(name, img, mark=True):
        """A picture of the camera without its upper part and its sides."""
        img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
        if mark:                                             # the example cell
            c, depth = on_photo(np.array([a.cell]))
            q = 0.5 * calib.K[0, 0] * scale * 0.5 / depth[0]
            for color, width in ((0, 11), (255, 5)):
                cv2.rectangle(img, *(tuple(int(v) for v in c[0] + s * q) for s in (-1, 1)), (color,) * 3, width, cv2.LINE_AA)
        width = int(round((bottom - top) * a.aspect))
        left = (img.shape[1] - width) // 2
        write(name, img[top:bottom, left:left + width])

    for name, cmap in (("bar_viridis.png", "viridis"), ("bar_risk.png", "RdYlGn_r")):
        bar = np.tile(colormap(cmap, np.linspace(0, 1, 256))[None], (24, 1, 1))
        cv2.imwrite(os.path.join(a.out, name), np.rint(255 * bar[..., ::-1]).astype(np.uint8))

    photo = cv2.resize(undistort(rgb, cv2.INTER_LINEAR), size, interpolation=cv2.INTER_AREA).astype(float)
    save("photo.jpg", photo, mark=False)

    frames = scene.index["frames"]
    scan = read_frame(os.path.join(folder, next(f["file"] for f in frames if f["index"] == a.frame)))
    r = np.linalg.norm(scan["xyz"] - scan["origin"], axis=1)
    uv, _ = on_photo(scan["xyz"])
    img = np.ascontiguousarray((0.45 * photo).astype(np.uint8))
    for (x, y), c in zip(uv[np.argsort(-r)], 255 * colormap("turbo", np.log(np.sort(r)[::-1]), np.log(4), np.log(45))):
        cv2.circle(img, (int(x), int(y)), 2, tuple(float(v) for v in c), -1, cv2.LINE_AA)
    save("returns.jpg", img, mark=False)

    net = cached(os.path.join(a.cache, f"network_{a.seq}_{a.frame}.npz"),
                 lambda: network(os.path.join(PKG, "checkpoints", f"edl_ff_f{a.seq[-1]}", "last.pth"), rgb, undistort))
    label = cv2.resize(net["label"], size, interpolation=cv2.INTER_NEAREST)
    vacuity = cv2.resize(net["vacuity"], size, interpolation=cv2.INTER_AREA)
    save("pixel_label.jpg", 0.3 * photo + 0.7 * 255 * CLASS_RGB[label])
    save("pixel_vacuity.jpg", 0.15 * photo + 0.85 * 255 * colormap("viridis", vacuity))

    near = cached(os.path.join(a.cache, f"map_{a.seq}_{a.frame}.npz"), lambda: around(scene, origin))
    cells = near["cells"]
    m = dict(zip(COLUMNS + ["base"], cells.T))
    i = np.argmin(np.linalg.norm(cells[:, :3] - a.cell, axis=1))
    a.cell = cells[i, :3]

    behind = FromBehind(scene, a.frame, near["surface"], cells, a.cell)
    measured = [read_frame(os.path.join(folder, next(f["file"] for f in frames if f["index"] == q))) for q in a.told]
    write("level_points.jpg", behind.points(np.concatenate([q["xyz"] for q in measured]).astype(float),
                                            CLASS_RGB[np.concatenate([q["alpha"].argmax(1) for q in measured])], TALL))
    write("level_label.jpg", behind.cells(CLASS_RGB[m["label"].astype(int)], TALL))
    g = cached(os.path.join(a.cache, f"gaussians_{a.seq}_{a.frame}.npz"), lambda: ellipsoids(scene, a.frame))
    write("level_gaussian.jpg", behind.gaussians(g, TALL))
    write("level_base.jpg", behind.cells(colormap("viridis", m["base"]), SHORT))
    for name in ("vacuity", "point", "space", "time"):                 # each on its own scale
        high = np.percentile(m[name][behind.seen()], 98)
        print(f"{name}: brightest at {high:.3f}")
        write(f"level_{name}.jpg", behind.cells(colormap("viridis", m[name], 0, high), SHORT))

    ways = np.array([calib.T_lidar_world(k, 0)[:3, 3] for k in range(calib.num_poses)])
    drive = ways[a.frame:a.frame + 400]
    goal = drive[np.argmax(np.linalg.norm(drive - origin, axis=1) > a.goal)]
    route, risk = scene.plan(cells, origin, goal)
    route = np.stack([np.convolve(np.pad(route[:, k], 4, mode="edge"), np.ones(9) / 9, "valid") for k in range(3)], 1)
    print(f"path to a point {a.goal:.0f} m ahead on the driven track, risk along it: mean {risk.mean():.3f}, largest {risk.max():.2f}")
    write("level_risk.jpg", behind.cells(colormap("RdYlGn_r", m["nav_cost"] / 100), SHORT, route))
    t = np.linspace(0, len(route) - 1, 400)                            # the same path on the photo, as a band on the ground
    uv, depth = on_photo(np.stack([np.interp(t, np.arange(len(route)), route[:, k]) for k in range(3)], 1))
    uv, half = uv[depth > 2.0], 0.16 * calib.K[0, 0] * scale / depth[depth > 2.0]
    band = [np.rint(16 * np.r_[np.c_[uv[:, 0] - half, uv[:, 1]], np.c_[uv[:, 0] + half, uv[:, 1]][::-1]]).astype(np.int32)]
    img = np.ascontiguousarray(photo.astype(np.uint8))
    cv2.fillPoly(img, band, (244,) * 3, cv2.LINE_AA, 4)
    cv2.polylines(img, band, True, (0, 0, 0), 4, cv2.LINE_AA, 4)
    high = int(0.86 * size[1])
    wide = int(high * SHORT[0] / SHORT[1] * 20 / 14)                   # as high as the maps and 20 mm wide beside their 14 mm
    left = int(0.46 * size[0]) - wide // 2
    write("path.jpg", img[size[1] - high:, left:left + wide])

    b, u, parts, N, views, told = cell_opinion(folder, frames[::STRIDE], np.array(a.cell))
    print(f"cell: belief {dict((n, round(float(v), 3)) for n, v in zip(NAMES, b) if v > 0.005)}, vacuity {u:.3f}, sources {np.round(parts, 3)}, "
          f"{N} frames worth {views:.2f}")
    print(f"map:  belief {1 - m['vacuity'][i] - m['conflict'][i]:.3f}, vacuity {m['vacuity'][i]:.3f}, sources "
          f"{np.round([m[k][i] for k in ('point', 'space', 'time')], 3)}, base rate {m['base'][i]:.3f}, risk {m['nav_cost'][i] / 100:.2f}")
    text = ["% Written by scripts/tools/overview_thumbs.py: name / belief in puddle, dirt, grass / vacuity"]
    for name, f in zip("ABC", a.told):
        t = max((t for t in told if t["frame"] == f), key=lambda t: t["weight"])
        print(f"measurement {name}: frame {f}, range {t['range']:.1f} m, reach {t['reach']:.2f} m, weight {t['weight']:.3f}, "
              f"belief {dict((n, round(float(v), 2)) for n, v in zip(NAMES, t['b']) if v > 0.005)}, vacuity {t['u']:.2f}")
        text.append(f"\\def\\op{name}{{{t['b'][PUDDLE]:.3f}/{t['b'][DIRT]:.3f}/{t['b'][GRASS]:.3f}/{t['u']:.3f}}}"
                    f"\\def\\op{name}range{{{t['range']:.0f}}}\\def\\op{name}reach{{{t['reach']:.2f}}}")
    text += [f"\\def\\opCell{{{b[PUDDLE]:.3f}/{b[DIRT]:.3f}/{b[GRASS]:.3f}/{u:.3f}}}",
             f"\\def\\opSources{{{b.max():.3f}/{parts[0]:.3f}/{parts[1]:.3f}/{parts[2]:.3f}/{u:.3f}}}",
             f"\\def\\opRead{{{b[DIRT] + b[GRASS]:.3f}/{m['base'][i] * u:.3f}/{b[PUDDLE] + (1 - m['base'][i]) * u:.3f}}}",
             f"\\def\\opFrames{{{N}}}\\def\\opViews{{{views:.1f}}}\\def\\opObs{{{m['f_obs'][i]:.3f}}}"]
    with open(os.path.join(a.out, "opinions.tex"), "w") as fh:
        fh.write("\n".join(text) + "\n")

    share = 100 * near["count"] / np.maximum(near["count"].sum(1, keepdims=True), 1)
    rows = [f"{k // 3}/{k % 3}/" + "/".join(f"{v:.1f}" for v in (share[k, DRIVABLE].sum() - share[k, GRASS], *share[k, [GRASS, PUDDLE, VEGETATION, OBJECT]]))
            for k in range(18)]
    way = np.c_[ways[:, 1], -ways[:, 0]]                               # the longer side of the drive lies along x
    low, long = way.min(0), np.ptp(way[:, 0])
    dots = lambda q: " ".join(f"({x:.3f},{y:.3f})" for x, y in (np.atleast_2d(q) - low) / long)
    with open(os.path.join(a.out, "map_data.tex"), "w") as fh:
        fh.write("% Written by scripts/tools/overview_thumbs.py: slope step / line, plane or volume / percent of the cells of this shape with\n"
                 "% the label dirt (or another ground without plants), grass, puddle, vegetation, object\n"
                 f"\\def\\shapeTable{{{','.join(rows)}}}\n% the driven way, and the robot on it\n"
                 f"\\def\\driveWay{{{dots(way[::60])}}}\n\\def\\driveNow{{{dots(way[a.frame])}}}\n")


if __name__ == "__main__":
    main()
