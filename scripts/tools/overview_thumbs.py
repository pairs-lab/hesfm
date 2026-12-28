#!/usr/bin/env python3
"""Pictures and numbers of the overview figure: one RELLIS-3D frame at every stage of HESFM.

    MAPS=<folder with hesfm_00000/map_final.csv> overview_thumbs.py --out paper/figures/overview/img

All pictures share the view of the camera: the photo, the returns of the scan, the label and the
vacuity of the network, and what the finished map gives on the measured surface. That is the label, the
Gaussians of the cells, the four sources of doubt, the base rate of traversable ground and the risk, with
a path that is planned on the risk. opinions.tex holds the opinions of three measurements and of the map
cell --cell that they reach, recomputed from the frames with the equations of the paper.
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
from scenes import COLUMNS, Splat, open_scene                          # noqa: E402
import rellis_lidar as RL                                              # noqa: E402
from frame_format import read_frame                                    # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES as NAMES               # noqa: E402
from render_voxels3d import render_camera                              # noqa: E402
from shapes_figure import CELL, COLORS, LOWER, SLOPE, UPPER, gaussians, moments          # noqa: E402

PKG = os.path.dirname(os.path.dirname(HERE))
CORRELATION, STRIDE = 0.4, 5                                           # of two frames, and of the frames in the map
PUDDLE, DIRT, GRASS, DRIVABLE = 0, 4, 5, [2, 3, 4, 5]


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


def base_rate(cells):
    """Share of the drivable classes among the measured cells of the same shape, for every cell."""
    m = dict(zip(COLUMNS, cells.T))
    K, seen = len(NAMES), m["measured"] > 0
    count = np.zeros((19, K))
    np.add.at(count, (m["shape"][seen].astype(int), m["label"][seen].astype(int)), 1)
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
    cells = np.c_[cells, base_rate(cells)]
    near = [np.linalg.norm(q[:, :2] - origin[:2], axis=1) < radius for q in (xyz, cells)]
    return dict(surface=xyz[near[0]], cells=cells[near[1]])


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


def outlines(image, g, K, T, scale, size, grow=1.15):
    """Draws ellipsoids into a picture of the camera, the nearest one on top."""
    p = g["mean"] @ T[:3, :3].T + T[:3, 3]
    cov = T[:3, :3] @ g["cov"] @ T[:3, :3].T
    keep = np.flatnonzero(p[:, 2] > 3.0)
    f = K[0, 0] * scale
    for i in keep[np.argsort(-p[keep, 2])]:
        x, y, z = p[i]
        J = np.array([[f / z, 0, -f * x / z ** 2], [0, f / z, -f * y / z ** 2]])
        w, v = np.linalg.eigh(J @ cov[i] @ J.T)
        u = (f * x / z + K[0, 2] * scale, K[1, 1] * scale * y / z + K[1, 2] * scale)
        if not (-20 < u[0] < size[0] + 20 and -20 < u[1] < size[1] + 20):
            continue
        axes = grow * np.sqrt(np.maximum(w, 0.3))
        box = (u, (2 * float(axes[1]), 2 * float(axes[0])), float(np.degrees(np.arctan2(v[1, 1], v[0, 1]))))
        cv2.ellipse(image, box, tuple(float(c) for c in 255 * COLORS[g["kind"][i]]), -1, cv2.LINE_AA)
        cv2.ellipse(image, box, (40, 40, 40), 1, cv2.LINE_AA)
    return image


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
    p.add_argument("--goal", type=float, default=16.0, help="metres ahead of the robot")
    p.add_argument("--cache", default=os.path.expanduser("~/hesfm_runs/figures/overview"))
    p.add_argument("--crop", type=float, nargs=2, default=(0.30, 1.0), help="part of the image height that is shown")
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

    def pixels(xyz):
        """Pixels in the resized photo and depths of world points."""
        q = np.c_[xyz, np.ones(len(xyz))] @ T.T
        uv = q[:, :3] @ calib.K.T
        return uv[:, :2] / uv[:, 2:] * scale, q[:, 2]

    def save(name, img, mark=True):
        img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
        if mark:                                             # the example cell
            c, depth = pixels(np.array([a.cell]))
            q = 0.5 * calib.K[0, 0] * scale * 0.5 / depth[0]
            for color, width in ((0, 11), (255, 5)):
                cv2.rectangle(img, *(tuple(int(v) for v in c[0] + s * q) for s in (-1, 1)), (color,) * 3, width, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, name), cv2.cvtColor(img[top:bottom], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])

    for name, cmap in (("bar_viridis.png", "viridis"), ("bar_risk.png", "RdYlGn_r")):
        bar = np.tile(colormap(cmap, np.linspace(0, 1, 256))[None], (24, 1, 1))
        cv2.imwrite(os.path.join(a.out, name), np.rint(255 * bar[..., ::-1]).astype(np.uint8))

    photo = cv2.resize(undistort(rgb, cv2.INTER_LINEAR), size, interpolation=cv2.INTER_AREA).astype(float)
    save("photo.jpg", photo, mark=False)

    frames = scene.index["frames"]
    scan = read_frame(os.path.join(folder, next(f["file"] for f in frames if f["index"] == a.frame)))
    r = np.linalg.norm(scan["xyz"] - scan["origin"], axis=1)
    uv, _ = pixels(scan["xyz"])
    img = np.ascontiguousarray((0.45 * photo + 0.0).astype(np.uint8))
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
    cells, at = near["cells"], scene.answer(near["cells"], near["surface"])
    m = dict(zip(COLUMNS + ["base"], cells.T))
    i = np.argmin(np.linalg.norm(cells[:, :3] - a.cell, axis=1))
    a.cell = cells[i, :3]

    def view(name, color, line=None):
        img, mask = render_camera(near["surface"][at >= 0], color[at[at >= 0]], calib.K, T, size=size,
                                  img_size=(calib.img_w, calib.img_h), mvox=scene.voxel, max_range=45.0, ambient=1.0, diffuse=0.0)
        out = photo.copy()
        out[mask] = 0.2 * photo[mask] + 0.8 * img[mask]
        out = np.ascontiguousarray(out.astype(np.uint8))
        for c, width in ((0, 15), (255, 8)) if line is not None else ():
            cv2.polylines(out, [np.rint(line * 8).astype(np.int32)], False, (c,) * 3, width, cv2.LINE_AA, 3)
        save(name, out)

    view("map_label.jpg", CLASS_RGB[m["label"].astype(int)])
    k = calib.K * scale
    shown = Splat(near["surface"][at >= 0], scene.voxel)([k[0], k[1], [0, 0, 1]], T, size)[0].cpu().numpy()[top:bottom]
    shown = at[at >= 0][shown[shown >= 0]]                             # the cell at each pixel
    for name in ("vacuity", "point", "space", "time"):                 # each on its own scale
        high = np.percentile(m[name][shown], 98)
        print(f"{name}: brightest at {high:.2f}")
        view(f"map_{name}.jpg", colormap("viridis", m[name], 0, high))
    view("map_base.jpg", colormap("viridis", m["base"]))

    g = cached(os.path.join(a.cache, f"gaussians_{a.seq}_{a.frame}.npz"), lambda: ellipsoids(scene, a.frame))
    print("Gaussians: line, plane, volume", np.bincount(g["kind"].astype(int), minlength=3))
    save("map_gaussians.jpg", outlines(np.ascontiguousarray((0.35 * photo).astype(np.uint8)), g, calib.K, T, scale, size))

    drive = np.array([calib.T_lidar_world(k, 0)[:3, 3] for k in range(a.frame, min(a.frame + 400, calib.num_poses))])
    goal = drive[np.argmax(np.linalg.norm(drive - origin, axis=1) > a.goal)]
    route, risk = scene.plan(cells, origin, goal)
    route = np.stack([np.convolve(np.pad(route[:, k], 4, mode="edge"), np.ones(9) / 9, "valid") for k in range(3)], 1)
    uv, depth = pixels(route)
    view("map_risk.jpg", colormap("RdYlGn_r", m["nav_cost"] / 100), uv[depth > 1.5])
    print(f"path to a point {a.goal:.0f} m ahead on the driven track, risk along it: mean {risk.mean():.2f}, largest {risk.max():.2f}")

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
             f"\\def\\opFrames{{{N}}}\\def\\opViews{{{views:.1f}}}"]
    with open(os.path.join(a.out, "opinions.tex"), "w") as fh:
        fh.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
