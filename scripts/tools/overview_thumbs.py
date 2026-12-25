#!/usr/bin/env python3
"""Pictures and numbers of the overview figure: one RELLIS-3D frame at every stage of HESFM.

    overview_thumbs.py --seq 00000 --frame 799 --out paper/figures/overview

All pictures share the view of the camera: the photo, the returns of the scan, the label and the
vacuity of the network, and the label, vacuity, conflict and risk that the finished map gives on the
measured surface, with a path that is planned on the risk. opinions.tex holds the opinions of three
measurements and of the map cell --cell that they reach, recomputed from the frames with the equations
of the paper.
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scenes import COLUMNS, open_scene                                 # noqa: E402
import rellis_lidar as RL                                              # noqa: E402
from frame_format import read_frame                                    # noqa: E402
from render_map import CLASS_RGB, DISPLAY_NAMES as NAMES               # noqa: E402
from render_voxels3d import render_camera                              # noqa: E402

PKG = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CELL, SLOPE, LOWER, UPPER = 0.2, 0.04, 0.3, 1.0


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


def around(scene, origin, radius=45.0):
    """The map cells and the measured surface around the robot."""
    xyz, cells = scene.surface()[0], scene.map("hesfm")
    near = [np.linalg.norm(q[:, :2] - origin[:2], axis=1) < radius for q in (xyz, cells)]
    return dict(surface=xyz[near[0]], cells=cells[near[1]])


def cell_opinion(folder, frames, cell):
    """Kernel-weighted mean of the opinions that reach a cell, and the measurements behind it."""
    belief, vacuity, weight, told = 0.0, 0.0, 0.0, []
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
        for g in range(group.max() + 1):                     # the points of one cell and frame leave together
            q = group == g
            reach = float(np.clip(SLOPE * r[q].mean(), LOWER, UPPER))
            rho = np.linalg.norm(xyz[q].mean(0) - cell) / reach
            if rho >= 1:
                continue
            w = (LOWER / reach) ** 2 * (1 - rho) ** 4 * (4 * rho + 1)
            belief, vacuity, weight = belief + w * b[q].sum(0), vacuity + w * u[q].sum(), weight + w * q.sum()
            told.append(dict(frame=f["index"], range=r[q].mean(), reach=reach, weight=w, b=b[q].mean(0), u=u[q].mean()))
    return belief / weight, vacuity / weight, weight, told


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq", default="00000")
    p.add_argument("--frame", type=int, default=799)
    p.add_argument("--cell", type=float, nargs=3, default=(-75.226, 21.498, 2.456), help="map cell of the bars")
    p.add_argument("--told", type=int, nargs="+", default=(849, 749, 560), help="frames of the three measurements")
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
    T_world_lidar = np.linalg.inv(calib.T_lidar_world(a.frame, 0))
    origin = calib.T_lidar_world(a.frame, 0)[:3, 3]
    T = calib.T_lidar_cam @ T_world_lidar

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
            c = pixels(np.array([a.cell]))[0][0]
            q = 0.5 * calib.K[0, 0] * scale * 0.7 / pixels(np.array([a.cell]))[1][0]
            for color, width in ((0, 9), (255, 4)):
                cv2.rectangle(img, *(tuple(int(v) for v in c + s * q) for s in (-1, 1)), (color,) * 3, width, cv2.LINE_AA)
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

    near = cached(os.path.join(a.cache, f"scene_{a.seq}_{a.frame}.npz"), lambda: around(scene, origin))
    cells, at = near["cells"], scene.answer(near["cells"], near["surface"])
    m = dict(zip(COLUMNS, cells.T))
    a.cell = cells[np.argmin(np.linalg.norm(cells[:, :3] - a.cell, axis=1)), :3]

    def view(name, color, line=None):
        img, mask = render_camera(near["surface"][at >= 0], color[at[at >= 0]], calib.K, T, size=size,
                                  img_size=(calib.img_w, calib.img_h), mvox=scene.voxel, max_range=45.0, ambient=1.0, diffuse=0.0)
        out = photo.copy()
        out[mask] = 0.2 * photo[mask] + 0.8 * img[mask]
        out = np.ascontiguousarray(out.astype(np.uint8))
        for c, width in ((0, 13), (255, 7)) if line is not None else ():
            cv2.polylines(out, [np.rint(line * 8).astype(np.int32)], False, (c,) * 3, width, cv2.LINE_AA, 3)
        save(name, out)

    view("map_label.jpg", CLASS_RGB[m["label"].astype(int)])
    view("map_vacuity.jpg", colormap("viridis", m["vacuity"]))
    view("map_conflict.jpg", colormap("viridis", m["conflict"]))
    view("map_trav.jpg", colormap("viridis", m["f_trav"]))

    drive = np.array([calib.T_lidar_world(i, 0)[:3, 3] for i in range(a.frame, min(a.frame + 400, calib.num_poses))])
    goal = drive[np.argmax(np.linalg.norm(drive - origin, axis=1) > a.goal)]
    route, risk = scene.plan(cells, origin, goal)
    route = np.stack([np.convolve(np.pad(route[:, k], 4, mode="edge"), np.ones(9) / 9, "valid") for k in range(3)], 1)
    uv, depth = pixels(route)
    view("map_risk.jpg", colormap("RdYlGn_r", m["nav_cost"] / 100), uv[depth > 1.5])
    print(f"path to a point {a.goal:.0f} m ahead on the driven track, risk along it: mean {risk.mean():.2f}, largest {risk.max():.2f}")

    b, u, w, told = cell_opinion(folder, frames[::5], np.array(a.cell))
    text = ["% Written by scripts/tools/overview_thumbs.py: name / belief per class / vacuity / range / reach / weight"]
    print(f"cell: belief {dict((n, round(float(v), 3)) for n, v in zip(NAMES, b) if v > 0.005)}, vacuity {u:.3f}, "
          f"conflict {1 - u - b.max():.3f}, {w:.0f} effective points")
    for name, f in zip("ABC", a.told):
        t = max((t for t in told if t["frame"] == f), key=lambda t: t["weight"])
        print(f"measurement {name}: frame {f}, range {t['range']:.1f} m, reach {t['reach']:.2f} m, weight {t['weight']:.3f}, "
              f"belief {dict((n, round(float(v), 2)) for n, v in zip(NAMES, t['b']) if v > 0.005)}, vacuity {t['u']:.2f}")
        text.append(f"\\def\\op{name}{{{t['b'][0]:.3f}/{t['b'][4]:.3f}/{t['b'][5]:.3f}/{t['u']:.3f}}}"
                    f"\\def\\op{name}range{{{t['range']:.0f}}}\\def\\op{name}reach{{{t['reach']:.2f}}}")
    text.append(f"\\def\\opCell{{{b[0]:.3f}/{b[4]:.3f}/{b[5]:.3f}/{u:.3f}}}")
    with open(os.path.join(a.out, "opinions.tex"), "w") as fh:
        fh.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
