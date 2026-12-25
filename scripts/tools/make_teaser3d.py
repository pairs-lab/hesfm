#!/usr/bin/env python3
"""Teaser: the label, the vacuity and the risk of one map in one oblique view.

    make_teaser3d.py rellis/00001:-234.6:-11.8 --out paper/figures/qualitative/teaser3d.pdf

Every map is drawn on the measured surface. The black line is the driven path, the blue frustum is the
camera that took the inset photo, and the white line in the risk view is the path of least risk from this
camera to the point where the drive leaves the place.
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
from scenes import COLUMNS, aerial, open_scene, orbit, pixels                            # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
BLUE = "#0072B2"


def frustum(scene, i, depth):
    """The edges of the view of camera i as lines."""
    K, (w, h), T = scene.camera(i)
    R, t = T[:3, :3], T[:3, 3]
    eye = -R.T @ t
    corners = [eye + depth * R.T @ np.linalg.solve(K, [u, v, 1.0]) for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
    return [np.array([eye, c]) for c in corners] + [np.array(corners + corners[:1])]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("place", help="dataset/sequence:x:y, the center of the place")
    p.add_argument("--size", type=float, nargs=2, default=(44.0, 34.0), help="of the place [m]")
    p.add_argument("--azim", type=float, default=-60.0)
    p.add_argument("--elev", type=float, default=38.0)
    p.add_argument("--dist", type=float, default=1.15)
    p.add_argument("--frame", type=int, help="of the photo, default the frame at the start of the longest drive through the place")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    name, x, y = a.place.split(":")
    scene, c = open_scene(name), np.array([float(x), float(y)])
    half = np.array(a.size) / 2
    box = (c[0] - half[0], c[0] + half[0], c[1] - half[1], c[1] + half[1])

    def inside(q, margin=0.0):
        return (np.abs(q[:, :2] - c) < half - margin).all(1)
    drive = np.array([scene.pose(i)[:3, 3] for i in range(scene.calib.num_poses)])
    here = np.flatnonzero(inside(drive, 1.0))
    pieces = [q for q in np.split(here, np.flatnonzero(np.diff(here) > 1) + 1) if len(q) > 1]
    longest = max(pieces, key=lambda q: np.linalg.norm(np.diff(drive[q], axis=0), axis=1).sum())
    frame = a.frame if a.frame is not None else int(longest[len(longest) // 8])

    xyz, _ = scene.surface()
    xyz = xyz[inside(xyz)]
    cells = scene.map("hesfm")
    cells = cells[inside(cells, -2.0)].astype(float)
    at = scene.answer(cells, xyz)
    xyz, at = xyz[at >= 0], at[at >= 0]
    m = {k: cells[at, j] for j, k in enumerate(COLUMNS)}
    goal = drive[longest[-1]]
    route, risk = scene.plan(cells, drive[frame], goal)
    print(f"{name} frame {frame}: {len(xyz)} surface voxels, least-risk path of {np.linalg.norm(np.diff(route, axis=0), axis=1).sum():.0f} m, "
          f"mean risk {risk.mean():.2f}, largest {risk.max():.2f}")

    size, fine = (1500, 940), 2                                                          # rendered at twice the size, then averaged
    camera = orbit((*c, np.median(xyz[:, 2])), a.dist * np.hypot(*a.size), a.azim, a.elev)
    at, shade = aerial(xyz, camera, tuple(fine * v for v in size), scene.voxel)

    def paint(rgb, lines):
        """The voxels in these colors, with (points, color, width) drawn over them."""
        image = np.ones(at.shape + (3,))
        image[at >= 0] = rgb[at[at >= 0]] * shade[at >= 0, None]
        image = np.ascontiguousarray(np.rint(255 * image).astype(np.uint8))
        for points, color, width in lines:
            uv = pixels(camera, points, size) * fine
            cv2.polylines(image, [np.rint(uv * 16).astype(np.int32)], False, color, width * fine, cv2.LINE_AA, 4)
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ground = [drive[q] - [0, 0, 0.9] for q in pieces]                                    # the sensor sits about 1 m high
    blue = tuple(int(BLUE[k:k + 2], 16) for k in (1, 3, 5))
    label = paint(scene.colors[m["label"].astype(int)], [(g, (255, 255, 255), 7) for g in ground] + [(g, (0, 0, 0), 3) for g in ground]
                  + [(e, blue, 3) for e in frustum(scene, frame, 5.0)])
    viridis, danger = plt.get_cmap("viridis"), plt.get_cmap("RdYlGn_r")
    vacuity = paint(viridis(m["vacuity"])[:, :3], [])
    cost = paint(danger(m["nav_cost"] / 100)[:, :3], [(route, (0, 0, 0), 11), (route, (255, 255, 255), 6)])

    seen = at.reshape(size[1], fine, size[0], fine).max((1, 3)) >= 0                      # cut the white margins
    (top, bottom), (left, right) = (np.flatnonzero(seen.any(k))[[0, -1]] for k in (1, 0))
    top, bottom, left, right = max(top - 6, 0), bottom + 7, max(left - 6, 0), right + 7
    seen, label, vacuity, cost = (im[top:bottom, left:right] for im in (seen, label, vacuity, cost))
    vacuity, cost = (cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for im in (vacuity, cost))      # shown at half the width

    W, gap = 3.5, 0.04
    w2 = (W - gap) / 2
    h1, h2 = (w * seen.shape[0] / seen.shape[1] for w in (W, w2))
    H = h1 + gap + h2
    fig = plt.figure(figsize=(W, H))

    def put(image, x, top, w, h):
        ax = fig.add_axes([x / W, 1 - (top + h) / H, w / W, h / H])
        ax.imshow(image, interpolation="none")                                           # the PDF keeps the rendered pixels
        ax.axis("off")

    def corner(name, w, h, width, height):
        """The lower right corner of a view of w x h inches holds its key, which must not hide the map."""
        hidden = seen[int((1 - height / h) * seen.shape[0]):, int((1 - width / w) * seen.shape[1]):].mean()
        print(f"  the key of {name} covers {100 * hidden:.1f} % map")
    put(label, 0, 0, W, h1)
    photo = scene.photo(frame)
    pw = 0.35 * W
    ph = pw * photo.shape[0] / photo.shape[1]
    inset = fig.add_axes([0.004, 1 - (ph + 0.01) / H, pw / W, ph / H])
    inset.imshow(photo)
    inset.set_xticks([])
    inset.set_yticks([])
    for q in inset.spines.values():
        q.set_linewidth(1.0)
        q.set_edgecolor(BLUE)
    shown = [k for k in scene.legend if (m["label"] == k).mean() > 0.001]
    key = fig.legend([plt.Rectangle((0, 0), 1, 1, fc=scene.colors[k], ec="0.3", lw=0.3) for k in shown], [scene.names[k] for k in shown],
                     loc="lower right", bbox_to_anchor=(1.0, 1 - h1 / H), frameon=False, fontsize=8, handlelength=0.9, handleheight=0.9,
                     labelspacing=0.22, handletextpad=0.4, borderpad=0, borderaxespad=0.1)
    box = key.get_window_extent(fig.canvas.get_renderer())
    corner("the labels", W, h1, box.width / fig.dpi, box.height / fig.dpi)
    for k, (image, cmap, text) in enumerate(((vacuity, viridis, "vacuity"), (cost, danger, "risk"))):
        put(image, k * (w2 + gap), h1 + gap, w2, h2)
        x1 = k * (w2 + gap) + w2 - 0.09
        bar = fig.add_axes([(x1 - 0.42) / W, 0.04 / H, 0.42 / W, 0.07 / H])
        bar.imshow(np.linspace(0, 1, 128)[None], cmap=cmap, aspect="auto")
        bar.set_xticks([])
        bar.set_yticks([])
        for q in bar.spines.values():
            q.set_linewidth(0.3)
        fig.text((x1 - 0.45) / W, 0.075 / H, "0", ha="right", va="center", fontsize=8)
        fig.text((x1 + 0.03) / W, 0.075 / H, "1", ha="left", va="center", fontsize=8)
        fig.text((x1 - 0.21) / W, 0.13 / H, text, ha="center", va="bottom", fontsize=8)
        corner(text, w2, h2, 0.62, 0.26)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=450)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=400)


if __name__ == "__main__":
    main()
