#!/usr/bin/env python3
"""
Oblique 3D renders of voxel maps for the paper figures: every cell is a lit cube, so terrain,
vegetation height and class boundaries read at a glance, which flat top-down rasters do not show.

All panels of one figure share one camera (`View`), so a difference between panels is the map
and never the viewpoint. Colours come from render_map.CLASS_RGB (semantics), a colormap
(vacuity, cost) or an error rule against a reference map (correct, wrong, not in reference).

Uses the system VTK (7.x) with offscreen rendering; needs an X display or an OSMesa build.

  render_voxels3d.py <map_final.csv> --box x0 x1 y0 y1 --out a.png [--mode semantic|vacuity|cost]
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from render_map import CLASS_RGB          # noqa: E402

ERR_OK = np.array([0.80, 0.80, 0.80])      # correct cell: light grey, recedes
ERR_BAD = np.array([0.84, 0.15, 0.16])     # wrong cell: red, pops out
ERR_NEW = np.array([0.55, 0.70, 0.90])     # cell the reference does not have (inferred): light blue


@dataclass
class View:
    """Camera looking at the box centre from azimuth `azim` (deg, 0 = from -y), elevation `elev` (deg)."""
    azim: float = -60.0
    elev: float = 38.0
    dist: float = 1.25          # camera distance in box diagonals
    view_angle: float = 30.0    # vertical field of view in degrees
    parallel: bool = False


def load_cells(path: str) -> dict:
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    hdr = open(path).readline().strip().split(",")
    col = {h: i for i, h in enumerate(hdr)}
    out = dict(xyz=a[:, :3], label=a[:, col["label"]].astype(int))
    for k in ("vacuity", "conflict", "f_trav", "nav_cost", "conf"):
        if k in col:
            out[k] = a[:, col[k]]
    return out


def crop(m: dict, box, zrange=None) -> dict:
    x, y = m["xyz"][:, 0], m["xyz"][:, 1]
    s = (x >= box[0]) & (x < box[1]) & (y >= box[2]) & (y < box[3])
    if zrange is not None:
        s &= (m["xyz"][:, 2] >= zrange[0]) & (m["xyz"][:, 2] < zrange[1])
    return {k: (v[s] if isinstance(v, np.ndarray) and len(v) == len(x) else v) for k, v in m.items()}


def class_colors(m: dict) -> np.ndarray:
    return CLASS_RGB[np.clip(m["label"], 0, len(CLASS_RGB) - 1)]


def scalar_colors(values: np.ndarray, cmap="inferno", lo=0.0, hi=None) -> np.ndarray:
    import matplotlib.pyplot as plt
    hi = float(np.nanpercentile(values, 99)) if hi is None else hi
    return plt.get_cmap(cmap)(np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1))[:, :3]


def error_colors(pred: dict, ref: dict, mvox: float) -> tuple[np.ndarray, dict]:
    """Per predicted cell: grey if its label matches the reference cell, red if not, blue if the
    reference has no label there. Returns the colours and the counts."""
    key = lambda xyz: np.floor(xyz / mvox).astype(np.int64)
    rk = {tuple(k): int(l) for k, l in zip(key(ref["xyz"]), ref["label"])}
    pk = key(pred["xyz"])
    col = np.empty((len(pk), 3))
    n = dict(ok=0, bad=0, new=0)
    for i, (k, l) in enumerate(zip(map(tuple, pk), pred["label"])):
        r = rk.get(k)
        if r is None:
            col[i] = ERR_NEW; n["new"] += 1
        elif r == int(l):
            col[i] = ERR_OK; n["ok"] += 1
        else:
            col[i] = ERR_BAD; n["bad"] += 1
    return col, n


def render(xyz: np.ndarray, rgb: np.ndarray, box, view: View, size=(900, 700), mvox=0.2,
           zlim=None, trajectory: np.ndarray | None = None, traj_rgb=(0.1, 0.1, 0.1),
           ambient=0.60, diffuse=0.45, key_light=0.0, camera: dict | None = None,
           background=(1.0, 1.0, 1.0), multisamples=8, lines=()) -> np.ndarray:
    """Cubes of edge `mvox` at `xyz`, coloured `rgb` (N x 3 in [0, 1]); returns an H x W x 3 uint8 image.
    `camera` (position, focal, up, view_angle, center) overrides the orbit `view`."""
    import vtk
    # VTK 7's numpy bridge still names the aliases NumPy 1.24 removed
    for name, typ in (("bool", bool), ("int", int), ("float", float), ("complex", complex), ("object", object)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    from vtk.util import numpy_support as ns

    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(xyz, np.float64), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    cols = ns.numpy_to_vtk(np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)), deep=True)
    cols.SetName("rgb")
    poly.GetPointData().SetScalars(cols)
    cube = vtk.vtkCubeSource()
    cube.SetXLength(mvox); cube.SetYLength(mvox); cube.SetZLength(mvox)
    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(cube.GetOutputPort())
    glyph.SetInputData(poly)
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetColorModeToColorByScalar()
    glyph.OrientOff()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(glyph.GetOutputPort())
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray("rgb")
    mapper.SetColorModeToDirectScalars()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    p = actor.GetProperty()
    p.SetAmbient(ambient); p.SetDiffuse(diffuse); p.SetSpecular(0.0)

    ren = vtk.vtkRenderer()
    ren.SetBackground(*background)
    ren.AddActor(actor)
    if trajectory is not None and len(trajectory) > 1:
        line = vtk.vtkPolyLine()
        tp = vtk.vtkPoints()
        for i, q in enumerate(trajectory):
            tp.InsertNextPoint(*q)
        line.GetPointIds().SetNumberOfIds(len(trajectory))
        for i in range(len(trajectory)):
            line.GetPointIds().SetId(i, i)
        cells = vtk.vtkCellArray(); cells.InsertNextCell(line)
        tpoly = vtk.vtkPolyData(); tpoly.SetPoints(tp); tpoly.SetLines(cells)
        tube = vtk.vtkTubeFilter(); tube.SetInputData(tpoly); tube.SetRadius(0.18); tube.SetNumberOfSides(12)
        tm = vtk.vtkPolyDataMapper(); tm.SetInputConnection(tube.GetOutputPort())
        ta = vtk.vtkActor(); ta.SetMapper(tm); ta.GetProperty().SetColor(*traj_rgb)
        ren.AddActor(ta)
    for pts_l, rgb_l, rad_l in lines:            # extra tubes, e.g. a camera frustum
        lp = vtk.vtkPoints(); pl = vtk.vtkPolyLine(); pl.GetPointIds().SetNumberOfIds(len(pts_l))
        for i, q in enumerate(pts_l):
            lp.InsertNextPoint(*q); pl.GetPointIds().SetId(i, i)
        ca = vtk.vtkCellArray(); ca.InsertNextCell(pl)
        lpoly = vtk.vtkPolyData(); lpoly.SetPoints(lp); lpoly.SetLines(ca)
        tb = vtk.vtkTubeFilter(); tb.SetInputData(lpoly); tb.SetRadius(rad_l); tb.SetNumberOfSides(10)
        lm = vtk.vtkPolyDataMapper(); lm.SetInputConnection(tb.GetOutputPort())
        la = vtk.vtkActor(); la.SetMapper(lm); la.GetProperty().SetColor(*rgb_l)
        ren.AddActor(la)
    # lights: a key light from the upper left plus the default headlight gives readable relief
    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    cx, cy = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    zc = float(np.median(xyz[:, 2])) if len(xyz) else 0.0
    key.SetPosition(cx - 40, cy - 30, zc + 60); key.SetFocalPoint(cx, cy, zc); key.SetIntensity(key_light)
    if key_light > 0:
        ren.AddLight(key)
    ren.SetAutomaticLightCreation(True)

    cam = ren.GetActiveCamera()
    if camera is not None:
        cam.SetPosition(*camera["position"]); cam.SetFocalPoint(*camera["focal"])
        cam.SetViewUp(*camera["up"]); cam.SetViewAngle(camera["view_angle"])
        cam.SetWindowCenter(*camera["center"])
        cam.SetClippingRange(0.3, 300.0)
    else:
        diag = float(np.hypot(box[1] - box[0], box[3] - box[2]))
        a, e = np.radians(view.azim), np.radians(view.elev)
        d = view.dist * diag
        cam.SetFocalPoint(cx, cy, zc)
        cam.SetPosition(cx + d * np.cos(e) * np.sin(a), cy - d * np.cos(e) * np.cos(a), zc + d * np.sin(e))
        cam.SetViewUp(0, 0, 1)
        cam.SetViewAngle(view.view_angle)
        if view.parallel:
            cam.ParallelProjectionOn(); cam.SetParallelScale(0.42 * diag)
        ren.ResetCameraClippingRange()

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.AddRenderer(ren)
    win.SetSize(*size)
    win.SetMultiSamples(multisamples)
    win.Render()
    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(win); grab.SetInputBufferTypeToRGB(); grab.ReadFrontBufferOff(); grab.Update()
    img = grab.GetOutput()
    w, h, _ = img.GetDimensions()
    arr = ns.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, :3]
    win.Finalize()
    return np.ascontiguousarray(arr)


KEY = np.array([255, 0, 255], np.uint8)     # background key colour of camera-view renders


def load_primitives(path: str) -> dict:
    """Primitives written by hesfm_benchmark --dump-primitives (centroid, covariance, class, u, delta, FA)."""
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    cov = np.zeros((len(a), 3, 3))
    cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2] = a[:, 4], a[:, 5], a[:, 6]
    cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2] = a[:, 7], a[:, 8], a[:, 9]
    cov[:, 1, 0], cov[:, 2, 0], cov[:, 2, 1] = a[:, 5], a[:, 6], a[:, 8]
    return dict(c=a[:, 1:4], cov=cov, label=a[:, 10].astype(int), u=a[:, 11], delta=a[:, 12], fa=a[:, 13])


def render_primitives(prims: dict, rgb: np.ndarray, box, view: View, size=(900, 700), sigma=1.0,
                      points: dict | None = None, point_rgb: np.ndarray | None = None, point_size=2.0,
                      opacity=0.85, ambient=0.45, diffuse=0.65) -> np.ndarray:
    """Each primitive as its `sigma`-sigma ellipsoid (lit, coloured `rgb`), optionally over the frame's
    points drawn as small dots; same camera conventions as render()."""
    import vtk
    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    for c, S, col in zip(prims["c"], prims["cov"], rgb):
        w, V = np.linalg.eigh(S)
        A = V @ np.diag(sigma * np.sqrt(np.maximum(w, 1e-8)))
        M = np.eye(4); M[:3, :3] = A; M[:3, 3] = c
        sph = vtk.vtkSphereSource(); sph.SetThetaResolution(24); sph.SetPhiResolution(16); sph.SetRadius(1.0)
        tf = vtk.vtkTransform(); tf.SetMatrix(M.flatten().tolist())
        tpf = vtk.vtkTransformPolyDataFilter(); tpf.SetTransform(tf); tpf.SetInputConnection(sph.GetOutputPort())
        mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(tpf.GetOutputPort())
        ac = vtk.vtkActor(); ac.SetMapper(mp)
        pr = ac.GetProperty(); pr.SetColor(*[float(t) for t in col]); pr.SetOpacity(opacity)
        pr.SetAmbient(ambient); pr.SetDiffuse(diffuse); pr.SetSpecular(0.15)
        ren.AddActor(ac)
    if points is not None and len(points["xyz"]):
        pts = vtk.vtkPoints(); cols = vtk.vtkUnsignedCharArray(); cols.SetNumberOfComponents(3)
        verts = vtk.vtkCellArray()
        for i, (q, col) in enumerate(zip(points["xyz"], point_rgb)):
            pts.InsertNextPoint(*q); cols.InsertNextTuple3(*[int(255 * t) for t in col])
            verts.InsertNextCell(1); verts.InsertCellPoint(i)
        poly = vtk.vtkPolyData(); poly.SetPoints(pts); poly.SetVerts(verts); poly.GetPointData().SetScalars(cols)
        mp = vtk.vtkPolyDataMapper(); mp.SetInputData(poly)
        ac = vtk.vtkActor(); ac.SetMapper(mp); ac.GetProperty().SetPointSize(point_size)
        ren.AddActor(ac)
    cx, cy = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    zc = float(np.median(prims["c"][:, 2])) if len(prims["c"]) else 0.0
    cam = ren.GetActiveCamera()
    diag = float(np.hypot(box[1] - box[0], box[3] - box[2]))
    a, e = np.radians(view.azim), np.radians(view.elev)
    d = view.dist * diag
    cam.SetFocalPoint(cx, cy, zc)
    cam.SetPosition(cx + d * np.cos(e) * np.sin(a), cy - d * np.cos(e) * np.cos(a), zc + d * np.sin(e))
    cam.SetViewUp(0, 0, 1); cam.SetViewAngle(view.view_angle)
    ren.ResetCameraClippingRange()
    win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.AddRenderer(ren)
    win.SetSize(*size); win.SetMultiSamples(8); win.Render()
    grab = vtk.vtkWindowToImageFilter(); grab.SetInput(win); grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff(); grab.Update()
    img = grab.GetOutput()
    from vtk.util import numpy_support as ns
    w_, h_, _ = img.GetDimensions()
    arr = ns.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h_, w_, -1)[::-1, :, :3]
    win.Finalize()
    return np.ascontiguousarray(arr)


def render_camera(xyz: np.ndarray, rgb: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray,
                  size=(960, 600), img_size=(1920, 1200), mvox=0.2, max_range=60.0,
                  ambient=0.70, diffuse=0.35) -> tuple[np.ndarray, np.ndarray]:
    """The cubes as a pinhole camera with intrinsics K (for img_size) and pose T_world_cam
    (world -> camera, OpenCV axes) sees them, rendered at `size`. Returns (rgb, mask): the
    render and where it has geometry. Undistort the photo before blending, VTK is pinhole."""
    import vtk
    W, H = size
    sx, sy = W / img_size[0], H / img_size[1]
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    c = -R.T @ t
    fwd, down = R.T @ np.array([0, 0, 1.0]), R.T @ np.array([0, 1.0, 0])
    d = np.linalg.norm(xyz - c, axis=1)
    near = (d < max_range) & ((xyz - c) @ fwd > 0)
    xyz, rgb = xyz[near], rgb[near]
    fy, cx, cy = K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy
    img = render(xyz, rgb, (c[0] - 1, c[0] + 1, c[1] - 1, c[1] + 1), View(), size=size, mvox=mvox,
                 ambient=ambient, diffuse=diffuse, key_light=0.0,
                 camera=dict(position=c, focal=c + fwd, up=-down,
                             view_angle=np.degrees(2 * np.arctan(H / (2 * fy))),
                             center=(-(cx - W / 2) / (W / 2), (cy - H / 2) / (H / 2))),
                 background=tuple(KEY / 255.0), multisamples=0)
    mask = np.any(img != KEY, axis=2)
    return img, mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--box", type=float, nargs=4, required=True)
    ap.add_argument("--mode", default="semantic", choices=["semantic", "vacuity", "cost"])
    ap.add_argument("--azim", type=float, default=-60.0)
    ap.add_argument("--elev", type=float, default=38.0)
    ap.add_argument("--size", default="900x700")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = crop(load_cells(a.map), a.box)
    if a.mode == "semantic":
        rgb = class_colors(m)
    elif a.mode == "vacuity":
        rgb = scalar_colors(m["vacuity"])
    else:
        rgb = scalar_colors(m["nav_cost"], cmap="RdYlGn_r", lo=0.0)
    W, H = (int(t) for t in a.size.split("x"))
    img = render(m["xyz"], rgb, a.box, View(a.azim, a.elev), size=(W, H))
    from PIL import Image
    Image.fromarray(img).save(a.out)
    print(f"{len(m['label'])} cells -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
