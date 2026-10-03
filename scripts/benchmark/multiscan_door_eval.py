#!/usr/bin/env python3
"""
MultiScan -> door-state and geometric-doorway evaluation of the shipped
DoorwayReasoner (Eq. door_state, Eq. geometric_door).

Why this dataset.  MultiScan is the only dataset found that annotates whether a
door is OPEN or CLOSED: every articulated part carries an ``articulations[i]``
record with ``state`` (the joint value at scan time) and ``isClosed``.  The scan
mesh is a single .ply whose FACES carry ``objectId`` and ``partId``, so the door
leaf, its frame and every wall come with their own triangles.  That is exactly
the input Eq. door_state needs: a door plane and a wall plane, in one frame.

What is evaluated, and what is NOT.

  Eq. door_state (open / closed).  Per articulated door LEAF: fit a plane to the
  leaf's faces, fit a plane to its supporting wall, and run the SHIPPED decision
  of ``DoorwayReasoner::estimateDoorState``
  (src/hesfm_core/functional.cpp) -- coplanar within tau_theta AND tau_d => CLOSED,
  else OPEN.  Ground truth is the part's own ``isClosed`` (the docs' rule
  ``state < 0.1`` is checked against it and any disagreement is reported).
  Vacuity is 0 here: there is no evidential map in this test, so the UNKNOWN
  branch is never taken and the geometric branch is evaluated in isolation.
  A leaf is a part whose label ENDS with "door": MultiScan also gives the door
  KNOB an articulation, always at a non-zero state, and counting those as doors
  silently doubles the apparent "open" class (9 of the 50 stateful parts in the
  14 scans are knobs).

  The supporting wall is chosen from the door's STATIC parts, never from the
  leaf, because a leaf swung wide lies flat against a different wall and
  anchoring on it would leak the state (``pick_supporting_wall``).  A door whose
  wall is not annotated at all is reported as unscorable instead of being scored
  against the wrong wall.

  Two consistency checks run alongside, because the annotation is not
  self-evidently right: the leaf is compared with its OWN static frame (which
  cannot move), and ``state == rangeMax`` is flagged, which is what an annotator
  leaves behind who set the range but not the state.

  Eq. geometric_door (is this opening doorway-shaped).  Per annotated OBJECT:
  take the annotated oriented box, measure height along its ``up`` axis and
  width as the larger remaining axis, and run the shipped
  ``validateGeometricOpening``.  Door objects are the positives, every other
  annotated object is a negative, so the gate gets a precision as well as a
  recall.

  NOT evaluated: Eq. crossing_point (camera-trajectory wall traversal) needs
  multi-room trajectories; MultiScan scans are mostly a single room.  The
  unified score Eq. door_unified needs a semantic front-end.

Reporting discipline.  The class split is uneven, so raw accuracy is
meaningless: the output always gives PER-CLASS accuracy (on open parts, on
closed parts) and their mean, the balanced accuracy, next to the
majority-class baseline.  ``sliding_door`` and ``bifold_door`` are scored
SEPARATELY and excluded from the pooled hinged numbers: a sliding door stays
coplanar with its wall whether open or shut, so Eq. door_state cannot classify
it by construction, and a bifold folds inside its own frame.  That limit is a
row in the output, not a footnote.  A rotation annotated at 180 deg is flagged
for the same reason: a leaf folded flat against the wall is parallel to it.

Result on the 14 downloaded scans (2026-10-03, see the run log): the shipped
criterion lands at the balanced-accuracy chance level, 52.8 % on 27 scorable
hinged leaves, because only 4 of 27 leaves pass the 5 cm offset test at all.
The angle half of the AND separates the classes; the distance half does not,
since a closed leaf sits a median 0.137 m off the fitted wall surface.  The
numbers are in the report, not in this file; re-run it to reproduce them.

Thresholds are PARSED out of include/hesfm/config.h (``--config-header``) so
this script cannot drift from the shipped defaults; ``--set`` overrides one for
a sensitivity run and the override is printed and stored in the JSON.

Examples
--------
  PY=~/.venvs/edl-train/bin/python
  # all downloaded scans, pooled report + JSON
  $PY scripts/benchmark/multiscan_door_eval.py \
      --scans-dir ~/hesfm_dataset/MultiScan/scans \
      --out /tmp/door_eval.json --per-door
  # sensitivity: which tau_d would be needed
  $PY scripts/benchmark/multiscan_door_eval.py --set door_dist_thresh=0.15
  # how the plane fit is fed (area-weighted faces, raw faces, or vertices)
  $PY scripts/benchmark/multiscan_door_eval.py --points vertex

Author: Anonymous Authors
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import zipfile

import numpy as np

# -----------------------------------------------------------------------------
# Shipped configuration (include/hesfm/config.h, FunctionalConfig)
# -----------------------------------------------------------------------------

DEFAULT_HEADER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "include", "hesfm", "config.h")

# name -> fallback, used only if the header cannot be read.  The fallbacks are
# the shipped values at the time of writing and a mismatch is reported.
DOOR_KEYS = {
    "door_theta_thresh": 0.0873,
    "door_dist_thresh": 0.05,
    "door_vacuity_thresh": 0.7,
    "door_width_min": 0.7,
    "door_width_max": 1.2,
    "door_height_min": 1.8,
    "door_height_max": 2.5,
}


def load_config(header: str) -> dict:
    """Read the FunctionalConfig door thresholds straight out of config.h."""
    cfg = dict(DOOR_KEYS)
    if not os.path.exists(header):
        print(f"WARNING: {header} not found; using built-in fallbacks", file=sys.stderr)
        return cfg
    text = open(header).read()
    for key in DOOR_KEYS:
        m = re.search(r"\b" + key + r"\s*=\s*([0-9.eE+-]+)\s*;", text)
        if not m:
            print(f"WARNING: {key} not found in {header}; keeping fallback "
                  f"{cfg[key]}", file=sys.stderr)
            continue
        cfg[key] = float(m.group(1))
    return cfg


# -----------------------------------------------------------------------------
# Shipped geometry, ported line for line from src/hesfm_core/functional.cpp
# -----------------------------------------------------------------------------

EPSILON = 1e-9  # hesfm::EPSILON (include/hesfm/types.h)


def fit_plane(points: np.ndarray, weights: np.ndarray | None = None):
    """DoorwayReasoner::fitPlane.

    PCA plane: the eigenvector of the scatter matrix for the smallest
    eigenvalue, through the centroid, normal oriented into the +z hemisphere
    with the same tie-break as the C++ (towards +x then +y).  Returns
    ``(normal, d)`` with ``n.x + d = 0`` on the plane, or None where the C++
    returns false (fewer than three points, or a degenerate set).

    ``weights`` adds the area weighting a mesh needs and the voxel-centre point
    set of the shipped pipeline gets for free: with w = 1 this is exactly the
    C++ computation.
    """
    n = len(points)
    if n < 3:
        return None
    if weights is None:
        weights = np.ones(n)
    w = weights.astype(np.float64)
    wsum = w.sum()
    if wsum <= 0.0:
        return None
    centroid = (points * w[:, None]).sum(0) / wsum
    diff = points - centroid
    scatter = (diff * w[:, None]).T @ diff
    lam, vec = np.linalg.eigh(scatter)  # ascending, symmetric
    # degeneracy guard (C++): two vanishing eigenvalues => arbitrary normal
    if lam[2] <= 0.0 or lam[1] <= 1e-9 * lam[2]:
        return None
    normal = np.asarray(vec[:, 0], dtype=np.float64)
    nrm = float(np.linalg.norm(normal))
    if nrm < EPSILON:
        return None
    normal = normal / nrm
    tol = 1e-12
    flip = (normal[2] < -tol) or (
        abs(normal[2]) <= tol and (normal[0] < -tol or
                                   (abs(normal[0]) <= tol and normal[1] < -tol)))
    if flip:
        normal = -normal
    d = float(-normal.dot(centroid))
    return normal, d


def estimate_door_state(door, wall, vacuity: float, cfg: dict):
    """DoorwayReasoner::estimateDoorState.

    Returns ``(state, theta_d, |d_d - d_w|)`` with state in
    'open' | 'closed' | 'unknown'.  The two residuals are reported even on the
    UNKNOWN branch, which the C++ returns from early; the DECISION order is the
    C++'s (vacuity first).
    """
    n_d, d_d0 = door
    n_w, d_w = wall
    dot = float(np.dot(n_d, n_w))
    # theta_d = arccos(|n_d . n_w|) in [0, pi/2]
    theta_d = math.acos(min(1.0, max(0.0, abs(dot))))
    # (n,d) and (-n,-d) are the same plane: flip the door offset when the
    # normals oppose, as the C++ does.
    d_d = -d_d0 if dot < 0.0 else d_d0
    dist_diff = abs(d_d - d_w)
    if vacuity > cfg["door_vacuity_thresh"]:
        return "unknown", theta_d, dist_diff
    coplanar = (theta_d < cfg["door_theta_thresh"] and
                dist_diff < cfg["door_dist_thresh"])
    return ("closed" if coplanar else "open"), theta_d, dist_diff


def validate_geometric_opening(width: float, height: float, cfg: dict) -> bool:
    """DoorwayReasoner::validateGeometricOpening (Eq. geometric_door)."""
    return (cfg["door_width_min"] <= width <= cfg["door_width_max"] and
            cfg["door_height_min"] <= height <= cfg["door_height_max"])


# -----------------------------------------------------------------------------
# MultiScan I/O.  The zips are 1-3 GB each (mp4 + depth); read ONLY the two
# members we need, straight out of the archive, nothing is extracted to disk.
# -----------------------------------------------------------------------------

def zip_member(zp: str, suffix: str) -> bytes:
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if n.endswith(suffix)]
        if len(names) != 1:
            raise RuntimeError(f"{os.path.basename(zp)}: {len(names)} members "
                               f"end with {suffix}")
        return z.read(names[0])


PLY_TYPES = {"double": "f8", "float": "f4", "uchar": "u1", "char": "i1",
             "ushort": "u2", "short": "i2", "uint": "u4", "int": "i4"}


def parse_ply(buf: bytes):
    """MultiScan scan mesh: binary little-endian, per-FACE objectId/partId."""
    marker = b"end_header\n"
    end = buf.find(marker)
    if end < 0:
        raise RuntimeError("no end_header in ply")
    header = buf[:end].decode("ascii", "replace").splitlines()
    offset = end + len(marker)
    n_vert = n_face = None
    cur = None
    vprops = []
    for line in header:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            if tok[1] != "binary_little_endian":
                raise RuntimeError(f"unsupported ply format {tok[1]}")
        elif tok[0] == "element":
            cur = tok[1]
            if cur == "vertex":
                n_vert = int(tok[2])
            elif cur == "face":
                n_face = int(tok[2])
        elif tok[0] == "property" and cur == "vertex":
            vprops.append((tok[1], tok[2]))
    if n_vert is None or n_face is None:
        raise RuntimeError("ply without vertex/face element")
    vdt = np.dtype([(name, PLY_TYPES[typ]) for typ, name in vprops])
    verts = np.frombuffer(buf, dtype=vdt, count=n_vert, offset=offset)
    foff = offset + n_vert * vdt.itemsize
    fdt = np.dtype([("cnt", "u1"), ("vi", "3i4"),
                    ("objectId", "u2"), ("partId", "u2")])
    faces = np.frombuffer(buf, dtype=fdt, count=n_face, offset=foff)
    if not bool((faces["cnt"] == 3).all()):
        raise RuntimeError("ply holds non-triangular faces; stride assumption "
                           "of the face reader is wrong")
    xyz = np.stack([verts["x"], verts["y"], verts["z"]], 1).astype(np.float64)
    return xyz, faces


def face_points(xyz: np.ndarray, faces: np.ndarray, mask: np.ndarray, mode: str):
    """Point set (and weights) handed to fit_plane for a set of faces.

    area   face centroids weighted by triangle area -- the least-squares plane
           of the SURFACE, the closest mesh analogue of the near-uniform
           voxel-centre set the shipped pipeline fits (default);
    face   face centroids, unweighted;
    vertex the distinct vertices of those faces, unweighted.
    """
    idx = faces["vi"][mask]
    if len(idx) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    if mode == "vertex":
        uniq = np.unique(idx.reshape(-1))
        return xyz[uniq], np.ones(len(uniq))
    a, b, c = xyz[idx[:, 0]], xyz[idx[:, 1]], xyz[idx[:, 2]]
    cen = (a + b + c) / 3.0
    if mode == "face":
        return cen, np.ones(len(cen))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return cen, area


def obb_width_height(obb: dict):
    """(width, height, thickness) of an annotation OBB.

    ``normalizedAxes`` is nine numbers, three unit axes; axis i has length
    ``axesLengths[i]`` (checked on wall objects: the axis equal to ``up``
    carries the 2.5 m storey height).  Height is the extent along ``up``, width
    the larger of the two remaining extents, thickness the smaller.
    """
    lengths = np.asarray(obb["axesLengths"], dtype=np.float64)
    axes = np.asarray(obb["normalizedAxes"], dtype=np.float64).reshape(3, 3)
    up = np.asarray(obb["up"], dtype=np.float64)
    nup = np.linalg.norm(up)
    if nup < EPSILON:
        return None
    up = up / nup
    k = int(np.argmax(np.abs(axes @ up)))
    height = float(lengths[k])
    rest = sorted(float(lengths[i]) for i in range(3) if i != k)
    return rest[1], height, rest[0]


# -----------------------------------------------------------------------------
# Door bookkeeping
# -----------------------------------------------------------------------------

DOOR_WORDS = ("door",)
# label families scored on their own: Eq. door_state cannot separate their
# states by construction (sliding stays coplanar; bifold folds in its frame)
SEPARATE = ("sliding_door", "bifold_door")
# the static parts of a door object: they do not move with the leaf, so they
# anchor the supporting-wall search without leaking the door's state
FRAME_WORDS = ("frame", "sill", "jamb", "casing")


def is_leaf_label(label: str) -> bool:
    """A door LEAF, not its frame, knob, sticker or sill.

    MultiScan gives a knob its own articulation (a rotation with
    ``state = pi``), so a part is a leaf only when its label ENDS with "door":
    door, sliding_door, bifold_door, glass_door.  Counting knobs as doors
    inflates the "open" class, because every annotated knob is at a non-zero
    state.
    """
    return base_label(label).lower().endswith("door")


def base_label(label: str) -> str:
    """'sliding_door.1' -> 'sliding_door'."""
    return re.sub(r"\.\d+$", "", str(label))


def door_family(obj_label: str, part_label: str) -> str:
    for fam in SEPARATE:
        if fam in obj_label or fam in part_label:
            return fam
    return "hinged_door"


def is_door_object(label: str) -> bool:
    lab = str(label).lower()
    return any(w in lab for w in DOOR_WORDS)


def collect_door_parts(ann: dict):
    """Articulated door parts of door OBJECTS, with their ground-truth state.

    Mirrors the scan survey (scripts/datasets/multiscan_survey.py): a part is
    scored only when it belongs to an object whose label names a door AND
    carries an articulation with ``state``.  Wardrobe and cabinet doors are
    therefore out: their parent object is a wardrobe, not a door.
    """
    parts = {p["partId"]: p for p in ann.get("parts", [])}
    out = []
    non_leaf = []
    for obj in ann.get("objects", []):
        if not is_door_object(obj.get("label", "")):
            continue
        for pid in obj.get("partIds") or []:
            part = parts.get(pid)
            if not part:
                continue
            plabel = base_label(part.get("label", ""))
            if not is_leaf_label(plabel):
                non_leaf.append((plabel, len(part.get("articulations") or [])))
                continue
            for art in part.get("articulations") or []:
                if "state" not in art:
                    continue
                state = float(art["state"])
                gt_closed_state = state < 0.1          # the docs' threshold
                gt = art.get("isClosed", None)
                gt_closed = bool(gt) if gt is not None else gt_closed_state
                out.append(dict(
                    scan=ann.get("scanId"), objectId=int(obj["objectId"]),
                    object_label=base_label(obj.get("label", "")),
                    partId=int(pid), part_label=plabel,
                    family=door_family(base_label(obj.get("label", "")).lower(),
                                       plabel.lower()),
                    art_type=str(art.get("type", "?")),
                    state=state, isClosed=gt,
                    gt_closed=gt_closed,
                    gt_state_rule_agrees=(gt is None or
                                          bool(gt) == gt_closed_state),
                    hinge=[float(v) for v in art.get("origin", [])] or None,
                    axis=[float(v) for v in art.get("axis", [])] or None,
                    range=[art.get("rangeMin"), art.get("rangeMax")],
                ))
    return out, non_leaf


def wall_objects(ann: dict):
    return [o for o in ann.get("objects", [])
            if base_label(o.get("label", "")).lower().startswith("wall")]


def static_door_points(xyz, faces, ann, obj_id: int, mode: str):
    """Face points of the STATIC parts of a door object (frame, sill).

    The frame does not move with the leaf and sits in the wall that holds the
    opening, so it anchors the wall search without leaking the door's state.
    """
    parts = {p["partId"]: p for p in ann.get("parts", [])}
    want = []
    for obj in ann.get("objects", []):
        if int(obj["objectId"]) != int(obj_id):
            continue
        for pid in obj.get("partIds") or []:
            part = parts.get(pid)
            if not part:
                continue
            if any(w in base_label(part.get("label", "")).lower()
                   for w in FRAME_WORDS):
                want.append(int(pid))
    if not want:
        return np.zeros((0, 3)), np.zeros(0)
    mask = np.isin(faces["partId"], np.asarray(want, dtype=faces["partId"].dtype))
    return face_points(xyz, faces, mask, mode)


def pick_supporting_wall(xyz, faces, ann, door_rec, leaf_centroid, ref_plane,
                         radius: float, min_faces: int, mode: str,
                         anchor_mode: str = "auto",
                         parallel_deg: float = 10.0,
                         max_offset: float = 0.3,
                         max_tilt_cos: float = 0.34):
    """Fit the plane of the wall that supports this door.

    Nothing here may move with the leaf, or the choice of wall would leak the
    state we are trying to predict: a leaf swung wide lies flat against a
    DIFFERENT wall, and anchoring on the leaf would then pick that wall and
    call an open door closed.  The anchor is therefore the door object's STATIC
    parts -- its frame and sill -- which border the opening and lie in the wall
    that holds it (``ref_plane`` is the plane fitted to them).  Without a static
    part the articulation origin (the hinge) is used, and the leaf centroid only
    as a last resort, both flagged in the output.

    A candidate wall must then
      1. have at least ``min_faces`` faces within ``radius`` of the anchor,
      2. fit a near-vertical plane,
      3. be PARALLEL to the frame within ``parallel_deg`` -- this is what keeps
         a door in a corner from being handed the perpendicular wall it touches,
      4. and sit within ``max_offset`` of the frame.
    The closest surviving wall wins.  When none survives, the scan simply does
    not annotate the wall that holds this door (three of the fourteen scans put
    their doors in an unannotated partition) and the part is reported as
    unscorable rather than scored against a wrong wall.
    """
    anchor_pts = np.zeros((0, 3))
    anchor_src = "none"
    if anchor_mode in ("auto", "frame"):
        pts, _ = static_door_points(xyz, faces, ann, door_rec["objectId"], mode)
        if len(pts) >= 20:
            anchor_pts, anchor_src = pts, "frame"
    if len(anchor_pts) == 0 and anchor_mode in ("auto", "frame", "hinge"):
        hinge = np.asarray(door_rec.get("hinge") or [], dtype=np.float64)
        if hinge.shape == (3,):
            anchor_pts, anchor_src = hinge.reshape(1, 3), "hinge"
    if len(anchor_pts) == 0:
        anchor_pts = np.asarray(leaf_centroid, dtype=np.float64).reshape(1, 3)
        anchor_src = "leaf_centroid"
    anchor = anchor_pts.mean(0)
    cos_par = math.cos(math.radians(parallel_deg))

    oid = faces["objectId"]
    best = None
    tried = []
    for wall in wall_objects(ann):
        wid = int(wall["objectId"])
        rec = dict(objectId=wid, label=base_label(wall["label"]))
        mask = (oid == wid)
        if not mask.any():
            continue
        idx = faces["vi"][mask]
        cen = (xyz[idx[:, 0]] + xyz[idx[:, 1]] + xyz[idx[:, 2]]) / 3.0
        near = np.linalg.norm(cen - anchor, axis=1) <= radius
        rec["n_near"] = int(near.sum())
        if rec["n_near"] < min_faces:
            rec["rejected"] = "too_few_faces"
            tried.append(rec)
            continue
        sub = np.zeros(len(faces), dtype=bool)
        sub[np.flatnonzero(mask)[near]] = True
        pts, wts = face_points(xyz, faces, sub, mode)
        plane = fit_plane(pts, wts)
        if plane is None:
            rec["rejected"] = "degenerate_fit"
            tried.append(rec)
            continue
        normal, d = plane
        if abs(normal[2]) > max_tilt_cos:
            rec["rejected"] = "not_vertical"
            rec["n_z"] = round(float(normal[2]), 3)
            tried.append(rec)
            continue
        score = float(np.median(np.abs(anchor_pts @ normal + d)))
        rec["anchor_dist"] = round(score, 4)
        if ref_plane is not None:
            cosang = abs(float(np.dot(normal, ref_plane[0])))
            rec["parallel_deg"] = round(math.degrees(math.acos(
                min(1.0, max(0.0, cosang)))), 2)
            if cosang < cos_par:
                rec["rejected"] = "not_parallel_to_frame"
                tried.append(rec)
                continue
        if score > max_offset:
            rec["rejected"] = "too_far_from_frame"
            tried.append(rec)
            continue
        tried.append(rec)
        if best is None or score < best["anchor_dist"]:
            best = dict(objectId=wid, label=base_label(wall["label"]),
                        n_near=rec["n_near"], anchor_dist=score,
                        normal=normal, d=d)
    return best, anchor_src, tried


# -----------------------------------------------------------------------------
# Per-scan evaluation
# -----------------------------------------------------------------------------

def eval_scan(zp: str, cfg: dict, args) -> dict:
    scan = os.path.basename(zp)[:-4]
    ann = json.loads(zip_member(zp, ".annotations.json"))
    xyz, faces = parse_ply(zip_member(zp, f"{scan}.ply"))
    pid = faces["partId"]

    doors, non_leaf = collect_door_parts(ann)
    rows = []
    for rec in doors:
        row = dict(rec)
        mask = (pid == rec["partId"])
        row["n_faces"] = int(mask.sum())
        if row["n_faces"] == 0:
            row["skip"] = "no mesh faces for partId"
            rows.append(row)
            continue
        pts, wts = face_points(xyz, faces, mask, args.points)
        dplane = fit_plane(pts, wts)
        if dplane is None:
            row["skip"] = "degenerate door plane"
            rows.append(row)
            continue
        row["door_normal"] = [round(float(v), 4) for v in dplane[0]]
        row["door_d"] = round(float(dplane[1]), 4)
        centroid = (pts * wts[:, None]).sum(0) / wts.sum()

        # Ground-truth consistency, independent of any wall choice: the door's
        # own frame does not move, so an OPEN leaf must deviate from the frame
        # plane.  A leaf that is coplanar with its own frame while annotated
        # open is either a sliding door or a wrong annotation.
        fpts, fwts = static_door_points(xyz, faces, ann, rec["objectId"],
                                        args.points)
        fplane = fit_plane(fpts, fwts) if len(fpts) >= 20 else None
        if fplane is not None:
            _, f_theta, f_dist = estimate_door_state(dplane, fplane, 0.0, cfg)
            row["frame_theta_deg"] = round(math.degrees(f_theta), 3)
            row["frame_dist"] = round(f_dist, 4)
            row["frame_coplanar"] = bool(
                f_theta < cfg["door_theta_thresh"] and
                f_dist < cfg["door_dist_thresh"])
            # "geometrically shut": coplanar with its own frame at a tolerance
            # loose enough to absorb the frame's reveal (args.frame_shut_dist).
            row["frame_shut"] = bool(f_theta < cfg["door_theta_thresh"] and
                                     f_dist < args.frame_shut_dist)
            row["gt_conflict"] = bool(row["frame_shut"] and not rec["gt_closed"])
        rmax = rec.get("range", [None, None])[1]
        row["state_at_range_max"] = bool(
            rmax is not None and abs(rec["state"] - float(rmax)) < 1e-9)
        # a leaf swung to 180 deg lies flat against its wall: parallel to it by
        # construction, so Eq. door_state can only separate it by the offset
        row["flat_at_180"] = bool(rec["art_type"] == "rotation" and
                                  abs(abs(rec["state"]) - math.pi) < 0.1)

        wall, anchor_src, tried = pick_supporting_wall(
            xyz, faces, ann, rec, centroid, fplane, args.wall_radius,
            args.wall_min_faces, args.points, args.wall_anchor,
            args.wall_parallel_deg, args.wall_max_offset)
        row["wall_anchor"] = anchor_src
        row["wall_candidates"] = tried
        if wall is None:
            row["skip"] = ("no wall is annotated parallel to this door's frame "
                           "and within %.2f m of it" % args.wall_max_offset)
            rows.append(row)
            continue
        row["wall"] = dict(objectId=wall["objectId"], label=wall["label"],
                           n_near=wall["n_near"],
                           anchor_dist=round(wall["anchor_dist"], 4),
                           normal=[round(float(v), 4) for v in wall["normal"]],
                           d=round(float(wall["d"]), 4))
        pred, theta, dist = estimate_door_state(
            dplane, (wall["normal"], wall["d"]), args.vacuity, cfg)
        row["theta_deg"] = round(math.degrees(theta), 3)
        row["dist_diff"] = round(dist, 4)
        row["pred"] = pred
        row["pred_closed"] = (pred == "closed")
        row["correct"] = (None if pred == "unknown"
                          else bool(row["pred_closed"] == rec["gt_closed"]))
        rows.append(row)

    # Floor level of the scan, so a door OBB that misses the floor can be
    # recognised as a truncated reconstruction rather than a short door.
    oid = faces["objectId"]
    floor_ids = [int(o["objectId"]) for o in ann.get("objects", [])
                 if base_label(o.get("label", "")).lower().startswith("floor")]
    floor_z = None
    if floor_ids:
        fm = np.isin(oid, np.asarray(floor_ids, dtype=oid.dtype))
        if fm.any():
            idx = faces["vi"][fm]
            floor_z = float(np.median(xyz[np.unique(idx.reshape(-1))][:, 2]))

    # Eq. geometric_door on every annotated object of the scan
    geo = []
    n_no_obb = 0
    for obj in ann.get("objects", []):
        # the annotation carries one pseudo-object per scan, label "remove",
        # for faces the annotators dropped; it has no OBB and is not a thing
        if base_label(obj.get("label", "")).lower() == "remove" or "obb" not in obj:
            n_no_obb += 1
            continue
        wh = obb_width_height(obj["obb"])
        if wh is None:
            n_no_obb += 1
            continue
        w, h, t = wh
        rec = dict(scan=scan, objectId=int(obj["objectId"]),
                   label=base_label(obj.get("label", "")),
                   is_door=is_door_object(obj.get("label", "")),
                   is_leaf_door=is_leaf_label(obj.get("label", "")),
                   width=round(w, 4), height=round(h, 4),
                   thickness=round(t, 4),
                   passes=bool(validate_geometric_opening(w, h, cfg)))
        # mesh extent of this object, and the same gate on the height measured
        # from the FLOOR to the top of the object: the physically meaningful
        # doorway height when the scan truncated the door
        m = (oid == int(obj["objectId"]))
        if m.any():
            pz = xyz[np.unique(faces["vi"][m].reshape(-1))][:, 2]
            rec["z_min"] = round(float(pz.min()), 4)
            rec["z_max"] = round(float(pz.max()), 4)
            if floor_z is not None:
                rec["floor_z"] = round(floor_z, 4)
                rec["gap_to_floor"] = round(float(pz.min()) - floor_z, 4)
                h_floor = float(pz.max()) - floor_z
                rec["height_from_floor"] = round(h_floor, 4)
                rec["passes_floor_height"] = bool(
                    validate_geometric_opening(w, h_floor, cfg))
        geo.append(rec)
    return dict(scan=scan, n_objects=len(ann.get("objects", [])),
                n_parts=len(ann.get("parts", [])), n_faces=int(len(faces)),
                n_objects_no_obb=n_no_obb, doors=rows, objects=geo,
                non_leaf_articulated=non_leaf)


# -----------------------------------------------------------------------------
# Pooling and reporting
# -----------------------------------------------------------------------------

def confusion(rows):
    """counts over scored rows: gt x pred."""
    c = collections.Counter()
    for r in rows:
        if r.get("pred") in (None, "unknown") or "correct" not in r:
            continue
        gt = "closed" if r["gt_closed"] else "open"
        c[(gt, r["pred"])] += 1
    return c


def class_report(rows, name: str):
    c = confusion(rows)
    n_open = c[("open", "open")] + c[("open", "closed")]
    n_closed = c[("closed", "closed")] + c[("closed", "open")]
    n = n_open + n_closed
    acc_open = c[("open", "open")] / n_open if n_open else None
    acc_closed = c[("closed", "closed")] / n_closed if n_closed else None
    have = [a for a in (acc_open, acc_closed) if a is not None]
    bal = sum(have) / len(have) if have else None
    raw = ((c[("open", "open")] + c[("closed", "closed")]) / n) if n else None
    # majority-class baseline on this same sample
    maj = (max(n_open, n_closed) / n) if n else None
    return dict(name=name, n=n, n_open=n_open, n_closed=n_closed,
                acc_open=acc_open, acc_closed=acc_closed,
                balanced_acc=bal, raw_acc=raw, majority_raw_acc=maj,
                confusion={f"{g}->{p}": v for (g, p), v in sorted(c.items())})


def pct(x):
    return "   n/a" if x is None else f"{100.0 * x:6.1f}"


def quantiles(vals):
    if not vals:
        return None
    a = np.sort(np.asarray(vals, dtype=np.float64))
    return dict(n=len(a), min=float(a[0]), p25=float(np.percentile(a, 25)),
                median=float(np.median(a)), p75=float(np.percentile(a, 75)),
                max=float(a[-1]))


def balanced_from(rows, tau_theta: float, tau_d: float):
    """Balanced accuracy of 'coplanar within (tau_theta, tau_d) => closed'."""
    acc = {}
    for gt_closed in (True, False):
        sub = [r for r in rows if r["gt_closed"] is gt_closed]
        if not sub:
            acc[gt_closed] = None
            continue
        ok = 0
        for r in sub:
            pred_closed = (math.radians(r["theta_deg"]) < tau_theta and
                           r["dist_diff"] < tau_d)
            ok += int(pred_closed == gt_closed)
        acc[gt_closed] = ok / len(sub)
    have = [v for v in acc.values() if v is not None]
    return (sum(have) / len(have) if have else None), acc[False], acc[True]


def sweep_report(rows):
    """tau_theta x tau_d grid.  Sensitivity only: these are NOT shipped values."""
    thetas = [2.0, 5.0, 10.0, 20.0, 30.0, 45.0]
    dists = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1e9]
    out = []
    for th in thetas:
        row = []
        for dd in dists:
            bal, _, _ = balanced_from(rows, math.radians(th), dd)
            row.append(bal)
        out.append((th, row))
    return thetas, dists, out


def print_report(res: dict, cfg: dict, args):
    scans = res["scans"]
    all_doors = [d for s in scans for d in s["doors"]]
    scored = [d for d in all_doors if "correct" in d and d.get("pred")]
    skipped = [d for d in all_doors if "skip" in d]

    print("=" * 78)
    print("MultiScan door evaluation -- shipped DoorwayReasoner")
    print("=" * 78)
    print(f"scans            : {len(scans)}")
    print(f"door parts found : {len(all_doors)}  "
          f"(scored {len(scored)}, skipped {len(skipped)})")
    print(f"point set        : {args.points}   vacuity passed: {args.vacuity}")
    print("thresholds (from config.h): " + ", ".join(
        f"{k}={v}" for k, v in sorted(cfg.items())))
    bad = [d for d in all_doors if not d.get("gt_state_rule_agrees", True)]
    print(f"isClosed vs state<0.1 disagreements: {len(bad)}")
    nonleaf = collections.Counter(
        lab for s in scans for lab, _ in s.get("non_leaf_articulated", []))
    if nonleaf:
        print("articulated parts of door objects that are NOT a leaf, "
              "excluded from the door-state test:")
        print("  " + ", ".join(f"{k} x{v}" for k, v in nonleaf.most_common()))
    if skipped:
        print("skipped:")
        for d in skipped:
            print(f"  {d['scan']} part {d['partId']:3d} {d['part_label']:14s} "
                  f"-> {d['skip']}")

    print()
    print("--- Eq. door_state, per-class accuracy (%) " + "-" * 34)
    print(f"{'group':28s} {'N':>4s} {'open':>7s} {'closed':>7s} "
          f"{'bal':>7s} {'raw':>7s} {'maj':>7s}")
    groups = [("hinged_door (pooled)",
               [d for d in scored if d["family"] == "hinged_door"])]
    for fam in SEPARATE:
        groups.append((fam, [d for d in scored if d["family"] == fam]))
    groups.append(("ALL door parts", scored))
    clean = [d for d in scored
             if d["family"] == "hinged_door" and not d.get("gt_conflict")]
    groups.append(("hinged, GT conflicts cut", clean))
    reports = []
    for name, rows in groups:
        rep = class_report(rows, name)
        reports.append(rep)
        print(f"{name:28s} {rep['n']:4d} {pct(rep['acc_open'])} "
              f"{pct(rep['acc_closed'])} {pct(rep['balanced_acc'])} "
              f"{pct(rep['raw_acc'])} {pct(rep['majority_raw_acc'])}")
    print("  open = accuracy on parts annotated open, closed = on parts "
          "annotated closed,")
    print("  bal = mean of the two, maj = always answering the majority class.")

    print()
    print("--- which half of the AND decides it " + "-" * 41)
    print("residuals of the shipped test, by ground-truth state "
          f"(tau_theta={math.degrees(cfg['door_theta_thresh']):.1f} deg, "
          f"tau_d={cfg['door_dist_thresh']} m)")
    hinged = [d for d in scored if d["family"] == "hinged_door"]
    for name, sub in (("annotated OPEN", [d for d in hinged if not d["gt_closed"]]),
                      ("annotated CLOSED", [d for d in hinged if d["gt_closed"]])):
        qt = quantiles([d["theta_deg"] for d in sub])
        qd = quantiles([d["dist_diff"] for d in sub])
        if not qt:
            print(f"  {name:18s} N=0")
            continue
        print(f"  {name:18s} N={qt['n']:2d}  theta[deg] "
              f"min/p25/med/p75/max = {qt['min']:6.2f}/{qt['p25']:6.2f}/"
              f"{qt['median']:6.2f}/{qt['p75']:6.2f}/{qt['max']:6.2f}")
        print(f"  {'':18s}        |dd-dw|[m] "
              f"min/p25/med/p75/max = {qd['min']:6.3f}/{qd['p25']:6.3f}/"
              f"{qd['median']:6.3f}/{qd['p75']:6.3f}/{qd['max']:6.3f}")
    n_pass_theta = sum(1 for d in hinged
                       if math.radians(d["theta_deg"]) < cfg["door_theta_thresh"])
    n_pass_dist = sum(1 for d in hinged if d["dist_diff"] < cfg["door_dist_thresh"])
    print(f"  of {len(hinged)} hinged parts: {n_pass_theta} pass the angle test, "
          f"{n_pass_dist} pass the distance test")

    print()
    print("--- ground-truth consistency: leaf against its OWN frame " + "-" * 21)
    print("the frame does not move, so an open leaf must deviate from it")
    withframe = [d for d in scored if "frame_theta_deg" in d]
    print(f"  door parts with a frame part: {len(withframe)} of {len(scored)}")
    susp = [d for d in withframe if not d["gt_closed"] and d["frame_coplanar"]]
    print(f"  annotated OPEN yet coplanar with its own frame: {len(susp)}")
    for d in susp:
        print(f"    {d['scan']} part {d['partId']:3d} {d['part_label']:12s} "
              f"state={d['state']:.3f} theta_frame={d['frame_theta_deg']:.2f} deg "
              f"dist_frame={d['frame_dist']:.3f} m  [mesh shows it shut]")
    tab = collections.Counter(
        (bool(d.get("state_at_range_max")), bool(d.get("frame_shut")))
        for d in withframe if not d["gt_closed"])
    print("  of the open leaves: state == rangeMax x mesh shows it shut")
    for atmax in (True, False):
        row = [tab[(atmax, True)], tab[(atmax, False)]]
        print(f"    state=={'rangeMax' if atmax else 'inside range':13s}: "
              f"shut {row[0]:2d}, deviates {row[1]:2d}")
    flat = [d for d in scored if d.get("flat_at_180")]
    if flat:
        print(f"  leaves annotated at 180 deg (flat against the wall, parallel "
              f"to it by construction): {len(flat)}")
    susp2 = [d for d in withframe if d["gt_closed"] and not d["frame_coplanar"]]
    print(f"  annotated CLOSED yet NOT coplanar with its own frame: {len(susp2)}")
    for d in susp2:
        print(f"    {d['scan']} part {d['partId']:3d} {d['part_label']:12s} "
              f"theta_frame={d['frame_theta_deg']:.2f} deg "
              f"dist_frame={d['frame_dist']:.3f} m")

    print()
    print("--- per scan " + "-" * 64)
    print(f"{'scan':18s} {'N':>3s} {'open':>5s} {'closed':>6s} {'correct':>8s}")
    for s in scans:
        rows = [d for d in s["doors"] if "correct" in d]
        n_open = sum(1 for d in rows if not d["gt_closed"])
        n_cl = sum(1 for d in rows if d["gt_closed"])
        ok = sum(1 for d in rows if d["correct"])
        print(f"{s['scan']:18s} {len(rows):3d} {n_open:5d} {n_cl:6d} "
              f"{ok:4d}/{len(rows):<3d}")

    print()
    print("--- Eq. geometric_door on annotated OBBs " + "-" * 36)
    objs = [o for s in scans for o in s["objects"]]
    doors_o = [o for o in objs if o["is_leaf_door"]]
    other_o = [o for o in objs if not o["is_door"]]
    tp = sum(1 for o in doors_o if o["passes"])
    fp = sum(1 for o in other_o if o["passes"])
    print(f"door objects (leaf)      : {len(doors_o)}  gate accepts {tp} "
          f"-> recall {pct(tp / len(doors_o) if doors_o else None)} %")
    print(f"non-door objects         : {len(other_o)}  gate accepts {fp} "
          f"-> FPR    {pct(fp / len(other_o) if other_o else None)} %")
    prec = tp / (tp + fp) if (tp + fp) else None
    print(f"precision of the gate    : {pct(prec)} %   "
          f"balanced acc "
          f"{pct(((tp / len(doors_o) if doors_o else 0) + (1 - fp / len(other_o) if other_o else 0)) / 2)} %")
    if fp:
        lab = collections.Counter(o["label"] for o in other_o if o["passes"])
        print("  non-door objects the gate accepts: " +
              ", ".join(f"{k} x{v}" for k, v in lab.most_common(12)))
    miss = [o for o in doors_o if not o["passes"]]
    if miss:
        print("  door objects the gate rejects "
              "(h_fl = top of the object above the floor plane):")
        for o in miss:
            why = []
            if not (cfg["door_width_min"] <= o["width"] <= cfg["door_width_max"]):
                why.append(f"w={o['width']:.2f}")
            if not (cfg["door_height_min"] <= o["height"] <= cfg["door_height_max"]):
                why.append(f"h={o['height']:.2f}")
            extra = ""
            if "height_from_floor" in o:
                extra = (f"  h_fl={o['height_from_floor']:.2f} "
                         f"gap_to_floor={o['gap_to_floor']:.2f}")
            print(f"    {o['scan']} {o['label']:16s} " + " ".join(why) + extra)
    have_fl = [o for o in doors_o if "passes_floor_height" in o]
    if have_fl:
        tp2 = sum(1 for o in have_fl if o["passes_floor_height"])
        oth = [o for o in other_o if "passes_floor_height" in o]
        fp2 = sum(1 for o in oth if o["passes_floor_height"])
        print(f"  same gate with the height measured from the FLOOR instead of "
              f"the OBB: recall {pct(tp2 / len(have_fl))} % "
              f"({tp2}/{len(have_fl)}), FPR {pct(fp2 / len(oth) if oth else None)} % "
              f"({fp2}/{len(oth)})")
        trunc = [o for o in doors_o if o.get("gap_to_floor", 0.0) > 0.1]
        print(f"  door objects whose mesh does not reach within 10 cm of the "
              f"floor (truncated reconstruction): {len(trunc)} of {len(doors_o)}")

    if args.sweep:
        print()
        print("--- SENSITIVITY: balanced accuracy (%) over tau_theta x tau_d "
              + "-" * 17)
        print("    hinged doors only; NOT the shipped thresholds; the shipped "
              "point is marked *")
        thetas, dists, grid = sweep_report(hinged)
        head = "  tau_theta\\tau_d " + " ".join(
            f"{('inf' if d > 1e8 else f'{d:.2f}'):>7s}" for d in dists)
        print(head)
        for th, row in grid:
            cells = []
            for d, v in zip(dists, row):
                mark = "*" if (abs(th - math.degrees(cfg["door_theta_thresh"])) < 0.6
                               and abs(d - cfg["door_dist_thresh"]) < 1e-9) else " "
                cells.append(f"{pct(v)}{mark}")
            print(f"  {th:9.1f} deg    " + " ".join(cells))
        print("    named settings, per class (open / closed / balanced):")
        named = [("shipped", math.degrees(cfg["door_theta_thresh"]),
                  cfg["door_dist_thresh"]),
                 ("angle only, 5 deg", 5.0, 1e9),
                 ("angle only, 2 deg", 2.0, 1e9),
                 ("5 deg + 20 cm", 5.0, 0.20),
                 ("5 deg + 30 cm", 5.0, 0.30)]
        for label, th, dd in named:
            for setname, rows in (("hinged", hinged),
                                  ("GT conflicts cut", clean)):
                bal, ao, ac = balanced_from(rows, math.radians(th), dd)
                print(f"      {label:18s} {setname:17s} N={len(rows):2d}  "
                      f"open {pct(ao)}  closed {pct(ac)}  bal {pct(bal)}")
        best = max(((th, d, v) for th, row in grid for d, v in zip(dists, row)
                    if v is not None), key=lambda t: t[2])
        print(f"  best cell: tau_theta={best[0]} deg, "
              f"tau_d={'inf' if best[1] > 1e8 else best[1]} m -> "
              f"balanced {100 * best[2]:.1f} % (chosen on the SAME {len(hinged)} parts, "
              f"so it is an upper bound, not a validated setting)")

    if args.per_door:
        print()
        print("--- per door part " + "-" * 59)
        print(f"{'scan':18s} {'part':>4s} {'label':14s} {'family':13s} "
              f"{'gt':>6s} {'pred':>7s} {'theta':>7s} {'|dd-dw|':>8s} "
              f"{'wall':>8s} {'anchor':>13s}")
        for d in all_doors:
            if "pred" not in d:
                continue
            print(f"{d['scan']:18s} {d['partId']:4d} {d['part_label']:14s} "
                  f"{d['family']:13s} "
                  f"{('closed' if d['gt_closed'] else 'open'):>6s} "
                  f"{d['pred']:>7s} {d['theta_deg']:7.2f} {d['dist_diff']:8.3f} "
                  f"{d['wall']['label']:>8s} {d['wall_anchor']:>13s}")
    return reports


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans-dir",
                    default=os.path.expanduser("~/hesfm_dataset/MultiScan/scans"))
    ap.add_argument("--scan", action="append", default=None,
                    help="scan id; repeatable, default every zip in --scans-dir")
    ap.add_argument("--config-header", default=DEFAULT_HEADER,
                    help="include/hesfm/config.h to read the thresholds from")
    ap.add_argument("--set", action="append", default=[], metavar="key=value",
                    help="override a threshold for a sensitivity run")
    ap.add_argument("--points", choices=("area", "face", "vertex"),
                    default="area", help="point set fed to the plane fit")
    ap.add_argument("--vacuity", type=float, default=0.0,
                    help="vacuity handed to estimateDoorState; 0 keeps the "
                         "UNKNOWN branch out of this geometry-only test")
    ap.add_argument("--wall-radius", type=float, default=1.5,
                    help="wall faces within this distance of the anchor are fitted")
    ap.add_argument("--wall-min-faces", type=int, default=100)
    ap.add_argument("--wall-anchor", choices=("auto", "frame", "hinge", "leaf"),
                    default="auto",
                    help="what anchors the supporting-wall search "
                         "(see pick_supporting_wall)")
    ap.add_argument("--wall-parallel-deg", type=float, default=10.0,
                    help="a supporting wall must be parallel to the door frame "
                         "within this angle")
    ap.add_argument("--wall-max-offset", type=float, default=0.3,
                    help="and within this distance of it (metres)")
    ap.add_argument("--frame-shut-dist", type=float, default=0.10,
                    help="offset below which a leaf counts as shut against its "
                         "own frame, for the ground-truth consistency check")
    ap.add_argument("--sweep", action="store_true",
                    help="also sweep tau_theta / tau_d; clearly NOT the "
                         "shipped thresholds, reported as a sensitivity")
    ap.add_argument("--per-door", action="store_true",
                    help="print one line per door part")
    ap.add_argument("--out", default=None, help="write the full result as JSON")
    args = ap.parse_args()

    cfg = load_config(args.config_header)
    overrides = {}
    for item in args.set:
        key, _, val = item.partition("=")
        if key not in cfg:
            raise SystemExit(f"--set: unknown threshold {key!r}; "
                             f"known: {sorted(cfg)}")
        cfg[key] = float(val)
        overrides[key] = float(val)
    if overrides:
        print(f"THRESHOLD OVERRIDES: {overrides}  (not the shipped defaults)")

    if args.scan:
        scans = list(args.scan)
    else:
        scans = sorted(f[:-4] for f in os.listdir(args.scans_dir)
                       if f.endswith(".zip"))
    if not scans:
        raise SystemExit(f"no scan zips in {args.scans_dir}")

    out = dict(scans=[], config=cfg, overrides=overrides,
               points=args.points, vacuity=args.vacuity,
               wall_radius=args.wall_radius, wall_min_faces=args.wall_min_faces,
               scans_dir=args.scans_dir)
    for i, scan in enumerate(scans, 1):
        zp = os.path.join(args.scans_dir, f"{scan}.zip")
        if not os.path.exists(zp):
            print(f"  [{i}/{len(scans)}] {scan}: MISSING {zp}", file=sys.stderr)
            continue
        res = eval_scan(zp, cfg, args)
        out["scans"].append(res)
        n = len([d for d in res["doors"] if "correct" in d])
        print(f"  [{i}/{len(scans)}] {scan}: {n} door parts scored", flush=True)

    reports = print_report(out, cfg, args)
    out["reports"] = reports
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
