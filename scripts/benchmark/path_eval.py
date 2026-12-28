#!/usr/bin/env python3
"""Do paths of least risk avoid the real hazards? Offline test of the risk that every map reports.

    path_eval.py rellis/00000 --maps <folder with <method>_<sequence>/map_final.csv> --out paths_00000.json
    path_eval.py --merge paths_*.json

A planner gets the risk of one map at a time and connects random pairs of places. The reference annotation then tells
whether the path touches a hazard. All maps share the geometry, the pairs, the planner and its parameters.

Columns   0.2 m wide outdoors, 0.05 m indoors, over the voxels that any scan has measured (scripts/tools/scenes.py). A column
          holds the voxels up to the height of the robot above its lowest one. Its risk is the largest risk that the map gives to one
          of them, and one where the map does not know a voxel. It is a hazard if most of its voxels are annotated as not traversable.
Robot     a disc. A place has the largest risk under the disc, and it is a hazard if one lies under the disc.
Planner   Dijkstra over eight neighbors, where a step costs its length times (0.05 + risk).
Pairs     starts drawn at random among the places without a hazard, at most 20 m from the driven path, and goals within the given
          distances that the reference connects to the start without a hazard. A path without contact therefore always exists.
Scores    share of the paths that touch a hazard, meters on hazards per 100 m of path, and length relative to the path that the
          same planner finds with the reference as risk. A contact is silent if the map gives the hazard a risk below one half.
          The share of paths with a silent contact shows how often the robot meets a danger that its map did not report.
Space     Some places are connected only through gaps of the width of the robot. A pair has space if the reference leaves a way on
          which one more column fits on each side of the robot. The contacts are also counted for the pairs with and without space.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from scenes import COLUMNS, MAPS, open_scene, transform                                    # noqa: E402

FREE = {"rellis": ("paved", "unpaved", "dirt", "grass"), "kitti360": ("road", "sidewalk", "terrain"), "scannet": ("floor", "floor mat")}
#          column, radius of the robot, its height, shortest and longest straight line to a goal [m]
ROBOT = {"rellis": (0.2, 0.6, 2.0, 20.0, 50.0), "kitti360": (0.2, 0.6, 2.0, 20.0, 50.0), "scannet": (0.05, 0.2, 1.0, 1.5, 6.0)}
STEP = 0.05                                                                                # cost of a meter without risk


def disc(radius, side):
    r = int(round(radius / side))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def highest(values, column, shape):
    """Largest value per column, NaN where the column holds no voxel."""
    out = np.full(shape[0] * shape[1], -np.inf)
    np.maximum.at(out, column, values)
    return np.where(np.isfinite(out), out, np.nan).reshape(shape)


def under(layer, robot):
    """Largest value under the disc of the robot. A column that no scan has measured counts as one."""
    return ndimage.maximum_filter(np.nan_to_num(layer, nan=1.0), footprint=robot, mode="constant", cval=1.0)


def graph(cost, side):
    """Steps between the eight neighbors, each with its length times the mean cost of both ends."""
    n = np.arange(cost.size).reshape(cost.shape)
    a, b, w = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = (slice(0, cost.shape[0] - di), slice(max(0, -dj), cost.shape[1] - max(0, dj)))
        q = (slice(di, cost.shape[0]), slice(max(0, dj), cost.shape[1] + min(0, dj)))
        a.append(n[p].ravel())
        b.append(n[q].ravel())
        w.append((0.5 * side * np.hypot(di, dj) * (cost[p] + cost[q])).ravel())
    return coo_matrix((np.concatenate(w), (np.concatenate(a), np.concatenate(b))), shape=(cost.size, cost.size)).tocsr()


def roomy(danger):
    """Regions of the places where one more column fits on each side of the robot."""
    return ndimage.label(ndimage.distance_transform_edt(danger < 0.5) > 1, np.ones((3, 3)))[0]


def around(regions, place, r=6):
    """The regions within r columns of a place. A start or a goal may lie at a border itself."""
    i, j = place
    return set(np.unique(regions[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1])) - {0}


def follow(back, goal):
    path = [goal]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    return np.array(path[::-1])


def evaluate(a, name):
    scene = open_scene(name)
    side, radius, tall, near, far = ROBOT[scene.dataset]
    xyz, truth = scene.surface()
    up = transform(scene.upright, xyz)
    ij = np.floor((up[:, :2] - up[:, :2].min(0)) / side + 1e-6).astype(int)
    shape = tuple(ij.max(0) + 1)
    column = ij[:, 0] * shape[1] + ij[:, 1]
    ground = np.full(shape[0] * shape[1], np.inf)
    np.minimum.at(ground, column, up[:, 2])
    low = up[:, 2] < ground[column] + tall
    xyz, truth, column = xyz[low], truth[low], column[low]
    robot = disc(radius, side)
    free = np.isin(truth, [scene.names.index(c) for c in FREE[scene.dataset]])
    count = np.bincount(column, minlength=shape[0] * shape[1])
    share = np.bincount(column, weights=~free, minlength=len(count)) / np.maximum(count, 1)
    danger = under(np.where(count > 0, share > 0.5, np.nan).reshape(shape), robot)         # the reference as risk
    risk = {}
    for m in a.methods.split(","):
        cells = scene.map(m, a.maps)
        at = scene.answer(cells, xyz)
        value = np.where(at >= 0, cells[at, COLUMNS.index("nav_cost")] / 100.0, 1.0)
        risk[m] = under(highest(value, column, shape), robot)
    way = transform(scene.upright, np.array([scene.pose(i)[:3, 3] for i in scene.frames]))[:, :2] - up[:, :2].min(0)
    seen = np.ones(shape, bool)
    i = np.floor(way / side).astype(int)
    i = i[((i >= 0) & (i < shape)).all(1)]
    seen[tuple(i.T)] = False
    danger = np.where(side * ndimage.distance_transform_edt(seen) > a.near, 1.0, danger)
    part, _ = ndimage.label(danger < 0.5, np.ones((3, 3)))
    places = np.argwhere(danger < 0.5)
    risk["reference"] = danger
    ways, space = roomy(danger), []
    rng = np.random.default_rng(a.seed)
    rows = {m: [] for m in risk}                                                           # start, goal, length, meters on hazards, on silent ones
    starts, reach, margin = 0, int(far / side), int(a.margin / side)
    for k in rng.permutation(len(places)):
        if starts == a.starts:
            break
        s = places[k]
        d = side * np.hypot(*(places - s).T)
        goals = np.flatnonzero((d >= near) & (d <= far) & (part[tuple(places.T)] == part[tuple(s)]))
        if len(goals) < 50:                                                                # a corner without space to drive
            continue
        goals = places[rng.choice(goals, a.goals, replace=False)]
        space += [bool(around(ways, s) & around(ways, g)) for g in goals]
        lo = np.maximum(s - reach - margin, 0)
        hi = np.minimum(s + reach + margin + 1, shape)
        box = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        wide = hi[1] - lo[1]
        hazard = danger[box].ravel() >= 0.5
        for m, layer in risk.items():
            _, back = dijkstra(graph(STEP + layer[box], side), directed=False, indices=int((s - lo) @ [wide, 1]), return_predecessors=True)
            for g in goals:
                p = follow(back, int((g - lo) @ [wide, 1]))
                step = side * np.hypot(*np.diff(np.stack([p // wide, p % wide], 1), axis=0).T)
                hit, told = hazard[p[1:]] | hazard[p[:-1]], np.where(hazard[p[1:]], layer[box].ravel()[p[1:]], layer[box].ravel()[p[:-1]])
                rows[m].append([starts, int(g @ [shape[1], 1]), float(step.sum()), float((step * hit).sum()), float((step * (hit & (told < 0.5))).sum())])
        starts += 1
    return dict(scene=name, columns=[int(v) for v in shape], free_share=float((danger < 0.5).mean()), starts=starts, goals=a.goals, seed=a.seed,
                space=space, paths=rows)


def interval(docs, ours, other, draws=2000):
    """95 % interval of the paired difference. A draw takes recordings first and then starts within them, because all paths of a
    recording meet the same places. Contact, meters on hazards, contact of the pairs with space, silent contact."""
    rng, boot = np.random.default_rng(0), []
    rows = [[np.array(v).reshape(d["starts"], d["goals"], -1) for v in (d["paths"][ours], d["paths"][other])]
            + [np.array(d["space"], bool).reshape(d["starts"], d["goals"])] for d in docs]
    for _ in range(draws):
        per, more, n = [], 0, 0
        for i in rng.integers(0, len(docs), len(docs)):
            pick = rng.integers(0, docs[i]["starts"], docs[i]["starts"])
            x, y, w = (q[pick] for q in rows[i])
            per.append([100 * ((x[..., 3] > 0).mean() - (y[..., 3] > 0).mean()), 100 * (x[..., 3].sum() / x[..., 2].sum() - y[..., 3].sum() / y[..., 2].sum()),
                        100 * ((x[..., 4] > 0).mean() - (y[..., 4] > 0).mean())])
            more, n = more + (x[w][:, 3] > 0).sum() - (y[w][:, 3] > 0).sum(), n + w.sum()
        contact, meters, silent = np.mean(per, 0)
        boot.append([contact, meters, 100 * more / max(n, 1), silent])
    return np.percentile(boot, [2.5, 97.5], axis=0)


def table(docs):
    """Mean over the recordings, and the paired difference to the last method. The contacts of the pairs with and without space
    are shares of all such pairs, because some recordings have only few of one kind."""
    names = [m for m in docs[0]["paths"] if m != "reference"]
    space = np.concatenate([np.array(d["space"], bool) for d in docs])
    hits = {m: np.concatenate([np.array(d["paths"][m])[:, 3] > 0 for d in docs]) for m in names}
    print(f"{len(space)} paths on {len(docs)} recordings, {space.sum()} of them with space for one more column on each side of the robot")
    print(f"{'':<14}{'paths with contact (%)':>24}{'on hazards (m per 100 m)':>27}{'length (1 = reference)':>25}{'silent contact (%)':>21}"
          f"{'with space (%)':>17}{'without (%)':>14}")
    out = {}
    for m in names:
        per = []
        for d in docs:
            r, ref = np.array(d["paths"][m]), np.array(d["paths"]["reference"])
            per.append([100 * (r[:, 3] > 0).mean(), 100 * r[:, 3].sum() / r[:, 2].sum(), r[:, 2].sum() / ref[:, 2].sum(), 100 * (r[:, 4] > 0).mean()])
        out[m] = np.r_[np.mean(per, 0), [100 * hits[m][w].mean() if w.any() else np.nan for w in (space, ~space)]]
        print(f"{m:<14}{out[m][0]:24.1f}{out[m][1]:27.2f}{out[m][2]:25.3f}{out[m][3]:21.1f}{out[m][4]:17.1f}{out[m][5]:14.1f}")
    ours = names[-1]
    print(f"\n{ours} minus the other map, 95 % interval over recordings and starts. Contact, meters on hazards, contact of the pairs with space, "
          "silent contact")
    result = {m: dict(zip(("contact", "meters", "length", "silent", "contact_space", "contact_narrow"), map(float, v))) for m, v in out.items()}
    result["pairs"] = dict(all=len(space), space=int(space.sum()))
    for m in names[:-1]:
        lo, hi = interval(docs, ours, m)
        d = (out[ours] - out[m])[[0, 1, 4, 3]]
        print(f"{m:<14}" + "".join(f"{d[k]:+{w}.{q}f} [{lo[k]:+.{q}f}, {hi[k]:+.{q}f}]" for k, (w, q) in enumerate(((8, 1), (12, 2), (12, 1), (12, 1)))))
        result[m]["ours_minus"] = {q: [float(v) for v in (d[k], lo[k], hi[k])] for k, q in enumerate(("contact", "meters", "contact_space", "silent"))}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", nargs="?", help="dataset/sequence")
    p.add_argument("--maps", default=MAPS)
    p.add_argument("--methods", default="no_kernel,s_bki,s_bki_tuned,ebs,ebs_tuned,hesfm", help="ours last")
    p.add_argument("--starts", type=int, default=40)
    p.add_argument("--goals", type=int, default=5, help="per start")
    p.add_argument("--margin", type=float, default=10.0, help="space for a detour beyond the farthest goal [m]")
    p.add_argument("--near", type=float, default=20.0, help="largest distance of a place from the driven path [m]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--merge", nargs="+", help="result files to put into one table")
    p.add_argument("--out")
    a = p.parse_args()
    if a.merge:
        result = table([json.load(open(f)) for f in a.merge])
        if a.out:
            json.dump(result, open(a.out, "w"), indent=1)
        return
    result = evaluate(a, a.scene)
    table([result])
    if a.out:
        json.dump(result, open(a.out, "w"))


if __name__ == "__main__":
    main()
