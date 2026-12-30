#!/usr/bin/env python3
"""A robot builds its map while it drives to a goal. Does it arrive without touching a hazard?

    drive_eval.py Town02 --missions 20 --out Town02.json       # needs a running simulator, see carla_world.py
    drive_eval.py --merge Town*.json                           # one table

One robot per map drives the same missions through the same town. They differ only in the map.

Robot     A disc with a radius of 0.4 m and a height of 1.8 m, just above its LiDAR. It may use all paved ground, or it has to stay on
          sidewalks like a delivery robot (--ground sidewalk). The planner adds a margin of 0.2 m to the sides and to the height.
Mission   Start and goal lie on sidewalks, 20 to 60 m apart. The true ground connects them with room for the robot and its margin,
          so a safe way always exists. It is at most 1.25 times as long as the straight line, because a long detour would test how a
          robot explores and not its map. The shortest way around the obstacles leads over ground that the robot may not use, so a
          mission needs the classes of the ground. Every robot is first led eight meters along a safe way to the start, because its
          LiDAR does not see the ground right around it.
Step      photo and LiDAR sweep -> network -> map -> path of least cost -> one meter along it, or a turn if the path leaves the view.
Path      Dijkstra over columns of 0.2 m as in path_eval.py. A step costs its length times (0.05 + risk under the robot and its margin).
          Unknown places have risk one. The robot never enters a place whose risk reaches the limit of its map. It stops, looks around and
          plans again. Such a place is closed, and the planner avoids it, once the LiDAR has measured it from within five meters, as in the
          obstacle range of common cost maps, or once the robot has been within three meters of it. The ground that the robot has
          driven over is free. If it stands closer to a hazard than its margin, it drops the margin within 1.2 m, but it never drives over
          a risky column.
End       arrived  within one meter of the goal
          contact  the body of the robot touches an obstacle or ground that it may not use
          stopped  the way stays closed after a look around, or it gets longer than twice the shortest one
"""
import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import dijkstra

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import frame_format as ff                                                                  # noqa: E402
from path_eval import STEP, disc, follow, graph                                            # noqa: E402

BIN = os.environ.get("BIN", os.path.join(PKG, "../../devel/lib/hesfm/hesfm_benchmark"))
CONFIG = os.path.join(PKG, "config/benchmark_kitti360.yaml")
NETWORK = os.path.join(PKG, "checkpoints/carla_without_{}/last.pth")                       # it has not seen the town, see carla_images.py
SIDE, BODY, MARGIN, TALL = 0.2, 0.4, 0.2, 2.0                                              # column, radius, margin, height with its margin [m]
AROUND, STRIDE, NEAR = 20.0, 1.0, 1.0                                                      # map around the mission, one step, at the goal [m]
SURE, REACHED = 5.0, 3.0                                                                   # a hazard closes places if it was measured or passed this close [m]
LIMIT = dict(heights=0.08, true_labels=0.5)                                                # risk that closes a place, for heights a step [m]. It is
                                                                                           # 0.9 for all others. Each gave the most arrivals in Town02
SKIES = ("ClearNoon", "ClearSunset", "CloudyNoon", "SoftRainNoon")                         # one after the other
GROUND = dict(paved=(0, 1), sidewalk=(1,))                                                 # classes of the ground that a robot may use
NAMELESS = 12                                                                              # ground without a class counts for no robot


# ---------------------------------------------------------------- the maps
def options(method, ground):
    """Settings of a map in the benchmark on KITTI-360, from reproduce.sh, for a robot that may use some classes of the ground."""
    code = ('eval "$(sed -n \'/^method_flags()/,/^}/p\' "$1")"; SET=kitti360 CELL=0.2; '
            'eval "$(grep -oP \'^  kitti360\\)\\s+\\KR_SBKI=[^;]*\' "$1")"; method_flags "$2"')
    words = subprocess.check_output(["bash", "-c", code, "-", os.path.join(HERE, "reproduce.sh"), method], universal_newlines=True).split()
    out = ["--set", f"functional.traversable_classes=[{','.join(map(str, ground))}]"]
    for w in words:
        out += ["--drop-top-uncertain-pct", w[5:]] if w.startswith("drop=") else ["--set", w]
    return out


def name_classes(folder):
    """A set of one frame with one point, which tells the maps the classes."""
    from datasets.kitti360_urban11 import URBAN11_NAMES as names
    ff.write_frame(os.path.join(folder, "classes.hbf"), np.zeros((1, 3)), np.ones((1, len(names))), np.zeros(1, np.uint8), None, [0, 0, 0], 0, 0.0)
    ff.write_index(folder, ff.make_index("town", "simulated", len(names), names, "none", [dict(file="classes.hbf", index=0, n=1)]))


def shape_of(box):
    """Rows and columns of a box. The program may add one more because of rounding."""
    return int(round((box[4] - box[1]) / SIDE)), int(round((box[3] - box[0]) / SIDE))


class Map:
    """hesfm_benchmark with a map that stays alive. The folder holds the classes, see name_classes."""

    def __init__(self, method, ground, box, folder, threads=2):
        self.columns_file = os.path.join(folder, f"{id(self)}.columns")
        self.low, self.high, self.shape = box[2], box[5], shape_of(box)
        args = [BIN, "--frames", folder, "--config", CONFIG, "--accumulate", "--quiet", "--serve", ",".join(repr(float(v)) for v in box)]
        args += options("hesfm" if method == "true_labels" else method, ground)
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True,
                                  env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        self.waiting = 0

    def add(self, file):
        self.p.stdin.write(f"frame {file}\n")
        self.p.stdin.flush()
        self.waiting += 1

    def ask(self):
        self.p.stdin.write(f"columns {self.low} {self.high} {TALL} {self.columns_file}\n")
        self.p.stdin.flush()

    def answer(self):
        """The risk of every column, NaN where the map knows nothing."""
        for _ in range(self.waiting):
            assert self.p.stdout.readline().startswith("ok")
        self.waiting = 0
        word, nx, ny, *_ = self.p.stdout.readline().split()
        assert word == "ok"
        return np.fromfile(self.columns_file, np.float32).reshape(int(ny), int(nx))[:self.shape[0], :self.shape[1]]

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class Heights:
    """A map without classes. A column is closed if the points in it, or its ground and the ground of a neighbor, differ in height by more
    than a limit [m]."""

    def __init__(self, box, limit):
        self.corner, self.limit, self.shape = np.array(box[:3]), limit, shape_of(box)
        self.found = np.zeros(0, np.int64)                                                 # columns with the layers of 1 cm that hold points

    def add(self, file):
        x, y, z = ((ff.read_frame(file)["xyz"].astype(float) - self.corner) / (SIDE, SIDE, 0.01)).astype(np.int64).T
        self.found = np.union1d(self.found, (y * self.shape[1] + x) << 20 | z)

    def ask(self):
        pass

    def answer(self):
        column, layer = self.found >> 20, self.found & (1 << 20) - 1                       # sorted by column and then by height
        first = np.flatnonzero(np.r_[True, column[1:] != column[:-1]]) if len(column) else np.zeros(0, int)
        low = np.repeat(layer[first], np.diff(np.r_[first, len(column)]))
        ground, step = np.full((2, self.shape[0] * self.shape[1]), np.nan)
        if len(first):
            ground[column[first]] = 0.01 * layer[first]
            step[column[first]] = 0.01 * np.maximum.reduceat(np.where(layer < low + TALL / 0.01, layer - low, 0), first)
        ground, step = ground.reshape(self.shape), step.reshape(self.shape)
        near = np.pad(ground, 1, constant_values=np.nan)
        near = np.stack([near[:-2, 1:-1], near[2:, 1:-1], near[1:-1, :-2], near[1:-1, 2:]])
        step = np.fmax.reduce([step, *np.abs(near - ground)])                               # NaN where the column is unknown
        return np.where(np.isnan(step), np.nan, step > self.limit)

    def close(self):
        pass


# ---------------------------------------------------------------- the planner
def widest(layer, unknown, robot):
    return ndimage.maximum_filter(np.nan_to_num(layer, nan=unknown), footprint=robot, mode="constant", cval=1.0)


def plan(layer, near, at, goal, limit):
    """Columns of the path of least cost to a place near the goal, and which of them the robot does not enter, because their risk reaches
    the limit now. `near` holds the risk that the robot knows from nearby. A place where it reaches the limit is closed. It costs 1000 per
    meter more, so the path crosses it only if there is no other way. Close to a hazard, the robot leaves without its margin."""
    robot, body = disc(BODY + MARGIN, SIDE), disc(BODY, SIDE)
    closed, risky = (widest(q, 0.0, robot) >= limit for q in (near, layer))
    y, x = np.ogrid[:layer.shape[0], :layer.shape[1]]
    if risky[tuple(at)]:
        around, hit = np.hypot(y - at[0], x - at[1]) * SIDE <= 1.2, widest(layer, 0.0, body) >= limit
        closed, risky = np.where(around, hit + 0.1 * closed, closed), np.where(around, hit, risky)
    cost = STEP + widest(layer, 1.0, robot) + 1000.0 * closed
    dist, back = dijkstra(graph(cost, SIDE), directed=False, indices=int(at[0] * layer.shape[1] + at[1]), return_predecessors=True)
    there = np.hypot(y - goal[0], x - goal[1]) * SIDE <= NEAR
    p = follow(back, int(np.where(there.ravel(), dist, np.inf).argmin()))
    return np.stack([p // layer.shape[1], p % layer.shape[1]], 1), risky.ravel()[p]


def seen_from(file, box, shape):
    """The columns that a view knows from nearby, measured from within five meters or less than three meters away from the robot."""
    f, at = ff.read_frame(file), np.array(box[1::-1])
    y, x = np.ogrid[:shape[0], :shape[1]]
    hit = f["xyz"][np.hypot(*(f["xyz"] - f["origin"])[:, :2].T) <= SURE, 1::-1].astype(float)
    out = np.hypot((y + 0.5) * SIDE + at[0] - f["origin"][1], (x + 0.5) * SIDE + at[1] - f["origin"][0]) <= REACHED
    out[tuple(((hit - at) / SIDE).astype(int).T)] = True
    return out


def length(path):
    return float(SIDE * np.hypot(*np.diff(path, axis=0).T).sum())


def heading(path, k, ahead=1.6):
    """Direction in which the path goes on from its k-th column [rad], x to the right and y up."""
    k = min(k, len(path) - 1)
    far = k + np.flatnonzero(np.hypot(*(path[k:] - path[k]).T) * SIDE <= ahead)[-1]
    d = path[far] - path[k] if far > k else path[k] - path[max(k - 4, 0)]
    return float(np.arctan2(d[0], d[1]))


def turn(a, b):
    return float((b - a + np.pi) % (2 * np.pi) - np.pi)


# ---------------------------------------------------------------- the true ground and the missions
def forbidden(truth, ground):
    """Ground that the robot may not use. Strips of it that are only one column wide are seams of the town, and patches below two square
    meters are manhole covers on the sidewalk, which count as road in the simulator."""
    patch, n = ndimage.label(ndimage.binary_opening(~np.isin(truth["kind"], ground), np.ones((2, 2))), np.ones((3, 3)))
    return np.r_[False, np.bincount(patch.ravel(), minlength=n + 1)[1:] * SIDE * SIDE >= 2.0][patch]


def hazard(truth, ground):
    return truth["block"] | forbidden(truth, ground)


def steps(closed):
    """The graph of all steps between open places, in both directions."""
    net = graph(np.where(closed, np.inf, 1.0), SIDE)
    net.data[np.isinf(net.data)] = 0
    net.eliminate_zeros()
    return net + net.T


def ways(net, at, shape, limit=np.inf):
    """How far every place is from this one, up to a limit [m], and the way to a place."""
    d, back = dijkstra(net, indices=int(at[0] * shape[1] + at[1]), return_predecessors=True, limit=limit)
    return d.reshape(shape), lambda q: np.stack(divmod(follow(back, int(q[0] * shape[1] + q[1])), shape[1]), 1)


def missions(truth, ground, n, seed, near=20.0, far=60.0, apart=15.0, lead=8.0, across=1.0, detour=1.25):
    """Start, goal, the way that leads to the start, and the shortest safe way, which is at most `detour` times as long as the straight
    line. All in columns of the town. The shortest way around the obstacles has at least `across` meters on ground that the robot may
    not use. No start is tried within two meters of a place from which no mission leads."""
    robot, wrong = disc(BODY + MARGIN, SIDE), forbidden(truth, (*ground, NAMELESS))
    bad, full = (widest((v | truth["hangs"]).astype(float), 1.0, robot) >= 0.5 for v in (hazard(truth, ground), truth["block"]))
    walk = ~bad & (truth["kind"] == 1) & truth["reached"]                                  # they start and end on a sidewalk of the streets
    safe, short, (y, x) = steps(bad), steps(full), np.ogrid[:bad.shape[0], :bad.shape[1]]
    places, rng, out, taken = np.argwhere(walk), np.random.default_rng(seed), [], np.zeros(bad.shape, bool)
    for s in places[rng.permutation(len(places))]:
        if len(out) == n:
            break
        if taken[tuple(s)]:
            continue
        d, way = ways(safe, s, bad.shape, detour * far)
        goals, first = np.argwhere(walk & np.isfinite(d)), np.argwhere(np.abs(d - lead) < 0.3)
        straight = SIDE * np.hypot(*(goals - s).T)
        goals = goals[(straight >= near) & (straight <= far) & (d[tuple(goals.T)] <= detour * straight)]
        goal = None
        if len(goals) and len(first):
            _, direct = ways(short, s, bad.shape, detour * far)
            goal = next((g for g in goals[rng.permutation(len(goals))[:20]] if wrong[tuple(direct(g).T)].sum() * SIDE >= across), None)
        if goal is not None:
            out.append(dict(start=s, goal=goal, lead=way(first[rng.integers(len(first))])[::-1], way=way(goal)))
        taken |= np.hypot(y - s[0], x - s[1]) * SIDE < (2.0 if goal is None else apart)
    return out


# ---------------------------------------------------------------- driving
class Robot:
    """It stands at the end of the way on which it was led."""

    def __init__(self, name, model, lead, yaw, shape, limit=0.5):
        self.name, self.model, self.at, self.yaw, self.limit = name, model, np.array(lead[-1]), yaw, limit
        self.path, self.driven, self.looks, self.steps, self.end, self.why = [self.at.copy()], 0.0, 0, 0, None, None
        self.film, self.views = [], []                                                     # its maps and what it saw, step by step
        self.seen, self.free = np.zeros((2, *shape), bool)                                 # see seen_from, and the ground under its body so far
        self.tread(lead)

    def tread(self, places):
        """The robot touched nothing at these places, so the ground under its body is free."""
        on = np.zeros(self.free.shape, bool)
        on[tuple(np.array(places).T)] = True
        self.free |= ndimage.binary_dilation(on, disc(BODY, SIDE))

    def knows(self, layer):
        """The risk for the planner, and the part of it that the robot knows from nearby."""
        layer = np.where(self.free, 0.0, layer)
        return layer, np.where(self.seen, layer, 0.0)

    def move(self, layer, goal, danger, reference, path, risky):
        """One step along a new path."""
        self.steps += 1
        if self.driven > 2 * reference or self.steps > 3 * reference + 40:
            self.end = "stopped"
            return
        to = heading(path, 0)
        if self.looks == 0 and abs(turn(self.yaw, to)) > np.pi / 4:
            self.yaw = to
            return
        if len(path) > 1 and risky[1]:                                                     # it looks ahead, then around, and gives up
            self.yaw = to if self.looks == 0 else self.yaw + np.pi / 2
            self.looks += 1
            if self.looks > 5:
                self.end = "stopped"
            return
        self.looks = 0
        for k in range(1, len(path)):
            if risky[k]:
                k -= 1
                break
            self.driven += SIDE * np.hypot(*(path[k] - path[k - 1]))
            self.at = path[k]
            self.path.append(self.at.copy())
            if danger[tuple(self.at)]:
                self.end = "contact"
                return
            self.tread([self.at])
            if np.hypot(*(self.at - goal)) * SIDE <= NEAR:
                self.end = "arrived"
                return
            if length(path[:k + 1]) >= STRIDE - 1e-6:
                break
        self.yaw = heading(path, k)


def touched(truth, ground, at, layer):
    """What the robot touches: an obstacle or the class of the ground, and the highest risk that its map gave to it."""
    from carla_world import NAMES
    r = int(round(BODY / SIDE))
    box = tuple(slice(max(a - r, 0), a + r + 1) for a in at)
    body = disc(BODY, SIDE)[:truth["block"][box].shape[0], :truth["block"][box].shape[1]]
    block, wrong = truth["block"][box] & body, ~np.isin(truth["kind"][box], ground) & body
    kind = truth["kind"][box][wrong]
    kind = kind[kind < 15]
    name = "obstacle" if block.any() else (NAMES + ["thing", "paved", "sky", "water"])[np.bincount(kind).argmax()] if len(kind) else "unseen"
    told = layer[box][block | wrong]
    return dict(what=name, risk=float(np.nanmax(told)) if np.isfinite(told).any() else None)


def true_classes(label, xyz, usable, wall, ground, box):
    """The labels of the robot with true classes. For it, a thing without a class is an obstacle, like a fence, and so is ground that rises
    above the height `wall` of its column, like a stair. `wall` is infinite where no obstacle stands. What counts as free in the true ground
    is sidewalk, such as a manhole cover, which is road in the simulator, or a carpet, which is a thing."""
    at = ((xyz[:, 1::-1] - (box[1], box[0])) / SIDE).astype(int)
    inside, (free, stair, flat) = np.all((at >= 0) & (at < usable.shape), 1), np.zeros((3, len(at)), bool)
    at, z = tuple(at[inside].T), xyz[inside, 2]
    free[inside], stair[inside], flat[inside] = usable[at], z > wall[at], usable[at] & np.isinf(wall[at]) & (z < ground[at] + 0.15)
    obstacle = (label == 11) & ~flat | stair & np.isin(label, (0, 1, 7, NAMELESS))
    return np.select([obstacle, np.isin(label, (11, NAMELESS)) | free & np.isin(label, (0, 7))], [3, 1], label)


def floor(truth):
    """The height of the ground in every column, or in the closest one that has ground."""
    flat = np.isin(truth["kind"], (0, 1, 7, NAMELESS)) & np.isfinite(truth["ground"])
    return truth["ground"][tuple(ndimage.distance_transform_edt(~flat, return_distances=False, return_indices=True))]


def slipped(xyz, ground, box):
    """Rays slip through seams of the simulated town and under the open edges of its sidewalks. They hit something more than half a meter
    below the ground, which no real sensor would see."""
    at = ((xyz[:, 1::-1] - (box[1], box[0])) / SIDE).astype(int)
    return xyz[:, 2] < ground[tuple(np.clip(at, 0, np.array(ground.shape) - 1).T)] - 0.5


class Clock:
    """Seconds that each part has taken."""

    def __init__(self):
        self.spent, self.last = {}, time.time()

    def __call__(self, part):
        now = time.time()
        self.spent[part] = self.spent.get(part, 0.0) + now - self.last
        self.last = now

    def __str__(self):
        return ", ".join(f"{k} {v:.0f} s" for k, v in self.spent.items())


class Senses:
    """Photo and sweep to a frame of the benchmark, once with the evidence of the network and once with the true classes. The maps can get
    only every second or fourth ring of the LiDAR."""

    def __init__(self, town, folder, every=1):
        from rellis_precompute import EvidentialSegmenter
        self.town, self.folder, self.every, self.n, self.clock, self.photos = town, folder, every, 0, Clock(), {}
        town.open_eyes(1)                                                                  # more pairs are not faster and need 2 GB more memory
        self.network = EvidentialSegmenter(NETWORK.format(town.name), "cuda:0", True, 1.0)
        self.network.torch.backends.cudnn.benchmark = False
        name_classes(folder)

    def evidence(self, view):
        """The network at the pixels of the points. Other programs may fill the GPU for a while."""
        for _ in range(200):
            try:
                return self.network.infer(view["photo"])[:, view["v"], view["u"]].T.float().cpu().numpy()
            except RuntimeError as e:
                if "memory" not in str(e):
                    raise
                self.network.torch.cuda.empty_cache()
                time.sleep(1)
                self.clock("full GPU")
        raise MemoryError("the GPU stays full")

    def frames(self, places, seeds, kinds, box, settle, usable, wall, ground):
        """Files with what a robot sees from each place, one for every wanted kind of labels, the network's (False) or the true ones."""
        self.clock("other")
        views, files = self.town.look(places, seeds, settle), []
        self.clock("simulator")
        for view, wanted in zip(views, kinds):
            p, label = view["xyz"], view["label"]
            ok = np.all((p > np.array(box[:3]) + 1e-3) & (p < np.array(box[3:]) - 1e-3), 1) & (view["ring"] % self.every == 0) & ~slipped(p, ground, box)
            for true in wanted:
                if true:
                    alpha = np.ones((len(p), 11), np.float32)
                    alpha[np.arange(len(p)), np.minimum(true_classes(label, p, usable, wall, ground, box), 10)] += 99.0
                else:
                    alpha = self.evidence(view)
                    self.clock("network")
                self.n += 1
                files.append(os.path.join(self.folder, f"{self.n}.hbf"))
                self.photos[files[-1]] = cv2.imencode(".jpg", view["photo"][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1]
                ff.write_frame(files[-1], p[ok], alpha[ok], np.where(label < 11, label, 255).astype(np.uint8)[ok],
                               view["photo"][view["v"], view["u"]][ok], view["origin"], self.n, 0.1 * self.n)
        return files


def drive(senses, truth, ground, mission, methods, seed, pool, keep=None, log=print):
    """All robots drive one mission at the same time, each in its own copy of the town. A robot is a map, or map@limit."""
    lo = np.maximum(np.minimum(mission["way"].min(0), mission["lead"].min(0)) - int(AROUND / SIDE), 0)
    hi = np.minimum(np.maximum(mission["way"].max(0), mission["lead"].max(0)) + int(AROUND / SIDE) + 1, truth["block"].shape)
    cut = tuple(slice(a, b) for a, b in zip(lo, hi))
    part = {k: truth[k][cut] for k in ("ground", "kind", "block")}
    allowed = (*ground, NAMELESS)
    danger, usable, ground_at = widest(hazard(part, allowed).astype(float), 1.0, disc(BODY, SIDE)) >= 0.5, ~forbidden(part, allowed), floor(part)
    wall = np.where(part["block"], ndimage.minimum_filter(ground_at, 3) + 0.15, np.inf)    # above it, ground in an obstacle is no ground
    way, lead, goal = mission["way"] - lo, mission["lead"] - lo, mission["goal"] - lo
    x0, y0 = truth["x0"] + lo[1] * SIDE, truth["y0"] + lo[0] * SIDE
    level = part["ground"][tuple(way.T)]
    box = [x0, y0, np.nanmin(level) - 2.0, x0 + part["block"].shape[1] * SIDE, y0 + part["block"].shape[0] * SIDE, np.nanmax(level) + 6.0]
    world = lambda c: (x0 + (c[1] + 0.5) * SIDE, y0 + (c[0] + 0.5) * SIDE)                 # noqa: E731
    reference = length(way)
    robots = []
    for name in methods:
        m, _, own = name.partition("@")
        limit = float(own or LIMIT.get(m, 0.9))
        model = Heights(box, limit) if m == "heights" else Map(m, ground, box, senses.folder)
        robots.append(Robot(name, model, lead, heading(lead, len(lead) - 1), part["block"].shape, limit))
    height = lambda c: float(np.nan_to_num(part["ground"][c[0], c[1]], nan=np.nanmedian(level)))   # noqa: E731
    frames, seen = {}, {}

    def see(wanted):
        """Every robot adds what it sees from a place with a heading. The heading counts to 15 degrees, so robots share many views."""
        keys = [(int(at[0]), int(at[1]), int(round(yaw / (np.pi / 12))) % 24, r.name.startswith(("true_labels", "heights"))) for r, at, yaw in wanted]
        new = {}
        for k in dict.fromkeys(keys):
            if k not in frames:
                new.setdefault(k[:3], []).append(k[3])
        files = senses.frames([(*world(k), k[2] * np.pi / 12, height(k)) for k in new], [[seed, *k] for k in new], list(new.values()), box,
                              1 if frames else 12, usable, wall, ground_at)
        frames.update(zip([(*k, kind) for k, kinds in new.items() for kind in kinds], files))
        for (r, _, _), k in zip(wanted, keys):
            r.model.add(frames[k])
            r.views.append(frames[k])
            if k[:3] not in seen:
                seen[k[:3]] = seen_from(frames[k], box, r.seen.shape)
            r.seen = r.seen | seen[k[:3]]

    along = np.r_[0, np.cumsum(SIDE * np.hypot(*np.diff(lead, axis=0).T))]
    first = [(lead[k], heading(lead, k)) for k in np.searchsorted(along, np.arange(0, along[-1], STRIDE))]     # led to the start
    yaw, to = robots[0].yaw, float(np.arctan2(*(goal - lead[-1])))
    first += [(lead[-1], yaw + q * turn(yaw, to)) for q in np.linspace(0, 1, 1 + int(np.ceil(abs(turn(yaw, to)) / (np.pi / 4))))]
    see([(r, *f) for f in first for r in robots])
    for r in robots:
        r.yaw = to
    while True:
        going = [r for r in robots if r.end is None]
        if not going:
            break
        for r in going:
            r.model.ask()
        senses.clock("other")
        layers = [r.model.answer() for r in going]
        senses.clock("maps")
        plans = list(pool.map(plan, *zip(*[r.knows(q) for r, q in zip(going, layers)]), [r.at for r in going], [goal] * len(going), [r.limit for r in going]))
        senses.clock("planner")
        for r, layer, p in zip(going, layers, plans):
            r.layer = layer
            r.film.append((*r.at, r.yaw, np.where(np.isfinite(layer), np.rint(100 * layer), 255).astype(np.uint8)) if keep else None)
            r.move(layer, goal, danger, reference, *p)
            if r.end == "contact":
                r.why = touched(part, allowed, r.at, layer)
        see([(r, r.at, r.yaw) for r in going if r.end is None])
    for r in robots:
        r.model.close()
    for file in frames.values():
        os.remove(file)
    if keep:
        save(keep, robots, senses.photos, dict(part, danger=danger, x0=x0, y0=y0, way=way, lead=lead, goal=goal))
    senses.photos.clear()
    log("  ".join(f"{r.name} {r.end}" + (f" ({r.why['what']})" if r.why else "") for r in robots), flush=True)
    return dict(start=mission["start"].tolist(), goal=mission["goal"].tolist(), reference=reference, corner=lo.tolist(),
                runs={r.name: dict(end=r.end, why=r.why, driven=r.driven, steps=r.steps, path=np.array(r.path).tolist()) for r in robots})


def save(file, robots, photos, more):
    """For figures and videos: the last map of every robot, its way, its maps and headings step by step, and the photos of one robot."""
    for r in robots:
        more.update({"map_" + r.name: r.layer, "path_" + r.name: np.array(r.path), "film_" + r.name: np.stack([f[3] for f in r.film]),
                     "pose_" + r.name: np.array([f[:3] for f in r.film])})
    np.savez_compressed(file, **more)
    star = next((r for r in robots if r.name == "hesfm"), robots[-1])
    np.savez(file[:-4] + "_photos.npz", *[photos[v] for v in star.views])


# ---------------------------------------------------------------- results
def table(docs, ours="hesfm", draws=4000):
    """Means over all missions, and the paired difference to HESFM with a 95 % interval over towns and then missions."""
    names = list(docs[0]["missions"][0]["runs"])
    runs, out = [m for d in docs for m in d["missions"]], {}
    ref = np.array([q["reference"] for q in runs])
    print(f"{len(runs)} missions in {len(docs)} files, {ref.mean():.0f} m on average")
    print(f"{'':<14}{'arrived (%)':>13}{'contact (%)':>13}{'obstacle':>10}{'ground':>8}{'stopped (%)':>13}{'length':>8}{'SPL':>7}")
    for m in names:
        r = [q["runs"][m] for q in runs]
        end, driven = np.array([q["end"] for q in r]), np.array([q["driven"] for q in r])
        block = np.array([bool(q["why"]) and q["why"]["what"] == "obstacle" for q in r])
        came, hit = end == "arrived", end == "contact"
        out[m] = dict(arrived=100 * came.mean(), contact=100 * hit.mean(), obstacle=100 * block.mean(), ground=100 * (hit & ~block).mean(),
                      stopped=100 * (end == "stopped").mean(), length=(driven[came] / ref[came]).mean() if came.any() else np.nan,
                      spl=(came * ref / np.maximum(driven, ref)).mean(),
                      by_town={d.get("town", i): 100 * np.mean([q["runs"][m]["end"] == "arrived" for q in d["missions"]]) for i, d in enumerate(docs)})
        form = ((13, 1), (13, 1), (10, 1), (8, 1), (13, 1), (8, 2), (7, 2))
        print(f"{m:<14}" + "".join(f"{v:{w}.{d}f}" for v, (w, d) in zip(out[m].values(), form)) +
              ("   " + " ".join(f"{t} {v:.0f}" for t, v in out[m]["by_town"].items()) if len(docs) > 1 else ""))
    if ours in names:
        rng = np.random.default_rng(0)
        print(f"\n{ours} minus the other map, points of a hundred missions, with the 95 % interval over towns and missions")
        for m in names:
            if m == ours:
                continue
            gap = [np.array([[(q["runs"][ours]["end"] == e) - 1.0 * (q["runs"][m]["end"] == e) for e in ("arrived", "contact", "stopped")]
                             for q in d["missions"]]) for d in docs]
            boot = [np.concatenate([gap[i][rng.integers(0, len(gap[i]), len(gap[i]))] for i in rng.integers(0, len(docs), len(docs))]).mean(0)
                    for _ in range(draws)]
            mean, (lo, hi) = 100 * np.concatenate(gap).mean(0), 100 * np.percentile(boot, [2.5, 97.5], axis=0)
            out[m]["ours_minus"] = {e: [float(v) for v in (mean[k], lo[k], hi[k])] for k, e in enumerate(("arrived", "contact", "stopped"))}
            print(f"{m:<14}" + "   ".join(f"{e} {v[0]:+5.1f} [{v[1]:+5.1f}, {v[2]:+5.1f}]" for e, v in out[m]["ours_minus"].items()))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("town", nargs="?")
    p.add_argument("--methods", default="heights,no_kernel,s_bki,s_bki_tuned,ebs,ebs_tuned,hesfm,true_labels")
    p.add_argument("--ground", choices=list(GROUND), default="paved", help="what the robot may use")
    p.add_argument("--missions", type=int, default=20)
    p.add_argument("--first", type=int, default=0, help="skip the missions before this one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rings", type=int, choices=[64, 32, 16], default=64, help="of the LiDAR, evenly taken from the 64")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--truth", default=os.path.expanduser("~/hesfm_runs/sim/truth"), help="folder of the surveys")
    p.add_argument("--keep", help="also save the maps of every robot and the photos of ours, as <this>_<mission>.npz and ..._photos.npz")
    p.add_argument("--merge", nargs="+", help="result files to put into one table")
    p.add_argument("--out", help="result file, written after every mission. A run that was interrupted goes on from it")
    a = p.parse_args()
    if a.merge:
        result = table([json.load(open(f)) for f in a.merge])
        if a.out:
            json.dump(result, open(a.out, "w"), indent=1)
        return
    from carla_world import Town
    done = []
    if a.out and os.path.exists(a.out):                                                    # the missions of a run that was interrupted
        old = json.load(open(a.out))
        assert all(old[k] == getattr(a, k) for k in ("town", "ground", "seed", "first", "rings")), f"{a.out} is another run"
        done = old["missions"]
        assert not done or list(done[0]["runs"]) == a.methods.split(","), f"{a.out} has other maps"
    town = Town(a.town, a.port, a.seed)
    try:
        truth = ground_of(town, a)
        todo = missions(truth, GROUND[a.ground], a.missions, a.seed)[a.first + len(done):]
        print(f"{a.town}, {a.ground}: {len(todo)} missions, {len(done)} done before", flush=True)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as folder, ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
            senses = Senses(town, folder, 64 // a.rings)
            for number, m in enumerate(todo, a.first + len(done)):
                t = time.time()
                town.sky(SKIES[number % len(SKIES)])
                done.append(drive(senses, truth, GROUND[a.ground], m, a.methods.split(","), a.seed + 1000 * number, pool,
                                  a.keep and f"{a.keep}_{number}.npz"))
                print(f"  mission {number}, {done[-1]['reference']:.0f} m, {time.time() - t:.0f} s, {senses.n} views, {senses.clock}, "
                      f"{town.late} late", flush=True)
                senses.n, senses.clock = 0, Clock()
                if a.out:
                    with open(a.out + ".part", "w") as f:
                        json.dump(dict(town=a.town, ground=a.ground, seed=a.seed, first=a.first, rings=a.rings, missions=done), f)
                    os.replace(a.out + ".part", a.out)
    finally:
        town.close()
    table([dict(missions=done)])


def ground_of(town, a):
    """The survey of a town with its furniture, from the disk if it was made before."""
    from carla_world import mend
    file = os.path.join(a.truth, f"{a.town}_{a.seed}.npz")
    if not os.path.exists(file):
        os.makedirs(a.truth, exist_ok=True)
        np.savez_compressed(file, **town.survey())
    return mend({k: v if v.ndim else float(v) for k, v in np.load(file).items()})


if __name__ == "__main__":
    main()
