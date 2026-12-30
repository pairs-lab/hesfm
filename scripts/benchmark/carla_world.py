#!/usr/bin/env python3
"""A town of the CARLA simulator for the driving test: its furniture, the sensors of a robot and the true ground.

    server = start("~/hesfm_runs/sim/carla")          # without a window
    town = Town("Town02", seed=0)                     # parked cars, standing people and street furniture
    view, = town.look([(x, y, yaw, ground)])          # photo, points in the world and the true class of every point
    truth = town.survey()                             # what lies in every column of the part of the town that is used

World     right-handed, x and z as in CARLA and y with the other sign. Yaw counts counterclockwise in radians.
Sensors   the camera of KITTI-360 (focal length 552.55 pixels) with a taller image, and a LiDAR with the 64 rings of an HDL-64E.
          They stand on no vehicle. The simulator waits for every command, so a busy computer changes nothing.
Classes   the 11 classes of KITTI-360. Things that have no class there are HAZARD, ground without a class there is PAVED, and water and
          rails are WATER.
          The lawns of Town01 and Town02 are landscapes, which the LiDAR reports without a tag and the camera as "other".

The simulator is CARLA 0.9.15, and its Python package lies in $PYCARLA (~/hesfm_runs/sim/pycarla).
"""
import ctypes
import json
import os
import queue
import signal
import subprocess
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.append(os.path.expanduser(os.environ.get("PYCARLA", "~/hesfm_runs/sim/pycarla")))
import carla                                                                               # noqa: E402

NAMES = ["road", "sidewalk", "building", "fence", "pole", "sign/light", "vegetation", "terrain", "person", "car", "truck"]
HAZARD, PAVED, SKY, WATER = 11, 12, 13, 14                                                 # known to the simulator, not to the network
#              tag of CARLA: class
CLASS_OF_TAG = {0: 7, 1: 0, 24: 0, 2: 1, 3: 2, 5: 3, 6: 4, 7: 5, 8: 5, 9: 6, 10: 7, 11: SKY, 12: 8, 13: 8, 14: 9, 15: 10, 25: PAVED, 26: PAVED,
                23: WATER, 27: WATER}
CLASS = np.array([CLASS_OF_TAG.get(t, HAZARD) for t in range(256)], np.uint8)
CLASS_IN_IMAGE = np.where(np.arange(256) == 22, 7, CLASS).astype(np.uint8)
GROUND = (0, 1, 7, PAVED)                                                                  # classes of the ground
FREE = (0, 1, PAVED)                                                                       # where the robot may drive

WIDTH, HEIGHT, FOCAL = 1408, 512, 552.55
K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
CAMERA, LIDAR = (0.2, 1.55), (0.0, 1.73)                                                   # forward, above the ground [m]
RINGS, TOP, BOTTOM, REACH = 64, 2.0, -24.8, 80.0                                           # LiDAR: rings, first and last angle [deg], range [m]
STEP = 0.18                                                                                # angle between two points of a ring [deg]
VIEW = 108.0                                                                               # a little wider than the image [deg]
NOISE = 0.02                                                                               # of a range [m]
SIDE, LAYER = 0.2, 0.05                                                                    # of a column and of its layers in a survey [m]
EXPOSURE = -2.8                                                                            # so that the images are as bright as those of KITTI-360


def start(root, port=2000, quality="Epic", log=None):
    """The server as a child process that ends with this program."""
    program = os.path.join(os.path.expanduser(root), "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping")
    return subprocess.Popen([program, "CarlaUE4", "-RenderOffScreen", "-nosound", f"-carla-rpc-port={port}", f"-quality-level={quality}"],
                            stdout=log or subprocess.DEVNULL, stderr=subprocess.STDOUT,
                            preexec_fn=lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM))


def pose(x, y, z, yaw=0.0):
    return carla.Transform(carla.Location(float(x), float(-y), float(z)), carla.Rotation(yaw=float(-np.degrees(yaw))))


class Town:
    def __init__(self, name, port=2000, seed=0, weather="ClearNoon", side=210.0, cars=0.25, people=0.07, things=0.10,
                 folder="~/hesfm_runs/sim/truth"):
        """Cars per parking place, and people and things per two meters of lane with a sidewalk, in the square of `side` meters that has
        the longest sidewalks."""
        self.client = carla.Client("localhost", port)
        self.client.set_timeout(180.0)
        self.world = self.client.get_world()                                               # loading it again would fill the GPU for a while
        others = [x for kind in ("vehicle.*", "walker.*", "static.prop.*", "sensor.*") for x in self.world.get_actors().filter(kind)]
        if not self.world.get_map().name.endswith(name) or others:
            self.world = self.client.load_world(name)
        settings = self.world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = True, 0.1
        self.world.apply_settings(settings)
        self.world.get_spectator().set_transform(carla.Transform(carla.Location(z=2000.0), carla.Rotation(pitch=89.0)))   # nobody watches
        self.sky(weather)
        self.name, self.map, self.lib = name, self.world.get_map(), self.world.get_blueprint_library()
        self.actors, self.eyes, self.late, self.glows = [], [], 0, []                      # late: steps that missed a command
        walks = np.array([[p.x, -p.y, p.z] for p in (w.transform.location for w in self.map.generate_waypoints(2.0) if beside(w))])
        at = walks[:, :2]
        low, last = at.min(0), np.maximum(at.max(0) - side, at.min(0))
        inside = lambda c: np.all((at >= c) & (at < np.add(c, side)), 1)                    # noqa: E731
        corner = max(((x, y) for x in np.arange(low[0], last[0] + 1, 20) for y in np.arange(low[1], last[1] + 1, 20)), key=lambda c: inside(c).sum())
        self.walks = walks[inside(corner)]                                                 # lanes with a sidewalk
        self.part = (*np.floor(self.walks.min(0)[:2] - 20), *np.ceil(self.walks.max(0)[:2] + 20))                    # x0, y0, x1, y1
        self.furnish(os.path.join(os.path.expanduser(folder), f"{name}_{seed}.json"), seed, cars, people, things)

    def sky(self, weather):
        sky = getattr(carla.WeatherParameters, weather)
        sky.wind_intensity = 0.0                                                           # leaves stand still
        self.world.set_weather(sky)

    # ---------------------------------------------------------------- what stands in the streets
    def furnish(self, file, seed, cars, people, things):
        """Cars at the curb, and people and street furniture on the sidewalks. All of them stand still, and a town keeps them in a file."""
        if not os.path.exists(file):
            os.makedirs(os.path.dirname(file), exist_ok=True)
            count = [int(round(n * len(self.walks))) for n in (people, things)]
            json.dump(self.shop(np.random.default_rng(seed), cars, *count), open(file, "w"), indent=0)
        for entry in json.load(open(file)):
            self.actors.append(self.put(*entry))
        self.world.tick()

    def put(self, model, x, y, z, yaw):
        """A thing that stands still, or None if there is no space. It comes from above, because the simulator refuses to spawn on the ground."""
        actor = self.world.try_spawn_actor(self.lib.find(model), pose(x, y, z + 0.5, yaw))
        if actor is not None:
            actor.set_simulate_physics(False)
            actor.set_transform(pose(x, y, z, yaw))
        return actor

    def shop(self, rng, cars, people, things):
        """Finds a free place for everything."""
        wanted = []
        models = sorted(b.id for b in self.lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4)
        for w in self.map.generate_waypoints(9.0):
            right = w.get_right_lane()
            curb = right is None or right.lane_type != carla.LaneType.Driving
            at = w.transform.location + w.transform.get_right_vector() * (w.lane_width / 2 - 1.0)
            if w.is_junction or w.lane_type != carla.LaneType.Driving or not curb or not beside(w) or not self.within(at) or rng.random() > cars:
                continue
            wanted.append((str(rng.choice(models)), at.x, -at.y, at.z, -np.radians(w.transform.rotation.yaw)))
        kinds = ("trashcan", "bench", "bin", "streetbarrier", "constructioncone", "barrel", "plantpot", "box", "garbage", "warning",
                 "trafficwarning", "shoppingcart", "vendingmachine", "kiosk", "table", "swing", "creasedbox", "container")
        props = sorted(b.id for b in self.lib.filter("static.prop.*") if b.id.split(".")[-1].startswith(kinds))
        walkers = sorted(b.id for b in self.lib.filter("walker.pedestrian.*"))
        for models, n, up in ((walkers, people, 0.9), (props, things, 0.0)):
            for _ in range(n):
                at = self.sidewalk()
                wanted.append((str(rng.choice(models)), at.x, -at.y, at.z + up, float(rng.uniform(0, 2 * np.pi))))
        placed = []
        for model, *where in wanted:
            entry = [model] + [round(float(v), 3) for v in where]
            placed.append((self.put(*entry), entry))
        self.world.tick()
        placed = [(a, entry) for a, entry in placed if a is not None]
        self.client.apply_batch_sync([carla.command.DestroyActor(a) for a, _ in placed], True)
        self.world.tick()
        return [entry for _, entry in placed]

    def within(self, at):
        return self.part[0] <= at.x < self.part[2] and self.part[1] <= -at.y < self.part[3]

    def sidewalk(self):
        """A random place where people walk."""
        while True:
            at = self.world.get_random_location_from_navigation()
            if at is not None and self.within(at):
                return at

    # ---------------------------------------------------------------- the sensors of the robot
    def sensor(self, kind, **options):
        b = self.lib.find(kind)
        for k, v in options.items():
            b.set_attribute(k, str(v))
        s, data = self.world.spawn_actor(b, pose(0, 0, 500)), queue.Queue()
        s.listen(data.put)
        self.actors.append(s)
        return s, data

    def open_eyes(self, pairs=4, truth=False):
        """Pairs of a camera and a LiDAR. Four views in one step of the simulator take half the time of four steps."""
        view = dict(image_size_x=WIDTH, image_size_y=HEIGHT, fov=2 * np.degrees(np.arctan(WIDTH / 2 / FOCAL)))
        sharp = dict(motion_blur_intensity=0, lens_k=0, lens_kcube=0, exposure_speed_up=50, exposure_speed_down=50,
                     exposure_min_bright=-10, exposure_max_bright=20, exposure_compensation=EXPOSURE)
        rate = int(round(RINGS * VIEW / STEP)) * 10
        for _ in range(pairs):
            self.eyes.append(dict(photo=self.sensor("sensor.camera.rgb", **view, **sharp),
                                  lidar=self.sensor("sensor.lidar.ray_cast_semantic", channels=RINGS, range=REACH, points_per_second=rate,
                                                    rotation_frequency=10, upper_fov=TOP, lower_fov=BOTTOM, horizontal_fov=VIEW)))
            if truth:
                self.eyes[-1]["truth"] = self.sensor("sensor.camera.semantic_segmentation", **view)

    def tick(self, sensors):
        """One step of the world, and what every sensor saw in it."""
        frame, out = self.world.tick(), {}
        for name, (_, data) in sensors.items():
            while True:
                seen = data.get(timeout=60.0)
                if seen.frame == frame:
                    break
            out[name] = seen
        return out

    def move(self, sensors, where):
        """The sensors at their new places. The simulator confirms the command before its next step, and every reading has to prove the
        pose from which it was taken."""
        self.client.apply_batch_sync([carla.command.ApplyTransform(sensor.id, where[name]) for name, (sensor, _) in sensors.items()], False)
        for _ in range(50):
            seen = self.tick(sensors)
            if all(apart(seen[name].transform, where[name]) < 1e-3 for name in sensors):
                return seen
            self.late += 1
        raise RuntimeError("the sensors do not move")

    def look(self, places, seeds=None, settle=1):
        """What a robot sees from each place (x, y, yaw, height of the ground): photo, its points in the world with their pixel, their
        true class and the origin of the rays. The exposure and the smoothing of edges need some steps after a jump, and new textures
        need time."""
        if not self.eyes:
            self.open_eyes()
        views, seeds = [], seeds or [None] * len(places)
        for first in range(0, len(places), len(self.eyes)):
            some = places[first:first + len(self.eyes)]
            sensors, where = {}, {}
            for k, pair in enumerate(self.eyes):
                x, y, yaw, ground = some[min(k, len(some) - 1)]                            # it costs more to switch a pair off
                for name, sensor in pair.items():
                    ahead, up = LIDAR if name == "lidar" else CAMERA
                    sensors[name, k] = sensor
                    where[name, k] = pose(x + np.cos(yaw) * ahead, y + np.sin(yaw) * ahead, ground + up, yaw)
            seen = self.move(sensors, where)
            for _ in range(settle - 1):
                time.sleep(0.2 if settle > 5 else 0)
                seen = self.tick(sensors)
            views += [view(*place, {name: seen[name, k] for name in self.eyes[k]}, seed) for k, (place, seed) in
                      enumerate(zip(some, seeds[first:]))]
            settle = 1
        self.glows = (self.glows + [glows(v["photo"]) for v in views])[-8:]
        if sum(self.glows) > 2:
            raise RuntimeError("the reflections of the simulator are broken, start it again")
        return views

    # ---------------------------------------------------------------- the true ground
    def streets(self):
        """Places in the middle of all lanes on the ground, x, y and height."""
        lanes = np.array([[p.x, -p.y, p.z] for p in (w.transform.location for w in self.map.generate_waypoints(2.0)) if self.within(p)])
        return lanes[~bridges(lanes)]

    def survey(self, every=4.0, near=14.0, eyes=4):
        """The columns of the town from LiDAR sweeps in all directions. They start at every four meters where a street is near, and they
        go on wherever a robot could touch a column that no ray has hit. The town keeps all hits, so that columns() can run again."""
        x0, y0, x1, y1 = self.part
        sweep = {k: self.sensor("sensor.lidar.ray_cast_semantic", channels=96, range=30, points_per_second=96 * 900 * 10,
                                rotation_frequency=10, upper_fov=25, lower_fov=-90, horizontal_fov=360) for k in range(eyes)}
        shape = int(round((y1 - y0) / SIDE)), int(round((x1 - x0) / SIDE))
        at = np.stack(np.meshgrid(np.arange(x0 + every / 2, x1, every), np.arange(y0 + every / 2, y1, every)), -1).reshape(-1, 2)
        streets = self.streets()
        away, street = cKDTree(streets[:, :2]).query(at)
        places, done, hits = np.c_[at, streets[street, 2]][away < near], np.zeros((0, 3)), np.zeros(0, np.int64)
        middle = np.stack(np.meshgrid(x0 + (np.arange(shape[1]) + 0.5) * SIDE, y0 + (np.arange(shape[0]) + 0.5) * SIDE), -1)
        walks = self.walks[cKDTree(streets).query(self.walks)[0] < 0.1]
        level = walks[cKDTree(walks[:, :2]).query(middle)[1], 2]
        while len(places):
            found = [hits]
            for first in range(0, len(places), eyes):
                some = places[first:first + eyes]
                seen = self.move(sweep, {k: pose(x, y, z + 1.5) for k, (x, y, z) in enumerate(some[np.minimum(np.arange(eyes), len(some) - 1)])})
                for k, (x, y, z) in enumerate(some):
                    xyz, tag = points(seen[k])
                    i, j = np.floor((xyz[:, 1] + y - y0) / SIDE).astype(int), np.floor((xyz[:, 0] + x - x0) / SIDE).astype(int)
                    layer = np.floor((xyz[:, 2] + z + 1.5 + 100) / LAYER).astype(int)
                    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1]) & (layer >= 0) & (layer < 1 << 14)
                    found.append(np.unique((((i[ok] * shape[1] + j[ok]).astype(np.int64) << 14 | layer[ok]) << 4) | CLASS[tag[ok]]))
                if len(found) > 64:
                    found = [np.unique(np.concatenate(found))]
            hits, done = np.unique(np.concatenate(found)), np.r_[done, places]
            truth = dict(columns(hits, shape, level), x0=x0, y0=y0)
            places = gaps(truth, streets, done)
        for eye, _ in sweep.values():
            eye.stop()
            eye.destroy()
        self.actors = self.actors[:-eyes]
        self.raw = dict(hits=hits, level=level, streets=streets)
        return dict(truth, reached=reach(mend(truth), streets))

    def close(self):
        for a in self.actors:
            if isinstance(a, carla.Sensor):
                a.stop()
        self.client.apply_batch_sync([carla.command.DestroyActor(a) for a in self.actors], True)
        settings = self.world.get_settings()
        settings.synchronous_mode, settings.fixed_delta_seconds = False, None
        self.world.apply_settings(settings)


def beside(lane):
    """Is there a sidewalk next to this lane or to its neighbors?"""
    for side in ("get_right_lane", "get_left_lane"):
        at = lane
        for _ in range(6):
            at = getattr(at, side)()
            if at is None:
                break
            if at.lane_type == carla.LaneType.Sidewalk:
                return True
    return False


def view(x, y, yaw, ground, seen, seed=None):
    """The readings of one pair, with the noise of the ranges if there is a seed. The rings count from the top."""
    c, s = np.cos(yaw), np.sin(yaw)
    xyz, tag = points(seen["lidar"])
    ring = np.rint((TOP - np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))) / (TOP - BOTTOM) * (RINGS - 1)).astype(int)
    if seed is not None:
        r = np.linalg.norm(xyz, axis=1, keepdims=True)
        xyz = xyz * (1 + np.random.default_rng(seed).normal(0, NOISE, r.shape) / r)
    cam = np.stack([-xyz[:, 1], CAMERA[1] - LIDAR[1] - xyz[:, 2], xyz[:, 0] + LIDAR[0] - CAMERA[0]], 1)       # right, down, ahead
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = (K[i, i] * cam[:, i] / cam[:, 2] + K[i, 2] for i in (0, 1))
        ok = (cam[:, 2] > 0.5) & (u > -0.5) & (u < WIDTH - 0.5) & (v > -0.5) & (v < HEIGHT - 0.5)
    xyz, tag, u, v = xyz[ok], tag[ok], np.rint(u[ok]).astype(int), np.rint(v[ok]).astype(int)
    origin = np.array([x + c * LIDAR[0], y + s * LIDAR[0], ground + LIDAR[1]])
    out = dict(photo=image(seen["photo"])[..., ::-1].copy(), xyz=xyz @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) + origin,
               label=CLASS[tag], ring=ring[ok], u=u, v=v, origin=origin)
    if "truth" in seen:
        out["truth"] = CLASS_IN_IMAGE[image(seen["truth"])[..., 2]]
    return out


def glows(photo):
    """Is there pure green and blue light on the edges? The simulator can lose its reflections, and they stay broken until it starts again.
    Of 2187 good images none has 0.2 % of such pixels, and 211 of 213 broken ones have more."""
    r, g, b = np.moveaxis(photo.astype(int), -1, 0)
    return ((g > 200) & (r < 100) & (b < 150) | (b > 200) & (r < 60) & (g < 100)).mean() > 0.002


def bridges(lanes, near=4.0, storey=3.0):
    """Which lanes are on a bridge? One that passes more than a storey above another lane, and all that goes on from it. A bridge that comes
    down to the streets below it is not found."""
    pairs = cKDTree(lanes[:, :2]).query_pairs(near, output_type="ndarray")
    rise = lanes[pairs[:, 1], 2] - lanes[pairs[:, 0], 2]
    link = pairs[np.abs(rise) < 0.5]
    part = connected_components(coo_matrix((np.ones(len(link)), link.T), (len(lanes),) * 2), directed=False)[1]
    upper, lower = (part[np.r_[pairs[rise > storey, a], pairs[rise < -storey, 1 - a]]] for a in (1, 0))
    return np.isin(part, np.setdiff1d(upper, lower))


def foot(at, layer, flat, level):
    """The lowest layer of every column, or the layer of the ground that is closest to the level of the street, if it is within a meter."""
    top = np.full(level.size, 1 << 14)
    np.minimum.at(top, at, layer)
    off = np.abs(layer - level[at])
    near = np.flatnonzero(flat & (off <= 1 / LAYER))
    near = near[np.argsort(-off[near], kind="stable")]                                     # the closest one comes last and stays
    top[at[near]] = layer[near]
    return top


def leaks(at, layer, flat, level, shape):
    """Rays slip through seams between the meshes and under their open edges, and hit something below the town. These hits lie more than half
    a meter below the ground around them."""
    top = foot(at, layer, flat, level)
    ground = np.zeros(level.size, bool)
    ground[at[flat & (layer == top[at])]] = True
    i = ndimage.distance_transform_edt(~ground.reshape(shape), return_distances=False, return_indices=True)
    return layer < ndimage.median_filter(top.reshape(shape)[tuple(i)], 5).ravel()[at] - 0.5 / LAYER


def columns(hits, shape, level=0.0, tall=1.8, step=0.15, low=0.3, space=0.2):
    """What lies in every column, from the layers in which rays have hit a class. `level` is the height of the closest street that has a
    sidewalk.

    ground  its height [m], NaN where nothing was hit. It is the highest layer of a class of the ground within half a meter above the foot
            of the column, because roads go on below some sidewalks
    kind    class of the ground, the most frequent one within `step` of its height. A thing that is less than `step` higher than the ground
            next to it, like the doorstep of a house, is PAVED, but water is not. It is 255 where nothing was hit, or only something above
            a robot, such as the crown of a tree
    block   the robot hits something. A thing that is no ground stands in the column between `step` and `tall` above the ground, or the
            ground rises 0.3 m or more above the ground next to it, like a stair or the low wall of a pier. Twigs give way, so vegetation
            counts only where it reaches down to `low`
    hangs   twigs hang there, or something ends less than `space` above the robot. It hits nothing, but its map may close the place
    """
    at, layer, kind = hits >> 18, (hits >> 4) & ((1 << 14) - 1), hits & 15
    level, flat = np.broadcast_to((np.asarray(level) + 100) / LAYER, shape).ravel(), np.isin(kind, GROUND)
    ok = ~leaks(at, layer, flat, level, shape)
    at, layer, kind, flat = at[ok], layer[ok], kind[ok], flat[ok]
    top = foot(at, layer, flat, level)
    seen = top < 1 << 14
    on = flat & (layer < top[at] + 0.5 / LAYER)
    np.maximum.at(top, at[on], layer[on])
    bare, close, count = np.zeros(len(top), bool), np.abs(layer - top[at]) * LAYER < step, np.zeros((len(top), 16), int)
    bare[at[flat & (layer == top[at])]] = True                                             # columns in which a ray has hit the ground
    np.add.at(count, (at[close], kind[close]), 1)
    floor = ndimage.maximum_filter(np.where(bare, top, -1).reshape(shape), int(2 / SIDE) + 1)                        # the highest within a meter
    floor = floor[tuple(ndimage.distance_transform_edt(floor < 0, return_distances=False, return_indices=True))].ravel()
    base = np.where(bare, top, np.minimum(top, floor))                                     # things stand on it, also where only they were hit
    above, rises = (layer - base[at]) * LAYER, layer - ndimage.minimum_filter(base.reshape(shape), 3).ravel()[at]
    block = np.zeros(len(top), bool)
    block[at[flat & (rises > 0.3 / LAYER) & (rises < tall / LAYER)]] = True
    thing = (above >= step) & (above < tall + space) & ~flat
    block[at[thing & (above < tall) & ((kind != NAMES.index("vegetation")) | (above < low))]] = True
    hangs = np.zeros(len(top), bool)
    hangs[at[thing]] = True
    lies, kind = (top - floor) * LAYER < step, np.where(seen, count.argmax(1), 255).astype(np.uint8)
    kind[~lies & ~block] = 255
    kind[~np.isin(kind, (*GROUND, WATER, 255)) & ~block] = PAVED
    out = dict(ground=np.where(kind < 255, top * LAYER - 100, np.nan), block=block, hangs=hangs & ~block, kind=kind)
    return {k: v.reshape(shape) for k, v in out.items()}


def reach(truth, streets, body=0.4):
    """Places that a robot can reach from a street."""
    closed = truth["block"] | ~np.isin(truth["kind"], FREE) & (truth["kind"] < 255)
    label, _ = ndimage.label(~ndimage.binary_dilation(closed, disc(body)) & (truth["kind"] < 255))
    i, j = np.floor((streets[:, 1] - truth["y0"]) / SIDE).astype(int), np.floor((streets[:, 0] - truth["x0"]) / SIDE).astype(int)
    ok = (i >= 0) & (i < label.shape[0]) & (j >= 0) & (j < label.shape[1])
    return np.isin(label, np.setdiff1d(label[i[ok], j[ok]], 0))


def gaps(truth, streets, done, body=0.4, apart=2.0):
    """Places that a robot can reach and where it touches a column that no ray has hit, about two meters apart. A place next to an
    earlier sweep cannot see more."""
    whole = mend(truth)
    i, j = np.nonzero(reach(whole, streets, body) & ndimage.binary_dilation(whole["kind"] == 255, disc(body)))
    place = np.stack([truth["x0"] + (j + 0.5) * SIDE, truth["y0"] + (i + 0.5) * SIDE], 1)
    new = np.flatnonzero(cKDTree(done[:, :2]).query(place)[0] > 1.0)
    new = new[np.unique(np.floor(place[new] / apart), axis=0, return_index=True)[1]]
    height = [np.nanmedian(truth["ground"][max(a - 7, 0):a + 8, max(b - 7, 0):b + 8]) for a, b in zip(i[new], j[new])]
    return np.c_[place[new], height].reshape(-1, 3)


def disc(radius):
    r = int(round(radius / SIDE))
    return np.hypot(*np.ogrid[-r:r + 1, -r:r + 1]) <= r


def mend(truth, near=2):
    """Columns that no ray has hit get what the nearest seen one holds, if it is at most two columns away."""
    away, (i, j) = ndimage.distance_transform_edt(truth["kind"] == 255, return_indices=True)
    small = away <= near
    out = {k: np.where(small, truth[k][i, j], truth[k]) for k in ("ground", "kind", "block")}
    return dict(truth, **out, hangs=(truth["hangs"] | small & truth["hangs"][i, j]) & ~out["block"])


def apart(a, b):
    """Difference of two poses, meters plus radians."""
    turn = max(abs((p - q + 180) % 360 - 180) for p, q in ((a.rotation.yaw, b.rotation.yaw), (a.rotation.pitch, b.rotation.pitch)))
    return a.location.distance(b.location) + np.radians(turn)


def image(seen):
    return np.frombuffer(seen.raw_data, np.uint8).reshape(seen.height, seen.width, 4)[..., :3]


def points(seen):
    """Points around the LiDAR, x ahead and y to the left, and the tag of what they hit."""
    p = np.frombuffer(seen.raw_data, np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("thing", "<u4"), ("tag", "<u4")]))
    return np.stack([p["x"], -p["y"], p["z"]], 1).astype(float), p["tag"]
