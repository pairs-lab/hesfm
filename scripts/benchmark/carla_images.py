#!/usr/bin/env python3
"""Labeled images of simulated towns, from which the network learns what the simulator looks like.

    carla_images.py render Town01 --out ~/hesfm_runs/sim/images             # needs a running simulator, see carla_world.py
    carla_images.py fold Town01 --out ~/hesfm_runs/sim/images               # the images of all other towns, in the folders of KITTI-360
    ../training/train_segformer_evidential.py --dataset kitti360 --data-root ~/hesfm_runs/sim/images/without_Town01 \\
        --init ../../checkpoints/kitti360_urban11_b2/best.pth --out-dir ../../checkpoints/carla_without_Town01 ...

A town is driven with a network that has not seen it. `fold` links the images of the other towns as the training sequences of KITTI-360,
and some of its own as the validation sequences. These choose nothing, they only tell how well the network does there.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from datasets.kitti360_urban import image_path, semantic_label_path                        # noqa: E402
from datasets.kitti360_urban11 import ID2URBAN11, KITTI360_SPLIT                           # noqa: E402

SKIES = ("ClearNoon", "CloudyNoon", "WetNoon", "SoftRainNoon", "ClearSunset", "CloudySunset")
ID = np.zeros(256, np.uint8)                                                               # our class to the id in KITTI-360, 0 is ignored
for source, target in sorted(ID2URBAN11.items(), reverse=True):
    ID[target] = source


def place(town, rng):
    """Where a robot could stand, on a sidewalk or in the middle of a lane, and where it could look."""
    if rng.random() < 0.6:
        at = town.sidewalk()
        x, y, z = at.x, -at.y, at.z
    else:
        x, y, z = town.walks[rng.integers(len(town.walks))]
    return x, y, rng.uniform(0, 2 * np.pi), z


def render(a):
    from carla_world import GROUND, SKY, Town
    os.makedirs(os.path.join(a.out, a.town), exist_ok=True)
    for seed in a.sets:                                                                    # every set has other cars, people and things
        town = Town(a.town, a.port, seed=seed, side=2000.0, folder=os.path.join(a.out, "furniture"))
        try:
            town.open_eyes(a.pairs, truth=True)
            rng, n = np.random.default_rng([seed, *a.town.encode()]), 0
            while n < a.images:
                town.sky(str(rng.choice(SKIES)))
                for k in range(0, a.same_sky, len(town.eyes)):
                    for view in town.look([place(town, rng) for _ in town.eyes], settle=12 if k == 0 else 2):
                        ground = np.isin(view["truth"], GROUND).mean()
                        close = np.linalg.norm(view["xyz"] - view["origin"], axis=1).min(initial=9.0) < 1.0
                        if ground < 0.1 or close or (view["truth"] == SKY).mean() > 0.6 or n == a.images:
                            continue                                                       # it stands in front of a wall
                        file = os.path.join(a.out, a.town, f"{seed}_{n:04d}")
                        cv2.imwrite(file + ".png", view["photo"][..., ::-1])
                        cv2.imwrite(file + "_label.png", ID[view["truth"]])
                        n += 1
                print(f"{a.town}, set {seed}: {n} images", flush=True)
        finally:
            town.close()


def fold(a):
    root, towns = os.path.join(a.out, "without_" + a.town), sorted(t for t in os.listdir(a.out) if t.startswith("Town"))
    labels = {t: sorted(glob.glob(os.path.join(a.out, t, "*_label.png"))) for t in towns}
    parts = dict(train=[f for t in towns if t != a.town for f in labels[t]], val=labels[a.town][::4])
    for part, files in parts.items():
        for k, label in enumerate(files):
            sequence = KITTI360_SPLIT[part][k % len(KITTI360_SPLIT[part])]
            for source, path in ((label.replace("_label", ""), image_path), (label, semantic_label_path)):
                os.makedirs(os.path.dirname(path(root, sequence, k)), exist_ok=True)
                os.symlink(source, path(root, sequence, k))
    print(f"{root}: {len(parts['train'])} images of {', '.join(t for t in towns if t != a.town)}, {len(parts['val'])} of {a.town}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["render", "fold"])
    p.add_argument("town")
    p.add_argument("--out", type=lambda v: os.path.abspath(os.path.expanduser(v)), required=True)
    p.add_argument("--sets", type=int, nargs="+", default=[1, 2])
    p.add_argument("--images", type=int, default=240, help="per set")
    p.add_argument("--same-sky", type=int, default=40, help="images in a row with the same weather")
    p.add_argument("--pairs", type=int, default=4, help="cameras that look at once, more need more memory of the GPU")
    p.add_argument("--port", type=int, default=2000)
    a = p.parse_args()
    {"render": render, "fold": fold}[a.command](a)


if __name__ == "__main__":
    main()
