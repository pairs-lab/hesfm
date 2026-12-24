#!/usr/bin/env python3
"""
Seeded random furnished worlds for the HELIX benchmark: multi-room buildings built by
gazebo_model_levels.py from a level spec that this script draws from a seed.

Four families (the layouts of gazebo_levels.layout):
    corridor  3-6 rooms on both sides of a straight corridor, one door each
    ring      6-8 rooms around a loop corridor (north, south, east rows), neighbours in a row open
              into each other, a dead end off the west side, shelves narrowing the corridor
    wing      the corridor layout with 14-18 rooms (about 45-60 m long)
    block     the ring layout with 14-18 rooms (about 40 x 30 m)
Drawn per world: the room types (corridor and ring: one room per type, 8 types; wing and block: a
type may repeat, its rooms are named type, type.2, type.3), their sizes, the corridor width
(1.5-2.2 m), the door width (1.0-1.2 m), at most one dim and one textureless room, the dead end.

The same seed always gives the same spec (numpy default_rng). A world passes its check when every
room is reachable for the UAV and the check route keeps >= 0.45 m from every obstacle; the
protocol replaces a failing seed by the next one before any run.

usage: gazebo_world_gen.py --family ring --seeds 2001 2002 --assets <model folders> \\
           --textures <texture folders> --base-world <world> --out <dir> [--spec-only]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TYPES = ("office", "living", "bedroom", "kitchen", "library", "meeting", "gym", "storage")
# room size ranges [m] (x, y), around the furnished levels of gazebo_model_levels.LEVELS
SIZE = {"office": ((5.0, 7.0), (5.0, 7.0)), "living": ((5.5, 7.5), (5.0, 6.8)),
        "bedroom": ((4.4, 6.0), (4.6, 6.2)), "kitchen": ((4.4, 5.6), (4.6, 5.6)),
        "library": ((4.4, 6.4), (5.0, 6.6)), "meeting": ((5.0, 6.4), (5.0, 6.4)),
        "gym": ((5.0, 6.0), (5.0, 6.0)), "storage": ((5.0, 6.0), (5.0, 7.0))}
CLEARANCE = 0.45            # [m] the route clearance the check needs (gazebo_levels.PATH_CLEARANCE)


def r1(x: float) -> float:
    return float(round(x, 1))


def pictures(rng: np.random.Generator, n: int) -> List[str]:
    """normal for all, then at most one dim and one textureless room (each with probability 1/2)"""
    pic = ["normal"] * n
    order = list(rng.permutation(n))
    if rng.random() < 0.5:
        pic[order.pop()] = "dim"
    if rng.random() < 0.5:
        pic[order.pop()] = "textureless"
    return pic


def repeated_types(rng: np.random.Generator, n: int) -> List[str]:
    """n room names: every type once in random order, then again, so that no type is rare"""
    names: List[str] = []
    k = 1
    while len(names) < n:
        names += [str(t) + (f".{k}" if k > 1 else "") for t in rng.permutation(TYPES)]
        k += 1
    return names[:n]


def sample_large_spec(seed: int, family: str) -> dict:
    """the spec of one large world (families wing and block)"""
    rng = np.random.default_rng([seed, 1])
    corridor = float(round(rng.uniform(1.8, 2.4), 2))
    door = float(round(rng.uniform(1.0, 1.2), 2))
    n = int(rng.integers(14, 19))
    names = repeated_types(rng, n)
    sizes = {t: (r1(rng.uniform(*SIZE[t.split(".")[0]][0])), r1(rng.uniform(*SIZE[t.split(".")[0]][1]))) for t in names}
    pic = pictures(rng, n)
    if family == "wing":
        north = n // 2
        rooms = [(t, "south" if i < north else "north", p) for i, (t, p) in enumerate(zip(names, pic))]
        return {"layout": "corridor", "corridor": corridor, "door": door, "rooms": rooms, "sizes": sizes,
                "seed": seed, "family": family}
    east = int(rng.integers(3, 5))
    rest = n - east
    north = (rest + int(rng.integers(0, 2))) // 2
    rows = {"north": list(zip(names[:north], pic[:north])),
            "south": list(zip(names[north:rest], pic[north:rest])),
            "east": list(zip(names[rest:], pic[rest:]))}
    return {"layout": "ring", "corridor": corridor, "door": door,
            "dead_end": (r1(rng.uniform(2.0, 4.5)), r1(rng.uniform(1.2, 1.6))), "shelf": (2.0, 0.64),
            **rows, "sizes": sizes, "seed": seed, "family": family}


def sample_spec(seed: int, family: str) -> dict:
    """the level spec of one world (the format of gazebo_model_levels.LEVELS)"""
    if family in ("wing", "block"):
        return sample_large_spec(seed, family)
    rng = np.random.default_rng(seed)
    corridor = float(round(rng.uniform(1.5, 2.2), 2))
    door = float(round(rng.uniform(1.0, 1.2), 2))
    if family == "corridor":
        n = int(rng.integers(3, 7))
    elif family == "ring":
        n = int(rng.integers(6, 9))
    else:
        raise ValueError(f"unknown family {family}")
    types = [str(t) for t in rng.choice(TYPES, n, replace=False)]
    sizes = {t: (r1(rng.uniform(*SIZE[t][0])), r1(rng.uniform(*SIZE[t][1]))) for t in types}
    pic = pictures(rng, n)
    if family == "corridor":
        north = int(rng.integers((n + 1) // 2, n)) if n > 3 else 2      # rooms north of the corridor
        rooms = [(t, "south" if i < north else "north", p) for i, (t, p) in enumerate(zip(types, pic))]
        return {"layout": "corridor", "corridor": corridor, "door": door, "rooms": rooms, "sizes": sizes,
                "seed": seed, "family": family}
    east = int(rng.integers(1, 3))
    rest = n - east
    north = (rest + int(rng.integers(0, 2))) // 2
    rows = {"north": list(zip(types[:north], pic[:north])),
            "south": list(zip(types[north:rest], pic[north:rest])),
            "east": list(zip(types[rest:], pic[rest:]))}
    return {"layout": "ring", "corridor": corridor, "door": door,
            "dead_end": (r1(rng.uniform(2.0, 4.5)), r1(rng.uniform(1.2, 1.6))), "shelf": (2.0, 0.64),
            **rows, "sizes": sizes, "seed": seed, "family": family}


def check(lv: dict) -> List[str]:
    """reasons a built world fails the protocol check (empty: it passes)"""
    s = lv["spec"]["stats"]
    why = []
    if s["route_min_clearance_m"] < CLEARANCE:
        why.append(f"route clearance {s['route_min_clearance_m']} m < {CLEARANCE} m")
    for r in lv["spec"]["rooms"]:
        if r["reachable_m2"] <= 0.0:
            why.append(f"room {r['room']} not reachable")
    return why


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=("corridor", "ring", "wing", "block"), required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--assets", nargs="+", default=[])
    ap.add_argument("--textures", nargs="+", default=[])
    ap.add_argument("--base-world", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec-only", action="store_true", help="write the specs, build nothing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    specs: Dict[str, dict] = {f"{args.family}_{s}": sample_spec(s, args.family) for s in args.seeds}
    for name, spec in specs.items():
        with open(os.path.join(args.out, name + "_spec.json"), "w") as f:
            json.dump(spec, f, indent=1)
    if args.spec_only:
        for name, spec in specs.items():
            print(name, json.dumps({k: v for k, v in spec.items() if k != "sizes"}))
        return
    if not (args.assets and args.textures and args.base_world):
        raise SystemExit("--assets, --textures and --base-world are needed to build")
    import gazebo_assets as ga
    import gazebo_model_levels as gml
    cat = ga.catalogue(args.assets)
    bargs = argparse.Namespace(assets=args.assets, textures=args.textures, out=args.out,
                               base_world=args.base_world, no_models=False, level=None)
    report = {}
    for name, spec in specs.items():
        gml.LEVELS[name] = {k: v for k, v in spec.items() if k not in ("seed", "family")}
        lv = gml.build(name, bargs, cat)
        why = check(lv)
        s = lv["spec"]["stats"]
        report[name] = {"seed": spec["seed"], "family": spec["family"], "rooms": len(lv["spec"]["rooms"]),
                        "doors": len(lv["doors"]), "extent_m": s["extent_m"], "navigable_m2": s["navigable_m2"],
                        "route_min_clearance_m": s["route_min_clearance_m"], "check": "pass" if not why else why}
        print(f"{name}: {s['extent_m'][0]} x {s['extent_m'][1]} m, navigable {s['navigable_m2']} m2, "
              f"{len(lv['spec']['rooms'])} rooms, {len(lv['doors'])} doors, check {report[name]['check']}", flush=True)
    with open(os.path.join(args.out, f"check_{args.family}_{args.seeds[0]}-{args.seeds[-1]}.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
