#!/usr/bin/env python3
"""Selectively extract the parts of the STONE archive we actually need.

STONE ships as one ~322 GiB zip. Extracting all of it costs ~645 GiB of peak disk
(archive plus contents) and most of that is the six 1920x1200 camera streams,
which the voxel-traversability benchmark does not use. This pulls only the parts
that do.

    gts/<scene>/<token>/labels.npz   the voxel traversability ground truth
    v1.0-trainval/*.json             nuScenes metadata: sample, ego_pose, calib
    samples/LIDAR_TOP/*              the 128-channel sweeps

Python's zipfile is used rather than `unzip` because it is reliably ZIP64-aware,
which a 322 GiB archive with 458k members requires.

    stone_extract.py --zip STONE.zip --list          what is inside, by prefix
    stone_extract.py --zip STONE.zip --out DIR       extract the needed parts
    stone_extract.py --zip STONE.zip --out DIR --with-lidar-scenes 3
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from collections import defaultdict

# Everything except the camera streams. LIDAR_TOP is handled separately because
# it is the one large piece we may want only a few scenes of.
WANT = ("gts/", "v1.0-trainval/", "maps/")
LIDAR = "samples/LIDAR_TOP/"
SKIP = re.compile(r"samples/CAM_|sweeps/CAM_")


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:,.1f} {u}"
        n /= 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--with-lidar-scenes", type=int, default=0,
                    help="also extract LIDAR_TOP for this many scenes (0 = none, "
                         "-1 = all). LiDAR is the large part we keep optional.")
    a = ap.parse_args()

    if not os.path.exists(a.zip):
        print(f"no such file: {a.zip}", file=sys.stderr)
        return 2
    print(f"opening {a.zip} ({human(os.path.getsize(a.zip))}) ...", flush=True)
    zf = zipfile.ZipFile(a.zip)
    info = zf.infolist()
    print(f"{len(info):,} members")

    by = defaultdict(lambda: [0, 0])          # prefix -> [count, bytes]
    for i in info:
        parts = i.filename.split("/")
        key = "/".join(parts[1:3]) if len(parts) > 2 else "/".join(parts[:2])
        by[key][0] += 1
        by[key][1] += i.file_size
    print(f"\n{'prefix':44s} {'files':>9s} {'size':>12s}")
    for k, (n, b) in sorted(by.items(), key=lambda t: -t[1][1])[:25]:
        print(f"  {k:42s} {n:9,d} {human(b):>12s}")

    def wanted(name: str) -> bool:
        if SKIP.search(name):
            return False
        return any(w in name for w in WANT)

    sel = [i for i in info if wanted(i.filename)]
    lid = [i for i in info if LIDAR in i.filename]
    if a.with_lidar_scenes > 0:
        scenes = sorted({os.path.basename(i.filename).split("__")[0] for i in lid})
        keep = set(scenes[:a.with_lidar_scenes])
        lid = [i for i in lid
               if os.path.basename(i.filename).split("__")[0] in keep]
    elif a.with_lidar_scenes == 0:
        lid = []
    sel += lid

    tot = sum(i.file_size for i in sel)
    print(f"\nselected {len(sel):,} of {len(info):,} members, {human(tot)} uncompressed")
    print(f"  (skipping the camera streams, which are "
          f"{human(sum(i.file_size for i in info if SKIP.search(i.filename)))})")

    if a.list or not a.out:
        print("\nnothing extracted (--list, or no --out given)")
        return 0

    os.makedirs(a.out, exist_ok=True)
    done = 0
    for n, i in enumerate(sel, 1):
        zf.extract(i, a.out)
        done += i.file_size
        if n % 2000 == 0 or n == len(sel):
            print(f"  {n:,}/{len(sel):,}  {human(done)}", flush=True)
    print(f"\nwrote {human(done)} into {a.out}")
    print("The archive can be deleted once this is verified, reclaiming its size.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
