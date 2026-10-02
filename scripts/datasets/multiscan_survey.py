#!/usr/bin/env python3
"""Find which MultiScan scans contain articulated DOORS, without downloading them.

MultiScan is 273 per-scan zips totalling ~390 GB, and the part annotations we need
to choose scans are 43 KB inside each one. A zip keeps its index at the end, so a
few ranged reads per archive pull just that file: the whole survey costs about
12 MB instead of the dataset.

What we are looking for, and why. The paper's eq:door_state classifies a door as
open or closed. MultiScan is the only dataset found that annotates this: each
articulation carries `state` and, per the docs, parts below a threshold of 0.1 are
closed. A scan is only useful to us if it has a door part with that field, and a
scan set is only useful if it contains BOTH states, since an all-closed set cannot
demonstrate a classifier.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from remote_zip import RemoteFile, read_index, extract   # noqa: E402

REPO = "https://huggingface.co/datasets/3dlg-hcvc/MultiScan/resolve/main/scans"
DOOR_WORDS = ("door",)


def token() -> str:
    p = os.path.expanduser("~/.cache/huggingface/token")
    if not os.path.exists(p):
        raise SystemExit("no HuggingFace token; run huggingface-cli login")
    return open(p).read().strip()


def survey_one(sess, scan: str, tmp: str):
    rf = RemoteFile(f"{REPO}/{scan}.zip", sess)
    mem = [m for m in read_index(rf) if m.name.endswith(".annotations.json")]
    if not mem:
        return dict(scan=scan, error="no annotations.json")
    dst = os.path.join(tmp, f"{scan}.json")
    extract(rf, mem[0], dst)
    d = json.load(open(dst))
    objs, parts = d.get("objects", []), d.get("parts", [])
    by_id = {p["partId"]: p for p in parts}

    doors = [o for o in objs
             if any(w in str(o.get("label", "")).lower() for w in DOOR_WORDS)]
    rec = dict(scan=scan, n_objects=len(objs), n_parts=len(parts),
               n_door_objects=len(doors), door_labels=sorted(
                   {str(o.get("label")) for o in doors}),
               open_parts=0, closed_parts=0, stateful_parts=0, states=[])
    for o in doors:
        for pid in o.get("partIds", []) or []:
            p = by_id.get(pid)
            if not p:
                continue
            for a in p.get("articulations", []) or []:
                if "state" not in a:
                    continue
                st = float(a["state"])
                rec["stateful_parts"] += 1
                rec["states"].append(round(st, 3))
                # the docs' own rule: state below 0.1 counts as closed
                if st < 0.1:
                    rec["closed_parts"] += 1
                else:
                    rec["open_parts"] += 1
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", default=None,
                    help="file listing scan ids; default fetches scans.txt")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="multiscan_doors.json")
    a = ap.parse_args()

    sess = requests.Session()
    sess.headers.update({"Authorization": f"Bearer {token()}"})
    if a.scans:
        scans = [l.strip() for l in open(a.scans) if l.strip()]
    else:
        scans = sess.get(f"{REPO}/scans.txt", timeout=60).text.split()
    if a.limit:
        scans = scans[:a.limit]
    print(f"surveying {len(scans)} scans for articulated doors", flush=True)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, s in enumerate(scans, 1):
            try:
                r = survey_one(sess, s, tmp)
            except Exception as e:
                r = dict(scan=s, error=f"{type(e).__name__}: {e}")
            rows.append(r)
            if r.get("n_door_objects"):
                print(f"  [{i:3d}/{len(scans)}] {s}: {r['n_door_objects']} door obj, "
                      f"{r['open_parts']} open / {r['closed_parts']} closed  "
                      f"{r['door_labels']}", flush=True)
            elif i % 25 == 0:
                print(f"  [{i:3d}/{len(scans)}] ...", flush=True)

    with open(a.out, "w") as fh:
        json.dump(rows, fh, indent=1)
    good = [r for r in rows if r.get("stateful_parts")]
    op = sum(r["open_parts"] for r in good)
    cl = sum(r["closed_parts"] for r in good)
    err = [r for r in rows if r.get("error")]
    print(f"\nscans with a stateful door part: {len(good)} of {len(rows)}")
    print(f"door parts: {op} open, {cl} closed")
    if err:
        print(f"errors on {len(err)} scans, first: {err[0]['error'][:90]}")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
