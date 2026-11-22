#!/usr/bin/env python3
"""
Evidence pool of the real segmentation network for the HELIX teleport simulator (semantic model "pool").

From multi-look evidence banks of real ScanNet scans (helix_sim_bank.py, version 2) and the scans' ground-truth
vertex labels, collect the network's looks at vertices of each ground-truth sun37 class, by range bin of the look
([0, 1), [1, 2), [2, inf) m). Every scan gives at most --per-scan looks per (class, range bin), then every
(class, range bin) keeps at most --per-bin of them, drawn with numpy default_rng(--seed). The simulator then gives
a rendered pixel of class c, seen from range r, the network output of one stored look of (c, bin(r)): what the
network did on real objects of that class, at that range.

Pool file (little-endian): bytes 0-3 "HXNP"; uint32 version 1; uint32 C = 37; uint32 R = 3; uint32 T = 4; then for
each class c = 0..C-1 and range bin r = 0..R-1: uint32 n; uint8 cls[n*T] (the T strongest classes, descending
alpha); float32 alpha[n*T]; float32 resid[n] (sum of alpha over the other C - T classes). A JSON sidecar <pool>.json
holds the counts, the top-1 accuracy per class and bin, the sources and the bank checkpoint.

usage: helix_sim_noise_pool.py --bank-dir <dir of <scan>.bank> --data-root <ScanNet>/scans --out <file.pool>
           [--scans scene0019_00 ...] [--per-scan 2000] [--per-bin 20000] [--seed 20261122]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import struct

import numpy as np

C, T = 37, 4
RANGE_EDGES_MM = (1000, 2000)          # bins [0, 1), [1, 2), [2, inf) m
R = len(RANGE_EDGES_MM) + 1
PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2", "int": "<i4", "uint": "<u4",
             "float": "<f4", "double": "<f8", "int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2",
             "int32": "<i4", "uint32": "<u4", "float32": "<f4", "float64": "<f8"}


def read_bank(path: str):
    raw = open(path, "rb").read()
    if raw[:4] != b"HXBK":
        raise ValueError(f"{path}: not a bank")
    version, n, c, k, t = struct.unpack("<5I", raw[4:24])
    if c != C or t != T:
        raise ValueError(f"{path}: C={c} T={t}")
    o = 24

    def take(dtype, count):
        nonlocal o
        a = np.frombuffer(raw, dtype, count, o)
        o += a.nbytes
        return a
    count = take("u1", n)
    take("i1", n * k * 3)                                  # view directions: not needed
    rng_mm = take("<u2", n * k).reshape(n, k)
    cls = take("u1", n * k * T).reshape(n, k, T)
    alpha = take("<f4", n * k * T).reshape(n, k, T)
    resid = take("<f4", n * k).reshape(n, k)
    if version >= 2:
        take("<u4", n * k)
    if o != len(raw):
        raise ValueError(f"{path}: {len(raw) - o} bytes left over")
    return count, rng_mm, cls, alpha, resid


def ply_vertex_labels(path: str) -> np.ndarray:
    """the 'label' property of the vertices of a binary little-endian PLY"""
    with open(path, "rb") as f:
        header, props, n = [], [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            header.append(line)
            if line.startswith("element vertex"):
                n = int(line.split()[2])
                in_vertex = True
            elif line.startswith("element"):
                in_vertex = False
            elif line.startswith("property") and in_vertex:
                _, typ, name = line.split()
                props.append((name, PLY_TYPES[typ]))
            elif line == "end_header":
                break
        if "format binary_little_endian 1.0" not in header:
            raise ValueError(f"{path}: not binary little endian")
        v = np.frombuffer(f.read(n * np.dtype(props).itemsize), np.dtype(props), n)
    return v["label"].astype(np.int64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scans", nargs="*", default=None)
    ap.add_argument("--per-scan", type=int, default=2000)
    ap.add_argument("--per-bin", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261122)
    a = ap.parse_args()
    scans = a.scans or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(a.bank_dir, "*.bank")))
    rng = np.random.default_rng(a.seed)
    parts = {(c, r): [] for c in range(C) for r in range(R)}
    sources, checkpoints = [], set()
    for scan in scans:
        bank = os.path.join(a.bank_dir, scan + ".bank")
        meta = json.load(open(bank + ".json"))
        if meta.get("version") != 2:
            raise SystemExit(f"{bank}: version {meta.get('version')}, want the multi-look bank (2)")
        checkpoints.add(meta.get("checkpoint_sha256"))
        count, rng_mm, cls, alpha, resid = read_bank(bank)
        nyu = ply_vertex_labels(os.path.join(a.data_root, scan, f"{scan}_vh_clean_2.labels.ply"))
        if len(nyu) != len(count):
            raise SystemExit(f"{scan}: {len(nyu)} labelled vertices, {len(count)} in the bank")
        sun = np.where((nyu >= 1) & (nyu <= C), nyu - 1, 255)
        k = rng_mm.shape[1]
        filled = np.arange(k)[None, :] < count[:, None]              # (n, k) slot is a look
        vi, si = np.nonzero(filled & (sun[:, None] != 255))
        gt = sun[vi]
        rb = np.searchsorted(np.array(RANGE_EDGES_MM), rng_mm[vi, si], side="right")
        used = 0
        for c in np.unique(gt):
            for r in range(R):
                idx = np.nonzero((gt == c) & (rb == r))[0]
                if len(idx) == 0:
                    continue
                if len(idx) > a.per_scan:
                    idx = np.sort(rng.choice(idx, a.per_scan, replace=False))
                parts[(int(c), r)].append((cls[vi[idx], si[idx]], alpha[vi[idx], si[idx]], resid[vi[idx], si[idx]]))
                used += len(idx)
        sources.append({"scan": scan, "bank_sha256": meta.get("bank_sha256"), "looks_used": int(used)})
        print(f"{scan}: {len(count)} vertices, {int(filled.sum())} looks, {used} kept", flush=True)
    stats = {}
    with open(a.out, "wb") as f:
        f.write(b"HXNP" + struct.pack("<4I", 1, C, R, T))
        for c in range(C):
            for r in range(R):
                if parts[(c, r)]:
                    pc = np.concatenate([p[0] for p in parts[(c, r)]])
                    pa = np.concatenate([p[1] for p in parts[(c, r)]])
                    pr = np.concatenate([p[2] for p in parts[(c, r)]])
                    if len(pc) > a.per_bin:
                        keep = np.sort(rng.choice(len(pc), a.per_bin, replace=False))
                        pc, pa, pr = pc[keep], pa[keep], pr[keep]
                else:
                    pc = np.zeros((0, T), np.uint8)
                    pa = np.zeros((0, T), np.float32)
                    pr = np.zeros(0, np.float32)
                f.write(struct.pack("<I", len(pc)))
                f.write(np.ascontiguousarray(pc, np.uint8).tobytes())
                f.write(np.ascontiguousarray(pa, "<f4").tobytes())
                f.write(np.ascontiguousarray(pr, "<f4").tobytes())
                if len(pc):
                    s = pa.sum(1) + pr
                    stats[f"{c}/{r}"] = {"n": int(len(pc)), "top1_accuracy": round(float((pc[:, 0] == c).mean()), 4),
                                         "mean_evidence_S": round(float(s.mean()), 3),
                                         "mean_vacuity": round(float((C / s).mean()), 4)}
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    json.dump({"format": "HXNP 1", "C": C, "R": R, "T": T, "range_edges_m": [e / 1000 for e in RANGE_EDGES_MM],
               "per_scan": a.per_scan, "per_bin": a.per_bin, "seed": a.seed, "sha256": sha,
               "checkpoints": sorted(x for x in checkpoints if x), "sources": sources, "bins": stats},
              open(a.out + ".json", "w"), indent=1)
    print(f"wrote {a.out} ({os.path.getsize(a.out)} bytes, sha256 {sha[:12]})")


if __name__ == "__main__":
    main()
