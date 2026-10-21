#!/usr/bin/env python3
"""Fill unobserved holes in a dumped map, without inventing structure.

WHY THIS IS NOT COSMETIC.  The benchmark protocol counts a query voxel the map
never observed as a MISS, not as an exclusion, so holes already cost score.  A
fill that is right therefore earns real points, and a fill that is wrong loses
them: the measurement polices itself.  Nothing here touches the renderer.

WHY NOT JUST A BIGGER KERNEL.  Letting the kernel reach further is the obvious
alternative and we measured it: removing the metric support bound costs 14.2
mIoU, the largest negative effect in the paper, because a large primitive floods
across class boundaries.  The fix is not less reach or more reach but *knowing
where not to reach*, and the map already carries that signal.

THE GATE.  Every cell carries a Dempster-Shafer conflict mass delta, which rises
exactly where observations disagree on the class, i.e. at semantic boundaries.
A hole is filled only when its neighbourhood is
  (1) populated enough      -- at least --min-neighbours observed cells,
  (2) in agreement          -- the winning class holds >= --min-agreement of the
                               vacuity-weighted vote,
  (3) away from a boundary  -- mean neighbour conflict < --max-conflict,
  (4) close                 -- within --radius voxels, and reached in at most
                               --iters dilation rounds so a fill cannot creep
                               arbitrarily far from real evidence,
  (5) ENCLOSED              -- observed cells on BOTH sides along at least
                               --min-axes of the three axes.  Without this the
                               rule stops being interpolation and becomes
                               invention: a cell floating directly above a
                               ground plate still has nine neighbours below it,
                               so a plain neighbour count inflates the map
                               upward into free space.  Measured on a 7x7 test
                               plate, the unguarded rule added 91 cells to 48
                               observed (+190 %); requiring enclosure on two
                               axes fills the interior hole and nothing else.
A filled cell is written with vacuity >= --fill-vacuity and conf = the agreement
ratio, so it is explicitly marked as inferred: the vacuity panel shows it, and
the costmap of Eq. costmap treats it cautiously rather than as a confident
observation.  Filled cells never vote in later rounds for their own class with
full weight -- they are down-weighted by --decay per round.
"""
from __future__ import annotations
import argparse, csv, sys
import numpy as np

HEADER = "x,y,z,label,conf,vacuity,conflict,f_trav,f_obs,nav_cost"


def load(path):
    rows = []
    with open(path) as f:
        r = csv.reader(f); head = next(r)
        for x in r:
            rows.append(x)
    return head, rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("map_csv")
    p.add_argument("--out", required=True)
    p.add_argument("--voxel", type=float, default=0.2)
    p.add_argument("--radius", type=int, default=1, help="neighbourhood in voxels")
    p.add_argument("--iters", type=int, default=2, help="dilation rounds")
    p.add_argument("--min-neighbours", type=int, default=6)
    p.add_argument("--min-agreement", type=float, default=0.70)
    p.add_argument("--max-conflict", type=float, default=0.30)
    p.add_argument("--fill-vacuity", type=float, default=0.60)
    p.add_argument("--min-axes", type=int, default=2,
                   help="axes that must have observed cells on BOTH sides")
    p.add_argument("--decay", type=float, default=0.5,
                   help="weight a filled cell carries when voting in later rounds")
    a = p.parse_args(argv)

    head, rows = load(a.map_csv)
    col = {c: i for i, c in enumerate(head)}
    xyz = np.array([[float(r[col['x']]), float(r[col['y']]), float(r[col['z']])] for r in rows])
    lab = np.array([int(float(r[col['label']])) for r in rows], dtype=np.int64)
    vac = np.array([float(r[col['vacuity']]) for r in rows])
    con = np.array([float(r[col['conflict']]) for r in rows])
    if xyz.shape[0] == 0:
        print("empty map", file=sys.stderr); return 2
    K = int(lab.max()) + 1

    def _f(r, name, default=0.0):
        j = col.get(name)
        if j is None or j >= len(r) or r[j] == "":
            return default
        return float(r[j])

    idx = np.round(xyz / a.voxel).astype(np.int64)
    cells = {}                                  # (ix,iy,iz) -> [label, w, vac, con, filled]
    extra = {}                                  # (ix,iy,iz) -> (f_trav, f_obs, nav_cost)
    for i in range(len(rows)):
        k = tuple(idx[i])
        cells[k] = [lab[i], 1.0, vac[i], con[i], False]
        extra[k] = (_f(rows[i], 'f_trav'), _f(rows[i], 'f_obs'), _f(rows[i], 'nav_cost', -1.0))

    offs = [(dx, dy, dz)
            for dx in range(-a.radius, a.radius + 1)
            for dy in range(-a.radius, a.radius + 1)
            for dz in range(-a.radius, a.radius + 1)
            if (dx or dy or dz)]

    n_filled = 0
    for _ in range(a.iters):
        cand = {}
        for (ix, iy, iz) in list(cells):
            for dx, dy, dz in offs:
                k = (ix + dx, iy + dy, iz + dz)
                if k not in cells:
                    cand.setdefault(k, []).append((ix, iy, iz))
        new = {}
        for k, srcs in cand.items():
            if len(srcs) < a.min_neighbours:
                continue
            # (5) enclosure: the hole must lie INSIDE the axis-aligned bounding
            # box of its own observed support, and be enclosed on both sides of
            # at least --min-axes axes.  The bounding-box test is what separates
            # interpolation from invention: a cell floating one voxel above a
            # ground plate is enclosed in x and y but its support has zero extent
            # in z and sits entirely below it, so it fails.  A hole *in* the
            # surface passes, because its support brackets it in the two
            # in-surface axes and matches it exactly in the third.
            sset = set(srcs)
            inside = True
            axes = 0
            for ax in range(3):
                lo = min(s[ax] for s in sset); hi = max(s[ax] for s in sset)
                if not (lo <= k[ax] <= hi):
                    inside = False
                    break
                if lo < k[ax] and k[ax] < hi:
                    axes += 1
            if not inside or axes < a.min_axes:
                continue
            vote = np.zeros(K); cs = []; vs = []
            for s in srcs:
                l, w, v, c, f = cells[s][:5]
                ww = w * (1.0 - min(max(v, 0.0), 1.0))      # confident cells count more
                vote[l] += ww; cs.append(c); vs.append(v)
            tot = vote.sum()
            if tot <= 0:
                continue
            c_best = int(vote.argmax())
            if vote[c_best] / tot < a.min_agreement:         # neighbours disagree
                continue
            if float(np.mean(cs)) >= a.max_conflict:         # sitting on a boundary
                continue
            new[k] = [c_best, a.decay, max(a.fill_vacuity, float(np.mean(vs))),
                      float(np.mean(cs)), True, float(vote[c_best] / tot)]
        if not new:
            break
        for k, v in new.items():
            cells[k] = v[:5]
            cells[k].append(v[5])
        n_filled += len(new)

    with open(a.out, "w") as fh:
        fh.write(HEADER + "\n")
        for (ix, iy, iz), v in cells.items():
            l, w, vv, cc, filled = v[0], v[1], v[2], v[3], v[4]
            conf = v[5] if filled and len(v) > 5 else (1.0 - vv)
            x, y, z = ix * a.voxel, iy * a.voxel, iz * a.voxel
            # an observed cell keeps its own traversability columns; a filled one
            # gets no f_trav of its own, so it stays at 0 and nav_cost at -1
            ft, fo, nc = extra.get((ix, iy, iz), (0.0, 0.0, -1.0))
            fh.write(f"{x:.6f},{y:.6f},{z:.6f},{l},{conf:.4f},{vv:.4f},{cc:.4f},"
                     f"{ft:.4f},{fo:.4f},{nc:.4f}\n")
    print(f"[infill] {len(rows)} observed + {n_filled} filled = {len(cells)} cells "
          f"(+{100.0*n_filled/max(len(rows),1):.1f} %)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
