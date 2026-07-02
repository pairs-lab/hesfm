#!/usr/bin/env python3
"""
Numerical verification of the HESFM C++ map-side math (Sec. III).

Because the ROS package is not built in every environment, this script
re-implements the equations added to the C++ core in NumPy and asserts the
properties the paper claims, so the formulas can be checked independently of a
compiler. Run: python3 scripts/tools/verify_paper_math.py
"""
import math
import numpy as np

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{PASS if cond else FAIL}] {name}{(' — ' + detail) if detail else ''}")


# ---------------------------------------------------------------------------
# (a) Fractional anisotropy (Eq. fa) and FA gating (Eq. fa_gate)
# ---------------------------------------------------------------------------
def fractional_anisotropy(lam):
    lam = np.maximum(np.asarray(lam, float), 0.0)
    n = np.linalg.norm(lam)
    if n < 1e-12:
        return 0.0
    mean = lam.sum() / 3.0
    return float(np.clip(math.sqrt(1.5) * np.linalg.norm(lam - mean) / n, 0.0, 1.0))


def fa_gate(lam, fa):
    lam = np.asarray(lam, float)
    mean = lam.sum() / 3.0
    return fa * lam + (1.0 - fa) * mean


check("FA(sphere)=0", abs(fractional_anisotropy([1, 1, 1]) - 0.0) < 1e-9)
check("FA(needle)=1", abs(fractional_anisotropy([1, 0, 0]) - 1.0) < 1e-9)
check("FA(disk)=1/sqrt2", abs(fractional_anisotropy([1, 1, 0]) - 1 / math.sqrt(2)) < 1e-6,
      f"{fractional_anisotropy([1,1,0]):.4f}")
check("FA in [0,1] random",
      all(0.0 <= fractional_anisotropy(np.abs(np.random.RandomState(s).randn(3))) <= 1.0
          for s in range(200)))
# Gating: sphere -> isotropic (all eigenvalues equal to mean); needle -> unchanged
lam = np.array([0.9, 0.3, 0.05])
g_sphere = fa_gate(lam, 0.0)
check("gate(FA=0) -> isotropic", np.allclose(g_sphere, lam.mean()))
g_needle = fa_gate(lam, 1.0)
check("gate(FA=1) -> unchanged", np.allclose(g_needle, lam))
# Gating preserves trace (mean), so total extent is conserved
check("gate preserves trace", abs(fa_gate(lam, 0.4).sum() - lam.sum()) < 1e-9)
check("gated eigenvalues positive", np.all(fa_gate(lam, 0.4) > 0))

# Full Sigma-gating round trip on a rotated covariance
R = np.linalg.qr(np.random.RandomState(0).randn(3, 3))[0]
Sigma = R @ np.diag(lam) @ R.T
fa = fractional_anisotropy(lam)
w, V = np.linalg.eigh(Sigma)
Sigma_gated = V @ np.diag(fa_gate(w, fa)) @ V.T
check("gated Sigma symmetric PD",
      np.allclose(Sigma_gated, Sigma_gated.T) and np.all(np.linalg.eigvalsh(Sigma_gated) > 0))


# ---------------------------------------------------------------------------
# (b) DST fusion of the four sources (Eq. fused_vacuity) == product
# ---------------------------------------------------------------------------
def dempster_binary(beliefs_u):
    """Combine simple support functions m({c})=1-u, m(Θ)=u over {c, Θ}."""
    mc, mt = 1.0 - beliefs_u[0], beliefs_u[0]
    for u in beliefs_u[1:]:
        m2c, m2t = 1.0 - u, u
        new_mc = mc * m2c + mc * m2t + mt * m2c     # all intersections -> {c}
        new_mt = mt * m2t                            # Θ ∩ Θ -> Θ ; conflict K=0
        mc, mt = new_mc, new_mt
    return mt  # fused vacuity = ignorance mass


for _ in range(500):
    us = np.random.rand(4)
    check_once = abs(dempster_binary(us) - np.prod(us)) < 1e-12
    if not check_once:
        break
check("DST 4-source fusion == product of vacuities", check_once)
check("DST fused <= each source", all(np.prod(us := np.random.rand(4)) <= us.min() + 1e-12
                                      for _ in range(100)))


# ---------------------------------------------------------------------------
# (c) Geometric uncertainty (Eq. u_geo)
# ---------------------------------------------------------------------------
def u_geo(r, density_ratio, cos_inc, sigma_r=3.0):
    rel = math.exp(-(r * r) / (2 * sigma_r * sigma_r)) * \
        np.clip(density_ratio, 0, 1) * np.clip(cos_inc, 0, 1)
    return float(np.clip(1.0 - rel, 0.0, 1.0))


check("u_geo(0, full, normal-on)=0", abs(u_geo(0.0, 1.0, 1.0)) < 1e-9)
check("u_geo monotone in range", u_geo(1, 1, 1) < u_geo(5, 1, 1) < u_geo(20, 1, 1))
check("u_geo rises as grazing", u_geo(2, 1, 1) < u_geo(2, 1, 0.1))
check("u_geo rises as sparse", u_geo(2, 1, 1) < u_geo(2, 0.1, 1))
check("u_geo in [0,1]", all(0 <= u_geo(*p) <= 1 for p in
                            [(0, 0, 0), (50, 0.01, 0.01), (3, 0.5, 0.5)]))


# ---------------------------------------------------------------------------
# (d) Functional attributes + evidential costmap (Eq. costmap)
# ---------------------------------------------------------------------------
def f_trav(p_trav, u, d):
    return float(np.clip(p_trav * (1 - u) * (1 - d), 0, 1))


def f_obs(p_obs, u, d, lu=0.3, ld=0.3):
    return float(np.clip(p_obs + lu * u + ld * d, 0, 1))


def evid_cost(ftrav, fobs, u, conf, door_closed,
              w=(1.0, 1.0, 0.5, 0.5, 1.0)):
    wt, wo, wu, wc, wd = w
    return (wt * (1 - ftrav) + wo * fobs + wu * u +
            wc * (1 - conf) + wd * (1.0 if door_closed else 0.0))


def cost_to_occ(cost, w=(1.0, 1.0, 0.5, 0.5, 1.0)):
    mx = sum(w)
    return int(round(100 * np.clip(cost / mx, 0, 1)))


# Confident clear floor -> very low cost
conf_floor = 1 - 0.05 - 0.0
c1 = evid_cost(f_trav(0.95, 0.05, 0.0), f_obs(0.0, 0.05, 0.0), 0.05, conf_floor, False)
# Glass cabinet: predicted "floor" but high vacuity -> cost must rise
conf_glass = max(0.0, 1 - 0.8 - 0.0)
c2 = evid_cost(f_trav(0.9, 0.8, 0.0), f_obs(0.0, 0.8, 0.0), 0.8, conf_glass, False)
check("high-vacuity floor costs more than confident floor", c2 > c1, f"{cost_to_occ(c1)} -> {cost_to_occ(c2)}")
# Class boundary: high conflict -> cost rises even with traversable class
c3 = evid_cost(f_trav(0.9, 0.1, 0.7), f_obs(0.0, 0.1, 0.7), 0.1, max(0, 1 - 0.1 - 0.7), False)
check("high-conflict cell costs more than clean floor", c3 > c1)
check("closed door adds cost", evid_cost(f_trav(0.5, 0.1, 0), f_obs(0, .1, 0), .1, .9, True)
      > evid_cost(f_trav(0.5, 0.1, 0), f_obs(0, .1, 0), .1, .9, False))
check("cost_to_occ in [0,100]", 0 <= cost_to_occ(c1) <= 100 and 0 <= cost_to_occ(c2) <= 100)


# ---------------------------------------------------------------------------
# (e) Doorway state (Eq. door_state) and wall traversal (Eq. crossing_point)
# ---------------------------------------------------------------------------
def door_state(n_d, d_d, n_w, d_w, vac, tau_theta=math.radians(5),
               tau_d=0.05, U_door=0.7):
    if vac > U_door:
        return "unknown"
    n_d = n_d / np.linalg.norm(n_d)
    n_w = n_w / np.linalg.norm(n_w)
    dot = float(n_d @ n_w)
    theta = math.acos(min(1.0, abs(dot)))
    dd = -d_d if dot < 0 else d_d
    coplanar = theta < tau_theta and abs(dd - d_w) < tau_d
    return "closed" if coplanar else "open"


nx = np.array([1.0, 0, 0])
check("door closed when coplanar with wall",
      door_state(nx, 1.0, nx, 1.0, 0.1) == "closed")
check("door open when angled", door_state(np.array([0.7, 0.7, 0]), 1.0, nx, 1.0, 0.1) == "open")
check("door open when offset", door_state(nx, 1.4, nx, 1.0, 0.1) == "open")
check("door unknown when uncertain", door_state(nx, 1.0, nx, 1.0, 0.9) == "unknown")
check("door coplanar with flipped normal",
      door_state(-nx, -1.0, nx, 1.0, 0.1) == "closed")


def wall_traversal(n_w, d_w, c0, c1):
    s0 = n_w @ c0 + d_w
    s1 = n_w @ c1 + d_w
    if s0 * s1 >= 0:
        return None
    t = abs(s0) / (abs(s0) + abs(s1))
    return c0 + t * (c1 - c0)


# Wall x=0 (n=[1,0,0], d=0). Path from x=-1 to x=+1 crosses at x=0.
cross = wall_traversal(np.array([1.0, 0, 0]), 0.0, np.array([-1.0, 0.5, 0]), np.array([1.0, 0.5, 0]))
check("wall traversal detected + crossing at midpoint",
      cross is not None and abs(cross[0]) < 1e-9 and abs(cross[1] - 0.5) < 1e-9)
check("no traversal when same side",
      wall_traversal(np.array([1.0, 0, 0]), 0.0, np.array([0.5, 0, 0]), np.array([1.5, 0, 0])) is None)


# ---------------------------------------------------------------------------
# (f) Wendland quintic sparse kernel (Eq. geo_factor) + corridor direction
# ---------------------------------------------------------------------------
def quintic(r):
    if r >= 1.0:
        return 0.0
    return (1 - r) ** 4 * (4 * r + 1)


check("quintic(0)=1", abs(quintic(0) - 1) < 1e-12)
check("quintic(1)=0", abs(quintic(1)) < 1e-12)
check("quintic monotone decreasing",
      all(quintic(a) > quintic(b) for a, b in [(0.0, 0.2), (0.2, 0.5), (0.5, 0.9)]))
check("quintic compact support", quintic(1.2) == 0.0)


# Corridor direction field (Eq. dir_field): two collinear traversable primitives
def principal_from_axis(axis):
    return np.asarray(axis, float) / np.linalg.norm(axis)


def dir_field(prims, x, prev_dir, radius=0.6):
    """prims: list of (centroid, axis, FA, f_trav). Returns unit direction."""
    acc = np.zeros(3)
    ref = prev_dir / np.linalg.norm(prev_dir) if np.linalg.norm(prev_dir) > 1e-9 else None
    if ref is None:
        best_w, ref = -1, np.zeros(3)
        for c, ax, fa, ft in prims:
            d = np.linalg.norm(x - c)
            if d >= radius:
                continue
            w = quintic(d / radius) * fa * ft
            if w > best_w:
                best_w, ref = w, principal_from_axis(ax)
    for c, ax, fa, ft in prims:
        d = np.linalg.norm(x - c)
        if d >= radius:
            continue
        v = principal_from_axis(ax)
        sigma = 1.0 if (ref is None or v @ ref >= 0) else -1.0
        acc += quintic(d / radius) * fa * ft * sigma * v
    n = np.linalg.norm(acc)
    return acc / n if n > 1e-9 else np.zeros(3)


# Two primitives along +x, one with flipped axis sign — should still point +x
prims = [
    (np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), 0.9, 0.9),
    (np.array([0.2, 0, 0]), np.array([-1.0, 0, 0]), 0.9, 0.9),  # flipped axis
]
d0 = dir_field(prims, np.array([0.1, 0, 0]), np.array([1.0, 0, 0]))
check("corridor direction aligns to +x despite flipped axis", abs(d0[0] - 1.0) < 1e-6,
      f"{d0}")
# Non-traversable primitive (f_trav=0) contributes nothing
prims2 = prims + [(np.array([0.1, 0.1, 0]), np.array([0, 1.0, 0]), 0.9, 0.0)]
d1 = dir_field(prims2, np.array([0.1, 0, 0]), np.array([1.0, 0, 0]))
check("non-traversable primitive ignored in direction field", np.allclose(d0, d1, atol=1e-6))


# ---------------------------------------------------------------------------
# (h) Coherence uncertainty (Eq. u_spatial): Gaussian-weighted same-class vote
# ---------------------------------------------------------------------------
def u_coh(query_pos, query_cls, neighbors, sigma_s=0.1, min_neighbors=3):
    """neighbors: list of (pos, cls). Mirrors UncertaintyDecomposer::computeSpatialUncertainty."""
    if len(neighbors) < min_neighbors:
        return 1.0
    w_sum = w_same = 0.0
    for pos, cls in neighbors:
        d2 = float(np.sum((np.asarray(pos, float) - np.asarray(query_pos, float)) ** 2))
        w = math.exp(-d2 / (2.0 * sigma_s * sigma_s))
        w_sum += w
        if cls == query_cls:
            w_same += w
    if w_sum < 1e-12:
        return 1.0
    return min(max(1.0 - w_same / w_sum, 0.0), 1.0)


# All neighbours agree -> u_coh = 0 regardless of distances
nb_same = [((0.05 * i, 0, 0), 3) for i in range(1, 6)]
check("u_coh: unanimous neighbourhood -> 0",
      abs(u_coh((0, 0, 0), 3, nb_same) - 0.0) < 1e-9)

# All disagree -> u_coh = 1
nb_diff = [((0.05 * i, 0, 0), 9) for i in range(1, 6)]
check("u_coh: fully disagreeing neighbourhood -> 1",
      abs(u_coh((0, 0, 0), 3, nb_diff) - 1.0) < 1e-9)

# Distance weighting: a NEAR disagreeing neighbour must outweigh FAR agreeing
# ones (the unweighted vote would say the opposite).
nb_mixed = [((0.02, 0, 0), 9),           # near, disagrees (w ~ 0.98)
            ((0.18, 0, 0), 3),           # far, agrees     (w ~ 0.20)
            ((0.00, 0.18, 0), 3),        # far, agrees
            ((0.00, -0.18, 0), 3)]       # far, agrees
u_w = u_coh((0, 0, 0), 3, nb_mixed)
unweighted = 1.0 - 3.0 / 4.0
check("u_coh: near disagreement dominates far agreement",
      u_w > 0.5 > unweighted, f"weighted={u_w:.3f} vs unweighted={unweighted:.3f}")

# Closed-form spot check against the exact expression
w_near = math.exp(-(0.02 ** 2) / (2 * 0.1 ** 2))
w_far = math.exp(-(0.18 ** 2) / (2 * 0.1 ** 2))
expected = 1.0 - (3 * w_far) / (w_near + 3 * w_far)
check("u_coh: matches closed form", abs(u_w - expected) < 1e-12, f"{u_w:.6f}")

# min_neighbors guard
check("u_coh: too few neighbours -> 1",
      abs(u_coh((0, 0, 0), 3, nb_same[:2]) - 1.0) < 1e-9)


# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
n_pass = sum(1 for _, ok, _ in results if ok)
print(f"{n_pass}/{len(results)} checks passed")
import sys
sys.exit(0 if n_pass == len(results) else 1)
