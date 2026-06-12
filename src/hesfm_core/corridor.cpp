/**
 * @file corridor.cpp
 * @brief Implementation of tractography-style affordance corridor extraction
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 */

#include "hesfm/corridor.h"
#include <algorithm>
#include <cmath>

namespace hesfm {

CorridorExtractor::CorridorExtractor() : config_() {}

CorridorExtractor::CorridorExtractor(const CorridorConfig& config) : config_(config) {}

namespace {
/// Wendland C2 quintic on a normalised distance — local influence weight κ.
inline double influenceWeight(double dist, double radius) {
    if (radius < EPSILON || dist >= radius) return 0.0;
    double r = dist / radius;
    double one_minus_r = 1.0 - r;
    double w = one_minus_r * one_minus_r * one_minus_r * one_minus_r;  // (1−r)^4
    return w * (4.0 * r + 1.0);
}
inline double signOf(double v) { return v >= 0.0 ? 1.0 : -1.0; }
}  // namespace

CorridorExtractor::LocalState CorridorExtractor::evaluate(
    const std::vector<GaussianPrimitive>& primitives,
    const Vector3d& x,
    const Vector3d& prev_dir) const {

    LocalState st;
    const double radius = config_.search_radius;
    const double radius_sq = radius * radius;

    // Choose an alignment reference. When the incoming heading is degenerate
    // (zero), seed it from the principal axis of the most-influential active
    // primitive so the streamline has a well-defined initial direction.
    Vector3d ref = prev_dir;
    bool have_ref = ref.norm() > EPSILON;
    if (!have_ref) {
        double best_w = 0.0;
        for (const auto& g : primitives) {
            if (!config_.enable) break;
            double d2 = (x - g.centroid).squaredNorm();
            if (d2 >= radius_sq) continue;
            double w = influenceWeight(std::sqrt(d2), radius) *
                       g.fractional_anisotropy * g.functional.traversable;
            if (w > best_w) { best_w = w; ref = g.principalAxis(); }
        }
        have_ref = ref.norm() > EPSILON;
    } else {
        ref.normalize();
    }

    Vector3d dir_accum = Vector3d::Zero();
    double sum_w = 0.0, sum_fa = 0.0, sum_conf = 0.0,
           sum_ftrav = 0.0, sum_l2 = 0.0, sum_cn = 0.0;

    for (const auto& g : primitives) {
        double d2 = (x - g.centroid).squaredNorm();
        if (d2 >= radius_sq) continue;
        double kappa = influenceWeight(std::sqrt(d2), radius);
        if (kappa < EPSILON) continue;

        // κ-weighted local averages (influence-weighted, Eq. corridor_stop).
        sum_w     += kappa;
        sum_fa    += kappa * g.fractional_anisotropy;
        sum_conf  += kappa * g.conflict;
        sum_ftrav += kappa * g.functional.traversable;
        sum_l2    += kappa * g.secondEigenvalue();
        sum_cn    += kappa * std::clamp(1.0 - g.uncertainty - g.conflict, 0.0, 1.0);

        // Direction contribution w_j σ_j v_{j,1} (Eq. dir_field), with
        // w_j = κ · FA_j · f_trav,j and σ_j aligning the axis to the heading.
        Vector3d v = g.principalAxis();
        double sigma = have_ref ? signOf(v.dot(ref)) : 1.0;
        double w_dir = kappa * g.fractional_anisotropy * g.functional.traversable;
        dir_accum += w_dir * sigma * v;
    }

    st.sum_weight = sum_w;
    if (sum_w > EPSILON) {
        st.mean_fa         = sum_fa / sum_w;
        st.mean_conflict   = sum_conf / sum_w;
        st.mean_ftrav      = sum_ftrav / sum_w;
        st.mean_lambda2    = sum_l2 / sum_w;
        st.mean_confidence = sum_cn / sum_w;
    }
    double n = dir_accum.norm();
    st.direction = (n > EPSILON) ? Vector3d(dir_accum / n) : Vector3d(Vector3d::Zero());
    return st;
}

Vector3d CorridorExtractor::snapSeed(const std::vector<GaussianPrimitive>& primitives,
                                     const Vector3d& seed,
                                     double max_snap_distance) const {
    double best_d2 = max_snap_distance * max_snap_distance;
    const GaussianPrimitive* best = nullptr;
    for (const auto& g : primitives) {
        if (g.functional.traversable < config_.f_trav_min) continue;
        if (g.fractional_anisotropy < config_.fa_min) continue;
        double d2 = (seed - g.centroid).squaredNorm();
        if (d2 < best_d2) { best_d2 = d2; best = &g; }
    }
    return best ? best->centroid : seed;
}

Corridor CorridorExtractor::trace(const std::vector<GaussianPrimitive>& primitives,
                                  const Vector3d& seed,
                                  const Vector3d& init_heading) const {
    Corridor corridor;
    if (!config_.enable || primitives.empty()) return corridor;

    Vector3d s = seed;
    Vector3d d_prev = (init_heading.norm() > EPSILON)
                      ? init_heading.normalized() : Vector3d::Zero();

    for (int k = 0; k < config_.max_steps; ++k) {
        LocalState st = evaluate(primitives, s, d_prev);

        // Stopping rules (Eq. corridor_stop) — the direct analogues of
        // tractography's anisotropy and curvature stopping criteria.
        if (st.sum_weight < EPSILON)            break;  // left the mapped field
        if (st.direction.norm() < EPSILON)      break;  // undirected evidence
        if (st.mean_fa < config_.fa_min)        break;  // anisotropy collapsed
        if (st.mean_conflict > config_.conflict_max) break;  // semantic boundary
        if (st.mean_ftrav < config_.f_trav_min) break;  // not traversable

        if (d_prev.norm() > EPSILON) {
            double cos_turn = std::clamp(st.direction.dot(d_prev), -1.0, 1.0);
            if (std::acos(cos_turn) > config_.angle_max) break;  // sharp turn
        }

        // Record the sample: half-width ω = κ_ω √(λ̄₂), confidence c = 1−u−δ.
        corridor.centerline.push_back(s);
        double hw = config_.half_width_scale * std::sqrt(std::max(st.mean_lambda2, 0.0));
        corridor.half_width.push_back(std::min(hw, config_.half_width_max));
        corridor.confidence.push_back(st.mean_confidence);

        // Advance the streamline: s_{k+1} = s_k + h d(s_k).
        s += config_.step * st.direction;
        d_prev = st.direction;
    }

    return corridor;
}

std::vector<Corridor> CorridorExtractor::extract(
    const std::vector<GaussianPrimitive>& primitives,
    const std::vector<Vector3d>& seeds,
    const std::vector<Vector3d>& headings) const {

    std::vector<Corridor> corridors;
    if (!config_.enable) return corridors;

    for (size_t i = 0; i < seeds.size(); ++i) {
        // The supplied seed (typically the robot/camera pose) may float above
        // the traversable surface; snap it into the traversable field first.
        Vector3d seed = snapSeed(primitives, seeds[i]);

        if (i < headings.size() && headings[i].norm() > EPSILON) {
            Corridor c = trace(primitives, seed, headings[i]);
            if (c.isValid()) corridors.push_back(std::move(c));
        } else {
            // No heading supplied: trace along and against the local dominant
            // direction so the corridor is captured on both sides of the seed.
            LocalState st = evaluate(primitives, seed, Vector3d::Zero());
            if (st.direction.norm() < EPSILON) continue;
            Corridor fwd = trace(primitives, seed, st.direction);
            Corridor bwd = trace(primitives, seed, -st.direction);
            if (fwd.isValid()) corridors.push_back(std::move(fwd));
            if (bwd.isValid()) corridors.push_back(std::move(bwd));
        }
    }
    return corridors;
}

} // namespace hesfm
