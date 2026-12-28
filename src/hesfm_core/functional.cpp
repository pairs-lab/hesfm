/**
 * @file functional.cpp
 * @brief Implementation of the functional layer and evidential costmap
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/functional.h"
#include <algorithm>
#include <cmath>

namespace hesfm {

// =============================================================================
// FunctionalLayer
// =============================================================================

FunctionalLayer::FunctionalLayer() : config_() {}

FunctionalLayer::FunctionalLayer(const FunctionalConfig& config) : config_(config) {}

double FunctionalLayer::sumProb(const std::vector<double>& p,
                                const std::set<int>& classes) const {
    double s = 0.0;
    for (int c : classes) {
        if (c >= 0 && c < static_cast<int>(p.size())) {
            s += p[c];
        }
    }
    return s;
}

double FunctionalLayer::confidence(double u, double delta) {
    return std::clamp(1.0 - u - delta, 0.0, 1.0);
}

double FunctionalLayer::traversability(const std::vector<double>& p,
                                       double u, double delta) const {
    // Traversability: f_trav = Σ_{c∈Y_trav} p^c · (1−u) · (1−δ).
    double p_trav = sumProb(p, config_.traversable_classes);
    double f = p_trav * (1.0 - std::clamp(u, 0.0, 1.0)) *
                        (1.0 - std::clamp(delta, 0.0, 1.0));
    return std::clamp(f, 0.0, 1.0);
}

double FunctionalLayer::obstacleRisk(const std::vector<double>& p,
                                     double u, double delta) const {
    // Obstacle risk: f_obs = Σ_{c∈Y_obs} p^c + λ_u u + λ_δ δ.
    double p_obs = sumProb(p, config_.obstacle_classes);
    double f = p_obs + config_.lambda_u * std::clamp(u, 0.0, 1.0)
                     + config_.lambda_delta * std::clamp(delta, 0.0, 1.0);
    return std::clamp(f, 0.0, 1.0);
}

double FunctionalLayer::supportSurface(const std::vector<double>& p,
                                       double u, double n_z) const {
    // Support-surface test: f_supp = 1[n_z>τ_n] · Σ_{c∈Y_supp} p^c · (1−u).
    if (n_z <= config_.normal_z_threshold) {
        return 0.0;
    }
    double p_supp = sumProb(p, config_.support_classes);
    double f = p_supp * (1.0 - std::clamp(u, 0.0, 1.0));
    return std::clamp(f, 0.0, 1.0);
}

double FunctionalLayer::doorwaySemantic(const std::vector<double>& p) const {
    return std::clamp(sumProb(p, config_.door_classes), 0.0, 1.0);
}

FunctionalAttributes FunctionalLayer::compute(const std::vector<double>& p,
                                              double u, double delta,
                                              double n_z, double door_score) const {
    FunctionalAttributes f;
    f.traversable = traversability(p, u, delta);
    f.obstacle    = obstacleRisk(p, u, delta);
    // f_supp / f_door are instantiated only where such structures
    // exist — structured indoor scenes. Outdoors they stay 0.
    if (config_.environment == Environment::INDOOR) {
        f.support = supportSurface(p, u, n_z);
        f.doorway = (door_score > 0.0) ? std::clamp(door_score, 0.0, 1.0)
                                       : doorwaySemantic(p);
    } else {
        f.support = 0.0;
        f.doorway = 0.0;
    }
    f.confidence  = confidence(u, delta);
    return f;
}

FunctionalAttributes FunctionalLayer::computeFromBelief(const std::vector<double>& b,
                                                        double u, double n_z) const {
    FunctionalAttributes f;
    f.traversable = std::clamp(sumProb(b, config_.traversable_classes), 0.0, 1.0);
    f.obstacle    = std::clamp(sumProb(b, config_.obstacle_classes) + u, 0.0, 1.0);
    const bool indoor = config_.environment == Environment::INDOOR;
    f.support = indoor && n_z > config_.normal_z_threshold
        ? std::clamp(sumProb(b, config_.support_classes), 0.0, 1.0) : 0.0;
    f.doorway = indoor ? doorwaySemantic(b) : 0.0;
    f.confidence = b.empty() ? 0.0 : std::clamp(*std::max_element(b.begin(), b.end()), 0.0, 1.0);
    return f;
}

double FunctionalLayer::risk(const FunctionalAttributes& f, double u, bool door_closed, double a) const {
    if (door_closed && config_.environment == Environment::INDOOR) return 1.0;
    if (a < 0.0) a = 1.0 - config_.risk_aversion;
    return std::clamp(1.0 - f.traversable - a * u, 0.0, 1.0);
}

double FunctionalLayer::evidentialCost(const FunctionalAttributes& f,
                                       double u, double delta,
                                       bool door_closed) const {
    // Evidential cost:
    //   C = w_trav(1−f_trav) + w_obs f_obs + w_unc u
    //       + w_conf(1−c) + w_door 1[door=closed].
    // The closed-door term is an indoor affordance.
    bool door_term = door_closed && config_.environment == Environment::INDOOR;
    double cost =
        config_.w_trav * (1.0 - f.traversable) +
        config_.w_obs  * f.obstacle +
        config_.w_unc  * std::clamp(u, 0.0, 1.0) +
        config_.w_conf * (1.0 - f.confidence) +
        config_.w_door * (door_term ? 1.0 : 0.0);
    return std::max(0.0, cost);
}

int8_t FunctionalLayer::costToOccupancy(double cost) const {
    // Normalise by the always-active weights (w_trav, w_obs, w_unc, w_conf).
    // The closed-door term is deliberately excluded from the denominator: it
    // is an additive penalty that pushes the cost past the nominal maximum
    // and saturates at lethal (100). Including it would cap door-free costs
    // below 100 and compress the usable range.
    double max_cost = config_.w_trav + config_.w_obs + config_.w_unc + config_.w_conf;
    if (max_cost < EPSILON) return 0;
    double norm = std::clamp(cost / max_cost, 0.0, 1.0);
    return static_cast<int8_t>(std::lround(100.0 * norm));
}

// =============================================================================
// DoorwayReasoner
// =============================================================================

DoorwayReasoner::DoorwayReasoner() : config_() {}

DoorwayReasoner::DoorwayReasoner(const FunctionalConfig& config) : config_(config) {}

bool DoorwayReasoner::fitPlane(const std::vector<Vector3d>& points, Plane& plane) {
    const size_t n = points.size();
    if (n < 3) {
        return false;  // fewer than three points determine no plane
    }

    Vector3d centroid = Vector3d::Zero();
    for (const auto& p : points) centroid += p;
    centroid /= static_cast<double>(n);

    // Scatter matrix S = Σ (p − c)(p − c)ᵀ. Its eigenvector for the smallest
    // eigenvalue minimises Σ (nᵀ(p − c))², i.e. the total squared distance to
    // the plane — the least-squares plane normal.
    Matrix3d scatter = Matrix3d::Zero();
    for (const auto& p : points) {
        const Vector3d d = p - centroid;
        scatter.noalias() += d * d.transpose();
    }

    Eigen::SelfAdjointEigenSolver<Matrix3d> es(scatter);
    if (es.info() != Eigen::Success) {
        return false;
    }
    const Vector3d& lambda = es.eigenvalues();  // ascending

    // Degeneracy guard. A coincident or collinear set has TWO vanishing
    // eigenvalues, so the smallest eigenvector — and with it the normal — is
    // arbitrary; a plane fitted to a line of voxels would point anywhere.
    // Scale-free test on the middle eigenvalue against the largest.
    if (lambda(2) <= 0.0 || lambda(1) <= 1e-9 * lambda(2)) {
        return false;
    }

    Vector3d normal = es.eigenvectors().col(0);
    const double norm = normal.norm();
    if (norm < EPSILON) {
        return false;
    }
    normal /= norm;

    // Orient into the +z hemisphere (see the header): the eigenvector's sign is
    // arbitrary, and n_z must be the horizontality measure, not ±it. A vertical
    // plane has n_z = 0, so the tie is broken towards +x and then +y to keep
    // the normal of a wall stable from one fit to the next.
    constexpr double kOrientTol = 1e-12;
    const bool flip =
        (normal.z() < -kOrientTol) ||
        (std::abs(normal.z()) <= kOrientTol &&
         (normal.x() < -kOrientTol ||
          (std::abs(normal.x()) <= kOrientTol && normal.y() < -kOrientTol)));
    if (flip) normal = -normal;

    plane.normal = normal;
    plane.d = -normal.dot(centroid);
    return true;
}

DoorState DoorwayReasoner::estimateDoorState(const Plane& door, const Plane& wall,
                                             double vacuity) const {
    // Vacuity guard takes precedence ("unknown" branch).
    if (vacuity > config_.door_vacuity_thresh) {
        return DoorState::UNKNOWN;
    }

    Vector3d n_d = door.normal.normalized();
    Vector3d n_w = wall.normal.normalized();
    double dot = n_d.dot(n_w);

    // Angular deviation θ_d = arccos(|n_d·n_w|) ∈ [0, π/2].
    double theta_d = std::acos(std::clamp(std::abs(dot), 0.0, 1.0));

    // Offset difference with consistent normal orientation: (n,d) and (−n,−d)
    // describe the same plane, so flip the door offset when normals oppose.
    double d_d = (dot < 0.0) ? -door.d : door.d;
    double dist_diff = std::abs(d_d - wall.d);

    bool coplanar = (theta_d < config_.door_theta_thresh) &&
                    (dist_diff < config_.door_dist_thresh);
    return coplanar ? DoorState::CLOSED : DoorState::OPEN;
}

bool DoorwayReasoner::detectWallTraversal(const Plane& wall,
                                          const Vector3d& c0, const Vector3d& c1,
                                          Vector3d& crossing) const {
    // Signed distances.
    double s0 = wall.signedDistance(c0);
    double s1 = wall.signedDistance(c1);

    // Sign change ⇒ the trajectory crossed the wall plane.
    if (s0 * s1 >= 0.0) {
        return false;
    }

    // Linear interpolation of the crossing point.
    double denom = std::abs(s0) + std::abs(s1);
    double t = (denom > EPSILON) ? std::abs(s0) / denom : 0.5;
    crossing = c0 + t * (c1 - c0);
    return true;
}

bool DoorwayReasoner::validateGeometricOpening(double width, double height) const {
    // Doorway-size test: retain only gaps with doorway-like dimensions.
    return width  >= config_.door_width_min  && width  <= config_.door_width_max &&
           height >= config_.door_height_min && height <= config_.door_height_max;
}

double DoorwayReasoner::unifiedDoorScore(double p_door, double traversal_score,
                                         double geometric_score) const {
    // Unified door score: multi-cue fusion of semantic, traversal, geometric.
    double f = config_.w_door_sem  * std::clamp(p_door, 0.0, 1.0) +
               config_.w_door_trav * std::clamp(traversal_score, 0.0, 1.0) +
               config_.w_door_geo  * std::clamp(geometric_score, 0.0, 1.0);
    return std::clamp(f, 0.0, 1.0);
}

} // namespace hesfm
