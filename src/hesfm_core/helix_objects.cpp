/**
 * @file helix_objects.cpp
 * @brief HELIX sparse object landmark layer: class opinions, Kuhn-Munkres
 *        assignment, the landmark map with drift growth, and the per-frame
 *        instance detector. ROS-free, Eigen only.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_objects.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace hesfm {

namespace {

const double kPi = 3.14159265358979323846;

/// Cost used for an infeasible (gated) pair in the assignment matrix.
const double kInfeasibleCost = 1e9;

Eigen::Matrix3d symmetrize(const Eigen::Matrix3d& m) {
    return 0.5 * (m + m.transpose());
}

/// Symmetrise m and raise every eigenvalue below min_eig to min_eig.
Eigen::Matrix3d clampEigenvalues(const Eigen::Matrix3d& m, double min_eig) {
    const Eigen::Matrix3d s = symmetrize(m);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(s);
    if (es.info() != Eigen::Success) {
        return Eigen::Matrix3d::Identity() * std::max(min_eig, 0.0);
    }
    if (es.eigenvalues().minCoeff() >= min_eig) {
        return s;
    }
    const Eigen::Vector3d ev = es.eigenvalues().cwiseMax(min_eig);
    return symmetrize(es.eigenvectors() * ev.asDiagonal() *
                      es.eigenvectors().transpose());
}

/// Wrap an angle to [-pi, pi].
double wrapPi(double a) {
    return a - 2.0 * kPi * std::round(a / (2.0 * kPi));
}

/// Wrap a pi-periodic angle (a line direction) to [0, pi).
double wrapHalfTurn(double a) {
    double r = std::fmod(a, kPi);
    if (r < 0.0) r += kPi;
    if (r >= kPi) r = 0.0;
    return r;
}

/// Move a pi-periodic angle `from` towards `to` by the fraction alpha.
double blendHalfTurn(double from, double to, double alpha) {
    double d = to - from;
    d -= kPi * std::round(d / kPi);
    return wrapHalfTurn(from + alpha * d);
}

/// Raise the vacuity of an opinion to at least `floor` by discounting the
/// singleton masses; the total stays 1.
void floorVacuity(HelixClassOpinion& o, double floor) {
    if (floor <= 0.0 || o.vacuity >= floor) return;
    const double f = std::min(floor, 1.0);
    const double singles = 1.0 - o.vacuity;
    if (singles <= 0.0) {
        o.vacuity = 1.0;
        return;
    }
    const double scale = (1.0 - f) / singles;
    for (double& m : o.masses) m *= scale;
    o.vacuity = f;
}

}  // namespace

// =============================================================================
// HelixClassOpinion
// =============================================================================

HelixClassOpinion::HelixClassOpinion(int num_classes)
    : masses(static_cast<size_t>(std::max(num_classes, 0)), 0.0), vacuity(1.0) {}

HelixClassOpinion HelixClassOpinion::vacuous(int num_classes) {
    return HelixClassOpinion(num_classes);
}

HelixClassOpinion HelixClassOpinion::simple(int num_classes, int class_id,
                                            double mass) {
    HelixClassOpinion o(num_classes);
    if (class_id < 0 || class_id >= o.numClasses() || !std::isfinite(mass)) {
        return o;
    }
    const double m = std::min(std::max(mass, 0.0), 1.0);
    o.masses[static_cast<size_t>(class_id)] = m;
    o.vacuity = 1.0 - m;
    return o;
}

double HelixClassOpinion::mass(int c) const {
    if (c < 0 || c >= numClasses()) return 0.0;
    return masses[static_cast<size_t>(c)];
}

double HelixClassOpinion::total() const {
    double s = vacuity;
    for (double m : masses) s += m;
    return s;
}

int HelixClassOpinion::dominantClass() const {
    int best = -1;
    double best_mass = 0.0;
    for (int c = 0; c < numClasses(); ++c) {
        if (masses[static_cast<size_t>(c)] > best_mass) {
            best_mass = masses[static_cast<size_t>(c)];
            best = c;
        }
    }
    return best;
}

double HelixClassOpinion::confidence() const {
    return mass(dominantClass());
}

void HelixClassOpinion::normalize() {
    bool finite = std::isfinite(vacuity);
    for (double m : masses) finite = finite && std::isfinite(m);
    if (!finite) {
        std::fill(masses.begin(), masses.end(), 0.0);
        vacuity = 1.0;
        return;
    }
    vacuity = std::max(vacuity, 0.0);
    for (double& m : masses) m = std::max(m, 0.0);
    const double s = total();
    if (s <= 1e-300) {
        std::fill(masses.begin(), masses.end(), 0.0);
        vacuity = 1.0;
        return;
    }
    if (std::abs(s - 1.0) > 1e-12) {
        for (double& m : masses) m /= s;
        vacuity /= s;
    }
}

HelixClassOpinion dempsterCombine(const HelixClassOpinion& a_in,
                                  const HelixClassOpinion& b_in,
                                  double* conflict) {
    HelixClassOpinion a = a_in;
    HelixClassOpinion b = b_in;
    a.normalize();
    b.normalize();
    const size_t n = std::max(a.masses.size(), b.masses.size());
    a.masses.resize(n, 0.0);
    b.masses.resize(n, 0.0);

    double sa = 0.0, sb = 0.0, dot = 0.0;
    for (size_t c = 0; c < n; ++c) {
        sa += a.masses[c];
        sb += b.masses[c];
        dot += a.masses[c] * b.masses[c];
    }
    const double k = std::min(std::max(sa * sb - dot, 0.0), 1.0);
    if (conflict) *conflict = k;

    const double norm = 1.0 - k;
    if (norm < 1e-12) {
        // Total conflict: Dempster's rule is undefined. Keep the prior.
        if (conflict) *conflict = 1.0;
        return a;
    }

    HelixClassOpinion out;
    out.masses.resize(n, 0.0);
    for (size_t c = 0; c < n; ++c) {
        out.masses[c] = (a.masses[c] * b.masses[c] + a.masses[c] * b.vacuity +
                         a.vacuity * b.masses[c]) / norm;
    }
    out.vacuity = a.vacuity * b.vacuity / norm;
    out.normalize();
    return out;
}

// =============================================================================
// Kuhn-Munkres assignment
// =============================================================================

std::vector<int> solveAssignment(const Eigen::MatrixXd& cost, double* total_cost) {
    const int rows = static_cast<int>(cost.rows());
    const int cols = static_cast<int>(cost.cols());
    std::vector<int> assignment(static_cast<size_t>(std::max(rows, 0)), -1);
    if (total_cost) *total_cost = 0.0;
    if (rows == 0 || cols == 0) return assignment;

    // The algorithm needs n <= m: work on the transpose when rows > cols.
    const bool transposed = rows > cols;
    const int n = transposed ? cols : rows;
    const int m = transposed ? rows : cols;
    const double kClamp = 1e12;
    auto at = [&](int i, int j) {
        const double c = transposed ? cost(j, i) : cost(i, j);
        if (!std::isfinite(c)) return kClamp;
        return std::min(std::max(c, -kClamp), kClamp);
    };

    const double inf = std::numeric_limits<double>::infinity();
    // 1-based potentials; p[j] = row matched to column j (0 = none).
    std::vector<double> u(static_cast<size_t>(n) + 1, 0.0);
    std::vector<double> v(static_cast<size_t>(m) + 1, 0.0);
    std::vector<int> p(static_cast<size_t>(m) + 1, 0);
    std::vector<int> way(static_cast<size_t>(m) + 1, 0);
    std::vector<double> minv(static_cast<size_t>(m) + 1);
    std::vector<char> used(static_cast<size_t>(m) + 1);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), inf);
        std::fill(used.begin(), used.end(), 0);
        do {
            used[static_cast<size_t>(j0)] = 1;
            const int i0 = p[static_cast<size_t>(j0)];
            double delta = inf;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                const size_t sj = static_cast<size_t>(j);
                if (used[sj]) continue;
                const double cur = at(i0 - 1, j - 1) - u[static_cast<size_t>(i0)] - v[sj];
                if (cur < minv[sj]) {
                    minv[sj] = cur;
                    way[sj] = j0;
                }
                if (minv[sj] < delta) {
                    delta = minv[sj];
                    j1 = j;
                }
            }
            for (int j = 0; j <= m; ++j) {
                const size_t sj = static_cast<size_t>(j);
                if (used[sj]) {
                    u[static_cast<size_t>(p[sj])] += delta;
                    v[sj] -= delta;
                } else {
                    minv[sj] -= delta;
                }
            }
            j0 = j1;
        } while (p[static_cast<size_t>(j0)] != 0);
        do {
            const int j1 = way[static_cast<size_t>(j0)];
            p[static_cast<size_t>(j0)] = p[static_cast<size_t>(j1)];
            j0 = j1;
        } while (j0 != 0);
    }

    double total = 0.0;
    for (int j = 1; j <= m; ++j) {
        const int i = p[static_cast<size_t>(j)];
        if (i == 0) continue;
        const int r = transposed ? j - 1 : i - 1;
        const int c = transposed ? i - 1 : j - 1;
        assignment[static_cast<size_t>(r)] = c;
        total += cost(r, c);
    }
    if (total_cost) *total_cost = total;
    return assignment;
}

// =============================================================================
// HelixSensorView
// =============================================================================

HelixSensorView HelixSensorView::fromYaw(const Eigen::Vector3d& position,
                                         double yaw) {
    HelixSensorView view;
    view.position = position;
    const double c = std::cos(yaw), s = std::sin(yaw);
    view.rotation << c, -s, 0.0,
                     s,  c, 0.0,
                     0.0, 0.0, 1.0;
    return view;
}

HelixSensorView HelixSensorView::fromOptical(const Eigen::Vector3d& position,
                                             const Eigen::Matrix3d& R_map_optical) {
    HelixSensorView view;
    view.position = position;
    view.rotation.col(0) = R_map_optical.col(2);    // forward = optical +z
    view.rotation.col(1) = -R_map_optical.col(0);   // left    = optical -x
    view.rotation.col(2) = -R_map_optical.col(1);   // up      = optical -y
    return view;
}

bool HelixSensorView::contains(const Eigen::Vector3d& p, double angle_margin,
                               double range_margin) const {
    const Eigen::Vector3d d = p - position;
    const double range = d.norm();
    if (!std::isfinite(range)) return false;
    if (range < min_range + range_margin || range > max_range - range_margin) {
        return false;
    }
    const Eigen::Vector3d local = rotation.transpose() * d;
    const double azimuth = std::atan2(local.y(), local.x());
    const double elevation = std::atan2(local.z(), std::hypot(local.x(), local.y()));
    return std::abs(azimuth) <= 0.5 * horizontal_fov - angle_margin &&
           std::abs(elevation) <= 0.5 * vertical_fov - angle_margin;
}

// =============================================================================
// HelixObjectMap
// =============================================================================

HelixObjectMap::HelixObjectMap() : HelixObjectMap(HelixObjectMapConfig()) {}

HelixObjectMap::HelixObjectMap(const HelixObjectMapConfig& config)
    : config_(config) {}

void HelixObjectMap::clear() {
    tracks_.clear();
    next_id_ = 1;
    odometer_ = 0.0;
}

void HelixObjectMap::addDrift(const Eigen::Matrix3d& Q, double s2psi,
                              const Eigen::Vector3d& robot_position) {
    for (HelixObjectTrack& t : tracks_) {
        // J = z_hat x (mu - p): heading error moves the landmark sideways,
        // in proportion to the lever arm.
        const Eigen::Vector3d J(-(t.position.y() - robot_position.y()),
                                t.position.x() - robot_position.x(), 0.0);
        t.D += Q + s2psi * J * J.transpose();
    }
}

bool HelixObjectMap::addOdometryIncrement(const Eigen::Vector3d& robot_position,
                                          const Eigen::Vector3d& delta_position,
                                          double delta_yaw, double dt) {
    if (!robot_position.allFinite() || !delta_position.allFinite() ||
        !std::isfinite(delta_yaw) || !std::isfinite(dt)) {
        return false;
    }
    const double step = delta_position.norm();
    if (step > config_.max_step_m) return false;

    const double ds = std::hypot(delta_position.x(), delta_position.y());
    const double dz = std::abs(delta_position.z());
    const double dpsi = std::abs(wrapPi(delta_yaw));
    const double dts = std::max(dt, 0.0);

    Eigen::Matrix3d Q = Eigen::Matrix3d::Zero();
    Q(0, 0) = config_.q_xy * ds + config_.q_t * dts;
    Q(1, 1) = config_.q_xy * ds + config_.q_t * dts;
    Q(2, 2) = config_.q_z * (ds + dz) + config_.q_t * dts;
    const double s2psi = config_.q_psi_s * ds + config_.q_psi_r * dpsi +
                         config_.q_psi_t * dts;

    addDrift(Q, s2psi, robot_position);
    odometer_ += step;
    return true;
}

bool HelixObjectMap::addOdometryCovarianceIncrement(
    const Eigen::Matrix3d& dSigma_pp, double dsigma_psi2,
    const Eigen::Vector3d& robot_position, double distance_m) {
    if (!dSigma_pp.allFinite() || !std::isfinite(dsigma_psi2) ||
        !robot_position.allFinite() || !std::isfinite(distance_m)) {
        return false;
    }
    const double step = std::max(distance_m, 0.0);
    if (step > config_.max_step_m) return false;

    // The difference of two covariance matrices need not be PSD.
    const Eigen::Matrix3d Q = clampEigenvalues(dSigma_pp, 0.0);
    addDrift(Q, std::max(dsigma_psi2, 0.0), robot_position);
    odometer_ += step;
    return true;
}

bool HelixObjectMap::classCompatible(int landmark_class, int detection_class) const {
    if (!config_.require_class_match) return true;
    if (landmark_class < 0 || detection_class < 0) return true;  // unknown
    if (landmark_class == detection_class) return true;
    for (const std::vector<int>& group : config_.merge_groups) {
        const bool has_l = std::find(group.begin(), group.end(), landmark_class) != group.end();
        const bool has_d = std::find(group.begin(), group.end(), detection_class) != group.end();
        if (has_l && has_d) return true;
    }
    return false;
}

HelixObjectUpdateResult HelixObjectMap::update(
    const std::vector<ObjectDetection>& detections, double now_sec,
    const HelixSensorView& view, const HelixVisibilityFn& visible) {
    return updateImpl(detections, now_sec, &view, visible);
}

HelixObjectUpdateResult HelixObjectMap::update(
    const std::vector<ObjectDetection>& detections, double now_sec) {
    return updateImpl(detections, now_sec, nullptr, nullptr);
}

HelixObjectUpdateResult HelixObjectMap::updateImpl(
    const std::vector<ObjectDetection>& detections, double now_sec,
    const HelixSensorView* view, const HelixVisibilityFn& visible) {
    HelixObjectUpdateResult result;
    result.detection_landmark.assign(detections.size(), -1);

    const double floor_var = config_.sigma_min * config_.sigma_min;
    const size_t num_tracks = tracks_.size();

    // ---- valid detections -------------------------------------------------------
    std::vector<int> det_index;        // index into `detections`
    std::vector<Eigen::Matrix3d> det_R;
    std::vector<int> det_class;
    for (size_t i = 0; i < detections.size(); ++i) {
        const ObjectDetection& d = detections[i];
        if (!d.centroid.allFinite() || !d.R.allFinite()) continue;
        det_index.push_back(static_cast<int>(i));
        det_R.push_back(clampEigenvalues(d.R, 1e-12));
        det_class.push_back(d.class_id >= 0 ? d.class_id : d.opinion.dominantClass());
    }
    const int M = static_cast<int>(det_index.size());

    // ---- gated cost: squared Mahalanobis distance with S = P + D + R ------------
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Eigen::MatrixXd d2 = Eigen::MatrixXd::Constant(M, static_cast<int>(num_tracks), nan);
    std::vector<char> track_candidate(num_tracks, 0);
    for (int i = 0; i < M; ++i) {
        const ObjectDetection& d = detections[static_cast<size_t>(det_index[static_cast<size_t>(i)])];
        for (size_t j = 0; j < num_tracks; ++j) {
            const HelixObjectTrack& t = tracks_[j];
            if (!classCompatible(t.opinion.dominantClass(), det_class[static_cast<size_t>(i)])) {
                continue;
            }
            const Eigen::Vector3d nu = d.centroid - t.position;
            if (config_.max_association_distance > 0.0 &&
                nu.norm() > config_.max_association_distance) {
                continue;
            }
            const Eigen::Matrix3d S = t.P + t.D + det_R[static_cast<size_t>(i)];
            const double m2 = nu.dot(S.ldlt().solve(nu));
            if (!std::isfinite(m2) || m2 > config_.chi2_gate) continue;
            d2(i, static_cast<int>(j)) = m2;
            track_candidate[j] = 1;
        }
    }

    // ---- optimal assignment --------------------------------------------------------
    // Columns: the candidate landmarks (ascending id), then one "unassigned"
    // column per detection at the gate cost, so a detection is never forced
    // onto a landmark outside its gate.
    std::vector<size_t> cols;
    for (size_t j = 0; j < num_tracks; ++j) {
        if (track_candidate[j]) cols.push_back(j);
    }
    const int Nc = static_cast<int>(cols.size());
    std::vector<int> det_track(static_cast<size_t>(M), -1);  // index into tracks_
    if (M > 0 && Nc > 0) {
        Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(M, Nc + M, kInfeasibleCost);
        for (int i = 0; i < M; ++i) {
            for (int c = 0; c < Nc; ++c) {
                const double m2 = d2(i, static_cast<int>(cols[static_cast<size_t>(c)]));
                if (std::isfinite(m2)) cost(i, c) = m2;
            }
            for (int k = 0; k < M; ++k) cost(i, Nc + k) = config_.chi2_gate;
        }
        const std::vector<int> assignment = solveAssignment(cost);
        for (int i = 0; i < M; ++i) {
            const int c = assignment[static_cast<size_t>(i)];
            if (c < 0 || c >= Nc) continue;
            const size_t j = cols[static_cast<size_t>(c)];
            if (std::isfinite(d2(i, static_cast<int>(j)))) {
                det_track[static_cast<size_t>(i)] = static_cast<int>(j);
            }
        }
    }

    // ---- fuse matched detections ---------------------------------------------------
    std::vector<char> track_matched(num_tracks, 0);
    std::vector<int> unmatched;  // positions in det_index
    for (int i = 0; i < M; ++i) {
        const size_t si = static_cast<size_t>(i);
        if (det_track[si] < 0) {
            unmatched.push_back(i);
            continue;
        }
        const size_t di = static_cast<size_t>(det_index[si]);
        const ObjectDetection& d = detections[di];
        HelixObjectTrack& t = tracks_[static_cast<size_t>(det_track[si])];
        track_matched[static_cast<size_t>(det_track[si])] = 1;
        result.detection_landmark[di] = static_cast<int64_t>(t.id);

        // Consecutive frames from one viewpoint are correlated: fuse a
        // landmark at most once per min_update_interval.
        const double since = now_sec - t.last_seen;
        if (since >= 0.0 && since < config_.min_update_interval - 1e-9) {
            ++result.num_rate_limited;
            continue;
        }

        const Eigen::Matrix3d& R = det_R[si];
        const Eigen::Matrix3d P_minus = t.P + t.D;
        const Eigen::Matrix3d S = P_minus + R;
        const Eigen::Vector3d nu = d.centroid - t.position;
        const Eigen::Matrix3d K = P_minus * S.inverse();

        HelixAssociationEvent ev;
        ev.landmark_id = t.id;
        ev.detection_index = static_cast<int>(di);
        ev.innovation = nu;
        ev.S = S;
        ev.D_before = t.D;
        ev.mahalanobis2 = d2(i, det_track[si]);
        ev.max_drift_var = t.D.diagonal().maxCoeff();
        ev.max_published_var = P_minus.diagonal().maxCoeff();
        ev.loop_closure = ev.max_drift_var > config_.loop_closure_drift_var;

        // EKF position update (H = I), Joseph form.
        t.position += K * nu;
        const Eigen::Matrix3d IK = Eigen::Matrix3d::Identity() - K;
        t.P = clampEigenvalues(IK * P_minus * IK.transpose() + K * R * K.transpose(),
                               floor_var);
        t.D.setZero();

        // Class fusion with Dempster's rule.
        t.opinion = dempsterCombine(t.opinion, d.opinion);
        floorVacuity(t.opinion, config_.class_theta_floor);

        // Shape: majority type, smoothed dimensions and yaw.
        const size_t shape_idx = std::min<size_t>(static_cast<size_t>(d.shape), 2);
        ++t.shape_votes[shape_idx];
        size_t best_shape = 0;
        for (size_t s = 1; s < 3; ++s) {
            if (t.shape_votes[s] > t.shape_votes[best_shape]) best_shape = s;
        }
        t.shape = static_cast<HelixShape>(best_shape);
        const double a = std::min(std::max(config_.shape_smoothing, 0.0), 1.0);
        if (d.dimensions.allFinite()) {
            t.dimensions = (1.0 - a) * t.dimensions + a * d.dimensions;
        }
        if (std::isfinite(d.yaw)) {
            t.yaw = blendHalfTurn(t.yaw, d.yaw, a);
        }

        ++t.num_observations;
        t.consecutive_misses = 0;
        t.existence_logodds = std::min(t.existence_logodds + config_.logodds_hit,
                                       config_.logodds_max);
        t.last_seen = now_sec;
        t.odometer_at_seen = odometer_;

        if (t.state == HelixTrackState::STALE &&
            t.existence_logodds >= config_.stale_logodds) {
            t.state = HelixTrackState::CONFIRMED;
        } else if (t.state == HelixTrackState::TENTATIVE &&
                   static_cast<int>(t.num_observations) >= config_.min_observations) {
            t.state = HelixTrackState::CONFIRMED;
        }
        ev.confirmed = t.state == HelixTrackState::CONFIRMED;
        result.events.push_back(ev);
    }

    // ---- misses ----------------------------------------------------------------------
    // Only a landmark that should have been visible loses existence. Being
    // out of view never counts, and a confirmed landmark is never deleted.
    std::vector<char> remove(num_tracks, 0);
    bool any_removed = false;
    if (view != nullptr) {
        for (size_t j = 0; j < num_tracks; ++j) {
            HelixObjectTrack& t = tracks_[j];
            if (track_matched[j] || t.state == HelixTrackState::STALE) continue;
            if (!view->contains(t.position, config_.view_angle_margin,
                                config_.view_range_margin)) {
                continue;
            }
            const double since_seen = now_sec - t.last_seen;
            const double since_miss = now_sec - t.last_miss;
            const double gap = config_.min_update_interval - 1e-9;
            if ((since_seen >= 0.0 && since_seen < gap) ||
                (since_miss >= 0.0 && since_miss < gap)) {
                continue;
            }
            if (visible && !visible(toLandmark(t))) continue;

            ++t.num_misses;
            ++t.consecutive_misses;
            t.existence_logodds = std::max(t.existence_logodds - config_.logodds_miss,
                                           config_.logodds_min);
            t.last_miss = now_sec;
            result.missed_ids.push_back(t.id);

            if (t.state == HelixTrackState::CONFIRMED &&
                t.existence_logodds < config_.stale_logodds) {
                t.state = HelixTrackState::STALE;
                result.stale_ids.push_back(t.id);
            } else if (t.state == HelixTrackState::TENTATIVE &&
                       config_.tentative_max_misses > 0 &&
                       static_cast<int>(t.consecutive_misses) >= config_.tentative_max_misses) {
                remove[j] = 1;
                any_removed = true;
                result.removed_ids.push_back(t.id);
            }
        }
    }
    if (any_removed) {
        std::vector<HelixObjectTrack> kept;
        kept.reserve(tracks_.size());
        for (size_t j = 0; j < num_tracks; ++j) {
            if (!remove[j]) kept.push_back(tracks_[j]);
        }
        tracks_.swap(kept);
    }

    // ---- new landmarks from unmatched detections ------------------------------------
    for (int i : unmatched) {
        const size_t si = static_cast<size_t>(i);
        const size_t di = static_cast<size_t>(det_index[si]);
        const ObjectDetection& d = detections[di];

        HelixObjectTrack t;
        t.id = next_id_++;
        t.position = d.centroid;
        t.P = clampEigenvalues(det_R[si], floor_var);
        t.D.setZero();
        t.opinion = d.opinion;
        t.opinion.normalize();
        floorVacuity(t.opinion, config_.class_theta_floor);
        t.shape = static_cast<HelixShape>(std::min<size_t>(static_cast<size_t>(d.shape), 2));
        ++t.shape_votes[static_cast<size_t>(t.shape)];
        t.dimensions = d.dimensions.allFinite() ? d.dimensions : Eigen::Vector3d::Zero();
        t.yaw = std::isfinite(d.yaw) ? wrapHalfTurn(d.yaw) : 0.0;
        t.num_observations = 1;
        t.existence_logodds = std::min(config_.logodds_hit, config_.logodds_max);
        t.first_seen = now_sec;
        t.last_seen = now_sec;
        t.last_miss = -std::numeric_limits<double>::infinity();
        t.odometer_at_seen = odometer_;
        t.state = config_.min_observations <= 1 ? HelixTrackState::CONFIRMED
                                                : HelixTrackState::TENTATIVE;
        result.detection_landmark[di] = static_cast<int64_t>(t.id);
        result.new_ids.push_back(t.id);
        tracks_.push_back(t);
    }

    return result;
}

HelixLandmark HelixObjectMap::toLandmark(const HelixObjectTrack& t) const {
    HelixLandmark lm;
    lm.id = t.id;
    lm.position = t.position;
    lm.position_cov = t.publishedCovariance();
    lm.class_id = t.opinion.dominantClass();
    lm.class_confidence = t.opinion.confidence();
    lm.class_vacuity = t.opinion.vacuity;
    lm.shape = t.shape;
    lm.dimensions = t.dimensions;
    lm.last_seen = t.last_seen;
    lm.num_observations = t.num_observations;
    lm.confirmed = t.state == HelixTrackState::CONFIRMED;
    lm.distance_since_seen = std::max(odometer_ - t.odometer_at_seen, 0.0);
    return lm;
}

HelixLandmarkList HelixObjectMap::landmarks() const {
    HelixLandmarkList out;
    for (const HelixObjectTrack& t : tracks_) {  // already sorted by id
        if (t.state == HelixTrackState::CONFIRMED) out.push_back(toLandmark(t));
    }
    return out;
}

const HelixObjectTrack* HelixObjectMap::findTrack(uint32_t id) const {
    auto it = std::lower_bound(
        tracks_.begin(), tracks_.end(), id,
        [](const HelixObjectTrack& t, uint32_t v) { return t.id < v; });
    if (it == tracks_.end() || it->id != id) return nullptr;
    return &*it;
}

size_t HelixObjectMap::numConfirmed() const {
    size_t n = 0;
    for (const HelixObjectTrack& t : tracks_) {
        if (t.state == HelixTrackState::CONFIRMED) ++n;
    }
    return n;
}

}  // namespace hesfm
