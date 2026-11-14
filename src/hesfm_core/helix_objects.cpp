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

    // ---- loop-closure correction (CORRECT_ROBOT) -----------------------------------
    // One robot correction per frame, from the fused association with the
    // largest accumulated drift. Landmarks last seen after the anchor were
    // mapped in an already drifted frame: they move with the robot, in
    // proportion to the share of the anchor's drift path travelled by then.
    const auto rateLimited = [&](const HelixObjectTrack& t) {
        const double since = now_sec - t.last_seen;
        return since >= 0.0 && since < config_.min_update_interval - 1e-9;
    };
    int anchor = -1;  // position in det_index
    Eigen::Vector3d correction = Eigen::Vector3d::Zero();
    std::vector<double> track_follow(num_tracks, 0.0);  // w_j per track
    if (config_.loop_closure_mode == HelixLoopClosureMode::CORRECT_ROBOT) {
        double best_drift = 0.0;
        for (int i = 0; i < M; ++i) {
            const size_t si = static_cast<size_t>(i);
            if (det_track[si] < 0) continue;
            const HelixObjectTrack& t = tracks_[static_cast<size_t>(det_track[si])];
            if (rateLimited(t)) continue;
            const double drift = t.D.diagonal().maxCoeff();
            // Strict: no drift, no correction.
            if (drift > best_drift && drift > config_.correct_robot_min_drift_var) {
                best_drift = drift;
                anchor = i;
            }
        }
        if (anchor >= 0) {
            const size_t sa = static_cast<size_t>(anchor);
            const size_t ja = static_cast<size_t>(det_track[sa]);
            const HelixObjectTrack& a = tracks_[ja];
            const ObjectDetection& d = detections[static_cast<size_t>(det_index[sa])];
            const Eigen::Matrix3d S = a.P + a.D + det_R[sa];
            const Eigen::Matrix3d S_inv = S.inverse();
            correction = a.D * S_inv * (d.centroid - a.position);
            result.has_robot_correction = true;
            result.robot_correction = correction;
            result.robot_correction_cov = symmetrize(a.D - a.D * S_inv * a.D);
            result.robot_correction_landmark = a.id;

            const double span = odometer_ - a.odometer_at_seen;
            for (size_t j = 0; j < num_tracks; ++j) {
                if (j == ja || !(span > 1e-9)) continue;
                const double w = (tracks_[j].odometer_at_seen - a.odometer_at_seen) / span;
                track_follow[j] = std::min(std::max(w, 0.0), 1.0);
                tracks_[j].position -= track_follow[j] * correction;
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
        const size_t ti = static_cast<size_t>(det_track[si]);
        HelixObjectTrack& t = tracks_[ti];
        track_matched[ti] = 1;
        result.detection_landmark[di] = static_cast<int64_t>(t.id);

        // Consecutive frames from one viewpoint are correlated: fuse a
        // landmark at most once per min_update_interval.
        if (rateLimited(t)) {
            ++result.num_rate_limited;
            continue;
        }

        const bool is_anchor = (i == anchor);
        const Eigen::Matrix3d& R = det_R[si];
        const Eigen::Matrix3d P_minus = t.P + t.D;
        const Eigen::Matrix3d S = P_minus + R;
        const Eigen::Matrix3d S_inv = S.inverse();
        const Eigen::Matrix3d K = P_minus * S_inv;
        // Innovation against the stored landmark as it was before this
        // update (any shift of this frame's robot correction undone).
        const Eigen::Vector3d shift = -track_follow[ti] * correction;
        const Eigen::Vector3d nu = d.centroid - (t.position - shift);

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
        ev.anchor = is_anchor;
        ev.prior_shift = shift;

        // EKF position update (H = I), Joseph form. The covariance is that
        // of the landmark relative to the robot and is the same in both
        // loop-closure modes; the modes differ in who moves.
        if (is_anchor) {
            ev.robot_share = correction;  // D S^-1 nu
            ev.landmark_share = t.P * S_inv * nu;
            ev.measurement_share = R * S_inv * nu;
            ev.robot_share_cov = result.robot_correction_cov;
        } else {
            // Detection against the corrected robot position.
            ev.robot_share = (1.0 - track_follow[ti]) * correction;
            const Eigen::Vector3d residual = nu - ev.robot_share;
            ev.landmark_share = K * residual;
            ev.measurement_share = R * S_inv * residual;
        }
        t.position += ev.landmark_share;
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

    // ---- partial views ---------------------------------------------------------------
    // A clipped view of a known object (field-of-view border, occlusion) has a
    // shifted centroid and can fail the gate of a well-localized landmark. It
    // must not start a duplicate landmark, and the landmark was seen, so it
    // gets no miss either.
    std::vector<char> suppressed(static_cast<size_t>(M), 0);
    if (config_.birth_overlap_margin >= 0.0) {
        for (int i : unmatched) {
            const size_t si = static_cast<size_t>(i);
            const ObjectDetection& d = detections[static_cast<size_t>(det_index[si])];
            for (size_t j = 0; j < num_tracks; ++j) {
                const HelixObjectTrack& t = tracks_[j];
                if (!classCompatible(t.opinion.dominantClass(), det_class[si])) continue;
                // `correction` is zero unless this frame corrected the robot.
                const Eigen::Vector3d rel = d.centroid - correction - t.position;
                const double c = std::cos(t.yaw), s = std::sin(t.yaw);
                const Eigen::Vector3d local(c * rel.x() + s * rel.y(),
                                            -s * rel.x() + c * rel.y(), rel.z());
                const Eigen::Vector3d half = 0.5 * t.dimensions +
                    Eigen::Vector3d::Constant(config_.birth_overlap_margin);
                if ((local.cwiseAbs().array() <= half.array()).all()) {
                    suppressed[si] = 1;
                    track_matched[j] = 1;
                    break;
                }
            }
            if (suppressed[si]) ++result.num_suppressed_births;
        }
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
        if (suppressed[si]) continue;
        const size_t di = static_cast<size_t>(det_index[si]);
        const ObjectDetection& d = detections[di];

        HelixObjectTrack t;
        t.id = next_id_++;
        t.position = d.centroid - correction;  // in the corrected robot frame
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

// =============================================================================
// Shape fitting
// =============================================================================

namespace {

struct Pt2 {
    double x = 0.0;
    double y = 0.0;
};

double cross2(const Pt2& o, const Pt2& a, const Pt2& b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/// Convex hull (Andrew's monotone chain), counter-clockwise, starting at the
/// lexicographically smallest point. Fewer than 3 distinct points are
/// returned as they are.
std::vector<Pt2> convexHull(std::vector<Pt2> pts) {
    std::sort(pts.begin(), pts.end(), [](const Pt2& a, const Pt2& b) {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(),
                          [](const Pt2& a, const Pt2& b) {
                              return a.x == b.x && a.y == b.y;
                          }),
              pts.end());
    const size_t n = pts.size();
    if (n < 3) return pts;

    std::vector<Pt2> hull(2 * n);
    size_t k = 0;
    for (size_t i = 0; i < n; ++i) {
        while (k >= 2 && cross2(hull[k - 2], hull[k - 1], pts[i]) <= 0.0) --k;
        hull[k++] = pts[i];
    }
    const size_t lower = k + 1;
    for (size_t i = n - 1; i > 0; --i) {
        while (k >= lower && cross2(hull[k - 2], hull[k - 1], pts[i - 1]) <= 0.0) --k;
        hull[k++] = pts[i - 1];
    }
    hull.resize(k - 1);
    return hull;
}

/// Rectangle in xy: centre, yaw of the long side in [0, pi), side lengths.
struct Rect2 {
    double cx = 0.0;
    double cy = 0.0;
    double yaw = 0.0;
    double length = 0.0;
    double width = 0.0;
};

/// Bounding rectangle of pts with one side along `angle`.
Rect2 orientedExtent(const std::vector<Pt2>& pts, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    double min_e = std::numeric_limits<double>::infinity(), max_e = -min_e;
    double min_n = min_e, max_n = -min_e;
    for (const Pt2& p : pts) {
        const double e = c * p.x + s * p.y;
        const double n = -s * p.x + c * p.y;
        min_e = std::min(min_e, e);
        max_e = std::max(max_e, e);
        min_n = std::min(min_n, n);
        max_n = std::max(max_n, n);
    }
    const double ce = 0.5 * (min_e + max_e), cn = 0.5 * (min_n + max_n);
    const double a = max_e - min_e, b = max_n - min_n;
    Rect2 r;
    r.cx = c * ce - s * cn;
    r.cy = s * ce + c * cn;
    if (a >= b) {
        r.length = a;
        r.width = b;
        r.yaw = wrapHalfTurn(angle);
    } else {
        r.length = b;
        r.width = a;
        r.yaw = wrapHalfTurn(angle + 0.5 * kPi);
    }
    return r;
}

/// Minimum-area bounding rectangle of a convex hull: one side of the optimum
/// is collinear with a hull edge, so every edge direction is tried.
Rect2 minAreaRect(const std::vector<Pt2>& hull) {
    Rect2 best = orientedExtent(hull, 0.0);
    if (hull.size() < 2) return best;
    double best_area = std::numeric_limits<double>::infinity();
    const size_t edges = hull.size() == 2 ? 1 : hull.size();
    for (size_t i = 0; i < edges; ++i) {
        const Pt2& p = hull[i];
        const Pt2& q = hull[(i + 1) % hull.size()];
        const double dx = q.x - p.x, dy = q.y - p.y;
        if (dx * dx + dy * dy < 1e-24) continue;
        const Rect2 r = orientedExtent(hull, std::atan2(dy, dx));
        const double area = r.length * r.width;
        if (area < best_area - 1e-15) {
            best_area = area;
            best = r;
        }
    }
    return best;
}

}  // namespace

HelixShapeFit fitGravityAlignedShape(const std::vector<Eigen::Vector3d>& points,
                                     HelixShape shape, double min_dimension) {
    HelixShapeFit fit;
    fit.shape = shape;
    if (points.empty()) return fit;

    std::vector<Pt2> xy;
    xy.reserve(points.size());
    double min_z = std::numeric_limits<double>::infinity(), max_z = -min_z;
    double mean_x = 0.0, mean_y = 0.0;
    for (const Eigen::Vector3d& p : points) {
        if (!p.allFinite()) return fit;
        Pt2 q;
        q.x = p.x();
        q.y = p.y();
        xy.push_back(q);
        mean_x += p.x();
        mean_y += p.y();
        min_z = std::min(min_z, p.z());
        max_z = std::max(max_z, p.z());
    }
    mean_x /= static_cast<double>(points.size());
    mean_y /= static_cast<double>(points.size());

    const std::vector<Pt2> hull = convexHull(xy);
    const double floor_dim = std::max(min_dimension, 0.0);
    const double height = max_z - min_z;

    Rect2 rect;
    if (shape == HelixShape::ELLIPSOID) {
        // Yaw of the principal axis from the 2D covariance. Only the angle
        // is used, so no eigenvector sign or handedness can leak out.
        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (const Pt2& q : xy) {
            const double dx = q.x - mean_x, dy = q.y - mean_y;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        const double angle = (std::abs(sxy) < 1e-300 && std::abs(sxx - syy) < 1e-300)
                                 ? 0.0
                                 : 0.5 * std::atan2(2.0 * sxy, sxx - syy);
        rect = orientedExtent(hull, angle);
    } else {
        rect = minAreaRect(hull);
    }

    fit.center = Eigen::Vector3d(rect.cx, rect.cy, 0.5 * (min_z + max_z));
    if (shape == HelixShape::CYLINDER) {
        const double diameter = 0.5 * (rect.length + rect.width);
        fit.dimensions = Eigen::Vector3d(diameter, diameter, height);
        fit.yaw = 0.0;
    } else {
        fit.dimensions = Eigen::Vector3d(rect.length, rect.width, height);
        fit.yaw = rect.yaw;
    }
    fit.dimensions = fit.dimensions.cwiseMax(floor_dim);

    const double c = std::cos(fit.yaw), s = std::sin(fit.yaw);
    fit.rotation << c, -s, 0.0,
                    s,  c, 0.0,
                    0.0, 0.0, 1.0;
    fit.valid = fit.center.allFinite() && fit.dimensions.allFinite();
    return fit;
}

// =============================================================================
// HelixObjectDetector
// =============================================================================

namespace {

/// Voxel indices are packed into 21 bits each (+-104 km at 0.1 m).
const int64_t kVoxelOffset = int64_t(1) << 20;

uint64_t packVoxel(int64_t ix, int64_t iy, int64_t iz) {
    return (static_cast<uint64_t>(ix + kVoxelOffset) << 42) |
           (static_cast<uint64_t>(iy + kVoxelOffset) << 21) |
           static_cast<uint64_t>(iz + kVoxelOffset);
}

void unpackVoxel(uint64_t key, int64_t& ix, int64_t& iy, int64_t& iz) {
    const uint64_t mask = (uint64_t(1) << 21) - 1;
    ix = static_cast<int64_t>((key >> 42) & mask) - kVoxelOffset;
    iy = static_cast<int64_t>((key >> 21) & mask) - kVoxelOffset;
    iz = static_cast<int64_t>(key & mask) - kVoxelOffset;
}

/// One candidate point: its class group, voxel and index in the input.
struct VoxelItem {
    int group = 0;
    uint64_t key = 0;
    uint32_t index = 0;
};

}  // namespace

HelixObjectDetector::HelixObjectDetector()
    : HelixObjectDetector(HelixObjectDetectorConfig()) {}

HelixObjectDetector::HelixObjectDetector(const HelixObjectDetectorConfig& config)
    : config_(config) {
    if (config_.num_classes < 0) config_.num_classes = 0;
    if (!(config_.cluster_voxel > 0.0)) config_.cluster_voxel = 0.1;
    if (config_.min_points < 1) config_.min_points = 1;
    config_.theta_min = std::min(std::max(config_.theta_min, 0.0), 1.0);

    const int n = config_.num_classes;
    const size_t sn = static_cast<size_t>(n);
    auto valid = [n](int c) { return c >= 0 && c < n; };

    std::vector<char> structural(sn, 0);
    for (int c : config_.structural_classes) {
        if (valid(c)) structural[static_cast<size_t>(c)] = 1;
    }
    class_group_.assign(sn, -1);
    for (int c : config_.object_classes) {
        if (valid(c) && !structural[static_cast<size_t>(c)]) {
            class_group_[static_cast<size_t>(c)] = c;
        }
    }
    // Union the merge groups; a group is named by its smallest class id.
    for (const std::vector<int>& group : config_.merge_groups) {
        std::vector<int> ids;
        for (int c : group) {
            if (valid(c) && class_group_[static_cast<size_t>(c)] >= 0) {
                ids.push_back(class_group_[static_cast<size_t>(c)]);
            }
        }
        if (ids.size() < 2) continue;
        const int target = *std::min_element(ids.begin(), ids.end());
        for (int& g : class_group_) {
            if (g >= 0 && std::find(ids.begin(), ids.end(), g) != ids.end()) g = target;
        }
    }

    is_cuboid_.assign(sn, 0);
    is_cylinder_.assign(sn, 0);
    for (int c : config_.cuboid_classes) {
        if (valid(c)) is_cuboid_[static_cast<size_t>(c)] = 1;
    }
    for (int c : config_.cylinder_classes) {
        if (valid(c)) is_cylinder_[static_cast<size_t>(c)] = 1;
    }
}

bool HelixObjectDetector::isObjectClass(int class_id) const {
    return class_id >= 0 && class_id < config_.num_classes &&
           class_group_[static_cast<size_t>(class_id)] >= 0;
}

Eigen::Matrix3d HelixObjectDetector::measurementCovariance(
    const Eigen::Vector3d& centroid, const Eigen::Vector3d& sensor_origin,
    double h_ray) const {
    const Eigen::Vector3d ray = centroid - sensor_origin;
    const double d = ray.norm();
    const bool ok = std::isfinite(d) && d > 1e-9;
    const double range = ok ? d : 0.0;
    const Eigen::Vector3d v = ok ? Eigen::Vector3d(ray / d) : Eigen::Vector3d::UnitX();

    // Right-handed orthonormal basis U = [u1 u2 v].
    const Eigen::Vector3d helper = std::abs(v.z()) < 0.9 ? Eigen::Vector3d::UnitZ()
                                                         : Eigen::Vector3d::UnitX();
    const Eigen::Vector3d u1 = helper.cross(v).normalized();
    const Eigen::Vector3d u2 = v.cross(u1);
    Eigen::Matrix3d U;
    U.col(0) = u1;
    U.col(1) = u2;
    U.col(2) = v;

    const double sigma_l = config_.sigma_l0 + config_.k_l * range;
    const double sigma_d = config_.sigma_d0 + config_.k_d * range * range;
    const double h = std::isfinite(h_ray) ? std::max(h_ray, 0.0) : 0.0;
    const double partial = config_.kappa_p * h;

    const Eigen::Vector3d var(sigma_l * sigma_l, sigma_l * sigma_l, sigma_d * sigma_d);
    const Eigen::Matrix3d R = U * var.asDiagonal() * U.transpose() +
                              partial * partial * v * v.transpose();
    return symmetrize(R);
}

std::vector<ObjectDetection> HelixObjectDetector::detect(
    const std::vector<Eigen::Vector3d>& points, const std::vector<int>& labels,
    const std::vector<double>& vacuity, const Eigen::Vector3d& sensor_origin) const {
    std::vector<ObjectDetection> out;
    const size_t n = points.size();
    if (labels.size() != n || (!vacuity.empty() && vacuity.size() != n)) return out;
    if (!sensor_origin.allFinite()) return out;

    // ---- candidate points: object classes inside the range band ------------------
    const double inv = 1.0 / config_.cluster_voxel;
    const double limit = static_cast<double>(kVoxelOffset - 2);
    std::vector<VoxelItem> items;
    for (size_t i = 0; i < n; ++i) {
        const int label = labels[i];
        if (label < 0 || label >= config_.num_classes) continue;
        const int group = class_group_[static_cast<size_t>(label)];
        if (group < 0) continue;
        const Eigen::Vector3d& p = points[i];
        if (!p.allFinite()) continue;
        const double range = (p - sensor_origin).norm();
        if (range < config_.min_range || range > config_.max_range) continue;
        const double fx = std::floor(p.x() * inv);
        const double fy = std::floor(p.y() * inv);
        const double fz = std::floor(p.z() * inv);
        if (std::abs(fx) > limit || std::abs(fy) > limit || std::abs(fz) > limit) continue;
        VoxelItem item;
        item.group = group;
        item.key = packVoxel(static_cast<int64_t>(fx), static_cast<int64_t>(fy),
                             static_cast<int64_t>(fz));
        item.index = static_cast<uint32_t>(i);
        items.push_back(item);
    }
    // Sorting fixes the order of everything below: groups, voxels, points.
    std::sort(items.begin(), items.end(), [](const VoxelItem& a, const VoxelItem& b) {
        if (a.group != b.group) return a.group < b.group;
        if (a.key != b.key) return a.key < b.key;
        return a.index < b.index;
    });

    const size_t num_classes = static_cast<size_t>(config_.num_classes);
    std::vector<Eigen::Vector3d> cluster_points;
    std::vector<double> evidence(num_classes);
    std::vector<int> count(num_classes);

    size_t group_begin = 0;
    while (group_begin < items.size()) {
        size_t group_end = group_begin;
        while (group_end < items.size() && items[group_end].group == items[group_begin].group) {
            ++group_end;
        }

        // ---- occupied voxels of this group (ascending key) -----------------------
        std::vector<size_t> voxel_begin;  // first item of each voxel, plus the end
        for (size_t k = group_begin; k < group_end; ++k) {
            if (k == group_begin || items[k].key != items[k - 1].key) voxel_begin.push_back(k);
        }
        const size_t num_voxels = voxel_begin.size();
        voxel_begin.push_back(group_end);

        // The hash map is used for look-ups only; it is never iterated.
        std::unordered_map<uint64_t, int> voxel_of_key;
        voxel_of_key.reserve(num_voxels * 2);
        for (size_t v = 0; v < num_voxels; ++v) {
            voxel_of_key.emplace(items[voxel_begin[v]].key, static_cast<int>(v));
        }

        // ---- 26-connected components ---------------------------------------------
        std::vector<int> component(num_voxels, -1);
        std::vector<int> stack;
        std::vector<int> members;
        for (size_t seed = 0; seed < num_voxels; ++seed) {
            if (component[seed] >= 0) continue;
            members.clear();
            stack.clear();
            stack.push_back(static_cast<int>(seed));
            component[seed] = static_cast<int>(seed);
            while (!stack.empty()) {
                const int v = stack.back();
                stack.pop_back();
                members.push_back(v);
                int64_t ix = 0, iy = 0, iz = 0;
                unpackVoxel(items[voxel_begin[static_cast<size_t>(v)]].key, ix, iy, iz);
                for (int dx = -1; dx <= 1; ++dx) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dz = -1; dz <= 1; ++dz) {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            const auto it = voxel_of_key.find(packVoxel(ix + dx, iy + dy, iz + dz));
                            if (it == voxel_of_key.end()) continue;
                            const size_t w = static_cast<size_t>(it->second);
                            if (component[w] >= 0) continue;
                            component[w] = static_cast<int>(seed);
                            stack.push_back(it->second);
                        }
                    }
                }
            }
            std::sort(members.begin(), members.end());

            size_t num_points = 0;
            for (int v : members) {
                const size_t sv = static_cast<size_t>(v);
                num_points += voxel_begin[sv + 1] - voxel_begin[sv];
            }
            if (num_points < static_cast<size_t>(config_.min_points)) continue;

            // ---- one detection ---------------------------------------------------
            cluster_points.clear();
            std::fill(evidence.begin(), evidence.end(), 0.0);
            std::fill(count.begin(), count.end(), 0);
            double vacuity_sum = 0.0;
            Eigen::Vector3d centroid_sum = Eigen::Vector3d::Zero();
            for (int v : members) {
                const size_t sv = static_cast<size_t>(v);
                for (size_t k = voxel_begin[sv]; k < voxel_begin[sv + 1]; ++k) {
                    const size_t idx = items[k].index;
                    const Eigen::Vector3d& p = points[idx];
                    cluster_points.push_back(p);
                    centroid_sum += p;
                    double u = 0.0;
                    if (!vacuity.empty()) {
                        u = std::isfinite(vacuity[idx])
                                ? std::min(std::max(vacuity[idx], 0.0), 1.0)
                                : 1.0;
                    }
                    const size_t label = static_cast<size_t>(labels[idx]);
                    evidence[label] += 1.0 - u;
                    ++count[label];
                    vacuity_sum += u;
                }
            }

            ObjectDetection det;
            det.num_points = static_cast<int>(num_points);
            det.centroid = centroid_sum / static_cast<double>(num_points);

            // Class opinion: Theta = mean point vacuity (floored), the rest
            // split by each class's share of the evidence.
            const double theta = std::min(
                std::max(vacuity_sum / static_cast<double>(num_points), config_.theta_min), 1.0);
            double total_evidence = 0.0;
            for (double e : evidence) total_evidence += e;
            det.opinion = HelixClassOpinion::vacuous(config_.num_classes);
            if (total_evidence > 1e-12 && theta < 1.0) {
                for (size_t c = 0; c < num_classes; ++c) {
                    det.opinion.masses[c] = (1.0 - theta) * evidence[c] / total_evidence;
                }
                det.opinion.vacuity = theta;
                det.opinion.normalize();
            }
            det.class_id = det.opinion.dominantClass();
            if (det.class_id < 0) {
                // Vacuous opinion: fall back to the majority label.
                int best = 0;
                for (size_t c = 0; c < num_classes; ++c) {
                    if (count[c] > best) {
                        best = count[c];
                        det.class_id = static_cast<int>(c);
                    }
                }
            }

            // Shape.
            const size_t cls = static_cast<size_t>(std::max(det.class_id, 0));
            HelixShapeFit fit = fitGravityAlignedShape(cluster_points, HelixShape::CUBOID,
                                                       config_.min_dimension);
            if (is_cylinder_[cls]) {
                fit = fitGravityAlignedShape(cluster_points, HelixShape::CYLINDER,
                                             config_.min_dimension);
            } else if (!is_cuboid_[cls]) {
                const double l = fit.dimensions.x(), w = fit.dimensions.y(), h = fit.dimensions.z();
                const bool is_round = l > 0.0 && w / l >= config_.cylinder_aspect_min;
                const bool is_tall = l > 0.0 && h / l >= config_.cylinder_height_ratio;
                fit = fitGravityAlignedShape(
                    cluster_points, is_round && is_tall ? HelixShape::CYLINDER : HelixShape::ELLIPSOID,
                    config_.min_dimension);
            }
            det.shape = fit.shape;
            det.dimensions = fit.dimensions;
            det.yaw = fit.yaw;

            // Measurement covariance, with the extent along the viewing ray.
            const Eigen::Vector3d ray = det.centroid - sensor_origin;
            const double d = ray.norm();
            double h_ray = 0.0;
            if (d > 1e-9) {
                const Eigen::Vector3d v = ray / d;
                double lo = std::numeric_limits<double>::infinity(), hi = -lo;
                for (const Eigen::Vector3d& p : cluster_points) {
                    const double proj = p.dot(v);
                    lo = std::min(lo, proj);
                    hi = std::max(hi, proj);
                }
                h_ray = hi - lo;
            }
            det.R = measurementCovariance(det.centroid, sensor_origin, h_ray);
            out.push_back(det);
        }
        group_begin = group_end;
    }
    return out;
}

}  // namespace hesfm
