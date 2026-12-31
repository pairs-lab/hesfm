/**
 * @file layers.cpp
 * @brief Shared perception layers of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/layers.h"

#include "helix_sim/executor.h"
#include "helix_sim/json_min.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace helix_sim {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kPi = 3.14159265358979323846;

double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.linear().col(0);
    return std::atan2(heading.y(), heading.x());
}

std::string intListJson(const std::vector<int>& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i ? ", " : "") + std::to_string(values[i]);
    }
    return out + "]";
}

template <typename T>
bool parseValue(const std::string& text, T& out) {
    try {
        out = YAML::Load(text).as<T>();
        return true;
    } catch (const YAML::Exception&) {
        return false;
    }
}

/// Classes a and b are one object: equal, or in one merge group.
bool sameObjectClass(int a, int b, const std::vector<std::vector<int>>& merge_groups) {
    if (a == b) {
        return true;
    }
    for (const std::vector<int>& group : merge_groups) {
        if (std::find(group.begin(), group.end(), a) != group.end() &&
            std::find(group.begin(), group.end(), b) != group.end()) {
            return true;
        }
    }
    return false;
}

/// "%g" of a length, the key of a per-length JSON object ("5", "10", "20").
std::string lengthKey(double length) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", length);
    return buf;
}

}  // namespace

std::vector<int> assignLandmarks(const std::vector<Eigen::Vector3d>& landmarks,
                                 const std::vector<Eigen::Vector3d>& instances, double gate,
                                 const std::function<bool(int, int)>& allowed) {
    std::vector<int> out(landmarks.size(), -1);
    if (landmarks.empty() || instances.empty()) {
        return out;
    }
    // A forbidden pair costs more than all allowed pairs of an assignment
    // together (at most min(rows, cols) pairs of at most `gate` each): the
    // optimum has the most allowed pairs, then the smallest summed distance.
    const std::size_t pairs = std::min(landmarks.size(), instances.size());
    const double forbidden = 1.0 + (static_cast<double>(pairs) + 1.0) * std::max(gate, 0.0);
    Eigen::MatrixXd cost(static_cast<Eigen::Index>(landmarks.size()),
                         static_cast<Eigen::Index>(instances.size()));
    for (std::size_t i = 0; i < landmarks.size(); ++i) {
        for (std::size_t j = 0; j < instances.size(); ++j) {
            const double d = (landmarks[i] - instances[j]).norm();
            const bool ok = d <= gate && allowed(static_cast<int>(i), static_cast<int>(j));
            cost(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = ok ? d : forbidden;
        }
    }
    const std::vector<int> assignment = hesfm::solveAssignment(cost);
    for (std::size_t i = 0; i < landmarks.size() && i < assignment.size(); ++i) {
        const int j = assignment[i];
        if (j >= 0 && cost(static_cast<Eigen::Index>(i), j) < forbidden) {
            out[i] = j;
        }
    }
    return out;
}

// =============================================================================
// Odometry drift
// =============================================================================

DriftConfig driftConfigFrom(const SimConfig& config) {
    DriftConfig d;
    d.q_xy = config.drift_q_xy;
    d.q_psi = config.driftQPsi();
    return d;
}

Eigen::Vector3d PlanarTransform::apply(const Eigen::Vector3d& p) const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    return Eigen::Vector3d(c * p.x() - s * p.y() + x, s * p.x() + c * p.y() + y, p.z());
}

Eigen::Vector3d PlanarTransform::applyInverse(const Eigen::Vector3d& p) const {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double dx = p.x() - x;
    const double dy = p.y() - y;
    return Eigen::Vector3d(c * dx + s * dy, -s * dx + c * dy, p.z());
}

Eigen::Matrix3d PlanarTransform::rotation() const {
    return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

Eigen::Isometry3d PlanarTransform::isometry() const {
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    t.linear() = rotation();
    t.translation() = Eigen::Vector3d(x, y, 0.0);
    return t;
}

double drawNormal(SimRng& rng) {
    const double u1 = rng.uniform();  // in (0, 1): the logarithm is finite
    const double u2 = rng.uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
}

OdometryDrift::OdometryDrift(const DriftConfig& config, uint64_t seed)
    : config_(config), rng_(seed) {
    // A stream of its own, so the noise is the same with and without these errors.
    SimRng constant = rng_.fork(0x62696173ULL);
    scale_ = config.bias_scale * drawNormal(constant);
    turn_ = config.bias_psi * drawNormal(constant);
}

void OdometryDrift::moveTo(const Eigen::Vector3d& e, double dyaw) {
    // G is the transform that gives this E at the present true position.
    drift_.yaw += dyaw;
    const double c = std::cos(drift_.yaw);
    const double s = std::sin(drift_.yaw);
    drift_.x = e.x() - (c * truth_.x - s * truth_.y);
    drift_.y = e.y() - (s * truth_.x + c * truth_.y);
}

RobotPose OdometryDrift::estimate() const {
    const Eigen::Vector3d p = drift_.apply(Eigen::Vector3d(truth_.x, truth_.y, truth_.z));
    RobotPose e;
    e.x = p.x();
    e.y = p.y();
    e.z = truth_.z;
    e.yaw = wrapAngle(truth_.yaw + drift_.yaw);
    return e;
}

RobotPose OdometryDrift::advance(const RobotPose& true_pose, double path_length) {
    if (!started_) {
        started_ = true;
        truth_ = true_pose;
        last_path_ = path_length;
        return estimate();
    }
    const double ds = std::max(path_length - last_path_, 0.0);
    const Eigen::Vector3d variance = config_.step(ds, wrapAngle(true_pose.yaw - truth_.yaw)).diagonal();
    last_path_ = path_length;
    const Eigen::Vector3d way(true_pose.x - truth_.x, true_pose.y - truth_.y, 0.0);
    truth_ = true_pose;
    const Eigen::Vector3d at(true_pose.x, true_pose.y, 0.0);
    if (variance.maxCoeff() > 0.0) {
        // Always three draws, in this order.
        const double nx = drawNormal(rng_) * std::sqrt(variance.x());
        const double ny = drawNormal(rng_) * std::sqrt(variance.y());
        const double npsi = drawNormal(rng_) * std::sqrt(variance.z());
        moveTo(drift_.apply(at) + Eigen::Vector3d(nx, ny, 0.0), npsi);
        distance_ += ds;
    }
    if (scale_ != 0.0 || turn_ != 0.0) {
        moveTo(drift_.apply(at) + scale_ * (drift_.rotation() * way), turn_ * ds);
    }
    return estimate();
}

void OdometryDrift::correct(double cx, double cy) {
    if (!std::isfinite(cx) || !std::isfinite(cy)) {
        return;
    }
    drift_.x -= cx;
    drift_.y -= cy;
    ++corrections_;
}

double OdometryDrift::positionError() const {
    const RobotPose e = estimate();
    return std::hypot(e.x - truth_.x, e.y - truth_.y);
}

double OdometryDrift::yawError() const { return wrapAngle(drift_.yaw); }

// =============================================================================
// Object layer configuration
// =============================================================================

bool applyObjectLayerKey(ObjectLayerConfig& config, const std::string& key,
                         const std::string& value, std::string* error) {
    // Keys of config/helix_objects.yaml that only concern the ROS node.
    static const std::set<std::string> node_only = {
        "map_frame", "robot_frame", "sensor_frame", "cloud_topic", "label_field", "label_type",
        "vacuity_field", "point_stride", "tf_timeout", "drift_mode", "odom_topic", "drift_rate",
        "drift_min_step", "drift_min_yaw", "view_convention", "publish_unconfirmed",
        "republish_period", "yaw_variance", "publish_markers", "marker_sigma_scale"};
    if (node_only.count(key) > 0) {
        return true;
    }
    hesfm::HelixObjectDetectorConfig& d = config.detector;
    hesfm::HelixObjectMapConfig& m = config.map;
    bool known = true;
    bool ok = false;
    if (key == "num_classes") ok = parseValue(value, d.num_classes);
    else if (key == "object_classes") ok = parseValue(value, d.object_classes);
    else if (key == "structural_classes") ok = parseValue(value, d.structural_classes);
    else if (key == "merge_groups") {
        ok = parseValue(value, d.merge_groups);
        m.merge_groups = d.merge_groups;
    }
    else if (key == "cuboid_classes") ok = parseValue(value, d.cuboid_classes);
    else if (key == "cylinder_classes") ok = parseValue(value, d.cylinder_classes);
    else if (key == "cylinder_aspect_min") ok = parseValue(value, d.cylinder_aspect_min);
    else if (key == "cylinder_height_ratio") ok = parseValue(value, d.cylinder_height_ratio);
    else if (key == "cluster_voxel") ok = parseValue(value, d.cluster_voxel);
    else if (key == "min_points") ok = parseValue(value, d.min_points);
    else if (key == "min_range") ok = parseValue(value, d.min_range);
    else if (key == "max_range") ok = parseValue(value, d.max_range);
    else if (key == "min_dimension") ok = parseValue(value, d.min_dimension);
    else if (key == "theta_min") ok = parseValue(value, d.theta_min);
    else if (key == "sigma_l0") ok = parseValue(value, d.sigma_l0);
    else if (key == "k_l") ok = parseValue(value, d.k_l);
    else if (key == "sigma_d0") ok = parseValue(value, d.sigma_d0);
    else if (key == "k_d") ok = parseValue(value, d.k_d);
    else if (key == "kappa_p") ok = parseValue(value, d.kappa_p);
    else if (key == "q_xy") ok = parseValue(value, m.q_xy);
    else if (key == "q_z") ok = parseValue(value, m.q_z);
    else if (key == "q_psi_s") ok = parseValue(value, m.q_psi_s);
    else if (key == "q_psi_r") ok = parseValue(value, m.q_psi_r);
    else if (key == "q_t") ok = parseValue(value, m.q_t);
    else if (key == "q_psi_t") ok = parseValue(value, m.q_psi_t);
    else if (key == "max_step_m") ok = parseValue(value, m.max_step_m);
    else if (key == "chi2_gate") ok = parseValue(value, m.chi2_gate);
    else if (key == "max_association_distance") ok = parseValue(value, m.max_association_distance);
    else if (key == "require_class_match") ok = parseValue(value, m.require_class_match);
    else if (key == "sigma_min") ok = parseValue(value, m.sigma_min);
    else if (key == "min_update_interval") ok = parseValue(value, m.min_update_interval);
    else if (key == "min_observations") ok = parseValue(value, m.min_observations);
    else if (key == "shape_smoothing") ok = parseValue(value, m.shape_smoothing);
    else if (key == "class_theta_floor") ok = parseValue(value, m.class_theta_floor);
    else if (key == "birth_overlap_margin") ok = parseValue(value, m.birth_overlap_margin);
    else if (key == "logodds_hit") ok = parseValue(value, m.logodds_hit);
    else if (key == "logodds_miss") ok = parseValue(value, m.logodds_miss);
    else if (key == "logodds_min") ok = parseValue(value, m.logodds_min);
    else if (key == "logodds_max") ok = parseValue(value, m.logodds_max);
    else if (key == "stale_logodds") ok = parseValue(value, m.stale_logodds);
    else if (key == "tentative_max_misses") ok = parseValue(value, m.tentative_max_misses);
    else if (key == "view_angle_margin") ok = parseValue(value, m.view_angle_margin);
    else if (key == "view_range_margin") ok = parseValue(value, m.view_range_margin);
    else if (key == "loop_closure_drift_var") ok = parseValue(value, m.loop_closure_drift_var);
    else if (key == "correct_robot_min_drift_var") ok = parseValue(value, m.correct_robot_min_drift_var);
    else if (key == "view_fov_h") ok = parseValue(value, config.view_fov_h);
    else if (key == "view_fov_v") ok = parseValue(value, config.view_fov_v);
    else if (key == "view_min_range") ok = parseValue(value, config.view_min_range);
    else if (key == "view_max_range") ok = parseValue(value, config.view_max_range);
    else if (key == "loop_closure_mode") {
        std::string mode;
        ok = parseValue(value, mode);
        if (ok && mode == "correct_robot") {
            m.loop_closure_mode = hesfm::HelixLoopClosureMode::CORRECT_ROBOT;
        } else if (ok && mode == "move_landmark") {
            m.loop_closure_mode = hesfm::HelixLoopClosureMode::MOVE_LANDMARK;
        } else {
            ok = false;
        }
    } else {
        known = false;
    }
    if (!known || !ok) {
        if (error != nullptr) {
            *error = known ? "bad value for object-layer key " + key + ": " + value
                           : "unknown object-layer key " + key;
        }
        return false;
    }
    return true;
}

bool loadObjectLayerConfig(const SimConfig& config, ObjectLayerConfig& out, std::string* error) {
    out = ObjectLayerConfig();
    out.enabled = config.objects_enabled;
    auto fail = [&](const std::string& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    std::string err;
    // The base file of the live node. Without a config file on disk (the
    // built-in protocol) the library defaults stand in for it.
    if (!config.objects_config_path.empty()) {
        std::ifstream in(config.objects_config_path);
        if (!in) {
            return fail("cannot read " + config.objects_config_path);
        }
        std::ostringstream text;
        text << in.rdbuf();
        try {
            const YAML::Node root = YAML::Load(text.str());
            if (!root.IsMap()) {
                return fail(config.objects_config_path + ": not a map");
            }
            for (const auto& kv : root) {
                YAML::Emitter value;
                value.SetSeqFormat(YAML::Flow);
                value.SetMapFormat(YAML::Flow);
                value << kv.second;
                if (!applyObjectLayerKey(out, kv.first.as<std::string>(), value.c_str(), &err)) {
                    return fail(config.objects_config_path + ": " + err);
                }
            }
        } catch (const YAML::Exception& e) {
            return fail(config.objects_config_path + ": " + e.what());
        }
    }
    for (const auto& kv : config.objects_overrides) {
        if (!applyObjectLayerKey(out, kv.first, kv.second, &err)) {
            return fail("sim.objects.overrides: " + err);
        }
    }
    // The filter's growth model is the simulated drift.
    const DriftConfig drift = driftConfigFrom(config);
    out.map.q_xy = std::max(drift.q_xy, out.q_xy_floor);
    out.map.q_psi_s = std::max(drift.q_psi, out.q_psi_floor);
    // Without drift the pose estimate is the truth: there is nothing a
    // re-observation could correct, so the robot is never moved.
    if (!(drift.q_xy > 0.0) && !(drift.q_psi > 0.0)) {
        out.map.loop_closure_mode = hesfm::HelixLoopClosureMode::MOVE_LANDMARK;
    }
    return true;
}

bool layersConfigFrom(const SimConfig& config, LayersConfig& out, std::string* error) {
    out = LayersConfig();
    out.drift = driftConfigFrom(config);
    out.free_space_resolution = config.free_space_resolution;
    out.free_space_max_range = config.camera.range_max;
    out.carve_no_return = config.free_space_carve_no_return;
    out.carve_max_range = config.free_space_carve_max_range;
    out.drift_report_lengths = config.coverage_lengths;
    return loadObjectLayerConfig(config, out.objects, error);
}

// =============================================================================
// Layers
// =============================================================================

hesfm::HelixLandmark landmarkToTrueFrame(const hesfm::HelixLandmark& landmark,
                                         const PlanarTransform& drift) {
    hesfm::HelixLandmark out = landmark;
    out.position = drift.applyInverse(landmark.position);
    const Eigen::Matrix3d to_true = drift.rotation().transpose();
    out.position_cov = to_true * landmark.position_cov * to_true.transpose();
    return out;
}

namespace {

hesfm::HelixOccupancyConfig occupancyConfig(double resolution) {
    hesfm::HelixOccupancyConfig c;
    c.resolution = resolution;
    return c;
}

}  // namespace

SimLayers::SimLayers(const LayersConfig& config, uint64_t drift_seed, const Scene* scene)
    : config_(config),
      scene_(scene),
      drift_(config.drift, drift_seed),
      occupancy_(occupancyConfig(config.free_space_resolution)),
      detector_(config.objects.detector),
      object_map_(config.objects.map) {
    planner_.occupancy = &occupancy_;
    planner_.object_layer = config_.objects.enabled;
    stats_.error_at_length.assign(config_.drift_report_lengths.size(),
                                  std::numeric_limits<double>::quiet_NaN());
}

Eigen::Isometry3d SimLayers::estimate(const RobotPose& true_pose, double path_length) {
    const RobotPose e = drift_.advance(true_pose, path_length);
    return makeBodyPose(e.x, e.y, e.z, e.yaw);
}

void SimLayers::onFrame(const FrameObservation& o) {
    // ---- free space: true frame, noisy returns (and no-return rays) ----
    auto t0 = Clock::now();
    hits_.resize(o.returns.size());
    for (std::size_t i = 0; i < o.returns.size(); ++i) {
        hits_[i] = o.returns[i].cast<double>();
    }
    // A pixel without a depth return carves nothing unless asked to: every
    // such pixel with carve_no_return, the max-range rays (first surface
    // beyond the camera range) with carve_max_range. A ray that leaves the
    // mesh carves nothing in the protocol.
    const std::vector<Eigen::Vector3f>& carve =
        config_.carve_no_return ? o.free_directions : o.beyond_range_directions;
    free_.resize(config_.carve_no_return || config_.carve_max_range ? carve.size() : 0);
    for (std::size_t i = 0; i < free_.size(); ++i) {
        free_[i] = carve[i].cast<double>();
    }
    occupancy_.integrateScan(o.origin, hits_, free_, config_.free_space_max_range);
    // The update box: integrateScan touches only the voxels on the segments
    // from the origin to the ray endpoints, which it computes this way.
    if (o.origin.allFinite()) {
        const double max_range = config_.free_space_max_range;
        const bool limited = max_range > 0.0 && std::isfinite(max_range);
        bool any_ray = false;
        for (const Eigen::Vector3d& point : hits_) {
            if (!point.allFinite()) {
                continue;
            }
            const Eigen::Vector3d delta = point - o.origin;
            const double distance = delta.norm();
            growUpdateBox(limited && distance > max_range
                              ? Eigen::Vector3d(o.origin + delta * (max_range / distance))
                              : point);
            any_ray = true;
        }
        for (std::size_t i = 0; limited && i < free_.size(); ++i) {
            const double norm = free_[i].norm();
            if (!free_[i].allFinite() || !(norm > 0.0)) {
                continue;
            }
            growUpdateBox(o.origin + free_[i] * (max_range / norm));
            any_ray = true;
        }
        if (any_ray) {
            growUpdateBox(o.origin);
        }
    }
    stats_.free_space_voxels = occupancy_.size();
    if (o.beyond_range_known) {
        ++stats_.frames_beyond_range_known;
        stats_.rays_beyond_range += static_cast<long long>(o.beyond_range_directions.size());
        stats_.rays_no_hit += static_cast<long long>(o.free_directions.size() -
                                                     o.beyond_range_directions.size());
    }
    stats_.ms_free_space += msSince(t0);

    // ---- ground-truth instances with a sensed surface (metrics only) ----
    if (o.rendered != nullptr) {
        const RenderedFrame& frame = *o.rendered;
        const std::size_t n = std::min(frame.in_range.size(), frame.instance.size());
        int32_t last = -1;
        for (std::size_t p = 0; p < n; ++p) {
            const int32_t id = frame.instance[p];
            if (frame.in_range[p] == 0 || id < 0 || id == last) {
                continue;
            }
            last = id;
            const auto at = std::lower_bound(seen_instances_.begin(), seen_instances_.end(), id);
            if (at == seen_instances_.end() || *at != id) {
                seen_instances_.insert(at, id);
            }
        }
    }

    // ---- object layer: estimated frame ----
    t0 = Clock::now();
    if (config_.objects.enabled) {
        // true frame -> estimated frame at this frame
        const Eigen::Isometry3d g = o.estimated_body_pose * o.body_pose.inverse();
        const Eigen::Vector3d est_origin = g * o.origin;
        const Eigen::Matrix3d est_rotation = g.linear() * o.sensor_rotation;
        Eigen::Vector3d est_position = o.estimated_body_pose.translation();
        const double est_yaw = yawOf(o.estimated_body_pose);

        if (has_previous_) {
            Eigen::Vector3d delta = est_position - previous_position_;
            delta.z() = 0.0;
            object_map_.addOdometryIncrement(est_position, delta,
                                             wrapAngle(est_yaw - previous_yaw_),
                                             o.sim_time - previous_time_);
        }

        object_points_.clear();
        object_labels_.clear();
        object_vacuity_.clear();
        const std::size_t C = static_cast<std::size_t>(std::max(o.num_classes, 0));
        for (std::size_t i = 0; i < o.points.size(); ++i) {
            const int label = o.label[i];  // arg max of alpha: the PREDICTED class
            if (!detector_.isObjectClass(label)) {
                continue;
            }
            double strength = 0.0;
            const float* alpha = o.alpha.data() + i * C;
            for (std::size_t c = 0; c < C; ++c) {
                strength += static_cast<double>(alpha[c]);
            }
            const double vacuity =
                strength > 0.0 ? std::min(static_cast<double>(C) / strength, 1.0) : 1.0;
            object_points_.push_back(g * o.points[i].cast<double>());
            object_labels_.push_back(label);
            object_vacuity_.push_back(vacuity);
        }
        stats_.object_points += static_cast<long long>(object_points_.size());

        const std::vector<hesfm::ObjectDetection> detections =
            detector_.detect(object_points_, object_labels_, object_vacuity_, est_origin);
        stats_.detections += static_cast<long long>(detections.size());

        hesfm::HelixSensorView view;
        view.position = est_origin;
        view.rotation = est_rotation;
        view.horizontal_fov = config_.objects.view_fov_h;
        view.vertical_fov = config_.objects.view_fov_v;
        view.min_range = config_.objects.view_min_range;
        view.max_range = config_.objects.view_max_range;
        const hesfm::HelixObjectUpdateResult result =
            object_map_.update(detections, o.sim_time, view);

        stats_.associations += static_cast<long long>(result.events.size());
        for (const hesfm::HelixAssociationEvent& event : result.events) {
            stats_.loop_closure_events += event.loop_closure ? 1 : 0;
        }
        if (result.has_robot_correction) {
            // The planar part of the drift share moves the pose estimate.
            const double before = drift_.positionError();
            drift_.correct(result.robot_correction.x(), result.robot_correction.y());
            est_position.x() -= result.robot_correction.x();
            est_position.y() -= result.robot_correction.y();
            ++stats_.robot_corrections;
            stats_.correction_sum +=
                std::hypot(result.robot_correction.x(), result.robot_correction.y());
            stats_.correction_gain += before - drift_.positionError();
        }
        has_previous_ = true;
        previous_position_ = est_position;
        previous_yaw_ = est_yaw;
        previous_time_ = o.sim_time;

        stats_.landmarks_total = static_cast<int>(object_map_.size());
        stats_.landmarks_confirmed = static_cast<int>(object_map_.numConfirmed());
        double max_variance = 0.0;
        for (const hesfm::HelixLandmark& lm : object_map_.landmarks()) {
            max_variance = std::max(max_variance, lm.position_cov.diagonal().maxCoeff());
        }
        stats_.max_published_variance = max_variance;
        stats_.max_published_variance_ever =
            std::max(stats_.max_published_variance_ever, max_variance);
    }
    stats_.ms_objects += msSince(t0);

    // ---- pose-estimate error, after this frame's correction ----
    const double error = drift_.positionError();
    ++stats_.frames;
    stats_.ate_sum_sq += error * error;
    stats_.max_position_error = std::max(stats_.max_position_error, error);
    stats_.final_position_error = error;
    stats_.final_yaw_error = drift_.yawError();
    // At matched path lengths: the first frame that reaches each length (a
    // move cut at the budget ends exactly on it, up to rounding).
    for (std::size_t i = 0; i < config_.drift_report_lengths.size(); ++i) {
        if (std::isnan(stats_.error_at_length[i]) &&
            o.path_length >= config_.drift_report_lengths[i] - 1e-6) {
            stats_.error_at_length[i] = error;
        }
    }
}

hesfm::HelixLandmarkList SimLayers::landmarksInTrueFrame() const {
    hesfm::HelixLandmarkList out;
    if (!config_.objects.enabled) {
        return out;
    }
    for (const hesfm::HelixLandmark& lm : object_map_.landmarks()) {  // sorted by id
        out.push_back(landmarkToTrueFrame(lm, drift_.drift()));
    }
    return out;
}

void* SimLayers::beforePlan(const PolicyInput& input) {
    // Diagnostics: frontier voxels of the flight band, and those below the
    // robot height (frontierKeys is sorted; the counts are order free).
    const std::vector<hesfm::HelixOccupancy::Key> frontier = occupancy_.frontierKeys(
        input.pose.z - config_.frontier_band, input.pose.z + config_.frontier_band);
    std::size_t below = 0;
    for (const hesfm::HelixOccupancy::Key& key : frontier) {
        below += occupancy_.centerOf(key).z() < input.pose.z ? 1U : 0U;
    }
    stats_.frontier_voxels = frontier.size();
    stats_.frontier_voxels_below = below;

    planner_.occupancy = &occupancy_;
    planner_.object_layer = config_.objects.enabled;
    planner_.landmarks = landmarksInTrueFrame();
    planner_.estimated_pose = drift_.estimate();
    // The update box of the frames since the previous step, then a new one.
    planner_.update_box_valid = update_box_valid_;
    planner_.update_box_min = update_box_min_;
    planner_.update_box_max = update_box_max_;
    update_box_valid_ = false;
    // integrateScan's rule: a positive finite range limits the rays.
    const double carve = config_.free_space_max_range;
    planner_.free_space_max_range =
        carve > 0.0 && std::isfinite(carve) ? carve : std::numeric_limits<double>::infinity();
    return &planner_;
}

void SimLayers::growUpdateBox(const Eigen::Vector3d& point) {
    if (!update_box_valid_) {
        update_box_valid_ = true;
        update_box_min_ = point;
        update_box_max_ = point;
        return;
    }
    update_box_min_ = update_box_min_.cwiseMin(point);
    update_box_max_ = update_box_max_.cwiseMax(point);
}

LandmarkScore SimLayers::scoreLandmarks(bool true_frame) const {
    LandmarkScore score;
    if (!config_.objects.enabled) {
        return score;
    }
    const hesfm::HelixLandmarkList landmarks =
        true_frame ? landmarksInTrueFrame() : object_map_.landmarks();
    score.landmarks = static_cast<int>(landmarks.size());
    if (scene_ == nullptr) {
        return score;
    }
    const auto sameObject = [&](int a, int b) {
        return sameObjectClass(a, b, config_.objects.map.merge_groups);
    };
    double sum = 0.0;
    for (const hesfm::HelixLandmark& lm : landmarks) {
        double best = std::numeric_limits<double>::infinity();
        for (const SceneInstance& instance : scene_->instances) {  // sorted by object_id
            if (instance.sun37 == kIgnoreLabel ||
                !sameObject(lm.class_id, static_cast<int>(instance.sun37))) {
                continue;
            }
            best = std::min(best, (instance.centroid.cast<double>() - lm.position).norm());
        }
        if (best <= config_.landmark_match_radius) {
            ++score.matched;
            sum += best;
        }
    }
    score.mean_error = score.matched > 0 ? sum / score.matched : 0.0;
    return score;
}

LandmarkAssignment SimLayers::assignLandmarksToInstances() const {
    LandmarkAssignment out;
    out.gate = config_.landmark_assignment_gate;
    const hesfm::HelixLandmarkList landmarks = landmarksInTrueFrame();  // empty when off
    out.landmarks = static_cast<int>(landmarks.size());
    if (scene_ == nullptr) {
        return out;
    }
    // The seen instances of an object class (the denominator of a recall).
    const std::vector<int>& object_classes = config_.objects.detector.object_classes;
    std::vector<const SceneInstance*> seen;
    for (const SceneInstance& instance : scene_->instances) {  // sorted by object_id
        const int cls = static_cast<int>(instance.sun37);
        if (instance.sun37 == kIgnoreLabel ||
            std::find(object_classes.begin(), object_classes.end(), cls) ==
                object_classes.end() ||
            !std::binary_search(seen_instances_.begin(), seen_instances_.end(),
                                instance.object_id)) {
            continue;
        }
        seen.push_back(&instance);
    }
    out.instances_seen = static_cast<int>(seen.size());
    std::vector<Eigen::Vector3d> lm_positions, instance_positions;
    for (const hesfm::HelixLandmark& lm : landmarks) {
        lm_positions.push_back(lm.position);
    }
    for (const SceneInstance* instance : seen) {
        instance_positions.push_back(instance->centroid.cast<double>());
    }
    const std::vector<int> pairs = assignLandmarks(
        lm_positions, instance_positions, out.gate, [&](int i, int j) {
            return sameObjectClass(landmarks[static_cast<std::size_t>(i)].class_id,
                                   static_cast<int>(seen[static_cast<std::size_t>(j)]->sun37),
                                   config_.objects.map.merge_groups);
        });
    double sum = 0.0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        if (pairs[i] >= 0) {
            ++out.matched;
            sum += (lm_positions[i] - instance_positions[static_cast<std::size_t>(pairs[i])]).norm();
        }
    }
    out.mean_error = out.matched > 0 ? sum / out.matched : 0.0;
    return out;
}

std::string SimLayers::cycleJson() const {
    std::ostringstream o;
    o << "{\"free_space_voxels\": " << stats_.free_space_voxels
      << ", \"frontier_voxels\": " << stats_.frontier_voxels
      << ", \"frontier_voxels_below\": " << stats_.frontier_voxels_below
      << ", \"landmarks\": " << stats_.landmarks_confirmed
      << ", \"tracks\": " << stats_.landmarks_total
      << ", \"max_landmark_variance\": " << fixed(stats_.max_published_variance, 6)
      << ", \"associations\": " << stats_.associations
      << ", \"loop_closure_events\": " << stats_.loop_closure_events
      << ", \"robot_corrections\": " << stats_.robot_corrections
      << ", \"position_error\": " << fixed(stats_.final_position_error, 6)
      << ", \"yaw_error\": " << fixed(stats_.final_yaw_error, 6)
      << ", \"ate\": " << fixed(stats_.ate(), 6) << "}";
    return o.str();
}

std::string SimLayers::resultJson() const {
    const ObjectLayerConfig& oc = config_.objects;
    const LandmarkScore in_true = scoreLandmarks(true);
    const LandmarkScore in_estimated = scoreLandmarks(false);
    const LandmarkAssignment one_to_one = assignLandmarksToInstances();
    // Ray counts only when every frame told the two kinds apart.
    const bool rays_known =
        stats_.frames > 0 && stats_.frames_beyond_range_known == stats_.frames;
    std::ostringstream o;
    o << "{\"drift\": {\"q_xy\": " << fixed(config_.drift.q_xy, 6)
      << ", \"q_psi\": " << fixed(config_.drift.q_psi, 8)
      << ", \"distance\": " << fixed(drift_.distance(), 4)
      << ", \"ate\": " << fixed(stats_.ate(), 6)
      << ", \"max_position_error\": " << fixed(stats_.max_position_error, 6)
      << ", \"final_position_error\": " << fixed(stats_.final_position_error, 6)
      << ", \"final_yaw_error\": " << fixed(stats_.final_yaw_error, 6)
      << ", \"frames\": " << stats_.frames << ", \"error_at_m\": {";
    for (std::size_t i = 0; i < config_.drift_report_lengths.size(); ++i) {
        o << (i ? ", " : "") << "\"" << lengthKey(config_.drift_report_lengths[i])
          << "\": " << fixed(stats_.error_at_length[i], 6);  // null: never reached
    }
    o << "}}"
      << ",\n    \"free_space\": {\"resolution\": " << fixed(config_.free_space_resolution, 4)
      << ", \"max_range\": " << fixed(config_.free_space_max_range, 3)
      << ", \"carve_no_return\": " << (config_.carve_no_return ? "true" : "false")
      << ", \"voxels\": " << stats_.free_space_voxels
      << ", \"frontier_voxels_last_plan\": " << stats_.frontier_voxels
      << ", \"frontier_voxels_below_last_plan\": " << stats_.frontier_voxels_below
      << ", \"carve_max_range\": " << (config_.carve_max_range ? "true" : "false")
      << ", \"rays_beyond_range\": "
      << (rays_known ? std::to_string(stats_.rays_beyond_range) : std::string("null"))
      << ", \"rays_no_hit\": "
      << (rays_known ? std::to_string(stats_.rays_no_hit) : std::string("null")) << "}"
      << ",\n    \"objects\": {\"enabled\": " << (oc.enabled ? "true" : "false")
      << ", \"loop_closure_mode\": \""
      << (oc.map.loop_closure_mode == hesfm::HelixLoopClosureMode::CORRECT_ROBOT
              ? "correct_robot"
              : "move_landmark")
      << "\", \"correct_robot_min_drift_var\": " << fixed(oc.map.correct_robot_min_drift_var, 6)
      << ", \"q_xy\": " << fixed(oc.map.q_xy, 6)
      << ", \"q_psi_s\": " << fixed(oc.map.q_psi_s, 8)
      << ", \"q_z\": " << fixed(oc.map.q_z, 6)
      << ", \"q_psi_r\": " << fixed(oc.map.q_psi_r, 6)
      << ", \"num_classes\": " << oc.detector.num_classes
      << ", \"object_classes\": " << intListJson(oc.detector.object_classes)
      << ", \"min_points\": " << oc.detector.min_points
      << ", \"min_observations\": " << oc.map.min_observations
      << ",\n      \"points\": " << stats_.object_points
      << ", \"detections\": " << stats_.detections
      << ", \"associations\": " << stats_.associations
      << ", \"tracks\": " << stats_.landmarks_total
      << ", \"landmarks\": " << stats_.landmarks_confirmed
      << ", \"max_landmark_variance\": " << fixed(stats_.max_published_variance, 6)
      << ", \"max_landmark_variance_ever\": " << fixed(stats_.max_published_variance_ever, 6)
      << ",\n      \"loop_closure_events\": " << stats_.loop_closure_events
      << ", \"robot_corrections\": " << stats_.robot_corrections
      << ", \"correction_sum_m\": " << fixed(stats_.correction_sum, 6)
      << ", \"correction_gain_m\": " << fixed(stats_.correction_gain, 6)
      << ",\n      \"landmark_error\": {\"match_radius\": "
      << fixed(config_.landmark_match_radius, 3)
      << ", \"matched\": " << in_true.matched
      << ", \"mean_error\": " << fixed(in_true.mean_error, 6)
      << ", \"matched_estimated_frame\": " << in_estimated.matched
      << ", \"mean_error_estimated_frame\": " << fixed(in_estimated.mean_error, 6) << "}"
      << ",\n      \"landmark_assignment\": {\"gate\": " << fixed(one_to_one.gate, 3)
      << ", \"landmarks\": " << one_to_one.landmarks
      << ", \"instances_seen\": " << one_to_one.instances_seen
      << ", \"matched_one_to_one\": " << one_to_one.matched
      << ", \"mean_error_one_to_one\": "
      << (one_to_one.matched > 0 ? fixed(one_to_one.mean_error, 6) : std::string("null"))
      << "}}}";
    return o.str();
}

std::string SimLayers::timingJson() const {
    const double frames = std::max(stats_.frames, 1);
    return "{\"free_space_ms_mean\": " + fixed(stats_.ms_free_space / frames, 3) +
           ", \"objects_ms_mean\": " + fixed(stats_.ms_objects / frames, 3) + "}";
}

}  // namespace helix_sim
