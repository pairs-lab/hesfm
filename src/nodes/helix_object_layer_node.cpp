/**
 * @file helix_object_layer_node.cpp
 * @brief ROS node of the HELIX sparse object landmark layer.
 * @author Anonymous Authors
 * @date 2026
 *
 * Turns a labelled point cloud into persistent object landmarks whose
 * published covariance grows with the odometry drift since the last sighting
 * (hesfm/helix_objects.h). The HELIX planner tests that covariance for its
 * loop-closure (P1) and re-observation (P2) goals.
 *
 * Per cloud: transform to map_frame with TF at the cloud stamp, extract the
 * object instances (HelixObjectDetector), associate and fuse them
 * (HelixObjectMap), publish. Between clouds the drift model is fed by
 *   - drift_mode "distance":        TF map_frame -> robot_frame sampled by a
 *                                    timer (drift_rate, 20 Hz), or
 *   - drift_mode "odom_covariance": the covariance increments of a
 *                                    nav_msgs/Odometry topic.
 *
 * Subscriptions:
 *   - <cloud_topic> (sensor_msgs/PointCloud2): fields x y z, a label field
 *     (label_field, label_type) and an optional vacuity field; any frame.
 *   - <odom_topic> (nav_msgs/Odometry): only with drift_mode odom_covariance.
 *   - TF: map_frame <- cloud frame (and sensor_frame), map_frame <- robot_frame.
 *
 * Publications:
 *   - object_landmarks (hesfm/ObjectLandmarkArray): confirmed landmarks, in
 *     map_frame, every field filled.
 *   - object_landmark_markers (visualization_msgs/MarkerArray): shape,
 *     covariance ellipsoid and a text label per landmark.
 *
 * Parameters: config/helix_objects.yaml (flat, private namespace).
 */

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <nav_msgs/Odometry.h>
#include <geometry_msgs/TransformStamped.h>
#include <visualization_msgs/MarkerArray.h>
#include <std_msgs/ColorRGBA.h>
#include <XmlRpcValue.h>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include "hesfm/helix_objects.h"

#include <hesfm/ObjectLandmarkArray.h>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// =============================================================================
// PointCloud2 field access
// =============================================================================

/// Byte size of a sensor_msgs/PointField datatype (0 = unknown).
uint32_t datatypeSize(uint8_t datatype) {
    switch (datatype) {
        case sensor_msgs::PointField::INT8:
        case sensor_msgs::PointField::UINT8:   return 1;
        case sensor_msgs::PointField::INT16:
        case sensor_msgs::PointField::UINT16:  return 2;
        case sensor_msgs::PointField::INT32:
        case sensor_msgs::PointField::UINT32:
        case sensor_msgs::PointField::FLOAT32: return 4;
        case sensor_msgs::PointField::FLOAT64: return 8;
        default:                               return 0;
    }
}

/// Reads one scalar field of a point as a double.
struct FieldReader {
    bool valid = false;
    uint32_t offset = 0;
    uint8_t datatype = 0;

    double read(const uint8_t* point) const {
        const uint8_t* p = point + offset;
        switch (datatype) {
            case sensor_msgs::PointField::INT8:    return get<int8_t>(p);
            case sensor_msgs::PointField::UINT8:   return get<uint8_t>(p);
            case sensor_msgs::PointField::INT16:   return get<int16_t>(p);
            case sensor_msgs::PointField::UINT16:  return get<uint16_t>(p);
            case sensor_msgs::PointField::INT32:   return get<int32_t>(p);
            case sensor_msgs::PointField::UINT32:  return get<uint32_t>(p);
            case sensor_msgs::PointField::FLOAT32: return get<float>(p);
            case sensor_msgs::PointField::FLOAT64: return get<double>(p);
            default:                               return 0.0;
        }
    }

private:
    template <typename T>
    static double get(const uint8_t* p) {
        T v;
        std::memcpy(&v, p, sizeof(T));
        return static_cast<double>(v);
    }
};

/**
 * @brief Reader for the field `name` of `cloud`.
 * @param forced_datatype  0 = use the datatype the cloud declares; otherwise
 *                         read the bytes at the field's offset as this type.
 * @return invalid reader when the field is missing or does not fit a point.
 */
FieldReader makeReader(const sensor_msgs::PointCloud2& cloud,
                       const std::string& name, uint8_t forced_datatype = 0) {
    FieldReader reader;
    for (const sensor_msgs::PointField& f : cloud.fields) {
        if (f.name != name) continue;
        reader.offset = f.offset;
        reader.datatype = forced_datatype != 0 ? forced_datatype : f.datatype;
        const uint32_t size = datatypeSize(reader.datatype);
        reader.valid = size > 0 && f.offset + size <= cloud.point_step;
        break;
    }
    return reader;
}

/// "auto" -> 0, "uint8" / "uint32" / "float32" (and the other PointField
/// types) -> the PointField constant. False for an unknown name.
bool parseLabelType(const std::string& name, uint8_t& datatype) {
    if (name == "auto")    { datatype = 0; return true; }
    if (name == "int8")    { datatype = sensor_msgs::PointField::INT8; return true; }
    if (name == "uint8")   { datatype = sensor_msgs::PointField::UINT8; return true; }
    if (name == "int16")   { datatype = sensor_msgs::PointField::INT16; return true; }
    if (name == "uint16")  { datatype = sensor_msgs::PointField::UINT16; return true; }
    if (name == "int32")   { datatype = sensor_msgs::PointField::INT32; return true; }
    if (name == "uint32")  { datatype = sensor_msgs::PointField::UINT32; return true; }
    if (name == "float32") { datatype = sensor_msgs::PointField::FLOAT32; return true; }
    if (name == "float64") { datatype = sensor_msgs::PointField::FLOAT64; return true; }
    return false;
}

bool hostIsBigEndian() {
    const uint16_t probe = 1;
    uint8_t first;
    std::memcpy(&first, &probe, 1);
    return first == 0;
}

// =============================================================================
// Small geometry helpers
// =============================================================================

Eigen::Isometry3d toEigen(const geometry_msgs::Transform& t) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = Eigen::Vector3d(t.translation.x, t.translation.y,
                                      t.translation.z);
    Eigen::Quaterniond q(t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z);
    if (q.norm() < 1e-9) q = Eigen::Quaterniond::Identity();
    T.linear() = q.normalized().toRotationMatrix();
    return T;
}

double yawOf(const Eigen::Matrix3d& R) { return std::atan2(R(1, 0), R(0, 0)); }

double wrapAngle(double a) { return std::atan2(std::sin(a), std::cos(a)); }

geometry_msgs::Quaternion toMsg(const Eigen::Quaterniond& q) {
    geometry_msgs::Quaternion m;
    m.x = q.x();
    m.y = q.y();
    m.z = q.z();
    m.w = q.w();
    return m;
}

geometry_msgs::Quaternion yawQuaternion(double yaw) {
    return toMsg(Eigen::Quaterniond(
        Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())));
}

/// Deterministic colour per class id (golden-ratio hue steps).
std_msgs::ColorRGBA classColor(int class_id, float alpha) {
    const double h = std::fmod(0.13 + 0.618033988749895 * std::max(class_id, 0), 1.0) * 6.0;
    const int sector = static_cast<int>(h) % 6;
    const double f = h - std::floor(h);
    const double v = 0.95, s = 0.75;
    const double p = v * (1.0 - s), q = v * (1.0 - s * f), t = v * (1.0 - s * (1.0 - f));
    double r = v, g = t, b = p;
    switch (sector) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
    std_msgs::ColorRGBA c;
    c.r = static_cast<float>(r);
    c.g = static_cast<float>(g);
    c.b = static_cast<float>(b);
    c.a = alpha;
    return c;
}

}  // namespace

/**
 * @brief HELIX object layer node: labelled cloud in, object landmarks with a
 *        growing covariance out.
 */
class HelixObjectLayerNode {
public:
    HelixObjectLayerNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), tf_listener_(tf_buffer_) {

        loadParameters();

        detector_ = hesfm::HelixObjectDetector(detector_config_);
        map_ = hesfm::HelixObjectMap(map_config_);

        setupInterfaces();

        ROS_INFO("HELIX Object Layer Node initialized");
        ROS_INFO("  Map frame: %s, robot frame: %s", map_frame_.c_str(),
                 robot_frame_.c_str());
        ROS_INFO("  Cloud: %s (label field '%s' as %s, vacuity field '%s')",
                 cloud_topic_.c_str(), label_field_.c_str(), label_type_.c_str(),
                 vacuity_field_.empty() ? "<none>" : vacuity_field_.c_str());
        ROS_INFO("  Drift mode: %s", drift_mode_.c_str());
        ROS_INFO("  Drift (placeholders until calibrated): q_xy %.4g m^2/m, "
                 "q_z %.4g m^2/m, q_psi_s %.4g rad^2/m, q_psi_r %.4g rad^2/rad",
                 map_config_.q_xy, map_config_.q_z, map_config_.q_psi_s,
                 map_config_.q_psi_r);
        ROS_INFO("  Object classes: %zu of %d, view convention: %s",
                 detector_config_.object_classes.size(),
                 detector_config_.num_classes, view_convention_.c_str());
    }

private:
    // =========================================================================
    // Initialization
    // =========================================================================

    /// Read a list of non-negative ints; keep `value` when the key is unset.
    void loadIntList(const std::string& name, std::vector<int>& value) {
        std::vector<int> v;
        if (pnh_.getParam(name, v)) value = v;
    }

    /// Read a list of int lists (e.g. [[4, 7]]); keep `value` when unset.
    void loadIntListList(const std::string& name,
                         std::vector<std::vector<int>>& value) {
        XmlRpc::XmlRpcValue raw;
        if (!pnh_.getParam(name, raw)) return;
        if (raw.getType() != XmlRpc::XmlRpcValue::TypeArray) {
            throw std::runtime_error("parameter " + name + " must be a list of int lists");
        }
        std::vector<std::vector<int>> groups;
        for (int i = 0; i < raw.size(); ++i) {
            if (raw[i].getType() != XmlRpc::XmlRpcValue::TypeArray) {
                throw std::runtime_error("parameter " + name + " must be a list of int lists");
            }
            std::vector<int> group;
            for (int j = 0; j < raw[i].size(); ++j) {
                if (raw[i][j].getType() != XmlRpc::XmlRpcValue::TypeInt) {
                    throw std::runtime_error("parameter " + name + " must hold ints");
                }
                group.push_back(static_cast<int>(raw[i][j]));
            }
            groups.push_back(group);
        }
        value = groups;
    }

    void loadParameters() {
        // ---- frames and input ------------------------------------------------
        pnh_.param<std::string>("map_frame", map_frame_, "map");
        pnh_.param<std::string>("robot_frame", robot_frame_, "base_link");
        pnh_.param<std::string>("sensor_frame", sensor_frame_, "");
        pnh_.param<std::string>("cloud_topic", cloud_topic_, "semantic_cloud");
        pnh_.param<std::string>("label_field", label_field_, "label");
        pnh_.param<std::string>("label_type", label_type_, "auto");
        pnh_.param<std::string>("vacuity_field", vacuity_field_, "");
        pnh_.param("point_stride", point_stride_, 1);
        pnh_.param("tf_timeout", tf_timeout_, 0.1);
        if (!parseLabelType(label_type_, label_datatype_)) {
            throw std::runtime_error("label_type must be auto, uint8, uint32 or float32 "
                                     "(got '" + label_type_ + "')");
        }
        point_stride_ = std::max(point_stride_, 1);

        // ---- drift source ----------------------------------------------------
        pnh_.param<std::string>("drift_mode", drift_mode_, "distance");
        pnh_.param<std::string>("odom_topic", odom_topic_, "odom");
        pnh_.param("drift_rate", drift_rate_, 20.0);
        pnh_.param("drift_min_step", drift_min_step_, 0.01);
        pnh_.param("drift_min_yaw", drift_min_yaw_, 0.01);
        if (drift_mode_ != "distance" && drift_mode_ != "odom_covariance") {
            throw std::runtime_error("drift_mode must be distance or odom_covariance "
                                     "(got '" + drift_mode_ + "')");
        }
        drift_rate_ = std::max(drift_rate_, 1.0);

        // ---- detector (defaults: hesfm::HelixObjectDetectorConfig) ----------
        hesfm::HelixObjectDetectorConfig& d = detector_config_;
        pnh_.param("num_classes", d.num_classes, d.num_classes);
        loadIntList("object_classes", d.object_classes);
        loadIntList("structural_classes", d.structural_classes);
        loadIntListList("merge_groups", d.merge_groups);
        loadIntList("cuboid_classes", d.cuboid_classes);
        loadIntList("cylinder_classes", d.cylinder_classes);
        pnh_.param("cylinder_aspect_min", d.cylinder_aspect_min, d.cylinder_aspect_min);
        pnh_.param("cylinder_height_ratio", d.cylinder_height_ratio, d.cylinder_height_ratio);
        pnh_.param("cluster_voxel", d.cluster_voxel, d.cluster_voxel);
        pnh_.param("min_points", d.min_points, d.min_points);
        pnh_.param("min_range", d.min_range, d.min_range);
        pnh_.param("max_range", d.max_range, d.max_range);
        pnh_.param("theta_min", d.theta_min, d.theta_min);
        pnh_.param("sigma_l0", d.sigma_l0, d.sigma_l0);
        pnh_.param("k_l", d.k_l, d.k_l);
        pnh_.param("sigma_d0", d.sigma_d0, d.sigma_d0);
        pnh_.param("k_d", d.k_d, d.k_d);
        pnh_.param("kappa_p", d.kappa_p, d.kappa_p);
        pnh_.param("min_dimension", d.min_dimension, d.min_dimension);
        if (d.num_classes <= 0) throw std::runtime_error("num_classes must be > 0");
        if (d.cluster_voxel <= 0.0) throw std::runtime_error("cluster_voxel must be > 0");

        // ---- landmark map (defaults: hesfm::HelixObjectMapConfig) -----------
        hesfm::HelixObjectMapConfig& m = map_config_;
        m.merge_groups = d.merge_groups;
        pnh_.param("q_xy", m.q_xy, m.q_xy);
        pnh_.param("q_z", m.q_z, m.q_z);
        pnh_.param("q_psi_s", m.q_psi_s, m.q_psi_s);
        pnh_.param("q_psi_r", m.q_psi_r, m.q_psi_r);
        pnh_.param("q_t", m.q_t, m.q_t);
        pnh_.param("q_psi_t", m.q_psi_t, m.q_psi_t);
        pnh_.param("max_step_m", m.max_step_m, m.max_step_m);
        pnh_.param("chi2_gate", m.chi2_gate, m.chi2_gate);
        pnh_.param("max_association_distance", m.max_association_distance,
                   m.max_association_distance);
        pnh_.param("require_class_match", m.require_class_match, m.require_class_match);
        pnh_.param("sigma_min", m.sigma_min, m.sigma_min);
        pnh_.param("min_update_interval", m.min_update_interval, m.min_update_interval);
        pnh_.param("min_observations", m.min_observations, m.min_observations);
        pnh_.param("shape_smoothing", m.shape_smoothing, m.shape_smoothing);
        pnh_.param("class_theta_floor", m.class_theta_floor, m.class_theta_floor);
        pnh_.param("birth_overlap_margin", m.birth_overlap_margin, m.birth_overlap_margin);
        pnh_.param("logodds_hit", m.logodds_hit, m.logodds_hit);
        pnh_.param("logodds_miss", m.logodds_miss, m.logodds_miss);
        pnh_.param("logodds_min", m.logodds_min, m.logodds_min);
        pnh_.param("logodds_max", m.logodds_max, m.logodds_max);
        pnh_.param("stale_logodds", m.stale_logodds, m.stale_logodds);
        pnh_.param("tentative_max_misses", m.tentative_max_misses, m.tentative_max_misses);
        pnh_.param("view_angle_margin", m.view_angle_margin, m.view_angle_margin);
        pnh_.param("view_range_margin", m.view_range_margin, m.view_range_margin);
        pnh_.param("loop_closure_drift_var", m.loop_closure_drift_var,
                   m.loop_closure_drift_var);

        // ---- sensor view for miss handling (defaults: HelixSensorView) ------
        pnh_.param<std::string>("view_convention", view_convention_, "optical");
        pnh_.param("view_fov_h", view_.horizontal_fov, view_.horizontal_fov);
        pnh_.param("view_fov_v", view_.vertical_fov, view_.vertical_fov);
        pnh_.param("view_min_range", view_.min_range, view_.min_range);
        pnh_.param("view_max_range", view_.max_range, view_.max_range);
        if (view_convention_ != "optical" && view_convention_ != "body" &&
            view_convention_ != "none") {
            throw std::runtime_error("view_convention must be optical, body or none "
                                     "(got '" + view_convention_ + "')");
        }
        // A landmark outside the detector's range band can never be detected,
        // so it must not count as a miss either.
        if (view_.min_range < d.min_range || view_.max_range > d.max_range) {
            ROS_WARN("view range [%.2f, %.2f] m is clamped to the detector range "
                     "[%.2f, %.2f] m", view_.min_range, view_.max_range,
                     d.min_range, d.max_range);
            view_.min_range = std::max(view_.min_range, d.min_range);
            view_.max_range = std::min(view_.max_range, d.max_range);
        }

        // ---- output ----------------------------------------------------------
        pnh_.param("publish_unconfirmed", publish_unconfirmed_, false);
        pnh_.param("republish_period", republish_period_, 1.0);
        pnh_.param("yaw_variance", yaw_variance_, M_PI * M_PI / 12.0);
        pnh_.param("publish_markers", publish_markers_, true);
        pnh_.param("marker_sigma_scale", marker_sigma_scale_, 2.0);
    }

    void setupInterfaces() {
        landmarks_pub_ = nh_.advertise<hesfm::ObjectLandmarkArray>(
            "object_landmarks", 1, true);
        if (publish_markers_) {
            markers_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
                "object_landmark_markers", 1, true);
        }

        cloud_sub_ = nh_.subscribe(cloud_topic_, 4,
                                   &HelixObjectLayerNode::cloudCallback, this);

        if (drift_mode_ == "distance") {
            drift_timer_ = nh_.createTimer(
                ros::Duration(1.0 / drift_rate_),
                &HelixObjectLayerNode::driftTimerCallback, this);
        } else {
            odom_sub_ = nh_.subscribe(odom_topic_, 50,
                                      &HelixObjectLayerNode::odomCallback, this);
        }

        if (republish_period_ > 0.0) {
            republish_timer_ = nh_.createTimer(
                ros::Duration(republish_period_),
                &HelixObjectLayerNode::republishTimerCallback, this);
        }
    }

    // =========================================================================
    // Drift growth
    // =========================================================================

    /// drift_mode distance: sample TF map_frame -> robot_frame and feed the
    /// motion since the last committed sample to the drift model.
    void driftTimerCallback(const ros::TimerEvent&) {
        geometry_msgs::TransformStamped tf;
        try {
            tf = tf_buffer_.lookupTransform(map_frame_, robot_frame_, ros::Time(0));
        } catch (const tf2::TransformException& e) {
            ROS_WARN_THROTTLE(5.0, "HELIX objects: no TF %s -> %s, drift is not "
                              "accumulated (%s)", map_frame_.c_str(),
                              robot_frame_.c_str(), e.what());
            return;
        }
        const Eigen::Isometry3d T = toEigen(tf.transform);
        const Eigen::Vector3d position = T.translation();
        const double yaw = yawOf(T.linear());
        const ros::Time stamp = tf.header.stamp;

        if (!have_drift_sample_ || stamp < drift_stamp_) {
            // First sample, or time went backwards (bag loop): restart.
            drift_position_ = position;
            drift_yaw_ = yaw;
            drift_stamp_ = stamp;
            have_drift_sample_ = true;
            return;
        }

        const Eigen::Vector3d delta = position - drift_position_;
        const double delta_yaw = wrapAngle(yaw - drift_yaw_);
        const double dt = (stamp - drift_stamp_).toSec();
        // Pose jitter of a standing robot must not count as travelled
        // distance: wait for a real step. A sample is still committed once
        // per second so that the time-based terms (q_t, q_psi_t) advance.
        if (delta.norm() < drift_min_step_ &&
            std::abs(delta_yaw) < drift_min_yaw_ && dt < 1.0) {
            return;
        }

        if (!map_.addOdometryIncrement(position, delta, delta_yaw, dt)) {
            ++num_rejected_increments_;
            ROS_WARN_THROTTLE(5.0, "HELIX objects: odometry increment of %.2f m "
                              "rejected (max_step_m %.2f, %lu rejected so far)",
                              delta.norm(), map_config_.max_step_m,
                              static_cast<unsigned long>(num_rejected_increments_));
        }
        drift_position_ = position;
        drift_yaw_ = yaw;
        drift_stamp_ = stamp;
    }

    /// drift_mode odom_covariance: feed the increments of the odometry
    /// source's own pose covariance (6x6 row-major, x y z roll pitch yaw).
    void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        Eigen::Matrix3d sigma_pp;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                sigma_pp(r, c) = msg->pose.covariance[6 * r + c];
            }
        }
        const double sigma_psi2 = msg->pose.covariance[35];
        const Eigen::Vector3d position(msg->pose.pose.position.x,
                                       msg->pose.pose.position.y,
                                       msg->pose.pose.position.z);
        if (sigma_pp.trace() <= 0.0 && sigma_psi2 <= 0.0) {
            ROS_WARN_THROTTLE(10.0, "HELIX objects: %s carries a zero pose "
                              "covariance, so no landmark covariance grows; use "
                              "drift_mode distance", odom_topic_.c_str());
        }

        if (!have_odom_sample_ || msg->header.stamp < odom_stamp_) {
            odom_sigma_pp_ = sigma_pp;
            odom_sigma_psi2_ = sigma_psi2;
            odom_position_ = position;
            odom_stamp_ = msg->header.stamp;
            have_odom_sample_ = true;
            return;
        }

        // Odometry frame -> map frame (identity when they are the same).
        Eigen::Isometry3d T_map_odom = Eigen::Isometry3d::Identity();
        if (!msg->header.frame_id.empty() && msg->header.frame_id != map_frame_) {
            try {
                T_map_odom = toEigen(tf_buffer_.lookupTransform(
                    map_frame_, msg->header.frame_id, ros::Time(0)).transform);
            } catch (const tf2::TransformException& e) {
                // Keep the previous sample: the next increment covers this one.
                ROS_WARN_THROTTLE(5.0, "HELIX objects: no TF %s -> %s (%s)",
                                  map_frame_.c_str(), msg->header.frame_id.c_str(),
                                  e.what());
                return;
            }
        }
        const Eigen::Matrix3d R = T_map_odom.linear();
        const Eigen::Matrix3d d_sigma = R * (sigma_pp - odom_sigma_pp_) * R.transpose();
        const double d_psi2 = sigma_psi2 - odom_sigma_psi2_;
        const double distance = (position - odom_position_).norm();

        if (!map_.addOdometryCovarianceIncrement(d_sigma, d_psi2,
                                                 T_map_odom * position, distance)) {
            ++num_rejected_increments_;
            ROS_WARN_THROTTLE(5.0, "HELIX objects: odometry covariance increment "
                              "rejected (step %.2f m, max_step_m %.2f, %lu rejected "
                              "so far)", distance, map_config_.max_step_m,
                              static_cast<unsigned long>(num_rejected_increments_));
        }
        odom_sigma_pp_ = sigma_pp;
        odom_sigma_psi2_ = sigma_psi2;
        odom_position_ = position;
        odom_stamp_ = msg->header.stamp;
    }

    // =========================================================================
    // Cloud processing
    // =========================================================================

    /// TF map_frame <- frame at `stamp` (latest when the stamp is zero).
    bool lookupToMap(const std::string& frame, const ros::Time& stamp,
                     Eigen::Isometry3d& T_map_frame) {
        try {
            const geometry_msgs::TransformStamped tf =
                stamp.isZero()
                    ? tf_buffer_.lookupTransform(map_frame_, frame, ros::Time(0))
                    : tf_buffer_.lookupTransform(map_frame_, frame, stamp,
                                                 ros::Duration(tf_timeout_));
            T_map_frame = toEigen(tf.transform);
            return true;
        } catch (const tf2::TransformException& e) {
            ROS_WARN_THROTTLE(5.0, "HELIX objects: no TF %s -> %s at the cloud "
                              "stamp, cloud dropped (%s)", map_frame_.c_str(),
                              frame.c_str(), e.what());
            return false;
        }
    }

    void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        const ros::WallTime wall_start = ros::WallTime::now();
        const sensor_msgs::PointCloud2& cloud = *msg;

        // ---- layout checks ---------------------------------------------------
        const FieldReader rx = makeReader(cloud, "x");
        const FieldReader ry = makeReader(cloud, "y");
        const FieldReader rz = makeReader(cloud, "z");
        const FieldReader rlabel = makeReader(cloud, label_field_, label_datatype_);
        if (!rx.valid || !ry.valid || !rz.valid || !rlabel.valid) {
            ROS_WARN_THROTTLE(5.0, "HELIX objects: cloud dropped, it needs the "
                              "fields x, y, z and '%s' (as %s)",
                              label_field_.c_str(), label_type_.c_str());
            ++num_dropped_clouds_;
            return;
        }
        FieldReader rvac;
        if (!vacuity_field_.empty()) {
            rvac = makeReader(cloud, vacuity_field_);
            if (!rvac.valid) {
                ROS_WARN_THROTTLE(30.0, "HELIX objects: cloud has no field '%s', "
                                  "vacuity 0 is assumed", vacuity_field_.c_str());
            }
        }
        const size_t num_points = static_cast<size_t>(cloud.width) * cloud.height;
        if (cloud.point_step == 0 ||
            cloud.data.size() < num_points * cloud.point_step ||
            (cloud.is_bigendian != 0) != hostIsBigEndian()) {
            ROS_WARN_THROTTLE(5.0, "HELIX objects: cloud dropped, malformed data "
                              "or foreign byte order");
            ++num_dropped_clouds_;
            return;
        }

        // ---- transforms ------------------------------------------------------
        const ros::Time stamp =
            cloud.header.stamp.isZero() ? ros::Time::now() : cloud.header.stamp;
        Eigen::Isometry3d T_map_cloud;
        if (!lookupToMap(cloud.header.frame_id, cloud.header.stamp, T_map_cloud)) {
            ++num_dropped_clouds_;
            return;
        }
        // The sensor is at the origin of the cloud frame unless sensor_frame
        // names another one (needed when the cloud is already in a fixed frame).
        Eigen::Isometry3d T_map_sensor = T_map_cloud;
        if (!sensor_frame_.empty() && sensor_frame_ != cloud.header.frame_id &&
            !lookupToMap(sensor_frame_, cloud.header.stamp, T_map_sensor)) {
            ++num_dropped_clouds_;
            return;
        }

        // ---- points to the map frame -----------------------------------------
        points_.clear();
        labels_.clear();
        vacuity_.clear();
        const size_t expected = num_points / static_cast<size_t>(point_stride_) + 1;
        points_.reserve(expected);
        labels_.reserve(expected);
        if (rvac.valid) vacuity_.reserve(expected);

        const uint8_t* data = cloud.data.data();
        for (size_t i = 0; i < num_points; i += static_cast<size_t>(point_stride_)) {
            const uint8_t* p = data + i * cloud.point_step;
            const Eigen::Vector3d local(rx.read(p), ry.read(p), rz.read(p));
            const double label = rlabel.read(p);
            if (!local.allFinite() || !std::isfinite(label)) continue;
            points_.push_back(T_map_cloud * local);
            labels_.push_back(static_cast<int>(std::lround(label)));
            if (rvac.valid) {
                const double v = rvac.read(p);
                vacuity_.push_back(std::isfinite(v) ? std::min(std::max(v, 0.0), 1.0) : 1.0);
            }
        }

        // ---- detect, associate, fuse -----------------------------------------
        const std::vector<hesfm::ObjectDetection> detections = detector_.detect(
            points_, labels_, vacuity_, T_map_sensor.translation());

        hesfm::HelixObjectUpdateResult result;
        if (view_convention_ == "none") {
            result = map_.update(detections, stamp.toSec());
        } else {
            // view_ holds the field of view and the range band.
            hesfm::HelixSensorView view = view_;
            view.position = T_map_sensor.translation();
            view.rotation =
                view_convention_ == "optical"
                    ? hesfm::HelixSensorView::fromOptical(view.position,
                                                          T_map_sensor.linear()).rotation
                    : T_map_sensor.linear();
            result = map_.update(detections, stamp.toSec(), view);
        }

        ++num_clouds_;
        publish(stamp);
        last_cloud_publish_ = ros::Time::now();

        for (const hesfm::HelixAssociationEvent& e : result.events) {
            if (!e.loop_closure) continue;
            ROS_INFO("HELIX objects: landmark %u re-observed after drift "
                     "(max drift var %.3f m^2, innovation %.3f m, d2 %.2f)",
                     e.landmark_id, e.max_drift_var, e.innovation.norm(),
                     e.mahalanobis2);
        }

        const double ms = (ros::WallTime::now() - wall_start).toSec() * 1e3;
        ROS_INFO_THROTTLE(5.0, "HELIX objects: cloud %lu (%zu pts, %zu detections, "
                          "%.1f ms), %zu landmarks (%zu confirmed), odometer %.1f m, "
                          "%lu clouds dropped",
                          static_cast<unsigned long>(num_clouds_), points_.size(),
                          detections.size(), ms, map_.size(), map_.numConfirmed(),
                          map_.odometer(),
                          static_cast<unsigned long>(num_dropped_clouds_));
    }

    /// Keep the published covariance growing when no cloud arrives.
    void republishTimerCallback(const ros::TimerEvent&) {
        const ros::Time now = ros::Time::now();
        if (map_.size() == 0) return;
        if (!last_cloud_publish_.isZero() &&
            (now - last_cloud_publish_).toSec() < republish_period_) {
            return;
        }
        publish(now);
    }

    // =========================================================================
    // Output
    // =========================================================================

    void publish(const ros::Time& stamp) {
        hesfm::ObjectLandmarkArray array;
        array.header.stamp = stamp;
        array.header.frame_id = map_frame_;
        visualization_msgs::MarkerArray markers;
        const bool want_markers = publish_markers_;
        if (want_markers) {
            visualization_msgs::Marker clear;
            clear.header = array.header;
            clear.action = visualization_msgs::Marker::DELETEALL;
            markers.markers.push_back(clear);
        }

        // tracks() is sorted by id, so the output order is deterministic.
        for (const hesfm::HelixObjectTrack& track : map_.tracks()) {
            const bool confirmed = track.state == hesfm::HelixTrackState::CONFIRMED;
            if (!confirmed && !publish_unconfirmed_) continue;
            const hesfm::HelixLandmark lm = map_.toLandmark(track);
            if (lm.class_id < 0) {
                // The message has no "unknown" class id.
                ROS_WARN_THROTTLE(10.0, "HELIX objects: landmark %u has no class "
                                  "mass yet and is not published", lm.id);
                continue;
            }

            hesfm::ObjectLandmark out;
            out.header = array.header;
            out.id = lm.id;
            out.pose.pose.position.x = lm.position.x();
            out.pose.pose.position.y = lm.position.y();
            out.pose.pose.position.z = lm.position.z();
            out.pose.pose.orientation = yawQuaternion(track.yaw);
            // 6x6 row-major (x y z roll pitch yaw). Position block: published
            // covariance P + D. Shapes are gravity aligned, so roll and pitch
            // carry no uncertainty; the yaw variance is not estimated and is
            // the yaw_variance parameter.
            out.pose.covariance.fill(0.0);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    out.pose.covariance[6 * r + c] = lm.position_cov(r, c);
                }
            }
            out.pose.covariance[35] = yaw_variance_;
            out.shape_type = static_cast<uint8_t>(lm.shape);
            out.dimensions.x = lm.dimensions.x();
            out.dimensions.y = lm.dimensions.y();
            out.dimensions.z = lm.dimensions.z();
            out.class_id = static_cast<uint32_t>(lm.class_id);
            out.class_confidence = lm.class_confidence;
            out.class_vacuity = lm.class_vacuity;
            out.last_seen.fromSec(std::max(lm.last_seen, 0.0));
            out.num_observations = lm.num_observations;
            out.confirmed = lm.confirmed;
            out.distance_since_seen = lm.distance_since_seen;
            array.landmarks.push_back(out);

            if (want_markers) appendMarkers(out, track, markers);
        }

        landmarks_pub_.publish(array);
        if (want_markers) markers_pub_.publish(markers);
    }

    /// Shape, covariance ellipsoid and text label of one landmark.
    void appendMarkers(const hesfm::ObjectLandmark& lm,
                       const hesfm::HelixObjectTrack& track,
                       visualization_msgs::MarkerArray& markers) const {
        const float alpha = lm.confirmed ? 0.8f : 0.3f;

        visualization_msgs::Marker shape;
        shape.header = lm.header;
        shape.ns = "helix_object_shape";
        shape.id = static_cast<int>(lm.id);
        shape.action = visualization_msgs::Marker::ADD;
        switch (lm.shape_type) {
            case hesfm::ObjectLandmark::CUBOID:
                shape.type = visualization_msgs::Marker::CUBE;
                break;
            case hesfm::ObjectLandmark::CYLINDER:
                shape.type = visualization_msgs::Marker::CYLINDER;
                break;
            default:
                shape.type = visualization_msgs::Marker::SPHERE;
                break;
        }
        shape.pose = lm.pose.pose;
        // Dimensions are full extents, which is what RViz scales expect.
        shape.scale.x = std::max(lm.dimensions.x, 1e-3);
        shape.scale.y = std::max(lm.dimensions.y, 1e-3);
        shape.scale.z = std::max(lm.dimensions.z, 1e-3);
        shape.color = classColor(static_cast<int>(lm.class_id), alpha);
        markers.markers.push_back(shape);

        // k-sigma ellipsoid of the published position covariance.
        const Eigen::Matrix3d cov = track.publishedCovariance();
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(
            0.5 * (cov + cov.transpose()));
        Eigen::Matrix3d axes = eig.eigenvectors();
        if (axes.determinant() < 0.0) axes.col(2) = -axes.col(2);
        visualization_msgs::Marker ellipsoid;
        ellipsoid.header = lm.header;
        ellipsoid.ns = "helix_object_covariance";
        ellipsoid.id = static_cast<int>(lm.id);
        ellipsoid.action = visualization_msgs::Marker::ADD;
        ellipsoid.type = visualization_msgs::Marker::SPHERE;
        ellipsoid.pose.position = lm.pose.pose.position;
        ellipsoid.pose.orientation = toMsg(Eigen::Quaterniond(axes).normalized());
        const Eigen::Vector3d sigma = eig.eigenvalues().cwiseMax(0.0).cwiseSqrt();
        ellipsoid.scale.x = std::max(2.0 * marker_sigma_scale_ * sigma.x(), 1e-3);
        ellipsoid.scale.y = std::max(2.0 * marker_sigma_scale_ * sigma.y(), 1e-3);
        ellipsoid.scale.z = std::max(2.0 * marker_sigma_scale_ * sigma.z(), 1e-3);
        ellipsoid.color.r = 1.0f;
        ellipsoid.color.g = 0.2f;
        ellipsoid.color.b = 0.2f;
        ellipsoid.color.a = 0.25f;
        markers.markers.push_back(ellipsoid);

        visualization_msgs::Marker text;
        text.header = lm.header;
        text.ns = "helix_object_label";
        text.id = static_cast<int>(lm.id);
        text.action = visualization_msgs::Marker::ADD;
        text.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
        text.pose.position = lm.pose.pose.position;
        text.pose.position.z += 0.5 * lm.dimensions.z + 0.15;
        text.pose.orientation.w = 1.0;
        text.scale.z = 0.12;
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0f;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "#%u c%u %.2f | var %.3f",
                      lm.id, lm.class_id, lm.class_confidence,
                      cov.diagonal().maxCoeff());
        text.text = buf;
        markers.markers.push_back(text);
    }

    // =========================================================================
    // Member Variables
    // =========================================================================

    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    ros::Subscriber cloud_sub_;
    ros::Subscriber odom_sub_;
    ros::Publisher landmarks_pub_;
    ros::Publisher markers_pub_;
    ros::Timer drift_timer_;
    ros::Timer republish_timer_;

    hesfm::HelixObjectDetectorConfig detector_config_;
    hesfm::HelixObjectMapConfig map_config_;
    hesfm::HelixObjectDetector detector_;
    hesfm::HelixObjectMap map_;

    // Frames and input
    std::string map_frame_ = "map";
    std::string robot_frame_ = "base_link";
    std::string sensor_frame_;
    std::string cloud_topic_ = "semantic_cloud";
    std::string label_field_ = "label";
    std::string label_type_ = "auto";
    uint8_t label_datatype_ = 0;
    std::string vacuity_field_;
    int point_stride_ = 1;
    double tf_timeout_ = 0.1;

    // Sensor view (field of view and range band; the pose is set per cloud)
    std::string view_convention_ = "optical";
    hesfm::HelixSensorView view_;

    // Drift source
    std::string drift_mode_ = "distance";
    std::string odom_topic_ = "odom";
    double drift_rate_ = 20.0;
    double drift_min_step_ = 0.01;
    double drift_min_yaw_ = 0.01;

    bool have_drift_sample_ = false;
    Eigen::Vector3d drift_position_ = Eigen::Vector3d::Zero();
    double drift_yaw_ = 0.0;
    ros::Time drift_stamp_;

    bool have_odom_sample_ = false;
    Eigen::Matrix3d odom_sigma_pp_ = Eigen::Matrix3d::Zero();
    double odom_sigma_psi2_ = 0.0;
    Eigen::Vector3d odom_position_ = Eigen::Vector3d::Zero();
    ros::Time odom_stamp_;

    // Output
    bool publish_unconfirmed_ = false;
    double republish_period_ = 1.0;
    double yaw_variance_ = M_PI * M_PI / 12.0;
    bool publish_markers_ = true;
    double marker_sigma_scale_ = 2.0;
    ros::Time last_cloud_publish_;

    // Reused buffers and counters
    std::vector<Eigen::Vector3d> points_;
    std::vector<int> labels_;
    std::vector<double> vacuity_;
    uint64_t num_clouds_ = 0;
    uint64_t num_dropped_clouds_ = 0;
    uint64_t num_rejected_increments_ = 0;
};

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) {
    ros::init(argc, argv, "helix_object_layer_node");

    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    try {
        HelixObjectLayerNode node(nh, pnh);
        ros::spin();
    } catch (const std::exception& e) {
        ROS_FATAL("Exception: %s", e.what());
        return 1;
    }

    return 0;
}
