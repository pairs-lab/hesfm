/**
 * @file helix_planner_node.cpp
 * @brief ROS adapter around hesfm::HelixPlanner (HELIX active-SLAM goals).
 * @author Anonymous Authors
 * @date 2026
 *
 * All planning logic lives in the ROS-free library (helix_planner.h):
 * four-priority candidate generation, the seven-term utility, the validity
 * and risk gates, ranking, the loop-closure lifecycle and the target memory.
 * This node only converts messages, resolves the robot pose, maintains the
 * ray-carved free-space layer, tells the planner when the robot reached the
 * goal it last published on helix/top_goal (HelixPlanner::noteGoalAttempt)
 * and publishes the result.
 *
 * Subscriptions:
 *   - evidential_map (sensor_msgs/PointCloud2): mapper's evidential voxel map,
 *     fields found by name; its num_obs field (frames per cell) feeds the
 *     repeat discount (see mapCallback)
 *   - robot_pose (geometry_msgs/PoseStamped): robot pose (optional; TF is
 *     used whenever no message younger than pose_timeout exists)
 *   - object_landmarks (hesfm/ObjectLandmarkArray): sparse object landmarks
 *     (helix_object_layer_node)
 *   - occupancy_cloud (sensor_msgs/PointCloud2): current depth frame in the
 *     sensor frame (optional, use_occupancy); ray-carved into free space.
 *     launch/helix.launch remaps it to the semantic cloud.
 *
 * Publications:
 *   - helix/goals (hesfm/HelixGoalArray): ranked goals with term breakdown
 *   - helix/top_goal (geometry_msgs/PoseStamped): best goal
 *   - helix/goal_poses (geometry_msgs/PoseArray): goal poses for RViz
 *   - helix/goal_markers (visualization_msgs/MarkerArray): goal visualization
 *
 * Services:
 *   - get_exploration_goals (hesfm/GetExplorationGoals): on-demand goals
 *     (never changes the loop-closure state)
 */

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseArray.h>
#include <geometry_msgs/TransformStamped.h>
#include <visualization_msgs/MarkerArray.h>
#include <std_msgs/ColorRGBA.h>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>

#include "hesfm/helix_occupancy.h"
#include "hesfm/helix_planner.h"
#include "hesfm/helix_types.h"
#include "hesfm/helix_utility.h"

#include <hesfm/HelixGoalArray.h>
#include <hesfm/ObjectLandmarkArray.h>
#include <hesfm/GetExplorationGoals.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

/**
 * @brief HELIX planner node: a thin ROS adapter around hesfm::HelixPlanner.
 */
class HelixPlannerNode {
public:
    HelixPlannerNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), tf_listener_(tf_buffer_) {

        loadParameters();

        map_ = hesfm::HelixMapView(map_resolution_);
        occupancy_ = hesfm::HelixOccupancy(occupancy_config_);
        planner_.setConfig(planner_config_);

        setupInterfaces();

        const hesfm::HelixPlannerConfig& cfg = planner_config_;
        ROS_INFO("HELIX Planner Node initialized");
        ROS_INFO("  Map frame: %s", map_frame_.c_str());
        ROS_INFO("  Robot frame: %s", robot_frame_.c_str());
        ROS_INFO("  Planning period: %.2f s", planning_period_);
        ROS_INFO("  Map resolution: %.3f m", map_resolution_);
        ROS_INFO("  Sensor range: %.2f m", cfg.utility.sensor.range);
        ROS_INFO("  Risk gate: %.2f", cfg.risk_gate);
        ROS_INFO("  Tiers: P1 %s, P2 %s, P3 %s, P4 %s",
                 cfg.enable_p1 ? "on" : "off", cfg.enable_p2 ? "on" : "off",
                 cfg.enable_p3 ? "on" : "off", cfg.enable_p4 ? "on" : "off");
        if (use_occupancy_) {
            ROS_INFO("  Free-space layer: on (%.3f m voxels, carve range %.2f m)",
                     occupancy_config_.resolution, occupancy_max_range_);
        } else {
            ROS_INFO("  Free-space layer: off (legacy surface-only planning)");
        }
    }

private:
    // =========================================================================
    // Initialization
    // =========================================================================

    /// Read one private parameter; the current value is the default.
    template <typename T>
    void load(const std::string& name, T& value) {
        const T fallback = value;
        pnh_.param(name, value, fallback);
    }

    void loadParameters() {
        hesfm::HelixPlannerConfig& cfg = planner_config_;
        hesfm::HelixUtilityConfig& util = cfg.utility;

        // Node behaviour
        load("planning_period", planning_period_);
        load("map_frame", map_frame_);
        load("robot_frame", robot_frame_);
        load("map_resolution", map_resolution_);
        load("pose_timeout", pose_timeout_);
        load("landmark_timeout", landmark_timeout_);
        if (!(planning_period_ > 0.0) || !std::isfinite(planning_period_)) {
            ROS_WARN("planning_period must be positive, using 2.0 s");
            planning_period_ = 2.0;
        }
        if (!(map_resolution_ > 0.0) || !std::isfinite(map_resolution_)) {
            ROS_WARN("map_resolution must be positive, using 0.05 m");
            map_resolution_ = 0.05;
        }

        // Output and gates
        load("max_goals", cfg.max_goals);
        load("risk_gate", cfg.risk_gate);
        load("min_goal_dist", cfg.min_goal_dist);
        load("min_goal_yaw", cfg.min_goal_yaw);
        load("target_memory_radius", cfg.target_memory_radius);
        load("target_max_attempts", cfg.target_max_attempts);
        load("enable_p1", cfg.enable_p1);
        load("enable_p2", cfg.enable_p2);
        load("enable_p3", cfg.enable_p3);
        load("enable_p4", cfg.enable_p4);

        // P1: loop closure
        load("tau_lc", cfg.tau_lc);
        load("lc_standoff", cfg.lc_standoff);
        load("lc_cooldown", cfg.lc_cooldown);
        load("lc_reach_dist", cfg.lc_reach_dist);
        load("lc_reach_yaw", cfg.lc_reach_yaw);
        load("lc_timeout", cfg.lc_timeout);

        // P2: object re-observation
        load("tau_obs", cfg.tau_obs);
        load("reobs_standoff", cfg.reobs_standoff);
        load("num_ring_viewpoints", cfg.num_ring_viewpoints);

        // P3: semantic uncertainty
        load("tau_vacuity", cfg.tau_vacuity);
        load("coarse_factor", cfg.coarse_factor);
        load("cluster_radius", cfg.cluster_radius);
        load("min_cluster_size", cfg.min_cluster_size);
        load("max_clusters", cfg.max_clusters);

        // P4: frontier
        load("frontier_z_below", cfg.frontier_z_below);
        load("frontier_z_above", cfg.frontier_z_above);
        load("frontier_cluster_radius", cfg.frontier_cluster_radius);
        load("min_frontier_cluster", cfg.min_frontier_cluster);
        load("frontier_standoff_factors", cfg.frontier_standoff_factors);
        load("frontier_standoff_factor", cfg.frontier_standoff_factor);
        load("frontier_free_cost", cfg.frontier_free_cost);

        // Ranking
        load("bonus_lc", cfg.bonus_lc);
        load("bonus_reobs", cfg.bonus_reobs);
        load("bonus_vacuity", cfg.bonus_vacuity);
        load("bonus_frontier", cfg.bonus_frontier);
        load("dedup_dist", cfg.dedup_dist);
        load("dedup_yaw", cfg.dedup_yaw);

        // Utility weights
        load("w_ig", util.weights.w_ig);
        load("w_sn", util.weights.w_sn);
        load("w_tr", util.weights.w_tr);
        load("w_ur", util.weights.w_ur);
        load("w_mc", util.weights.w_mc);
        load("w_risk", util.weights.w_risk);
        load("w_3d", util.weights.w_3d);

        // Sensor frustum and mount
        load("sensor_range", util.sensor.range);
        load("sensor_fov_h", util.sensor.fov_h);
        load("sensor_fov_v", util.sensor.fov_v);
        load("num_rays", util.sensor.num_rays);
        load("mount_pitch_down", util.sensor.mount_pitch_down);
        std::vector<double> mount_offset = {0.0, 0.0, 0.0};
        load("mount_offset", mount_offset);
        if (mount_offset.size() == 3 && std::isfinite(mount_offset[0]) &&
            std::isfinite(mount_offset[1]) && std::isfinite(mount_offset[2])) {
            util.sensor.mount_offset = Eigen::Vector3d(
                mount_offset[0], mount_offset[1], mount_offset[2]);
        } else {
            ROS_WARN("mount_offset must be three finite numbers [x, y, z]; "
                     "using [0, 0, 0]");
        }

        // Remaining utility knobs
        load("task_relevance", util.task_relevance);
        load("obs_decay", util.obs_decay);
        load("vacuity_min", util.vacuity_min);
        load("repeat_decay", util.repeat_decay);
        load("ig_counts_unknown", util.ig_counts_unknown);
        if (!(util.repeat_decay > 0.0) || !(util.repeat_decay <= 1.0)) {
            ROS_WARN("repeat_decay must be in (0, 1], using 1.0 (no repeat discount)");
            util.repeat_decay = 1.0;
        }
        load("max_distance", util.max_distance);
        load("lambda_yaw", util.lambda_yaw);
        load("lambda_alt", util.lambda_alt);
        load("max_altitude_change", util.max_altitude_change);
        load("clearance_radius", util.clearance_radius);
        load("robot_radius", util.robot_radius);
        load("unknown_risk", util.unknown_risk);

        int lethal_cost = util.lethal_cost;
        load("lethal_cost", lethal_cost);
        util.lethal_cost =
            static_cast<int8_t>(std::min(std::max(lethal_cost, 0), 100));

        // Viewpoint validity
        std::string body_collision = "any_cell";
        load("body_collision", body_collision);
        std::transform(body_collision.begin(), body_collision.end(),
                       body_collision.begin(),
                       [](unsigned char ch) { return std::tolower(ch); });
        if (body_collision == "lethal_only") {
            util.body_collision = hesfm::HelixBodyCollision::LETHAL_ONLY;
        } else {
            if (body_collision != "any_cell") {
                ROS_WARN("body_collision '%s' is not 'any_cell' or "
                         "'lethal_only'; using 'any_cell'",
                         body_collision.c_str());
            }
            util.body_collision = hesfm::HelixBodyCollision::ANY_CELL;
        }
        load("allow_unknown_viewpoint", util.allow_unknown_viewpoint);

        // Free-space layer
        load("use_occupancy", use_occupancy_);
        load("occupancy_resolution", occupancy_config_.resolution);
        load("occupancy_log_odds_hit", occupancy_config_.log_odds_hit);
        load("occupancy_log_odds_miss", occupancy_config_.log_odds_miss);
        load("occupancy_log_odds_min", occupancy_config_.log_odds_min);
        load("occupancy_log_odds_max", occupancy_config_.log_odds_max);
        load("occupancy_threshold", occupancy_config_.occupied_threshold);
        occupancy_max_range_ = util.sensor.range;
        load("occupancy_max_range", occupancy_max_range_);
        load("occupancy_min_range", occupancy_min_range_);
        load("occupancy_stride", occupancy_stride_);
        load("occupancy_period", occupancy_period_);
        load("occupancy_tf_timeout", occupancy_tf_timeout_);
        occupancy_stride_ = std::max(occupancy_stride_, 1);
        if (!(occupancy_config_.resolution > 0.0) ||
            !std::isfinite(occupancy_config_.resolution)) {
            ROS_WARN("occupancy_resolution must be positive, using 0.1 m");
            occupancy_config_.resolution = 0.1;
        }
        const double ratio = occupancy_config_.resolution / map_resolution_;
        if (use_occupancy_ && std::fabs(ratio - std::round(ratio)) > 1e-6) {
            ROS_WARN("occupancy_resolution (%.4f m) is not an integer multiple "
                     "of map_resolution (%.4f m): the two grids do not line up",
                     occupancy_config_.resolution, map_resolution_);
        }
    }

    void setupInterfaces() {
        // Subscribers
        map_sub_ = nh_.subscribe("evidential_map", 1,
                                 &HelixPlannerNode::mapCallback, this);
        pose_sub_ = nh_.subscribe("robot_pose", 1,
                                  &HelixPlannerNode::poseCallback, this);
        landmark_sub_ = nh_.subscribe("object_landmarks", 1,
                                      &HelixPlannerNode::landmarkCallback, this);
        if (use_occupancy_) {
            occupancy_sub_ = nh_.subscribe(
                "occupancy_cloud", 1, &HelixPlannerNode::occupancyCallback, this);
        }

        // Publishers
        goals_pub_ = nh_.advertise<hesfm::HelixGoalArray>("helix/goals", 1);
        top_goal_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(
            "helix/top_goal", 1);
        pose_array_pub_ = nh_.advertise<geometry_msgs::PoseArray>(
            "helix/goal_poses", 1);
        marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
            "helix/goal_markers", 1);

        // Service
        goals_srv_ = nh_.advertiseService(
            "get_exploration_goals", &HelixPlannerNode::getGoalsCallback, this);

        // Planning timer
        plan_timer_ = nh_.createTimer(
            ros::Duration(std::max(0.05, planning_period_)),
            &HelixPlannerNode::planCallback, this);
    }

    // =========================================================================
    // Input callbacks
    // =========================================================================

    /**
     * @brief Rebuild the HelixMapView from the mapper's evidential cloud.
     *
     * Expected packed 32-byte layout:
     *   x FLOAT32 @0, y FLOAT32 @4, z FLOAT32 @8, label UINT32 @12,
     *   confidence FLOAT32 @16, vacuity FLOAT32 @20, conflict FLOAT32 @24,
     *   nav_cost FLOAT32 @28 (-1 = unknown, 0..100).
     *
     * Fields are located by name first; missing fields fall back to the
     * packed offsets above when the point step is large enough. An optional
     * FLOAT32 field "entropy" (found by name only) fills HelixCell::entropy.
     * An optional FLOAT32 field "num_obs" (found by name only: the number of
     * frames that updated the cell) fills HelixCell::num_obs; without it the
     * count stays 0 and the planner applies no repeat discount. The HESFM
     * mapper publishes num_obs at offset 32 (point_step 48). Whether the
     * field is there is logged on the first cloud and whenever that changes.
     */
    void mapCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        if (!sameFrame(msg->header.frame_id, map_frame_)) {
            ROS_WARN_THROTTLE(10.0,
                "evidential_map is in frame '%s', not map_frame '%s'; its "
                "cells are used as if they were in '%s'",
                msg->header.frame_id.c_str(), map_frame_.c_str(),
                map_frame_.c_str());
        }

        int off_x = -1, off_y = -1, off_z = -1, off_label = -1;
        int off_confidence = -1, off_vacuity = -1, off_conflict = -1;
        int off_nav_cost = -1, off_entropy = -1, off_num_obs = -1;

        for (const auto& f : msg->fields) {
            const bool f32 = (f.datatype == sensor_msgs::PointField::FLOAT32);
            const bool u32 = (f.datatype == sensor_msgs::PointField::UINT32);
            if      (f.name == "x"          && f32) off_x = static_cast<int>(f.offset);
            else if (f.name == "y"          && f32) off_y = static_cast<int>(f.offset);
            else if (f.name == "z"          && f32) off_z = static_cast<int>(f.offset);
            else if (f.name == "label"      && u32) off_label = static_cast<int>(f.offset);
            else if (f.name == "confidence" && f32) off_confidence = static_cast<int>(f.offset);
            else if (f.name == "vacuity"    && f32) off_vacuity = static_cast<int>(f.offset);
            else if (f.name == "conflict"   && f32) off_conflict = static_cast<int>(f.offset);
            else if (f.name == "nav_cost"   && f32) off_nav_cost = static_cast<int>(f.offset);
            else if (f.name == "entropy"    && f32) off_entropy = static_cast<int>(f.offset);
            else if (f.name == "num_obs"    && f32) off_num_obs = static_cast<int>(f.offset);
        }

        const bool packed = (msg->point_step >= 32);
        if (off_x < 0 || off_y < 0 || off_z < 0) {
            if (!packed) {
                ROS_ERROR_THROTTLE(5.0,
                    "evidential_map: xyz fields not found and point_step=%u "
                    "< 32, cannot parse", msg->point_step);
                return;
            }
            ROS_WARN_ONCE("evidential_map: xyz fields not found by name, "
                          "assuming packed 32-byte layout");
            off_x = 0;
            off_y = 4;
            off_z = 8;
        }
        if (off_label < 0 && packed)      off_label = 12;
        if (off_confidence < 0 && packed) off_confidence = 16;
        if (off_vacuity < 0 && packed)    off_vacuity = 20;
        if (off_conflict < 0 && packed)   off_conflict = 24;
        if (off_nav_cost < 0 && packed)   off_nav_cost = 28;

        const uint32_t step = msg->point_step;
        auto fits = [step](int offset, size_t bytes) {
            return offset >= 0 &&
                   static_cast<size_t>(offset) + bytes <= static_cast<size_t>(step);
        };
        if (step == 0 || !fits(off_x, 4) || !fits(off_y, 4) || !fits(off_z, 4)) {
            ROS_ERROR_THROTTLE(5.0, "evidential_map: invalid point layout "
                               "(point_step=%u)", step);
            return;
        }

        size_t num_points = static_cast<size_t>(msg->width) * msg->height;
        num_points = std::min(num_points, msg->data.size() / step);

        const bool has_num_obs = fits(off_num_obs, 4);
        size_t num_counted = 0;      // cells with num_obs > 0
        unsigned max_num_obs = 0;

        std::lock_guard<std::mutex> lock(data_mutex_);

        // Rebuild from scratch: the cloud always contains all observed cells.
        map_.clear();
        for (size_t i = 0; i < num_points; ++i) {
            const uint8_t* ptr = msg->data.data() + i * step;

            float x, y, z;
            std::memcpy(&x, ptr + off_x, sizeof(float));
            std::memcpy(&y, ptr + off_y, sizeof(float));
            std::memcpy(&z, ptr + off_z, sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                continue;
            }

            hesfm::HelixCell cell;
            if (fits(off_label, 4)) {
                uint32_t label;
                std::memcpy(&label, ptr + off_label, sizeof(uint32_t));
                cell.pred_class = (label > 127u)
                                      ? static_cast<int8_t>(-1)
                                      : static_cast<int8_t>(label);
            }
            if (fits(off_confidence, 4)) {
                float v;
                std::memcpy(&v, ptr + off_confidence, sizeof(float));
                if (std::isfinite(v)) cell.confidence = v;
            }
            if (fits(off_vacuity, 4)) {
                float v;
                std::memcpy(&v, ptr + off_vacuity, sizeof(float));
                if (std::isfinite(v)) cell.vacuity = v;
            }
            if (fits(off_conflict, 4)) {
                float v;
                std::memcpy(&v, ptr + off_conflict, sizeof(float));
                if (std::isfinite(v)) cell.conflict = v;
            }
            if (fits(off_nav_cost, 4)) {
                float v;
                std::memcpy(&v, ptr + off_nav_cost, sizeof(float));
                if (!std::isfinite(v) || v < 0.0f) {
                    cell.nav_cost = -1;
                } else {
                    cell.nav_cost =
                        static_cast<int8_t>(std::lround(std::min(v, 100.0f)));
                }
            }
            if (fits(off_entropy, 4)) {
                float v;
                std::memcpy(&v, ptr + off_entropy, sizeof(float));
                if (std::isfinite(v)) cell.entropy = v;
            }
            if (fits(off_num_obs, 4)) {
                float v;
                std::memcpy(&v, ptr + off_num_obs, sizeof(float));
                if (std::isfinite(v) && v > 0.0f) {
                    cell.num_obs =
                        static_cast<uint16_t>(std::lround(std::min(v, 65535.0f)));
                }
                if (cell.num_obs > 0) {
                    ++num_counted;
                    max_num_obs = std::max<unsigned>(max_num_obs, cell.num_obs);
                }
            }

            map_.upsert(Eigen::Vector3d(x, y, z), cell);
        }
        map_.finalize();
        has_map_ = true;
        logNumObs(has_num_obs, num_points, num_counted, max_num_obs);
    }

    /// Say once, and again whenever it changes, whether the evidential map
    /// carries num_obs, i.e. whether the repeat discount has its input.
    void logNumObs(bool has_num_obs, size_t num_points, size_t num_counted,
                   unsigned max_num_obs) {
        if (num_obs_logged_ && has_num_obs == map_had_num_obs_) {
            return;
        }
        num_obs_logged_ = true;
        map_had_num_obs_ = has_num_obs;
        const double decay = planner_config_.utility.repeat_decay;
        if (has_num_obs) {
            ROS_INFO("HELIX: evidential_map carries num_obs (%zu of %zu cells "
                     "counted, max %u frames); repeat discount %s "
                     "(repeat_decay %.3f)",
                     num_counted, num_points, max_num_obs,
                     decay < 1.0 ? "on" : "off", decay);
        } else if (decay < 1.0) {
            ROS_WARN("HELIX: evidential_map has no FLOAT32 num_obs field: every "
                     "cell counts as never seen, so repeat_decay %.3f has no "
                     "effect", decay);
        } else {
            ROS_INFO("HELIX: evidential_map has no num_obs field (repeat "
                     "discount off, repeat_decay 1)");
        }
    }

    void poseCallback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
        if (!sameFrame(msg->header.frame_id, map_frame_)) {
            ROS_WARN_THROTTLE(10.0,
                "robot_pose is in frame '%s', not map_frame '%s'; it is used "
                "as if it were in '%s'",
                msg->header.frame_id.c_str(), map_frame_.c_str(),
                map_frame_.c_str());
        }
        const Eigen::Isometry3d pose = poseToIsometry(msg->pose);
        if (!pose.matrix().allFinite()) {
            ROS_WARN_THROTTLE(10.0, "robot_pose is not finite, ignored");
            return;
        }

        std::lock_guard<std::mutex> lock(data_mutex_);
        pose_msg_ = pose;
        pose_msg_stamp_ = stampOrNow(msg->header.stamp);
        has_pose_msg_ = true;
    }

    void landmarkCallback(const hesfm::ObjectLandmarkArray::ConstPtr& msg) {
        std::string frame = msg->header.frame_id;
        if (frame.empty() && !msg->landmarks.empty()) {
            frame = msg->landmarks.front().header.frame_id;
        }
        if (!sameFrame(frame, map_frame_)) {
            ROS_WARN_THROTTLE(10.0,
                "object_landmarks are in frame '%s', not map_frame '%s'; they "
                "are used as if they were in '%s'",
                frame.c_str(), map_frame_.c_str(), map_frame_.c_str());
        }

        hesfm::HelixLandmarkList landmarks;
        landmarks.reserve(msg->landmarks.size());
        size_t skipped = 0;
        for (const auto& m : msg->landmarks) {
            const hesfm::HelixLandmark lm = toHelixLandmark(m);
            if (!lm.position.allFinite() || !lm.position_cov.allFinite()) {
                ++skipped;
                continue;
            }
            landmarks.push_back(lm);
        }
        if (skipped > 0) {
            ROS_WARN_THROTTLE(10.0, "object_landmarks: %zu landmark(s) with a "
                              "non-finite pose or covariance ignored", skipped);
        }

        std::lock_guard<std::mutex> lock(data_mutex_);
        landmarks_.swap(landmarks);
        landmark_stamp_ = stampOrNow(msg->header.stamp);
        has_landmarks_ = true;
    }

    /**
     * @brief Ray-carve one depth frame into the free-space layer.
     *
     * The cloud may be in any frame whose origin is the sensor origin. It is
     * moved to map_frame with TF at the message stamp. Organized clouds are
     * decimated by occupancy_stride in rows and columns, others by every
     * occupancy_stride-th point.
     */
    void occupancyCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        const ros::Time now = ros::Time::now();
        if (has_occupancy_ && occupancy_period_ > 0.0) {
            const double since = (now - last_occupancy_time_).toSec();
            if (since >= 0.0 && since < occupancy_period_) {
                return;  // rate limit; a negative value means the clock was reset
            }
        }

        if (msg->header.frame_id.empty() ||
            sameFrame(msg->header.frame_id, map_frame_)) {
            ROS_WARN_THROTTLE(10.0,
                "occupancy_cloud must be in a sensor frame (its origin is the "
                "ray origin), not '%s'; cloud ignored",
                msg->header.frame_id.c_str());
            return;
        }

        int off_x = -1, off_y = -1, off_z = -1;
        for (const auto& f : msg->fields) {
            if (f.datatype != sensor_msgs::PointField::FLOAT32) continue;
            if      (f.name == "x") off_x = static_cast<int>(f.offset);
            else if (f.name == "y") off_y = static_cast<int>(f.offset);
            else if (f.name == "z") off_z = static_cast<int>(f.offset);
        }
        const size_t step = msg->point_step;
        auto fits = [step](int offset) {
            return offset >= 0 && static_cast<size_t>(offset) + 4 <= step;
        };
        if (step == 0 || !fits(off_x) || !fits(off_y) || !fits(off_z)) {
            ROS_ERROR_THROTTLE(5.0, "occupancy_cloud: FLOAT32 x, y, z fields "
                               "not found (point_step=%u)", msg->point_step);
            return;
        }

        // Sensor pose in the map frame at the time of the frame.
        Eigen::Isometry3d map_from_sensor;
        try {
            map_from_sensor = transformToIsometry(tf_buffer_.lookupTransform(
                map_frame_, stripSlash(msg->header.frame_id), msg->header.stamp,
                ros::Duration(std::max(occupancy_tf_timeout_, 0.0))));
        } catch (tf2::TransformException& ex) {
            ROS_WARN_THROTTLE(5.0, "occupancy_cloud: no transform %s <- %s at "
                              "the cloud stamp, cloud ignored: %s",
                              map_frame_.c_str(), msg->header.frame_id.c_str(),
                              ex.what());
            return;
        }
        if (!map_from_sensor.matrix().allFinite()) {
            return;
        }

        const size_t width = msg->width;
        const size_t height = msg->height;
        const size_t available = msg->data.size() / step;
        const size_t stride = static_cast<size_t>(occupancy_stride_);
        const double min_range_sq = occupancy_min_range_ > 0.0
                                        ? occupancy_min_range_ * occupancy_min_range_
                                        : 0.0;

        std::vector<Eigen::Vector3d> hits;
        hits.reserve(width * height / (stride * (height > 1 ? stride : 1)) + 1);
        const size_t row_step = (height > 1) ? stride : 1;
        const size_t row_bytes = (msg->row_step >= width * step)
                                     ? static_cast<size_t>(msg->row_step)
                                     : width * step;
        for (size_t row = 0; row < height; row += row_step) {
            for (size_t col = 0; col < width; col += stride) {
                const size_t byte = row * row_bytes + col * step;
                if (byte + step > msg->data.size() ||
                    row * width + col >= available) {
                    break;
                }
                const uint8_t* ptr = msg->data.data() + byte;
                float x, y, z;
                std::memcpy(&x, ptr + off_x, sizeof(float));
                std::memcpy(&y, ptr + off_y, sizeof(float));
                std::memcpy(&z, ptr + off_z, sizeof(float));
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                    continue;
                }
                const Eigen::Vector3d p(x, y, z);
                if (p.squaredNorm() <= min_range_sq) {
                    continue;  // invalid depth (0, 0, 0) or the robot itself
                }
                hits.push_back(map_from_sensor * p);
            }
        }
        if (hits.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(data_mutex_);
        occupancy_.integrateScan(map_from_sensor.translation(), hits,
                                 std::vector<Eigen::Vector3d>(),
                                 occupancy_max_range_);
        last_occupancy_time_ = now;
        if (!has_occupancy_) {
            has_occupancy_ = true;
            ROS_INFO("HELIX: first occupancy_cloud integrated (%zu rays, %zu "
                     "known voxels); planning with the free-space layer",
                     hits.size(), occupancy_.size());
        }
    }

    // =========================================================================
    // Planning
    // =========================================================================

    void planCallback(const ros::TimerEvent&) {
        const ros::Time now = ros::Time::now();

        // TF is looked up outside the data lock.
        Eigen::Isometry3d robot_pose = Eigen::Isometry3d::Identity();
        if (!currentRobotPose(now, robot_pose)) {
            ROS_WARN_THROTTLE(5.0, "HELIX: cannot get robot pose (no fresh "
                              "robot_pose message, TF %s -> %s failed)",
                              map_frame_.c_str(), robot_frame_.c_str());
            return;
        }

        std::lock_guard<std::mutex> lock(data_mutex_);

        if (!has_map_) {
            ROS_WARN_THROTTLE(10.0, "HELIX: waiting for evidential map...");
            return;
        }

        // The robot reached the goal last published as the top goal: one
        // attempt at its target (counted once per goal).
        if (has_top_goal_ && !top_goal_noted_ &&
            samePose(robot_pose, top_goal_.pose, planner_.config().lc_reach_dist,
                     planner_.config().lc_reach_yaw)) {
            planner_.noteGoalAttempt(top_goal_);
            top_goal_noted_ = true;
        }

        hesfm::HelixPlanStats stats;
        const std::vector<hesfm::HelixCandidate> goals = planner_.plan(
            map_, occupancyLayer(), robot_pose, freshLandmarks(now),
            now.toSec(), &stats);

        logLifecycle(stats);

        // Remember the new top goal unless it is the one already tracked.
        if (!goals.empty() &&
            !(has_top_goal_ && goals.front().type == top_goal_.type &&
              samePose(goals.front().pose, top_goal_.pose, planner_.config().dedup_dist,
                       planner_.config().dedup_yaw))) {
            top_goal_ = goals.front();
            has_top_goal_ = true;
            top_goal_noted_ = false;
        }

        publishGoalArray(goals, stats, now);
        publishTopGoal(goals, now);
        publishPoseArray(goals, now);
        publishMarkers(goals, now);

        if (goals.empty()) {
            ROS_INFO_THROTTLE(10.0, "HELIX: no viable goals "
                              "(frontier cells: %zu, high-vacuity cells: %zu)",
                              stats.num_frontier_cells,
                              stats.num_high_vacuity_cells);
        } else {
            ROS_DEBUG("HELIX: %zu goals in %.1f ms (top: type %u, score %.3f); "
                      "returned P1 %d, P2 %d, P3 %d, P4 %d",
                      goals.size(), stats.ms_total,
                      static_cast<unsigned>(goals.front().type),
                      goals.front().score,
                      stats.tiers[0].returned, stats.tiers[1].returned,
                      stats.tiers[2].returned, stats.tiers[3].returned);
        }
    }

    /// True when @p a is within @p max_dist [m] and @p max_yaw [rad] of @p b.
    static bool samePose(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b,
                         double max_dist, double max_yaw) {
        const Eigen::Vector3d ha = a.linear() * Eigen::Vector3d::UnitX();
        const Eigen::Vector3d hb = b.linear() * Eigen::Vector3d::UnitX();
        const double dyaw = std::atan2(ha.y(), ha.x()) - std::atan2(hb.y(), hb.x());
        return (a.translation() - b.translation()).norm() <= max_dist &&
               std::fabs(std::atan2(std::sin(dyaw), std::cos(dyaw))) <= max_yaw;
    }

    /// The free-space layer, or nullptr while planning is surface-only.
    /// data_mutex_ must be held by the caller.
    const hesfm::HelixOccupancy* occupancyLayer() {
        if (!use_occupancy_) {
            return nullptr;
        }
        if (!has_occupancy_) {
            ROS_WARN_ONCE("HELIX: no occupancy_cloud received yet; planning in "
                          "legacy surface-only mode until one arrives");
            return nullptr;
        }
        return &occupancy_;
    }

    /// The landmark list, or an empty one when the last array is older than
    /// landmark_timeout. data_mutex_ must be held by the caller.
    const hesfm::HelixLandmarkList& freshLandmarks(const ros::Time& now) {
        static const hesfm::HelixLandmarkList kNone;
        if (!has_landmarks_) {
            return kNone;
        }
        const double age = (now - landmark_stamp_).toSec();
        if (std::fabs(age) > landmark_timeout_) {
            if (!landmarks_.empty()) {
                ROS_WARN_THROTTLE(10.0, "HELIX: object_landmarks are %.1f s old "
                                  "(landmark_timeout %.1f s), ignored",
                                  age, landmark_timeout_);
            }
            return kNone;
        }
        return landmarks_;
    }

    void logLifecycle(const hesfm::HelixPlanStats& stats) const {
        switch (stats.lc_ended) {
            case hesfm::HelixLcEnd::CLEARED:
                ROS_INFO("HELIX: loop-closure goal for landmark %d ended: "
                         "trigger cleared", stats.lc_ended_landmark_id);
                break;
            case hesfm::HelixLcEnd::REACHED:
                ROS_INFO("HELIX: loop-closure goal for landmark %d ended: "
                         "viewpoint reached, cooldown %.1f s",
                         stats.lc_ended_landmark_id,
                         planner_.config().lc_cooldown);
                break;
            case hesfm::HelixLcEnd::TIMEOUT:
                ROS_INFO("HELIX: loop-closure goal for landmark %d ended: "
                         "timeout, cooldown %.1f s",
                         stats.lc_ended_landmark_id,
                         planner_.config().lc_cooldown);
                break;
            case hesfm::HelixLcEnd::NONE:
                break;
        }
        if (stats.lc_activated) {
            ROS_INFO("HELIX: loop-closure goal for landmark %d activated",
                     stats.lc_active_landmark_id);
        }
    }

    // =========================================================================
    // Robot pose
    // =========================================================================

    /**
     * @brief Current robot pose in the map frame.
     *
     * A robot_pose message younger than pose_timeout wins; otherwise TF
     * (map_frame -> robot_frame, latest) is looked up, every time. Must be
     * called WITHOUT data_mutex_ held.
     */
    bool currentRobotPose(const ros::Time& now, Eigen::Isometry3d& pose) {
        {
            std::lock_guard<std::mutex> lock(data_mutex_);
            if (has_pose_msg_ &&
                std::fabs((now - pose_msg_stamp_).toSec()) < pose_timeout_) {
                pose = pose_msg_;
                return true;
            }
        }
        try {
            const geometry_msgs::TransformStamped transform =
                tf_buffer_.lookupTransform(map_frame_, robot_frame_, ros::Time(0));
            const Eigen::Isometry3d tf_pose = transformToIsometry(transform);
            if (!tf_pose.matrix().allFinite()) {
                return false;
            }
            // A static transform has stamp 0 and never goes stale.
            if (!transform.header.stamp.isZero()) {
                const double age = (now - transform.header.stamp).toSec();
                if (age > pose_timeout_) {
                    ROS_WARN_THROTTLE(10.0, "HELIX: the TF pose %s -> %s is "
                                      "%.1f s old", map_frame_.c_str(),
                                      robot_frame_.c_str(), age);
                }
            }
            pose = tf_pose;
            return true;
        } catch (tf2::TransformException& ex) {
            ROS_WARN_THROTTLE(5.0, "TF lookup failed: %s", ex.what());
            return false;
        }
    }

    // =========================================================================
    // Service
    // =========================================================================

    bool getGoalsCallback(hesfm::GetExplorationGoals::Request& req,
                          hesfm::GetExplorationGoals::Response& res) {
        const ros::Time now = ros::Time::now();

        // Use the request pose when it carries a valid orientation,
        // otherwise fall back to the current robot pose.
        Eigen::Isometry3d query_pose = Eigen::Isometry3d::Identity();
        const auto& q = req.robot_pose.orientation;
        const bool pose_in_request =
            (std::fabs(q.w) + std::fabs(q.x) + std::fabs(q.y) +
             std::fabs(q.z)) > 1e-6;
        if (pose_in_request) {
            query_pose = poseToIsometry(req.robot_pose);
        } else if (!currentRobotPose(now, query_pose)) {
            res.success = false;
            res.message = "No robot pose available (request empty, no fresh "
                          "robot_pose message, TF failed)";
            return true;
        }

        std::lock_guard<std::mutex> lock(data_mutex_);

        if (!has_map_) {
            res.success = false;
            res.message = "No evidential map received yet";
            return true;
        }

        // preview() is const: the loop-closure lifecycle of the planning
        // loop is not touched. A different max_goals runs on a copy.
        hesfm::HelixPlanStats stats;
        std::vector<hesfm::HelixCandidate> goals;
        const int max_goals = (req.max_goals > 0)
                                  ? static_cast<int>(std::min<uint32_t>(
                                        req.max_goals, 1000000u))
                                  : planner_.config().max_goals;
        if (max_goals == planner_.config().max_goals) {
            goals = planner_.preview(map_, occupancyLayer(), query_pose,
                                     freshLandmarks(now), now.toSec(), &stats);
        } else {
            hesfm::HelixPlanner copy = planner_;
            hesfm::HelixPlannerConfig cfg = copy.config();
            cfg.max_goals = max_goals;
            copy.setConfig(cfg);
            goals = copy.preview(map_, occupancyLayer(), query_pose,
                                 freshLandmarks(now), now.toSec(), &stats);
        }

        const float elapsed_ms = static_cast<float>(stats.ms_total);
        const Eigen::Vector3d robot_pos = query_pose.translation();
        const double risk_gate = planner_.config().risk_gate;

        res.goals.header.stamp = now;
        res.goals.header.frame_id = map_frame_;
        res.goals.goals.reserve(goals.size());
        for (size_t i = 0; i < goals.size(); ++i) {
            const hesfm::HelixCandidate& c = goals[i];

            hesfm::ExplorationGoal g;
            g.header = res.goals.header;
            g.pose = isometryToPose(c.pose);
            g.position = g.pose.position;
            g.orientation = g.pose.orientation;
            g.emi_value = c.terms.total;
            g.expected_info_gain = c.terms.ig;
            g.uncertainty_reduction = c.terms.ur;
            g.utility_score = c.score;
            g.distance_to_goal = static_cast<float>(
                (c.pose.translation() - robot_pos).norm());
            g.path_safety = static_cast<float>(1.0 - c.terms.risk);
            g.rank = static_cast<uint32_t>(i + 1);
            g.is_reachable = (c.terms.risk <= risk_gate);
            g.is_valid = true;

            res.goals.goals.push_back(g);
        }
        res.goals.num_goals = static_cast<uint32_t>(goals.size());
        if (!res.goals.goals.empty()) {
            res.goals.best_goal = res.goals.goals.front();
        }
        res.goals.current_coverage = 0.0f;  // coverage is not tracked
        res.goals.current_mean_uncertainty =
            static_cast<float>(stats.mean_cell_vacuity);
        res.goals.processing_time_ms = elapsed_ms;

        res.exploration_complete =
            (stats.num_frontier_cells == 0 && stats.mean_cell_vacuity < 0.2);
        res.goals.exploration_complete = res.exploration_complete;
        res.current_coverage = 0.0f;  // coverage is not tracked
        res.current_mean_uncertainty =
            static_cast<float>(stats.mean_cell_vacuity);
        res.num_frontiers = static_cast<uint32_t>(stats.num_frontier_clusters);
        res.num_unknown_cells = 0;
        res.computation_time_ms = elapsed_ms;
        res.success = true;
        res.message = goals.empty() ? "No viable goals" : "OK";
        return true;
    }

    // =========================================================================
    // Publishing
    // =========================================================================

    void publishGoalArray(const std::vector<hesfm::HelixCandidate>& goals,
                          const hesfm::HelixPlanStats& stats,
                          const ros::Time& stamp) {
        hesfm::HelixGoalArray msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.total_map_vacuity = stats.total_map_vacuity;
        msg.num_frontier_cells =
            static_cast<uint32_t>(stats.num_frontier_cells);
        msg.num_high_vacuity_cells =
            static_cast<uint32_t>(stats.num_high_vacuity_cells);
        msg.processing_time_ms = static_cast<float>(stats.ms_total);

        msg.goals.reserve(goals.size());
        for (size_t i = 0; i < goals.size(); ++i) {
            const hesfm::HelixCandidate& c = goals[i];

            hesfm::HelixGoal g;
            g.header = msg.header;
            g.pose = isometryToPose(c.pose);
            g.goal_type = static_cast<uint8_t>(c.type);
            g.terms.ig = c.terms.ig;
            g.terms.sn = c.terms.sn;
            g.terms.tr = c.terms.tr;
            g.terms.ur = c.terms.ur;
            g.terms.mc = c.terms.mc;
            g.terms.risk = c.terms.risk;
            g.terms.c3d = c.terms.c3d;
            g.terms.total = c.terms.total;
            g.score = c.score;
            g.rank = static_cast<uint32_t>(i + 1);
            g.target_landmark_id = c.target_landmark_id;
            g.target_vacuity = c.target_vacuity;

            msg.goals.push_back(g);
        }
        goals_pub_.publish(msg);
    }

    void publishTopGoal(const std::vector<hesfm::HelixCandidate>& goals,
                        const ros::Time& stamp) {
        if (goals.empty()) return;

        geometry_msgs::PoseStamped msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.pose = isometryToPose(goals.front().pose);
        top_goal_pub_.publish(msg);
    }

    void publishPoseArray(const std::vector<hesfm::HelixCandidate>& goals,
                          const ros::Time& stamp) {
        geometry_msgs::PoseArray msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.poses.reserve(goals.size());
        for (const auto& c : goals) {
            msg.poses.push_back(isometryToPose(c.pose));
        }
        pose_array_pub_.publish(msg);
    }

    void publishMarkers(const std::vector<hesfm::HelixCandidate>& goals,
                        const ros::Time& stamp) {
        visualization_msgs::MarkerArray markers;

        // Delete all previous markers
        visualization_msgs::Marker delete_marker;
        delete_marker.action = visualization_msgs::Marker::DELETEALL;
        markers.markers.push_back(delete_marker);

        for (size_t i = 0; i < goals.size(); ++i) {
            const hesfm::HelixCandidate& c = goals[i];

            // Goal viewpoint (arrow along the boresight)
            visualization_msgs::Marker arrow;
            arrow.header.frame_id = map_frame_;
            arrow.header.stamp = stamp;
            arrow.ns = "helix_goals";
            arrow.id = static_cast<int>(i);
            arrow.type = visualization_msgs::Marker::ARROW;
            arrow.action = visualization_msgs::Marker::ADD;
            arrow.pose = isometryToPose(c.pose);
            arrow.scale.x = 0.6;
            arrow.scale.y = 0.08;
            arrow.scale.z = 0.08;
            arrow.color = typeColor(c.type);
            arrow.lifetime = ros::Duration(planning_period_ + 0.5);
            markers.markers.push_back(arrow);

            // Utility breakdown text above the arrow
            visualization_msgs::Marker text;
            text.header = arrow.header;
            text.ns = "helix_goal_text";
            text.id = static_cast<int>(i);
            text.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
            text.action = visualization_msgs::Marker::ADD;
            text.pose.position = arrow.pose.position;
            text.pose.position.z += 0.35;
            text.pose.orientation.w = 1.0;
            text.scale.z = 0.18;
            text.color.r = text.color.g = text.color.b = 1.0f;
            text.color.a = 1.0f;

            char buf[96];
            std::snprintf(buf, sizeof(buf),
                          "#%u U=%.2f IG=%.2f SN=%.2f UR=%.2f R=%.2f",
                          static_cast<unsigned>(i + 1), c.terms.total,
                          c.terms.ig, c.terms.sn, c.terms.ur, c.terms.risk);
            text.text = buf;
            text.lifetime = arrow.lifetime;
            markers.markers.push_back(text);
        }

        marker_pub_.publish(markers);
    }

    /// Goal-type color: LC red, re-observation orange, vacuity yellow,
    /// frontier green.
    static std_msgs::ColorRGBA typeColor(hesfm::HelixGoalType type) {
        std_msgs::ColorRGBA color;
        color.a = 0.9f;
        switch (type) {
            case hesfm::HelixGoalType::LOOP_CLOSURE:
                color.r = 1.0f; color.g = 0.0f; color.b = 0.0f;
                break;
            case hesfm::HelixGoalType::OBJECT_REOBSERVATION:
                color.r = 1.0f; color.g = 0.5f; color.b = 0.0f;
                break;
            case hesfm::HelixGoalType::SEMANTIC_UNCERTAINTY:
                color.r = 1.0f; color.g = 1.0f; color.b = 0.0f;
                break;
            case hesfm::HelixGoalType::FRONTIER:
                color.r = 0.0f; color.g = 1.0f; color.b = 0.0f;
                break;
        }
        return color;
    }

    // =========================================================================
    // Conversion helpers
    // =========================================================================

    /// hesfm/ObjectLandmark -> hesfm::HelixLandmark, every field.
    static hesfm::HelixLandmark toHelixLandmark(const hesfm::ObjectLandmark& m) {
        hesfm::HelixLandmark lm;
        lm.id = m.id;
        lm.position = Eigen::Vector3d(m.pose.pose.position.x,
                                      m.pose.pose.position.y,
                                      m.pose.pose.position.z);
        // 6x6 row-major (x y z roll pitch yaw): the position block is the
        // upper-left 3x3.
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                lm.position_cov(r, c) =
                    m.pose.covariance[static_cast<size_t>(r * 6 + c)];
            }
        }
        lm.class_id =
            (m.class_id <= static_cast<uint32_t>(std::numeric_limits<int>::max()))
                ? static_cast<int>(m.class_id)
                : -1;
        lm.class_confidence = m.class_confidence;
        lm.class_vacuity = m.class_vacuity;
        switch (m.shape_type) {
            case hesfm::ObjectLandmark::CUBOID:
                lm.shape = hesfm::HelixShape::CUBOID;
                break;
            case hesfm::ObjectLandmark::CYLINDER:
                lm.shape = hesfm::HelixShape::CYLINDER;
                break;
            default:
                lm.shape = hesfm::HelixShape::ELLIPSOID;
                break;
        }
        lm.dimensions =
            Eigen::Vector3d(m.dimensions.x, m.dimensions.y, m.dimensions.z);
        lm.last_seen = m.last_seen.toSec();
        lm.num_observations = m.num_observations;
        lm.confirmed = m.confirmed;
        lm.distance_since_seen = m.distance_since_seen;
        return lm;
    }

    static std::string stripSlash(const std::string& frame) {
        return (!frame.empty() && frame.front() == '/') ? frame.substr(1) : frame;
    }

    /// True when @p frame names @p expected. An empty frame is not checked.
    static bool sameFrame(const std::string& frame, const std::string& expected) {
        return frame.empty() || stripSlash(frame) == stripSlash(expected);
    }

    /// The message stamp, or the receive time when the stamp is unset.
    static ros::Time stampOrNow(const ros::Time& stamp) {
        return stamp.isZero() ? ros::Time::now() : stamp;
    }

    static Eigen::Isometry3d transformToIsometry(
            const geometry_msgs::TransformStamped& transform) {
        Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
        iso.translation() = Eigen::Vector3d(transform.transform.translation.x,
                                            transform.transform.translation.y,
                                            transform.transform.translation.z);
        const Eigen::Quaterniond q(transform.transform.rotation.w,
                                   transform.transform.rotation.x,
                                   transform.transform.rotation.y,
                                   transform.transform.rotation.z);
        if (q.norm() > 1e-6) {
            iso.linear() = q.normalized().toRotationMatrix();
        }
        return iso;
    }

    static Eigen::Isometry3d poseToIsometry(const geometry_msgs::Pose& pose) {
        Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
        iso.translation() = Eigen::Vector3d(pose.position.x, pose.position.y,
                                            pose.position.z);
        const Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                                   pose.orientation.y, pose.orientation.z);
        if (q.norm() > 1e-6) {
            iso.linear() = q.normalized().toRotationMatrix();
        }
        return iso;
    }

    static geometry_msgs::Pose isometryToPose(const Eigen::Isometry3d& iso) {
        geometry_msgs::Pose pose;
        pose.position.x = iso.translation().x();
        pose.position.y = iso.translation().y();
        pose.position.z = iso.translation().z();
        const Eigen::Quaterniond q(iso.rotation());
        pose.orientation.x = q.x();
        pose.orientation.y = q.y();
        pose.orientation.z = q.z();
        pose.orientation.w = q.w();
        return pose;
    }

    // =========================================================================
    // Member Variables
    // =========================================================================

    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    // TF
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    // Subscribers
    ros::Subscriber map_sub_;
    ros::Subscriber pose_sub_;
    ros::Subscriber landmark_sub_;
    ros::Subscriber occupancy_sub_;

    // Publishers
    ros::Publisher goals_pub_;
    ros::Publisher top_goal_pub_;
    ros::Publisher pose_array_pub_;
    ros::Publisher marker_pub_;

    // Service / timer
    ros::ServiceServer goals_srv_;
    ros::Timer plan_timer_;

    // Shared planning state (input callbacks vs. timer / service)
    std::mutex data_mutex_;
    hesfm::HelixMapView map_;
    hesfm::HelixOccupancy occupancy_;
    hesfm::HelixPlanner planner_;
    hesfm::HelixLandmarkList landmarks_;
    ros::Time landmark_stamp_;
    bool has_landmarks_ = false;
    bool has_map_ = false;
    bool has_occupancy_ = false;
    ros::Time last_occupancy_time_;
    bool num_obs_logged_ = false;    ///< logNumObs() has reported once
    bool map_had_num_obs_ = false;   ///< the last evidential_map had num_obs

    // The goal last published on helix/top_goal, for the target memory
    hesfm::HelixCandidate top_goal_;
    bool has_top_goal_ = false;
    bool top_goal_noted_ = false;  ///< its attempt was already counted

    // Last robot_pose message
    Eigen::Isometry3d pose_msg_ = Eigen::Isometry3d::Identity();
    ros::Time pose_msg_stamp_;
    bool has_pose_msg_ = false;

    // Parameters
    hesfm::HelixPlannerConfig planner_config_;
    hesfm::HelixOccupancyConfig occupancy_config_;
    std::string map_frame_ = "map";
    std::string robot_frame_ = "base_link";
    double planning_period_ = 2.0;
    double map_resolution_ = 0.05;
    double pose_timeout_ = 1.0;
    double landmark_timeout_ = 5.0;

    bool use_occupancy_ = true;
    double occupancy_max_range_ = 4.5;
    double occupancy_min_range_ = 0.1;
    int occupancy_stride_ = 4;
    double occupancy_period_ = 0.2;
    double occupancy_tf_timeout_ = 0.1;
};

// =============================================================================
// Main
// =============================================================================

int main(int argc, char** argv) {
    ros::init(argc, argv, "helix_planner_node");

    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    try {
        HelixPlannerNode node(nh, pnh);
        ros::spin();
    } catch (const std::exception& e) {
        ROS_FATAL("Exception: %s", e.what());
        return 1;
    }

    return 0;
}
