/**
 * @file helix_planner_node.cpp
 * @brief ROS node implementing the HELIX four-priority active-SLAM goal pipeline.
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 *
 * Generates candidate viewpoints in four priority tiers and scores every
 * candidate with the seven-term HELIX utility (hesfm::HelixUtility):
 *
 *   P1 LOOP_CLOSURE         revisit drifted object landmarks (cov > tau_lc)
 *   P2 OBJECT_REOBSERVATION ring viewpoints around uncertain landmarks
 *   P3 SEMANTIC_UNCERTAINTY ring viewpoints at high-vacuity cell clusters
 *   P4 FRONTIER             ring viewpoints at frontier cell clusters
 *
 * Candidates whose collision risk exceeds risk_gate are discarded. Survivors
 * are ranked by score = U(v) + type bonus; if any loop-closure candidate
 * survives it strictly preempts the top published goal.
 *
 * Subscriptions:
 *   - evidential_map (sensor_msgs/PointCloud2): mapper's evidential voxel map
 *   - robot_pose (geometry_msgs/PoseStamped): robot pose (optional, TF fallback)
 *   - object_landmarks (hesfm/ObjectLandmarkArray): sparse object landmarks
 *
 * Publications:
 *   - helix/goals (hesfm/HelixGoalArray): ranked goals with term breakdown
 *   - helix/top_goal (geometry_msgs/PoseStamped): best goal
 *   - helix/goal_poses (geometry_msgs/PoseArray): goal poses for RViz
 *   - helix/goal_markers (visualization_msgs/MarkerArray): goal visualization
 *
 * Services:
 *   - get_exploration_goals (hesfm/GetExplorationGoals): on-demand goals
 */

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseArray.h>
#include <visualization_msgs/MarkerArray.h>
#include <std_msgs/ColorRGBA.h>

#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "hesfm/helix_utility.h"

#include <hesfm/HelixGoalArray.h>
#include <hesfm/ObjectLandmarkArray.h>
#include <hesfm/GetExplorationGoals.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

/**
 * @brief HELIX planner node: four-priority goal generation scored by the
 *        seven-term viewpoint utility over the evidential map.
 */
class HelixPlannerNode {
public:
    HelixPlannerNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), tf_listener_(tf_buffer_) {

        loadParameters();

        map_ = hesfm::HelixMapView(map_resolution_);
        utility_.setConfig(utility_config_);

        setupInterfaces();

        ROS_INFO("HELIX Planner Node initialized");
        ROS_INFO("  Map frame: %s", map_frame_.c_str());
        ROS_INFO("  Robot frame: %s", robot_frame_.c_str());
        ROS_INFO("  Planning period: %.2f s", planning_period_);
        ROS_INFO("  Map resolution: %.3f m", map_resolution_);
        ROS_INFO("  Sensor range: %.2f m", utility_config_.sensor.range);
        ROS_INFO("  Risk gate: %.2f", risk_gate_);
    }

private:
    // =========================================================================
    // Types
    // =========================================================================

    /// One scored candidate viewpoint in the four-priority pipeline.
    struct Candidate {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        uint8_t type = hesfm::HelixGoal::FRONTIER;
        hesfm::HelixTerms terms;
        double score = 0.0;
        int landmark_id = -1;
        double target_vacuity = 0.0;
    };

    /// Greedy spatial cluster; the seed (first member) acts as the center
    /// during assignment.
    struct Cluster {
        Eigen::Vector3d seed = Eigen::Vector3d::Zero();
        std::vector<Eigen::Vector3d> members;
    };

    /// Map statistics gathered during one candidate-generation pass.
    struct PlanStats {
        size_t num_frontier_cells = 0;
        size_t num_high_vacuity_cells = 0;
        size_t num_frontier_clusters = 0;
        double total_map_vacuity = 0.0;
        double mean_cell_vacuity = 1.0;
    };

    // =========================================================================
    // Initialization
    // =========================================================================

    void loadParameters() {
        // Node behaviour
        pnh_.param("planning_period", planning_period_, 2.0);
        pnh_.param("max_goals", max_goals_, 10);
        pnh_.param<std::string>("map_frame", map_frame_, "map");
        pnh_.param<std::string>("robot_frame", robot_frame_, "base_link");
        pnh_.param("map_resolution", map_resolution_, 0.05);

        // Goal-generation thresholds
        pnh_.param("tau_lc", tau_lc_, 0.25);
        pnh_.param("tau_obs", tau_obs_, 0.15);
        pnh_.param("lc_cooldown", lc_cooldown_, 15.0);
        pnh_.param("lc_standoff", lc_standoff_, 1.2);
        pnh_.param("reobs_standoff", reobs_standoff_, 1.5);
        pnh_.param("num_ring_viewpoints", num_ring_viewpoints_, 8);
        pnh_.param("tau_vacuity", tau_vacuity_, 0.25);
        pnh_.param("cluster_radius", cluster_radius_, 0.8);
        pnh_.param("min_cluster_size", min_cluster_size_, 5);
        pnh_.param("max_clusters", max_clusters_, 15);
        pnh_.param("frontier_free_cost", frontier_free_cost_, 50);
        pnh_.param("frontier_cluster_radius", frontier_cluster_radius_, 0.5);
        pnh_.param("min_frontier_cluster", min_frontier_cluster_, 5);
        pnh_.param("frontier_standoff_factor", frontier_standoff_factor_, 0.7);
        pnh_.param("risk_gate", risk_gate_, 0.85);

        // Type prior bonuses
        pnh_.param("bonus_lc", bonus_lc_, 0.3);
        pnh_.param("bonus_reobs", bonus_reobs_, 0.2);
        pnh_.param("bonus_vacuity", bonus_vacuity_, 0.1);
        pnh_.param("bonus_frontier", bonus_frontier_, 0.0);

        // Utility weights
        pnh_.param("w_ig", utility_config_.weights.w_ig, 1.0);
        pnh_.param("w_sn", utility_config_.weights.w_sn, 0.5);
        pnh_.param("w_tr", utility_config_.weights.w_tr, 0.5);
        pnh_.param("w_ur", utility_config_.weights.w_ur, 0.75);
        pnh_.param("w_mc", utility_config_.weights.w_mc, 0.5);
        pnh_.param("w_risk", utility_config_.weights.w_risk, 0.75);
        pnh_.param("w_3d", utility_config_.weights.w_3d, 0.5);

        // Sensor frustum model
        pnh_.param("sensor_range", utility_config_.sensor.range, 4.5);
        pnh_.param("sensor_fov_h", utility_config_.sensor.fov_h, 1.518);
        pnh_.param("sensor_fov_v", utility_config_.sensor.fov_v, 1.012);
        pnh_.param("num_rays", utility_config_.sensor.num_rays, 256);

        // Remaining utility knobs
        pnh_.param("task_relevance", utility_config_.task_relevance,
                   std::vector<double>());
        pnh_.param("obs_decay", utility_config_.obs_decay, 0.9);
        pnh_.param("vacuity_min", utility_config_.vacuity_min, 0.05);
        pnh_.param("max_distance", utility_config_.max_distance, 10.0);
        pnh_.param("lambda_yaw", utility_config_.lambda_yaw, 0.2);
        pnh_.param("lambda_alt", utility_config_.lambda_alt, 0.3);
        pnh_.param("max_altitude_change", utility_config_.max_altitude_change, 2.0);
        pnh_.param("clearance_radius", utility_config_.clearance_radius, 0.5);
        pnh_.param("robot_radius", utility_config_.robot_radius, 0.3);
        pnh_.param("unknown_risk", utility_config_.unknown_risk, 0.5);

        int lethal_cost = 90;
        pnh_.param("lethal_cost", lethal_cost, 90);
        utility_config_.lethal_cost =
            static_cast<int8_t>(std::min(std::max(lethal_cost, 0), 100));
    }

    void setupInterfaces() {
        // Subscribers
        map_sub_ = nh_.subscribe("evidential_map", 1,
                                 &HelixPlannerNode::mapCallback, this);
        pose_sub_ = nh_.subscribe("robot_pose", 1,
                                  &HelixPlannerNode::poseCallback, this);
        landmark_sub_ = nh_.subscribe("object_landmarks", 1,
                                      &HelixPlannerNode::landmarkCallback, this);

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
    // Callbacks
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
     * packed offsets above when the point step is large enough.
     */
    void mapCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        int off_x = -1, off_y = -1, off_z = -1, off_label = -1;
        int off_confidence = -1, off_vacuity = -1, off_conflict = -1;
        int off_nav_cost = -1;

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
                cell.pred_class = (label == 255u)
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

            map_.upsert(Eigen::Vector3d(x, y, z), cell);
        }
        map_.finalize();
        has_map_ = true;
    }

    void poseCallback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        robot_pose_ = poseToIsometry(msg->pose);
        has_pose_ = true;
    }

    void landmarkCallback(const hesfm::ObjectLandmarkArray::ConstPtr& msg) {
        std::lock_guard<std::mutex> lock(data_mutex_);
        landmarks_ = *msg;
    }

    void planCallback(const ros::TimerEvent&) {
        const ros::WallTime t_start = ros::WallTime::now();

        std::lock_guard<std::mutex> lock(data_mutex_);

        if (!has_map_) {
            ROS_WARN_THROTTLE(10.0, "HELIX: waiting for evidential map...");
            return;
        }
        if (!has_pose_ && !getRobotPoseFromTF()) {
            ROS_WARN_THROTTLE(5.0, "HELIX: cannot get robot pose");
            return;
        }

        PlanStats stats;
        const std::vector<Candidate> goals =
            generateCandidates(robot_pose_, max_goals_, true, stats);

        const float elapsed_ms = static_cast<float>(
            (ros::WallTime::now() - t_start).toSec() * 1000.0);
        const ros::Time stamp = ros::Time::now();

        publishGoalArray(goals, stats, elapsed_ms, stamp);
        publishTopGoal(goals, stamp);
        publishPoseArray(goals, stamp);
        publishMarkers(goals, stamp);

        if (goals.empty()) {
            ROS_INFO_THROTTLE(10.0, "HELIX: no viable goals "
                              "(frontier cells: %zu, high-vacuity cells: %zu)",
                              stats.num_frontier_cells,
                              stats.num_high_vacuity_cells);
        } else {
            ROS_DEBUG("HELIX: published %zu goals in %.1f ms (top: type %u, "
                      "score %.3f)", goals.size(), elapsed_ms,
                      static_cast<unsigned>(goals.front().type),
                      goals.front().score);
        }
    }

    // =========================================================================
    // Candidate pipeline
    // =========================================================================

    /**
     * @brief Run the four-priority candidate pipeline. data_mutex_ must be
     *        held by the caller.
     *
     * @param robot_pose         pose used for motion cost / approach path
     * @param max_goals          maximum number of goals returned
     * @param record_lc_triggers update last_lc_trigger_ for surviving
     *                           loop-closure goals (timer only; the service
     *                           must not mutate cooldown state)
     * @param stats              filled with map statistics of this pass
     */
    std::vector<Candidate> generateCandidates(const Eigen::Isometry3d& robot_pose,
                                              int max_goals,
                                              bool record_lc_triggers,
                                              PlanStats& stats) {
        const ros::Time now = ros::Time::now();
        const Eigen::Vector3d robot_pos = robot_pose.translation();

        stats.total_map_vacuity = map_.totalVacuity();
        stats.mean_cell_vacuity =
            (map_.size() > 0)
                ? stats.total_map_vacuity / static_cast<double>(map_.size())
                : 1.0;

        std::vector<Candidate> candidates;

        // ── P1: loop closure on drifted landmarks ─────────────────────────
        std::set<uint32_t> p1_handled;
        for (const auto& lm : landmarks_.landmarks) {
            if (maxPositionVariance(lm) <= tau_lc_) continue;

            const auto it = last_lc_trigger_.find(lm.id);
            if (it != last_lc_trigger_.end() &&
                (now - it->second).toSec() <= lc_cooldown_) {
                continue;  // still cooling down; P2 may pick it up
            }
            p1_handled.insert(lm.id);

            const Eigen::Vector3d lm_pos = pointToEigen(lm.pose.pose.position);
            Eigen::Vector3d dir = robot_pos - lm_pos;
            dir.z() = 0.0;
            if (dir.norm() < 1e-6) {
                dir = Eigen::Vector3d::UnitX();
            } else {
                dir.normalize();
            }
            Eigen::Vector3d viewpoint = lm_pos + lc_standoff_ * dir;
            viewpoint.z() = robot_pos.z();

            Candidate c;
            c.pose = lookAtViewpoint(viewpoint, lm_pos);
            c.type = hesfm::HelixGoal::LOOP_CLOSURE;
            c.landmark_id = static_cast<int>(lm.id);
            if (!scoreCandidate(robot_pose, c)) continue;

            candidates.push_back(c);
            if (record_lc_triggers) {
                last_lc_trigger_[lm.id] = now;
            }
        }

        // ── P2: re-observation of uncertain landmarks ─────────────────────
        for (const auto& lm : landmarks_.landmarks) {
            if (p1_handled.count(lm.id) > 0) continue;
            if (maxPositionVariance(lm) <= tau_obs_) continue;

            const Eigen::Vector3d lm_pos = pointToEigen(lm.pose.pose.position);
            Candidate best;
            if (bestRingViewpoint(robot_pose, lm_pos, reobs_standoff_,
                                  hesfm::HelixGoal::OBJECT_REOBSERVATION,
                                  static_cast<int>(lm.id), 0.0, best)) {
                candidates.push_back(best);
            }
        }

        // ── P3: high-vacuity (semantically uncertain) clusters ────────────
        const std::vector<Eigen::Vector3d> hv_cells =
            map_.highVacuityCells(tau_vacuity_);
        stats.num_high_vacuity_cells = hv_cells.size();

        for (const auto& cluster : greedyCluster(hv_cells, cluster_radius_,
                                                 min_cluster_size_,
                                                 max_clusters_)) {
            const Eigen::Vector3d centroid = clusterCentroid(cluster);

            double mean_vacuity = 0.0;
            size_t count = 0;
            for (const auto& p : cluster.members) {
                const hesfm::HelixCell* cell = map_.at(p);
                if (cell) {
                    mean_vacuity += cell->vacuity;
                    ++count;
                }
            }
            if (count > 0) mean_vacuity /= static_cast<double>(count);

            Candidate best;
            if (bestRingViewpoint(robot_pose, centroid, reobs_standoff_,
                                  hesfm::HelixGoal::SEMANTIC_UNCERTAINTY,
                                  -1, mean_vacuity, best)) {
                candidates.push_back(best);
            }
        }

        // ── P4: frontier clusters ─────────────────────────────────────────
        const std::vector<Eigen::Vector3d> frontier_cells = map_.frontierCells(
            static_cast<int8_t>(std::min(std::max(frontier_free_cost_, 0), 100)));
        stats.num_frontier_cells = frontier_cells.size();

        const auto frontier_clusters =
            greedyCluster(frontier_cells, frontier_cluster_radius_,
                          min_frontier_cluster_, max_clusters_);
        stats.num_frontier_clusters = frontier_clusters.size();

        const double frontier_standoff =
            frontier_standoff_factor_ * utility_config_.sensor.range;
        for (const auto& cluster : frontier_clusters) {
            Candidate best;
            if (bestRingViewpoint(robot_pose, clusterCentroid(cluster),
                                  frontier_standoff,
                                  hesfm::HelixGoal::FRONTIER,
                                  -1, 0.0, best)) {
                candidates.push_back(best);
            }
        }

        // ── Arbitration: score-sorted with strict P1 preemption ───────────
        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) {
                      return a.score > b.score;
                  });

        for (size_t i = 0; i < candidates.size(); ++i) {
            if (candidates[i].type == hesfm::HelixGoal::LOOP_CLOSURE) {
                std::rotate(candidates.begin(), candidates.begin() + i,
                            candidates.begin() + i + 1);
                break;
            }
        }

        if (max_goals > 0 &&
            candidates.size() > static_cast<size_t>(max_goals)) {
            candidates.resize(static_cast<size_t>(max_goals));
        }
        return candidates;
    }

    /**
     * @brief Evaluate the utility of a candidate and apply the risk gate.
     * @return false when the candidate is discarded (risk > risk_gate)
     */
    bool scoreCandidate(const Eigen::Isometry3d& robot_pose, Candidate& c) const {
        c.terms = utility_.evaluate(map_, c.pose, robot_pose);
        if (c.terms.risk > risk_gate_) return false;
        c.score = c.terms.total + typeBonus(c.type);
        return true;
    }

    /**
     * @brief Best surviving viewpoint on a horizontal ring around a target.
     *
     * Places num_ring_viewpoints poses at the given radius around @p target
     * at the robot's altitude, each facing the target, and keeps the
     * highest-scoring one that passes the risk gate.
     */
    bool bestRingViewpoint(const Eigen::Isometry3d& robot_pose,
                           const Eigen::Vector3d& target, double radius,
                           uint8_t type, int landmark_id,
                           double target_vacuity, Candidate& best) const {
        const int n = std::max(1, num_ring_viewpoints_);
        bool found = false;

        for (int i = 0; i < n; ++i) {
            const double angle =
                2.0 * M_PI * static_cast<double>(i) / static_cast<double>(n);
            const Eigen::Vector3d position(target.x() + radius * std::cos(angle),
                                           target.y() + radius * std::sin(angle),
                                           robot_pose.translation().z());

            Candidate c;
            c.pose = lookAtViewpoint(position, target);
            c.type = type;
            c.landmark_id = landmark_id;
            c.target_vacuity = target_vacuity;
            if (!scoreCandidate(robot_pose, c)) continue;

            if (!found || c.score > best.score) {
                best = c;
                found = true;
            }
        }
        return found;
    }

    double typeBonus(uint8_t type) const {
        switch (type) {
            case hesfm::HelixGoal::LOOP_CLOSURE:         return bonus_lc_;
            case hesfm::HelixGoal::OBJECT_REOBSERVATION: return bonus_reobs_;
            case hesfm::HelixGoal::SEMANTIC_UNCERTAINTY: return bonus_vacuity_;
            case hesfm::HelixGoal::FRONTIER:             return bonus_frontier_;
            default:                                     return 0.0;
        }
    }

    /**
     * @brief Greedy single-pass clustering: each point joins the first
     *        cluster whose seed lies within @p radius, else seeds a new one.
     *        Clusters below @p min_size are dropped; the rest are sorted by
     *        size (descending) and trimmed to @p max_clusters.
     */
    static std::vector<Cluster> greedyCluster(
            const std::vector<Eigen::Vector3d>& points, double radius,
            int min_size, int max_clusters) {
        std::vector<Cluster> clusters;
        for (const auto& p : points) {
            bool assigned = false;
            for (auto& cluster : clusters) {
                if ((p - cluster.seed).norm() <= radius) {
                    cluster.members.push_back(p);
                    assigned = true;
                    break;
                }
            }
            if (!assigned) {
                Cluster cluster;
                cluster.seed = p;
                cluster.members.push_back(p);
                clusters.push_back(cluster);
            }
        }

        const size_t min_members =
            static_cast<size_t>(std::max(min_size, 1));
        clusters.erase(
            std::remove_if(clusters.begin(), clusters.end(),
                           [min_members](const Cluster& c) {
                               return c.members.size() < min_members;
                           }),
            clusters.end());

        std::sort(clusters.begin(), clusters.end(),
                  [](const Cluster& a, const Cluster& b) {
                      return a.members.size() > b.members.size();
                  });

        if (max_clusters > 0 &&
            clusters.size() > static_cast<size_t>(max_clusters)) {
            clusters.resize(static_cast<size_t>(max_clusters));
        }
        return clusters;
    }

    static Eigen::Vector3d clusterCentroid(const Cluster& cluster) {
        if (cluster.members.empty()) return cluster.seed;
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        for (const auto& p : cluster.members) sum += p;
        return sum / static_cast<double>(cluster.members.size());
    }

    // =========================================================================
    // TF
    // =========================================================================

    /// Refresh robot_pose_ from TF (map_frame -> robot_frame). data_mutex_
    /// must be held by the caller.
    bool getRobotPoseFromTF() {
        try {
            const geometry_msgs::TransformStamped transform =
                tf_buffer_.lookupTransform(map_frame_, robot_frame_,
                                           ros::Time(0), ros::Duration(0.1));

            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.translation() = Eigen::Vector3d(
                transform.transform.translation.x,
                transform.transform.translation.y,
                transform.transform.translation.z);
            const Eigen::Quaterniond q(transform.transform.rotation.w,
                                       transform.transform.rotation.x,
                                       transform.transform.rotation.y,
                                       transform.transform.rotation.z);
            if (q.norm() > 1e-6) {
                pose.linear() = q.normalized().toRotationMatrix();
            }
            robot_pose_ = pose;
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
        const ros::WallTime t_start = ros::WallTime::now();

        std::lock_guard<std::mutex> lock(data_mutex_);

        if (!has_map_) {
            res.success = false;
            res.message = "No evidential map received yet";
            return true;
        }

        // Use the request pose when it carries a valid orientation,
        // otherwise fall back to the current robot pose.
        Eigen::Isometry3d query_pose;
        const auto& q = req.robot_pose.orientation;
        const bool pose_in_request =
            (std::fabs(q.w) + std::fabs(q.x) + std::fabs(q.y) +
             std::fabs(q.z)) > 1e-6;
        if (pose_in_request) {
            query_pose = poseToIsometry(req.robot_pose);
        } else {
            if (!has_pose_ && !getRobotPoseFromTF()) {
                res.success = false;
                res.message =
                    "No robot pose available (request empty, TF failed)";
                return true;
            }
            query_pose = robot_pose_;
        }

        const int max_goals =
            (req.max_goals > 0) ? static_cast<int>(req.max_goals) : max_goals_;

        PlanStats stats;
        const std::vector<Candidate> goals =
            generateCandidates(query_pose, max_goals, false, stats);

        const float elapsed_ms = static_cast<float>(
            (ros::WallTime::now() - t_start).toSec() * 1000.0);
        const ros::Time stamp = ros::Time::now();
        const Eigen::Vector3d robot_pos = query_pose.translation();

        res.goals.header.stamp = stamp;
        res.goals.header.frame_id = map_frame_;
        res.goals.goals.reserve(goals.size());
        for (size_t i = 0; i < goals.size(); ++i) {
            const Candidate& c = goals[i];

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
            g.is_reachable = (c.terms.risk <= risk_gate_);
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

    void publishGoalArray(const std::vector<Candidate>& goals,
                          const PlanStats& stats, float elapsed_ms,
                          const ros::Time& stamp) {
        hesfm::HelixGoalArray msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.total_map_vacuity = stats.total_map_vacuity;
        msg.num_frontier_cells =
            static_cast<uint32_t>(stats.num_frontier_cells);
        msg.num_high_vacuity_cells =
            static_cast<uint32_t>(stats.num_high_vacuity_cells);
        msg.processing_time_ms = elapsed_ms;

        msg.goals.reserve(goals.size());
        for (size_t i = 0; i < goals.size(); ++i) {
            const Candidate& c = goals[i];

            hesfm::HelixGoal g;
            g.header = msg.header;
            g.pose = isometryToPose(c.pose);
            g.goal_type = c.type;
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
            g.target_landmark_id = c.landmark_id;
            g.target_vacuity = c.target_vacuity;

            msg.goals.push_back(g);
        }
        goals_pub_.publish(msg);
    }

    void publishTopGoal(const std::vector<Candidate>& goals,
                        const ros::Time& stamp) {
        if (goals.empty()) return;

        geometry_msgs::PoseStamped msg;
        msg.header.stamp = stamp;
        msg.header.frame_id = map_frame_;
        msg.pose = isometryToPose(goals.front().pose);
        top_goal_pub_.publish(msg);
    }

    void publishPoseArray(const std::vector<Candidate>& goals,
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

    void publishMarkers(const std::vector<Candidate>& goals,
                        const ros::Time& stamp) {
        visualization_msgs::MarkerArray markers;

        // Delete all previous markers
        visualization_msgs::Marker delete_marker;
        delete_marker.action = visualization_msgs::Marker::DELETEALL;
        markers.markers.push_back(delete_marker);

        for (size_t i = 0; i < goals.size(); ++i) {
            const Candidate& c = goals[i];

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
    static std_msgs::ColorRGBA typeColor(uint8_t type) {
        std_msgs::ColorRGBA color;
        color.a = 0.9f;
        switch (type) {
            case hesfm::HelixGoal::LOOP_CLOSURE:
                color.r = 1.0f; color.g = 0.0f; color.b = 0.0f;
                break;
            case hesfm::HelixGoal::OBJECT_REOBSERVATION:
                color.r = 1.0f; color.g = 0.5f; color.b = 0.0f;
                break;
            case hesfm::HelixGoal::SEMANTIC_UNCERTAINTY:
                color.r = 1.0f; color.g = 1.0f; color.b = 0.0f;
                break;
            case hesfm::HelixGoal::FRONTIER:
                color.r = 0.0f; color.g = 1.0f; color.b = 0.0f;
                break;
            default:
                color.r = color.g = color.b = 0.7f;
                break;
        }
        return color;
    }

    // =========================================================================
    // Geometry helpers
    // =========================================================================

    /// Viewpoint at @p position with yaw facing @p target (boresight = +X).
    static Eigen::Isometry3d lookAtViewpoint(const Eigen::Vector3d& position,
                                             const Eigen::Vector3d& target) {
        const double yaw = std::atan2(target.y() - position.y(),
                                      target.x() - position.x());
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose.translation() = position;
        pose.linear() =
            Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        return pose;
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

    static Eigen::Vector3d pointToEigen(const geometry_msgs::Point& p) {
        return Eigen::Vector3d(p.x, p.y, p.z);
    }

    /// Largest position variance on the landmark covariance diagonal
    /// (6x6 row-major: indices 0, 7, 14 are var(x), var(y), var(z)).
    static double maxPositionVariance(const hesfm::ObjectLandmark& lm) {
        return std::max(lm.pose.covariance[0],
                        std::max(lm.pose.covariance[7],
                                 lm.pose.covariance[14]));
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

    // Publishers
    ros::Publisher goals_pub_;
    ros::Publisher top_goal_pub_;
    ros::Publisher pose_array_pub_;
    ros::Publisher marker_pub_;

    // Service / timer
    ros::ServiceServer goals_srv_;
    ros::Timer plan_timer_;

    // Shared planning state (map / pose / landmarks vs. timer / service)
    std::mutex data_mutex_;
    hesfm::HelixMapView map_;
    hesfm::HelixUtility utility_;
    hesfm::HelixUtilityConfig utility_config_;
    hesfm::ObjectLandmarkArray landmarks_;
    std::map<uint32_t, ros::Time> last_lc_trigger_;

    // Robot state
    Eigen::Isometry3d robot_pose_ = Eigen::Isometry3d::Identity();
    bool has_pose_ = false;
    bool has_map_ = false;

    // Parameters
    std::string map_frame_;
    std::string robot_frame_;
    double planning_period_ = 2.0;
    int max_goals_ = 10;
    double map_resolution_ = 0.05;

    double tau_lc_ = 0.25;
    double tau_obs_ = 0.15;
    double lc_cooldown_ = 15.0;
    double lc_standoff_ = 1.2;
    double reobs_standoff_ = 1.5;
    int num_ring_viewpoints_ = 8;
    double tau_vacuity_ = 0.25;
    double cluster_radius_ = 0.8;
    int min_cluster_size_ = 5;
    int max_clusters_ = 15;
    int frontier_free_cost_ = 50;
    double frontier_cluster_radius_ = 0.5;
    int min_frontier_cluster_ = 5;
    double frontier_standoff_factor_ = 0.7;
    double risk_gate_ = 0.85;

    double bonus_lc_ = 0.3;
    double bonus_reobs_ = 0.2;
    double bonus_vacuity_ = 0.1;
    double bonus_frontier_ = 0.0;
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
