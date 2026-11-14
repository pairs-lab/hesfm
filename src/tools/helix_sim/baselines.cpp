/**
 * @file baselines.cpp
 * @brief Frontier baselines of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/baselines.h"

#include "helix_sim/executor.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace helix_sim {

namespace {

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

double horizontalDistance(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::hypot(a.x() - b.x(), a.y() - b.y());
}

bool parseNumber(const std::string& text, double& value) {
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    // No leading white space: strtod would skip it, the end test would not.
    return !text.empty() && !std::isspace(static_cast<unsigned char>(text[0])) &&
           end != nullptr && *end == '\0' && std::isfinite(value);
}

/// Every value with 3 to 6 decimals: the text of before for a value in mm
/// (1.000), the effective value of a finer one (0.0525), never rounded to mm.
std::string listJson(const std::vector<double>& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::string text = fixed(values[i], 6);
        const std::size_t dot = text.find('.');
        while (dot != std::string::npos && text.size() > dot + 4 && text.back() == '0') {
            text.pop_back();
        }
        out += (i ? ", " : "") + text;
    }
    return out + "]";
}

std::vector<Goal> toGoals(const std::vector<FrontierGoal>& ranked, const char* type) {
    std::vector<Goal> goals;
    goals.reserve(ranked.size());
    for (const FrontierGoal& f : ranked) {
        Goal g;
        g.x = f.pose.translation().x();
        g.y = f.pose.translation().y();
        g.z = f.pose.translation().z();
        g.yaw = yawOf(f.pose);
        g.type = type;
        g.score = -f.cost;  // a larger score is a better goal
        goals.push_back(g);
    }
    return goals;
}

std::string infoJson(const FrontierPlanInfo& info, const std::vector<FrontierGoal>& goals,
                     int executed, const hesfm::HelixTargetMemory& memory) {
    std::ostringstream o;
    o << "{\"frontier_cells\": " << info.frontier_cells
      << ", \"frontier_clusters\": " << info.clusters
      << ", \"blocked_clusters\": " << info.blocked_clusters
      << ", \"target_memory\": " << targetMemoryJson(memory)
      << ", \"viewpoints_tested\": " << info.viewpoints_tested
      << ", \"viewpoints_valid\": " << info.viewpoints_valid
      << ", \"clusters_without_viewpoint\": " << info.clusters_without_viewpoint
      << ", \"goals\": " << goals.size() << ", \"executed\": ";
    if (executed >= 0 && executed < static_cast<int>(goals.size())) {
        const FrontierGoal& g = goals[static_cast<std::size_t>(executed)];
        o << "{\"rank\": " << executed << ", \"cluster_size\": " << g.cluster_size
          << ", \"radius\": " << fixed(g.radius, 3) << ", \"distance\": " << fixed(g.distance, 4)
          << ", \"coverage\": " << g.coverage << ", \"cost\": " << fixed(g.cost, 4)
          << ", \"target\": [" << fixed(g.centroid.x(), 4) << ", " << fixed(g.centroid.y(), 4)
          << ", " << fixed(g.centroid.z(), 4) << "]}";
    } else {
        o << "null";
    }
    o << "}";
    return o.str();
}

/// The shared planner configuration of a baseline, or nullptr with the
/// factory error set.
bool baselineHelixConfig(const PolicyOptions& options, HelixPolicyConfig& helix) {
    const SimConfig fallback = defaultSimConfig();
    const SimConfig& sim = options.config != nullptr ? *options.config : fallback;
    std::string error;
    if (!loadHelixPolicyConfig(sim, "helix_full", helix, &error)) {
        if (options.error != nullptr) {
            *options.error = error;
        }
        return false;
    }
    return true;
}

/// Smallest cost first; the lower cluster index wins a tie. A total order,
/// so std::sort is deterministic. (std::stable_sort is avoided on purpose:
/// its temporary buffer is not aligned for the fixed-size Eigen members.)
void sortByCost(std::vector<FrontierGoal>& goals) {
    std::sort(goals.begin(), goals.end(), [](const FrontierGoal& a, const FrontierGoal& b) {
        if (a.cost != b.cost) {
            return a.cost < b.cost;
        }
        return a.cluster < b.cluster;
    });
}

/// The two target-memory rules (helix_policy.h) for the goals of one step.
void rememberTargets(const CycleFeedback& feedback, const std::vector<FrontierGoal>& goals,
                     hesfm::HelixTargetMemory& memory) {
    for (std::size_t i = 0; i < feedback.examined.size() && i < goals.size(); ++i) {
        switch (targetOutcome(feedback.examined[i])) {
            case TargetOutcome::ATTEMPT:
                memory.note(goals[i].centroid);
                break;
            case TargetOutcome::REFUSED:
                memory.block(goals[i].centroid);
                break;
            case TargetOutcome::NONE:
                break;
        }
    }
}

const hesfm::HelixOccupancy* occupancyOf(const PolicyInput& input) {
    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    return layers != nullptr ? layers->occupancy : nullptr;
}

}  // namespace

bool parseFrontierRanking(const std::string& text, FrontierRanking& ranking) {
    if (text == "centroid") {
        ranking = FrontierRanking::CENTROID;
        return true;
    }
    if (text == "viewpoint") {
        ranking = FrontierRanking::VIEWPOINT;
        return true;
    }
    return false;
}

const char* frontierRankingName(FrontierRanking ranking) {
    return ranking == FrontierRanking::VIEWPOINT ? "viewpoint" : "centroid";
}

bool parseRadii(const std::string& text, std::vector<double>& radii) {
    std::vector<double> out;
    std::size_t begin = 0;
    while (true) {
        const std::size_t colon = text.find(':', begin);
        const std::string item =
            text.substr(begin, colon == std::string::npos ? std::string::npos : colon - begin);
        double value = 0.0;
        if (!parseNumber(item, value) || !(value >= kMinFrontierRadius)) {
            return false;
        }
        out.push_back(value);
        if (colon == std::string::npos) {
            break;
        }
        begin = colon + 1;
    }
    radii = out;
    return true;
}

// =============================================================================
// nearest_frontier
// =============================================================================

NearestFrontierPolicy::NearestFrontierPolicy(const HelixPolicyConfig& helix,
                                             const NearestFrontierConfig& config)
    : helix_(helix),
      config_(config),
      planner_(helix.planner),
      memory_(helix.planner.target_memory_radius, helix.planner.target_max_attempts) {}

void NearestFrontierPolicy::onCycle(const CycleFeedback& feedback) {
    executed_ = feedback.executed;
    rememberTargets(feedback, goals_, memory_);
}

std::vector<FrontierGoal> NearestFrontierPolicy::rank(const hesfm::HelixMapView& map,
                                                      const hesfm::HelixOccupancy& occupancy,
                                                      const RobotPose& robot,
                                                      FrontierPlanInfo* info) const {
    FrontierPlanInfo local;
    FrontierPlanInfo& st = info != nullptr ? *info : local;
    st = FrontierPlanInfo();
    const Eigen::Vector3d position(robot.x, robot.y, robot.z);
    const std::vector<hesfm::HelixCluster> clusters = planner_.clusterFrontiers(
        map, &occupancy, robot.z, &st.frontier_cells, nullptr, &memory_, &st.blocked_clusters);
    st.clusters = clusters.size();

    std::vector<FrontierGoal> goals;
    for (std::size_t k = 0; k < clusters.size(); ++k) {
        const hesfm::HelixCluster& cluster = clusters[k];
        bool found = false;
        FrontierGoal best;
        for (double radius : config_.radii) {
            double best_distance = 0.0;
            for (const Eigen::Isometry3d& pose : hesfm::HelixPlanner::ringViewpoints(
                     cluster.centroid, radius, robot.z, config_.num_angles)) {
                ++st.viewpoints_tested;
                if (!planner_.utility().viewpointValid(map, &occupancy, pose.translation())) {
                    continue;
                }
                ++st.viewpoints_valid;
                const double d = horizontalDistance(pose.translation(), position);
                if (!found || d < best_distance) {
                    found = true;
                    best_distance = d;
                    best.pose = pose;
                    best.radius = radius;
                }
            }
            if (found) {
                break;  // the first radius with a valid sample
            }
        }
        if (!found) {
            ++st.clusters_without_viewpoint;
            continue;
        }
        best.centroid = cluster.centroid;
        best.cluster = static_cast<int>(k);
        best.cluster_size = static_cast<int>(cluster.members.size());
        best.distance = horizontalDistance(cluster.centroid, position);
        // The centroid is about one ring radius from where the robot would
        // fly; the viewpoint ranking uses the distance it actually flies
        // (up to the path around obstacles).
        best.cost = config_.ranking == FrontierRanking::VIEWPOINT
                        ? horizontalDistance(best.pose.translation(), position)
                        : best.distance;
        goals.push_back(best);
    }
    sortByCost(goals);
    return goals;
}

std::vector<Goal> NearestFrontierPolicy::plan(const PolicyInput& input) {
    goals_.clear();
    info_ = FrontierPlanInfo();
    executed_ = -1;
    const hesfm::HelixOccupancy* occupancy = occupancyOf(input);
    if (input.map == nullptr || occupancy == nullptr) {
        return {};
    }
    goals_ = rank(*input.map, *occupancy, input.pose, &info_);
    blocked_total_ += static_cast<long long>(info_.blocked_clusters);
    return toGoals(goals_, "frontier");
}

std::string NearestFrontierPolicy::cycleJson() const {
    return infoJson(info_, goals_, executed_, memory_);
}

std::string NearestFrontierPolicy::describeJson() const {
    const hesfm::HelixPlannerConfig& p = helix_.planner;
    std::ostringstream o;
    o << "{\"radii\": " << listJson(config_.radii) << ", \"num_angles\": " << config_.num_angles
      << ", \"ranking\": "
      << (config_.ranking == FrontierRanking::VIEWPOINT
              ? "\"distance robot to the viewpoint of the cluster, nearest first\""
              : "\"distance robot to cluster centroid, nearest first\"")
      << ", \"ranking_mode\": \"" << frontierRankingName(config_.ranking) << "\""
      << ",\n    \"target_memory\": " << targetMemoryResultJson(memory_, blocked_total_)
      << ",\n    \"shared_with_helix\": {\"frontier_z_below\": " << fixed(p.frontier_z_below, 3)
      << ", \"frontier_z_above\": " << fixed(p.frontier_z_above, 3)
      << ", \"frontier_cluster_radius\": " << fixed(p.frontier_cluster_radius, 3)
      << ", \"min_frontier_cluster\": " << p.min_frontier_cluster
      << ", \"max_clusters\": " << p.max_clusters
      << ", \"robot_radius\": " << fixed(p.utility.robot_radius, 3) << "}}";
    return o.str();
}

// =============================================================================
// fuel_style
// =============================================================================

FuelStylePolicy::FuelStylePolicy(const HelixPolicyConfig& helix, const FuelStyleConfig& config)
    : helix_(helix),
      config_(config),
      planner_(helix.planner),
      memory_(helix.planner.target_memory_radius, helix.planner.target_max_attempts) {}

void FuelStylePolicy::onCycle(const CycleFeedback& feedback) {
    executed_ = feedback.executed;
    rememberTargets(feedback, goals_, memory_);
}

int FuelStylePolicy::coverage(const hesfm::HelixOccupancy& occupancy,
                              const Eigen::Isometry3d& viewpoint,
                              const std::vector<Eigen::Vector3d>& members) const {
    const hesfm::HelixSensorModel& sensor = helix_.planner.utility.sensor;
    const Eigen::Isometry3d pose = hesfm::HelixUtility::sensorPose(sensor, viewpoint);
    const Eigen::Vector3d origin = pose.translation();
    const Eigen::Matrix3d to_sensor = pose.rotation().transpose();
    const double half_w = std::tan(0.5 * sensor.fov_h);
    const double half_h = std::tan(0.5 * sensor.fov_v);
    int seen = 0;
    for (const Eigen::Vector3d& member : members) {
        const Eigen::Vector3d ray = member - origin;
        const double range = ray.norm();
        if (!(range > 0.0) || range > sensor.range) {
            continue;
        }
        const Eigen::Vector3d local = to_sensor * ray;  // +x boresight
        if (!(local.x() > 0.0) || std::fabs(local.y()) > half_w * local.x() ||
            std::fabs(local.z()) > half_h * local.x()) {
            continue;
        }
        // Free all the way to the voxel centre (a frontier voxel is free).
        const hesfm::HelixOccupancy::RayResult hit = occupancy.castRay(origin, ray, range);
        if (hit.end == hesfm::HelixOccupancy::RayEnd::MAX_RANGE) {
            ++seen;
        }
    }
    return seen;
}

std::vector<FrontierGoal> FuelStylePolicy::rank(const hesfm::HelixMapView& map,
                                                const hesfm::HelixOccupancy& occupancy,
                                                const RobotPose& robot,
                                                FrontierPlanInfo* info) const {
    FrontierPlanInfo local;
    FrontierPlanInfo& st = info != nullptr ? *info : local;
    st = FrontierPlanInfo();
    const Eigen::Vector3d position(robot.x, robot.y, robot.z);
    const std::vector<hesfm::HelixCluster> clusters = planner_.clusterFrontiers(
        map, &occupancy, robot.z, &st.frontier_cells, nullptr, &memory_, &st.blocked_clusters);
    st.clusters = clusters.size();

    std::vector<FrontierGoal> goals;
    for (std::size_t k = 0; k < clusters.size(); ++k) {
        const hesfm::HelixCluster& cluster = clusters[k];
        bool found = false;
        FrontierGoal best;
        for (double radius : config_.radii) {
            for (const Eigen::Isometry3d& pose : hesfm::HelixPlanner::ringViewpoints(
                     cluster.centroid, radius, robot.z, config_.num_angles)) {
                ++st.viewpoints_tested;
                if (!planner_.utility().viewpointValid(map, &occupancy, pose.translation())) {
                    continue;
                }
                ++st.viewpoints_valid;
                const int seen = coverage(occupancy, pose, cluster.members);
                if (seen < config_.min_coverage) {
                    continue;
                }
                const double distance = horizontalDistance(pose.translation(), position);
                const double turn = std::fabs(wrapAngle(yawOf(pose) - robot.yaw));
                const double cost = std::max(distance / config_.speed, turn / config_.yaw_rate);
                if (!found || seen > best.coverage ||
                    (seen == best.coverage && cost < best.cost)) {
                    found = true;
                    best.pose = pose;
                    best.radius = radius;
                    best.coverage = seen;
                    best.cost = cost;
                }
            }
        }
        if (!found) {
            ++st.clusters_without_viewpoint;
            continue;
        }
        best.centroid = cluster.centroid;
        best.cluster = static_cast<int>(k);
        best.cluster_size = static_cast<int>(cluster.members.size());
        best.distance = horizontalDistance(cluster.centroid, position);
        goals.push_back(best);
    }
    sortByCost(goals);
    return goals;
}

std::vector<Goal> FuelStylePolicy::plan(const PolicyInput& input) {
    goals_.clear();
    info_ = FrontierPlanInfo();
    executed_ = -1;
    const hesfm::HelixOccupancy* occupancy = occupancyOf(input);
    if (input.map == nullptr || occupancy == nullptr) {
        return {};
    }
    goals_ = rank(*input.map, *occupancy, input.pose, &info_);
    blocked_total_ += static_cast<long long>(info_.blocked_clusters);
    return toGoals(goals_, "frontier");
}

std::string FuelStylePolicy::cycleJson() const {
    return infoJson(info_, goals_, executed_, memory_);
}

std::string FuelStylePolicy::describeJson() const {
    const hesfm::HelixPlannerConfig& p = helix_.planner;
    std::ostringstream o;
    o << "{\"radii\": " << listJson(config_.radii) << ", \"num_angles\": " << config_.num_angles
      << ", \"min_coverage\": " << config_.min_coverage
      << ", \"speed\": " << fixed(config_.speed, 3)
      << ", \"yaw_rate\": " << fixed(config_.yaw_rate, 3)
      << ", \"ranking\": \"max(distance / speed, yaw change / yaw_rate), smallest first\""
      << ",\n    \"target_memory\": " << targetMemoryResultJson(memory_, blocked_total_)
      << ",\n    \"shared_with_helix\": {\"frontier_z_below\": " << fixed(p.frontier_z_below, 3)
      << ", \"frontier_z_above\": " << fixed(p.frontier_z_above, 3)
      << ", \"frontier_cluster_radius\": " << fixed(p.frontier_cluster_radius, 3)
      << ", \"min_frontier_cluster\": " << p.min_frontier_cluster
      << ", \"max_clusters\": " << p.max_clusters
      << ", \"robot_radius\": " << fixed(p.utility.robot_radius, 3)
      << ", \"sensor_range\": " << fixed(p.utility.sensor.range, 3) << "}}";
    return o.str();
}

// =============================================================================
// Factories
// =============================================================================

std::unique_ptr<Policy> makeNearestFrontierPolicy(const PolicyOptions& options) {
    NearestFrontierConfig config;
    for (const auto& kv : options.params) {
        const bool ok = (kv.first == "ranking" && parseFrontierRanking(kv.second, config.ranking)) ||
                        (kv.first == "radii" && parseRadii(kv.second, config.radii));
        if (!ok) {
            if (options.error != nullptr) {
                *options.error = "nearest_frontier: bad parameter " + kv.first + "=" + kv.second +
                                 " (ranking=centroid|viewpoint, radii=r1:r2:... with every "
                                 "radius >= 0.05 m)";
            }
            return nullptr;
        }
    }
    HelixPolicyConfig helix;
    if (!baselineHelixConfig(options, helix)) {
        return nullptr;
    }
    return std::unique_ptr<Policy>(new NearestFrontierPolicy(helix, config));
}

std::unique_ptr<Policy> makeFuelStylePolicy(const PolicyOptions& options) {
    FuelStyleConfig config;
    for (const auto& kv : options.params) {
        double value = 0.0;
        const bool number = parseNumber(kv.second, value);
        if (kv.first == "min_coverage" && number && value >= 1.0) {
            config.min_coverage = static_cast<int>(value);
        } else if (kv.first == "speed" && number && value > 0.0) {
            config.speed = value;
        } else if (kv.first == "yaw_rate" && number && value > 0.0) {
            config.yaw_rate = value;
        } else {
            if (options.error != nullptr) {
                *options.error = "fuel_style: bad parameter " + kv.first + "=" + kv.second +
                                 " (min_coverage >= 1, speed > 0, yaw_rate > 0)";
            }
            return nullptr;
        }
    }
    HelixPolicyConfig helix;
    if (!baselineHelixConfig(options, helix)) {
        return nullptr;
    }
    return std::unique_ptr<Policy>(new FuelStylePolicy(helix, config));
}

}  // namespace helix_sim
