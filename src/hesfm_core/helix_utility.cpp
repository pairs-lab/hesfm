/**
 * @file helix_utility.cpp
 * @brief Implementation of the HELIX seven-term viewpoint utility
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 */

#include "hesfm/helix_utility.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <tuple>

namespace hesfm {

namespace {

/// Fractional part of x in [0,1).
inline double fract(double x) {
    return x - std::floor(x);
}

/// Clamp to the unit interval.
inline double clamp01(double x) {
    return std::clamp(x, 0.0, 1.0);
}

/// Wrap an angle to [-pi, pi].
inline double wrapAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

/// Yaw of a pose: heading of the rotated +X axis projected to the xy-plane.
inline double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.rotation() * Eigen::Vector3d::UnitX();
    return std::atan2(heading.y(), heading.x());
}

}  // namespace

// =============================================================================
// HelixMapView
// =============================================================================

HelixMapView::HelixMapView(double resolution)
    : resolution_(std::max(resolution, 1e-6)) {}

void HelixMapView::clear() {
    cells_.clear();
    total_vacuity_ = 0.0;
    class_counts_.clear();
}

void HelixMapView::upsert(const Eigen::Vector3d& position, const HelixCell& cell) {
    cells_[keyOf(position)] = cell;
}

void HelixMapView::finalize() {
    total_vacuity_ = 0.0;
    class_counts_.clear();

    for (const auto& entry : cells_) {
        const HelixCell& cell = entry.second;
        total_vacuity_ += static_cast<double>(cell.vacuity);
        if (cell.pred_class >= 0) {
            ++class_counts_[static_cast<int>(cell.pred_class)];
        }
    }
}

HelixMapView::Key HelixMapView::keyOf(const Eigen::Vector3d& position) const {
    Key key;
    key.x = static_cast<int>(std::floor(position.x() / resolution_));
    key.y = static_cast<int>(std::floor(position.y() / resolution_));
    key.z = static_cast<int>(std::floor(position.z() / resolution_));
    return key;
}

Eigen::Vector3d HelixMapView::centerOf(const Key& key) const {
    return Eigen::Vector3d((key.x + 0.5) * resolution_,
                           (key.y + 0.5) * resolution_,
                           (key.z + 0.5) * resolution_);
}

const HelixCell* HelixMapView::at(const Eigen::Vector3d& position) const {
    return at(keyOf(position));
}

const HelixCell* HelixMapView::at(const Key& key) const {
    auto it = cells_.find(key);
    return (it != cells_.end()) ? &it->second : nullptr;
}

bool HelixMapView::isUnknown(const Eigen::Vector3d& position) const {
    return at(position) == nullptr;
}

bool HelixMapView::isObstacle(const HelixCell& cell, int8_t lethal_cost) const {
    return cell.nav_cost >= lethal_cost;
}

double HelixMapView::classFrequency(int cls) const {
    if (cells_.empty()) {
        return 0.0;
    }
    auto it = class_counts_.find(cls);
    if (it == class_counts_.end()) {
        return 0.0;
    }
    return static_cast<double>(it->second) / static_cast<double>(cells_.size());
}

std::vector<Eigen::Vector3d> HelixMapView::frontierCells(int8_t free_threshold) const {
    std::vector<Eigen::Vector3d> frontiers;

    for (const auto& entry : cells_) {
        const Key& key = entry.first;
        const HelixCell& cell = entry.second;

        // Only observed traversable cells can be frontiers.
        if (cell.nav_cost < 0 || cell.nav_cost > free_threshold) {
            continue;
        }

        // Frontier: at least one of the 6 face neighbours is unobserved.
        static const int offsets[6][3] = {
            {1, 0, 0}, {-1, 0, 0},
            {0, 1, 0}, {0, -1, 0},
            {0, 0, 1}, {0, 0, -1}};

        for (const auto& off : offsets) {
            Key neighbour;
            neighbour.x = key.x + off[0];
            neighbour.y = key.y + off[1];
            neighbour.z = key.z + off[2];
            if (cells_.find(neighbour) == cells_.end()) {
                frontiers.push_back(centerOf(key));
                break;
            }
        }
    }

    return frontiers;
}

std::vector<Eigen::Vector3d> HelixMapView::highVacuityCells(double min_vacuity) const {
    std::vector<Eigen::Vector3d> result;

    for (const auto& entry : cells_) {
        if (static_cast<double>(entry.second.vacuity) >= min_vacuity) {
            result.push_back(centerOf(entry.first));
        }
    }

    return result;
}

// =============================================================================
// HelixUtility — construction
// =============================================================================

HelixUtility::HelixUtility()
    : config_() {
    ray_directions_ = frustumRays(config_.sensor);
}

HelixUtility::HelixUtility(const HelixUtilityConfig& config)
    : config_(config) {
    ray_directions_ = frustumRays(config_.sensor);
}

void HelixUtility::setConfig(const HelixUtilityConfig& config) {
    config_ = config;
    ray_directions_ = frustumRays(config_.sensor);
}

// =============================================================================
// Ray casting
// =============================================================================

std::vector<Eigen::Vector3d> HelixUtility::frustumRays(const HelixSensorModel& sensor) {
    std::vector<Eigen::Vector3d> directions;
    const int num_rays = sensor.num_rays;
    if (num_rays <= 0) {
        return directions;
    }
    directions.reserve(num_rays);

    // Golden-ratio 2D lattice: low-discrepancy coverage of the rectangular
    // angular window (azimuth x elevation), boresight = +X.
    constexpr double kGoldenFrac = 0.7548776662466927;

    for (int i = 0; i < num_rays; ++i) {
        const double u = fract(static_cast<double>(i) * kGoldenFrac);
        const double w = (static_cast<double>(i) + 0.5) / static_cast<double>(num_rays);
        const double az = (u - 0.5) * sensor.fov_h;
        const double el = (w - 0.5) * sensor.fov_v;
        directions.emplace_back(std::cos(el) * std::cos(az),
                                std::cos(el) * std::sin(az),
                                std::sin(el));
    }

    return directions;
}

HelixUtility::RayStats HelixUtility::castRays(const HelixMapView& map,
                                              const Eigen::Isometry3d& viewpoint) const {
    RayStats stats;
    stats.num_rays = static_cast<int>(ray_directions_.size());
    stats.hits.reserve(ray_directions_.size());

    const double resolution = map.resolution();
    const double range = config_.sensor.range;
    const Eigen::Vector3d origin = viewpoint.translation();
    const Eigen::Matrix3d rotation = viewpoint.rotation();

    for (const auto& sensor_dir : ray_directions_) {
        const Eigen::Vector3d direction = rotation * sensor_dir;

        bool hit_found = false;
        bool have_last = false;
        HelixMapView::Key last_key;

        // March from half a voxel out to max range; every stored voxel is a
        // physical surface, so the first observed voxel terminates the ray.
        for (double t = 0.5 * resolution; t <= range; t += resolution) {
            const HelixMapView::Key key = map.keyOf(origin + t * direction);
            if (have_last && key == last_key) {
                continue;  // still inside the previous voxel
            }
            last_key = key;
            have_last = true;

            const HelixCell* cell = map.at(key);
            if (cell != nullptr) {
                RayHit hit;
                hit.key = key;
                hit.cell = *cell;
                stats.hits.push_back(hit);
                hit_found = true;
                break;
            }
        }

        if (!hit_found) {
            ++stats.num_unknown;
        }
    }

    return stats;
}

// =============================================================================
// Gain terms
// =============================================================================

double HelixUtility::informationGain(const RayStats& rays) const {
    if (rays.num_rays <= 0) {
        return 0.0;
    }

    double vacuity_sum = 0.0;
    for (const auto& hit : rays.hits) {
        vacuity_sum += static_cast<double>(hit.cell.vacuity);
    }

    return vacuity_sum / static_cast<double>(rays.num_rays);
}

double HelixUtility::semanticNovelty(const RayStats& rays, const HelixMapView& map) const {
    if (rays.num_rays <= 0) {
        return 0.0;
    }

    double novelty_sum = static_cast<double>(rays.num_unknown);
    for (const auto& hit : rays.hits) {
        const int cls = static_cast<int>(hit.cell.pred_class);
        if (cls < 0) {
            novelty_sum += 1.0;  // unclassified hit: maximally novel
        } else {
            novelty_sum += 1.0 - map.classFrequency(cls);
        }
    }

    return clamp01(novelty_sum / static_cast<double>(rays.num_rays));
}

double HelixUtility::taskRelevance(const RayStats& rays) const {
    if (rays.hits.empty()) {
        return 0.0;
    }

    double relevance_sum = 0.0;
    for (const auto& hit : rays.hits) {
        const double residual = 0.5 * (static_cast<double>(hit.cell.vacuity) +
                                       (1.0 - static_cast<double>(hit.cell.confidence)));
        relevance_sum += relevanceOf(static_cast<int>(hit.cell.pred_class)) * residual;
    }

    return relevance_sum / static_cast<double>(rays.hits.size());
}

double HelixUtility::uncertaintyReduction(const RayStats& rays,
                                          const HelixMapView& map) const {
    // Each voxel is updated once per observation regardless of how many rays
    // hit it, so deduplicate the hit keys.
    std::set<std::tuple<int, int, int>> visited;
    double removable_vacuity = 0.0;

    for (const auto& hit : rays.hits) {
        const auto key = std::make_tuple(hit.key.x, hit.key.y, hit.key.z);
        if (!visited.insert(key).second) {
            continue;
        }
        removable_vacuity += std::max(
            static_cast<double>(hit.cell.vacuity) - config_.vacuity_min, 0.0);
    }

    const double reduction = (1.0 - config_.obs_decay) * removable_vacuity /
                             std::max(map.totalVacuity(), 1e-9);
    return clamp01(reduction);
}

// =============================================================================
// Cost terms
// =============================================================================

double HelixUtility::motionCost(const Eigen::Isometry3d& viewpoint,
                                const Eigen::Isometry3d& robot_pose) const {
    const double distance = (viewpoint.translation() - robot_pose.translation()).norm();
    const double dyaw = std::fabs(wrapAngle(yawOf(viewpoint) - yawOf(robot_pose)));
    const double dz = std::fabs(viewpoint.translation().z() - robot_pose.translation().z());

    const double cost =
        distance / std::max(config_.max_distance, 1e-9) +
        config_.lambda_yaw * dyaw / M_PI +
        config_.lambda_alt * std::min(dz / std::max(config_.max_altitude_change, 1e-9), 1.0);

    return clamp01(cost);
}

double HelixUtility::pointRisk(const HelixMapView& map,
                               const Eigen::Vector3d& position) const {
    const HelixCell* cell = map.at(position);
    if (cell == nullptr) {
        return config_.unknown_risk;
    }
    if (cell->nav_cost < 0) {
        return config_.unknown_risk;
    }
    return static_cast<double>(std::min<int>(cell->nav_cost, 100)) / 100.0;
}

double HelixUtility::collisionRisk(const HelixMapView& map,
                                   const Eigen::Vector3d& viewpoint_position,
                                   const Eigen::Vector3d& robot_position) const {
    const double resolution = map.resolution();

    // Maximum risk over the clearance ball at the viewpoint.
    double rho_max = 0.0;
    const int extent = std::max(
        static_cast<int>(std::ceil(config_.clearance_radius / resolution)), 0);
    for (int dx = -extent; dx <= extent; ++dx) {
        for (int dy = -extent; dy <= extent; ++dy) {
            for (int dz = -extent; dz <= extent; ++dz) {
                const Eigen::Vector3d offset(dx * resolution,
                                             dy * resolution,
                                             dz * resolution);
                if (offset.norm() > config_.clearance_radius) {
                    continue;
                }
                rho_max = std::max(rho_max, pointRisk(map, viewpoint_position + offset));
            }
        }
    }

    // Mean risk along the straight approach segment, skipping the 10% of the
    // segment adjacent to each endpoint.
    constexpr int kPathSamples = 20;
    double rho_path_sum = 0.0;
    for (int i = 0; i < kPathSamples; ++i) {
        const double s = 0.1 + 0.8 * (static_cast<double>(i) + 0.5) /
                                   static_cast<double>(kPathSamples);
        const Eigen::Vector3d sample =
            robot_position + s * (viewpoint_position - robot_position);
        rho_path_sum += pointRisk(map, sample);
    }
    const double rho_path = rho_path_sum / static_cast<double>(kPathSamples);

    return clamp01(0.7 * rho_max + 0.3 * rho_path);
}

double HelixUtility::costmap3D(const HelixMapView& map,
                               const Eigen::Vector3d& viewpoint_position) const {
    const double resolution = map.resolution();

    // Mean risk over the robot body ball centred at the viewpoint.
    double rho_sum = 0.0;
    size_t count = 0;
    const int extent = std::max(
        static_cast<int>(std::ceil(config_.robot_radius / resolution)), 0);
    for (int dx = -extent; dx <= extent; ++dx) {
        for (int dy = -extent; dy <= extent; ++dy) {
            for (int dz = -extent; dz <= extent; ++dz) {
                const Eigen::Vector3d offset(dx * resolution,
                                             dy * resolution,
                                             dz * resolution);
                if (offset.norm() > config_.robot_radius) {
                    continue;
                }
                rho_sum += pointRisk(map, viewpoint_position + offset);
                ++count;
            }
        }
    }

    if (count == 0) {
        return 0.0;
    }
    return clamp01(rho_sum / static_cast<double>(count));
}

// =============================================================================
// Full evaluation
// =============================================================================

HelixTerms HelixUtility::evaluate(const HelixMapView& map,
                                  const Eigen::Isometry3d& viewpoint,
                                  const Eigen::Isometry3d& robot_pose) const {
    HelixTerms terms;

    // Single ray-cast pass shared by the four gain terms.
    const RayStats rays = castRays(map, viewpoint);

    terms.ig = informationGain(rays);
    terms.sn = semanticNovelty(rays, map);
    terms.tr = taskRelevance(rays);
    terms.ur = uncertaintyReduction(rays, map);
    terms.mc = motionCost(viewpoint, robot_pose);
    terms.risk = collisionRisk(map, viewpoint.translation(), robot_pose.translation());
    terms.c3d = costmap3D(map, viewpoint.translation());

    const HelixWeights& w = config_.weights;
    terms.total = w.w_ig * terms.ig +
                  w.w_sn * terms.sn +
                  w.w_tr * terms.tr +
                  w.w_ur * terms.ur -
                  w.w_mc * terms.mc -
                  w.w_risk * terms.risk -
                  w.w_3d * terms.c3d;

    return terms;
}

double HelixUtility::relevanceOf(int cls) const {
    if (cls >= 0 && cls < static_cast<int>(config_.task_relevance.size())) {
        return config_.task_relevance[cls];
    }
    return 0.5;
}

}  // namespace hesfm
