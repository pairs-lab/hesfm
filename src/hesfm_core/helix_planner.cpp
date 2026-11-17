/**
 * @file helix_planner.cpp
 * @brief Implementation of the HELIX four-priority goal selection
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>
#include <utility>

namespace hesfm {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsedMs(const Clock::time_point& since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

/// Wrap an angle to [-pi, pi].
inline double wrapAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

/// Yaw of a pose: heading of the rotated +X axis projected to the xy-plane.
inline double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.linear() * Eigen::Vector3d::UnitX();
    return std::atan2(heading.y(), heading.x());
}

inline Eigen::Isometry3d poseFromYaw(const Eigen::Vector3d& position, double yaw) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = position;
    pose.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return pose;
}

inline bool poseFinite(const Eigen::Isometry3d& pose) {
    return pose.matrix().allFinite();
}

inline bool termsFinite(const HelixTerms& t) {
    return std::isfinite(t.ig) && std::isfinite(t.sn) && std::isfinite(t.tr) &&
           std::isfinite(t.ur) && std::isfinite(t.mc) && std::isfinite(t.risk) &&
           std::isfinite(t.c3d) && std::isfinite(t.total);
}

/// A value in [0, 1) from a seed and three integers (splitmix64 steps).
inline double unitHash(uint64_t seed, int a, int b, int c) {
    uint64_t x = seed;
    for (uint64_t v : {static_cast<uint64_t>(static_cast<int64_t>(a)),
                       static_cast<uint64_t>(static_cast<int64_t>(b)),
                       static_cast<uint64_t>(static_cast<int64_t>(c))}) {
        x += v + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= x >> 31;
    }
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

/// Non-negative remainder of a / b for b > 0.
inline int floorMod(int a, int b) {
    const int r = a % b;
    return r < 0 ? r + b : r;
}

/// Floor division (the key of the coarse cell containing a fine cell).
inline int floorDiv(int a, int b) {
    int q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline double horizontalDistance(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::hypot(a.x() - b.x(), a.y() - b.y());
}

/// Landmarks in ascending id order, first occurrence of each id only.
std::vector<const HelixLandmark*> sortedById(const HelixLandmarkList& landmarks) {
    std::vector<const HelixLandmark*> sorted;
    sorted.reserve(landmarks.size());
    for (const auto& lm : landmarks) {
        sorted.push_back(&lm);
    }
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const HelixLandmark* a, const HelixLandmark* b) {
                         return a->id < b->id;
                     });
    sorted.erase(std::unique(sorted.begin(), sorted.end(),
                             [](const HelixLandmark* a, const HelixLandmark* b) {
                                 return a->id == b->id;
                             }),
                 sorted.end());
    return sorted;
}

void countReject(HelixTierStats& stats, HelixReject reason) {
    switch (reason) {
        case HelixReject::INVALID_VIEWPOINT: ++stats.rejected_invalid; break;
        case HelixReject::RISK_GATE:         ++stats.rejected_risk; break;
        case HelixReject::NON_FINITE:        ++stats.rejected_nonfinite; break;
        case HelixReject::DUPLICATE:         ++stats.rejected_duplicate; break;
        case HelixReject::AT_ROBOT:          ++stats.rejected_at_robot; break;
        case HelixReject::NONE:              break;
    }
}

inline size_t tierIndex(HelixGoalType type) {
    return std::min(static_cast<size_t>(type),
                    static_cast<size_t>(kHelixNumGoalTypes - 1));
}

}  // namespace

// =============================================================================
// Target memory
// =============================================================================

HelixTargetMemory::HelixTargetMemory(double radius, int max_attempts) {
    configure(radius, max_attempts);
}

void HelixTargetMemory::configure(double radius, int max_attempts) {
    radius_ = (std::isfinite(radius) && radius > 0.0) ? radius : 0.0;
    max_attempts_ = std::max(max_attempts, 0);
}

int HelixTargetMemory::nearest(const Eigen::Vector3d& target) const {
    int best = -1;
    double best_sq = radius_ * radius_;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const double d_sq = (entries_[i].position - target).squaredNorm();
        // Strict "<" after the first match: the earlier anchor wins a tie.
        if (d_sq <= radius_ * radius_ && (best < 0 || d_sq < best_sq)) {
            best = static_cast<int>(i);
            best_sq = d_sq;
        }
    }
    return best;
}

int HelixTargetMemory::note(const Eigen::Vector3d& target) {
    if (!enabled() || !target.allFinite()) {
        return 0;
    }
    const int index = nearest(target);
    if (index >= 0) {
        return ++entries_[static_cast<size_t>(index)].attempts;
    }
    Entry entry;
    entry.position = target;
    entry.attempts = 1;
    entries_.push_back(entry);
    return 1;
}

void HelixTargetMemory::block(const Eigen::Vector3d& target) {
    if (!enabled() || !target.allFinite()) {
        return;
    }
    const int index = nearest(target);
    if (index >= 0) {
        entries_[static_cast<size_t>(index)].refused = true;
        return;
    }
    Entry entry;
    entry.position = target;
    entry.refused = true;
    entries_.push_back(entry);
}

int HelixTargetMemory::attempts(const Eigen::Vector3d& target) const {
    int most = 0;
    if (!target.allFinite()) {
        return most;
    }
    for (const Entry& entry : entries_) {
        if ((entry.position - target).squaredNorm() <= radius_ * radius_) {
            most = std::max(most, entry.attempts);
        }
    }
    return most;
}

bool HelixTargetMemory::blocked(const Eigen::Vector3d& target) const {
    if (!enabled() || !target.allFinite()) {
        return false;
    }
    for (const Entry& entry : entries_) {
        if (blocks(entry) && (entry.position - target).squaredNorm() <= radius_ * radius_) {
            return true;
        }
    }
    return false;
}

size_t HelixTargetMemory::numBlocked() const {
    if (!enabled()) {
        return 0;
    }
    size_t count = 0;
    for (const Entry& entry : entries_) {
        count += blocks(entry) ? 1u : 0u;
    }
    return count;
}

// =============================================================================
// Construction
// =============================================================================

HelixPlanner::HelixPlanner() : HelixPlanner(HelixPlannerConfig()) {}

HelixPlanner::HelixPlanner(const HelixPlannerConfig& config)
    : config_(config),
      utility_(config.utility),
      targets_(config.target_memory_radius, config.target_max_attempts),
      unknown_(config.unknown_memory_cell, config.unknown_decay) {}

void HelixPlanner::setConfig(const HelixPlannerConfig& config) {
    config_ = config;
    utility_.setConfig(config.utility);
    targets_.configure(config.target_memory_radius, config.target_max_attempts);
    unknown_.configure(config.unknown_memory_cell, config.unknown_decay);
}

void HelixPlanner::reset() {
    lc_ = LcState();
    targets_.reset();
    unknown_.clear();
    viewpoint_visits_.clear();
}

std::tuple<int, int, int> HelixPlanner::viewpointKey(const Eigen::Isometry3d& pose) const {
    const double cell = config_.lattice_spacing > 0.0 ? config_.lattice_spacing : 0.5;
    const int bins = std::max(1, config_.lattice_yaws);
    const double turn = (yawOf(pose) + M_PI) / (2.0 * M_PI);  // [0, 1]
    int bin = static_cast<int>(std::floor(turn * bins + 0.5)) % bins;  // nearest lattice heading
    if (bin < 0) {
        bin += bins;
    }
    return std::make_tuple(static_cast<int>(std::floor(pose.translation().x() / cell)),
                           static_cast<int>(std::floor(pose.translation().y() / cell)), bin);
}

int HelixPlanner::viewpointVisits(const Eigen::Isometry3d& pose) const {
    const auto it = viewpoint_visits_.find(viewpointKey(pose));
    return it == viewpoint_visits_.end() ? 0 : it->second;
}

void HelixPlanner::noteGoalAttempt(const HelixCandidate& candidate) {
    // The camera looked into these regions of unknown space (any goal type).
    unknown_.note(candidate.unknown_points);
    if (candidate.lattice) {
        // A lattice goal has no target to count; its viewpoints are used.
        if (config_.lattice_novelty > 0.0) {
            std::set<std::tuple<int, int, int>> used;
            for (const Eigen::Isometry3d& pose : candidate.path_poses) {
                used.insert(viewpointKey(pose));
            }
            used.insert(viewpointKey(candidate.pose));
            for (const auto& key : used) {
                ++viewpoint_visits_[key];
            }
        }
        return;
    }
    if (candidate.type == HelixGoalType::SEMANTIC_UNCERTAINTY ||
        candidate.type == HelixGoalType::FRONTIER) {
        targets_.note(candidate.target);
    }
}

void HelixPlanner::blockGoalTarget(const HelixCandidate& candidate) {
    if (candidate.type == HelixGoalType::SEMANTIC_UNCERTAINTY ||
        candidate.type == HelixGoalType::FRONTIER) {
        targets_.block(candidate.target);
    }
}

double HelixPlanner::rankScore(const HelixCandidate& candidate) const {
    const double numerator = candidate.terms.total + typeBonus(candidate.type);
    if (config_.rate_utility && numerator > 0.0 && candidate.terms.time > 0.0) {
        return numerator / candidate.terms.time;
    }
    return numerator;
}

int HelixPlanner::activeLoopClosureLandmark() const {
    return lc_.active ? static_cast<int>(lc_.landmark_id) : -1;
}

bool HelixPlanner::inLoopClosureCooldown(uint32_t landmark_id, double now_sec) const {
    return inCooldown(lc_, landmark_id, now_sec);
}

bool HelixPlanner::inCooldown(const LcState& lc, uint32_t landmark_id,
                              double now_sec) const {
    const auto it = lc.completed_at.find(landmark_id);
    return it != lc.completed_at.end() && (now_sec - it->second) < config_.lc_cooldown;
}

double HelixPlanner::typeBonus(HelixGoalType type) const {
    switch (type) {
        case HelixGoalType::LOOP_CLOSURE:         return config_.bonus_lc;
        case HelixGoalType::OBJECT_REOBSERVATION: return config_.bonus_reobs;
        case HelixGoalType::SEMANTIC_UNCERTAINTY: return config_.bonus_vacuity;
        case HelixGoalType::FRONTIER:             return config_.bonus_frontier;
    }
    return 0.0;
}

std::vector<double> HelixPlanner::frontierStandoffRadii() const {
    const double range = config_.utility.sensor.range;
    std::vector<double> radii;
    for (double factor : config_.frontier_standoff_factors) {
        if (std::isfinite(factor) && factor >= 0.0) {
            radii.push_back(factor * range);
        }
    }
    if (radii.empty()) {
        const double factor = config_.frontier_standoff_factor;
        radii.push_back(((std::isfinite(factor) && factor >= 0.0) ? factor : 0.7) * range);
    }
    return radii;
}

// =============================================================================
// Geometry helpers
// =============================================================================

Eigen::Isometry3d HelixPlanner::lookAt(const Eigen::Vector3d& position,
                                       const Eigen::Vector3d& target) {
    return poseFromYaw(position, std::atan2(target.y() - position.y(),
                                            target.x() - position.x()));
}

std::vector<Eigen::Isometry3d> HelixPlanner::ringViewpoints(const Eigen::Vector3d& target,
                                                            double radius,
                                                            double z,
                                                            int count) {
    const int n = std::max(count, 1);
    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double angle = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(n);
        const Eigen::Vector3d position(target.x() + radius * std::cos(angle),
                                       target.y() + radius * std::sin(angle),
                                       z);
        // The target is at heading angle + pi from the sample.
        poses.push_back(poseFromYaw(position, wrapAngle(angle + M_PI)));
    }
    return poses;
}

double HelixPlanner::maxPositionVariance(const HelixLandmark& landmark) {
    return std::max(landmark.position_cov(0, 0),
                    std::max(landmark.position_cov(1, 1), landmark.position_cov(2, 2)));
}

bool HelixPlanner::rankedBefore(const HelixCandidate& a, const HelixCandidate& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.type != b.type) return a.type < b.type;
    if (a.target_landmark_id != b.target_landmark_id) {
        return a.target_landmark_id < b.target_landmark_id;
    }
    const Eigen::Vector3d pa = a.pose.translation();
    const Eigen::Vector3d pb = b.pose.translation();
    if (pa.x() != pb.x()) return pa.x() < pb.x();
    if (pa.y() != pb.y()) return pa.y() < pb.y();
    if (pa.z() != pb.z()) return pa.z() < pb.z();
    return yawOf(a.pose) < yawOf(b.pose);
}

// =============================================================================
// Clustering
// =============================================================================

std::vector<HelixCluster> HelixPlanner::greedyCluster(
        const std::vector<Eigen::Vector3d>& points,
        const std::vector<double>& weights,
        double radius,
        int min_size,
        int max_clusters) {
    const bool weighted = !points.empty() && weights.size() == points.size();
    const double radius_sq = radius * radius;

    std::vector<HelixCluster> clusters;
    for (size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d& p = points[i];
        HelixCluster* home = nullptr;
        for (auto& cluster : clusters) {
            if ((p - cluster.seed).squaredNorm() <= radius_sq) {
                home = &cluster;
                break;
            }
        }
        if (home == nullptr) {
            clusters.emplace_back();
            home = &clusters.back();
            home->seed = p;
        }
        home->members.push_back(p);
        if (weighted) {
            home->weights.push_back(weights[i]);
        }
    }

    const size_t min_members = static_cast<size_t>(std::max(min_size, 1));
    clusters.erase(std::remove_if(clusters.begin(), clusters.end(),
                                  [min_members](const HelixCluster& c) {
                                      return c.members.size() < min_members;
                                  }),
                   clusters.end());

    std::stable_sort(clusters.begin(), clusters.end(),
                     [](const HelixCluster& a, const HelixCluster& b) {
                         return a.members.size() > b.members.size();
                     });

    if (max_clusters > 0 && clusters.size() > static_cast<size_t>(max_clusters)) {
        clusters.resize(static_cast<size_t>(max_clusters));
    }

    for (auto& cluster : clusters) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d weighted_sum = Eigen::Vector3d::Zero();
        double weight_sum = 0.0;
        for (size_t i = 0; i < cluster.members.size(); ++i) {
            sum += cluster.members[i];
            if (weighted) {
                weighted_sum += cluster.weights[i] * cluster.members[i];
                weight_sum += cluster.weights[i];
            }
        }
        const double count = static_cast<double>(cluster.members.size());
        if (weighted && weight_sum > 0.0) {
            cluster.centroid = weighted_sum / weight_sum;
        } else {
            cluster.centroid = sum / count;
        }
        cluster.mean_vacuity = weighted ? weight_sum / count : 0.0;
    }
    return clusters;
}

std::vector<HelixCoarseCell> HelixPlanner::coarseCells(const HelixMapView& map,
                                                       int coarse_factor,
                                                       double repeat_decay) {
    const int factor = std::max(coarse_factor, 1);

    // rho = repeat_decay^n for the observation counts met so far.
    std::vector<double> discounts;
    const auto discount = [&](uint16_t num_obs) {
        while (discounts.size() <= num_obs) {
            discounts.push_back(helixRepeatDiscount(
                repeat_decay, static_cast<uint16_t>(discounts.size())));
        }
        return discounts[num_obs];
    };

    // Vacuity sums in 2^-32 fixed point: integer addition is exact, so the
    // mean does not depend on the hash iteration order of the map.
    constexpr double kScale = 4294967296.0;  // 2^32
    struct Sum {
        unsigned long long vacuity = 0;
        int count = 0;
    };
    std::unordered_map<HelixVoxelKey, Sum, HelixVoxelKeyHash> sums;
    for (const auto& entry : map.cells()) {
        const double vacuity = static_cast<double>(entry.second.vacuity);
        if (!std::isfinite(vacuity)) {
            continue;
        }
        HelixVoxelKey key;
        key.x = floorDiv(entry.first.x, factor);
        key.y = floorDiv(entry.first.y, factor);
        key.z = floorDiv(entry.first.z, factor);
        Sum& sum = sums[key];
        sum.vacuity += static_cast<unsigned long long>(std::llround(
            std::clamp(vacuity * discount(entry.second.num_obs), 0.0, 1.0) * kScale));
        ++sum.count;
    }

    const double coarse_resolution = map.resolution() * static_cast<double>(factor);
    std::vector<HelixCoarseCell> cells;
    cells.reserve(sums.size());
    for (const auto& entry : sums) {
        HelixCoarseCell cell;
        cell.key = entry.first;
        cell.center = helixVoxelCenter(entry.first, coarse_resolution);
        cell.num_cells = entry.second.count;
        cell.vacuity = static_cast<double>(entry.second.vacuity) /
                       static_cast<double>(entry.second.count) / kScale;
        cells.push_back(cell);
    }
    std::sort(cells.begin(), cells.end(),
              [](const HelixCoarseCell& a, const HelixCoarseCell& b) {
                  return a.key < b.key;
              });
    return cells;
}

std::vector<HelixCluster> HelixPlanner::keepUnblocked(std::vector<HelixCluster> clusters,
                                                      const HelixTargetMemory* memory,
                                                      int max_clusters,
                                                      size_t* num_blocked) {
    size_t blocked = 0;
    if (memory != nullptr && memory->enabled()) {
        const auto first_blocked = std::remove_if(
            clusters.begin(), clusters.end(),
            [memory](const HelixCluster& c) { return memory->blocked(c.centroid); });
        blocked = static_cast<size_t>(clusters.end() - first_blocked);
        clusters.erase(first_blocked, clusters.end());
    }
    if (max_clusters > 0 && clusters.size() > static_cast<size_t>(max_clusters)) {
        clusters.resize(static_cast<size_t>(max_clusters));
    }
    if (num_blocked != nullptr) {
        *num_blocked = blocked;
    }
    return clusters;
}

std::vector<HelixCluster> HelixPlanner::clusterVacuity(const HelixMapView& map,
                                                       size_t* num_seeds,
                                                       const HelixTargetMemory* memory,
                                                       size_t* num_blocked) const {
    std::vector<HelixCoarseCell> seeds;
    for (const auto& cell :
         coarseCells(map, config_.coarse_factor, utility_.config().repeat_decay)) {
        if (cell.vacuity > config_.tau_vacuity) {
            seeds.push_back(cell);
        }
    }
    std::sort(seeds.begin(), seeds.end(),
              [](const HelixCoarseCell& a, const HelixCoarseCell& b) {
                  if (a.vacuity != b.vacuity) return a.vacuity > b.vacuity;
                  return a.key < b.key;
              });
    if (num_seeds != nullptr) {
        *num_seeds = seeds.size();
    }

    std::vector<Eigen::Vector3d> points;
    std::vector<double> weights;
    points.reserve(seeds.size());
    weights.reserve(seeds.size());
    for (const auto& cell : seeds) {
        points.push_back(cell.center);
        weights.push_back(cell.vacuity);
    }
    // Every cluster first: a blocked one must not use up a max_clusters slot.
    return keepUnblocked(greedyCluster(points, weights, config_.cluster_radius,
                                       config_.min_cluster_size, 0),
                         memory, config_.max_clusters, num_blocked);
}

std::vector<HelixCluster> HelixPlanner::clusterFrontiers(const HelixMapView& map,
                                                         const HelixOccupancy* occ,
                                                         double robot_z,
                                                         size_t* num_frontier_cells,
                                                         bool* legacy_used,
                                                         const HelixTargetMemory* memory,
                                                         size_t* num_blocked) const {
    std::vector<Eigen::Vector3d> cells;
    if (occ != nullptr) {
        cells = occ->frontierVoxels(robot_z + config_.frontier_z_below,
                                    robot_z + config_.frontier_z_above);
    } else {
        cells = map.frontierCells(static_cast<int8_t>(
            std::min(std::max(config_.frontier_free_cost, 0), 100)));
    }
    if (num_frontier_cells != nullptr) {
        *num_frontier_cells = cells.size();
    }
    if (legacy_used != nullptr) {
        *legacy_used = (occ == nullptr);
    }
    return keepUnblocked(greedyCluster(cells, std::vector<double>(),
                                       config_.frontier_cluster_radius,
                                       config_.min_frontier_cluster, 0),
                         memory, config_.max_clusters, num_blocked);
}

// =============================================================================
// Candidate generation (unscored)
// =============================================================================

std::vector<HelixCandidate> HelixPlanner::loopClosureCandidates(
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        double now_sec) const {
    return loopClosureCandidatesFor(lc_, robot_pose, landmarks, now_sec);
}

std::vector<HelixCandidate> HelixPlanner::loopClosureCandidatesFor(
        const LcState& lc,
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        double now_sec) const {
    const Eigen::Vector3d robot = robot_pose.translation();
    const double standoff = std::max(config_.lc_standoff, 0.0);

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const HelixLandmark* lm : sortedById(landmarks)) {
        if (!lm->confirmed) continue;
        if (!(maxPositionVariance(*lm) > config_.tau_lc)) continue;
        if (inCooldown(lc, lm->id, now_sec)) continue;

        HelixCandidate c;
        c.type = HelixGoalType::LOOP_CLOSURE;
        c.target_landmark_id = static_cast<int>(lm->id);
        c.target = lm->position;
        c.group = group++;

        // The viewpoint already commanded for the active goal, as long as it
        // still stands off the landmark's current position and still faces it
        // (the landmark estimate may have moved since activation).
        if (lc.active && lc.landmark_id == lm->id) {
            const Eigen::Vector3d stored = lc.viewpoint.translation();
            const double d = horizontalDistance(stored, lm->position);
            const double bearing = std::atan2(lm->position.y() - stored.y(),
                                              lm->position.x() - stored.x());
            const double yaw_error =
                (d > 1e-6) ? std::fabs(wrapAngle(yawOf(lc.viewpoint) - bearing)) : 0.0;
            if (std::fabs(d - standoff) <= config_.lc_reach_dist &&
                yaw_error <= config_.lc_reach_yaw) {
                c.pose = lc.viewpoint;
                c.preferred = true;
                out.push_back(c);
            }
        }

        // Direct viewpoint: on the robot's side of the landmark.
        Eigen::Vector3d dir = robot - lm->position;
        dir.z() = 0.0;
        const double norm = dir.norm();
        if (norm < 1e-6) {
            dir = Eigen::Vector3d::UnitX();
        } else {
            dir /= norm;
        }
        Eigen::Vector3d viewpoint = lm->position + standoff * dir;
        viewpoint.z() = robot.z();
        c.pose = lookAt(viewpoint, lm->position);
        c.preferred = true;
        out.push_back(c);

        // Fallback ring at the same radius.
        c.preferred = false;
        for (const auto& pose : ringViewpoints(lm->position, standoff, robot.z(),
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::reobservationCandidates(
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        const std::set<uint32_t>& exclude_ids) const {
    const double z = robot_pose.translation().z();

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const HelixLandmark* lm : sortedById(landmarks)) {
        if (!lm->confirmed) continue;
        if (!(maxPositionVariance(*lm) > config_.tau_obs)) continue;
        if (exclude_ids.count(lm->id) > 0) continue;

        HelixCandidate c;
        c.type = HelixGoalType::OBJECT_REOBSERVATION;
        c.target_landmark_id = static_cast<int>(lm->id);
        c.target = lm->position;
        c.group = group++;
        for (const auto& pose : ringViewpoints(lm->position,
                                               std::max(config_.reobs_standoff, 0.0), z,
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::vacuityCandidates(
        const HelixMapView& map,
        const Eigen::Isometry3d& robot_pose,
        HelixPlanStats* stats) const {
    const double z = robot_pose.translation().z();

    size_t num_seeds = 0;
    size_t num_blocked = 0;
    const std::vector<HelixCluster> clusters =
        clusterVacuity(map, &num_seeds, &targets_, &num_blocked);
    if (stats != nullptr) {
        stats->num_high_vacuity_cells = num_seeds;
        stats->num_vacuity_clusters = clusters.size();
        stats->num_vacuity_clusters_blocked = num_blocked;
    }

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const auto& cluster : clusters) {
        HelixCandidate c;
        c.type = HelixGoalType::SEMANTIC_UNCERTAINTY;
        c.target_vacuity = cluster.mean_vacuity;
        c.target = cluster.centroid;
        c.group = group++;
        for (const auto& pose : ringViewpoints(cluster.centroid,
                                               std::max(config_.reobs_standoff, 0.0), z,
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::frontierCandidates(
        const HelixMapView& map,
        const HelixOccupancy* occ,
        const Eigen::Isometry3d& robot_pose,
        HelixPlanStats* stats) const {
    const double z = robot_pose.translation().z();

    size_t num_cells = 0;
    size_t num_blocked = 0;
    bool legacy = false;
    const std::vector<HelixCluster> clusters =
        clusterFrontiers(map, occ, z, &num_cells, &legacy, &targets_, &num_blocked);
    if (stats != nullptr) {
        stats->num_frontier_cells = num_cells;
        stats->num_frontier_clusters = clusters.size();
        stats->num_frontier_clusters_blocked = num_blocked;
        stats->legacy_frontiers_used = legacy;
    }

    const std::vector<double> radii = frontierStandoffRadii();

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const auto& cluster : clusters) {
        HelixCandidate c;
        c.type = HelixGoalType::FRONTIER;
        c.target = cluster.centroid;
        c.group = group++;
        for (double radius : radii) {
            for (const auto& pose : ringViewpoints(cluster.centroid, radius, z,
                                                   config_.num_ring_viewpoints)) {
                c.pose = pose;
                out.push_back(c);
            }
        }
    }
    return out;
}

// =============================================================================
// Viewpoint lattice
// =============================================================================

std::vector<Eigen::Vector3d> HelixPlanner::unknownPointsOf(const HelixMapView& map,
                                                           const HelixOccupancy* occ,
                                                           const Eigen::Isometry3d& robot_pose,
                                                           const Eigen::Isometry3d& viewpoint) const {
    std::vector<HelixUtility::RayStats> frames;
    for (const Eigen::Isometry3d& pose : utility_.pathFrames(robot_pose, viewpoint)) {
        frames.push_back(utility_.castRays(map, pose, occ));
    }
    std::vector<Eigen::Vector3d> points;
    utility_.informationGain(frames, map, &unknown_, nullptr, &points);
    return points;
}

std::vector<HelixCandidate> HelixPlanner::latticeGoals(const HelixMapView& map,
                                                       const HelixOccupancy* occ,
                                                       const Eigen::Isometry3d& robot_pose,
                                                       HelixPlanStats* stats) const {
    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;
    std::vector<HelixCandidate> out;
    if (occ == nullptr || !(config_.enable_p3 || config_.enable_p4) || !poseFinite(robot_pose)) {
        return out;
    }
    const double z = robot_pose.translation().z();
    const double res = occ->config().resolution;
    const int step = std::max(1, static_cast<int>(std::lround(config_.lattice_spacing / res)));
    const int yaws = std::max(1, config_.lattice_yaws);
    const HelixWeights& w = utility_.config().weights;
    HelixTierStats& frontier_stats = st.tier(HelixGoalType::FRONTIER);

    // A lattice goal is named after the larger part of its gain; with a tier
    // switched off its part of the gain is left out.
    const auto finish = [&](HelixCandidate& c) {
        const double unknown_part = config_.enable_p4 ? c.terms.ig_unknown : 0.0;
        const double hit_part =
            config_.enable_p3 ? config_.lattice_hit_weight * (c.terms.ig - c.terms.ig_unknown) : 0.0;
        c.type = (!config_.enable_p3 || (config_.enable_p4 && unknown_part >= hit_part))
                     ? HelixGoalType::FRONTIER
                     : HelixGoalType::SEMANTIC_UNCERTAINTY;
        c.terms.total -= w.w_ig * (c.terms.ig - (unknown_part + hit_part));
        if (config_.lattice_novelty > 0.0) {
            c.terms.total +=
                config_.lattice_novelty * std::pow(0.5, static_cast<double>(viewpointVisits(c.pose)));
        }
        c.score = rankScore(c);
        return termsFinite(c.terms) && std::isfinite(c.score);
    };

    HelixEvalOptions first_pass;
    first_pass.path_frames = false;
    first_pass.unknown_memory = unknown_.enabled() ? &unknown_ : nullptr;
    first_pass.have_point_costs = true;

    // Free voxels of the layer that holds the robot altitude, on the grid,
    // and the robot's own position (a turn on the spot is a viewpoint too).
    std::vector<Eigen::Vector3d> positions;
    const int layer = occ->keyOf(robot_pose.translation()).z;
    bool robot_on_grid = false;
    for (const HelixOccupancy::Key& key : occ->freeKeys(z - res, z + res)) {
        if (key.z != layer || floorMod(key.x, step) != 0 || floorMod(key.y, step) != 0) {
            continue;
        }
        Eigen::Vector3d position = occ->centerOf(key);
        position.z() = z;
        robot_on_grid = robot_on_grid || (position - robot_pose.translation()).norm() < 0.5 * res;
        positions.push_back(position);
    }
    if (utility_.config().allow_unknown_viewpoint && !positions.empty()) {
        // Optimistic: grid positions in unknown space within 1 m (in x and
        // y) of a known-free grid position.
        std::set<std::pair<int, int>> known;
        for (const Eigen::Vector3d& p : positions) {
            const HelixOccupancy::Key key = occ->keyOf(p);
            known.insert({key.x, key.y});
        }
        const int reach = std::max(1, static_cast<int>(std::lround(1.0 / (step * res))));
        std::set<std::pair<int, int>> added;
        for (const auto& cell : known) {
            for (int dx = -reach; dx <= reach; ++dx) {
                for (int dy = -reach; dy <= reach; ++dy) {
                    const std::pair<int, int> at(cell.first + dx * step, cell.second + dy * step);
                    if (known.count(at) != 0 || added.count(at) != 0) {
                        continue;
                    }
                    HelixOccupancy::Key key;
                    key.x = at.first;
                    key.y = at.second;
                    key.z = layer;
                    if (occ->state(key) != HelixOccState::UNKNOWN) {
                        continue;
                    }
                    added.insert(at);
                    Eigen::Vector3d position = occ->centerOf(key);
                    position.z() = z;
                    positions.push_back(position);
                }
            }
        }
    }
    if (!robot_on_grid) {
        positions.push_back(robot_pose.translation());
    }
    for (const Eigen::Vector3d& position : positions) {
        if (targets_.blocked(position)) {
            ++st.num_lattice_blocked;
            continue;
        }
        if (!utility_.viewpointValid(map, occ, position)) {
            frontier_stats.generated += yaws;
            frontier_stats.rejected_invalid += yaws;
            continue;
        }
        first_pass.risk =
            utility_.collisionRisk(map, position, robot_pose.translation(), occ);
        if (!(first_pass.risk <= config_.risk_gate)) {
            frontier_stats.generated += yaws;
            frontier_stats.rejected_risk += yaws;
            continue;
        }
        first_pass.c3d = utility_.costmap3D(map, position, occ);
        ++st.num_lattice_positions;

        const double dist = (position - robot_pose.translation()).norm();
        for (int k = 0; k < yaws; ++k) {
            HelixCandidate c;
            c.lattice = true;
            c.target = position;
            c.pose = poseFromYaw(position, -M_PI + (2.0 * M_PI * k) / yaws);
            if (config_.min_goal_dist > 0.0 && dist < config_.min_goal_dist &&
                std::fabs(wrapAngle(yawOf(c.pose) - yawOf(robot_pose))) < config_.min_goal_yaw) {
                ++frontier_stats.generated;
                ++frontier_stats.rejected_at_robot;
                continue;
            }
            c.terms = utility_.evaluate(map, c.pose, robot_pose, occ, first_pass);
            if (!finish(c)) {
                ++frontier_stats.generated;
                ++frontier_stats.rejected_nonfinite;
                continue;
            }
            if (config_.lattice_random) {
                const HelixOccupancy::Key cell = occ->keyOf(position);
                c.score = unitHash(lattice_seed_, cell.x, cell.y, k);
            }
            out.push_back(c);
        }
    }
    std::sort(out.begin(), out.end(), rankedBefore);

    // Second pass on the best ones: the frames along the move.
    const size_t keep = static_cast<size_t>(std::max(config_.lattice_refine, 1));
    if (out.size() > keep) {
        for (size_t i = keep; i < out.size(); ++i) {
            HelixTierStats& tier = st.tier(out[i].type);
            ++tier.generated;
            ++tier.valid;
        }
        out.resize(keep);
    }
    const bool refine = !config_.lattice_random &&
                        (utility_.config().path_frame_spacing > 0.0 ||
                         utility_.config().path_frame_period > 0.0);
    std::vector<HelixCandidate> refined;
    refined.reserve(out.size());
    for (HelixCandidate& c : out) {
        if (refine) {
            HelixEvalOptions second_pass = first_pass;
            second_pass.path_frames = true;
            second_pass.risk = c.terms.risk;
            second_pass.c3d = c.terms.c3d;
            c.terms = utility_.evaluate(map, c.pose, robot_pose, occ, second_pass);
            ++st.num_lattice_refined;
            if (!finish(c)) {
                ++frontier_stats.generated;
                ++frontier_stats.rejected_nonfinite;
                continue;
            }
        }
        if (unknown_.enabled()) {
            c.unknown_points = unknownPointsOf(map, occ, robot_pose, c.pose);
        }
        if (config_.lattice_novelty > 0.0) {
            c.path_poses = utility_.pathFrames(robot_pose, c.pose);
        }
        c.group = static_cast<int>(refined.size());
        HelixTierStats& tier = st.tier(c.type);
        ++tier.generated;
        ++tier.valid;
        ++tier.proposed;
        refined.push_back(c);
    }
    std::sort(refined.begin(), refined.end(), rankedBefore);
    return refined;
}

// =============================================================================
// Scoring and selection
// =============================================================================

bool HelixPlanner::scoreCandidate(const HelixMapView& map,
                                  const HelixOccupancy* occ,
                                  const Eigen::Isometry3d& robot_pose,
                                  HelixCandidate& candidate,
                                  HelixReject* reason) const {
    const auto reject = [reason](HelixReject why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    candidate.terms = HelixTerms();
    candidate.score = 0.0;

    if (!poseFinite(candidate.pose)) {
        return reject(HelixReject::NON_FINITE);
    }
    // A goal at the pose the robot already has moves the camera nowhere. A
    // loop-closure goal is exempt: it ends through its own reach test.
    if (config_.min_goal_dist > 0.0 && candidate.type != HelixGoalType::LOOP_CLOSURE &&
        poseFinite(robot_pose)) {
        const double dist = (candidate.pose.translation() - robot_pose.translation()).norm();
        const double dyaw = std::fabs(wrapAngle(yawOf(candidate.pose) - yawOf(robot_pose)));
        if (dist < config_.min_goal_dist && dyaw < config_.min_goal_yaw) {
            return reject(HelixReject::AT_ROBOT);
        }
    }
    if (!utility_.viewpointValid(map, occ, candidate.pose.translation())) {
        return reject(HelixReject::INVALID_VIEWPOINT);
    }

    if (unknown_.enabled()) {
        HelixEvalOptions options;
        options.unknown_memory = &unknown_;
        candidate.terms = utility_.evaluate(map, candidate.pose, robot_pose, occ, options);
    } else {
        candidate.terms = utility_.evaluate(map, candidate.pose, robot_pose, occ);
    }
    if (!termsFinite(candidate.terms)) {
        return reject(HelixReject::NON_FINITE);
    }
    if (!(candidate.terms.risk <= config_.risk_gate)) {
        return reject(HelixReject::RISK_GATE);
    }
    if (unknown_.enabled()) {
        candidate.unknown_points = unknownPointsOf(map, occ, robot_pose, candidate.pose);
    }

    candidate.score = rankScore(candidate);
    if (!std::isfinite(candidate.score)) {
        return reject(HelixReject::NON_FINITE);
    }
    if (reason != nullptr) {
        *reason = HelixReject::NONE;
    }
    return true;
}

std::vector<HelixCandidate> HelixPlanner::selectBest(
        const HelixMapView& map,
        const HelixOccupancy* occ,
        const Eigen::Isometry3d& robot_pose,
        const std::vector<HelixCandidate>& unscored,
        HelixTierStats* tier_stats) const {
    HelixTierStats local;
    HelixTierStats& stats = (tier_stats != nullptr) ? *tier_stats : local;

    std::map<int, std::vector<size_t>> groups;
    for (size_t i = 0; i < unscored.size(); ++i) {
        groups[unscored[i].group].push_back(i);
    }

    const auto evaluate = [&](HelixCandidate& c) {
        HelixReject reason = HelixReject::NONE;
        ++stats.generated;
        if (scoreCandidate(map, occ, robot_pose, c, &reason)) {
            ++stats.valid;
            return true;
        }
        countReject(stats, reason);
        return false;
    };

    std::vector<HelixCandidate> selected;
    for (const auto& group : groups) {
        bool found = false;
        HelixCandidate best;

        // Preferred viewpoints, in order: the first survivor wins.
        for (size_t index : group.second) {
            if (!unscored[index].preferred) continue;
            HelixCandidate c = unscored[index];
            if (evaluate(c)) {
                best = c;
                found = true;
                break;
            }
        }
        // Otherwise the best-scoring survivor of the rest.
        if (!found) {
            for (size_t index : group.second) {
                if (unscored[index].preferred) continue;
                HelixCandidate c = unscored[index];
                if (evaluate(c) && (!found || c.score > best.score)) {
                    best = c;
                    found = true;
                }
            }
        }
        if (found) {
            ++stats.proposed;
            selected.push_back(best);
        }
    }
    return selected;
}

std::vector<HelixCandidate> HelixPlanner::arbitrate(std::vector<HelixCandidate> scored,
                                                    int active_lc_landmark,
                                                    HelixPlanStats* stats) const {
    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;

    // 1. Non-finite guard (a NaN score would break the sort order).
    std::vector<HelixCandidate> ranked;
    ranked.reserve(scored.size());
    for (auto& c : scored) {
        if (!std::isfinite(c.score) || !poseFinite(c.pose)) {
            ++st.tiers[tierIndex(c.type)].rejected_nonfinite;
            continue;
        }
        ranked.push_back(std::move(c));
    }

    // 2. Rank.
    std::sort(ranked.begin(), ranked.end(), &HelixPlanner::rankedBefore);

    // 3. Loop-closure preemption of slot 0.
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (ranked[i].type != HelixGoalType::LOOP_CLOSURE) continue;
        if (active_lc_landmark >= 0 && ranked[i].target_landmark_id != active_lc_landmark) {
            continue;
        }
        std::rotate(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(i),
                    ranked.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        st.lc_preempted = true;
        break;
    }

    // 4. Drop near-duplicates of better-placed candidates.
    std::vector<HelixCandidate> goals;
    goals.reserve(ranked.size());
    for (const auto& c : ranked) {
        bool duplicate = false;
        if (config_.dedup_dist >= 0.0) {
            const double yaw = yawOf(c.pose);
            for (const auto& kept : goals) {
                const double dist = (c.pose.translation() - kept.pose.translation()).norm();
                const double dyaw = std::fabs(wrapAngle(yaw - yawOf(kept.pose)));
                if (dist <= config_.dedup_dist && dyaw <= config_.dedup_yaw) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (duplicate) {
            ++st.tiers[tierIndex(c.type)].rejected_duplicate;
        } else {
            goals.push_back(c);
        }
    }

    // 5. Top-K.
    if (config_.max_goals > 0 && goals.size() > static_cast<size_t>(config_.max_goals)) {
        goals.resize(static_cast<size_t>(config_.max_goals));
    }
    for (const auto& c : goals) {
        ++st.tiers[tierIndex(c.type)].returned;
    }
    return goals;
}

// =============================================================================
// Loop-closure lifecycle
// =============================================================================

HelixLcEnd HelixPlanner::updateLoopClosure(LcState& lc,
                                           const Eigen::Isometry3d& robot_pose,
                                           const HelixLandmarkList& landmarks,
                                           double now_sec) const {
    if (!lc.active) {
        return HelixLcEnd::NONE;
    }

    // (i) The trigger cleared: re-observed, no longer confirmed, or gone.
    const HelixLandmark* landmark = nullptr;
    for (const auto& lm : landmarks) {
        if (lm.id == lc.landmark_id) {
            landmark = &lm;
            break;
        }
    }
    if (landmark == nullptr || !landmark->confirmed ||
        !(maxPositionVariance(*landmark) > config_.tau_lc)) {
        lc.active = false;
        return HelixLcEnd::CLEARED;
    }

    // (ii) The robot reached the viewpoint.
    const double dist = (robot_pose.translation() - lc.viewpoint.translation()).norm();
    const double dyaw = std::fabs(wrapAngle(yawOf(robot_pose) - yawOf(lc.viewpoint)));
    if (dist <= config_.lc_reach_dist && dyaw <= config_.lc_reach_yaw) {
        lc.active = false;
        lc.completed_at[lc.landmark_id] = now_sec;
        return HelixLcEnd::REACHED;
    }

    // (iii) Timeout.
    if (now_sec - lc.activated_at >= config_.lc_timeout) {
        lc.active = false;
        lc.completed_at[lc.landmark_id] = now_sec;
        return HelixLcEnd::TIMEOUT;
    }
    return HelixLcEnd::NONE;
}

// =============================================================================
// Planning cycle
// =============================================================================

std::vector<HelixCandidate> HelixPlanner::plan(const HelixMapView& map,
                                               const HelixOccupancy* occ,
                                               const Eigen::Isometry3d& robot_pose,
                                               const HelixLandmarkList& landmarks,
                                               double now_sec,
                                               HelixPlanStats* stats) {
    return planImpl(map, occ, robot_pose, landmarks, now_sec, lc_, stats);
}

std::vector<HelixCandidate> HelixPlanner::preview(const HelixMapView& map,
                                                  const HelixOccupancy* occ,
                                                  const Eigen::Isometry3d& robot_pose,
                                                  const HelixLandmarkList& landmarks,
                                                  double now_sec,
                                                  HelixPlanStats* stats) const {
    LcState scratch = lc_;
    return planImpl(map, occ, robot_pose, landmarks, now_sec, scratch, stats);
}

std::vector<HelixCandidate> HelixPlanner::planImpl(const HelixMapView& map,
                                                   const HelixOccupancy* occ,
                                                   const Eigen::Isometry3d& robot_pose,
                                                   const HelixLandmarkList& landmarks,
                                                   double now_sec,
                                                   LcState& lc,
                                                   HelixPlanStats* stats) const {
    const Clock::time_point t_start = Clock::now();

    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;
    st = HelixPlanStats();
    st.total_map_vacuity = map.totalVacuity();
    st.mean_cell_vacuity = (map.size() > 0)
                               ? st.total_map_vacuity / static_cast<double>(map.size())
                               : 1.0;
    st.lc_active_landmark_id = lc.active ? static_cast<int>(lc.landmark_id) : -1;

    if (!poseFinite(robot_pose) || !std::isfinite(now_sec)) {
        st.input_valid = false;
        st.ms_total = elapsedMs(t_start);
        return {};
    }

    // ── loop-closure lifecycle ───────────────────────────────────────────
    if (lc.has_time && now_sec < lc.last_time) {
        lc = LcState();  // the clock went backwards
    }
    lc.has_time = true;
    lc.last_time = now_sec;

    if (!config_.enable_p1) {
        lc.active = false;
    } else if (lc.active) {
        const int id = static_cast<int>(lc.landmark_id);
        const HelixLcEnd end = updateLoopClosure(lc, robot_pose, landmarks, now_sec);
        if (end != HelixLcEnd::NONE) {
            st.lc_ended = end;
            st.lc_ended_landmark_id = id;
        }
    }
    for (auto it = lc.completed_at.begin(); it != lc.completed_at.end();) {
        if (now_sec - it->second >= config_.lc_cooldown) {
            it = lc.completed_at.erase(it);  // cooldown over
        } else {
            ++it;
        }
    }

    std::vector<HelixCandidate> scored;
    const auto append = [&scored](const std::vector<HelixCandidate>& more) {
        scored.insert(scored.end(), more.begin(), more.end());
    };

    // ── P1: loop closure ─────────────────────────────────────────────────
    Clock::time_point t = Clock::now();
    std::set<uint32_t> p1_handled;
    if (config_.enable_p1) {
        const std::vector<HelixCandidate> best = selectBest(
            map, occ, robot_pose,
            loopClosureCandidatesFor(lc, robot_pose, landmarks, now_sec),
            &st.tier(HelixGoalType::LOOP_CLOSURE));
        for (const auto& c : best) {
            p1_handled.insert(static_cast<uint32_t>(c.target_landmark_id));
        }
        append(best);
    }
    st.ms_p1 = elapsedMs(t);

    // ── P2: object re-observation ────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p2) {
        append(selectBest(map, occ, robot_pose,
                          reobservationCandidates(robot_pose, landmarks, p1_handled),
                          &st.tier(HelixGoalType::OBJECT_REOBSERVATION)));
    }
    st.ms_p2 = elapsedMs(t);

    // ── viewpoint lattice instead of the P3 and P4 rings ─────────────────
    const bool lattice = config_.enable_lattice && occ != nullptr &&
                         (config_.enable_p3 || config_.enable_p4);
    st.lattice_used = lattice;
    if (lattice) {
        t = Clock::now();
        append(latticeGoals(map, occ, robot_pose, &st));
        st.ms_p4 = elapsedMs(t);
    }

    // ── P3: semantic uncertainty ─────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p3 && !lattice) {
        append(selectBest(map, occ, robot_pose,
                          vacuityCandidates(map, robot_pose, &st),
                          &st.tier(HelixGoalType::SEMANTIC_UNCERTAINTY)));
    }
    st.ms_p3 = elapsedMs(t);

    // ── P4: frontier ─────────────────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p4 && !lattice) {
        append(selectBest(map, occ, robot_pose,
                          frontierCandidates(map, occ, robot_pose, &st),
                          &st.tier(HelixGoalType::FRONTIER)));
    }
    if (!lattice) {
        st.ms_p4 = elapsedMs(t);
    }

    // ── rank, preempt, de-duplicate, trim ────────────────────────────────
    t = Clock::now();
    std::vector<HelixCandidate> goals = arbitrate(
        std::move(scored), lc.active ? static_cast<int>(lc.landmark_id) : -1, &st);

    // The loop-closure goal returned on top is the active one.
    if (config_.enable_p1 && !goals.empty() &&
        goals.front().type == HelixGoalType::LOOP_CLOSURE) {
        const HelixCandidate& top = goals.front();
        if (!lc.active) {
            lc.active = true;
            lc.landmark_id = static_cast<uint32_t>(top.target_landmark_id);
            lc.viewpoint = top.pose;
            lc.activated_at = now_sec;
            st.lc_activated = true;
        } else if (static_cast<int>(lc.landmark_id) == top.target_landmark_id) {
            lc.viewpoint = top.pose;  // may have moved to a fallback viewpoint
        }
    }
    st.lc_active_landmark_id = lc.active ? static_cast<int>(lc.landmark_id) : -1;
    st.ms_rank = elapsedMs(t);
    st.ms_total = elapsedMs(t_start);
    return goals;
}

}  // namespace hesfm
