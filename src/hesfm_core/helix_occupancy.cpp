/**
 * @file helix_occupancy.cpp
 * @brief Implementation of the ray-carved free-space layer of HELIX
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_occupancy.h"

#include <algorithm>
#include <utility>

namespace hesfm {

namespace {

/// Per-scan marks; a larger value wins.
constexpr uint8_t kMarkNone = 0;
constexpr uint8_t kMarkMiss = 1;
constexpr uint8_t kMarkHit = 2;

/// One ray of a scan after range truncation.
struct ScanRay {
    Eigen::Vector3d endpoint;
    bool hit;
};

}  // namespace

// =============================================================================
// Construction
// =============================================================================

HelixOccupancy::HelixOccupancy()
    : HelixOccupancy(HelixOccupancyConfig()) {}

HelixOccupancy::HelixOccupancy(const HelixOccupancyConfig& config)
    : config_(config) {
    config_.resolution = std::max(config_.resolution, 1e-6);
    if (config_.log_odds_min > config_.log_odds_max) {
        std::swap(config_.log_odds_min, config_.log_odds_max);
    }
}

void HelixOccupancy::clear() {
    voxels_.clear();
}

// =============================================================================
// Integration
// =============================================================================

void HelixOccupancy::applyUpdate(const Key& key, float delta) {
    float& value = voxels_.emplace(key, 0.0f).first->second;
    value = std::min(std::max(value + delta, config_.log_odds_min),
                     config_.log_odds_max);
}

void HelixOccupancy::integrateRay(const Eigen::Vector3d& origin,
                                  const Eigen::Vector3d& endpoint,
                                  bool hit) {
    if (!origin.allFinite() || !endpoint.allFinite()) {
        return;
    }
    const Key end_key = keyOf(endpoint);
    helixTraverseVoxels(origin, endpoint, config_.resolution,
                        [&](const Key& key, double) {
                            const bool is_hit = hit && key == end_key;
                            applyUpdate(key, is_hit ? config_.log_odds_hit
                                                    : config_.log_odds_miss);
                            return true;
                        });
}

void HelixOccupancy::integrateScan(
    const Eigen::Vector3d& origin,
    const std::vector<Eigen::Vector3d>& hit_points,
    const std::vector<Eigen::Vector3d>& no_return_directions,
    double max_range) {
    if (!origin.allFinite()) {
        return;
    }
    const double resolution = config_.resolution;
    const bool limited = max_range > 0.0 && std::isfinite(max_range);

    // 1. Truncate to max range and classify every ray.
    std::vector<ScanRay> rays;
    rays.reserve(hit_points.size() + (limited ? no_return_directions.size() : 0));
    for (const auto& point : hit_points) {
        if (!point.allFinite()) {
            continue;
        }
        const Eigen::Vector3d delta = point - origin;
        const double distance = delta.norm();
        if (limited && distance > max_range) {
            rays.push_back({origin + delta * (max_range / distance), false});
        } else {
            rays.push_back({point, true});
        }
    }
    if (limited) {
        for (const auto& direction : no_return_directions) {
            if (!direction.allFinite()) {
                continue;
            }
            const double norm = direction.norm();
            if (!(norm > 0.0)) {
                continue;
            }
            rays.push_back({origin + direction * (max_range / norm), false});
        }
    }
    if (rays.empty()) {
        return;
    }

    // 2. Bounding box of the scan in voxel keys.
    Key lo = keyOf(origin);
    Key hi = lo;
    for (const auto& ray : rays) {
        const Key k = keyOf(ray.endpoint);
        lo.x = std::min(lo.x, k.x);  hi.x = std::max(hi.x, k.x);
        lo.y = std::min(lo.y, k.y);  hi.y = std::max(hi.y, k.y);
        lo.z = std::min(lo.z, k.z);  hi.z = std::max(hi.z, k.z);
    }
    const size_t nx = static_cast<size_t>(static_cast<long long>(hi.x) - lo.x + 1);
    const size_t ny = static_cast<size_t>(static_cast<long long>(hi.y) - lo.y + 1);
    const size_t nz = static_cast<size_t>(static_cast<long long>(hi.z) - lo.z + 1);
    const size_t limit = config_.max_dense_scan_voxels;
    // Overflow-safe test of nx * ny * nz <= limit.
    const bool dense = limit > 0 && nx <= limit && ny <= limit / nx &&
                       nz <= limit / (nx * ny);

    if (dense) {
        // 3a. Dense marks over the bounding box, then one ordered sweep.
        scan_buffer_.assign(nx * ny * nz, kMarkNone);
        const auto index = [&](const Key& k) {
            return (static_cast<size_t>(k.x - lo.x) * ny +
                    static_cast<size_t>(k.y - lo.y)) * nz +
                   static_cast<size_t>(k.z - lo.z);
        };
        for (const auto& ray : rays) {
            helixTraverseVoxels(origin, ray.endpoint, resolution,
                                [&](const Key& key, double) {
                                    uint8_t& mark = scan_buffer_[index(key)];
                                    mark = std::max(mark, kMarkMiss);
                                    return true;
                                });
            if (ray.hit) {
                scan_buffer_[index(keyOf(ray.endpoint))] = kMarkHit;
            }
        }
        size_t i = 0;
        Key key;
        for (key.x = lo.x; key.x <= hi.x; ++key.x) {
            for (key.y = lo.y; key.y <= hi.y; ++key.y) {
                for (key.z = lo.z; key.z <= hi.z; ++key.z, ++i) {
                    const uint8_t mark = scan_buffer_[i];
                    if (mark == kMarkHit) {
                        applyUpdate(key, config_.log_odds_hit);
                    } else if (mark == kMarkMiss) {
                        applyUpdate(key, config_.log_odds_miss);
                    }
                }
            }
        }
        return;
    }

    // 3b. Sparse marks, applied in sorted key order.
    std::unordered_map<Key, uint8_t, KeyHash> marks;
    for (const auto& ray : rays) {
        helixTraverseVoxels(origin, ray.endpoint, resolution,
                            [&](const Key& key, double) {
                                uint8_t& mark = marks.emplace(key, kMarkNone).first->second;
                                mark = std::max(mark, kMarkMiss);
                                return true;
                            });
        if (ray.hit) {
            marks[keyOf(ray.endpoint)] = kMarkHit;
        }
    }
    std::vector<std::pair<Key, uint8_t>> ordered(marks.begin(), marks.end());
    std::sort(ordered.begin(), ordered.end(),
              [](const std::pair<Key, uint8_t>& a, const std::pair<Key, uint8_t>& b) {
                  return a.first < b.first;
              });
    for (const auto& entry : ordered) {
        applyUpdate(entry.first, entry.second == kMarkHit ? config_.log_odds_hit
                                                          : config_.log_odds_miss);
    }
}

// =============================================================================
// Queries
// =============================================================================

HelixOccState HelixOccupancy::state(const Key& key) const {
    const auto it = voxels_.find(key);
    if (it == voxels_.end()) {
        return HelixOccState::UNKNOWN;
    }
    return (it->second > config_.occupied_threshold) ? HelixOccState::OCCUPIED
                                                     : HelixOccState::FREE;
}

float HelixOccupancy::logOdds(const Key& key) const {
    const auto it = voxels_.find(key);
    return (it != voxels_.end()) ? it->second : 0.0f;
}

std::vector<HelixOccupancy::Key> HelixOccupancy::freeKeys(double z_min, double z_max) const {
    std::vector<Key> keys;
    for (const auto& entry : voxels_) {
        if (entry.second > config_.occupied_threshold) {
            continue;  // OCCUPIED
        }
        const double z = (entry.first.z + 0.5) * config_.resolution;
        if (z < z_min || z > z_max) {
            continue;
        }
        keys.push_back(entry.first);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::vector<HelixOccupancy::Key> HelixOccupancy::frontierKeys(double z_min,
                                                              double z_max) const {
    static const int offsets[6][3] = {
        {1, 0, 0}, {-1, 0, 0},
        {0, 1, 0}, {0, -1, 0},
        {0, 0, 1}, {0, 0, -1}};

    std::vector<Key> frontiers;
    for (const auto& entry : voxels_) {
        if (entry.second > config_.occupied_threshold) {
            continue;  // OCCUPIED
        }
        const Key& key = entry.first;
        const double z = (key.z + 0.5) * config_.resolution;
        if (z < z_min || z > z_max) {
            continue;
        }
        for (const auto& off : offsets) {
            Key neighbour;
            neighbour.x = key.x + off[0];
            neighbour.y = key.y + off[1];
            neighbour.z = key.z + off[2];
            if (voxels_.find(neighbour) == voxels_.end()) {
                frontiers.push_back(key);
                break;
            }
        }
    }

    std::sort(frontiers.begin(), frontiers.end());
    return frontiers;
}

std::vector<Eigen::Vector3d> HelixOccupancy::frontierVoxels(double z_min,
                                                            double z_max) const {
    const std::vector<Key> keys = frontierKeys(z_min, z_max);
    std::vector<Eigen::Vector3d> centres;
    centres.reserve(keys.size());
    for (const auto& key : keys) {
        centres.push_back(centerOf(key));
    }
    return centres;
}

HelixOccupancy::RayResult HelixOccupancy::castRay(const Eigen::Vector3d& origin,
                                                  const Eigen::Vector3d& direction,
                                                  double max_range) const {
    RayResult result;
    result.key = origin.allFinite() ? keyOf(origin) : Key();

    const double norm = direction.norm();
    if (!origin.allFinite() || !std::isfinite(norm) || !(norm > 0.0) ||
        !(max_range > 0.0) || !std::isfinite(max_range)) {
        return result;  // MAX_RANGE at distance 0
    }

    result.distance = max_range;
    const Eigen::Vector3d endpoint = origin + direction * (max_range / norm);
    bool first = true;
    helixTraverseVoxels(origin, endpoint, config_.resolution,
                        [&](const Key& key, double t_enter) {
                            if (first) {
                                first = false;  // the origin voxel is not tested
                                return true;
                            }
                            result.key = key;
                            const HelixOccState s = state(key);
                            if (s == HelixOccState::FREE) {
                                return true;
                            }
                            result.end = (s == HelixOccState::OCCUPIED) ? RayEnd::OCCUPIED
                                                                         : RayEnd::UNKNOWN;
                            result.distance = t_enter;
                            return false;
                        });
    return result;
}

}  // namespace hesfm
