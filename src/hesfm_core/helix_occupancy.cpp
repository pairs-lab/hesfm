/**
 * @file helix_occupancy.cpp
 * @brief Implementation of the ray-carved free-space layer of HELIX
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_occupancy.h"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <utility>

namespace hesfm {

namespace {

using Key = HelixVoxelKey;

/// Per-scan marks; a larger value wins.
constexpr uint8_t kMarkNone = 0;
constexpr uint8_t kMarkMiss = 1;
constexpr uint8_t kMarkHit = 2;

/// One ray of a scan after range truncation.
struct ScanRay {
    Eigen::Vector3d endpoint;
    Key end;  ///< its voxel
    bool hit;
};

/// Four numbers that are computed with side by side.
typedef double Numbers __attribute__((vector_size(32)));
typedef int64_t Integers __attribute__((vector_size(32)));

/// Four segments from one origin, on their way through the voxels. Per axis the
/// next boundary, the steps left, the distance per unit and that to the boundary.
struct Walk {
    Numbers edge[3], step[3], left[3], scale[3], cross[3];
    Integers move[3], at;
};

/// Marks the voxels of many segments from one origin as missed, the same ones that
/// helixTraverseVoxels() visits. @p first is the mark of the origin, @p stride the
/// way to the next voxel along every axis.
void markRays(const Eigen::Vector3d& origin, const Key& start, const std::vector<ScanRay>& rays, double resolution,
              const std::ptrdiff_t stride[3], uint8_t* first) {
    constexpr int kWalks = 3;
    constexpr int kLanes = 4 * kWalks;
    const Numbers zero = {0.0, 0.0, 0.0, 0.0};
    const Numbers one = zero + 1.0;
    const Numbers most = zero + std::numeric_limits<double>::max();
    const Numbers never = zero + std::numeric_limits<double>::infinity();
    // Segments with as many steps go together, sorted by counting them.
    const auto stepsOf = [&](const ScanRay& ray) {
        return static_cast<std::size_t>(std::abs(ray.end.x - start.x) + std::abs(ray.end.y - start.y) +
                                        std::abs(ray.end.z - start.z));
    };
    std::vector<int> place;
    for (const ScanRay& ray : rays) {
        const std::size_t steps = stepsOf(ray);
        place.resize(std::max(place.size(), steps + 2), 0);
        ++place[steps + 1];
    }
    std::partial_sum(place.begin(), place.end(), place.begin());
    std::vector<const ScanRay*> order(rays.size());
    for (const ScanRay& ray : rays) {
        order[static_cast<std::size_t>(place[stepsOf(ray)]++)] = &ray;
    }
    *first = kMarkMiss;
    const int from[3] = {start.x, start.y, start.z};
    const auto measure = [&](Walk& w, int a) {
        Numbers t = (w.edge[a] * resolution - origin[a]) * w.scale[a];
        t = t > zero ? t : zero;
        t = t < most ? t : most;
        w.cross[a] = w.left[a] > zero ? t : never;
    };
    for (std::size_t begin = 0; begin < order.size(); begin += kLanes) {
        Walk walks[kWalks] = {};
        const int lanes = static_cast<int>(std::min<std::size_t>(kLanes, order.size() - begin));
        for (int l = 0; l < lanes; ++l) {
            const ScanRay& ray = *order[begin + static_cast<std::size_t>(l)];
            const Eigen::Vector3d delta = ray.endpoint - origin;
            const double length = delta.norm();
            const int to[3] = {ray.end.x, ray.end.y, ray.end.z};
            Walk& w = walks[l / 4];
            for (int a = 0; a < 3; ++a) {
                const int s = (to[a] > from[a]) - (to[a] < from[a]);
                w.edge[a][l % 4] = from[a] + (s > 0 ? 1 : 0);
                w.step[a][l % 4] = s;
                w.left[a][l % 4] = std::abs(to[a] - from[a]);
                w.scale[a][l % 4] = s != 0 ? length / delta[a] : 0.0;
                w.move[a][l % 4] = s * stride[a];
            }
        }
        for (Walk& w : walks) {
            measure(w, 0);
            measure(w, 1);
            measure(w, 2);
        }
        for (std::size_t n = stepsOf(*order[begin + static_cast<std::size_t>(lanes) - 1]); n > 0; --n) {
            for (Walk& w : walks) {
                // The nearest boundary comes next, of equal ones that of the first axis.
                const Integers second = w.cross[1] < w.cross[0];
                const Numbers least = second ? w.cross[1] : w.cross[0];
                const Integers z = w.cross[2] < least;
                const Integers y = second & ~z;
                const Integers x = ~second & ~z & (w.cross[0] < never);  // else this segment has ended
                w.edge[0] += x ? w.step[0] : zero;
                w.edge[1] += y ? w.step[1] : zero;
                w.edge[2] += z ? w.step[2] : zero;
                w.left[0] -= x ? one : zero;
                w.left[1] -= y ? one : zero;
                w.left[2] -= z ? one : zero;
                w.at += (x & w.move[0]) + (y & w.move[1]) + (z & w.move[2]);
                measure(w, 0);
                measure(w, 1);
                measure(w, 2);
                for (int l = 0; l < 4; ++l) {
                    first[w.at[l]] = kMarkMiss;
                }
            }
        }
    }
}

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
    known_ = 0;
    copied_ = false;
}

// =============================================================================
// Integration
// =============================================================================

void HelixOccupancy::applyUpdate(const Key& key, float delta) {
    copied_ = false;
    float& value = voxels_.at(key);
    known_ += std::isnan(value) ? 1 : 0;
    value = std::min(std::max((std::isnan(value) ? 0.0f : value) + delta, config_.log_odds_min),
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
            const Eigen::Vector3d end = origin + delta * (max_range / distance);
            rays.push_back({end, keyOf(end), false});
        } else {
            rays.push_back({point, keyOf(point), true});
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
            const Eigen::Vector3d end = origin + direction * (max_range / norm);
            rays.push_back({end, keyOf(end), false});
        }
    }
    if (rays.empty()) {
        return;
    }

    // 2. Bounding box of the scan in voxel keys.
    const Key start = keyOf(origin);
    Key lo = start;
    Key hi = start;
    for (const auto& ray : rays) {
        const Key& k = ray.end;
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

    copied_ = false;
    if (dense) {
        // 3a. Dense marks over the bounding box, then one ordered sweep.
        scan_buffer_.assign(nx * ny * nz, kMarkNone);
        const auto index = [&](const Key& k) {
            return (static_cast<size_t>(k.x - lo.x) * ny +
                    static_cast<size_t>(k.y - lo.y)) * nz +
                   static_cast<size_t>(k.z - lo.z);
        };
        const std::ptrdiff_t stride[3] = {static_cast<std::ptrdiff_t>(ny * nz), static_cast<std::ptrdiff_t>(nz), 1};
        markRays(origin, start, rays, resolution, stride, scan_buffer_.data() + index(start));
        for (const auto& ray : rays) {
            if (ray.hit) {
                scan_buffer_[index(ray.end)] = kMarkHit;
            }
        }
        const float least = config_.log_odds_min;
        const float most = config_.log_odds_max;
        const float hit = config_.log_odds_hit;
        const float miss = config_.log_odds_miss;
        constexpr int kBits = Blocks::kBits;
        constexpr int kEdge = Blocks::kEdge;
        for (int bx = lo.x >> kBits; bx <= hi.x >> kBits; ++bx) {
            for (int by = lo.y >> kBits; by <= hi.y >> kBits; ++by) {
                for (int bz = lo.z >> kBits; bz <= hi.z >> kBits; ++bz) {
                    // The part of this cube that lies in the box of the scan.
                    Key from, to;
                    from.x = std::max(lo.x, bx * kEdge);  to.x = std::min(hi.x, bx * kEdge + kEdge - 1);
                    from.y = std::max(lo.y, by * kEdge);  to.y = std::min(hi.y, by * kEdge + kEdge - 1);
                    from.z = std::max(lo.z, bz * kEdge);  to.z = std::min(hi.z, bz * kEdge + kEdge - 1);
                    const int n = to.z - from.z + 1;
                    float* cube = nullptr;
                    Key key = from;
                    for (key.x = from.x; key.x <= to.x; ++key.x) {
                        for (key.y = from.y; key.y <= to.y; ++key.y) {
                            const uint8_t* mark = scan_buffer_.data() + index(key);
                            int any = 0;
                            for (int k = 0; k < n; ++k) {
                                any |= mark[k];
                            }
                            if (any == 0) {
                                continue;
                            }
                            cube = cube == nullptr ? voxels_.cubeAt(bx, by, bz) : cube;
                            float* value = cube + Blocks::offsetOf(key);
                            int fresh = 0;
#pragma omp simd reduction(+ : fresh)
                            for (int k = 0; k < n; ++k) {
                                const float v = value[k];
                                const bool known = v == v;
                                const float sum = (known ? v : 0.0f) + (mark[k] == kMarkHit ? hit : miss);
                                const float low = sum < least ? least : sum;
                                const float next = most < low ? most : low;
                                value[k] = mark[k] != kMarkNone ? next : v;
                                fresh += (mark[k] != kMarkNone && !known) ? 1 : 0;
                            }
                            known_ += static_cast<size_t>(fresh);
                        }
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
            marks[ray.end] = kMarkHit;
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
    const float* value = find(key);
    if (value == nullptr) {
        return HelixOccState::UNKNOWN;
    }
    return (*value > config_.occupied_threshold) ? HelixOccState::OCCUPIED
                                                 : HelixOccState::FREE;
}

float HelixOccupancy::logOdds(const Key& key) const {
    const float* value = find(key);
    return value != nullptr ? *value : 0.0f;
}

const HelixOccupancy::VoxelMap& HelixOccupancy::voxels() const {
    if (!copied_) {
        copy_.clear();
        copy_.reserve(known_);
        forEachVoxel([&](const Key& key, float value) { copy_.emplace(key, value); });
        copied_ = true;
    }
    return copy_;
}

std::vector<HelixOccupancy::Key> HelixOccupancy::freeKeys(double z_min, double z_max) const {
    std::vector<Key> keys;
    forEachInBand(z_min, z_max, [&](const Key& key, float value) {
        if (!(value > config_.occupied_threshold)) {
            keys.push_back(key);
        }
    });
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
    forEachInBand(z_min, z_max, [&](const Key& key, float value) {
        if (value > config_.occupied_threshold) {
            return;  // OCCUPIED
        }
        for (const auto& off : offsets) {
            Key neighbour;
            neighbour.x = key.x + off[0];
            neighbour.y = key.y + off[1];
            neighbour.z = key.z + off[2];
            if (find(neighbour) == nullptr) {
                frontiers.push_back(key);
                break;
            }
        }
    });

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
