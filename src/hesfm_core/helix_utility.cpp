/**
 * @file helix_utility.cpp
 * @brief Implementation of the HELIX seven-term viewpoint utility
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_utility.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <tuple>
#include <utility>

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

/// Squared distance from @p point to the closed box of voxel @p key.
inline double squaredDistanceToVoxel(const Eigen::Vector3d& point,
                                     const HelixVoxelKey& key,
                                     double resolution) {
    const int idx[3] = {key.x, key.y, key.z};
    double d2 = 0.0;
    for (int a = 0; a < 3; ++a) {
        const double lo = idx[a] * resolution;
        const double hi = lo + resolution;
        const double d = std::max({lo - point[a], point[a] - hi, 0.0});
        d2 += d * d;
    }
    return d2;
}

/// Config as stored by HelixUtility: task relevance clamped to [0,1], a
/// repeat decay outside (0, 1] switched off.
HelixUtilityConfig sanitized(HelixUtilityConfig config) {
    for (double& phi : config.task_relevance) {
        phi = std::isfinite(phi) ? clamp01(phi) : 0.0;
    }
    if (!(config.repeat_decay > 0.0) || !(config.repeat_decay <= 1.0)) {
        config.repeat_decay = 1.0;
    }
    if (!(config.view_decay > 0.0) || !(config.view_decay <= 1.0)) {
        config.view_decay = 1.0;
    }
    if (!(config.path_frame_spacing > 0.0) || !std::isfinite(config.path_frame_spacing)) {
        config.path_frame_spacing = 0.0;
    }
    if (!(config.path_frame_period > 0.0) || !std::isfinite(config.path_frame_period)) {
        config.path_frame_period = 0.0;
    }
    if (!(config.union_cell > 0.0) || !std::isfinite(config.union_cell)) {
        config.union_cell = 0.2;
    }
    if (!(config.clock_overhead >= 0.0) || !std::isfinite(config.clock_overhead)) {
        config.clock_overhead = 0.0;
    }
    return config;
}

/// Sort voxel keys and return their centres.
std::vector<Eigen::Vector3d> sortedCentres(std::vector<HelixVoxelKey>& keys,
                                           double resolution) {
    std::sort(keys.begin(), keys.end());
    std::vector<Eigen::Vector3d> centres;
    centres.reserve(keys.size());
    for (const auto& key : keys) {
        centres.push_back(helixVoxelCenter(key, resolution));
    }
    return centres;
}

}  // namespace

// =============================================================================
// HelixMapView
// =============================================================================

HelixMapView::HelixMapView(double resolution)
    : resolution_(std::max(resolution, 1e-6)) {}

HelixMapView::HelixMapView(const HelixMapView& other)
    : resolution_(other.resolution_),
      cells_(other.cells_),
      total_vacuity_(other.total_vacuity_),
      class_counts_(other.class_counts_) {
    for (const auto& entry : cells_) {
        index_.at(entry.first) = &entry.second;
    }
}

HelixMapView& HelixMapView::operator=(const HelixMapView& other) {
    HelixMapView copy(other);
    *this = std::move(copy);
    return *this;
}

void HelixMapView::clear() {
    cells_.clear();
    index_.clear();
    total_vacuity_ = 0.0;
    class_counts_.clear();
}

void HelixMapView::upsert(const Eigen::Vector3d& position, const HelixCell& cell) {
    const Key key = keyOf(position);
    HelixCell& stored = cells_[key];
    stored = cell;
    index_.at(key) = &stored;
}

void HelixMapView::finalize() {
    total_vacuity_ = 0.0;
    class_counts_.clear();

    // The vacuity sum is accumulated in 2^-32 fixed point: integer addition
    // is exact, so the result does not depend on the hash iteration order.
    constexpr double kScale = 4294967296.0;  // 2^32
    long long vacuity_fixed = 0;

    for (const auto& entry : cells_) {
        const HelixCell& cell = entry.second;
        const double vacuity = static_cast<double>(cell.vacuity);
        if (std::isfinite(vacuity)) {
            vacuity_fixed += std::llround(clamp01(vacuity) * kScale);
        }
        if (cell.pred_class >= 0) {
            ++class_counts_[static_cast<int>(cell.pred_class)];
        }
    }
    total_vacuity_ = static_cast<double>(vacuity_fixed) / kScale;
}

HelixMapView::Key HelixMapView::keyOf(const Eigen::Vector3d& position) const {
    return helixVoxelKeyOf(position, resolution_);
}

Eigen::Vector3d HelixMapView::centerOf(const Key& key) const {
    return helixVoxelCenter(key, resolution_);
}

const HelixCell* HelixMapView::at(const Eigen::Vector3d& position) const {
    return at(keyOf(position));
}

const HelixCell* HelixMapView::at(const Key& key) const {
    const HelixCell* const* cell = index_.find(key);
    return cell != nullptr ? *cell : nullptr;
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
    std::vector<Key> frontiers;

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
                frontiers.push_back(key);
                break;
            }
        }
    }

    return sortedCentres(frontiers, resolution_);
}

std::vector<Eigen::Vector3d> HelixMapView::highVacuityCells(double min_vacuity) const {
    std::vector<Key> result;

    for (const auto& entry : cells_) {
        if (static_cast<double>(entry.second.vacuity) >= min_vacuity) {
            result.push_back(entry.first);
        }
    }

    return sortedCentres(result, resolution_);
}

// =============================================================================
// HelixFreeMask
// =============================================================================

void HelixFreeMask::clear() {
    words_.clear();
    stride_ = 0;
    for (int a = 0; a < 3; ++a) {
        lo_[a] = 0;
        size_[a] = 0;
    }
    holds_for_points_ = false;
}

namespace {

/// Every element becomes the AND of itself and its `reach` neighbours on both
/// sides, `stride` words apart, with zeros beyond the ends of the array.
void erode(uint64_t* data, size_t size, size_t stride, int reach) {
    // Windows of 1, 2, 4, ... elements that start at each one, then two of
    // them that cover the whole window.
    const size_t window = 2 * static_cast<size_t>(reach) + 1;
    size_t width = 1;
    for (; 2 * width <= window; width *= 2) {
        const size_t shift = width * stride;
        const size_t inside = size > shift ? size - shift : 0;
        for (size_t i = 0; i < inside; ++i) {
            data[i] &= data[i + shift];
        }
        std::fill(data + inside, data + size, 0);
    }
    // data[i] covers [i, i + width): the window of i is [i - reach, i + reach].
    static thread_local std::vector<uint64_t> starts;
    starts.assign(data, data + size);
    const size_t back = static_cast<size_t>(reach) * stride;
    const size_t ahead = (static_cast<size_t>(reach) + 1 - std::min(width, static_cast<size_t>(reach) + 1)) * stride;
    const size_t behind = (width > static_cast<size_t>(reach) + 1 ? width - static_cast<size_t>(reach) - 1 : 0) * stride;
    std::fill(data, data + std::min(back, size), 0);
    for (size_t i = back; i < size; ++i) {
        const size_t second = i + ahead - behind;
        data[i] = second < size ? starts[i - back] & starts[second] : 0;
    }
}

/// The same along the bits of every column.
void erodeColumns(std::vector<uint64_t>& bits, size_t stride, int reach) {
    std::vector<uint64_t> column(stride);
    for (size_t c = 0; c < bits.size(); c += stride) {
        std::copy_n(&bits[c], stride, column.begin());
        for (int r = 1; r <= reach; ++r) {
            for (size_t w = 0; w < stride; ++w) {
                const uint64_t up = (column[w] << r) | (w > 0 ? column[w - 1] >> (64 - r) : 0);
                const uint64_t down = (column[w] >> r) | (w + 1 < stride ? column[w + 1] << (64 - r) : 0);
                bits[c + w] &= up & down;
            }
        }
    }
}

}  // namespace

bool HelixFreeMask::build(const HelixMapView& map, const HelixOccupancy& occupancy,
                          size_t max_words) {
    clear();
    const float threshold = occupancy.config().occupied_threshold;
    std::vector<HelixVoxelKey> free_keys;
    free_keys.reserve(occupancy.size());
    int lo[3], hi[3];
    std::fill(lo, lo + 3, std::numeric_limits<int>::max());
    std::fill(hi, hi + 3, std::numeric_limits<int>::min());
    occupancy.forEachVoxel([&](const HelixVoxelKey& key, float value) {
        if (value > threshold) {
            return;  // OCCUPIED
        }
        const int k[3] = {key.x, key.y, key.z};
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], k[a]);
            hi[a] = std::max(hi[a], k[a]);
        }
        free_keys.push_back(key);
    });
    if (free_keys.empty()) {
        return false;
    }

    // Per axis the map voxels [first, last] whose centre lies in free-space
    // voxel lo + i, with the arithmetic of the look-up they stand for.
    const double fine = map.resolution();
    const double coarse = occupancy.resolution();
    const auto coarseOf = [&](int k) {
        HelixVoxelKey key;
        key.x = k;
        return helixVoxelKeyOf(helixVoxelCenter(key, fine), coarse).x;
    };
    std::vector<std::pair<int, int>> range[3];
    size_t words = 1;
    for (int a = 0; a < 3; ++a) {
        int first = static_cast<int>(std::floor(lo[a] * coarse / fine)) - 2;
        while (coarseOf(first) < lo[a]) {
            ++first;
        }
        range[a].assign(static_cast<size_t>(hi[a] - lo[a]) + 1, std::make_pair(1, 0));  // empty
        int last = first - 1;
        for (int k = first; coarseOf(k) <= hi[a]; ++k) {
            auto& r = range[a][static_cast<size_t>(coarseOf(k) - lo[a])];
            r = (r.first > r.second) ? std::make_pair(k - first, k - first)
                                     : std::make_pair(r.first, k - first);
            last = k;
        }
        lo_[a] = first;
        size_[a] = static_cast<unsigned>(last - first + 1);
        words *= (a < 2) ? size_[a] : (static_cast<size_t>(size_[a]) + 63) / 64;
        if (words == 0 || words > max_words) {
            clear();
            return false;
        }
    }
    stride_ = (static_cast<size_t>(size_[2]) + 63) / 64;
    std::vector<uint64_t> bits(words, 0);
    for (const HelixVoxelKey& key : free_keys) {
        const auto& rx = range[0][static_cast<size_t>(key.x - lo[0])];
        const auto& ry = range[1][static_cast<size_t>(key.y - lo[1])];
        const auto& rz = range[2][static_cast<size_t>(key.z - lo[2])];
        for (int x = rx.first; x <= rx.second; ++x) {
            for (int y = ry.first; y <= ry.second; ++y) {
                uint64_t* column = &bits[(static_cast<size_t>(x) * size_[1] +
                                          static_cast<size_t>(y)) * stride_];
                for (int z = rz.first; z <= rz.second; ++z) {
                    column[z >> 6] |= static_cast<uint64_t>(1) << (z & 63);
                }
            }
        }
    }
    for (const auto& entry : map.cells()) {
        const unsigned x = static_cast<unsigned>(entry.first.x) - static_cast<unsigned>(lo_[0]);
        const unsigned y = static_cast<unsigned>(entry.first.y) - static_cast<unsigned>(lo_[1]);
        const unsigned z = static_cast<unsigned>(entry.first.z) - static_cast<unsigned>(lo_[2]);
        if (x < size_[0] && y < size_[1] && z < size_[2]) {
            bits[(static_cast<size_t>(x) * size_[1] + y) * stride_ + (z >> 6)] &=
                ~(static_cast<uint64_t>(1) << (z & 63u));
        }
    }
    words_.resize(kLevels * words);
    const size_t line = size_[1] * stride_;
    for (size_t level = 0; level < kLevels; ++level) {
        if (level > 0) {
            // The box around a voxel grows by this much on every side.
            const int more = level == 1 ? 3 : (level == 2 ? 5 : 8);
            erodeColumns(bits, stride_, more);
            for (size_t x = 0; x < size_[0]; ++x) {
                erode(bits.data() + x * line, line, stride_, more);
            }
            erode(bits.data(), words, line, more);
        }
        for (size_t i = 0; i < words; ++i) {
            words_[kLevels * i + level] = bits[i];
        }
    }
    // With coarse = 2^m fine the two divisions of a coordinate differ by an
    // exact power of two, so their floors agree for every point.
    const double ratio = coarse / fine;
    int exponent = 0;
    holds_for_points_ = std::frexp(ratio, &exponent) == 0.5 && exponent >= 1 &&
                        fine * ratio == coarse;
    return true;
}

// =============================================================================
// HelixUtility — construction
// =============================================================================

HelixUtility::HelixUtility()
    : config_() {
    ray_directions_ = frustumRays(config_.sensor);
}

HelixUtility::HelixUtility(const HelixUtilityConfig& config)
    : config_(sanitized(config)) {
    ray_directions_ = frustumRays(config_.sensor);
}

void HelixUtility::setConfig(const HelixUtilityConfig& config) {
    config_ = sanitized(config);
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

    // Half extents of the image-plane rectangle at depth 1 (pinhole model).
    // The FOV is kept inside (0, pi) so the tangent stays finite.
    constexpr double kMinFov = 1e-3;
    constexpr double kMaxFov = M_PI - 1e-3;
    const double half_w = std::tan(0.5 * std::clamp(sensor.fov_h, kMinFov, kMaxFov));
    const double half_h = std::tan(0.5 * std::clamp(sensor.fov_v, kMinFov, kMaxFov));

    // Golden-ratio (Fibonacci) lattice on the unit square:
    //   (u_i, w_i) = (frac(i / phi), (i + 0.5) / N),  phi = (1 + sqrt(5)) / 2,
    // mapped onto the image plane. Boresight +X, +Y left, +Z up.
    constexpr double kInvGoldenRatio = 0.6180339887498949;  // 1 / phi

    for (int i = 0; i < num_rays; ++i) {
        const double u = fract(static_cast<double>(i) * kInvGoldenRatio);
        const double w = (static_cast<double>(i) + 0.5) / static_cast<double>(num_rays);
        const Eigen::Vector3d on_plane(1.0,
                                       (2.0 * u - 1.0) * half_w,
                                       (2.0 * w - 1.0) * half_h);
        directions.push_back(on_plane.normalized());
    }

    return directions;
}

Eigen::Isometry3d HelixUtility::sensorPose(const HelixSensorModel& sensor,
                                           const Eigen::Isometry3d& viewpoint) {
    Eigen::Isometry3d pose = viewpoint;
    pose.translate(sensor.mount_offset);
    pose.rotate(Eigen::AngleAxisd(sensor.mount_pitch_down, Eigen::Vector3d::UnitY()));
    return pose;
}

HelixUtility::RayStats HelixUtility::castRays(const HelixMapView& map,
                                              const Eigen::Isometry3d& viewpoint,
                                              const HelixOccupancy* occupancy,
                                              const HelixFreeMask* free_mask) const {
    RayStats stats;
    if (occupancy == nullptr || (free_mask != nullptr && free_mask->empty())) {
        free_mask = nullptr;
    }
    stats.num_rays = static_cast<int>(ray_directions_.size());
    stats.hits.reserve(ray_directions_.size());

    const double resolution = map.resolution();
    const double range = std::max(config_.sensor.range, 0.0);
    const Eigen::Isometry3d sensor = sensorPose(config_.sensor, viewpoint);
    const Eigen::Vector3d origin = sensor.translation();
    const Eigen::Matrix3d rotation = sensor.rotation();

    enum class End { NONE, HIT, UNKNOWN, BLOCKED };

    for (const auto& sensor_dir : ray_directions_) {
        const Eigen::Vector3d endpoint = origin + range * (rotation * sensor_dir);

        End end = End::NONE;

        // Every stored voxel is a physical surface, so the first observed one
        // ends the ray.
        const auto look = [&](const HelixMapView::Key& key) {
            const HelixCell* cell = map.at(key);
            if (cell != nullptr) {
                RayHit hit;
                hit.key = key;
                hit.cell = *cell;
                hit.view_bin = helixViewBin(origin, map.centerOf(key));
                stats.hits.push_back(hit);
                end = End::HIT;
                return false;
            }
            if (occupancy != nullptr) {
                const HelixOccState state = occupancy->state(map.centerOf(key));
                if (state == HelixOccState::UNKNOWN) {
                    stats.unknown_keys.push_back(key);
                    end = End::UNKNOWN;
                    return false;
                }
                if (state == HelixOccState::OCCUPIED) {
                    end = End::BLOCKED;
                    return false;
                }
            }
            return true;
        };
        // Exact traversal of every map voxel the ray crosses but the one of the
        // sensor, which it does not see. The mask leaves out those without a
        // cell that are known to be free, where the ray walks on.
        if (free_mask != nullptr) {
            free_mask->walk(origin, endpoint, resolution, look);
        } else {
            bool own_voxel = true;
            helixTraverseVoxels(origin, endpoint, resolution, [&](const HelixMapView::Key& key, double) {
                if (own_voxel) {
                    own_voxel = false;
                    return true;
                }
                return look(key);
            });
        }

        switch (end) {
            case End::HIT:
                break;
            case End::UNKNOWN:
                ++stats.num_unknown;
                break;
            case End::BLOCKED:
                ++stats.num_blocked;
                break;
            case End::NONE:
                // Reached max range. Known-free all the way with a free-space
                // layer; without one, unobserved space is unknown space.
                if (occupancy != nullptr) {
                    ++stats.num_free;
                } else {
                    ++stats.num_unknown;
                }
                break;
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
        vacuity_sum += static_cast<double>(hit.cell.vacuity) * hitWeight(hit);
    }
    if (config_.ig_counts_unknown) {
        // Unobserved space has vacuity 1 by definition.
        vacuity_sum += static_cast<double>(rays.num_unknown);
    }

    return vacuity_sum / static_cast<double>(rays.num_rays);
}

double HelixUtility::hitWeight(const RayHit& hit) const {
    if (!config_.view_aware || hit.cell.view_mask == 0u || hit.view_bin < 0 ||
        hit.view_bin >= kHelixNumViewBins) {
        return repeatDiscount(hit.cell);
    }
    if ((hit.cell.view_mask >> hit.view_bin) & 1u) {
        return repeatDiscount(hit.cell);  // seen from this side before
    }
    if (!(config_.view_decay < 1.0)) {
        return 1.0;
    }
    return std::pow(config_.view_decay,
                    static_cast<double>(helixViewCount(hit.cell.view_mask)));
}

double HelixUtility::informationGain(const RayStats& rays,
                                     const HelixMapView& map,
                                     const HelixUnknownMemory* unknown_memory,
                                     double* unknown_part,
                                     const HelixSearchPrior* search_prior) const {
    if (unknown_part != nullptr) {
        *unknown_part = 0.0;
    }
    if (rays.num_rays <= 0) {
        return 0.0;
    }
    double hit_sum = 0.0;
    for (const auto& hit : rays.hits) {
        hit_sum += static_cast<double>(hit.cell.vacuity) * hitWeight(hit);
    }
    double unknown_sum = 0.0;
    if (config_.ig_counts_unknown) {
        const bool memory = unknown_memory != nullptr && unknown_memory->enabled();
        const bool prior = search_prior != nullptr && search_prior->enabled();
        const bool keyed = (memory || prior) &&
                           static_cast<int>(rays.unknown_keys.size()) == rays.num_unknown;
        if (keyed) {
            for (const auto& key : rays.unknown_keys) {
                const Eigen::Vector3d centre = map.centerOf(key);
                unknown_sum += (memory ? unknown_memory->weight(centre) : 1.0) *
                               (prior ? search_prior->weight(centre) : 1.0);
            }
        } else {
            unknown_sum = static_cast<double>(rays.num_unknown);
        }
    }
    const double n = static_cast<double>(rays.num_rays);
    if (unknown_part != nullptr) {
        *unknown_part = unknown_sum / n;
    }
    return (hit_sum + unknown_sum) / n;
}

double HelixUtility::informationGain(const std::vector<RayStats>& frames,
                                     const HelixMapView& map,
                                     const HelixUnknownMemory* unknown_memory,
                                     double* unknown_part,
                                     std::vector<Eigen::Vector3d>* unknown_points,
                                     const HelixSearchPrior* search_prior) const {
    if (unknown_part != nullptr) {
        *unknown_part = 0.0;
    }
    if (unknown_points != nullptr) {
        unknown_points->clear();
    }
    if (frames.empty() || frames.back().num_rays <= 0) {
        return 0.0;
    }
    const double cell = config_.union_cell;
    // Ordered maps: the sums below must not depend on a hash order.
    std::map<HelixVoxelKey, double> best_hit;   // cube -> best kappa x weight
    std::set<HelixVoxelKey> unknown_cubes;
    for (const RayStats& rays : frames) {
        for (const auto& hit : rays.hits) {
            const double value = static_cast<double>(hit.cell.vacuity) * hitWeight(hit);
            const HelixVoxelKey cube = helixVoxelKeyOf(map.centerOf(hit.key), cell);
            auto it = best_hit.find(cube);
            if (it == best_hit.end()) {
                best_hit.emplace(cube, value);
            } else if (value > it->second) {
                it->second = value;
            }
        }
        for (const auto& key : rays.unknown_keys) {
            unknown_cubes.insert(helixVoxelKeyOf(map.centerOf(key), cell));
        }
    }
    double hit_sum = 0.0;
    for (const auto& entry : best_hit) {
        hit_sum += entry.second;
    }
    double unknown_sum = 0.0;
    if (config_.ig_counts_unknown) {
        for (const HelixVoxelKey& cube : unknown_cubes) {
            const Eigen::Vector3d centre = helixVoxelCenter(cube, cell);
            unknown_sum += ((unknown_memory != nullptr) ? unknown_memory->weight(centre) : 1.0) *
                           ((search_prior != nullptr) ? search_prior->weight(centre) : 1.0);
            if (unknown_points != nullptr) {
                unknown_points->push_back(centre);
            }
        }
        // Rays that are unknown without a voxel (no free-space layer).
        const RayStats& last = frames.back();
        const int unkeyed = last.num_unknown - static_cast<int>(last.unknown_keys.size());
        if (unkeyed > 0) {
            unknown_sum += static_cast<double>(unkeyed);
        }
    }
    const double n = static_cast<double>(frames.back().num_rays);
    if (unknown_part != nullptr) {
        *unknown_part = unknown_sum / n;
    }
    return (hit_sum + unknown_sum) / n;
}

// =============================================================================
// Search-and-rescue prior
// =============================================================================

void HelixSearchPrior::configure(const Config& config) {
    config_ = config;
    if (!(config_.cell > 0.0) || !std::isfinite(config_.cell)) {
        config_.cell = 0.1;
    }
    if (!(config_.radius >= 0.0) || !std::isfinite(config_.radius)) {
        config_.radius = 0.0;
    }
    config_.beta_low = (config_.beta_low > 0.0 && std::isfinite(config_.beta_low)) ? config_.beta_low : 0.0;
    config_.beta_hide =
        (config_.beta_hide > 0.0 && std::isfinite(config_.beta_hide)) ? config_.beta_hide : 0.0;
    std::sort(config_.classes.begin(), config_.classes.end());
    config_.classes.erase(std::unique(config_.classes.begin(), config_.classes.end()),
                          config_.classes.end());
    hide_.clear();
}

std::vector<HelixSearchPrior::Cell> HelixSearchPrior::build(const HelixMapView& map) {
    std::vector<Cell> changed;
    std::unordered_set<Cell, CellHash> grown;
    if (usesMap()) {
        // 2D cells of the furniture cells of the map ...
        std::unordered_set<Cell, CellHash> base;
        for (const auto& entry : map.cells()) {
            const HelixCell& c = entry.second;
            if (c.pred_class < 0 || !(c.confidence >= config_.min_confidence) ||
                !std::binary_search(config_.classes.begin(), config_.classes.end(),
                                    static_cast<int>(c.pred_class))) {
                continue;
            }
            base.insert(cellOf(map.centerOf(entry.first)));
        }
        // ... grown by the radius (cells whose centres lie within it).
        const int r = static_cast<int>(std::ceil(config_.radius / config_.cell));
        std::vector<Cell> disk;
        for (int dx = -r; dx <= r; ++dx) {
            for (int dy = -r; dy <= r; ++dy) {
                if (std::hypot(static_cast<double>(dx), static_cast<double>(dy)) * config_.cell <=
                    config_.radius + 1e-9) {
                    disk.emplace_back(dx, dy);
                }
            }
        }
        grown.reserve(base.size() * disk.size() / 2 + 16);
        for (const Cell& b : base) {
            for (const Cell& d : disk) {
                grown.emplace(b.first + d.first, b.second + d.second);
            }
        }
    }
    for (const Cell& c : grown) {
        if (hide_.count(c) == 0) {
            changed.push_back(c);
        }
    }
    for (const Cell& c : hide_) {
        if (grown.count(c) == 0) {
            changed.push_back(c);
        }
    }
    std::sort(changed.begin(), changed.end());
    hide_.swap(grown);
    return changed;
}

std::vector<Eigen::Isometry3d> HelixUtility::pathFrames(const Eigen::Isometry3d& robot_pose,
                                                        const Eigen::Isometry3d& viewpoint) const {
    std::vector<Eigen::Isometry3d> frames;
    const double spacing = config_.path_frame_spacing;
    const Eigen::Vector3d a = robot_pose.translation();
    const Eigen::Vector3d b = viewpoint.translation();
    const double length = (b - a).norm();
    const double period = config_.path_frame_period;
    if (period > 0.0) {
        // Fixed rate in time: the pose moves evenly over the motion time.
        const double duration = motionTime(viewpoint, robot_pose);
        const double yaw_a = yawOf(robot_pose);
        const double dyaw = wrapAngle(yawOf(viewpoint) - yaw_a);
        if (std::isfinite(duration) && std::isfinite(length)) {
            for (int k = 1; k * period < duration - 1e-9; ++k) {
                const double share = (k * period) / duration;
                Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
                pose.translation() = a + share * (b - a);
                pose.linear() = Eigen::AngleAxisd(yaw_a + share * dyaw, Eigen::Vector3d::UnitZ())
                                    .toRotationMatrix();
                frames.push_back(pose);
            }
        }
    } else if (spacing > 0.0 && std::isfinite(length) && length > spacing) {
        const double yaw_a = yawOf(robot_pose);
        const double dyaw = wrapAngle(yawOf(viewpoint) - yaw_a);
        for (int k = 1; k * spacing < length - 1e-9; ++k) {
            const double share = (k * spacing) / length;
            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.translation() = a + share * (b - a);
            pose.linear() =
                Eigen::AngleAxisd(yaw_a + share * dyaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            frames.push_back(pose);
        }
    }
    frames.push_back(viewpoint);
    return frames;
}

double HelixUtility::motionTime(const Eigen::Isometry3d& viewpoint,
                                const Eigen::Isometry3d& robot_pose) const {
    const double distance = (viewpoint.translation() - robot_pose.translation()).norm();
    const double dyaw = std::fabs(wrapAngle(yawOf(viewpoint) - yawOf(robot_pose)));
    double t = config_.clock_overhead;
    if (config_.clock_speed > 0.0) {
        t += distance / config_.clock_speed;
    }
    if (config_.clock_yaw_rate > 0.0) {
        t += dyaw / config_.clock_yaw_rate;
    }
    return t;
}

double HelixUtility::semanticNovelty(const RayStats& rays, const HelixMapView& map) const {
    if (rays.num_rays <= 0) {
        return 0.0;
    }

    double novelty_sum = static_cast<double>(rays.num_unknown);
    for (const auto& hit : rays.hits) {
        const int cls = static_cast<int>(hit.cell.pred_class);
        // An unclassified hit is maximally novel.
        const double novelty = (cls < 0) ? 1.0 : 1.0 - map.classFrequency(cls);
        novelty_sum += repeatDiscount(hit.cell) * novelty;
    }

    return clamp01(novelty_sum / static_cast<double>(rays.num_rays));
}

double HelixUtility::semanticNovelty(int num_rays, int num_unknown,
                                     const std::vector<HelixNoveltyHit>& hits,
                                     const std::vector<double>& repeat_discount,
                                     const std::array<double, 256>& novelty) const {
    // The loop of semanticNovelty() above, term for term: the tables hold the
    // values repeatDiscount() and 1 - classFrequency() give.
    if (num_rays <= 0) {
        return 0.0;
    }
    double novelty_sum = static_cast<double>(num_unknown);
    for (const HelixNoveltyHit& hit : hits) {
        novelty_sum += repeat_discount[hit.num_obs] *
                       novelty[static_cast<size_t>(static_cast<int>(hit.pred_class) + 128)];
    }
    return clamp01(novelty_sum / static_cast<double>(num_rays));
}

std::vector<double> HelixUtility::repeatDiscountTable() const {
    std::vector<double> table(65536);
    for (size_t n = 0; n < table.size(); ++n) {
        HelixCell cell;
        cell.num_obs = static_cast<uint16_t>(n);
        table[n] = repeatDiscount(cell);
    }
    return table;
}

std::array<double, 256> HelixUtility::noveltyTable(const HelixMapView& map) {
    std::array<double, 256> table;
    for (int cls = -128; cls < 128; ++cls) {
        // An unclassified hit is maximally novel (as in semanticNovelty()).
        table[static_cast<size_t>(cls + 128)] = (cls < 0) ? 1.0 : 1.0 - map.classFrequency(cls);
    }
    return table;
}

double HelixUtility::taskRelevance(const RayStats& rays) const {
    if (rays.hits.empty()) {
        return 0.0;
    }

    double relevance_sum = 0.0;
    for (const auto& hit : rays.hits) {
        const double residual = 0.5 * (static_cast<double>(hit.cell.vacuity) +
                                       (1.0 - static_cast<double>(hit.cell.confidence)));
        relevance_sum += relevanceOf(static_cast<int>(hit.cell.pred_class)) * residual *
                         repeatDiscount(hit.cell);
    }

    return clamp01(relevance_sum / static_cast<double>(rays.hits.size()));
}

double HelixUtility::uncertaintyReduction(const RayStats& rays,
                                          const HelixMapView& map) const {
    return uncertaintyReductionFrom(removableVacuity(rays), map);
}

double HelixUtility::removableVacuity(const RayStats& rays) const {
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
    return removable_vacuity;
}

double HelixUtility::uncertaintyReductionFrom(double removable_vacuity,
                                              const HelixMapView& map) const {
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
                               const Eigen::Vector3d& position,
                               const HelixOccupancy* occupancy,
                               const HelixFreeMask* free_mask) const {
    if (free_mask != nullptr && occupancy != nullptr && free_mask->holdsForPoints() &&
        free_mask->free(map.keyOf(position))) {
        return 0.0;  // no cell, known free
    }
    // An HESFM cell always takes precedence over the free-space layer.
    const HelixCell* cell = map.at(position);
    if (cell != nullptr) {
        if (cell->nav_cost < 0) {
            return config_.unknown_risk;
        }
        return static_cast<double>(std::min<int>(cell->nav_cost, 100)) / 100.0;
    }
    if (occupancy != nullptr) {
        switch (occupancy->state(position)) {
            case HelixOccState::FREE:
                return 0.0;
            case HelixOccState::OCCUPIED:
                return 1.0;
            case HelixOccState::UNKNOWN:
                break;
        }
    }
    return config_.unknown_risk;
}

bool HelixUtility::viewpointValid(const HelixMapView& map,
                                  const HelixOccupancy* occupancy,
                                  const Eigen::Vector3d& position,
                                  const HelixFreeMask* free_mask) const {
    if (!position.allFinite()) {
        return false;
    }
    const double radius = std::max(config_.robot_radius, 0.0);
    const double radius_sq = radius * radius;
    const Eigen::Vector3d reach(radius, radius, radius);

    // 1. Stored HESFM cells whose voxel intersects the body ball.
    {
        const double resolution = map.resolution();
        const HelixMapView::Key lo = map.keyOf(position - reach);
        const HelixMapView::Key hi = map.keyOf(position + reach);
        HelixMapView::Key key;
        for (key.x = lo.x; key.x <= hi.x; ++key.x) {
            for (key.y = lo.y; key.y <= hi.y; ++key.y) {
                for (key.z = lo.z; key.z <= hi.z; ++key.z) {
                    if (free_mask != nullptr && free_mask->free(key)) {
                        continue;  // no cell
                    }
                    const HelixCell* cell = map.at(key);
                    if (cell == nullptr) {
                        continue;
                    }
                    if (config_.body_collision == HelixBodyCollision::LETHAL_ONLY &&
                        cell->nav_cost < config_.lethal_cost) {
                        continue;
                    }
                    if (squaredDistanceToVoxel(position, key, resolution) <= radius_sq) {
                        return false;
                    }
                }
            }
        }
    }

    if (occupancy == nullptr) {
        return true;
    }

    // 2. The viewpoint voxel must be known free (or unknown, if allowed).
    const HelixOccState here = occupancy->state(position);
    if (here == HelixOccState::OCCUPIED) {
        return false;
    }
    if (here == HelixOccState::UNKNOWN && !config_.allow_unknown_viewpoint) {
        return false;
    }

    // 3. No OCCUPIED voxel may intersect the body ball.
    const double resolution = occupancy->resolution();
    const HelixOccupancy::Key lo = occupancy->keyOf(position - reach);
    const HelixOccupancy::Key hi = occupancy->keyOf(position + reach);
    HelixOccupancy::Key key;
    for (key.x = lo.x; key.x <= hi.x; ++key.x) {
        for (key.y = lo.y; key.y <= hi.y; ++key.y) {
            for (key.z = lo.z; key.z <= hi.z; ++key.z) {
                if (occupancy->isOccupied(key) &&
                    squaredDistanceToVoxel(position, key, resolution) <= radius_sq) {
                    return false;
                }
            }
        }
    }
    return true;
}

double HelixUtility::collisionRisk(const HelixMapView& map,
                                   const Eigen::Vector3d& viewpoint_position,
                                   const Eigen::Vector3d& robot_position,
                                   const HelixOccupancy* occupancy,
                                   const HelixFreeMask* free_mask) const {
    const double rho_max = clearanceRisk(map, viewpoint_position, occupancy, free_mask);
    const double rho_path =
        approachRisk(map, viewpoint_position, robot_position, occupancy, free_mask);
    return combineRisk(rho_max, rho_path);
}

double HelixUtility::combineRisk(double clearance_risk, double approach_risk) {
    return clamp01(0.7 * clearance_risk + 0.3 * approach_risk);
}

double HelixUtility::clearanceRisk(const HelixMapView& map,
                                   const Eigen::Vector3d& viewpoint_position,
                                   const HelixOccupancy* occupancy,
                                   const HelixFreeMask* free_mask) const {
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
                rho_max = std::max(
                    rho_max,
                    pointRisk(map, viewpoint_position + offset, occupancy, free_mask));
            }
        }
    }
    return rho_max;
}

double HelixUtility::approachRisk(const HelixMapView& map,
                                  const Eigen::Vector3d& viewpoint_position,
                                  const Eigen::Vector3d& robot_position,
                                  const HelixOccupancy* occupancy,
                                  const HelixFreeMask* free_mask) const {
    // Mean risk along the straight approach segment, skipping the 10% of the
    // segment adjacent to each endpoint.
    constexpr int kPathSamples = 20;
    double rho_path_sum = 0.0;
    for (int i = 0; i < kPathSamples; ++i) {
        const double s = 0.1 + 0.8 * (static_cast<double>(i) + 0.5) /
                                   static_cast<double>(kPathSamples);
        const Eigen::Vector3d sample =
            robot_position + s * (viewpoint_position - robot_position);
        rho_path_sum += pointRisk(map, sample, occupancy, free_mask);
    }
    return rho_path_sum / static_cast<double>(kPathSamples);
}

double HelixUtility::costmap3D(const HelixMapView& map,
                               const Eigen::Vector3d& viewpoint_position,
                               const HelixOccupancy* occupancy,
                               const HelixFreeMask* free_mask) const {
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
                rho_sum += pointRisk(map, viewpoint_position + offset, occupancy, free_mask);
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
                                  const Eigen::Isometry3d& robot_pose,
                                  const HelixOccupancy* occupancy) const {
    return evaluate(map, viewpoint, robot_pose, occupancy, HelixEvalOptions());
}

HelixTerms HelixUtility::evaluate(const HelixMapView& map,
                                  const Eigen::Isometry3d& viewpoint,
                                  const Eigen::Isometry3d& robot_pose,
                                  const HelixOccupancy* occupancy,
                                  const HelixEvalOptions& options) const {
    HelixTerms terms;

    // Single ray-cast pass shared by the four gain terms.
    const HelixFreeMask* mask = options.free_mask;
    const RayStats rays = castRays(map, viewpoint, occupancy, mask);

    const bool with_path = options.path_frames &&
                           (config_.path_frame_spacing > 0.0 || config_.path_frame_period > 0.0);
    if (with_path) {
        // IG over the frames of the move; the last frame is the viewpoint.
        const std::vector<Eigen::Isometry3d> poses = pathFrames(robot_pose, viewpoint);
        std::vector<RayStats> frames;
        frames.reserve(poses.size());
        for (size_t i = 0; i + 1 < poses.size(); ++i) {
            frames.push_back(castRays(map, poses[i], occupancy, mask));
        }
        frames.push_back(rays);
        terms.frames = static_cast<int>(frames.size());
        terms.ig = informationGain(frames, map, options.unknown_memory, &terms.ig_unknown, nullptr,
                                   options.search_prior);
    } else if (options.unknown_memory != nullptr || options.search_prior != nullptr) {
        terms.ig = informationGain(rays, map, options.unknown_memory, &terms.ig_unknown,
                                   options.search_prior);
    } else {
        terms.ig = informationGain(rays);
        if (config_.ig_counts_unknown && rays.num_rays > 0) {
            terms.ig_unknown =
                static_cast<double>(rays.num_unknown) / static_cast<double>(rays.num_rays);
        }
    }
    terms.sn = semanticNovelty(rays, map);
    terms.tr = taskRelevance(rays);
    terms.ur = uncertaintyReduction(rays, map);
    terms.mc = motionCost(viewpoint, robot_pose);
    if (options.have_point_costs) {
        terms.risk = options.risk;
        terms.c3d = options.c3d;
    } else {
        terms.risk = collisionRisk(map, viewpoint.translation(), robot_pose.translation(),
                                   occupancy, mask);
        terms.c3d = costmap3D(map, viewpoint.translation(), occupancy, mask);
    }
    terms.time = motionTime(viewpoint, robot_pose);
    terms.total = weightedTotal(terms);

    return terms;
}

HelixTerms HelixUtility::evaluateWithFrames(const HelixMapView& map,
                                            const Eigen::Isometry3d& viewpoint,
                                            const Eigen::Isometry3d& robot_pose,
                                            const HelixOccupancy* occupancy,
                                            const HelixEvalOptions& options,
                                            const std::vector<RayStats>& frames) const {
    // The path branch of evaluate() with its ray casts done by the caller;
    // the last frame is the viewpoint's.
    HelixTerms terms;
    if (frames.empty()) {
        return terms;
    }
    const RayStats& rays = frames.back();
    terms.frames = static_cast<int>(frames.size());
    terms.ig = informationGain(frames, map, options.unknown_memory, &terms.ig_unknown, nullptr,
                               options.search_prior);
    terms.sn = semanticNovelty(rays, map);
    terms.tr = taskRelevance(rays);
    terms.ur = uncertaintyReduction(rays, map);
    terms.mc = motionCost(viewpoint, robot_pose);
    if (options.have_point_costs) {
        terms.risk = options.risk;
        terms.c3d = options.c3d;
    } else {
        terms.risk = collisionRisk(map, viewpoint.translation(), robot_pose.translation(),
                                   occupancy, options.free_mask);
        terms.c3d = costmap3D(map, viewpoint.translation(), occupancy, options.free_mask);
    }
    terms.time = motionTime(viewpoint, robot_pose);
    terms.total = weightedTotal(terms);
    return terms;
}

double HelixUtility::weightedTotal(const HelixTerms& terms) const {
    const HelixWeights& w = config_.weights;
    return w.w_ig * terms.ig +
           w.w_sn * terms.sn +
           w.w_tr * terms.tr +
           w.w_ur * terms.ur -
           w.w_mc * terms.mc -
           w.w_risk * terms.risk -
           w.w_3d * terms.c3d;
}

double HelixUtility::relevanceOf(int cls) const {
    if (cls >= 0 && cls < static_cast<int>(config_.task_relevance.size())) {
        return config_.task_relevance[cls];
    }
    return 0.5;
}

}  // namespace hesfm
