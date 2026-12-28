/**
 * @file helix_occupancy.h
 * @brief Ray-carved free-space layer for the HELIX planner.
 *
 * HESFM stores observed surfaces only. A planner for a flying camera also
 * needs to know which air is known to be free and which space has never
 * been seen. HelixOccupancy is a sparse log-odds voxel grid filled by
 * ray-carving depth scans:
 *
 *   - a voxel that no ray ever touched is UNKNOWN;
 *   - a touched voxel is OCCUPIED when its log-odds is above a threshold,
 *     else FREE.
 *
 * The grid is axis aligned with its origin at 0: voxel (i, j, k) covers
 * [i r, (i+1) r) x [j r, (j+1) r) x [k r, (k+1) r) for resolution r. This is
 * the same keying as HelixMapView, so the two grids line up whenever one
 * resolution is an integer multiple of the other.
 *
 * The exact voxel traversal (Amanatides-Woo 3D DDA) is exposed as the free
 * function helixTraverseVoxels() so that other code (HelixUtility::castRays)
 * can run it on its own grid.
 *
 * Eigen only, no ROS.
 */

#ifndef HESFM_HELIX_OCCUPANCY_H
#define HESFM_HELIX_OCCUPANCY_H

#include "hesfm/helix_voxel_blocks.h"

#include <Eigen/Core>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <vector>

namespace hesfm {

// =============================================================================
// Voxel keys, see helix_voxel_blocks.h
// =============================================================================

/// Key of the voxel containing @p position on a grid with origin 0.
inline HelixVoxelKey helixVoxelKeyOf(const Eigen::Vector3d& position,
                                     double resolution) {
    HelixVoxelKey key;
    key.x = static_cast<int>(std::floor(position.x() / resolution));
    key.y = static_cast<int>(std::floor(position.y() / resolution));
    key.z = static_cast<int>(std::floor(position.z() / resolution));
    return key;
}

/// Centre of voxel @p key on a grid with origin 0.
inline Eigen::Vector3d helixVoxelCenter(const HelixVoxelKey& key,
                                        double resolution) {
    return Eigen::Vector3d((key.x + 0.5) * resolution,
                           (key.y + 0.5) * resolution,
                           (key.z + 0.5) * resolution);
}

// =============================================================================
// Exact voxel traversal (3D DDA)
// =============================================================================

/**
 * @brief Visit, in order, every voxel crossed by the segment
 *        origin -> endpoint on a grid of the given resolution (origin 0).
 *
 * Amanatides-Woo traversal. The first voxel visited is the one containing
 * @p origin, the last one contains @p endpoint, and consecutive voxels share
 * a face. A zero-length segment visits exactly one voxel. The walk is driven
 * by the integer end key, so it always ends after exactly
 * |dx| + |dy| + |dz| steps, whatever the floating-point rounding.
 *
 * @param visit callable `bool(const HelixVoxelKey& key, double t_enter)`.
 *              t_enter is the distance [m] from @p origin at which the
 *              segment enters the voxel (0 for the first). Return false to
 *              stop the traversal early.
 *
 * Non-finite input visits nothing.
 */
template <typename Visitor>
void helixTraverseVoxels(const Eigen::Vector3d& origin,
                         const Eigen::Vector3d& endpoint,
                         double resolution,
                         Visitor&& visit) {
    if (!origin.allFinite() || !endpoint.allFinite() || !(resolution > 0.0)) {
        return;
    }

    const HelixVoxelKey start_key = helixVoxelKeyOf(origin, resolution);
    const HelixVoxelKey end_key = helixVoxelKeyOf(endpoint, resolution);
    if (!visit(start_key, 0.0)) {
        return;
    }

    const Eigen::Vector3d delta = endpoint - origin;
    const double length = delta.norm();

    int cur[3] = {start_key.x, start_key.y, start_key.z};
    const int end[3] = {end_key.x, end_key.y, end_key.z};
    int step[3];
    double scale[3];  // distance along the segment per unit of axis travel
    for (int a = 0; a < 3; ++a) {
        step[a] = (end[a] > cur[a]) - (end[a] < cur[a]);
        // The keys differ on this axis only if the coordinates differ, so
        // delta[a] is non-zero whenever step[a] is.
        scale[a] = (step[a] != 0) ? length / delta[a] : 0.0;
    }

    while (cur[0] != end[0] || cur[1] != end[1] || cur[2] != end[2]) {
        // Next boundary crossing among the axes that still have to move.
        int best = -1;
        double best_t = std::numeric_limits<double>::infinity();
        for (int a = 0; a < 3; ++a) {
            if (cur[a] == end[a]) {
                continue;
            }
            const double boundary =
                static_cast<double>(cur[a] + (step[a] > 0 ? 1 : 0)) * resolution;
            double t = (boundary - origin[a]) * scale[a];
            if (!(t > 0.0)) {
                t = 0.0;  // also catches NaN from a denormal delta
            }
            if (best < 0 || t < best_t) {
                best_t = t;
                best = a;
            }
        }
        cur[best] += step[best];

        HelixVoxelKey key;
        key.x = cur[0];
        key.y = cur[1];
        key.z = cur[2];
        const double t_enter = std::min(std::max(best_t, 0.0), length);
        if (!visit(key, t_enter)) {
            return;
        }
    }
}

// =============================================================================
// Occupancy grid
// =============================================================================

enum class HelixOccState : uint8_t {
    UNKNOWN = 0,   ///< never touched by any ray
    FREE = 1,      ///< touched, log-odds <= occupied_threshold
    OCCUPIED = 2,  ///< touched, log-odds > occupied_threshold
};

struct HelixOccupancyConfig {
    double resolution = 0.1;          ///< voxel edge [m]
    float log_odds_hit = 0.85f;       ///< added to the end voxel of a hit ray
    float log_odds_miss = -0.4f;      ///< added to every traversed voxel
    float log_odds_min = -2.0f;       ///< clamp
    float log_odds_max = 3.5f;        ///< clamp
    float occupied_threshold = 0.0f;  ///< OCCUPIED when log-odds > this

    /// integrateScan de-duplicates in a dense buffer over the scan's bounding
    /// box when the box has at most this many voxels, else in a hash map.
    /// Both paths give the same grid. 0 forces the hash-map path.
    size_t max_dense_scan_voxels = static_cast<size_t>(1) << 24;
};

class HelixOccupancy {
public:
    using Key = HelixVoxelKey;
    using KeyHash = HelixVoxelKeyHash;
    using VoxelMap = std::unordered_map<Key, float, KeyHash>;

    /// What ended a castRay().
    enum class RayEnd : uint8_t {
        OCCUPIED = 0,   ///< entered an OCCUPIED voxel
        UNKNOWN = 1,    ///< entered an UNKNOWN voxel
        MAX_RANGE = 2,  ///< reached max range through FREE voxels only
    };
    struct RayResult {
        RayEnd end = RayEnd::MAX_RANGE;
        double distance = 0.0;  ///< [m] from the origin to where the ray ended
        Key key;                ///< voxel that ended the ray (last voxel for MAX_RANGE)
    };

    HelixOccupancy();
    explicit HelixOccupancy(const HelixOccupancyConfig& config);

    const HelixOccupancyConfig& config() const { return config_; }
    double resolution() const { return config_.resolution; }

    /// Forget every voxel.
    void clear();

    /// Number of known (FREE or OCCUPIED) voxels.
    size_t size() const { return known_; }

    // ── integration ─────────────────────────────────────────────────────────

    /**
     * @brief Integrate one ray. Every traversed voxel gets a miss; the voxel
     *        containing @p endpoint gets a hit if @p hit is true, else a miss.
     *
     * No de-duplication across calls: N rays through one voxel give N
     * updates. Use integrateScan() for a whole depth frame.
     */
    void integrateRay(const Eigen::Vector3d& origin,
                      const Eigen::Vector3d& endpoint,
                      bool hit);

    /**
     * @brief Integrate one depth scan taken from @p origin.
     *
     * Each voxel gets at most ONE update per scan, and a hit takes precedence
     * over a miss, so rays grazing a surface cannot erase it.
     *
     * @param hit_points            measured surface points (same frame as origin)
     * @param no_return_directions  directions (need not be unit) of rays that
     *                              returned nothing; carved free out to max_range
     * @param max_range             [m]. Points farther than this are cut at
     *                              max_range and treated as no-return. If
     *                              max_range <= 0, points are never cut and
     *                              no_return_directions are ignored.
     *
     * Non-finite points and zero directions are skipped.
     */
    void integrateScan(const Eigen::Vector3d& origin,
                       const std::vector<Eigen::Vector3d>& hit_points,
                       const std::vector<Eigen::Vector3d>& no_return_directions,
                       double max_range);

    // ── queries ─────────────────────────────────────────────────────────────

    Key keyOf(const Eigen::Vector3d& position) const {
        return helixVoxelKeyOf(position, config_.resolution);
    }
    Eigen::Vector3d centerOf(const Key& key) const {
        return helixVoxelCenter(key, config_.resolution);
    }

    HelixOccState state(const Key& key) const;
    HelixOccState state(const Eigen::Vector3d& position) const {
        return state(keyOf(position));
    }

    bool isFree(const Key& key) const { return state(key) == HelixOccState::FREE; }
    bool isOccupied(const Key& key) const { return state(key) == HelixOccState::OCCUPIED; }
    bool isUnknown(const Key& key) const { return state(key) == HelixOccState::UNKNOWN; }
    bool isFree(const Eigen::Vector3d& p) const { return isFree(keyOf(p)); }
    bool isOccupied(const Eigen::Vector3d& p) const { return isOccupied(keyOf(p)); }
    bool isUnknown(const Eigen::Vector3d& p) const { return isUnknown(keyOf(p)); }

    /// Log-odds of a known voxel, nullptr for an UNKNOWN one.
    const float* find(const Key& key) const {
        const float* value = voxels_.find(key);
        return value == nullptr || std::isnan(*value) ? nullptr : value;
    }
    /// Log-odds of a voxel; 0 for an UNKNOWN voxel (use state() to tell).
    float logOdds(const Key& key) const;

    /**
     * @brief Frontier voxels: FREE voxels whose centre z lies in
     *        [z_min, z_max] and that have at least one UNKNOWN 6-neighbour.
     * @return keys sorted by (x, y, z).
     */
    std::vector<Key> frontierKeys(double z_min, double z_max) const;

    /**
     * @brief FREE voxels whose centre z lies in [z_min, z_max].
     * @return keys sorted by (x, y, z).
     */
    std::vector<Key> freeKeys(double z_min, double z_max) const;

    /// Centres of frontierKeys(), in the same order.
    std::vector<Eigen::Vector3d> frontierVoxels(double z_min, double z_max) const;

    /**
     * @brief Walk a ray through the grid until it enters a voxel that is not
     *        FREE or reaches @p max_range.
     *
     * The voxel containing @p origin is not tested. @p direction need not be
     * unit length. A zero direction or max_range <= 0 returns MAX_RANGE at
     * distance 0.
     */
    RayResult castRay(const Eigen::Vector3d& origin,
                      const Eigen::Vector3d& direction,
                      double max_range) const;

    /// visit(key, log-odds) for every known voxel, in no particular order.
    template <typename Visitor>
    void forEachVoxel(Visitor&& visit) const {
        for (std::size_t b = 0; b < voxels_.corners().size(); ++b) {
            const Key& corner = voxels_.corners()[b];
            const float* value = voxels_.cube(b);
            Key key;
            for (key.x = corner.x; key.x < corner.x + Blocks::kEdge; ++key.x) {
                for (key.y = corner.y; key.y < corner.y + Blocks::kEdge; ++key.y) {
                    for (key.z = corner.z; key.z < corner.z + Blocks::kEdge; ++key.z, ++value) {
                        if (!std::isnan(*value)) {
                            visit(key, *value);
                        }
                    }
                }
            }
        }
    }

    /// A copy of all known voxels and their log-odds, for tests and tools,
    /// valid until the grid changes. Iteration order is unspecified: sort the
    /// keys before letting it reach any output. One thread at a time.
    const VoxelMap& voxels() const;

private:
    using Blocks = HelixVoxelBlocks<float>;

    void applyUpdate(const Key& key, float delta);
    /// The same for the layers whose centre lies in [z_min, z_max].
    template <typename Visitor>
    void forEachInBand(double z_min, double z_max, Visitor&& visit) const {
        for (std::size_t b = 0; b < voxels_.corners().size(); ++b) {
            const Key& corner = voxels_.corners()[b];
            bool in[Blocks::kEdge];
            bool any = false;
            for (int k = 0; k < Blocks::kEdge; ++k) {
                const double z = (corner.z + k + 0.5) * config_.resolution;
                in[k] = !(z < z_min || z > z_max);
                any = any || in[k];
            }
            const float* value = voxels_.cube(b);
            Key key;
            for (key.x = corner.x; any && key.x < corner.x + Blocks::kEdge; ++key.x) {
                for (key.y = corner.y; key.y < corner.y + Blocks::kEdge; ++key.y, value += Blocks::kEdge) {
                    for (int k = 0; k < Blocks::kEdge; ++k) {
                        if (in[k] && !std::isnan(value[k])) {
                            key.z = corner.z + k;
                            visit(key, value[k]);
                        }
                    }
                }
            }
        }
    }

    HelixOccupancyConfig config_;
    Blocks voxels_{std::numeric_limits<float>::quiet_NaN()};  ///< NaN: unknown
    size_t known_ = 0;
    mutable VoxelMap copy_;             ///< for voxels()
    mutable bool copied_ = false;       ///< and nothing has changed since then
    std::vector<uint8_t> scan_buffer_;  ///< reused dense de-duplication buffer
};

}  // namespace hesfm

#endif  // HESFM_HELIX_OCCUPANCY_H
