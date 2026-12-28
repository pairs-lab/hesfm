/**
 * @file helix_utility.h
 * @brief HELIX seven-term viewpoint utility for active semantic SLAM.
 *
 * Implements the HELIX multi-objective utility over candidate viewpoints v:
 *
 *   U(v) =  w_IG  * IG(v)      epistemic (vacuity) gain: seen surfaces + unknown space
 *         + w_SN  * SN(v)      semantic novelty (unknown space + rare classes)
 *         + w_TR  * TR(v)      task relevance of *still-uncertain* regions
 *         + w_UR  * UR(v)      expected reduction of global map vacuity
 *         - w_MC  * MC(v)      motion cost (distance + yaw + altitude)
 *         - w_Risk* Risk(v)    collision risk (clearance + approach path)
 *         - w_3D  * C3D(v)     evidential 3D costmap value at the viewpoint
 *
 * Every term is normalized to [0,1] before weighting, so the weights are
 * commensurable. Gain terms are computed from a single ray-casting pass
 * (Fibonacci-lattice rays inside the pinhole frustum of the depth camera,
 * exact voxel traversal) over a lightweight evidential map view
 * (HelixMapView) that carries, per voxel, the dominant class, confidence,
 * DST vacuity kappa, conflict delta and the evidential navigation cost
 * produced by the HESFM functional layer.
 *
 * The map view treats every stored voxel as a physical surface (HESFM does
 * not carve free space): a ray terminates at the first observed voxel it
 * enters.
 *
 * Two semantics for everything that is not a surface:
 *  - Legacy, surface only (no HelixOccupancy given): a ray that reaches max
 *    range without entering any observed voxel is an "unknown ray", and
 *    every unobserved point has the risk prior rho_u.
 *  - Occupancy aware (a HelixOccupancy free-space layer is given): a ray is
 *    an unknown ray only if it enters space no depth ray ever carved; known
 *    free air has risk 0 and an occupied voxel has risk 1.
 *
 * Repeat discount. The map's vacuity does not fall when the same evidence is
 * fused again, so a surface would promise the same gain however often it was
 * seen. Each cell therefore carries the number n of frames that updated it
 * (HelixCell::num_obs) and counts in IG, SN and TR with the weight
 * rho = gamma_o^n (HelixUtilityConfig::repeat_decay). An unknown ray counts
 * as vacuity 1 in IG (HelixUtilityConfig::ig_counts_unknown): unobserved
 * space is fully ignorant. repeat_decay = 1 and ig_counts_unknown = false
 * give the gains without both rules.
 *
 * Extensions for missions with a time budget (all off by default; with them
 * off every result is what it was):
 *  - View-aware discount (view_aware). A map cell also carries the set of
 *    view bins it was seen from (HelixCell::view_mask; a bin is a 45 deg
 *    sector of the horizontal viewing direction and a range band). A ray
 *    that would look at the cell from a bin it was already seen from keeps
 *    the weight gamma_o^n. From a new bin the weight is gamma_v^m, m = the
 *    number of bins that saw the cell: a look from a new side brings new
 *    evidence, a repeated look does not.
 *  - Frames along the move (path_frame_spacing). A camera also takes frames
 *    on the way to a viewpoint. IG is then taken over the frames of the
 *    straight move (one every path_frame_spacing metres with interpolated
 *    yaw, and the one at the viewpoint). Surface and unknown space are
 *    counted once per cube of edge union_cell, with the best weight any
 *    frame gives it, so a wall seen by five frames is not five walls. This
 *    IG can pass 1.
 *  - Unknown-space memory (HelixUnknownMemory). Unknown space that stays
 *    unknown after the camera looked at it (a hole of the scene, a window)
 *    counts less each time: an unknown ray has the weight gamma_u^a, a = the
 *    number of earlier looks into its region.
 *  - Motion time T(v) = clock_overhead + distance / clock_speed +
 *    |yaw change| / clock_yaw_rate (HelixTerms::time), so that a planner can
 *    rank by gain per second (HelixPlanner, rate_utility).
 */

#ifndef HESFM_HELIX_UTILITY_H
#define HESFM_HELIX_UTILITY_H

#include "hesfm/helix_occupancy.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hesfm {

// =============================================================================
// HelixMapView — lightweight evidential voxel view for planning
// =============================================================================

/// Per-voxel evidential summary consumed by the HELIX planner.
struct HelixCell {
    int8_t pred_class = -1;   ///< dominant semantic class (-1 unknown)
    float  confidence = 0.0f; ///< max class probability [0,1]
    float  vacuity    = 1.0f; ///< DST vacuity kappa(x) [0,1], 1 = ignorant
    float  conflict   = 0.0f; ///< DST conflict delta(x) [0,1]
    int8_t nav_cost   = -1;   ///< evidential nav cost: -1 unknown, 0 free .. 100 lethal
    float  entropy    = 1.0f; ///< normalised Shannon entropy of the class posterior [0,1]
                              ///< (not used by HelixUtility; for entropy baselines)
    uint16_t num_obs  = 0;    ///< frames that updated the cell (saturating);
                              ///< 0 = not counted: no repeat discount
    uint32_t view_mask = 0;   ///< bit b set: a frame saw the cell from view bin b
                              ///< (helixViewBin); 0 = not tracked
};

/// View bins of a look at a surface point: kHelixViewAzimuths sectors of the
/// horizontal viewing direction x kHelixViewRanges range bands
/// ([0, 1) m, [1, 2) m, 2 m and more: about one octave each).
constexpr int kHelixViewAzimuths = 8;
constexpr int kHelixViewRanges = 3;
constexpr int kHelixNumViewBins = kHelixViewAzimuths * kHelixViewRanges;

/// View bin in [0, kHelixNumViewBins) of a look from @p sensor at @p point.
/// A non-finite input gives bin 0.
inline int helixViewBin(const Eigen::Vector3d& sensor, const Eigen::Vector3d& point) {
    const Eigen::Vector3d d = point - sensor;
    const double range = d.norm();
    if (!std::isfinite(range)) {
        return 0;
    }
    const double two_pi = 6.283185307179586476925286766559;
    const double turn = (std::atan2(d.y(), d.x()) + 0.5 * two_pi) / two_pi;  // [0, 1]
    int sector = static_cast<int>(std::floor(turn * kHelixViewAzimuths));
    if (sector < 0) sector = 0;
    if (sector >= kHelixViewAzimuths) sector = kHelixViewAzimuths - 1;
    const int band = (range < 1.0) ? 0 : ((range < 2.0) ? 1 : 2);
    return band * kHelixViewAzimuths + sector;
}

/// Number of view bins set in a view mask.
inline int helixViewCount(uint32_t mask) {
    int n = 0;
    for (; mask != 0u; mask &= mask - 1u) {
        ++n;
    }
    return n;
}

/// Repeat discount rho = repeat_decay^num_obs of a cell seen in num_obs
/// frames. Exactly 1 for num_obs = 0 and for a decay outside (0, 1).
inline double helixRepeatDiscount(double repeat_decay, uint16_t num_obs) {
    if (num_obs == 0 || !(repeat_decay > 0.0) || !(repeat_decay < 1.0)) {
        return 1.0;
    }
    return std::pow(repeat_decay, static_cast<double>(num_obs));
}

/**
 * @brief Sparse voxel-hash view of the evidential map.
 *
 * Built incrementally from the mapper's `evidential_map` PointCloud2 (or
 * directly from a SemanticMap snapshot). Keys are full integer index
 * triples — lookups verify the key, so distinct voxels can never alias
 * through a hash collision.
 */
class HelixMapView {
public:
    /// Same key type and keying (origin 0) as the HelixOccupancy grid.
    using Key = HelixVoxelKey;
    using KeyHash = HelixVoxelKeyHash;
    using CellMap = std::unordered_map<Key, HelixCell, KeyHash>;

    explicit HelixMapView(double resolution = 0.1);
    HelixMapView(const HelixMapView& other);
    HelixMapView& operator=(const HelixMapView& other);
    HelixMapView(HelixMapView&&) = default;
    HelixMapView& operator=(HelixMapView&&) = default;

    void clear();

    /// Insert or overwrite the cell containing @p position.
    void upsert(const Eigen::Vector3d& position, const HelixCell& cell);

    /// Recompute cached statistics (class histogram, total vacuity).
    /// Call once after a batch of upserts, before evaluating utilities.
    void finalize();

    Key keyOf(const Eigen::Vector3d& position) const;
    Eigen::Vector3d centerOf(const Key& key) const;

    /// nullptr when the voxel has never been observed.
    const HelixCell* at(const Eigen::Vector3d& position) const;
    const HelixCell* at(const Key& key) const;

    bool isUnknown(const Eigen::Vector3d& position) const;
    /// Lethal-occupancy test used to terminate rays and gate viewpoints.
    bool isObstacle(const HelixCell& cell, int8_t lethal_cost = 90) const;

    double resolution() const { return resolution_; }
    size_t size() const { return cells_.size(); }
    /// Iteration order is unspecified: sort the keys before letting it reach
    /// any output.
    const CellMap& cells() const { return cells_; }

    /// Sum of vacuity over all observed voxels (global epistemic mass),
    /// cached by finalize(). Accumulated in fixed point (2^-32 steps), so it
    /// does not depend on the order in which the voxels were inserted.
    double totalVacuity() const { return total_vacuity_; }

    /// Fraction of observed voxels whose dominant class is @p cls,
    /// cached by finalize(). Returns 0 for unseen classes.
    double classFrequency(int cls) const;

    /// LEGACY surface-only frontier rule: observed traversable voxels
    /// (nav_cost in [0, free_threshold]) with at least one of their 6 face
    /// neighbours unobserved. HESFM stores surfaces only, so on a real map
    /// nearly every floor voxel qualifies (the air above it is unobserved).
    /// Use HelixOccupancy::frontierVoxels() for real free-space frontiers.
    /// Returned sorted by voxel key.
    std::vector<Eigen::Vector3d> frontierCells(int8_t free_threshold = 50) const;

    /// Observed voxels with vacuity >= min_vacuity, sorted by voxel key.
    std::vector<Eigen::Vector3d> highVacuityCells(double min_vacuity) const;

private:
    double resolution_;
    CellMap cells_;
    HelixVoxelBlocks<const HelixCell*, 3> index_{nullptr};  ///< of cells_, which keeps its cells in place
    double total_vacuity_ = 0.0;
    std::unordered_map<int, size_t> class_counts_;
};

// =============================================================================
// HelixUnknownMemory — unknown space the camera already looked into
// =============================================================================

/**
 * @brief Counts the looks into each region of unknown space.
 *
 * A region is a cube of edge `cell` [m] on a grid with origin 0. note() adds
 * one look to every distinct region of a list of points (the voxels where
 * the rays of one executed move entered unknown space). weight(p) is
 * decay^looks of the region of p, so unknown space that stays unknown after
 * it was looked at counts less each time. decay = 1 (or outside (0, 1])
 * switches the memory off: weight() is 1.
 */
class HelixUnknownMemory {
public:
    explicit HelixUnknownMemory(double cell = 0.4, double decay = 1.0)
        : cell_(cell > 0.0 ? cell : 0.4),
          decay_((decay > 0.0 && decay <= 1.0) ? decay : 1.0) {}

    void configure(double cell, double decay) {
        const double new_cell = cell > 0.0 ? cell : 0.4;
        if (new_cell != cell_) {
            looks_.clear();
        }
        cell_ = new_cell;
        decay_ = (decay > 0.0 && decay <= 1.0) ? decay : 1.0;
    }

    HelixVoxelKey keyOf(const Eigen::Vector3d& point) const {
        return helixVoxelKeyOf(point, cell_);
    }

    /// One more look for every distinct region of @p points.
    void note(const std::vector<Eigen::Vector3d>& points) {
        if (!enabled()) {
            return;
        }
        std::unordered_set<HelixVoxelKey, HelixVoxelKeyHash> seen;
        for (const Eigen::Vector3d& p : points) {
            if (!p.allFinite()) {
                continue;
            }
            const HelixVoxelKey key = keyOf(p);
            if (seen.insert(key).second) {
                uint16_t& n = looks_[key];
                if (n < 65535) {
                    ++n;
                }
            }
        }
    }

    /// Looks into the region of @p point so far.
    int looks(const Eigen::Vector3d& point) const {
        const auto it = looks_.find(keyOf(point));
        return it == looks_.end() ? 0 : static_cast<int>(it->second);
    }

    /// decay^looks(point); 1 when the memory is off.
    double weight(const Eigen::Vector3d& point) const {
        if (!enabled()) {
            return 1.0;
        }
        const int n = looks(point);
        return n == 0 ? 1.0 : std::pow(decay_, static_cast<double>(n));
    }

    bool enabled() const { return decay_ < 1.0; }
    double cell() const { return cell_; }
    double decay() const { return decay_; }
    void clear() { looks_.clear(); }
    size_t size() const { return looks_.size(); }

private:
    double cell_;
    double decay_;
    std::unordered_map<HelixVoxelKey, uint16_t, HelixVoxelKeyHash> looks_;
};

/**
 * @brief Search-and-rescue prior on unknown space.
 *
 * A person lies on the floor, often under or beside furniture. An unknown
 * region whose centre lies below z_low weighs 1 + beta_low in the gain; one
 * that also lies within `radius` (horizontally) of an observed map cell whose
 * dominant class is one of `classes` with confidence >= min_confidence weighs
 * 1 + beta_low + beta_hide. Every other region weighs 1. The furniture
 * footprint is kept on a 2D grid of `cell`; build() makes it from the map and
 * returns the grid cells whose flag changed, so a cache can mark them.
 */
class HelixSearchPrior {
public:
    struct Config {
        double beta_low = 0.0;
        double beta_hide = 0.0;
        double z_low = 0.6;
        double radius = 0.5;
        double cell = 0.1;
        double min_confidence = 0.5;
        std::vector<int> classes;   ///< dominant classes that count as furniture
    };
    using Cell = std::pair<int, int>;

    void configure(const Config& config);
    const Config& config() const { return config_; }
    bool enabled() const { return config_.beta_low > 0.0 || config_.beta_hide > 0.0; }
    bool usesMap() const { return config_.beta_hide > 0.0; }

    /// Rebuild the furniture footprint from @p map; the cells whose flag
    /// changed since the last build, sorted (none when usesMap() is false).
    std::vector<Cell> build(const HelixMapView& map);

    double weight(const Eigen::Vector3d& point) const {
        if (!enabled() || !(point.z() < config_.z_low)) {
            return 1.0;
        }
        double w = 1.0 + config_.beta_low;
        if (config_.beta_hide > 0.0 && hide_.count(cellOf(point)) != 0) {
            w += config_.beta_hide;
        }
        return w;
    }

    Cell cellOf(const Eigen::Vector3d& point) const {
        return {static_cast<int>(std::floor(point.x() / config_.cell)),
                static_cast<int>(std::floor(point.y() / config_.cell))};
    }
    double cell() const { return config_.cell; }
    size_t numHideCells() const { return hide_.size(); }

private:
    struct CellHash {
        size_t operator()(const Cell& c) const {
            return std::hash<int64_t>()((static_cast<int64_t>(c.first) << 32) ^
                                        static_cast<uint32_t>(c.second));
        }
    };
    Config config_;
    std::unordered_set<Cell, CellHash> hide_;
};

// =============================================================================
// Configuration
// =============================================================================

/// Weights of the seven utility terms. All terms are in [0,1] before
/// weighting; gains are added, costs subtracted.
struct HelixWeights {
    double w_ig   = 1.0;   ///< information gain (visible vacuity)
    double w_sn   = 0.5;   ///< semantic novelty
    double w_tr   = 0.5;   ///< task relevance
    double w_ur   = 0.75;  ///< global uncertainty reduction
    double w_mc   = 0.5;   ///< motion cost
    double w_risk = 0.75;  ///< collision risk
    double w_3d   = 0.5;   ///< 3D evidential costmap
};

/// Depth-camera pinhole frustum model (defaults: RealSense D455) and its
/// mount on the robot body. Sensor frame: +X boresight, +Y left, +Z up.
struct HelixSensorModel {
    double range   = 4.5;    ///< reliable depth range [m]
    double fov_h   = 1.518;  ///< horizontal FOV [rad] (87 deg)
    double fov_v   = 1.012;  ///< vertical FOV [rad] (58 deg)
    int    num_rays = 256;   ///< Fibonacci-lattice rays inside the frustum

    /// Mount pitch [rad]: rotation about the body +Y axis. Positive tilts
    /// the boresight below the horizon.
    double mount_pitch_down = 0.0;
    /// Sensor position in the body (viewpoint) frame [m].
    Eigen::Vector3d mount_offset = Eigen::Vector3d::Zero();
};

/// Which stored HESFM cells make a viewpoint invalid (viewpointValid()).
enum class HelixBodyCollision : uint8_t {
    /// Any stored cell touching the body ball. Every stored HESFM voxel is a
    /// physical surface and HELIX plans for a flying camera.
    ANY_CELL = 0,
    /// Only cells with nav_cost >= lethal_cost.
    LETHAL_ONLY = 1,
};

struct HelixUtilityConfig {
    HelixWeights weights;
    HelixSensorModel sensor;

    /// Per-class task-relevance weights phi_c in [0,1] (TR term).
    /// Classes beyond the vector (or an empty vector) default to 0.5.
    /// HelixUtility clamps every entry to [0,1] (non-finite -> 0).
    std::vector<double> task_relevance;

    double obs_decay   = 0.9;   ///< evidential EMA decay gamma (MapConfig::evidential_ema_decay)
    double vacuity_min = 0.05;  ///< sensor vacuity floor kappa_min

    /// Repeat discount gamma_o in (0, 1]: a hit cell that num_obs frames
    /// updated counts with the weight gamma_o^num_obs in IG, SN and TR.
    /// 1 = off. HelixUtility stores a value outside (0, 1] as 1.
    double repeat_decay = 0.7;
    /// IG counts every unknown ray as vacuity 1. false: IG sums the hit
    /// cells only.
    bool ig_counts_unknown = true;

    // ── extensions for time-budget missions (off by default) ────────────────
    /// View-aware discount: a hit cell already seen from the view bin of the
    /// ray keeps gamma_o^n; a cell seen only from other bins counts with
    /// view_decay^m (m = bins that saw it). Cells with view_mask 0 (not
    /// tracked) keep gamma_o^n.
    bool view_aware = false;
    double view_decay = 0.85;  ///< gamma_v in (0, 1]; stored as 1 when outside
    /// Frames along the straight move to the viewpoint, one every this many
    /// metres [m], besides the frame at the viewpoint. 0: that frame only.
    double path_frame_spacing = 0.0;
    /// Frames along the move at a fixed rate in time instead: one every
    /// path_frame_period seconds of the motion time T(v), the pose moving
    /// evenly from the robot pose to the viewpoint over T(v) (a camera that
    /// keeps recording while the robot turns), besides the frame at the
    /// viewpoint. Used when > 0; path_frame_spacing is then ignored.
    double path_frame_period = 0.0;
    /// Edge [m] of the cubes in which the frames of a move are merged.
    double union_cell = 0.2;
    /// Motion time T(v) = clock_overhead + distance / clock_speed +
    /// |yaw change| / clock_yaw_rate [s] (HelixTerms::time). The defaults
    /// are a fit to goto flights of an x500 quadrotor under the lab's flight
    /// stack in simulation. A speed or yaw rate <= 0 leaves that part out.
    double clock_overhead = 2.12;  ///< [s] per motion
    double clock_speed = 2.32;     ///< [m/s]
    double clock_yaw_rate = 2.35;  ///< [rad/s]

    // Motion cost
    double max_distance        = 10.0; ///< distance normalization d_max [m]
    double lambda_yaw          = 0.2;  ///< yaw-change weight inside MC
    double lambda_alt          = 0.3;  ///< altitude-change weight inside MC
    double max_altitude_change = 2.0;  ///< altitude normalization h_max [m]

    // Risk / costmap
    double clearance_radius = 0.5;  ///< neighbourhood ball for Risk [m]
    double robot_radius     = 0.3;  ///< body ball for C3D averaging [m]
    double unknown_risk     = 0.5;  ///< rho for unobserved voxels
    int8_t lethal_cost      = 90;   ///< nav_cost >= this is lethal

    // Viewpoint validity
    HelixBodyCollision body_collision = HelixBodyCollision::ANY_CELL;
    /// With a free-space layer the viewpoint voxel must be FREE; true also
    /// accepts an UNKNOWN voxel (never an OCCUPIED one).
    bool allow_unknown_viewpoint = false;
};

// =============================================================================
// HelixFreeMask — one bit per map voxel that a ray passes
// =============================================================================

/**
 * @brief Bit of map voxel k = no cell in the map view and FREE in the
 *        free-space layer at the voxel centre: a ray walks on there.
 *
 * Speed only. HelixUtility looks a voxel without its bit up in the two hash
 * maps, as it does without a mask, so every result is the same. The mask is a
 * copy of both layers: build() it again after either of them changed.
 *
 * Further bits say that all voxels up to 3, 8 and 16 voxels away along every
 * axis have theirs. A walk that comes to such a voxel goes on where it leaves
 * this box, see walk().
 */
class HelixFreeMask {
public:
    /// @return false if there is nothing to store or the box of the FREE
    ///         voxels needs more than max_words words; the mask is then empty.
    bool build(const HelixMapView& map, const HelixOccupancy& occupancy,
               size_t max_words = static_cast<size_t>(1) << 26);
    void clear();
    bool empty() const { return words_.empty(); }

    bool free(const HelixVoxelKey& key) const {
        const unsigned x = static_cast<unsigned>(key.x) - static_cast<unsigned>(lo_[0]);
        const unsigned y = static_cast<unsigned>(key.y) - static_cast<unsigned>(lo_[1]);
        const unsigned z = static_cast<unsigned>(key.z) - static_cast<unsigned>(lo_[2]);
        if (x >= size_[0] || y >= size_[1] || z >= size_[2]) {
            return false;
        }
        const size_t column = (static_cast<size_t>(x) * size_[1] + y) * stride_;
        return ((words_[kLevels * (column + (z >> 6))] >> (z & 63u)) & 1u) != 0u;
    }

    /// The voxels of helixTraverseVoxels(origin, endpoint, fine resolution)
    /// that have no bit, in the same order and without the first voxel:
    /// `visit(key)` returns false to stop.
    template <typename Visitor>
    void walk(const Eigen::Vector3d& origin, const Eigen::Vector3d& endpoint, double resolution,
              Visitor&& visit) const;

    /// True when the bit also holds for the free-space voxel of any point in
    /// the map voxel, not only of its centre: the free-space resolution is
    /// 1, 2, 4, ... times the map resolution, bit for bit.
    bool holdsForPoints() const { return holds_for_points_; }

private:
    static constexpr size_t kLevels = 4;
    static constexpr int kReach = 16;  ///< the widest box

    /// Size of the free box around the voxel: 0 = only itself, -1 = it is not free.
    int clearance(const HelixVoxelKey& key) const {
        const unsigned x = static_cast<unsigned>(key.x) - static_cast<unsigned>(lo_[0]);
        const unsigned y = static_cast<unsigned>(key.y) - static_cast<unsigned>(lo_[1]);
        const unsigned z = static_cast<unsigned>(key.z) - static_cast<unsigned>(lo_[2]);
        if (x >= size_[0] || y >= size_[1] || z >= size_[2]) {
            return -1;
        }
        const uint64_t* w = &words_[kLevels * ((static_cast<size_t>(x) * size_[1] + y) * stride_ + (z >> 6))];
        const unsigned bit = z & 63u;
        static constexpr int kBox[kLevels + 1] = {-1, 0, 3, 8, kReach};
        return kBox[((w[0] >> bit) & 1u) + ((w[1] >> bit) & 1u) + ((w[2] >> bit) & 1u) + ((w[3] >> bit) & 1u)];
    }

    std::vector<uint64_t> words_;  ///< columns (x, y), stride_ words of z bits each, all levels of a word together
    size_t stride_ = 0;
    int lo_[3] = {0, 0, 0};
    unsigned size_[3] = {0, 0, 0};
    bool holds_for_points_ = false;
};

template <typename Visitor>
void HelixFreeMask::walk(const Eigen::Vector3d& origin, const Eigen::Vector3d& endpoint,
                         double resolution, Visitor&& visit) const {
    if (!origin.allFinite() || !endpoint.allFinite() || !(resolution > 0.0)) {
        return;
    }
    // The walk of helixTraverseVoxels() takes the crossings of the voxel
    // boundaries in the order of their distance, the first axis of equal ones
    // first. Here all of them are written down, per axis, with infinity behind.
    const HelixVoxelKey start = helixVoxelKeyOf(origin, resolution);
    const HelixVoxelKey end = helixVoxelKeyOf(endpoint, resolution);
    const double length = (endpoint - origin).norm();
    const int from[3] = {start.x, start.y, start.z};
    const int to[3] = {end.x, end.y, end.z};
    int step[3];
    size_t moves[3];
    size_t left = 0, most = 0;
    for (int a = 0; a < 3; ++a) {
        step[a] = (to[a] > from[a]) - (to[a] < from[a]);
        moves[a] = static_cast<size_t>(std::llabs(static_cast<long long>(to[a]) - from[a]));
        left += moves[a];
        most = std::max(most, moves[a]);
    }
    constexpr double kInf = std::numeric_limits<double>::infinity();
    constexpr double kMax = std::numeric_limits<double>::max();
    const size_t row = most + kReach + 1;
    static thread_local std::vector<double> buffer;
    if (buffer.size() < 3 * row) {
        buffer.resize(3 * row);
    }
    const double* next[3];
    for (int a = 0; a < 3; ++a) {
        double* t = buffer.data() + static_cast<size_t>(a) * row;
        next[a] = t;
        const double scale = step[a] != 0 ? length / (endpoint[a] - origin[a]) : 0.0;
        const int first = from[a] + (step[a] > 0 ? 1 : 0);
        const int count = static_cast<int>(moves[a]);
        for (int i = 0; i < count; ++i) {
            const double d = (static_cast<double>(first + i * step[a]) * resolution - origin[a]) * scale;
            t[i] = d > 0.0 ? std::min(d, kMax) : 0.0;
        }
        std::fill(t + count, t + count + kReach + 1, kInf);
    }
    HelixVoxelKey key = start;
    int box = clearance(key);
    while (left > 0) {
        if (box > 0) {
            // All crossings before the first one that leaves the box.
            const double out = std::min(std::min(next[0][box], next[1][box]), next[2][box]);
            int n[3];
            for (int a = 0; a < 3; ++a) {
                int before = 0;
                for (int i = 0; i < kReach; ++i) {
                    before += static_cast<int>(next[a][i] < out);
                }
                n[a] = before;
            }
            if (const int all = n[0] + n[1] + n[2]; all > 0) {
                key.x += step[0] * n[0];
                key.y += step[1] * n[1];
                key.z += step[2] * n[2];
                next[0] += n[0];
                next[1] += n[1];
                next[2] += n[2];
                left -= static_cast<size_t>(all);
                box = clearance(key);
                continue;
            }
        }
        if (*next[0] <= *next[1] && *next[0] <= *next[2]) {
            key.x += step[0];
            ++next[0];
        } else if (*next[1] <= *next[2]) {
            key.y += step[1];
            ++next[1];
        } else {
            key.z += step[2];
            ++next[2];
        }
        --left;
        box = clearance(key);
        if (box < 0 && !visit(static_cast<const HelixVoxelKey&>(key))) {
            return;
        }
    }
}

// =============================================================================
// Utility evaluation
// =============================================================================

/// Per-term breakdown of the HELIX utility for one candidate viewpoint.
struct HelixTerms {
    double ig   = 0.0;  ///< information gain          (added)
    double sn   = 0.0;  ///< semantic novelty          (added)
    double tr   = 0.0;  ///< task relevance            (added)
    double ur   = 0.0;  ///< uncertainty reduction     (added)
    double mc   = 0.0;  ///< motion cost               (subtracted)
    double risk = 0.0;  ///< collision risk            (subtracted)
    double c3d  = 0.0;  ///< 3D costmap value          (subtracted)
    double total = 0.0; ///< U(v), the weighted combination
    double ig_unknown = 0.0;  ///< the part of ig that comes from unknown rays
    double time = 0.0;  ///< motion time T(v) of the move robot -> viewpoint [s]
    int frames = 1;     ///< frames the IG was taken over (1: the viewpoint only)
};

/// Optional inputs of HelixUtility::evaluate().
struct HelixEvalOptions {
    /// false: IG from the frame at the viewpoint only, whatever
    /// path_frame_spacing says (a cheap first pass).
    bool path_frames = true;
    /// Looks into unknown space so far; nullptr: every unknown ray counts 1.
    const HelixUnknownMemory* unknown_memory = nullptr;
    /// Search-and-rescue weight of unknown space; nullptr: weight 1.
    const HelixSearchPrior* search_prior = nullptr;
    /// Risk and C3D of the viewpoint position when the caller already has
    /// them (they do not depend on the yaw); otherwise they are computed.
    bool have_point_costs = false;
    double risk = 0.0;
    double c3d = 0.0;
    /// Mask of the same map and free-space layer (speed only), or nullptr.
    const HelixFreeMask* free_mask = nullptr;
};

/// What semanticNovelty() reads of one hit: the cell's num_obs and class.
struct HelixNoveltyHit {
    uint16_t num_obs = 0;
    int8_t pred_class = -1;
};

class HelixUtility {
public:
    /// One ray-cast pass shared by the four gain terms.
    struct RayHit {
        HelixMapView::Key key;
        HelixCell cell;
        int view_bin = 0;  ///< helixViewBin(sensor position, centre of the cell)
    };
    /**
     * Every ray falls in exactly one class:
     *   num_rays = hits.size() + num_unknown + num_blocked + num_free.
     *
     *  - hit      the ray entered an observed HESFM cell (R_h);
     *  - unknown  R_u. Without a free-space layer: the ray reached max range
     *             without entering an observed cell. With one: the ray
     *             entered an occupancy-UNKNOWN voxel first;
     *  - blocked  (free-space layer only) the ray entered an
     *             occupancy-OCCUPIED voxel that has no HESFM cell;
     *  - free     (free-space layer only) the ray reached max range through
     *             known-free space.
     * Blocked and free rays count in N only.
     */
    struct RayStats {
        int num_rays    = 0;        ///< N, total rays cast
        int num_unknown = 0;        ///< |R_u|
        int num_blocked = 0;        ///< ended at an occupied voxel with no HESFM cell
        int num_free    = 0;        ///< reached max range through known-free space
        std::vector<RayHit> hits;   ///< first observed voxel per ray (<= 1 per ray)
        /// Free-space layer only: the map voxel where each unknown ray
        /// entered unknown space (one per unknown ray, in ray order).
        std::vector<HelixMapView::Key> unknown_keys;
    };

    HelixUtility();
    explicit HelixUtility(const HelixUtilityConfig& config);

    /// Stores the config. Task-relevance weights are clamped to [0,1] and a
    /// repeat_decay outside (0, 1] becomes 1.
    void setConfig(const HelixUtilityConfig& config);
    const HelixUtilityConfig& config() const { return config_; }

    /**
     * @brief Evaluate all seven terms and the total utility U(v).
     * @param map        evidential map view (finalize() must have been called)
     * @param viewpoint  candidate body pose; the camera boresight is the +X
     *                   axis of sensorPose(viewpoint)
     * @param robot_pose current robot pose (for MC and the approach path)
     * @param occupancy  free-space layer, or nullptr for the legacy
     *                   surface-only semantics
     */
    HelixTerms evaluate(const HelixMapView& map,
                        const Eigen::Isometry3d& viewpoint,
                        const Eigen::Isometry3d& robot_pose,
                        const HelixOccupancy* occupancy = nullptr) const;

    /// evaluate() with options: a first pass without the frames along the
    /// move, the unknown-space memory, or point costs the caller computed.
    HelixTerms evaluate(const HelixMapView& map,
                        const Eigen::Isometry3d& viewpoint,
                        const Eigen::Isometry3d& robot_pose,
                        const HelixOccupancy* occupancy,
                        const HelixEvalOptions& options) const;

    /**
     * @brief evaluate() with the frames along the move already cast:
     *        frames[i] = castRays(map, pathFrames(robot_pose, viewpoint)[i],
     *        occupancy) for every i (the last one is the viewpoint). Gives
     *        what evaluate() gives with options.path_frames set and a frame
     *        spacing or period configured; the caller can use the frames
     *        again (HelixPlanner::unknownPointsOf casts the same ones).
     */
    HelixTerms evaluateWithFrames(const HelixMapView& map,
                                  const Eigen::Isometry3d& viewpoint,
                                  const Eigen::Isometry3d& robot_pose,
                                  const HelixOccupancy* occupancy,
                                  const HelixEvalOptions& options,
                                  const std::vector<RayStats>& frames) const;

    /// U(v) of the terms: w_IG IG + w_SN SN + w_TR TR + w_UR UR - w_MC MC -
    /// w_Risk Risk - w_3D C3D (what evaluate() stores in HelixTerms::total).
    double weightedTotal(const HelixTerms& terms) const;

    /**
     * @brief Body poses of the frames a camera takes on the straight move
     *        from @p robot_pose to @p viewpoint: one every
     *        config().path_frame_spacing metres (strictly before the end,
     *        yaw interpolated along the shortest turn), then the viewpoint.
     *        With config().path_frame_period > 0 instead one every that
     *        many seconds of motionTime(), position and yaw both moving
     *        evenly over the motion (so a turn on the spot has frames too).
     *        With neither set the viewpoint only.
     */
    std::vector<Eigen::Isometry3d> pathFrames(const Eigen::Isometry3d& robot_pose,
                                              const Eigen::Isometry3d& viewpoint) const;

    /// T(v) = clock_overhead + distance / clock_speed + |yaw change| /
    /// clock_yaw_rate for the move robot -> viewpoint [s].
    double motionTime(const Eigen::Isometry3d& viewpoint,
                      const Eigen::Isometry3d& robot_pose) const;

    /// Weight of a hit cell in IG: the view-aware discount when view_aware
    /// is set and the cell has a view mask, else repeatDiscount(cell).
    double hitWeight(const RayHit& hit) const;

    /**
     * @brief IG over the frames of a move. Space is cut into cubes of edge
     *        config().union_cell. IG = (1/N) [ sum over the cubes with a hit
     *        of the best kappa x hitWeight of their hits + sum over the cubes
     *        where a ray entered unknown space of their memory weight ],
     *        N = rays of one frame. Each cube counts once however many rays
     *        and frames reach it.
     *
     * Unknown rays without a voxel (no free-space layer) count one each, for
     * the last frame only. @p unknown_part, if given, receives the part of
     * the result that comes from unknown rays; @p unknown_points the centres
     * of the cubes with unknown space (sorted). With @p search_prior a cube's
     * memory weight is multiplied by its search weight (at the cube centre).
     */
    double informationGain(const std::vector<RayStats>& frames,
                           const HelixMapView& map,
                           const HelixUnknownMemory* unknown_memory = nullptr,
                           double* unknown_part = nullptr,
                           std::vector<Eigen::Vector3d>* unknown_points = nullptr,
                           const HelixSearchPrior* search_prior = nullptr) const;

    /**
     * @brief Cast all frustum rays from the sensor mounted at @p viewpoint.
     *
     * Exact voxel traversal (3D DDA) on the HelixMapView grid out to the
     * sensor range, so a ray cannot tunnel through a one-voxel wall. The
     * voxel containing the sensor is skipped: a sensor inside an observed
     * voxel does not hit itself.
     *
     * At each voxel entered, in this order: an observed HESFM cell ends the
     * ray as a hit (it takes precedence even where @p occupancy says free);
     * else, with @p occupancy, an UNKNOWN voxel ends it as an unknown ray
     * and an OCCUPIED voxel as a blocked ray. The occupancy state is read at
     * the centre of the map voxel, which is exact when the occupancy
     * resolution is an integer multiple of the map resolution.
     *
     * Here and below @p free_mask is a mask built from @p map and
     * @p occupancy, or nullptr. It changes the speed only.
     */
    RayStats castRays(const HelixMapView& map,
                      const Eigen::Isometry3d& viewpoint,
                      const HelixOccupancy* occupancy = nullptr,
                      const HelixFreeMask* free_mask = nullptr) const;

    /// Sensor pose for a body pose: viewpoint * translate(mount_offset) *
    /// Ry(mount_pitch_down).
    static Eigen::Isometry3d sensorPose(const HelixSensorModel& sensor,
                                        const Eigen::Isometry3d& viewpoint);

    // ── individual terms (exposed for unit tests and ablation) ────────────
    //
    // Below, rho_j = repeatDiscount(cell j) = repeat_decay^num_obs_j.

    /// IG(v) = (1/N) [ sum over hits of kappa_j rho_j + #unknown rays ] —
    /// visible epistemic mass; an unknown ray has vacuity 1. Without
    /// ig_counts_unknown the unknown rays are left out. rho_j is
    /// hitWeight(), the repeat discount unless view_aware is set.
    double informationGain(const RayStats& rays) const;

    /// The same with the unknown-space memory: an unknown ray counts with
    /// the memory weight of the voxel where it entered unknown space, times
    /// its search weight with @p search_prior.
    /// @p unknown_part, if given, receives the part from unknown rays.
    double informationGain(const RayStats& rays,
                           const HelixMapView& map,
                           const HelixUnknownMemory* unknown_memory,
                           double* unknown_part = nullptr,
                           const HelixSearchPrior* search_prior = nullptr) const;

    /// SN(v) = (1/N) [ #unknown rays + sum over hits of rho_j (1 - f_class) ]
    /// where f_c is the map-wide frequency of class c. Clamped to [0,1].
    double semanticNovelty(const RayStats& rays, const HelixMapView& map) const;

    /// The same from a copy of what it reads: the hits as (num_obs, class)
    /// in ray order, with the tables of repeatDiscountTable() and
    /// noveltyTable(map). Equal to semanticNovelty() on the rays the copy
    /// was taken from, bit for bit.
    double semanticNovelty(int num_rays, int num_unknown,
                           const std::vector<HelixNoveltyHit>& hits,
                           const std::vector<double>& repeat_discount,
                           const std::array<double, 256>& novelty) const;
    /// repeatDiscount() of a cell with num_obs n, at index n (all 65536).
    std::vector<double> repeatDiscountTable() const;
    /// Novelty of a hit of class c at index c + 128: 1 for c < 0, else
    /// 1 - map.classFrequency(c).
    static std::array<double, 256> noveltyTable(const HelixMapView& map);

    /// TR(v) = mean over hits of phi_c * u_res * rho_j, with residual
    /// uncertainty u_res = 0.5 * (kappa + (1 - confidence)) — task-relevant
    /// regions are only rewarded while they are still uncertain (no
    /// confirmation bias). Clamped to [0,1].
    double taskRelevance(const RayStats& rays) const;

    /// rho of a cell: helixRepeatDiscount(config().repeat_decay, num_obs).
    double repeatDiscount(const HelixCell& cell) const {
        return helixRepeatDiscount(config_.repeat_decay, cell.num_obs);
    }

    /// UR(v) = (1 - gamma) * sum over distinct hit voxels of
    /// max(kappa - kappa_min, 0) / max(total map vacuity, eps):
    /// the expected fraction of global epistemic mass removed by one
    /// observation from v under the evidential EMA update.
    double uncertaintyReduction(const RayStats& rays, const HelixMapView& map) const;

    /// The two parts of uncertaintyReduction(): the sum over distinct hit
    /// voxels of max(kappa - kappa_min, 0) (reads the hit cells only), and
    /// the reduction from that sum (reads the total map vacuity).
    double removableVacuity(const RayStats& rays) const;
    double uncertaintyReductionFrom(double removable_vacuity, const HelixMapView& map) const;

    /// MC(v) = clamp(d/d_max + lambda_yaw*|dyaw|/pi + lambda_alt*|dz|/h_max, 0, 1).
    double motionCost(const Eigen::Isometry3d& viewpoint,
                      const Eigen::Isometry3d& robot_pose) const;

    /// Risk(v) = 0.7 * max rho over the clearance ball at v
    ///         + 0.3 * mean rho along the straight robot->v segment,
    /// with rho = pointRisk().
    double collisionRisk(const HelixMapView& map,
                         const Eigen::Vector3d& viewpoint_position,
                         const Eigen::Vector3d& robot_position,
                         const HelixOccupancy* occupancy = nullptr,
                         const HelixFreeMask* free_mask = nullptr) const;

    /// The parts of collisionRisk(): the max rho over the clearance ball at
    /// the viewpoint (reads the map near the viewpoint only), the mean rho
    /// along the approach segment, and their combination
    /// clamp(0.7 clearance + 0.3 approach, 0, 1).
    double clearanceRisk(const HelixMapView& map,
                         const Eigen::Vector3d& viewpoint_position,
                         const HelixOccupancy* occupancy = nullptr,
                         const HelixFreeMask* free_mask = nullptr) const;
    double approachRisk(const HelixMapView& map,
                        const Eigen::Vector3d& viewpoint_position,
                        const Eigen::Vector3d& robot_position,
                        const HelixOccupancy* occupancy = nullptr,
                        const HelixFreeMask* free_mask = nullptr) const;
    static double combineRisk(double clearance_risk, double approach_risk);

    /// C3D(v) = mean rho over the robot body ball centred at v — the
    /// evidential 3D costmap (occupancy + traversability + uncertainty
    /// mark-up via the functional layer's nav_cost) sampled at the goal.
    double costmap3D(const HelixMapView& map,
                     const Eigen::Vector3d& viewpoint_position,
                     const HelixOccupancy* occupancy = nullptr,
                     const HelixFreeMask* free_mask = nullptr) const;

    /**
     * @brief rho(q) in [0,1]: normalised risk of the point q.
     *
     * An HESFM cell at q: nav_cost/100 (nav_cost < 0 gives unknown_risk).
     * No cell, with @p occupancy: FREE 0, OCCUPIED 1, UNKNOWN unknown_risk.
     * No cell, no occupancy: unknown_risk.
     */
    double pointRisk(const HelixMapView& map,
                     const Eigen::Vector3d& position,
                     const HelixOccupancy* occupancy = nullptr,
                     const HelixFreeMask* free_mask = nullptr) const;

    /**
     * @brief Can the robot body be at @p position?
     *
     * False if a stored HESFM cell selected by config().body_collision has
     * its voxel intersecting the robot_radius ball at @p position. With
     * @p occupancy (may be nullptr) also false if the voxel at @p position
     * is OCCUPIED, or UNKNOWN while allow_unknown_viewpoint is false, or if
     * any OCCUPIED voxel intersects the body ball.
     */
    bool viewpointValid(const HelixMapView& map,
                        const HelixOccupancy* occupancy,
                        const Eigen::Vector3d& position,
                        const HelixFreeMask* free_mask = nullptr) const;

    /**
     * @brief Ray directions of the pinhole frustum in the sensor frame
     *        (+X boresight, +Y left, +Z up), unit length.
     *
     * Golden-ratio (Fibonacci) lattice over the image-plane rectangle
     * [-tan(fov_h/2), tan(fov_h/2)] x [-tan(fov_v/2), tan(fov_v/2)] at
     * depth 1, so every ray lies inside the fov_h x fov_v frustum.
     */
    static std::vector<Eigen::Vector3d> frustumRays(const HelixSensorModel& sensor);

private:
    /// phi_c with default 0.5 for classes outside task_relevance.
    double relevanceOf(int cls) const;

    HelixUtilityConfig config_;
    std::vector<Eigen::Vector3d> ray_directions_;  ///< cached, sensor frame
};

}  // namespace hesfm

#endif  // HESFM_HELIX_UTILITY_H
