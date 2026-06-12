/**
 * @file helix_utility.h
 * @brief HELIX seven-term viewpoint utility for active semantic SLAM.
 *
 * Implements the HELIX multi-objective utility over candidate viewpoints v:
 *
 *   U(v) =  w_IG  * IG(v)      epistemic (vacuity) gain in explored space
 *         + w_SN  * SN(v)      semantic novelty (unknown space + rare classes)
 *         + w_TR  * TR(v)      task relevance of *still-uncertain* regions
 *         + w_UR  * UR(v)      expected reduction of global map vacuity
 *         - w_MC  * MC(v)      motion cost (distance + yaw + altitude)
 *         - w_Risk* Risk(v)    collision risk (clearance + approach path)
 *         - w_3D  * C3D(v)     evidential 3D costmap value at the viewpoint
 *
 * Every term is normalized to [0,1] before weighting, so the weights are
 * commensurable. Gain terms are computed from a single ray-casting pass
 * (Fibonacci-lattice rays inside the depth-camera frustum) over a
 * lightweight evidential map view (HelixMapView) that carries, per voxel,
 * the dominant class, confidence, DST vacuity kappa, conflict delta and the
 * evidential navigation cost produced by the HESFM functional layer.
 *
 * The map view treats every stored voxel as a physical surface (HESFM does
 * not carve free space): a ray terminates at the first observed voxel it
 * enters; a ray that reaches max range without entering any observed voxel
 * is an "unknown ray" looking into unmapped space.
 */

#ifndef HESFM_HELIX_UTILITY_H
#define HESFM_HELIX_UTILITY_H

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cstdint>
#include <unordered_map>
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
};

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
    struct Key {
        int x = 0, y = 0, z = 0;
        bool operator==(const Key& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            size_t h = std::hash<int>()(k.x);
            h ^= std::hash<int>()(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
            h ^= std::hash<int>()(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
            return h;
        }
    };
    using CellMap = std::unordered_map<Key, HelixCell, KeyHash>;

    explicit HelixMapView(double resolution = 0.1);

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
    const CellMap& cells() const { return cells_; }

    /// Sum of vacuity over all observed voxels (global epistemic mass),
    /// cached by finalize().
    double totalVacuity() const { return total_vacuity_; }

    /// Fraction of observed voxels whose dominant class is @p cls,
    /// cached by finalize(). Returns 0 for unseen classes.
    double classFrequency(int cls) const;

    /// Observed traversable voxels (nav_cost in [0, free_threshold]) with
    /// at least one of their 6 face neighbours unobserved.
    std::vector<Eigen::Vector3d> frontierCells(int8_t free_threshold = 50) const;

    /// Observed voxels with vacuity >= min_vacuity.
    std::vector<Eigen::Vector3d> highVacuityCells(double min_vacuity) const;

private:
    double resolution_;
    CellMap cells_;
    double total_vacuity_ = 0.0;
    std::unordered_map<int, size_t> class_counts_;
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

/// Depth-camera frustum model (defaults: RealSense D455).
struct HelixSensorModel {
    double range   = 4.5;    ///< reliable depth range [m]
    double fov_h   = 1.518;  ///< horizontal FOV [rad] (87 deg)
    double fov_v   = 1.012;  ///< vertical FOV [rad] (58 deg)
    int    num_rays = 256;   ///< Fibonacci-lattice rays inside the frustum
};

struct HelixUtilityConfig {
    HelixWeights weights;
    HelixSensorModel sensor;

    /// Per-class task-relevance weights phi_c in [0,1] (TR term).
    /// Classes beyond the vector (or an empty vector) default to 0.5.
    std::vector<double> task_relevance;

    double obs_decay   = 0.9;   ///< evidential EMA decay gamma (MapConfig::evidential_ema_decay)
    double vacuity_min = 0.05;  ///< sensor vacuity floor kappa_min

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
};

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
};

class HelixUtility {
public:
    /// One ray-cast pass shared by the four gain terms.
    struct RayHit {
        HelixMapView::Key key;
        HelixCell cell;
    };
    struct RayStats {
        int num_rays    = 0;        ///< total rays cast
        int num_unknown = 0;        ///< rays reaching max range with no observed voxel
        std::vector<RayHit> hits;   ///< first observed voxel per ray (<= 1 per ray)
    };

    HelixUtility();
    explicit HelixUtility(const HelixUtilityConfig& config);

    void setConfig(const HelixUtilityConfig& config);
    const HelixUtilityConfig& config() const { return config_; }

    /**
     * @brief Evaluate all seven terms and the total utility U(v).
     * @param map        evidential map view (finalize() must have been called)
     * @param viewpoint  candidate viewpoint; boresight is the +X axis
     * @param robot_pose current robot pose (for MC and the approach path)
     */
    HelixTerms evaluate(const HelixMapView& map,
                        const Eigen::Isometry3d& viewpoint,
                        const Eigen::Isometry3d& robot_pose) const;

    /// March all frustum rays from @p viewpoint (step = map resolution).
    RayStats castRays(const HelixMapView& map,
                      const Eigen::Isometry3d& viewpoint) const;

    // ── individual terms (exposed for unit tests and ablation) ────────────

    /// IG(v) = (1/N) sum over hits of kappa_hit — visible epistemic mass.
    double informationGain(const RayStats& rays) const;

    /// SN(v) = (1/N) [ #unknown rays + sum over hits of (1 - f_class) ]
    /// where f_c is the map-wide frequency of class c. Clamped to [0,1].
    double semanticNovelty(const RayStats& rays, const HelixMapView& map) const;

    /// TR(v) = mean over hits of phi_c * u_res, with residual uncertainty
    /// u_res = 0.5 * (kappa + (1 - confidence)) — task-relevant regions are
    /// only rewarded while they are still uncertain (no confirmation bias).
    double taskRelevance(const RayStats& rays) const;

    /// UR(v) = (1 - gamma) * sum over distinct hit voxels of
    /// max(kappa - kappa_min, 0) / max(total map vacuity, eps):
    /// the expected fraction of global epistemic mass removed by one
    /// observation from v under the evidential EMA update.
    double uncertaintyReduction(const RayStats& rays, const HelixMapView& map) const;

    /// MC(v) = clamp(d/d_max + lambda_yaw*|dyaw|/pi + lambda_alt*|dz|/h_max, 0, 1).
    double motionCost(const Eigen::Isometry3d& viewpoint,
                      const Eigen::Isometry3d& robot_pose) const;

    /// Risk(v) = 0.7 * max rho over the clearance ball at v
    ///         + 0.3 * mean rho along the straight robot->v segment,
    /// with rho = nav_cost/100 for observed voxels and unknown_risk otherwise.
    double collisionRisk(const HelixMapView& map,
                         const Eigen::Vector3d& viewpoint_position,
                         const Eigen::Vector3d& robot_position) const;

    /// C3D(v) = mean rho over the robot body ball centred at v — the
    /// evidential 3D costmap (occupancy + traversability + uncertainty
    /// mark-up via the functional layer's nav_cost) sampled at the goal.
    double costmap3D(const HelixMapView& map,
                     const Eigen::Vector3d& viewpoint_position) const;

    /// Low-discrepancy (golden-ratio lattice) ray directions inside the
    /// frustum, in the sensor frame (+X boresight).
    static std::vector<Eigen::Vector3d> frustumRays(const HelixSensorModel& sensor);

private:
    /// rho(q): normalized occupancy risk of the voxel containing q.
    double pointRisk(const HelixMapView& map, const Eigen::Vector3d& position) const;

    /// phi_c with default 0.5 for classes outside task_relevance.
    double relevanceOf(int cls) const;

    HelixUtilityConfig config_;
    std::vector<Eigen::Vector3d> ray_directions_;  ///< cached, sensor frame
};

}  // namespace hesfm

#endif  // HESFM_HELIX_UTILITY_H
