/**
 * @file helix_planner.h
 * @brief HELIX four-priority goal selection (ROS-free library).
 *
 * Every planning cycle four generators propose candidate viewpoints:
 *
 *   P1 LOOP_CLOSURE          revisit a drifted object landmark
 *   P2 OBJECT_REOBSERVATION  ring viewpoints around an uncertain landmark
 *   P3 SEMANTIC_UNCERTAINTY  ring viewpoints around high-vacuity clusters of
 *                            the coarse map level
 *   P4 FRONTIER              ring viewpoints around clusters of free-space
 *                            frontier voxels
 *
 * A candidate survives if the robot body fits at the viewpoint
 * (HelixUtility::viewpointValid), its collision risk is at most risk_gate
 * and all its numbers are finite. Each target (landmark or cluster) keeps
 * its best surviving viewpoint. Survivors are ranked by
 * score = U(v) + type bonus, near-duplicates are dropped, a loop-closure
 * goal preempts slot 0 and the list is trimmed to max_goals.
 *
 * Loop-closure lifecycle. The planner keeps one piece of state between
 * cycles: the ACTIVE loop-closure goal and the cooldown times.
 *   - With no active goal, the best-ranked P1 candidate preempts slot 0.
 *     The goal returned in slot 0 becomes ACTIVE.
 *   - While active, the same landmark keeps its viewpoint and keeps
 *     preempting slot 0.
 *   - It completes when (i) the landmark's trigger clears (the landmark was
 *     re-observed, or is gone), (ii) the robot is within lc_reach_dist and
 *     lc_reach_yaw of the viewpoint, or (iii) lc_timeout has passed since
 *     activation. On (ii) and (iii) the landmark's cooldown starts at the
 *     completion time. A landmark that never was the top goal gets no
 *     cooldown.
 *
 * Conventions: poses are body poses in the map frame, boresight along +X.
 * All viewpoints are generated at the robot's current altitude with yaw
 * only. Time is injected as now_sec (any monotonic clock, seconds).
 *
 * Outputs are deterministic: no randomness, and no hash-map iteration order
 * reaches an output.
 */

#ifndef HESFM_HELIX_PLANNER_H
#define HESFM_HELIX_PLANNER_H

#include "hesfm/helix_occupancy.h"
#include "hesfm/helix_types.h"
#include "hesfm/helix_utility.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

namespace hesfm {

// =============================================================================
// Configuration
// =============================================================================

struct HelixPlannerConfig {
    /// Seven-term utility, sensor model and viewpoint-validity settings.
    HelixUtilityConfig utility;

    // ── output ──────────────────────────────────────────────────────────────
    int max_goals = 10;        ///< top-K goals returned (<= 0: no trimming)
    double risk_gate = 0.85;   ///< candidates with Risk above this are discarded

    // ── tier switches (ablations) ───────────────────────────────────────────
    bool enable_p1 = true;  ///< loop closure
    bool enable_p2 = true;  ///< object re-observation
    bool enable_p3 = true;  ///< semantic uncertainty
    bool enable_p4 = true;  ///< frontier

    // ── P1: loop closure ────────────────────────────────────────────────────
    double tau_lc = 0.25;       ///< trigger: max diag(position_cov) > tau_lc [m^2]
    double lc_standoff = 1.2;   ///< horizontal viewing distance [m]
    double lc_cooldown = 15.0;  ///< no new LC goal for a landmark this long after completion [s]
    double lc_reach_dist = 0.3; ///< goal reached: robot within this distance [m] ...
    double lc_reach_yaw = 0.3490658503988659;  ///< ... and this yaw error [rad] (20 deg)
    double lc_timeout = 30.0;   ///< an active LC goal is given up after this long [s]

    // ── P2: object re-observation ───────────────────────────────────────────
    double tau_obs = 0.15;        ///< trigger: max diag(position_cov) > tau_obs [m^2]
    double reobs_standoff = 1.5;  ///< ring radius around landmarks and vacuity clusters [m]
    int num_ring_viewpoints = 8;  ///< N_v ring samples per target and radius

    // ── P3: semantic uncertainty (coarse level) ─────────────────────────────
    double tau_vacuity = 0.25;   ///< seed: coarse-cell vacuity > tau_vacuity (strict)
    int coarse_factor = 4;       ///< coarse cell edge = coarse_factor x map resolution
    double cluster_radius = 0.8; ///< greedy clustering radius [m]
    int min_cluster_size = 2;    ///< minimum cluster size, in coarse cells
    int max_clusters = 15;       ///< clusters kept per tier (P3 and P4 each)

    // ── P4: frontier ────────────────────────────────────────────────────────
    double frontier_z_below = -0.3;         ///< frontier band below the robot altitude [m]
    double frontier_z_above = 0.3;          ///< frontier band above the robot altitude [m]
    double frontier_cluster_radius = 0.5;   ///< greedy clustering radius [m]
    int min_frontier_cluster = 5;           ///< minimum cluster size, in frontier voxels
    /// Ring radii as fractions of the sensor range. When the list is empty
    /// (or holds no finite value >= 0) the scalar below is used instead.
    std::vector<double> frontier_standoff_factors = {0.7};
    /// Fallback single radius factor (the scalar key older configs carry).
    double frontier_standoff_factor = 0.7;
    /// Legacy rule only (no free-space layer): nav_cost <= this is traversable.
    int frontier_free_cost = 50;

    // ── ranking ─────────────────────────────────────────────────────────────
    double bonus_lc = 0.3;        ///< type prior, LOOP_CLOSURE
    double bonus_reobs = 0.2;     ///< type prior, OBJECT_REOBSERVATION
    double bonus_vacuity = 0.1;   ///< type prior, SEMANTIC_UNCERTAINTY
    double bonus_frontier = 0.0;  ///< type prior, FRONTIER
    /// A candidate within dedup_dist [m] AND dedup_yaw [rad] of a
    /// better-ranked one is dropped. dedup_dist < 0 disables the filter.
    double dedup_dist = 0.25;
    double dedup_yaw = 0.3490658503988659;  ///< 20 deg
};

// =============================================================================
// Candidates
// =============================================================================

/// Goal type = generation tier. Values match hesfm/HelixGoal.
enum class HelixGoalType : uint8_t {
    LOOP_CLOSURE = 0,
    OBJECT_REOBSERVATION = 1,
    SEMANTIC_UNCERTAINTY = 2,
    FRONTIER = 3,
};

constexpr int kHelixNumGoalTypes = 4;

/// Why a candidate was dropped.
enum class HelixReject : uint8_t {
    NONE = 0,               ///< not rejected
    INVALID_VIEWPOINT = 1,  ///< body does not fit, or viewpoint not in known-free space
    RISK_GATE = 2,          ///< Risk > risk_gate
    NON_FINITE = 3,         ///< NaN or Inf in the pose, a term or the score
    DUPLICATE = 4,          ///< too close to a better-ranked candidate
};

/// How an active loop-closure goal ended.
enum class HelixLcEnd : uint8_t {
    NONE = 0,     ///< nothing ended this cycle
    CLEARED = 1,  ///< the trigger cleared (re-observed, or landmark gone); no cooldown
    REACHED = 2,  ///< the robot reached the viewpoint; cooldown starts
    TIMEOUT = 3,  ///< lc_timeout passed; cooldown starts
};

/// One candidate viewpoint.
struct HelixCandidate {
    /// Body pose in the map frame, boresight along +X.
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    HelixGoalType type = HelixGoalType::FRONTIER;
    HelixTerms terms;                 ///< seven-term breakdown (zero until scored)
    double score = 0.0;               ///< terms.total + type bonus (zero until scored)
    int target_landmark_id = -1;      ///< P1 / P2: landmark id, else -1
    double target_vacuity = 0.0;      ///< P3: mean vacuity of the cluster, else 0

    /// The point this viewpoint looks at (landmark position or cluster centroid).
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    /// Index of the target inside its tier for this cycle. All viewpoints of
    /// one target share it; selectBest() returns at most one per group.
    int group = -1;
    /// A preferred viewpoint that passes the gates is selected whatever its
    /// score (the direct P1 viewpoint; the ring is only its fallback).
    bool preferred = false;
};

/// Greedy spatial cluster.
struct HelixCluster {
    Eigen::Vector3d seed = Eigen::Vector3d::Zero();      ///< first member, the assignment centre
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();  ///< (weighted) mean of the members
    std::vector<Eigen::Vector3d> members;
    std::vector<double> weights;   ///< one per member, or empty (uniform)
    double mean_vacuity = 0.0;     ///< mean member weight (0 for unweighted clusters)
};

/// One cell of the coarse map level.
struct HelixCoarseCell {
    HelixVoxelKey key;                                 ///< key on the coarse grid (origin 0)
    Eigen::Vector3d center = Eigen::Vector3d::Zero();  ///< centre of the coarse voxel
    double vacuity = 0.0;                              ///< mean vacuity of its observed fine cells
    int num_cells = 0;                                 ///< observed fine cells inside
};

// =============================================================================
// Statistics
// =============================================================================

/// Counts for one tier in one cycle.
struct HelixTierStats {
    int generated = 0;           ///< viewpoints evaluated
    int valid = 0;               ///< viewpoints that passed all gates
    int rejected_invalid = 0;    ///< HelixReject::INVALID_VIEWPOINT
    int rejected_risk = 0;       ///< HelixReject::RISK_GATE
    int rejected_nonfinite = 0;  ///< HelixReject::NON_FINITE
    int proposed = 0;            ///< best-per-target candidates sent to ranking
    int rejected_duplicate = 0;  ///< of those, dropped as duplicates
    int returned = 0;            ///< of those, in the returned list
};

/// Statistics of one plan() call.
struct HelixPlanStats {
    std::array<HelixTierStats, kHelixNumGoalTypes> tiers;  ///< indexed by HelixGoalType

    HelixTierStats& tier(HelixGoalType type) { return tiers[static_cast<size_t>(type)]; }
    const HelixTierStats& tier(HelixGoalType type) const {
        return tiers[static_cast<size_t>(type)];
    }

    size_t num_frontier_cells = 0;      ///< frontier voxels in the altitude band
    size_t num_frontier_clusters = 0;   ///< frontier clusters kept
    size_t num_high_vacuity_cells = 0;  ///< coarse cells with vacuity > tau_vacuity
    size_t num_vacuity_clusters = 0;    ///< vacuity clusters kept
    double total_map_vacuity = 0.0;     ///< HelixMapView::totalVacuity()
    double mean_cell_vacuity = 1.0;     ///< total / number of cells (1 for an empty map)

    /// True when P4 ran without a free-space layer (legacy surface rule).
    bool legacy_frontiers_used = false;
    /// False when the robot pose or the time was not finite (nothing planned).
    bool input_valid = true;

    // Loop-closure lifecycle of this cycle.
    HelixLcEnd lc_ended = HelixLcEnd::NONE;  ///< how the active goal ended, if it did
    int lc_ended_landmark_id = -1;
    bool lc_activated = false;       ///< a goal became ACTIVE this cycle
    bool lc_preempted = false;       ///< a loop-closure goal was forced into slot 0
    int lc_active_landmark_id = -1;  ///< active landmark after this cycle, or -1

    // Wall-clock timings [ms] (generation + scoring per tier).
    double ms_p1 = 0.0;
    double ms_p2 = 0.0;
    double ms_p3 = 0.0;
    double ms_p4 = 0.0;
    double ms_rank = 0.0;
    double ms_total = 0.0;
};

// =============================================================================
// Planner
// =============================================================================

class HelixPlanner {
public:
    HelixPlanner();
    explicit HelixPlanner(const HelixPlannerConfig& config);

    /// Replace the configuration. Loop-closure state is kept.
    void setConfig(const HelixPlannerConfig& config);
    const HelixPlannerConfig& config() const { return config_; }

    /// The utility evaluator built from config().utility.
    const HelixUtility& utility() const { return utility_; }

    /// Forget the loop-closure state (active goal and cooldowns).
    void reset();

    /**
     * @brief One planning cycle: generate, score, gate, rank, de-duplicate,
     *        preempt, trim. Advances the loop-closure lifecycle.
     *
     * @param map        evidential map view (finalize() must have been called)
     * @param occ        free-space layer, or nullptr (legacy: surface-only
     *                   rays and risk, and the legacy frontier rule)
     * @param robot_pose current body pose in the map frame
     * @param landmarks  object landmarks (may be empty)
     * @param now_sec    current time [s]; must not go backwards between
     *                   calls (if it does, the loop-closure state is reset)
     * @param stats      optional statistics of this cycle
     * @return ranked goals, best first, at most max_goals
     */
    std::vector<HelixCandidate> plan(const HelixMapView& map,
                                     const HelixOccupancy* occ,
                                     const Eigen::Isometry3d& robot_pose,
                                     const HelixLandmarkList& landmarks,
                                     double now_sec,
                                     HelixPlanStats* stats = nullptr);

    /// Same result as plan() would give now, without changing any state
    /// (for on-demand queries from another pose).
    std::vector<HelixCandidate> preview(const HelixMapView& map,
                                        const HelixOccupancy* occ,
                                        const Eigen::Isometry3d& robot_pose,
                                        const HelixLandmarkList& landmarks,
                                        double now_sec,
                                        HelixPlanStats* stats = nullptr) const;

    // ── loop-closure state ──────────────────────────────────────────────────

    bool loopClosureActive() const { return lc_.active; }
    /// Landmark id of the active loop-closure goal, or -1.
    int activeLoopClosureLandmark() const;
    /// Viewpoint of the active loop-closure goal (identity if none).
    const Eigen::Isometry3d& activeLoopClosureViewpoint() const { return lc_.viewpoint; }
    /// True while @p landmark_id may not get a new loop-closure goal.
    bool inLoopClosureCooldown(uint32_t landmark_id, double now_sec) const;

    // ── building blocks (for tests and baseline planners) ───────────────────
    //
    // The generators return UNSCORED candidates: pose, type, target, group
    // and preferred are set; terms and score are zero. They apply no validity
    // or risk test. Pass their output to selectBest().

    /**
     * @brief P1 viewpoints. For each CONFIRMED landmark above tau_lc that is
     *        not in cooldown, one group: the direct viewpoint (preferred; at
     *        lc_standoff on the robot's side, robot altitude, facing the
     *        landmark), then num_ring_viewpoints ring samples at the same
     *        radius. For the active landmark the stored viewpoint comes
     *        first (preferred) while it is still lc_standoff +- lc_reach_dist
     *        from the landmark and faces it within lc_reach_yaw. Landmarks
     *        are processed in ascending id order.
     */
    std::vector<HelixCandidate> loopClosureCandidates(const Eigen::Isometry3d& robot_pose,
                                                      const HelixLandmarkList& landmarks,
                                                      double now_sec) const;

    /**
     * @brief P2 viewpoints. For each CONFIRMED landmark above tau_obs whose
     *        id is not in @p exclude_ids, one group of num_ring_viewpoints
     *        ring samples at reobs_standoff.
     */
    std::vector<HelixCandidate> reobservationCandidates(
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        const std::set<uint32_t>& exclude_ids) const;

    /// P3 viewpoints: one group of ring samples at reobs_standoff around the
    /// centroid of each cluster of clusterVacuity().
    std::vector<HelixCandidate> vacuityCandidates(const HelixMapView& map,
                                                  const Eigen::Isometry3d& robot_pose,
                                                  HelixPlanStats* stats = nullptr) const;

    /// P4 viewpoints: one group per cluster of clusterFrontiers(), ring
    /// samples at every radius of frontierStandoffRadii().
    std::vector<HelixCandidate> frontierCandidates(const HelixMapView& map,
                                                   const HelixOccupancy* occ,
                                                   const Eigen::Isometry3d& robot_pose,
                                                   HelixPlanStats* stats = nullptr) const;

    /**
     * @brief Validity gate, utility, risk gate and score for one candidate.
     *
     * Fills candidate.terms and candidate.score = terms.total + type bonus.
     * @return true if the candidate survives; else @p reason says why.
     */
    bool scoreCandidate(const HelixMapView& map,
                        const HelixOccupancy* occ,
                        const Eigen::Isometry3d& robot_pose,
                        HelixCandidate& candidate,
                        HelixReject* reason = nullptr) const;

    /**
     * @brief Score every candidate and keep one per group: the first
     *        preferred one that survives, else the best-scoring survivor
     *        (ties: the earlier one). Candidates of one group need not be
     *        contiguous; groups are returned in ascending group order.
     *        Viewpoints after a surviving preferred one are not evaluated.
     * @param tier_stats  optional; generated / valid / rejected_* / proposed
     *                    are incremented
     */
    std::vector<HelixCandidate> selectBest(const HelixMapView& map,
                                           const HelixOccupancy* occ,
                                           const Eigen::Isometry3d& robot_pose,
                                           const std::vector<HelixCandidate>& unscored,
                                           HelixTierStats* tier_stats = nullptr) const;

    /**
     * @brief Rank scored candidates and build the final goal list.
     *
     * 1. Candidates with a non-finite pose or score are discarded.
     * 2. Sort by score (descending); ties by type, target landmark id, x, y,
     *    z, yaw (all ascending).
     * 3. Preemption: a LOOP_CLOSURE candidate moves to slot 0. With
     *    @p active_lc_landmark >= 0 only the candidate of that landmark
     *    qualifies; with -1 the best-ranked LOOP_CLOSURE candidate does.
     * 4. A candidate within dedup_dist and dedup_yaw of an earlier one in
     *    the list is dropped.
     * 5. Trim to max_goals.
     */
    std::vector<HelixCandidate> arbitrate(std::vector<HelixCandidate> scored,
                                          int active_lc_landmark = -1,
                                          HelixPlanStats* stats = nullptr) const;

    /// Type prior added to the utility.
    double typeBonus(HelixGoalType type) const;

    /// P4 ring radii [m]: frontier_standoff_factors x sensor range, in list
    /// order; if that gives none, frontier_standoff_factor x sensor range.
    std::vector<double> frontierStandoffRadii() const;

    /// The coarse map level: every coarse cell (edge coarse_factor x map
    /// resolution, origin 0) that holds at least one observed fine cell with
    /// a finite vacuity. Sorted by key. Independent of the insertion order.
    static std::vector<HelixCoarseCell> coarseCells(const HelixMapView& map, int coarse_factor);

    /**
     * @brief P3 clusters. Seeds are the coarse cells with vacuity >
     *        tau_vacuity, ordered by descending vacuity then key, clustered
     *        with greedyCluster(cluster_radius, min_cluster_size,
     *        max_clusters), weights = vacuity.
     * @param num_seeds  optional: number of seed cells
     */
    std::vector<HelixCluster> clusterVacuity(const HelixMapView& map,
                                             size_t* num_seeds = nullptr) const;

    /**
     * @brief P4 clusters of frontier voxels.
     *
     * With @p occ: occ->frontierVoxels(robot_z + frontier_z_below,
     * robot_z + frontier_z_above). Without: the legacy surface rule
     * map.frontierCells(frontier_free_cost) at any height. Clustered with
     * greedyCluster(frontier_cluster_radius, min_frontier_cluster,
     * max_clusters).
     * @param num_frontier_cells  optional: number of frontier voxels
     * @param legacy_used         optional: true if the legacy rule ran
     */
    std::vector<HelixCluster> clusterFrontiers(const HelixMapView& map,
                                               const HelixOccupancy* occ,
                                               double robot_z,
                                               size_t* num_frontier_cells = nullptr,
                                               bool* legacy_used = nullptr) const;

    /**
     * @brief Greedy single-pass clustering in the given point order.
     *
     * Each point joins the first cluster whose seed is within @p radius,
     * else it seeds a new cluster. Clusters with fewer than @p min_size
     * members are dropped; the rest are ordered by size (descending, ties
     * in creation order) and trimmed to @p max_clusters (<= 0: no limit).
     * @param weights  one per point for a weighted centroid, or empty
     */
    static std::vector<HelixCluster> greedyCluster(const std::vector<Eigen::Vector3d>& points,
                                                   const std::vector<double>& weights,
                                                   double radius,
                                                   int min_size,
                                                   int max_clusters);

    /**
     * @brief @p count poses on a horizontal ring around @p target.
     *
     * Sample i is at angle 2 pi i / count, at (target.xy + radius (cos, sin),
     * @p z), with yaw facing the target. With radius 0 the samples are
     * @p count headings at the target itself.
     */
    static std::vector<Eigen::Isometry3d> ringViewpoints(const Eigen::Vector3d& target,
                                                         double radius,
                                                         double z,
                                                         int count);

    /// Pose at @p position with yaw facing @p target (boresight +X, level).
    static Eigen::Isometry3d lookAt(const Eigen::Vector3d& position,
                                    const Eigen::Vector3d& target);

    /// Largest diagonal entry of the landmark's position covariance [m^2].
    static double maxPositionVariance(const HelixLandmark& landmark);

    /// Ranking order used by arbitrate(): true if @p a goes before @p b.
    static bool rankedBefore(const HelixCandidate& a, const HelixCandidate& b);

private:
    /// State kept between cycles.
    struct LcState {
        bool active = false;
        uint32_t landmark_id = 0;
        Eigen::Isometry3d viewpoint = Eigen::Isometry3d::Identity();
        double activated_at = 0.0;
        std::map<uint32_t, double> completed_at;  ///< cooldown start per landmark
        bool has_time = false;
        double last_time = 0.0;
    };

    std::vector<HelixCandidate> planImpl(const HelixMapView& map,
                                         const HelixOccupancy* occ,
                                         const Eigen::Isometry3d& robot_pose,
                                         const HelixLandmarkList& landmarks,
                                         double now_sec,
                                         LcState& lc,
                                         HelixPlanStats* stats) const;

    /// Completion test of the active goal; updates @p lc.
    HelixLcEnd updateLoopClosure(LcState& lc,
                                 const Eigen::Isometry3d& robot_pose,
                                 const HelixLandmarkList& landmarks,
                                 double now_sec) const;

    std::vector<HelixCandidate> loopClosureCandidatesFor(const LcState& lc,
                                                         const Eigen::Isometry3d& robot_pose,
                                                         const HelixLandmarkList& landmarks,
                                                         double now_sec) const;

    bool inCooldown(const LcState& lc, uint32_t landmark_id, double now_sec) const;

    HelixPlannerConfig config_;
    HelixUtility utility_;
    LcState lc_;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_PLANNER_H
