/**
 * @file functional.h
 * @brief Continuous functional layer and evidential costmap for HESFM
 * @author Anonymous Authors
 * @date 2026
 *
 * The functional layer reads the
 * task-relevant attributes a planner consumes directly from the evidential
 * semantic state (class probabilities p, fused vacuity u, conflict δ) plus
 * local geometry, replacing hand-coded class→cost tables.
 *
 *   f_trav = Σ_{c∈Y_trav} p^c (1−u)(1−δ)
 *   f_obs  = Σ_{c∈Y_obs}  p^c + λ_u u + λ_δ δ
 *   f_supp = 1[n_z>τ_n] Σ_{c∈Y_supp} p^c (1−u)
 *   f_door = w_sem Σ p^c + w_trav f^trav + w_geo f^geo
 *   C      = w_trav(1−f_trav) + w_obs f_obs + w_unc u
 *                                   + w_conf(1−c) + w_door 1[door=closed]
 *
 * DoorwayReasoner implements the door-state and passage equations.
 */

#ifndef HESFM_FUNCTIONAL_H_
#define HESFM_FUNCTIONAL_H_

#include "hesfm/types.h"
#include "hesfm/config.h"
#include <vector>
#include <set>

namespace hesfm {

/**
 * @brief Derives continuous functional attributes and the evidential costmap
 *        from the per-cell / per-primitive evidential state.
 */
class FunctionalLayer {
public:
    FunctionalLayer();
    explicit FunctionalLayer(const FunctionalConfig& config);
    ~FunctionalLayer() = default;

    // =========================================================================
    // Individual functional attributes
    // =========================================================================

    /**
     * @brief Traversability: rewards a confident,
     *        conflict-free traversable class.
     *        f_trav = Σ_{c∈Y_trav} p^c · (1−u) · (1−δ).
     */
    double traversability(const std::vector<double>& p, double u, double delta) const;

    /**
     * @brief Obstacle risk: rises with obstacle-class
     *        probability AND with uncertainty/conflict, so uncertain regions
     *        are treated as potentially hazardous.
     *        f_obs = Σ_{c∈Y_obs} p^c + λ_u u + λ_δ δ.
     */
    double obstacleRisk(const std::vector<double>& p, double u, double delta) const;

    /**
     * @brief Support surface: near-horizontal geometry
     *        AND a confident support class.
     *        f_supp = 1[n_z>τ_n] · Σ_{c∈Y_supp} p^c · (1−u).
     * @param n_z z-component of the surface normal (1.0 ≈ horizontal up).
     */
    double supportSurface(const std::vector<double>& p, double u, double n_z) const;

    /**
     * @brief Semantic doorway cue: Σ_{c∈C_door} p^c. Combine with traversal
     *        and geometric evidence via DoorwayReasoner::unifiedDoorScore.
     */
    double doorwaySemantic(const std::vector<double>& p) const;

    // =========================================================================
    // Aggregate functional state + evidential costmap
    // =========================================================================

    /**
     * @brief Compute the full functional vector f(x) from the evidential state.
     *
     * @param p           Class probability distribution (posterior mean).
     * @param u           Fused vacuity u(x) ∈ [0,1].
     * @param delta       Conflict mass δ(x) ∈ [0,1].
     * @param n_z         Surface-normal z component (pass 1.0 if unknown).
     * @param door_score  Optional precomputed unified doorway score; if ≤0 the
     *                    semantic cue is used as a fallback.
     */
    FunctionalAttributes compute(const std::vector<double>& p,
                                 double u, double delta,
                                 double n_z = 1.0,
                                 double door_score = 0.0) const;

    /**
     * @brief Functional vector of an opinion (b, u) with sum_c b^c + u = 1.
     *
     * The belief that a cell belongs to a set of classes is the sum of their belief masses, so
     * views that disagree inside the set (dirt or grass, both drivable) cost nothing:
     * f_trav = Bel(Y_trav), f_obs = Bel(Y_obs) + u (what may be an obstacle), f_supp and f_door
     * likewise, and the confidence is the belief in the label.
     */
    FunctionalAttributes computeFromBelief(const std::vector<double>& b, double u,
                                           double n_z = 1.0) const;

    /// Navigation risk 1 - f_trav - a u in [0, 1], a closed door is 1. a is the share of the vacuity that
    /// counts as traversable, 1 - risk_aversion if none is given.
    double risk(const FunctionalAttributes& f, double u, bool door_closed = false, double a = -1.0) const;

    /**
     * @brief Evidential navigation cost. Returns the raw weighted
     *        cost; use costToOccupancy() to map to an occupancy-grid value.
     * @param door_closed True if a closed door covers this cell (DoorwayReasoner).
     */
    double evidentialCost(const FunctionalAttributes& f,
                          double u, double delta,
                          bool door_closed = false) const;

    /**
     * @brief Map a raw evidential cost to an occupancy value in [0,100],
     *        normalised by the sum of costmap weights.
     */
    int8_t costToOccupancy(double cost) const;

    /// Confidence c = clamp(1 − u − δ, 0, 1) (Layer-3 confidence).
    static double confidence(double u, double delta);

    // =========================================================================
    // Configuration
    // =========================================================================

    const FunctionalConfig& getConfig() const { return config_; }
    void setConfig(const FunctionalConfig& config) { config_ = config; }

private:
    FunctionalConfig config_;

    /// Σ_{c∈classes} p^c with bounds checking.
    double sumProb(const std::vector<double>& p, const std::set<int>& classes) const;
};

/**
 * @brief Door-state estimation and passage detection.
 *
 * Operates on plane representations and camera-centre samples; the heavy
 * plane-fitting / trajectory bookkeeping lives in the ROS node, while the
 * geometric decisions are kept here so they are unit-testable.
 */
class DoorwayReasoner {
public:
    DoorwayReasoner();
    explicit DoorwayReasoner(const FunctionalConfig& config);
    ~DoorwayReasoner() = default;

    /**
     * @brief Least-squares plane through a point set (PCA).
     *
     * The normal is the eigenvector of the scatter matrix with the smallest
     * eigenvalue and the plane passes through the centroid, so the returned
     * (n, d) satisfies nᵀx + d = 0 there. An eigenvector's sign is arbitrary,
     * so n is oriented deterministically into the +z hemisphere (ties broken
     * towards +x then +y): n_z is then directly the horizontality measure of
     * the support-surface test, and estimateDoorState() already handles two planes
     * whose normals point in opposite directions.
     *
     * @param center  Receives the centroid of the points, if given.
     * @return false — leaving @p plane untouched — for fewer than three points
     *         or for a degenerate set (coincident or collinear to numerical
     *         precision), where no plane is determined. Callers must fall back
     *         rather than trust an arbitrary normal.
     */
    static bool fitPlane(const std::vector<Vector3d>& points, Plane& plane, Vector3d* center = nullptr);

    /**
     * @brief Estimate the traversal state of a detected door.
     *
     * A closed leaf is parallel to its wall and close to it: the angle between the
     * normals and the distance of the center of the leaf to the plane of the wall are
     * small. The distance is measured at the leaf, because the offsets d of two planes
     * that are not exactly parallel differ more the farther the door is from the origin.
     * If the vacuity exceeds U_door the state is reported as UNKNOWN.
     */
    DoorState estimateDoorState(const Plane& door, const Vector3d& center,
                                const Plane& wall, double vacuity) const;

    /**
     * @brief Detect a wall-plane traversal between two camera centres.
     *
     * Returns true when the signed distances of the two centres to the wall
     * plane have opposite sign, and fills @p crossing with the interpolated
     * crossing point.
     */
    bool detectWallTraversal(const Plane& wall,
                             const Vector3d& c0, const Vector3d& c1,
                             Vector3d& crossing) const;

    /**
     * @brief Validate that a gap has doorway-like dimensions.
     * @param width  Gap width (meters).
     * @param height Gap height (meters).
     */
    bool validateGeometricOpening(double width, double height) const;

    /**
     * @brief Unified doorway score:
     *        f_door = w_sem·p_door + w_trav·f^trav + w_geo·f^geo.
     * @param p_door          Σ_{c∈C_door} p^c (semantic cue).
     * @param traversal_score Normalised traversal evidence ∈ [0,1].
     * @param geometric_score Geometric-opening indicator ∈ [0,1].
     */
    double unifiedDoorScore(double p_door, double traversal_score,
                            double geometric_score) const;

    const FunctionalConfig& getConfig() const { return config_; }
    void setConfig(const FunctionalConfig& config) { config_ = config; }

private:
    FunctionalConfig config_;
};

} // namespace hesfm

#endif // HESFM_FUNCTIONAL_H_
