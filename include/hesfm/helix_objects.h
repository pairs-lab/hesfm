/**
 * @file helix_objects.h
 * @brief HELIX sparse object landmark layer (ROS-free, Eigen only).
 *
 * Three parts, all in the planner's map frame:
 *
 *  1. HelixObjectDetector  per-frame instance extraction from a labelled
 *     point cloud: voxel-hash 26-connected components per object class,
 *     a gravity-aligned shape fit, a DST class opinion and a depth-camera
 *     measurement covariance R.
 *
 *  2. HelixObjectMap  tracker + filter + class fusion. Detections are
 *     assigned to landmarks with a Kuhn-Munkres (Hungarian) solver on the
 *     squared Mahalanobis distance, fused with a Joseph-form EKF position
 *     update and Dempster's rule for the class opinion.
 *
 *  3. Covariance growth between sightings. A static landmark filter in the
 *     world frame can only shrink, so the loop-closure trigger of the
 *     planner (max diag of the position covariance > tau_lc) would never
 *     fire. The map therefore publishes
 *
 *         P_j(t) = P_j_plus + D_j(t)
 *
 *     where P_j_plus is the filtered covariance at the last association and
 *     D_j is the odometry drift accumulated since then, per increment k:
 *
 *         D_j     += Q_k + s2psi_k * J_k J_k^T
 *         J_k      = z_hat x (mu_j - p_k)
 *         Q_k      = diag(q_xy Ds, q_xy Ds, q_z (Ds + |Dz|)) + q_t Dt I
 *         s2psi_k  = q_psi_s Ds + q_psi_r |Dpsi| + q_psi_t Dt
 *
 *     (Ds planar distance, Dz height change, Dpsi yaw change, Dt duration of
 *     the increment, p_k robot position). P_j(t) is the covariance of the
 *     landmark RELATIVE to the current robot pose expressed in map axes; it
 *     is not a world-frame marginal. Re-observing the landmark resets D_j.
 *
 *  4. Loop-closure correction (HelixObjectMapConfig::loop_closure_mode). A
 *     re-observation has the innovation nu = z - mu and S = P_plus + D + R.
 *     nu splits exactly into three shares:
 *
 *         P_plus S^-1 nu   error of the stored landmark
 *         D      S^-1 nu   odometry drift accumulated since the last sighting
 *         R      S^-1 nu   noise of this measurement
 *
 *     MOVE_LANDMARK (default) moves the landmark by the first two shares:
 *     the landmark is re-anchored to the drifted robot frame and the robot
 *     pose is left alone. CORRECT_ROBOT gives the landmark only its own
 *     share and reports the drift share as a correction of the robot
 *     position, which the caller must subtract from its pose estimate.
 *
 * Conventions:
 *  - Every detection centroid is in the map frame, computed by the caller
 *    with the robot's ESTIMATED pose (never the sensor frame).
 *  - Dimensions are always FULL extents: cuboid (l, w, h) with l >= w along
 *    the yaw axes, cylinder (2r, 2r, h), ellipsoid (2a, 2b, 2c).
 *  - Shapes are gravity aligned: the only rotation is a yaw about +z, so
 *    every shape rotation is proper (det = +1).
 *  - All numeric defaults are documented PLACEHOLDERS. They must be
 *    calibrated on the real sensor and odometry before any number that
 *    depends on them is reported.
 *  - Nothing here is thread safe; the caller serialises access.
 *  - All outputs are deterministic: no randomness, and no hash-map
 *    iteration order reaches an output.
 */

#ifndef HESFM_HELIX_OBJECTS_H
#define HESFM_HELIX_OBJECTS_H

#include "hesfm/helix_types.h"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace hesfm {

// =============================================================================
// Class opinion (DST masses over the singleton classes plus Theta)
// =============================================================================

/**
 * @brief Dempster-Shafer class opinion: one mass per class plus the mass of
 *        the whole frame Theta (vacuity). A valid opinion sums to 1.
 */
struct HelixClassOpinion {
    /// Singleton masses, index = class id.
    std::vector<double> masses;
    /// m(Theta): mass that supports no class in particular.
    double vacuity = 1.0;

    HelixClassOpinion() = default;
    /// Vacuous opinion over num_classes classes.
    explicit HelixClassOpinion(int num_classes);

    /// Vacuous opinion (all mass on Theta).
    static HelixClassOpinion vacuous(int num_classes);
    /// `mass` on one class, the rest on Theta. mass is clamped to [0,1].
    static HelixClassOpinion simple(int num_classes, int class_id, double mass);

    int numClasses() const { return static_cast<int>(masses.size()); }
    /// Mass of class c (0 when c is out of range).
    double mass(int c) const;
    /// Sum of all singleton masses plus the vacuity (1 for a valid opinion).
    double total() const;
    /// Class with the largest mass; the lowest id wins a tie. -1 when every
    /// singleton mass is zero.
    int dominantClass() const;
    /// Mass of the dominant class (0 when there is none).
    double confidence() const;
    /// Clamp negatives to 0 and rescale so that total() == 1. An all-zero or
    /// non-finite opinion becomes vacuous.
    void normalize();
};

/**
 * @brief Dempster's rule of combination for two class opinions.
 *
 *   m(c)     = [a_c b_c + a_c b_T + a_T b_c] / (1 - K)
 *   m(Theta) = a_T b_T / (1 - K)
 *   K        = sum_{c != d} a_c b_d        (conflict)
 *
 * A vacuous opinion is the neutral element and the result always sums to 1.
 * Opinions of different sizes are padded with zeros. On total conflict
 * (K >= 1 - 1e-12) the rule is undefined: `a` is returned unchanged.
 *
 * @param conflict  optional output: K in [0,1].
 */
HelixClassOpinion dempsterCombine(const HelixClassOpinion& a,
                                  const HelixClassOpinion& b,
                                  double* conflict = nullptr);

// =============================================================================
// Assignment (Kuhn-Munkres)
// =============================================================================

/**
 * @brief Optimal assignment on a rectangular cost matrix (Kuhn-Munkres with
 *        potentials, O(min(R,C)^2 max(R,C))).
 *
 * Assigns min(rows, cols) pairs so that the summed cost is minimal. Costs
 * must be finite; non-finite or huge entries are clamped to 1e12.
 *
 * @param cost        rows x cols cost matrix.
 * @param total_cost  optional output: summed cost of the assigned pairs.
 * @return for each row the assigned column, or -1 when the row is unassigned
 *         (only possible when rows > cols).
 */
std::vector<int> solveAssignment(const Eigen::MatrixXd& cost,
                                 double* total_cost = nullptr);

// =============================================================================
// Shape fitting
// =============================================================================

/// Result of a gravity-aligned shape fit.
struct HelixShapeFit {
    bool valid = false;
    HelixShape shape = HelixShape::ELLIPSOID;
    /// Geometric centre of the fitted primitive (not the point centroid).
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    /// Full extents, see the file header.
    Eigen::Vector3d dimensions = Eigen::Vector3d::Zero();
    /// Yaw about +z in [0, pi). 0 for a cylinder.
    double yaw = 0.0;
    /// Rz(yaw): shape axes in the map frame. Always a proper rotation.
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
};

/**
 * @brief Fit one gravity-aligned primitive to a point set.
 *
 *  - CUBOID:    minimum-area rectangle of the xy convex hull + z extent.
 *  - CYLINDER:  vertical axis through the centre of that rectangle,
 *               2r = mean of the two rectangle sides, h = z extent.
 *  - ELLIPSOID: yaw from the 2D PCA of the xy coordinates, axis lengths =
 *               extents along the PCA axes and along z.
 *
 * Never returns NaN. valid = false only for an empty or non-finite input.
 * Every dimension is floored at min_dimension.
 */
HelixShapeFit fitGravityAlignedShape(const std::vector<Eigen::Vector3d>& points,
                                     HelixShape shape,
                                     double min_dimension = 0.02);

// =============================================================================
// Detection
// =============================================================================

/// One object instance measured in one frame.
struct ObjectDetection {
    /// Centroid in the MAP frame (computed with the robot's estimated pose).
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    /// 3x3 measurement covariance of the centroid [m^2], map axes.
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity() * 1e-2;

    /// Dominant class id (-1 unknown) and the full class opinion.
    int class_id = -1;
    HelixClassOpinion opinion;

    /// Number of points of the cluster.
    int num_points = 0;

    /// Gravity-aligned shape: type, full extents [m] and yaw [rad].
    HelixShape shape = HelixShape::ELLIPSOID;
    Eigen::Vector3d dimensions = Eigen::Vector3d::Zero();
    double yaw = 0.0;
};

/// Parameters of HelixObjectDetector. Class ids are in the MAP class space
/// (defaults: the 13-class compact indoor space of hesfm_params.yaml:
/// wall 0, floor 1, cabinet 2, chair 3, table 4, door 5, window 6, desk 7,
/// ceiling 8, tv 9, paper 10, person 11, other 12).
struct HelixObjectDetectorConfig {
    /// Size of the opinion's mass vector. Labels outside [0, num_classes)
    /// are ignored.
    int num_classes = 13;

    /// Classes that may form object landmarks.
    std::vector<int> object_classes = {2, 3, 4, 5, 6, 7, 9};
    /// Classes that are NEVER objects, even when listed above.
    std::vector<int> structural_classes = {0, 1, 8};
    /// Classes clustered together as one object (e.g. table + desk). The
    /// opinion then splits its mass by each class's share of the evidence.
    std::vector<std::vector<int>> merge_groups = {{4, 7}};

    /// Shape per class. A class in neither list is fitted automatically:
    /// cylinder when it is round and tall, ellipsoid otherwise.
    std::vector<int> cuboid_classes = {2, 3, 4, 5, 6, 7, 9};
    std::vector<int> cylinder_classes = {};
    /// Automatic cylinder rule: w/l >= cylinder_aspect_min (xy aspect near
    /// 1) and h/l >= cylinder_height_ratio (tall).
    double cylinder_aspect_min = 0.8;
    double cylinder_height_ratio = 2.0;

    /// Clustering voxel [m]; two points join one cluster when their voxels
    /// are 26-connected.
    double cluster_voxel = 0.1;
    /// Smallest cluster kept [points].
    int min_points = 30;
    /// Points outside [min_range, max_range] from the sensor are dropped [m].
    double min_range = 0.3;
    double max_range = 6.0;

    /// Floor of the detection vacuity m(Theta): one frame never gives a
    /// dogmatic opinion.
    double theta_min = 0.1;

    /// Depth-camera noise model (placeholders, D455-like):
    ///   sigma_l = sigma_l0 + k_l d      lateral  [m]
    ///   sigma_d = sigma_d0 + k_d d^2    along the viewing ray [m]
    double sigma_l0 = 0.01;
    double k_l = 0.005;
    double sigma_d0 = 0.01;
    double k_d = 0.005;
    /// Partial-view term: a front-face-only view biases the centroid along
    /// the viewing ray. Adds (kappa_p * h_ray)^2 v v^T, with h_ray the
    /// cluster's extent along the ray.
    double kappa_p = 0.25;

    /// Floor of every shape dimension [m].
    double min_dimension = 0.02;
};

/**
 * @brief Dependency-free object instance extraction from one labelled frame.
 */
class HelixObjectDetector {
public:
    HelixObjectDetector();
    explicit HelixObjectDetector(const HelixObjectDetectorConfig& config);

    const HelixObjectDetectorConfig& config() const { return config_; }

    /// True when `class_id` can form an object (listed and not structural).
    bool isObjectClass(int class_id) const;

    /**
     * @brief Extract the object instances of one frame.
     *
     * @param points         point positions in the MAP frame.
     * @param labels         class id per point (same size as points).
     * @param vacuity        optional vacuity per point in [0,1]; empty means
     *                       0 for every point (the theta_min floor applies).
     * @param sensor_origin  sensor position in the map frame.
     * @return detections ordered by (smallest class id of the cluster's
     *         group, smallest voxel index of the cluster). Empty when the
     *         input sizes do not match.
     *
     * The centroid is the mean of the cluster's points.
     */
    std::vector<ObjectDetection> detect(
        const std::vector<Eigen::Vector3d>& points,
        const std::vector<int>& labels,
        const std::vector<double>& vacuity,
        const Eigen::Vector3d& sensor_origin) const;

    /**
     * @brief Depth-camera measurement covariance of a centroid.
     *
     *   R = U diag(sigma_l^2, sigma_l^2, sigma_d^2) U^T + (kappa_p h_ray)^2 v v^T
     *
     * with d the range, v the unit viewing ray and U an orthonormal basis
     * whose third axis is v.
     */
    Eigen::Matrix3d measurementCovariance(const Eigen::Vector3d& centroid,
                                          const Eigen::Vector3d& sensor_origin,
                                          double h_ray) const;

private:
    HelixObjectDetectorConfig config_;
    /// group id per class (-1 = not an object class); group id = smallest
    /// class id of the group.
    std::vector<int> class_group_;
    std::vector<uint8_t> is_cuboid_;
    std::vector<uint8_t> is_cylinder_;
};

// =============================================================================
// Landmark map
// =============================================================================

/// Life-cycle state of a tracked landmark.
enum class HelixTrackState : uint8_t {
    TENTATIVE = 0,  ///< fewer than min_observations associations
    CONFIRMED = 1,  ///< published
    STALE = 2,      ///< confirmed, then missed while in view; not published
};

/// Sensor pose and field of view used for miss handling.
/// Axes of `rotation` (sensor to map): +x forward, +y left, +z up.
struct HelixSensorView {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    double horizontal_fov = 1.518;  ///< full angle [rad] (~87 deg)
    double vertical_fov = 1.012;    ///< full angle [rad] (~58 deg)
    /// Range band in which an object is expected to be detected [m]. Keep it
    /// inside the detector's [min_range, max_range].
    double min_range = 0.5;
    double max_range = 3.0;

    /// View of a level sensor at `position` looking along `yaw`.
    static HelixSensorView fromYaw(const Eigen::Vector3d& position, double yaw);
    /// View from a camera OPTICAL frame (+z forward, +x right, +y down).
    static HelixSensorView fromOptical(const Eigen::Vector3d& position,
                                       const Eigen::Matrix3d& R_map_optical);

    /// True when p is inside the range band and the field of view, each
    /// shrunk by the given margins.
    bool contains(const Eigen::Vector3d& p, double angle_margin = 0.0,
                  double range_margin = 0.0) const;
};

/// Optional veto for miss handling: return false when the landmark cannot be
/// seen from the current view (e.g. it is occluded). Called only for
/// landmarks that are inside the range and the field of view.
using HelixVisibilityFn = std::function<bool(const HelixLandmark&)>;

/// Full internal state of one landmark.
struct HelixObjectTrack {
    uint32_t id = 0;
    HelixTrackState state = HelixTrackState::TENTATIVE;

    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    /// Filtered covariance at the last association (P_j_plus).
    Eigen::Matrix3d P = Eigen::Matrix3d::Identity();
    /// Drift accumulated since the last association (D_j).
    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();

    HelixClassOpinion opinion;

    HelixShape shape = HelixShape::ELLIPSOID;
    Eigen::Vector3d dimensions = Eigen::Vector3d::Zero();
    double yaw = 0.0;
    /// Number of fused detections per shape type; `shape` is the most
    /// frequent one (the lowest enum value wins a tie).
    std::array<uint32_t, 3> shape_votes = {{0, 0, 0}};

    /// Fused detections, the creating one included.
    uint32_t num_observations = 0;
    /// In-view misses since the creation.
    uint32_t num_misses = 0;
    /// In-view misses since the last association.
    uint32_t consecutive_misses = 0;
    /// Existence log-odds (hits raise it, in-view misses lower it).
    double existence_logodds = 0.0;

    double first_seen = 0.0;
    /// Time of the last fused detection [s].
    double last_seen = 0.0;
    /// Time of the last counted miss [s] (-inf when none).
    double last_miss = 0.0;
    /// Odometer reading at the last fused detection [m].
    double odometer_at_seen = 0.0;

    /// Published covariance P + D.
    Eigen::Matrix3d publishedCovariance() const { return P + D; }
};

/// What a re-observation does with the drift share of the innovation.
enum class HelixLoopClosureMode : uint8_t {
    /// The landmark absorbs the drift share (it is re-anchored to the drifted
    /// robot frame). The robot pose is never corrected. Used by the live node.
    MOVE_LANDMARK = 0,
    /// The landmark receives only its own share; the drift share is reported
    /// in HelixObjectUpdateResult::robot_correction. One correction per
    /// update() call, taken from the ANCHOR: the fused association with the
    /// largest drift (max diagonal of D; the first in detection order wins a
    /// tie). See HelixObjectMap::update.
    CORRECT_ROBOT = 1,
};

/// Parameters of HelixObjectMap.
struct HelixObjectMapConfig {
    // ---- drift growth (placeholders; calibrate on the real odometry) ------
    double q_xy = 0.01;      ///< planar position drift [m^2 / m]
    double q_z = 0.0025;     ///< vertical position drift [m^2 / m]
    double q_psi_s = 3e-4;   ///< yaw drift per distance [rad^2 / m]
    double q_psi_r = 1e-3;   ///< yaw drift per rotation [rad^2 / rad]
    double q_t = 0.0;        ///< position drift per time [m^2 / s]
    double q_psi_t = 0.0;    ///< yaw drift per time [rad^2 / s]
    /// Odometry increments longer than this are rejected (pose jumps) [m].
    double max_step_m = 1.0;

    // ---- association ---------------------------------------------------------
    /// Gate on the squared Mahalanobis distance (chi-square, 3 dof, 99 %).
    double chi2_gate = 11.34;
    /// Extra Euclidean cap on the innovation [m]; <= 0 disables it.
    double max_association_distance = 0.0;
    /// Require the detection class to equal the landmark's dominant class or
    /// to share a merge group with it.
    bool require_class_match = true;
    std::vector<std::vector<int>> merge_groups = {{4, 7}};

    // ---- filter --------------------------------------------------------------
    /// Floor of every eigenvalue of P is sigma_min^2 [m].
    double sigma_min = 0.03;
    /// A landmark is fused at most once per interval [s]; consecutive frames
    /// from one viewpoint are correlated. The same interval limits misses.
    double min_update_interval = 0.2;
    /// Detections (the creating one included) before a landmark is confirmed.
    int min_observations = 2;
    /// Weight of a new detection in the dimension / yaw smoothing, (0,1].
    double shape_smoothing = 0.3;
    /// Floor of a landmark's vacuity after fusion, so that the class belief
    /// stays revisable (Dempster's rule cannot leave a dogmatic belief).
    double class_theta_floor = 0.01;
    /// An unmatched detection whose centroid lies inside the box of an
    /// existing class-compatible landmark, inflated by this margin [m], is a
    /// partial view of that landmark: it creates no new landmark and the
    /// landmark gets no miss. < 0 disables the test.
    double birth_overlap_margin = 0.05;

    // ---- existence / misses ----------------------------------------------------
    double logodds_hit = 0.85;    ///< added per fused detection
    double logodds_miss = 0.4;    ///< subtracted per in-view miss
    double logodds_min = -3.0;
    double logodds_max = 3.5;
    /// A confirmed landmark is STALE below this (= existence 0.2).
    double stale_logodds = -1.386;
    /// A TENTATIVE landmark is removed after this many in-view misses in a
    /// row (0 keeps it for ever). Confirmed landmarks are never removed.
    int tentative_max_misses = 5;
    /// A landmark must be this far inside the field of view / range band of
    /// the view before a miss counts [rad], [m].
    double view_angle_margin = 0.087;
    double view_range_margin = 0.25;

    // ---- events ----------------------------------------------------------------
    /// An association is flagged loop_closure when the max diagonal of D
    /// just before the reset exceeds this [m^2].
    double loop_closure_drift_var = 0.25;

    // ---- loop-closure correction ------------------------------------------------
    HelixLoopClosureMode loop_closure_mode = HelixLoopClosureMode::MOVE_LANDMARK;
    /// CORRECT_ROBOT only: an association can be the anchor only when the max
    /// diagonal of its drift D exceeds this [m^2]. A frame without an anchor
    /// is fused as in MOVE_LANDMARK mode. 0 corrects on every re-observation
    /// that has any drift; loop_closure_drift_var corrects on loop closures
    /// only (useful when the detection noise R is not calibrated: with a
    /// small D the innovation is mostly detection noise).
    double correct_robot_min_drift_var = 0.0;
};

/// One fused detection, reported by HelixObjectMap::update.
struct HelixAssociationEvent {
    uint32_t landmark_id = 0;
    /// Index of the detection in the vector passed to update().
    int detection_index = -1;
    /// z - mu_minus in the map frame [m].
    Eigen::Vector3d innovation = Eigen::Vector3d::Zero();
    /// Innovation covariance S = P_plus + D + R.
    Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
    /// Drift D just before the reset.
    Eigen::Matrix3d D_before = Eigen::Matrix3d::Zero();
    /// innovation^T S^-1 innovation.
    double mahalanobis2 = 0.0;
    /// Max diagonal of D just before the reset [m^2].
    double max_drift_var = 0.0;
    /// Max diagonal of the published covariance P + D just before the update.
    double max_published_var = 0.0;
    /// max_drift_var > loop_closure_drift_var.
    bool loop_closure = false;
    /// Landmark is CONFIRMED after this update.
    bool confirmed = false;

    // ---- split of the innovation -------------------------------------------------
    // landmark_share + robot_share + measurement_share == innovation.
    /// Part applied to the landmark position by the filter update.
    Eigen::Vector3d landmark_share = Eigen::Vector3d::Zero();
    /// Part attributed to the robot's odometry drift (always zero in
    /// MOVE_LANDMARK mode). For the anchor it is D S^-1 nu.
    Eigen::Vector3d robot_share = Eigen::Vector3d::Zero();
    /// Part left as measurement noise.
    Eigen::Vector3d measurement_share = Eigen::Vector3d::Zero();
    /// Anchor only: covariance of the drift that is left after the
    /// correction, D - D S^-1 D. Zero for every other event.
    Eigen::Matrix3d robot_share_cov = Eigen::Matrix3d::Zero();
    /// True for the association the robot correction was taken from.
    bool anchor = false;
    /// CORRECT_ROBOT, non-anchor landmarks: shift applied to the landmark
    /// before its own update, because it was mapped in a drifted frame (see
    /// HelixObjectMap::update). Zero otherwise.
    Eigen::Vector3d prior_shift = Eigen::Vector3d::Zero();
};

/// Outcome of one HelixObjectMap::update call.
struct HelixObjectUpdateResult {
    /// One event per fused detection, in detection order.
    std::vector<HelixAssociationEvent> events;
    /// Landmark id each detection went to (matched, rate limited or newly
    /// created); -1 for a rejected (non-finite) detection.
    std::vector<int64_t> detection_landmark;
    std::vector<uint32_t> new_ids;      ///< landmarks created
    std::vector<uint32_t> missed_ids;   ///< in-view misses counted
    std::vector<uint32_t> stale_ids;    ///< landmarks that became STALE
    std::vector<uint32_t> removed_ids;  ///< tentative landmarks removed
    /// Matched detections skipped by min_update_interval.
    int num_rate_limited = 0;
    /// Unmatched detections inside an existing landmark's box that created
    /// no landmark (birth_overlap_margin); their detection_landmark is -1.
    int num_suppressed_births = 0;

    // ---- CORRECT_ROBOT mode only ---------------------------------------------------
    /// True when an anchor association gave a robot correction.
    bool has_robot_correction = false;
    /// Drift attributed to the robot [m], map axes. The caller subtracts it
    /// from its position estimate; detections of later frames must be
    /// computed with the corrected pose.
    Eigen::Vector3d robot_correction = Eigen::Vector3d::Zero();
    /// Covariance of the drift left after the correction, D - D S^-1 D.
    Eigen::Matrix3d robot_correction_cov = Eigen::Matrix3d::Zero();
    /// Landmark the correction was taken from.
    uint32_t robot_correction_landmark = 0;
};

/**
 * @brief Sparse object landmark map: tracker, EKF, class fusion and the
 *        drift-growth model that feeds the planner's loop-closure trigger.
 */
class HelixObjectMap {
public:
    HelixObjectMap();
    explicit HelixObjectMap(const HelixObjectMapConfig& config);

    const HelixObjectMapConfig& config() const { return config_; }

    /// Remove every landmark and reset the odometer and the id counter.
    void clear();

    // ---- drift growth ----------------------------------------------------------

    /**
     * @brief Distance model: add the drift of one odometry increment to
     *        every landmark.
     *
     * @param robot_position  p_k, robot position at the increment [map].
     * @param delta_position  translation of the increment [map axes, m].
     * @param delta_yaw       yaw change of the increment [rad].
     * @param dt              duration of the increment [s].
     * @return false (nothing changed) when the input is not finite or the
     *         translation is longer than max_step_m.
     */
    bool addOdometryIncrement(const Eigen::Vector3d& robot_position,
                              const Eigen::Vector3d& delta_position,
                              double delta_yaw, double dt);

    /**
     * @brief Covariance model: for an odometry source that reports its own
     *        covariance. Adds D_j += dSigma_pp + dsigma_psi2 * J J^T.
     *
     * @param dSigma_pp       increment of the 3x3 position covariance; it is
     *                        symmetrised and clamped to PSD.
     * @param dsigma_psi2     increment of the yaw variance; clamped to >= 0.
     * @param robot_position  p_k, robot position at the increment [map].
     * @param distance_m      path length of the increment, for the odometer.
     * @return false when the input is not finite or distance_m > max_step_m.
     */
    bool addOdometryCovarianceIncrement(const Eigen::Matrix3d& dSigma_pp,
                                        double dsigma_psi2,
                                        const Eigen::Vector3d& robot_position,
                                        double distance_m = 0.0);

    /// Total path length of the accepted increments [m].
    double odometer() const { return odometer_; }

    // ---- measurement update ------------------------------------------------------

    /**
     * @brief Associate and fuse one frame of detections, then handle misses.
     *
     * CORRECT_ROBOT mode. The anchor association (largest drift D among the
     * fused ones) gives the robot correction c = D S^-1 nu; the anchor
     * landmark moves by P_plus S^-1 nu only. A landmark that was last seen
     * AFTER the anchor was mapped in a frame that had already drifted, so it
     * is first shifted by -w c, with w the share of the anchor's drift path
     * that had been travelled at its own last sighting
     * (w = (s_j - s_a) / (s_now - s_a) on the odometer, clamped to [0,1]).
     * The other detections of the frame are then fused as usual against the
     * corrected robot position (innovation nu_j - (1 - w_j) c). Hence K
     * landmarks seen in one frame give ONE correction, not K. The published
     * covariance P + D after the update is the same in both modes.
     *
     * @param detections  detections of this frame (map frame).
     * @param now_sec     frame time [s].
     * @param view        sensor pose and field of view at this frame.
     * @param visible     optional veto, see HelixVisibilityFn.
     */
    HelixObjectUpdateResult update(const std::vector<ObjectDetection>& detections,
                                   double now_sec, const HelixSensorView& view,
                                   const HelixVisibilityFn& visible = nullptr);

    /// Same without miss handling (no landmark loses existence).
    HelixObjectUpdateResult update(const std::vector<ObjectDetection>& detections,
                                   double now_sec);

    // ---- output ------------------------------------------------------------------

    /// CONFIRMED (non-stale) landmarks sorted by id, with the published
    /// covariance P + D.
    HelixLandmarkList landmarks() const;

    /// Every landmark (tentative and stale included), sorted by id.
    const std::vector<HelixObjectTrack>& tracks() const { return tracks_; }

    /// Landmark by id, or nullptr.
    const HelixObjectTrack* findTrack(uint32_t id) const;

    /// Planner view of one track (published covariance, class, shape, ...).
    HelixLandmark toLandmark(const HelixObjectTrack& track) const;

    size_t size() const { return tracks_.size(); }
    size_t numConfirmed() const;

private:
    HelixObjectUpdateResult updateImpl(const std::vector<ObjectDetection>& detections,
                                       double now_sec, const HelixSensorView* view,
                                       const HelixVisibilityFn& visible);
    bool classCompatible(int landmark_class, int detection_class) const;
    void addDrift(const Eigen::Matrix3d& Q, double s2psi,
                  const Eigen::Vector3d& robot_position);

    HelixObjectMapConfig config_;
    /// Sorted by id (ids only grow).
    std::vector<HelixObjectTrack> tracks_;
    uint32_t next_id_ = 1;
    double odometer_ = 0.0;
};

}  // namespace hesfm

#endif  // HESFM_HELIX_OBJECTS_H
