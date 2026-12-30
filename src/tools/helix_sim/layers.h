/**
 * @file layers.h
 * @brief Shared perception layers of the HELIX teleport simulator: simulated
 *        odometry drift, the free-space layer and the object layer.
 * @author Anonymous Authors
 * @date 2026
 *
 * Every method (HELIX, its ablations and the baselines) runs on the same
 * three layers. They are fed by the rendered frames only.
 *
 * Free space. One HelixOccupancy::integrateScan per frame from the noisy
 * depth returns: every voxel between the sensor and a return is free, the
 * voxel of the return is occupied. A pixel without a return (nothing within
 * camera.range_max, or a dropout) integrates nothing unless
 * LayersConfig::carve_no_return is set, in which case its ray is carved free
 * out to the carve range. With LayersConfig::carve_max_range the pixels
 * whose first surface lies beyond camera.range_max (max-range rays) are
 * carved free out to the carve range, as the library and the live node do
 * with a max-range ray; the rays that leave the mesh still carve nothing.
 *
 * Frames
 *   TRUE frame       the frame of the mesh. The dense map and the free-space
 *                    layer are built with the true pose (the protocol isolates
 *                    planning from localisation), candidate validity and the
 *                    executor work here, and so does every planner.
 *   ESTIMATED frame  what the robot's odometry believes. The estimated pose is
 *                    E = G o T, with T the true pose and G the DRIFT, a planar
 *                    rigid transform (x, y, yaw). The object layer lives in
 *                    this frame: every detection is computed with E.
 *
 * Drift model. Between two frames the robot travels ds metres. The odometry
 * integrates the true relative motion and adds a zero-mean Gaussian error:
 * variance q_xy ds on x and on y, q_psi ds on the yaw, and q_turn |dyaw| more on
 * the yaw when the robot turns by dyaw. So E = (G o T) + noise
 * and G is updated to match. This is the dead-reckoning model behind the
 * covariance growth of hesfm::HelixObjectMap (Q_k + s2psi_k J_k J_k^T). With
 * q = 0, G is the identity and E equals T exactly.
 *
 * Loop closure. The object map runs in CORRECT_ROBOT mode: a re-observation
 * reports the part c of the innovation that is odometry drift. The simulator
 * subtracts the planar part of c from the position of G (E moves toward the
 * truth) and counts the event.
 *
 * Handing landmarks to a planner. A planner works in the true frame, so a
 * landmark p_E of the object layer is mapped back with the inverse of the
 * current drift, p_T = G^-1 p_E, and its covariance is rotated by the yaw of
 * G^-1. This keeps the geometry the robot believes: the landmark is at the
 * same place relative to the robot in both frames. A landmark that was mapped
 * under a different drift is therefore displaced in the true frame by the
 * drift accumulated since its last sighting, which is exactly the error a
 * re-observation removes.
 *
 * Ground truth (the true pose inside FrameObservation, the scene instances)
 * is used here for the metrics only.
 */

#ifndef HESFM_HELIX_SIM_LAYERS_H
#define HESFM_HELIX_SIM_LAYERS_H

#include "helix_sim/episode.h"
#include "helix_sim/scene.h"
#include "helix_sim/sim_config.h"

#include "hesfm/helix_objects.h"
#include "hesfm/helix_occupancy.h"
#include "hesfm/helix_types.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Odometry drift
// =============================================================================

struct DriftConfig {
    double q_xy = 0.0;   ///< [m^2/m] variance per axis per metre travelled
    double q_psi = 0.0;  ///< [rad^2/m] yaw variance per metre travelled
    double q_turn = 0.0; ///< [rad^2/rad] yaw variance per radian turned
    /// Errors that stay the same during a mission and that no planner models,
    /// drawn once per seed: standard deviations of the scale of the way and of
    /// the turn per metre [rad/m].
    double bias_scale = 0.0;
    double bias_psi = 0.0;

    /// Covariance of the noise of a step of `ds` metres with a turn of `dyaw`.
    /// The turns of a real vehicle count as no way although it drifts a little
    /// in them, so its way can step back, which adds no noise.
    Eigen::Matrix3d step(double ds, double dyaw) const {
        ds = std::max(ds, 0.0);
        return Eigen::Vector3d(q_xy * ds, q_xy * ds, q_psi * ds + q_turn * std::fabs(dyaw)).asDiagonal();
    }
};

/// The protocol drift of a simulator configuration.
DriftConfig driftConfigFrom(const SimConfig& config);

/// A planar rigid transform p -> R(yaw) p + (x, y).
struct PlanarTransform {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;

    Eigen::Vector3d apply(const Eigen::Vector3d& point) const;    ///< z is kept
    Eigen::Vector3d applyInverse(const Eigen::Vector3d& point) const;
    Eigen::Matrix3d rotation() const;                             ///< Rz(yaw)
    /// The same transform as a 3D isometry.
    Eigen::Isometry3d isometry() const;
};

/// Standard normal from two uniforms of `rng` (Box-Muller, cosine branch).
double drawNormal(SimRng& rng);

class OdometryDrift {
public:
    OdometryDrift(const DriftConfig& config, uint64_t seed);

    /// The robot is now at `true_pose`, `path_length` metres into the
    /// episode. Returns the pose estimate. The first call sets the start:
    /// the estimate equals the truth there. Three normals are drawn per call
    /// with noise (a positive distance or turn and a positive q); none otherwise.
    RobotPose advance(const RobotPose& true_pose, double path_length);

    /// Loop closure: move the position estimate by (-cx, -cy).
    void correct(double cx, double cy);

    const DriftConfig& config() const { return config_; }
    /// G: true frame -> estimated frame.
    const PlanarTransform& drift() const { return drift_; }
    const RobotPose& truth() const { return truth_; }
    RobotPose estimate() const;
    /// |estimated - true| position [m] and yaw [rad, signed] right now.
    double positionError() const;
    double yawError() const;
    double distance() const { return distance_; }  ///< [m] travelled with drift applied
    int corrections() const { return corrections_; }

private:
    /// The estimate of the present position becomes `e`, and the heading gains `dyaw`.
    void moveTo(const Eigen::Vector3d& e, double dyaw);

    DriftConfig config_;
    SimRng rng_;
    double scale_ = 0.0;   ///< constant errors of this seed
    double turn_ = 0.0;    ///< [rad/m]
    PlanarTransform drift_;
    RobotPose truth_;
    bool started_ = false;
    double last_path_ = 0.0;
    double distance_ = 0.0;
    int corrections_ = 0;
};

// =============================================================================
// Object layer configuration
// =============================================================================

struct ObjectLayerConfig {
    bool enabled = true;
    hesfm::HelixObjectDetectorConfig detector;
    hesfm::HelixObjectMapConfig map;
    /// Sensor view used for miss handling (see hesfm::HelixSensorView).
    double view_fov_h = 1.518;
    double view_fov_v = 1.012;
    double view_min_range = 0.5;
    double view_max_range = 3.0;
    /// Floors of the map's q_xy and q_psi_s when the simulated drift is 0.
    double q_xy_floor = 1e-4;
    double q_psi_floor = 3e-6;
};

/// Apply one flat key of config/helix_objects.yaml (`value` is YAML text).
/// Keys that only concern the ROS node are accepted and ignored. Returns
/// false with `error` set for an unknown key or a bad value.
bool applyObjectLayerKey(ObjectLayerConfig& config, const std::string& key,
                         const std::string& value, std::string* error = nullptr);

/// The object-layer configuration of a run: the base file (when readable),
/// then SimConfig::objects_overrides, then q_xy and q_psi_s of the map set to
/// the simulated drift (with the floors). With a drift of exactly zero the
/// loop-closure mode is MOVE_LANDMARK: the estimate is the truth and must not
/// be moved.
bool loadObjectLayerConfig(const SimConfig& config, ObjectLayerConfig& out,
                           std::string* error = nullptr);

// =============================================================================
// What a planner gets (PolicyInput::extra)
// =============================================================================

struct PlannerLayers {
    /// Free-space layer, true frame. Never nullptr inside a `run`.
    const hesfm::HelixOccupancy* occupancy = nullptr;
    /// CONFIRMED landmarks of the object layer mapped into the true frame
    /// with the inverse of the current drift (see the file header). Empty
    /// when the object layer is off.
    hesfm::HelixLandmarkList landmarks;
    bool object_layer = false;
    /// The odometry estimate of the robot pose (PolicyInput::pose is the same
    /// pose in the true frame).
    RobotPose estimated_pose;
    /// Where the free-space layer changed since the previous planning step
    /// (what FUEL's SDFMap::getUpdatedBox reports): the bounding box [m, true
    /// frame] of the sensor origins and ray endpoints of every frame
    /// integrated since then, a ray longer than the carve range cut there as
    /// HelixOccupancy::integrateScan cuts it. Every voxel key the layer
    /// touched since the previous step lies in [keyOf(update_box_min),
    /// keyOf(update_box_max)] per axis; a voxel cell may reach up to one voxel
    /// beyond the metric box. false: no frame integrated a ray since the
    /// previous step (the box is then not set).
    bool update_box_valid = false;
    Eigen::Vector3d update_box_min = Eigen::Vector3d::Zero();
    Eigen::Vector3d update_box_max = Eigen::Vector3d::Zero();
    /// [m] how far the free-space layer carves along a ray
    /// (LayersConfig::free_space_max_range); infinity = no limit.
    double free_space_max_range = std::numeric_limits<double>::infinity();
};

// =============================================================================
// The layers of one episode
// =============================================================================

struct LayersConfig {
    DriftConfig drift;
    double free_space_resolution = 0.1;  ///< [m]
    double free_space_max_range = 4.5;   ///< [m] carve range (camera.range_max)
    /// Carve the rays without a depth return free out to the carve range.
    /// false: only the rays with a return are integrated (the protocol; see
    /// SimConfig::free_space_carve_no_return).
    bool carve_no_return = true;
    /// Carve the max-range rays (first surface beyond the camera range) free
    /// out to the carve range; the frames are then traced without a range
    /// limit (SimConfig::free_space_carve_max_range, true in the protocol).
    /// The struct default is the behaviour before the switch.
    bool carve_max_range = false;
    ObjectLayerConfig objects;
    /// A landmark is matched to the nearest ground-truth instance of its
    /// class within this distance [m] (metrics only).
    double landmark_match_radius = 1.0;
    /// One-to-one landmark metric: optimal assignment of confirmed landmarks
    /// to seen ground-truth instances of the same class or merge group whose
    /// centroid is within this distance [m] (metrics only).
    double landmark_assignment_gate = 0.5;
    /// The position error of the estimate is recorded when the executed path
    /// first reaches these lengths [m] (metrics only).
    std::vector<double> drift_report_lengths = {5.0, 10.0, 20.0};
    /// Half height [m] of the band in which frontier voxels are counted for
    /// the diagnostics (the default band of the planner's frontier tier).
    double frontier_band = 0.3;
};

/// Layers of a simulator configuration (drift, carve range, object layer).
bool layersConfigFrom(const SimConfig& config, LayersConfig& out, std::string* error = nullptr);

/// Landmark accuracy against the ground-truth instances (metrics only).
struct LandmarkScore {
    int landmarks = 0;       ///< confirmed landmarks
    int matched = 0;         ///< with a same-class instance within the radius
    double mean_error = 0.0; ///< [m] mean distance of the matched ones, 3D
};

/// One-to-one landmark accuracy (metrics only): the confirmed landmarks
/// (true frame) are assigned to the seen ground-truth instances by the
/// Kuhn-Munkres solver of the object library (hesfm::solveAssignment). A
/// pair is allowed when the instance has the landmark's class or one of its
/// merge group and its centroid is within the gate; the assignment has the
/// most allowed pairs and, among those, the smallest summed distance.
struct LandmarkAssignment {
    double gate = 0.5;           ///< [m]
    int landmarks = 0;           ///< confirmed landmarks
    /// Ground-truth instances of an object class with at least one noise-free
    /// in-range hit (a sensed surface voxel) in the episode.
    int instances_seen = 0;
    int matched = 0;             ///< allowed pairs of the assignment
    double mean_error = 0.0;     ///< [m] mean 3D distance of the pairs, 0 if none
};

/// The assignment behind LandmarkAssignment for given positions and classes.
/// `allowed(i, j)` says whether landmark i may be paired with instance j.
/// Returns, for each landmark, the instance index or -1.
std::vector<int> assignLandmarks(const std::vector<Eigen::Vector3d>& landmarks,
                                 const std::vector<Eigen::Vector3d>& instances, double gate,
                                 const std::function<bool(int, int)>& allowed);

struct LayerStats {
    // ---- free space ----
    std::size_t free_space_voxels = 0;
    /// Frontier voxels of the flight band (robot height +- frontier_band) at
    /// the last planning step, and those of them whose centre is below the
    /// robot height. The camera sees far below the horizon and only a few
    /// degrees above it, so the space under the sensor height is carved
    /// completely and its frontiers are real borders of the explored area,
    /// while above the sensor height the top face of every view frustum is a
    /// frontier as well. A band of real frontiers has about as many voxels
    /// below as above.
    std::size_t frontier_voxels = 0;
    std::size_t frontier_voxels_below = 0;
    /// Max-range and no-hit rays of the frames traced without a range limit
    /// (frames_beyond_range_known of them), summed over those frames.
    long long rays_beyond_range = 0;
    long long rays_no_hit = 0;
    int frames_beyond_range_known = 0;
    // ---- drift ----
    int frames = 0;
    double ate_sum_sq = 0.0;      ///< sum over frames of the squared position error
    double max_position_error = 0.0;
    double final_position_error = 0.0;
    double final_yaw_error = 0.0;
    /// Position error at the first frame whose path length reaches
    /// LayersConfig::drift_report_lengths[i]; NaN while not reached.
    std::vector<double> error_at_length;
    // ---- object layer ----
    long long object_points = 0;  ///< object-class points given to the detector
    long long detections = 0;
    long long associations = 0;   ///< fused detections
    int loop_closure_events = 0;  ///< associations flagged loop_closure by the map
    int robot_corrections = 0;    ///< frames whose anchor corrected the pose estimate
    double correction_sum = 0.0;  ///< [m] sum of the planar correction lengths
    /// [m] total reduction of the position error by the corrections (negative
    /// when corrections made it worse).
    double correction_gain = 0.0;
    int landmarks_total = 0;      ///< tracks, tentative and stale included
    int landmarks_confirmed = 0;
    double max_published_variance = 0.0;  ///< max over confirmed landmarks, now [m^2]
    double max_published_variance_ever = 0.0;
    // ---- volatile ----
    double ms_free_space = 0.0;
    double ms_objects = 0.0;

    double ate() const { return frames > 0 ? std::sqrt(ate_sum_sq / frames) : 0.0; }
};

class SimLayers : public FrameObserver, public PoseEstimator, public PlanningLayers {
public:
    /// `scene` gives the ground-truth instances for the landmark metric and
    /// may be nullptr. `drift_seed` seeds the odometry noise.
    SimLayers(const LayersConfig& config, uint64_t drift_seed, const Scene* scene = nullptr);

    // ---- PoseEstimator ----
    Eigen::Isometry3d estimate(const RobotPose& true_pose, double path_length) override;

    // ---- FrameObserver ----
    void onFrame(const FrameObservation& observation) override;
    bool wantsRaysBeyondRange() const override { return config_.carve_max_range; }

    // ---- PlanningLayers ----
    void* beforePlan(const PolicyInput& input) override;
    std::string cycleJson() const override;

    const LayersConfig& config() const { return config_; }
    const hesfm::HelixOccupancy& occupancy() const { return occupancy_; }
    const hesfm::HelixObjectMap& objectMap() const { return object_map_; }
    const OdometryDrift& drift() const { return drift_; }
    const LayerStats& stats() const { return stats_; }
    const PlannerLayers& plannerLayers() const { return planner_; }

    /// Confirmed landmarks in the true frame (inverse of the current drift).
    hesfm::HelixLandmarkList landmarksInTrueFrame() const;

    /// Landmarks against the ground-truth instance centroids. With
    /// `true_frame` the landmarks are first mapped with the inverse of the
    /// current drift; without, their estimated-frame positions are used.
    LandmarkScore scoreLandmarks(bool true_frame) const;

    /// The one-to-one landmark metric, true frame (see LandmarkAssignment).
    LandmarkAssignment assignLandmarksToInstances() const;

    /// objectId of every ground-truth instance with a noise-free in-range
    /// hit so far (sorted).
    const std::vector<int>& seenInstances() const { return seen_instances_; }

    /// Configuration and final numbers as one JSON object (deterministic).
    std::string resultJson() const;
    /// Timing as one JSON object (volatile).
    std::string timingJson() const;

private:
    LayersConfig config_;
    const Scene* scene_;
    OdometryDrift drift_;
    hesfm::HelixOccupancy occupancy_;
    hesfm::HelixObjectDetector detector_;
    hesfm::HelixObjectMap object_map_;
    PlannerLayers planner_;
    LayerStats stats_;

    bool has_previous_ = false;
    Eigen::Vector3d previous_position_ = Eigen::Vector3d::Zero();  ///< estimated
    double previous_yaw_ = 0.0;
    double previous_time_ = 0.0;

    std::vector<int> seen_instances_;  ///< sorted objectIds

    /// The update box of the frames since the previous planning step
    /// (PlannerLayers::update_box_valid); reset by beforePlan().
    bool update_box_valid_ = false;
    Eigen::Vector3d update_box_min_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d update_box_max_ = Eigen::Vector3d::Zero();
    void growUpdateBox(const Eigen::Vector3d& point);

    // Scratch buffers, reused between frames.
    std::vector<Eigen::Vector3d> hits_;
    std::vector<Eigen::Vector3d> free_;
    std::vector<Eigen::Vector3d> object_points_;
    std::vector<int> object_labels_;
    std::vector<double> object_vacuity_;
};

/// One landmark of the estimated frame in the true frame: the position is
/// mapped with the inverse of `drift` and the covariance is rotated with it.
hesfm::HelixLandmark landmarkToTrueFrame(const hesfm::HelixLandmark& landmark,
                                         const PlanarTransform& drift);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_LAYERS_H
