/**
 * @file episode.h
 * @brief One simulated episode: render -> semantic model -> mapper -> metrics.
 * @author Anonymous Authors
 * @date 2026
 *
 * An Episode owns the mapper, the coverage tracker and the step log of one
 * run. The caller (a planner executor or the human replay) decides where the
 * camera goes and calls observe() once per frame with the cumulative path
 * length and simulated time. finish() computes the path-length integrals and
 * the final semantic evaluation.
 *
 * Outputs
 *   step log   one JSON object per line (pose, path length, simulated time,
 *              C_s, C_m, K, cells, counts, per-stage ms)
 *   result     one JSON document: provenance, protocol, budget, final metrics
 *              and an `aggregate.metrics` block in the layout that
 *              scripts/benchmark/pool_folds.py pools.
 * This header also holds the planner-facing interfaces: FrameObservation and
 * FrameObserver (a perception layer sees every rendered frame), and
 * PolicyInput, Goal and Policy (a planner proposes ranked goals). The
 * executor that turns goals into motion is in executor.h.
 *
 * Everything that can differ between two runs of the same seed (timing, load
 * average, wall clock, output paths) is under the single key "volatile", in
 * the step log and in the result, so two runs compare byte for byte once
 * that key is dropped.
 */

#ifndef HESFM_HELIX_SIM_EPISODE_H
#define HESFM_HELIX_SIM_EPISODE_H

#include "helix_sim/camera.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/metrics.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include <Eigen/Geometry>

#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Frame observers (free-space layer, object layer, ...)
// =============================================================================

/// What one rendered frame gives to a perception layer. The vectors are
/// rebuilt for every frame; an observer that keeps data must copy it.
///
/// Fields marked GROUND TRUTH are for metrics and for scoring a layer, never
/// for a planner: `body_pose`, `origin`, `sensor_rotation`, `gt_label`,
/// `gt_instance`, `true_hits`. The dense map is built with the true pose (the
/// protocol isolates planning); a layer that must live in the estimated frame
/// re-expresses the points with sensorPoints() and `estimated_body_pose`.
struct FrameObservation {
    int frame = 0;             ///< frame counter of the episode, from 0
    int plan_step = 0;         ///< planning step that produced the frame (0 = start frame)
    int frame_in_step = 0;     ///< index of the frame inside its planning step
    double sim_time = 0.0;     ///< [s]
    double path_length = 0.0;  ///< cumulative [m]

    Eigen::Isometry3d body_pose = Eigen::Isometry3d::Identity();            ///< true
    Eigen::Isometry3d estimated_body_pose = Eigen::Isometry3d::Identity();  ///< what a planner knows
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();              ///< true sensor centre, world
    Eigen::Matrix3d sensor_rotation = Eigen::Matrix3d::Identity(); ///< true sensor -> world
    Eigen::Matrix3d mount_rotation = Eigen::Matrix3d::Identity();  ///< sensor -> body
    double range_min = 0.0;    ///< [m] valid range of a return
    double range_max = 0.0;    ///< [m] a return is never farther than this

    // ---- semantic points: the noisy returns the semantic model accepted ----
    int num_classes = 0;
    std::vector<Eigen::Vector3f> points;  ///< measured hit points, world (true pose)
    std::vector<int32_t> pixel;           ///< source pixel of each point
    std::vector<uint8_t> label;           ///< arg max of alpha (lowest id on a tie)
    std::vector<float> alpha;             ///< points.size() * num_classes, Dirichlet parameters
    std::vector<uint8_t> gt_label;        ///< GROUND TRUTH sun37 class, 255 = ignore
    std::vector<int32_t> gt_instance;     ///< GROUND TRUTH objectId, -1 = none

    // ---- geometry ----
    std::vector<Eigen::Vector3f> returns;          ///< every noisy depth return, world
    /// Unit rays with no return, world. A real depth camera reports invalid
    /// depth for them; the free-space layer ignores them unless
    /// LayersConfig::carve_no_return is set.
    std::vector<Eigen::Vector3f> free_directions;
    /// The part of free_directions whose first surface lies beyond
    /// range_max (a max-range ray: free space out to range_max, no depth).
    /// The rest of free_directions leave the mesh. Complete only when
    /// `beyond_range_known` (the frame was traced without a range limit).
    std::vector<Eigen::Vector3f> beyond_range_directions;
    bool beyond_range_known = false;
    std::vector<Eigen::Vector3f> true_hits;        ///< GROUND TRUTH noise-free in-range hits

    /// The frame behind the vectors (valid during onFrame only).
    const RenderedFrame* rendered = nullptr;
    const MapperFrame* mapper_frame = nullptr;

    /// `world_points` in the sensor frame of the true pose.
    std::vector<Eigen::Vector3f> sensorPoints(const std::vector<Eigen::Vector3f>& world_points) const;
};

class FrameObserver {
public:
    virtual ~FrameObserver() = default;
    /// Called once for every rendered frame, after the mapper has fused it.
    virtual void onFrame(const FrameObservation& observation) = 0;
    /// True if the observer needs FrameObservation::beyond_range_directions:
    /// the episode then traces every ray without a range limit (the mapper
    /// input does not change; rendering takes longer).
    virtual bool wantsRaysBeyondRange() const { return false; }
};

/// Fill `out` from a rendered frame and the mapper frame built from it.
/// The step, time and estimated-pose fields are left to the caller.
void buildFrameObservation(const RenderedFrame& frame, const MapperFrame& mapper_frame,
                           const CameraModel& camera, FrameObservation& out);

/// Writes the map after every `every`-th frame (frames 0, every, 2 every, ...:
/// FrameObservation::frame, the "step" of the step log) with writeMapCsv() to
/// mapDumpStepPath(path, frame). It only reads the map, so registering it
/// changes no result (its time counts in the volatile observer time and
/// towards a wall-clock cap). A failed write is counted and the first error
/// kept; the episode goes on.
class MapDumpObserver : public FrameObserver {
public:
    MapDumpObserver(const MapperAdapter& mapper, std::string path, int every);
    void onFrame(const FrameObservation& observation) override;

    int written() const { return written_; }
    int failed() const { return failed_; }
    const std::string& error() const { return error_; }

private:
    const MapperAdapter& mapper_;
    std::string path_;
    int every_;
    int written_ = 0;
    int failed_ = 0;
    std::string error_;
};

// =============================================================================
// Policies
// =============================================================================

/// Seeded 64-bit generator (splitmix64). The only randomness a policy may use.
class SimRng {
public:
    explicit SimRng(uint64_t seed = 0) : state_(seed) {}
    uint64_t next();
    /// Uniform in (0, 1).
    double uniform();
    double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
    /// Uniform in {0, ..., n - 1} (0 when n <= 0).
    int uniformInt(int n);
    /// An independent stream for `stream`; does not advance this generator.
    SimRng fork(uint64_t stream) const;
    uint64_t state() const { return state_; }

private:
    uint64_t state_;
};

/// Seed of the policy stream of one episode: a pure function of its identity.
uint64_t episodeSeed(const std::string& scan, int start_index, uint64_t seed,
                     const std::string& stream);

struct RobotPose {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double yaw = 0.0;  ///< [rad]
};

/// What changed in the map and the free-space layer between two plans
/// (PolicyInput::changes): the frames rendered since the previous plan (all
/// frames before the first one). For a planner that caches what it computed
/// from the map (HELIX's lattice cache).
struct MapChanges {
    struct Frame {
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();               ///< sensor centre, world
        Eigen::Matrix3d sensor_rotation = Eigen::Matrix3d::Identity();  ///< sensor -> world
    };
    std::vector<Frame> frames;  ///< in render order
    /// Unit rays through the four image corners, sensor frame: every pixel ray
    /// lies in their cone.
    std::array<Eigen::Vector3d, 4> corner_rays = {{Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitX(),
                                                   Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitX()}};
    /// [m] a frame changes no free-space voxel farther than this from its
    /// centre (the layer cuts every ray at the camera range).
    double range_max = 0.0;
    /// Centres of the map cells the mapper changed in those frames (its dirty
    /// set: its kernel reaches past the frustum). Every other cell of the map
    /// view, its observation count and view mask included, is as it was.
    std::vector<Eigen::Vector3d> map_cells;
    /// False when the map may have changed outside map_cells too (the mapper
    /// pruned cells at its max_cells limit): assume everything changed.
    bool complete = true;
};

struct Goal {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;     ///< the platform flies at a fixed height: reported, not executed
    double yaw = 0.0;   ///< [rad]
    std::string type;   ///< tag counted in the result, e.g. "frontier", "random"
    double score = 0.0; ///< the policy's own ranking value (logged only)
    /// [m] fly at most this far along the executor's path to the goal (with
    /// the goal yaw at the end), then plan again, as FUEL's far-goal rule.
    /// Infinity (the default): the whole path.
    double max_path = std::numeric_limits<double>::infinity();
    /// A look aside on the way: the camera points to `glance_yaw` this many
    /// seconds after the start and only then turns to the goal yaw. Frames in
    /// time only; negative (the default) for none.
    double glance_time = -1.0;
    double glance_yaw = 0.0;
};

/// Everything a policy may look at. No ground truth is reachable from here.
struct PolicyInput {
    const hesfm::HelixMapView* map = nullptr;  ///< the current map view
    const MapSnapshot* snapshot = nullptr;     ///< the view plus the entropy side table
    /// Robot pose in the TRUE frame, the frame of the map (the protocol
    /// builds the dense map with the true pose). The odometry estimate is in
    /// PlannerLayers::estimated_pose.
    RobotPose pose;
    double sim_time = 0.0;                     ///< [s]
    double path_length = 0.0;                  ///< [m] travelled so far
    /// [m] left in the path budget; infinity when there is none.
    double remaining_path = 0.0;
    /// [s] left in the mission-time budget; infinity when there is none.
    double remaining_time = std::numeric_limits<double>::infinity();
    int step = 0;                              ///< planning step, from 1
    int remaining_steps = 0;                   ///< including this one
    SimRng* rng = nullptr;                     ///< seeded stream of the episode
    /// Extra layers (free space, objects). Inside a `run` it points to a
    /// helix_sim::PlannerLayers (layers.h); nullptr when there are none.
    void* extra = nullptr;
    /// The frames rendered since the previous plan and the map cells they
    /// changed; nullptr when not known (a policy must then assume that
    /// anything changed).
    const MapChanges* changes = nullptr;
};

/// What the executor did with the goals of one planning step.
struct CycleFeedback {
    int step = 0;
    int num_goals = 0;
    int executed = -1;          ///< index into the goal list, -1 = fallback rotation
    /// One entry per goal examined, in list order: "" for the executed goal,
    /// else the rejection reason (see rejectReasonName).
    std::vector<std::string> examined;
    Goal executed_goal;         ///< after the snap
    double path_length = 0.0;   ///< [m] moved in this step
    bool truncated = false;     ///< the move was cut by a budget (path or time)
    RobotPose pose;             ///< pose after the step
};

class Policy {
public:
    virtual ~Policy() = default;
    /// Goals, best first. An empty list makes the executor rotate in place.
    virtual std::vector<Goal> plan(const PolicyInput& input) = 0;
    virtual std::string name() const = 0;
    /// Result of the last plan() (optional: blacklists, statistics).
    virtual void onCycle(const CycleFeedback& /*feedback*/) {}
    /// A JSON object describing the policy's parameters and its own counters.
    virtual std::string describeJson() const { return "{}"; }
    /// A JSON object about the last planning step, written to the cycle log
    /// under "policy" after onCycle(). Empty: nothing is written.
    virtual std::string cycleJson() const { return ""; }
    /// The same for what may differ between two runs of one seed (timings,
    /// cache counters): written under "volatile" -> "policy". Empty: nothing.
    virtual std::string cycleVolatileJson() const { return ""; }
    /// Read after an empty plan(): true when the method itself ends its
    /// mission (FUEL's FINISH on NO_FRONTIER). The executor then stops the
    /// episode with stop reason "policy_finished" instead of rotating in place.
    virtual bool finished() const { return false; }
};

/// The simulated odometry: the pose estimate of every frame.
class PoseEstimator {
public:
    virtual ~PoseEstimator() = default;
    /// Called once per frame, before it is rendered, with the true pose and
    /// the cumulative path length. Returns the estimated body pose.
    virtual Eigen::Isometry3d estimate(const RobotPose& true_pose, double path_length) = 0;
};

/// The extra layers a planner may read (free space, object landmarks).
class PlanningLayers {
public:
    virtual ~PlanningLayers() = default;
    /// Called before Policy::plan(); the result becomes PolicyInput::extra.
    virtual void* beforePlan(const PolicyInput& input) = 0;
    /// A JSON object about the layers after a planning step, written to the
    /// cycle log under "layers". Empty: nothing is written.
    virtual std::string cycleJson() const { return ""; }
};

// =============================================================================
// Records
// =============================================================================

struct StepRecord {
    int step = 0;               ///< frame counter of the episode, from 0
    int source_frame = -1;      ///< real frame index (human replay), else -1
    int64_t noise_step = 0;     ///< depth-noise key
    int64_t noise_frame = 0;    ///< depth-noise key
    /// What the frame belongs to, e.g. "panorama" for the frames of the start
    /// panorama (executor.h). Empty: not written.
    std::string type;
    /// The frame of a planning step whose executed path is 0 m (a fallback
    /// rotation, a goal that only turns): its coverage is free on the path
    /// axis. Written only when true.
    bool zero_path = false;

    Eigen::Vector3d position = Eigen::Vector3d::Zero();  ///< sensor centre, world
    double yaw = 0.0;           ///< heading of the boresight [rad]
    double pitch_down = 0.0;    ///< boresight tilt below the horizon [rad]

    double path_length = 0.0;   ///< cumulative [m]
    double sim_time = 0.0;      ///< cumulative [s]

    double c_s = 0.0;           ///< sensor coverage
    /// C_s of the frames that are not zero_path (the start panorama and the
    /// frames of moves): the coverage the path axis pays for.
    double c_s_no_zero_path = 0.0;
    double c_m = 0.0;           ///< map coverage
    double k = 1.0;             ///< mean vacuity over V_obs, unobserved = 1
    double mean_observed_vacuity = 0.0;
    std::size_t cells = 0;           ///< SemanticMap::getNumCells()
    std::size_t observed_cells = 0;  ///< cells in the planner view (0 if no snapshot)
    bool has_snapshot = false;       ///< the planner view was rebuilt for this frame

    int in_range = 0;           ///< noise-free in-range hits of the frame
    int returns = 0;            ///< noisy depth returns
    /// Pixels without a return because the ray leaves the mesh, and because
    /// the first surface lies beyond range_max. -1 (not written) unless the
    /// frame was traced without a range limit.
    int rays_no_hit = -1;
    int rays_beyond_range = -1;
    int points = 0;             ///< semantic points given to the mapper
    int primitives_built = 0;
    int primitives = 0;         ///< primitives that reached the map
    int new_voxels = 0;         ///< V_obs voxels hit for the first time

    // ---- volatile ----
    double ms_render = 0.0;
    double ms_semantic = 0.0;
    double ms_mapper = 0.0;
    double ms_snapshot = 0.0;
    double ms_metrics = 0.0;
    double ms_observers = 0.0;
};

/// One step as a JSON object (one line, no newline).
std::string stepJson(const StepRecord& record);

struct StageTiming {
    double mean = 0.0;
    double max = 0.0;
    double total = 0.0;
};

/// The map quality at one simulated time (EpisodeResult::quality_at_time):
/// the map as it is after the first frame at or after `t`, or the final map
/// when the episode has no such frame (the curves are held after the end).
struct QualityCheckpoint {
    double t = 0.0;           ///< [s] the checkpoint
    int frame = -1;           ///< frame the map was evaluated after (step log "step")
    double frame_time = 0.0;  ///< [s] simulated time of that frame
    bool at_end = false;      ///< no frame at or after t: the final map
    double c_s = 0.0;
    double c_m = 0.0;
    double k = 1.0;           ///< mean vacuity over V_obs, an unobserved voxel counts 1
    double mean_observed_vacuity = 0.0;
    VoxelEvalCounts eval_counts;
    EvalMetrics metrics_all;       ///< unobserved = wrong
    EvalMetrics metrics_observed;  ///< observed queries only
    double ms = 0.0;          ///< volatile: what the evaluation cost (0 for at_end)
};

struct EpisodeResult {
    int frames = 0;
    double path_length = 0.0;
    double sim_time = 0.0;
    double budget = 0.0;        ///< integration range B [m]

    double c_s = 0.0;
    double c_m = 0.0;
    double k = 1.0;
    double mean_observed_vacuity = 0.0;
    double c_m_labelled = 0.0;  ///< C_m over the V_obs voxels with a label (not ignore)
    double k_labelled = 1.0;    ///< K over the same voxels
    std::size_t num_observable_labelled = 0;
    double cov_rate = 0.0;      ///< (1/B) integral of C_s
    double ep_auc = 0.0;        ///< 1 - (1/B) integral of K
    /// Check of cov_rate: (1/B) integral of StepRecord::c_s_no_zero_path, the
    /// coverage of the zero-path frames left out (turning on the spot after
    /// the start panorama earns nothing).
    double cov_rate_no_zero_path = 0.0;
    double c_s_no_zero_path = 0.0;     ///< final value of that curve
    int zero_path_frames = 0;          ///< frames with StepRecord::zero_path
    /// C_s gained on the zero-path frames: their first hits / |V_obs|.
    double zero_path_c_s_gain = 0.0;
    std::vector<double> coverage_lengths;  ///< [m]
    std::vector<double> c_s_at;            ///< C_s at coverage_lengths
    double l80 = -1.0;          ///< path length where C_s reaches 0.8, -1 = never
    double l90 = -1.0;

    // ---- the time axis (the primary axis of the mission-time protocol) ----
    double time_range = 0.0;    ///< T [s]: the time budget, else the time horizon
    /// (1/T) integral of C_s over the simulated time 0..T: the curve through
    /// the frames (the rule of cov_rate), held after the last frame.
    double cov_time_auc = 0.0;
    std::vector<double> coverage_times;  ///< [s]
    std::vector<double> c_s_at_time;     ///< C_s at coverage_times
    std::vector<QualityCheckpoint> quality_at_time;

    std::size_t cells = 0;
    std::size_t observed_cells = 0;
    double mean_cell_vacuity = 0.0;  ///< mean over the cells of the final map
    double cell_vacuity_above_025 = 0.0;  ///< share of the cells with vacuity > 0.25
    double mean_cell_entropy = 0.0;  ///< mean normalised class entropy of the cells
    std::size_t lethal_cells = 0;    ///< nav_cost >= 90
    std::size_t free_cells = 0;      ///< nav_cost in [0, 50]
    std::size_t num_observable = 0;  ///< |V_obs|
    std::size_t num_hit = 0;

    long long points_total = 0;
    long long primitives_built_total = 0;
    long long primitives_total = 0;
    long long hits_outside_gt = 0;
    long long hits_not_observable = 0;
    long long in_range_hits = 0;

    VoxelEvalCounts eval_counts;
    EvalMetrics metrics_all;       ///< unobserved = wrong (primary)
    EvalMetrics metrics_observed;  ///< observed queries only (secondary)

    /// The planner view against SemanticMap::getCell on the final map.
    double c_m_snapshot = 0.0;
    double k_snapshot = 1.0;
    bool snapshot_matches = false;  ///< same number of observed V_obs voxels

    // ---- volatile ----
    StageTiming ms_render, ms_semantic, ms_mapper, ms_snapshot, ms_metrics, ms_observers;
    double ms_final_eval = 0.0;
    double ms_quality_checkpoints = 0.0;  ///< all map evaluations at the checkpoints
    int quality_evaluations = 0;          ///< how many there were (one per frame that needs one)
};

/// The deterministic part of an EpisodeResult as a JSON object.
std::string resultJson(const EpisodeResult& result);

/// The timing part of an EpisodeResult as a JSON object (volatile).
std::string timingJson(const EpisodeResult& result);

// =============================================================================
// Episode
// =============================================================================

class Episode {
public:
    /// All references must outlive the episode. `noise_seed` seeds the depth
    /// noise (with the noise step and frame given to observe()).
    Episode(const SimConfig& config, const MapperSettings& mapper, const Scene& scene,
            const VoxelSet& voxels, SemanticModel& model, const MapBounds& bounds,
            uint64_t noise_seed);

    /// Write every step to `path` as it happens (JSON lines).
    bool openStepLog(const std::string& path, std::string* error = nullptr);

    /// Build the planner view after every frame (default true). Without it
    /// snapshot() is only refreshed by refreshSnapshot().
    void setSnapshotEachStep(bool enabled) { snapshot_each_step_ = enabled; }

    /// Render one frame at `body_pose` with `renderer`, fuse it and measure.
    /// `path_length` and `sim_time` are cumulative values at this frame.
    const StepRecord& observe(const Renderer& renderer, const Eigen::Isometry3d& body_pose,
                              double path_length, double sim_time, int64_t noise_step,
                              int64_t noise_frame, int source_frame = -1);

    /// Rebuild the planner view from the current map.
    void refreshSnapshot();

    /// Call `observer` for every frame from now on (not owned, called in
    /// registration order).
    void addObserver(FrameObserver* observer);

    /// Pose estimate reported with the next frame only (default: the true pose).
    void setNextEstimatedPose(const Eigen::Isometry3d& estimated_body_pose);

    /// RenderOptions::measured_range of the next frame only (closed loop).
    void setNextMeasuredRange(const std::vector<float>& range) { next_range_ = range; }

    /// StepRecord::type of the next frame only (default: empty).
    void setNextFrameType(const std::string& type) { next_type_ = type; }

    /// Mark the next frame only as a zero-path frame (StepRecord::zero_path):
    /// it adds to C_s but not to C_s without zero-path frames.
    void setNextFrameZeroPath() { next_zero_path_ = true; }

    /// Evaluate the map at these simulated times [s], ascending (see
    /// QualityCheckpoint). Call before the first frame. The evaluations only
    /// read the map: no other result changes.
    void setQualityCheckpoints(const std::vector<double>& times);

    /// True if a registered observer asks for the rays beyond range_max: every
    /// frame is then traced without a range limit.
    bool tracesBeyondRange() const;

    /// Final metrics. Can be called once the last frame is in.
    EpisodeResult finish();

    /// The frames observed since the previous call (since the start for the
    /// first one) and the map cells they changed; the record starts again.
    MapChanges takeChanges();

    MapperAdapter& mapper() { return mapper_; }
    const MapperAdapter& mapper() const { return mapper_; }
    const MapSnapshot& snapshot() const { return snapshot_; }
    const CoverageTracker& coverage() const { return coverage_; }
    /// CoverageTracker::setCloseRanges of the coverage (before the first frame).
    void setCloseRanges(const std::vector<double>& ranges) { coverage_.setCloseRanges(ranges); }
    const std::vector<StepRecord>& steps() const { return steps_; }
    const RenderedFrame& lastFrame() const { return frame_; }
    const MapperFrame& lastMapperFrame() const { return mapper_frame_; }
    uint64_t noiseSeed() const { return noise_seed_; }

private:
    const SimConfig& config_;
    const Scene& scene_;
    const VoxelSet& voxels_;
    SemanticModel& model_;
    MapperAdapter mapper_;
    CoverageTracker coverage_;
    CoverageTracker coverage_no_zero_path_;  ///< every frame but the zero-path ones
    MapCoverageCounter map_coverage_;
    MapSnapshot snapshot_;
    uint64_t noise_seed_;
    bool snapshot_each_step_ = true;

    RenderedFrame frame_;
    MapperFrame mapper_frame_;
    std::vector<StepRecord> steps_;
    std::ofstream step_log_;

    std::vector<FrameObserver*> observers_;
    FrameObservation observation_;
    bool has_estimate_ = false;
    Eigen::Isometry3d estimate_ = Eigen::Isometry3d::Identity();
    std::string next_type_;
    std::vector<float> next_range_;  ///< empty: the rendered range
    bool next_zero_path_ = false;
    MapChanges changes_;  ///< since the last takeChanges()

    /// The semantic evaluation of the map as it is now (the final one too).
    void evaluateMap(VoxelEvalCounts& counts, EvalMetrics& all, EvalMetrics& observed) const;
    std::vector<double> checkpoint_times_;
    std::vector<QualityCheckpoint> checkpoints_;  ///< the ones a frame has reached
    double ms_checkpoints_ = 0.0;
    int checkpoint_evaluations_ = 0;
};

/// The checkpoint times T j / n, j = 1 .. n, of a configuration (empty for
/// metrics.quality_checkpoints 0).
std::vector<double> qualityCheckpointTimes(const SimConfig& config);

// =============================================================================
// Provenance
// =============================================================================

struct Provenance {
    std::string git_hash = "unknown";  ///< HEAD of the tree that holds the config
    bool git_dirty = false;            ///< tracked files modified
    /// Where git_hash came from: "environment" (HELIX_SIM_GIT_HASH), "git"
    /// (the tree of the config) or "unknown".
    std::string git_source = "unknown";
    std::string config_hash;           ///< SimConfig::hash
    std::string config_file;           ///< base name of the simulator YAML
    std::string base_config_file;      ///< base name of the mapper YAML
    OverrideList overrides;
    uint64_t noise_seed = 0;
    long long mapper_random_seed = -1;
    int omp_threads = 1;
    std::string bank_file;             ///< base name of the evidence bank (M2), else empty
    std::string bank_sha256;           ///< SHA-256 of that file
};

/// Environment variable that overrides the git detection (a frozen copy of
/// the tool lives outside the git tree). Its value is the hash, with the
/// suffix "+dirty" when the tree had modified tracked files.
constexpr const char* kGitHashVariable = "HELIX_SIM_GIT_HASH";

/// Split a HELIX_SIM_GIT_HASH value: "abc+dirty" -> ("abc", true).
void parseGitHashValue(const std::string& value, std::string& hash, bool& dirty);

/// HEAD hash and dirty flag of the git tree that contains `directory`
/// ("unknown" when git or the tree is not available). A non-empty
/// HELIX_SIM_GIT_HASH overrides the detection; `source` (optional) tells
/// which one was used: "environment", "git" or "unknown".
void readGitState(const std::string& directory, std::string& hash, bool& dirty,
                  std::string* source = nullptr);

/// OpenMP thread limit of this process (OMP_NUM_THREADS / omp_get_max_threads).
int ompThreadLimit();

/// 1, 5 and 15 minute load averages as a JSON array.
std::string loadAverageJson();

std::string provenanceJson(const Provenance& provenance);

/// The protocol constants of a run as a JSON object.
std::string protocolJson(const SimConfig& config, const MapperSettings& mapper,
                         const MapBounds& bounds, const CameraModel& camera);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_EPISODE_H
