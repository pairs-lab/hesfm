/**
 * @file executor.h
 * @brief Goal executor of the HELIX teleport simulator: goal filtering, motion
 *        along the oracle path, the simulated clock and the episode loop.
 * @author Anonymous Authors
 * @date 2026
 *
 * Start of an episode: one frame at the start pose. With a start panorama of
 * N > 1 frames, N - 1 more frames follow on the spot at the yaw offsets
 * 360 k / N deg (k = 1 .. N-1), all at path length 0, then the robot turns
 * back to the start yaw without a frame. Each of these N turns is one motion:
 * it costs goal_overhead + |turn| / yaw_rate of simulated time; the panorama
 * is not a planning step (no plan_time, no step of the budget). Its frames
 * carry StepRecord::type "panorama".
 *
 * One planning step
 *   1. the policy returns ranked goals from the current map view;
 *   2. the executor takes the first goal that
 *        (i)   snaps into the navigable mask within snap_radius,
 *        (ii)  is reachable by A* from the robot,
 *        (iii) is not a stall (path >= min_move or turn >= min_turn);
 *   3. it moves along the smoothed path, rendering a frame every
 *      frame_spacing with interpolated yaw and one at the goal with the goal
 *      yaw. A move that would pass the path budget is cut at the budget, and
 *      so is a move that would pass the time budget (see the clock below).
 *   4. no goal qualifies: rotate fallback_turn in place (one frame). After
 *      max_fallbacks consecutive such steps (the stop window) the episode
 *      ends: "no_goal" (with no_goal_stop set) when the last plan offered no
 *      goal and every goal refused in the window was a stall (the robot was
 *      already there, e.g. the last target before the target memory blocked
 *      it), else "stuck" (goals were offered and refused).
 *
 * The frames of a step that moves 0 m (a fallback rotation, a goal that only
 * turns) are marked zero_path (Episode::setNextFrameZeroPath): their coverage
 * is free on the path axis, so EpisodeResult::cov_rate_no_zero_path leaves it
 * out. The start panorama is not a step: its frames count.
 *
 * Clock. One motion (an executed goal, a fallback rotation, one turn of the
 * start panorama) costs goal_overhead + path / speed + |dyaw| / yaw_rate; a
 * planning step costs plan_time on top of its motion. plan_time and the
 * overhead are spent before the robot moves: a frame along a move is stamped
 * plan_time + goal_overhead + arc / speed + turned / yaw_rate after the start
 * of its step. The defaults (overhead 0, 0.5 m/s, 0.6 rad/s, plan_time 2 s)
 * are the clock of the first protocol.
 *
 * Budgets. The path budget (budget_path > 0) cuts the move that would pass it
 * and ends the episode ("budget_path"). The mission-time budget (budget_time
 * > 0, simulated seconds, the start panorama included) ends it with
 * "budget_time": a step that starts with no more than plan_time +
 * goal_overhead left is not taken (no plan, no motion, no frame: the budget
 * ends before the robot could move); otherwise the motion is cut where the
 * clock reaches the budget, a move at that arc with the yaw it has there, a
 * pure turn at the yaw it has reached, and the last frame is taken there. The
 * step budget is a cap ("budget_steps").
 *
 * The navigable grid is ground truth. It is used here and nowhere else: a
 * policy never sees it, only which of its goals were rejected and why.
 *
 * Closed loop. With a FlightLink a vehicle flies every motion, and its frames,
 * duration, length and end pose replace those of the clock. The mission clock
 * stands still while the planner computes. A vehicle that stops just outside
 * the navigable cells starts its next path at the nearest one. A motion that
 * the vehicle cannot fly ends the episode ("flight_failed").
 */

#ifndef HESFM_HELIX_SIM_EXECUTOR_H
#define HESFM_HELIX_SIM_EXECUTOR_H

#include "helix_sim/episode.h"
#include "helix_sim/flight_link.h"
#include "helix_sim/navgrid.h"

#include <array>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Configuration
// =============================================================================

/// The defaults of the two start / stop rules (start_panorama_frames,
/// no_goal_stop) are the behaviour before them; the protocol values come
/// from the simulator configuration through executorConfigFrom().
struct ExecutorConfig {
    double snap_radius = 0.2;        ///< [m]
    double min_move = 0.3;           ///< [m] shorter moves are stalls ...
    double min_turn_deg = 20.0;      ///< ... unless the turn is at least this
    double fallback_turn_deg = 90.0; ///< in-place rotation when no goal qualifies
    int max_fallbacks = 3;           ///< consecutive fallbacks that end the episode
    double frame_spacing = 0.5;      ///< [m] frames along a move
    /// [s] > 0: frames at a fixed rate in time instead (see "Frames in time"
    /// below); frame_spacing is then not used.
    double frame_period = 0.0;
    double speed = 0.5;              ///< [m/s]
    double yaw_rate = 0.6;           ///< [rad/s]
    double plan_time = 2.0;          ///< [s] per planning step
    /// [s] per motion (an executed goal, a fallback rotation, one turn of the
    /// start panorama), spent before the robot moves.
    double goal_overhead = 0.0;
    double budget_path = 20.0;       ///< [m], <= 0 = no path budget
    double budget_time = 0.0;        ///< [s] of simulated time, <= 0 = no time budget
    int budget_steps = 30;           ///< planning steps
    /// Real seconds, <= 0 = no cap. A safety net only: far above the wall
    /// time of an episode of the protocol (it was 600 s).
    double wall_clock_cap_s = 1800.0;
    double z_flight = 1.2;           ///< [m]
    int start_panorama_frames = 1;   ///< frames of the start panorama, start frame included
    bool no_goal_stop = false;       ///< tell "no_goal" from "stuck" (rule: step 4 above)
};

/// The protocol executor for a simulator configuration (budgets, clock, frame
/// spacing and flight height come from `config`).
ExecutorConfig executorConfigFrom(const SimConfig& config);

std::string executorConfigJson(const ExecutorConfig& config);

// =============================================================================
// Goal filtering
// =============================================================================

enum class RejectReason : int {
    INVALID = 0,        ///< a coordinate or the yaw is not finite
    NOT_NAVIGABLE = 1,  ///< no navigable cell within snap_radius
    UNREACHABLE = 2,    ///< A* finds no path
    STALL = 3,          ///< neither a move nor a turn
};
constexpr int kNumRejectReasons = 4;
const char* rejectReasonName(RejectReason reason);

/// Why a goal position is not navigable (a ground-truth diagnostic for the
/// logs; a policy never sees it).
enum class NotNavigableCause : int {
    OUTSIDE_FOOTPRINT = 0,  ///< outside the grid or outside the floor footprint of the scan
    CLEARANCE = 1,          ///< over the floor, nearer than the clearance to flight-band geometry
    OTHER = 2,              ///< over the floor with clearance, outside the navigable component
};
constexpr int kNumNotNavigableCauses = 3;
const char* notNavigableCauseName(NotNavigableCause cause);

/// Cause for the point (x, y), which must not be in the navigable mask. A
/// grid without footprint data reports OTHER.
NotNavigableCause notNavigableCause(const NavGrid& grid, double x, double y);

/// Angle wrapped to (-pi, pi].
double wrapAngle(double angle);

struct GoalSelection {
    int index = -1;              ///< executed goal in the list, -1 = none qualifies
    Goal goal;                   ///< the executed goal after the snap, z = z_flight
    bool snapped = false;        ///< the goal position was moved into the mask
    double snap_distance = 0.0;  ///< [m]
    PathResult path;             ///< robot -> goal
    double dyaw = 0.0;           ///< signed shortest turn to the goal yaw [rad]
    /// One entry per goal examined, in list order (the goals before `index`,
    /// or all of them when none qualifies).
    std::vector<RejectReason> rejected;
    std::array<int, kNumRejectReasons> rejected_by_reason{{0, 0, 0, 0}};
    /// The NOT_NAVIGABLE rejections by cause.
    std::array<int, kNumNotNavigableCauses> not_navigable_cause{{0, 0, 0}};
};

/// The first goal of `goals` that passes the three tests. The robot must be
/// in a navigable cell.
GoalSelection selectGoal(const NavGrid& grid, const RobotPose& robot,
                         const std::vector<Goal>& goals, const ExecutorConfig& config);

// =============================================================================
// Motion and clock
// =============================================================================

struct MotionFrame {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double arc = 0.0;    ///< [m] from the start of the move
    double time = 0.0;   ///< [s] from the start of the planning step
    /// false: no frame is taken here; the entry only says where the robot
    /// stops (the last entry of a motion with frames in time).
    bool observe = true;
};

/// What cut a motion short.
enum class MotionCut : int {
    NONE = 0,
    PATH = 1,  ///< the path budget (`max_length`)
    TIME = 2,  ///< the time budget (`max_time`)
};

struct MotionPlan {
    /// The last one is where the robot stops. Empty: the time budget ended
    /// before the robot could move (inside plan_time + goal_overhead).
    std::vector<MotionFrame> frames;
    double length = 0.0;     ///< [m] executed (after the budget cut)
    double turn = 0.0;       ///< |yaw change| executed [rad]
    /// [s] plan_time + goal_overhead + length / speed + turn / yaw_rate; the
    /// time that was left (`max_time`) when the time budget cut the motion.
    double duration = 0.0;
    bool truncated = false;  ///< cut by `max_length` or by `max_time`
    MotionCut cut = MotionCut::NONE;
};

/// Clock cost of one motion: goal_overhead + path / speed + |turn| / yaw_rate.
double motionDuration(double path_length, double abs_turn, const ExecutorConfig& config);

/// Clock cost of one planning step: plan_time + its motion.
double stepDuration(double path_length, double abs_turn, const ExecutorConfig& config);

/// No time budget: the default of `max_time` below.
constexpr double kNoTimeLimit = std::numeric_limits<double>::infinity();

/// Frames of a move along `waypoints` (the first one is the robot position)
/// that ends with `goal_yaw`. The yaw turns the shortest way, linearly in the
/// arc length (a pure turn: linearly in time). At most `max_length` metres
/// are executed, and the motion ends where MotionFrame::time reaches
/// `max_time` [s], the time left at the start of the step: the last frame is
/// taken there; no frame at all when `max_time` ends inside plan_time +
/// goal_overhead.
///
/// Frames in time (config.frame_period > 0). The camera takes one frame at
/// every multiple of frame_period on the mission clock; `start_time` is the
/// clock at the start of the step. The robot stands still for plan_time and
/// then moves evenly, in position and in yaw, over the rest of the step
/// (goal_overhead + path / speed + turn / yaw_rate), so a turn on the spot
/// has frames too and no extra frame is taken at the goal. A time budget
/// cuts the motion at the share of it that fits. The last entry of
/// MotionPlan::frames is where the robot stops (observe = false).
///
/// With frames in time and a `glance_time` >= 0 the yaw turns evenly to
/// `glance_yaw`, which it reaches after `glance_time` seconds, and evenly to
/// the goal yaw over the rest. Both turns count for the clock.
MotionPlan planMotion(const RobotPose& from, const std::vector<Eigen::Vector2d>& waypoints,
                      double goal_yaw, double max_length, const ExecutorConfig& config,
                      double max_time = kNoTimeLimit, double start_time = 0.0,
                      double glance_time = -1.0, double glance_yaw = 0.0);

/// One frame after turning `turn` radians in place; cut by `max_time` as a
/// pure turn of planMotion(). With frames in time: the frames of that turn.
MotionPlan planRotation(const RobotPose& from, double turn, const ExecutorConfig& config,
                        double max_time = kNoTimeLimit, double start_time = 0.0);

// =============================================================================
// Records
// =============================================================================

/// One planning step.
struct CycleRecord {
    int step = 0;
    RobotPose pose_before;
    RobotPose pose_after;
    int num_goals = 0;
    int examined = 0;
    int executed = -1;           ///< goal index, -1 = fallback rotation or the end
    /// goal type; "fallback_rotation" if none; "policy_finished" when the
    /// policy ended the mission (no motion, the last record)
    std::string type;
    double score = 0.0;
    Goal requested;              ///< as the policy gave it
    bool snapped = false;
    double snap_distance = 0.0;
    std::array<int, kNumRejectReasons> rejected{{0, 0, 0, 0}};
    std::array<int, kNumNotNavigableCauses> not_navigable_cause{{0, 0, 0}};
    double planned_length = 0.0; ///< [m] full path to the goal
    double move_length = 0.0;    ///< [m] executed
    double turn = 0.0;           ///< [rad] executed, absolute
    bool truncated = false;      ///< the motion was cut by a budget
    MotionCut cut = MotionCut::NONE;  ///< which one ("cut_by": "time" in the log)
    /// The path was cut at the goal's max_path ("path_cap" in the log); then
    /// planned_length is the full path and move_length at most the cap.
    bool path_capped = false;
    int frames = 0;
    double path_length = 0.0;    ///< cumulative, after the step
    double sim_time = 0.0;       ///< cumulative, after the step
    double c_s = 0.0;            ///< after the step
    double c_m = 0.0;
    double k = 1.0;
    /// Policy::cycleJson() and PlanningLayers::cycleJson() of this step
    /// (JSON objects, empty = not written).
    std::string policy_json;
    /// Policy::cycleVolatileJson() of this step (under "volatile").
    std::string policy_volatile_json;
    std::string layers_json;
    /// observationCountJson() of the map view the step planned on: how many
    /// frames updated the cells (JSON object, empty = not written).
    std::string map_json;
    // ---- volatile ----
    double ms_snapshot = 0.0;
    double ms_plan = 0.0;
    double ms_plan_cpu = 0.0;  ///< processor time of all threads
    double ms_select = 0.0;
    double ms_frames = 0.0;
};

std::string cycleJson(const CycleRecord& record);

struct ExecutorStats {
    std::string policy;
    /// budget_path, budget_time, budget_steps, no_goal, stuck, wall_clock,
    /// policy_finished (Policy::finished() after an empty plan), flight_failed
    std::string stop_reason;
    bool stuck = false;          ///< stop_reason == "stuck"
    int steps = 0;               ///< planning steps taken
    int frames = 0;              ///< frames rendered, the start frame included
    double path_length = 0.0;    ///< [m]
    double sim_time = 0.0;       ///< [s]
    /// [rad] every |yaw change| executed: the turns of the start panorama
    /// (the turn back included), of the goals and of the fallback rotations.
    double turn = 0.0;
    /// Motions on the clock: the turns of the start panorama, the executed
    /// goals and the fallback rotations (each one costs goal_overhead).
    int motions = 0;
    int goals_offered = 0;
    int goals_examined = 0;
    int goals_executed = 0;
    int moves = 0;               ///< executed goals with a path longer than 0
    double mean_move_length = 0.0;  ///< [m] path_length / goals_executed
    int snaps = 0;               ///< executed goals that were moved into the mask
    double snap_distance_sum = 0.0;
    int fallback_rotations = 0;
    int max_consecutive_fallbacks = 0;
    int empty_plans = 0;         ///< planning steps where the policy gave no goal
    int truncated_moves = 0;     ///< executed goals cut by a budget (0 or 1)
    /// Executed goals whose path was cut at Goal::max_path (written when > 0).
    int capped_moves = 0;
    std::map<std::string, int> executed_by_type;   ///< sorted by type
    std::array<int, kNumRejectReasons> rejected{{0, 0, 0, 0}};
    std::array<int, kNumNotNavigableCauses> not_navigable_cause{{0, 0, 0}};
    RobotPose start;
    RobotPose end;
    // ---- the start panorama (the start frame alone when 1) ----
    int panorama_frames = 1;         ///< frames, the start frame included
    double panorama_c_s = 0.0;       ///< C_s after the panorama: the do-nothing floor
    double panorama_c_m = 0.0;
    double panorama_k = 1.0;
    double panorama_sim_time = 0.0;  ///< [s] including the turn back to the start yaw
    // ---- volatile ----
    double wall_seconds = 0.0;
    double ms_plan_total = 0.0;
    double ms_plan_max = 0.0;
    double ms_select_total = 0.0;
    double ms_snapshot_total = 0.0;
};

/// The deterministic part as a JSON object.
std::string executorStatsJson(const ExecutorStats& stats);
/// The timing part as a JSON object (volatile).
std::string executorTimingJson(const ExecutorStats& stats);
/// The start panorama as a JSON object: frames, c_s_after, c_m_after,
/// k_after and sim_time.
std::string panoramaJson(const ExecutorStats& stats);

// =============================================================================
// Episode loop
// =============================================================================

class Executor {
public:
    /// All references must outlive the executor. `rng` is the policy's stream.
    Executor(const ExecutorConfig& config, const NavGrid& grid, Episode& episode,
             const Renderer& renderer, Policy& policy, const SimRng& rng);

    /// Write one JSON line per planning step to `path`.
    bool openCycleLog(const std::string& path, std::string* error = nullptr);

    /// Passed to the policy as PolicyInput::extra (the planner's extra layers).
    void setExtra(void* extra) { extra_ = extra; }

    /// The simulated odometry (optional). Without one the estimated pose of
    /// every frame is the true pose.
    void setPoseEstimator(PoseEstimator* estimator) { estimator_ = estimator; }

    /// The planner's extra layers (optional). Their beforePlan() result
    /// replaces setExtra().
    void setPlanningLayers(PlanningLayers* layers) { layers_ = layers; }

    /// Fly every motion with a vehicle (optional; needs frame_period > 0).
    void setFlightLink(FlightLink* link) { link_ = link; }

    /// Why the vehicle did not fly the last motion (empty: it did).
    const std::string& flightError() const { return flight_error_; }

    /// Run one episode from `start` (one frame at the start pose, the rest of
    /// the start panorama, then planning steps until a budget (path, time,
    /// steps), the wall-clock cap, "no_goal" or "stuck"). Episode::finish()
    /// is left to the caller.
    ExecutorStats run(const RobotPose& start);

    const std::vector<CycleRecord>& cycles() const { return cycles_; }

private:
    ExecutorConfig config_;
    const NavGrid& grid_;
    Episode& episode_;
    const Renderer& renderer_;
    Policy& policy_;
    SimRng rng_;
    void* extra_ = nullptr;
    PoseEstimator* estimator_ = nullptr;
    PlanningLayers* layers_ = nullptr;
    FlightLink* link_ = nullptr;
    std::string flight_error_;
    std::vector<CycleRecord> cycles_;
    std::ofstream cycle_log_;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_EXECUTOR_H
