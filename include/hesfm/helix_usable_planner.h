/**
 * @file helix_usable_planner.h
 * @brief Goal selection by usable map per second, on top of any explorer.
 * @author Anonymous Authors
 * @date 2026
 *
 * An explorer proposes goals with a gain in its own unit. This class adds
 * goals that look at old places again and predicts for every motion the loop
 * closures its frames would give, with the rules of the back end that will
 * search them, and what they bring back within the tolerance (see
 * helix_usable_map.h). Two questions remain.
 *
 * Which loop? After a revisit the robot goes on exploring, so a revisit is
 * judged together with the explorer goal that follows it: a place on the way
 * costs a short stop, a place behind the robot the way there and back.
 *
 * When? Every loop delays the rest of the mission, and a later loop serves
 * more surface at once. But it brings back less of it, because the poses
 * halfway between two loops stay uncertain. And its price changes. To know its
 * place again after t seconds, the robot has to see one from before that time,
 * and it flies away from those. So the planner notes at every decision what it
 * would cost to see a place that is at least t seconds old, for every t, and
 * takes the prices of later loops to be drawn from those. helix_loop_schedule.h
 * gives the least expected loss of usable surface over the time left, for the
 * state after each motion. The loops after the motion either do later what can
 * be done now, or restore the certainty that the motion gave. The motion with
 * the least total loss is flown,
 *     score = -(delay x surface still to come + loss) / time left,
 * where the delay is the time that the new surface of the motion does not pay
 * for at the best rate of the explorer's goals. So without drift the explorer's
 * own choice remains. Nothing is weighted: the surface per unit of the
 * explorer's gain, the prices of the loops and the noise of a step are measured
 * during the mission. An explorer closes loops on its way, too, and they keep
 * new surface accurate. How much, is read from the graph of the mission without
 * the loops that this planner flew for (HelixLookAhead). They are not expected
 * to repair the map of now, neither alone nor together with a later look back.
 *
 * The other rules of HelixGoalRule are baselines. They see the same revisits
 * with the same goals after them, the same predicted loops with the same
 * success and the same back end, and fly at most one loop between two goals of
 * the explorer. With `glance_all` they may look aside on the way as well.
 * TIMER, DETOUR and THRESHOLD fix only when to look back and leave the place to
 * the rule above. TRACE and PARETO also choose the place, by the uncertainty of
 * the graph.
 */

#ifndef HESFM_HELIX_USABLE_PLANNER_H
#define HESFM_HELIX_USABLE_PLANNER_H

#include "hesfm/helix_localizer.h"
#include "hesfm/helix_loop_forecast.h"
#include "hesfm/helix_loop_schedule.h"
#include "hesfm/helix_occupancy.h"
#include "hesfm/helix_usable_map.h"

#include <Eigen/Core>

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace hesfm {

// =============================================================================
// Paths through known-free space
// =============================================================================

/// Shortest paths from one position over the known-free cells of a layer.
class HelixFreePaths {
public:
    /// Cells of the layer of `z` whose neighbourhood of `margin` [m] is known
    /// free as well.
    void build(const HelixOccupancy& occupancy, const Eigen::Vector2d& from, double z,
               double margin);
    /// Paths from another position over the cells of the last build().
    void search(const Eigen::Vector2d& from);
    /// Length [m]; infinity when the place cannot be reached. The place may
    /// lie up to 0.5 m from a cell of the search.
    double distance(const Eigen::Vector2d& to) const;
    /// The path as a polyline that starts at `from` and ends at `to`,
    /// shortened where the straight line is free. Empty when unreachable.
    std::vector<Eigen::Vector2d> path(const Eigen::Vector2d& to) const;

private:
    int cellAt(const Eigen::Vector2d& p) const;      ///< -1 outside
    int nearestReached(const Eigen::Vector2d& p) const;
    bool lineFree(const Eigen::Vector2d& a, const Eigen::Vector2d& b) const;

    double resolution_ = 0.1;
    int x0_ = 0;
    int y0_ = 0;
    int nx_ = 0;
    int ny_ = 0;
    Eigen::Vector2d from_ = Eigen::Vector2d::Zero();
    std::vector<uint8_t> open_;
    std::vector<float> length_;
    std::vector<int32_t> parent_;
};

// =============================================================================
// Planner
// =============================================================================

enum class HelixGoalRule {
    PASSIVE,    ///< never fly for a loop closure
    USABLE,     ///< least loss of usable map over the mission (ours)
    TIMER,      ///< look back `interval` after the last time
    DETOUR,     ///< look back whenever it delays the exploration by less than max_delay
    THRESHOLD,  ///< look back when the pose is less certain than max_deviation
    TRACE,      ///< when factor * trace reduction of the graph > gain / time of the explorer
    PARETO,     ///< compromise between delay and graph uncertainty (priority)
};

/// "passive", "usable", "timer", "detour", "threshold", "trace", "pareto".
bool helixGoalRuleFromName(const std::string& name, HelixGoalRule& rule);
const char* helixGoalRuleName(HelixGoalRule rule);

struct HelixUsablePlannerConfig {
    HelixGoalRule rule = HelixGoalRule::USABLE;
    double tolerance = 0.05;         ///< [m] the map must be this accurate
    /// Errors count from the best place of the map as a whole (all rules);
    /// false: from the first pose, which is as arbitrary as any other.
    bool whole_map = true;
    /// Passes of this fit at most, each holds on to what the last one expects to be usable. It ends when no more
    /// surface becomes usable.
    int fit_passes = 40;

    // ---- the vehicle ----
    double overhead = 2.12;          ///< [s] per motion
    double speed = 2.32;             ///< [m/s]
    double yaw_rate = 2.35;          ///< [rad/s]
    double frame_period = 1.0;       ///< [s]
    double path_margin = 0.2;        ///< [m] of known-free space around a path

    // ---- prediction of the back end ----
    /// Odometry variance per metre, for the heading also per radian turned.
    double q_xy = 3e-4;
    double q_psi = 5e-5;
    double q_turn = 0.0;
    double min_overlap = 0.3;        ///< a view this similar registers
    HelixSurfaceGridConfig surface;

    // ---- search ----
    int max_views = 2000;            ///< revisit goals evaluated; when there are more, far ones only at twice the spacing
    int judged = 64;                 ///< motions that look back which are judged, the ones that hardly any other beats
    double revisit_spacing = 1.0;    ///< [m] between positions of revisit goals
    int followers = 6;               ///< explorer goals that may follow a revisit
    double follower_spacing = 1.5;   ///< [m] between them

    // ---- parts of USABLE, for ablations ----
    bool schedule = true;            ///< false: greedy, usable surface per second of the motion
    bool detour = true;              ///< a revisit is ranked with the goal that follows it (all rules)
    bool rerank = false;             ///< choose among the explorer's goals as well; false: its best goal or a look back
    bool revisit = true;             ///< false: never fly to an old place, only look at one on the way (all rules)
    bool path_loops = true;          ///< loops of the frames on the way
    bool side_view = true;           ///< a revisit is credited with the new surface it shows
    bool glance = true;              ///< on the way to an explorer goal the camera may turn to an old place
    bool glance_all = false;         ///< the same for the other rules, which were published without it
    bool may_fail = true;            ///< false: every promised loop counts as sure
    bool twice = true;               ///< it may look back several times in a row; false: once between two goals of the explorer, as the other rules
    bool offers = true;              ///< later loops cost what they did so far; false: what they would cost from here
    bool offer_rise = true;          ///< they cost more when the last one is longer ago; false: always as much as now
    bool offer_effect = true;        ///< a later loop that does more than the cheapest one costs more, by as much as
                                     ///< now; false: it costs the same
    double offer_stay = 40.0;        ///< [s] for which the offer at hand stays on average, before a new one is drawn;
                                     ///< 0: every decision has a new one
    bool same_clock = true;          ///< a loop is closed when a frame sees the place, now as later; false: a later one
                                     ///< when its delay is over, the one at hand at the goal
    bool restore = true;             ///< later loops can restore what this motion gives
    bool steady_rate = true;         ///< surface to come as fast as the map grew during the last motions; false: at
                                     ///< the rate of the best goal of the moment
    bool explore_rate = true;        ///< the motions of the explorer alone say how fast that is, because the price of a
                                     ///< look back holds the surface that it shows; false: looks slow it down
    bool gaps = true;                ///< a look back shows gaps of the known map that no goal announces, as much per
                                     ///< second as the looks so far; false: only what the explorer counts
    bool own_loops = true;           ///< loops that the explorer closes on its way hold the surface between two
                                     ///< later loops together; false: nothing but the drift is between them
    bool wears_off = true;           ///< later loops undo what a look back did to the map, at the rate of the mission so
                                     ///< far; false: what it leaves out of tolerance is lost for good
    double wear_start = 100.0;       ///< [s] for which the start value of this rate counts, three times per mission
    bool loops_wear = true;          ///< this waits for the next loop, which does it for all the time since the last
                                     ///< one; false: it goes on by the clock, even when no loop comes
    bool bring_back = true;          ///< later loops are planned for what the ones so far left lost as well
    int balance = 0;                 ///< 0: plan ahead; 1: no plan, look back when the surface x time lost since the last
                                     ///< look has reached the price of the next one; 2: and of these take the look that is
                                     ///< worth most from now on
    bool usable_only = true;         ///< a delay costs the surface still to come that will be usable, as much of it as of
                                     ///< the map so far; false: all of it
    double decline = 1.0;            ///< share of the exploration rate that is gone at the end
    /// A second of a flight to an old place delays the exploration by this much
    /// [s] (all rules). The rule has none (1), for checks.
    double look_share = 1.0;
    bool know_time = true;           ///< false: nobody tells the planner when the mission ends
    double loop_weight = 1.0;        ///< on lost surface; the rule has none (1), for checks
    bool explain = false;            ///< keep what explainJson() needs, changes no decision

    // ---- baselines ----
    double interval = 45.0;          ///< TIMER [s]
    double max_delay = 4.0;          ///< DETOUR [s], as `delay` below; one more motion costs at least `overhead`
    double max_deviation = 0.15;     ///< THRESHOLD [m]
    double trace_factor = 6.0;       ///< TRACE
    double priority = 0.5;           ///< PARETO: 0 = time, 1 = accuracy
};

/// A goal of the explorer, or of the revisit search (`source` < 0).
struct HelixMotionGoal {
    HelixPlanarPose pose;
    double gain = 0.0;     ///< the explorer's gain, its own unit (a revisit: 0); negative: rank() counts it
    int source = -1;       ///< index in the explorer's list
    /// A look at an old place on the way: the camera points to `glance_yaw`
    /// this many seconds after the start, then turns to the goal. Negative: none.
    double glance_time = -1.0;
    double glance_yaw = 0.0;

    // ---- filled by rank() ----
    double length = 0.0;   ///< [m]
    double time = 0.0;     ///< [s]
    double value_new = 0.0;  ///< expected usable new surface [units]; with a follower: what both show more than that one
    double value_old = 0.0;  ///< expected change of the usable old surface [units], see also came_old
    double usable_loops = 0.0;  ///< usable old surface if a loop comes true [units]
    double repaired = 0.0;   ///< [s] after the start, when the old surface comes back, on average
    int next = -1;           ///< the explorer goal that follows a revisit
    HelixPlanarPose pose_next;
    double length_next = 0.0;  ///< [m] from here to that goal
    double time_next = 0.0;  ///< [s]
    double value_next = 0.0; ///< its expected usable new surface [units]
    double surface = 0.0;    ///< new surface it shows, with its follower [units]
    double shown = -1.0;     ///< of this on the frames of a revisit alone, as the explorer counts it [units];
                             ///< known for the first motion of the list, negative: not counted
    double delay = 0.0;      ///< [s] by which it delays the exploration
    double loss = 0.0;       ///< surface expected to be lost, mean over the time left [units]
    double owed = 0.0;       ///< the old surface that its loops bring back x the time that this is out of tolerance [units s]
    double missed = 0.0;     ///< surface since the last look back that they do not bring back, but an earlier look would [units]
    double score = 0.0;    ///< of the rule
    double sure = 1.0;     ///< probability that new surface seen at the end is usable
    int loops = 0;         ///< predicted loop closures
    double success = 1.0;  ///< probability that at least one of them comes true
    double deviation = 0.0;  ///< [m] largest planar deviation of the last pose
    double head_drop = 0.0;  ///< trace of the covariance of the last pose: now minus after
    double trace_drop = 0.0; ///< the same summed over all keyframes, if a loop comes true
    double log_det_drop = 0.0;  ///< mean log det of the marginals: now minus after, if a loop comes true
    std::vector<HelixPlanarPose> frames;
    std::vector<double> times;               ///< [s] after the start, of every frame
    std::vector<Eigen::Matrix3d> odometry;   ///< covariance of the step to every frame
    std::vector<HelixPredictedLoop> promised;  ///< every old place that a frame sees
    Eigen::Matrix3d head = Eigen::Matrix3d::Zero();       ///< covariance at the goal, no loop
    Eigen::Matrix3d head_loops = Eigen::Matrix3d::Zero(); ///< and when a loop comes true, on average
    Eigen::Matrix3d by_odometry = Eigen::Matrix3d::Zero();  ///< of the last frame, by the steps to it alone
    Eigen::Matrix3d last_step = Eigen::Matrix3d::Zero();    ///< from the last frame to the goal
};

struct HelixUsablePlannerStats {
    int explorer_goals = 0;
    int revisit_views = 0;        ///< goals evaluated with all their frames
    int revisit_goals = 0;        ///< of these, with a loop that brings something
    int glance_views = 0;         ///< looks at an old place on the way to an explorer goal
    int glance_goals = 0;         ///< of these, with a loop that brings something
    double usable_share = 0.0;    ///< expected usable share of the surface now
    double head_deviation = 0.0;  ///< [m]
    double kappa = 0.0;           ///< [units of surface per unit of gain]
    double gain_rate = 0.0;       ///< best gain per second of the explorer's goals
    double trace_drop = 0.0;      ///< largest of the revisit goals
    double loop_since = 0.0;      ///< [s] since the robot knew its place as well as after a loop
    double loop_offer = 0.0;      ///< [s] what the planned loop costs now from a place before that time, 0 when there is none
    double loop_more = 0.0;       ///< [s] of this for doing more than the cheapest one
    double loop_time = 0.0;       ///< [s] the offer, mean of the mission so far
    double loop_limit = 0.0;      ///< [s] the most that it may cost now
    double loop_share = 0.0;      ///< usable share of the surface after it
    double loop_due = 0.0;        ///< [s] until the next loop, expected
    double loop_spacing = 0.0;    ///< [s] and from this loop to the one after it
    double success = 1.0;         ///< motions that closed a loop so far / promised (sum of their success)
    double came_old = 0.0;        ///< what the last motion brought back of the surface before it [units]
    double gain_all = 0.0;        ///< gain of all goals of the explorer together
    double rate = 0.0;            ///< new surface per second that the schedule starts from [units/s]
    double gaps = 0.0;            ///< new surface per second of a look back that no goal announces [units/s]
    double wear = 0.0;            ///< rate at which the effect of a look back wears off [1/s]
    double step_share = 1.0;      ///< variance of a step after the matches / of its odometry
    bool due = false;             ///< the rule wants to look back, if there is a loop to be had
    double ms_covariance = 0.0;
    double ms_paths = 0.0;        ///< explorer goals, paths and look-ahead
    double ms_first = 0.0;        ///< evaluation of the revisit goals
    double ms_second = 0.0;       ///< schedule and score
    double ms_cpu = 0.0;          ///< the whole ranking, processor time of all threads
};

class HelixUsablePlanner {
public:
    /// Gain of these camera poses together, as the explorer counts it.
    using FramesGain = std::function<double(const std::vector<HelixPlanarPose>&)>;

    explicit HelixUsablePlanner(const HelixUsablePlannerConfig& config = HelixUsablePlannerConfig());

    /// A new keyframe, in the order of the back end. `pose` is its pose in the
    /// frame of the map the planner works on. Returns the new surface [units].
    int addKeyframe(const HelixPlanarPose& pose, double z, double path_length, const HelixSurfelList& surfels);
    /// The map was built again with corrected poses: forget the surface. The
    /// caller adds all keyframes anew; what was learned of them stays.
    void clearSurface() { surface_ = HelixSurfaceGrid(config_.surface); }

    /// The motion that was flown, as rank() returned it. At the next rank()
    /// the surface that arrived since then updates kappa.
    void noteFlown(const HelixMotionGoal& goal);

    /// Rank the explorer's goals and the revisit goals, best first. `views`
    /// are the poses a revisit may use (known free, reachable or not).
    /// `time_left` [s] until the mission ends, 0 when nobody knows (then as
    /// long as it has lasted). `since` [s] after the newest keyframe. Without
    /// `gain` a revisit counts as showing nothing new, and there are no glances.
    std::vector<HelixMotionGoal> rank(const HelixLocalizer& backend, const HelixOccupancy& occupancy,
                                      const HelixPlanarPose& robot, double z,
                                      const std::vector<HelixMotionGoal>& explorer,
                                      const std::vector<HelixMotionGoal>& views,
                                      HelixUsablePlannerStats* stats = nullptr,
                                      double time_left = 0.0, double since = 0.0,
                                      const FramesGain& gain = nullptr);

    /// Time of a motion [s].
    double motionTime(double length, double turn) const;
    /// The frames of a motion along a path that starts `since` seconds after
    /// the last one, and the share of the motion done at each. The executor
    /// spreads the motion evenly over its whole time. With a `glance_time` >= 0
    /// the camera first turns to `glance_yaw`, then to `yaw_to`.
    std::vector<HelixPlanarPose> motionFrames(const std::vector<Eigen::Vector2d>& path, double yaw_from,
                                              double yaw_to, double since = 0.0,
                                              std::vector<double>* shares = nullptr,
                                              double glance_time = -1.0, double glance_yaw = 0.0) const;

    /// Loops the back end is expected to find in a frame at `pose`, `path`
    /// metres into the mission (as inside rank(); for checks).
    std::vector<HelixPredictedLoop> expectedLoops(const HelixLocalizer& backend,
                                                  const HelixPlanarPose& pose, double z,
                                                  double path);

    /// Take the covariances of the back end; the expected usable share of the
    /// surface (as inside rank(); for checks).
    double expectedShare(const HelixLocalizer& backend);

    /// What stands behind the first motion of the last rank(), for figures (one
    /// line of JSON, needs config.explain): the keyframes with their surface and
    /// its probability to be usable now and after the motion, all motions, and
    /// the loss against the time of the next loop closure.
    std::string explainJson(const std::vector<HelixMotionGoal>& ranked) const;

    const HelixSurfaceGrid& surface() const { return surface_; }
    const HelixAccuracyModel& accuracy() const { return accuracy_; }
    const HelixUsablePlannerConfig& config() const { return config_; }
    const HelixLoopSchedule& schedule() const { return schedule_; }
    /// Per keyframe: 1 when it was taken in a motion with a look back (a glance or a revisit).
    const std::vector<char>& lookedBack() const { return looked_; }
    double kappa() const { return kappa_gain_ > 0.0 ? kappa_surface_ / kappa_gain_ : 0.0; }

private:
    /// The covariances of the back end, for the poses the surface is kept with.
    bool takeCovariance(const HelixLocalizer& backend);
    /// Errors from the best place of the map as a whole, see HelixAccuracyModel::place().
    void placeWhole(HelixAccuracyModel& model) const;
    /// What follows from them: the noise of a step and the errors inside the submaps.
    void measureErrors(const HelixLocalizerConfig& rules);
    /// What came of the motion of noteFlown().
    void settle(const HelixLocalizer& backend);
    /// Loops the back end would find in a frame at `pose`, `path` metres into
    /// the mission.
    void predictLoops(const HelixLocalizer& backend, const HelixPlanarPose& pose, double z,
                      double path, int frame, std::vector<HelixPredictedLoop>& out) const;
    /// First and last keyframe of the submap that a loop with keyframe `index`
    /// is registered against.
    std::pair<int, int> submapOf(const HelixLocalizerConfig& rules, int index) const;
    /// Values of a motion from its frames, `lengths` metres after the newest keyframe.
    void evaluate(const HelixLocalizer& backend, double z, double path_now, double since_length,
                  const std::vector<double>& lengths, HelixMotionGoal& goal) const;
    double usable(const std::vector<Eigen::Matrix3d>& marginals) const;
    /// What the promised loops of a motion bring back. Every frame that sees an
    /// old place is a try of its own, so this is an average over the sets of
    /// loops that may close: all sets of up to five loops, 32 draws of more.
    /// `quick`: as if all of them closed or none. This also leaves out those
    /// that the back end would not try.
    void promise(HelixMotionGoal& goal, bool quick) const;
    /// Pr(new surface seen from `at` is usable) with this pose covariance.
    double sureOf(const HelixPlanarPose& at, const Eigen::Matrix3d& head) const;
    /// New surface per unit of the explorer's gain [units].
    double surfacePerGain() const { return kappa_gain_ > 0.0 ? kappa() : kappa_surface_; }
    /// New surface that a motion is expected to show [units].
    double newSurface(const HelixMotionGoal& goal) const { return surfacePerGain() * goal.gain; }
    /// What is left of `time` [s] once the new surface that was shown in it is
    /// counted as time, at rate_.
    double behind(double time, double surface) const;
    /// The time [s] that a goal of the explorer loses against its best one.
    double delayOf(double time, double surface) const { return behind(time, surface) - best_behind_; }
    /// New surface per second from which the exploration still to come starts.
    double steadyRate() const;
    /// New surface per second that looks back show beyond what the explorer counts on them [units/s].
    double gapsRate() const;
    /// Note how much of what the looks back did to the map is still there.
    void measureWear(const std::vector<Eigen::Matrix3d>& marginals);
    /// Rate at which it wore off so far [1/s].
    double wearRate() const;
    /// Explorer goals that can follow a revisit, with the paths from them.
    struct Follower {
        int index = 0;
        HelixPlanarPose pose;
        double time = 0.0;     ///< [s] straight from the robot
        double surface = 0.0;  ///< new surface it shows [units]
        double alone = 0.0;    ///< gain of its frames, straight from the robot
        HelixFreePaths paths;
        bool direct = false;   ///< no known-free path leads there, so the robot flies straight
        double distance(const Eigen::Vector2d& from) const;  ///< [m] of the way to it, infinity: none
        std::vector<Eigen::Vector2d> way(const Eigen::Vector2d& from) const;
    };
    /// Give a revisit the follower that delays the exploration least, or
    /// (greedy) the one with the best value per second of both.
    void follow(HelixMotionGoal& goal, const std::vector<Follower>& followers) const;
    /// The motion to `goal` with a look aside: at every frame of it, in eight
    /// directions.
    std::vector<HelixMotionGoal> glancesOf(const HelixMotionGoal& goal, const HelixPlanarPose& robot,
                                           double since) const;
    /// Count the new surface that the frames of a revisit (with the way to its
    /// follower) or of a glance show more, or less, than the explorer goal alone.
    void credit(HelixMotionGoal& goal, const std::vector<Follower>& followers, double since,
                const FramesGain& gain) const;
    /// Covariance at `to` of a robot that is at `from` with `covariance` and gets
    /// there in `time` seconds over `length` metres. It is known as well as after
    /// the same time in the mission so far.
    Eigen::Matrix3d drifted(const Eigen::Matrix3d& covariance, const HelixPlanarPose& from,
                            const HelixPlanarPose& to, double time, double length) const;
    /// The covariance `head` of a revisit goal, carried on to its follower.
    Eigen::Matrix3d carry(const HelixMotionGoal& goal, const Eigen::Matrix3d& head) const {
        return goal.next < 0 ? head : drifted(head, goal.pose, goal.pose_next, goal.time_next, goal.length_next);
    }
    /// PARETO: the loop costs least before the next goal of the explorer, not
    /// between two later ones of a tour through the followers or at its end.
    bool nextOnTour(const HelixMotionGoal& goal, const std::vector<Follower>& followers) const;

    /// What a loop closure some time from now does: like one that is to be had now.
    struct LaterLoop {
        double gain = 0.0;      ///< old surface it would bring back now [units]
        Eigen::Matrix3d head = Eigen::Matrix3d::Zero();  ///< covariance of the robot after it
        Eigen::Matrix3d then = Eigen::Matrix3d::Zero();  ///< and where the exploration goes on
        double yaw = 0.0;       ///< heading there
        double since = 0.0;     ///< [s] that the loop is ago there
        // The offers are the cheapest motions that locate the robot.
        double more = 0.0;      ///< [s] by which this one costs more
        double late = 0.0;      ///< [s] by which it closes later than that one after its delay
    };
    LaterLoop laterLike(const HelixMotionGoal& goal) const;
    /// Fill what a loop like that of this motion costs more than the offer that is there now.
    void compare(const HelixMotionGoal& goal, LaterLoop& loop) const;
    /// What it costs at a decision to see an old place again.
    struct Prices {
        struct Step {
            double age = 0.0;    ///< [s] a place that is at least this old
            double price = 0.0;  ///< [s] of the cheapest motion that sees one
            double late = 0.0;   ///< [s] as in HelixLoopSchedule::Offer
            int motion = -1;     ///< which one it is
        };
        double time = 0.0;        ///< [s] of the mission
        std::vector<Step> steps;  ///< the oldest and dearest first
        Step at(double age) const;  ///< infinity when no motion sees a place of this age
        /// The same `after` seconds without a loop. Beyond the age `known` it grows on in proportion.
        Step after(double after, double known) const;
    };
    /// Of these motions. A place counts when the look is more likely than not
    /// to locate the robot within the tolerance.
    Prices pricesOf(const std::vector<const HelixMotionGoal*>& motions) const;
    /// Prices of the later loops for the schedule, from those of the mission so far.
    /// `since` is the time that all of them cost as much as after, without offer_rise.
    std::vector<HelixLoopSchedule::Offer> laterOffers(double since) const;
    /// The one of these that is there now, `since` seconds after the robot knew its place.
    int offerNow(double since) const;
    /// Seconds since the robot knew its place this well (Pr(new surface is usable)).
    double sinceKnown(double sure) const;
    /// Covariance of a step of this length [m] to a new frame, matched with the one before it.
    Eigen::Matrix3d stepCovariance(const HelixLocalizerConfig& rules, double length, double turn) const;
    /// Fill ahead_ from the mission so far, for the time that is left.
    void lookAhead(const HelixLocalizer& backend, double time_left);
    /// Fill fade_ for the time that is left: the share of what this loop would
    /// bring back now that it still brings back after more exploring.
    void lookLater(const HelixMotionGoal& loop);
    /// Variances (position, position, heading) of a pose relative to the one
    /// `time` seconds before it, in six stretches of the mission so far without
    /// the loops that this planner flew for.
    std::vector<Eigen::Vector3d> driftAfter(double time) const;
    /// Old surface that is usable after `loop`, made `later` seconds from now [units].
    double usableAfter(const LaterLoop& loop, double later) const;
    /// Schedule of a robot that goes on after this loop. Every later loop does the same again.
    HelixLoopSchedule scheduleFrom(const LaterLoop& loop) const;
    /// State of the schedule for a robot at `at` with this covariance and
    /// `usable_then` units of the old surface usable, `later` seconds from now
    /// and `since` seconds after it knew its place.
    HelixLoopSchedule::State stateAt(const HelixPlanarPose& at, const Eigen::Matrix3d& covariance,
                                     double usable_then, double later, double since, const LaterLoop& loop) const;
    /// Fit schedule_ to the revisits. False when none of them has a loop.
    bool plan(const std::vector<HelixMotionGoal>& revisits, HelixUsablePlannerStats& stats);
    /// How long the surface of every keyframe is out of tolerance, by the present belief.
    void keepAccounts(const std::vector<Eigen::Matrix3d>& marginals);
    /// Score of a motion for `balance`: what its loops pay off, minus what its delay costs.
    void weigh(HelixMotionGoal& goal, double anyway) const;
    /// Expected loss and score of a motion (with its follower) under schedule_.
    void judge(HelixMotionGoal& goal) const;
    /// The rule may look back now.
    bool due() const;
    /// Score of a motion on its own: the explorer's (gain per second), the
    /// greedy one of USABLE, or the place of TRACE.
    void score(HelixMotionGoal& goal) const;
    /// Scores of PARETO over the whole list.
    void compromise(std::vector<HelixMotionGoal>& goals) const;

    HelixUsablePlannerConfig config_;
    std::vector<std::vector<double>> draws_;  ///< [loop][set] in (0, 1), evenly spread over the sets
    HelixSurfaceGrid surface_;
    HelixAccuracyModel accuracy_;
    HelixLoopForecast forecast_;   ///< of accuracy_
    /// Of every keyframe: mean covariance of the poses in its submap, relative to it.
    std::vector<Eigen::Matrix3d> submap_error_;
    double step_xy_ = 1.0;         ///< variance of a step in the graph / of its odometry
    double step_yaw_ = 1.0;
    HelixToleranceTable table_;
    HelixFreePaths paths_;
    HelixLoopSchedule schedule_;

    double kappa_surface_ = 0.0;
    double kappa_gain_ = 0.0;
    int new_surface_ = 0;          ///< since the last settle()
    double grown_ = 0.0;           ///< new surface of the last motions of the explorer, with forgetting [units]
    double grown_time_ = 0.0;      ///< and their time [s]
    double gaps_seen_ = 0.0;       ///< new surface of the last looks back that nobody counted, with forgetting [units]
    double gaps_time_ = 0.0;       ///< and their time [s]
    HelixMotionGoal flown_;
    bool flown_open_ = false;      ///< flown_ is not settled yet
    int flown_from_ = 0;           ///< keyframes there were when it started
    std::size_t loops_seen_ = 0;   ///< records of the back end settled so far
    int looked_back_ = 0;          ///< keyframes there were after the last revisit
    bool aside_ = false;           ///< the last motion led to an old place, not to a goal of the explorer
    std::vector<Prices> past_;     ///< at every decision so far that was made at a goal of the explorer
    double promised_ = 0.0;        ///< sum of the success of all motions flown
    int kept_ = 0;                 ///< and those with a promised loop that closed one
    /// Odds that the back end closes no loops here at all, whatever the frames
    /// show. Every promise that fails raises them, a loop takes them back.
    double doubt_ = 1e-3;
    /// Per keyframe: taken in a motion with a look back. The explorer alone might have closed the
    /// loops of a glance as well, but it cannot tell, so none of them counts for the time to come.
    std::vector<char> looked_;
    /// The surface seen between two looks back that closed a loop: the second one left some of it out of
    /// tolerance. Per keyframe, how much more than on average [units]. Later on these differences vanish.
    std::vector<double> effect_;
    int repaired_to_ = 0;                 ///< keyframes there were after the last such look
    double effect_made_ = 0.0;            ///< sum of the squares: what the differences were at first [units]
    double effect_left_ = 0.0;            ///< what is left of them now, by the present belief [units]
    double effect_time_ = 0.0;            ///< and its sum over the time so far [units s]
    int effect_until_ = 0;                ///< keyframes there were when it was summed
    std::vector<double> waited_;          ///< [s] since every keyframe was taken
    std::vector<double> held_;            ///< of these, for how many its surface was usable, or has become so since
    std::vector<double> share_before_;    ///< probability that it is, at the last rank()
    int waited_until_ = 0;                ///< keyframes there were then
    std::vector<double> surface_before_;  ///< of every keyframe at the last rank() [units]
    double usable_before_ = 0.0;          ///< and how much of it was expected to be usable

    // ---- of the current rank() ----
    HelixPlanarPose robot_;
    double usable_now_ = 0.0;
    double trace_now_ = 0.0;
    double log_det_now_ = 0.0;
    double head_deviation_ = 0.0;
    double surfels_ = 0.0;
    double rate_ = 0.0;            ///< best new surface per second of the explorer [units/s]
    double best_behind_ = 0.0;     ///< behind() of its best goal [s], 0 unless rate_ is another one
    double time_left_ = 0.0;
    double later_step_ = 1.0;      ///< [s] between the entries of the tables
    double lasts_ = 0.0;           ///< [s] for which it matters what a loop brings back now
    double recent_ = 0.0;          ///< surface since the last look back [units]
    std::vector<double> known_;    ///< sureOf() every keyframe
    Prices prices_;                ///< of this decision
    HelixAccuracyModel walk_;      ///< without any loop
    HelixAccuracyModel own_;       ///< without the loops that this planner flew for
    HelixLookAhead ahead_;         ///< the time before the next loop, a random walk (walk_)
    HelixLookAhead between_;       ///< and the same time once this loop is closed (own_)
    std::vector<double> fade_;     ///< after 0, later_step_, 2 later_step_, ... [s]
    LaterLoop later_;              ///< the loops after the motion that is judged
    std::vector<HelixLoopSchedule::Offer> later_offers_;  ///< and what they cost
    int offer_now_ = HelixLoopSchedule::kNone;            ///< the one of these that is there now
    HelixLoopSchedule::State now_;
    HelixLoopSchedule::Best plan_;  ///< from now_
    std::vector<Eigen::Matrix3d> explained_;  ///< marginals after the first motion
};

}  // namespace hesfm

#endif  // HESFM_HELIX_USABLE_PLANNER_H
