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
 * When? The planner compares two futures. Either the robot flies this motion now
 * and goes on as lately, or it only goes on as lately. In both the map grows as
 * fast as lately, and as much of the new surface becomes usable as of what the
 * last motions of the explorer have found, because later looks take care of it.
 * So the motion changes two things. The surface seen so far becomes usable, and
 * everything that is still to come comes later. The mission is judged by the usable
 * surface, summed over the time. In this measure a look back is worth
 *     surface it brings back within the tolerance x time left after it,
 * and its price is
 *     delay x surface still to come x usable share of the surface found lately.
 * The planner flies the motion with the largest worth minus price, where the
 * explorer's own goal has the loops on its way. So the robot looks back as soon as
 * this gives a better mission, and no threshold, interval or weight is needed.
 * Waiting for a look that brings back more at once does not help much: a loop ties
 * the two ends of a stretch and leaves errors in its middle, so what waits too long
 * does not come back at all.
 * The delay is the time of the look minus the time in which exploring shows as much
 * new surface as the look does. It is never negative, a look that seems to save time
 * on this count does not do so in flight. One rate says how fast exploring is, for
 * the delay and for the surface still to come: the growth of the map while the
 * explorer's own goals are flown. This rate, the usable share, the surface per unit
 * of the explorer's gain and the noise of a step are measured during the mission.
 *
 * The other rules of HelixGoalRule are baselines. They see the same revisits
 * with the same goals after them, the same predicted loops with the same
 * success and the same back end. All rules fly at most one revisit between two
 * goals of the explorer.
 * TIMER, DETOUR and THRESHOLD fix only when to look back and take the place that
 * is worth most by the rule above. TRACE and PARETO also choose the place, by the
 * uncertainty of the graph.
 */

#ifndef HESFM_HELIX_USABLE_PLANNER_H
#define HESFM_HELIX_USABLE_PLANNER_H

#include "hesfm/helix_localizer.h"
#include "hesfm/helix_loop_forecast.h"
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
    USABLE,     ///< look back when this is worth more than it costs (ours)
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
    int max_views = 400;             ///< revisit goals evaluated; when there are more, far ones only at twice the spacing
    int judged = 64;                 ///< motions that look back which are judged, the ones that hardly any other beats
    double revisit_spacing = 1.0;    ///< [m] between positions of revisit goals
    int followers = 6;               ///< explorer goals that may follow a revisit
    double follower_spacing = 1.5;   ///< [m] between them

    // ---- parts of USABLE, for ablations ----
    bool may_fail = true;            ///< false: every promised loop counts as sure
    bool usable_only = true;         ///< a delay costs the surface still to come that will be usable; false: all of it
    /// This share is taken from the map so far, where the surface of a motion counts so much less after every
    /// further motion of the explorer. 1: all of the map alike.
    double lately = 0.6;
    double decline = 1.0;            ///< share of the exploration rate that is gone at the end
    /// A second of a flight to an old place delays the exploration by this much
    /// [s] (all rules). The rule has none (1), for checks.
    double look_share = 1.0;
    bool know_time = true;           ///< false: nobody tells the planner when the mission ends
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

    // ---- filled by rank() ----
    double length = 0.0;   ///< [m]
    double time = 0.0;     ///< [s]
    double value_old = 0.0;  ///< expected change of the usable old surface [units], see also came_old
    int next = -1;           ///< the explorer goal that follows a revisit
    HelixPlanarPose pose_next;
    double length_next = 0.0;  ///< [m] from here to that goal
    double time_next = 0.0;  ///< [s]
    double surface = 0.0;    ///< new surface it shows, with its follower [units]
    double delay = 0.0;      ///< [s] by which it delays the exploration
    double worth = 0.0;      ///< the surface that its loops bring back x the time left after them [units s]
    double price = 0.0;      ///< what its delay costs [units s]
    double score = 0.0;    ///< of the rule
    int loops = 0;         ///< predicted loop closures
    double success = 1.0;  ///< probability that at least one of them comes true
    double trace_drop = 0.0; ///< trace of the covariance of all keyframes: now minus after, if a loop comes true
    double log_det_drop = 0.0;  ///< mean log det of the marginals: now minus after, if a loop comes true
    std::vector<HelixPlanarPose> frames;
    std::vector<Eigen::Matrix3d> odometry;   ///< covariance of the step to every frame
    std::vector<HelixPredictedLoop> promised;  ///< every old place that a frame sees
};

struct HelixUsablePlannerStats {
    int explorer_goals = 0;
    int revisit_views = 0;        ///< goals evaluated with all their frames
    int revisit_goals = 0;        ///< of these, with a loop that brings something
    double usable_share = 0.0;    ///< expected usable share of the surface now
    double share_lately = 1.0;    ///< and of the surface that the last motions of the explorer have found
    double head_deviation = 0.0;  ///< [m] of the newest pose from the first one
    double kappa = 0.0;           ///< [units of surface per unit of gain]
    double gain_rate = 0.0;       ///< best gain per second of the explorer's goals
    double trace_drop = 0.0;      ///< largest of the revisit goals
    double look_worth = 0.0;      ///< worth of the look back that is worth most beyond its price [units s]
    double look_price = 0.0;      ///< and this price [units s]
    double success = 1.0;         ///< motions that closed a loop so far / promised (sum of their success)
    double came_old = 0.0;        ///< what the last motion brought back of the surface before it [units]
    double rate = 0.0;            ///< new surface per second at which the map grows while it explores [units/s]
    double step_share = 1.0;      ///< variance of a step after the matches / of its odometry
    bool due = false;             ///< the rule wants to look back, if there is a loop to be had
    double ms_covariance = 0.0;
    double ms_paths = 0.0;        ///< explorer goals, paths and look-ahead
    double ms_first = 0.0;        ///< evaluation of the revisit goals
    double ms_second = 0.0;       ///< price and score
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
    /// long as it has lasted). `since` [s] after the newest keyframe. `gain` is
    /// needed for goals without one.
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
    /// spreads the motion evenly over its whole time.
    std::vector<HelixPlanarPose> motionFrames(const std::vector<Eigen::Vector2d>& path, double yaw_from,
                                              double yaw_to, double since = 0.0,
                                              std::vector<double>* shares = nullptr) const;

    /// Loops the back end is expected to find in a frame at `pose`, `path`
    /// metres into the mission (as inside rank(); for checks).
    std::vector<HelixPredictedLoop> expectedLoops(const HelixLocalizer& backend,
                                                  const HelixPlanarPose& pose, double z,
                                                  double path);

    /// Take the covariances of the back end; the expected usable share of the
    /// surface (as inside rank(); for checks).
    double expectedShare(const HelixLocalizer& backend);

    /// What stands behind the first motion of the last rank(), for figures (one
    /// line of JSON, needs config.explain): the keyframes with their surface, its
    /// probability to be usable now and after the motion, and all motions.
    std::string explainJson(const std::vector<HelixMotionGoal>& ranked) const;

    const HelixSurfaceGrid& surface() const { return surface_; }
    /// The surface as it counted at the last rank().
    const HelixSurfaceGrid::Holding& held() const { return held_; }
    const HelixAccuracyModel& accuracy() const { return accuracy_; }
    const HelixUsablePlannerConfig& config() const { return config_; }
    double kappa() const { return kappa_gain_ > 0.0 ? kappa_surface_ / kappa_gain_ : 0.0; }

private:
    /// The rule weighs the uncertainty of the whole graph and not of the surface.
    bool byGraph() const { return config_.rule == HelixGoalRule::TRACE || config_.rule == HelixGoalRule::PARETO; }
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
    void evaluate(const HelixLocalizer& backend, double z, double path_now, const std::vector<double>& lengths,
                  HelixMotionGoal& goal) const;
    /// What the promised loops of a motion bring back. Every frame that sees an
    /// old place is a try of its own, so this is an average over the sets of
    /// loops that may close: all sets of up to five loops, 32 draws of more.
    /// `quick`: as if all of them closed or none. This also leaves out those
    /// that the back end would not try.
    void promise(HelixMotionGoal& goal, bool quick) const;
    /// New surface per unit of the explorer's gain [units].
    double surfacePerGain() const { return kappa_gain_ > 0.0 ? kappa() : kappa_surface_; }
    /// New surface that a motion is expected to show [units].
    double newSurface(const HelixMotionGoal& goal) const { return surfacePerGain() * goal.gain; }
    /// What is left of `time` [s] once the new surface that was shown in it is
    /// counted as time, at rate_.
    double behind(double time, double surface) const;
    /// The time [s] that another goal of the explorer loses against its own choice. None of them saves time, or
    /// a look back would be paid by the goal after it.
    double delayOf(double time, double surface) const { return std::max(behind(time, surface) - behind_own_, 0.0); }
    /// Which keyframe holds which surface, and how likely it is usable now. Returns how much
    /// more of the surface at the last call is usable [units].
    double noteSurface();
    /// Usable share of the surface that the last motions of the explorer have found, as the map stands now.
    double shareLately() const;
    /// Explorer goals that can follow a revisit, with the paths from them.
    struct Follower {
        int index = 0;
        HelixPlanarPose pose;
        double time = 0.0;     ///< [s] straight from the robot
        double surface = 0.0;  ///< new surface it shows [units]
        HelixFreePaths paths;
        bool direct = false;   ///< no known-free path leads there, so the robot flies straight
        double distance(const Eigen::Vector2d& from) const;  ///< [m] of the way to it, infinity: none
        std::vector<Eigen::Vector2d> way(const Eigen::Vector2d& from) const;
    };
    /// Give a revisit the follower that delays the exploration least.
    void follow(HelixMotionGoal& goal, const std::vector<Follower>& followers) const;
    /// PARETO: the loop costs least before the next goal of the explorer, not
    /// between two later ones of a tour through the followers or at its end.
    bool nextOnTour(const HelixMotionGoal& goal, const std::vector<Follower>& followers) const;

    /// Covariance of a step of this length [m] to a new frame, matched with the one before it.
    Eigen::Matrix3d stepCovariance(const HelixLocalizerConfig& rules, double length, double turn) const;
    /// New surface that will still be seen until the end of the mission [units].
    double stillToCome() const;
    /// Worth, price and score of a motion.
    void weigh(HelixMotionGoal& goal) const;
    /// The rule may look back now.
    bool due() const;
    /// Score of a motion on its own: the explorer's (gain per second), or the
    /// place of TRACE.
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

    double kappa_surface_ = 0.0;
    double kappa_gain_ = 0.0;
    int new_surface_ = 0;          ///< since the last settle()
    double grown_ = 0.0;           ///< new surface of the last motions of the explorer, with forgetting [units]
    double grown_time_ = 0.0;      ///< and their time [s]
    HelixMotionGoal flown_;
    bool flown_open_ = false;      ///< flown_ is not settled yet
    bool looked_ = false;          ///< the last motion was a revisit
    int flown_from_ = 0;           ///< keyframes there were when it started
    std::size_t loops_seen_ = 0;   ///< records of the back end settled so far
    int looked_back_ = 0;          ///< keyframes there were after the last revisit
    double promised_ = 0.0;        ///< sum of the success of all motions flown
    int kept_ = 0;                 ///< and those with a promised loop that closed one
    /// Odds that the back end closes no loops here at all, whatever the frames
    /// show. Every promise that fails raises them, a loop takes them back.
    double doubt_ = 1e-3;
    int explored_ = 0;             ///< motions of the explorer that are settled
    std::vector<int> motion_of_;   ///< of every keyframe: how many there were with the one it was taken in
    HelixSurfaceGrid::Holding held_;       ///< the surface as it counted at the last rank()
    std::vector<Eigen::Vector2d> centre_;  ///< of every keyframe: centre of what it saw, map frame
    std::vector<double> share_;            ///< and the probability that it is usable

    // ---- of the current rank() ----
    HelixPlanarPose robot_;
    double usable_now_ = 0.0;
    double share_lately_ = 1.0;    ///< usable share of the surface that the last motions of the explorer have found
    double trace_now_ = 0.0;
    double log_det_now_ = 0.0;
    double head_deviation_ = 0.0;
    double surfels_ = 0.0;
    double rate_ = 0.0;            ///< new surface per second while the robot explores [units/s]
    double behind_own_ = 0.0;      ///< behind() of the explorer's own choice [s]
    double time_left_ = 0.0;
    std::vector<Eigen::Matrix3d> explained_;  ///< marginals after the first motion
};

}  // namespace hesfm

#endif  // HESFM_HELIX_USABLE_PLANNER_H
