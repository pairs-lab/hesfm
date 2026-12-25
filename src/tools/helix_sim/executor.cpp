/**
 * @file executor.cpp
 * @brief Goal executor of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/executor.h"

#include "hesfm/helix_cpu_timer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace helix_sim {

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kPi = 3.14159265358979323846;
constexpr double kArcEps = 1e-6;  ///< [m] a frame this close to the end is the end frame
constexpr double kTimeEps = 1e-9; ///< [s] a budget this close to its end has ended
/// [m] how far outside the navigable cells a vehicle may stop and still get a path
constexpr double kLinkSnapRadius = 0.5;

double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

std::string poseJson(const RobotPose& p) {
    return "{\"x\": " + fixed(p.x, 4) + ", \"y\": " + fixed(p.y, 4) + ", \"z\": " +
           fixed(p.z, 4) + ", \"yaw\": " + fixed(p.yaw, 5) + "}";
}

std::string causesJson(const std::array<int, kNumNotNavigableCauses>& causes) {
    std::string out = "{";
    for (int c = 0; c < kNumNotNavigableCauses; ++c) {
        out += std::string(c ? ", " : "") + "\"" +
               notNavigableCauseName(static_cast<NotNavigableCause>(c)) + "\": " +
               std::to_string(causes[c]);
    }
    return out + "}";
}

std::string rejectedJson(const std::array<int, kNumRejectReasons>& rejected) {
    std::string out = "{";
    for (int r = 0; r < kNumRejectReasons; ++r) {
        out += std::string(r ? ", " : "") + "\"" +
               rejectReasonName(static_cast<RejectReason>(r)) + "\": " +
               std::to_string(rejected[r]);
    }
    return out + "}";
}

/// Point at arc length `s` of a polyline (clamped to its ends).
Eigen::Vector2d pointAtArc(const std::vector<Eigen::Vector2d>& waypoints, double s) {
    if (waypoints.empty()) {
        return Eigen::Vector2d::Zero();
    }
    double walked = 0.0;
    for (std::size_t i = 1; i < waypoints.size(); ++i) {
        const double seg = (waypoints[i] - waypoints[i - 1]).norm();
        if (seg > 0.0 && s <= walked + seg) {
            const double t = std::max(0.0, (s - walked) / seg);
            return waypoints[i - 1] + t * (waypoints[i] - waypoints[i - 1]);
        }
        walked += seg;
    }
    return waypoints.back();
}

/// The first `s` metres of a polyline (its end is pointAtArc(waypoints, s)).
std::vector<Eigen::Vector2d> pathPrefix(const std::vector<Eigen::Vector2d>& waypoints, double s) {
    std::vector<Eigen::Vector2d> out;
    if (waypoints.empty()) {
        return out;
    }
    out.push_back(waypoints.front());
    double walked = 0.0;
    for (std::size_t i = 1; i < waypoints.size(); ++i) {
        const double seg = (waypoints[i] - waypoints[i - 1]).norm();
        if (walked + seg >= s) {
            out.push_back(pointAtArc(waypoints, s));
            return out;
        }
        walked += seg;
        out.push_back(waypoints[i]);
    }
    return out;
}

}  // namespace

// =============================================================================
// Configuration
// =============================================================================

ExecutorConfig executorConfigFrom(const SimConfig& config) {
    ExecutorConfig e;
    e.budget_path = config.budget_path_m;
    e.budget_time = config.budget_time_s;
    e.budget_steps = config.budget_steps;
    e.goal_overhead = config.goal_overhead_s;
    e.speed = config.speed_m_s;
    e.yaw_rate = config.yaw_rate_rad_s;
    e.plan_time = config.plan_time_s;
    e.frame_spacing = config.frame_spacing_m;
    e.frame_period = config.frame_period_s;
    e.z_flight = config.z_flight;
    e.start_panorama_frames = config.start_panorama_frames;
    e.no_goal_stop = config.no_goal_stop;
    return e;
}

std::string executorConfigJson(const ExecutorConfig& c) {
    std::ostringstream o;
    o << "{\"snap_radius\": " << fixed(c.snap_radius, 3)
      << ", \"min_move\": " << fixed(c.min_move, 3)
      << ", \"min_turn_deg\": " << fixed(c.min_turn_deg, 2)
      << ", \"fallback_turn_deg\": " << fixed(c.fallback_turn_deg, 2)
      << ", \"max_fallbacks\": " << c.max_fallbacks
      << ", \"frame_spacing\": " << fixed(c.frame_spacing, 3)
      << ", \"frame_period\": " << fixed(c.frame_period, 3)
      << ", \"speed\": " << fixed(c.speed, 3)
      << ", \"yaw_rate\": " << fixed(c.yaw_rate, 3)
      << ", \"plan_time\": " << fixed(c.plan_time, 3)
      << ", \"goal_overhead\": " << fixed(c.goal_overhead, 3)
      << ", \"budget_path\": " << fixed(c.budget_path, 3)
      << ", \"budget_time\": " << fixed(c.budget_time, 3)
      << ", \"budget_steps\": " << c.budget_steps
      << ", \"wall_clock_cap_s\": " << fixed(c.wall_clock_cap_s, 1)
      << ", \"z_flight\": " << fixed(c.z_flight, 3)
      << ", \"start_panorama_frames\": " << c.start_panorama_frames
      << ", \"no_goal_stop\": " << (c.no_goal_stop ? "true" : "false") << "}";
    return o.str();
}

// =============================================================================
// Goal filtering
// =============================================================================

const char* rejectReasonName(RejectReason reason) {
    switch (reason) {
        case RejectReason::INVALID:
            return "invalid";
        case RejectReason::NOT_NAVIGABLE:
            return "not_navigable";
        case RejectReason::UNREACHABLE:
            return "unreachable";
        case RejectReason::STALL:
            return "stall";
    }
    return "unknown";
}

const char* notNavigableCauseName(NotNavigableCause cause) {
    switch (cause) {
        case NotNavigableCause::OUTSIDE_FOOTPRINT:
            return "outside_footprint";
        case NotNavigableCause::CLEARANCE:
            return "clearance";
        case NotNavigableCause::OTHER:
            return "other";
    }
    return "other";
}

NotNavigableCause notNavigableCause(const NavGrid& grid, double x, double y) {
    const std::size_t cells = static_cast<std::size_t>(grid.numCells());
    if (grid.footprint.size() != cells) {
        return NotNavigableCause::OTHER;
    }
    int i = 0;
    int j = 0;
    if (!grid.cellOf(x, y, i, j) || grid.footprint[grid.index(i, j)] == 0) {
        return NotNavigableCause::OUTSIDE_FOOTPRINT;
    }
    const bool occupied =
        grid.occupied.size() == cells && grid.occupied[grid.index(i, j)] != 0;
    const bool close = grid.distance.size() == cells &&
                       static_cast<double>(grid.distance[grid.index(i, j)]) < grid.clearance;
    return (occupied || close) ? NotNavigableCause::CLEARANCE : NotNavigableCause::OTHER;
}

double wrapAngle(double angle) {
    if (!std::isfinite(angle)) {
        return angle;
    }
    double a = std::fmod(angle, 2.0 * kPi);
    if (a > kPi) {
        a -= 2.0 * kPi;
    } else if (a <= -kPi) {
        a += 2.0 * kPi;
    }
    return a;
}

GoalSelection selectGoal(const NavGrid& grid, const RobotPose& robot,
                         const std::vector<Goal>& goals, const ExecutorConfig& config) {
    GoalSelection sel;
    const Eigen::Vector2d from(robot.x, robot.y);
    const double min_turn = config.min_turn_deg * kPi / 180.0;
    for (std::size_t g = 0; g < goals.size(); ++g) {
        const Goal& goal = goals[g];
        RejectReason reason = RejectReason::INVALID;
        bool ok = false;
        do {
            if (!std::isfinite(goal.x) || !std::isfinite(goal.y) || !std::isfinite(goal.yaw)) {
                reason = RejectReason::INVALID;
                break;
            }
            const Eigen::Vector2d wanted(goal.x, goal.y);
            Eigen::Vector2d snapped;
            if (!snapToNavigable(grid, wanted, config.snap_radius, snapped)) {
                reason = RejectReason::NOT_NAVIGABLE;
                ++sel.not_navigable_cause[static_cast<int>(
                    notNavigableCause(grid, wanted.x(), wanted.y()))];
                break;
            }
            PathResult path = planPath(grid, from, snapped);
            if (!path.found) {
                reason = RejectReason::UNREACHABLE;
                break;
            }
            const double dyaw = wrapAngle(goal.yaw - robot.yaw);
            // A tiny tolerance keeps a move of exactly min_move from being a stall.
            if (path.length < config.min_move - 1e-9 && std::fabs(dyaw) < min_turn - 1e-9) {
                reason = RejectReason::STALL;
                break;
            }
            sel.index = static_cast<int>(g);
            sel.goal = goal;
            sel.goal.x = snapped.x();
            sel.goal.y = snapped.y();
            sel.goal.z = config.z_flight;
            sel.goal.yaw = wrapAngle(goal.yaw);
            sel.snap_distance = (snapped - wanted).norm();
            sel.snapped = sel.snap_distance > 0.0;
            sel.path = std::move(path);
            sel.dyaw = dyaw;
            ok = true;
        } while (false);
        if (ok) {
            break;
        }
        sel.rejected.push_back(reason);
        ++sel.rejected_by_reason[static_cast<int>(reason)];
    }
    return sel;
}

// =============================================================================
// Motion and clock
// =============================================================================

double motionDuration(double path_length, double abs_turn, const ExecutorConfig& config) {
    return config.goal_overhead + path_length / config.speed + abs_turn / config.yaw_rate;
}

double stepDuration(double path_length, double abs_turn, const ExecutorConfig& config) {
    // plan_time + motionDuration(), summed in this order: with no overhead it
    // is bit for bit the clock of the first protocol.
    return (config.plan_time + config.goal_overhead) + path_length / config.speed +
           abs_turn / config.yaw_rate;
}

namespace {

/// A motion that the time budget ends before the robot moves: no frame.
MotionPlan noMotion(double max_time) {
    MotionPlan plan;
    plan.truncated = true;
    plan.cut = MotionCut::TIME;
    plan.duration = std::max(max_time, 0.0);
    return plan;
}

/// Frames in time: the robot stands for plan_time, then moves evenly over the
/// rest of the step along `waypoints` (empty: a turn on the spot) by the
/// signed turn `dyaw_full`; `end` metres of the path are flown.
MotionPlan timedMotion(const RobotPose& from, const std::vector<Eigen::Vector2d>& waypoints,
                       double end, double dyaw, bool path_cut, bool exact_goal, double goal_yaw,
                       const ExecutorConfig& config, double max_time, double start_time,
                       double glance_time = -1.0, double glance_yaw = 0.0) {
    MotionPlan plan;
    plan.truncated = path_cut;
    plan.cut = path_cut ? MotionCut::PATH : MotionCut::NONE;
    // First turn, up to the look aside, and second turn, on to the final yaw.
    const bool glance = glance_time >= 0.0;
    const double there = glance ? wrapAngle(glance_yaw - from.yaw) : dyaw;
    const double back = glance ? wrapAngle(from.yaw + dyaw - glance_yaw) : 0.0;
    const double full_duration = stepDuration(end, std::fabs(there) + std::fabs(back), config);
    const double moving = full_duration - config.plan_time;
    // Share of the motion done at step time tau.
    const auto shareAt = [&](double tau) {
        if (!(moving > 0.0)) {
            return 1.0;
        }
        return std::min(std::max((tau - config.plan_time) / moving, 0.0), 1.0);
    };
    const double aside = glance ? shareAt(glance_time) : 1.0;
    // Shares of the two turns that are done with this share of the motion.
    const auto firstTurn = [&](double share) { return share < aside ? share / aside : 1.0; };
    const auto secondTurn = [&](double share) { return share > aside ? (share - aside) / (1.0 - aside) : 0.0; };
    double duration = full_duration;
    double done = 1.0;
    if (max_time < full_duration - kTimeEps) {
        duration = std::max(max_time, 0.0);
        done = shareAt(duration);
        plan.truncated = true;
        plan.cut = MotionCut::TIME;
    }
    const auto poseAt = [&](double share) {
        MotionFrame f;
        const Eigen::Vector2d p = waypoints.empty() ? Eigen::Vector2d(from.x, from.y)
                                                    : pointAtArc(waypoints, share * end);
        f.x = p.x();
        f.y = p.y();
        f.arc = share * end;
        f.yaw = wrapAngle(from.yaw + firstTurn(share) * there + secondTurn(share) * back);
        return f;
    };
    // Ticks of the mission clock inside (start_time, start_time + duration].
    const double period = config.frame_period;
    for (double k = std::floor((start_time + kTimeEps) / period) + 1.0;; k += 1.0) {
        const double tau = k * period - start_time;
        if (tau > duration + kTimeEps) {
            break;
        }
        MotionFrame f = poseAt(shareAt(std::min(tau, duration)));
        f.time = std::min(tau, duration);
        plan.frames.push_back(f);
    }
    MotionFrame last = poseAt(done);
    last.time = duration;
    last.observe = false;
    if (exact_goal && !plan.truncated) {
        last.yaw = wrapAngle(goal_yaw);  // exactly the goal yaw
        if (!waypoints.empty()) {
            last.x = waypoints.back().x();
            last.y = waypoints.back().y();
        }
    }
    plan.frames.push_back(last);
    plan.length = done * end;
    plan.turn = firstTurn(done) * std::fabs(there) + secondTurn(done) * std::fabs(back);
    plan.duration = duration;
    return plan;
}

}  // namespace

MotionPlan planMotion(const RobotPose& from, const std::vector<Eigen::Vector2d>& waypoints,
                      double goal_yaw, double max_length, const ExecutorConfig& config,
                      double max_time, double start_time, double glance_time, double glance_yaw) {
    if (config.frame_period > 0.0) {
        const double full = pathLength(waypoints);
        const double dyaw = wrapAngle(goal_yaw - from.yaw);
        double end = full;
        double turn = dyaw;
        bool path_cut = false;
        if (max_length < full - kArcEps) {
            end = std::max(max_length, 0.0);
            turn = full > 0.0 ? dyaw * end / full : dyaw;
            path_cut = true;
        }
        return timedMotion(from, waypoints, end, turn, path_cut, true, goal_yaw, config, max_time,
                           start_time, glance_time, glance_yaw);
    }
    // Spent before the robot moves.
    const double before = config.plan_time + config.goal_overhead;
    if (max_time <= before + kTimeEps) {
        return noMotion(max_time);
    }
    MotionPlan plan;
    const double full = pathLength(waypoints);
    const double dyaw = wrapAngle(goal_yaw - from.yaw);
    double end = full;
    if (max_length < full - kArcEps) {
        end = std::max(max_length, 0.0);
        plan.truncated = true;
        plan.cut = MotionCut::PATH;
    }
    // Share of a pure turn that is done: all of it unless the time budget cuts it.
    double turn_share = 1.0;
    if (full > 0.0) {
        // The clock is linear in the arc: where does it reach max_time?
        const double per_metre = 1.0 / config.speed + std::fabs(dyaw) / (full * config.yaw_rate);
        const double reach = (max_time - before) / per_metre;
        if (reach < end - kArcEps) {
            end = std::max(reach, 0.0);
            plan.truncated = true;
            plan.cut = MotionCut::TIME;
        }
    } else if (max_time - before < std::fabs(dyaw) / config.yaw_rate - kTimeEps) {
        turn_share = (max_time - before) * config.yaw_rate / std::fabs(dyaw);
        plan.truncated = true;
        plan.cut = MotionCut::TIME;
    }
    // Share of the turn done at arc s: linear in s; a pure turn happens at once.
    auto share = [&](double s) { return full > 0.0 ? s / full : turn_share; };
    auto frameAt = [&](double s) {
        MotionFrame f;
        const Eigen::Vector2d p =
            waypoints.empty() ? Eigen::Vector2d(from.x, from.y) : pointAtArc(waypoints, s);
        f.x = p.x();
        f.y = p.y();
        f.arc = s;
        f.yaw = wrapAngle(from.yaw + share(s) * dyaw);
        f.time = stepDuration(s, share(s) * std::fabs(dyaw), config);
        return f;
    };
    if (config.frame_spacing > 0.0) {
        for (int k = 1;; ++k) {
            const double s = k * config.frame_spacing;
            if (s >= end - kArcEps) {
                break;
            }
            plan.frames.push_back(frameAt(s));
        }
    }
    MotionFrame last = frameAt(end);
    if (!plan.truncated) {
        last.yaw = wrapAngle(goal_yaw);  // exactly the goal yaw
        if (!waypoints.empty()) {
            last.x = waypoints.back().x();
            last.y = waypoints.back().y();
        }
    }
    plan.length = end;
    plan.turn = share(end) * std::fabs(dyaw);
    plan.duration = stepDuration(plan.length, plan.turn, config);
    if (plan.cut == MotionCut::TIME) {
        last.time = max_time;  // exactly where the budget ends
        plan.duration = max_time;
    }
    plan.frames.push_back(last);
    return plan;
}

MotionPlan planRotation(const RobotPose& from, double turn, const ExecutorConfig& config,
                        double max_time, double start_time) {
    if (config.frame_period > 0.0) {
        return timedMotion(from, {}, 0.0, turn, false, false, 0.0, config, max_time, start_time);
    }
    const double before = config.plan_time + config.goal_overhead;
    if (max_time <= before + kTimeEps) {
        return noMotion(max_time);
    }
    MotionPlan plan;
    double done = turn;
    if (max_time - before < std::fabs(turn) / config.yaw_rate - kTimeEps) {
        const double reached = (max_time - before) * config.yaw_rate;
        done = turn >= 0.0 ? reached : -reached;
        plan.truncated = true;
        plan.cut = MotionCut::TIME;
    }
    MotionFrame f;
    f.x = from.x;
    f.y = from.y;
    f.yaw = wrapAngle(from.yaw + done);
    f.arc = 0.0;
    f.time = plan.cut == MotionCut::TIME ? max_time
                                         : stepDuration(0.0, std::fabs(turn), config);
    plan.frames.push_back(f);
    plan.turn = std::fabs(done);
    plan.duration = f.time;
    return plan;
}

// =============================================================================
// Records
// =============================================================================

std::string cycleJson(const CycleRecord& r) {
    std::ostringstream o;
    o << "{\"step\": " << r.step << ", \"pose_before\": " << poseJson(r.pose_before)
      << ", \"goals\": " << r.num_goals << ", \"examined\": " << r.examined
      << ", \"executed\": " << r.executed << ", \"type\": " << jsonString(r.type)
      << ", \"score\": " << fixed(r.score, 6);
    if (r.executed >= 0) {
        o << ", \"requested\": {\"x\": " << fixed(r.requested.x, 4) << ", \"y\": "
          << fixed(r.requested.y, 4) << ", \"z\": " << fixed(r.requested.z, 4)
          << ", \"yaw\": " << fixed(r.requested.yaw, 5) << "}";
    } else {
        o << ", \"requested\": null";
    }
    o << ", \"snapped\": " << (r.snapped ? "true" : "false")
      << ", \"snap_distance\": " << fixed(r.snap_distance, 4)
      << ", \"rejected\": " << rejectedJson(r.rejected)
      << ", \"not_navigable_cause\": " << causesJson(r.not_navigable_cause)
      << ", \"planned_length\": " << fixed(r.planned_length, 4)
      << ", \"move_length\": " << fixed(r.move_length, 4)
      << ", \"turn\": " << fixed(r.turn, 5)
      << ", \"truncated\": " << (r.truncated ? "true" : "false");
    if (r.cut == MotionCut::TIME) {
        o << ", \"cut_by\": \"time\"";  // written only for a cut by the time budget
    }
    if (r.path_capped) {
        o << ", \"path_cap\": " << fixed(r.requested.max_path, 4);  // only Goal::max_path cuts
    }
    o << ", \"frames\": " << r.frames << ", \"pose_after\": " << poseJson(r.pose_after)
      << ", \"path_length\": " << fixed(r.path_length, 4)
      << ", \"sim_time\": " << fixed(r.sim_time, 4)
      << ", \"c_s\": " << fixed(r.c_s, 6) << ", \"c_m\": " << fixed(r.c_m, 6)
      << ", \"k\": " << fixed(r.k, 6);
    if (!r.policy_json.empty()) {
        o << ", \"policy\": " << r.policy_json;
    }
    if (!r.layers_json.empty()) {
        o << ", \"layers\": " << r.layers_json;
    }
    if (!r.map_json.empty()) {
        o << ", \"map\": " << r.map_json;
    }
    o << ", \"volatile\": {\"ms\": {\"snapshot\": " << fixed(r.ms_snapshot, 3)
      << ", \"plan\": " << fixed(r.ms_plan, 3) << ", \"plan_cpu\": " << fixed(r.ms_plan_cpu, 3)
      << ", \"select\": " << fixed(r.ms_select, 3)
      << ", \"frames\": " << fixed(r.ms_frames, 3) << "}";
    if (!r.policy_volatile_json.empty()) {
        o << ", \"policy\": " << r.policy_volatile_json;
    }
    o << "}}";
    return o.str();
}

std::string executorStatsJson(const ExecutorStats& s) {
    std::ostringstream o;
    o << "{\"policy\": " << jsonString(s.policy)
      << ", \"stop_reason\": " << jsonString(s.stop_reason)
      << ", \"stuck\": " << (s.stuck ? "true" : "false")
      << ", \"steps\": " << s.steps << ", \"frames\": " << s.frames
      << ", \"path_length\": " << fixed(s.path_length, 4)
      << ", \"sim_time\": " << fixed(s.sim_time, 4)
      << ", \"turn\": " << fixed(s.turn, 5) << ", \"motions\": " << s.motions
      << ",\n    \"goals_offered\": " << s.goals_offered
      << ", \"goals_examined\": " << s.goals_examined
      << ", \"goals_executed\": " << s.goals_executed << ", \"moves\": " << s.moves
      << ", \"mean_move_length\": " << fixed(s.mean_move_length, 4)
      << ", \"snaps\": " << s.snaps
      << ", \"snap_distance_sum\": " << fixed(s.snap_distance_sum, 4)
      << ",\n    \"fallback_rotations\": " << s.fallback_rotations
      << ", \"max_consecutive_fallbacks\": " << s.max_consecutive_fallbacks
      << ", \"empty_plans\": " << s.empty_plans
      << ", \"truncated_moves\": " << s.truncated_moves;
    if (s.capped_moves > 0) {
        o << ", \"capped_moves\": " << s.capped_moves;  // only Goal::max_path cuts
    }
    o << ",\n    \"executed_by_type\": {";
    bool first = true;
    for (const auto& kv : s.executed_by_type) {  // std::map: sorted
        o << (first ? "" : ", ") << jsonString(kv.first) << ": " << kv.second;
        first = false;
    }
    o << "}, \"rejected_by_reason\": " << rejectedJson(s.rejected)
      << ", \"not_navigable_cause\": " << causesJson(s.not_navigable_cause)
      << ",\n    \"start\": " << poseJson(s.start) << ", \"end\": " << poseJson(s.end) << "}";
    return o.str();
}

std::string panoramaJson(const ExecutorStats& s) {
    return "{\"frames\": " + std::to_string(s.panorama_frames) +
           ", \"c_s_after\": " + fixed(s.panorama_c_s, 6) +
           ", \"c_m_after\": " + fixed(s.panorama_c_m, 6) +
           ", \"k_after\": " + fixed(s.panorama_k, 6) +
           ", \"sim_time\": " + fixed(s.panorama_sim_time, 4) + "}";
}

std::string executorTimingJson(const ExecutorStats& s) {
    const double steps = std::max(s.steps, 1);
    return "{\"wall_seconds\": " + fixed(s.wall_seconds, 3) +
           ", \"plan_ms_mean\": " + fixed(s.ms_plan_total / steps, 3) +
           ", \"plan_ms_max\": " + fixed(s.ms_plan_max, 3) +
           ", \"select_ms_mean\": " + fixed(s.ms_select_total / steps, 3) +
           ", \"snapshot_ms_mean\": " + fixed(s.ms_snapshot_total / steps, 3) + "}";
}

// =============================================================================
// Episode loop
// =============================================================================

Executor::Executor(const ExecutorConfig& config, const NavGrid& grid, Episode& episode,
                   const Renderer& renderer, Policy& policy, const SimRng& rng)
    : config_(config),
      grid_(grid),
      episode_(episode),
      renderer_(renderer),
      policy_(policy),
      rng_(rng) {}

bool Executor::openCycleLog(const std::string& path, std::string* error) {
    cycle_log_.open(path);
    if (!cycle_log_) {
        if (error != nullptr) {
            *error = "cannot write " + path;
        }
        return false;
    }
    return true;
}

ExecutorStats Executor::run(const RobotPose& start) {
    const auto wall0 = Clock::now();
    ExecutorStats stats;
    stats.policy = policy_.name();
    stats.start = start;
    stats.start.z = config_.z_flight;
    stats.start.yaw = wrapAngle(start.yaw);

    RobotPose pose = stats.start;
    double path = 0.0;
    double sim_time = 0.0;
    double turned = 0.0;
    int motions = 0;
    int consecutive_fallbacks = 0;
    const bool path_budget = config_.budget_path > 0.0;
    const bool time_budget = config_.budget_time > 0.0;
    // A frame is never stamped after the end of the time budget.
    const auto stamp = [&](double at_time) {
        return time_budget ? std::min(at_time, config_.budget_time) : at_time;
    };
    // The fallbacks since the last executed goal (the stop window): was a goal
    // in them refused for anything but a stall?
    bool window_refused_not_stall = false;

    // The planner view is rebuilt once per planning step, not per frame.
    episode_.setSnapshotEachStep(false);

    // One frame: the odometry estimate first, then render, fuse, observe.
    const auto observeAt = [&](const RobotPose& at, double at_path, double at_time,
                               int64_t noise_step, int64_t noise_frame) {
        if (estimator_ != nullptr) {
            episode_.setNextEstimatedPose(estimator_->estimate(at, at_path));
        }
        episode_.observe(renderer_, makeBodyPose(at.x, at.y, at.z, at.yaw), at_path, at_time,
                         noise_step, noise_frame);
    };

    // Closed loop: the vehicle flies the motion, and what it did replaces the
    // frames, the duration and the end of the clock's motion. `flown` keeps
    // the camera pose and the measured ranges of the frames.
    FlownMotion flown;
    flight_error_.clear();
    const auto fly = [&](const char* kind, const RobotPose& from,
                         const std::vector<Eigen::Vector2d>& waypoints, double turn,
                         double max_time, MotionPlan& motion) {
        FlightRequest request;
        request.kind = kind;
        request.waypoints = waypoints;
        if (request.waypoints.empty()) {
            request.waypoints.emplace_back(from.x, from.y);
        }
        request.z = config_.z_flight;
        request.yaw_from = from.yaw;
        request.turn = turn;
        request.start_time = sim_time;
        request.max_time = max_time;
        request.model_time = motion.duration;
        flown = FlownMotion();
        std::string error;
        if (!link_->fly(request, flown, &error)) {
            flight_error_ = error.empty() ? "unknown" : error;
            return false;
        }
        motion.frames.clear();
        for (const FlownFrame& frame : flown.frames) {
            MotionFrame f;
            const Eigen::Vector3d ahead = frame.body_pose.linear().col(0);
            f.x = frame.body_pose.translation().x();
            f.y = frame.body_pose.translation().y();
            f.yaw = std::atan2(ahead.y(), ahead.x());
            f.arc = frame.arc;
            f.time = frame.time;
            motion.frames.push_back(f);
        }
        MotionFrame last;
        last.x = flown.end.x;
        last.y = flown.end.y;
        last.yaw = wrapAngle(flown.end.yaw);
        last.arc = flown.length;
        last.time = flown.duration;
        last.observe = false;
        motion.frames.push_back(last);
        motion.length = flown.length;
        motion.turn = flown.turn;
        motion.truncated = flown.duration > max_time;
        motion.cut = motion.truncated ? MotionCut::TIME : MotionCut::NONE;
        motion.duration = std::min(flown.duration, max_time);
        return true;
    };
    // Frame i of the flown motion, with the attitude of the vehicle.
    const auto observeFlown = [&](std::size_t i, double at_path, double at_time,
                                  int64_t noise_step, int64_t noise_frame) {
        const FlownFrame& frame = flown.frames[i];
        if (estimator_ != nullptr) {
            episode_.setNextEstimatedPose(frame.body_pose);
        }
        episode_.setNextMeasuredRange(frame.range);
        episode_.observe(renderer_, frame.body_pose, at_path, at_time, noise_step, noise_frame);
    };

    // ---- step 0: one frame at the start pose, and the rest of the start
    // panorama on the spot: yaw offsets 360 k / N, path length 0, then back
    // to the start yaw without a frame. Each of the N turns is one motion on
    // the clock. A time budget that ends inside the panorama ends it there
    // (the turn it cuts gives no frame) ----
    const int panorama = std::max(config_.start_panorama_frames, 1);
    const double sector = 2.0 * kPi / panorama;
    // Clock after k turns of the panorama.
    const auto panoramaTime = [&](int k) {
        return k * config_.goal_overhead + (k * sector) / config_.yaw_rate;
    };
    bool panorama_cut = false;
    if (panorama > 1) {
        episode_.setNextFrameType("panorama");
    }
    if (link_ != nullptr) {
        MotionPlan first;
        if (!fly("start", pose, {}, 0.0, kNoTimeLimit, first) || flown.frames.empty()) {
            stats.stop_reason = "flight_failed";
            return stats;
        }
        observeFlown(0, path, sim_time, 0, 0);
    } else {
        observeAt(pose, path, sim_time, 0, 0);
    }
    int panorama_frames = 1;
    bool flight_failed = false;
    for (int k = 1; k <= panorama && panorama > 1; ++k) {
        if (config_.frame_period > 0.0) {
            // Frames in time: turn k is a rotation by one sector with the
            // frames of the clock (the panorama is not a planning step).
            ExecutorConfig turn_config = config_;
            turn_config.plan_time = 0.0;
            RobotPose from = pose;
            from.yaw = wrapAngle(stats.start.yaw + (k - 1) * sector);
            const double max_time = time_budget ? config_.budget_time - sim_time : kNoTimeLimit;
            MotionPlan turn = planRotation(from, sector, turn_config, max_time, sim_time);
            if (link_ != nullptr && !fly("turn", from, {}, sector, max_time, turn)) {
                flight_failed = true;
                break;
            }
            for (std::size_t i = 0; i < turn.frames.size(); ++i) {
                const MotionFrame& f = turn.frames[i];
                if (!f.observe) {
                    continue;
                }
                RobotPose at = pose;
                at.yaw = f.yaw;
                episode_.setNextFrameType("panorama");
                if (link_ != nullptr) {
                    observeFlown(i, path, stamp(sim_time + f.time), 0, panorama_frames);
                } else {
                    observeAt(at, path, stamp(sim_time + f.time), 0, panorama_frames);
                }
                ++panorama_frames;
            }
            turned += turn.turn;
            ++motions;
            if (turn.cut == MotionCut::TIME) {
                sim_time = config_.budget_time;
                panorama_cut = true;
                break;
            }
            sim_time += turn.duration;
            continue;
        }
        if (time_budget && panoramaTime(k) > config_.budget_time + kTimeEps) {
            // The budget ends inside turn k: the part of it that was turned.
            const double left = config_.budget_time - sim_time - config_.goal_overhead;
            if (left > 0.0) {
                turned += left * config_.yaw_rate;
                ++motions;
            }
            sim_time = config_.budget_time;
            panorama_cut = true;
            break;
        }
        sim_time = panoramaTime(k);
        turned += sector;
        ++motions;
        if (k < panorama) {  // the last turn goes back to the start yaw: no frame
            RobotPose at = pose;
            at.yaw = wrapAngle(stats.start.yaw + k * sector);
            episode_.setNextFrameType("panorama");
            observeAt(at, path, sim_time, 0, k);
            ++panorama_frames;
        }
    }
    stats.frames = panorama_frames;
    stats.panorama_frames = panorama_frames;
    stats.panorama_c_s = episode_.steps().back().c_s;
    stats.panorama_c_m = episode_.steps().back().c_m;
    stats.panorama_k = episode_.steps().back().k;
    stats.panorama_sim_time = sim_time;
    stats.stop_reason = flight_failed ? "flight_failed" : panorama_cut ? "budget_time" : "budget_steps";
    if (link_ != nullptr && !flight_failed) {
        pose.x = flown.end.x;
        pose.y = flown.end.y;
        pose.yaw = wrapAngle(flown.end.yaw);
    }

    for (int step = 1; step <= config_.budget_steps && !panorama_cut && !flight_failed; ++step) {
        if (path_budget && path >= config_.budget_path - kArcEps) {
            stats.stop_reason = "budget_path";
            break;
        }
        if (time_budget &&
            config_.budget_time - sim_time <= config_.plan_time + config_.goal_overhead + kTimeEps) {
            // The budget ends before the robot could move: the step is not
            // taken (no plan, no motion, no frame).
            sim_time = config_.budget_time;
            stats.stop_reason = "budget_time";
            break;
        }
        if (config_.wall_clock_cap_s > 0.0 &&
            std::chrono::duration<double>(Clock::now() - wall0).count() >
                config_.wall_clock_cap_s) {
            stats.stop_reason = "wall_clock";
            break;
        }

        CycleRecord rec;
        rec.step = step;
        rec.pose_before = pose;

        // ---- plan ----
        auto t0 = Clock::now();
        episode_.refreshSnapshot();
        rec.ms_snapshot = msSince(t0);
        rec.map_json = observationCountJson(episode_.snapshot());

        PolicyInput input;
        input.snapshot = &episode_.snapshot();
        input.map = &episode_.snapshot().view;
        input.pose = pose;
        input.sim_time = sim_time;
        input.path_length = path;
        input.remaining_path = path_budget ? config_.budget_path - path
                                           : std::numeric_limits<double>::infinity();
        input.remaining_time = time_budget ? config_.budget_time - sim_time
                                           : std::numeric_limits<double>::infinity();
        input.step = step;
        input.remaining_steps = config_.budget_steps - step + 1;
        input.rng = &rng_;
        input.extra = layers_ != nullptr ? layers_->beforePlan(input) : extra_;
        // The frames since the previous plan (the start panorama for step 1).
        const MapChanges changes = episode_.takeChanges();
        input.changes = &changes;
        t0 = Clock::now();
        std::vector<Goal> goals;
        {
            const hesfm::HelixCpuTimer cpu(rec.ms_plan_cpu);
            goals = policy_.plan(input);
        }
        rec.ms_plan = msSince(t0);

        // ---- filter (ground truth: the navigable grid) ----
        t0 = Clock::now();
        RobotPose from = pose;
        if (link_ != nullptr) {
            Eigen::Vector2d inside(pose.x, pose.y);
            if (snapToNavigable(grid_, inside, kLinkSnapRadius, inside)) {
                from.x = inside.x();
                from.y = inside.y();
            }
        }
        const GoalSelection sel = selectGoal(grid_, from, goals, config_);
        rec.ms_select = msSince(t0);
        rec.num_goals = static_cast<int>(goals.size());
        rec.examined = static_cast<int>(sel.rejected.size()) + (sel.index >= 0 ? 1 : 0);
        rec.executed = sel.index;
        rec.rejected = sel.rejected_by_reason;
        rec.not_navigable_cause = sel.not_navigable_cause;
        // The method ended its own mission (FUEL's FINISH): no fallback
        // rotation, the episode ends after this record.
        const bool finished = goals.empty() && policy_.finished();

        // ---- move ----
        const double max_time = time_budget ? config_.budget_time - sim_time : kNoTimeLimit;
        MotionPlan motion;
        if (sel.index >= 0) {
            // Goal::max_path: fly the first max_path metres of the path, the
            // goal yaw at the end, then plan again.
            const bool capped = sel.goal.max_path < pathLength(sel.path.waypoints) - kArcEps;
            const std::vector<Eigen::Vector2d> way =
                capped ? pathPrefix(sel.path.waypoints, sel.goal.max_path) : sel.path.waypoints;
            motion = planMotion(from, way, sel.goal.yaw, input.remaining_path, config_, max_time,
                                sim_time, sel.goal.glance_time, sel.goal.glance_yaw);
            if (link_ != nullptr) {
                flight_failed = !fly(pathLength(way) > kArcEps ? "path" : "turn", from, way,
                                     wrapAngle(sel.goal.yaw - pose.yaw), max_time, motion);
            }
            rec.path_capped = capped;
            rec.type = sel.goal.type;
            rec.score = sel.goal.score;
            rec.requested = goals[static_cast<std::size_t>(sel.index)];
            rec.snapped = sel.snapped;
            rec.snap_distance = sel.snap_distance;
            rec.planned_length = sel.path.length;
            consecutive_fallbacks = 0;
        } else if (finished) {
            rec.type = "policy_finished";  // no motion
        } else {
            const double turn = config_.fallback_turn_deg * kPi / 180.0;
            motion = planRotation(pose, turn, config_, max_time, sim_time);
            if (link_ != nullptr) {
                flight_failed = !fly("turn", pose, {}, turn, max_time, motion);
            }
            rec.type = "fallback_rotation";
            ++consecutive_fallbacks;
        }
        if (sel.index >= 0) {
            window_refused_not_stall = false;
        } else {
            for (RejectReason reason : sel.rejected) {
                window_refused_not_stall =
                    window_refused_not_stall || reason != RejectReason::STALL;
            }
        }
        if (flight_failed) {
            stats.stop_reason = "flight_failed";
            break;
        }
        // A step that moves 0 m (a fallback rotation, a goal that only turns):
        // its frames are free on the path axis.
        const bool zero_path = !(motion.length > kArcEps);
        t0 = Clock::now();
        int observed = 0;
        for (std::size_t i = 0; i < motion.frames.size(); ++i) {
            const MotionFrame& f = motion.frames[i];
            if (!f.observe) {
                continue;  // only where the robot stops (frames in time)
            }
            RobotPose at;
            at.x = f.x;
            at.y = f.y;
            at.z = config_.z_flight;
            at.yaw = f.yaw;
            if (zero_path) {
                episode_.setNextFrameZeroPath();
            }
            if (link_ != nullptr) {
                observeFlown(i, path + f.arc, stamp(sim_time + f.time), step,
                             static_cast<int64_t>(observed));
            } else {
                observeAt(at, path + f.arc, stamp(sim_time + f.time), step,
                          static_cast<int64_t>(observed));
            }
            ++observed;
        }
        rec.ms_frames = msSince(t0);
        if (!motion.frames.empty()) {  // always: the step starts with time to move
            const MotionFrame& last = motion.frames.back();
            pose.x = last.x;
            pose.y = last.y;
            pose.yaw = last.yaw;
            ++motions;
        }
        path += motion.length;
        turned += motion.turn;
        sim_time = motion.cut == MotionCut::TIME ? config_.budget_time
                                                 : stamp(sim_time + motion.duration);

        // ---- bookkeeping ----
        rec.move_length = motion.length;
        rec.turn = motion.turn;
        rec.truncated = motion.truncated;
        rec.cut = motion.cut;
        rec.frames = observed;
        rec.pose_after = pose;
        rec.path_length = path;
        rec.sim_time = sim_time;
        const StepRecord& frame = episode_.steps().back();
        rec.c_s = frame.c_s;
        rec.c_m = frame.c_m;
        rec.k = frame.k;

        stats.steps = step;
        stats.frames += rec.frames;
        stats.goals_offered += rec.num_goals;
        stats.goals_examined += rec.examined;
        stats.empty_plans += goals.empty() ? 1 : 0;
        for (int r = 0; r < kNumRejectReasons; ++r) {
            stats.rejected[r] += sel.rejected_by_reason[r];
        }
        for (int c = 0; c < kNumNotNavigableCauses; ++c) {
            stats.not_navigable_cause[c] += sel.not_navigable_cause[c];
        }
        if (sel.index >= 0) {
            ++stats.goals_executed;
            ++stats.executed_by_type[sel.goal.type];
            stats.moves += motion.length > 0.0 ? 1 : 0;
            stats.snaps += sel.snapped ? 1 : 0;
            stats.snap_distance_sum += sel.snap_distance;
            stats.truncated_moves += motion.truncated ? 1 : 0;
            stats.capped_moves += rec.path_capped ? 1 : 0;
        } else if (!finished) {
            ++stats.fallback_rotations;
            stats.max_consecutive_fallbacks =
                std::max(stats.max_consecutive_fallbacks, consecutive_fallbacks);
        }
        stats.ms_plan_total += rec.ms_plan;
        stats.ms_plan_max = std::max(stats.ms_plan_max, rec.ms_plan);
        stats.ms_select_total += rec.ms_select;
        stats.ms_snapshot_total += rec.ms_snapshot;

        CycleFeedback feedback;
        feedback.step = step;
        feedback.num_goals = rec.num_goals;
        feedback.executed = sel.index;
        for (RejectReason reason : sel.rejected) {
            feedback.examined.push_back(rejectReasonName(reason));
        }
        if (sel.index >= 0) {
            feedback.examined.push_back("");
            feedback.executed_goal = sel.goal;
        }
        feedback.path_length = motion.length;
        feedback.truncated = motion.truncated;
        feedback.pose = pose;
        policy_.onCycle(feedback);

        rec.policy_json = policy_.cycleJson();
        rec.policy_volatile_json = policy_.cycleVolatileJson();
        if (layers_ != nullptr) {
            rec.layers_json = layers_->cycleJson();
        }
        cycles_.push_back(rec);
        if (cycle_log_.is_open()) {
            cycle_log_ << cycleJson(rec) << '\n';
            cycle_log_.flush();
        }

        if (finished) {
            stats.stop_reason = "policy_finished";
            break;
        }
        if (motion.cut == MotionCut::TIME) {
            stats.stop_reason = "budget_time";  // the budget ended inside this motion
            break;
        }
        if (sel.index < 0 && consecutive_fallbacks >= config_.max_fallbacks) {
            if (config_.no_goal_stop && goals.empty() && !window_refused_not_stall) {
                // The policy has nothing left to explore (e.g. every cluster
                // is blocked by the target memory): its last plan was empty
                // and a goal it offered in the window was at most a stall.
                stats.stop_reason = "no_goal";
            } else {
                // Goals were offered and refused.
                stats.stop_reason = "stuck";
                stats.stuck = true;
            }
            break;
        }
        if (path_budget && path >= config_.budget_path - kArcEps) {
            stats.stop_reason = "budget_path";
            break;
        }
        if (time_budget && sim_time >= config_.budget_time - kTimeEps) {
            stats.stop_reason = "budget_time";
            break;
        }
    }

    stats.path_length = path;
    stats.sim_time = sim_time;
    stats.turn = turned;
    stats.motions = motions;
    stats.end = pose;
    stats.mean_move_length = stats.goals_executed > 0 ? path / stats.goals_executed : 0.0;
    stats.wall_seconds = std::chrono::duration<double>(Clock::now() - wall0).count();
    return stats;
}

}  // namespace helix_sim
