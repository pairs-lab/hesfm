/**
 * @file test_helix_time.cpp
 * @brief Unit tests of the mission-time protocol of the HELIX teleport
 *        simulator: the measured clock (per-motion overhead), the time
 *        budget and its cut, the time-axis metrics, the quality checkpoints
 *        and the baseline modes ranking=time and after=random.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>

#include "hesfm/helix_usable_planner.h"
#include "helix_sim/baselines.h"
#include "helix_sim/bvh.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/executor.h"
#include "helix_sim/flight_link.h"
#include "helix_sim/json_min.h"
#include "helix_sim/layers.h"
#include "helix_sim/mapper_adapter.h"
#include "helix_sim/metrics.h"
#include "helix_sim/navgrid.h"
#include "helix_sim/policies.h"
#include "helix_sim/prepare.h"
#include "helix_sim/scene.h"
#include "helix_sim/semantic_model.h"
#include "helix_sim/sim_config.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace helix_sim;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;

// The measured clock of the time protocol (config/helix_sim_scannet_time.yaml).
constexpr double kOverhead = 2.12;
constexpr double kSpeed = 2.32;
constexpr double kYawRate = 2.35;

std::string sourcePath(const std::string& relative) {
    return std::string(HELIX_SIM_SOURCE_DIR) + "/" + relative;
}

/// Axis-aligned room [lo, hi]: 6 quads, normals into the room. Labels: floor
/// 1, ceiling 21, walls 0.
Scene makeRoom(const Eigen::Vector3f& lo, const Eigen::Vector3f& hi) {
    Scene scene;
    scene.name = "room";
    auto quad = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b, const Eigen::Vector3f& c,
                    const Eigen::Vector3f& d, uint8_t label) {
        const int32_t base = static_cast<int32_t>(scene.vertices.size());
        scene.vertices.push_back(a);
        scene.vertices.push_back(b);
        scene.vertices.push_back(c);
        scene.vertices.push_back(d);
        for (int k = 0; k < 4; ++k) {
            scene.vertex_sun37.push_back(label);
            scene.vertex_nyu40.push_back(static_cast<uint16_t>(label + 1));
            scene.vertex_instance.push_back(base / 4);
            scene.colors.push_back({200, 200, 200});
        }
        scene.faces.push_back({base, base + 1, base + 2});
        scene.faces.push_back({base, base + 2, base + 3});
    };
    const float x0 = lo.x(), y0 = lo.y(), z0 = lo.z(), x1 = hi.x(), y1 = hi.y(), z1 = hi.z();
    using V = Eigen::Vector3f;
    quad(V(x0, y0, z0), V(x1, y0, z0), V(x1, y1, z0), V(x0, y1, z0), 1);
    quad(V(x0, y0, z1), V(x0, y1, z1), V(x1, y1, z1), V(x1, y0, z1), 21);
    quad(V(x0, y0, z0), V(x0, y1, z0), V(x0, y1, z1), V(x0, y0, z1), 0);
    quad(V(x1, y0, z0), V(x1, y0, z1), V(x1, y1, z1), V(x1, y1, z0), 0);
    quad(V(x0, y0, z0), V(x0, y0, z1), V(x1, y0, z1), V(x1, y0, z0), 0);
    quad(V(x0, y1, z0), V(x1, y1, z0), V(x1, y1, z1), V(x0, y1, z1), 0);
    scene.computeBounds();
    return scene;
}

Goal makeGoal(double x, double y, double yaw, const std::string& type = "test") {
    Goal g;
    g.x = x;
    g.y = y;
    g.z = 1.2;
    g.yaw = yaw;
    g.type = type;
    return g;
}

RobotPose makeRobot(double x, double y, double yaw) {
    RobotPose p;
    p.x = x;
    p.y = y;
    p.z = 1.2;
    p.yaw = yaw;
    return p;
}

/// Goals of step 1, 2, ... (the last list repeats); records its inputs.
class ScriptedPolicy : public Policy {
public:
    std::vector<std::vector<Goal>> script;
    std::vector<PolicyInput> inputs;

    std::vector<Goal> plan(const PolicyInput& input) override {
        inputs.push_back(input);
        if (script.empty()) {
            return {};
        }
        return script[std::min(inputs.size() - 1, script.size() - 1)];
    }
    std::string name() const override { return "scripted"; }
};

std::string withoutVolatile(const std::string& line) {
    const std::size_t at = line.find(", \"volatile\"");
    return at == std::string::npos ? line : line.substr(0, at) + "}";
}

/// A closed 4 x 3 x 2.5 m room, an all-navigable grid over x in [-1.5, 1.5),
/// y in [-1, 1), a small camera, the protocol mapper.
struct TimeFixture {
    Scene room;
    Bvh bvh;
    VoxelSet voxels;
    SimConfig config;
    MapperSettings settings;
    MapBounds bounds;
    NavGrid grid;

    TimeFixture() {
        room = makeRoom(Eigen::Vector3f(-1.98f, -1.48f, 0.02f), Eigen::Vector3f(2.02f, 1.52f, 2.52f));
        bvh.build(room.vertices, room.faces);
        std::vector<SurfaceSample> samples;
        sampleSurface(room, 0.02, 11, samples);
        buildGtVoxels(samples, 0.05, 0.9, voxels);
        for (auto& v : voxels.voxels) {
            v.flags |= kVoxelObservable;
        }
        std::string error;
        EXPECT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet_time.yaml"), config, &error))
            << error;
        config.camera.width = 53;  // an eighth of the protocol camera: fast
        config.camera.height = 30;
        // These episodes pin the budget cut with frames along the path; the
        // frames in time of the protocol file have their own tests below
        // (HelixTimeFrames, which set frame_period again).
        config.frame_period_s = 0.0;
        EXPECT_TRUE(loadMapperSettings(sourcePath("config/benchmark_scannet.yaml"),
                                       config.mapper_overrides, kNumSun37, settings, &error))
            << error;
        bounds = startCentredBounds(Eigen::Vector3d(0.0, 0.0, 1.2), config.bounds_margin_xy,
                                    config.bounds_z_min, config.bounds_z_max, 0.05);
        grid.resolution = 0.05;
        grid.ix0 = -30;
        grid.iy0 = -20;
        grid.resize(60, 40);
        std::fill(grid.navigable.begin(), grid.navigable.end(), static_cast<uint8_t>(1));
    }

    /// The executor of the time protocol with a budget of `budget_time`
    /// seconds and `panorama` start frames.
    ExecutorConfig executor(double budget_time, int panorama = 1) const {
        ExecutorConfig exec = executorConfigFrom(config);
        exec.wall_clock_cap_s = 0.0;
        exec.budget_time = budget_time;
        exec.start_panorama_frames = panorama;
        return exec;
    }
};

struct TimeRun {
    ExecutorStats stats;
    EpisodeResult result;
    std::vector<CycleRecord> cycles;
    std::vector<std::string> cycle_lines;  ///< without "volatile"
    std::vector<std::string> step_lines;   ///< without "volatile"
    std::vector<StepRecord> frames;
    std::string result_json;
};

/// One episode. The time range of the metrics is the executor's time budget
/// (as in the tool, where both come from one configuration); `checkpoints`
/// < 0 keeps the configuration's number of quality checkpoints.
TimeRun runEpisode(const TimeFixture& fx, const ExecutorConfig& exec, Policy& policy,
                   const RobotPose& start, uint64_t noise_seed = 1, uint64_t policy_seed = 2,
                   int checkpoints = -1, SimLayers* layers = nullptr,
                   FlightLink* link = nullptr) {
    TimeRun out;
    OracleModel model(0.1);
    SimConfig cfg = fx.config;
    cfg.budget_time_s = exec.budget_time;
    if (checkpoints >= 0) {
        cfg.quality_checkpoints = checkpoints;
    }
    const Renderer renderer(fx.room, fx.bvh, cfg.camera);
    Episode episode(cfg, fx.settings, fx.room, fx.voxels, model, fx.bounds, noise_seed);
    episode.setQualityCheckpoints(qualityCheckpointTimes(cfg));
    episode.addObserver(layers);
    Executor executor(exec, fx.grid, episode, renderer, policy, SimRng(policy_seed));
    if (layers != nullptr) {
        executor.setPoseEstimator(layers);
        executor.setPlanningLayers(layers);
    }
    executor.setFlightLink(link);
    out.stats = executor.run(start);
    out.result = episode.finish();
    out.cycles = executor.cycles();
    for (const CycleRecord& c : out.cycles) {
        out.cycle_lines.push_back(withoutVolatile(cycleJson(c)));
    }
    out.frames = episode.steps();
    for (const StepRecord& s : out.frames) {
        out.step_lines.push_back(withoutVolatile(stepJson(s)));
    }
    out.result_json = resultJson(out.result);
    return out;
}

ExecutorConfig measuredClock() {
    ExecutorConfig c;
    c.goal_overhead = kOverhead;
    c.speed = kSpeed;
    c.yaw_rate = kYawRate;
    c.plan_time = 0.0;
    c.budget_path = 0.0;
    return c;
}

}  // namespace

// =============================================================================
// Clock
// =============================================================================

TEST(HelixTimeClock, DefaultsAreTheClockOfTheFirstProtocol) {
    const ExecutorConfig d;
    EXPECT_DOUBLE_EQ(d.goal_overhead, 0.0);
    EXPECT_DOUBLE_EQ(d.budget_time, 0.0);
    EXPECT_DOUBLE_EQ(d.speed, 0.5);
    EXPECT_DOUBLE_EQ(d.yaw_rate, 0.6);
    EXPECT_DOUBLE_EQ(d.plan_time, 2.0);
    // Bit for bit the old sum, not only close to it.
    for (double path : {0.0, 0.3, 1.7, 19.99}) {
        for (double turn : {0.0, 0.1, 1.3962634, kPi}) {
            EXPECT_EQ(stepDuration(path, turn, d), 2.0 + path / 0.5 + turn / 0.6);
            EXPECT_EQ(motionDuration(path, turn, d), 0.0 + path / 0.5 + turn / 0.6);
        }
    }
    // The built-in simulator configuration gives the same executor.
    const ExecutorConfig from = executorConfigFrom(defaultSimConfig());
    EXPECT_DOUBLE_EQ(from.goal_overhead, 0.0);
    EXPECT_DOUBLE_EQ(from.budget_time, 0.0);
    EXPECT_DOUBLE_EQ(from.speed, 0.5);
    EXPECT_DOUBLE_EQ(from.yaw_rate, 0.6);
    EXPECT_DOUBLE_EQ(from.plan_time, 2.0);
    EXPECT_DOUBLE_EQ(from.budget_path, 20.0);
    EXPECT_EQ(from.budget_steps, 200);
    // Without a time limit a motion is what it was: no cut, the goal yaw.
    const std::vector<Eigen::Vector2d> way = {{0.0, 0.0}, {1.2, 0.0}};
    const MotionPlan plan = planMotion(makeRobot(0.0, 0.0, 0.0), way, kPi / 2.0, 20.0, d);
    ASSERT_EQ(plan.frames.size(), 3u);
    EXPECT_FALSE(plan.truncated);
    EXPECT_EQ(plan.cut, MotionCut::NONE);
    EXPECT_EQ(plan.duration, 2.0 + 1.2 / 0.5 + (kPi / 2.0) / 0.6);
    EXPECT_EQ(plan.frames[0].time, 2.0 + 0.5 / 0.5 + ((0.5 / 1.2) * (kPi / 2.0)) / 0.6);
}

TEST(HelixTimeClock, TimeProtocolFileChangesOnlyBudgetClockAndMetrics) {
    SimConfig first, second;
    std::string error;
    ASSERT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet.yaml"), first, &error)) << error;
    ASSERT_TRUE(loadSimConfig(sourcePath("config/helix_sim_scannet_time.yaml"), second, &error))
        << error;
    // The first protocol: no time budget, the old clock.
    EXPECT_DOUBLE_EQ(first.budget_time_s, 0.0);
    EXPECT_DOUBLE_EQ(first.budget_path_m, 20.0);
    EXPECT_EQ(first.budget_steps, 200);
    EXPECT_DOUBLE_EQ(first.goal_overhead_s, 0.0);
    EXPECT_DOUBLE_EQ(first.speed_m_s, 0.5);
    EXPECT_DOUBLE_EQ(first.yaw_rate_rad_s, 0.6);
    EXPECT_DOUBLE_EQ(first.plan_time_s, 2.0);
    EXPECT_DOUBLE_EQ(first.pathRange(), 20.0);
    EXPECT_DOUBLE_EQ(first.timeRange(), 120.0);  // the horizon of cov_time_auc
    EXPECT_DOUBLE_EQ(first.frame_period_s, 0.0);  // frames along the path
    EXPECT_EQ(first.val_rooms, (std::vector<std::string>{"0019", "0426", "0549"}));
    // The second protocol (amendment R1).
    EXPECT_DOUBLE_EQ(second.budget_time_s, 120.0);
    EXPECT_DOUBLE_EQ(second.budget_path_m, 0.0);
    EXPECT_EQ(second.budget_steps, 400);
    EXPECT_DOUBLE_EQ(second.goal_overhead_s, 2.12);
    EXPECT_DOUBLE_EQ(second.speed_m_s, 2.32);
    EXPECT_DOUBLE_EQ(second.yaw_rate_rad_s, 2.35);
    EXPECT_DOUBLE_EQ(second.plan_time_s, 0.0);
    EXPECT_DOUBLE_EQ(second.pathRange(), 20.0);
    EXPECT_DOUBLE_EQ(second.timeRange(), 120.0);
    EXPECT_EQ(second.start_panorama_frames, 4);
    EXPECT_EQ(second.coverage_times, (std::vector<double>{30.0, 60.0, 90.0, 120.0}));
    EXPECT_EQ(second.quality_checkpoints, 4);
    EXPECT_DOUBLE_EQ(second.frame_period_s, 1.0);  // one frame per second of the clock
    EXPECT_EQ(second.val_rooms, (std::vector<std::string>{"0019", "0426", "0549", "0316", "0647",
                                                          "0131", "0690", "0644"}));
    EXPECT_NE(first.hash, second.hash);
    const ExecutorConfig exec = executorConfigFrom(second);
    EXPECT_DOUBLE_EQ(exec.budget_time, 120.0);
    EXPECT_DOUBLE_EQ(exec.budget_path, 0.0);
    EXPECT_DOUBLE_EQ(exec.goal_overhead, 2.12);
    EXPECT_DOUBLE_EQ(exec.speed, 2.32);
    EXPECT_DOUBLE_EQ(exec.yaw_rate, 2.35);
    EXPECT_DOUBLE_EQ(exec.plan_time, 0.0);
    // Everything else is the first protocol: undo the changes and compare.
    SimConfig undone = second;
    undone.budget_time_s = first.budget_time_s;
    undone.budget_path_m = first.budget_path_m;
    undone.budget_steps = first.budget_steps;
    undone.goal_overhead_s = first.goal_overhead_s;
    undone.speed_m_s = first.speed_m_s;
    undone.yaw_rate_rad_s = first.yaw_rate_rad_s;
    undone.plan_time_s = first.plan_time_s;
    undone.frame_period_s = first.frame_period_s;
    undone.val_rooms = first.val_rooms;
    EXPECT_EQ(undone.camera.width, first.camera.width);
    EXPECT_EQ(undone.camera.height, first.camera.height);
    EXPECT_DOUBLE_EQ(undone.camera.range_max, first.camera.range_max);
    EXPECT_DOUBLE_EQ(undone.camera.mount_pitch_deg, first.camera.mount_pitch_deg);
    EXPECT_DOUBLE_EQ(undone.noise.sigma_quadratic, first.noise.sigma_quadratic);
    EXPECT_EQ(undone.semantic.model, first.semantic.model);
    EXPECT_DOUBLE_EQ(undone.frame_spacing_m, first.frame_spacing_m);
    EXPECT_EQ(undone.no_goal_stop, first.no_goal_stop);
    EXPECT_EQ(undone.scored_classes, first.scored_classes);
    EXPECT_EQ(undone.coverage_lengths, first.coverage_lengths);
    EXPECT_EQ(undone.val_rooms, first.val_rooms);
    EXPECT_EQ(undone.mapper_overrides, first.mapper_overrides);
    EXPECT_EQ(undone.helix_overrides, first.helix_overrides);
    EXPECT_EQ(undone.objects_overrides, first.objects_overrides);
    EXPECT_DOUBLE_EQ(undone.drift_q_xy, first.drift_q_xy);
    EXPECT_EQ(undone.objects_enabled, first.objects_enabled);
    EXPECT_EQ(undone.free_space_carve_max_range, first.free_space_carve_max_range);
    EXPECT_EQ(executorConfigJson(executorConfigFrom(undone)),
              executorConfigJson(executorConfigFrom(first)));

    // A broken time protocol is refused.
    SimConfig bad = second;
    bad.path_range_m = 0.0;  // no path budget and no integration range
    EXPECT_FALSE(checkBudgetsAndClock(bad).empty());
    bad = second;
    bad.speed_m_s = 0.0;
    EXPECT_FALSE(checkBudgetsAndClock(bad).empty());
    bad = second;
    bad.goal_overhead_s = -1.0;
    EXPECT_FALSE(checkBudgetsAndClock(bad).empty());
    bad = second;
    bad.budget_time_s = -5.0;
    EXPECT_FALSE(checkBudgetsAndClock(bad).empty());
    EXPECT_TRUE(checkBudgetsAndClock(second).empty());
    EXPECT_TRUE(checkBudgetsAndClock(first).empty());
}

// Amendment R1: one motion costs overhead + path / speed + |turn| / yaw rate;
// the overhead is spent before the robot moves; planning is free.
TEST(HelixTimeClock, OverheadIsSpentBeforeAGoalAndAFallbackRotation) {
    const ExecutorConfig c = measuredClock();
    EXPECT_NEAR(motionDuration(1.0, 0.5, c), 2.12 + 1.0 / 2.32 + 0.5 / 2.35, 1e-12);
    // plan_time 0: a planning step costs its motion and nothing else.
    EXPECT_DOUBLE_EQ(stepDuration(1.0, 0.5, c), motionDuration(1.0, 0.5, c));
    ExecutorConfig charged = c;
    charged.plan_time = 1.5;
    EXPECT_NEAR(stepDuration(1.0, 0.5, charged), 1.5 + motionDuration(1.0, 0.5, c), 1e-12);

    // A goal: 1.2 m east with a 90 deg turn; frames at 0.5, 1.0 and 1.2 m.
    const std::vector<Eigen::Vector2d> way = {{0.0, 0.0}, {1.2, 0.0}};
    const MotionPlan goal = planMotion(makeRobot(0.0, 0.0, 0.0), way, kPi / 2.0,
                                       std::numeric_limits<double>::infinity(), c);
    ASSERT_EQ(goal.frames.size(), 3u);
    for (int i = 0; i < 3; ++i) {
        const double arc = i < 2 ? 0.5 * (i + 1) : 1.2;
        const double turned = (arc / 1.2) * (kPi / 2.0);
        EXPECT_NEAR(goal.frames[i].arc, arc, 1e-12);
        EXPECT_NEAR(goal.frames[i].time, 2.12 + arc / 2.32 + turned / 2.35, 1e-12) << i;
    }
    EXPECT_NEAR(goal.duration, 2.12 + 1.2 / 2.32 + (kPi / 2.0) / 2.35, 1e-12);
    EXPECT_FALSE(goal.truncated);

    // A fallback rotation of 90 deg: one frame after overhead + turn.
    const MotionPlan turn = planRotation(makeRobot(0.0, 0.0, 0.1), kPi / 2.0, c);
    ASSERT_EQ(turn.frames.size(), 1u);
    EXPECT_NEAR(turn.frames[0].time, 2.12 + (kPi / 2.0) / 2.35, 1e-12);
    EXPECT_NEAR(turn.duration, 2.12 + (kPi / 2.0) / 2.35, 1e-12);
    EXPECT_NEAR(turn.frames[0].yaw, 0.1 + kPi / 2.0, 1e-12);
    EXPECT_NEAR(turn.turn, kPi / 2.0, 1e-12);
}

// =============================================================================
// Time budget: the cut of one motion
// =============================================================================

TEST(HelixTimeBudget, AMoveIsCutWhereTheClockReachesTheBudget) {
    const ExecutorConfig c = measuredClock();
    // 2 m east with a 180 deg turn: 2.12 + 2 / 2.32 + pi / 2.35 = 4.319 s.
    const std::vector<Eigen::Vector2d> way = {{0.0, 0.0}, {2.0, 0.0}};
    const double full = 2.12 + 2.0 / 2.32 + kPi / 2.35;
    const RobotPose from = makeRobot(0.0, 0.0, 0.0);
    const double inf = std::numeric_limits<double>::infinity();

    // Enough time: the whole move.
    MotionPlan plan = planMotion(from, way, kPi, inf, c, full + 0.5);
    EXPECT_FALSE(plan.truncated);
    EXPECT_NEAR(plan.length, 2.0, 1e-12);
    EXPECT_NEAR(plan.duration, full, 1e-12);

    // 3.5 s left: 1.38 s of motion. The clock runs 1 / 2.32 + pi / (2 * 2.35)
    // seconds per metre, so the robot stops after 1.38 / 1.0995 = 1.2552 m.
    const double per_metre = 1.0 / 2.32 + kPi / (2.0 * 2.35);
    const double reach = (3.5 - 2.12) / per_metre;
    plan = planMotion(from, way, kPi, inf, c, 3.5);
    EXPECT_TRUE(plan.truncated);
    EXPECT_EQ(plan.cut, MotionCut::TIME);
    EXPECT_NEAR(plan.length, reach, 1e-9);
    EXPECT_NEAR(plan.length, 1.25516, 1e-4);  // the hand value
    EXPECT_NEAR(plan.turn, (reach / 2.0) * kPi, 1e-9);
    EXPECT_DOUBLE_EQ(plan.duration, 3.5);
    ASSERT_EQ(plan.frames.size(), 3u);  // 0.5 m, 1.0 m and the cut
    EXPECT_NEAR(plan.frames[0].arc, 0.5, 1e-12);
    EXPECT_NEAR(plan.frames[1].arc, 1.0, 1e-12);
    EXPECT_NEAR(plan.frames[1].time, 2.12 + 1.0 * per_metre, 1e-9);
    EXPECT_NEAR(plan.frames[2].arc, reach, 1e-9);
    EXPECT_NEAR(plan.frames[2].x, reach, 1e-9);
    EXPECT_NEAR(plan.frames[2].yaw, (reach / 2.0) * kPi, 1e-9);  // the yaw it has there
    EXPECT_DOUBLE_EQ(plan.frames[2].time, 3.5);
    for (const MotionFrame& f : plan.frames) {
        EXPECT_LE(f.time, 3.5);
    }

    // The path budget and the time budget together: the earlier one cuts.
    plan = planMotion(from, way, kPi, 0.8, c, 3.5);
    EXPECT_EQ(plan.cut, MotionCut::PATH);
    EXPECT_NEAR(plan.length, 0.8, 1e-12);
    plan = planMotion(from, way, kPi, 1.9, c, 3.5);
    EXPECT_EQ(plan.cut, MotionCut::TIME);
    EXPECT_NEAR(plan.length, reach, 1e-9);

    // A planning charge is spent before the move as well.
    ExecutorConfig charged = c;
    charged.plan_time = 0.5;
    plan = planMotion(from, way, kPi, inf, charged, 3.5);
    EXPECT_NEAR(plan.length, (3.5 - 2.12 - 0.5) / per_metre, 1e-9);
}

TEST(HelixTimeBudget, APureTurnIsCutProportionally) {
    const ExecutorConfig c = measuredClock();
    const RobotPose from = makeRobot(0.3, -0.2, 0.5);
    const double inf = std::numeric_limits<double>::infinity();
    // A goal on the spot that turns 2 rad: 2.12 + 2 / 2.35 = 2.971 s.
    const std::vector<Eigen::Vector2d> spot = {{0.3, -0.2}};
    MotionPlan plan = planMotion(from, spot, 2.5, inf, c, 5.0);
    EXPECT_FALSE(plan.truncated);
    ASSERT_EQ(plan.frames.size(), 1u);
    EXPECT_NEAR(plan.frames[0].yaw, 2.5, 1e-12);
    EXPECT_NEAR(plan.duration, 2.12 + 2.0 / 2.35, 1e-12);

    // 2.6 s left: 0.48 s of turning = 1.128 rad of the 2 rad.
    plan = planMotion(from, spot, 2.5, inf, c, 2.6);
    EXPECT_TRUE(plan.truncated);
    EXPECT_EQ(plan.cut, MotionCut::TIME);
    ASSERT_EQ(plan.frames.size(), 1u);
    EXPECT_NEAR(plan.turn, 0.48 * 2.35, 1e-9);
    EXPECT_NEAR(plan.frames[0].yaw, 0.5 + 0.48 * 2.35, 1e-9);
    EXPECT_DOUBLE_EQ(plan.frames[0].time, 2.6);
    EXPECT_DOUBLE_EQ(plan.duration, 2.6);
    EXPECT_DOUBLE_EQ(plan.length, 0.0);
    EXPECT_NEAR(plan.frames[0].x, 0.3, 1e-12);

    // The same for a turn to the right and for a fallback rotation.
    plan = planMotion(from, spot, -1.5, inf, c, 2.6);
    EXPECT_NEAR(plan.frames[0].yaw, 0.5 - 0.48 * 2.35, 1e-9);
    MotionPlan turn = planRotation(from, kPi / 2.0, c, 2.6);
    EXPECT_TRUE(turn.truncated);
    EXPECT_EQ(turn.cut, MotionCut::TIME);
    ASSERT_EQ(turn.frames.size(), 1u);
    EXPECT_NEAR(turn.turn, 0.48 * 2.35, 1e-9);
    EXPECT_NEAR(turn.frames[0].yaw, 0.5 + 0.48 * 2.35, 1e-9);
    EXPECT_DOUBLE_EQ(turn.duration, 2.6);
    turn = planRotation(from, -kPi / 2.0, c, 2.6);
    EXPECT_NEAR(turn.frames[0].yaw, 0.5 - 0.48 * 2.35, 1e-9);
    // Enough time: the whole rotation.
    turn = planRotation(from, kPi / 2.0, c, 2.12 + (kPi / 2.0) / 2.35 + 1e-6);
    EXPECT_FALSE(turn.truncated);
    EXPECT_NEAR(turn.turn, kPi / 2.0, 1e-12);
}

TEST(HelixTimeBudget, ACutInsideTheOverheadGivesNoMotionAndNoFrame) {
    const ExecutorConfig c = measuredClock();
    const RobotPose from = makeRobot(0.0, 0.0, 0.0);
    const std::vector<Eigen::Vector2d> way = {{0.0, 0.0}, {2.0, 0.0}};
    const double inf = std::numeric_limits<double>::infinity();
    for (double left : {0.0, 0.7, 2.12}) {
        const MotionPlan move = planMotion(from, way, kPi, inf, c, left);
        EXPECT_TRUE(move.frames.empty()) << left;
        EXPECT_TRUE(move.truncated);
        EXPECT_EQ(move.cut, MotionCut::TIME);
        EXPECT_DOUBLE_EQ(move.length, 0.0);
        EXPECT_DOUBLE_EQ(move.turn, 0.0);
        EXPECT_DOUBLE_EQ(move.duration, left);  // the clock still runs to the budget
        const MotionPlan turn = planRotation(from, kPi / 2.0, c, left);
        EXPECT_TRUE(turn.frames.empty()) << left;
        EXPECT_EQ(turn.cut, MotionCut::TIME);
        EXPECT_DOUBLE_EQ(turn.duration, left);
    }
    // Just past the overhead the robot moves.
    const MotionPlan move = planMotion(from, way, kPi, inf, c, 2.12 + 0.01);
    ASSERT_EQ(move.frames.size(), 1u);
    EXPECT_GT(move.length, 0.0);
    // With a planning charge the dead time is plan_time + overhead.
    ExecutorConfig charged = c;
    charged.plan_time = 1.0;
    EXPECT_TRUE(planMotion(from, way, kPi, inf, charged, 3.0).frames.empty());
    EXPECT_FALSE(planMotion(from, way, kPi, inf, charged, 3.2).frames.empty());
}

// =============================================================================
// Time budget: the episode
// =============================================================================

TEST(HelixTimeBudget, EpisodeIsCutInsideAMove) {
    const TimeFixture fx;
    ScriptedPolicy policy;
    const Goal east = makeGoal(1.0, 0.0, kPi / 2.0, "a");
    const Goal west = makeGoal(-1.0, 0.0, -kPi / 2.0, "b");
    policy.script = {{east}, {west}, {east}, {west}};
    // Moves: 1 m east + 90 deg (3.2195 s), 2 m west + 180 deg (4.3189 s), then
    // 2 m east + 180 deg of which 10 - 7.5384 - 2.12 = 0.3416 s are flown.
    const double t1 = kOverhead + 1.0 / kSpeed + (kPi / 2.0) / kYawRate;
    const double t2 = kOverhead + 2.0 / kSpeed + kPi / kYawRate;
    const double per_metre = 1.0 / kSpeed + kPi / (2.0 * kYawRate);
    const double reach = (10.0 - t1 - t2 - kOverhead) / per_metre;
    ASSERT_NEAR(reach, 0.3107, 1e-3);  // the hand value
    const TimeRun run = runEpisode(fx, fx.executor(10.0), policy, makeRobot(0.0, 0.0, 0.0));

    EXPECT_EQ(run.stats.stop_reason, "budget_time");
    EXPECT_FALSE(run.stats.stuck);
    EXPECT_EQ(run.stats.steps, 3);
    EXPECT_EQ(run.stats.goals_executed, 3);
    EXPECT_EQ(run.stats.truncated_moves, 1);
    EXPECT_EQ(run.stats.motions, 3);
    EXPECT_DOUBLE_EQ(run.stats.sim_time, 10.0);
    EXPECT_NEAR(run.stats.path_length, 3.0 + reach, 1e-9);
    EXPECT_NEAR(run.stats.turn, 1.5 * kPi + (reach / 2.0) * kPi, 1e-9);
    EXPECT_NEAR(run.stats.end.x, -1.0 + reach, 1e-9);
    EXPECT_NEAR(run.stats.end.yaw, -kPi / 2.0 + (reach / 2.0) * kPi, 1e-9);
    // Frames: start; 0.5, 1.0; 0.5 .. 2.0; the cut (0.31 m: no 0.5 m frame).
    ASSERT_EQ(run.frames.size(), 8u);
    EXPECT_DOUBLE_EQ(run.frames[0].sim_time, 0.0);
    EXPECT_NEAR(run.frames[1].sim_time, kOverhead + 0.5 / kSpeed + (kPi / 4.0) / kYawRate, 1e-9);
    EXPECT_NEAR(run.frames[2].sim_time, t1, 1e-9);
    EXPECT_NEAR(run.frames[6].sim_time, t1 + t2, 1e-9);
    EXPECT_DOUBLE_EQ(run.frames[7].sim_time, 10.0);
    EXPECT_NEAR(run.frames[7].path_length, 3.0 + reach, 1e-9);
    for (const StepRecord& f : run.frames) {
        EXPECT_LE(f.sim_time, 10.0);
    }
    EXPECT_DOUBLE_EQ(run.result.sim_time, 10.0);
    // The cycle log names the cut; an uncut step does not carry the key.
    ASSERT_EQ(run.cycles.size(), 3u);
    EXPECT_EQ(run.cycles[2].cut, MotionCut::TIME);
    EXPECT_TRUE(run.cycles[2].truncated);
    EXPECT_NE(run.cycle_lines[2].find("\"cut_by\": \"time\""), std::string::npos);
    EXPECT_EQ(run.cycle_lines[1].find("cut_by"), std::string::npos);
    EXPECT_DOUBLE_EQ(run.cycles[2].sim_time, 10.0);
    // What the policy was told about the budgets.
    ASSERT_EQ(policy.inputs.size(), 3u);
    EXPECT_TRUE(std::isinf(policy.inputs[0].remaining_path));
    EXPECT_DOUBLE_EQ(policy.inputs[0].remaining_time, 10.0);
    EXPECT_NEAR(policy.inputs[2].remaining_time, 10.0 - t1 - t2, 1e-9);
    // The result names the stop and counts turn and motions.
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(executorStatsJson(run.stats), doc, &error)) << error;
    EXPECT_EQ(doc.find("stop_reason")->string, "budget_time");
    EXPECT_DOUBLE_EQ(doc.find("motions")->number, 3.0);
    EXPECT_NEAR(doc.find("turn")->number, run.stats.turn, 1e-5);
    ASSERT_TRUE(parseJson(executorConfigJson(fx.executor(10.0)), doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("budget_time")->number, 10.0);
    EXPECT_DOUBLE_EQ(doc.find("goal_overhead")->number, 2.12);
    EXPECT_DOUBLE_EQ(doc.find("budget_path")->number, 0.0);
}

TEST(HelixTimeBudget, AStepInsideTheOverheadIsNotTaken) {
    const TimeFixture fx;
    ScriptedPolicy policy;
    policy.script = {{makeGoal(1.0, 0.0, kPi / 2.0, "a")}, {makeGoal(-1.0, 0.0, -kPi / 2.0, "b")}};
    const double t1 = kOverhead + 1.0 / kSpeed + (kPi / 2.0) / kYawRate;
    const double t2 = kOverhead + 2.0 / kSpeed + kPi / kYawRate;
    ASSERT_LT(8.0 - t1 - t2, kOverhead);  // 0.46 s left after two moves
    const TimeRun run = runEpisode(fx, fx.executor(8.0), policy, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(run.stats.stop_reason, "budget_time");
    EXPECT_EQ(run.stats.steps, 2);            // the third step is not taken:
    EXPECT_EQ(policy.inputs.size(), 2u);      // no plan,
    EXPECT_EQ(run.stats.motions, 2);          // no motion,
    EXPECT_EQ(run.frames.size(), 7u);         // no frame
    EXPECT_EQ(run.stats.truncated_moves, 0);
    EXPECT_DOUBLE_EQ(run.stats.sim_time, 8.0);  // the clock runs to the budget
    EXPECT_NEAR(run.frames.back().sim_time, t1 + t2, 1e-9);
    EXPECT_NEAR(run.stats.path_length, 3.0, 1e-9);
    EXPECT_NEAR(run.stats.end.x, -1.0, 1e-9);
}

TEST(HelixTimeBudget, AFallbackRotationIsCutAndTheBudgetNamesTheStop) {
    const TimeFixture fx;
    ScriptedPolicy policy;  // no goal: 90 deg fallback rotations
    const double turn = kOverhead + (kPi / 2.0) / kYawRate;  // 2.7884 s each
    // Two full rotations, then 8 - 5.5769 - 2.12 = 0.3031 s of the third.
    const TimeRun run = runEpisode(fx, fx.executor(8.0), policy, makeRobot(0.0, 0.0, 0.0));
    const double part = (8.0 - 2.0 * turn - kOverhead) * kYawRate;
    ASSERT_NEAR(part, 0.3031 * kYawRate, 1e-3);  // the hand value
    EXPECT_EQ(run.stats.stop_reason, "budget_time");  // not "stuck": the budget ended first
    EXPECT_FALSE(run.stats.stuck);
    EXPECT_EQ(run.stats.steps, 3);
    EXPECT_EQ(run.stats.fallback_rotations, 3);
    EXPECT_EQ(run.stats.motions, 3);
    ASSERT_EQ(run.frames.size(), 4u);
    EXPECT_NEAR(run.frames[1].sim_time, turn, 1e-9);
    EXPECT_NEAR(run.frames[2].sim_time, 2.0 * turn, 1e-9);
    EXPECT_DOUBLE_EQ(run.frames[3].sim_time, 8.0);
    EXPECT_DOUBLE_EQ(run.stats.sim_time, 8.0);
    EXPECT_NEAR(run.stats.turn, kPi + part, 1e-9);
    EXPECT_NEAR(run.stats.end.yaw, wrapAngle(kPi + part), 1e-9);
    EXPECT_DOUBLE_EQ(run.stats.path_length, 0.0);
    // With time for three whole rotations the stop window ends the episode
    // as before (the protocol tells "no_goal" from "stuck").
    ScriptedPolicy again;
    const TimeRun idle = runEpisode(fx, fx.executor(60.0), again, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(idle.stats.stop_reason, "no_goal");
    EXPECT_NEAR(idle.stats.sim_time, 3.0 * turn, 1e-9);
    EXPECT_EQ(idle.stats.motions, 3);
}

namespace {

/// A scripted policy that ends its mission (finished()) at its first empty plan.
class FinishingPolicy : public ScriptedPolicy {
public:
    std::vector<Goal> plan(const PolicyInput& input) override {
        std::vector<Goal> goals = ScriptedPolicy::plan(input);
        done_ = goals.empty();
        return goals;
    }
    bool finished() const override { return done_; }

private:
    bool done_ = false;
};

}  // namespace

// Policy::finished() after an empty plan ends the episode at once: no
// fallback rotation, no motion, the clock stops where the last move ended.
TEST(HelixTimeBudget, APolicyThatFinishedEndsTheEpisodeWithoutAFallback) {
    const TimeFixture fx;
    FinishingPolicy policy;
    policy.script = {{makeGoal(1.0, 0.0, 0.0, "a")}, {}};
    const double t1 = kOverhead + 1.0 / kSpeed;
    const TimeRun run = runEpisode(fx, fx.executor(60.0), policy, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(run.stats.stop_reason, "policy_finished");
    EXPECT_FALSE(run.stats.stuck);
    EXPECT_EQ(run.stats.steps, 2);
    EXPECT_EQ(policy.inputs.size(), 2u);
    EXPECT_EQ(run.stats.fallback_rotations, 0);
    EXPECT_EQ(run.stats.motions, 1);
    EXPECT_EQ(run.stats.empty_plans, 1);
    EXPECT_NEAR(run.stats.sim_time, t1, 1e-9);
    EXPECT_NEAR(run.frames.back().sim_time, t1, 1e-9);
    ASSERT_EQ(run.cycles.size(), 2u);
    EXPECT_EQ(run.cycles[1].type, "policy_finished");
    EXPECT_EQ(run.cycles[1].executed, -1);
    EXPECT_DOUBLE_EQ(run.cycles[1].move_length, 0.0);
    EXPECT_EQ(run.cycles[1].frames, 0);
    // The same script without finished(): the fallback rotations as before.
    ScriptedPolicy plain;
    plain.script = policy.script;
    const TimeRun before = runEpisode(fx, fx.executor(60.0), plain, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(before.stats.stop_reason, "no_goal");
    EXPECT_EQ(before.stats.fallback_rotations, 3);
    // Up to the end the two episodes are the same.
    EXPECT_EQ(run.cycle_lines[0], before.cycle_lines[0]);
}

// Goal::max_path: the executor flies the first max_path metres of the path,
// with the goal yaw at the end, and the policy plans again from there.
TEST(HelixTimeBudget, AGoalPathIsCutAtItsMaxPath) {
    const TimeFixture fx;
    ScriptedPolicy policy;
    Goal far = makeGoal(1.3, 0.0, kPi / 2.0, "far");
    far.max_path = 0.5;
    policy.script = {{far}, {far}, {far}, {}};
    const TimeRun run = runEpisode(fx, fx.executor(60.0), policy, makeRobot(0.0, 0.0, 0.0));
    ASSERT_GE(run.cycles.size(), 3u);
    const double ends[3] = {0.5, 1.0, 1.3};
    for (int i = 0; i < 3; ++i) {
        const CycleRecord& c = run.cycles[static_cast<std::size_t>(i)];
        EXPECT_EQ(c.executed, 0) << i;
        EXPECT_NEAR(c.pose_after.x, ends[i], 1e-9) << i;
        EXPECT_NEAR(c.pose_after.y, 0.0, 1e-9) << i;
        EXPECT_NEAR(c.pose_after.yaw, kPi / 2.0, 1e-9) << i;  // the goal yaw at every cut
        EXPECT_EQ(c.path_capped, i < 2) << i;
        EXPECT_FALSE(c.truncated) << i;
        EXPECT_EQ(run.cycle_lines[static_cast<std::size_t>(i)].find("\"path_cap\": 0.5000") !=
                      std::string::npos,
                  i < 2)
            << i;
    }
    EXPECT_NEAR(run.cycles[0].planned_length, 1.3, 1e-9);
    EXPECT_NEAR(run.cycles[0].move_length, 0.5, 1e-9);
    EXPECT_EQ(run.stats.capped_moves, 2);
    EXPECT_EQ(run.stats.truncated_moves, 0);
    EXPECT_NEAR(run.stats.path_length, 1.3, 1e-9);
    // The clock of a cut move is the clock of the part flown.
    EXPECT_NEAR(run.cycles[0].sim_time, kOverhead + 0.5 / kSpeed + (kPi / 2.0) / kYawRate, 1e-9);
}

TEST(HelixTimeBudget, StartPanoramaIsChargedAsFourMotions) {
    const TimeFixture fx;
    ScriptedPolicy policy;
    policy.script = {{makeGoal(1.0, 0.0, 0.0, "a")}, {makeGoal(-1.0, 0.0, 0.0, "a")}};
    const double sector = kOverhead + (kPi / 2.0) / kYawRate;  // one turn of the panorama
    const TimeRun run = runEpisode(fx, fx.executor(120.0, 4), policy, makeRobot(0.0, 0.0, 0.3));
    EXPECT_EQ(run.stats.panorama_frames, 4);
    EXPECT_NEAR(run.stats.panorama_sim_time, 4.0 * sector, 1e-9);
    EXPECT_NEAR(run.stats.panorama_sim_time, 11.154, 1e-3);  // the hand value
    ASSERT_GE(run.frames.size(), 5u);
    for (int k = 0; k < 4; ++k) {
        EXPECT_EQ(run.frames[k].type, "panorama");
        EXPECT_NEAR(run.frames[k].sim_time, k * sector, 1e-9) << k;
        EXPECT_NEAR(wrapAngle(run.frames[k].yaw - (0.3 + k * kPi / 2.0)), 0.0, 1e-6) << k;
    }
    // The first move starts after the turn back to the start yaw.
    EXPECT_NEAR(run.frames[4].sim_time, 4.0 * sector + kOverhead + 0.5 / kSpeed +
                                            0.5 * 0.3 / kYawRate, 1e-9);
    EXPECT_EQ(run.stats.stop_reason, "budget_time");
    EXPECT_DOUBLE_EQ(run.stats.sim_time, 120.0);
    // Motions: the 4 turns of the panorama and one per planning step.
    EXPECT_EQ(run.stats.motions, 4 + run.stats.steps);
    double turned = 2.0 * kPi;
    for (const CycleRecord& c : run.cycles) {
        turned += c.turn;
    }
    EXPECT_NEAR(run.stats.turn, turned, 1e-9);

    // A budget that ends inside the panorama ends it there: the frames whose
    // turn is complete, no planning step.
    ScriptedPolicy unused;
    const TimeRun cut = runEpisode(fx, fx.executor(2.0 * sector + 2.3, 4), unused,
                                   makeRobot(0.0, 0.0, 0.3));
    EXPECT_EQ(cut.stats.stop_reason, "budget_time");
    EXPECT_EQ(cut.stats.steps, 0);
    EXPECT_TRUE(unused.inputs.empty());
    EXPECT_EQ(cut.stats.panorama_frames, 3);
    EXPECT_EQ(cut.frames.size(), 3u);
    EXPECT_DOUBLE_EQ(cut.stats.sim_time, 2.0 * sector + 2.3);
    EXPECT_EQ(cut.stats.motions, 3);  // the third turn had started
    EXPECT_NEAR(cut.stats.turn, kPi + (2.3 - kOverhead) * kYawRate, 1e-9);
}

// The path budget is optional: 0 switches it off, and an episode of the
// first protocol is what it was (the path budget cuts the move).
TEST(HelixTimeBudget, PathBudgetZeroIsOffAndThePathBudgetStillCuts) {
    const TimeFixture fx;
    ExecutorConfig exec;  // the first protocol's executor
    exec.wall_clock_cap_s = 0.0;
    exec.budget_path = 0.0;
    exec.budget_steps = 6;
    ScriptedPolicy policy;
    const Goal east = makeGoal(1.0, 0.0, 0.0, "a");
    const Goal west = makeGoal(-1.0, 0.0, 0.0, "a");
    policy.script = {{east}, {west}, {east}, {west}, {east}, {west}};
    const TimeRun open = runEpisode(fx, exec, policy, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(open.stats.stop_reason, "budget_steps");
    EXPECT_EQ(open.stats.steps, 6);
    EXPECT_NEAR(open.stats.path_length, 1.0 + 5 * 2.0, 1e-9);
    EXPECT_EQ(open.stats.truncated_moves, 0);

    exec.budget_path = 4.2;
    ScriptedPolicy second;
    second.script = policy.script;
    const TimeRun cut = runEpisode(fx, exec, second, makeRobot(0.0, 0.0, 0.0));
    EXPECT_EQ(cut.stats.stop_reason, "budget_path");
    EXPECT_NEAR(cut.stats.path_length, 4.2, 1e-9);
    ASSERT_EQ(cut.cycles.size(), 3u);
    EXPECT_EQ(cut.cycles[2].cut, MotionCut::PATH);
    EXPECT_EQ(cut.cycle_lines[2].find("cut_by"), std::string::npos);  // the old line
    EXPECT_NEAR(cut.stats.sim_time,
                3 * 2.0 + 4.2 / 0.5 + (0.0) / 0.6, 1e-9);  // plan_time 2 s, 0.5 m/s
    EXPECT_NEAR(second.inputs[1].remaining_path, 3.2, 1e-9);
    EXPECT_TRUE(std::isinf(second.inputs[1].remaining_time));
}

// =============================================================================
// Time-axis metrics
// =============================================================================

namespace {

/// (1/T) integral over [0, T] of the piecewise-linear curve through the
/// samples, held after the last one: written out here on its own, not with
/// the simulator's function.
double handTimeAuc(const std::vector<StepRecord>& frames, double T) {
    double area = 0.0;
    for (std::size_t i = 1; i < frames.size(); ++i) {
        const double a = frames[i - 1].sim_time;
        const double b = frames[i].sim_time;
        if (a >= T || b <= a) {
            continue;
        }
        const double end = std::min(b, T);
        const double v_end =
            frames[i - 1].c_s + (frames[i].c_s - frames[i - 1].c_s) * (end - a) / (b - a);
        area += 0.5 * (frames[i - 1].c_s + v_end) * (end - a);
    }
    if (frames.back().sim_time < T) {
        area += frames.back().c_s * (T - frames.back().sim_time);
    }
    return area / T;
}

}  // namespace

TEST(HelixTimeMetrics, CoverageTimeAucAgainstAHandComputation) {
    // The curve rule on three hand-made samples: C_s 0.2 at 0 s, 0.4 at 10 s,
    // 0.8 at 30 s. Over 0..40 s: 3 + 12 + 8 = 23 -> 0.575. Over 0..20 s the
    // second piece is cut at 0.6: 3 + 5 = 8 -> 0.4.
    const std::vector<double> t = {0.0, 10.0, 30.0};
    const std::vector<double> c = {0.2, 0.4, 0.8};
    EXPECT_NEAR(pathAverage(t, c, 40.0, 0.0), 0.575, 1e-12);
    EXPECT_NEAR(pathAverage(t, c, 20.0, 0.0), 0.4, 1e-12);
    EXPECT_NEAR(pathAverage(t, c, 30.0, 0.0), 15.0 / 30.0, 1e-12);
    EXPECT_NEAR(valueAtLength(t, c, 20.0, 0.0), 0.6, 1e-12);
    EXPECT_NEAR(valueAtLength(t, c, 35.0, 0.0), 0.8, 1e-12);  // held after the end

    // An episode: the result agrees with the hand rule on its own frames.
    const TimeFixture fx;
    ScriptedPolicy policy;
    const Goal east = makeGoal(1.0, 0.0, kPi / 2.0, "a");
    const Goal west = makeGoal(-1.0, 0.0, -kPi / 2.0, "b");
    policy.script = {{east}, {west}, {east}, {west}, {east}, {west}};
    const TimeRun run = runEpisode(fx, fx.executor(15.0), policy, makeRobot(0.0, 0.0, 0.0));
    ASSERT_EQ(run.stats.stop_reason, "budget_time");
    EXPECT_DOUBLE_EQ(run.result.time_range, 15.0);
    EXPECT_NEAR(run.result.cov_time_auc, handTimeAuc(run.frames, 15.0), 1e-12);
    EXPECT_GT(run.result.cov_time_auc, run.frames.front().c_s);
    EXPECT_LT(run.result.cov_time_auc, run.frames.back().c_s);
    // C_s at 30 .. 120 s: after the end of this 15 s episode, the last value.
    ASSERT_EQ(run.result.c_s_at_time.size(), 4u);
    for (double value : run.result.c_s_at_time) {
        EXPECT_DOUBLE_EQ(value, run.result.c_s);
    }
    // An episode that ends early is held up to T: no goal, 3 rotations.
    ScriptedPolicy idle;
    const TimeRun early = runEpisode(fx, fx.executor(40.0), idle, makeRobot(0.0, 0.0, 0.0));
    ASSERT_EQ(early.stats.stop_reason, "no_goal");
    ASSERT_LT(early.result.sim_time, 9.0);
    EXPECT_NEAR(early.result.cov_time_auc, handTimeAuc(early.frames, 40.0), 1e-12);
    // The first protocol's range is the time horizon of the configuration.
    SimConfig first = defaultSimConfig();
    EXPECT_DOUBLE_EQ(first.timeRange(), 120.0);
    first.time_horizon_s = 60.0;
    EXPECT_DOUBLE_EQ(first.timeRange(), 60.0);
    first.budget_time_s = 90.0;
    EXPECT_DOUBLE_EQ(first.timeRange(), 90.0);

    // The keys of the result.
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(run.result_json, doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("time_range_s")->number, 15.0);
    EXPECT_NEAR(doc.find("cov_time_auc")->number, run.result.cov_time_auc, 1e-6);
    ASSERT_TRUE(doc.find("c_s_at_time") != nullptr);
    for (const char* key : {"30.0", "60.0", "90.0", "120.0"}) {
        ASSERT_TRUE(doc.find("c_s_at_time")->find(key) != nullptr) << key;
        EXPECT_NEAR(doc.find("c_s_at_time")->find(key)->number, run.result.c_s, 1e-6);
    }
    // Every old key is still there.
    for (const char* key : {"frames", "path_length", "sim_time", "integration_range_m", "c_s",
                            "c_m", "k", "cov_rate", "ep_auc", "cov_rate_no_zero_path", "c_s_at",
                            "l80", "l90", "miou", "miou_observed", "acc", "acc_observed", "ece",
                            "voxels", "snapshot_check"}) {
        EXPECT_TRUE(doc.find(key) != nullptr) << key;
    }
    EXPECT_DOUBLE_EQ(doc.find("integration_range_m")->number, 20.0);  // metrics.path_range_m
}

TEST(HelixTimeMetrics, QualityCheckpointsEvaluateTheMapAtTheFirstFrameAtOrAfterT) {
    const TimeFixture fx;
    const Goal east = makeGoal(1.0, 0.0, kPi / 2.0, "a");
    const Goal west = makeGoal(-1.0, 0.0, -kPi / 2.0, "b");
    const std::vector<std::vector<Goal>> script = {{east}, {west}, {east}, {west}, {east}, {west}};
    const double t1 = kOverhead + 1.0 / kSpeed + (kPi / 2.0) / kYawRate;  // 3.2195 s
    const double t2 = kOverhead + 2.0 / kSpeed + kPi / kYawRate;          // 4.3189 s
    ScriptedPolicy policy;
    policy.script = script;
    // T = 15 s: checkpoints at 3.75, 7.5, 11.25 and 15 s.
    const TimeRun run = runEpisode(fx, fx.executor(15.0), policy, makeRobot(0.0, 0.0, 0.0));
    const std::vector<QualityCheckpoint>& q = run.result.quality_at_time;
    ASSERT_EQ(q.size(), 4u);
    const double want_t[4] = {3.75, 7.5, 11.25, 15.0};
    for (int j = 0; j < 4; ++j) {
        EXPECT_DOUBLE_EQ(q[j].t, want_t[j]);
        ASSERT_GE(q[j].frame, 1);
        ASSERT_LT(q[j].frame, static_cast<int>(run.frames.size()));
        // The first frame at or after t.
        EXPECT_GE(run.frames[q[j].frame].sim_time, q[j].t - 1e-9) << j;
        EXPECT_LT(run.frames[q[j].frame - 1].sim_time, q[j].t) << j;
        EXPECT_DOUBLE_EQ(q[j].frame_time, run.frames[q[j].frame].sim_time);
        EXPECT_FALSE(q[j].at_end);
        // Coverage and vacuity are the ones of that frame.
        EXPECT_DOUBLE_EQ(q[j].c_s, run.frames[q[j].frame].c_s);
        EXPECT_DOUBLE_EQ(q[j].k, run.frames[q[j].frame].k);
        EXPECT_DOUBLE_EQ(q[j].mean_observed_vacuity, run.frames[q[j].frame].mean_observed_vacuity);
        EXPECT_EQ(q[j].eval_counts.queries, run.result.eval_counts.queries);
        EXPECT_EQ(q[j].metrics_all.confusion.size(), static_cast<std::size_t>(kNumSun37 * kNumSun37));
        if (j > 0) {
            EXPECT_GE(q[j].frame, q[j - 1].frame);
            EXPECT_GE(q[j].eval_counts.observed, q[j - 1].eval_counts.observed);  // the map grows
        }
    }
    // 3.75 s falls into the second move: its first frame (0.5 m, 5.889 s).
    EXPECT_EQ(q[0].frame, 3);
    // 7.5 s: the goal frame of the second move at 7.538 s.
    EXPECT_EQ(q[1].frame, 6);
    EXPECT_NEAR(q[1].frame_time, t1 + t2, 1e-9);
    // 15 s: the frame of the cut, the final map.
    EXPECT_EQ(q[3].frame, static_cast<int>(run.frames.size()) - 1);
    EXPECT_DOUBLE_EQ(q[3].frame_time, 15.0);
    EXPECT_EQ(q[3].metrics_all.confusion, run.result.metrics_all.confusion);
    EXPECT_DOUBLE_EQ(q[3].metrics_all.miou_excl, run.result.metrics_all.miou_excl);
    EXPECT_DOUBLE_EQ(q[3].metrics_observed.acc, run.result.metrics_observed.acc);
    EXPECT_EQ(run.result.quality_evaluations, 4);
    EXPECT_LT(q[0].eval_counts.observed, q[3].eval_counts.observed);

    // Independent check: an episode whose budget ends at the frame of the
    // second checkpoint has that map as its final map.
    ScriptedPolicy again;
    again.script = script;
    const TimeRun stop = runEpisode(fx, fx.executor(q[1].frame_time), again, makeRobot(0.0, 0.0, 0.0));
    ASSERT_EQ(stop.stats.stop_reason, "budget_time");
    ASSERT_EQ(stop.frames.size(), 7u);
    EXPECT_EQ(stop.stats.truncated_moves, 0);  // it ends with the whole second move
    EXPECT_EQ(stop.result.metrics_all.confusion, q[1].metrics_all.confusion);
    EXPECT_EQ(stop.result.metrics_all.unobserved_gt, q[1].metrics_all.unobserved_gt);
    EXPECT_DOUBLE_EQ(stop.result.metrics_all.miou_excl, q[1].metrics_all.miou_excl);
    EXPECT_DOUBLE_EQ(stop.result.metrics_observed.miou_excl, q[1].metrics_observed.miou_excl);
    EXPECT_DOUBLE_EQ(stop.result.metrics_observed.acc, q[1].metrics_observed.acc);
    EXPECT_DOUBLE_EQ(stop.result.k, q[1].k);
    EXPECT_EQ(stop.result.eval_counts.observed, q[1].eval_counts.observed);

    // The checkpoints only read the map: nothing else changes without them.
    ScriptedPolicy plain;
    plain.script = script;
    const TimeRun none = runEpisode(fx, fx.executor(15.0), plain, makeRobot(0.0, 0.0, 0.0), 1, 2, 0);
    EXPECT_TRUE(none.result.quality_at_time.empty());
    EXPECT_EQ(none.result.quality_evaluations, 0);
    EXPECT_EQ(none.step_lines, run.step_lines);
    EXPECT_EQ(none.cycle_lines, run.cycle_lines);
    EXPECT_EQ(none.result.metrics_all.confusion, run.result.metrics_all.confusion);
    EXPECT_DOUBLE_EQ(none.result.cov_time_auc, run.result.cov_time_auc);

    // An episode that ends before a checkpoint: the final map, marked at_end.
    ScriptedPolicy idle;
    const TimeRun early = runEpisode(fx, fx.executor(40.0), idle, makeRobot(0.0, 0.0, 0.0));
    ASSERT_EQ(early.stats.stop_reason, "no_goal");
    ASSERT_EQ(early.result.quality_at_time.size(), 4u);
    for (const QualityCheckpoint& c : early.result.quality_at_time) {
        EXPECT_TRUE(c.at_end);
        EXPECT_EQ(c.frame, static_cast<int>(early.frames.size()) - 1);
        EXPECT_EQ(c.metrics_all.confusion, early.result.metrics_all.confusion);
        EXPECT_DOUBLE_EQ(c.c_s, early.result.c_s);
    }
    EXPECT_EQ(early.result.quality_evaluations, 0);

    // The result lists them with the layout the summarizer pools.
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(run.result_json, doc, &error)) << error;
    const JsonValue* list = doc.find("quality_at_time");
    ASSERT_TRUE(list != nullptr);
    ASSERT_EQ(list->size(), 4u);
    ASSERT_TRUE(list->at(1) != nullptr);
    const JsonValue& second = *list->at(1);
    EXPECT_DOUBLE_EQ(second.find("t")->number, 7.5);
    EXPECT_DOUBLE_EQ(second.find("frame")->number, 6.0);
    EXPECT_NEAR(second.find("miou")->number, q[1].metrics_all.miou_excl, 1e-6);
    EXPECT_NEAR(second.find("miou_observed")->number, q[1].metrics_observed.miou_excl, 1e-6);
    EXPECT_NEAR(second.find("acc_observed")->number, q[1].metrics_observed.acc, 1e-6);
    EXPECT_NEAR(second.find("mean_vacuity")->number, q[1].k, 1e-6);
    EXPECT_EQ(second.find("confusion")->size(), static_cast<std::size_t>(kNumSun37 * kNumSun37));
    EXPECT_EQ(second.find("unobserved_gt")->size(), static_cast<std::size_t>(kNumSun37));
    // The times of a configuration.
    SimConfig cfg = fx.config;
    EXPECT_EQ(qualityCheckpointTimes(cfg), (std::vector<double>{30.0, 60.0, 90.0, 120.0}));
    cfg.quality_checkpoints = 2;
    EXPECT_EQ(qualityCheckpointTimes(cfg), (std::vector<double>{60.0, 120.0}));
    cfg.quality_checkpoints = 0;
    EXPECT_TRUE(qualityCheckpointTimes(cfg).empty());
}

// =============================================================================
// Baseline modes: ranking=time and after=random
// =============================================================================

namespace {

/// Room interior x in [0, 4], y in [0, 3], z in [0, 2.4]: walls, floor and
/// ceiling occupied, the interior free. With `opening` the +x wall is open
/// for y in [0.5, 2.5], z in [0, 2] with unknown space behind it (frontiers);
/// without it the room is closed and has no frontier.
struct BoxWorld {
    hesfm::HelixOccupancy occupancy;
    hesfm::HelixMapView map{0.05};
    PlannerLayers layers;

    static bool inOpening(double y, double z) { return y > 0.5 && y < 2.5 && z < 2.0; }

    explicit BoxWorld(bool opening = true) {
        for (int i = -1; i <= 40; ++i) {
            for (int j = -1; j <= 30; ++j) {
                for (int k = -1; k <= 24; ++k) {
                    const Eigen::Vector3d centre((i + 0.5) * 0.1, (j + 0.5) * 0.1,
                                                 (k + 0.5) * 0.1);
                    const bool interior =
                        i >= 0 && i <= 39 && j >= 0 && j <= 29 && k >= 0 && k <= 23;
                    if (opening && !interior && i == 40 && inOpening(centre.y(), centre.z())) {
                        continue;  // stays unknown
                    }
                    occupancy.integrateRay(centre, centre, !interior);
                }
            }
        }
        hesfm::HelixCell wall_cell;
        wall_cell.pred_class = 0;
        wall_cell.confidence = 0.6f;
        wall_cell.vacuity = 0.4f;
        wall_cell.nav_cost = 100;
        wall_cell.entropy = 0.4f;
        hesfm::HelixCell floor_cell = wall_cell;
        floor_cell.pred_class = 1;
        floor_cell.nav_cost = 0;
        floor_cell.vacuity = 0.2f;
        floor_cell.entropy = 0.2f;
        const double step = 0.04;
        for (double a = 0.02; a < 4.0; a += step) {
            for (double b = 0.02; b < 3.0; b += step) {
                map.upsert(Eigen::Vector3d(a, b, -0.05), floor_cell);
                map.upsert(Eigen::Vector3d(a, b, 2.45), wall_cell);
            }
            for (double z = 0.02; z < 2.4; z += step) {
                map.upsert(Eigen::Vector3d(a, -0.05, z), wall_cell);
                map.upsert(Eigen::Vector3d(a, 3.05, z), wall_cell);
            }
        }
        for (double y = 0.02; y < 3.0; y += step) {
            for (double z = 0.02; z < 2.4; z += step) {
                map.upsert(Eigen::Vector3d(-0.05, y, z), wall_cell);
                if (!(opening && inOpening(y, z))) {
                    map.upsert(Eigen::Vector3d(4.05, y, z), wall_cell);
                }
            }
        }
        map.finalize();
        layers.occupancy = &occupancy;
        layers.object_layer = true;
    }

    PolicyInput input(const RobotPose& robot, SimRng* rng = nullptr) const {
        PolicyInput in;
        in.map = &map;
        in.pose = robot;
        in.step = 1;
        in.remaining_steps = 30;
        in.remaining_path = 20.0;
        in.rng = rng;
        in.extra = const_cast<PlannerLayers*>(&layers);
        return in;
    }
};

std::unique_ptr<Policy> makeBaseline(const std::string& name, const SimConfig& config,
                                     const std::map<std::string, std::string>& params,
                                     std::string* error = nullptr) {
    PolicyOptions options;
    options.config = &config;
    options.params = params;
    std::string local;
    std::unique_ptr<Policy> policy = makePolicy(name, options, &local);
    if (error != nullptr) {
        *error = local;
    } else {
        EXPECT_NE(policy, nullptr) << name << ": " << local;
    }
    return policy;
}

SimConfig loadProtocol(const std::string& file) {
    SimConfig c;
    std::string error;
    EXPECT_TRUE(loadSimConfig(sourcePath(file), c, &error)) << error;
    return c;
}

double yawOfPose(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.linear().col(0);
    return std::atan2(heading.y(), heading.x());
}

}  // namespace

TEST(HelixTimeBaselines, RankingTimeOrdersTheClustersByTheClock) {
    // ---- the clock of a motion, by hand ----
    BaselineClock clock;
    clock.goal_overhead = kOverhead;
    clock.speed = kSpeed;
    clock.yaw_rate = kYawRate;
    // Goal A: 1 m away behind the robot (a 3 rad turn): 2.12 + 0.431 + 1.277 = 3.828 s.
    // Goal B: 3 m away, almost ahead (0.2 rad): 2.12 + 1.293 + 0.085 = 3.498 s.
    EXPECT_NEAR(motionTime(clock, 1.0, 3.0), 3.828, 1e-3);
    EXPECT_NEAR(motionTime(clock, 3.0, 0.2), 3.498, 1e-3);
    EXPECT_LT(motionTime(clock, 3.0, 0.2), motionTime(clock, 1.0, 3.0));  // B first, A is nearer
    // The constant overhead changes no order.
    BaselineClock bare = clock;
    bare.goal_overhead = 0.0;
    EXPECT_NEAR(motionTime(clock, 1.0, 3.0) - motionTime(bare, 1.0, 3.0), kOverhead, 1e-12);
    EXPECT_LT(motionTime(bare, 3.0, 0.2), motionTime(bare, 1.0, 3.0));

    // ---- parsing and the factory ----
    FrontierRanking ranking = FrontierRanking::CENTROID;
    EXPECT_TRUE(parseFrontierRanking("time", ranking));
    EXPECT_EQ(ranking, FrontierRanking::TIME);
    EXPECT_STREQ(frontierRankingName(FrontierRanking::TIME), "time");
    EXPECT_FALSE(parseFrontierRanking("Time", ranking));
    const SimConfig first = loadProtocol("config/helix_sim_scannet.yaml");
    const SimConfig second = loadProtocol("config/helix_sim_scannet_time.yaml");
    const std::unique_ptr<Policy> by_view = makeBaseline("nearest_frontier", second, {{"ranking", "viewpoint"}});
    const std::unique_ptr<Policy> by_time = makeBaseline("nearest_frontier", second, {{"ranking", "time"}});
    const std::unique_ptr<Policy> by_time_first = makeBaseline("nearest_frontier", first, {{"ranking", "time"}});
    ASSERT_TRUE(by_view != nullptr && by_time != nullptr && by_time_first != nullptr);
    const auto* v = dynamic_cast<const NearestFrontierPolicy*>(by_view.get());
    const auto* t = dynamic_cast<const NearestFrontierPolicy*>(by_time.get());
    const auto* t1 = dynamic_cast<const NearestFrontierPolicy*>(by_time_first.get());
    ASSERT_TRUE(v != nullptr && t != nullptr && t1 != nullptr);
    // The clock is the one of the active configuration.
    EXPECT_EQ(t->config().ranking, FrontierRanking::TIME);
    EXPECT_DOUBLE_EQ(t->config().clock.goal_overhead, 2.12);
    EXPECT_DOUBLE_EQ(t->config().clock.speed, 2.32);
    EXPECT_DOUBLE_EQ(t->config().clock.yaw_rate, 2.35);
    EXPECT_DOUBLE_EQ(t1->config().clock.goal_overhead, 0.0);
    EXPECT_DOUBLE_EQ(t1->config().clock.speed, 0.5);
    EXPECT_DOUBLE_EQ(t1->config().clock.yaw_rate, 0.6);
    std::string error;
    EXPECT_EQ(makeBaseline("nearest_frontier", second, {{"ranking", "clock"}}, &error), nullptr);
    EXPECT_NE(error.find("ranking=centroid|viewpoint|time"), std::string::npos);

    // ---- the box world: the robot looks away from the opening ----
    const BoxWorld world;
    const RobotPose robot = makeRobot(1.0, 0.8, 2.6);
    PolicyInput input = world.input(robot);
    by_view->plan(input);
    by_time->plan(input);
    by_time_first->plan(input);
    const std::vector<FrontierGoal>& gv = v->lastGoals();
    const std::vector<FrontierGoal>& gt = t->lastGoals();
    ASSERT_GE(gv.size(), 2u);
    ASSERT_EQ(gt.size(), gv.size());
    // The same clusters with the same viewpoints, in another order.
    std::map<int, Eigen::Vector3d> viewpoint_of;
    for (const FrontierGoal& f : gv) {
        viewpoint_of[f.cluster] = f.pose.translation();
    }
    std::vector<int> order_view, order_time;
    for (std::size_t i = 0; i < gt.size(); ++i) {
        const FrontierGoal& f = gt[i];
        ASSERT_EQ(viewpoint_of.count(f.cluster), 1u);
        EXPECT_TRUE(viewpoint_of[f.cluster].isApprox(f.pose.translation()));
        // The key, by hand: overhead + distance / speed + |yaw change| / yaw rate.
        const double distance =
            std::hypot(f.pose.translation().x() - robot.x, f.pose.translation().y() - robot.y);
        const double turn = std::fabs(wrapAngle(yawOfPose(f.pose) - robot.yaw));
        EXPECT_NEAR(f.cost, 2.12 + distance / 2.32 + turn / 2.35, 1e-12) << i;
        if (i > 0) {
            EXPECT_GE(f.cost, gt[i - 1].cost);  // shortest first
        }
        order_time.push_back(f.cluster);
        order_view.push_back(gv[i].cluster);
    }
    // With the slow yaw of the first protocol's clock (0.6 rad/s) the turn
    // decides: the order differs from the nearest-viewpoint order.
    const std::vector<FrontierGoal>& g1 = t1->lastGoals();
    ASSERT_EQ(g1.size(), gv.size());
    std::vector<int> order_first;
    for (std::size_t i = 0; i < g1.size(); ++i) {
        const FrontierGoal& f = g1[i];
        const double distance =
            std::hypot(f.pose.translation().x() - robot.x, f.pose.translation().y() - robot.y);
        const double turn = std::fabs(wrapAngle(yawOfPose(f.pose) - robot.yaw));
        EXPECT_NEAR(f.cost, distance / 0.5 + turn / 0.6, 1e-12) << i;
        if (i > 0) {
            EXPECT_GE(f.cost, g1[i - 1].cost);
        }
        order_first.push_back(f.cluster);
    }
    std::printf("  clusters by viewpoint distance:");
    for (const FrontierGoal& f : gv) {
        std::printf(" %d (%.2f m, turn %.2f rad)", f.cluster, f.cost,
                    std::fabs(wrapAngle(yawOfPose(f.pose) - robot.yaw)));
    }
    std::printf("\n  by time, measured clock:");
    for (const FrontierGoal& f : gt) {
        std::printf(" %d (%.2f s)", f.cluster, f.cost);
    }
    std::printf("\n  by time, first clock:");
    for (const FrontierGoal& f : g1) {
        std::printf(" %d (%.2f s)", f.cluster, f.cost);
    }
    std::printf("\n");
    EXPECT_NE(order_first, order_view);
    EXPECT_NE(order_time, order_view);
    // The plan lists the goals in that order and the parameters name the clock.
    const std::vector<Goal> goals = by_time->plan(input);
    ASSERT_EQ(goals.size(), gt.size());
    EXPECT_NEAR(goals[0].x, gt[0].pose.translation().x(), 1e-12);
    EXPECT_NEAR(goals[0].score, -gt[0].cost, 1e-12);
    JsonValue doc;
    ASSERT_TRUE(parseJson(by_time->describeJson(), doc, &error)) << error;
    EXPECT_EQ(doc.find("ranking_mode")->string, "time");
    EXPECT_NE(doc.find("ranking")->string.find("goal_overhead + distance / speed"), std::string::npos);
    EXPECT_DOUBLE_EQ(doc.find("clock")->find("goal_overhead")->number, 2.12);
    EXPECT_DOUBLE_EQ(doc.find("clock")->find("speed")->number, 2.32);
    EXPECT_DOUBLE_EQ(doc.find("clock")->find("yaw_rate")->number, 2.35);
    EXPECT_EQ(doc.find("after")->string, "stop");
    // The old rankings describe themselves as before.
    ASSERT_TRUE(parseJson(by_view->describeJson(), doc, &error)) << error;
    EXPECT_EQ(doc.find("ranking")->string,
              "distance robot to the viewpoint of the cluster, nearest first");
    EXPECT_EQ(doc.find("ranking_mode")->string, "viewpoint");
}

TEST(HelixTimeBaselines, FuelStyleUsesTheClockOfTheConfiguration) {
    const SimConfig first = loadProtocol("config/helix_sim_scannet.yaml");
    const SimConfig second = loadProtocol("config/helix_sim_scannet_time.yaml");
    const std::unique_ptr<Policy> old_clock = makeBaseline("fuel_style", first, {});
    const std::unique_ptr<Policy> new_clock = makeBaseline("fuel_style", second, {});
    const std::unique_ptr<Policy> set = makeBaseline(
        "fuel_style", second, {{"yaw_rate", "100"}, {"speed", "0.5"}, {"min_coverage", "7"}});
    const auto* o = dynamic_cast<const FuelStylePolicy*>(old_clock.get());
    const auto* n = dynamic_cast<const FuelStylePolicy*>(new_clock.get());
    const auto* s = dynamic_cast<const FuelStylePolicy*>(set.get());
    ASSERT_TRUE(o != nullptr && n != nullptr && s != nullptr);
    // The first protocol: what it always was.
    EXPECT_DOUBLE_EQ(o->config().speed, 0.5);
    EXPECT_DOUBLE_EQ(o->config().yaw_rate, 0.6);
    EXPECT_DOUBLE_EQ(o->config().goal_overhead, 0.0);
    // The time protocol: the measured clock, unless the parameters say otherwise.
    EXPECT_DOUBLE_EQ(n->config().speed, 2.32);
    EXPECT_DOUBLE_EQ(n->config().yaw_rate, 2.35);
    EXPECT_DOUBLE_EQ(n->config().goal_overhead, 2.12);
    EXPECT_DOUBLE_EQ(s->config().speed, 0.5);
    EXPECT_DOUBLE_EQ(s->config().yaw_rate, 100.0);
    EXPECT_EQ(s->config().min_coverage, 7);
    EXPECT_DOUBLE_EQ(s->config().goal_overhead, 2.12);

    // The cost of a goal: overhead + max(distance / speed, turn / yaw rate).
    const BoxWorld world;
    const RobotPose robot = makeRobot(1.0, 0.8, 0.0);
    PolicyInput input = world.input(robot);
    old_clock->plan(input);
    new_clock->plan(input);
    const std::vector<FrontierGoal>& go = o->lastGoals();
    const std::vector<FrontierGoal>& gn = n->lastGoals();
    ASSERT_FALSE(gn.empty());
    ASSERT_EQ(go.size(), gn.size());
    for (const FrontierGoal& f : gn) {
        const double distance =
            std::hypot(f.pose.translation().x() - robot.x, f.pose.translation().y() - robot.y);
        const double turn = std::fabs(wrapAngle(yawOfPose(f.pose) - robot.yaw));
        EXPECT_NEAR(f.cost, 2.12 + std::max(distance / 2.32, turn / 2.35), 1e-12);
    }
    for (const FrontierGoal& f : go) {
        const double distance =
            std::hypot(f.pose.translation().x() - robot.x, f.pose.translation().y() - robot.y);
        const double turn = std::fabs(wrapAngle(yawOfPose(f.pose) - robot.yaw));
        EXPECT_EQ(f.cost, std::max(distance / 0.5, turn / 0.6));  // bit for bit the old key
    }
    JsonValue doc;
    std::string error;
    ASSERT_TRUE(parseJson(new_clock->describeJson(), doc, &error)) << error;
    EXPECT_DOUBLE_EQ(doc.find("goal_overhead")->number, 2.12);
    EXPECT_DOUBLE_EQ(doc.find("speed")->number, 2.32);
    EXPECT_EQ(doc.find("after")->string, "stop");
    EXPECT_EQ(makeBaseline("fuel_style", second, {{"after", "walk"}}, &error), nullptr);
    EXPECT_NE(error.find("after=stop|random"), std::string::npos);
}

TEST(HelixTimeBaselines, AfterRandomContinuesWithTheRandomWalkAndReturnsToFrontiers) {
    AfterFrontiers after = AfterFrontiers::STOP;
    EXPECT_TRUE(parseAfterFrontiers("random", after));
    EXPECT_EQ(after, AfterFrontiers::RANDOM);
    EXPECT_TRUE(parseAfterFrontiers("stop", after));
    EXPECT_EQ(after, AfterFrontiers::STOP);
    EXPECT_FALSE(parseAfterFrontiers("", after));
    EXPECT_FALSE(parseAfterFrontiers("Random", after));
    EXPECT_STREQ(afterFrontiersName(AfterFrontiers::RANDOM), "random");
    EXPECT_STREQ(afterFrontiersName(AfterFrontiers::STOP), "stop");

    const SimConfig config = loadProtocol("config/helix_sim_scannet_time.yaml");
    const BoxWorld open(true);     // frontiers at the opening
    const BoxWorld closed(false);  // no frontier
    const RobotPose robot = makeRobot(1.0, 1.5, 0.0);
    for (const char* name : {"nearest_frontier", "fuel_style"}) {
        const std::unique_ptr<Policy> stop = makeBaseline(name, config, {});
        const std::unique_ptr<Policy> walk = makeBaseline(name, config, {{"after", "random"}});
        ASSERT_TRUE(stop != nullptr && walk != nullptr) << name;

        // No frontier: after=stop has no goal; after=random plans the random
        // walk, exactly the goals of the random policy on the same stream.
        SimRng rng_stop(77), rng_walk(77), rng_reference(77);
        EXPECT_TRUE(stop->plan(closed.input(robot, &rng_stop)).empty()) << name;
        EXPECT_EQ(rng_stop.state(), SimRng(77).state());  // after=stop draws nothing
        const std::vector<Goal> random_only = walk->plan(closed.input(robot, &rng_walk));
        RandomPolicy reference;
        const std::vector<Goal> wanted = reference.plan(closed.input(robot, &rng_reference));
        ASSERT_EQ(random_only.size(), 64u) << name;
        ASSERT_EQ(wanted.size(), 64u);
        for (std::size_t i = 0; i < wanted.size(); ++i) {
            EXPECT_EQ(random_only[i].type, "random");
            EXPECT_DOUBLE_EQ(random_only[i].x, wanted[i].x);
            EXPECT_DOUBLE_EQ(random_only[i].y, wanted[i].y);
            EXPECT_DOUBLE_EQ(random_only[i].yaw, wanted[i].yaw);
            EXPECT_LE(std::hypot(random_only[i].x - robot.x, random_only[i].y - robot.y), 3.0);
        }
        EXPECT_EQ(rng_walk.state(), rng_reference.state());
        // The executor takes random goal 5: counted as a random goal.
        CycleFeedback feedback;
        feedback.step = 1;
        feedback.num_goals = 64;
        feedback.executed = 5;
        feedback.examined = {"not_navigable", "not_navigable", "unreachable", "stall",
                             "not_navigable", ""};
        feedback.executed_goal = random_only[5];
        walk->onCycle(feedback);
        JsonValue cycle;
        std::string error;
        ASSERT_TRUE(parseJson(walk->cycleJson(), cycle, &error)) << error;
        EXPECT_DOUBLE_EQ(cycle.find("goals")->number, 0.0);  // frontier goals
        EXPECT_DOUBLE_EQ(cycle.find("after_random")->find("random_goals")->number, 64.0);
        EXPECT_EQ(cycle.find("after_random")->find("executed")->string, "random");
        EXPECT_DOUBLE_EQ(cycle.find("target_memory")->find("targets")->number, 0.0);

        // New frontiers appear: the frontier goals come back, first in the
        // plan, the same ones after=stop plans; the random walk follows.
        const std::vector<Goal> frontier_stop = stop->plan(open.input(robot, &rng_stop));
        const std::vector<Goal> mixed = walk->plan(open.input(robot, &rng_walk));
        ASSERT_FALSE(frontier_stop.empty()) << name;
        ASSERT_EQ(mixed.size(), frontier_stop.size() + 64u) << name;
        for (std::size_t i = 0; i < mixed.size(); ++i) {
            if (i < frontier_stop.size()) {
                EXPECT_EQ(mixed[i].type, "frontier");
                EXPECT_DOUBLE_EQ(mixed[i].x, frontier_stop[i].x);
                EXPECT_DOUBLE_EQ(mixed[i].y, frontier_stop[i].y);
                EXPECT_DOUBLE_EQ(mixed[i].yaw, frontier_stop[i].yaw);
            } else {
                EXPECT_EQ(mixed[i].type, "random");
            }
        }
        // The executor takes the first frontier goal: a frontier goal.
        feedback = CycleFeedback();
        feedback.step = 2;
        feedback.num_goals = static_cast<int>(mixed.size());
        feedback.executed = 0;
        feedback.examined = {""};
        feedback.executed_goal = mixed[0];
        walk->onCycle(feedback);
        ASSERT_TRUE(parseJson(walk->cycleJson(), cycle, &error)) << error;
        EXPECT_EQ(cycle.find("after_random")->find("executed")->string, "frontier");
        EXPECT_DOUBLE_EQ(cycle.find("target_memory")->find("targets")->number, 1.0);
        // Every frontier goal refused: the first random goal that qualifies.
        const std::vector<Goal> again = walk->plan(open.input(robot, &rng_walk));
        feedback = CycleFeedback();
        feedback.step = 3;
        feedback.num_goals = static_cast<int>(again.size());
        feedback.executed = static_cast<int>(again.size()) - 64;  // the first random goal
        feedback.examined.assign(again.size() - 64, "unreachable");
        feedback.examined.push_back("");
        walk->onCycle(feedback);
        ASSERT_TRUE(parseJson(walk->cycleJson(), cycle, &error)) << error;
        EXPECT_EQ(cycle.find("after_random")->find("executed")->string, "random");

        // The parameters count the goals of each kind.
        JsonValue doc;
        ASSERT_TRUE(parseJson(walk->describeJson(), doc, &error)) << error;
        EXPECT_EQ(doc.find("after")->string, "random");
        EXPECT_DOUBLE_EQ(doc.find("after_random")->find("radius")->number, 3.0);
        EXPECT_DOUBLE_EQ(doc.find("after_random")->find("candidates")->number, 64.0);
        EXPECT_DOUBLE_EQ(doc.find("goals_executed")->find("frontier")->number, 1.0);
        EXPECT_DOUBLE_EQ(doc.find("goals_executed")->find("random")->number, 2.0);
        EXPECT_DOUBLE_EQ(doc.find("plans")->number, 3.0);
        EXPECT_DOUBLE_EQ(doc.find("plans_without_frontier_goal")->number, 1.0);
        // after=stop: the cycle line of before, no key about the random walk.
        stop->onCycle(CycleFeedback());
        ASSERT_TRUE(parseJson(stop->cycleJson(), cycle, &error)) << error;
        EXPECT_TRUE(cycle.find("after_random") == nullptr);
        ASSERT_TRUE(parseJson(stop->describeJson(), doc, &error)) << error;
        EXPECT_EQ(doc.find("after")->string, "stop");
        EXPECT_TRUE(doc.find("after_random") == nullptr);
    }
}

// In the closed test room a frontier baseline soon has no frontier left. With
// after=stop the episode ends there ("no_goal"); with after=random it goes on
// with random goals until the time budget ends, and never stops with no_goal.
TEST(HelixTimeBaselines, NoNoGoalStopWithAfterRandom) {
    const TimeFixture fx;
    LayersConfig layers_config;
    std::string error;
    ASSERT_TRUE(layersConfigFrom(fx.config, layers_config, &error)) << error;
    const RobotPose start = makeRobot(-0.8, 0.2, 0.3);
    for (const char* name : {"nearest_frontier", "fuel_style"}) {
        TimeRun runs[3];
        std::string described[3];
        // after=stop with time to spare, then after=random (twice) with a
        // budget 30 s past the end of the after=stop episode.
        double budget = 600.0;
        for (int mode = 0; mode < 3; ++mode) {
            const std::unique_ptr<Policy> policy = makeBaseline(
                name, fx.config,
                mode == 0 ? std::map<std::string, std::string>{}
                          : std::map<std::string, std::string>{{"after", "random"}});
            ASSERT_TRUE(policy != nullptr);
            SimLayers layers(layers_config, 31, &fx.room);
            runs[mode] = runEpisode(fx, fx.executor(budget, 4), *policy, start, 1, 2, 0, &layers);
            described[mode] = policy->describeJson();
            if (mode == 0) {
                ASSERT_EQ(runs[0].stats.stop_reason, "no_goal") << name;
                budget = runs[0].stats.sim_time + 30.0;
            }
        }
        const TimeRun& stop = runs[0];
        const TimeRun& walk = runs[1];
        std::printf("  %s: after=stop %s after %d steps, %.1f s; after=random %s after %d "
                    "steps, %.1f s, goals",
                    name, stop.stats.stop_reason.c_str(), stop.stats.steps, stop.stats.sim_time,
                    walk.stats.stop_reason.c_str(), walk.stats.steps, walk.stats.sim_time);
        for (const auto& kv : walk.stats.executed_by_type) {
            std::printf(" %s %d", kv.first.c_str(), kv.second);
        }
        std::printf(", fallbacks %d\n", walk.stats.fallback_rotations);
        // after=stop runs out of frontiers before the budget.
        EXPECT_EQ(stop.stats.stop_reason, "no_goal") << name;
        EXPECT_LT(stop.stats.sim_time, budget) << name;
        EXPECT_GT(stop.stats.empty_plans, 0) << name;
        // after=random flies until the budget ends.
        EXPECT_EQ(walk.stats.stop_reason, "budget_time") << name;
        EXPECT_DOUBLE_EQ(walk.stats.sim_time, budget) << name;
        EXPECT_EQ(walk.stats.empty_plans, 0) << name;
        EXPECT_GT(walk.stats.steps, stop.stats.steps - stop.stats.fallback_rotations) << name;
        ASSERT_EQ(walk.stats.executed_by_type.count("random"), 1u) << name;
        EXPECT_GE(walk.stats.executed_by_type.at("random"), 1) << name;
        EXPECT_GE(walk.result.c_s, stop.result.c_s) << name;
        // It keeps every frontier goal of after=stop (and may find more
        // frontiers on the random walk).
        EXPECT_GE(walk.stats.executed_by_type.at("frontier"), stop.stats.goals_executed) << name;
        // Up to the step where after=stop first has no frontier goal the two
        // episodes are the same flight.
        std::size_t same = 0;
        while (same < stop.cycles.size() && same < walk.cycles.size() &&
               stop.cycles[same].executed >= 0) {
            EXPECT_EQ(walk.cycles[same].type, "frontier") << name << " step " << same + 1;
            EXPECT_DOUBLE_EQ(walk.cycles[same].pose_after.x, stop.cycles[same].pose_after.x);
            EXPECT_DOUBLE_EQ(walk.cycles[same].pose_after.y, stop.cycles[same].pose_after.y);
            EXPECT_DOUBLE_EQ(walk.cycles[same].pose_after.yaw, stop.cycles[same].pose_after.yaw);
            ++same;
        }
        ASSERT_LT(same, walk.cycles.size()) << name;
        EXPECT_EQ(walk.cycles[same].type, "random") << name;  // where after=stop rotates in place
        // The counters of the policy agree with the executor's.
        JsonValue doc;
        ASSERT_TRUE(parseJson(described[1], doc, &error)) << error;
        const int frontier = walk.stats.executed_by_type.count("frontier") != 0
                                 ? walk.stats.executed_by_type.at("frontier")
                                 : 0;
        EXPECT_DOUBLE_EQ(doc.find("goals_executed")->find("frontier")->number, frontier);
        EXPECT_DOUBLE_EQ(doc.find("goals_executed")->find("random")->number,
                         walk.stats.executed_by_type.at("random"));
        EXPECT_DOUBLE_EQ(doc.find("plans")->number, walk.stats.steps);
        // Deterministic: the same episode twice.
        EXPECT_EQ(runs[1].cycle_lines, runs[2].cycle_lines) << name;
        EXPECT_EQ(runs[1].step_lines, runs[2].step_lines) << name;
        EXPECT_EQ(runs[1].result_json, runs[2].result_json) << name;
        EXPECT_EQ(described[1], described[2]) << name;
    }
}

// =============================================================================
// HELIX-T lattice cache: what a plan gets about the frames since the last one,
// and an episode with the cache is the episode without it
// =============================================================================

namespace {

/// Keeps a copy of what every plan got in PolicyInput::changes.
class ChangeRecorder : public Policy {
public:
    std::vector<MapChanges> seen;
    std::vector<bool> given;
    std::vector<Goal> plan(const PolicyInput& input) override {
        given.push_back(input.changes != nullptr);
        seen.push_back(input.changes != nullptr ? *input.changes : MapChanges());
        Goal g;
        g.x = (seen.size() % 2 == 0) ? -0.8 : 0.8;
        g.y = 0.2;
        g.z = 1.2;
        g.yaw = 0.3 * static_cast<double>(seen.size());
        g.type = "scripted";
        return {g};
    }
    std::string name() const override { return "change_recorder"; }
};

/// The final HELIX-T flags (h2_final.txt of the TEST-2 runs).
KeyValueList helixTFlags() {
    return {{"enable_lattice", "true"},   {"rate_utility", "true"},
            {"path_frame_period", "1.0"}, {"unknown_decay", "0.5"},
            {"bonus_vacuity", "0"},       {"w_risk", "0"},
            {"w_3d", "0"},                {"body_collision", "lethal_only"},
            {"lattice_hit_weight", "0.15"}, {"lattice_novelty", "0.1"}};
}

}  // namespace

TEST(HelixTimeLatticeCache, EachPlanGetsTheFramesSinceThePreviousOne) {
    const TimeFixture fx;
    LayersConfig layers_config;
    std::string error;
    ASSERT_TRUE(layersConfigFrom(fx.config, layers_config, &error)) << error;
    ChangeRecorder policy;
    SimLayers layers(layers_config, 31, &fx.room);
    const TimeRun run =
        runEpisode(fx, fx.executor(40.0, 4), policy, makeRobot(-0.8, 0.2, 0.3), 1, 2, 0, &layers);
    ASSERT_GE(policy.seen.size(), 3u);
    ASSERT_EQ(policy.seen.size(), run.cycles.size());
    // Step 1: the start panorama; step k: the frames of step k - 1.
    EXPECT_EQ(policy.seen[0].frames.size(), static_cast<size_t>(run.stats.panorama_frames));
    size_t total = policy.seen[0].frames.size();
    for (size_t k = 1; k < policy.seen.size(); ++k) {
        EXPECT_TRUE(policy.given[k]);
        EXPECT_EQ(policy.seen[k].frames.size(), static_cast<size_t>(run.cycles[k - 1].frames))
            << "step " << k + 1;
        total += policy.seen[k].frames.size();
    }
    EXPECT_LE(total, run.frames.size());
    const CameraModel& camera = fx.config.camera;
    for (size_t k = 0; k < policy.seen.size(); ++k) {
        const MapChanges& c = policy.seen[k];
        EXPECT_TRUE(c.complete);
        EXPECT_DOUBLE_EQ(c.range_max, camera.range_max);
        if (!c.frames.empty()) {
            EXPECT_FALSE(c.map_cells.empty()) << "step " << k + 1;
        }
        // Every pixel ray lies in the cone of the four corner rays.
        const Eigen::Vector3d mid = camera.pixelRaySensor(0.5 * camera.width, 0.5 * camera.height);
        EXPECT_GT(mid.dot(c.corner_rays[0]), 0.5);
        EXPECT_NEAR(c.corner_rays[0].norm(), 1.0, 1e-12);
    }
    // The frame of each record is a rendered frame: sensor centre and boresight.
    size_t at = 0;
    for (const MapChanges& c : policy.seen) {
        for (const MapChanges::Frame& f : c.frames) {
            ASSERT_LT(at, run.frames.size());
            EXPECT_TRUE(f.origin.isApprox(run.frames[at].position, 1e-12));
            const Eigen::Vector3d boresight = f.sensor_rotation.col(0);
            EXPECT_NEAR(std::atan2(boresight.y(), boresight.x()), run.frames[at].yaw, 1e-9);
            ++at;
        }
    }
}

TEST(HelixTimeLatticeCache, AnEpisodeIsTheSameWithTheCache) {
    TimeFixture fx;
    fx.config.frame_period_s = 1.0;  // frames in time, as the protocol
    LayersConfig layers_config;
    std::string error;
    ASSERT_TRUE(layersConfigFrom(fx.config, layers_config, &error)) << error;
    const RobotPose start = makeRobot(-0.8, 0.2, 0.3);
    for (const char* method : {"abl_p3p4", "helix_full"}) {
        TimeRun runs[2];
        std::string described[2];
        size_t reused = 0;
        for (int cache = 0; cache < 2; ++cache) {
            SimConfig config = fx.config;
            config.helix_overrides = helixTFlags();
            if (cache != 0) {
                config.helix_overrides.emplace_back("lattice_cache", "true");
            }
            PolicyOptions options;
            options.config = &config;
            std::string local;
            const std::unique_ptr<Policy> policy = makePolicy(method, options, &local);
            ASSERT_TRUE(policy != nullptr) << local;
            SimLayers layers(layers_config, 31, &fx.room);
            runs[cache] = runEpisode(fx, fx.executor(45.0, 4), *policy, start, 1, 2, 0, &layers);
            described[cache] = policy->describeJson();
            for (const CycleRecord& c : runs[cache].cycles) {
                const std::size_t pos = c.policy_volatile_json.find("\"headings_reused\": ");
                if (cache != 0 && pos != std::string::npos) {
                    reused += static_cast<size_t>(
                        std::stoul(c.policy_volatile_json.substr(pos + 19)));
                }
            }
        }
        ASSERT_GT(runs[0].cycles.size(), 2u) << method;
        EXPECT_EQ(runs[0].cycle_lines, runs[1].cycle_lines) << method;
        EXPECT_EQ(runs[0].step_lines, runs[1].step_lines) << method;
        EXPECT_EQ(runs[0].result_json, runs[1].result_json) << method;
        // The cache did run (it reports its counters under "volatile").
        EXPECT_NE(runs[1].cycles.back().policy_volatile_json.find("\"cache\""), std::string::npos);
        EXPECT_EQ(runs[0].cycles.back().policy_volatile_json.find("\"cache\""), std::string::npos);
        std::printf("  %s: %zu steps, the same with the cache (%zu ray casts reused)\n", method,
                    runs[0].cycles.size(), reused);
    }
}

// =============================================================================
// Frames in time (ExecutorConfig::frame_period)
// =============================================================================

ExecutorConfig timedConfig() {
    ExecutorConfig c;
    c.plan_time = 0.0;
    c.goal_overhead = 2.0;
    c.speed = 2.0;
    c.yaw_rate = 2.0;
    c.frame_period = 1.0;
    return c;
}

TEST(HelixTimeFrames, AMoveHasAFrameAtEveryTickOfTheClock) {
    const ExecutorConfig c = timedConfig();
    RobotPose from;
    from.z = 1.2;
    const std::vector<Eigen::Vector2d> path = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(4.0, 0.0)};
    const double pi = 3.14159265358979323846;
    const double duration = 2.0 + 4.0 / 2.0 + (pi / 2.0) / 2.0;  // 4.785 s
    // The step starts at 10.25 s on the clock: ticks at 11, 12, 13, 14, 15 s.
    const MotionPlan m = planMotion(from, path, pi / 2.0, std::numeric_limits<double>::infinity(),
                                    c, kNoTimeLimit, 10.25);
    ASSERT_EQ(m.frames.size(), 6u);  // five frames and where the robot stops
    for (int i = 0; i < 5; ++i) {
        const double tau = 0.75 + i;
        EXPECT_TRUE(m.frames[i].observe);
        EXPECT_NEAR(m.frames[i].time, tau, 1e-9);
        EXPECT_NEAR(m.frames[i].x, 4.0 * tau / duration, 1e-9);  // even motion over the step
        EXPECT_NEAR(m.frames[i].arc, 4.0 * tau / duration, 1e-9);
        EXPECT_NEAR(m.frames[i].yaw, (pi / 2.0) * tau / duration, 1e-9);
    }
    EXPECT_FALSE(m.frames.back().observe);
    EXPECT_DOUBLE_EQ(m.frames.back().x, 4.0);
    EXPECT_NEAR(m.frames.back().yaw, pi / 2.0, 1e-12);
    EXPECT_NEAR(m.duration, duration, 1e-12);
    EXPECT_NEAR(m.length, 4.0, 1e-12);
    EXPECT_NEAR(m.turn, pi / 2.0, 1e-12);
    EXPECT_EQ(m.cut, MotionCut::NONE);
}

TEST(HelixTimeFrames, TheCameraLooksAsideOnTheWay) {
    const ExecutorConfig c = timedConfig();
    const RobotPose from;
    const std::vector<Eigen::Vector2d> path = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(3.0, 0.0),
                                               Eigen::Vector2d(3.0, 3.0)};
    const double far = std::numeric_limits<double>::infinity();
    // To yaw 2.5 after 2.75 s, then 3.0 rad back to yaw -0.5.
    const double duration = 2.0 + 6.0 / 2.0 + (2.5 + 3.0) / 2.0;  // 7.75 s
    const auto yawAt = [&](double tau) {
        return tau <= 2.75 ? 2.5 * tau / 2.75 : 2.5 - 3.0 * (tau - 2.75) / (duration - 2.75);
    };
    const MotionPlan m = planMotion(from, path, -0.5, far, c, kNoTimeLimit, 10.25, 2.75, 2.5);
    EXPECT_NEAR(m.duration, duration, 1e-12);
    EXPECT_NEAR(m.turn, 5.5, 1e-12);
    EXPECT_NEAR(m.length, 6.0, 1e-12);
    ASSERT_EQ(m.frames.size(), 9u);  // 0.75, 1.75, ..., 7.75 s and where the robot stops
    for (int i = 0; i < 8; ++i) {
        const double tau = 0.75 + i;
        EXPECT_TRUE(m.frames[i].observe);
        EXPECT_NEAR(m.frames[i].time, tau, 1e-9);
        EXPECT_NEAR(m.frames[i].arc, 6.0 * tau / duration, 1e-9);
        EXPECT_NEAR(wrapAngle(m.frames[i].yaw - yawAt(tau)), 0.0, 1e-9) << i;
    }
    EXPECT_NEAR(m.frames[2].yaw, 2.5, 1e-9);  // a frame just when it looks there
    EXPECT_NEAR(m.frames.back().yaw, -0.5, 1e-12);
    // The budget ends during the second turn, and during the first.
    const MotionPlan late = planMotion(from, path, -0.5, far, c, 4.0, 10.25, 2.75, 2.5);
    EXPECT_NEAR(late.turn, 2.5 + 3.0 * 1.25 / 5.0, 1e-9);
    EXPECT_NEAR(late.frames.back().yaw, yawAt(4.0), 1e-9);
    const MotionPlan early = planMotion(from, path, -0.5, far, c, 1.1, 10.25, 2.75, 2.5);
    EXPECT_NEAR(early.turn, 2.5 * 1.1 / 2.75, 1e-9);
    EXPECT_NEAR(early.length, 6.0 * 1.1 / duration, 1e-9);
    // The planner counts with the frames that the executor takes.
    hesfm::HelixUsablePlannerConfig rule;
    rule.overhead = 2.0;
    rule.speed = 2.0;
    rule.yaw_rate = 2.0;
    const hesfm::HelixUsablePlanner planner(rule);
    for (const double glance : {2.75, -1.0}) {
        const MotionPlan flown = planMotion(from, path, -0.5, far, c, kNoTimeLimit, 10.25, glance, 2.5);
        const std::vector<hesfm::HelixPlanarPose> frames = planner.motionFrames(path, 0.0, -0.5, 0.25, nullptr, glance, 2.5);
        ASSERT_EQ(frames.size() + 1, flown.frames.size());
        for (std::size_t i = 0; i < frames.size(); ++i) {
            EXPECT_NEAR(frames[i].x, flown.frames[i].x, 1e-9);
            EXPECT_NEAR(frames[i].y, flown.frames[i].y, 1e-9);
            EXPECT_NEAR(wrapAngle(frames[i].yaw - flown.frames[i].yaw), 0.0, 1e-9);
        }
    }
}

TEST(HelixTimeFrames, ATurnOnTheSpotHasFramesAndTheBudgetCutsItsShare) {
    const ExecutorConfig c = timedConfig();
    RobotPose from;
    from.x = 1.0;
    from.y = 2.0;
    const double pi = 3.14159265358979323846;
    const double duration = 2.0 + pi / 2.0;  // 3.571 s
    const MotionPlan turn = planRotation(from, pi, c, kNoTimeLimit, 0.0);
    ASSERT_EQ(turn.frames.size(), 4u);  // 1, 2, 3 s and where it stops
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(turn.frames[i].observe);
        EXPECT_NEAR(turn.frames[i].yaw, pi * (i + 1.0) / duration, 1e-9);
        EXPECT_DOUBLE_EQ(turn.frames[i].x, 1.0);
        EXPECT_DOUBLE_EQ(turn.frames[i].arc, 0.0);
    }
    EXPECT_FALSE(turn.frames.back().observe);
    EXPECT_NEAR(turn.turn, pi, 1e-12);
    EXPECT_NEAR(turn.duration, duration, 1e-12);

    // 1.5 s left: one frame, and the robot stops at the share it has turned.
    const MotionPlan cut = planRotation(from, pi, c, 1.5, 0.0);
    ASSERT_EQ(cut.frames.size(), 2u);
    EXPECT_NEAR(cut.frames[0].time, 1.0, 1e-9);
    EXPECT_EQ(cut.cut, MotionCut::TIME);
    EXPECT_TRUE(cut.truncated);
    EXPECT_NEAR(cut.duration, 1.5, 1e-12);
    EXPECT_NEAR(cut.turn, pi * 1.5 / duration, 1e-9);
    EXPECT_NEAR(cut.frames.back().yaw, pi * 1.5 / duration, 1e-9);
    // A frame exactly at the end of the motion is taken (step from 0.429 s to 4.0 s).
    const MotionPlan exact = planRotation(from, pi, c, kNoTimeLimit, 4.0 - duration);
    ASSERT_EQ(exact.frames.size(), 5u);
    EXPECT_NEAR(exact.frames[3].time, duration, 1e-9);
    EXPECT_NEAR(exact.frames[3].yaw, pi, 1e-9);
}

TEST(HelixTimeFrames, AnEpisodeTakesOneFramePerSecondOfTheClock) {
    const TimeFixture fx;
    ScriptedPolicy policy;
    policy.script = {{makeGoal(1.0, 0.0, 0.0, "a")}, {makeGoal(-1.0, 0.0, 1.0, "a")}};
    ExecutorConfig exec = fx.executor(30.0, 4);
    exec.frame_period = 1.0;  // the rule of config/helix_sim_scannet_time.yaml
    const TimeRun run = runEpisode(fx, exec, policy, makeRobot(0.0, 0.0, 0.3));
    const double sector = kOverhead + (kPi / 2.0) / kYawRate;  // 2.788 s per turn
    // The start frame, then one frame per second: the four turns of the
    // panorama take 11.154 s, so 11 more frames belong to it.
    EXPECT_EQ(run.stats.panorama_frames, 12);
    EXPECT_NEAR(run.stats.panorama_sim_time, 4.0 * sector, 1e-9);
    ASSERT_GE(run.frames.size(), 14u);
    for (std::size_t i = 0; i < run.frames.size(); ++i) {
        EXPECT_NEAR(run.frames[i].sim_time, static_cast<double>(i), 1e-9) << i;
        EXPECT_LE(run.frames[i].sim_time, 30.0 + 1e-9);
    }
    // During the panorama the camera turns evenly inside each turn.
    EXPECT_NEAR(wrapAngle(run.frames[1].yaw - (0.3 + (kPi / 2.0) * 1.0 / sector)), 0.0, 1e-6);
    EXPECT_NEAR(wrapAngle(run.frames[3].yaw - (0.3 + (kPi / 2.0) * (1.0 + (3.0 - sector) / sector))),
                0.0, 1e-6);
    EXPECT_DOUBLE_EQ(run.frames[1].path_length, 0.0);
    // The first move (1 m, a turn of 0.3 rad) starts at 11.154 s and takes
    // 2.12 + 1 / 2.32 + 0.3 / 2.35 s; the frame at 12 s is on its way.
    const double move = kOverhead + 1.0 / kSpeed + 0.3 / kYawRate;
    EXPECT_NEAR(run.frames[12].path_length, (12.0 - 4.0 * sector) / move, 1e-9);
    ASSERT_FALSE(run.cycles.empty());
    EXPECT_NEAR(run.cycles[0].sim_time, 4.0 * sector + move, 1e-9);
    EXPECT_NEAR(run.cycles[0].move_length, 1.0, 1e-9);
    EXPECT_EQ(run.stats.stop_reason, "budget_time");
    // A step that would start with no more than the overhead left is not
    // taken, and no frame follows the last step: here 0, 1, ..., 28 s.
    EXPECT_EQ(run.frames.size(), 29u);
    EXPECT_DOUBLE_EQ(run.stats.sim_time, 30.0);
}

// =============================================================================
// Closed loop (FlightLink)
// =============================================================================

namespace {

/// A vehicle that flies exactly on the clock. `renderer` != nullptr: it also
/// measures, noise-free, the range of every pixel, plus `range_offset`.
class ClockLink : public FlightLink {
public:
    ClockLink(const ExecutorConfig& config, const Renderer* renderer = nullptr,
              float range_offset = 0.0f)
        : config_(config), renderer_(renderer), range_offset_(range_offset) {}

    std::vector<FlightRequest> requests;
    int fail_at = -1;  ///< the request that the vehicle refuses

    bool fly(const FlightRequest& r, FlownMotion& flown, std::string* error) override {
        requests.push_back(r);
        if (static_cast<int>(requests.size()) - 1 == fail_at) {
            *error = "refused";
            return false;
        }
        const RobotPose from = makeRobot(r.waypoints.front().x(), r.waypoints.front().y(), r.yaw_from);
        MotionPlan plan;
        if (r.kind == "start") {
            plan.frames.resize(2);
            plan.frames[0].x = plan.frames[1].x = from.x;
            plan.frames[0].y = plan.frames[1].y = from.y;
            plan.frames[0].yaw = plan.frames[1].yaw = from.yaw;
            plan.frames[1].observe = false;
        } else if (r.kind == "turn") {
            plan = planRotation(from, r.turn, config_, kNoTimeLimit, r.start_time);
        } else {
            plan = planMotion(from, r.waypoints, r.yaw_from + r.turn, 1e9, config_, kNoTimeLimit,
                              r.start_time);
        }
        flown.duration = plan.duration;
        flown.length = plan.length;
        flown.turn = plan.turn;
        for (const MotionFrame& f : plan.frames) {
            if (!f.observe) {
                flown.end = makeRobot(f.x, f.y, f.yaw);
                continue;
            }
            if (f.time > r.max_time + 1e-9) {
                continue;  // the mission is over
            }
            FlownFrame frame;
            frame.time = f.time;
            frame.arc = f.arc;
            frame.body_pose = makeBodyPose(f.x, f.y, r.z, f.yaw);
            if (renderer_ != nullptr) {
                RenderOptions options;
                options.noise.enabled = false;
                RenderedFrame rendered;
                renderer_->render(frame.body_pose, options, rendered);
                frame.range = rendered.range_true;
                for (float& range : frame.range) {
                    range += range_offset_;
                }
            }
            flown.frames.push_back(frame);
        }
        return true;
    }

private:
    ExecutorConfig config_;
    const Renderer* renderer_;
    float range_offset_;
};

std::vector<std::vector<Goal>> linkScript() {
    return {{makeGoal(1.0, 0.0, 0.0, "a")}, {makeGoal(-1.0, 0.0, 1.0, "a")},
            {makeGoal(-1.0, 0.0, 2.5, "a")}, {}, {makeGoal(0.5, 0.8, -1.0, "a")}};
}

}  // namespace

TEST(HelixFlightLink, AVehicleOnTheClockGivesTheEpisodeOfTheClock) {
    const TimeFixture fx;
    ExecutorConfig exec = fx.executor(30.0, 4);
    exec.frame_period = 1.0;
    const RobotPose start = makeRobot(0.0, 0.0, 0.3);
    ScriptedPolicy a, b, c;
    a.script = b.script = c.script = linkScript();
    const TimeRun clock = runEpisode(fx, exec, a, start);
    ClockLink link(exec);
    const TimeRun flown = runEpisode(fx, exec, b, start, 1, 2, -1, nullptr, &link);
    const Renderer renderer(fx.room, fx.bvh, fx.config.camera);
    ClockLink sensing(exec, &renderer);
    const TimeRun sensed = runEpisode(fx, exec, c, start, 1, 2, -1, nullptr, &sensing);

    EXPECT_EQ(clock.stats.stop_reason, "budget_time");
    ASSERT_GE(clock.step_lines.size(), 20u);
    EXPECT_EQ(clock.step_lines, flown.step_lines);
    // The measured range is stored as float: the same frames, points and
    // coverage, not the same last digits.
    ASSERT_EQ(clock.frames.size(), sensed.frames.size());
    for (std::size_t i = 0; i < clock.frames.size(); ++i) {
        EXPECT_EQ(clock.frames[i].c_s, sensed.frames[i].c_s) << i;
        EXPECT_NEAR(clock.frames[i].returns, sensed.frames[i].returns, 3) << i;
        EXPECT_NEAR(clock.frames[i].c_m, sensed.frames[i].c_m, 0.01) << i;
    }
    ASSERT_EQ(clock.cycles.size(), flown.cycles.size());
    for (std::size_t i = 0; i < clock.cycles.size(); ++i) {
        EXPECT_NEAR(clock.cycles[i].sim_time, flown.cycles[i].sim_time, 1e-9);
        EXPECT_EQ(clock.cycles[i].type, flown.cycles[i].type);
        if (i + 1 < clock.cycles.size()) {  // the budget cuts the last motion
            EXPECT_NEAR(clock.cycles[i].path_length, flown.cycles[i].path_length, 1e-9);
        }
    }
    EXPECT_EQ(flown.stats.stop_reason, "budget_time");
    EXPECT_DOUBLE_EQ(flown.stats.sim_time, 30.0);
    // The start pose, four turns of the panorama, then the motions.
    ASSERT_GE(link.requests.size(), 8u);
    ASSERT_GE(clock.cycles.size(), 3u);
    EXPECT_EQ(link.requests[0].kind, "start");
    EXPECT_EQ(link.requests[4].kind, "turn");
    EXPECT_NEAR(link.requests[4].turn, kPi / 2.0, 1e-12);
    EXPECT_EQ(link.requests[5].kind, "path");
    EXPECT_NEAR(link.requests[5].model_time, kOverhead + 1.0 / kSpeed + 0.3 / kYawRate, 1e-9);
    EXPECT_NEAR(link.requests[6].start_time, clock.cycles[0].sim_time, 1e-9);
}

TEST(HelixFlightLink, TheMeasuredRangeMakesTheMap) {
    const TimeFixture fx;
    ExecutorConfig exec = fx.executor(20.0, 4);
    exec.frame_period = 1.0;
    const Renderer renderer(fx.room, fx.bvh, fx.config.camera);
    ScriptedPolicy a, b;
    a.script = b.script = linkScript();
    ClockLink exact(exec, &renderer), shifted(exec, &renderer, -0.3f);
    const TimeRun right = runEpisode(fx, exec, a, makeRobot(0.0, 0.0, 0.3), 1, 2, -1, nullptr, &exact);
    const TimeRun wrong = runEpisode(fx, exec, b, makeRobot(0.0, 0.0, 0.3), 1, 2, -1, nullptr, &shifted);
    // The coverage reads the geometry at the flown pose, the map the sensor.
    EXPECT_EQ(right.frames.back().c_s, wrong.frames.back().c_s);
    EXPECT_GT(right.frames.back().c_m, 0.3);
    EXPECT_LT(wrong.frames.back().c_m, 0.5 * right.frames.back().c_m);
}

TEST(HelixFlightLink, AMotionThatCannotBeFlownEndsTheEpisode) {
    const TimeFixture fx;
    ExecutorConfig exec = fx.executor(30.0, 4);
    exec.frame_period = 1.0;
    for (int at : {0, 2, 6}) {
        ScriptedPolicy policy;
        policy.script = linkScript();
        ClockLink link(exec);
        link.fail_at = at;
        const TimeRun run = runEpisode(fx, exec, policy, makeRobot(0.0, 0.0, 0.3), 1, 2, -1, nullptr, &link);
        EXPECT_EQ(run.stats.stop_reason, "flight_failed") << at;
        EXPECT_EQ(static_cast<int>(link.requests.size()), at + 1);
        EXPECT_EQ(run.cycles.size(), at > 5 ? 1u : 0u);
    }
}

TEST(HelixFlightLink, TheFolderCarriesRequestsAndAnswers) {
    namespace fs = std::filesystem;
    const std::string folder = (fs::temp_directory_path() / ("helix_link_" + std::to_string(::getpid()))).string();
    CameraModel camera;
    camera.width = 4;
    camera.height = 2;
    FolderFlightLink link(folder, camera, 1.0, 20.0);
    std::string error;
    ASSERT_TRUE(link.open(&error)) << error;
    JsonValue session;
    ASSERT_TRUE(parseJsonFile(folder + "/session.json", session, &error)) << error;
    EXPECT_DOUBLE_EQ(session.find("width")->number, 4.0);
    EXPECT_NEAR(session.find("fx")->number, camera.fx(), 1e-12);

    std::thread vehicle([&] {
        for (int n = 0; n < 2; ++n) {
            const std::string id = "_000" + std::to_string(n);
            while (!fs::exists(folder + "/motion" + id + ".json")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            if (n == 0) {
                std::ofstream bin(folder + "/flown" + id + ".bin", std::ios::binary);
                for (int i = 0; i < 16; ++i) {
                    const float r = i == 5 ? std::numeric_limits<float>::quiet_NaN() : 0.5f + i;
                    bin.write(reinterpret_cast<const char*>(&r), sizeof(r));
                }
            }
            std::ofstream(folder + "/part") <<
                (n == 0 ? "{\"ok\": true, \"duration\": 3.5, \"length\": 1.25, \"turn\": 0.5, \"end\": [1, 2, 1.2, 0.25], "
                          "\"frames\": [[0.4, 0.1, 1, 2, 1.2, 0, 0, 0, 1], [1.4, 0.9, 1.5, 2, 1.3, 0, 0, 1, 0]]}"
                        : "{\"ok\": false, \"message\": \"wall ahead\"}");
            fs::rename(folder + "/part", folder + "/flown" + id + ".json");
        }
    });
    FlightRequest request;
    request.kind = "path";
    request.waypoints = {{0.0, 0.0}, {1.0, 2.0}};
    request.z = 1.2;
    request.turn = 0.5;
    request.start_time = 7.6;
    request.max_time = kNoTimeLimit;
    FlownMotion flown;
    ASSERT_TRUE(link.fly(request, flown, &error)) << error;
    EXPECT_DOUBLE_EQ(flown.duration, 3.5);
    EXPECT_DOUBLE_EQ(flown.length, 1.25);
    EXPECT_DOUBLE_EQ(flown.end.yaw, 0.25);
    ASSERT_EQ(flown.frames.size(), 2u);
    EXPECT_NEAR(flown.frames[1].body_pose.translation().z(), 1.3, 1e-12);
    EXPECT_NEAR(flown.frames[1].body_pose.linear()(0, 0), -1.0, 1e-12);  // half a turn
    EXPECT_FLOAT_EQ(flown.frames[1].range[0], 8.5f);
    EXPECT_TRUE(std::isnan(flown.frames[0].range[5]));
    JsonValue sent;
    ASSERT_TRUE(parseJsonFile(folder + "/motion_0000.json", sent, &error)) << error;
    EXPECT_EQ(sent.find("kind")->string, "path");
    EXPECT_TRUE(sent.find("max_time")->isNull());
    EXPECT_DOUBLE_EQ(sent.find("start_time")->number, 7.6);
    EXPECT_FALSE(link.fly(request, flown, &error));
    EXPECT_EQ(error, "wall ahead");
    vehicle.join();
    fs::remove_all(folder);
}

TEST(HelixTimeFrames, PeriodZeroKeepsTheFramesAlongThePath) {
    ExecutorConfig c = timedConfig();
    c.frame_period = 0.0;
    RobotPose from;
    const std::vector<Eigen::Vector2d> path = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.2, 0.0)};
    const MotionPlan m =
        planMotion(from, path, 0.0, std::numeric_limits<double>::infinity(), c, kNoTimeLimit, 7.3);
    ASSERT_EQ(m.frames.size(), 3u);  // 0.5 m, 1.0 m and the goal
    for (const MotionFrame& f : m.frames) {
        EXPECT_TRUE(f.observe);
    }
    EXPECT_DOUBLE_EQ(m.frames[0].x, 0.5);
    EXPECT_DOUBLE_EQ(ExecutorConfig().frame_period, 0.0);
    EXPECT_DOUBLE_EQ(defaultSimConfig().frame_period_s, 0.0);
}

// =============================================================================
// The update box of the free-space layer (PlannerLayers::update_box)
// =============================================================================

namespace {

/// nearest_frontier that, at every plan, checks the update box against the
/// voxels the free-space layer changed since its previous plan.
class UpdateBoxProbe : public Policy {
public:
    explicit UpdateBoxProbe(std::unique_ptr<Policy> inner) : inner_(std::move(inner)) {}

    std::vector<Goal> plan(const PolicyInput& input) override {
        const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
        EXPECT_TRUE(layers != nullptr && layers->occupancy != nullptr);
        if (layers != nullptr && layers->occupancy != nullptr) {
            const hesfm::HelixOccupancy& occ = *layers->occupancy;
            const double half = 0.5 * occ.resolution() + 1e-9;
            int changed = 0;
            for (const auto& voxel : occ.voxels()) {
                const auto before = previous_.find(voxel.first);
                if (before != previous_.end() && before->second == voxel.second) {
                    continue;
                }
                ++changed;
                // The voxel [k r, (k + 1) r) meets the box.
                const Eigen::Vector3d c = occ.centerOf(voxel.first);
                const bool inside = layers->update_box_valid &&
                                    (c.array() >= layers->update_box_min.array() - half).all() &&
                                    (c.array() <= layers->update_box_max.array() + half).all();
                outside_ += inside ? 0 : 1;
            }
            changed_total_ += changed;
            boxes_ += layers->update_box_valid ? 1 : 0;
            previous_ = occ.voxels();
        }
        ++plans_;
        return inner_->plan(input);
    }
    std::string name() const override { return "update_box_probe"; }
    void onCycle(const CycleFeedback& feedback) override { inner_->onCycle(feedback); }

    int plans_ = 0;
    int boxes_ = 0;
    long long changed_total_ = 0;
    long long outside_ = 0;

private:
    std::unique_ptr<Policy> inner_;
    hesfm::HelixOccupancy::VoxelMap previous_;
};

}  // namespace

// Every voxel the free-space layer changed between two plans lies in the box
// of PlannerLayers at the second plan (the frames since the first), and the
// box is reset at every plan.
TEST(HelixTimeLayers, UpdateBoxHoldsEveryVoxelChangedSinceThePreviousPlan) {
    const TimeFixture fx;
    LayersConfig layers_config;
    std::string error;
    ASSERT_TRUE(layersConfigFrom(fx.config, layers_config, &error)) << error;
    UpdateBoxProbe probe(makeBaseline("nearest_frontier", fx.config, {}));
    SimLayers layers(layers_config, 31, &fx.room);
    const TimeRun run = runEpisode(fx, fx.executor(40.0, 4), probe,
                                   makeRobot(-0.8, 0.2, 0.3), 1, 2, 0, &layers);
    ASSERT_GE(probe.plans_, 3);
    EXPECT_EQ(probe.boxes_, probe.plans_);  // frames came in before every plan
    EXPECT_GT(probe.changed_total_, 1000);
    EXPECT_EQ(probe.outside_, 0);
    // The frames of the last motion came after the last plan; once they are
    // taken, a step without a frame has no box.
    PolicyInput input;
    EXPECT_TRUE(static_cast<const PlannerLayers*>(layers.beforePlan(input))->update_box_valid);
    EXPECT_FALSE(static_cast<const PlannerLayers*>(layers.beforePlan(input))->update_box_valid);
}

// The box is exactly the bounding box of the sensor origins and the ray
// endpoints, a hit beyond the carve range and a max-range ray cut at that
// range, rays that are not finite skipped (tight, not only conservative).
TEST(HelixTimeLayers, UpdateBoxIsTheBoxOfOriginsAndRangeCutEndpoints) {
    LayersConfig config;
    config.free_space_max_range = 2.0;
    config.carve_no_return = false;
    config.carve_max_range = true;
    SimLayers layers(config, 31);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    FrameObservation o;
    o.origin = Eigen::Vector3d(0.5, -0.25, 1.2);
    o.range_max = 4.5;
    o.returns = {Eigen::Vector3f(1.5f, -0.25f, 1.0f),     // inside the range
                 Eigen::Vector3f(4.5f, -0.25f, 1.2f),     // 4 m: cut at 2 m
                 Eigen::Vector3f(static_cast<float>(nan), 0.f, 0.f)};
    o.free_directions = {Eigen::Vector3f(0.f, 0.6f, 0.8f), Eigen::Vector3f(0.f, -1.f, 0.f)};
    o.beyond_range_directions = {Eigen::Vector3f(0.f, 0.6f, 0.8f)};  // carved to 2 m
    o.beyond_range_known = true;
    layers.onFrame(o);
    PolicyInput input;
    const PlannerLayers* box = static_cast<const PlannerLayers*>(layers.beforePlan(input));
    ASSERT_TRUE(box->update_box_valid);
    EXPECT_NEAR((box->update_box_min - Eigen::Vector3d(0.5, -0.25, 1.0)).norm(), 0.0, 1e-6);
    EXPECT_NEAR((box->update_box_max - Eigen::Vector3d(2.5, 0.95, 2.8)).norm(), 0.0, 1e-6);
    EXPECT_EQ(layers.stats().rays_beyond_range, 1);
    // A second frame grows the box; a plan resets it.
    o.origin = Eigen::Vector3d(-1.0, 0.0, 1.2);
    o.returns = {Eigen::Vector3f(-1.5f, 0.0f, 1.2f)};
    o.beyond_range_directions.clear();
    layers.onFrame(o);
    layers.onFrame(o);
    box = static_cast<const PlannerLayers*>(layers.beforePlan(input));
    ASSERT_TRUE(box->update_box_valid);
    EXPECT_NEAR((box->update_box_min - Eigen::Vector3d(-1.5, 0.0, 1.2)).norm(), 0.0, 1e-6);
    EXPECT_NEAR((box->update_box_max - Eigen::Vector3d(-1.0, 0.0, 1.2)).norm(), 0.0, 1e-6);
    EXPECT_FALSE(static_cast<const PlannerLayers*>(layers.beforePlan(input))->update_box_valid);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
