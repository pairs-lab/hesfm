/**
 * @file test_helix_usable.cpp
 * @brief Unit tests of the usable map and of the planner that ranks motions
 *        by usable map per second.
 */

#include "hesfm/helix_usable_map.h"
#include "hesfm/helix_loop_schedule.h"
#include "hesfm/helix_usable_planner.h"

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <random>
#include <vector>

using namespace hesfm;

namespace {

Eigen::Matrix2d planar(double large, double small, double angle) {
    const Eigen::Rotation2Dd r(angle);
    return r.toRotationMatrix() * Eigen::Vector2d(large * large, small * small).asDiagonal() *
           r.toRotationMatrix().transpose();
}

/// Surfels of a wall from a to b (planar body frame of `pose`), facing the pose.
void addWall(const HelixPlanarPose& pose, const Eigen::Vector2d& a, const Eigen::Vector2d& b,
             HelixSurfelList& out) {
    const HelixPlanarPose inverse = pose.inverse();
    const Eigen::Vector2d along = (b - a).normalized();
    Eigen::Vector2d n(-along.y(), along.x());
    if (n.dot(Eigen::Vector2d(pose.x, pose.y) - a) < 0.0) {
        n = -n;
    }
    const double c = std::cos(-pose.yaw);
    const double s = std::sin(-pose.yaw);
    for (double z = 0.05; z < 2.0; z += 0.1) {
        for (double u = 0.05; u < (b - a).norm(); u += 0.1) {
            const Eigen::Vector2d p = a + u * along;
            HelixSurfel surfel;
            surfel.position = inverse.apply(Eigen::Vector3d(p.x(), p.y(), z)).cast<float>();
            surfel.normal = Eigen::Vector3f(static_cast<float>(c * n.x() - s * n.y()),
                                            static_cast<float>(s * n.x() + c * n.y()), 0.0F);
            surfel.sigma = 0.02F;
            out.push_back(surfel);
        }
    }
}

double trueError(const std::vector<Eigen::Matrix3d>& a, const Eigen::MatrixXd& b) {
    double worst = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        worst = std::max(worst, (a[k] - b.block<3, 3>(3 * static_cast<long>(k), 3 * static_cast<long>(k)))
                                    .cwiseAbs().maxCoeff());
    }
    return worst;
}

}  // namespace

TEST(Tolerance, ClosedFormMonteCarloAndTable) {
    // Isotropic: 1 - exp(-eps^2 / 2 sigma^2).
    for (const double sigma : {0.01, 0.05, 0.1, 0.4, 2.0}) {
        EXPECT_NEAR(helixWithinTolerance(planar(sigma, sigma, 0.3), 0.1),
                    1.0 - std::exp(-0.5 * 0.01 / (sigma * sigma)), 2e-4) << sigma;
    }
    // One axis only: erf.
    EXPECT_NEAR(helixWithinTolerance(planar(0.1, 0.0, 1.0), 0.1), std::erf(1.0 / std::sqrt(2.0)), 1e-3);
    EXPECT_NEAR(helixWithinTolerance(Eigen::Matrix2d::Zero(), 0.1), 1.0, 1e-12);
    // Anisotropic: Monte Carlo.
    std::mt19937 rng(7);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (const auto& s : {std::make_pair(0.12, 0.03), std::make_pair(0.3, 0.06)}) {
        int inside = 0;
        const int n = 400000;
        for (int i = 0; i < n; ++i) {
            inside += std::hypot(s.first * normal(rng), s.second * normal(rng)) <= 0.1 ? 1 : 0;
        }
        EXPECT_NEAR(helixWithinTolerance(planar(s.first, s.second, 0.7), 0.1),
                    static_cast<double>(inside) / n, 0.004);
    }
    // The table.
    const HelixToleranceTable table(0.1);
    std::uniform_real_distribution<double> u(std::log(0.002), std::log(3.0));
    double worst = 0.0;
    for (int i = 0; i < 20000; ++i) {
        const Eigen::Matrix2d c = planar(std::exp(u(rng)), std::exp(u(rng)), 1.3);
        worst = std::max(worst, std::fabs(table(c) - helixWithinTolerance(c, 0.1)));
    }
    EXPECT_LT(worst, 0.003);
}

TEST(SurfaceGrid, WeightsSumToTheSurface) {
    HelixSurfaceGrid grid;
    int added = 0;
    for (int k = 0; k < 5; ++k) {
        const HelixPlanarPose pose(0.5 * k, 1.0, 0.1 * k);
        HelixSurfelList surfels;
        addWall(pose, Eigen::Vector2d(0.4 * k, 3.0), Eigen::Vector2d(0.4 * k + 2.0, 3.0), surfels);
        added += grid.addKeyframe(pose, k, surfels);
    }
    double sum = 0.0;
    for (int k = 0; k < grid.size(); ++k) {
        sum += grid.weight(k);
        EXPECT_NEAR(grid.centre(k).y(), 3.0, 0.02);
    }
    EXPECT_EQ(static_cast<int>(grid.units()), added);
    EXPECT_NEAR(sum, added, 1e-6);
    // The first keyframe shares its right part, so its centre moves left.
    EXPECT_LT(grid.centre(0).x(), 1.0);
}

TEST(SurfaceGrid, AViewShowsWhatItsKeyframeSawAndNothingBehindAWall) {
    // Two rooms with a common wall at x = 4; keyframe 0 in the left room,
    // keyframe 1 in the right one.
    HelixSurfaceGrid grid;
    const HelixPlanarPose left(1.5, 1.5, 0.0);
    const HelixPlanarPose right(6.5, 1.5, M_PI);
    HelixSurfelList a, b;
    addWall(left, Eigen::Vector2d(4.0, 0.0), Eigen::Vector2d(4.0, 3.0), a);
    addWall(left, Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(4.0, 0.0), a);
    addWall(left, Eigen::Vector2d(1.0, 3.0), Eigen::Vector2d(4.0, 3.0), a);
    addWall(right, Eigen::Vector2d(4.0, 0.0), Eigen::Vector2d(4.0, 3.0), b);
    addWall(right, Eigen::Vector2d(4.0, 0.0), Eigen::Vector2d(7.0, 0.0), b);
    addWall(right, Eigen::Vector2d(4.0, 3.0), Eigen::Vector2d(7.0, 3.0), b);
    grid.addKeyframe(left, 0.0, a);
    grid.addKeyframe(right, 10.0, b);

    HelixPredictedView view;
    grid.predictView(left, 1.2, 100.0, 0.3, view);
    ASSERT_EQ(view.overlaps.size(), 1U);
    EXPECT_EQ(view.overlaps[0].keyframe, 0);
    EXPECT_GT(view.overlaps[0].share, 0.95);
    grid.predictView(right, 1.2, 100.0, 0.3, view);
    ASSERT_EQ(view.overlaps.size(), 1U);
    EXPECT_EQ(view.overlaps[0].keyframe, 1);
    // Too recent for a loop.
    grid.predictView(right, 1.2, 5.0, 0.3, view);
    EXPECT_TRUE(view.overlaps.empty());

    // Three walls fix all three coordinates; the wall ahead alone does not
    // see the motion along itself.
    grid.predictView(left, 1.2, 100.0, 0.3, view);
    const Eigen::Matrix3d h = grid.normalMatrix(view, 0);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(h);
    EXPECT_GT(eig.eigenvalues()(0), 1e3);
}

TEST(AccuracyModel, PredictionEqualsTheGraphAfterTheLoopsExist) {
    std::mt19937 rng(3);
    std::normal_distribution<double> normal(0.0, 1.0);
    HelixPoseGraph graph;
    std::vector<HelixPlanarPose> poses;
    HelixPlanarPose at;
    graph.addPose(at);
    poses.push_back(at);
    const auto odometry = [&](double length) {
        return Eigen::Matrix3d(Eigen::Vector3d(4e-4 * length, 2e-4 * length, 5e-5 * length).asDiagonal());
    };
    const auto step = [&]() {
        return HelixPlanarPose(0.8 + 0.1 * normal(rng), 0.1 * normal(rng), 0.3 * normal(rng));
    };
    const auto add = [&](const HelixPlanarPose& z) {
        at = at.compose(z);
        graph.addPose(at);
        HelixPoseFactor f;
        f.from = graph.size() - 2;
        f.to = graph.size() - 1;
        f.measurement = z;
        f.information = odometry(std::hypot(z.x, z.y)).inverse();
        graph.addFactor(f);
        poses.push_back(at);
    };
    for (int i = 0; i < 25; ++i) {
        add(step());
    }
    HelixAccuracyModel model;
    ASSERT_TRUE(model.update(graph));

    // A point relative to an older pose: the covariance of the relative pose,
    // through the lever arm of the point.
    for (const int from : {0, 4, 20}) {
        const int to = 24;
        const Eigen::Vector2d point(poses[24].x + 1.5, poses[24].y - 0.7);
        Eigen::Matrix3d relative;
        ASSERT_TRUE(graph.relativeCovariance(from, to, relative));
        const HelixPlanarPose& a = poses[static_cast<std::size_t>(from)];
        const Eigen::Vector3d q = a.inverse().apply(Eigen::Vector3d(point.x(), point.y(), 0.0));
        const HelixPlanarPose t = a.between(poses[24]);
        Eigen::Matrix<double, 2, 3> lever;
        lever << 1.0, 0.0, -(q.y() - t.y), 0.0, 1.0, q.x() - t.x;
        const Eigen::Matrix2d expected = lever * relative * lever.transpose();
        EXPECT_LT((model.relativePointCovariance(from, to, point) - expected).norm(), 1e-9 * expected.norm() + 1e-12);
        EXPECT_LT((model.relativeCovariance(from, to) - relative).norm(), 1e-9 * relative.norm() + 1e-12);
    }

    // Four more frames; loops at frames 1 and 3, one of them without
    // information along one axis.
    std::vector<HelixPlanarPose> frames;
    std::vector<Eigen::Matrix3d> steps;
    HelixPlanarPose p = at;
    std::vector<HelixPlanarPose> z;
    for (int f = 0; f < 4; ++f) {
        z.push_back(step());
        p = p.compose(z.back());
        frames.push_back(p);
        steps.push_back(odometry(std::hypot(z.back().x, z.back().y)));
    }
    std::vector<HelixPredictedLoop> loops(3);
    loops[0].frame = 1;
    loops[0].keyframe = 2;
    loops[0].information = Eigen::Vector3d(8e3, 0.0, 5e4).asDiagonal();
    loops[1].frame = 1;
    loops[1].keyframe = 9;
    loops[1].information = Eigen::Vector3d(3e3, 4e3, 2e4).asDiagonal();
    loops[2].frame = 3;
    loops[2].keyframe = 0;
    loops[2].information = Eigen::Vector3d(5e3, 6e3, 9e4).asDiagonal();
    HelixAccuracyModel::Prediction out;
    model.predict(frames, steps, loops, out);
    EXPECT_EQ(out.loops, 3);

    for (int f = 0; f < 4; ++f) {
        add(z[static_cast<std::size_t>(f)]);
    }
    const int first = 26;
    for (const HelixPredictedLoop& l : loops) {
        HelixPoseFactor f;
        f.from = l.keyframe;
        f.to = first + l.frame;
        f.measurement = graph.pose(f.from).between(graph.pose(f.to));
        f.information = l.information;
        graph.addFactor(f);
    }
    Eigen::MatrixXd truth;
    ASSERT_TRUE(graph.covariance(truth));
    EXPECT_LT(trueError(out.marginals, truth), 1e-9);
    EXPECT_LT((out.head - truth.bottomRightCorner<3, 3>()).cwiseAbs().maxCoeff(), 1e-9);

    // Outside the gate nothing changes.
    model.setGate(1e-4, 1e-4);
    model.predict(frames, steps, loops, out);
    EXPECT_EQ(out.loops, 0);
    for (int k = 0; k < model.size(); ++k) {
        EXPECT_LT((out.marginals[static_cast<std::size_t>(k)] - model.marginal(k)).norm(), 1e-15);
    }
}

namespace {

/// Free space of a corridor along x with a side arm, at the height of z.
HelixOccupancy corridor(double length, double z) {
    HelixOccupancy map;
    for (double y = -0.75; y < 0.76; y += 0.1) {
        map.integrateRay(Eigen::Vector3d(0.05, y, z), Eigen::Vector3d(length - 0.05, y, z), false);
    }
    return map;
}

}  // namespace

TEST(FreePaths, GoAroundAWall) {
    // A U: two corridors along x, joined at x = 9 .. 10.
    const double z = 1.25;
    HelixOccupancy map;
    for (double y = 0.05; y < 1.5; y += 0.1) {
        map.integrateRay(Eigen::Vector3d(0.05, y, z), Eigen::Vector3d(9.95, y, z), false);
        map.integrateRay(Eigen::Vector3d(0.05, y + 3.0, z), Eigen::Vector3d(9.95, y + 3.0, z), false);
    }
    for (double x = 8.55; x < 10.0; x += 0.1) {
        map.integrateRay(Eigen::Vector3d(x, 0.05, z), Eigen::Vector3d(x, 4.45, z), false);
    }
    HelixFreePaths paths;
    const Eigen::Vector2d from(1.0, 0.7);
    paths.build(map, from, z, 0.2);
    const Eigen::Vector2d to(1.0, 3.7);
    EXPECT_NEAR(paths.distance(Eigen::Vector2d(6.0, 0.7)), 5.0, 0.15);
    const double around = paths.distance(to);
    EXPECT_GT(around, 17.0);
    EXPECT_LT(around, 20.5);
    const std::vector<Eigen::Vector2d> path = paths.path(to);
    ASSERT_GE(path.size(), 3U);
    EXPECT_LT((path.front() - from).norm(), 1e-9);
    EXPECT_LT((path.back() - to).norm(), 1e-9);
    double length = 0.0;
    for (std::size_t i = 1; i < path.size(); ++i) {
        length += (path[i] - path[i - 1]).norm();
        for (double u = 0.0; u <= 1.0; u += 0.02) {
            const Eigen::Vector2d p = path[i - 1] + u * (path[i] - path[i - 1]);
            EXPECT_TRUE(map.isFree(Eigen::Vector3d(p.x(), p.y(), z)));
        }
    }
    EXPECT_LE(length, around + 0.1);
    EXPECT_FALSE(std::isfinite(paths.distance(Eigen::Vector2d(1.0, 9.0))));
}

TEST(LoopSchedule, LeastLossOfAllSchedules) {
    // Every subset of the grid times as loops, against the dynamic program.
    HelixLoopSchedule::Input in;
    in.time_left = 60.0;
    in.rate = 3.0;
    in.loop_time = 5.0;
    in.known = 40.0;
    in.share = 0.95;
    in.loop_share = 0.9;
    in.step = 5.0;
    for (int i = 0; i < 12; ++i) {
        in.fresh.push_back(0.95 * std::exp(-0.03 * (i + 0.5) * in.step));
    }
    std::vector<double> sure = in.fresh;
    for (double& a : sure) {
        a *= 0.8;
    }
    for (const double decline : {0.0, 1.0}) {
        in.decline = decline;
        HelixLoopSchedule schedule;
        schedule.set(in);
        EXPECT_NEAR(schedule.surfaceLeft(60.0), in.rate * 60.0 * (1.0 - 0.5 * decline), 1e-9);
        double best = 1e18;
        double first = 0.0;
        for (int loops = 0; loops < (1 << 12); ++loops) {
            double lost = 7.0;
            double level = in.share;
            double total = 0.0;
            double since_first = 60.0;
            int since = 0;
            bool fresh = false;
            for (int k = 0; k < 12;) {
                const double left = 60.0 - k * in.step;
                if ((loops >> k) & 1) {
                    total += lost * in.loop_time + in.loop_share * in.loop_time * schedule.surfaceLeft(left);
                    lost = 0.0;  // against loop_share; the rest is added below
                    if (level > in.loop_share) {
                        for (double u = 0.005; u < left - in.loop_time; u += 0.01) {
                            total += (level - in.loop_share) * 0.01 *
                                     (in.known + schedule.surfaceLeft(60.0) - schedule.surfaceLeft(u));
                        }
                        level = in.loop_share;
                    }
                    since = 0;
                    since_first = std::min(since_first, k * in.step);
                    fresh = true;
                    if (++k == 12) {
                        break;  // the loop took the last step
                    }
                    // One step of flight before the next loop can start.
                    if ((loops >> k) & 1) {
                        total = 1e18;
                        break;
                    }
                }
                const double now = 60.0 - k * in.step;
                const double a = (fresh ? in.fresh : sure)[static_cast<std::size_t>(since)];
                const double gone = (schedule.surfaceLeft(now) - schedule.surfaceLeft(now - in.step)) *
                                    std::max(level - a, 0.0);
                total += in.step * (lost + 0.5 * gone);
                lost += gone;
                ++since;
                ++k;
            }
            if (total < best) {
                best = total;
                first = since_first;
            }
        }
        double when = -1.0;
        EXPECT_NEAR(schedule.loss(7.0, sure, 60.0, &when), best, 1e-6 * best);
        EXPECT_NEAR(when, first, 1e-9);
    }
}

TEST(LoopSchedule, SquareRootLaw) {
    const auto spacing = [](double time_left, double loop_time, double lost_share) {
        HelixLoopSchedule::Input in;
        in.time_left = time_left;
        in.rate = 1.0;
        in.decline = 0.0;
        in.loop_time = loop_time;
        in.share = in.loop_share = 0.9;
        in.step = 2.0;
        in.fresh = {0.9 - lost_share};
        HelixLoopSchedule schedule;
        schedule.set(in);
        double when = 0.0;
        const double loss = schedule.loss(0.0, in.fresh, time_left, &when);
        EXPECT_NEAR(loss, 2.0 / 3.0 * std::sqrt(2.0 * 0.9 * loop_time * lost_share) * std::pow(time_left, 1.5),
                    0.1 * loss);
        return when;
    };
    for (const double loop_time : {2.0, 8.0}) {
        for (const double q : {0.2, 0.8}) {
            const double law = std::sqrt(2.0 * 0.9 * loop_time * 2000.0 / q);
            EXPECT_NEAR(spacing(2000.0, loop_time, q), law, 0.1 * law) << loop_time << " " << q;
        }
    }
    // Nothing is lost: no loop.
    HelixLoopSchedule::Input in;
    in.time_left = 100.0;
    in.rate = 1.0;
    in.loop_time = 5.0;
    in.fresh = {1.0};
    HelixLoopSchedule schedule;
    schedule.set(in);
    double when = 0.0;
    EXPECT_NEAR(schedule.loss(0.0, in.fresh, 80.0, &when), 0.0, 1e-12);
    EXPECT_NEAR(when, 80.0, 1e-9);
}

TEST(UsablePlanner, FramesOfAMotion) {
    HelixUsablePlannerConfig config;
    const HelixUsablePlanner planner(config);
    const std::vector<Eigen::Vector2d> path = {{0.0, 0.0}, {3.0, 0.0}, {3.0, 4.0}};
    const std::vector<HelixPlanarPose> frames = planner.motionFrames(path, 0.0, 1.0);
    const double time = planner.motionTime(7.0, 1.0);
    EXPECT_NEAR(time, 2.12 + 7.0 / 2.32 + 1.0 / 2.35, 1e-9);
    ASSERT_EQ(frames.size(), 6U);  // 1 .. 5 s, and the end after 5.56 s
    EXPECT_NEAR(frames[0].x, 7.0 / time, 1e-9);
    EXPECT_NEAR(frames[0].yaw, 1.0 / time, 1e-9);
    EXPECT_NEAR(frames[2].x, 3.0, 1e-9);
    EXPECT_NEAR(frames[2].y, 21.0 / time - 3.0, 1e-9);
    EXPECT_NEAR(frames[5].y, 4.0, 1e-9);
    EXPECT_NEAR(frames[5].yaw, 1.0, 1e-9);
    // A turn on the spot.
    const std::vector<HelixPlanarPose> turn = planner.motionFrames({{1.0, 2.0}}, 3.0, -3.0);
    ASSERT_EQ(turn.size(), 3U);  // 1 and 2 s, and the end after 2.24 s
    EXPECT_NEAR(turn[2].yaw, -3.0, 1e-9);
    EXPECT_NEAR(turn[2].x, 1.0, 1e-9);
}

TEST(UsablePlanner, TheToleranceDecidesBetweenExploringAndRevisiting) {
    // The robot flew 20 m down a corridor whose start has a rich view, with
    // large drift, and has a small gain ahead.
    const double z = 1.25;
    const double length = 24.0;
    const HelixOccupancy map = corridor(length, z);
    HelixLocalizerConfig rules;
    rules.sequential = false;
    rules.max_prior_xy = 5.0;
    HelixLocalizer backend(rules);
    std::vector<HelixPlanarPose> poses;
    std::vector<HelixSurfelList> seen;
    for (int k = 0; k <= 20; ++k) {
        // At the start the robot looks back at the end wall, then along +x.
        const HelixPlanarPose pose(2.0 + k, 0.0, k == 0 ? M_PI : 0.0);
        HelixSurfelList surfels;
        if (k == 0) {
            addWall(pose, Eigen::Vector2d(0.0, -0.8), Eigen::Vector2d(0.0, 0.8), surfels);
            addWall(pose, Eigen::Vector2d(0.0, -0.8), Eigen::Vector2d(1.5, -0.8), surfels);
            addWall(pose, Eigen::Vector2d(0.0, 0.8), Eigen::Vector2d(1.5, 0.8), surfels);
        } else {
            addWall(pose, Eigen::Vector2d(pose.x + 1.0, -0.8), Eigen::Vector2d(pose.x + 3.0, -0.8), surfels);
            addWall(pose, Eigen::Vector2d(pose.x + 1.0, 0.8), Eigen::Vector2d(pose.x + 3.0, 0.8), surfels);
        }
        poses.push_back(pose);
        seen.push_back(surfels);
        backend.addKeyframe(k == 0 ? pose : poses[static_cast<std::size_t>(k - 1)].between(pose),
                            Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), k, surfels, pose);
    }
    std::vector<HelixMotionGoal> views;
    for (double x = 1.0; x < length; x += 1.0) {
        for (int h = 0; h < 8; ++h) {
            views.emplace_back();
            views.back().pose = HelixPlanarPose(x, 0.0, helixWrapAngle(h * M_PI / 4.0));
        }
    }
    HelixMotionGoal ahead;
    ahead.pose = HelixPlanarPose(23.0, 0.0, 0.0);
    ahead.gain = 0.05;
    ahead.source = 0;

    const auto choose = [&](HelixGoalRule rule, double tolerance, HelixUsablePlannerStats& stats,
                            double time_left = 0.0) {
        HelixUsablePlannerConfig config;
        config.rule = rule;
        config.tolerance = tolerance;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
        }
        const std::vector<HelixMotionGoal> ranked =
            planner.rank(backend, map, poses.back(), z, {ahead}, views, &stats, time_left);
        EXPECT_FALSE(ranked.empty());
        for (std::size_t i = 1; i < ranked.size(); ++i) {
            EXPECT_GE(ranked[i - 1].score, ranked[i].score);
        }
        return ranked.front();
    };
    HelixUsablePlannerStats tight, loose, passive;
    const HelixMotionGoal a = choose(HelixGoalRule::USABLE, 0.1, tight);
    const HelixMotionGoal b = choose(HelixGoalRule::USABLE, 3.0, loose);
    const HelixMotionGoal c = choose(HelixGoalRule::PASSIVE, 0.1, passive);
    EXPECT_LT(a.source, 0);  // back to the start
    EXPECT_GT(a.loops, 0);
    EXPECT_GT(a.value_old, 0.0);
    EXPECT_LT(a.pose.x, 6.0);
    EXPECT_EQ(b.source, 0);  // on to the new surface
    EXPECT_EQ(c.source, 0);
    EXPECT_LT(tight.usable_share, 0.8);
    EXPECT_GT(loose.usable_share, 0.99);
    // With 200 s left the way back to the start pays, with 10 s left it does not.
    HelixUsablePlannerStats soon, late;
    const HelixMotionGoal d = choose(HelixGoalRule::USABLE, 0.1, soon, 10.0);
    const HelixMotionGoal e = choose(HelixGoalRule::USABLE, 0.1, late, 200.0);
    EXPECT_GT(d.pose.x, 15.0);
    EXPECT_LT(e.source, 0);
    EXPECT_LT(e.pose.x, 6.0);
    EXPECT_GT(late.loop_time, 10.0);  // there and back
    EXPECT_GT(late.loop_share, late.usable_share);
    EXPECT_LT(late.loop_due, 10.0);
    EXPECT_GT(late.loop_spacing, late.loop_time);
    // Without drift the explorer's own order remains.
    {
        HelixLocalizer exact(rules);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            exact.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]),
                              Eigen::Vector3d(1e-10, 1e-10, 1e-12).asDiagonal(), static_cast<double>(k), seen[k],
                              poses[k]);
        }
        std::vector<HelixMotionGoal> goals;
        for (const auto& [x, gain] : {std::pair<double, double>{23.0, 0.2}, {12.0, 0.5}, {8.0, 0.9}, {21.0, 0.1}}) {
            goals.push_back(ahead);
            goals.back().pose.x = x;
            goals.back().gain = gain;
            goals.back().source = static_cast<int>(goals.size()) - 1;
        }
        std::vector<int> order[2];
        for (const HelixGoalRule rule : {HelixGoalRule::PASSIVE, HelixGoalRule::USABLE}) {
            HelixUsablePlannerConfig config;
            config.rule = rule;
            config.q_xy = 1e-10;
            config.q_psi = 1e-12;
            HelixUsablePlanner planner(config);
            for (std::size_t k = 0; k < poses.size(); ++k) {
                planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
            }
            for (const HelixMotionGoal& g : planner.rank(exact, map, poses.back(), z, goals, views, nullptr, 100.0)) {
                if (g.source >= 0) {
                    order[rule == HelixGoalRule::USABLE ? 1 : 0].push_back(g.source);
                }
            }
        }
        EXPECT_EQ(order[0].size(), 4U);
        EXPECT_EQ(order[0].front(), order[1].front());
    }
    // A promise that was not kept makes the same places less likely, and one
    // place out of several is enough.
    {
        HelixUsablePlannerConfig config;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        config.refine = 1000;  // keep every revisit in the list
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
        }
        const HelixMotionGoal first = planner.rank(backend, map, poses.back(), z, {ahead}, views).front();
        ASSERT_LT(first.source, 0);
        ASSERT_GT(first.places, 0);
        EXPECT_GE(first.loops, first.places);
        EXPECT_DOUBLE_EQ(first.success, 1.0);
        planner.noteFlown(first);  // but the back end got no loop
        const double all = 4.0 / (first.places + 4.0);
        const double expected = 1.0 - std::pow(1.0 - 0.5 * all, first.places);
        bool again = false;
        for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, {ahead}, views)) {
            if (g.source < 0 && g.pose.x == first.pose.x && g.pose.yaw == first.pose.yaw) {
                again = true;
                EXPECT_EQ(g.places, first.places);
                EXPECT_NEAR(g.success, expected, 1e-9);
                EXPECT_NEAR(g.value_old, expected * first.value_old, 1e-6 * first.value_old);
            }
        }
        EXPECT_TRUE(again);
    }
    // With an interval the best revisit is due once per interval, even when new
    // surface is worth more, and in between the explorer chooses alone.
    HelixMotionGoal much = ahead;
    much.gain = 50.0;
    for (const double interval : {0.0, 22.0, 21.0}) {
        HelixUsablePlannerConfig config;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        config.schedule = false;
        config.interval = interval;
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
        }
        const HelixMotionGoal g = planner.rank(backend, map, poses.back(), z, {much}, views).front();
        EXPECT_EQ(g.source < 0, interval == 21.0);  // 21 keyframes, one per second
        if (g.source < 0) {
            EXPECT_GT(g.loops, 0);
            planner.noteFlown(g);
            EXPECT_EQ(planner.rank(backend, map, poses.back(), z, {much}, views).front().source, 0);
        }
    }
    // A predicted loop has the errors of the submap, as in the back end.
    {
        HelixLocalizerConfig sharp = rules;
        sharp.submap_error = false;
        HelixLocalizer without(sharp);
        HelixUsablePlanner planner;
        for (std::size_t k = 0; k < poses.size(); ++k) {
            without.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]),
                                Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), static_cast<double>(k), seen[k],
                                poses[k]);
            planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
        }
        const HelixPlanarPose again(9.0, 0.0, 0.0);
        const std::vector<HelixPredictedLoop> on = planner.expectedLoops(backend, again, z, 40.0);
        const std::vector<HelixPredictedLoop> off = planner.expectedLoops(without, again, z, 40.0);
        ASSERT_FALSE(on.empty());
        ASSERT_EQ(on.size(), off.size());
        for (std::size_t l = 0; l < on.size(); ++l) {
            ASSERT_EQ(on[l].keyframe, off[l].keyframe);
            Eigen::Matrix3d inside = Eigen::Matrix3d::Zero();
            int members = 0;
            for (int k = 0; k < backend.size(); ++k) {
                if (std::abs(k - on[l].keyframe) <= rules.submap_keyframes &&
                    std::abs(k - on[l].keyframe) <= rules.submap_path) {  // one metre per keyframe
                    Eigen::Matrix3d c;
                    ASSERT_TRUE(backend.graph().relativeCovariance(on[l].keyframe, k, c));
                    inside += c;
                    ++members;
                }
            }
            const Eigen::Matrix3d expected = helixAddCovariance(off[l].information, inside / members);
            EXPECT_LT((on[l].information - expected).norm(), 1e-6 * expected.norm());
            EXPECT_LT(on[l].information.trace(), 0.9 * off[l].information.trace());
        }
    }
    // The baselines on the same motions.
    HelixUsablePlannerStats other;
    EXPECT_LT(choose(HelixGoalRule::THRESHOLD, 0.1, other).source, 0);  // 0.2 m > 0.15 m
    // A revisit costs its detour: little when the next goal of the explorer
    // lies on the other side of the old place, the way there and back when
    // the goal lies ahead.
    {
        HelixUsablePlannerConfig config;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        const auto detour = [&](const HelixPlanarPose& next, bool on) {
            config.detour = on;
            HelixUsablePlanner planner(config);
            for (std::size_t k = 0; k < poses.size(); ++k) {
                planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
            }
            HelixMotionGoal goal = ahead;
            goal.pose = next;
            const std::vector<HelixMotionGoal> ranked =
                planner.rank(backend, map, poses.back(), z, {goal}, views);
            double alone = 0.0;
            for (const HelixMotionGoal& g : ranked) {
                alone = g.source >= 0 ? g.time : alone;
            }
            for (const HelixMotionGoal& g : ranked) {
                if (g.source < 0) {
                    EXPECT_EQ(on, g.time_next > 0.0);
                    return g.time + g.time_next - alone;
                }
            }
            ADD_FAILURE() << "no revisit goal";
            return 0.0;
        };
        const double behind = detour(HelixPlanarPose(1.0, 0.0, M_PI), true);
        const double before = detour(HelixPlanarPose(23.0, 0.0, 0.0), true);
        std::printf("detour %.1f s on the way, %.1f s there and back\n", behind, before);
        EXPECT_LT(behind, 5.0);
        EXPECT_GT(before, 12.0);
        detour(HelixPlanarPose(23.0, 0.0, 0.0), false);
    }
    // A revisit that keeps failing loses its value: the back end finds no
    // loop, so the goal falls behind the explorer's one.
    {
        HelixUsablePlannerConfig config;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], static_cast<double>(k), seen[k]);
        }
        double before = 0.0;
        int revisits = 0;
        for (int i = 0; i < 60; ++i) {
            const HelixMotionGoal top =
                planner.rank(backend, map, poses.back(), z, {ahead}, views).front();
            if (top.source >= 0) {
                break;
            }
            if (i == 0) {
                before = top.success;
            }
            ++revisits;
            planner.noteFlown(top);
        }
        std::printf("%d failed revisits before the explorer's goal\n", revisits);
        EXPECT_GT(before, 0.9);
        EXPECT_GT(revisits, 0);
        EXPECT_LT(revisits, 60);
    }
    HelixGoalRule rule = HelixGoalRule::PASSIVE;
    EXPECT_TRUE(helixGoalRuleFromName("trace", rule));
    EXPECT_EQ(rule, HelixGoalRule::TRACE);
    EXPECT_FALSE(helixGoalRuleFromName("best", rule));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
