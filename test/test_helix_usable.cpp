/**
 * @file test_helix_usable.cpp
 * @brief Unit tests of the usable map and of the planner that ranks motions
 *        by usable map per second.
 */

#include "hesfm/helix_usable_map.h"
#include "hesfm/helix_loop_forecast.h"
#include "hesfm/helix_loop_schedule.h"
#include "hesfm/helix_usable_planner.h"

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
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

/// The same poses and factors.
void copyGraph(const HelixPoseGraph& from, HelixPoseGraph& to) {
    for (const HelixPlanarPose& p : from.poses()) {
        to.addPose(p);
    }
    for (const HelixPoseFactor& f : from.factors()) {
        to.addFactor(f);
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
        added += grid.addKeyframe(pose, 1.2, k, surfels);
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
    grid.addKeyframe(left, 1.2, 0.0, a);
    grid.addKeyframe(right, 1.2, 10.0, b);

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
    const Eigen::Matrix3d h = grid.normalMatrix(view, 0, 0, 0);
    // A submap that starts after the keyframe has seen nothing of this room
    // but the edges at x = 4.
    EXPECT_LT(grid.normalMatrix(view, 0, 1, 1).norm(), 0.1 * h.norm());
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(h);
    EXPECT_GT(eig.eigenvalues()(0), 1e3);
}

TEST(SurfaceGrid, OverlapAsInTheBackEnd) {
    // Views of a pinhole camera from several places along a corridor.
    const HelixSurfaceGridConfig camera;
    const auto see = [&](const HelixPlanarPose& pose, HelixSurfelList& out) {
        const Eigen::AngleAxisd down(camera.pitch_down, Eigen::Vector3d::UnitY());
        for (int v = 0; v < 48; ++v) {
            for (int h = 0; h < 80; ++h) {
                const Eigen::Vector3d d = (down * Eigen::Vector3d(1.0, std::tan(0.5 * camera.fov_h) * (1.0 - (h + 0.5) / 40.0),
                                                                  std::tan(0.5 * camera.fov_v) * (1.0 - (v + 0.5) / 24.0))).normalized();
                const Eigen::Vector3d p = Eigen::Vector3d(0.0, 0.0, 1.2) + 1.2 / std::fabs(d.y()) * d;
                if (1.2 / std::fabs(d.y()) < camera.range && p.z() > 0.0) {
                    HelixSurfel surfel;
                    surfel.position = p.cast<float>();
                    surfel.normal = Eigen::Vector3f(0.0F, d.y() > 0.0 ? -1.0F : 1.0F, 0.0F);
                    surfel.sigma = 0.02F;
                    out.push_back(surfel);
                }
            }
        }
        EXPECT_EQ(pose.yaw, 0.0);
    };
    HelixLocalizerConfig rules;
    rules.sequential = rules.loops = false;
    HelixLocalizer backend(rules);
    HelixSurfaceGrid grid;
    std::vector<HelixPlanarPose> poses;
    for (const double x : {0.0, 0.7, 1.4, 2.1, 1.1}) {
        const HelixPlanarPose pose(x, 0.0, 0.0);
        HelixSurfelList surfels;
        see(pose, surfels);
        backend.addKeyframe(poses.empty() ? pose : poses.back().between(pose),
                            Eigen::Vector3d(1e-8, 1e-8, 1e-10).asDiagonal(), 10.0 * poses.size(), surfels, pose);
        poses.push_back(pose);
        if (poses.size() < 5) {
            grid.addKeyframe(pose, 1.2, 10.0 * static_cast<double>(poses.size() - 1), surfels);
        }
    }
    HelixPredictedView view;
    grid.predictView(poses.back(), 1.2, 100.0, 0.0, view);
    ASSERT_EQ(view.overlaps.size(), 4U);
    for (const HelixPredictedView::Overlap& o : view.overlaps) {
        EXPECT_NEAR(o.share, backend.overlap(4, o.keyframe), 0.12) << o.keyframe;
    }
    // A view that looks into unknown space will also show new surface: all of
    // the known part is old, but only a part of the frame.
    HelixLocalizer two(rules);
    HelixSurfaceGrid first;
    const HelixPlanarPose start(0.0, 0.0, 0.0), later(2.0, 0.0, 0.0);
    HelixSurfelList old_view, new_view;
    see(start, old_view);
    see(later, new_view);
    two.addKeyframe(start, Eigen::Matrix3d::Identity(), 0.0, old_view, start);
    two.addKeyframe(start.between(later), Eigen::Vector3d(1e-8, 1e-8, 1e-10).asDiagonal(), 10.0, new_view, later);
    first.addKeyframe(start, 1.2, 0.0, old_view);
    first.predictView(later, 1.2, 100.0, 0.0, view);
    ASSERT_EQ(view.overlaps.size(), 1U);
    const int unknown = view.unknown;
    EXPECT_GT(unknown, 50);
    EXPECT_DOUBLE_EQ(view.total, static_cast<double>(view.ends.size()) + unknown);
    EXPECT_LT(view.overlaps[0].share, two.overlap(1, 0));
    EXPECT_LT(two.overlap(1, 0), 0.9);
    // From the first place itself nearly everything is known.
    first.predictView(start, 1.2, 100.0, 0.0, view);
    ASSERT_EQ(view.overlaps.size(), 1U);
    EXPECT_LT(view.unknown, unknown / 3);
    EXPECT_GT(view.overlaps[0].share, 0.8);
}

TEST(SurfaceGrid, PreparedViewsAreTheSame) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    HelixSurfaceGrid grid;
    for (int k = 0; k < 6; ++k) {
        const HelixPlanarPose pose(1.5 * k, 2.0 * u(rng), 2.0 * M_PI * u(rng));
        HelixSurfelList surfels;
        for (int w = 0; w < 4; ++w) {
            const Eigen::Vector2d a(pose.x + 6.0 * u(rng) - 3.0, pose.y + 6.0 * u(rng) - 3.0);
            const double angle = 2.0 * M_PI * u(rng);
            addWall(pose, a, a + (0.5 + 2.0 * u(rng)) * Eigen::Vector2d(std::cos(angle), std::sin(angle)), surfels);
        }
        grid.addKeyframe(pose, 1.2, 6.0 * k, surfels);
    }
    HelixSurfaceGrid prepared = grid;
    prepared.prepareViews();
    HelixPredictedView a, b;
    int shown = 0;
    for (int i = 0; i < 300; ++i) {
        // Some of the views start outside of all that was seen.
        const HelixPlanarPose pose(14.0 * u(rng) - 3.0, 9.0 * u(rng) - 3.0, 2.0 * M_PI * u(rng));
        grid.predictView(pose, 1.2, 25.0, 0.05, a);
        prepared.predictView(pose, 1.2, 25.0, 0.05, b);
        ASSERT_EQ(a.ends, b.ends);
        ASSERT_EQ(a.unknown, b.unknown);
        ASSERT_EQ(a.total, b.total);
        ASSERT_EQ(a.overlaps.size(), b.overlaps.size());
        for (std::size_t o = 0; o < a.overlaps.size(); ++o) {
            ASSERT_EQ(a.overlaps[o].keyframe, b.overlaps[o].keyframe);
            ASSERT_EQ(a.overlaps[o].share, b.overlaps[o].share);
        }
        shown += a.overlaps.empty() ? 0 : 1;
    }
    EXPECT_GT(shown, 60);
}

TEST(SurfaceGrid, TheFloorEndsARay) {
    // A wall 3 m ahead and a floor in front of it: nothing is unknown, and the
    // rays to the floor count for no overlap.
    HelixSurfaceGrid grid;
    const HelixPlanarPose pose(0.0, 0.0, 0.0);
    HelixSurfelList surfels;
    for (double y = -4.0; y <= 4.0; y += 0.05) {
        for (double z = 0.0; z <= 2.8; z += 0.05) {
            HelixSurfel s;
            s.position = Eigen::Vector3f(3.0F, static_cast<float>(y), static_cast<float>(z));
            s.normal = Eigen::Vector3f(-1.0F, 0.0F, 0.0F);
            s.sigma = 0.02F;
            surfels.push_back(s);
        }
        for (double x = 0.5; x <= 3.0; x += 0.05) {
            HelixSurfel s;
            s.position = Eigen::Vector3f(static_cast<float>(x), static_cast<float>(y), 0.0F);
            s.normal = Eigen::Vector3f(0.0F, 0.0F, 1.0F);
            s.sigma = 0.02F;
            surfels.push_back(s);
        }
    }
    grid.addKeyframe(pose, 1.2, 0.0, surfels);
    HelixPredictedView view;
    grid.predictView(pose, 1.2, 100.0, 0.0, view);
    EXPECT_LT(view.unknown, 10);
    EXPECT_GT(view.ends.size(), 60U);
    EXPECT_LT(view.ends.size(), 200U);
    ASSERT_EQ(view.overlaps.size(), 1U);
    EXPECT_GT(view.overlaps[0].share, 0.9);
}

TEST(LoopChance, GrowsWithTheOverlap) {
    // Recorded flights: one frame at one old place closed a loop in 0.34 to
    // 0.41 of the cases, two frames in 0.78 to 0.81, at an overlap of about 0.5.
    EXPECT_NEAR(helixLoopChance(0.5), 0.47, 0.01);
    EXPECT_NEAR(1.0 - std::pow(1.0 - helixLoopChance(0.55), 2), 0.76, 0.03);
    for (double q = 0.3; q < 1.0; q += 0.1) {
        EXPECT_LT(helixLoopChance(q), helixLoopChance(q + 0.1));
    }
    EXPECT_LT(helixLoopChance(1.0), 0.85);  // one frame alone is never sure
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

    // The same with the errors counted from the best place of the whole map,
    // here fitted to what the first 26 keyframes hold.
    std::vector<Eigen::Matrix3d> hold;
    Eigen::Matrix3d all = Eigen::Matrix3d::Zero();
    for (int k = 0; k < 26; ++k) {
        const double w = 1.0 + k % 3;
        const Eigen::Vector2d c(poses[static_cast<std::size_t>(k)].x + 1.0, poses[static_cast<std::size_t>(k)].y - 0.5);
        Eigen::Matrix3d a;
        a << w, 0.0, -w * c.y(), 0.0, w, w * c.x(), -w * c.y(), w * c.x(), w * (c.squaredNorm() + 0.3);
        hold.push_back(a);
        all += a;
    }
    const auto lift = [](const HelixPlanarPose& q) {
        Eigen::Matrix3d l = Eigen::Matrix3d::Identity();
        l(0, 2) = -q.y;
        l(1, 2) = q.x;
        return l;
    };
    const long n = truth.rows();
    Eigen::MatrixXd project = Eigen::MatrixXd::Identity(n, n);
    for (int i = 0; i < graph.size(); ++i) {
        for (int k = 0; k < 26; ++k) {
            project.block<3, 3>(3 * i, 3 * k) -= lift(graph.pose(i)) * all.inverse() * hold[static_cast<std::size_t>(k)] *
                                                 lift(graph.pose(k)).inverse();
        }
    }
    const Eigen::MatrixXd placed = project * truth * project.transpose();
    HelixAccuracyModel whole = model;
    whole.place(hold);
    HelixAccuracyModel::Prediction after;
    whole.predict(frames, steps, loops, after);
    EXPECT_EQ(after.loops, 3);
    EXPECT_LT(trueError(after.marginals, placed), 1e-9);
    EXPECT_LT((after.head - placed.bottomRightCorner<3, 3>()).cwiseAbs().maxCoeff(), 1e-9);
    // Relative covariances stay, a second fit replaces the first one, and the
    // first pose is no better known than others.
    EXPECT_LT((whole.relativeCovariance(3, 17) - model.relativeCovariance(3, 17)).norm(), 1e-12);
    HelixAccuracyModel twice = model;
    twice.place(std::vector<Eigen::Matrix3d>(26, hold.front()));
    twice.place(hold);
    EXPECT_LT((twice.marginal(25) - whole.marginal(25)).norm(), 1e-9);
    EXPECT_GT(whole.marginal(0).trace(), 1e-4);
    // Its marginals can be had without the change, whatever was fitted before.
    for (const std::vector<Eigen::Matrix3d>& marginals : {model.placed(hold), twice.placed(hold)}) {
        ASSERT_EQ(marginals.size(), 26u);
        for (int k = 0; k < 26; ++k) {
            EXPECT_LT((marginals[static_cast<std::size_t>(k)] - whole.marginal(k)).norm(), 1e-9);
        }
    }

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

TEST(LoopForecast, SameAsThePrediction) {
    // A mission with loops, and motions that may close up to nine more, some of
    // them with the same keyframe and some without information along an axis.
    std::mt19937 rng(12);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    HelixPoseGraph graph;
    graph.addPose(HelixPlanarPose(0.2, 0.4, -0.6));
    const auto link = [&](int from, int to, const Eigen::Vector3d& information) {
        HelixPoseFactor f;
        f.from = from;
        f.to = to;
        f.measurement = graph.pose(from).between(graph.pose(to));
        f.information = information.asDiagonal();
        graph.addFactor(f);
    };
    for (int k = 1; k <= 90; ++k) {
        graph.addPose(graph.pose(k - 1).compose(HelixPlanarPose(0.7, 0.1 * normal(rng), 0.15 + 0.1 * normal(rng))));
        link(k - 1, k, Eigen::Vector3d(3e3, 5e3, 2e4));
    }
    link(8, 47, Eigen::Vector3d(2e4, 1e4, 1e5));
    HelixAccuracyModel model;
    ASSERT_TRUE(model.update(graph));
    std::vector<double> weights;
    std::vector<Eigen::Vector2d> centres;
    std::vector<Eigen::Matrix3d> hold;
    for (int k = 0; k <= 90; ++k) {
        weights.push_back(k % 7 == 3 ? 0.0 : 100.0 * uniform(rng));  // some keyframes saw nothing new
        const Eigen::Vector3d c = graph.pose(k).apply(Eigen::Vector3d(2.0 + normal(rng), normal(rng), 0.0));
        centres.push_back(c.head<2>());
        Eigen::Matrix3d a;
        a << 1.0, 0.0, -c.y(), 0.0, 1.0, c.x(), -c.y(), c.x(), c.head<2>().squaredNorm() + 0.2;
        hold.push_back(weights.back() * a);
    }
    model.place(hold);
    const HelixToleranceTable table(0.05);
    // Several at a time, the table gives the same as one by one.
    {
        std::vector<double> xx, xy, yy, out(300);
        for (int i = 0; i < 300; ++i) {
            const double a = std::pow(10.0, -9.0 + 9.0 * uniform(rng)), b = std::pow(10.0, -9.0 + 9.0 * uniform(rng));
            xx.push_back(a);
            yy.push_back(b);
            xy.push_back((2.0 * uniform(rng) - 1.0) * std::sqrt(a * b));
        }
        table.within(xx.data(), xy.data(), yy.data(), out.data(), 300);
        for (std::size_t i = 0; i < out.size(); ++i) {
            Eigen::Matrix2d c;
            c << xx[i], xy[i], xy[i], yy[i];
            EXPECT_NEAR(out[i], table(c), 1e-12);
            EXPECT_NEAR(out[i], helixWithinTolerance(c, 0.05), 5e-3);
        }
    }
    const auto usable = [&](const std::vector<Eigen::Matrix3d>& marginals) {
        double sum = 0.0;
        for (std::size_t k = 0; k < weights.size(); ++k) {
            if (weights[k] > 0.0) {
                sum += weights[k] * table(helixPointCovariance(model.pose(static_cast<int>(k)), marginals[k], centres[k]));
            }
        }
        return sum;
    };
    int left_out = 0;
    for (int motion = 0; motion < 40; ++motion) {
        // Half of the time some relative poses are outside the gate of the back end.
        motion % 2 == 0 ? model.setGate(1.0, 0.35) : model.setGate(0.11, 0.045);
        HelixLoopForecast forecast;
        forecast.set(model, weights, centres, table, true);
        std::vector<double> slope, zero, recent;
        for (int k = 0; k <= 90; ++k) {
            slope.push_back(weights[static_cast<std::size_t>(k)] * 30.0 * uniform(rng));
            zero.push_back(slope.back() * uniform(rng));
            recent.push_back(k > 60 ? weights[static_cast<std::size_t>(k)] : 0.0);
        }
        forecast.owe(slope, zero, recent);
        std::vector<HelixPlanarPose> frames;
        std::vector<Eigen::Matrix3d> odometry;
        std::vector<double> times;
        HelixPlanarPose at = model.pose(90);
        for (int f = 0; f < 1 + motion % 6; ++f) {
            at = at.compose(HelixPlanarPose(uniform(rng), 0.2 * normal(rng), 0.5 * normal(rng)));
            frames.push_back(at);
            Eigen::Matrix3d c = Eigen::Vector3d(1e-4 + 1e-3 * uniform(rng), 1e-4 + 1e-3 * uniform(rng), 1e-5 + 1e-4 * uniform(rng)).asDiagonal();
            c(0, 1) = c(1, 0) = 5e-5;
            odometry.push_back(c);
            times.push_back(0.4 + f);
        }
        std::vector<HelixPredictedLoop> loops;
        for (int f = 0; f < static_cast<int>(frames.size()); ++f) {
            for (int l = 0; l < 1 + (motion + f) % 2; ++l) {
                HelixPredictedLoop loop;
                loop.frame = f;
                loop.keyframe = uniform(rng) < 0.4 ? 20 : static_cast<int>(80.0 * uniform(rng));
                Eigen::Matrix3d m = Eigen::Matrix3d::Random();
                m.row(2) *= 5.0;
                loop.information = 2e3 * m * m.transpose();
                if (motion % 5 == 0) {
                    const Eigen::Vector3d one(0.6, -0.8, 1.7);
                    loop.information = 3e3 * one * one.transpose();
                }
                loops.push_back(loop);
            }
        }
        HelixLoopForecast::Motion prepared;
        forecast.begin(frames, odometry, loops, times, prepared);
        for (int set = 0; set < 4; ++set) {
            std::vector<int> of;
            std::vector<HelixPredictedLoop> closed;
            for (std::size_t l = 0; l < loops.size(); ++l) {
                if (set == 0 || uniform(rng) < 0.6) {
                    of.push_back(static_cast<int>(l));
                    closed.push_back(loops[l]);
                }
            }
            HelixAccuracyModel::Prediction truth;
            model.predict(frames, odometry, closed, truth);
            HelixLoopForecast::Outcome out, quick;
            forecast.close(prepared, of, true, out);
            forecast.close(prepared, of, false, quick);
            left_out += static_cast<int>(of.size()) - truth.loops;
            ASSERT_EQ(static_cast<int>(out.closed.size()), truth.loops);
            ASSERT_EQ(quick.closed, out.closed);
            const double sum = usable(truth.marginals);
            EXPECT_NEAR(out.usable, sum, 1e-9 * sum);
            EXPECT_NEAR(quick.usable, sum, 1e-9 * sum);
            double owed = 0.0, late = 0.0;
            for (std::size_t k = 0; k < weights.size(); ++k) {
                if (weights[k] > 0.0) {
                    const double p = table(helixPointCovariance(model.pose(static_cast<int>(k)), truth.marginals[k], centres[k]));
                    owed += truth.loops > 0 ? std::max(slope[k] * p - zero[k], 0.0) : 0.0;
                    late += recent[k] * p;
                }
            }
            EXPECT_NEAR(out.owed, owed, 1e-9 * (1.0 + owed));
            EXPECT_NEAR(out.recent, late, 1e-9 * (1.0 + late));
            EXPECT_LT((out.head - truth.head).cwiseAbs().maxCoeff(), 1e-12);
            double trace = 0.0, log_det = 0.0;
            for (const Eigen::Matrix3d& m : truth.marginals) {
                trace += m.trace();
                log_det += helixLogDeterminant(m) / static_cast<double>(truth.marginals.size());
            }
            EXPECT_NEAR(out.trace, trace, 1e-9 * trace);
            EXPECT_NEAR(out.log_det, log_det, 1e-8);
            // When the surface comes back: each loop with what it adds to those before it.
            std::vector<Eigen::Matrix3d> now;
            for (int k = 0; k <= 90; ++k) {
                now.push_back(model.marginal(k));
            }
            double before = usable(now), when = 0.0, parts = 0.0;
            EXPECT_NEAR(forecast.usable(), before, 1e-9 * before);
            for (const HelixAccuracyModel::Prediction::Change& change : truth.changes) {
                for (std::size_t k = 0; k < now.size(); ++k) {
                    const Eigen::Matrix3d b = change.b.middleRows<3>(3 * static_cast<long>(k));
                    now[k] -= b * change.m * b.transpose();
                }
                const double after = usable(now);
                const double part = std::max(after - before, 0.0) + 1e-9;
                when += part * times[static_cast<std::size_t>(closed[static_cast<std::size_t>(change.loop)].frame)];
                parts += part;
                before = after;
            }
            if (truth.loops > 0) {
                EXPECT_NEAR(out.when, when / parts, 1e-6);
            }
        }
    }
    EXPECT_GT(left_out, 5);
}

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

/// An offer with these tables against the time since the robot knew its place.
HelixLoopSchedule::Offer offerOf(const std::vector<double>& price, double chance, const std::vector<double>& late = {0.0}) {
    HelixLoopSchedule::Offer offer;
    offer.price = price;
    offer.chance = chance;
    offer.late = late;
    return offer;
}

TEST(LoopSchedule, LeastExpectedLossOfAllRules) {
    // Every choice at every decision of a mission, for every offer that may
    // come, against the dynamic program. The prices follow the time since the
    // robot knew its place, 10 s at the start and 5 s after a later loop.
    HelixLoopSchedule::Input in;
    in.time_left = 50.0;
    in.rate = 3.0;
    in.step = 5.0;
    HelixLoopSchedule::State now;
    for (int i = 0; i < 10; ++i) {
        in.fresh.push_back(0.95 * std::exp(-0.03 * (i + 0.5) * in.step));
        in.kept.push_back(0.97 - 0.004 * (i + 1) * in.step);
        now.sure.push_back(0.8 * in.fresh.back());
        now.kept.push_back(0.9 * in.kept.back());
        now.stays.push_back(3.0 + 0.05 * i * in.step);
    }
    now.lost = 17.0;
    now.recent = 4.0;
    now.since = 10.0;
    in.since = 5.0;
    const auto entryOf = [](const std::vector<double>& table, int since) {
        return table[std::min(static_cast<std::size_t>(since), table.size() - 1)];
    };
    const double none = std::numeric_limits<double>::infinity();
    using Offers = std::vector<HelixLoopSchedule::Offer>;
    double same = 0.0, soon = 0.0, hurry = 0.0;
    for (const Offers& offers :
         {Offers{offerOf({5.0}, 1.0)}, Offers{offerOf({5.0}, 0.3), offerOf({10.0}, 0.5)},
          Offers{offerOf({0.0}, 0.4), offerOf({5.0}, 0.2), offerOf({10.0}, 0.4)}, Offers{offerOf({5.0}, 1.0, {4.0})},
          Offers{offerOf({0.0}, 0.4, {7.0}), offerOf({10.0}, 0.4, {2.0})}, Offers{offerOf({0.0, 5.0, 5.0, 10.0, 15.0}, 1.0)},
          Offers{offerOf({0.0, 0.0, 5.0, 5.0, 10.0}, 0.5, {3.0, 2.0, -2.0, -4.0, -30.0}), offerOf({5.0, 10.0, 15.0, none}, 0.3)},
          Offers{offerOf({10.0, 15.0, 20.0, 20.0, 30.0}, 1.0, {-5.0, -8.0, -10.0, -12.0, -15.0})}, Offers()}) {
        for (const std::array<double, 5>& kind :
             {std::array<double, 5>{0.0, 0.0, 0.0, 0.0, 1.0}, {1.0, 0.0, 5.0, 0.0, 1.0}, {1.0, 0.0, 0.0, 0.0, 1.0},
              {0.0, 8.0, 0.0, 0.0, 1.0}, {1.0, 8.0, 0.0, 0.0, 1.0}, {0.0, 8.0, 0.0, 0.05, 1.0}, {0.0, 8.0, 0.0, 0.05, 0.7}}) {
            const double decline = in.decline = kind[0];
            const double lasts = in.stay = kind[1];
            now.behind = kind[2];  // so it is where it would have been that long ago, and faster
            in.wear = kind[3];
            in.usable = kind[4];
            in.offers = offers;
            HelixLoopSchedule schedule;
            schedule.set(in);
            EXPECT_NEAR(schedule.surfaceLeft(50.0), in.rate * 50.0 * (1.0 - 0.5 * decline), 1e-9);
            // A stop costs more the longer it is, up to the end of the mission.
            for (double delay = 5.0; delay < 90.0; delay += 5.0) {
                EXPECT_GE(schedule.delayLoss(delay, 40.0), schedule.delayLoss(delay - 5.0, 40.0));
            }
            // What a loop leaves out of tolerance is worse off than the rest for a while.
            const auto left = [&](double seconds) { return std::exp(-in.wear * seconds); };
            const auto lostFor = [&](double seconds) { return in.wear > 0.0 ? (1.0 - left(seconds)) / in.wear : seconds; };
            // New surface after e seconds of exploring, and its integral.
            const auto surface = [&](double e) { return in.rate * (e - 0.5 * decline * e * e / 50.0); };
            const auto area = [&](double e) { return in.rate * (0.5 * e * e - decline * e * e * e / 300.0); };
            // Most usable surface x time from step k on, `since` steps after the
            // last loop and after e seconds of exploring, for every offer that
            // step k may have. The last entry is for none. `gone` is what the
            // loops so far left out of tolerance, `lost` the rest that is. Of
            // the surface that has seen a loop, `worn` in the end, the usual
            // share is out of tolerance as well.
            const auto drawn = [&](const std::vector<double>& value) {
                double mean = value.back();
                for (std::size_t j = 0; j < offers.size(); ++j) {
                    mean += offers[j].chance * (value[j] - value.back());
                }
                return mean;
            };
            const double carried = lasts > 0.0 ? std::exp(-5.0 / lasts) : 0.0;
            const auto usual = [&](double seconds, double seen, double young) {
                return (1.0 - in.usable) * (seen * seconds - young * lostFor(seconds));
            };
            std::function<std::vector<double>(int, int, bool, double, double, double, double, double, double)> most =
                [&](int k, int since, bool first, double e, double lost, double open, double gone, double seen, double young) {
                    std::vector<double> value(offers.size() + 1, 0.0);
                    if (k == 10) {
                        return value;
                    }
                    const std::size_t i = static_cast<std::size_t>(since);
                    const double fresh = surface(e + 5.0) - surface(e);
                    const double out = fresh * (1.0 - (first ? now.sure : in.fresh)[i]);
                    const std::vector<double> next =
                        most(k + 1, since + 1, first, e + 5.0, lost + out, open + fresh, gone * left(5.0), seen, young * left(5.0));
                    for (std::size_t j = 0; j < value.size(); ++j) {
                        value[j] = area(e + 5.0) - area(e) - 5.0 * (lost + 0.5 * out) - gone * lostFor(5.0) - usual(5.0, seen, young) +
                                   carried * next[j] + (1.0 - carried) * drawn(next);
                    }
                    const int known = since + (first ? 2 : 1);  // the robot knew its place this many steps ago
                    for (std::size_t j = 0; j < offers.size(); ++j) {
                        const double price = entryOf(offers[j].price, known), end = 5.0 * (10 - k);
                        if (price <= 0.0 && since == 0 && !first) {
                            continue;  // a second loop at the same place
                        }
                        const int steps = static_cast<int>(std::lround(std::min(price, end) / 5.0));
                        const double kept = (first ? now.kept : in.kept)[static_cast<std::size_t>(std::max(since - 1, 0))];
                        const double stay = open * (1.0 - kept) + (first ? now.stays[i] : 0.0);
                        // What comes back is still lost then, or comes back before the end of the stop.
                        const double late = std::min(std::max(price + entryOf(offers[j].late, known), 0.0), end) - 5.0 * steps;
                        value[j] = std::max(value[j], 5.0 * steps * (surface(e) - lost) - gone * lostFor(5.0 * steps) -
                                                          usual(5.0 * steps, seen, young) - late * std::max(lost - stay, 0.0) +
                                                          most(k + steps, 0, false, e, 0.0, 0.0, gone * left(5.0 * steps) + stay,
                                                               seen + open, young * left(5.0 * steps) + open)[j]);
                    }
                    return value;
                };
            const std::vector<double> value = most(0, 0, true, -now.behind, now.lost, now.recent, 0.0, 0.0, 0.0);
            const double ideal = area(50.0 - now.behind) - area(-now.behind);
            const double least = ideal - drawn(value);
            // With a constant rate the program is exact, a falling one is followed closely.
            const double close = decline > 0.0 ? (now.behind > 0.0 ? 0.05 : 0.03) : 1e-9;
            const HelixLoopSchedule::Best best = schedule.best(now, 50.0);
            EXPECT_NEAR(best.loss, least, close * least) << offers.size() << " " << decline << " " << lasts;
            for (std::size_t j = 0; j < value.size(); ++j) {
                // The offer that is there now, and the one that was there a while ago.
                const int offer = j < offers.size() ? static_cast<int>(j) : HelixLoopSchedule::kNone;
                const double seen = ideal - value[j];
                EXPECT_NEAR(schedule.best(now, 50.0, offer).loss, seen, close * seen) << j << " " << decline << " " << lasts;
                const double there = lasts > 0.0 ? std::exp(-3.0 / lasts) : 0.0;
                EXPECT_NEAR(schedule.best(now, 50.0, offer, 3.0).loss, least + there * (seen - least), close * least);
            }
            // The limit is the price at which the loop and waiting are worth the same.
            const std::vector<std::pair<double, double>> limits = schedule.limits(now, 50.0);
            ASSERT_EQ(limits.size(), 10U);
            EXPECT_GT(limits.front().second, 0.0);
            if (in.wear > 0.0 && in.usable == 1.0) {
                EXPECT_LT(limits.front().second, hurry);  // a loop now makes less of a difference
            }
            hurry = limits.front().second;
            EXPECT_LE(limits.back().second, 5.0);
            {
                const double price = limits.front().second;
                ASSERT_LT(price, 45.0);
                double late = 0.0, mean = 0.0, chances = 1e-12;
                for (const HelixLoopSchedule::Offer& o : offers) {
                    if (std::isfinite(entryOf(o.price, 2))) {
                        late += o.chance * entryOf(o.late, 2);
                        mean += o.chance * entryOf(o.price, 2);
                        chances += o.chance;
                    }
                }
                HelixLoopSchedule::Input more = in;
                for (const double near : {0.95 * price, 1.05 * price}) {
                    more.offers.push_back(offerOf({near}, 0.0, {late < 0.0 ? late / mean * near : late / chances}));
                }
                HelixLoopSchedule both;
                both.set(more);
                EXPECT_NEAR(both.best(now, 50.0).loss, best.loss, 1e-9 * best.loss);  // these are never drawn
                EXPECT_EQ(both.best(now, 50.0, static_cast<int>(offers.size())).when, 0.0) << offers.size() << " " << decline << " " << lasts;
                EXPECT_GT(both.best(now, 50.0, static_cast<int>(offers.size()) + 1).when, 0.0) << offers.size() << " " << decline << " " << lasts;
            }
            if (lasts > 0.0 || std::any_of(offers.begin(), offers.end(), [](const HelixLoopSchedule::Offer& o) { return o.price.size() > 1; })) {
                continue;
            }
            if (decline == 0.0 && offers.size() == 1 && offers[0].late.front() > 0.0) {
                EXPECT_GT(best.loss, soon);  // it brings back the same later
            } else if (decline == 0.0 && offers.size() == 1) {
                same = limits.front().second;
                soon = best.loss;
            } else if (decline == 0.0 && offers.size() == 3) {
                EXPECT_LT(limits.front().second, same);  // same mean, but a cheap one may come
            }
            if (offers.empty()) {
                EXPECT_EQ(best.when, 50.0);
            }
        }
    }
    // Nothing is left to explore: only what is lost until the loop closes counts.
    {
        HelixLoopSchedule::Input none = in;
        none.rate = 0.0;
        none.decline = 1.0;
        none.stay = 0.0;
        none.offers = {offerOf({5.0}, 1.0)};
        HelixLoopSchedule over;
        over.set(none);
        HelixLoopSchedule::State still;
        still.lost = 10.0;
        EXPECT_NEAR(over.best(still, 50.0).loss, 10.0 * 5.0, 1e-9);
        EXPECT_EQ(over.best(still, 50.0).when, 0.0);
    }
    now.behind = 0.0;
    // Loops that repair everything, early in a long mission: just after one
    // only a free one is worth it, later one that costs more and more.
    in.decline = 0.0;
    in.time_left = 1500.0;
    in.kept.clear();
    in.offers = {offerOf({2.0}, 0.3), offerOf({8.0}, 0.7)};
    std::vector<double> late_limit;
    for (const double lasts : {0.0, 8.0}) {
        in.stay = lasts;
        HelixLoopSchedule schedule;
        schedule.set(in);
        HelixLoopSchedule::State after;
        after.sure = in.fresh;
        const std::vector<std::pair<double, double>> limits = schedule.limits(after, 1500.0);
        EXPECT_NEAR(limits.front().second, 0.0, 1e-6);
        for (int i = 1; i < 10; ++i) {
            EXPECT_GT(limits[static_cast<std::size_t>(i)].second, limits[static_cast<std::size_t>(i - 1)].second);
        }
        late_limit.push_back(limits[9].second);
    }
    EXPECT_LT(late_limit[1], late_limit[0]);  // a cheap offer that may stay is no reason to hurry
}

TEST(LoopSchedule, SquareRootLaw) {
    // `dearer`: what the loop costs more for every second since the last one.
    const auto spacing = [](double time_left, double loop_time, double lost_share, double per_second, double dearer = 0.0, double wear = 0.0) {
        HelixLoopSchedule::Input in;
        in.time_left = time_left;
        in.rate = 1.0;
        in.decline = 0.0;
        in.step = 2.0;
        in.wear = wear;
        in.offers = {offerOf({loop_time}, 1.0)};
        for (double x = in.step; dearer > 0.0 && x <= time_left; x += in.step) {
            in.offers[0].price.push_back(loop_time + dearer * x);
        }
        in.fresh = {1.0 - lost_share};
        for (double x = in.step; per_second * x < 1.0 && x <= time_left; x += in.step) {
            in.kept.push_back(1.0 - per_second * x);
        }
        HelixLoopSchedule schedule;
        schedule.set(in);
        HelixLoopSchedule::State after;
        after.sure = in.fresh;
        after.kept = in.kept;
        return schedule.best(after, time_left);
    };
    for (const double loop_time : {2.0, 8.0}) {
        for (const double q : {0.2, 0.8}) {
            // Every loop brings back everything.
            const HelixLoopSchedule::Best all = spacing(2000.0, loop_time, q, 0.0);
            const double law = std::sqrt(2.0 * loop_time * 2000.0 / q);
            EXPECT_NEAR(all.when, law, 0.1 * law) << loop_time << " " << q;
            EXPECT_NEAR(all.loss, 2.0 / 3.0 * std::sqrt(2.0 * loop_time * q) * std::pow(2000.0, 1.5), 0.1 * all.loss);
            // With a price that grows by c for every second of the interval.
            for (const double c : {0.02, 0.1}) {
                const double then = std::sqrt(2.0 * loop_time * 2000.0 / ((1.0 + c) * ((1.0 + 2.0 * c) * q - c)));
                const HelixLoopSchedule::Best rising = spacing(2000.0, loop_time, q, 0.0, c);
                EXPECT_NEAR(rising.when, then, 0.1 * then) << loop_time << " " << q << " " << c;
                EXPECT_GT(rising.loss, all.loss);
            }
            // A loop misses a share x / 1000, and this makes a difference for a while only.
            for (const double wear : {0.003, 0.03}) {
                const double lasts = (1.0 - std::exp(-wear * 2000.0)) / wear;
                const double then = std::sqrt(2.0 * loop_time * 2000.0 / (q + 2.0 / 1000.0 * lasts));
                EXPECT_NEAR(spacing(2000.0, loop_time, q, 1.0 / 1000.0, 0.0, wear).when, then, 0.1 * then) << loop_time << " " << q << " " << wear;
            }
        }
        // When a share x / 400 is lost for good, this sets the pace of a long mission,
        // least (loop_time + x x / 400) / (loop_time + x).
        const double pace = std::sqrt(loop_time * (loop_time + 400.0)) - loop_time;
        EXPECT_NEAR(spacing(4000.0, loop_time, 0.8, 1.0 / 400.0).when, pace, 0.1 * pace) << loop_time;
    }
    // Nothing is lost: no loop.
    const HelixLoopSchedule::Best none = spacing(80.0, 5.0, 0.0, 0.0);
    EXPECT_NEAR(none.loss, 0.0, 1e-9);
    EXPECT_NEAR(none.when, 80.0, 1e-9);
}

TEST(LoopSchedule, LaterLoopsWearTheEffectOff) {
    // Every loop costs the same, so the later ones are known. What a loop
    // leaves lost stays so until the next one, which brings back a share of it
    // that follows from the time between them.
    HelixLoopSchedule::Input in;
    in.time_left = 200.0;
    in.rate = 3.0;
    in.decline = 0.0;
    in.step = 5.0;
    in.loops_wear = true;
    for (int i = 0; i < 40; ++i) {
        in.fresh.push_back(std::exp(-0.03 * (i + 0.5) * in.step));
        in.kept.push_back(1.0 - 0.004 * (i + 1) * in.step);
    }
    HelixLoopSchedule::State after;
    after.sure = in.fresh;
    after.kept = in.kept;
    double lasts[2] = {0.0, 0.0};
    for (const double price : {5.0, 10.0}) {
        in.offers = {offerOf({price}, 1.0)};
        double before = std::numeric_limits<double>::infinity();
        for (const double wear : {0.0, 0.005, 0.05}) {
            in.wear = wear;
            HelixLoopSchedule schedule;
            schedule.set(in);
            double loss = 0.0, gone = 0.0, probe = 1.0, probe_time = 0.0;
            int loops = 0;
            for (double left = in.time_left; left > 1e-9;) {
                const double when = schedule.best(after, left).when;
                double lost = 0.0, open = 0.0;
                for (int i = 0; i * in.step < when - 1e-9; ++i) {
                    const double out = in.rate * in.step * (1.0 - in.fresh[static_cast<std::size_t>(i)]);
                    loss += in.step * (lost + 0.5 * out);
                    lost += out;
                    open += in.rate * in.step;
                }
                if (when > left - 1e-9) {
                    loss += gone * left;
                    probe_time += probe * left;
                    break;
                }
                const double stop = std::min(price, left - when);
                loss += lost * stop + schedule.delayLoss(stop, left - when) + gone * (when + stop);
                probe_time += probe * (when + stop);
                const double left_over = std::exp(-wear * (when + stop));
                gone = gone * left_over + open * (1.0 - in.kept[static_cast<std::size_t>(std::lround(when / in.step)) - 1]);
                probe *= left_over;
                left -= when + stop;
                ++loops;
            }
            const HelixLoopSchedule::Best best = schedule.best(after, in.time_left);
            EXPECT_GT(loops, 2);
            EXPECT_NEAR(best.loss, loss, 1e-9 * loss) << price << " " << wear;
            EXPECT_NEAR(best.lasts, probe_time, 1e-9 * probe_time) << price << " " << wear;
            EXPECT_LT(best.loss, before);
            before = best.loss;
            if (wear == 0.0) {
                EXPECT_NEAR(best.lasts, in.time_left, 1e-9);
                HelixLoopSchedule::Input clock = in;
                clock.loops_wear = false;
                HelixLoopSchedule same;
                same.set(clock);
                EXPECT_EQ(same.best(after, in.time_left).loss, best.loss);
            } else if (wear == 0.05) {
                lasts[price > 5.0 ? 1 : 0] = best.lasts;
            }
        }
    }
    EXPECT_GT(lasts[1], lasts[0]);  // loops that cost more come later, and so does what they bring back
}

TEST(LoopSchedule, LaterLoopsBringBackWhatIsGone) {
    // A mission that has lost surface before. Every plan against the least loss
    // of all times for the loops: with the lost surface in the plan of the later
    // loops it comes closer.
    HelixLoopSchedule::Input in;
    in.time_left = 100.0;
    in.rate = 3.0;
    in.decline = 0.0;
    in.step = 5.0;
    in.loops_wear = true;
    in.wear = 0.02;
    for (int i = 0; i < 20; ++i) {
        in.fresh.push_back(std::exp(-0.02 * (i + 0.5) * in.step));
        in.kept.push_back(1.0 - 0.002 * (i + 1) * in.step);
    }
    double excess[2] = {0.0, 0.0};
    for (const double price : {5.0, 10.0}) {
        in.offers = {offerOf({price}, 1.0)};
        for (const double lost : {50.0, 200.0}) {
            HelixLoopSchedule::State now;
            now.lost = lost;
            now.sure = in.fresh;
            now.kept = in.kept;
            for (int i = 0; i <= 20; ++i) {
                now.stays.push_back(lost * std::exp(-in.wear * (i * in.step + price)));
            }
            HelixLoopSchedule schedule;
            schedule.set(in);  // for the cost of a stop
            std::function<double(double, double)> least = [&](double left, double gone) {
                double loss = 0.0, open = 0.0, away = 0.0, best = std::numeric_limits<double>::infinity();
                for (int i = 0; i * in.step < left - 1e-9; ++i) {
                    const double out = in.rate * in.step * (1.0 - in.fresh[static_cast<std::size_t>(i)]);
                    loss += in.step * (away + gone + 0.5 * out);
                    away += out;
                    open += in.rate * in.step;
                    const double when = (i + 1) * in.step, stop = std::min(price, left - when);
                    if (stop > 0.0) {
                        best = std::min(best, loss + (away + gone) * stop + schedule.delayLoss(stop, left - when) +
                                                  least(left - when - stop, gone * std::exp(-in.wear * (when + stop)) +
                                                                                open * (1.0 - in.kept[static_cast<std::size_t>(i)])));
                    }
                }
                return left > 1e-9 ? std::min(best, loss) : 0.0;
            };
            const double exact = std::min(least(in.time_left, lost),
                                          // the first decision may be a loop at once
                                          lost * price + schedule.delayLoss(price, in.time_left) +
                                              least(in.time_left - price, lost * std::exp(-in.wear * price)));
            for (const bool with : {false, true}) {
                in.gone = with ? lost : 0.0;
                HelixLoopSchedule plan;
                plan.set(in);
                const double loss = plan.best(now, in.time_left).loss;
                EXPECT_GE(loss, exact * (1.0 - 1e-9)) << price << " " << lost << " " << with;
                EXPECT_LT(loss, 1.05 * exact) << price << " " << lost << " " << with;
                excess[with ? 1 : 0] += loss / exact - 1.0;
            }
        }
    }
    in.gone = 0.0;
    std::cout << "loss above the least one, without and with the lost surface in the plan: " << 0.25 * excess[0] << " " << 0.25 * excess[1] << std::endl;
    EXPECT_LT(excess[1], excess[0]);
}

namespace {

/// The mission of a graph for HelixLookAhead, every pose sees `surface` at `centre` (body frame).
struct FlownMission {
    HelixLookAhead::Mission mission;
    Eigen::MatrixXd covariance;
    FlownMission(const HelixPoseGraph& graph, const Eigen::Vector2d& centre, double surface) {
        EXPECT_TRUE(graph.covariance(covariance));
        mission.poses = graph.poses();
        for (const HelixPlanarPose& p : graph.poses()) {
            mission.centres.push_back(p.apply(Eigen::Vector3d(centre.x(), centre.y(), 0.0)).head<2>());
            mission.surface.push_back(surface);
        }
        mission.covariance = [this](int i, int j) -> Eigen::Matrix3d { return covariance.block<3, 3>(3 * i, 3 * j); };
    }
};

Eigen::Matrix3d turnedBy(double yaw, const Eigen::Matrix3d& c) {
    Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
    turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(yaw).toRotationMatrix();
    return turn * c * turn.transpose();
}

}  // namespace

TEST(LookAhead, WithoutLoopsTheErrorsAreARandomWalk) {
    // A flight on a curve that goes on for 24 steps, as a graph without and
    // with an exact loop closure at its end.
    const HelixPlanarPose motion(0.6, 0.1, 0.12);
    const Eigen::Matrix3d odometry = Eigen::Vector3d(4e-4, 2e-4, 6e-5).asDiagonal();
    const Eigen::Vector2d centre(2.0, 0.5);
    const auto extend = [&](HelixPoseGraph& graph, int steps) {
        for (int k = 0; k < steps; ++k) {
            const int last = graph.size() - 1;
            graph.addPose(graph.pose(last).compose(motion));
            HelixPoseFactor f;
            f.from = last;
            f.to = last + 1;
            f.measurement = motion;
            f.information = odometry.inverse();
            graph.addFactor(f);
        }
    };
    const double yaw = 0.7;
    const HelixToleranceTable table(0.1);
    // The mission so far has nine steps: it starts again after its end.
    HelixPoseGraph so_far;
    so_far.addPose(HelixPlanarPose(3.0, 1.0, -0.4));
    extend(so_far, 9);
    const FlownMission flown(so_far, centre, 3.0);
    HelixLookAhead ahead;
    ahead.build(flown.mission, 1.0, 4.0, 6);
    ASSERT_FALSE(ahead.empty());
    const std::vector<double> sure = ahead.sure(yaw, Eigen::Matrix3d::Zero(), table);
    const std::vector<double> kept = ahead.kept(yaw, Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero(), table);
    ASSERT_EQ(sure.size(), 6U);
    ASSERT_EQ(kept.size(), 6U);
    for (const int entries : {1, 3, 6}) {
        std::vector<double> shares[2];
        for (const bool closed : {false, true}) {
            HelixPoseGraph graph;
            graph.addPose(HelixPlanarPose(1.0, -2.0, yaw));
            extend(graph, 4 * entries);
            if (closed) {
                HelixPoseFactor f;
                f.to = 4 * entries;
                f.measurement = graph.pose(0).between(graph.pose(f.to));
                f.information = 1e10 * Eigen::Matrix3d::Identity();
                graph.addFactor(f);
            }
            Eigen::MatrixXd covariance;
            ASSERT_TRUE(graph.covariance(covariance));
            const auto at = [&](int k) { return Eigen::Matrix3d(covariance.block<3, 3>(3 * k, 3 * k)); };
            for (int i = 0; i < entries; ++i) {
                const HelixPlanarPose& p = graph.pose(4 * i + 2);
                const Eigen::Vector2d c = Eigen::Vector2d(p.x, p.y) + Eigen::Rotation2Dd(p.yaw) * centre;
                shares[closed ? 1 : 0].push_back(table(helixPointCovariance(p, at(4 * i + 2), c)));
            }
            if (!closed) {
                const HelixLookAhead::Later later = ahead.later(4.0 * entries);
                const Eigen::Matrix3d there = at(4 * entries);
                EXPECT_NEAR(later.keep_xy, 1.0, 1e-3);
                EXPECT_NEAR(later.keep_yaw, 1.0, 1e-3);
                EXPECT_NEAR(later.add_xy, 0.5 * (there(0, 0) + there(1, 1)), 0.01 * later.add_xy);
                EXPECT_NEAR(later.add_yaw, there(2, 2), 0.01 * later.add_yaw);
            }
        }
        double mean = 0.0;
        for (int i = 0; i < entries; ++i) {
            EXPECT_NEAR(sure[static_cast<std::size_t>(i)], shares[0][static_cast<std::size_t>(i)], 1e-3);
            EXPECT_GE(shares[1][static_cast<std::size_t>(i)], shares[0][static_cast<std::size_t>(i)] - 1e-9);
            mean += shares[1][static_cast<std::size_t>(i)] / entries;
        }
        EXPECT_NEAR(kept[static_cast<std::size_t>(entries - 1)], mean, 2e-3) << entries;
    }
    // The longer the interval, the less comes back.
    EXPECT_LT(kept[5], kept[2]);
    EXPECT_GT(kept[5], sure[5]);
    // A pose that is uncertain now is worse, with and without the loop.
    const Eigen::Matrix3d now = Eigen::Vector3d(4e-3, 4e-3, 1e-4).asDiagonal();
    const std::vector<double> sure_worse = ahead.sure(yaw, now, table);
    const std::vector<double> kept_worse = ahead.kept(yaw, now, Eigen::Matrix3d::Zero(), table);
    for (std::size_t i = 0; i < sure.size(); ++i) {
        EXPECT_LT(sure_worse[i], sure[i]);
        EXPECT_LT(kept_worse[i], kept[i]);
    }
}

TEST(LookAhead, LoopsOnTheWayAsInTheMissionSoFar) {
    // A mission that closed loops on its way. The surface that is seen from now
    // on, against the joint covariance of the mission worked out by hand.
    std::mt19937 rng(8);
    std::normal_distribution<double> normal(0.0, 1.0);
    HelixPoseGraph graph;
    graph.addPose(HelixPlanarPose(0.5, -1.0, 0.3));
    const auto link = [&](int from, int to, const Eigen::Vector3d& information) {
        HelixPoseFactor f;
        f.from = from;
        f.to = to;
        f.measurement = graph.pose(from).between(graph.pose(to));
        f.information = information.asDiagonal();
        graph.addFactor(f);
    };
    for (int k = 1; k <= 36; ++k) {
        graph.addPose(graph.pose(k - 1).compose(HelixPlanarPose(0.7, 0.1 * normal(rng), 0.25 + 0.1 * normal(rng))));
        link(k - 1, k, Eigen::Vector3d(2.5e3, 4e3, 2e4));
    }
    HelixPoseGraph alone;
    copyGraph(graph, alone);
    for (const auto& [from, to] : {std::pair<int, int>{0, 14}, {6, 21}, {9, 30}, {17, 36}}) {
        link(from, to, Eigen::Vector3d(4e4, 2e4, 3e5));
    }
    const Eigen::Vector2d centre(1.8, -0.3);
    const FlownMission flown(graph, centre, 2.0);
    const HelixToleranceTable table(0.05);
    HelixLookAhead ahead;
    ahead.build(flown.mission, 1.0, 2.0, 3);
    const double yaw = -1.1;
    Eigen::Matrix3d now = Eigen::Vector3d(6e-3, 9e-3, 7e-4).asDiagonal();
    now(0, 1) = now(1, 0) = 2e-3;
    const Eigen::Matrix3d closed = Eigen::Vector3d(4e-5, 5e-5, 4e-6).asDiagonal();
    std::vector<double> sure = ahead.sure(yaw, now, table);
    std::vector<double> kept = ahead.kept(yaw, now, closed, table);
    ASSERT_EQ(sure.size(), 3U);
    double sure_sum[3] = {0.0, 0.0, 0.0};
    double kept_sum[3] = {0.0, 0.0, 0.0};
    double add_yaw = 0.0, keep_yaw = 0.0;
    for (int s = 0; s < 36; s += 6) {  // the six samples, none of which reaches the end
        // The whole map may be off by a tenth of a millimetre, so the first pose is not exactly known.
        const auto lever = [&](int k) {
            Eigen::Matrix3d j = Eigen::Matrix3d::Identity();
            j(0, 2) = -(graph.pose(k).y - graph.pose(s).y);
            j(1, 2) = graph.pose(k).x - graph.pose(s).x;
            return j;
        };
        const auto block = [&](int i, int j) -> Eigen::Matrix3d {
            return flown.mission.covariance(i, j) + lever(i) * Eigen::Vector3d(1e-8, 1e-8, 1e-10).asDiagonal() * lever(j).transpose();
        };
        const Eigen::Matrix3d start = turnedBy(graph.pose(s).yaw - yaw, now);
        const Eigen::Matrix3d inverse = block(s, s).inverse();
        const auto part = [&](int k) { return Eigen::Matrix3d(block(k, s) * inverse); };
        const auto joint = [&](int a, int b) {
            return Eigen::Matrix3d(part(a) * start * part(b).transpose() + block(a, b) - part(a) * block(s, b));
        };
        const auto share = [&](int k, const Eigen::Matrix3d& c) {
            const HelixPlanarPose& p = graph.pose(k);
            return table(helixPointCovariance(p, c, p.apply(Eigen::Vector3d(centre.x(), centre.y(), 0.0)).head<2>()));
        };
        for (int x = 0; x < 3; ++x) {
            const int end = s + 2 * (x + 1);
            sure_sum[x] += share(s + 2 * x + 1, joint(s + 2 * x + 1, s + 2 * x + 1)) / 6.0;
            // A loop that leaves the robot with `closed` is a measurement of its pose.
            const Eigen::Matrix3d before = joint(end, end);
            const Eigen::Matrix3d after = turnedBy(graph.pose(s).yaw - yaw, closed);
            const Eigen::Matrix3d gain = before.inverse() * (before - after) * before.inverse();
            for (int i = 0; i <= x; ++i) {
                const int k = s + 2 * i + 1;
                kept_sum[x] += share(k, joint(k, k) - joint(k, end) * gain * joint(end, k)) / (6.0 * (x + 1));
            }
        }
        // For later(): the error now as a displacement about the later place.
        const double keep = std::min(std::max((part(s + 6) * lever(s + 6).inverse())(2, 2), 0.0), 1.0);
        keep_yaw += keep / 6.0;
        add_yaw += (block(s + 6, s + 6)(2, 2) - keep * keep * block(s, s)(2, 2)) / 6.0;
    }
    for (int x = 0; x < 3; ++x) {
        EXPECT_NEAR(sure[static_cast<std::size_t>(x)], sure_sum[x], 4e-3) << x;
        EXPECT_NEAR(kept[static_cast<std::size_t>(x)], kept_sum[x], 4e-3) << x;
        EXPECT_GT(kept_sum[x], sure_sum[x]);
    }
    EXPECT_NEAR(ahead.later(6.0).add_yaw, add_yaw, 0.02 * add_yaw);
    EXPECT_LT(ahead.later(6.0).keep_yaw, 1.0);
    EXPECT_NEAR(ahead.later(6.0).keep_yaw, keep_yaw, 1e-3);
    // Without the loops the later surface is worse.
    const FlownMission plain(alone, centre, 2.0);
    HelixLookAhead walk;
    walk.build(plain.mission, 1.0, 2.0, 12);
    ahead.build(flown.mission, 1.0, 2.0, 12);
    const std::vector<double> sure_walk = walk.sure(yaw, now, table);
    const std::vector<double> kept_walk = walk.kept(yaw, now, closed, table);
    sure = ahead.sure(yaw, now, table);
    kept = ahead.kept(yaw, now, closed, table);
    EXPECT_GT(sure[11], sure_walk[11] + 0.02);
    EXPECT_GT(kept[11], kept_walk[11]);
}

TEST(UsablePlanner, FramesOfAMotion) {
    HelixUsablePlannerConfig config;
    const HelixUsablePlanner planner(config);
    const std::vector<Eigen::Vector2d> path = {{0.0, 0.0}, {3.0, 0.0}, {3.0, 4.0}};
    const std::vector<HelixPlanarPose> frames = planner.motionFrames(path, 0.0, 1.0);
    const double time = planner.motionTime(7.0, 1.0);
    EXPECT_NEAR(time, 2.12 + 7.0 / 2.32 + 1.0 / 2.35, 1e-9);
    ASSERT_EQ(frames.size(), 5U);  // 1 .. 5 s, it ends after 5.56 s
    EXPECT_NEAR(frames[0].x, 7.0 / time, 1e-9);
    EXPECT_NEAR(frames[0].yaw, 1.0 / time, 1e-9);
    EXPECT_NEAR(frames[2].x, 3.0, 1e-9);
    EXPECT_NEAR(frames[2].y, 21.0 / time - 3.0, 1e-9);
    // The camera does not wait for the motion: the last frame came 0.7 s before it.
    std::vector<double> shares;
    const std::vector<HelixPlanarPose> late = planner.motionFrames(path, 0.0, 1.0, 0.7, &shares);
    ASSERT_EQ(late.size(), 6U);  // 0.3 .. 5.3 s
    ASSERT_EQ(shares.size(), 6U);
    EXPECT_NEAR(late[0].x, 0.3 * 7.0 / time, 1e-9);
    EXPECT_NEAR(shares[5], 5.3 / time, 1e-9);
    // A turn on the spot.
    const std::vector<HelixPlanarPose> turn = planner.motionFrames({{1.0, 2.0}}, 3.0, -3.0);
    ASSERT_EQ(turn.size(), 2U);  // 1 and 2 s, it ends after 2.24 s
    EXPECT_NEAR(turn[1].yaw, helixWrapAngle(3.0 + 2.0 / planner.motionTime(0.0, helixWrapAngle(-6.0)) * helixWrapAngle(-6.0)), 1e-9);
    EXPECT_NEAR(turn[1].x, 1.0, 1e-9);
}

/// The robot flew 20 m down a corridor whose start has a rich view, with large
/// drift, and has a small gain ahead.
class CorridorFlight : public ::testing::Test {
protected:
    CorridorFlight() {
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
        }
        fly(backend);
        for (double x = 1.0; x < length; x += 1.0) {
            for (int h = 0; h < 8; ++h) {
                views.emplace_back();
                views.back().pose = HelixPlanarPose(x, 0.0, helixWrapAngle(h * M_PI / 4.0));
            }
        }
        ahead.pose = HelixPlanarPose(23.0, 0.0, 0.0);
        ahead.gain = 0.05;
        ahead.source = 0;
        much = ahead;
        much.gain = 50.0;
        behind = much;
        behind.pose = HelixPlanarPose(2.9, 0.0, 0.5 * M_PI);
        base.tolerance = 0.1;
        base.q_xy = 2e-3;
        base.q_psi = 1e-5;
    }

    static HelixLocalizerConfig loopsOnly() {
        HelixLocalizerConfig config;
        config.sequential = false;
        config.max_prior_xy = 5.0;
        return config;
    }
    void fly(HelixLocalizer& with) const {
        for (std::size_t k = 0; k < poses.size(); ++k) {
            with.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]),
                             Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), static_cast<double>(k), seen[k], poses[k]);
        }
    }
    HelixUsablePlanner start(const HelixUsablePlannerConfig& config) const {
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], z, static_cast<double>(k), seen[k]);
        }
        return planner;
    }

    const double z = 1.25;
    const double length = 24.0;
    const HelixOccupancy map = corridor(length, z);
    const HelixLocalizerConfig rules = loopsOnly();
    HelixLocalizer backend{rules};
    std::vector<HelixPlanarPose> poses;
    std::vector<HelixSurfelList> seen;
    std::vector<HelixMotionGoal> views;
    HelixMotionGoal ahead;
    HelixMotionGoal much;    ///< the same place with a lot to see
    HelixMotionGoal behind;  ///< the only wall that nobody has seen, near the start
    HelixUsablePlannerConfig base;
};

/// Another explorer hands over the goal that it flies next, without a gain. On
/// its way to more this may show little or nothing.
TEST_F(CorridorFlight, AnotherExplorerMayFlyThroughKnownSpace) {
    std::vector<double> delays[2];
    for (const double shows : {0.0, 1e-6, 0.002, 1.0}) {
        HelixUsablePlannerConfig config = base;
        config.judged = 1000;
        config.glance = false;
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], z, static_cast<double>(k), seen[k]);
            if (k == 0) {
                planner.noteFlown(ahead);  // the map grows from here on
            }
        }
        HelixMotionGoal host = ahead;
        host.pose = HelixPlanarPose(16.0, 0.0, M_PI);
        host.gain = -1.0;
        const auto gain = [&](const std::vector<HelixPlanarPose>& frames) {
            std::set<int> rooms;
            for (const HelixPlanarPose& f : frames) {
                if (std::sin(f.yaw) > 0.8) {
                    rooms.insert(static_cast<int>(std::floor(f.x)));
                }
            }
            return shows + 0.004 * static_cast<double>(rooms.size());
        };
        HelixUsablePlannerStats st;
        const std::vector<HelixMotionGoal> ranked =
            planner.rank(backend, map, poses.back(), z, {host}, views, &st, 0.0, 0.0, gain);
        const auto own = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source == 0; });
        ASSERT_TRUE(own != ranked.end());
        EXPECT_NEAR(own->delay, 0.0, 1e-9);
        // A second is worth the growth of the map, or more when the goal shows more.
        ASSERT_GT(st.rate, 0.0);
        const double rate = std::max(st.rate, st.kappa * own->gain / own->time);
        EXPECT_EQ(rate > st.rate, shows == 1.0);
        std::vector<HelixPlanarPose> alone = own->frames;
        alone.push_back(own->pose);
        int more = 0;
        for (const HelixMotionGoal& g : ranked) {
            if (g.source >= 0) {
                continue;
            }
            ASSERT_EQ(g.next, 0);  // the way back to the goal is part of the price
            std::vector<HelixPlanarPose> frames = g.frames;
            for (const HelixPlanarPose& f : planner.motionFrames({Eigen::Vector2d(g.pose.x, g.pose.y), Eigen::Vector2d(host.pose.x, 0.0)},
                                                                 g.pose.yaw, host.pose.yaw, std::fmod(g.time, 1.0))) {
                frames.push_back(f);
            }
            frames.push_back(host.pose);
            const double surface = st.kappa * (gain(frames) - gain(alone));
            EXPECT_NEAR(g.delay, g.time + g.time_next - own->time - surface / rate, 1e-6);
            more += surface > 0.0 ? 1 : 0;
            if (shows < 1e-3) {
                delays[shows > 0.0 ? 1 : 0].push_back(g.delay);
            }
        }
        EXPECT_GT(more, 5);
    }
    // Nothing and next to nothing are the same.
    ASSERT_EQ(delays[0].size(), delays[1].size());
    for (std::size_t i = 0; i < delays[0].size(); ++i) {
        EXPECT_NEAR(delays[0][i], delays[1][i], 1e-3);
    }
}

TEST_F(CorridorFlight, AnotherExplorerMayLeaveTheKnownSpace) {
    // No known-free path leads to its goal behind the end of the corridor. The
    // robot flies straight there, and after a look back it has to do so too.
    HelixMotionGoal host = ahead;
    host.pose = HelixPlanarPose(length + 2.0, 0.0, 0.0);
    host.gain = -1.0;
    const auto gain = [](const std::vector<HelixPlanarPose>&) { return 0.0; };
    for (const HelixGoalRule rule : {HelixGoalRule::USABLE, HelixGoalRule::DETOUR, HelixGoalRule::TRACE, HelixGoalRule::PARETO}) {
        HelixUsablePlannerConfig config = base;
        config.rule = rule;
        config.path_loops = rule != HelixGoalRule::PARETO;
        config.max_delay = 1000.0;
        config.judged = 1000;
        HelixUsablePlanner planner = start(config);
        planner.noteFlown(ahead);
        int looks = 0;
        for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, {host}, views, nullptr, 200.0, 0.0, gain)) {
            if (g.source >= 0) {
                EXPECT_NEAR(g.length, 4.0, 1e-9);
                continue;
            }
            ASSERT_EQ(g.next, 0) << helixGoalRuleName(rule);
            EXPECT_NEAR(g.length_next, length + 2.0 - g.pose.x, 1e-9);
            EXPECT_GT(g.delay, 0.0);
            ++looks;
        }
        EXPECT_GT(looks, 0) << helixGoalRuleName(rule);
    }
}

TEST_F(CorridorFlight, ATransitOfAnotherExplorerIsNoReasonToLookBack) {
    // The host shows nothing on its way. For a rule that weighs a loop against
    // the gain per second, a second is worth the growth of the map as well.
    HelixMotionGoal host = ahead;
    host.pose = HelixPlanarPose(16.0, 0.0, M_PI);
    host.gain = -1.0;
    const auto gain = [](const std::vector<HelixPlanarPose>&) { return 1e-9; };
    const auto start_flying = [&](double factor) {
        HelixUsablePlannerConfig config = base;
        config.rule = HelixGoalRule::TRACE;
        config.trace_factor = factor;
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            planner.addKeyframe(poses[k], z, static_cast<double>(k), seen[k]);
            if (k == 0) {
                planner.noteFlown(ahead);  // the map grows from here on
            }
        }
        return planner;
    };
    HelixUsablePlannerStats st;
    double worth = 0.0;
    {
        HelixUsablePlanner planner = start_flying(1.0);
        for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, {host}, views, &st, 0.0, 0.0, gain)) {
            worth = g.source < 0 ? std::max(worth, g.success * g.trace_drop) : worth;
        }
    }
    ASSERT_GT(worth, 0.0);
    ASSERT_GT(st.kappa, 0.0);
    const double growth = st.rate / st.kappa;  // of the map, in the unit of the gain
    EXPECT_GT(growth, 100.0 * st.gain_rate);
    for (const bool enough : {false, true}) {
        HelixUsablePlanner planner = start_flying((enough ? 1.01 : 0.99) * growth / worth);
        EXPECT_EQ(planner.rank(backend, map, poses.back(), z, {host}, views, nullptr, 0.0, 0.0, gain).front().source < 0, enough);
    }
}

TEST_F(CorridorFlight, TheToleranceDecidesBetweenExploringAndRevisiting) {
    const auto choose = [&](HelixGoalRule rule, double tolerance, HelixUsablePlannerStats& stats,
                            double time_left = 0.0, bool own_loops = true) {
        HelixUsablePlannerConfig config;
        config.own_loops = own_loops;
        config.rule = rule;
        config.tolerance = tolerance;
        config.q_xy = 2e-3;
        config.q_psi = 1e-5;
        config.wears_off = false;  // a mission with one look back
        HelixUsablePlanner planner = start(config);
        const std::vector<HelixMotionGoal> ranked =
            planner.rank(backend, map, poses.back(), z, {ahead}, views, &stats, time_left);
        EXPECT_FALSE(ranked.empty());
        for (std::size_t i = 1; i < ranked.size(); ++i) {
            EXPECT_GE(ranked[i - 1].score, ranked[i].score);
        }
        return ranked.front();
    };
    HelixUsablePlannerStats tight, loose, passive;
    const HelixMotionGoal a = choose(HelixGoalRule::USABLE, 0.1, tight, 30.0);
    const HelixMotionGoal b = choose(HelixGoalRule::USABLE, 3.0, loose, 30.0);
    const HelixMotionGoal c = choose(HelixGoalRule::PASSIVE, 0.1, passive, 30.0);
    EXPECT_LT(a.source, 0);  // back to the start
    EXPECT_GT(a.loops, 0);
    EXPECT_GT(a.value_old, 0.0);
    EXPECT_LT(a.pose.x, 6.0);
    EXPECT_EQ(b.source, 0);  // on to the new surface
    EXPECT_EQ(c.source, 0);
    EXPECT_LT(tight.usable_share, 0.8);
    EXPECT_GT(loose.usable_share, 0.99);
    // With 200 s left the way back to the start pays, with 4 s left nothing far can be reached.
    HelixUsablePlannerStats soon, late;
    const HelixMotionGoal d = choose(HelixGoalRule::USABLE, 0.1, soon, 4.0);
    const HelixMotionGoal e = choose(HelixGoalRule::USABLE, 0.1, late, 200.0);
    EXPECT_GT(d.pose.x, 15.0);
    EXPECT_LT(e.source, 0);
    EXPECT_LT(e.pose.x, 6.0);
    EXPECT_GT(late.loop_time, 10.0);  // there and back
    EXPECT_GT(late.loop_share, late.usable_share);
    EXPECT_LT(late.loop_due, 10.0);
    // When the errors grow like a random walk, a wider tolerance needs fewer loops.
    HelixUsablePlannerStats narrow, wide;
    choose(HelixGoalRule::USABLE, 0.1, narrow, 200.0, false);
    choose(HelixGoalRule::USABLE, 0.25, wide, 200.0, false);
    EXPECT_GT(narrow.loop_spacing, 0.0);
    EXPECT_GT(wide.loop_spacing, narrow.loop_spacing);
}

TEST_F(CorridorFlight, TheOfferAtHandIsOneOfTheLaterOnes) {
    // The offer that is there now is one of those of the later loops.
    HelixUsablePlannerConfig config = base;
    config.offer_stay = 5.0;
    config.explain = true;
    HelixUsablePlanner planner = start(config);
    const auto offerAt = [&](const HelixPlanarPose& robot) {
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, robot, z, {ahead}, views, nullptr, 200.0);
        const std::string all = planner.explainJson(ranked);
        const std::string key = "\"offer_now\": ";
        return std::stoi(all.substr(all.find(key) + key.size(), 2));
    };
    EXPECT_EQ(offerAt(poses.back()), 3);  // eight times the same one
    EXPECT_LT(offerAt(HelixPlanarPose(8.0, 0.0, 0.0)), 4);  // the cheaper half
    EXPECT_GT(offerAt(poses.back()), 2);  // the dearer ones again, five of the eight
    EXPECT_EQ(planner.schedule().input().stay, 5.0);
}

TEST_F(CorridorFlight, ATurnCostsCertainty) {
    // A turn costs certainty of the heading: two goals at one place, one of them 2 rad aside.
    HelixUsablePlannerConfig config;
    config.rule = HelixGoalRule::PASSIVE;
    config.q_xy = 2e-3;
    config.q_psi = 1e-5;
    config.q_turn = 1e-6;
    HelixMotionGoal aside = ahead;
    aside.pose.yaw = 2.0;
    const auto headingAt = [&](const HelixMotionGoal& goal) {
        return start(config).rank(backend, map, poses.back(), z, {goal}, {}, nullptr, 100.0).front().head(2, 2);
    };
    const double straight = headingAt(ahead), turned = headingAt(aside);
    EXPECT_GT(straight, 0.0);
    EXPECT_NEAR(turned - straight, 2.0 * config.q_turn, 0.1 * 2.0 * config.q_turn);
}

TEST_F(CorridorFlight, WithoutDriftTheExplorerDecides) {
    // Without drift the explorer's own order remains.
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
        HelixUsablePlanner planner = start(config);
        for (const HelixMotionGoal& g : planner.rank(exact, map, poses.back(), z, goals, views, nullptr, 100.0)) {
            if (g.source >= 0) {
                order[rule == HelixGoalRule::USABLE ? 1 : 0].push_back(g.source);
            }
        }
    }
    EXPECT_EQ(order[0].size(), 4U);
    EXPECT_EQ(order[0].front(), order[1].front());
}

TEST_F(CorridorFlight, EveryFrameIsATry) {
    // Every frame that sees an old place is a try of its own. A promise that
    // was not kept changes this little, some of them in a row show that the
    // back end finds no loops here, and one loop takes the doubt back.
    HelixUsablePlannerConfig config;
    config.q_xy = 2e-3;
    config.q_psi = 1e-5;
    config.judged = 1000;  // keep every revisit in the list
    HelixLocalizer flown(rules);
    fly(flown);
    HelixUsablePlanner planner = start(config);
    const HelixMotionGoal first = planner.rank(flown, map, poses.back(), z, {ahead}, views).front();
    ASSERT_LT(first.source, 0);
    ASSERT_GT(first.promised.size(), 0U);
    // The average over every set of loops that may close: what they bring back, and when.
    struct Average {
        double none = 1.0, value = 0.0, when = 0.0, all = 0.0, trace = 0.0, log_det = 0.0;
    };
    const HelixToleranceTable table(config.tolerance);
    const auto average = [&](const HelixMotionGoal& g) {
        const std::size_t n = g.promised.size();
        const auto with = [&](const std::vector<HelixPredictedLoop>& closed) {
            HelixAccuracyModel::Prediction out;
            planner.accuracy().predict(g.frames, g.odometry, closed, out);
            double sum = 0.0;
            for (int k = 0; k < planner.surface().size(); ++k) {
                sum += planner.surface().weight(k) *
                       table(helixPointCovariance(planner.surface().pose(k), out.marginals[static_cast<std::size_t>(k)],
                                                  planner.surface().centre(k)));
            }
            return sum;
        };
        const double now = with({});
        Average out;
        out.all = with(g.promised) - now;
        for (const HelixPredictedLoop& l : g.promised) {
            EXPECT_GE(l.overlap, config.min_overlap);
            out.none *= 1.0 - helixLoopChance(l.overlap);
        }
        for (unsigned set = 1; set < 1U << n; ++set) {
            double chance = 1.0, before = now, when = 0.0, parts = 0.0;
            std::vector<HelixPredictedLoop> closed;
            for (std::size_t l = 0; l < n; ++l) {
                const double p = helixLoopChance(g.promised[l].overlap);
                chance *= (set >> l) & 1U ? p : 1.0 - p;
                if ((set >> l) & 1U) {
                    closed.push_back(g.promised[l]);
                    const double after = with(closed);
                    when += std::max(after - before, 0.0) * g.times[static_cast<std::size_t>(g.promised[l].frame)];
                    parts += std::max(after - before, 0.0);
                    before = after;
                }
            }
            HelixAccuracyModel::Prediction end;
            planner.accuracy().predict(g.frames, g.odometry, closed, end);
            for (int k = 0; k < planner.surface().size(); ++k) {
                const Eigen::Matrix3d& after = end.marginals[static_cast<std::size_t>(k)];
                out.trace += chance * (planner.accuracy().marginal(k) - after).trace();
                out.log_det += chance * std::log(planner.accuracy().marginal(k).determinant() / after.determinant()) /
                               planner.surface().size();
            }
            out.value += chance * (before - now);
            out.when += parts > 0.0 ? chance * (before - now) * when / parts : 0.0;
        }
        out.when /= out.value;
        return out;
    };
    ASSERT_GT(first.promised.size(), 5U);
    ASSERT_LE(first.promised.size(), 13U);
    const Average of = average(first);
    std::printf("%zu loops promised: %.0f of %.0f units come back after %.2f s, the planner says %.0f after %.2f s\n",
                first.promised.size(), of.value, of.all, of.when, first.value_old, first.repaired);
    EXPECT_NEAR(first.success, (1.0 - of.none) / 1.001, 1e-12);
    EXPECT_NEAR(first.value_old, of.value, 0.05 * of.value);  // from 32 draws
    EXPECT_NEAR(first.repaired, of.when, 0.05 * of.when);
    EXPECT_LT(first.value_old, 0.98 * of.all);
    int few = 0, same = 0;
    HelixUsablePlannerConfig graph = config;
    graph.rule = HelixGoalRule::TRACE;
    HelixUsablePlanner by_trace = start(graph);
    by_trace.noteFlown(ahead);
    const std::vector<HelixMotionGoal> traced = by_trace.rank(flown, map, poses.back(), z, {ahead}, views);
    for (const HelixMotionGoal& g : planner.rank(flown, map, poses.back(), z, {ahead}, views)) {
        if (g.loops > 0) {
            // A loop never makes the pose at the goal less certain.
            const Eigen::Matrix3d gained = g.head - g.head_loops;
            EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(gained).eigenvalues().minCoeff(), -1e-9);
        }
        if (g.loops > 1 && g.promised.size() <= 4 && g.value_old > 1.0 && few < 20) {
            const Average exact = average(g);
            EXPECT_NEAR(g.value_old, exact.value / 1.001, 1e-6 * exact.value + 1e-3);
            EXPECT_NEAR(g.repaired, exact.when, 1e-3);
            EXPECT_EQ(g.trace_drop, 0.0);
            for (const HelixMotionGoal& t : traced) {
                if (t.source < 0 && t.pose.distanceTo(g.pose) < 1e-9 && std::fabs(helixWrapAngle(t.pose.yaw - g.pose.yaw)) < 1e-9) {
                    EXPECT_NEAR(t.trace_drop, exact.trace / (1.0 - exact.none), 1e-6 * exact.trace);
                    ++same;
                }
            }
            ++few;
        }
    }
    EXPECT_GT(few, 3);
    EXPECT_GT(same, 0);
    {
        HelixUsablePlannerConfig accurate = config;
        accurate.rule = HelixGoalRule::PARETO;
        accurate.path_loops = false;
        HelixUsablePlanner pareto = start(accurate);
        pareto.noteFlown(ahead);
        int compared = 0;
        for (const HelixMotionGoal& g : pareto.rank(flown, map, poses.back(), z, {ahead}, views)) {
            if (g.source < 0 && g.promised.size() <= 4 && compared < 5) {
                const Average exact = average(g);
                EXPECT_NEAR(g.trace_drop, exact.trace / (1.0 - exact.none), 1e-6 * exact.trace);
                EXPECT_NEAR(g.log_det_drop, exact.log_det / (1.0 - exact.none), 1e-3 * exact.log_det);  // of regular matrices
                ++compared;
            }
        }
        EXPECT_GT(compared, 0);
    }
    {
        // A loop that is sure brings back all of it.
        HelixUsablePlannerConfig certain = config;
        certain.may_fail = false;
        HelixUsablePlanner sure = start(certain);
        bool found = false;
        for (const HelixMotionGoal& g : sure.rank(flown, map, poses.back(), z, {ahead}, views)) {
            if (g.source < 0 && g.pose.x == first.pose.x && g.pose.yaw == first.pose.yaw) {
                EXPECT_NEAR(g.value_old, of.all, 1e-6 * of.all);
                found = true;
            }
        }
        EXPECT_TRUE(found);
    }
    ASSERT_EQ(first.times.size(), first.frames.size());
    EXPECT_NEAR(first.times.front(), 1.0, 1e-9);
    const auto again = [&]() {
        const std::vector<HelixMotionGoal> ranked = planner.rank(flown, map, poses.back(), z, {ahead}, views);
        const auto g = std::find_if(ranked.begin(), ranked.end(), [&](const HelixMotionGoal& r) {
            return r.source < 0 && r.pose.x == first.pose.x && r.pose.yaw == first.pose.yaw;
        });
        EXPECT_TRUE(g != ranked.end());
        return g != ranked.end() ? *g : first;
    };
    HelixMotionGoal g = first;
    double odds = 1e-3;
    for (int failed = 1; failed <= 4; ++failed) {
        planner.noteFlown(g);  // but the back end got no loop
        odds /= std::max(of.none, 1e-3);
        g = again();
        EXPECT_NEAR(g.success, (1.0 - of.none) / (1.0 + odds), 1e-6) << failed;
        EXPECT_NEAR(g.value_old, g.success / first.success * first.value_old, 1e-6 * first.value_old);
    }
    EXPECT_LT(g.success, 0.1);
    planner.noteFlown(g);
    flown.addKeyframe(poses.back().between(HelixPlanarPose(2.0, 0.0, M_PI)), Eigen::Vector3d(4e-2, 4e-2, 2e-4).asDiagonal(), 40.0,
                      seen[0], HelixPlanarPose(2.0, 0.0, M_PI));
    ASSERT_EQ(flown.loops().size(), 1U);
    planner.addKeyframe(HelixPlanarPose(2.0, 0.0, M_PI), z, 40.0, seen[0]);
    config.may_fail = false;
    for (const HelixMotionGoal& r : planner.rank(flown, map, poses.back(), z, {ahead}, views)) {
        EXPECT_TRUE(r.loops == 0 || r.success > 0.3);  // one view of it alone is worth a try again
    }
    HelixUsablePlanner sure = start(config);
    for (const HelixMotionGoal& r : sure.rank(backend, map, poses.back(), z, {ahead}, views)) {
        EXPECT_EQ(r.success, 1.0);
    }
}

TEST_F(CorridorFlight, OneClockForAllLoops) {
    // A loop at hand and one later are measured with the same clock: when it is
    // closed counts, not when the motion ends. So a loop costs less.
    HelixUsablePlannerConfig config;
    config.tolerance = 0.1;
    config.q_xy = 2e-3;
    config.q_psi = 1e-5;
    double loss[2] = {0.0, 0.0};
    for (const bool same : {false, true}) {
        config.same_clock = same;
        HelixUsablePlanner planner = start(config);
        HelixUsablePlannerStats st;
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {ahead}, views, &st, 200.0);
        const auto r = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source < 0; });
        ASSERT_TRUE(r != ranked.end());
        loss[same ? 1 : 0] = r->loss;
        for (const HelixLoopSchedule::Offer& o : planner.schedule().input().offers) {
            for (std::size_t i = 0; i < o.late.size(); ++i) {
                // It is closed on the way there, before the way back is over.
                EXPECT_EQ(o.late[i] < 0.0, same) << i;
                EXPECT_GE(o.late[i], -o.price[i]);
            }
        }
    }
    EXPECT_LT(loss[1], loss[0]);
}

TEST_F(CorridorFlight, WithoutRevisitsTheExplorerIsAlone) {
    // Without revisits only the explorer's goals are left.
    HelixUsablePlannerConfig config;
    config.tolerance = 0.1;
    config.revisit = false;
    HelixUsablePlanner planner = start(config);
    EXPECT_EQ(planner.rank(backend, map, poses.back(), z, {ahead}, views).size(), 1U);
}

TEST_F(CorridorFlight, TheOtherRulesLookBackWhenTheySaySo) {
    // The baselines look back when their own rule says so, whatever the new
    // surface is worth, and at most once between two goals of the explorer.
    // Those that fix only the time go where HELIX would go.
    HelixPlanarPose place;
    {
        HelixUsablePlanner planner = start(base);
        planner.rank(backend, map, poses.back(), z, {much}, views);
        planner.noteFlown(much);
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {much}, views);
        const auto first = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source < 0; });
        ASSERT_TRUE(first != ranked.end());
        place = first->pose;
    }
    struct Case {
        HelixGoalRule rule;
        double HelixUsablePlannerConfig::*key;
        double no;   // too patient to look back here
        double yes;
    };
    for (const Case& c : {Case{HelixGoalRule::TIMER, &HelixUsablePlannerConfig::interval, 22.0, 21.0},  // 21 keyframes
                          Case{HelixGoalRule::DETOUR, &HelixUsablePlannerConfig::max_delay, 1.0, 100.0},
                          Case{HelixGoalRule::THRESHOLD, &HelixUsablePlannerConfig::max_deviation, 0.5, 0.05},
                          Case{HelixGoalRule::TRACE, &HelixUsablePlannerConfig::trace_factor, 0.0, 1e9},
                          Case{HelixGoalRule::PARETO, &HelixUsablePlannerConfig::priority, 0.0, 1.0}}) {
        for (const bool look_back : {false, true}) {
            HelixUsablePlannerConfig config = base;
            config.rule = c.rule;
            config.path_loops = c.rule != HelixGoalRule::PARETO;
            config.*c.key = look_back ? c.yes : c.no;
            HelixUsablePlanner planner = start(config);
            // Nothing explored yet.
            const std::vector<HelixMotionGoal> goals{c.rule == HelixGoalRule::PARETO ? behind : much};
            EXPECT_EQ(planner.rank(backend, map, poses.back(), z, goals, views).front().source, 0);
            planner.noteFlown(goals.front());
            const HelixMotionGoal g = planner.rank(backend, map, poses.back(), z, goals, views).front();
            EXPECT_EQ(g.source < 0, look_back) << helixGoalRuleName(c.rule);
            if (g.source < 0) {
                EXPECT_GT(g.loops, 0);
                EXPECT_EQ(g.next, 0);  // and on to the explorer's goal
                if (c.rule == HelixGoalRule::TIMER || c.rule == HelixGoalRule::THRESHOLD) {
                    EXPECT_EQ(g.pose.x, place.x);  // the direction may differ, HELIX counts on later loops
                }
                planner.noteFlown(g);
                EXPECT_EQ(planner.rank(backend, map, poses.back(), z, goals, views).front().source, 0);
            }
        }
        HelixGoalRule named = HelixGoalRule::PASSIVE;
        EXPECT_TRUE(helixGoalRuleFromName(helixGoalRuleName(c.rule), named));
        EXPECT_EQ(named, c.rule);
    }
    HelixGoalRule rule = HelixGoalRule::PASSIVE;
    EXPECT_FALSE(helixGoalRuleFromName("best", rule));
}

TEST_F(CorridorFlight, TheCompromiseTakesTheNextOnTheTour) {
    // The compromise flies a loop only when it is next on the tour: from a goal
    // ahead the far places cost less at the end, a goal behind them leads there.
    // That goal looks at the only wall nobody has seen, so it closes no loop itself.
    std::vector<HelixMotionGoal> far;
    std::copy_if(views.begin(), views.end(), std::back_inserter(far), [](const HelixMotionGoal& g) { return g.pose.x < 10.0; });
    for (const HelixMotionGoal& goal : {much, behind}) {
        HelixUsablePlannerConfig config = base;
        config.rule = HelixGoalRule::PARETO;
        config.path_loops = false;
        config.priority = 1.0;
        HelixUsablePlanner planner = start(config);
        planner.noteFlown(goal);
        EXPECT_EQ(planner.rank(backend, map, poses.back(), z, {goal}, far).front().source < 0, goal.pose.x < 10.0);
    }
}

TEST_F(CorridorFlight, TheOtherRulesPlanNoLaterLoop) {
    // The rules that only say when to look back expect no later loop when they
    // choose the place. Between two goals of the explorer they look back once,
    // and so does HELIX when told to.
    for (const HelixGoalRule rule : {HelixGoalRule::USABLE, HelixGoalRule::TIMER, HelixGoalRule::DETOUR, HelixGoalRule::THRESHOLD}) {
        HelixUsablePlannerConfig config = base;
        config.rule = rule;
        config.interval = 1.0;
        config.max_delay = 100.0;
        config.max_deviation = 0.01;
        for (const bool twice : {true, false}) {
            config.twice = twice;
            HelixUsablePlanner planner = start(config);
            planner.rank(backend, map, poses.back(), z, {much}, views);
            planner.noteFlown(much);
            HelixUsablePlannerStats st;
            const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {much}, views, &st);
            EXPECT_EQ(planner.schedule().input().offers.empty(), rule != HelixGoalRule::USABLE);
            const auto look = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source < 0; });
            ASSERT_TRUE(look != ranked.end());
            EXPECT_TRUE(st.due);
            planner.noteFlown(*look);
            planner.rank(backend, map, poses.back(), z, {much}, views, &st);
            EXPECT_EQ(st.due, rule == HelixGoalRule::USABLE && twice);
        }
    }
}

TEST_F(CorridorFlight, ACheapDetourHasToBringSomething) {
    // A cheap detour that brings back next to nothing is not taken.
    const auto looks = [&](HelixGoalRule rule, double max_delay) {
        HelixUsablePlannerConfig config = base;
        config.rule = rule;
        config.interval = 1.0;
        config.max_delay = max_delay;
        HelixUsablePlanner planner = start(config);
        planner.rank(backend, map, poses.back(), z, {much}, views);
        planner.noteFlown(much);
        std::vector<HelixMotionGoal> out = planner.rank(backend, map, poses.back(), z, {much}, views);
        out.erase(std::remove_if(out.begin(), out.end(), [](const HelixMotionGoal& g) { return g.source >= 0; }), out.end());
        return out;
    };
    const std::vector<HelixMotionGoal> all = looks(HelixGoalRule::TIMER, 0.0);
    double most = 0.0;
    for (const HelixMotionGoal& g : all) {
        most = std::max(most, g.value_old);
    }
    std::size_t refused = 0;
    for (const HelixMotionGoal& limit : all) {
        const std::vector<HelixMotionGoal> taken = looks(HelixGoalRule::DETOUR, limit.delay + 1e-9);
        EXPECT_EQ(taken.size(), static_cast<std::size_t>(std::count_if(all.begin(), all.end(), [&](const HelixMotionGoal& g) {
            return g.delay <= limit.delay + 1e-9 && g.value_old >= 0.5 * most;
        })));
        refused += limit.value_old < 0.5 * most ? 1 : 0;
    }
    EXPECT_GT(all.size(), refused);
    EXPECT_GT(refused, 0U);
}

TEST_F(CorridorFlight, TheCompromiseMovesAlongTheFront) {
    // Between the ends the compromise moves along the front.
    double delay = -1.0;
    double drop = -1.0;
    for (const double priority : {0.0, 0.25, 0.5, 0.75, 1.0}) {
        HelixUsablePlannerConfig config = base;
        config.rule = HelixGoalRule::PARETO;
        config.path_loops = false;
        config.priority = priority;
        HelixUsablePlanner planner = start(config);
        planner.noteFlown(behind);
        const HelixMotionGoal g = planner.rank(backend, map, poses.back(), z, {behind}, views).front();
        EXPECT_GE(g.delay, delay);
        EXPECT_GE(g.success * g.log_det_drop, drop);
        delay = g.delay;
        drop = g.success * g.log_det_drop;
    }
}

TEST_F(CorridorFlight, TheOrderOfTheExplorerMayStay) {
    // With the explorer's own order only its best goal competes with a revisit.
    HelixUsablePlannerConfig config = base;
    config.rerank = false;
    HelixUsablePlanner planner = start(config);
    std::vector<HelixMotionGoal> goals;
    for (const auto& [x, gain] : {std::pair<double, double>{12.0, 0.4}, {23.0, 0.5}, {8.0, 0.1}}) {
        goals.push_back(ahead);
        goals.back().pose.x = x;
        goals.back().gain = gain;
        goals.back().source = static_cast<int>(goals.size()) - 1;
    }
    std::vector<int> order;
    for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, goals, views)) {
        if (g.source >= 0) {
            order.push_back(g.source);
        }
    }
    EXPECT_EQ(order, (std::vector<int>{1, 0, 2}));
}

TEST_F(CorridorFlight, AGoalThatTheExplorerLeavesIsNoOffer) {
    // A goal near the start sees the first wall again and shows a little less per
    // second than the best one. Only a robot that may choose it has a cheap loop there.
    HelixMotionGoal other = much;
    other.pose = HelixPlanarPose(2.0, 0.0, M_PI);  // its last frame is there
    other.source = 1;
    std::vector<double> offers;
    for (const bool rerank : {true, false}) {
        HelixUsablePlannerConfig config = base;
        config.rerank = rerank;
        HelixUsablePlanner planner = start(config);
        const double best = much.gain / planner.motionTime(1.0, 0.0);
        other.gain = 0.9 * best * planner.motionTime(20.0, M_PI);
        HelixUsablePlannerStats st;
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {much, other}, views, &st, 200.0);
        offers.push_back(st.loop_offer - st.loop_more);  // the cheapest one
        for (const HelixMotionGoal& g : ranked) {
            if (g.source == 1) {
                EXPECT_EQ(g.loops > 0, rerank);  // the other one is not judged
            }
        }
        if (!rerank) {
            EXPECT_NE(ranked.front().source, 1);
            EXPECT_EQ(ranked.back().source, 1);
        }
    }
    EXPECT_GT(offers[0], 0.0);
    EXPECT_GT(offers[1], 1.5 * offers[0]);
}

TEST_F(CorridorFlight, AGoalThatIsNotTheBestDelays) {
    // A goal that is not the best one delays the exploration by the time that it
    // takes longer for the same surface.
    std::vector<HelixMotionGoal> goals;
    for (const auto& [x, gain] : {std::pair<double, double>{12.0, 0.4}, {23.0, 0.5}, {8.0, 0.1}, {16.0, 0.2}, {10.0, 0.001}}) {
        goals.push_back(ahead);
        goals.back().pose.x = x;
        goals.back().gain = gain;
        goals.back().source = static_cast<int>(goals.size()) - 1;
    }
    HelixUsablePlanner planner = start(base);
    HelixUsablePlannerStats st;
    int seen_goals = 0;
    for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, goals, views, &st)) {
        if (g.source >= 0 && g.glance_time < 0.0) {
            EXPECT_NEAR(g.delay, g.time - g.gain / st.gain_rate, 1e-9);
            EXPECT_GE(g.delay, -1e-9);
            ++seen_goals;
        }
    }
    EXPECT_EQ(seen_goals, 5);
}

TEST_F(CorridorFlight, NewSurfaceShortensTheDelay) {
    // New surface that a revisit shows shortens its delay, as the explorer
    // counts it: here every metre with a frame that looks to the left.
    for (const double share : {1.0, 0.5}) {
        const auto gain = [](const std::vector<HelixPlanarPose>& frames) {
            std::set<int> rooms;
            for (const HelixPlanarPose& f : frames) {
                if (std::sin(f.yaw) > 0.8) {
                    rooms.insert(static_cast<int>(std::floor(f.x)));
                }
            }
            return 0.004 * static_cast<double>(rooms.size());
        };
        std::vector<HelixMotionGoal> lists[2];
        HelixUsablePlannerConfig config = base;
        config.judged = 1000;
        config.glance = false;
        config.look_share = share;
        for (const bool counted : {false, true}) {
            HelixUsablePlanner planner = start(config);
            lists[counted ? 1 : 0] = planner.rank(backend, map, poses.back(), z, {ahead}, views, nullptr, 0.0, 0.0,
                                                  counted ? HelixUsablePlanner::FramesGain(gain) : nullptr);
        }
        const HelixUsablePlanner planner(config);
        ASSERT_EQ(lists[0].size(), lists[1].size());
        const auto own = std::find_if(lists[0].begin(), lists[0].end(), [](const HelixMotionGoal& g) { return g.source == 0; });
        ASSERT_TRUE(own != lists[0].end());
        int credited = 0;
        for (const HelixMotionGoal& g : lists[1]) {
            const auto plain = std::find_if(lists[0].begin(), lists[0].end(), [&](const HelixMotionGoal& o) {
                return o.source == g.source && o.pose.x == g.pose.x && o.pose.yaw == g.pose.yaw;
            });
            ASSERT_TRUE(plain != lists[0].end());
            if (g.source >= 0) {
                EXPECT_EQ(g.delay, plain->delay);
                continue;
            }
            ASSERT_EQ(g.next, 0);
            EXPECT_NEAR(plain->delay, share * (g.time + g.time_next - own->time), 1e-9);
            // With the way on to the explorer's goal; that goal alone shows no room.
            std::vector<HelixPlanarPose> frames = g.frames;
            for (const HelixPlanarPose& f : planner.motionFrames({Eigen::Vector2d(g.pose.x, g.pose.y), Eigen::Vector2d(23.0, 0.0)},
                                                                 g.pose.yaw, 0.0, std::fmod(g.time, 1.0))) {
                frames.push_back(f);
            }
            EXPECT_NEAR(g.delay, plain->delay - share * gain(frames) / ahead.gain * own->time, 1e-6);
            credited += gain(frames) > 0.0 ? 1 : 0;
        }
        EXPECT_GT(credited, 5);
    }
}

TEST_F(CorridorFlight, TheMapHoldsOnToItsLargestConsistentPart) {
    // One bad step between two parts of the flight that are accurate in themselves.
    HelixLocalizer back_end(rules);
    double larger = 0.0, all = 0.0;
    HelixUsablePlanner planner = start(base);
    for (std::size_t k = 0; k < poses.size(); ++k) {
        const double q = k == 13 ? 0.1 : 1e-6;
        back_end.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]), Eigen::Vector3d(q, q, 1e-9).asDiagonal(),
                             static_cast<double>(k), seen[k], poses[k]);
        larger += k < 13 ? planner.surface().weight(static_cast<int>(k)) : 0.0;
        all += planner.surface().weight(static_cast<int>(k));
    }
    ASSERT_GT(larger, 0.55 * all);
    ASSERT_LT(larger, 0.8 * all);
    std::vector<double> share;
    for (const int passes : {0, 1, 2, 4, 40}) {
        HelixUsablePlannerConfig config = base;
        config.fit_passes = passes;
        HelixUsablePlannerStats st;
        planner = start(config);
        planner.rank(back_end, map, poses.back(), z, {ahead}, views, &st);
        share.push_back(st.usable_share);
    }
    for (std::size_t i = 1; i < share.size(); ++i) {
        EXPECT_GE(share[i], share[i - 1] - 1e-3);
    }
    EXPECT_LT(share.front(), 0.8 * larger / all);  // the best place for all of it suits neither part
    EXPECT_GT(share.back(), 0.98 * larger / all);
}

TEST_F(CorridorFlight, ALookShowsGapsThatNobodyAnnounced) {
    // The explorer counts little on the way back, and more comes than it said.
    const auto gain = [](const std::vector<HelixPlanarPose>& frames) { return 0.001 * static_cast<double>(frames.size()); };
    HelixUsablePlannerConfig config = base;
    config.glance = false;
    HelixUsablePlannerConfig without = config, trace = config;
    without.gaps = false;
    trace.rule = HelixGoalRule::TRACE;
    HelixUsablePlannerStats st;
    std::vector<HelixMotionGoal> lists[3];
    HelixMotionGoal look;
    double gaps = 0.0, rate = 0.0;
    int which = 0;
    for (const HelixUsablePlannerConfig& c : {config, without, trace}) {
        HelixUsablePlanner planner = start(c);
        HelixLocalizer back_end(rules);
        fly(back_end);
        double path = 20.0, seen_so_far = 0.0, time = 0.0;
        const double per_gain = static_cast<double>(planner.surface().units()) / planner.surface().size();
        const std::vector<HelixMotionGoal> first = planner.rank(back_end, map, poses.back(), z, {}, views, &st, 200.0, 0.0, gain);
        if (which == 0) {
            ASSERT_FALSE(first.empty());
            look = first.front();
            ASSERT_LT(look.source, 0);
            EXPECT_NEAR(look.shown, per_gain * gain(look.frames), 1e-9);
            EXPECT_GT(look.shown, 0.0);
        }
        EXPECT_EQ(st.gaps, 0.0);  // nobody knows before the first one
        for (const int frames : {2, 3}) {
            planner.noteFlown(look);
            const int before = planner.surface().units();
            for (int f = 0; f < frames; ++f) {
                const HelixPlanarPose pose(22.0, 0.1 * ++path - 2.1, M_PI / 2.0);
                HelixSurfelList surfels;
                addWall(pose, Eigen::Vector2d(6.0 + path, 0.8), Eigen::Vector2d(7.0 + path, 0.8), surfels);
                planner.addKeyframe(pose, z, path, surfels);
                back_end.addKeyframe(HelixPlanarPose(0.0, 0.1, 0.0), Eigen::Vector3d(2e-4, 2e-4, 1e-6).asDiagonal(), path, surfels, pose);
            }
            const double more = planner.surface().units() - before - look.shown;
            EXPECT_GT(more, 0.0);
            seen_so_far = 0.8 * seen_so_far + more;
            time = 0.8 * time + frames;
            lists[which] = planner.rank(back_end, map, planner.surface().pose(planner.surface().size() - 1), z, {ahead}, views, &st, 200.0, 0.0, gain);
            EXPECT_NEAR(st.gaps, c.gaps && c.rule == HelixGoalRule::USABLE ? seen_so_far / time : 0.0, 1e-9 * seen_so_far);
        }
        gaps = std::max(gaps, st.gaps);
        rate = per_gain * st.gain_rate;
        ++which;
    }
    // Every look costs less by the time in which the explorer sees as much.
    int looks = 0;
    for (const HelixMotionGoal& g : lists[0]) {
        const auto plain = std::find_if(lists[1].begin(), lists[1].end(), [&](const HelixMotionGoal& o) {
            return o.source == g.source && o.pose.x == g.pose.x && o.pose.yaw == g.pose.yaw;
        });
        if (plain == lists[1].end()) {
            continue;  // on one of the two lists only
        }
        EXPECT_NEAR(g.delay, plain->delay - (g.source < 0 ? gaps * g.time / rate : 0.0), 1e-6);
        EXPECT_NEAR(g.surface, plain->surface + (g.source < 0 ? gaps * g.time : 0.0), 1e-6 * g.surface);
        looks += g.source < 0 ? 1 : 0;
    }
    EXPECT_GT(looks, 5);
}

TEST_F(CorridorFlight, AGlanceIsCheaperThanAStop) {
    // On the way to a goal the camera turns to the end wall, which only the
    // first keyframe saw: cheaper than a stop, as good as one from there. The
    // goal shows little, so the two seconds for it cost little.
    HelixMotionGoal there = ahead;
    there.pose = HelixPlanarPose(1.0, 0.0, 0.0);
    there.gain = 0.3;
    const auto gain = [](const std::vector<HelixPlanarPose>& frames) { return frames.empty() ? 0.0 : 0.3; };
    // It looked from 4 m, so nothing between the end wall and the next keyframe is unknown.
    std::vector<HelixPlanarPose> places = poses;
    std::vector<HelixSurfelList> shown = seen;
    places[0].x = 4.0;
    shown[0].clear();
    addWall(places[0], Eigen::Vector2d(0.0, -0.8), Eigen::Vector2d(0.0, 0.8), shown[0]);
    addWall(places[0], Eigen::Vector2d(0.0, -0.8), Eigen::Vector2d(3.2, -0.8), shown[0]);
    addWall(places[0], Eigen::Vector2d(0.0, 0.8), Eigen::Vector2d(3.2, 0.8), shown[0]);
    HelixLocalizer from_there(rules);
    for (std::size_t k = 0; k < places.size(); ++k) {
        from_there.addKeyframe(k == 0 ? places[0] : places[k - 1].between(places[k]),
                               Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), static_cast<double>(k), shown[k], places[k]);
    }
    for (const HelixGoalRule rule : {HelixGoalRule::USABLE, HelixGoalRule::THRESHOLD}) {
        HelixUsablePlannerConfig config = base;
        config.rule = rule;
        config.look_share = 1.0;  // delays in plain seconds
        config.wears_off = false;  // a mission with one look back
        HelixUsablePlanner planner(config);
        for (std::size_t k = 0; k < places.size(); ++k) {
            planner.addKeyframe(places[k], z, static_cast<double>(k), shown[k]);
        }
        planner.noteFlown(there);
        HelixUsablePlannerStats st;
        const std::vector<HelixMotionGoal> ranked =
            planner.rank(from_there, map, places.back(), z, {there}, views, &st, 200.0, 0.0, gain);
        const HelixMotionGoal& g = ranked.front();
        EXPECT_EQ(st.glance_goals > 0, rule == HelixGoalRule::USABLE);  // the other rules stay as published
        if (rule != HelixGoalRule::USABLE) {
            continue;
        }
        EXPECT_EQ(g.source, 0);
        ASSERT_GE(g.glance_time, 0.0);
        EXPECT_LT(std::cos(g.glance_yaw), -0.5);  // the end wall is behind the robot, in view from a little aside too
        EXPECT_NEAR(g.time, planner.motionTime(21.0, 2.0 * std::fabs(g.glance_yaw)), 1e-6);
        EXPECT_NEAR(g.gain, there.gain, 1e-12);
        const auto look = std::find_if(g.frames.begin(), g.frames.end(), [&](const HelixPlanarPose& f) {
            return std::fabs(helixWrapAngle(f.yaw - g.glance_yaw)) < 1e-6;
        });
        ASSERT_TRUE(look != g.frames.end());
        EXPECT_LT(look->x, 4.0);  // the end wall is within the range of the camera
        const auto stop = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& r) { return r.source < 0; });
        ASSERT_TRUE(stop != ranked.end());
        EXPECT_LT(g.delay + 1.5, stop->delay);
        EXPECT_GT(g.value_old, 0.85 * stop->value_old);
        const auto plain = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& r) { return r.source == 0 && r.glance_time < 0.0; });
        ASSERT_TRUE(plain != ranked.end());
        EXPECT_GT(g.value_old, 1.5 * plain->value_old);
        // Its frames belong to a look back, those of the plain motion do not.
        for (const HelixMotionGoal& flown : {*plain, g}) {
            planner.noteFlown(flown);
            planner.addKeyframe(flown.frames.front(), z, 40.0, {});
            EXPECT_EQ(planner.lookedBack().back() != 0, flown.glance_time >= 0.0);
        }
    }
}

TEST_F(CorridorFlight, AClosedLoopBringsWhatItPromised) {
    // When the loop closes, the motion brings back what it promised.
    HelixLocalizer flown(rules);
    fly(flown);
    HelixUsablePlannerConfig config = base;
    config.path_loops = false;
    HelixUsablePlanner planner = start(config);
    HelixMotionGoal look;
    look.pose = HelixPlanarPose(2.0, 0.0, M_PI);
    HelixUsablePlannerStats st;
    const std::vector<HelixMotionGoal> ranked = planner.rank(flown, map, poses.back(), z, {ahead}, {look}, &st, 200.0);
    const auto r = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source < 0; });
    ASSERT_TRUE(r != ranked.end());
    EXPECT_EQ(st.came_old, 0.0);
    const double promised = r->value_old / r->success;
    EXPECT_NEAR(promised, r->usable_loops - st.usable_share * planner.surface().units(), 1e-6 * promised);
    flown.addKeyframe(poses.back().between(look.pose), Eigen::Vector3d(4e-2, 4e-2, 2e-4).asDiagonal(), 40.0, seen[0], look.pose);
    ASSERT_EQ(flown.loops().size(), 1U);
    planner.noteFlown(*r);
    planner.addKeyframe(look.pose, z, 40.0, seen[0]);
    planner.rank(flown, map, look.pose, z, {ahead}, {look}, &st, 180.0);
    EXPECT_GT(promised, 500.0);
    EXPECT_NEAR(st.came_old, promised, 0.15 * promised);
    planner.rank(flown, map, look.pose, z, {ahead}, {look}, &st, 180.0);  // and nothing more without a new frame
    EXPECT_NEAR(st.came_old, 0.0, 1e-6);
}

TEST_F(CorridorFlight, AStepIsAsTheBackEndMakesIt) {
    // A step is as accurate as the back end makes it.
    HelixUsablePlanner planner = start(base);
    HelixUsablePlannerStats st;
    planner.rank(backend, map, poses.back(), z, {ahead}, views, &st);
    EXPECT_NEAR(st.step_share, 1.0, 1e-6);
    HelixLocalizerConfig matched = rules;
    matched.sequential = true;
    HelixLocalizer with(matched);
    for (std::size_t k = 0; k < poses.size(); ++k) {
        with.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]),
                         Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), static_cast<double>(k), seen[k], poses[k]);
    }
    HelixUsablePlanner other = start(base);
    other.rank(with, map, poses.back(), z, {ahead}, views, &st);
    EXPECT_GT(st.step_share, 0.2);
    EXPECT_LT(st.step_share, 0.9);
}

TEST_F(CorridorFlight, TheDriftFollowsTheTime) {
    // Between loops the pose drifts as much as in the same time of the mission
    // so far, here one step a second, and not by the metre of this motion.
    HelixUsablePlannerConfig config = base;
    config.own_loops = false;
    HelixUsablePlanner planner = start(config);
    const std::vector<HelixMotionGoal> ranked =
        planner.rank(backend, map, poses.back(), z, {ahead}, {}, nullptr, 200.0);
    ASSERT_EQ(ranked.size(), 1U);
    ASSERT_EQ(ranked[0].loops, 0);
    EXPECT_NEAR(ranked[0].length, 1.0, 0.2);
    EXPECT_GT(ranked[0].time, 2.4);
    const Eigen::Matrix3d now = planner.accuracy().marginal(planner.accuracy().size() - 1);
    EXPECT_NEAR(ranked[0].head(2, 2) - now(2, 2), 1e-5 * ranked[0].time, 2e-6);
}

TEST_F(CorridorFlight, ALoopHasTheErrorsOfTheSubmap) {
    // A predicted loop has the errors of the submap, as in the back end.
    HelixLocalizerConfig sharp = rules;
    sharp.submap_error = false;
    HelixLocalizer without(sharp);
    HelixUsablePlanner planner;
    for (std::size_t k = 0; k < poses.size(); ++k) {
        without.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]),
                            Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(), static_cast<double>(k), seen[k],
                            poses[k]);
        planner.addKeyframe(poses[k], z, static_cast<double>(k), seen[k]);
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

TEST_F(CorridorFlight, ARevisitCostsItsDetour) {
    // A revisit costs its detour: little when the next goal of the explorer
    // lies on the other side of the old place, the way there and back when
    // the goal lies ahead.
    HelixUsablePlannerConfig config;
    config.q_xy = 2e-3;
    config.q_psi = 1e-5;
    const auto detour = [&](const HelixPlanarPose& next, bool on) {
        config.detour = on;
        HelixUsablePlanner planner = start(config);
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

TEST_F(CorridorFlight, ARevisitThatKeepsFailingLosesItsValue) {
    // A revisit that keeps failing loses its value: the back end finds no
    // loop, so the goal falls behind the explorer's one.
    HelixUsablePlannerConfig config;
    config.q_xy = 2e-3;
    config.q_psi = 1e-5;
    HelixUsablePlanner planner = start(config);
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

/// The number or the list of numbers after `name` in what explainJson() says.
std::vector<double> numbersOf(const std::string& json, const std::string& name) {
    std::vector<double> out;
    const std::size_t at = json.find("\"" + name + "\": ");
    if (at == std::string::npos) {
        return out;
    }
    const std::size_t from = at + name.size() + 4;
    std::istringstream in(json.substr(json[from] == '[' ? from + 1 : from));
    double value = 0.0;
    char next = ',';
    while (next == ',' && in >> value >> next) {
        out.push_back(value);
    }
    return out;
}

TEST_F(CorridorFlight, OnlyTheLoopsOfTheExplorerGoOn) {
    const HelixPlanarPose back(2.0, 0.0, M_PI);
    std::vector<HelixUsablePlanner> planners;
    for (const int flown : {0, 1}) {  // on the way of the explorer, or as a revisit
        planners.push_back(start(base));
        planners.back().rank(backend, map, poses.back(), z, {ahead}, views, nullptr, 204.0);
        HelixMotionGoal motion;
        motion.pose = back;
        motion.source = flown == 0 ? 0 : -1;
        planners.back().noteFlown(motion);
        planners.back().addKeyframe(back, z, 40.0, seen[0]);
    }
    backend.addKeyframe(poses.back().between(back), Eigen::Vector3d(4e-2, 4e-2, 2e-4).asDiagonal(), 40.0, seen[0], back);
    ASSERT_EQ(backend.loops().size(), 1U);
    double later[2];
    for (std::size_t i = 0; i < planners.size(); ++i) {
        planners[i].rank(backend, map, back, z, {ahead}, views, nullptr, 200.0);
        const std::vector<double>& kept = planners[i].schedule().input().kept;
        later[i] = kept.empty() ? 0.0 : kept.back();
    }
    EXPECT_GT(later[0], later[1] + 0.02);
}

TEST_F(CorridorFlight, WaitingMakesALoopNoBetter) {
    // A look back that comes later starts from a pose that has drifted on, as
    // it did in six stretches of the mission so far.
    HelixUsablePlannerConfig config = base;
    config.explain = true;
    HelixUsablePlanner planner = start(config);
    const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {ahead}, views, nullptr, 80.0);
    const std::string why = planner.explainJson(ranked);
    const std::vector<double> fade = numbersOf(why, "fade");
    const std::vector<double> step = numbersOf(why, "step");
    ASSERT_FALSE(step.empty());
    ASSERT_EQ(fade.size(), 21U);
    EXPECT_NEAR(step[0], 4.0, 1e-9);
    EXPECT_EQ(fade[0], 1.0);
    for (std::size_t i = 1; i < fade.size(); ++i) {
        EXPECT_LE(fade[i], fade[i - 1]);
        EXPECT_GE(fade[i], 0.0);
    }
    EXPECT_LT(fade.back(), 0.9);
    // One of the revisits is the loop that comes later. No loop has been closed
    // yet, so the drift is that of the whole graph.
    const HelixToleranceTable table(config.tolerance);
    const HelixAccuracyModel& model = planner.accuracy();
    const int last = model.size() - 1;
    double nearest = 1.0;
    for (const HelixMotionGoal& g : ranked) {
        if (g.source >= 0 || g.loops == 0) {
            continue;
        }
        const auto back = [&](const Eigen::Vector3d& drift) {
            std::vector<Eigen::Matrix3d> odometry = g.odometry;
            odometry.front().diagonal() += drift;
            HelixAccuracyModel::Prediction out;
            model.predict(g.frames, odometry, g.promised, out);
            double sum = 0.0;
            for (int k = 0; k <= last; ++k) {
                const Eigen::Vector2d centre = planner.surface().centre(k);
                sum += planner.surface().weight(k) *
                       (table(helixPointCovariance(planner.surface().pose(k), out.marginals[static_cast<std::size_t>(k)], centre)) -
                        table(helixPointCovariance(planner.surface().pose(k), model.marginal(k), centre)));
            }
            return sum;
        };
        const double now = back(Eigen::Vector3d::Zero());
        double worst = 0.0, before = 1.0;
        for (const int entry : {1, 2, 4}) {  // 4, 8 and 16 s, the last one beyond half of the mission
            const int length = std::min(4 * entry, last / 2);
            double mean = 0.0;
            for (int c = 0; c < 6; ++c) {
                const int from = (last - length) * c / 5;
                const Eigen::Matrix3d r = model.relativeCovariance(from, from + length);
                const double xy = 0.5 * (r(0, 0) + r(1, 1));
                mean += std::max(back(4.0 * entry / length * Eigen::Vector3d(xy, xy, r(2, 2))), 0.0) / now / 6.0;
            }
            before = std::min(before, mean);
            worst = std::max(worst, std::fabs(fade[static_cast<std::size_t>(entry)] - before));
        }
        nearest = std::min(nearest, worst);
    }
    EXPECT_LT(nearest, 1e-6);
}

TEST_F(CorridorFlight, AGlanceTurnsAndShowsLess) {
    HelixMotionGoal there = ahead;
    there.pose = HelixPlanarPose(12.0, 0.0, 0.0);
    there.gain = 0.5;
    // A frame that looks back does not see what it would see ahead.
    const auto gain = [](const std::vector<HelixPlanarPose>& frames) {
        return 0.5 - 0.02 * static_cast<double>(std::count_if(frames.begin(), frames.end(), [](const HelixPlanarPose& f) {
                         return std::cos(f.yaw) < 0.5;
                     }));
    };
    std::map<std::pair<double, double>, double> more[2];  // variance of the heading at the goal that a glance adds
    int less = 0;
    for (const int turns : {0, 1}) {
        HelixUsablePlannerConfig config = base;
        config.q_turn = turns * 1e-6;  // far below the other noise of these steps
        config.judged = 1000;
        HelixUsablePlanner planner = start(config);
        planner.noteFlown(there);
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {there}, views, nullptr, 200.0, 0.0, gain);
        const auto plain = std::find_if(ranked.begin(), ranked.end(), [](const HelixMotionGoal& g) { return g.source == 0 && g.glance_time < 0.0; });
        ASSERT_TRUE(plain != ranked.end());
        for (const HelixMotionGoal& g : ranked) {
            if (g.source != 0 || g.glance_time < 0.0) {
                continue;
            }
            more[turns][{g.glance_time, g.glance_yaw}] = g.head(2, 2) - plain->head(2, 2);
            std::vector<HelixPlanarPose> frames = g.frames;
            frames.push_back(g.pose);
            EXPECT_NEAR(g.gain, std::max(there.gain + gain(frames) - gain({there.pose}), 0.0), 1e-9);
            less += g.gain < there.gain - 1e-6 ? 1 : 0;
            // With one goal its gain in its time is the best rate.
            EXPECT_NEAR(g.delay, plain->delay + g.time - plain->time + (plain->gain - g.gain) / plain->gain * plain->time, 1e-6);
        }
    }
    int glances = 0;
    for (const auto& [look, variance] : more[1]) {
        const auto without = more[0].find(look);
        if (without != more[0].end()) {
            const double turn = 2.0 * std::fabs(look.second);  // there and back, the goal looks as the robot does
            EXPECT_NEAR(variance - without->second, 1e-6 * turn, 0.1e-6 * turn);
            ++glances;
        }
    }
    EXPECT_GT(glances, 0);
    EXPECT_GT(less, 0);
}

TEST_F(CorridorFlight, ALoopOnTheWayRepairsLater) {
    // It delays nothing, but the old place is at the end of the way.
    HelixUsablePlannerConfig config = base;
    config.offer_effect = false;
    HelixUsablePlanner planner = start(config);
    HelixMotionGoal behind = ahead;
    behind.pose = HelixPlanarPose(1.0, 0.0, M_PI);
    planner.rank(backend, map, poses.back(), z, {behind}, views, nullptr, 200.0);
    ASSERT_EQ(planner.schedule().input().offers.size(), 8U);
    for (const HelixLoopSchedule::Offer& o : planner.schedule().input().offers) {
        EXPECT_NEAR(o.price.front(), 0.0, 1e-9);
        EXPECT_GT(o.late.front(), 5.0);
    }
}

TEST_F(CorridorFlight, AnOldPlaceCostsMoreThanAYoungOne) {
    // What it costs to see a place that is at least so old, worked out from the
    // list of all motions, is what the later loops cost.
    // A piece of wall across the corridor locates the robot 8 s ago as the end
    // wall did at the start.
    addWall(poses[12], Eigen::Vector2d(16.0, -0.8), Eigen::Vector2d(16.0, -0.2), seen[12]);
    HelixLocalizer flown_past(rules);
    fly(flown_past);
    HelixUsablePlannerConfig config = base;
    config.judged = 100000;
    config.glance = false;
    config.offer_effect = false;
    const HelixToleranceTable table(config.tolerance);
    const int last = static_cast<int>(poses.size()) - 1;
    const auto priceOf = [&](const HelixUsablePlanner& planner, const std::vector<HelixMotionGoal>& ranked, double age) {
        double least = std::numeric_limits<double>::infinity();
        for (const HelixMotionGoal& g : ranked) {
            // Of the k oldest places that it sees, one closes a loop that locates the robot.
            std::vector<HelixPredictedLoop> seen_old = g.promised;
            std::stable_sort(seen_old.begin(), seen_old.end(), [](const HelixPredictedLoop& a, const HelixPredictedLoop& b) {
                return a.keyframe < b.keyframe;
            });
            double fails = 1.0, exact = 0.0;
            for (const HelixPredictedLoop& l : seen_old) {
                if (last - l.keyframe < age) {
                    break;
                }
                fails *= 1.0 - helixLoopChance(l.overlap);
                const HelixPlanarPose from = planner.accuracy().pose(l.keyframe).between(g.frames[static_cast<std::size_t>(l.frame)]);
                const Eigen::Vector2d ahead_of(from.x + 2.0 * std::cos(from.yaw), from.y + 2.0 * std::sin(from.yaw));
                EXPECT_NEAR(config.surface.range, 4.0, 1e-9);
                exact = std::max(exact, table(helixPointCovariance(from, (l.information + 1e-3 * Eigen::Matrix3d::Identity()).inverse(), ahead_of)));
                const double works = exact * (1.0 - fails) / 1.001;
                if (works >= 0.5) {
                    least = std::min(least, std::max(g.delay, 0.0) / works);
                }
            }
        }
        return least;
    };
    HelixUsablePlanner planner = start(config);
    const std::vector<HelixMotionGoal> ranked = planner.rank(flown_past, map, poses.back(), z, {ahead}, views, nullptr, 80.0);
    const HelixLoopSchedule::Input in = planner.schedule().input();
    EXPECT_NEAR(in.step, 4.0, 1e-9);
    ASSERT_EQ(in.offers.size(), 8U);
    double before = 0.0;
    for (std::size_t i = 0; i < 26; ++i) {
        // The mission is 20 s old. Beyond half of that the price grows on in proportion,
        // up to 100 s, the age of its start when it ends.
        const double after = 4.0 * static_cast<double>(i);
        double price = priceOf(planner, ranked, std::min(after, 10.0)) * std::max(after / 10.0, 1.0);
        price = before = std::max(price, before);
        double chance = 0.0;
        for (const HelixLoopSchedule::Offer& o : in.offers) {
            ASSERT_EQ(o.price.size(), 26U);
            EXPECT_NEAR(o.price[i], price, 1e-9 * price) << after;
            chance += o.chance;
        }
        EXPECT_NEAR(chance, 1.0, 1e-9);
    }
    EXPECT_GT(in.offers[0].price[3], in.offers[0].price[2] + 5.0);  // the start is farther away than the piece of wall
    // The next decision, from another place: half of the later loops cost what
    // they would from there. Not when the robot got there by a look back,
    // because later loops start from goals of the explorer. Without offers the
    // ones after this decision count, and without the rise every age the same.
    struct Case {
        bool revisit, offers, rise;
    };
    for (const Case& c : {Case{false, true, true}, {true, true, true}, {false, false, true}, {false, true, false}}) {
        HelixUsablePlannerConfig other = config;
        other.offers = c.offers;
        other.offer_rise = c.rise;
        HelixUsablePlanner second = start(other);
        HelixUsablePlannerStats st;
        const std::vector<HelixMotionGoal> one = second.rank(flown_past, map, poses.back(), z, {ahead}, views, &st, 80.0);
        const auto flown = std::find_if(one.begin(), one.end(), [&](const HelixMotionGoal& g) { return (g.source < 0) == c.revisit; });
        ASSERT_TRUE(flown != one.end());
        second.noteFlown(*flown);
        const std::vector<HelixMotionGoal> two = second.rank(flown_past, map, HelixPlanarPose(8.0, 0.0, 0.0), z, {ahead}, views, &st, 80.0);
        const std::vector<HelixLoopSchedule::Offer>& later = second.schedule().input().offers;
        ASSERT_EQ(later.size(), c.offers ? 8U : 1U);
        for (std::size_t i = 0; i < 3; ++i) {
            const double age = c.rise ? 4.0 * static_cast<double>(i) : st.loop_since;
            const double from_far = priceOf(second, one, age), from_here = priceOf(second, two, age);
            EXPECT_LT(from_here, from_far - 1.0);
            const double tight = c.rise ? 1e-9 : 0.02;  // since when is told in whole keyframes
            if (!c.offers) {
                EXPECT_NEAR(later[0].price[i], from_here, tight * from_far);
            } else {
                // The first decision counts in any case, it was made at the start of the mission.
                EXPECT_NEAR(later.front().price[i], c.revisit ? from_far : from_here, tight * from_far) << c.rise << " " << i;
                EXPECT_NEAR(later.back().price[i], from_far, tight * from_far) << c.rise << " " << i;
            }
        }
        EXPECT_EQ(later.front().price.front() == later.front().price.back(), !c.rise);
    }
}

TEST_F(CorridorFlight, NothingToLookBackAtIsNoPrice) {
    // The first decision comes before there is an old place, and later loops
    // cost what the second one says.
    std::vector<HelixLoopSchedule::Offer> offers[2];
    for (const bool early : {false, true}) {
        HelixUsablePlanner planner(base);
        HelixLocalizer young(rules);
        for (std::size_t k = 0; k < poses.size(); ++k) {
            if (early && k == 3) {
                planner.rank(young, map, poses[2], z, {ahead}, views, nullptr, 97.0);
                EXPECT_TRUE(planner.schedule().input().offers.empty());
            }
            planner.addKeyframe(poses[k], z, static_cast<double>(k), seen[k]);
            young.addKeyframe(k == 0 ? poses[0] : poses[k - 1].between(poses[k]), Eigen::Vector3d(2e-3, 2e-3, 1e-5).asDiagonal(),
                              static_cast<double>(k), seen[k], poses[k]);
        }
        planner.rank(backend, map, poses.back(), z, {ahead}, views, nullptr, 80.0);
        offers[early ? 1 : 0] = planner.schedule().input().offers;
    }
    ASSERT_EQ(offers[0].size(), 8U);
    ASSERT_EQ(offers[1].size(), 8U);
    for (std::size_t k = 0; k < 8; ++k) {
        EXPECT_TRUE(std::isfinite(offers[0][k].price[2]));
        EXPECT_EQ(offers[0][k].price, offers[1][k].price) << k;
    }
}

TEST_F(CorridorFlight, ALaterLoopThatDoesMoreCostsMore) {
    // The cheapest look sees a small piece of wall 8 s back. The end wall at the
    // start brings back more, for more time. A later loop that does the same
    // costs that much more than the offers, whatever they are.
    addWall(poses[12], Eigen::Vector2d(16.0, -0.8), Eigen::Vector2d(16.0, -0.2), seen[12]);
    HelixLocalizer flown_past(rules);
    fly(flown_past);
    std::vector<HelixLoopSchedule::Offer> later[2];
    HelixUsablePlannerStats st[2];
    std::vector<HelixMotionGoal> ranked;
    for (const bool effect : {false, true}) {
        HelixUsablePlannerConfig config = base;
        config.judged = 100000;
        config.glance = false;
        config.offer_effect = effect;
        config.loops_wear = false;  // else the plan has the cheapest look in mind for later as well
        HelixUsablePlanner planner = start(config);
        ranked = planner.rank(flown_past, map, poses.back(), z, {ahead}, views, &st[effect ? 1 : 0], 80.0);
        later[effect ? 1 : 0] = planner.schedule().input().offers;
    }
    EXPECT_EQ(st[0].loop_more, 0.0);
    EXPECT_GT(st[1].loop_more, 1.0);
    ASSERT_EQ(later[0].size(), later[1].size());
    for (std::size_t k = 0; k < later[0].size(); ++k) {
        for (std::size_t i = 0; i < later[0][k].price.size(); ++i) {
            EXPECT_NEAR(later[1][k].price[i], later[0][k].price[i] + st[1].loop_more, 1e-9);
        }
    }
    // It is one of the looks at hand, at its own price.
    EXPECT_TRUE(std::any_of(ranked.begin(), ranked.end(), [&](const HelixMotionGoal& g) {
        return g.loops > 0 && std::fabs(std::max(g.delay, 0.0) / g.success - st[1].loop_offer) < 1e-6;
    }));
}

TEST_F(CorridorFlight, ALookIsDueWhenWaitingHasCostAsMuch) {
    // The robot flies on and closes no loop. Every keyframe has an account, how
    // long it has waited and how much of this time it was usable. What a look
    // back would pay adds up until it has reached the price, then it is due.
    HelixUsablePlannerConfig config = base;
    config.balance = 2;
    config.wears_off = false;
    config.glance = config.path_loops = config.may_fail = false;
    config.judged = 100000;
    const HelixToleranceTable table(config.tolerance);
    const double mission = 70.0;
    HelixUsablePlanner planner(config);
    HelixLocalizer flown(rules);
    std::vector<double> waited, held, before;
    HelixPlanarPose last;
    const auto fly = [&](const HelixPlanarPose& pose, const HelixSurfelList& sees, double sigma) {
        const double path = planner.surface().size();
        flown.addKeyframe(path < 1.0 ? pose : last.between(pose), Eigen::Vector3d(sigma * sigma, sigma * sigma, 1e-5).asDiagonal(),
                          path, sees, pose);
        planner.addKeyframe(pose, z, path, sees);
        last = pose;
    };
    HelixUsablePlannerStats st;
    /// Rank, and check every look by hand. Returns the most that a look at the end wall pays, and whether one is due.
    const auto rank = [&](int passed) {
        const double left = mission - planner.surface().size();
        const std::vector<HelixMotionGoal> ranked = planner.rank(flown, map, last, z, {ahead}, views, &st, left);
        const HelixAccuracyModel& model = planner.accuracy();
        const auto share = [&](int k, const Eigen::Matrix3d& marginal) {
            return table(helixPointCovariance(planner.surface().pose(k), marginal, planner.surface().centre(k)));
        };
        const std::size_t known = waited.size();
        for (int k = 0; k < model.size(); ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            const double now = share(k, model.marginal(k));
            if (i < known) {
                waited[i] += passed;
                held[i] += passed * before[i];
            } else {
                waited.push_back(model.size() - 1 - k);
                held.push_back(waited.back() * now);
                before.push_back(0.0);
            }
            held[i] = std::max(held[i], waited[i] * now);
            before[i] = now;
        }
        double most = 0.0;
        bool due = false;
        int looks = 0;
        for (const HelixMotionGoal& g : ranked) {
            if (g.source >= 0 || g.loops == 0) {
                continue;
            }
            HelixAccuracyModel::Prediction then;
            model.predict(g.frames, g.odometry, g.promised, then);
            double owed = 0.0;
            for (int k = 0; k < model.size(); ++k) {
                const std::size_t i = static_cast<std::size_t>(k);
                const double counts = waited[i] > left ? left / waited[i] : 1.0;
                owed += planner.surface().weight(k) * counts * std::max(share(k, then.marginals[i]) * waited[i] - held[i], 0.0);
            }
            EXPECT_NEAR(g.owed, owed, 1e-6 * (1.0 + owed));
            EXPECT_GE(g.missed, 0.0);
            EXPECT_EQ(g.success, 1.0);
            const double stop = std::min(g.delay, left);
            // The rate falls to zero at the end of the mission.
            const auto to_come = [&](double time) { return 0.5 * st.rate * time * time / left; };
            const double price = st.usable_share * stop * (to_come(left) - to_come(0.5 * stop));
            due = due || owed + left * g.missed >= price;
            most = g.pose.x < 5.0 ? std::max(most, owed) : most;
            ++looks;
        }
        EXPECT_EQ(ranked.front().source < 0, due);
        return std::make_pair(most, due);
    };
    for (std::size_t k = 0; k <= 12; ++k) {
        fly(poses[k], seen[k], 0.045);
    }
    rank(0);
    planner.noteFlown(ahead);  // which shows little, so a delay costs little
    HelixSurfelList little;
    addWall(poses[13], Eigen::Vector2d(poses[13].x + 2.8, -0.8), Eigen::Vector2d(poses[13].x + 3.0, -0.8), little);
    fly(poses[13], little, 0.045);
    // It waits where it is, so nothing changes but the time.
    double paid = rank(1).first;
    int first = -1;
    for (int second = 1; second <= 20; ++second) {
        fly(last, HelixSurfelList(), 1e-4);
        const std::pair<double, bool> now = rank(1);
        EXPECT_GT(now.first, paid);
        paid = now.first;
        first = now.second && first < 0 ? second : first;
    }
    EXPECT_GT(first, 1);
    EXPECT_LT(first, 20);
    // Once it has looked at the end wall, this is paid.
    fly(HelixPlanarPose(2.0, 0.0, M_PI), seen[0], 0.2);
    ASSERT_EQ(flown.loops().size(), 1U);
    EXPECT_LT(rank(1).first, 0.2 * paid);
}

TEST_F(CorridorFlight, FarPlacesAreThinnedAndNotForgotten) {
    // Four looks for every metre and direction are more than it can judge.
    std::vector<HelixMotionGoal> dense;
    for (double x = 0.6; x < length; x += 0.25) {
        for (int h = 0; h < 8; ++h) {
            dense.emplace_back();
            dense.back().pose = HelixPlanarPose(x, 0.0, helixWrapAngle(h * M_PI / 4.0));
        }
    }
    HelixUsablePlannerConfig config = base;
    config.judged = 100000;
    config.glance = false;
    int looks[2];
    double first[2] = {100.0, 100.0};
    for (const bool thin : {false, true}) {
        config.max_views = thin ? 240 : 100000;
        HelixUsablePlanner planner = start(config);
        HelixUsablePlannerStats st;
        for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, {ahead}, dense, &st, 200.0)) {
            first[thin ? 1 : 0] = g.source < 0 ? std::min(first[thin ? 1 : 0], g.pose.x) : first[thin ? 1 : 0];
        }
        looks[thin ? 1 : 0] = st.revisit_views;
    }
    EXPECT_GT(looks[0], 700);
    EXPECT_LE(looks[1], 240);
    EXPECT_GT(looks[1], 120);
    EXPECT_LT(first[1], first[0] + 2.0);  // 240 looks at the nearest places would end 17 m earlier
}

TEST_F(CorridorFlight, TheEffectOfALookBackWearsOff) {
    // It leaves some keyframes better off than others. Later loops even this
    // out, and the rate at which they did so far is the one to expect.
    double limit = 0.0;
    for (const bool wears_off : {true, false}) {
        HelixLocalizer flown(rules);
        fly(flown);
        HelixUsablePlannerConfig config = base;
        config.wears_off = wears_off;
        HelixUsablePlanner planner = start(config);
        HelixUsablePlannerStats st;
        HelixPlanarPose last = poses.back();
        const auto flyTo = [&](const HelixPlanarPose& pose, int source, const HelixSurfelList& sees, double sigma) {
            HelixMotionGoal goal;
            goal.pose = pose;
            goal.source = source;
            planner.noteFlown(goal);
            const double path = 20.0 + planner.surface().size();
            flown.addKeyframe(last.between(pose), Eigen::Vector3d(sigma * sigma, sigma * sigma, 1e-2 * sigma * sigma).asDiagonal(), path, sees, pose);
            planner.addKeyframe(pose, z, path, sees);
            last = pose;
        };
        const HelixToleranceTable table(base.tolerance);
        const auto rank = [&] {
            planner.rank(flown, map, last, z, {ahead}, views, &st, 300.0 - planner.surface().size());
            EXPECT_EQ(planner.schedule().input().wear, st.wear);
            std::vector<double> lost;
            for (int k = 0; k < planner.surface().size(); ++k) {
                lost.push_back(1.0 - table(helixPointCovariance(planner.surface().pose(k), planner.accuracy().marginal(k), planner.surface().centre(k))));
            }
            return lost;
        };
        rank();
        const double usual = wears_off ? 3.0 / 300.0 : 0.0;
        EXPECT_NEAR(st.wear, usual, 1e-12);
        EXPECT_GT(st.loop_limit, 1.2 * limit);  // so a look back may cost less
        limit = st.loop_limit;
        flyTo(HelixPlanarPose(2.0, 0.0, M_PI), -1, seen[0], 0.2);
        ASSERT_EQ(flown.loops().size(), 1U);
        const std::vector<double> after = rank();
        EXPECT_NEAR(st.wear, usual, 1e-12);
        double weights = 0.0, mean = 0.0, made = 0.0;
        for (std::size_t k = 0; k < after.size(); ++k) {
            weights += planner.surface().weight(static_cast<int>(k));
            mean += planner.surface().weight(static_cast<int>(k)) * after[k];
        }
        mean /= weights;
        std::vector<double> effect;
        for (std::size_t k = 0; k < after.size(); ++k) {
            effect.push_back(planner.surface().weight(static_cast<int>(k)) * (after[k] - mean));
            made += effect.back() * (after[k] - mean);
        }
        ASSERT_GT(made, 0.0);
        // A look at a place halfway, then a frame that brings nothing.
        double time = 0.0;
        for (const int source : {-1, 0}) {
            flyTo(HelixPlanarPose(source < 0 ? 12.0 : 12.01, 0.0, 0.0), source, seen[10], 1e-3);
            const std::vector<double> now = rank();
            double left = 0.0;
            for (std::size_t k = 0; k < effect.size(); ++k) {
                left += effect[k] * now[k];
            }
            EXPECT_LT(left, made);
            time += left;
            EXPECT_NEAR(st.wear, wears_off ? (made - left + config.wear_start * made * usual) / (time + config.wear_start * made) : 0.0, 1e-9);
        }
    }
}

TEST_F(CorridorFlight, TheMapGoesOnToGrowAsItDid) {
    // Before the first motion the best goal says how fast, then the surface of
    // the last motions of the explorer in their time. A look back does not count.
    HelixMotionGoal look = ahead;
    look.source = -1;
    look.gain = 0.0;
    for (const bool explore_rate : {true, false}) {
        HelixUsablePlannerConfig config = base;
        config.explore_rate = explore_rate;
        HelixUsablePlanner planner = start(config);
        HelixLocalizer back_end(rules);
        fly(back_end);
        HelixUsablePlannerStats st;
        HelixMotionGoal goal = ahead;
        planner.rank(back_end, map, poses.back(), z, {goal}, views, &st, 200.0);
        const double first = st.rate;
        goal.gain *= 2.0;
        planner.rank(back_end, map, poses.back(), z, {goal}, views, &st, 200.0);
        EXPECT_GT(first, 0.0);
        EXPECT_NEAR(st.rate, 2.0 * first, 1e-9 * first);
        double grown = 0.0, time = 0.0, path = 20.0;
        int flown = 0;
        for (const int frames : {3, 1, -2, 2}) {  // the third one is a look
            planner.noteFlown(frames < 0 ? look : goal);
            const int before = planner.surface().units();
            for (int f = 0; f < std::abs(frames); ++f) {
                const HelixPlanarPose pose(22.0 + 0.1 * ++flown, 0.0, M_PI / 2.0);
                HelixSurfelList surfels;
                addWall(pose, Eigen::Vector2d(26.0 + flown, 0.8), Eigen::Vector2d(27.0 + flown, 0.8), surfels);
                path += 0.1;
                planner.addKeyframe(pose, z, path, surfels);
                back_end.addKeyframe(HelixPlanarPose(0.1, 0.0, 0.0), Eigen::Vector3d(2e-4, 2e-4, 1e-6).asDiagonal(), path, surfels, pose);
            }
            if (frames > 0 || !explore_rate) {
                grown = 0.8 * grown + (planner.surface().units() - before);
                time = 0.8 * time + std::abs(frames);
            }
            planner.rank(back_end, map, planner.surface().pose(planner.surface().size() - 1), z, {goal}, views, &st, 200.0);
            EXPECT_GT(grown, 0.0);
            EXPECT_NEAR(st.rate, grown / time, 1e-9 * st.rate);
            EXPECT_EQ(planner.schedule().input().rate, st.rate);
        }
    }
}

TEST_F(CorridorFlight, TheGainOfAHostIsCounted) {
    // A goal without a gain gets the one of its frames and the view at its end.
    HelixMotionGoal unknown = ahead;
    unknown.gain = -1.0;
    const auto gain = [](const std::vector<HelixPlanarPose>& frames) { return 0.1 * static_cast<double>(frames.size()); };
    HelixUsablePlanner planner = start(base);
    int found = 0;
    for (const HelixMotionGoal& g : planner.rank(backend, map, poses.back(), z, {unknown}, views, nullptr, 200.0, 0.0, gain)) {
        if (g.source == 0 && g.glance_time < 0.0) {
            EXPECT_NEAR(g.gain, 0.1 * static_cast<double>(g.frames.size() + 1), 1e-9);
            ++found;
        }
    }
    EXPECT_EQ(found, 1);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
