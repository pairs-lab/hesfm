/**
 * @file test_helix_usable.cpp
 * @brief Unit tests of the usable map and of the planner that ranks motions
 *        by usable map per second.
 */

#include "hesfm/helix_usable_map.h"
#include "hesfm/helix_loop_forecast.h"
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
    std::vector<Eigen::Matrix3d> now;
    for (int k = 0; k <= 90; ++k) {
        now.push_back(model.marginal(k));
    }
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
        EXPECT_NEAR(forecast.usable(), usable(now), 1e-9 * usable(now));
        std::vector<HelixPlanarPose> frames;
        std::vector<Eigen::Matrix3d> odometry;
        HelixPlanarPose at = model.pose(90);
        for (int f = 0; f < 1 + motion % 6; ++f) {
            at = at.compose(HelixPlanarPose(uniform(rng), 0.2 * normal(rng), 0.5 * normal(rng)));
            frames.push_back(at);
            Eigen::Matrix3d c = Eigen::Vector3d(1e-4 + 1e-3 * uniform(rng), 1e-4 + 1e-3 * uniform(rng), 1e-5 + 1e-4 * uniform(rng)).asDiagonal();
            c(0, 1) = c(1, 0) = 5e-5;
            odometry.push_back(c);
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
        forecast.begin(frames, odometry, loops, prepared);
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
            HelixLoopForecast::Outcome out;
            forecast.close(prepared, of, out);
            left_out += static_cast<int>(of.size()) - truth.loops;
            ASSERT_EQ(static_cast<int>(out.closed.size()), truth.loops);
            const double sum = usable(truth.marginals);
            EXPECT_NEAR(out.usable, sum, 1e-9 * sum);
            double owed = 0.0, late = 0.0;
            for (std::size_t k = 0; k < weights.size(); ++k) {
                if (weights[k] > 0.0) {
                    const double p = table(helixPointCovariance(model.pose(static_cast<int>(k)), truth.marginals[k], centres[k]));
                    owed += truth.loops > 0 ? std::max(slope[k] * p - zero[k], 0.0) : 0.0;
                    late += truth.loops > 0 ? recent[k] * p : 0.0;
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
    const auto choose = [&](HelixGoalRule rule, double tolerance, HelixUsablePlannerStats& stats, double time_left,
                            bool new_surface = true) {
        HelixUsablePlannerConfig config = base;
        config.rule = rule;
        config.tolerance = tolerance;
        config.new_surface = new_surface;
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
    const HelixMotionGoal a = choose(HelixGoalRule::USABLE, 0.1, tight, 100.0);
    const HelixMotionGoal b = choose(HelixGoalRule::USABLE, 3.0, loose, 100.0);
    const HelixMotionGoal c = choose(HelixGoalRule::PASSIVE, 0.1, passive, 100.0);
    EXPECT_LT(a.source, 0);  // back to the start
    EXPECT_GT(a.loops, 0);
    EXPECT_GT(a.value_old, 0.0);
    EXPECT_LT(a.pose.x, 6.0);
    EXPECT_GT(tight.loop_owed, tight.loop_price);
    EXPECT_EQ(b.source, 0);  // on to the new surface
    EXPECT_EQ(c.source, 0);
    EXPECT_LT(tight.usable_share, 0.8);
    EXPECT_GT(loose.usable_share, 0.99);
    // With 4 s left nothing far can be reached. With 300 s left the delay costs
    // more than the old surface has so far, but the new surface that no look
    // brings back any more is lost for all this time.
    HelixUsablePlannerStats soon, early, lost;
    EXPECT_GT(choose(HelixGoalRule::USABLE, 0.1, soon, 4.0).pose.x, 15.0);
    EXPECT_EQ(choose(HelixGoalRule::USABLE, 0.1, early, 300.0, false).source, 0);
    EXPECT_LT(early.loop_owed, early.loop_price);
    EXPECT_LT(choose(HelixGoalRule::USABLE, 0.1, lost, 300.0).source, 0);
    EXPECT_GT(lost.loop_owed, lost.loop_price);
    EXPECT_GT(lost.lost, 0.0);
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
    // The average over every set of loops that may close.
    struct Average {
        double none = 1.0, value = 0.0, all = 0.0, trace = 0.0, log_det = 0.0;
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
            double chance = 1.0;
            std::vector<HelixPredictedLoop> closed;
            for (std::size_t l = 0; l < n; ++l) {
                const double p = helixLoopChance(g.promised[l].overlap);
                chance *= (set >> l) & 1U ? p : 1.0 - p;
                if ((set >> l) & 1U) {
                    closed.push_back(g.promised[l]);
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
            out.value += chance * (with(closed) - now);
        }
        return out;
    };
    ASSERT_GT(first.promised.size(), 5U);
    ASSERT_LE(first.promised.size(), 13U);
    const Average of = average(first);
    std::printf("%zu loops promised: %.0f of %.0f units come back, the planner says %.0f\n", first.promised.size(), of.value,
                of.all, first.value_old);
    EXPECT_NEAR(first.success, (1.0 - of.none) / 1.001, 1e-12);
    EXPECT_NEAR(first.value_old, of.value, 0.05 * of.value);  // from 32 draws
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
        HelixUsablePlannerConfig config = base;
        config.patience = 0.0;  // every look is due
        HelixUsablePlanner planner = start(config);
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
                    EXPECT_EQ(g.pose.x, place.x);
                    EXPECT_EQ(g.pose.yaw, place.yaw);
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

TEST_F(CorridorFlight, TheOtherRulesLookBackOnceBetweenTwoGoals) {
    // And so does HELIX when told to.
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

TEST_F(CorridorFlight, TheGoalsThatTheExplorerLeavesAreNotJudged) {
    // A goal near the start sees the first wall again and shows a little less per
    // second than the best one. Only a robot that may choose it has a cheap loop there.
    HelixMotionGoal other = much;
    other.pose = HelixPlanarPose(2.0, 0.0, M_PI);  // its last frame is there
    other.source = 1;
    for (const bool rerank : {true, false}) {
        HelixUsablePlannerConfig config = base;
        config.rerank = rerank;
        HelixUsablePlanner planner = start(config);
        const double best = much.gain / planner.motionTime(1.0, 0.0);
        other.gain = 0.9 * best * planner.motionTime(20.0, M_PI);
        const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {much, other}, views, nullptr, 200.0);
        for (const HelixMotionGoal& g : ranked) {
            if (g.source == 1) {
                EXPECT_EQ(g.loops > 0, rerank);
            }
        }
        EXPECT_TRUE(rerank || ranked.front().source != 1);
    }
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
    // first keyframe saw: cheaper than a stop, almost as good as one from there.
    HelixMotionGoal there = ahead;
    there.pose = HelixPlanarPose(1.0, 0.0, 0.0);
    there.gain = 1.0;
    const auto gain = [](const std::vector<HelixPlanarPose>& frames) { return frames.empty() ? 0.0 : 1.0; };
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
        config.patience = 0.0;  // every look is due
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

TEST_F(CorridorFlight, TheDriftFollowsTheWay) {
    HelixUsablePlanner planner = start(base);
    const std::vector<HelixMotionGoal> ranked = planner.rank(backend, map, poses.back(), z, {ahead}, {}, nullptr, 200.0);
    ASSERT_EQ(ranked.size(), 1U);
    ASSERT_EQ(ranked[0].loops, 0);
    const double way = ranked[0].length;
    EXPECT_NEAR(way, 1.0, 0.2);
    const Eigen::Matrix3d more = ranked[0].head - planner.accuracy().marginal(planner.accuracy().size() - 1);
    EXPECT_NEAR(more(0, 0), base.q_xy * way + base.q_psi * way * way * way / 3.0, 1e-9);
    EXPECT_NEAR(more(2, 2), base.q_psi * way, 1e-9);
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

TEST_F(CorridorFlight, ALookIsDueWhenWaitingHasCostAsMuch) {
    // The robot flies on and closes no loop. Every keyframe has an account, how
    // long ago it was taken and how much of this time it was usable. What a look
    // back would pay adds up until it has reached the price, then it is due. New
    // surface that no look brings back any more counts for the time to come.
    HelixUsablePlannerConfig config = base;
    config.glance = false;
    config.judged = 100000;
    const HelixToleranceTable table(config.tolerance);
    const double mission = 70.0;
    HelixUsablePlanner planner(config);
    HelixLocalizer flown(rules);
    std::vector<double> age, held, before;
    HelixPlanarPose last;
    const auto fly = [&](const HelixPlanarPose& pose, const HelixSurfelList& sees, double sigma) {
        const double path = planner.surface().size();
        flown.addKeyframe(path < 1.0 ? pose : last.between(pose), Eigen::Vector3d(sigma * sigma, sigma * sigma, 1e-5).asDiagonal(),
                          path, sees, pose);
        planner.addKeyframe(pose, z, path, sees);
        last = pose;
    };
    HelixUsablePlannerStats st;
    int several = 0, final_ones = 0, since = 0;
    /// Rank, and check every look by hand. Returns the most that a look at the end wall pays, and whether one is due.
    const auto rank = [&](int passed) {
        const double left = mission - planner.surface().size();
        const std::vector<HelixMotionGoal> ranked = planner.rank(flown, map, last, z, {ahead}, views, &st, left);
        const HelixAccuracyModel& model = planner.accuracy();
        const auto share = [&](int k, const Eigen::Matrix3d& marginal) {
            return table(helixPointCovariance(planner.surface().pose(k), marginal, planner.surface().centre(k)));
        };
        const std::size_t known = age.size();
        for (int k = 0; k < model.size(); ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            const double now = share(k, model.marginal(k));
            if (i < known) {
                age[i] += passed;
                held[i] += passed * before[i];
            } else {
                age.push_back(model.size() - 1 - k);
                held.push_back(age.back() * now);
                before.push_back(0.0);
            }
            held[i] = std::max(held[i], age[i] * now);
            before[i] = now;
        }
        double recent = 0.0, saved_most = 0.0;
        for (int k = since; k < model.size(); ++k) {
            recent += planner.surface().weight(k);
        }
        for (const HelixMotionGoal& g : ranked) {
            saved_most = g.source < 0 && g.loops > 0 ? std::max(saved_most, g.recent) : saved_most;
        }
        const double lost = std::max(recent - saved_most, 0.0);
        EXPECT_NEAR(st.lost, lost, 1e-6 * (1.0 + recent));
        final_ones += lost > 1.0 ? 1 : 0;
        double most = 0.0, best = -1e9, own = 0.0;
        bool due = false;
        for (const HelixMotionGoal& g : ranked) {
            if (g.source >= 0 || g.loops == 0) {
                own = g.source >= 0 ? g.score : own;
                continue;
            }
            // The rate falls to zero at the end of the mission.
            const double price = st.usable_share * std::min(g.delay, left) * 0.5 * st.rate * left;
            EXPECT_NEAR(g.price, price, 1e-6 * price);
            const auto lasts = [&](double time) { return std::max(-std::expm1(-st.wear * time) / st.wear, 0.0); };
            const bool now = g.success * (g.owed + lasts(left) * lost) >= price;
            due = due || now;
            best = now ? std::max(best, g.score) : best;
            most = g.pose.x < 5.0 ? std::max(most, g.owed) : most;
            if (g.promised.size() > 5) {
                continue;  // the planner does not go through all sets
            }
            // The average over the sets of its loops.
            double owed = 0.0, back = 0.0, some = 0.0, saved = 0.0;
            for (unsigned set = 1; set < 1U << g.promised.size(); ++set) {
                double chance = 1.0;
                std::vector<HelixPredictedLoop> closed;
                for (std::size_t l = 0; l < g.promised.size(); ++l) {
                    const bool in = ((set >> l) & 1U) != 0;
                    chance *= in ? helixLoopChance(g.promised[l].overlap) : 1.0 - helixLoopChance(g.promised[l].overlap);
                    if (in) {
                        closed.push_back(g.promised[l]);
                    }
                }
                HelixAccuracyModel::Prediction then;
                model.predict(g.frames, g.odometry, closed, then);
                some += chance;
                for (int k = 0; k < model.size(); ++k) {
                    const std::size_t i = static_cast<std::size_t>(k);
                    const double p = share(k, then.marginals[i]), w = planner.surface().weight(k);
                    owed += chance * w * std::max(p * age[i] - held[i], 0.0);
                    back += chance * w * (p - before[i]);
                    saved += k >= since ? chance * w * p : 0.0;
                }
            }
            const auto sure = [&](const Eigen::Matrix3d& head) {  // of new surface half the camera range ahead
                const Eigen::Vector2d ahead_of(g.pose.x + 0.5 * config.surface.range * std::cos(g.pose.yaw),
                                               g.pose.y + 0.5 * config.surface.range * std::sin(g.pose.yaw));
                return table(helixPointCovariance(g.pose, head, ahead_of));
            };
            EXPECT_NEAR(g.recent, saved / some, 1e-6 * (1.0 + recent));
            several += g.promised.size() > 1 ? 1 : 0;
            EXPECT_NEAR(g.owed, owed / some, 1e-6 * (1.0 + owed));
            const double more = recent * (sure(g.head_loops) - sure(g.head));
            const double worth = (lasts(left - g.time) * g.success * (back / some + more) - price) / left;
            EXPECT_NEAR(g.score + (now ? 0.0 : 1e9), worth, 1e-6 * (1.0 + std::fabs(worth)));
        }
        EXPECT_EQ(ranked.front().source < 0, best > own);
        return std::make_pair(most, due);
    };
    for (std::size_t k = 0; k <= 12; ++k) {
        fly(poses[k], seen[k], 0.045);
    }
    rank(0);
    planner.noteFlown(ahead);  // which shows a little, so a delay has a price
    HelixSurfelList little;
    addWall(poses[13], Eigen::Vector2d(poses[13].x + 2.8, -0.8), Eigen::Vector2d(poses[13].x + 3.9, -0.8), little);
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
    EXPECT_GT(several, 5);
    // Once it has looked at the end wall, this is paid.
    HelixMotionGoal look;
    look.pose = HelixPlanarPose(2.0, 0.0, M_PI);
    planner.noteFlown(look);
    fly(look.pose, seen[0], 0.2);
    ASSERT_EQ(flown.loops().size(), 1U);
    since = planner.surface().size();
    EXPECT_LT(rank(1).first, 0.2 * paid);
    // It flies on with much drift. A look back now saves less of the new surface than an earlier one would have.
    for (int k = 1; k <= 3; ++k) {
        const HelixPlanarPose next(2.0 + k, 0.0, 0.0);
        HelixSurfelList fresh;
        addWall(next, Eigen::Vector2d(next.x + 1.0, -2.0), Eigen::Vector2d(next.x + 3.0, -2.0), fresh);
        fly(next, fresh, 0.2);
    }
    ASSERT_EQ(flown.loops().size(), 1U);
    final_ones = 0;
    rank(3);
    EXPECT_GT(final_ones, 0);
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
            std::vector<double> lost;
            for (int k = 0; k < planner.surface().size(); ++k) {
                lost.push_back(1.0 - table(helixPointCovariance(planner.surface().pose(k), planner.accuracy().marginal(k), planner.surface().centre(k))));
            }
            return lost;
        };
        rank();
        const double usual = wears_off ? 3.0 / 300.0 : 0.0;
        EXPECT_NEAR(st.wear, usual, 1e-12);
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
