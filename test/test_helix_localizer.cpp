/**
 * @file test_helix_localizer.cpp
 * @brief Unit tests of the HELIX localisation back end: pose graph,
 *        registration, localizer.
 */

#include "hesfm/helix_localizer.h"
#include "hesfm/helix_pose_graph.h"
#include "hesfm/helix_registration.h"

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <cmath>
#include <random>
#include <utility>
#include <vector>

using namespace hesfm;

namespace {

Eigen::Matrix3d diagonal(double xy, double yaw) {
    Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
    m.diagonal() << xy, xy, yaw;
    return m;
}

HelixPoseFactor factor(int from, int to, const HelixPlanarPose& z, const Eigen::Matrix3d& info,
                       bool robust = false) {
    HelixPoseFactor f;
    f.from = from;
    f.to = to;
    f.measurement = z;
    f.information = info;
    f.robust = robust;
    return f;
}

/// Points on the walls of a rectangular room seen from `pose` (planar body
/// frame, z = height), with an optional box standing in it.
std::vector<Eigen::Vector3d> roomPoints(const HelixPlanarPose& pose, double lx, double ly,
                                        bool box, double noise, std::mt19937& rng) {
    std::normal_distribution<double> normal(0.0, 1.0);
    const HelixPlanarPose inverse = pose.inverse();
    std::vector<Eigen::Vector3d> out;
    auto add = [&](double x, double y, double z) {
        Eigen::Vector3d p(x + noise * normal(rng), y + noise * normal(rng), z);
        out.push_back(inverse.apply(p));
    };
    for (double z = 0.1; z < 2.0; z += 0.04) {
        for (double x = 0.0; x < lx; x += 0.04) {
            add(x, 0.0, z);
            add(x, ly, z);
        }
        for (double y = 0.0; y < ly; y += 0.04) {
            add(0.0, y, z);
            add(lx, y, z);
        }
    }
    if (box) {
        for (double z = 0.1; z < 0.9; z += 0.04) {
            for (double s = 0.0; s < 0.6; s += 0.04) {
                add(1.0 + s, 1.0, z);
                add(1.0, 1.0 + s, z);
                add(1.0 + s, 1.6, z);
                add(1.6, 1.0 + s, z);
            }
        }
    }
    return out;
}

HelixSurfelList surfelsAt(const HelixPlanarPose& pose, double lx, double ly, bool box, double noise,
                          std::mt19937& rng) {
    HelixSurfelConfig config;
    config.max_range = 50.0;
    config.sigma_quadratic = 0.0;
    config.sigma_base = std::max(noise, 1e-3);
    HelixSurfelList out;
    helixExtractSurfels(roomPoints(pose, lx, ly, box, noise, rng), Eigen::Vector3d(0.0, 0.0, 1.2),
                        config, out);
    return out;
}

}  // namespace

TEST(PlanarPose, ComposeInverseBetween) {
    const HelixPlanarPose a(1.0, -2.0, 2.5);
    const HelixPlanarPose b(0.3, 0.7, -1.9);
    const HelixPlanarPose c = a.compose(b);
    const HelixPlanarPose d = a.between(c);
    EXPECT_NEAR(d.x, b.x, 1e-12);
    EXPECT_NEAR(d.y, b.y, 1e-12);
    EXPECT_NEAR(helixWrapAngle(d.yaw - b.yaw), 0.0, 1e-12);
    const HelixPlanarPose i = a.compose(a.inverse());
    EXPECT_NEAR(std::hypot(i.x, i.y) + std::fabs(i.yaw), 0.0, 1e-12);
    const Eigen::Vector3d p(0.4, 0.5, 0.6);
    EXPECT_LT((c.apply(p) - a.apply(b.apply(p))).norm(), 1e-12);
}

TEST(PoseGraph, JacobiansMatchFiniteDifferences) {
    const HelixPlanarPose a(0.4, 1.2, 0.7);
    const HelixPlanarPose b(2.0, -0.3, -2.2);
    const HelixPlanarPose z(0.1, 0.2, 0.3);
    Eigen::Matrix3d ja, jb;
    const Eigen::Vector3d e = helixFactorError(a, b, z, &ja, &jb);
    const double h = 1e-6;
    for (int k = 0; k < 3; ++k) {
        HelixPlanarPose a2 = a;
        HelixPlanarPose b2 = b;
        (k == 0 ? a2.x : k == 1 ? a2.y : a2.yaw) += h;
        (k == 0 ? b2.x : k == 1 ? b2.y : b2.yaw) += h;
        EXPECT_LT(((helixFactorError(a2, b, z) - e) / h - ja.col(k)).norm(), 1e-5);
        EXPECT_LT(((helixFactorError(a, b2, z) - e) / h - jb.col(k)).norm(), 1e-5);
    }
}

TEST(PoseGraph, OpenChainCovarianceIsTheSumOfTheSteps) {
    // Straight line along x: yaw noise of step i moves pose n by the arm.
    HelixPoseGraph graph;
    graph.addPose(HelixPlanarPose());
    const double q_xy = 4e-4;
    const double q_yaw = 5e-5;
    const int n = 20;
    for (int i = 1; i <= n; ++i) {
        graph.addPose(HelixPlanarPose(i, 0.0, 0.0));
        graph.addFactor(factor(i - 1, i, HelixPlanarPose(1.0, 0.0, 0.0),
                               diagonal(q_xy, q_yaw).inverse()));
    }
    Eigen::MatrixXd c;
    ASSERT_TRUE(graph.covariance(c));
    EXPECT_NEAR(c.topRows(3).norm(), 0.0, 1e-15);
    const Eigen::Matrix3d last = c.block<3, 3>(3 * n, 3 * n);
    double lateral = n * q_xy;
    for (int i = 1; i <= n; ++i) {
        lateral += q_yaw * (n - i) * (n - i);
    }
    EXPECT_NEAR(last(0, 0), n * q_xy, 1e-9);
    EXPECT_NEAR(last(1, 1), lateral, 1e-9);
    EXPECT_NEAR(last(2, 2), n * q_yaw, 1e-9);
    // The relative covariance of two poses does not contain the common part.
    Eigen::Matrix3d r;
    ASSERT_TRUE(graph.relativeCovariance(10, 14, r));
    EXPECT_NEAR(r(0, 0), 4 * q_xy, 1e-9);
    EXPECT_NEAR(r(1, 1), 4 * q_xy + q_yaw * (9 + 4 + 1), 1e-9);
    EXPECT_NEAR(r(2, 2), 4 * q_yaw, 1e-9);
}

TEST(PoseGraph, LoopClosureCorrectsAndShrinksTheCovariance) {
    // A square of 4 x 5 m sides with drifted odometry, then a perfect loop.
    std::mt19937 rng(7);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double s_xy = 0.03;
    const double s_yaw = 0.02;
    std::vector<HelixPlanarPose> truth{HelixPlanarPose()};
    HelixPoseGraph graph;
    graph.addPose(truth[0]);
    for (int i = 0; i < 20; ++i) {
        const HelixPlanarPose step(1.0, 0.0, i % 5 == 4 ? 1.57079632679 : 0.0);
        truth.push_back(truth.back().compose(step));
        const HelixPlanarPose z(step.x + s_xy * normal(rng), step.y + s_xy * normal(rng),
                                step.yaw + s_yaw * normal(rng));
        graph.addPose(graph.pose(i).compose(z));
        graph.addFactor(factor(i, i + 1, z, diagonal(s_xy * s_xy, s_yaw * s_yaw).inverse()));
    }
    const double before = graph.pose(20).distanceTo(truth[20]);
    Eigen::Matrix3d open;
    ASSERT_TRUE(graph.marginal(20, open));
    graph.addFactor(factor(0, 20, truth[0].between(truth[20]), diagonal(1e-4, 1e-5).inverse(), true));
    ASSERT_GT(graph.optimize(), 0);
    Eigen::Matrix3d closed;
    ASSERT_TRUE(graph.marginal(20, closed));
    EXPECT_LT(graph.pose(20).distanceTo(truth[20]), 0.2 * before);
    EXPECT_LT(closed.trace(), 0.1 * open.trace());
    // The gradient vanishes at the optimum: a second run changes nothing.
    const HelixPlanarPose p = graph.pose(10);
    graph.optimize();
    EXPECT_LT(graph.pose(10).distanceTo(p), 1e-4);
}

TEST(PoseGraph, RobustKernelLimitsAWrongLoop) {
    HelixPoseGraph graph;
    graph.addPose(HelixPlanarPose());
    for (int i = 1; i <= 10; ++i) {
        graph.addPose(HelixPlanarPose(i, 0.0, 0.0));
        graph.addFactor(factor(i - 1, i, HelixPlanarPose(1.0, 0.0, 0.0),
                               diagonal(1e-4, 1e-6).inverse()));
    }
    graph.addFactor(factor(0, 10, HelixPlanarPose(4.0, 0.0, 0.0), diagonal(1e-4, 1e-6).inverse(), true));
    ASSERT_GE(graph.optimize(), 0);
    EXPECT_NEAR(graph.pose(10).x, 10.0, 0.05);
}

TEST(Registration, RecoversAKnownMotion) {
    std::mt19937 rng(3);
    const HelixPlanarPose a(2.5, 2.0, 0.3);
    const HelixPlanarPose b(2.9, 1.7, 0.75);
    const HelixSurfelList sa = surfelsAt(a, 5.0, 4.0, true, 0.01, rng);
    const HelixSurfelList sb = surfelsAt(b, 5.0, 4.0, true, 0.01, rng);
    ASSERT_GT(sa.size(), 500U);
    HelixSurfelIndex index;
    index.build(sa, 0.15);
    const HelixPlanarPose truth = a.between(b);
    const HelixPlanarPose guess(truth.x + 0.2, truth.y - 0.15, truth.yaw + 0.08);
    const HelixRegistration r =
        helixRegister(sb, index, guess, diagonal(0.04, 0.01), HelixRegistrationConfig());
    ASSERT_TRUE(r.accepted) << r.inliers << " " << r.inlier_ratio << " " << r.rms;
    EXPECT_LT(r.pose.distanceTo(truth), 0.01);
    EXPECT_LT(std::fabs(helixWrapAngle(r.pose.yaw - truth.yaw)), 0.004);
    // The information never exceeds the floor.
    const Eigen::Matrix3d cov = r.information.inverse();
    EXPECT_GE(cov(0, 0), 0.01 * 0.01 * 0.999);
    EXPECT_GE(cov(2, 2), 0.003 * 0.003 * 0.999);
    // All pairs are with the one view, so it says the same alone.
    ASSERT_EQ(r.views.size(), 1U);
    EXPECT_EQ(r.views[0].pairs, r.inliers);
    EXPECT_NEAR(r.views[0].measurement.distanceTo(r.measurement), 0.0, 1e-9);
    EXPECT_NEAR((r.views[0].information - r.information).norm(), 0.0, 1e-6 * r.information.norm());
}

TEST(Registration, TheMeasurementDoesNotRepeatThePrior) {
    // A confident prediction that is 4 cm off: the best estimate lies between
    // the prediction and the surfaces, the measurement is what the surfaces say.
    std::mt19937 rng(8);
    const HelixPlanarPose a(2.5, 2.0, 0.3);
    const HelixPlanarPose b(2.9, 1.7, 0.75);
    const HelixSurfelList sa = surfelsAt(a, 5.0, 4.0, true, 0.01, rng);
    HelixSurfelList sb = surfelsAt(b, 5.0, 4.0, true, 0.01, rng);
    HelixSurfelIndex index;
    index.build(sa, 0.15);
    const HelixPlanarPose truth = a.between(b);
    const HelixPlanarPose guess(truth.x + 0.04, truth.y - 0.03, truth.yaw);
    const HelixRegistration r =
        helixRegister(sb, index, guess, diagonal(9e-6, 9e-6), HelixRegistrationConfig());
    ASSERT_TRUE(r.accepted) << r.inliers << " " << r.inlier_ratio << " " << r.rms;
    EXPECT_GT(r.pose.distanceTo(truth), 0.01);
    EXPECT_LT(r.measurement.distanceTo(truth), 0.01);
    EXPECT_LT(std::fabs(helixWrapAngle(r.measurement.yaw - truth.yaw)), 0.004);
}

TEST(Registration, NoisyNormalsSayNothingAlongAWall) {
    // One flat wall holds the distance to it and the heading, not the place
    // along it. Noise turns the normals a little to both sides, which looks
    // like a hold along the wall.
    std::mt19937 rng(9);
    std::normal_distribution<double> noise(0.0, 0.03);
    HelixSurfelConfig surfels;
    surfels.max_range = 50.0;
    const auto wall = [&]() {
        std::vector<Eigen::Vector3d> points;
        for (double x = -2.5; x < 2.5; x += 0.04) {
            for (double z = 0.1; z < 2.0; z += 0.04) {
                points.emplace_back(x + noise(rng), 2.0 + noise(rng), z);
            }
        }
        HelixSurfelList out;
        helixExtractSurfels(points, Eigen::Vector3d(0.0, 0.0, 1.2), surfels, out);
        return out;
    };
    Eigen::Matrix3d raw = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d clean = Eigen::Matrix3d::Zero();
    HelixRegistrationConfig config;
    for (int draw = 0; draw < 10; ++draw) {
        HelixSurfelIndex index;
        index.build(wall(), 0.15);
        const HelixSurfelList seen = wall();
        for (const double factor : {0.0, 1.0}) {
            config.normal_noise = factor;
            const HelixRegistration r =
                helixRegister(seen, index, HelixPlanarPose(0.05, 0.02, 0.01), diagonal(0.01, 0.001), config);
            ASSERT_TRUE(r.accepted) << r.inliers << " " << r.inlier_ratio << " " << r.rms;
            (factor > 0.0 ? clean : raw) += 0.1 * r.information;
        }
    }
    EXPECT_GT(raw(0, 0), 25.0);  // it claims less than 20 cm
    EXPECT_LT(clean(0, 0), 0.2 * raw(0, 0));
    EXPECT_GT(clean(1, 1), 0.95 * raw(1, 1));
    EXPECT_GT(clean(2, 2), 0.95 * raw(2, 2));
}

TEST(Registration, AWidePriorIsSearched) {
    // Farther off than the iteration converges from.
    std::mt19937 rng(4);
    const HelixPlanarPose a(2.5, 2.0, 0.3);
    const HelixPlanarPose b(2.9, 1.7, 0.75);
    const HelixSurfelList sa = surfelsAt(a, 5.0, 4.0, true, 0.01, rng);
    const HelixSurfelList sb = surfelsAt(b, 5.0, 4.0, true, 0.01, rng);
    HelixSurfelIndex index;
    index.build(sa, 0.15);
    const HelixPlanarPose truth = a.between(b);
    for (const Eigen::Vector3d& off : {Eigen::Vector3d(1.1, -0.9, 0.2), Eigen::Vector3d(-1.0, 1.0, -0.25),
                                       Eigen::Vector3d(0.2, 1.3, 0.1)}) {
        const HelixPlanarPose guess(truth.x + off.x(), truth.y + off.y(), truth.yaw + off.z());
        const HelixRegistration r =
            helixRegister(sb, index, guess, diagonal(0.36, 0.0225), HelixRegistrationConfig());
        ASSERT_TRUE(r.accepted) << r.inliers << " " << r.inlier_ratio << " " << r.rms;
        EXPECT_LT(r.pose.distanceTo(truth), 0.02);
        EXPECT_LT(std::fabs(helixWrapAngle(r.pose.yaw - truth.yaw)), 0.006);
    }
}

TEST(Registration, AnAmbiguousPlaceIsLeftAlone) {
    // A wall with the same pillar every 1.2 m. A narrow prior says which one
    // the robot sees, a wide one does not.
    std::mt19937 rng(6);
    std::normal_distribution<double> normal(0.0, 1.0);
    const auto wall = [&](double from, double to) {
        std::vector<Eigen::Vector3d> points;
        const auto add = [&](double x, double y, double z) {
            points.emplace_back(x + 0.004 * normal(rng), y + 0.004 * normal(rng), z);
        };
        for (double z = 0.2; z < 2.0; z += 0.04) {
            for (double x = from; x < to; x += 0.03) {
                const double phase = x - 1.2 * std::floor(x / 1.2);
                add(x, phase < 0.4 ? 1.6 : 2.0, z);
            }
            for (double k = std::ceil(from / 1.2); 1.2 * k + 0.4 < to; k += 1.0) {
                for (double y = 1.6; y < 2.0; y += 0.03) {
                    add(1.2 * k, y, z);
                    add(1.2 * k + 0.4, y, z);
                }
            }
        }
        HelixSurfelConfig config;
        config.max_range = 50.0;
        config.sigma_quadratic = 0.0;
        HelixSurfelList out;
        helixExtractSurfels(points, Eigen::Vector3d(0.6, 0.0, 1.2), config, out);
        return out;
    };
    const HelixSurfelList view = wall(-1.8, 3.0);
    HelixSurfelIndex index;
    index.build(wall(-9.0, 10.2), 0.15);
    const HelixPlanarPose guess(0.1, 0.05, 0.02);
    const HelixRegistration near = helixRegister(view, index, guess, diagonal(0.01, 0.001), HelixRegistrationConfig());
    ASSERT_TRUE(near.accepted) << near.inliers << " " << near.inlier_ratio << " " << near.rms;
    EXPECT_NEAR(near.pose.x, 0.0, 0.02);
    const HelixRegistration wide = helixRegister(view, index, guess, diagonal(0.64, 0.001), HelixRegistrationConfig());
    EXPECT_FALSE(wide.accepted) << wide.pose.x;
}

TEST(Registration, ARepeatedShapeInFreeSpaceIsRefused) {
    // Two equal cabinets stand 1.2 m apart in front of a wall. The old view saw
    // both, the new view sees the left one only and the empty wall beside it.
    // Moved by 1.2 m the new view fits the right cabinet as well, but then
    // empty wall lies where the old view saw a cabinet, and the other way round.
    std::mt19937 rng(9);
    std::normal_distribution<double> normal(0.0, 1.0);
    const auto scene = [&](const std::vector<double>& cabinets, double from, double to, double shift) {
        std::vector<Eigen::Vector3d> points;
        const auto add = [&](double x, double y, double z) {
            points.emplace_back(x + shift + 0.004 * normal(rng), y + 0.004 * normal(rng), z);
        };
        for (double z = 0.2; z < 2.0; z += 0.04) {
            for (double x = from; x < to; x += 0.03) {
                bool front = false;
                for (double c : cabinets) {
                    front = front || (x >= c && x < c + 0.5);
                }
                add(x, front ? 1.4 : 2.0, z);
            }
            for (double c : cabinets) {
                for (double y = 1.4; y < 2.0; y += 0.03) {
                    add(c, y, z);
                    add(c + 0.5, y, z);
                }
            }
        }
        HelixSurfelConfig config;
        config.max_range = 50.0;
        config.sigma_quadratic = 0.0;
        HelixSurfelList out;
        helixExtractSurfels(points, Eigen::Vector3d(0.0, 0.0, 1.2), config, out);
        return out;
    };
    const HelixSurfelList old_view = scene({-1.2, 0.0}, -2.4, 1.7, 0.0);
    const HelixSurfelList new_view = scene({0.0}, -0.3, 1.7, 0.0);
    HelixSurfelIndex index;
    index.build(old_view, 0.15);
    HelixFreeView old_free, new_free;
    old_free.build(old_view, Eigen::Vector3f(0.0F, 0.0F, 1.2F));
    new_free.build(new_view, Eigen::Vector3f(0.0F, 0.0F, 1.2F));
    HelixFreeSpace space;
    space.source = &new_free;
    space.target.push_back({HelixPlanarPose(), &old_free});
    HelixRegistrationConfig config;
    config.max_contradiction = 0.05;
    // Started at the right place: accepted without a contradiction.
    const HelixRegistration right =
        helixRegister(new_view, index, HelixPlanarPose(0.05, 0.0, 0.0), diagonal(0.01, 1e-4), config, &space);
    ASSERT_TRUE(right.accepted);
    EXPECT_NEAR(right.pose.x, 0.0, 0.02);
    EXPECT_LT(right.contradiction, 0.02);
    // Started at the other cabinet: it fits, but not with what was free.
    const HelixPlanarPose shifted(-1.17, 0.0, 0.0);
    const HelixRegistration fits =
        helixRegister(new_view, index, shifted, diagonal(0.01, 1e-4), config);
    EXPECT_TRUE(fits.accepted) << fits.inliers << " " << fits.inlier_ratio;
    const HelixRegistration wrong =
        helixRegister(new_view, index, shifted, diagonal(0.01, 1e-4), config, &space);
    EXPECT_FALSE(wrong.accepted) << wrong.contradiction;
}

TEST(Registration, ACorridorGivesNoInformationAlongItsAxis) {
    // Two parallel walls only.
    std::mt19937 rng(5);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<Eigen::Vector3d> points;
    for (double x = -3.0; x < 3.0; x += 0.03) {
        for (double z = 0.2; z < 2.0; z += 0.05) {
            points.emplace_back(x, -1.0 + 0.005 * normal(rng), z);
            points.emplace_back(x, 1.0 + 0.005 * normal(rng), z);
        }
    }
    HelixSurfelList s;
    helixExtractSurfels(points, Eigen::Vector3d(0.0, 0.0, 1.2), HelixSurfelConfig(), s);
    HelixSurfelIndex index;
    index.build(s, 0.15);
    const HelixRegistration r = helixRegister(s, index, HelixPlanarPose(0.05, 0.05, 0.02),
                                              diagonal(0.01, 0.001), HelixRegistrationConfig());
    ASSERT_TRUE(r.accepted);
    EXPECT_NEAR(r.pose.y, 0.0, 0.01);
    EXPECT_NEAR(r.pose.yaw, 0.0, 0.005);
    EXPECT_LT(r.information(0, 0), 0.02 * r.information(1, 1));
}

TEST(Registration, InformationOfASingularHessian) {
    const HelixRegistrationConfig config;
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    h(1, 1) = 1e9;
    const Eigen::Matrix3d info = helixRegistrationInformation(h, config);
    EXPECT_NEAR(info(0, 0), 0.0, 1e-6);
    EXPECT_NEAR(1.0 / std::sqrt(info(1, 1)), config.floor_xy, 1e-5);
}

TEST(Registration, BothSidesOfAThinWallAreNotConfused) {
    HelixSurfelList front;
    for (int i = 0; i < 200; ++i) {
        HelixSurfel s;
        s.position = Eigen::Vector3f(0.05F * static_cast<float>(i % 40), 0.0F,
                                     0.2F + 0.2F * static_cast<float>(i / 40));
        s.normal = Eigen::Vector3f(0.0F, 1.0F, 0.0F);
        front.push_back(s);
    }
    HelixSurfelIndex index;
    index.build(front, 0.15);
    EXPECT_NE(index.nearest(Eigen::Vector3f(1.0F, 0.08F, 0.6F), Eigen::Vector3f(0.0F, 1.0F, 0.0F),
                            0.2F, 0.12F, 0.8F), nullptr);
    EXPECT_EQ(index.nearest(Eigen::Vector3f(1.0F, 0.08F, 0.6F), Eigen::Vector3f(0.0F, -1.0F, 0.0F),
                            0.2F, 0.12F, 0.8F), nullptr);
}

namespace {

/// Walk once around a box in a room and come back. The odometry drifts, the
/// depth frames do not. Returns the final errors [m] of the localizer and of
/// the odometry alone. `chi2`: squared errors of the loops, normalised with
/// the information they claim (3 on average when that is honest).
std::pair<double, double> walkAround(const HelixLocalizerConfig& config, unsigned seed,
                                     HelixLocalizerStats& stats, std::vector<double>* chi2 = nullptr) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    HelixLocalizer localizer(config);
    const double q_xy = 2e-3;
    const double q_yaw = 5e-4;
    std::vector<HelixPlanarPose> truth;
    HelixPlanarPose odometry;
    double path = 0.0;
    for (int i = 0; i <= 16; ++i) {
        const double a = 2.0 * 3.14159265358979 * i / 16.0;
        const HelixPlanarPose p(2.6 + 1.6 * std::cos(a), 2.2 + 1.3 * std::sin(a), helixWrapAngle(a));
        HelixPlanarPose step;
        double ds = 0.0;
        if (i > 0) {
            ds = p.distanceTo(truth.back());
            step = truth.back().between(p);
            step.x += std::sqrt(q_xy * ds) * normal(rng);
            step.y += std::sqrt(q_xy * ds) * normal(rng);
            step.yaw += std::sqrt(q_yaw * ds) * normal(rng);
        }
        odometry = i > 0 ? odometry.compose(step) : p;
        path += ds;
        truth.push_back(p);
        localizer.addKeyframe(step, diagonal(q_xy * ds, q_yaw * ds), path,
                              surfelsAt(p, 5.0, 4.5, true, 0.01, rng), p);
    }
    stats = localizer.stats();
    for (const HelixLoopRecord& l : localizer.loops()) {
        const HelixPlanarPose t = truth[static_cast<std::size_t>(l.from)].between(truth[static_cast<std::size_t>(l.to)]);
        const HelixPlanarPose& m = l.registration.measurement;
        const Eigen::Vector3d e(m.x - t.x, m.y - t.y, helixWrapAngle(m.yaw - t.yaw));
        if (chi2 != nullptr) {
            chi2->push_back(e.dot(l.registration.information * e));
        }
    }
    return {localizer.pose(16).distanceTo(truth.back()), odometry.distanceTo(truth.back())};
}

}  // namespace

TEST(Localizer, ALoopAgainstOneKeyframeRemovesTheDrift) {
    HelixLocalizerConfig config;
    config.sequential = false;
    config.submap_keyframes = 0;
    config.loop_min_path = 4.0;
    double odometry = 0.0;
    for (unsigned seed = 1; seed <= 5; ++seed) {
        HelixLocalizerStats stats;
        const std::pair<double, double> e = walkAround(config, seed, stats);
        EXPECT_GT(stats.loops_added, 0);
        EXPECT_LT(e.first, 0.05) << "seed " << seed << ", odometry " << e.second;
        odometry += e.second / 5.0;
    }
    EXPECT_GT(odometry, 0.1);
}

TEST(Localizer, ALoopInheritsTheErrorsOfItsSubmap) {
    // The submap is put together with odometry alone, so it is distorted.
    HelixLocalizerConfig config;
    config.sequential = false;
    config.submap_keyframes = 3;
    config.loop_min_path = 4.0;
    double mean[2] = {0.0, 0.0};
    for (const int on : {0, 1}) {
        config.submap_error = on != 0;
        std::vector<double> chi2;
        for (unsigned seed = 1; seed <= 20; ++seed) {
            HelixLocalizerStats stats;
            walkAround(config, seed, stats, &chi2);
        }
        ASSERT_GT(chi2.size(), 20u);
        for (const double c : chi2) {
            mean[on] += c / static_cast<double>(chi2.size());
        }
    }
    EXPECT_GT(mean[0], 10.0);
    EXPECT_LT(mean[1], 5.0);
    EXPECT_GT(mean[1], 0.5);
}

TEST(Localizer, EveryViewOfASubmapHoldsItsOwnSurfels) {
    // Again a distorted submap. Loops to all of its views straighten it as
    // well, a loop to its centre cannot.
    HelixLocalizerConfig config;
    config.sequential = false;
    config.submap_keyframes = 3;
    config.loop_min_path = 4.0;
    double mean[2] = {0.0, 0.0};
    for (const int on : {0, 1}) {
        config.per_view = on != 0;
        for (unsigned seed = 1; seed <= 20; ++seed) {
            HelixLocalizerStats stats;
            mean[on] += walkAround(config, seed, stats).first / 20.0;
        }
    }
    EXPECT_LT(mean[1], 0.7 * mean[0]) << mean[0];
}

TEST(Localizer, SequentialRegistrationKeepsTheSubmapsSharp) {
    HelixLocalizerConfig config;
    config.loop_min_path = 4.0;
    for (unsigned seed = 1; seed <= 5; ++seed) {
        HelixLocalizerStats stats;
        const std::pair<double, double> e = walkAround(config, seed, stats);
        EXPECT_GT(stats.sequential_added, 10);
        EXPECT_GT(stats.loops_added, 0);
        EXPECT_LT(e.first, 0.03) << "seed " << seed << ", odometry " << e.second;
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
