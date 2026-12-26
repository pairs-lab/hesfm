/**
 * @file test_self_calibration.cpp
 * @brief Unit tests for the calibration from the disagreement of a semantic map
 * @author Anonymous Authors
 * @date 2026
 *
 * A vehicle drives along a street with parked cars. The ground and the two walls carry patches of three classes,
 * every car has one class. The image is drawn with the true calibration and the search starts from a wrong one.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <thread>
#include <vector>

#include "hesfm/self_calibration.h"

using namespace hesfm;
using Correction = SelfCalibration::Correction;

namespace {

constexpr int kFrames = 40, kRows = 150, kCols = 240, kClasses = 3;

Correction correction(double rx, double ry, double rz, double x = 0.0, double y = 0.0, double z = 0.0) {
    Correction c;
    c << rx, ry, rz, x, y, z;
    return c;
}

/// Random class of a patch.
int patch(int i, int j) {
    uint64_t h = (static_cast<uint64_t>(i + 100000) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(j + 100000) * 0xC2B2AE3D27D4EB4FULL);
    h = (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ULL;
    return static_cast<int>((h ^ (h >> 32)) % kClasses);
}

/// Class of the first surface on a ray, the ground z = 0, a wall at y = +-6 or a parked car. -1 for the sky.
int hit(const Eigen::Vector3d& from, const Eigen::Vector3d& along, Eigen::Vector3d& p) {
    double best = 1e9;
    int car = -1;
    if (along.z() < -1e-6) best = -from.z() / along.z();
    if (std::abs(along.y()) > 1e-6) {
        const double t = ((along.y() > 0 ? 6.0 : -6.0) - from.y()) / along.y();
        if (t < best && from.z() + t * along.z() < 4.0) best = t;
    }
    for (int k = -1; k < 12; ++k) {                                             // a car of 3.5 x 1.6 x 1.4 m every 6 m
        const Eigen::Vector3d low(6.0 * k, k % 2 == 0 ? 3.0 : -4.6, 0.0), high = low + Eigen::Vector3d(3.5, 1.6, 1.4);
        double near = 0.0, far = 1e9;
        for (int a = 0; a < 3; ++a) {
            const double t0 = (low[a] - from[a]) / along[a], t1 = (high[a] - from[a]) / along[a];
            near = std::max(near, std::min(t0, t1));
            far = std::min(far, std::max(t0, t1));
        }
        if (near < far && near > 0.0 && near < best) {
            best = near;
            car = patch(k, 7);
        }
    }
    p = from + best * along;
    if (best > 60.0) return -1;
    return car >= 0 ? car : patch(static_cast<int>(std::floor(p.x() / 1.7)), static_cast<int>(std::floor((p.y() + 2.0 * p.z()) / 1.3)));
}

struct Street {
    CameraModel camera;
    Eigen::Isometry3d camera_from_lidar = Eigen::Isometry3d::Identity();
    std::vector<std::vector<Eigen::Vector3f>> lidar, map;
    std::vector<std::vector<float>> beliefs;

    Street() {
        camera.fx = camera.fy = 700.0;
        camera.cx = 480.0;
        camera.cy = 300.0;
        camera.lens = {{-0.10, 0.02, 0.0005, -0.0003, 0.0}};
        camera.width = 960;
        camera.height = 600;
        // LiDAR x forward, y left, z up. Camera x right, y down, z forward, 25 cm below and 10 cm in front.
        camera_from_lidar.linear() << 0, -1, 0, 0, 0, -1, 1, 0, 0;
        camera_from_lidar.translation() = Eigen::Vector3d(0.0, -0.25, -0.10);
        std::mt19937 random(1);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int f = 0; f < kFrames; ++f) {
            Eigen::Isometry3d map_from_lidar = Eigen::Isometry3d::Identity();
            map_from_lidar.linear() = (Eigen::AngleAxisd(0.12 * std::sin(0.4 * f), Eigen::Vector3d::UnitZ()) *
                                       Eigen::AngleAxisd(0.03 * std::sin(0.7 * f), Eigen::Vector3d::UnitY())).toRotationMatrix();
            map_from_lidar.translation() = Eigen::Vector3d(0.6 * f, std::sin(0.2 * f), 1.5);
            const Eigen::Isometry3d map_from_camera = map_from_lidar * camera_from_lidar.inverse();

            std::vector<float> grid(static_cast<size_t>(kRows) * kCols * kClasses, 0.0f);
            for (int r = 0; r < kRows; ++r) {
                for (int c = 0; c < kCols; ++c) {                               // whole numbers are pixel centers
                    const double u = (c + 0.5) * camera.width / kCols - 0.5, v = (r + 0.5) * camera.height / kRows - 0.5;
                    double x = (u - camera.cx) / camera.fx, y = (v - camera.cy) / camera.fy;
                    const double x0 = x, y0 = y;
                    for (int i = 0; i < 20; ++i) {                              // inverse of the lens
                        double pu = 0.0, pv = 0.0;
                        camera.project(Eigen::Vector3d(x, y, 1.0), pu, pv);
                        if (pu == 0.0 && pv == 0.0) break;
                        x += x0 - (pu - camera.cx) / camera.fx;
                        y += y0 - (pv - camera.cy) / camera.fy;
                    }
                    Eigen::Vector3d p;
                    const int k = hit(map_from_camera.translation(), map_from_camera.linear() * Eigen::Vector3d(x, y, 1.0).normalized(), p);
                    if (k >= 0) grid[(static_cast<size_t>(r) * kCols + c) * kClasses + k] = 0.8f;
                }
            }
            beliefs.push_back(std::move(grid));

            std::vector<Eigen::Vector3f> a, b;
            while (a.size() < 3000) {
                const double yaw = (unit(random) - 0.5) * 1.6, pitch = -0.5 * unit(random) + 0.05;
                const Eigen::Vector3d ray(std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), std::sin(pitch));
                Eigen::Vector3d p;
                if (hit(map_from_lidar.translation(), map_from_lidar.linear() * ray, p) < 0) continue;
                a.push_back((map_from_lidar.inverse() * p).cast<float>());
                b.push_back((p + Eigen::Vector3d::Constant(0.05)).cast<float>());       // no surface on the border of a cell
            }
            lidar.push_back(std::move(a));
            map.push_back(std::move(b));
        }
    }

    void fill(SelfCalibration& calibration, int first = 0, int last = kFrames, int shift = 0) const {
        for (int f = first; f < last; ++f)
            calibration.addFrame(lidar[f], map[f], beliefs[(f + shift) % kFrames], kRows, kCols);
    }
    double angle(const Eigen::Isometry3d& found) const {
        return Eigen::AngleAxisd(found.linear() * camera_from_lidar.linear().transpose()).angle() * 180.0 / M_PI;
    }
    double distance(const Eigen::Isometry3d& found) const {                     // of the camera centers in m
        return (found.inverse().translation() - camera_from_lidar.inverse().translation()).norm();
    }
};

const Street& street() {
    static const Street s;
    return s;
}

SelfCalibrationConfig quick() {
    SelfCalibrationConfig config;
    config.points_per_frame = 500;
    return config;
}

/// Search from the true calibration with an error on it.
SelfCalibration::Result search(const Correction& error, const SelfCalibrationConfig& config = quick()) {
    SelfCalibration calibration(street().camera, SelfCalibration::toTransform(error) * street().camera_from_lidar, config);
    street().fill(calibration);
    return calibration.run();
}

}  // namespace

TEST(SelfCalibration, TurnsThenShifts) {
    const Eigen::Vector3d p = SelfCalibration::toTransform(correction(0.0, 0.0, 90.0, 1.0, 2.0, 3.0)) * Eigen::Vector3d::UnitX();
    EXPECT_TRUE(p.isApprox(Eigen::Vector3d(1.0, 3.0, 3.0)));
}

TEST(SelfCalibration, FindsAKnownError) {
    const auto r = search(correction(1.3, -1.1, 2.2));                          // 2.8 deg, at most 0.45 are left over 12 seeds
    EXPECT_TRUE(r.accepted);
    EXPECT_LT(street().angle(r.camera_from_lidar), 0.7);
    EXPECT_LT(r.after, 0.5 * r.before);
    EXPECT_NEAR(static_cast<double>(r.points), 500.0 * kFrames, 200.0);
    double fine = 0.0;                                                          // the last steps are finer than 0.5 deg
    for (int axis = 0; axis < 3; ++axis) fine = std::max(fine, std::abs(std::remainder(r.correction[axis], 0.5)));
    EXPECT_GT(fine, 0.05);
}

TEST(SelfCalibration, KeepsACorrectCalibration) {
    const auto r = search(Correction::Zero());
    EXPECT_TRUE(r.accepted);
    EXPECT_LE(r.after, r.before);
    EXPECT_LT(street().angle(r.camera_from_lidar), 0.8);
    EXPECT_LT(street().distance(r.camera_from_lidar), 0.3);
}

TEST(SelfCalibration, KeepsTheGivenCalibrationWhenTheSearchEndsWorse) {
    // No axis may move, so the search ends where it starts
    SelfCalibrationConfig config = quick();
    config.max_rotation = config.max_shift = 0.0;
    const Correction error = correction(0.0, 2.0, 0.0);
    SelfCalibration calibration(street().camera, SelfCalibration::toTransform(error) * street().camera_from_lidar, config);
    street().fill(calibration);
    const auto better = calibration.run(-error), worse = calibration.run(error);
    EXPECT_TRUE(better.correction.isApprox(-error));
    EXPECT_LT(better.after, 0.7 * better.before);
    EXPECT_LT(street().angle(better.camera_from_lidar), 1e-6);
    EXPECT_TRUE(worse.correction.isZero());
    EXPECT_DOUBLE_EQ(worse.after, worse.before);
    EXPECT_NEAR(street().angle(worse.camera_from_lidar), 2.0, 1e-6);

    // A little better is not enough
    const Correction half = -0.4 * error;
    const double gain = calibration.unexplained(Correction::Zero()) / calibration.unexplained(half) - 1.0;
    ASSERT_GT(gain, 0.0);
    for (const double needed : {0.9 * gain, 1.1 * gain}) {
        config.min_gain = needed;
        SelfCalibration other(street().camera, SelfCalibration::toTransform(error) * street().camera_from_lidar, config);
        street().fill(other);
        EXPECT_EQ(other.run(half).correction.isZero(), needed > gain);
    }
}

TEST(SelfCalibration, RejectsImagesOfAnotherTime) {
    SelfCalibration calibration(street().camera, street().camera_from_lidar, quick());
    street().fill(calibration, 0, kFrames, kFrames / 2);
    EXPECT_FALSE(calibration.run().accepted);

    // Six frames leave room for a chance match in the cells of the search, but not in those of the check
    int right = 0, wrong = 0, drives = 0;
    for (int first = 0; first + 6 <= kFrames; first += 2, ++drives) {
        for (const int shift : {0, 17}) {
            SelfCalibrationConfig config = quick();
            config.seed = drives;
            SelfCalibration few(street().camera, street().camera_from_lidar, config);
            street().fill(few, first, first + 6, shift);
            if (few.run().accepted) ++(shift ? wrong : right);
        }
    }
    EXPECT_GE(right, drives / 2);
    EXPECT_LE(wrong, drives / 9);
}

TEST(SelfCalibration, RejectsAResultAtTheLimit) {
    SelfCalibrationConfig config = quick();
    config.max_rotation = 1.0;
    EXPECT_FALSE(search(correction(0.0, 3.0, 0.0), config).accepted);
    config.max_rotation = 0.0;
    for (const double limit : {0.1, 0.11}) {                                    // the second one lies between two steps
        config.max_shift = limit;
        const auto r = search(correction(0.0, 0.0, 0.0, 0.0, 0.2, 0.0), config);
        EXPECT_NEAR(r.correction[4], -0.1, 1e-9);
        EXPECT_GT(r.rise, config.min_rise);                                     // only the limit speaks against it
        EXPECT_FALSE(r.accepted);
    }
}

TEST(SelfCalibration, KeepsAnAxisWithoutRange) {
    SelfCalibrationConfig config = quick();
    config.max_shift = 0.0;
    auto r = search(correction(0.0, 1.0, 0.0), config);
    EXPECT_TRUE(r.accepted);
    EXPECT_TRUE(r.correction.tail<3>().isZero());
    EXPECT_NEAR(r.correction[1], -1.0, 0.7);
    config = quick();
    config.max_rotation = 0.0;
    r = search(correction(0.0, 0.0, 0.0, 0.0, 0.2, 0.0), config);
    EXPECT_TRUE(r.accepted);
    EXPECT_TRUE(r.correction.head<3>().isZero());
    EXPECT_NEAR(r.correction[4], -0.2, 0.1);
}

TEST(SelfCalibration, LeavesOutPointsThatTheCameraCannotSee) {
    // A board of 2 x 2 m stands 5 m in front of a wall. The LiDAR sits 1 m above the camera and sees the wall over the
    // board, where the camera sees the board. Both drive to the side.
    CameraModel camera;
    camera.fx = camera.fy = 200.0;
    camera.cx = camera.cy = 200.0;
    camera.width = camera.height = 400;
    Eigen::Isometry3d camera_from_lidar = Eigen::Isometry3d::Identity();
    camera_from_lidar.translation() = Eigen::Vector3d(0.0, -1.0, 0.0);
    const auto cast = [](const Eigen::Vector3d& from, const Eigen::Vector3d& along, Eigen::Vector3d& p) {   // 1 on the board
        p = from + (5.0 - from.z()) / along.z() * along;
        if (std::abs(p.x()) < 1.0 && std::abs(p.y()) < 1.0) return 1;
        p = from + (10.0 - from.z()) / along.z() * along;
        return 0;
    };
    std::mt19937 random(5);
    std::uniform_real_distribution<double> unit(-0.7, 0.7);
    SelfCalibrationConfig no_rule;
    no_rule.hidden_angle = 0.0;
    SelfCalibration with(camera, camera_from_lidar), without(camera, camera_from_lidar, no_rule);
    for (int f = 0; f < 12; ++f) {
        const Eigen::Vector3d here(0.4 * f - 2.2, 0.0, 0.0), above = here + camera_from_lidar.translation();
        Eigen::Vector3d p;
        std::vector<float> beliefs(100 * 100 * 2, 0.0f);
        for (int i = 0; i < 100 * 100; ++i)
            beliefs[2 * i + cast(here, Eigen::Vector3d((i % 100 - 49.5) / 50.0, (i / 100 - 49.5) / 50.0, 1.0), p)] = 0.8f;
        std::vector<Eigen::Vector3f> lidar, map;
        for (int i = 0; i < 8000; ++i) {
            cast(above, Eigen::Vector3d(unit(random), unit(random), 1.0), p);
            lidar.push_back((p - above).cast<float>());
            map.push_back((p + Eigen::Vector3d(0.0, 0.0, 0.05)).cast<float>());
        }
        with.addFrame(lidar, map, beliefs, 100, 100);
        without.addFrame(lidar, map, beliefs, 100, 100);
    }
    const double kept = with.unexplained(Correction::Zero()), all = without.unexplained(Correction::Zero());
    EXPECT_LT(kept, 0.4 * all);
    EXPECT_GT(with.run().points, 1000u);
}

TEST(SelfCalibration, NeedsTwoFramesInACell) {
    SelfCalibration calibration(street().camera, street().camera_from_lidar);
    street().fill(calibration, 0, 1);
    auto r = calibration.run();
    EXPECT_FALSE(r.accepted);
    EXPECT_TRUE(r.correction.isZero());
    EXPECT_EQ(r.points, 0u);

    // Two points 10 cm apart on the two sides of x = 0 never share a cell
    const std::vector<float> beliefs(static_cast<size_t>(kRows) * kCols * kClasses, 0.3f);
    for (uint64_t seed = 0; seed < 8; ++seed) {
        SelfCalibrationConfig config;
        config.seed = seed;
        SelfCalibration two(street().camera, street().camera_from_lidar, config);
        two.addFrame({{5.0f, 0.0f, 0.0f}}, {{-0.05f, 3.02f, 1.02f}}, beliefs, kRows, kCols);
        two.addFrame({{5.1f, 0.0f, 0.0f}}, {{0.05f, 3.02f, 1.02f}}, beliefs, kRows, kCols);
        EXPECT_EQ(two.run().points, 0u);
    }
}

TEST(SelfCalibration, MeasuresTheVarianceInsideTheCells) {
    // Two halves of the image with one class each, once side by side and once one above the other. Whole numbers are pixel
    // centers, so their border is at 99.5. Two frames see the cells A to D, in C and D one of the two points is outside the
    // image. Beliefs A (1 0)(1 0), B (0 1)(1 0). Inside the cells 0 + 1, around the mean 1.5. The check gets two of the
    // four cells. Without A or without B nothing is explained, then the share is 1.
    CameraModel camera;
    camera.fx = camera.fy = 100.0;
    camera.cx = camera.cy = 100.0;
    camera.width = camera.height = 200;
    const std::vector<float> beliefs{1.0f, 0.0f, 0.0f, 1.0f};                   // first half, second half
    const Eigen::Vector3f a(0.05f, 0.05f, 0.05f), b(1.05f, 0.05f, 0.05f), c(2.05f, 0.05f, 0.05f), d(3.05f, 0.05f, 0.05f);
    for (const int axis : {0, 1}) {
        Eigen::Vector3f first(0.0f, 0.0f, 5.0f), second = first, outside = first;
        first[axis] = -0.035f;                                                  // pixel 99.3
        second[axis] = -0.015f;                                                 // pixel 99.7
        outside[axis] = 6.0f;
        int both = 0;
        for (uint64_t seed = 0; seed < 60; ++seed) {
            SelfCalibrationConfig config;
            config.seed = seed;
            SelfCalibration calibration(camera, Eigen::Isometry3d::Identity(), config);
            calibration.addFrame({first, second, first, second}, {a, b, c, d}, beliefs, 1 + axis, 2 - axis);
            calibration.addFrame({first, first, outside, outside}, {a, b, c, d}, beliefs, 1 + axis, 2 - axis);
            const double share = calibration.unexplained(Correction::Zero());
            if (share == 1.0) continue;
            EXPECT_NEAR(share, 1.0 / 1.5, 1e-6);
            ++both;
        }
        EXPECT_GT(both, 1);                                                     // 10 of 60 on average
        EXPECT_LT(both, 25);
    }
}

TEST(SelfCalibration, TakesARandomPointOfEachCell) {
    // The first frame has a point of each class in every cell, the second frame only one of the first class. With the share
    // p of cells that take the other class the measure is 1 / (2 - p). It is 1 when all cells take the same point.
    CameraModel camera;
    camera.fx = camera.fy = 100.0;
    camera.cx = camera.cy = 100.0;
    camera.width = camera.height = 200;
    const Eigen::Vector3f left(-2.0f, 0.0f, 5.0f), right(2.0f, 0.0f, 5.0f);
    std::vector<Eigen::Vector3f> two, map_two, one, map_one;
    for (int i = 0; i < 400; ++i) {
        const Eigen::Vector3f cell(0.1f * i + 0.05f, 0.05f, 0.05f);
        two.insert(two.end(), {left, right});
        map_two.insert(map_two.end(), {cell, cell});
        one.push_back(left);
        map_one.push_back(cell);
    }
    SelfCalibration calibration(camera, Eigen::Isometry3d::Identity());
    calibration.addFrame(two, map_two, {1.0f, 0.0f, 0.0f, 1.0f}, 1, 2);
    calibration.addFrame(one, map_one, {1.0f, 0.0f, 0.0f, 1.0f}, 1, 2);
    EXPECT_NEAR(calibration.unexplained(Correction::Zero()), 1.0 / 1.5, 0.08);
}

TEST(SelfCalibration, NeedsARiseOnEveryAxis) {
    // A wall in front with stripes across the whole width. A turn to the side changes nothing.
    CameraModel camera;
    camera.fx = camera.fy = 500.0;
    camera.cx = 320.0;
    camera.cy = 240.0;
    camera.width = 640;
    camera.height = 480;
    std::mt19937 random(3);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    SelfCalibration calibration(camera, Eigen::Isometry3d::Identity());
    for (int f = 0; f < 30; ++f) {
        const double depth = 20.0 - 0.4 * f;
        std::vector<float> beliefs(static_cast<size_t>(120) * 1 * kClasses, 0.0f);
        for (int r = 0; r < 120; ++r) {
            const double y = ((r + 0.5) * 4.0 - 0.5 - camera.cy) / camera.fy * depth;
            beliefs[r * kClasses + (f % 10 == 0 ? 0 : patch(static_cast<int>(std::floor(y / 0.7)), 0))] = 0.8f;
        }
        std::vector<Eigen::Vector3f> lidar, map;
        for (int i = 0; i < 2000; ++i) {
            const Eigen::Vector3f p(static_cast<float>(3.0 * unit(random)), static_cast<float>(3.0 * unit(random)), static_cast<float>(depth));
            lidar.push_back(p);
            map.emplace_back(p.x(), p.y(), 20.05f);
        }
        calibration.addFrame(lidar, map, beliefs, 120, 1);
    }
    const auto r = calibration.run();
    EXPECT_LT(r.rise, 0.02);
    EXPECT_FALSE(r.accepted);
    EXPECT_GT(calibration.unexplained(r.correction + correction(2.0, 0.0, 0.0)), 1.1 * r.after);
    // The side shift changes nothing either. The soft limit brings it back to zero.
    EXPECT_NEAR(calibration.run(correction(0.0, 0.0, 0.0, 0.4)).correction[3], 0.0, 0.1);
}

TEST(SelfCalibration, NeedsARiseOnBothSides) {
    // Points on a line across a wall with upright stripes. The frames agree on the stripes on one side of the line only, so a
    // turn of the camera up or down costs nothing.
    CameraModel camera;
    camera.fx = camera.fy = 500.0;
    camera.cx = 320.0;
    camera.cy = 240.0;
    camera.width = 640;
    camera.height = 480;
    for (const int open : {-1, 1}) {
        std::mt19937 random(3);
        std::uniform_real_distribution<double> unit(-1.0, 1.0);
        SelfCalibration calibration(camera, Eigen::Isometry3d::Identity());
        for (int f = 0; f < 30; ++f) {
            const double depth = 20.0 - 0.4 * f;
            std::vector<float> beliefs(static_cast<size_t>(120) * 320 * kClasses, 0.0f);
            for (int r = 0; r < 120; ++r) {
                for (int c = 0; c < 320; ++c) {
                    const double x = ((c + 0.5) * 2.0 - 0.5 - camera.cx) / camera.fx * depth;
                    const bool agrees = open * (r - 60) > -2;                   // the rows next to the line agree too
                    const int stripe = static_cast<int>(std::floor(x / 0.7)) + (agrees ? 0 : 1000 * (f + 1));
                    beliefs[(static_cast<size_t>(r) * 320 + c) * kClasses + (f % 10 == 0 ? 0 : patch(stripe, 0))] = 0.8f;
                }
            }
            std::vector<Eigen::Vector3f> lidar, map;
            for (int i = 0; i < 2000; ++i) {
                const Eigen::Vector3f p(static_cast<float>(4.0 * unit(random)), static_cast<float>(0.05 * unit(random)), static_cast<float>(depth));
                lidar.push_back(p);
                map.emplace_back(p.x(), p.y(), 20.05f);
            }
            calibration.addFrame(lidar, map, beliefs, 120, 320);
        }
        const auto r = calibration.run();
        EXPECT_FALSE(r.accepted);
        EXPECT_LT(r.rise, 0.02);
        const double up = calibration.unexplained(r.correction + correction(2.0, 0.0, 0.0));
        const double down = calibration.unexplained(r.correction - correction(2.0, 0.0, 0.0));
        EXPECT_GT(std::max(up, down), 1.5 * r.after);
    }
}

TEST(SelfCalibration, ForgetsAndExtendsItsFrames) {
    const Street& s = street();
    const Correction off = correction(1.0, 0.0, 0.0);
    SelfCalibration fresh(s.camera, s.camera_from_lidar, quick()), used(s.camera, s.camera_from_lidar, quick());
    s.fill(fresh, 0, 12);
    s.fill(used, 20, 30);
    used.run();
    used.clear();
    EXPECT_EQ(used.frames(), 0u);
    s.fill(used, 0, 6);
    used.unexplained(off);
    s.fill(used, 6, 12);                                                        // more frames after a first measurement
    EXPECT_DOUBLE_EQ(used.unexplained(off), fresh.unexplained(off));
    const auto a = fresh.run(), b = used.run();
    EXPECT_TRUE(a.correction.isApprox(b.correction));
    EXPECT_DOUBLE_EQ(a.before, fresh.unexplained(Correction::Zero()));
    EXPECT_DOUBLE_EQ(a.after, fresh.unexplained(a.correction));
}

TEST(SelfCalibration, IgnoresWhatItCannotUse) {
    const Street& s = street();
    SelfCalibration clean(s.camera, s.camera_from_lidar, quick()), dirty(s.camera, s.camera_from_lidar, quick());
    s.fill(clean, 0, 10);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    // A network output that overflows leaves pixels without a belief. They count as not seen.
    SelfCalibration holes(s.camera, s.camera_from_lidar, quick());
    for (int f = 0; f < 10; ++f) {
        auto beliefs = s.beliefs[f];
        for (size_t i = 1; i < beliefs.size(); i += 40 * kClasses) beliefs[i] = f % 2 ? nan : 1e9f;
        holes.addFrame(s.lidar[f], s.map[f], beliefs, kRows, kCols);
    }
    EXPECT_NEAR(holes.unexplained(Correction::Zero()), clean.unexplained(Correction::Zero()), 0.02);
    for (int f = 0; f < 10; ++f) {
        auto lidar = s.lidar[f], map = s.map[f];
        for (int i = 0; i < 500; ++i) {                                         // wrong points in cells that are in use
            lidar.emplace_back(30.0f + 0.01f * i, 0.0f, 0.0f);
            map.push_back(map[i]);
            lidar.emplace_back(nan, 0.0f, 0.0f);
            map.push_back(map[i]);
            lidar.push_back(lidar[i]);
            map.emplace_back(nan, 0.0f, 0.0f);
            lidar.emplace_back(-6.0f, 0.01f * i, 0.0f);                         // behind the camera
            map.push_back(map[i]);
            lidar.emplace_back(4.0f, 6.0f + 0.01f * i, 0.0f);                   // no search turns it into the image
            map.push_back(map[i]);
            lidar.emplace_back(0.9f, 0.0f, 0.1f);                               // nearer than min_range, in front of the sky
            map.push_back(map[i]);
        }
        dirty.addFrame(lidar, map, s.beliefs[f], kRows, kCols);
    }
    EXPECT_DOUBLE_EQ(clean.unexplained(Correction::Zero()), dirty.unexplained(Correction::Zero()));

    // Coordinates far from the origin do not fit into the index of a cell
    const std::vector<float> beliefs(static_cast<size_t>(kRows) * kCols * kClasses, 0.3f);
    for (const float x : {100000.0f, 110000.0f, -110000.0f, 500000.0f, 3e30f}) {
        SelfCalibration calibration(s.camera, s.camera_from_lidar);
        std::vector<Eigen::Vector3f> lidar, map;
        for (int i = 0; i < 20; ++i) {
            lidar.emplace_back(8.0f, 0.4f * i - 4.0f, 0.0f);
            map.emplace_back(x, 0.4f * i, 0.0f);
        }
        for (int f = 0; f < 2; ++f) calibration.addFrame(lidar, map, beliefs, kRows, kCols);
        EXPECT_EQ(calibration.run().points > 0, x == 100000.0f) << x;
    }
}

TEST(SelfCalibration, StopsWhenAsked) {
    SelfCalibration calibration(street().camera, SelfCalibration::toTransform(correction(3.0, 3.0, 3.0)) * street().camera_from_lidar);
    street().fill(calibration);
    SelfCalibration::Result r;
    std::thread search([&] { r = calibration.run(); });
    calibration.stop();
    search.join();
    EXPECT_FALSE(r.accepted);
    EXPECT_TRUE(r.correction.isZero());
    EXPECT_LT(r.evaluations, 20);
}

TEST(SelfCalibration, FindsNothingInEqualBeliefs) {
    const Street& s = street();
    SelfCalibration calibration(s.camera, s.camera_from_lidar);
    const std::vector<float> same(static_cast<size_t>(kRows) * kCols * kClasses, 0.3f);
    for (int f = 0; f < 5; ++f) calibration.addFrame(s.lidar[f], s.map[f], same, kRows, kCols);
    // Nothing varies, so nothing can be explained and the search has no reason to move
    EXPECT_DOUBLE_EQ(calibration.unexplained(Correction::Zero()), 1.0);
    const auto r = calibration.run();
    EXPECT_FALSE(r.accepted);
    EXPECT_TRUE(r.correction.isZero());
}

TEST(SelfCalibration, ChecksItsInput) {
    const Street& s = street();
    EXPECT_THROW(SelfCalibration(CameraModel(), s.camera_from_lidar), std::invalid_argument);
    SelfCalibration calibration(s.camera, s.camera_from_lidar);
    EXPECT_THROW(calibration.addFrame(s.lidar[0], {}, s.beliefs[0], kRows, kCols), std::invalid_argument);
    EXPECT_THROW(calibration.addFrame(s.lidar[0], s.map[0], s.beliefs[0], kRows + 1, kCols), std::invalid_argument);
    calibration.addFrame(s.lidar[0], s.map[0], s.beliefs[0], kRows, kCols);
    EXPECT_THROW(calibration.addFrame(s.lidar[1], s.map[1], std::vector<float>(kRows * kCols * 5, 0.1f), kRows, kCols), std::invalid_argument);
}

TEST(CameraModel, AgreesWithThePinholeWithoutALens) {
    CameraModel c;
    c.fx = c.fy = 500.0;
    c.cx = 320.0;
    c.cy = 240.0;
    c.width = 640;
    c.height = 480;
    double u, v;
    ASSERT_TRUE(c.project(Eigen::Vector3d(0.2, -0.1, 2.0), u, v));
    EXPECT_NEAR(u, 370.0, 1e-9);
    EXPECT_NEAR(v, 215.0, 1e-9);
    EXPECT_FALSE(c.project(Eigen::Vector3d(0.0, 0.0, -1.0), u, v));
    EXPECT_FALSE(c.project(Eigen::Vector3d(5.0, 0.0, 1.0), u, v));
}

TEST(CameraModel, AgreesWithTheLensOfOpenCv) {
    CameraModel c;
    c.fx = c.fy = 700.0;
    c.cx = 480.0;
    c.cy = 300.0;
    c.width = 960;
    c.height = 600;
    c.lens = {{-0.10, 0.02, 0.0005, -0.0003, 0.01}};
    double u, v;                                                                // values of cv2.projectPoints 4.10
    ASSERT_TRUE(c.project(Eigen::Vector3d(0.8, -0.5, 2.0), u, v));
    EXPECT_NEAR(u, 753.894152, 1e-5);
    EXPECT_NEAR(v, 128.864827, 1e-5);
    ASSERT_TRUE(c.project(Eigen::Vector3d(-1.2, 0.6, 2.5), u, v));
    EXPECT_NEAR(u, 152.801265, 1e-5);
    EXPECT_NEAR(v, 463.669927, 1e-5);
    // Far outside the image a strong lens folds the rays back into it
    c.lens = {{-0.35, 0.0, 0.0, 0.0, 0.0}};
    EXPECT_FALSE(c.project(Eigen::Vector3d(1.6, 0.0, 1.0), u, v));
    // This one folds between 50 and 69 deg. A ray at 70 deg would come back to the middle of the image.
    c.lens = {{-0.28, 0.02, 0.0, 0.0, 0.0}};
    EXPECT_NEAR(700.0 * 2.75 * (1.0 - 0.28 * 2.75 * 2.75 + 0.02 * std::pow(2.75, 4)) + 480.0, 530.0, 1.0);
    EXPECT_FALSE(c.project(Eigen::Vector3d(2.75, 0.0, 1.0), u, v));
    EXPECT_TRUE(c.project(Eigen::Vector3d(0.6, 0.0, 1.0), u, v));
    c.lens = {{0.0, 0.0, 0.0, 0.0, -0.05}};                                     // folds at 50 deg because of k3 alone
    EXPECT_FALSE(c.project(Eigen::Vector3d(1.6, 0.0, 1.0), u, v));
    EXPECT_TRUE(c.project(Eigen::Vector3d(0.6, 0.0, 1.0), u, v));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
