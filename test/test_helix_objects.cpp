/**
 * @file test_helix_objects.cpp
 * @brief Unit tests for the HELIX sparse object landmark layer: Dempster
 *        class fusion, Kuhn-Munkres assignment, the landmark map (EKF,
 *        drift growth, misses) and the per-frame instance detector.
 * @author Anonymous Authors
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/helix_objects.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

using namespace hesfm;

namespace {

const double kPi = 3.14159265358979323846;
const double kTauLc = 0.25;   // planner loop-closure threshold [m^2]
const double kTauObs = 0.15;  // planner re-observation threshold [m^2]

/// Uniform sample in [lo, hi) that does not depend on the standard library's
/// distribution implementation.
double uniform(std::mt19937& rng, double lo, double hi) {
    const double u = static_cast<double>(rng()) / 4294967296.0;
    return lo + (hi - lo) * u;
}

/// Zero-mean, unit-variance sample (sum of 12 uniforms).
double gaussian(std::mt19937& rng) {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += uniform(rng, 0.0, 1.0);
    return s - 6.0;
}

ObjectDetection makeDetection(const Eigen::Vector3d& centroid, int class_id,
                              double sigma, double class_mass = 0.8) {
    ObjectDetection d;
    d.centroid = centroid;
    d.R = Eigen::Matrix3d::Identity() * sigma * sigma;
    d.class_id = class_id;
    d.opinion = HelixClassOpinion::simple(13, class_id, class_mass);
    d.num_points = 100;
    d.shape = HelixShape::CUBOID;
    d.dimensions = Eigen::Vector3d(0.5, 0.4, 0.9);
    d.yaw = 0.3;
    return d;
}

double minEigenvalue(const Eigen::Matrix3d& m) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (m + m.transpose()));
    return es.eigenvalues().minCoeff();
}

double maxDiag(const Eigen::Matrix3d& m) { return m.diagonal().maxCoeff(); }

/// Brute-force optimum of the rectangular assignment problem.
double bruteForceAssignment(const Eigen::MatrixXd& cost) {
    const int rows = static_cast<int>(cost.rows());
    const int cols = static_cast<int>(cost.cols());
    const bool transposed = rows > cols;
    const int n = transposed ? cols : rows;
    const int m = transposed ? rows : cols;
    std::vector<int> perm(static_cast<size_t>(m));
    std::iota(perm.begin(), perm.end(), 0);
    double best = std::numeric_limits<double>::infinity();
    do {
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            const int j = perm[static_cast<size_t>(i)];
            s += transposed ? cost(j, i) : cost(i, j);
        }
        best = std::min(best, s);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return best;
}

/// Drive the robot in a straight line and feed the odometry increments.
/// Returns the final position.
Eigen::Vector3d drive(HelixObjectMap& map, const Eigen::Vector3d& from,
                      const Eigen::Vector3d& direction, double distance,
                      double step = 0.1) {
    const Eigen::Vector3d dir = direction.normalized();
    const int n = static_cast<int>(std::lround(distance / step));
    Eigen::Vector3d p = from;
    for (int k = 0; k < n; ++k) {
        EXPECT_TRUE(map.addOdometryIncrement(p, dir * step, 0.0, 0.1));
        p += dir * step;
    }
    return p;
}

/// Create one confirmed landmark with `n` detections 0.5 s apart.
uint32_t seedLandmark(HelixObjectMap& map, const Eigen::Vector3d& p, int class_id,
                      double sigma, int n, double& t) {
    uint32_t id = 0;
    for (int k = 0; k < n; ++k) {
        const HelixObjectUpdateResult r = map.update({makeDetection(p, class_id, sigma)}, t);
        EXPECT_EQ(r.detection_landmark.size(), 1u);
        id = static_cast<uint32_t>(r.detection_landmark[0]);
        t += 0.5;
    }
    return id;
}

}  // namespace

// =============================================================================
// Dempster class fusion
// =============================================================================

TEST(HelixClassOpinionTest, VacuousOpinionIsNeutral) {
    HelixClassOpinion a(3);
    a.masses = {0.2, 0.7, 0.0};
    a.vacuity = 0.1;
    const HelixClassOpinion v = HelixClassOpinion::vacuous(3);

    double k = -1.0;
    const HelixClassOpinion av = dempsterCombine(a, v, &k);
    const HelixClassOpinion va = dempsterCombine(v, a);
    EXPECT_NEAR(k, 0.0, 1e-15);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(av.mass(c), a.mass(c), 1e-15);
        EXPECT_NEAR(va.mass(c), a.mass(c), 1e-15);
    }
    EXPECT_NEAR(av.vacuity, 0.1, 1e-15);
    EXPECT_NEAR(va.vacuity, 0.1, 1e-15);

    // Repeated fusion with a vacuous opinion never changes the belief.
    HelixClassOpinion r = a;
    for (int i = 0; i < 100; ++i) r = dempsterCombine(r, v);
    EXPECT_NEAR(r.mass(1), 0.7, 1e-12);
    EXPECT_NEAR(r.vacuity, 0.1, 1e-12);
}

TEST(HelixClassOpinionTest, TextbookValues) {
    HelixClassOpinion a(2), b(2);
    a.masses = {0.6, 0.3};
    a.vacuity = 0.1;
    b.masses = {0.2, 0.7};
    b.vacuity = 0.1;
    double k = 0.0;
    const HelixClassOpinion c = dempsterCombine(a, b, &k);
    EXPECT_NEAR(k, 0.48, 1e-12);
    EXPECT_NEAR(c.mass(0), 0.20 / 0.52, 1e-12);
    EXPECT_NEAR(c.mass(1), 0.31 / 0.52, 1e-12);
    EXPECT_NEAR(c.vacuity, 0.01 / 0.52, 1e-12);
}

TEST(HelixClassOpinionTest, MassesAlwaysSumToOne) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 500; ++trial) {
        const int n = 2 + static_cast<int>(rng() % 12);
        HelixClassOpinion a(n), b(n);
        double sa = 0.0, sb = 0.0;
        for (int c = 0; c < n; ++c) {
            // Sparse opinions: many classes carry no mass.
            a.masses[static_cast<size_t>(c)] = (rng() % 3 == 0) ? uniform(rng, 0.0, 1.0) : 0.0;
            b.masses[static_cast<size_t>(c)] = (rng() % 3 == 0) ? uniform(rng, 0.0, 1.0) : 0.0;
            sa += a.masses[static_cast<size_t>(c)];
            sb += b.masses[static_cast<size_t>(c)];
        }
        a.vacuity = uniform(rng, 0.01, 1.0);
        b.vacuity = uniform(rng, 0.01, 1.0);
        a.normalize();
        b.normalize();
        EXPECT_NEAR(a.total(), 1.0, 1e-12);

        double k = 0.0;
        const HelixClassOpinion ab = dempsterCombine(a, b, &k);
        const HelixClassOpinion ba = dempsterCombine(b, a);
        EXPECT_NEAR(ab.total(), 1.0, 1e-12);
        EXPECT_GE(k, 0.0);
        EXPECT_LE(k, 1.0);
        EXPECT_GE(ab.vacuity, 0.0);
        for (int c = 0; c < n; ++c) {
            EXPECT_GE(ab.mass(c), 0.0);
            EXPECT_NEAR(ab.mass(c), ba.mass(c), 1e-12);  // commutative
        }
    }
}

TEST(HelixClassOpinionTest, AgreementRaisesConfidenceConflictLowersIt) {
    const HelixClassOpinion chair = HelixClassOpinion::simple(13, 3, 0.6);
    const HelixClassOpinion table = HelixClassOpinion::simple(13, 4, 0.6);

    const HelixClassOpinion agree = dempsterCombine(chair, chair);
    EXPECT_EQ(agree.dominantClass(), 3);
    EXPECT_GT(agree.confidence(), chair.confidence());
    EXPECT_NEAR(agree.confidence(), 0.84, 1e-12);  // 1 - 0.4^2
    EXPECT_LT(agree.vacuity, chair.vacuity);

    double k = 0.0;
    const HelixClassOpinion conflict = dempsterCombine(chair, table, &k);
    EXPECT_NEAR(k, 0.36, 1e-12);
    EXPECT_LT(conflict.mass(3), chair.mass(3));
    EXPECT_NEAR(conflict.mass(3), 0.24 / 0.64, 1e-12);
    EXPECT_NEAR(conflict.mass(4), 0.24 / 0.64, 1e-12);
    EXPECT_NEAR(conflict.total(), 1.0, 1e-12);
}

TEST(HelixClassOpinionTest, TotalConflictKeepsPrior) {
    const HelixClassOpinion a = HelixClassOpinion::simple(4, 0, 1.0);
    const HelixClassOpinion b = HelixClassOpinion::simple(4, 1, 1.0);
    double k = 0.0;
    const HelixClassOpinion c = dempsterCombine(a, b, &k);
    EXPECT_DOUBLE_EQ(k, 1.0);
    EXPECT_DOUBLE_EQ(c.mass(0), 1.0);
    EXPECT_NEAR(c.total(), 1.0, 1e-12);
}

TEST(HelixClassOpinionTest, AccessorsAndNormalize) {
    HelixClassOpinion o(3);
    EXPECT_EQ(o.dominantClass(), -1);
    EXPECT_DOUBLE_EQ(o.confidence(), 0.0);
    EXPECT_DOUBLE_EQ(o.total(), 1.0);

    o.masses = {2.0, -1.0, 2.0};
    o.vacuity = 0.0;
    o.normalize();
    EXPECT_DOUBLE_EQ(o.mass(0), 0.5);
    EXPECT_DOUBLE_EQ(o.mass(1), 0.0);
    EXPECT_EQ(o.dominantClass(), 0);  // lowest id wins the tie
    EXPECT_DOUBLE_EQ(o.mass(7), 0.0);
    EXPECT_DOUBLE_EQ(o.mass(-1), 0.0);

    o.masses = {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    o.normalize();
    EXPECT_DOUBLE_EQ(o.vacuity, 1.0);
    EXPECT_DOUBLE_EQ(o.total(), 1.0);

    // Different sizes are padded.
    const HelixClassOpinion p = dempsterCombine(HelixClassOpinion::simple(2, 1, 0.5),
                                                HelixClassOpinion::simple(5, 4, 0.5));
    EXPECT_EQ(p.numClasses(), 5);
    EXPECT_NEAR(p.total(), 1.0, 1e-12);
}

// =============================================================================
// Kuhn-Munkres assignment
// =============================================================================

TEST(HelixAssignmentTest, EqualsBruteForceOnRandomMatrices) {
    std::mt19937 rng(20261113);
    int rectangular = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const int rows = 1 + static_cast<int>(rng() % 6);
        const int cols = 1 + static_cast<int>(rng() % 6);
        if (rows != cols) ++rectangular;
        Eigen::MatrixXd cost(rows, cols);
        const bool integer_costs = (trial % 2) == 0;  // integers give many ties
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                cost(i, j) = integer_costs ? static_cast<double>(rng() % 10)
                                           : uniform(rng, -5.0, 10.0);
            }
        }

        double total = 0.0;
        const std::vector<int> a = solveAssignment(cost, &total);
        ASSERT_EQ(a.size(), static_cast<size_t>(rows));

        // Valid: distinct columns, min(rows, cols) pairs.
        std::vector<int> used(static_cast<size_t>(cols), 0);
        int assigned = 0;
        double sum = 0.0;
        for (int i = 0; i < rows; ++i) {
            const int j = a[static_cast<size_t>(i)];
            if (j < 0) continue;
            ASSERT_LT(j, cols);
            EXPECT_EQ(used[static_cast<size_t>(j)]++, 0);
            sum += cost(i, j);
            ++assigned;
        }
        EXPECT_EQ(assigned, std::min(rows, cols));
        EXPECT_NEAR(sum, total, 1e-9);
        EXPECT_NEAR(total, bruteForceAssignment(cost), 1e-9)
            << "trial " << trial << " " << rows << "x" << cols;
    }
    EXPECT_GT(rectangular, 100);
}

TEST(HelixAssignmentTest, BeatsGreedyOnCrossedCase) {
    // Greedy by row takes (0,0) = 1 and is left with (1,1) = 100.
    Eigen::MatrixXd cost(2, 2);
    cost << 1.0, 2.0,
            1.0, 100.0;
    double total = 0.0;
    const std::vector<int> a = solveAssignment(cost, &total);
    EXPECT_EQ(a[0], 1);
    EXPECT_EQ(a[1], 0);
    EXPECT_DOUBLE_EQ(total, 3.0);
}

TEST(HelixAssignmentTest, DegenerateInputs) {
    EXPECT_TRUE(solveAssignment(Eigen::MatrixXd(0, 0)).empty());
    const std::vector<int> no_cols = solveAssignment(Eigen::MatrixXd(3, 0));
    ASSERT_EQ(no_cols.size(), 3u);
    EXPECT_EQ(no_cols[0], -1);

    // More rows than columns: one row stays unassigned.
    Eigen::MatrixXd tall(3, 1);
    tall << 5.0, 1.0, 3.0;
    const std::vector<int> a = solveAssignment(tall);
    EXPECT_EQ(a[0], -1);
    EXPECT_EQ(a[1], 0);
    EXPECT_EQ(a[2], -1);

    // Non-finite costs are treated as very large, never chosen when avoidable.
    Eigen::MatrixXd inf(2, 2);
    inf << std::numeric_limits<double>::infinity(), 1.0,
           2.0, std::numeric_limits<double>::quiet_NaN();
    const std::vector<int> b = solveAssignment(inf);
    EXPECT_EQ(b[0], 1);
    EXPECT_EQ(b[1], 0);
}

// =============================================================================
// Sensor view
// =============================================================================

TEST(HelixSensorViewTest, FieldOfViewAndRange) {
    HelixSensorView view = HelixSensorView::fromYaw(Eigen::Vector3d(1.0, 1.0, 0.5), kPi / 2);
    // Looks along +y.
    EXPECT_TRUE(view.contains(Eigen::Vector3d(1.0, 3.0, 0.5)));
    EXPECT_FALSE(view.contains(Eigen::Vector3d(1.0, -1.0, 0.5)));  // behind
    EXPECT_FALSE(view.contains(Eigen::Vector3d(3.0, 1.0, 0.5)));   // to the side
    EXPECT_FALSE(view.contains(Eigen::Vector3d(1.0, 1.2, 0.5)));   // too close
    EXPECT_FALSE(view.contains(Eigen::Vector3d(1.0, 5.0, 0.5)));   // too far
    EXPECT_FALSE(view.contains(Eigen::Vector3d(1.0, 3.0, 2.5)));   // above the frustum

    // Margins shrink the view.
    const Eigen::Vector3d edge(1.0 - 2.0 * std::tan(0.70), 3.0, 0.5);  // azimuth 0.70 rad
    EXPECT_TRUE(view.contains(edge));
    EXPECT_FALSE(view.contains(edge, 0.1));
    EXPECT_TRUE(view.contains(Eigen::Vector3d(1.0, 3.9, 0.5)));
    EXPECT_FALSE(view.contains(Eigen::Vector3d(1.0, 3.9, 0.5), 0.0, 0.25));
}

TEST(HelixSensorViewTest, OpticalFrameConvention) {
    // Optical frame of a level camera looking along map +x:
    // z_opt = +x, x_opt = -y (right), y_opt = -z (down).
    Eigen::Matrix3d R;
    R.col(0) = Eigen::Vector3d(0.0, -1.0, 0.0);
    R.col(1) = Eigen::Vector3d(0.0, 0.0, -1.0);
    R.col(2) = Eigen::Vector3d(1.0, 0.0, 0.0);
    const HelixSensorView view = HelixSensorView::fromOptical(Eigen::Vector3d::Zero(), R);
    EXPECT_TRUE(view.rotation.isApprox(Eigen::Matrix3d::Identity(), 1e-12));
    EXPECT_NEAR(view.rotation.determinant(), 1.0, 1e-12);
    EXPECT_TRUE(view.contains(Eigen::Vector3d(2.0, 0.0, 0.0)));
    EXPECT_FALSE(view.contains(Eigen::Vector3d(-2.0, 0.0, 0.0)));
}

// =============================================================================
// Landmark map: association and EKF
// =============================================================================

// The legacy tracker compared sensor-frame detections with world-frame
// tracks, so one static object seen from 6 poses gave 5 tracks. Here every
// detection is converted to the map frame with the sensor pose first.
TEST(HelixObjectMapTest, StaticObjectSeenFromSixPosesIsOneConfirmedTrack) {
    const Eigen::Vector3d truth(5.0, 2.0, 0.6);
    std::mt19937 rng(7);
    HelixObjectMap map;

    double t = 10.0;
    for (int k = 0; k < 6; ++k) {
        // Sensor pose T_WS: far from identity, different every frame.
        const double yaw = 0.4 + 0.5 * k;
        const Eigen::Vector3d p_ws(5.0 - 2.5 * std::cos(yaw), 2.0 - 2.5 * std::sin(yaw), 0.5);
        Eigen::Matrix3d R_ws;
        R_ws << std::cos(yaw), -std::sin(yaw), 0.0,
                std::sin(yaw),  std::cos(yaw), 0.0,
                0.0, 0.0, 1.0;

        // Measurement in the SENSOR frame, with noise.
        const Eigen::Vector3d noise(0.02 * gaussian(rng), 0.02 * gaussian(rng), 0.02 * gaussian(rng));
        const Eigen::Vector3d z_sensor = R_ws.transpose() * (truth - p_ws) + noise;
        EXPECT_GT((z_sensor - truth).norm(), 1.0);  // the two frames really differ

        // The caller converts to the map frame with its pose estimate.
        const Eigen::Vector3d z_map = R_ws * z_sensor + p_ws;
        const HelixObjectUpdateResult r =
            map.update({makeDetection(z_map, 3, 0.05)}, t, HelixSensorView::fromYaw(p_ws, yaw));
        EXPECT_EQ(r.events.size(), k == 0 ? 0u : 1u);
        EXPECT_EQ(r.new_ids.size(), k == 0 ? 1u : 0u);
        t += 0.5;
    }

    EXPECT_EQ(map.size(), 1u);
    const HelixLandmarkList lms = map.landmarks();
    ASSERT_EQ(lms.size(), 1u);
    EXPECT_TRUE(lms[0].confirmed);
    EXPECT_EQ(lms[0].num_observations, 6u);
    EXPECT_EQ(lms[0].class_id, 3);
    EXPECT_LT((lms[0].position - truth).norm(), 0.05);
    EXPECT_LT(maxDiag(lms[0].position_cov), kTauObs);
}

TEST(HelixObjectMapTest, ConfirmedAfterMinObservations) {
    HelixObjectMapConfig cfg;
    cfg.min_observations = 3;
    HelixObjectMap map(cfg);
    const Eigen::Vector3d p(2.0, 0.0, 0.5);

    map.update({makeDetection(p, 3, 0.05)}, 0.0);
    EXPECT_TRUE(map.landmarks().empty());
    EXPECT_EQ(map.tracks()[0].state, HelixTrackState::TENTATIVE);
    map.update({makeDetection(p, 3, 0.05)}, 0.5);
    EXPECT_TRUE(map.landmarks().empty());
    const HelixObjectUpdateResult r = map.update({makeDetection(p, 3, 0.05)}, 1.0);
    ASSERT_EQ(r.events.size(), 1u);
    EXPECT_TRUE(r.events[0].confirmed);
    EXPECT_EQ(map.landmarks().size(), 1u);
    EXPECT_EQ(map.numConfirmed(), 1u);

    // Default rule: the creating detection plus one association.
    HelixObjectMap def;
    def.update({makeDetection(p, 3, 0.05)}, 0.0);
    EXPECT_TRUE(def.landmarks().empty());
    def.update({makeDetection(p, 3, 0.05)}, 0.5);
    EXPECT_EQ(def.landmarks().size(), 1u);
}

TEST(HelixObjectMapTest, NewLandmarkStartsAtMeasurementCovariance) {
    HelixObjectMap map;
    ObjectDetection d = makeDetection(Eigen::Vector3d(2.0, 1.0, 0.5), 3, 0.2);
    d.R = Eigen::Vector3d(0.04, 0.09, 0.01).asDiagonal();
    map.update({d}, 0.0);
    ASSERT_EQ(map.size(), 1u);
    const HelixObjectTrack& t = map.tracks()[0];
    EXPECT_TRUE(t.P.isApprox(d.R, 1e-12));
    EXPECT_TRUE(t.D.isZero());
    EXPECT_EQ(t.num_observations, 1u);
    EXPECT_EQ(t.id, 1u);
    EXPECT_EQ(map.findTrack(1), &t);
    EXPECT_EQ(map.findTrack(99), nullptr);
}

TEST(HelixObjectMapTest, CovarianceShrinksButNeverBelowFloor) {
    HelixObjectMap map;
    const double floor_var = map.config().sigma_min * map.config().sigma_min;
    const Eigen::Vector3d p(2.0, 0.5, 0.4);

    double t = 0.0;
    double prev = std::numeric_limits<double>::infinity();
    int strict_decreases = 0;
    for (int k = 0; k < 60; ++k) {
        map.update({makeDetection(p, 3, 0.1)}, t);
        t += 0.5;
        const Eigen::Matrix3d& P = map.tracks()[0].P;
        const double cur = maxDiag(P);
        EXPECT_LE(cur, prev + 1e-15);
        if (cur < prev - 1e-9) ++strict_decreases;
        prev = cur;
        EXPECT_GE(minEigenvalue(P), floor_var - 1e-12);
        EXPECT_TRUE(P.isApprox(P.transpose(), 1e-12));
    }
    // 0.01 / n reaches the floor 9e-4 at n = 12.
    EXPECT_GE(strict_decreases, 10);
    EXPECT_NEAR(prev, floor_var, 1e-12);
    EXPECT_EQ(map.size(), 1u);
}

TEST(HelixObjectMapTest, EkfUpdateMatchesClosedForm) {
    HelixObjectMapConfig cfg;
    cfg.sigma_min = 0.0;
    HelixObjectMap map(cfg);
    ObjectDetection d1 = makeDetection(Eigen::Vector3d(1.0, 0.0, 0.0), 3, 0.2);
    ObjectDetection d2 = makeDetection(Eigen::Vector3d(1.3, 0.1, -0.1), 3, 0.1);
    map.update({d1}, 0.0);
    const HelixObjectUpdateResult r = map.update({d2}, 1.0);
    ASSERT_EQ(r.events.size(), 1u);

    // Scalar-per-axis fusion of N(1.0, 0.04) and N(z, 0.01).
    const double k = 0.04 / 0.05;
    const HelixObjectTrack& t = map.tracks()[0];
    EXPECT_NEAR(t.position.x(), 1.0 + k * 0.3, 1e-12);
    EXPECT_NEAR(t.position.y(), k * 0.1, 1e-12);
    EXPECT_NEAR(t.P(0, 0), 0.04 * 0.01 / 0.05, 1e-12);
    EXPECT_TRUE(r.events[0].innovation.isApprox(Eigen::Vector3d(0.3, 0.1, -0.1), 1e-12));
    EXPECT_NEAR(r.events[0].S(0, 0), 0.05, 1e-12);
    EXPECT_NEAR(r.events[0].mahalanobis2, (0.09 + 0.01 + 0.01) / 0.05, 1e-9);
}

TEST(HelixObjectMapTest, UpdatesAreRateLimited) {
    HelixObjectMap map;
    const Eigen::Vector3d p(2.0, 0.0, 0.5);
    map.update({makeDetection(p, 3, 0.1)}, 0.0);

    // 30 Hz frames: only every 0.2 s is fused, and no duplicate appears.
    int fused = 0, limited = 0;
    for (int k = 1; k <= 30; ++k) {
        const HelixObjectUpdateResult r = map.update({makeDetection(p, 3, 0.1)}, k / 30.0);
        fused += static_cast<int>(r.events.size());
        limited += r.num_rate_limited;
        ASSERT_EQ(r.detection_landmark.size(), 1u);
        EXPECT_EQ(r.detection_landmark[0], 1);
    }
    EXPECT_EQ(map.size(), 1u);
    EXPECT_EQ(fused, 5);
    EXPECT_EQ(limited, 25);
    EXPECT_EQ(map.tracks()[0].num_observations, 6u);
}

TEST(HelixObjectMapTest, AssignmentIsOptimalNotGreedy) {
    HelixObjectMap map;
    double t = 0.0;
    const uint32_t a = seedLandmark(map, Eigen::Vector3d(0.0, 0.0, 0.0), 3, 0.5, 1, t);
    const uint32_t b = seedLandmark(map, Eigen::Vector3d(4.0, 0.0, 0.0), 3, 0.5, 1, t);
    ASSERT_NE(a, b);
    ASSERT_EQ(map.size(), 2u);

    // Detection 0 lies between the two and slightly closer to A; detection 1
    // is on the far side of A. Greedy in detection order gives 0->A and
    // leaves detection 1 with B, 5.2 m away; the optimum is 0->B, 1->A.
    const std::vector<ObjectDetection> dets = {
        makeDetection(Eigen::Vector3d(1.9, 0.0, 0.0), 3, 1.2),
        makeDetection(Eigen::Vector3d(-1.2, 0.0, 0.0), 3, 1.2)};
    const HelixObjectUpdateResult r = map.update(dets, t);
    ASSERT_EQ(r.detection_landmark.size(), 2u);
    EXPECT_EQ(r.detection_landmark[0], static_cast<int64_t>(b));
    EXPECT_EQ(r.detection_landmark[1], static_cast<int64_t>(a));
    EXPECT_EQ(map.size(), 2u);
}

TEST(HelixObjectMapTest, ClassGateAndMergeGroups) {
    const Eigen::Vector3d p(2.0, 0.0, 0.5);

    // A chair never associates with a cabinet at the same place.
    HelixObjectMap map;
    map.update({makeDetection(p, 3, 0.1)}, 0.0);
    map.update({makeDetection(p, 2, 0.1)}, 1.0);
    EXPECT_EQ(map.size(), 2u);

    // Table and desk share a merge group by default.
    HelixObjectMap merged;
    merged.update({makeDetection(p, 4, 0.1)}, 0.0);
    merged.update({makeDetection(p, 7, 0.1)}, 1.0);
    EXPECT_EQ(merged.size(), 1u);

    // The gate can be switched off.
    HelixObjectMapConfig cfg;
    cfg.require_class_match = false;
    HelixObjectMap open(cfg);
    open.update({makeDetection(p, 3, 0.1)}, 0.0);
    open.update({makeDetection(p, 2, 0.1)}, 1.0);
    EXPECT_EQ(open.size(), 1u);

    // Far detections of the same class are outside the gate.
    HelixObjectMap far;
    far.update({makeDetection(p, 3, 0.1)}, 0.0);
    far.update({makeDetection(p + Eigen::Vector3d(1.0, 0.0, 0.0), 3, 0.1)}, 1.0);
    EXPECT_EQ(far.size(), 2u);

    // Two detections of one frame never share a landmark. (The second one
    // lies inside the landmark's box, so the partial-view test is switched
    // off here to see the plain assignment.)
    HelixObjectMapConfig no_overlap;
    no_overlap.birth_overlap_margin = -1.0;
    HelixObjectMap two(no_overlap);
    two.update({makeDetection(p, 3, 0.1)}, 0.0);
    const HelixObjectUpdateResult r = two.update(
        {makeDetection(p + Eigen::Vector3d(0.02, 0.0, 0.0), 3, 0.1),
         makeDetection(p + Eigen::Vector3d(0.05, 0.0, 0.0), 3, 0.1)}, 1.0);
    EXPECT_EQ(two.size(), 2u);
    EXPECT_EQ(r.detection_landmark[0], 1);
    EXPECT_EQ(r.detection_landmark[1], 2);

    // With the default partial-view test the second one is fused nowhere and
    // starts no duplicate.
    HelixObjectMap split;
    split.update({makeDetection(p, 3, 0.1)}, 0.0);
    const HelixObjectUpdateResult rs = split.update(
        {makeDetection(p + Eigen::Vector3d(0.02, 0.0, 0.0), 3, 0.1),
         makeDetection(p + Eigen::Vector3d(0.05, 0.0, 0.0), 3, 0.1)}, 1.0);
    EXPECT_EQ(split.size(), 1u);
    EXPECT_EQ(rs.detection_landmark[0], 1);
    EXPECT_EQ(rs.detection_landmark[1], -1);
    EXPECT_EQ(rs.num_suppressed_births, 1);
}

TEST(HelixObjectMapTest, ClassOpinionIsFusedWithDempster) {
    HelixObjectMap map;
    const Eigen::Vector3d p(2.0, 0.0, 0.5);
    double t = 0.0;

    map.update({makeDetection(p, 4, 0.1, 0.6)}, t);
    double prev_conf = map.tracks()[0].opinion.confidence();
    EXPECT_NEAR(prev_conf, 0.6, 1e-12);

    // Agreement raises the confidence and lowers the vacuity.
    for (int k = 0; k < 3; ++k) {
        t += 0.5;
        map.update({makeDetection(p, 4, 0.1, 0.6)}, t);
        const HelixClassOpinion& o = map.tracks()[0].opinion;
        EXPECT_GT(o.confidence(), prev_conf);
        EXPECT_NEAR(o.total(), 1.0, 1e-12);
        prev_conf = o.confidence();
    }
    EXPECT_EQ(map.landmarks()[0].class_id, 4);

    // A conflicting opinion (desk, same merge group) lowers it.
    t += 0.5;
    map.update({makeDetection(p, 7, 0.1, 0.6)}, t);
    EXPECT_LT(map.tracks()[0].opinion.confidence(), prev_conf);
    EXPECT_NEAR(map.tracks()[0].opinion.total(), 1.0, 1e-12);

    // A vacuous detection changes nothing.
    const HelixClassOpinion before = map.tracks()[0].opinion;
    ObjectDetection vac = makeDetection(p, 4, 0.1);
    vac.opinion = HelixClassOpinion::vacuous(13);
    t += 0.5;
    map.update({vac}, t);
    EXPECT_NEAR(map.tracks()[0].opinion.mass(4), before.mass(4), 1e-12);
    EXPECT_NEAR(map.tracks()[0].opinion.vacuity, before.vacuity, 1e-12);

    // The belief never becomes dogmatic: the class can still flip after
    // consistent contrary evidence.
    for (int k = 0; k < 400; ++k) {
        t += 0.5;
        map.update({makeDetection(p, 4, 0.1, 0.9)}, t);
    }
    EXPECT_GE(map.tracks()[0].opinion.vacuity, map.config().class_theta_floor - 1e-12);
    EXPECT_EQ(map.landmarks()[0].class_id, 4);
    for (int k = 0; k < 10; ++k) {
        t += 0.5;
        map.update({makeDetection(p, 7, 0.1, 0.9)}, t);
        EXPECT_NEAR(map.tracks()[0].opinion.total(), 1.0, 1e-12);
    }
    EXPECT_EQ(map.landmarks()[0].class_id, 7);
    EXPECT_EQ(map.size(), 1u);
}

TEST(HelixObjectMapTest, ShapeIsSmoothed) {
    HelixObjectMap map;
    const Eigen::Vector3d p(2.0, 0.0, 0.5);
    ObjectDetection d = makeDetection(p, 3, 0.1);
    d.dimensions = Eigen::Vector3d(1.0, 0.5, 1.0);
    d.yaw = 0.05;
    map.update({d}, 0.0);

    // Yaw is pi-periodic: 3.10 rad is 0.09 rad away from 0.05, not 3.05.
    ObjectDetection e = d;
    e.dimensions = Eigen::Vector3d(2.0, 0.5, 1.0);
    e.yaw = 3.10;
    e.shape = HelixShape::CYLINDER;
    map.update({e}, 1.0);
    const HelixObjectTrack& t = map.tracks()[0];
    EXPECT_NEAR(t.dimensions.x(), 1.3, 1e-12);
    EXPECT_NEAR(t.dimensions.y(), 0.5, 1e-12);
    const double expected_yaw = 0.05 + 0.3 * (3.10 - kPi - 0.05);
    EXPECT_NEAR(t.yaw, expected_yaw, 1e-9);
    EXPECT_EQ(t.shape, HelixShape::CUBOID);  // 1 vote each: lowest enum wins

    map.update({e}, 2.0);
    EXPECT_EQ(map.tracks()[0].shape, HelixShape::CYLINDER);
    EXPECT_EQ(map.landmarks()[0].shape, HelixShape::CYLINDER);
}

TEST(HelixObjectMapTest, RejectsNonFiniteDetections) {
    HelixObjectMap map;
    ObjectDetection bad = makeDetection(Eigen::Vector3d(1.0, 0.0, 0.0), 3, 0.1);
    bad.centroid.x() = std::numeric_limits<double>::quiet_NaN();
    const HelixObjectUpdateResult r =
        map.update({bad, makeDetection(Eigen::Vector3d(2.0, 0.0, 0.0), 3, 0.1)}, 0.0);
    EXPECT_EQ(map.size(), 1u);
    ASSERT_EQ(r.detection_landmark.size(), 2u);
    EXPECT_EQ(r.detection_landmark[0], -1);
    EXPECT_EQ(r.detection_landmark[1], 1);
}

// =============================================================================
// Landmark map: covariance growth between sightings
// =============================================================================

TEST(HelixObjectMapTest, DriftGrowsWithDistanceFollowingTheModel) {
    HelixObjectMap map;
    const HelixObjectMapConfig& cfg = map.config();
    const double L = 3.0;  // lateral offset of the landmark from the path
    double t = 0.0;
    seedLandmark(map, Eigen::Vector3d(0.0, L, 0.0), 3, 0.1, 4, t);
    const Eigen::Matrix3d P_plus = map.tracks()[0].P;
    ASSERT_EQ(map.landmarks().size(), 1u);
    EXPECT_LT(maxDiag(map.landmarks()[0].position_cov), kTauObs);

    // Drive along +x: the lever arm perpendicular to x stays L, so
    //   P_xx(s) = P_plus + (q_xy + q_psi_s L^2) s          (exact)
    //   P_yy(s) = P_plus + q_xy s + q_psi_s sum(x_k^2 Ds)  (-> s^3 / 3)
    //   P_zz(s) = P_plus + q_z s
    const double q_eff = cfg.q_xy + cfg.q_psi_s * L * L;
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
    double prev = maxDiag(map.landmarks()[0].position_cov);
    double s_obs = -1.0, s_lc = -1.0;
    double lever2 = 0.0;  // sum of x_k^2 Ds: the along-track lever arm
    for (int k = 1; k <= 300; ++k) {
        ASSERT_TRUE(map.addOdometryIncrement(p, Eigen::Vector3d(0.1, 0.0, 0.0), 0.0, 0.1));
        lever2 += p.x() * p.x() * 0.1;
        p.x() += 0.1;
        const double s = 0.1 * k;
        const HelixLandmark lm = map.landmarks()[0];
        EXPECT_NEAR(lm.position_cov(0, 0), P_plus(0, 0) + q_eff * s, 1e-9);
        EXPECT_NEAR(lm.position_cov(2, 2), P_plus(2, 2) + cfg.q_z * s, 1e-9);
        EXPECT_NEAR(lm.position_cov(1, 1),
                    P_plus(1, 1) + cfg.q_xy * s + cfg.q_psi_s * lever2, 1e-9);
        EXPECT_NEAR(lm.distance_since_seen, s, 1e-9);
        EXPECT_GE(minEigenvalue(map.tracks()[0].D), -1e-12);

        const double cur = lm.position_cov(0, 0);
        EXPECT_GT(cur, prev - 1e-15);  // monotone
        prev = cur;
        if (s_obs < 0.0 && cur > kTauObs) s_obs = s;
        if (s_lc < 0.0 && cur > kTauLc) s_lc = s;
    }
    // Trigger distance s* = (tau - P_plus) / q_eff, within one step.
    EXPECT_NEAR(s_obs, (kTauObs - P_plus(0, 0)) / q_eff, 0.1 + 1e-9);
    EXPECT_NEAR(s_lc, (kTauLc - P_plus(0, 0)) / q_eff, 0.1 + 1e-9);
    EXPECT_NEAR(map.odometer(), 30.0, 1e-9);
    EXPECT_NEAR(lever2, 30.0 * 30.0 * 30.0 / 3.0, 0.01 * 9000.0);

    // Without a sighting the filtered covariance itself is untouched.
    EXPECT_TRUE(map.tracks()[0].P.isApprox(P_plus, 1e-15));
}

TEST(HelixObjectMapTest, FarLandmarkGrowsFasterUnderYawMotion) {
    HelixObjectMap map;
    const HelixObjectMapConfig& cfg = map.config();
    double t = 0.0;
    const uint32_t near_id = seedLandmark(map, Eigen::Vector3d(1.0, 0.0, 0.0), 3, 0.05, 2, t);
    const uint32_t far_id = seedLandmark(map, Eigen::Vector3d(5.0, 0.0, 0.0), 3, 0.05, 2, t);
    ASSERT_NE(near_id, far_id);

    // Standing still adds nothing (q_t = q_psi_t = 0).
    for (int k = 0; k < 50; ++k) {
        ASSERT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.0, 1.0));
    }
    EXPECT_TRUE(map.findTrack(near_id)->D.isZero());
    EXPECT_TRUE(map.findTrack(far_id)->D.isZero());

    // Rotate in place by 2 rad in total, in both directions.
    for (int k = 0; k < 20; ++k) {
        const double dpsi = (k % 2 == 0) ? 0.1 : -0.1;
        ASSERT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), dpsi, 0.1));
    }
    const Eigen::Matrix3d Dn = map.findTrack(near_id)->D;
    const Eigen::Matrix3d Df = map.findTrack(far_id)->D;
    // Lever arm along x: the growth is along y only, q_psi_r * |dpsi| * L^2.
    EXPECT_NEAR(Dn(1, 1), cfg.q_psi_r * 2.0 * 1.0, 1e-12);
    EXPECT_NEAR(Df(1, 1), cfg.q_psi_r * 2.0 * 25.0, 1e-12);
    EXPECT_NEAR(Df(1, 1) / Dn(1, 1), 25.0, 1e-9);
    EXPECT_NEAR(Dn(0, 0), 0.0, 1e-15);  // no radial growth
    EXPECT_NEAR(Df(0, 0), 0.0, 1e-15);
    EXPECT_NEAR(Df(2, 2), 0.0, 1e-15);
    EXPECT_DOUBLE_EQ(map.odometer(), 0.0);

    // The same holds for translation: both get q_xy s, the far one more yaw
    // leverage on top.
    HelixObjectMap moving;
    t = 0.0;
    seedLandmark(moving, Eigen::Vector3d(0.0, 1.0, 0.0), 3, 0.05, 2, t);
    seedLandmark(moving, Eigen::Vector3d(0.0, 5.0, 0.0), 3, 0.05, 2, t);
    drive(moving, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 5.0);
    EXPECT_NEAR(moving.tracks()[0].D(0, 0), (cfg.q_xy + cfg.q_psi_s * 1.0) * 5.0, 1e-9);
    EXPECT_NEAR(moving.tracks()[1].D(0, 0), (cfg.q_xy + cfg.q_psi_s * 25.0) * 5.0, 1e-9);
    EXPECT_GT(moving.tracks()[1].D(0, 0), moving.tracks()[0].D(0, 0));
}

TEST(HelixObjectMapTest, TimeAndHeightTermsOfTheDriftModel) {
    HelixObjectMapConfig cfg;
    cfg.q_t = 1e-4;
    cfg.q_psi_t = 1e-5;
    HelixObjectMap map(cfg);
    double t = 0.0;
    seedLandmark(map, Eigen::Vector3d(2.0, 0.0, 0.0), 3, 0.05, 2, t);

    // Hover for 10 s: Q = q_t Dt I and the yaw term q_psi_t Dt L^2 along y.
    ASSERT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.0, 10.0));
    const Eigen::Matrix3d D1 = map.tracks()[0].D;
    EXPECT_NEAR(D1(0, 0), 1e-3, 1e-15);
    EXPECT_NEAR(D1(1, 1), 1e-3 + 1e-4 * 4.0, 1e-15);
    EXPECT_NEAR(D1(2, 2), 1e-3, 1e-15);

    // Climb 0.5 m: only z grows, by q_z |Dz|.
    ASSERT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, -0.5), 0.0, 0.0));
    const Eigen::Matrix3d D2 = map.tracks()[0].D;
    EXPECT_NEAR(D2(0, 0), D1(0, 0), 1e-15);
    EXPECT_NEAR(D2(2, 2), D1(2, 2) + cfg.q_z * 0.5, 1e-15);
    EXPECT_NEAR(map.odometer(), 0.5, 1e-15);
}

TEST(HelixObjectMapTest, RejectsJumpsAndNonFiniteIncrements) {
    HelixObjectMap map;
    double t = 0.0;
    seedLandmark(map, Eigen::Vector3d(2.0, 1.0, 0.0), 3, 0.05, 2, t);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_FALSE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d(1.5, 0.0, 0.0), 0.0, 0.1));
    EXPECT_FALSE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.8, 0.0, 0.8), 0.0, 0.1));
    EXPECT_FALSE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d(nan, 0.0, 0.0), 0.0, 0.1));
    EXPECT_FALSE(map.addOdometryIncrement(Eigen::Vector3d(nan, 0.0, 0.0), Eigen::Vector3d::Zero(), 0.0, 0.1));
    EXPECT_FALSE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), nan, 0.1));
    EXPECT_FALSE(map.addOdometryCovarianceIncrement(Eigen::Matrix3d::Identity() * nan, 0.0, Eigen::Vector3d::Zero()));
    EXPECT_FALSE(map.addOdometryCovarianceIncrement(Eigen::Matrix3d::Identity(), 0.0, Eigen::Vector3d::Zero(), 5.0));
    EXPECT_TRUE(map.tracks()[0].D.isZero());
    EXPECT_DOUBLE_EQ(map.odometer(), 0.0);

    // A step of exactly max_step_m is accepted; a yaw difference that
    // crossed the +-pi cut is unwrapped.
    EXPECT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d(1.0, 0.0, 0.0), 0.0, 0.1));
    const double before = map.tracks()[0].D(1, 1);
    EXPECT_TRUE(map.addOdometryIncrement(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 2.0 * kPi - 0.1, 0.1));
    EXPECT_NEAR(map.tracks()[0].D(1, 1) - before, map.config().q_psi_r * 0.1 * 4.0, 1e-12);
}

TEST(HelixObjectMapTest, OdometryCovarianceIncrementIsPsdClamped) {
    HelixObjectMap map;
    double t = 0.0;
    seedLandmark(map, Eigen::Vector3d(3.0, 4.0, 0.0), 3, 0.05, 2, t);
    const Eigen::Vector3d robot(1.0, 1.0, 0.0);

    // A PSD increment is added as is, with the yaw lever arm.
    Eigen::Matrix3d dS;
    dS << 0.02, 0.005, 0.0,
          0.005, 0.03, 0.0,
          0.0, 0.0, 0.01;
    ASSERT_TRUE(map.addOdometryCovarianceIncrement(dS, 1e-3, robot, 0.4));
    const Eigen::Vector3d J(-3.0, 2.0, 0.0);
    EXPECT_TRUE(map.tracks()[0].D.isApprox(dS + 1e-3 * J * J.transpose(), 1e-12));
    EXPECT_NEAR(map.odometer(), 0.4, 1e-15);
    EXPECT_NEAR(map.landmarks()[0].distance_since_seen, 0.4, 1e-15);

    // An indefinite increment (the difference of two covariances) is clamped:
    // D never loses PSD-ness and never decreases.
    const Eigen::Matrix3d D_before = map.tracks()[0].D;
    Eigen::Matrix3d bad;
    bad << 0.01, 0.05, 0.0,
           0.05, 0.01, 0.0,
           0.0, 0.0, -0.02;
    ASSERT_TRUE(map.addOdometryCovarianceIncrement(bad, -5.0, robot));
    const Eigen::Matrix3d delta = map.tracks()[0].D - D_before;
    EXPECT_GE(minEigenvalue(delta), -1e-12);
    EXPECT_GE(minEigenvalue(map.tracks()[0].D), -1e-12);
    // Eigenvalues of `bad` are 0.06, -0.04, -0.02: only 0.06 survives.
    EXPECT_NEAR(delta.trace(), 0.06, 1e-12);
    EXPECT_NEAR(delta(2, 2), 0.0, 1e-12);
}

// A re-observation after a long unobserved excursion: the gate has widened
// with the drift, so the landmark is re-associated instead of duplicated,
// and the drift is reset so the loop-closure trigger switches off.
TEST(HelixObjectMapTest, DriftedReobservationReassociatesAndResetsDrift) {
    HelixObjectMap map;
    double t = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    const uint32_t id = seedLandmark(map, truth, 3, 0.05, 3, t);

    // 15 m out and 15 m back, without seeing the landmark.
    Eigen::Vector3d p = drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 15.0);
    p = drive(map, p, -Eigen::Vector3d::UnitX(), 15.0);
    EXPECT_LT(p.norm(), 1e-9);
    t += 60.0;

    // The published covariance crossed both planner thresholds.
    ASSERT_EQ(map.landmarks().size(), 1u);
    const HelixLandmark drifted = map.landmarks()[0];
    EXPECT_GT(maxDiag(drifted.position_cov), kTauLc);
    EXPECT_NEAR(drifted.distance_since_seen, 30.0, 1e-9);
    const Eigen::Matrix3d D_before = map.findTrack(id)->D;
    const Eigen::Matrix3d P_before = map.findTrack(id)->P;
    EXPECT_GT(maxDiag(D_before), kTauLc);

    // The odometry drifted by 0.8 m: the detection lands 0.8 m off.
    const Eigen::Vector3d z = truth + Eigen::Vector3d(0.8, 0.0, 0.0);
    const ObjectDetection det = makeDetection(z, 3, 0.05);
    const HelixObjectUpdateResult r = map.update({det}, t);

    EXPECT_EQ(map.size(), 1u) << "duplicate landmark";
    EXPECT_TRUE(r.new_ids.empty());
    ASSERT_EQ(r.events.size(), 1u);
    const HelixAssociationEvent& ev = r.events[0];
    EXPECT_EQ(ev.landmark_id, id);
    EXPECT_EQ(ev.detection_index, 0);
    EXPECT_TRUE(ev.innovation.isApprox(Eigen::Vector3d(0.8, 0.0, 0.0), 1e-9));
    EXPECT_TRUE(ev.S.isApprox(P_before + D_before + det.R, 1e-12));
    EXPECT_TRUE(ev.D_before.isApprox(D_before, 1e-15));
    EXPECT_DOUBLE_EQ(ev.max_drift_var, maxDiag(D_before));
    EXPECT_DOUBLE_EQ(ev.max_published_var, maxDiag(P_before + D_before));
    EXPECT_LT(ev.mahalanobis2, map.config().chi2_gate);
    EXPECT_TRUE(ev.loop_closure);
    EXPECT_TRUE(ev.confirmed);

    // D is reset and the published covariance is back under both thresholds.
    const HelixObjectTrack* tr = map.findTrack(id);
    ASSERT_NE(tr, nullptr);
    EXPECT_TRUE(tr->D.isZero());
    const HelixLandmark after = map.landmarks()[0];
    EXPECT_LT(maxDiag(after.position_cov), kTauObs);
    EXPECT_LT(maxDiag(after.position_cov), kTauLc);
    EXPECT_DOUBLE_EQ(after.distance_since_seen, 0.0);
    EXPECT_DOUBLE_EQ(after.last_seen, t);
    // The landmark is re-anchored to the drifted frame.
    EXPECT_LT((after.position - z).norm(), 0.02);
    EXPECT_GE(minEigenvalue(tr->P), 0.03 * 0.03 - 1e-12);

    // A re-observation after a short drive is not a loop closure.
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 1.0);
    t += 5.0;
    const HelixObjectUpdateResult r2 = map.update({makeDetection(z, 3, 0.05)}, t);
    ASSERT_EQ(r2.events.size(), 1u);
    EXPECT_FALSE(r2.events[0].loop_closure);
    EXPECT_GT(r2.events[0].max_drift_var, 0.0);
}

// Regression that shows why the growth model is needed: with the drift
// switched off, the same 0.8 m offset falls outside the gate.
TEST(HelixObjectMapTest, WithoutDriftModelTheReobservationSpawnsADuplicate) {
    HelixObjectMapConfig cfg;
    cfg.q_xy = cfg.q_z = cfg.q_psi_s = cfg.q_psi_r = 0.0;
    HelixObjectMap map(cfg);
    double t = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    seedLandmark(map, truth, 3, 0.05, 3, t);
    Eigen::Vector3d p = drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 15.0);
    drive(map, p, -Eigen::Vector3d::UnitX(), 15.0);
    t += 60.0;
    EXPECT_LT(maxDiag(map.landmarks()[0].position_cov), kTauObs);  // never triggers

    const HelixObjectUpdateResult r =
        map.update({makeDetection(truth + Eigen::Vector3d(0.8, 0.0, 0.0), 3, 0.05)}, t);
    EXPECT_EQ(map.size(), 2u);
    EXPECT_EQ(r.new_ids.size(), 1u);
    EXPECT_TRUE(r.events.empty());
}

TEST(HelixObjectMapTest, LoopClosureFlagUsesConfiguredThreshold) {
    HelixObjectMapConfig cfg;
    cfg.loop_closure_drift_var = 0.01;
    HelixObjectMap map(cfg);
    double t = 0.0;
    const Eigen::Vector3d p(0.0, 2.0, 0.0);
    seedLandmark(map, p, 3, 0.05, 2, t);
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 2.0);  // D_xx = 0.0224
    const HelixObjectUpdateResult r = map.update({makeDetection(p, 3, 0.05)}, t + 5.0);
    ASSERT_EQ(r.events.size(), 1u);
    EXPECT_NEAR(r.events[0].max_drift_var, (0.01 + 3e-4 * 4.0) * 2.0, 1e-3);
    EXPECT_TRUE(r.events[0].loop_closure);
}

// =============================================================================
// Landmark map: loop-closure correction
// =============================================================================

namespace {

HelixObjectMapConfig correctRobotConfig() {
    HelixObjectMapConfig cfg;
    cfg.loop_closure_mode = HelixLoopClosureMode::CORRECT_ROBOT;
    return cfg;
}

}  // namespace

// The default mode is today's behaviour: the landmark takes the landmark and
// the drift share, and nothing is reported for the robot.
TEST(HelixObjectLoopClosureTest, DefaultModeMovesTheLandmark) {
    EXPECT_EQ(HelixObjectMapConfig().loop_closure_mode, HelixLoopClosureMode::MOVE_LANDMARK);
    HelixObjectMap map;
    double t = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    const uint32_t id = seedLandmark(map, truth, 3, 0.05, 3, t);
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 10.0);
    t += 30.0;
    const Eigen::Vector3d before = map.findTrack(id)->position;
    const Eigen::Matrix3d P = map.findTrack(id)->P;
    const Eigen::Matrix3d D = map.findTrack(id)->D;

    const ObjectDetection det = makeDetection(truth + Eigen::Vector3d(0.4, -0.2, 0.0), 3, 0.05);
    const HelixObjectUpdateResult r = map.update({det}, t);
    ASSERT_EQ(r.events.size(), 1u);
    const HelixAssociationEvent& ev = r.events[0];
    const Eigen::Matrix3d S_inv = (P + D + det.R).inverse();
    EXPECT_FALSE(r.has_robot_correction);
    EXPECT_TRUE(r.robot_correction.isZero());
    EXPECT_FALSE(ev.anchor);
    EXPECT_TRUE(ev.robot_share.isZero());
    EXPECT_TRUE(ev.prior_shift.isZero());
    EXPECT_TRUE(ev.landmark_share.isApprox((P + D) * S_inv * ev.innovation, 1e-12));
    EXPECT_TRUE(ev.measurement_share.isApprox(det.R * S_inv * ev.innovation, 1e-12));
    EXPECT_LT((ev.landmark_share + ev.robot_share + ev.measurement_share - ev.innovation).norm(),
              1e-12);
    EXPECT_LT((map.findTrack(id)->position - (before + ev.landmark_share)).norm(), 1e-15);
}

// nu = P S^-1 nu + D S^-1 nu + R S^-1 nu: the landmark moves by the first
// share only and the second is reported for the robot.
TEST(HelixObjectLoopClosureTest, CorrectRobotSplitsTheInnovation) {
    HelixObjectMap map(correctRobotConfig());
    HelixObjectMap reference;  // MOVE_LANDMARK, same history
    double t = 0.0, t_ref = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    const uint32_t id = seedLandmark(map, truth, 3, 0.05, 3, t);
    seedLandmark(reference, truth, 3, 0.05, 3, t_ref);
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 6.0);
    drive(reference, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 6.0);
    t += 30.0;

    const Eigen::Vector3d before = map.findTrack(id)->position;
    const Eigen::Matrix3d P = map.findTrack(id)->P;
    const Eigen::Matrix3d D = map.findTrack(id)->D;
    ASSERT_GT(maxDiag(D), 0.0);
    const ObjectDetection det = makeDetection(truth + Eigen::Vector3d(0.3, 0.2, -0.05), 3, 0.2);
    const Eigen::Matrix3d S = P + D + det.R;
    const Eigen::Matrix3d S_inv = S.inverse();
    const Eigen::Vector3d nu = det.centroid - before;

    const HelixObjectUpdateResult r = map.update({det}, t);
    const HelixObjectUpdateResult r_ref = reference.update({det}, t);
    ASSERT_EQ(r.events.size(), 1u);
    const HelixAssociationEvent& ev = r.events[0];
    EXPECT_TRUE(ev.anchor);
    EXPECT_TRUE(ev.innovation.isApprox(nu, 1e-15));
    EXPECT_TRUE(ev.landmark_share.isApprox(P * S_inv * nu, 1e-12));
    EXPECT_TRUE(ev.robot_share.isApprox(D * S_inv * nu, 1e-12));
    EXPECT_TRUE(ev.measurement_share.isApprox(det.R * S_inv * nu, 1e-12));
    // The three shares are all of the innovation, and each is a real part.
    EXPECT_LT((ev.landmark_share + ev.robot_share + ev.measurement_share - nu).norm(), 1e-12);
    EXPECT_GT(ev.landmark_share.norm(), 1e-3);
    EXPECT_GT(ev.robot_share.norm(), 1e-3);
    EXPECT_GT(ev.measurement_share.norm(), 1e-3);
    EXPECT_TRUE(ev.robot_share_cov.isApprox(D - D * S_inv * D, 1e-12));
    EXPECT_GE(minEigenvalue(ev.robot_share_cov), -1e-12);
    EXPECT_TRUE(ev.prior_shift.isZero());

    // The result carries the same correction.
    EXPECT_TRUE(r.has_robot_correction);
    EXPECT_EQ(r.robot_correction_landmark, id);
    EXPECT_TRUE(r.robot_correction.isApprox(ev.robot_share, 1e-15));
    EXPECT_TRUE(r.robot_correction_cov.isApprox(ev.robot_share_cov, 1e-15));

    // The landmark received only its own share.
    EXPECT_LT((map.findTrack(id)->position - (before + P * S_inv * nu)).norm(), 1e-12);
    // Landmark share + robot share = what MOVE_LANDMARK gives the landmark.
    ASSERT_EQ(r_ref.events.size(), 1u);
    EXPECT_LT((ev.landmark_share + ev.robot_share - r_ref.events[0].landmark_share).norm(),
              1e-12);
    // The published covariance does not depend on the mode.
    EXPECT_TRUE(map.findTrack(id)->D.isZero());
    EXPECT_TRUE(map.findTrack(id)->P.isApprox(reference.tracks()[0].P, 1e-12));
}

// No drift since the last sighting: nothing is attributed to the robot and
// the update equals MOVE_LANDMARK.
TEST(HelixObjectLoopClosureTest, WithoutDriftNothingGoesToTheRobot) {
    HelixObjectMap map(correctRobotConfig());
    HelixObjectMap reference;
    double t = 0.0, t_ref = 0.0;
    const Eigen::Vector3d truth(1.0, 2.0, 0.5);
    const uint32_t id = seedLandmark(map, truth, 3, 0.05, 2, t);
    seedLandmark(reference, truth, 3, 0.05, 2, t_ref);
    ASSERT_TRUE(map.findTrack(id)->D.isZero());

    const ObjectDetection det = makeDetection(truth + Eigen::Vector3d(0.05, -0.03, 0.01), 3, 0.05);
    const HelixObjectUpdateResult r = map.update({det}, t);
    reference.update({det}, t);
    ASSERT_EQ(r.events.size(), 1u);
    EXPECT_FALSE(r.has_robot_correction);
    EXPECT_TRUE(r.robot_correction.isZero());
    EXPECT_FALSE(r.events[0].anchor);
    EXPECT_TRUE(r.events[0].robot_share.isZero());
    EXPECT_LT((r.events[0].landmark_share + r.events[0].measurement_share -
               r.events[0].innovation).norm(), 1e-12);
    EXPECT_LT((map.findTrack(id)->position - reference.tracks()[0].position).norm(), 1e-15);
}

// A well-localised landmark seen again after a long drive: the offset of the
// detection is the odometry drift, and one re-observation recovers it.
TEST(HelixObjectLoopClosureTest, RecoversAPureDriftOffsetFromOneReobservation) {
    HelixObjectMap map(correctRobotConfig());
    double t = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    const uint32_t id = seedLandmark(map, truth, 3, 0.02, 6, t);
    const Eigen::Vector3d stored = map.findTrack(id)->position;
    Eigen::Vector3d p = drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 15.0);
    drive(map, p, -Eigen::Vector3d::UnitX(), 15.0);
    t += 60.0;

    const Eigen::Vector3d drift(0.6, -0.5, 0.0);  // error of the pose estimate
    const HelixObjectUpdateResult r = map.update({makeDetection(truth + drift, 3, 0.02)}, t);
    ASSERT_TRUE(r.has_robot_correction);
    ASSERT_EQ(r.events.size(), 1u);
    EXPECT_TRUE(r.events[0].loop_closure);
    EXPECT_LT((r.robot_correction - drift).norm(), 0.02) << r.robot_correction.transpose();
    // The landmark stayed where it was mapped.
    EXPECT_LT((map.findTrack(id)->position - stored).norm(), 0.01);
    // The drift left after the correction is far smaller than before it.
    EXPECT_LT(maxDiag(r.robot_correction_cov), 0.01 * r.events[0].max_drift_var);

    // With the corrected pose the next detection lands on the landmark.
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 0.5);
    t += 1.0;
    const Eigen::Vector3d residual = drift - r.robot_correction;
    const HelixObjectUpdateResult r2 = map.update({makeDetection(truth + residual, 3, 0.02)}, t);
    ASSERT_EQ(r2.events.size(), 1u);
    EXPECT_LT(r2.events[0].innovation.norm(), 0.02);
    EXPECT_LT(r2.robot_correction.norm(), 0.02);
}

// With a drift threshold, a re-observation after a short drive is fused as
// in MOVE_LANDMARK mode; only a loop closure corrects the robot.
TEST(HelixObjectLoopClosureTest, CorrectionCanBeLimitedToLoopClosures) {
    HelixObjectMapConfig cfg = correctRobotConfig();
    cfg.correct_robot_min_drift_var = cfg.loop_closure_drift_var;
    EXPECT_DOUBLE_EQ(HelixObjectMapConfig().correct_robot_min_drift_var, 0.0);
    HelixObjectMap map(cfg);
    HelixObjectMap reference;  // MOVE_LANDMARK
    double t = 0.0, t_ref = 0.0;
    const Eigen::Vector3d truth(0.0, 3.0, 0.0);
    const uint32_t id = seedLandmark(map, truth, 3, 0.05, 3, t);
    seedLandmark(reference, truth, 3, 0.05, 3, t_ref);

    // 2 m: the drift is far below the threshold.
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 2.0);
    drive(reference, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 2.0);
    t += 10.0;
    ASSERT_LT(maxDiag(map.findTrack(id)->D), cfg.loop_closure_drift_var);
    const ObjectDetection near_det = makeDetection(truth + Eigen::Vector3d(0.1, 0.05, 0.0), 3, 0.05);
    const HelixObjectUpdateResult r1 = map.update({near_det}, t);
    reference.update({near_det}, t);
    ASSERT_EQ(r1.events.size(), 1u);
    EXPECT_FALSE(r1.has_robot_correction);
    EXPECT_FALSE(r1.events[0].anchor);
    EXPECT_TRUE(r1.events[0].robot_share.isZero());
    EXPECT_LT((map.findTrack(id)->position - reference.tracks()[0].position).norm(), 1e-15);

    // 30 m: a loop closure, the robot is corrected.
    Eigen::Vector3d p = drive(map, Eigen::Vector3d(2.0, 0.0, 0.0), Eigen::Vector3d::UnitX(), 15.0);
    drive(map, p, -Eigen::Vector3d::UnitX(), 15.0);
    t += 60.0;
    ASSERT_GT(maxDiag(map.findTrack(id)->D), cfg.loop_closure_drift_var);
    const Eigen::Vector3d stored = map.findTrack(id)->position;
    const HelixObjectUpdateResult r2 =
        map.update({makeDetection(stored + Eigen::Vector3d(0.6, 0.0, 0.0), 3, 0.05)}, t);
    ASSERT_TRUE(r2.has_robot_correction);
    EXPECT_TRUE(r2.events[0].anchor);
    EXPECT_TRUE(r2.events[0].loop_closure);
    EXPECT_GT(r2.robot_correction.x(), 0.5);
}

// Three landmarks with the same drift seen in one frame give ONE correction
// (the anchor's), not three: the others are fused against the corrected
// robot position.
TEST(HelixObjectLoopClosureTest, OneCorrectionPerFrameFromTheMostDriftedLandmark) {
    HelixObjectMap map(correctRobotConfig());
    double t = 0.0;
    const std::vector<Eigen::Vector3d> truth = {Eigen::Vector3d(0.0, 3.0, 0.0),
                                                Eigen::Vector3d(3.0, 3.0, 0.0),
                                                Eigen::Vector3d(6.0, 4.0, 0.0)};
    std::vector<uint32_t> ids;
    for (int k = 0; k < 4; ++k) {
        std::vector<ObjectDetection> dets;
        for (const auto& p : truth) dets.push_back(makeDetection(p, 3, 0.02));
        const HelixObjectUpdateResult r = map.update(dets, t);
        ids.assign(r.detection_landmark.begin(), r.detection_landmark.end());
        t += 0.5;
    }
    ASSERT_EQ(map.size(), 3u);
    Eigen::Vector3d p = drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 12.0);
    drive(map, p, -Eigen::Vector3d::UnitX(), 12.0);
    t += 60.0;

    // The landmark with the largest accumulated drift before the update.
    uint32_t most_drifted = 0;
    double largest = -1.0;
    for (const HelixObjectTrack& track : map.tracks()) {
        if (maxDiag(track.D) > largest) {
            largest = maxDiag(track.D);
            most_drifted = track.id;
        }
    }

    const Eigen::Vector3d drift(0.5, 0.3, 0.0);
    std::vector<ObjectDetection> dets;
    for (const auto& q : truth) dets.push_back(makeDetection(q + drift, 3, 0.02));
    const HelixObjectUpdateResult r = map.update(dets, t);
    ASSERT_EQ(r.events.size(), 3u);
    ASSERT_TRUE(r.has_robot_correction);
    EXPECT_LT((r.robot_correction - drift).norm(), 0.03) << r.robot_correction.transpose();
    int anchors = 0;
    for (const HelixAssociationEvent& ev : r.events) {
        anchors += ev.anchor ? 1 : 0;
        EXPECT_LT((ev.landmark_share + ev.robot_share + ev.measurement_share - ev.innovation)
                      .norm(), 1e-12);
        EXPECT_LT((ev.robot_share - r.robot_correction).norm(), 1e-12);
        EXPECT_TRUE(ev.prior_shift.isZero());  // all were last seen at the same odometer
    }
    EXPECT_EQ(anchors, 1);
    EXPECT_EQ(r.robot_correction_landmark, most_drifted);
    // No landmark was dragged into the drifted frame.
    for (size_t k = 0; k < truth.size(); ++k) {
        EXPECT_LT((map.findTrack(ids[k])->position - truth[k]).norm(), 0.03);
        EXPECT_TRUE(map.findTrack(ids[k])->D.isZero());
    }
}

// A landmark first mapped at the end of the drifted stretch was mapped in the
// drifted frame: it moves with the robot when the loop closes. A landmark
// born in the closing frame is created in the corrected frame.
TEST(HelixObjectLoopClosureTest, LandmarksMappedDuringTheDriftFollowTheCorrection) {
    HelixObjectMap map(correctRobotConfig());
    double t = 0.0;
    const Eigen::Vector3d truth_a(0.0, 3.0, 0.0);
    const Eigen::Vector3d truth_b(2.0, -3.0, 0.0);
    const Eigen::Vector3d truth_c(-2.0, -2.0, 0.0);
    const uint32_t a = seedLandmark(map, truth_a, 3, 0.02, 6, t);

    // 10 m out and back; the pose estimate is now off by `drift`.
    Eigen::Vector3d p = drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 10.0);
    p = drive(map, p, -Eigen::Vector3d::UnitX(), 10.0);
    t += 60.0;
    const Eigen::Vector3d drift(0.5, -0.4, 0.0);

    // B is mapped now, in the drifted frame, without A in view.
    const uint32_t b = seedLandmark(map, truth_b + drift, 3, 0.02, 3, t);
    drive(map, p, Eigen::Vector3d::UnitX(), 0.5);
    t += 5.0;

    // The loop closes on A; C is seen for the first time in the same frame.
    const HelixObjectUpdateResult r =
        map.update({makeDetection(truth_a + drift, 3, 0.02),
                    makeDetection(truth_c + drift, 3, 0.02)}, t);
    ASSERT_TRUE(r.has_robot_correction);
    EXPECT_EQ(r.robot_correction_landmark, a);
    EXPECT_LT((r.robot_correction - drift).norm(), 0.03);
    ASSERT_EQ(r.new_ids.size(), 1u);

    // B was last seen 20.0 m into A's 20.5 m drift path.
    const double w = 20.0 / 20.5;
    EXPECT_LT((map.findTrack(b)->position - (truth_b + drift - w * r.robot_correction)).norm(),
              1e-9);
    EXPECT_LT((map.findTrack(b)->position - truth_b).norm(), 0.05);
    EXPECT_LT((map.findTrack(a)->position - truth_a).norm(), 0.02);
    EXPECT_LT((map.findTrack(r.new_ids[0])->position - truth_c).norm(), 0.03);
}

// =============================================================================
// Landmark map: misses
// =============================================================================

TEST(HelixObjectMapTest, InViewUndetectedLandmarkBecomesStale) {
    HelixObjectMap map;
    double t = 0.0;
    const Eigen::Vector3d p(2.0, 0.0, 0.0);
    const uint32_t id = seedLandmark(map, p, 3, 0.05, 2, t);
    ASSERT_EQ(map.landmarks().size(), 1u);
    const HelixSensorView view = HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0);
    ASSERT_TRUE(view.contains(p, map.config().view_angle_margin, map.config().view_range_margin));

    // Log-odds 2 * 0.85 = 1.7; each miss takes 0.4; stale below -1.386:
    // the 8th miss gives -1.5.
    int misses = 0;
    while (!map.landmarks().empty() && misses < 100) {
        const HelixObjectUpdateResult r = map.update({}, t, view);
        ASSERT_EQ(r.missed_ids.size(), 1u);
        EXPECT_EQ(r.missed_ids[0], id);
        ++misses;
        t += 0.5;
        EXPECT_EQ(r.stale_ids.size(), map.landmarks().empty() ? 1u : 0u);
    }
    EXPECT_EQ(misses, 8);

    // Stale: not published, but kept in memory.
    EXPECT_TRUE(map.landmarks().empty());
    ASSERT_EQ(map.size(), 1u);
    EXPECT_EQ(map.tracks()[0].state, HelixTrackState::STALE);
    EXPECT_EQ(map.tracks()[0].num_misses, 8u);
    EXPECT_FALSE(map.toLandmark(map.tracks()[0]).confirmed);

    // More misses change nothing; nothing is ever deleted.
    for (int k = 0; k < 20; ++k) {
        const HelixObjectUpdateResult r = map.update({}, t, view);
        EXPECT_TRUE(r.missed_ids.empty());
        t += 0.5;
    }
    EXPECT_EQ(map.size(), 1u);

    // Seeing it again revives the same landmark.
    const HelixObjectUpdateResult r = map.update({makeDetection(p, 3, 0.05)}, t, view);
    EXPECT_TRUE(r.new_ids.empty());
    ASSERT_EQ(map.landmarks().size(), 1u);
    EXPECT_EQ(map.landmarks()[0].id, id);
}

TEST(HelixObjectMapTest, OutOfViewLandmarkNeverCollectsMisses) {
    HelixObjectMap map;
    double t = 0.0;
    const Eigen::Vector3d p(2.0, 0.0, 0.0);
    const uint32_t id = seedLandmark(map, p, 3, 0.05, 2, t);
    const double logodds = map.findTrack(id)->existence_logodds;

    auto expectUntouched = [&](const HelixObjectUpdateResult& r) {
        EXPECT_TRUE(r.missed_ids.empty());
        EXPECT_TRUE(r.stale_ids.empty());
        EXPECT_TRUE(r.removed_ids.empty());
    };

    for (int k = 0; k < 100; ++k) {
        // Looking away.
        expectUntouched(map.update({}, t, HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), kPi)));
        // Beyond the range band.
        expectUntouched(map.update({}, t, HelixSensorView::fromYaw(Eigen::Vector3d(-8.0, 0.0, 0.0), 0.0)));
        // In view but vetoed by the caller (e.g. occluded).
        expectUntouched(map.update({}, t, HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0),
                                   [](const HelixLandmark&) { return false; }));
        // No view given at all.
        expectUntouched(map.update({}, t));
        t += 0.5;
    }
    ASSERT_EQ(map.landmarks().size(), 1u);
    EXPECT_EQ(map.landmarks()[0].id, id);
    EXPECT_EQ(map.findTrack(id)->num_misses, 0u);
    EXPECT_DOUBLE_EQ(map.findTrack(id)->existence_logodds, logodds);

    // The veto receives the landmark and can let the miss through.
    int calls = 0;
    const HelixObjectUpdateResult r = map.update(
        {}, t, HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0),
        [&](const HelixLandmark& lm) {
            ++calls;
            EXPECT_EQ(lm.id, id);
            return true;
        });
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(r.missed_ids.size(), 1u);
}

TEST(HelixObjectMapTest, MissesAreRateLimitedAndHitsRestoreExistence) {
    HelixObjectMap map;
    double t = 0.0;
    const Eigen::Vector3d p(2.0, 0.0, 0.0);
    seedLandmark(map, p, 3, 0.05, 2, t);
    const HelixSensorView view = HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0);

    // 30 Hz frames for 1 s: at most one miss per 0.2 s.
    int misses = 0;
    for (int k = 0; k < 30; ++k) {
        misses += static_cast<int>(map.update({}, t + k / 30.0, view).missed_ids.size());
    }
    EXPECT_EQ(misses, 5);
    EXPECT_EQ(map.landmarks().size(), 1u);
    t += 2.0;

    // A hit resets the run of misses and raises the log-odds again.
    const double low = map.tracks()[0].existence_logodds;
    map.update({makeDetection(p, 3, 0.05)}, t, view);
    EXPECT_NEAR(map.tracks()[0].existence_logodds, low + map.config().logodds_hit, 1e-12);
    EXPECT_EQ(map.tracks()[0].consecutive_misses, 0u);

    // The log-odds are clamped.
    for (int k = 0; k < 50; ++k) {
        t += 0.5;
        map.update({makeDetection(p, 3, 0.05)}, t, view);
    }
    EXPECT_DOUBLE_EQ(map.tracks()[0].existence_logodds, map.config().logodds_max);
}

TEST(HelixObjectMapTest, TentativeLandmarkIsDroppedOnlyByInViewMisses) {
    HelixObjectMap map;
    const Eigen::Vector3d p(2.0, 0.0, 0.0);
    map.update({makeDetection(p, 3, 0.05)}, 0.0);
    ASSERT_EQ(map.size(), 1u);

    // Out of view: kept for ever.
    double t = 1.0;
    for (int k = 0; k < 50; ++k) {
        map.update({}, t, HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), kPi));
        t += 0.5;
    }
    EXPECT_EQ(map.size(), 1u);

    // In view and never detected again: removed after 5 misses.
    const HelixSensorView view = HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0);
    int frames = 0;
    std::vector<uint32_t> removed;
    while (map.size() > 0 && frames < 50) {
        const HelixObjectUpdateResult r = map.update({}, t, view);
        removed.insert(removed.end(), r.removed_ids.begin(), r.removed_ids.end());
        t += 0.5;
        ++frames;
    }
    EXPECT_EQ(frames, 5);
    ASSERT_EQ(removed.size(), 1u);
    EXPECT_EQ(removed[0], 1u);

    // Ids are never reused.
    map.update({makeDetection(p, 3, 0.05)}, t);
    EXPECT_EQ(map.tracks()[0].id, 2u);
}

TEST(HelixObjectMapTest, PartialViewInsideALandmarkBoxSpawnsNoDuplicate) {
    // Landmark box: 0.5 x 0.4 x 0.9 m at yaw 0.3 (makeDetection).
    const Eigen::Vector3d p(2.0, 0.0, 0.5);
    const Eigen::Vector3d ax(std::cos(0.3), std::sin(0.3), 0.0);  // box x axis
    const HelixSensorView view = HelixSensorView::fromYaw(Eigen::Vector3d::Zero(), 0.0);

    auto seeded = [&](const HelixObjectMapConfig& cfg) {
        HelixObjectMap map(cfg);
        for (int k = 0; k < 4; ++k) map.update({makeDetection(p, 3, 0.02)}, 1.0 * k, view);
        EXPECT_EQ(map.size(), 1u);
        EXPECT_EQ(map.numConfirmed(), 1u);
        return map;
    };

    // 0.2 m along the box axis: outside the gate (sigma about 0.03 m), inside
    // the box (half length 0.25 m). No landmark is created and none is missed.
    {
        HelixObjectMap map = seeded(HelixObjectMapConfig());
        const HelixObjectUpdateResult r =
            map.update({makeDetection(p + 0.2 * ax, 3, 0.02)}, 10.0, view);
        EXPECT_TRUE(r.events.empty());
        EXPECT_TRUE(r.new_ids.empty());
        EXPECT_TRUE(r.missed_ids.empty());
        EXPECT_EQ(r.num_suppressed_births, 1);
        ASSERT_EQ(r.detection_landmark.size(), 1u);
        EXPECT_EQ(r.detection_landmark[0], -1);
        EXPECT_EQ(map.size(), 1u);
        EXPECT_EQ(map.tracks()[0].num_observations, 4u);
        EXPECT_EQ(map.tracks()[0].num_misses, 0u);
    }
    // 0.4 m along the axis: outside the box plus the 0.05 m margin.
    {
        HelixObjectMap map = seeded(HelixObjectMapConfig());
        const HelixObjectUpdateResult r =
            map.update({makeDetection(p + 0.4 * ax, 3, 0.02)}, 10.0);
        EXPECT_EQ(r.new_ids.size(), 1u);
        EXPECT_EQ(r.num_suppressed_births, 0);
        EXPECT_EQ(map.size(), 2u);
    }
    // 0.27 m across the box (half width 0.2 m): the test uses the box yaw.
    {
        HelixObjectMap map = seeded(HelixObjectMapConfig());
        const Eigen::Vector3d ay(-std::sin(0.3), std::cos(0.3), 0.0);
        const HelixObjectUpdateResult r =
            map.update({makeDetection(p + 0.27 * ay, 3, 0.02)}, 10.0);
        EXPECT_EQ(r.new_ids.size(), 1u);
        EXPECT_EQ(map.size(), 2u);
    }
    // Another class inside the box is another object.
    {
        HelixObjectMap map = seeded(HelixObjectMapConfig());
        const HelixObjectUpdateResult r =
            map.update({makeDetection(p + 0.2 * ax, 2, 0.02)}, 10.0);
        EXPECT_EQ(r.new_ids.size(), 1u);
        EXPECT_EQ(r.num_suppressed_births, 0);
    }
    // Disabled: the partial view starts a duplicate.
    {
        HelixObjectMapConfig cfg;
        cfg.birth_overlap_margin = -1.0;
        HelixObjectMap map = seeded(cfg);
        const HelixObjectUpdateResult r =
            map.update({makeDetection(p + 0.2 * ax, 3, 0.02)}, 10.0);
        EXPECT_EQ(r.new_ids.size(), 1u);
        EXPECT_EQ(r.num_suppressed_births, 0);
        EXPECT_EQ(map.size(), 2u);
    }
}

// =============================================================================
// Landmark map: output
// =============================================================================

TEST(HelixObjectMapTest, LandmarkListIsSortedAndComplete) {
    HelixObjectMap map;
    double t = 0.0;
    // Interleave the creation so that ids do not follow the positions.
    const std::vector<Eigen::Vector3d> ps = {
        Eigen::Vector3d(6.0, 0.0, 0.5), Eigen::Vector3d(0.0, 0.0, 0.5),
        Eigen::Vector3d(3.0, 3.0, 0.5), Eigen::Vector3d(-3.0, 2.0, 0.5)};
    const std::vector<int> cls = {3, 2, 9, 5};
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<ObjectDetection> dets;
        for (size_t i = 0; i < ps.size(); ++i) dets.push_back(makeDetection(ps[i], cls[i], 0.05, 0.7));
        if (rep == 1) std::reverse(dets.begin(), dets.end());
        map.update(dets, t);
        t += 0.5;
    }
    // One tentative landmark that must not be published.
    map.update({makeDetection(Eigen::Vector3d(9.0, 9.0, 0.5), 3, 0.05)}, t);
    drive(map, Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 2.0);

    const HelixLandmarkList lms = map.landmarks();
    ASSERT_EQ(lms.size(), 4u);
    EXPECT_EQ(map.size(), 5u);
    for (size_t i = 0; i < lms.size(); ++i) {
        const HelixLandmark& lm = lms[i];
        if (i > 0) {
            EXPECT_LT(lms[i - 1].id, lm.id);
        }
        EXPECT_EQ(lm.id, static_cast<uint32_t>(i + 1));
        EXPECT_TRUE(lm.position.isApprox(ps[i], 1e-9));
        EXPECT_EQ(lm.class_id, cls[i]);
        EXPECT_NEAR(lm.class_confidence, 0.91, 1e-12);  // 1 - 0.3^2
        EXPECT_NEAR(lm.class_vacuity, 0.09, 1e-12);
        EXPECT_EQ(lm.shape, HelixShape::CUBOID);
        EXPECT_TRUE(lm.dimensions.isApprox(Eigen::Vector3d(0.5, 0.4, 0.9), 1e-12));
        EXPECT_DOUBLE_EQ(lm.last_seen, 0.5);
        EXPECT_EQ(lm.num_observations, 2u);
        EXPECT_TRUE(lm.confirmed);
        EXPECT_NEAR(lm.distance_since_seen, 2.0, 1e-9);
        const HelixObjectTrack* tr = map.findTrack(lm.id);
        ASSERT_NE(tr, nullptr);
        EXPECT_TRUE(lm.position_cov.isApprox(tr->P + tr->D, 1e-15));
        EXPECT_GT(maxDiag(tr->D), 0.0);
    }

    map.clear();
    EXPECT_EQ(map.size(), 0u);
    EXPECT_TRUE(map.landmarks().empty());
    EXPECT_DOUBLE_EQ(map.odometer(), 0.0);
}

namespace {

/// A scripted run: noisy detections of 8 objects, odometry, misses.
HelixLandmarkList scriptedRun(unsigned seed) {
    std::mt19937 rng(seed);
    HelixObjectMap map;
    std::vector<Eigen::Vector3d> objects;
    std::vector<int> classes;
    for (int i = 0; i < 8; ++i) {
        objects.emplace_back(uniform(rng, -6.0, 6.0), uniform(rng, -6.0, 6.0), uniform(rng, 0.2, 1.2));
        classes.push_back(i % 2 == 0 ? 3 : 2);
    }
    Eigen::Vector3d robot = Eigen::Vector3d::Zero();
    double yaw = 0.0;
    double t = 0.0;
    for (int step = 0; step < 300; ++step) {
        const double dyaw = uniform(rng, -0.2, 0.2);
        const Eigen::Vector3d delta(0.1 * std::cos(yaw), 0.1 * std::sin(yaw), 0.0);
        map.addOdometryIncrement(robot, delta, dyaw, 0.25);
        robot += delta;
        yaw += dyaw;
        t += 0.25;

        HelixSensorView view = HelixSensorView::fromYaw(robot, yaw);
        view.max_range = 5.0;
        std::vector<ObjectDetection> dets;
        for (size_t i = 0; i < objects.size(); ++i) {
            if (!view.contains(objects[i]) || rng() % 5 == 0) continue;
            const Eigen::Vector3d noise(0.03 * gaussian(rng), 0.03 * gaussian(rng), 0.03 * gaussian(rng));
            dets.push_back(makeDetection(objects[i] + noise, classes[i], 0.05, uniform(rng, 0.5, 0.9)));
        }
        map.update(dets, t, view);
    }
    return map.landmarks();
}

}  // namespace

TEST(HelixObjectMapTest, Deterministic) {
    const HelixLandmarkList a = scriptedRun(123);
    const HelixLandmarkList b = scriptedRun(123);
    ASSERT_FALSE(a.empty());
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].id, b[i].id);
        EXPECT_EQ(a[i].position, b[i].position);          // bitwise
        EXPECT_EQ(a[i].position_cov, b[i].position_cov);  // bitwise
        EXPECT_EQ(a[i].class_id, b[i].class_id);
        EXPECT_EQ(a[i].class_confidence, b[i].class_confidence);
        EXPECT_EQ(a[i].class_vacuity, b[i].class_vacuity);
        EXPECT_EQ(a[i].dimensions, b[i].dimensions);
        EXPECT_EQ(a[i].num_observations, b[i].num_observations);
        EXPECT_EQ(a[i].last_seen, b[i].last_seen);
        EXPECT_EQ(a[i].distance_since_seen, b[i].distance_since_seen);
    }
    // A different seed gives a different run (the comparison is not vacuous).
    const HelixLandmarkList c = scriptedRun(124);
    bool differs = c.size() != a.size();
    for (size_t i = 0; !differs && i < a.size(); ++i) differs = !(a[i].position == c[i].position);
    EXPECT_TRUE(differs);
}

// =============================================================================
// Shape fitting
// =============================================================================

namespace {

Eigen::Matrix3d rotZ(double yaw) {
    Eigen::Matrix3d R;
    R << std::cos(yaw), -std::sin(yaw), 0.0,
         std::sin(yaw),  std::cos(yaw), 0.0,
         0.0, 0.0, 1.0;
    return R;
}

/// Regular grid of points filling a box (faces included), rotated by yaw
/// about its centre.
void addBox(std::vector<Eigen::Vector3d>& pts, std::vector<int>& labels,
            const Eigen::Vector3d& center, const Eigen::Vector3d& size, double yaw,
            int label, double spacing = 0.04) {
    const Eigen::Matrix3d R = rotZ(yaw);
    const int nx = static_cast<int>(std::lround(size.x() / spacing));
    const int ny = static_cast<int>(std::lround(size.y() / spacing));
    const int nz = static_cast<int>(std::lround(size.z() / spacing));
    for (int i = 0; i <= nx; ++i) {
        for (int j = 0; j <= ny; ++j) {
            for (int k = 0; k <= nz; ++k) {
                const Eigen::Vector3d local(-0.5 * size.x() + size.x() * i / std::max(nx, 1),
                                            -0.5 * size.y() + size.y() * j / std::max(ny, 1),
                                            -0.5 * size.z() + size.z() * k / std::max(nz, 1));
                pts.push_back(center + R * local);
                labels.push_back(label);
            }
        }
    }
}

/// `per_voxel` points near the centre of every 0.1 m voxel of an index box.
void addVoxelBlock(std::vector<Eigen::Vector3d>& pts, std::vector<int>& labels,
                   const Eigen::Vector3i& lo, const Eigen::Vector3i& hi, int label,
                   int per_voxel = 2) {
    for (int x = lo.x(); x <= hi.x(); ++x) {
        for (int y = lo.y(); y <= hi.y(); ++y) {
            for (int z = lo.z(); z <= hi.z(); ++z) {
                for (int k = 0; k < per_voxel; ++k) {
                    pts.emplace_back((x + 0.5) * 0.1 + 0.01 * k, (y + 0.5) * 0.1, (z + 0.5) * 0.1);
                    labels.push_back(label);
                }
            }
        }
    }
}

const Eigen::Vector3d kSensor(0.0, 0.0, 0.5);

}  // namespace

// The legacy OBB used raw PCA eigenvectors as the rotation and returned a
// reflection (det = -1) in 140 of 200 fits.
TEST(HelixShapeFitTest, RotationsAreProperOver200RandomFits) {
    std::mt19937 rng(4242);
    int fits = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const HelixShape shape = static_cast<HelixShape>(trial % 3);
        const int n = 1 + static_cast<int>(rng() % 200);
        const double yaw = uniform(rng, -kPi, kPi);
        const Eigen::Vector3d scale(uniform(rng, 0.0, 2.0), uniform(rng, 0.0, 2.0), uniform(rng, 0.0, 2.0));
        const Eigen::Vector3d center(uniform(rng, -5.0, 5.0), uniform(rng, -5.0, 5.0), uniform(rng, -1.0, 2.0));
        const int kind = trial % 5;  // 3: collinear in xy, 4: duplicated points
        std::vector<Eigen::Vector3d> pts;
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d local(scale.x() * gaussian(rng), scale.y() * gaussian(rng), scale.z() * gaussian(rng));
            if (kind == 3) local.y() = 0.0;
            if (kind == 4 && i > 0) local = pts[0] - center;
            pts.push_back(center + (kind == 4 && i > 0 ? local : Eigen::Vector3d(rotZ(yaw) * local)));
        }

        const HelixShapeFit fit = fitGravityAlignedShape(pts, shape);
        ASSERT_TRUE(fit.valid) << "trial " << trial;
        ++fits;
        EXPECT_EQ(fit.shape, shape);
        EXPECT_NEAR(fit.rotation.determinant(), 1.0, 1e-12) << "trial " << trial;
        EXPECT_TRUE((fit.rotation.transpose() * fit.rotation).isApprox(Eigen::Matrix3d::Identity(), 1e-12));
        EXPECT_TRUE(fit.rotation.isApprox(rotZ(fit.yaw), 1e-12));
        EXPECT_TRUE(fit.rotation.col(2).isApprox(Eigen::Vector3d::UnitZ(), 1e-15));  // gravity aligned
        EXPECT_GE(fit.yaw, 0.0);
        EXPECT_LT(fit.yaw, kPi);
        EXPECT_TRUE(fit.center.allFinite());
        EXPECT_TRUE(fit.dimensions.allFinite());
        EXPECT_GE(fit.dimensions.minCoeff(), 0.02);
        EXPECT_GE(fit.dimensions.x(), fit.dimensions.y() - 1e-12);  // l >= w

        // The primitive encloses every point (rectangle footprint).
        if (shape != HelixShape::CYLINDER) {
            for (const Eigen::Vector3d& p : pts) {
                const Eigen::Vector3d local = fit.rotation.transpose() * (p - fit.center);
                EXPECT_LE(std::abs(local.x()), 0.5 * fit.dimensions.x() + 1e-9);
                EXPECT_LE(std::abs(local.y()), 0.5 * fit.dimensions.y() + 1e-9);
                EXPECT_LE(std::abs(local.z()), 0.5 * fit.dimensions.z() + 1e-9);
            }
        }
    }
    EXPECT_EQ(fits, 200);
}

TEST(HelixShapeFitTest, CuboidRecoversYawAndDimensions) {
    const Eigen::Vector3d size(1.0, 0.4, 0.8);
    const Eigen::Vector3d center(2.0, -1.0, 0.4);
    for (double yaw_deg : {0.0, 30.0, 90.0, 100.0, 179.0, 200.0, -45.0}) {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addBox(pts, labels, center, size, yaw_deg * kPi / 180.0, 3);
        const HelixShapeFit fit = fitGravityAlignedShape(pts, HelixShape::CUBOID);
        ASSERT_TRUE(fit.valid);
        // Yaw is pi-periodic and reported in [0, pi).
        double expected = std::fmod(yaw_deg, 180.0);
        if (expected < 0.0) expected += 180.0;
        double err = std::abs(fit.yaw * 180.0 / kPi - expected);
        err = std::min(err, 180.0 - err);
        EXPECT_LT(err, 1e-6) << "yaw " << yaw_deg;
        EXPECT_TRUE(fit.dimensions.isApprox(size, 1e-9)) << "yaw " << yaw_deg;
        EXPECT_TRUE(fit.center.isApprox(center, 1e-9));
    }
}

TEST(HelixShapeFitTest, CylinderAndEllipsoidDimensions) {
    // Vertical cylinder surface, r = 0.15 m, h = 1.0 m.
    std::vector<Eigen::Vector3d> cyl;
    for (int i = 0; i < 72; ++i) {
        const double a = 2.0 * kPi * i / 72.0;
        for (int k = 0; k <= 10; ++k) {
            cyl.emplace_back(1.0 + 0.15 * std::cos(a), 2.0 + 0.15 * std::sin(a), 0.1 * k);
        }
    }
    const HelixShapeFit c = fitGravityAlignedShape(cyl, HelixShape::CYLINDER);
    ASSERT_TRUE(c.valid);
    EXPECT_NEAR(c.dimensions.x(), 0.30, 0.002);  // (2r, 2r, h)
    EXPECT_DOUBLE_EQ(c.dimensions.x(), c.dimensions.y());
    EXPECT_NEAR(c.dimensions.z(), 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(c.yaw, 0.0);
    EXPECT_TRUE(c.center.isApprox(Eigen::Vector3d(1.0, 2.0, 0.5), 1e-3));

    // Ellipsoid: yaw from the 2D PCA, full extents along the PCA axes.
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addBox(pts, labels, Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(1.2, 0.5, 0.3), 0.6, 12);
    const HelixShapeFit e = fitGravityAlignedShape(pts, HelixShape::ELLIPSOID);
    ASSERT_TRUE(e.valid);
    EXPECT_NEAR(e.yaw, 0.6, 1e-9);
    EXPECT_TRUE(e.dimensions.isApprox(Eigen::Vector3d(1.2, 0.5, 0.3), 1e-9));

    // The long axis is always first, also when the PCA angle is the short one.
    std::vector<Eigen::Vector3d> cross = {
        {-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, -0.2, 0.0}, {0.0, 0.2, 0.0}};
    const HelixShapeFit x = fitGravityAlignedShape(cross, HelixShape::ELLIPSOID);
    EXPECT_NEAR(x.dimensions.x(), 2.0, 1e-12);
    EXPECT_NEAR(x.dimensions.y(), 0.4, 1e-12);
    EXPECT_NEAR(x.yaw, 0.0, 1e-12);
}

TEST(HelixShapeFitTest, DegenerateInputsNeverGiveNaN) {
    EXPECT_FALSE(fitGravityAlignedShape({}, HelixShape::CUBOID).valid);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(fitGravityAlignedShape({Eigen::Vector3d(nan, 0.0, 0.0)}, HelixShape::CUBOID).valid);

    for (int s = 0; s < 3; ++s) {
        const HelixShape shape = static_cast<HelixShape>(s);
        // One point.
        const HelixShapeFit one = fitGravityAlignedShape({Eigen::Vector3d(1.0, 2.0, 3.0)}, shape, 0.05);
        ASSERT_TRUE(one.valid);
        EXPECT_TRUE(one.center.isApprox(Eigen::Vector3d(1.0, 2.0, 3.0), 1e-12));
        EXPECT_TRUE(one.dimensions.isApprox(Eigen::Vector3d(0.05, 0.05, 0.05), 1e-12));
        // A vertical line and a horizontal line.
        const HelixShapeFit vertical = fitGravityAlignedShape(
            {Eigen::Vector3d(1.0, 2.0, 0.0), Eigen::Vector3d(1.0, 2.0, 1.0)}, shape);
        ASSERT_TRUE(vertical.valid);
        EXPECT_NEAR(vertical.dimensions.z(), 1.0, 1e-12);
        const HelixShapeFit line = fitGravityAlignedShape(
            {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(1.0, 1.0, 0.0), Eigen::Vector3d(2.0, 2.0, 0.0)}, shape);
        ASSERT_TRUE(line.valid);
        EXPECT_TRUE(line.dimensions.allFinite());
        if (shape != HelixShape::CYLINDER) {
            EXPECT_NEAR(line.dimensions.x(), 2.0 * std::sqrt(2.0), 1e-9);
            EXPECT_NEAR(line.yaw, kPi / 4.0, 1e-9);
        }
        EXPECT_NEAR(line.rotation.determinant(), 1.0, 1e-12);
    }
}

// =============================================================================
// Detector
// =============================================================================

TEST(HelixObjectDetectorTest, TwoSeparatedBlobsGiveTwoDetections) {
    HelixObjectDetector detector;
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    const Eigen::Vector3d size(0.4, 0.4, 0.8);
    const Eigen::Vector3d c1(2.0, -0.5, 0.4), c2(2.0, 0.6, 0.4);
    addBox(pts, labels, c1, size, 0.0, 3);
    const size_t n1 = pts.size();
    addBox(pts, labels, c2, size, 0.0, 3);

    const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
    ASSERT_EQ(dets.size(), 2u);
    // Ordered by voxel index: the blob at y = -0.5 first.
    EXPECT_LT((dets[0].centroid - c1).norm(), 1e-9);
    EXPECT_LT((dets[1].centroid - c2).norm(), 1e-9);
    for (const ObjectDetection& d : dets) {
        EXPECT_EQ(d.class_id, 3);
        EXPECT_EQ(d.num_points, static_cast<int>(n1));
        EXPECT_EQ(d.shape, HelixShape::CUBOID);
        EXPECT_TRUE(d.dimensions.isApprox(Eigen::Vector3d(0.4, 0.4, 0.8), 1e-9));
        EXPECT_NEAR(d.opinion.mass(3), 0.9, 1e-12);  // theta_min = 0.1
        EXPECT_NEAR(d.opinion.vacuity, 0.1, 1e-12);
        EXPECT_NEAR(d.opinion.total(), 1.0, 1e-12);
        EXPECT_EQ(d.opinion.numClasses(), 13);
        EXPECT_GT(minEigenvalue(d.R), 0.0);
    }

    // The tracker turns them into two landmarks.
    HelixObjectMap map;
    map.update(dets, 0.0);
    map.update(dets, 1.0);
    EXPECT_EQ(map.landmarks().size(), 2u);
}

TEST(HelixObjectDetectorTest, TouchingBlobsMergeWith26Connectivity) {
    HelixObjectDetector detector;

    // Face contact: voxel columns x = 20..22 and x = 23..25.
    {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 3);
        addVoxelBlock(pts, labels, Eigen::Vector3i(23, 0, 2), Eigen::Vector3i(25, 2, 4), 3);
        const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
        ASSERT_EQ(dets.size(), 1u);
        EXPECT_EQ(dets[0].num_points, static_cast<int>(pts.size()));
    }
    // Corner contact only: (22,2,4) and (23,3,5) are 26-neighbours, not
    // 6- or 18-neighbours.
    {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 3);
        addVoxelBlock(pts, labels, Eigen::Vector3i(23, 3, 5), Eigen::Vector3i(25, 5, 7), 3);
        EXPECT_EQ(detector.detect(pts, labels, {}, kSensor).size(), 1u);
    }
    // One empty voxel in between: two objects.
    {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 3);
        addVoxelBlock(pts, labels, Eigen::Vector3i(24, 0, 2), Eigen::Vector3i(26, 2, 4), 3);
        EXPECT_EQ(detector.detect(pts, labels, {}, kSensor).size(), 2u);
    }
    // Touching blobs of different classes stay separate ...
    {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 3);
        addVoxelBlock(pts, labels, Eigen::Vector3i(23, 0, 2), Eigen::Vector3i(25, 2, 4), 2);
        const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
        ASSERT_EQ(dets.size(), 2u);
        EXPECT_EQ(dets[0].class_id, 2);  // ordered by class group
        EXPECT_EQ(dets[1].class_id, 3);
    }
    // ... unless they share a merge group (table 4 + desk 7).
    {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 4, 3);
        addVoxelBlock(pts, labels, Eigen::Vector3i(23, 0, 2), Eigen::Vector3i(25, 2, 4), 7, 1);
        const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
        ASSERT_EQ(dets.size(), 1u);
        EXPECT_EQ(dets[0].class_id, 4);
        // 81 table points and 27 desk points share 1 - theta_min.
        EXPECT_NEAR(dets[0].opinion.mass(4), 0.9 * 0.75, 1e-12);
        EXPECT_NEAR(dets[0].opinion.mass(7), 0.9 * 0.25, 1e-12);
        EXPECT_NEAR(dets[0].opinion.total(), 1.0, 1e-12);
        // The centroid is the mean of all points of the merged cluster.
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const Eigen::Vector3d& q : pts) mean += q;
        mean /= static_cast<double>(pts.size());
        EXPECT_TRUE(dets[0].centroid.isApprox(mean, 1e-12));
        EXPECT_NEAR(mean.x(), (81 * 2.16 + 27 * 2.45) / 108.0, 1e-9);
    }
}

TEST(HelixObjectDetectorTest, MinPointsFilter) {
    HelixObjectDetector detector;
    ASSERT_EQ(detector.config().min_points, 30);
    for (int n : {1, 29, 30, 31}) {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        for (int i = 0; i < n; ++i) {
            pts.emplace_back(2.0 + 0.005 * i, 0.02, 0.52);
            labels.push_back(3);
        }
        const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
        EXPECT_EQ(dets.size(), n >= 30 ? 1u : 0u) << n << " points";
    }
    // A large and a small blob in one frame: only the large one survives.
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addBox(pts, labels, Eigen::Vector3d(2.0, 0.0, 0.4), Eigen::Vector3d(0.4, 0.4, 0.4), 0.0, 3);
    for (int i = 0; i < 10; ++i) {
        pts.emplace_back(2.0, 1.5, 0.5);
        labels.push_back(3);
    }
    EXPECT_EQ(detector.detect(pts, labels, {}, kSensor).size(), 1u);
}

TEST(HelixObjectDetectorTest, StructuralClassesAreNeverObjects) {
    // Even when the configuration lists them as object classes.
    HelixObjectDetectorConfig cfg;
    cfg.object_classes = {0, 1, 2, 3, 8};
    HelixObjectDetector detector(cfg);
    EXPECT_FALSE(detector.isObjectClass(0));
    EXPECT_FALSE(detector.isObjectClass(1));
    EXPECT_FALSE(detector.isObjectClass(8));
    EXPECT_TRUE(detector.isObjectClass(2));
    EXPECT_TRUE(detector.isObjectClass(3));
    EXPECT_FALSE(detector.isObjectClass(11));  // not listed
    EXPECT_FALSE(detector.isObjectClass(-1));
    EXPECT_FALSE(detector.isObjectClass(13));

    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addBox(pts, labels, Eigen::Vector3d(2.5, 0.0, 1.0), Eigen::Vector3d(0.1, 3.0, 2.0), 0.0, 0);   // wall
    addBox(pts, labels, Eigen::Vector3d(1.5, 0.0, 0.0), Eigen::Vector3d(2.0, 2.0, 0.04), 0.0, 1);  // floor
    addBox(pts, labels, Eigen::Vector3d(1.5, 0.0, 2.4), Eigen::Vector3d(2.0, 2.0, 0.04), 0.0, 8);  // ceiling
    addBox(pts, labels, Eigen::Vector3d(1.5, 1.0, 0.9), Eigen::Vector3d(0.4, 0.4, 1.6), 0.0, 11);  // person
    addBox(pts, labels, Eigen::Vector3d(1.5, -1.0, 0.9), Eigen::Vector3d(0.4, 0.4, 0.4), 0.0, 99); // bad label
    addBox(pts, labels, Eigen::Vector3d(1.5, -1.0, 1.9), Eigen::Vector3d(0.4, 0.4, 0.4), 0.0, -3); // bad label
    EXPECT_TRUE(detector.detect(pts, labels, {}, kSensor).empty());

    // A chair standing on the floor and against the wall is still found,
    // and no structural point leaks into it.
    const size_t before = pts.size();
    addBox(pts, labels, Eigen::Vector3d(2.2, 0.0, 0.42), Eigen::Vector3d(0.4, 0.4, 0.8), 0.0, 3);
    const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_EQ(dets[0].class_id, 3);
    EXPECT_EQ(dets[0].num_points, static_cast<int>(pts.size() - before));

    // The default configuration has the same structural classes.
    HelixObjectDetector def;
    EXPECT_FALSE(def.isObjectClass(0));
    EXPECT_FALSE(def.isObjectClass(1));
    EXPECT_FALSE(def.isObjectClass(8));
    EXPECT_TRUE(def.isObjectClass(3));
}

TEST(HelixObjectDetectorTest, ClassOpinionFromPointVacuity) {
    HelixObjectDetector detector;

    // Table (60 % of the points, vacuity 0.2) merged with desk (vacuity 0.5).
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addVoxelBlock(pts, labels, Eigen::Vector3i(20, 0, 2), Eigen::Vector3i(22, 2, 4), 4, 6);  // 162
    addVoxelBlock(pts, labels, Eigen::Vector3i(23, 0, 2), Eigen::Vector3i(25, 2, 4), 7, 4);  // 108
    std::vector<double> vac;
    for (int l : labels) vac.push_back(l == 4 ? 0.2 : 0.5);
    std::vector<ObjectDetection> dets = detector.detect(pts, labels, vac, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    const double theta = 0.6 * 0.2 + 0.4 * 0.5;                 // 0.32
    const double e_table = 162 * 0.8, e_desk = 108 * 0.5;
    EXPECT_NEAR(dets[0].opinion.vacuity, theta, 1e-12);
    EXPECT_NEAR(dets[0].opinion.mass(4), (1.0 - theta) * e_table / (e_table + e_desk), 1e-12);
    EXPECT_NEAR(dets[0].opinion.mass(7), (1.0 - theta) * e_desk / (e_table + e_desk), 1e-12);
    EXPECT_NEAR(dets[0].opinion.total(), 1.0, 1e-12);
    EXPECT_EQ(dets[0].class_id, 4);

    // A very confident frame is floored at theta_min.
    std::fill(vac.begin(), vac.end(), 0.01);
    dets = detector.detect(pts, labels, vac, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_NEAR(dets[0].opinion.vacuity, detector.config().theta_min, 1e-12);

    // Fully vacuous points: a vacuous opinion, class from the majority label.
    std::fill(vac.begin(), vac.end(), 1.0);
    vac[0] = std::numeric_limits<double>::quiet_NaN();  // treated as 1
    vac[1] = 7.0;                                       // clamped to 1
    dets = detector.detect(pts, labels, vac, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_DOUBLE_EQ(dets[0].opinion.vacuity, 1.0);
    EXPECT_EQ(dets[0].opinion.dominantClass(), -1);
    EXPECT_EQ(dets[0].class_id, 4);

    // A vacuity vector of the wrong size is an input error.
    vac.pop_back();
    EXPECT_TRUE(detector.detect(pts, labels, vac, kSensor).empty());
    labels.pop_back();
    EXPECT_TRUE(detector.detect(pts, labels, {}, kSensor).empty());
}

TEST(HelixObjectDetectorTest, ShapeTypePerClassAndAutomaticRule) {
    HelixObjectDetectorConfig cfg;
    cfg.object_classes = {3, 9, 12};
    cfg.cuboid_classes = {3};
    cfg.cylinder_classes = {9};
    HelixObjectDetector detector(cfg);

    auto shapeOf = [&](const Eigen::Vector3d& size, int label) {
        std::vector<Eigen::Vector3d> pts;
        std::vector<int> labels;
        addBox(pts, labels, Eigen::Vector3d(2.0, 0.0, 1.0), size, 0.4, label);
        const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
        EXPECT_EQ(dets.size(), 1u);
        return dets.empty() ? ObjectDetection() : dets[0];
    };

    const Eigen::Vector3d pole(0.2, 0.2, 1.6), slab(1.0, 0.4, 0.4);
    // Class lists win over the geometry.
    EXPECT_EQ(shapeOf(pole, 3).shape, HelixShape::CUBOID);
    EXPECT_EQ(shapeOf(slab, 9).shape, HelixShape::CYLINDER);
    // Automatic: round and tall is a cylinder, anything else an ellipsoid.
    const ObjectDetection auto_pole = shapeOf(pole, 12);
    EXPECT_EQ(auto_pole.shape, HelixShape::CYLINDER);
    EXPECT_NEAR(auto_pole.dimensions.x(), 0.2, 1e-9);
    EXPECT_DOUBLE_EQ(auto_pole.dimensions.x(), auto_pole.dimensions.y());
    EXPECT_NEAR(auto_pole.dimensions.z(), 1.6, 1e-9);
    const ObjectDetection auto_slab = shapeOf(slab, 12);
    EXPECT_EQ(auto_slab.shape, HelixShape::ELLIPSOID);
    EXPECT_TRUE(auto_slab.dimensions.isApprox(slab, 1e-9));
    EXPECT_NEAR(auto_slab.yaw, 0.4, 1e-9);
    EXPECT_EQ(shapeOf(Eigen::Vector3d(0.4, 0.4, 0.4), 12).shape, HelixShape::ELLIPSOID);  // round, not tall
}

TEST(HelixObjectDetectorTest, MeasurementCovarianceFollowsTheDepthModel) {
    HelixObjectDetector detector;
    const HelixObjectDetectorConfig& cfg = detector.config();
    std::mt19937 rng(99);
    for (int trial = 0; trial < 50; ++trial) {
        const Eigen::Vector3d origin(uniform(rng, -2.0, 2.0), uniform(rng, -2.0, 2.0), uniform(rng, 0.0, 2.0));
        Eigen::Vector3d dir(gaussian(rng), gaussian(rng), gaussian(rng));
        if (trial == 0) dir = Eigen::Vector3d::UnitZ();   // straight up
        if (trial == 1) dir = -Eigen::Vector3d::UnitZ();
        dir.normalize();
        const double d = uniform(rng, 0.5, 6.0);
        const double h_ray = uniform(rng, 0.0, 1.5);
        const Eigen::Matrix3d R = detector.measurementCovariance(origin + d * dir, origin, h_ray);

        const double sigma_l = cfg.sigma_l0 + cfg.k_l * d;
        const double sigma_d = cfg.sigma_d0 + cfg.k_d * d * d;
        const double along = sigma_d * sigma_d + std::pow(cfg.kappa_p * h_ray, 2);
        EXPECT_TRUE(R.isApprox(R.transpose(), 1e-15));
        EXPECT_NEAR(dir.dot(R * dir), along, 1e-12);
        // Any direction perpendicular to the ray has the lateral variance.
        const Eigen::Vector3d perp = dir.unitOrthogonal();
        EXPECT_NEAR(perp.dot(R * perp), sigma_l * sigma_l, 1e-12);
        EXPECT_NEAR(dir.dot(R * perp), 0.0, 1e-12);
        EXPECT_NEAR(R.trace(), 2.0 * sigma_l * sigma_l + along, 1e-12);
        EXPECT_GT(minEigenvalue(R), 0.0);
    }

    // Through detect(): a box seen along +x. The extent along the ray is its
    // depth, 0.4 m.
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addBox(pts, labels, Eigen::Vector3d(3.0, 0.0, 0.5), Eigen::Vector3d(0.4, 0.6, 0.6), 0.0, 3);
    const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_LT((dets[0].centroid - Eigen::Vector3d(3.0, 0.0, 0.5)).norm(), 1e-9);
    const double sd = 0.01 + 0.005 * 9.0, sl = 0.01 + 0.005 * 3.0;
    EXPECT_NEAR(dets[0].R(0, 0), sd * sd + std::pow(0.25 * 0.4, 2), 1e-9);
    EXPECT_NEAR(dets[0].R(1, 1), sl * sl, 1e-9);
    EXPECT_NEAR(dets[0].R(2, 2), sl * sl, 1e-9);

    // The noise grows with the range.
    const Eigen::Matrix3d near_R = detector.measurementCovariance(Eigen::Vector3d(1.0, 0.0, 0.0), Eigen::Vector3d::Zero(), 0.3);
    const Eigen::Matrix3d far_R = detector.measurementCovariance(Eigen::Vector3d(5.0, 0.0, 0.0), Eigen::Vector3d::Zero(), 0.3);
    EXPECT_GT(far_R(0, 0), near_R(0, 0));
    EXPECT_GT(far_R(1, 1), near_R(1, 1));
    // A degenerate ray gives a finite, positive-definite matrix.
    const Eigen::Matrix3d zero_R = detector.measurementCovariance(Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 0.0);
    EXPECT_TRUE(zero_R.allFinite());
    EXPECT_GT(minEigenvalue(zero_R), 0.0);
}

TEST(HelixObjectDetectorTest, RangeGateAndBadPoints) {
    HelixObjectDetector detector;
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    addBox(pts, labels, Eigen::Vector3d(8.0, 0.0, 0.5), Eigen::Vector3d(0.4, 0.4, 0.4), 0.0, 3);  // too far
    addBox(pts, labels, Eigen::Vector3d(0.1, 0.0, 0.5), Eigen::Vector3d(0.2, 0.2, 0.2), 0.0, 3);  // too close
    EXPECT_TRUE(detector.detect(pts, labels, {}, kSensor).empty());

    const size_t before = pts.size();
    addBox(pts, labels, Eigen::Vector3d(2.0, 0.0, 0.5), Eigen::Vector3d(0.4, 0.4, 0.4), 0.0, 3);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    pts.emplace_back(nan, 0.0, 0.5);
    labels.push_back(3);
    pts.emplace_back(2.0, std::numeric_limits<double>::infinity(), 0.5);
    labels.push_back(3);
    const std::vector<ObjectDetection> dets = detector.detect(pts, labels, {}, kSensor);
    ASSERT_EQ(dets.size(), 1u);
    EXPECT_EQ(dets[0].num_points, static_cast<int>(pts.size() - before - 2));
    EXPECT_TRUE(dets[0].centroid.allFinite());
    EXPECT_TRUE(dets[0].R.allFinite());

    EXPECT_TRUE(detector.detect({}, {}, {}, kSensor).empty());
    EXPECT_TRUE(detector.detect(pts, labels, {}, Eigen::Vector3d(nan, 0.0, 0.0)).empty());
}

TEST(HelixObjectDetectorTest, Deterministic) {
    std::mt19937 rng(5);
    std::vector<Eigen::Vector3d> pts;
    std::vector<int> labels;
    std::vector<double> vac;
    const int classes[6] = {2, 3, 4, 5, 7, 9};
    for (int b = 0; b < 12; ++b) {
        const Eigen::Vector3d c(uniform(rng, 1.0, 5.0), uniform(rng, -3.0, 3.0), uniform(rng, 0.2, 1.5));
        const Eigen::Vector3d s(uniform(rng, 0.2, 0.9), uniform(rng, 0.2, 0.9), uniform(rng, 0.2, 0.9));
        const int label = classes[rng() % 6];
        for (int i = 0; i < 400; ++i) {
            pts.push_back(c + Eigen::Vector3d(s.x() * uniform(rng, -0.5, 0.5), s.y() * uniform(rng, -0.5, 0.5),
                                              s.z() * uniform(rng, -0.5, 0.5)));
            labels.push_back(label);
            vac.push_back(uniform(rng, 0.0, 0.6));
        }
    }
    HelixObjectDetector detector;
    const std::vector<ObjectDetection> a = detector.detect(pts, labels, vac, kSensor);
    const std::vector<ObjectDetection> b = detector.detect(pts, labels, vac, kSensor);
    ASSERT_GE(a.size(), 3u);
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(a[i].centroid, b[i].centroid);  // bitwise
        EXPECT_EQ(a[i].R, b[i].R);
        EXPECT_EQ(a[i].dimensions, b[i].dimensions);
        EXPECT_EQ(a[i].yaw, b[i].yaw);
        EXPECT_EQ(a[i].opinion.masses, b[i].opinion.masses);
        EXPECT_EQ(a[i].num_points, b[i].num_points);
    }

    // The input point order only changes the summation order: the same
    // detections come out in the same order.
    std::vector<size_t> order(pts.size());
    std::iota(order.begin(), order.end(), 0);
    for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[rng() % (i + 1)]);
    std::vector<Eigen::Vector3d> pts2;
    std::vector<int> labels2;
    std::vector<double> vac2;
    for (size_t i : order) {
        pts2.push_back(pts[i]);
        labels2.push_back(labels[i]);
        vac2.push_back(vac[i]);
    }
    const std::vector<ObjectDetection> c = detector.detect(pts2, labels2, vac2, kSensor);
    ASSERT_EQ(a.size(), c.size());
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(a[i].centroid.isApprox(c[i].centroid, 1e-12));
        EXPECT_TRUE(a[i].R.isApprox(c[i].R, 1e-9));
        EXPECT_TRUE(a[i].dimensions.isApprox(c[i].dimensions, 1e-12));
        EXPECT_EQ(a[i].class_id, c[i].class_id);
        EXPECT_EQ(a[i].num_points, c[i].num_points);
        EXPECT_NEAR(a[i].opinion.vacuity, c[i].opinion.vacuity, 1e-12);
    }
}

// End to end: a chair seen from 6 sensor poses around it. In every frame the
// cloud is given in the SENSOR frame, only the half of the object that
// faces the sensor is visible, and the caller transforms the points to the
// map frame before detection. The partial views move the centroid by a
// quarter of the object depth; the partial-view term of R keeps them in one
// track.
TEST(HelixObjectPipelineTest, HalfVisibleObjectFromSixPosesIsOneConfirmedTrack) {
    const Eigen::Vector3d center(5.0, 2.0, 0.45);
    std::vector<Eigen::Vector3d> object;
    std::vector<int> object_labels;
    addBox(object, object_labels, center, Eigen::Vector3d(0.5, 0.5, 0.9), 0.3, 3, 0.025);

    HelixObjectDetector detector;
    HelixObjectMap map;
    double t = 0.0;
    double max_offset = 0.0;
    for (int k = 0; k < 6; ++k) {
        const double yaw = 0.2 + kPi / 3.0 * k;  // the sensor looks along yaw
        const Eigen::Vector3d p_ws(center.x() - 2.0 * std::cos(yaw), center.y() - 2.0 * std::sin(yaw), 0.6);
        const Eigen::Matrix3d R_ws = rotZ(yaw);
        const Eigen::Vector3d toward = (p_ws - center).normalized();

        std::vector<Eigen::Vector3d> cloud_sensor;
        std::vector<int> labels;
        for (const Eigen::Vector3d& p : object) {
            if ((p - center).dot(toward) < 0.0) continue;       // far half is hidden
            cloud_sensor.push_back(R_ws.transpose() * (p - p_ws));
            labels.push_back(3);
        }
        // Feeding the sensor-frame cloud directly would be the legacy bug.
        std::vector<Eigen::Vector3d> cloud_map;
        for (const Eigen::Vector3d& p : cloud_sensor) cloud_map.push_back(R_ws * p + p_ws);

        const std::vector<ObjectDetection> dets = detector.detect(cloud_map, labels, {}, p_ws);
        ASSERT_EQ(dets.size(), 1u);
        max_offset = std::max(max_offset, (dets[0].centroid - center).norm());
        const HelixObjectUpdateResult r = map.update(dets, t, HelixSensorView::fromYaw(p_ws, yaw));
        EXPECT_EQ(r.new_ids.size(), k == 0 ? 1u : 0u) << "frame " << k;
        t += 1.0;
    }
    EXPECT_GT(max_offset, 0.08);  // the views really are partial

    EXPECT_EQ(map.size(), 1u);
    const HelixLandmarkList lms = map.landmarks();
    ASSERT_EQ(lms.size(), 1u);
    EXPECT_TRUE(lms[0].confirmed);
    EXPECT_EQ(lms[0].num_observations, 6u);
    EXPECT_EQ(lms[0].class_id, 3);
    EXPECT_EQ(lms[0].shape, HelixShape::CUBOID);
    EXPECT_LT((lms[0].position - center).norm(), 0.1);
    EXPECT_LT(maxDiag(lms[0].position_cov), kTauObs);
    RecordProperty("max_partial_view_offset_m", std::to_string(max_offset));
    RecordProperty("final_position_error_m", std::to_string((lms[0].position - center).norm()));
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
