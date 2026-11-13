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

    // Two detections of one frame never share a landmark.
    HelixObjectMap two;
    two.update({makeDetection(p, 3, 0.1)}, 0.0);
    const HelixObjectUpdateResult r = two.update(
        {makeDetection(p + Eigen::Vector3d(0.02, 0.0, 0.0), 3, 0.1),
         makeDetection(p + Eigen::Vector3d(0.05, 0.0, 0.0), 3, 0.1)}, 1.0);
    EXPECT_EQ(two.size(), 2u);
    EXPECT_EQ(r.detection_landmark[0], 1);
    EXPECT_EQ(r.detection_landmark[1], 2);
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

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
