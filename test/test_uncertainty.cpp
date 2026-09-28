/**
 * @file test_uncertainty.cpp
 * @brief Unit tests for HESFM uncertainty decomposition
 * @author Anonymous Authors
 * @date 2026
 *
 * Rewritten against the current UncertaintyDecomposer API. The previous version
 * called signatures that had not existed for some time
 * (`computeSemanticUncertainty(probs)`, `computeObservationUncertainty(range,
 * density, angle, model)`, `processBatch`), so this file never compiled and the
 * whole suite was excluded from CI. The intent of each original test is kept and
 * the behavioural checks the paper actually claims are added.
 */

#include <gtest/gtest.h>
#include <ros/ros.h>
#include "hesfm/uncertainty.h"
#include "hesfm/types.h"

#include <cmath>
#include <vector>

using namespace hesfm;

namespace {

/// A point at `pos` of class `cls` with an explicit per-source uncertainty, so
/// the coherence vote is exercised without depending on the evidential term.
SemanticPoint makePoint(const Vector3d& pos, int cls, double conf = 0.9) {
    SemanticPoint p;
    p.position = pos;
    p.semantic_class = cls;
    p.semantic_confidence = static_cast<float>(conf);
    p.depth = pos.norm();
    return p;
}

}  // namespace

class UncertaintyTest : public ::testing::Test {
protected:
    void SetUp() override {
        config_.w_semantic = 0.4;
        config_.w_spatial = 0.2;
        config_.w_observation = 0.25;
        config_.w_temporal = 0.15;
        config_.spatial_radius = 0.2;
        config_.min_neighbors = 3;
        config_.coherence_sigma = 0.1;
        decomposer_ = std::make_unique<UncertaintyDecomposer>(config_);
    }

    UncertaintyConfig config_;
    std::unique_ptr<UncertaintyDecomposer> decomposer_;
};

// ---------------------------------------------------------------------------
// Evidential term: u = C / S with alpha = evidence + 1  (Eq. vacuity)
// ---------------------------------------------------------------------------

TEST_F(UncertaintyTest, EvidentialUncertainty_NoEvidenceIsTotalVacuity) {
    // All evidence zero => alpha = 1 => S = C => u = C/S = 1.
    const int C = 7;
    std::vector<double> evidence(C, 0.0);
    EXPECT_NEAR(decomposer_->computeSemanticUncertainty(evidence, C), 1.0, 1e-9);
}

TEST_F(UncertaintyTest, EvidentialUncertainty_StrongEvidenceIsLowVacuity) {
    const int C = 7;
    std::vector<double> evidence(C, 0.0);
    evidence[2] = 100.0;                       // S = C + 100
    const double expected = static_cast<double>(C) / (static_cast<double>(C) + 100.0);
    EXPECT_NEAR(decomposer_->computeSemanticUncertainty(evidence, C), expected, 1e-9);
    EXPECT_LT(decomposer_->computeSemanticUncertainty(evidence, C), 0.1);
}

TEST_F(UncertaintyTest, EvidentialUncertainty_MonotoneInEvidence) {
    const int C = 7;
    double prev = 1.0;
    for (double e : {1.0, 5.0, 20.0, 100.0}) {
        std::vector<double> evidence(C, 0.0);
        evidence[0] = e;
        const double u = decomposer_->computeSemanticUncertainty(evidence, C);
        EXPECT_LT(u, prev) << "vacuity must fall as evidence grows (e=" << e << ")";
        prev = u;
    }
}

TEST_F(UncertaintyTest, SemanticUncertaintyFromProbs_UniformIsHigherThanConfident) {
    const std::vector<double> uniform(7, 1.0 / 7.0);
    std::vector<double> confident(7, 0.01);
    confident[3] = 1.0 - 0.06;
    const double u_uniform = decomposer_->computeSemanticUncertaintyFromProbs(uniform);
    const double u_confident = decomposer_->computeSemanticUncertaintyFromProbs(confident);
    EXPECT_GT(u_uniform, u_confident);
    EXPECT_GE(u_uniform, 0.0);
    EXPECT_LE(u_uniform, 1.0);
    EXPECT_GE(u_confident, 0.0);
}

// ---------------------------------------------------------------------------
// Coherence term: Gaussian-weighted same-class vote (Eq. u_spatial)
// ---------------------------------------------------------------------------

TEST_F(UncertaintyTest, Coherence_AgreeingNeighboursGiveLowUncertainty) {
    const SemanticPoint q = makePoint(Vector3d(0, 0, 0), 3);
    std::vector<SemanticPoint> nb{
        makePoint(Vector3d(0.05, 0, 0), 3),
        makePoint(Vector3d(0, 0.05, 0), 3),
        makePoint(Vector3d(0, 0, 0.05), 3),
        makePoint(Vector3d(0.05, 0.05, 0), 3),
    };
    EXPECT_LT(decomposer_->computeSpatialUncertainty(q, nb), 0.2);
}

TEST_F(UncertaintyTest, Coherence_DisagreeingNeighboursGiveHighUncertainty) {
    const SemanticPoint q = makePoint(Vector3d(0, 0, 0), 3);
    std::vector<SemanticPoint> nb{
        makePoint(Vector3d(0.05, 0, 0), 5),
        makePoint(Vector3d(0, 0.05, 0), 1),
        makePoint(Vector3d(0, 0, 0.05), 6),
        makePoint(Vector3d(0.05, 0.05, 0), 0),
    };
    EXPECT_GT(decomposer_->computeSpatialUncertainty(q, nb), 0.6);
}

TEST_F(UncertaintyTest, Coherence_NearDisagreementOutweighsFarAgreement) {
    // The behavioural point of the Gaussian weighting (document.md 5.1): one
    // disagreeing neighbour *close* to the query must outweigh several agreeing
    // neighbours far away. With a uniform vote the same configuration would look
    // almost certain, because agreement would win 3 to 1 on raw counts.
    const SemanticPoint q = makePoint(Vector3d(0, 0, 0), 3);
    const double s = config_.coherence_sigma;
    std::vector<SemanticPoint> nb{
        makePoint(Vector3d(0.1 * s, 0, 0), 5),            // very close, disagrees
        makePoint(Vector3d(1.8 * s, 0, 0), 3),            // far, agrees
        makePoint(Vector3d(0, 1.8 * s, 0), 3),            // far, agrees
        makePoint(Vector3d(0, 0, 1.8 * s), 3),            // far, agrees
    };
    const double weighted = decomposer_->computeSpatialUncertainty(q, nb);
    const double unweighted_agreement = 3.0 / 4.0;        // what a raw count would say
    EXPECT_GT(weighted, 1.0 - unweighted_agreement)
        << "a near disagreement must count for more than a raw majority vote";
}

TEST_F(UncertaintyTest, Coherence_TooFewNeighboursIsNotConfident) {
    const SemanticPoint q = makePoint(Vector3d(0, 0, 0), 3);
    std::vector<SemanticPoint> nb{makePoint(Vector3d(0.05, 0, 0), 3)};  // < min_neighbors
    const double u = decomposer_->computeSpatialUncertainty(q, nb);
    EXPECT_GE(u, 0.0);
    EXPECT_LE(u, 1.0);
    EXPECT_GT(u, 0.2) << "one neighbour is not enough evidence to claim coherence";
}

// ---------------------------------------------------------------------------
// Geometric term: u_geo grows with range (Eq. u_geo)
// ---------------------------------------------------------------------------

TEST_F(UncertaintyTest, Geometric_GrowsWithRange) {
    const Vector3d origin(0, 0, 0);
    double prev = -1.0;
    for (double r : {0.5, 1.0, 3.0, 8.0}) {
        const double u = decomposer_->computeObservationUncertainty(
            Vector3d(r, 0, 0), origin);
        EXPECT_GE(u, 0.0);
        EXPECT_LE(u, 1.0);
        EXPECT_GT(u, prev) << "a farther return must be less reliable (r=" << r << ")";
        prev = u;
    }
}

TEST_F(UncertaintyTest, Geometric_ObliqueIncidenceIsWorseThanHeadOn) {
    const Vector3d origin(0, 0, 0);
    const Vector3d p(2.0, 0, 0);
    const double head_on = decomposer_->computeObservationUncertainty(
        p, origin, -1.0, Vector3d(1, 0, 0));         // normal along the ray
    const double oblique = decomposer_->computeObservationUncertainty(
        p, origin, -1.0, Vector3d(0, 1, 0));         // normal perpendicular
    EXPECT_LE(head_on, oblique);
}

TEST_F(UncertaintyTest, Geometric_RawFormMatchesTheClosedForm) {
    // Eq. u_geo: u = 1 - exp(-r^2 / 2 sigma_r^2) * (rho/rho_max) * |cos theta|.
    // NOTE the third argument is cos(incidence), not the angle: passing 0 means
    // a grazing hit and correctly pins u at 1 for every range.
    const double sigma = config_.geo_range_sigma;
    for (double r : {0.5, 2.0, 6.0}) {
        const double expected = 1.0 - std::exp(-(r * r) / (2.0 * sigma * sigma));
        EXPECT_NEAR(decomposer_->computeGeometricUncertainty(r, 1.0, 1.0), expected, 1e-9);
    }
    // Grazing incidence is maximally unreliable at any range.
    EXPECT_NEAR(decomposer_->computeGeometricUncertainty(0.5, 1.0, 0.0), 1.0, 1e-12);
    EXPECT_NEAR(decomposer_->computeGeometricUncertainty(6.0, 1.0, 0.0), 1.0, 1e-12);
    // Sparse support is penalised the same way.
    EXPECT_NEAR(decomposer_->computeGeometricUncertainty(1.0, 0.0, 1.0), 1.0, 1e-12);
}

TEST_F(UncertaintyTest, Geometric_RawFormIsBoundedAndNonDecreasing) {
    // Non-strict: the exponential saturates, so far ranges are all ~1.
    double prev = -1.0;
    for (double r : {0.1, 0.5, 2.0, 6.0, 30.0}) {
        const double u = decomposer_->computeGeometricUncertainty(r, 1.0, 1.0);
        EXPECT_GE(u, 0.0);
        EXPECT_LE(u, 1.0);
        EXPECT_GE(u, prev - 1e-12);
        prev = u;
    }
    EXPECT_LT(decomposer_->computeGeometricUncertainty(0.1, 1.0, 1.0),
              decomposer_->computeGeometricUncertainty(30.0, 1.0, 1.0));
}

// ---------------------------------------------------------------------------
// Fusion: DST combination vs the weighted-average ablation
// ---------------------------------------------------------------------------

TEST_F(UncertaintyTest, Fusion_DSTIsNoLooserThanTheMostConfidentSource) {
    // Dempster combination of independent vacuities multiplies them, so the
    // fused vacuity cannot exceed the smallest input: agreement accumulates.
    const double u_evi = 0.5, u_coh = 0.4, u_geo = 0.6, u_tem = 0.5;
    const double fused = decomposer_->computeFusedVacuityDST(u_evi, u_coh, u_geo, u_tem);
    EXPECT_GE(fused, 0.0);
    EXPECT_LE(fused, std::min(std::min(u_evi, u_coh), std::min(u_geo, u_tem)) + 1e-12);
}

TEST_F(UncertaintyTest, Fusion_TotalIsTheConfiguredWeightedSum) {
    const double u_sem = 0.3, u_spa = 0.2, u_obs = 0.4, u_tem = 0.1;
    const double expected = config_.w_semantic * u_sem + config_.w_spatial * u_spa +
                            config_.w_observation * u_obs + config_.w_temporal * u_tem;
    EXPECT_NEAR(decomposer_->computeTotalUncertainty(u_sem, u_spa, u_obs, u_tem),
                expected, 1e-9);
}

TEST_F(UncertaintyTest, Fusion_DSTDiffersFromAveraging) {
    // The "-> averaging" ablation row must actually be a different number,
    // otherwise the ablation measures nothing.
    const double a = 0.5, b = 0.5, c = 0.5, d = 0.5;
    EXPECT_GT(std::fabs(decomposer_->computeFusedVacuityDST(a, b, c, d) -
                        decomposer_->computeTotalUncertainty(a, b, c, d)), 1e-6);
}

// ---------------------------------------------------------------------------
// Temporal term and the whole-cloud entry point
// ---------------------------------------------------------------------------

TEST_F(UncertaintyTest, Temporal_ClassFlipRaisesUncertainty) {
    const Vector3d pos(1.0, 2.0, 0.5);
    decomposer_->resetTemporalHistory();
    for (int i = 0; i < 4; ++i) decomposer_->computeTemporalUncertainty(pos, 3);
    const double stable = decomposer_->computeTemporalUncertainty(pos, 3);
    const double flipped = decomposer_->computeTemporalUncertainty(pos, 5);
    EXPECT_GE(flipped, stable);
    EXPECT_GE(flipped, 0.0);
    EXPECT_LE(flipped, 1.0);
}

TEST_F(UncertaintyTest, ProcessPointCloud_FillsBoundedUncertainties) {
    std::vector<SemanticPoint> points;
    for (int i = 0; i < 100; ++i) {
        const double t = 0.01 * i;
        SemanticPoint p = makePoint(Vector3d(t, 0.5 * t, 0.25 * t), i % 7, 0.6);
        p.evidence.assign(7, 0.0);
        p.evidence[static_cast<size_t>(i % 7)] = 10.0;
        points.push_back(p);
    }
    decomposer_->processPointCloud(points, Vector3d(0, 0, 0));
    for (const auto& p : points) {
        EXPECT_GE(p.uncertainty_total, 0.0);
        EXPECT_LE(p.uncertainty_total, 1.0);
        EXPECT_GE(p.uncertainty_semantic, 0.0);
        EXPECT_LE(p.uncertainty_semantic, 1.0);
        EXPECT_GE(p.uncertainty_spatial, 0.0);
        EXPECT_LE(p.uncertainty_spatial, 1.0);
        EXPECT_GE(p.uncertainty_observation, 0.0);
        EXPECT_LE(p.uncertainty_observation, 1.0);
    }
}

TEST_F(UncertaintyTest, ProcessPointCloud_EmptyCloudIsSafe) {
    std::vector<SemanticPoint> none;
    decomposer_->processPointCloud(none, Vector3d(0, 0, 0));
    EXPECT_TRUE(none.empty());
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "test_uncertainty");
    return RUN_ALL_TESTS();
}
