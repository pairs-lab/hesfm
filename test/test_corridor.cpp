/**
 * @file test_corridor.cpp
 * @brief Unit tests for tractography-style affordance corridor extraction.
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 */

#include <gtest/gtest.h>
#include "hesfm/corridor.h"
#include "hesfm/types.h"

using namespace hesfm;

namespace {
/// A traversable, x-elongated primitive at @p x with given FA / f_trav / conflict.
GaussianPrimitive makePrim(double x, double fa = 0.9, double ftrav = 0.9,
                           double conflict = 0.0, double vacuity = 0.1) {
    GaussianPrimitive g;
    g.centroid = Vector3d(x, 0.0, 0.0);
    g.covariance = Matrix3d::Zero();
    g.covariance(0, 0) = 0.5;    // principal axis along +x
    g.covariance(1, 1) = 0.02;
    g.covariance(2, 2) = 0.02;
    g.fractional_anisotropy = fa;
    g.functional.traversable = ftrav;
    g.conflict = conflict;
    g.uncertainty = vacuity;
    return g;
}
}  // namespace

TEST(CorridorExtractor, TracesAlongTraversableCorridor) {
    CorridorConfig cfg;
    cfg.search_radius = 0.6;
    cfg.step = 0.1;
    cfg.fa_min = 0.15;
    CorridorExtractor ext(cfg);

    std::vector<GaussianPrimitive> prims;
    for (double x = 0.0; x <= 2.0 + 1e-9; x += 0.2) prims.push_back(makePrim(x));

    Corridor c = ext.trace(prims, Vector3d(0.0, 0, 0), Vector3d(1, 0, 0));
    ASSERT_TRUE(c.isValid());
    // Centerline must advance in +x and stay near the corridor axis.
    EXPECT_GT(c.centerline.back().x(), c.centerline.front().x());
    for (const auto& s : c.centerline) {
        EXPECT_LT(std::abs(s.y()), 0.2);
        EXPECT_LT(std::abs(s.z()), 0.2);
    }
    // Each sample carries a positive half-width and a confidence in [0,1].
    for (size_t i = 0; i < c.size(); ++i) {
        EXPECT_GT(c.half_width[i], 0.0);
        EXPECT_GE(c.confidence[i], 0.0);
        EXPECT_LE(c.confidence[i], 1.0);
    }
}

TEST(CorridorExtractor, StopsAtSemanticConflict) {
    CorridorConfig cfg;
    cfg.search_radius = 0.6;
    cfg.step = 0.1;
    cfg.conflict_max = 0.6;
    CorridorExtractor ext(cfg);

    std::vector<GaussianPrimitive> prims;
    for (double x = 0.0; x <= 1.0 + 1e-9; x += 0.2) prims.push_back(makePrim(x));
    // A high-conflict wall of primitives beyond x≈1.2 should terminate the corridor.
    for (double x = 1.2; x <= 2.0 + 1e-9; x += 0.2)
        prims.push_back(makePrim(x, 0.9, 0.9, /*conflict=*/0.9));

    Corridor c = ext.trace(prims, Vector3d(0.0, 0, 0), Vector3d(1, 0, 0));
    ASSERT_TRUE(c.isValid());
    // The corridor must not extend deep into the conflicted region.
    EXPECT_LT(c.centerline.back().x(), 1.4);
}

TEST(CorridorExtractor, StopsWhereAnisotropyCollapses) {
    CorridorConfig cfg;
    cfg.search_radius = 0.6;
    cfg.step = 0.1;
    cfg.fa_min = 0.3;
    CorridorExtractor ext(cfg);

    std::vector<GaussianPrimitive> prims;
    for (double x = 0.0; x <= 1.0 + 1e-9; x += 0.2) prims.push_back(makePrim(x));
    // Low-FA (isotropic) region beyond x≈1.2 — undirected evidence, must stop.
    for (double x = 1.2; x <= 2.0 + 1e-9; x += 0.2)
        prims.push_back(makePrim(x, /*fa=*/0.05));

    Corridor c = ext.trace(prims, Vector3d(0.0, 0, 0), Vector3d(1, 0, 0));
    ASSERT_TRUE(c.isValid());
    EXPECT_LT(c.centerline.back().x(), 1.4);
}

TEST(CorridorExtractor, EmptyOnNonTraversableField) {
    CorridorExtractor ext;
    std::vector<GaussianPrimitive> prims;
    for (double x = 0.0; x <= 2.0; x += 0.2)
        prims.push_back(makePrim(x, 0.9, /*ftrav=*/0.0));  // nothing traversable
    Corridor c = ext.trace(prims, Vector3d(0, 0, 0), Vector3d(1, 0, 0));
    EXPECT_FALSE(c.isValid());
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
