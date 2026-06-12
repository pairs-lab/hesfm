/**
 * @file test_integration.cpp
 * @brief End-to-end smoke test: synthetic corridor scene through the full
 *        HESFM core — evidential uncertainty, FA-gated kernel update,
 *        functional layer + evidential costmap, and affordance corridors.
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 *
 * The primitive builder's K-means is randomized, so assertions are
 * distributional (multiple seeds, any-of checks) rather than exact.
 */

#include <gtest/gtest.h>
#include <cstdio>
#include <random>
#include "hesfm/hesfm.h"

using namespace hesfm;

TEST(Integration, SyntheticCorridorScene) {

    auto check = [&](bool ok, const char* what) {
        EXPECT_TRUE(ok) << what;
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    };

    HESFMConfig cfg;
    cfg.map.num_classes = 13;
    cfg.map.resolution = 0.05;
    cfg.primitive.num_classes = 13;
    cfg.primitive.target_primitives = 24;  // larger clusters elongate along the
                                           // strip (linear anisotropy), the
                                           // regime corridor steering targets
    cfg.primitive.regularization = 0.05;  // match deployment YAML (sets kernel support)
    cfg.kernel.length_scale_min = 0.12;
    cfg.kernel.length_scale_max = 0.25;
    cfg.functional.traversable_classes = {1};
    cfg.functional.obstacle_classes = {0, 11};
    HESFMPipeline pipeline(cfg);
    pipeline.getMap().setTraversableClasses({1});
    pipeline.getKernel().setTraversableClasses({1});

    // Synthetic scene: a 4m floor strip along +x (class 1, low uncertainty)
    // flanked by wall points (class 0) on both sides.
    std::mt19937 rng(42);
    std::normal_distribution<double> jitter(0.0, 0.01);
    std::vector<SemanticPoint> points;
    for (double x = 0.0; x < 4.0; x += 0.05) {
        // Narrow strip (0.3 m) so clusters elongate ALONG the corridor — the
        // regime the FA-steered direction field is designed for; wider areas
        // correctly degrade toward isotropic diffusion and early stopping.
        for (double y = -0.15; y <= 0.15; y += 0.075) {
            SemanticPoint p;
            p.position = Vector3d(x + jitter(rng), y + jitter(rng), 0.0 + jitter(rng));
            p.semantic_class = 1;  // floor
            p.semantic_confidence = 0.9f;
            p.uncertainty_semantic = 0.1;
            p.depth = 1.0; p.timestamp = 0.0;
            points.push_back(p);
        }
        for (double side : {-0.8, 0.8}) {
            for (double z = 0.0; z <= 1.0; z += 0.2) {
                SemanticPoint p;
                p.position = Vector3d(x + jitter(rng), side + jitter(rng), z + jitter(rng));
                p.semantic_class = 0;  // wall
                p.semantic_confidence = 0.9f;
                p.uncertainty_semantic = 0.1;
                p.depth = 1.0; p.timestamp = 0.0;
                points.push_back(p);
            }
        }
    }
    std::printf("scene: %zu points\n", points.size());

    Vector3d origin(0.0, 0.0, 1.0);
    // Three frames of the same scene — confidence accumulates across frames
    // exactly as in deployment (single-frame softmax over 13 classes stays
    // marginal by design of the clamped log-odds update).
    int n_prims = 0;
    for (int f = 0; f < 3; ++f) {
        auto frame = points;
        n_prims = pipeline.process(frame, origin);
    }
    check(n_prims > 0, "primitives built");

    // Primitives carry FA and functional attributes.
    const auto& prims = pipeline.getLastPrimitives();
    int n_fa = 0, n_trav = 0;
    for (const auto& g : prims) {
        if (g.fractional_anisotropy > 0.0) ++n_fa;
        if (g.functional.traversable > 0.3) ++n_trav;
    }
    check(n_fa == n_prims, "all primitives have FA set");
    check(n_trav > 0, "some primitives traversable (f_trav > 0.3)");

    // Map state: query at primitive centroids — kernel support is local to
    // each primitive (pre-existing sparse-support behavior), so arbitrary
    // coordinates may fall in coverage gaps.
    Vector3d floor_q = Vector3d::Zero(), wall_q = Vector3d::Zero();
    bool have_fq = false, have_wq = false;
    for (const auto& g : prims) {
        if (!have_fq && g.semantic_class == 1) { floor_q = g.centroid; have_fq = true; }
        if (!have_wq && g.semantic_class == 0) { wall_q = g.centroid; have_wq = true; }
    }
    check(have_fq && have_wq, "found floor and wall primitives");
    auto floor_cls = pipeline.getClass(floor_q);
    check(floor_cls == 1, "floor cell classified as floor");
    auto cell_floor = pipeline.getMap().getCell(floor_q);
    auto cell_wall  = pipeline.getMap().getCell(wall_q);
    check(cell_floor.has_value() && cell_wall.has_value(), "floor+wall cells exist");
    if (cell_floor && cell_wall) {
        std::printf("  floor nav_cost=%d vacuity=%.2f | wall nav_cost=%d vacuity=%.2f\n",
                    cell_floor->nav_cost, cell_floor->vacuity,
                    cell_wall->nav_cost, cell_wall->vacuity);
        check(cell_wall->nav_cost > cell_floor->nav_cost,
              "evidential cost: wall > floor");
        check(cell_floor->vacuity < 1.0, "floor vacuity accumulated (<1)");
    }

    // isObstacle semantics (exploration safety) survive the continuous costmap.
    // Check across all wall primitives: clustering is randomized, so individual
    // cells may sit just under the (legacy-equivalent) confidence gate.
    int wall_obstacles = 0, wall_total = 0;
    for (const auto& g : prims) {
        if (g.semantic_class != 0) continue;
        ++wall_total;
        if (pipeline.getMap().isObstacle(g.centroid)) ++wall_obstacles;
    }
    std::printf("  wall primitives flagged obstacle: %d/%d\n", wall_obstacles, wall_total);
    check(wall_obstacles > 0, "wall isObstacle (at least one wall primitive)");
    check(!pipeline.getMap().isObstacle(floor_q), "floor !isObstacle");

    // Costmap projection.
    int w = 0, h = 0;
    auto cm = pipeline.getCostmap(w, h);
    check(w > 0 && h > 0 && !cm.empty(), "costmap generated");

    // Corridors along the floor strip, seeded from ELEVATED camera origins
    // (z=1) at several positions — exercises the snap-to-traversable-field
    // deployment path; clustering randomness means any single seed may stop
    // early, but some seed must yield a usable corridor.
    std::vector<Corridor> corridors;
    for (double sx : {0.5, 1.0, 2.0, 3.0}) {
        auto cs = pipeline.extractCorridors(Vector3d(sx, 0.0, 1.0));
        corridors.insert(corridors.end(), cs.begin(), cs.end());
    }
    std::printf("  corridors: %zu\n", corridors.size());
    bool got = false;
    for (const auto& c : corridors) {
        if (c.isValid() && c.length() > 0.5) got = true;
        if (c.isValid())
            std::printf("  corridor len=%.2fm samples=%zu\n", c.length(), c.size());
    }
    check(got, "traced a corridor > 0.5 m along the floor strip");

    }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
