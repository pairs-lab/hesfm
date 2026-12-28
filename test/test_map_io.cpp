/**
 * @file test_map_io.cpp
 * @brief SemanticMap::save / SemanticMap::load — full-state round-trip,
 *        backward compatibility with the unversioned format, double precision,
 *        and honest failure for the formats SaveMap.srv advertises but nobody
 *        implemented.
 * @author Anonymous Authors
 * @date 2026
 *
 * Item 9.6. Before this, save() wrote position / argmax class / confidence /
 * observation count at the ostream default of six significant digits, and
 * load() rebuilt the class with a +5.0 log-odds bump. Everything else — the
 * log-odds vector, vacuity, conflict, the EMA accumulators, the functional
 * attributes, nav_cost, the surface normal, the door state, last_update_time,
 * reachability, the dynamic-object bookkeeping and the affordance bits — was
 * silently dropped, so a saved map could not reproduce the evidential state it
 * was saved from.
 */

#include <gtest/gtest.h>

#include "hesfm/semantic_map.h"
#include "hesfm/adaptive_kernel.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace hesfm;

namespace {

std::string tmpPath(const std::string& name) {
    return ::testing::TempDir() + "hesfm_map_io_" + name;
}

/// Redirects fd 2 to a file so a test can assert on the warnings load()/save()
/// print. RAII: stop() is idempotent and the destructor restores fd 2.
class StderrCapture {
public:
    explicit StderrCapture(const std::string& path) : path_(path) {
        std::cerr.flush();
        std::fflush(stderr);
        saved_ = ::dup(STDERR_FILENO);
        fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd_ >= 0) ::dup2(fd_, STDERR_FILENO);
    }

    std::string stop() {
        if (saved_ >= 0) {
            std::cerr.flush();
            std::fflush(stderr);
            ::dup2(saved_, STDERR_FILENO);
            ::close(saved_);
            saved_ = -1;
            if (fd_ >= 0) ::close(fd_);
            fd_ = -1;
            std::ifstream in(path_);
            text_.assign(std::istreambuf_iterator<char>(in),
                         std::istreambuf_iterator<char>());
        }
        return text_;
    }

    ~StderrCapture() { stop(); }

private:
    std::string path_;
    std::string text_;
    int saved_ = -1;
    int fd_ = -1;
};

// ---------------------------------------------------------------------------
// Regression: the cell table must be keyed by the VOXEL INDEX, not a hash of it
// ---------------------------------------------------------------------------
// Until 2026-10-05 `cells_` was an unordered_map keyed by hash_combine over
// (ix,iy,iz), and none of the lookups re-checked the index afterwards. Two
// voxels whose keys collided therefore shared one cell: the second insert
// destroyed the first, and a query for an unmapped voxel could be answered by a
// cell from somewhere else. Measured on a real KITTI-360 map, 2,352,816
// distinct voxels collapsed onto 2,130,289 keys (9.46 % colliding).
//
// (0,66,2) and (0,79,36) are a genuine collision under that old hash: both gave
// 11093822460527. They are the fixture below.
TEST(SemanticMapKeying, CollidingVoxelsUnderTheOldHashAreDistinct) {
    EXPECT_NE(hesfm::voxelKey(0, 66, 2), hesfm::voxelKey(0, 79, 36));
    // bijective: equal keys iff equal indices, over a spread of signs
    for (int ix : {-5, 0, 7}) {
        for (int iy : {-9, 0, 66, 79}) {
            for (int iz : {-3, 0, 2, 36}) {
                EXPECT_EQ(hesfm::voxelKey(ix, iy, iz), hesfm::voxelKey(ix, iy, iz));
                EXPECT_NE(hesfm::voxelKey(ix, iy, iz), hesfm::voxelKey(ix + 1, iy, iz));
                EXPECT_NE(hesfm::voxelKey(ix, iy, iz), hesfm::voxelKey(ix, iy + 1, iz));
                EXPECT_NE(hesfm::voxelKey(ix, iy, iz), hesfm::voxelKey(ix, iy, iz + 1));
            }
        }
    }
    // 0 is reserved for "not in bounds" and must never be produced
    EXPECT_NE(hesfm::voxelKey(0, 0, 0), 0u);
}

TEST(SemanticMapKeying, CollidingVoxelsKeepTheirOwnCell) {
    MapConfig cfg;
    cfg.resolution = 0.2;
    cfg.num_classes = 7;
    cfg.origin_x = 0.0;  cfg.origin_y = 0.0;  cfg.origin_z = 0.0;
    cfg.size_x = 4.0;    cfg.size_y = 20.0;   cfg.size_z = 10.0;
    cfg.prior_prob = 1.0 / 7.0;
    SemanticMap map(cfg);

    // centres of the two colliding voxels
    const Vector3d a(0.1, 66 * 0.2 + 0.1, 2 * 0.2 + 0.1);
    const Vector3d b(0.1, 79 * 0.2 + 0.1, 36 * 0.2 + 0.1);

    std::vector<double> pa(cfg.num_classes, 0.01), pb(cfg.num_classes, 0.01);
    pa[1] = 0.94;   // voxel A is class 1
    pb[5] = 0.94;   // voxel B is class 5
    for (int i = 0; i < 6; ++i) {        // several hits so each cell is confident
        map.updateCell(a, pa, 1.0);
        map.updateCell(b, pb, 1.0);
    }

    auto ca = map.getCell(a);
    auto cb = map.getCell(b);
    ASSERT_TRUE(ca.has_value());
    ASSERT_TRUE(cb.has_value());
    // each cell must report its OWN voxel, not the other's
    EXPECT_EQ(ca->iy, 66);  EXPECT_EQ(ca->iz, 2);
    EXPECT_EQ(cb->iy, 79);  EXPECT_EQ(cb->iz, 36);
    // and its own class: under the old hash one overwrote the other
    EXPECT_NE(ca->state.getPredictedClass(), cb->state.getPredictedClass());
    EXPECT_EQ(map.getOccupiedCells().size(), 2u);
}

MapConfig makeConfig() {
    MapConfig cfg;
    cfg.resolution = 0.2;
    cfg.num_classes = 7;
    cfg.origin_x = -2.0;
    cfg.origin_y = -2.0;
    cfg.origin_z = -1.0;
    cfg.size_x = 4.0;
    cfg.size_y = 4.0;
    cfg.size_z = 2.0;
    cfg.log_odds_min = -8.5;
    cfg.log_odds_max = 8.5;
    cfg.prior_prob = 1.0 / 7.0;
    cfg.evidential_ema_decay = 0.87;
    return cfg;
}

FunctionalConfig makeFunctionalConfig() {
    FunctionalConfig fc;
    fc.enable = true;
    fc.environment = Environment::OUTDOOR;
    fc.traversable_classes = {1, 2};
    fc.obstacle_classes = {3};
    fc.support_classes = {4};
    return fc;
}

/// Build a map through the real update path, so vacuity, conflict, the EMA
/// accumulators, the functional attributes and nav_cost are all non-trivial and
/// the log-odds are the awkward reals the kernel actually produces.
void buildNonTrivialMap(SemanticMap& map, const MapConfig& cfg) {
    map.setFunctionalConfig(makeFunctionalConfig());
    map.setTraversableClasses({1, 2});

    KernelConfig kc;
    AdaptiveKernel kernel(kc);

    std::vector<GaussianPrimitive> prims;
    for (int i = 0; i < 4; ++i) {
        GaussianPrimitive g(static_cast<uint32_t>(i),
                            Vector3d(0.25 * i, 0.15 * i, 0.05 * i),
                            (i % 3) + 1);
        g.covariance = Matrix3d::Identity() * (0.004 + 0.003 * i);
        g.class_probabilities.assign(cfg.num_classes, 0.05);
        g.class_probabilities[(i % 3) + 1] = 1.0 - 0.05 * (cfg.num_classes - 1);
        g.uncertainty = 0.17 + 0.13 * i;   // non-trivial vacuity
        g.conflict = 0.11 + 0.09 * i;      // non-trivial conflict
        g.point_count = 9 + i;
        g.total_weight = 1.0;
        g.length_scale = 0.3;
        g.reachability = 0.65 + 0.05 * i;
        g.timestamp = 100.25 + i;
        prims.push_back(g);
    }
    map.update(prims, kernel);

    // A second frame, with a different winning class, so the EMA accumulators
    // decay, the dynamic-object counters move and last_update_time advances.
    for (auto& g : prims) {
        g.timestamp += 1.0;
        g.semantic_class = 2;
        g.class_probabilities.assign(cfg.num_classes, 0.05);
        g.class_probabilities[2] = 1.0 - 0.05 * (cfg.num_classes - 1);
        g.uncertainty *= 0.8;
        g.conflict *= 1.1;
    }
    map.update(prims, kernel);
}

bool sameDouble(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return a == b;   // exact; covers +/-inf
}

void expectCellEqual(const MapCell& a, const MapCell& b, const std::string& where) {
    SCOPED_TRACE(where);

    EXPECT_EQ(a.ix, b.ix);
    EXPECT_EQ(a.iy, b.iy);
    EXPECT_EQ(a.iz, b.iz);
    EXPECT_TRUE(sameDouble(a.position.x(), b.position.x()));
    EXPECT_TRUE(sameDouble(a.position.y(), b.position.y()));
    EXPECT_TRUE(sameDouble(a.position.z(), b.position.z()));

    // SemanticState
    ASSERT_EQ(a.state.log_odds.size(), b.state.log_odds.size());
    for (int i = 0; i < a.state.log_odds.size(); ++i) {
        EXPECT_TRUE(sameDouble(a.state.log_odds(i), b.state.log_odds(i)))
            << "log_odds[" << i << "]: " << std::setprecision(17)
            << a.state.log_odds(i) << " vs " << b.state.log_odds(i);
    }
    EXPECT_EQ(a.state.observation_count, b.state.observation_count);
    EXPECT_TRUE(sameDouble(a.state.last_update_time, b.state.last_update_time));
    EXPECT_EQ(a.state.is_dynamic, b.state.is_dynamic);
    EXPECT_TRUE(sameDouble(a.state.reachability, b.state.reachability));
    ASSERT_EQ(a.state.affordances.size(), b.state.affordances.size());
    for (size_t i = 0; i < a.state.affordances.size(); ++i)
        EXPECT_TRUE(sameDouble(a.state.affordances[i], b.state.affordances[i]));

    // Evidential state
    EXPECT_TRUE(sameDouble(a.vacuity, b.vacuity));
    EXPECT_TRUE(sameDouble(a.conflict, b.conflict));
    EXPECT_TRUE(sameDouble(a.vacuity_acc, b.vacuity_acc));
    EXPECT_TRUE(sameDouble(a.conflict_acc, b.conflict_acc));
    EXPECT_TRUE(sameDouble(a.weight_acc, b.weight_acc));
    EXPECT_TRUE(sameDouble(a.views, b.views));
    EXPECT_TRUE(sameDouble(a.point_conflict, b.point_conflict));
    EXPECT_TRUE(sameDouble(a.frame_conflict, b.frame_conflict));
    EXPECT_EQ(a.sources.point, b.sources.point);
    EXPECT_EQ(a.sources.space, b.sources.space);
    EXPECT_EQ(a.sources.time, b.sources.time);
    EXPECT_EQ(a.measured, b.measured);
    EXPECT_EQ(a.scatter, b.scatter);
    EXPECT_EQ(a.nav_cost, b.nav_cost);

    // FunctionalAttributes
    EXPECT_TRUE(sameDouble(a.functional.traversable, b.functional.traversable));
    EXPECT_TRUE(sameDouble(a.functional.obstacle, b.functional.obstacle));
    EXPECT_TRUE(sameDouble(a.functional.support, b.functional.support));
    EXPECT_TRUE(sameDouble(a.functional.doorway, b.functional.doorway));
    EXPECT_TRUE(sameDouble(a.functional.confidence, b.functional.confidence));

    // Geometry / doorway
    EXPECT_TRUE(sameDouble(a.surface_normal.x(), b.surface_normal.x()));
    EXPECT_TRUE(sameDouble(a.surface_normal.y(), b.surface_normal.y()));
    EXPECT_TRUE(sameDouble(a.surface_normal.z(), b.surface_normal.z()));
    EXPECT_EQ(a.surface_normal_valid, b.surface_normal_valid);
    EXPECT_EQ(static_cast<int>(a.door_state), static_cast<int>(b.door_state));

    // DynamicObjectStatus
    EXPECT_EQ(a.dynamic_status.is_dynamic, b.dynamic_status.is_dynamic);
    EXPECT_EQ(a.dynamic_status.transition_count, b.dynamic_status.transition_count);
    EXPECT_EQ(a.dynamic_status.previous_class, b.dynamic_status.previous_class);
    EXPECT_TRUE(sameDouble(a.dynamic_status.last_transition_time,
                           b.dynamic_status.last_transition_time));
    EXPECT_TRUE(sameDouble(a.dynamic_status.occupancy_confidence,
                           b.dynamic_status.occupancy_confidence));
    EXPECT_EQ(a.dynamic_status.observation_frames, b.dynamic_status.observation_frames);
    EXPECT_EQ(a.dynamic_status.occupied_frames, b.dynamic_status.occupied_frames);

    // ReachabilityInfo
    EXPECT_EQ(a.reachability.is_reachable, b.reachability.is_reachable);
    EXPECT_TRUE(sameDouble(a.reachability.probability, b.reachability.probability));
    EXPECT_TRUE(sameDouble(a.reachability.distance, b.reachability.distance));
    EXPECT_TRUE(sameDouble(a.reachability.last_evaluated, b.reachability.last_evaluated));
    EXPECT_EQ(a.reachability.reachable_count, b.reachability.reachable_count);
    EXPECT_EQ(a.reachability.evaluation_count, b.reachability.evaluation_count);

    EXPECT_EQ(a.affordances.bits, b.affordances.bits);
}

std::map<std::tuple<int, int, int>, MapCell> byIndex(const SemanticMap& map) {
    std::map<std::tuple<int, int, int>, MapCell> out;
    for (const auto& c : map.getOccupiedCells())
        out.emplace(std::make_tuple(c.ix, c.iy, c.iz), c);
    return out;
}

/// The unversioned format, written exactly as the old save() wrote it: no
/// `version:` key, six significant digits, four keys per cell.
void writeLegacyFile(const std::string& path) {
    std::ofstream f(path);
    f << "# HESFM Semantic Map\n";
    f << "resolution: 0.2\n";
    f << "origin: [-2, -2, -1]\n";
    f << "num_classes: 7\n";
    f << "num_cells: 2\n";
    f << "cells:\n";
    f << "  - pos: [0.1, 0.1, 0.1]\n";
    f << "    class: 3\n";
    f << "    confidence: 0.912345\n";
    f << "    observations: 7\n";
    f << "  - pos: [0.5, 0.3, -0.1]\n";
    f << "    class: 1\n";
    f << "    confidence: 0.523456\n";
    f << "    observations: 2\n";
}

}  // namespace

// =============================================================================
// 1. Full-state round-trip
// =============================================================================

TEST(MapIO, EveryFieldRoundTrips) {
    const MapConfig cfg = makeConfig();
    SemanticMap src(cfg);
    buildNonTrivialMap(src, cfg);
    ASSERT_GT(src.getNumCells(), 20u) << "the fixture must exercise many cells";

    // The fixture has to be non-trivial, or the round-trip proves nothing:
    // at least one cell must carry a vacuity and a conflict away from their
    // defaults and a functional attribute the old format never stored.
    bool nontrivial = false;
    for (const auto& c : src.getOccupiedCells()) {
        if (c.vacuity < 0.999 && c.conflict > 1e-6 &&
            c.functional.traversable > 0.0 && c.nav_cost >= 0) {
            nontrivial = true;
            break;
        }
    }
    ASSERT_TRUE(nontrivial) << "fixture is trivial; the test would pass vacuously";

    const std::string path = tmpPath("full.yaml");
    ASSERT_TRUE(src.save(path, "yaml"));

    // Load into an instance whose config differs in every geometric field, so
    // the header has to carry the geometry too.
    MapConfig other;
    other.resolution = 1.0;
    other.num_classes = 3;
    other.origin_x = -50.0;
    other.origin_y = -50.0;
    other.origin_z = -5.0;
    other.size_x = 100.0;
    other.size_y = 100.0;
    other.size_z = 10.0;
    SemanticMap dst(other);
    dst.setFunctionalConfig(makeFunctionalConfig());
    ASSERT_TRUE(dst.load(path));

    EXPECT_EQ(dst.getLoadedFormatVersion(), SemanticMap::kMapFormatVersion);
    ASSERT_EQ(dst.getNumCells(), src.getNumCells());

    // Header
    EXPECT_EQ(dst.getConfig().resolution, cfg.resolution);
    EXPECT_EQ(dst.getConfig().num_classes, cfg.num_classes);
    EXPECT_EQ(dst.getConfig().origin_x, cfg.origin_x);
    EXPECT_EQ(dst.getConfig().origin_y, cfg.origin_y);
    EXPECT_EQ(dst.getConfig().origin_z, cfg.origin_z);
    EXPECT_EQ(dst.getConfig().size_x, cfg.size_x);
    EXPECT_EQ(dst.getConfig().size_y, cfg.size_y);
    EXPECT_EQ(dst.getConfig().size_z, cfg.size_z);
    EXPECT_EQ(dst.getConfig().log_odds_min, cfg.log_odds_min);
    EXPECT_EQ(dst.getConfig().log_odds_max, cfg.log_odds_max);
    EXPECT_EQ(dst.getConfig().prior_prob, cfg.prior_prob);
    EXPECT_EQ(dst.getConfig().evidential_ema_decay, cfg.evidential_ema_decay);

    // Every cell, every field
    const auto a = byIndex(src);
    const auto b = byIndex(dst);
    ASSERT_EQ(a.size(), b.size());
    for (const auto& [key, cell] : a) {
        auto it = b.find(key);
        ASSERT_NE(it, b.end()) << "cell (" << std::get<0>(key) << ", "
                               << std::get<1>(key) << ", " << std::get<2>(key)
                               << ") missing after load";
        std::ostringstream where;
        where << "cell (" << std::get<0>(key) << ", " << std::get<1>(key) << ", "
              << std::get<2>(key) << ")";
        expectCellEqual(cell, it->second, where.str());
    }

    // Map-level aggregates follow from the cells, but not bit-for-bit: they are
    // sums over `cells_`, an unordered_map, so the addition order depends on the
    // bucket layout, which differs between a map built by insertion and the same
    // map rebuilt by load(). Floating-point addition is not associative, so the
    // last bits differ even when every cell is bit-identical (checked above).
    // Integer aggregates are order-independent and must match exactly.
    // Tolerance from the reordering bound for a naive sum of n non-negative
    // terms, |delta| <= (n-1) * eps * sum|x_i|, i.e. (n-1) * eps relative on the
    // mean. A real serialisation defect is orders of magnitude larger: writing
    // the six significant digits this suite was written to catch would move the
    // mean by ~1e-6, which this bound rejects.
    const double n = static_cast<double>(src.getNumCells());
    const double reorder_tol =
        (n - 1.0) * std::numeric_limits<double>::epsilon() * src.getMeanConfidence();
    EXPECT_NEAR(dst.getMeanConfidence(), src.getMeanConfidence(), reorder_tol)
        << std::setprecision(17) << "cells " << n << ", gap "
        << std::abs(dst.getMeanConfidence() - src.getMeanConfidence())
        << ", bound " << reorder_tol;
    EXPECT_NEAR(dst.getMeanUncertainty(), src.getMeanUncertainty(), reorder_tol);
    EXPECT_EQ(dst.getClassDistribution(), src.getClassDistribution());
}

TEST(MapIO, EveryFieldOfAMapOfOpinionsRoundTrips) {
    MapConfig cfg = makeConfig();
    cfg.evidence = "points";
    cfg.fusion = "opinion";
    cfg.view_correlation = 0.4;
    cfg.base_rate = "shape";
    SemanticMap src(cfg), dst(cfg);
    for (SemanticMap* m : {&src, &dst}) m->setFunctionalConfig(makeFunctionalConfig());
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> xy(-1.5, 1.5), ev(0.0, 6.0);
    for (int f = 0; f < 3; ++f) {
        std::vector<SemanticPoint> points(300);
        for (SemanticPoint& p : points) {
            p.position = Vector3d(xy(rng), xy(rng), 0.1 * xy(rng));
            for (int c = 0; c < cfg.num_classes; ++c) p.evidence.push_back(ev(rng));
            p.semantic_class = static_cast<int>(std::max_element(p.evidence.begin(), p.evidence.end()) - p.evidence.begin());
            p.timestamp = 10.0 + f;
        }
        src.integratePoints(points, Vector3d(0, 0, 0.9));
    }
    const std::string path = tmpPath("opinions.yaml");
    ASSERT_TRUE(src.save(path));
    ASSERT_TRUE(dst.load(path));
    const auto a = byIndex(src), b = byIndex(dst);
    ASSERT_EQ(a.size(), b.size());
    int split = 0, measured = 0, shaped = 0;
    for (const auto& entry : a) {
        const auto it = b.find(entry.first);
        ASSERT_TRUE(it != b.end());
        expectCellEqual(entry.second, it->second, "cell of a map of opinions");
        split += entry.second.sources.space > 0.01f;
        measured += entry.second.measured;
        shaped += entry.second.scatter[0] > 0.0;
    }
    EXPECT_GT(std::min({split, measured, shaped}), 0);
}

TEST(MapIO, SaveLoadIsIdempotent) {
    const MapConfig cfg = makeConfig();
    SemanticMap src(cfg);
    buildNonTrivialMap(src, cfg);

    const std::string p1 = tmpPath("idem1.yaml");
    const std::string p2 = tmpPath("idem2.yaml");
    ASSERT_TRUE(src.save(p1, "yaml"));

    SemanticMap mid(cfg);
    ASSERT_TRUE(mid.load(p1));
    ASSERT_TRUE(mid.save(p2, "yaml"));

    SemanticMap back(cfg);
    ASSERT_TRUE(back.load(p2));

    const auto a = byIndex(src);
    const auto b = byIndex(back);
    ASSERT_EQ(a.size(), b.size());
    for (const auto& [key, cell] : a) {
        auto it = b.find(key);
        ASSERT_NE(it, b.end());
        expectCellEqual(cell, it->second, "second generation");
    }
}

// =============================================================================
// 2. Precision
// =============================================================================

TEST(MapIO, LogOddsSurviveAtFullPrecision) {
    const MapConfig cfg = makeConfig();
    SemanticMap src(cfg);
    buildNonTrivialMap(src, cfg);

    const std::string path = tmpPath("precision.yaml");
    ASSERT_TRUE(src.save(path, "yaml"));
    SemanticMap dst(cfg);
    ASSERT_TRUE(dst.load(path));

    const auto a = byIndex(src);
    const auto b = byIndex(dst);
    ASSERT_EQ(a.size(), b.size());

    double worst = 0.0;
    bool saw_a_hard_value = false;
    for (const auto& [key, cell] : a) {
        auto it = b.find(key);
        ASSERT_NE(it, b.end());
        ASSERT_EQ(cell.state.log_odds.size(), it->second.state.log_odds.size());
        for (int i = 0; i < cell.state.log_odds.size(); ++i) {
            const double x = cell.state.log_odds(i);
            const double y = it->second.state.log_odds(i);
            worst = std::max(worst, std::fabs(x - y));
            // A value that six significant digits could not have carried.
            if (x != 0.0 && std::fabs(x) < 1e-3) saw_a_hard_value = true;
        }
    }
    EXPECT_TRUE(saw_a_hard_value)
        << "fixture produced no log-odds small enough to expose truncation";
    EXPECT_LE(worst, 1e-12) << "worst |delta| over all log-odds: " << worst;
    EXPECT_EQ(worst, 0.0) << "the format should be exact, not merely within 1e-12";
}

TEST(MapIO, AdversarialDoublesAreExact) {
    // Values chosen so that anything short of max_digits10 loses them. The
    // reference is the text itself, parsed by the standard library, so the test
    // does not depend on the writer to define what "correct" means.
    const std::vector<std::string> tokens = {
        "0.10000000000000000555", "3.1415926535897931", "-2.7182818284590451",
        "1.2345678901234567e-05", "-9.8765432109876543e+04",
        "2.2250738585072014e-308", "8.4999999999999996"
    };
    ASSERT_EQ(tokens.size(), 7u) << "one token per class";

    MapConfig cfg = makeConfig();
    const std::string path = tmpPath("adversarial.yaml");
    {
        std::ofstream f(path);
        f << "# HESFM Semantic Map\n";
        f << "version: " << SemanticMap::kMapFormatVersion << "\n";
        f << "resolution: 0.2\n";
        f << "origin: [-2, -2, -1]\n";
        f << "size: [4, 4, 2]\n";
        f << "num_classes: 7\n";
        f << "log_odds_bounds: [-8.5, 8.5]\n";
        f << "num_cells: 1\n";
        f << "cells:\n";
        f << "  - pos: [0.1, 0.1, 0.1]\n";
        f << "    observations: 4\n";
        f << "    log_odds: [";
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i) f << ", ";
            f << tokens[i];
        }
        f << "]\n";
        f << "    reach: [1, 0.25, .inf, .nan, 3, 12]\n";
        f << "    normal_valid: 1\n";
        f << "    normal: [0.0, 0.0, -1.0]\n";
        f << "    door_state: 1\n";
        f << "    aff_values: [0.125, 0.875]\n";
        f << "    aff_bits: 37\n";
    }

    SemanticMap m(cfg);
    ASSERT_TRUE(m.load(path));
    ASSERT_EQ(m.getNumCells(), 1u);
    auto cell = m.getCell(Vector3d(0.1, 0.1, 0.1));
    ASSERT_TRUE(cell.has_value());

    ASSERT_EQ(cell->state.log_odds.size(), 7);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const double expected = std::stod(tokens[i]);
        EXPECT_EQ(cell->state.log_odds(static_cast<int>(i)), expected)
            << "token " << tokens[i];
    }
    // Non-finite values and the fields the update path cannot reach.
    EXPECT_TRUE(std::isinf(cell->reachability.distance));
    EXPECT_GT(cell->reachability.distance, 0.0);
    EXPECT_TRUE(std::isnan(cell->reachability.last_evaluated));
    EXPECT_TRUE(cell->reachability.is_reachable);
    EXPECT_EQ(cell->reachability.probability, 0.25);
    EXPECT_EQ(cell->reachability.reachable_count, 3);
    EXPECT_EQ(cell->reachability.evaluation_count, 12);
    EXPECT_TRUE(cell->surface_normal_valid);
    EXPECT_EQ(cell->surface_normal.z(), -1.0);
    EXPECT_EQ(cell->door_state, DoorState::CLOSED);
    ASSERT_EQ(cell->state.affordances.size(), 2u);
    EXPECT_EQ(cell->state.affordances[0], 0.125);
    EXPECT_EQ(cell->state.affordances[1], 0.875);
    EXPECT_EQ(cell->affordances.bits, 37u);

    // And they survive our own writer.
    const std::string path2 = tmpPath("adversarial_rt.yaml");
    ASSERT_TRUE(m.save(path2, "yaml"));
    SemanticMap m2(cfg);
    ASSERT_TRUE(m2.load(path2));
    auto cell2 = m2.getCell(Vector3d(0.1, 0.1, 0.1));
    ASSERT_TRUE(cell2.has_value());
    expectCellEqual(*cell, *cell2, "adversarial re-save");
}

// =============================================================================
// 3. Backward compatibility
// =============================================================================

TEST(MapIO, LegacyFileStillLoads) {
    const std::string path = tmpPath("legacy.yaml");
    writeLegacyFile(path);

    MapConfig cfg = makeConfig();
    SemanticMap m(cfg);
    StderrCapture cap(tmpPath("legacy_stderr.txt"));
    const bool ok = m.load(path);
    const std::string warning = cap.stop();

    ASSERT_TRUE(ok);
    EXPECT_EQ(m.getLoadedFormatVersion(), 1);
    ASSERT_EQ(m.getNumCells(), 2u);

    // What the old format did carry.
    EXPECT_EQ(m.getClass(Vector3d(0.1, 0.1, 0.1)), 3);
    EXPECT_EQ(m.getClass(Vector3d(0.5, 0.3, -0.1)), 1);
    auto c = m.getCell(Vector3d(0.1, 0.1, 0.1));
    ASSERT_TRUE(c.has_value());
    EXPECT_EQ(c->state.observation_count, 7);
    // The legacy reconstruction: a +5.0 bump on the stored argmax, clamped.
    EXPECT_DOUBLE_EQ(c->state.log_odds(3), 5.0);
    for (int i = 0; i < c->state.log_odds.size(); ++i) {
        if (i != 3) {
            EXPECT_DOUBLE_EQ(c->state.log_odds(i), 0.0);
        }
    }

    // What it did not: the fields stay at their struct defaults, as before.
    EXPECT_DOUBLE_EQ(c->vacuity, 1.0);
    EXPECT_DOUBLE_EQ(c->conflict, 0.0);
    EXPECT_DOUBLE_EQ(c->vacuity_acc, 0.0);
    EXPECT_DOUBLE_EQ(c->weight_acc, 0.0);
    EXPECT_DOUBLE_EQ(c->functional.traversable, 0.0);
    EXPECT_DOUBLE_EQ(c->functional.confidence, 0.0);
    EXPECT_EQ(c->nav_cost, -1);
    EXPECT_DOUBLE_EQ(c->state.last_update_time, 0.0);
    EXPECT_EQ(c->door_state, DoorState::UNKNOWN);
    EXPECT_FALSE(c->surface_normal_valid);

    // And the user is told, by name, what could not be restored.
    EXPECT_NE(warning.find("format version 1"), std::string::npos) << warning;
    for (const char* field : {"log_odds", "vacuity", "conflict", "ema", "fa",
                              "nav_cost", "door_state", "normal", "last_update",
                              "reach", "dyn", "aff_bits"}) {
        EXPECT_NE(warning.find(field), std::string::npos)
            << "warning does not name '" << field << "': " << warning;
    }
}

TEST(MapIO, ALegacyFileHoldsNothingForTheBaseRate) {
    const std::string path = tmpPath("legacy_rate.yaml");
    writeLegacyFile(path);
    MapConfig cfg = makeConfig();
    cfg.evidence = "points";
    cfg.fusion = "opinion";
    SemanticMap uniform(cfg);
    ASSERT_TRUE(uniform.load(path));
    for (const char* rate : {"class", "shape"}) {
        cfg.base_rate = rate;
        SemanticMap m(cfg);
        ASSERT_TRUE(m.load(path));
        for (const Vector3d& at : {Vector3d(0.1, 0.1, 0.1), Vector3d(0.5, 0.3, -0.1)}) {
            EXPECT_EQ(m.getCell(at)->nav_cost, -1) << rate;
            EXPECT_EQ(m.getConfidence(at), uniform.getConfidence(at)) << rate;
        }
    }
}

TEST(MapIO, LegacyReaderStillSeesACurrentFile) {
    // A version-2 file keeps `class:`/`confidence:`/`observations:` so an older
    // binary degrades to the version-1 reading instead of loading nothing.
    const MapConfig cfg = makeConfig();
    SemanticMap src(cfg);
    buildNonTrivialMap(src, cfg);
    const std::string path = tmpPath("forward.yaml");
    ASSERT_TRUE(src.save(path, "yaml"));

    std::ifstream in(path);
    std::string line;
    int pos = 0, cls = 0, conf = 0, obs = 0;
    while (std::getline(in, line)) {
        const size_t s = line.find_first_not_of(" \t");
        if (s == std::string::npos) continue;
        line = line.substr(s);
        if (line.rfind("- pos:", 0) == 0) ++pos;
        else if (line.rfind("class:", 0) == 0) ++cls;
        else if (line.rfind("confidence:", 0) == 0) ++conf;
        else if (line.rfind("observations:", 0) == 0) ++obs;
    }
    EXPECT_EQ(static_cast<size_t>(pos), src.getNumCells());
    EXPECT_EQ(cls, pos);
    EXPECT_EQ(conf, pos);
    EXPECT_EQ(obs, pos);
}

TEST(MapIO, UnknownKeysFromAFutureVersionAreReported) {
    const std::string path = tmpPath("future.yaml");
    {
        std::ofstream f(path);
        f << "version: " << SemanticMap::kMapFormatVersion << "\n";
        f << "resolution: 0.2\n";
        f << "origin: [-2, -2, -1]\n";
        f << "size: [4, 4, 2]\n";
        f << "num_classes: 7\n";
        f << "cells:\n";
        f << "  - pos: [0.1, 0.1, 0.1]\n";
        f << "    observations: 3\n";
        f << "    log_odds: [0, 0, 1, 0, 0, 0, 0]\n";
        f << "    some_future_field: 0.5\n";
    }

    MapConfig cfg = makeConfig();
    SemanticMap m(cfg);
    StderrCapture cap(tmpPath("future_stderr.txt"));
    const bool ok = m.load(path);
    const std::string warning = cap.stop();

    EXPECT_TRUE(ok);
    EXPECT_EQ(m.getNumCells(), 1u);
    EXPECT_EQ(m.getClass(Vector3d(0.1, 0.1, 0.1)), 2);
    EXPECT_NE(warning.find("some_future_field"), std::string::npos) << warning;
}

// =============================================================================
// 4. Formats: implemented versus advertised
// =============================================================================

TEST(MapIO, UnimplementedFormatsFailLoudly) {
    const MapConfig cfg = makeConfig();
    SemanticMap m(cfg);
    buildNonTrivialMap(m, cfg);

    // SaveMap.srv advertises all of these; only yaml exists.
    for (const char* fmt : {"pcd", "ply", "bt", "ot", "msgpack", "not_a_format"}) {
        const std::string path = tmpPath(std::string("fmt_") + fmt);
        ::remove(path.c_str());

        StderrCapture cap(tmpPath("fmt_stderr.txt"));
        const bool ok = m.save(path, fmt);
        const std::string err = cap.stop();

        EXPECT_FALSE(ok) << fmt;
        EXPECT_NE(err.find(fmt), std::string::npos)
            << "save() did not name the rejected format: " << err;
        EXPECT_NE(err.find("yaml"), std::string::npos)
            << "save() did not say which format is implemented: " << err;
        std::ifstream probe(path);
        EXPECT_FALSE(probe.good()) << "a rejected format still created " << path;
    }

    // The implemented one still works, and is the default.
    const std::string good = tmpPath("fmt_default.yaml");
    EXPECT_TRUE(m.save(good));
}

TEST(MapIO, MissingOrMalformedFileReturnsFalse) {
    MapConfig cfg = makeConfig();
    SemanticMap m(cfg);

    StderrCapture cap1(tmpPath("missing_stderr.txt"));
    EXPECT_FALSE(m.load(tmpPath("there_is_no_such_file.yaml")));
    cap1.stop();

    const std::string path = tmpPath("malformed.yaml");
    {
        std::ofstream f(path);
        f << "version: " << SemanticMap::kMapFormatVersion << "\n";
        f << "resolution: 0.2\n";
        f << "num_classes: 7\n";
        f << "cells:\n";
        f << "  - pos: [0.1, 0.1, 0.1]\n";
        f << "    observations: not_a_number\n";
    }
    StderrCapture cap2(tmpPath("malformed_stderr.txt"));
    const bool ok = m.load(path);
    const std::string err = cap2.stop();
    EXPECT_FALSE(ok) << "a malformed field must be reported, not thrown";
    EXPECT_NE(err.find("parse error"), std::string::npos) << err;
}

TEST(MapIO, AnUnknownFusionIsRefused) {
    MapConfig cfg;
    cfg.num_classes = 3;
    SemanticMap map(cfg);
    map.updateCell(Vector3d(0.1, 0.1, 0.1), {0.1, 0.8, 0.1}, 1.0);
    const std::string path = ::testing::TempDir() + "hesfm_unknown_fusion.yaml";
    ASSERT_TRUE(map.save(path));
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    std::string content = text.str();
    const size_t at = content.find("fusion:");
    ASSERT_NE(at, std::string::npos);
    content.replace(at, content.find('\n', at) - at, "fusion: average");
    std::ofstream(path) << content;
    SemanticMap loaded(cfg);
    EXPECT_FALSE(loaded.load(path));
    std::remove(path.c_str());
}

TEST(MapIO, CellsOutsideTheMapBoundsAreSkippedAndCounted) {
    const std::string path = tmpPath("out_of_bounds.yaml");
    {
        std::ofstream f(path);
        f << "version: " << SemanticMap::kMapFormatVersion << "\n";
        f << "resolution: 0.2\n";
        f << "origin: [-2, -2, -1]\n";
        f << "size: [4, 4, 2]\n";
        f << "num_classes: 7\n";
        f << "cells:\n";
        f << "  - pos: [0.1, 0.1, 0.1]\n";
        f << "    log_odds: [0, 0, 1, 0, 0, 0, 0]\n";
        f << "    observations: 1\n";
        f << "  - pos: [999.0, 0.1, 0.1]\n";
        f << "    log_odds: [0, 1, 0, 0, 0, 0, 0]\n";
        f << "    observations: 1\n";
    }

    MapConfig cfg = makeConfig();
    SemanticMap m(cfg);
    StderrCapture cap(tmpPath("oob_stderr.txt"));
    const bool ok = m.load(path);
    const std::string err = cap.stop();

    EXPECT_TRUE(ok);
    EXPECT_EQ(m.getNumCells(), 1u);
    EXPECT_NE(err.find("outside the map bounds"), std::string::npos) << err;
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
