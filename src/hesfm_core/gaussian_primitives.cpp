/**
 * @file gaussian_primitives.cpp
 * @brief Implementation of Gaussian primitive construction
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/gaussian_primitives.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <map>
#include <set>
#include <array>

namespace hesfm {

// =============================================================================
// Constructors
// =============================================================================

GaussianPrimitiveBuilder::GaussianPrimitiveBuilder()
    : config_(), rng_() {
    applySeedFromConfig();
}

GaussianPrimitiveBuilder::GaussianPrimitiveBuilder(const PrimitiveConfig& config)
    : config_(config), rng_() {
    applySeedFromConfig();
}

void GaussianPrimitiveBuilder::applySeedFromConfig() {
    if (config_.random_seed >= 0) {
        rng_.seed(static_cast<std::mt19937::result_type>(
            static_cast<uint64_t>(config_.random_seed)));
    } else {
        rng_.seed(std::random_device{}());
    }
}

// =============================================================================
// Main Building Interface
// =============================================================================

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::buildPrimitives(
    const std::vector<SemanticPoint>& points) {

    const size_t min_pts = static_cast<size_t>(std::max(config_.min_points_per_primitive, 1));
    if (points.size() < min_pts) {
        return {};
    }

    std::vector<GaussianPrimitive> primitives;
    primitives.reserve(static_cast<size_t>(std::max(config_.target_primitives, 1)));

    if (!config_.class_partitioned) {
        // ── Legacy: one spatial K-Means over the whole cloud ─────────────────
        std::vector<int> all(points.size());
        std::iota(all.begin(), all.end(), 0);

        int k = std::min(config_.target_primitives,
                         static_cast<int>(points.size() / min_pts));
        k = std::max(k, 1);

        for (const auto& bucket : clusterSubset(points, all, k)) {
            if (bucket.size() < min_pts) continue;
            for (const auto& part : enforceExtent(points, bucket)) {
                if (part.size() < min_pts) continue;
                emitCluster(points, part, 0, primitives);
            }
        }
        return primitives;
    }

    // ── Class-partitioned K-Means++ (E2-BKI Sec. IV-B) ───────────────────────
    // A single spatial K-Means lets a large ground cluster swallow the small
    // minority-class regions next to it: those points end up as a handful of
    // members inside a grass primitive, are out-voted by the DST fusion, and
    // the class disappears from the map. Clustering inside each predicted
    // class instead guarantees every class that is present in the frame gets
    // primitives of its own. The frame budget target_primitives is shared in
    // proportion to each class's point count, with at least one cluster for
    // every class large enough to form a primitive.
    std::vector<int> all(points.size());
    std::iota(all.begin(), all.end(), 0);
    const std::vector<std::vector<int>> by_class = partitionByClass(points, all);

    // Optional volume share: how many budget_voxel-sized cells each class
    // occupies. Equalises the SPATIAL size of the clusters across classes
    // instead of their point counts.
    std::vector<size_t> volume(by_class.size(), 0);
    size_t volume_total = 0;
    if (config_.budget_voxel > 0.0) {
        const double inv = 1.0 / config_.budget_voxel;
        std::set<std::array<int, 3>> cells;
        for (size_t c = 0; c < by_class.size(); ++c) {
            cells.clear();
            for (int idx : by_class[c]) {
                const Vector3d& q = points[idx].position;
                cells.insert({static_cast<int>(std::floor(q.x() * inv)),
                              static_cast<int>(std::floor(q.y() * inv)),
                              static_cast<int>(std::floor(q.z() * inv))});
            }
            volume[c] = cells.size();
            volume_total += cells.size();
        }
    }

    for (size_t c = 0; c < by_class.size(); ++c) {
        const std::vector<int>& member = by_class[c];
        if (member.size() < min_pts) continue;   // too few points to form one

        const int k_c = classBudget(member.size(), points.size(),
                                    volume[c], volume_total);

        for (const auto& bucket : clusterSubset(points, member, k_c)) {
            if (bucket.size() < min_pts) continue;
            for (const auto& part : enforceExtent(points, bucket)) {
                if (part.size() < min_pts) continue;
                emitCluster(points, part, 0, primitives);
            }
        }
    }

    return primitives;
}

int GaussianPrimitiveBuilder::classBudget(size_t n_class, size_t n_total,
                                          size_t vol_class, size_t vol_total) const {
    const size_t min_pts = static_cast<size_t>(std::max(config_.min_points_per_primitive, 1));

    // Never more clusters than the class has points to fill them with.
    const int k_cap = std::max(1, static_cast<int>(n_class / min_pts));

    double share = 0.0;
    if (config_.budget_voxel > 0.0 && vol_total > 0) {
        share = static_cast<double>(vol_class) / static_cast<double>(vol_total);
    } else if (n_total > 0) {
        share = static_cast<double>(n_class) / static_cast<double>(n_total);
    }

    const int k_share = static_cast<int>(std::lround(config_.target_primitives * share));
    return std::max(1, std::min(k_share, k_cap));
}

std::vector<std::vector<int>> GaussianPrimitiveBuilder::clusterSubset(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    int k) {

    std::vector<std::vector<int>> buckets;
    if (indices.empty()) return buckets;

    k = std::max(1, std::min(k, static_cast<int>(indices.size())));
    if (k == 1) {
        buckets.push_back(indices);
        return buckets;
    }

    std::vector<Vector3d> centroids;
    std::vector<int> assignments = uncertaintyWeightedKMeans(points, indices, k, centroids);

    // Single-pass bucket fill: O(N) instead of O(N*K) scan per cluster
    buckets.assign(k, {});
    for (int c = 0; c < k; ++c) buckets[c].reserve(indices.size() / k + 16);
    for (size_t i = 0; i < assignments.size(); ++i) {
        buckets[assignments[i]].push_back(indices[i]);
    }

    // NOTE: K-Means does not divide points evenly, so a few clusters come out
    // below min_points_per_primitive and the caller skips them, which loses
    // their points. Folding them into the nearest viable cluster instead was
    // measured and is WORSE: those clusters are undersized precisely because
    // they sit apart from everything, and absorbing them stretches the
    // receiving primitive's covariance - and the kernel support is
    // l_j * sigma_i, so the map smears. On RELLIS-3D seq 00004 the merge cost
    // 6.8 mIoU and 11.0 Acc points and inflated the map from 0.49 M to 2.41 M
    // cells. Recovering those points needs a bound on the support in metres
    // (or primitives allowed below min_points_per_primitive), not a merge.
    return buckets;
}

void GaussianPrimitiveBuilder::emitCluster(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    int depth,
    std::vector<GaussianPrimitive>& out) {

    const size_t min_pts = static_cast<size_t>(std::max(config_.min_points_per_primitive, 1));
    if (indices.size() < min_pts) return;

    GaussianPrimitive prim = computePrimitive(points, indices);

    if (prim.conflict < config_.conflict_threshold) {
        out.push_back(std::move(prim));
        return;
    }

    // The cluster straddles a class boundary (delta_j > delta_max, paper
    // Sec. III-D). The legacy behaviour was to DROP it, which is why boundary
    // points - and therefore whole minority classes - never reached the map.
    if (!config_.split_on_conflict) {
        return;                                  // "w/o conflict-driven split"
    }
    if (depth >= std::max(config_.max_split_depth, 0)) {
        // Recursion budget spent: keep the primitive rather than lose its
        // points. It is still better evidence than nothing.
        out.push_back(std::move(prim));
        return;
    }

    std::vector<std::vector<int>> children = partitionByClass(points, indices);
    if (children.size() < 2) {
        // One class is responsible for the conflict (disagreeing confidences,
        // not disagreeing labels), so a class partition separates nothing:
        // fall back to a 2-means split along the principal axis.
        children = splitAlongPrincipalAxis(points, indices);
    }

    const size_t before = out.size();
    for (const auto& child : children) {
        if (child.size() < min_pts) continue;    // drop only children too small
        if (child.size() == indices.size()) {
            // No progress (a single child holds everything) - accept as is.
            out.push_back(std::move(prim));
            return;
        }
        emitCluster(points, child, depth + 1, out);
    }

    if (out.size() == before) {
        // Every child was below min_points_per_primitive. Dropping them all
        // would throw away the whole cluster, which is the defect being
        // fixed, so keep the parent primitive.
        out.push_back(std::move(prim));
    }
}

std::vector<std::vector<int>> GaussianPrimitiveBuilder::partitionByClass(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) const {

    // std::map keeps the buckets ordered by class id, so the output does not
    // depend on hash iteration order (determinism).
    std::map<int, std::vector<int>> by_class;
    for (int idx : indices) {
        by_class[points[idx].semantic_class].push_back(idx);
    }

    std::vector<std::vector<int>> buckets;
    buckets.reserve(by_class.size());
    for (auto& kv : by_class) buckets.push_back(std::move(kv.second));
    return buckets;
}

std::vector<std::vector<int>> GaussianPrimitiveBuilder::splitAlongPrincipalAxis(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) const {

    std::vector<std::vector<int>> halves(2);
    if (indices.size() < 2) {
        halves[0] = indices;
        return halves;
    }

    Vector3d mean = Vector3d::Zero();
    for (int idx : indices) mean += points[idx].position;
    mean /= static_cast<double>(indices.size());

    Matrix3d scatter = Matrix3d::Zero();
    for (int idx : indices) {
        const Vector3d d = points[idx].position - mean;
        scatter += d * d.transpose();
    }
    scatter /= static_cast<double>(indices.size());

    Eigen::SelfAdjointEigenSolver<Matrix3d> solver(scatter);
    // Eigen orders eigenvalues ascending; the last column is the principal axis.
    const Vector3d axis = solver.eigenvectors().col(2);

    std::vector<double> t(indices.size());
    double t_min = std::numeric_limits<double>::max();
    double t_max = -std::numeric_limits<double>::max();
    for (size_t i = 0; i < indices.size(); ++i) {
        t[i] = axis.dot(points[indices[i]].position - mean);
        t_min = std::min(t_min, t[i]);
        t_max = std::max(t_max, t[i]);
    }

    // Deterministic 1-D 2-means seeded at the two extremes of the axis.
    double c0 = t_min, c1 = t_max;
    for (int iter = 0; iter < 16; ++iter) {
        double s0 = 0.0, s1 = 0.0;
        int n0 = 0, n1 = 0;
        for (double v : t) {
            if (std::abs(v - c0) <= std::abs(v - c1)) { s0 += v; ++n0; }
            else                                      { s1 += v; ++n1; }
        }
        const double new_c0 = n0 > 0 ? s0 / n0 : c0;
        const double new_c1 = n1 > 0 ? s1 / n1 : c1;
        const double shift = std::abs(new_c0 - c0) + std::abs(new_c1 - c1);
        c0 = new_c0;
        c1 = new_c1;
        if (shift < 1e-9) break;
    }

    for (size_t i = 0; i < indices.size(); ++i) {
        if (std::abs(t[i] - c0) <= std::abs(t[i] - c1)) halves[0].push_back(indices[i]);
        else                                            halves[1].push_back(indices[i]);
    }
    return halves;
}

double GaussianPrimitiveBuilder::clusterExtent(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) const {

    if (indices.size() < 2) return 0.0;

    Vector3d mean = Vector3d::Zero();
    for (int idx : indices) mean += points[idx].position;
    mean /= static_cast<double>(indices.size());

    Matrix3d scatter = Matrix3d::Zero();
    for (int idx : indices) {
        const Vector3d d = points[idx].position - mean;
        scatter += d * d.transpose();
    }
    scatter /= static_cast<double>(indices.size());

    Eigen::SelfAdjointEigenSolver<Matrix3d> solver(scatter, Eigen::EigenvaluesOnly);
    return std::sqrt(std::max(0.0, solver.eigenvalues()(2)));
}

std::vector<std::vector<int>> GaussianPrimitiveBuilder::enforceExtent(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) const {

    std::vector<std::vector<int>> accepted;
    if (config_.max_extent <= 0.0 || indices.empty()) {
        accepted.push_back(indices);
        return accepted;
    }

    const size_t min_pts = static_cast<size_t>(std::max(config_.min_points_per_primitive, 1));

    // Iterative halving. The queue can at most double in size per level and a
    // cluster is only ever split while it still holds 2 * min_pts points, so
    // the loop terminates; the iteration cap is a belt-and-braces guard.
    std::vector<std::vector<int>> queue{indices};
    const size_t max_iterations = 4 * (indices.size() / min_pts + 2);
    size_t iterations = 0;

    while (!queue.empty() && iterations++ < max_iterations) {
        std::vector<int> current = std::move(queue.back());
        queue.pop_back();

        if (current.size() < 2 * min_pts ||
            clusterExtent(points, current) <= config_.max_extent) {
            accepted.push_back(std::move(current));
            continue;
        }

        auto halves = splitAlongPrincipalAxis(points, current);
        if (halves.size() != 2 || halves[0].size() < min_pts || halves[1].size() < min_pts) {
            accepted.push_back(std::move(current));   // no useful split available
            continue;
        }
        queue.push_back(std::move(halves[0]));
        queue.push_back(std::move(halves[1]));
    }

    // Anything left when the guard fires is accepted as is - never dropped.
    for (auto& leftover : queue) accepted.push_back(std::move(leftover));
    return accepted;
}

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::buildPrimitivesAuto(
    const std::vector<SemanticPoint>& points,
    int min_primitives,
    int max_primitives) {
    
    // Estimate optimal number based on point distribution
    // Use rule of thumb: sqrt(N/2) clusters for N points
    int estimated = static_cast<int>(std::sqrt(points.size() / 2.0));
    int k = std::clamp(estimated, min_primitives, max_primitives);
    
    // Temporarily set target
    int original_target = config_.target_primitives;
    config_.target_primitives = k;
    
    auto primitives = buildPrimitives(points);
    
    config_.target_primitives = original_target;
    
    return primitives;
}

// =============================================================================
// Incremental Updates
// =============================================================================

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::updatePrimitives(
    const std::vector<GaussianPrimitive>& primitives,
    const std::vector<SemanticPoint>& new_points,
    double max_distance) {

    if (primitives.empty()) {
        return buildPrimitives(new_points);
    }
    if (new_points.size() < static_cast<size_t>(config_.min_points_per_primitive)) {
        return {};
    }

    std::vector<std::vector<int>> assigned_indices(primitives.size());
    std::vector<int> unassigned_indices;
    unassigned_indices.reserve(new_points.size());

    const size_t K = primitives.size();
    const double max_dist_sq = max_distance * max_distance;
    const int N = static_cast<int>(new_points.size());

    // ── Centroid voxel grid ───────────────────────────────────────────────────
    // Grid cell = max_distance cube. Each point only checks the 3×3×3 = 27
    // neighbouring cells, giving O(N × candidates_per_cell) instead of O(N×K).
    const double inv_cell = 1.0 / max_distance;

    // Hash: (ix, iy, iz) → list of primitive indices whose centroid falls there
    struct VoxelKey {
        int x, y, z;
        bool operator==(const VoxelKey& o) const {
            return x == o.x && y == o.y && z == o.z;
        }
    };
    struct VoxelHash {
        size_t operator()(const VoxelKey& k) const {
            // FNV-style mix — good distribution for small integer triples
            size_t h = static_cast<size_t>(k.x) * 73856093u;
            h ^= static_cast<size_t>(k.y) * 19349663u;
            h ^= static_cast<size_t>(k.z) * 83492791u;
            return h;
        }
    };

    std::unordered_map<VoxelKey, std::vector<int>, VoxelHash> centroid_grid;
    centroid_grid.reserve(K * 2);
    for (size_t j = 0; j < K; ++j) {
        const Vector3d& c = primitives[j].centroid;
        VoxelKey key{
            static_cast<int>(std::floor(c.x() * inv_cell)),
            static_cast<int>(std::floor(c.y() * inv_cell)),
            static_cast<int>(std::floor(c.z() * inv_cell))
        };
        centroid_grid[key].push_back(static_cast<int>(j));
    }

    // Associate: for each point query the 27-cell neighbourhood
    std::vector<int> point_assignment(N, -1);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        const Vector3d& pos = new_points[i].position;
        const int gx = static_cast<int>(std::floor(pos.x() * inv_cell));
        const int gy = static_cast<int>(std::floor(pos.y() * inv_cell));
        const int gz = static_cast<int>(std::floor(pos.z() * inv_cell));

        double min_dist_sq = max_dist_sq;
        int best_prim = -1;

        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    VoxelKey key{gx+dx, gy+dy, gz+dz};
                    auto it = centroid_grid.find(key);
                    if (it == centroid_grid.end()) continue;
                    for (int j : it->second) {
                        double d2 = (pos - primitives[j].centroid).squaredNorm();
                        if (d2 < min_dist_sq) {
                            min_dist_sq = d2;
                            best_prim   = j;
                        }
                    }
                }
            }
        }
        point_assignment[i] = best_prim;
    }

    // Single-pass bucket fill — no locking needed
    for (int i = 0; i < N; ++i) {
        if (point_assignment[i] >= 0)
            assigned_indices[point_assignment[i]].push_back(i);
        else
            unassigned_indices.push_back(i);
    }

    std::vector<GaussianPrimitive> updated;
    updated.reserve(primitives.size());

    // Recompute matched primitives from the current frame while preserving IDs.
    // A bucket that now straddles a class boundary goes through the same
    // conflict-driven split as buildPrimitives(); the first child inherits the
    // previous primitive's identity.
    for (size_t j = 0; j < primitives.size(); ++j) {
        auto& bucket = assigned_indices[j];
        if (bucket.size() < static_cast<size_t>(config_.min_points_per_primitive)) {
            unassigned_indices.insert(unassigned_indices.end(), bucket.begin(), bucket.end());
            continue;
        }

        const size_t before = updated.size();
        emitCluster(new_points, bucket, 0, updated);
        if (updated.size() == before) {
            // Dropped (split_on_conflict off): the points stay available for
            // re-clustering rather than vanishing from the frame.
            unassigned_indices.insert(unassigned_indices.end(), bucket.begin(), bucket.end());
            continue;
        }
        for (size_t c = before; c < updated.size(); ++c) {
            updated[c].is_dynamic   = primitives[j].is_dynamic;
            updated[c].reachability = primitives[j].reachability;
        }
        updated[before].id = primitives[j].id;
    }

    // Points that do not match an existing primitive still get clustered.
    if (unassigned_indices.size() >= static_cast<size_t>(config_.min_points_per_primitive)) {
        std::vector<SemanticPoint> unassigned_points;
        unassigned_points.reserve(unassigned_indices.size());
        for (int idx : unassigned_indices) {
            unassigned_points.push_back(new_points[idx]);
        }

        auto new_prims = buildPrimitives(unassigned_points);
        updated.insert(updated.end(), new_prims.begin(), new_prims.end());
    }

    return updated;
}

GaussianPrimitive GaussianPrimitiveBuilder::mergePrimitives(
    const GaussianPrimitive& prim1,
    const GaussianPrimitive& prim2) {
    
    GaussianPrimitive merged;
    merged.id = getNextPrimitiveId();
    
    double total_weight = prim1.total_weight + prim2.total_weight;
    
    // Merge centroid
    merged.centroid = (prim1.centroid * prim1.total_weight +
                       prim2.centroid * prim2.total_weight) / total_weight;
    
    // Merge covariance using parallel axis theorem
    Vector3d d1 = prim1.centroid - merged.centroid;
    Vector3d d2 = prim2.centroid - merged.centroid;
    
    double w1 = prim1.total_weight / total_weight;
    double w2 = prim2.total_weight / total_weight;
    
    merged.covariance = w1 * (prim1.covariance + d1 * d1.transpose()) +
                        w2 * (prim2.covariance + d2 * d2.transpose());

    // Recompute fractional anisotropy for the merged ellipsoid (Eq. fa).
    merged.fractional_anisotropy = merged.computeFractionalAnisotropy();

    // Merge semantics via DST
    double conflict;
    merged.class_probabilities = dstFusion(
        prim1.class_probabilities,
        prim2.class_probabilities,
        prim1.uncertainty,
        prim2.uncertainty,
        conflict);
    merged.conflict = conflict;
    
    // Update predicted class
    auto max_it = std::max_element(merged.class_probabilities.begin(),
                                    merged.class_probabilities.end());
    merged.semantic_class = static_cast<int>(
        std::distance(merged.class_probabilities.begin(), max_it));
    
    merged.point_count = prim1.point_count + prim2.point_count;
    merged.total_weight = total_weight;
    merged.uncertainty = (prim1.uncertainty * prim1.point_count +
                          prim2.uncertainty * prim2.point_count) / merged.point_count;
    
    return merged;
}

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::splitPrimitive(
    const GaussianPrimitive& primitive,
    const std::vector<SemanticPoint>& points,
    int num_splits) {
    
    if (points.size() < static_cast<size_t>(num_splits * config_.min_points_per_primitive)) {
        return {primitive};
    }
    
    // Temporarily modify config. The contract of this call is "give me
    // num_splits sub-primitives", so the spatial path is forced: the
    // class-partitioned path would return one primitive per class instead.
    const int original_target = config_.target_primitives;
    const bool original_partitioned = config_.class_partitioned;
    config_.target_primitives = num_splits;
    config_.class_partitioned = false;

    auto split_primitives = buildPrimitives(points);

    config_.target_primitives = original_target;
    config_.class_partitioned = original_partitioned;
    
    if (split_primitives.empty()) {
        return {primitive};
    }
    
    return split_primitives;
}

// =============================================================================
// Dempster-Shafer Fusion
// =============================================================================

std::vector<double> GaussianPrimitiveBuilder::dstFusion(
    const std::vector<double>& belief1,
    const std::vector<double>& belief2,
    double uncertainty1,
    double uncertainty2,
    double& conflict) {
    
    // Handle empty inputs
    if (belief1.empty()) return belief2;
    if (belief2.empty()) return belief1;
    
    size_t n = std::max(belief1.size(), belief2.size());
    std::vector<double> result(n, 0.0);
    
    // Normalize inputs if needed
    auto normalize = [](const std::vector<double>& v) {
        double sum = std::accumulate(v.begin(), v.end(), 0.0);
        std::vector<double> normalized(v.size());
        if (sum > EPSILON) {
            for (size_t i = 0; i < v.size(); ++i) {
                normalized[i] = v[i] / sum;
            }
        }
        return normalized;
    };
    
    std::vector<double> m1 = normalize(belief1);
    std::vector<double> m2 = normalize(belief2);
    
    // Adjust for uncertainty (mass on frame Theta)
    // Higher uncertainty means more mass on "don't know"
    double m1_theta = uncertainty1;
    double m2_theta = uncertainty2;
    
    // Scale down specific beliefs
    for (auto& m : m1) m *= (1.0 - m1_theta);
    for (auto& m : m2) m *= (1.0 - m2_theta);
    
    // Compute conflict: K = sum over disjoint pairs
    conflict = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i != j) {
                double b1 = (i < m1.size()) ? m1[i] : 0.0;
                double b2 = (j < m2.size()) ? m2[j] : 0.0;
                conflict += b1 * b2;
            }
        }
    }
    
    // Normalization factor
    double norm = 1.0 - conflict;
    if (norm < EPSILON) {
        norm = EPSILON;
        conflict = 1.0 - EPSILON;
    }
    
    // Dempster's combination rule
    for (size_t c = 0; c < n; ++c) {
        double b1 = (c < m1.size()) ? m1[c] : 0.0;
        double b2 = (c < m2.size()) ? m2[c] : 0.0;
        
        // Combined mass = (m1(c)*m2(c) + m1(c)*m2(Theta) + m1(Theta)*m2(c)) / (1-K)
        result[c] = (b1 * b2 + b1 * m2_theta + m1_theta * b2) / norm;
    }
    
    // Ensure normalization
    double sum = std::accumulate(result.begin(), result.end(), 0.0);
    if (sum > EPSILON) {
        for (auto& r : result) r /= sum;
    }
    
    return result;
}

std::vector<double> GaussianPrimitiveBuilder::dstFusionMultiple(
    const std::vector<std::vector<double>>& beliefs,
    const std::vector<double>& uncertainties,
    double& total_conflict) {
    
    if (beliefs.empty()) return {};
    if (beliefs.size() == 1) {
        total_conflict = 0.0;
        return beliefs[0];
    }
    
    // Sequential pairwise fusion
    std::vector<double> result = beliefs[0];
    double current_uncertainty = uncertainties.empty() ? 0.5 : uncertainties[0];
    total_conflict = 0.0;
    
    for (size_t i = 1; i < beliefs.size(); ++i) {
        double pairwise_conflict;
        double next_uncertainty = (i < uncertainties.size()) ? uncertainties[i] : 0.5;
        
        result = dstFusion(result, beliefs[i], 
                          current_uncertainty, next_uncertainty,
                          pairwise_conflict);
        
        total_conflict = std::max(total_conflict, pairwise_conflict);
        
        // Update uncertainty for next iteration (average)
        current_uncertainty = (current_uncertainty + next_uncertainty) / 2.0;
    }
    
    return result;
}

// =============================================================================
// Clustering Methods
// =============================================================================

std::vector<Vector3d> GaussianPrimitiveBuilder::kmeansppInit(
    const std::vector<SemanticPoint>& points,
    int k) {

    std::vector<int> all(points.size());
    std::iota(all.begin(), all.end(), 0);
    return kmeansppInit(points, all, k);
}

std::vector<Vector3d> GaussianPrimitiveBuilder::kmeansppInit(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    int k) {

    std::vector<Vector3d> centroids;
    if (indices.empty() || k <= 0) return centroids;
    centroids.reserve(k);

    const size_t n = indices.size();

    // Compute weights (inverse uncertainty)
    std::vector<double> weights(n);
    for (size_t i = 0; i < n; ++i) {
        weights[i] = 1.0 / (points[indices[i]].uncertainty_total + 0.1);
    }

    // First centroid: weighted random selection
    std::discrete_distribution<size_t> init_dist(weights.begin(), weights.end());
    centroids.push_back(points[indices[init_dist(rng_)]].position);

    // Remaining centroids: K-means++ selection. min_dists keeps the weighted
    // distance of every point to its nearest centroid so far; a new centroid
    // can only lower it, so each round looks at the newest centroid alone.
    std::vector<double> min_dists(n, std::numeric_limits<double>::max());
    for (int c = 1; c < k; ++c) {
        const Vector3d centroid = centroids.back();
        for (size_t i = 0; i < n; ++i) {
            const SemanticPoint& pt = points[indices[i]];
            double d = (pt.position - centroid).squaredNorm();
            // Weight by uncertainty
            d *= (1.0 + config_.uncertainty_weight_lambda * pt.uncertainty_total);
            min_dists[i] = std::min(min_dists[i], d);
        }

        std::discrete_distribution<size_t> dist(min_dists.begin(), min_dists.end());
        centroids.push_back(points[indices[dist(rng_)]].position);
    }

    return centroids;
}

std::vector<int> GaussianPrimitiveBuilder::uncertaintyWeightedKMeans(
    const std::vector<SemanticPoint>& points,
    int k,
    std::vector<Vector3d>& centroids) {

    std::vector<int> all(points.size());
    std::iota(all.begin(), all.end(), 0);
    return uncertaintyWeightedKMeans(points, all, k, centroids);
}

std::vector<int> GaussianPrimitiveBuilder::uncertaintyWeightedKMeans(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    int k,
    std::vector<Vector3d>& centroids) {

    const int n = static_cast<int>(indices.size());
    std::vector<int> assignments(indices.size(), 0);
    if (n == 0 || k <= 0) { centroids.clear(); return assignments; }

    // Initialize centroids with K-means++
    centroids = kmeansppInit(points, indices, k);
    k = static_cast<int>(centroids.size());
    if (k == 0) return assignments;

    // Exact shortcut for the assignment (bounds of Hamerly, SDM 2010). A point
    // keeps its centroid without a search while `upper`, a bound of the
    // distance to it, stays below `lower`, a bound of the distance to every
    // other centroid. The bounds follow the motion of the centroids. The
    // margin is far above the rounding of the bounds, and every other point
    // gets the full search, so the assignments are those of the full search.
    constexpr double kMargin = 1e-9;
    std::vector<double> upper(indices.size(), std::numeric_limits<double>::max());
    std::vector<double> lower(indices.size(), 0.0);
    std::vector<double> moved(k, 0.0);  // [m] by the last update step

    // Iterative refinement
    for (int iter = 0; iter < config_.kmeans_max_iter; ++iter) {
        int far_c = 0;  // the centroid that moved most, and the next motion
        for (int c = 1; c < k; ++c) {
            if (moved[c] > moved[far_c]) far_c = c;
        }
        double next_moved = 0.0;
        for (int c = 0; c < k; ++c) {
            if (c != far_c) next_moved = std::max(next_moved, moved[c]);
        }

        // Assignment step — parallelized, read-only on centroids
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const SemanticPoint& pt = points[indices[i]];
            if (iter > 0) {
                const int own = assignments[i];
                upper[i] += moved[own];
                lower[i] -= own == far_c ? next_moved : moved[far_c];
                if (upper[i] * (1.0 + kMargin) + kMargin < lower[i]) continue;
                upper[i] = (pt.position - centroids[own]).norm();
                if (upper[i] * (1.0 + kMargin) + kMargin < lower[i]) continue;
            }
            const double w = 1.0 + config_.uncertainty_weight_lambda
                             * pt.uncertainty_total;
            double min_d = std::numeric_limits<double>::max();
            double second_d = std::numeric_limits<double>::max();
            int best_c = 0;
            for (int c = 0; c < k; ++c) {
                double d = (pt.position - centroids[c]).squaredNorm() * w;
                if (d < min_d) { second_d = min_d; min_d = d; best_c = c; }
                else if (d < second_d) { second_d = d; }
            }
            assignments[i] = best_c;
            upper[i] = std::sqrt(min_d / w);
            lower[i] = std::sqrt(second_d / w);
        }

        // Update step (weighted centroids)
        std::vector<Vector3d> new_centroids(k, Vector3d::Zero());
        std::vector<double> total_weights(k, 0.0);

        for (int i = 0; i < n; ++i) {
            const SemanticPoint& pt = points[indices[i]];
            int c = assignments[i];
            double w = 1.0 / (pt.uncertainty_total + 0.1);

            new_centroids[c] += w * pt.position;
            total_weights[c] += w;
        }

        double max_shift = 0.0;
        for (int c = 0; c < k; ++c) {
            if (total_weights[c] > EPSILON) {
                new_centroids[c] /= total_weights[c];
                moved[c] = (new_centroids[c] - centroids[c]).norm();
                max_shift = std::max(max_shift, moved[c]);
                centroids[c] = new_centroids[c];
            } else {
                // Empty cluster: re-seed from the point furthest from its
                // assigned centroid (highest quantization error).
                double best_d = 0.0;
                int best_i = 0;
                for (int i = 0; i < n; ++i) {
                    double d = (points[indices[i]].position
                                - centroids[assignments[i]]).squaredNorm();
                    if (d > best_d) { best_d = d; best_i = i; }
                }
                moved[c] = (points[indices[best_i]].position - centroids[c]).norm();
                centroids[c] = points[indices[best_i]].position;
                max_shift = std::numeric_limits<double>::max(); // force re-assign
            }
        }

        // Check convergence
        if (max_shift < config_.kmeans_tolerance) {
            break;
        }
    }

    return assignments;
}

// =============================================================================
// Adaptive Merge/Split
// =============================================================================

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::refinePrimitives(
    const std::vector<GaussianPrimitive>& primitives,
    const std::vector<SemanticPoint>& points,
    double merge_distance) {

    if (primitives.size() <= 1) return primitives;

    // --- Phase 1: Merge nearby primitives with same dominant class ----------
    std::vector<bool> merged(primitives.size(), false);
    std::vector<GaussianPrimitive> result;
    result.reserve(primitives.size());

    for (size_t i = 0; i < primitives.size(); ++i) {
        if (merged[i]) continue;

        GaussianPrimitive current = primitives[i];

        // Look for merge candidates
        for (size_t j = i + 1; j < primitives.size(); ++j) {
            if (merged[j]) continue;

            // Same dominant class?
            if (current.semantic_class != primitives[j].semantic_class) continue;

            // Close enough?
            double dist = (current.centroid - primitives[j].centroid).norm();
            if (dist > merge_distance) continue;

            // Both low-conflict?
            if (current.conflict > config_.conflict_threshold ||
                primitives[j].conflict > config_.conflict_threshold) continue;

            current = mergePrimitives(current, primitives[j]);
            merged[j] = true;
        }

        result.push_back(current);
    }

    // --- Phase 2: Split high-conflict primitives ----------------------------
    std::vector<GaussianPrimitive> refined;
    refined.reserve(result.size());

    for (const auto& prim : result) {
        if (prim.conflict > config_.conflict_threshold && prim.point_count >= 2 * config_.min_points_per_primitive) {
            // Gather points near this primitive to use for splitting
            std::vector<SemanticPoint> nearby;
            for (const auto& pt : points) {
                if ((pt.position - prim.centroid).squaredNorm() <
                    prim.covariance.trace() * 9.0) {
                    nearby.push_back(pt);
                }
            }

            if (nearby.size() >= static_cast<size_t>(2 * config_.min_points_per_primitive)) {
                auto splits = splitPrimitive(prim, nearby, 2);
                refined.insert(refined.end(), splits.begin(), splits.end());
            } else {
                refined.push_back(prim);
            }
        } else {
            refined.push_back(prim);
        }
    }

    return refined;
}

// =============================================================================
// Utility Methods
// =============================================================================

double GaussianPrimitiveBuilder::computeMaxTrace(
    const std::vector<GaussianPrimitive>& primitives) const {
    
    double max_trace = 0.0;
    for (const auto& prim : primitives) {
        max_trace = std::max(max_trace, prim.covariance.trace());
    }
    return max_trace;
}

std::vector<GaussianPrimitive> GaussianPrimitiveBuilder::filterByConflict(
    const std::vector<GaussianPrimitive>& primitives,
    double threshold) const {
    
    std::vector<GaussianPrimitive> filtered;
    filtered.reserve(primitives.size());
    
    for (const auto& prim : primitives) {
        if (prim.conflict < threshold) {
            filtered.push_back(prim);
        }
    }
    
    return filtered;
}

void GaussianPrimitiveBuilder::computeStatistics(
    const std::vector<GaussianPrimitive>& primitives,
    double& mean_points,
    double& mean_uncertainty,
    double& mean_conflict) const {
    
    if (primitives.empty()) {
        mean_points = mean_uncertainty = mean_conflict = 0.0;
        return;
    }
    
    double sum_points = 0.0, sum_unc = 0.0, sum_conf = 0.0;
    
    for (const auto& prim : primitives) {
        sum_points += prim.point_count;
        sum_unc += prim.uncertainty;
        sum_conf += prim.conflict;
    }
    
    double n = static_cast<double>(primitives.size());
    mean_points = sum_points / n;
    mean_uncertainty = sum_unc / n;
    mean_conflict = sum_conf / n;
}

// =============================================================================
// Private Methods
// =============================================================================

GaussianPrimitive GaussianPrimitiveBuilder::computePrimitive(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) {
    
    GaussianPrimitive prim;
    prim.id = getNextPrimitiveId();
    prim.point_count = static_cast<int>(indices.size());
    prim.class_probabilities.resize(config_.num_classes, 0.0);
    
    // Compute weights
    auto weights = computePointWeights(points, indices);
    double total_weight = std::accumulate(weights.begin(), weights.end(), 0.0);
    prim.total_weight = total_weight;
    
    // Normalize weights
    for (auto& w : weights) w /= total_weight;
    
    // Weighted centroid
    prim.centroid = computeWeightedCentroid(points, indices, weights);
    
    // Weighted covariance
    prim.covariance = computeWeightedCovariance(points, indices, weights, prim.centroid);
    
    // Fractional anisotropy is a STRUCTURAL descriptor (Eq. fa) and must be
    // computed from the raw scatter, BEFORE numerical regularization: adding
    // εI inflates all eigenvalues toward equality (ε can exceed the true
    // extents, e.g. ε=0.05 m² vs centimetre-scale clusters), which would
    // collapse FA to ~0 everywhere and disable FA gating and corridor
    // steering. Regularization shifts eigenvalues but not eigenvectors, so
    // the principal axes used downstream are unaffected.
    prim.fractional_anisotropy = prim.computeFractionalAnisotropy();

    // Add regularization to prevent singularity
    prim.covariance += config_.regularization * Matrix3d::Identity();

    // DST fusion for semantics
    std::vector<std::vector<double>> all_probs;
    std::vector<double> all_uncertainties;
    all_probs.reserve(indices.size());
    all_uncertainties.reserve(indices.size());
    
    for (int idx : indices) {
        const SemanticPoint& pt = points[idx];
        // Materialize compact (class_id + confidence) → full distribution on demand.
        // Background = (1 - confidence) / (num_classes - 1) for all other classes.
        std::vector<double> probs(config_.num_classes,
            (1.0 - pt.semantic_confidence) / std::max(config_.num_classes - 1, 1));
        if (pt.semantic_class >= 0 && pt.semantic_class < config_.num_classes) {
            probs[pt.semantic_class] = pt.semantic_confidence;
        }
        all_probs.push_back(std::move(probs));
        all_uncertainties.push_back(pt.uncertainty_semantic);
    }
    
    prim.class_probabilities = dstFusionMultiple(all_probs, all_uncertainties, prim.conflict);
    
    // Predicted class
    if (!prim.class_probabilities.empty()) {
        auto max_it = std::max_element(prim.class_probabilities.begin(),
                                        prim.class_probabilities.end());
        prim.semantic_class = static_cast<int>(
            std::distance(prim.class_probabilities.begin(), max_it));
    }
    
    // Average uncertainty
    prim.uncertainty = 0.0;
    for (size_t i = 0; i < indices.size(); ++i) {
        prim.uncertainty += weights[i] * points[indices[i]].uncertainty_total;
    }
    
    return prim;
}

Vector3d GaussianPrimitiveBuilder::computeWeightedCentroid(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    const std::vector<double>& weights) {
    
    Vector3d centroid = Vector3d::Zero();
    
    for (size_t i = 0; i < indices.size(); ++i) {
        centroid += weights[i] * points[indices[i]].position;
    }
    
    return centroid;
}

Matrix3d GaussianPrimitiveBuilder::computeWeightedCovariance(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices,
    const std::vector<double>& weights,
    const Vector3d& centroid) {
    
    Matrix3d covariance = Matrix3d::Zero();
    
    for (size_t i = 0; i < indices.size(); ++i) {
        Vector3d diff = points[indices[i]].position - centroid;
        covariance += weights[i] * diff * diff.transpose();
    }
    
    return covariance;
}

std::vector<double> GaussianPrimitiveBuilder::computePointWeights(
    const std::vector<SemanticPoint>& points,
    const std::vector<int>& indices) {
    
    std::vector<double> weights(indices.size());
    
    for (size_t i = 0; i < indices.size(); ++i) {
        weights[i] = points[indices[i]].getWeight(config_.uncertainty_weight_lambda);
    }
    
    return weights;
}

} // namespace hesfm
