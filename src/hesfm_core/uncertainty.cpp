/**
 * @file uncertainty.cpp
 * @brief Implementation of multi-source uncertainty decomposition
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/uncertainty.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <ros/ros.h>

namespace hesfm {

// =============================================================================
// Constructors
// =============================================================================

UncertaintyDecomposer::UncertaintyDecomposer()
    : config_() {}

UncertaintyDecomposer::UncertaintyDecomposer(const UncertaintyConfig& config)
    : config_(config) {}

// =============================================================================
// Semantic Uncertainty
// =============================================================================

double UncertaintyDecomposer::computeSemanticUncertainty(
    const std::vector<double>& evidence,
    int num_classes) const {
    
    if (evidence.empty() || num_classes <= 0) {
        return 1.0;
    }
    
    // Dirichlet parameters: alpha_k = evidence_k + 1
    // Dirichlet strength: S = sum(alpha)
    double S = 0.0;
    for (const double& e : evidence) {
        S += (e + 1.0);
    }
    
    // Uncertainty: U = K / S
    // When S is large (strong evidence), uncertainty is low
    // When S approaches K (uniform prior), uncertainty is high
    double uncertainty = static_cast<double>(num_classes) / S;
    
    return std::clamp(uncertainty, 0.0, 1.0);
}

double UncertaintyDecomposer::computeSemanticUncertaintyFromProbs(
    const std::vector<double>& probabilities) const {
    
    if (probabilities.empty()) {
        return 1.0;
    }
    
    // Compute entropy: H = -sum(p * log(p))
    double entropy = 0.0;
    for (const double& p : probabilities) {
        if (p > EPSILON) {
            entropy -= p * std::log(p);
        }
    }
    
    // Normalize by maximum entropy: H_max = log(K)
    double max_entropy = std::log(static_cast<double>(probabilities.size()));
    
    if (max_entropy < EPSILON) {
        return 0.0;
    }
    
    return std::clamp(entropy / max_entropy, 0.0, 1.0);
}

// =============================================================================
// Spatial Uncertainty
// =============================================================================

double UncertaintyDecomposer::computeSpatialUncertainty(
    const SemanticPoint& point,
    const std::vector<SemanticPoint>& neighbors) const {
    
    if (neighbors.size() < static_cast<size_t>(config_.min_neighbors)) {
        // Not enough neighbors - high uncertainty
        return 1.0;
    }

    // Eq. u_spatial: Gaussian-weighted same-class vote,
    //   u_coh = 1 − Σ_j 1[ĉ_j=ĉ_i] w_j / Σ_j w_j,  w_j = exp(−‖x_j−x_i‖²/2σ_s²)
    const double sigma_s = std::max(config_.coherence_sigma, EPSILON);
    const double inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
    double w_sum = 0.0, w_same = 0.0;
    for (const auto& neighbor : neighbors) {
        double d2 = (neighbor.position - point.position).squaredNorm();
        double w = std::exp(-d2 * inv_2s2);
        w_sum += w;
        if (neighbor.semantic_class == point.semantic_class) {
            w_same += w;
        }
    }
    if (w_sum < EPSILON) return 1.0;

    return std::clamp(1.0 - w_same / w_sum, 0.0, 1.0);
}

// =============================================================================
// Observation Uncertainty
// =============================================================================

double UncertaintyDecomposer::computeGeometricUncertainty(
    double range, double density_ratio, double cos_incidence) const {

    // Eq. u_geo: u = 1 − exp(−r²/2σ_r²) · (ρ/ρ_max) · |cosθ|.
    const double sigma_r = std::max(config_.geo_range_sigma, EPSILON);
    double range_reliability = std::exp(-(range * range) / (2.0 * sigma_r * sigma_r));
    density_ratio = std::clamp(density_ratio, 0.0, 1.0);
    cos_incidence = std::clamp(cos_incidence, 0.0, 1.0);

    double reliability = range_reliability * density_ratio * cos_incidence;
    return std::clamp(1.0 - reliability, 0.0, 1.0);
}

double UncertaintyDecomposer::computeObservationUncertainty(
    const Vector3d& point,
    const Vector3d& sensor_origin,
    double local_density,
    const Vector3d& surface_normal) const {

    double range = (point - sensor_origin).norm();

    // Density ratio ρ/ρ_max (1.0 = no penalty when unknown).
    double density_ratio = 1.0;
    if (local_density >= 0.0) {
        density_ratio = std::min(local_density / std::max(config_.max_density, EPSILON), 1.0);
    }

    // Incidence reliability |cosθ| (1.0 = no penalty when normal unknown).
    double cos_incidence = 1.0;
    if (surface_normal.norm() > 0.1) {
        Vector3d view_dir = (sensor_origin - point).normalized();
        cos_incidence = std::abs(view_dir.dot(surface_normal.normalized()));
    }

    if (config_.use_paper_geometric) {
        // Paper multiplicative reliability form (Eq. u_geo).
        return computeGeometricUncertainty(range, density_ratio, cos_incidence);
    }

    // Legacy additive σ-weighted form.
    const double max_range = std::max(sensor_model_.max_range, EPSILON);
    double u_range = std::clamp(config_.sigma_range * (range / max_range), 0.0, 1.0);
    double u_density = (local_density >= 0.0)
        ? config_.sigma_density * (1.0 - density_ratio) : 0.0;
    double u_angle = (surface_normal.norm() > 0.1)
        ? config_.sigma_angle * (1.0 - cos_incidence) : 0.0;

    return std::clamp(u_range + u_density + u_angle, 0.0, 1.0);
}

// =============================================================================
// Temporal Uncertainty
// =============================================================================

// Internal version — caller must hold mutex_ (or guarantee single-threaded access).
double UncertaintyDecomposer::computeTemporalUncertainty_nolock(
    const Vector3d& position,
    int current_class) {

    temporal_clock_ += 1e-6;

    const size_t hash = spatialHash(position);

    auto it = temporal_history_.find(hash);
    if (it == temporal_history_.end()) {
        temporal_history_.emplace(hash, TemporalHistory(DEFAULT_NUM_CLASSES));
        it = temporal_history_.find(hash);
    }

    TemporalHistory& history = it->second;
    history.last_access_time = temporal_clock_;

    if (current_class >= 0 && current_class < static_cast<int>(history.class_counts.size()))
        history.class_counts[current_class]++;
    history.total_observations++;

    if (config_.evidential_temporal) {
        // Eviction is counted inside each branch rather than before them. Hoisting it
        // would make the counter advance on first observations too, which it does not
        // do today, and so would change eviction timing on the shipped path.
        if (++temporal_access_count_ % 10000 == 0)
            evictStaleHistory();

        // Dirichlet vacuity over the temporal class counts: alpha_c = n_c + 1, so
        // S = N + C and u = C/S with N the cell's observation count.
        //
        // This replaces two hard-coded values that between them covered 97.6 % of
        // points and broke Eq. fused_vacuity's product:
        //   * the constant 0.5 on a first observation, which asserts "half unstable"
        //     where the honest statement is "no temporal evidence"; here N = 1 gives
        //     C/(1+C), near 1 for C = 7, and N = 0 would give exactly 1;
        //   * the exact 0 once every revisit agreed, which asserts certainty from as
        //     few as two samples and annihilates the product; here u decreases with
        //     N and never reaches 0.
        //
        // Like the evidential coherence form this reports ignorance rather than
        // instability. The instability statistic 1 - max_c n_c / N is dissonance; it
        // is what the paper's Eq. u_tem defines, and it belongs in the conflict mass.
        const double C = static_cast<double>(std::max(config_.num_classes, 1));
        return std::clamp(C / (static_cast<double>(history.total_observations) + C),
                          0.0, 1.0);
    }

    if (history.total_observations < 2)
        return 0.5;

    const int max_count = *std::max_element(history.class_counts.begin(),
                                             history.class_counts.end());
    const double consistency = static_cast<double>(max_count) /
                                static_cast<double>(history.total_observations);

    // Evict stale entries every 10k accesses — counter is per-instance, not static
    if (++temporal_access_count_ % 10000 == 0)
        evictStaleHistory();

    return std::clamp(1.0 - consistency, 0.0, 1.0);
}

double UncertaintyDecomposer::computeTemporalUncertainty(
    const Vector3d& position,
    int current_class) {

    std::lock_guard<std::mutex> lock(mutex_);
    return computeTemporalUncertainty_nolock(position, current_class);
}

void UncertaintyDecomposer::evictStaleHistory() {
    // Called with mutex already held.
    const double cutoff = temporal_clock_ - TEMPORAL_HISTORY_MAX_AGE;

    // Phase 1: remove entries older than the sliding window
    auto it = temporal_history_.begin();
    while (it != temporal_history_.end()) {
        if (it->second.last_access_time < cutoff) {
            it = temporal_history_.erase(it);
        } else {
            ++it;
        }
    }

    // Phase 2: if still over capacity, remove oldest entries
    if (temporal_history_.size() > TEMPORAL_HISTORY_MAX_ENTRIES) {
        // Gather (time, hash) pairs and sort by time ascending
        std::vector<std::pair<double, size_t>> entries;
        entries.reserve(temporal_history_.size());
        for (const auto& [h, hist] : temporal_history_) {
            entries.emplace_back(hist.last_access_time, h);
        }
        std::sort(entries.begin(), entries.end());

        size_t to_remove = temporal_history_.size() - TEMPORAL_HISTORY_MAX_ENTRIES;
        for (size_t i = 0; i < to_remove && i < entries.size(); ++i) {
            temporal_history_.erase(entries[i].second);
        }
    }
}

// =============================================================================
// Combined Uncertainty
// =============================================================================

double UncertaintyDecomposer::computeTotalUncertainty(
    double u_sem, double u_spa, double u_obs, double u_temp) const {

    // Weighted mean over the ENABLED sources. With all four enabled and the
    // shipped weights 0.4 + 0.2 + 0.25 + 0.15, w_sum is exactly 1.0 in IEEE-754
    // and division by exactly 1.0 is exact, so the default path is bit-identical
    // to the plain weighted sum this replaced (pinned by
    // UncertaintyTest.Ablation_DefaultAveragingIsBitIdenticalToTheWeightedSum).
    //
    // One deliberate behaviour change for non-default weights: weights that do
    // NOT sum to one are now normalised, where before they silently scaled the
    // result. validateWeights() already treated that as an error state.
    const double w_sem  = config_.use_evidential ? config_.w_semantic    : 0.0;
    const double w_spa  = config_.use_coherence  ? config_.w_spatial     : 0.0;
    const double w_obs  = config_.use_geometric  ? config_.w_observation : 0.0;
    const double w_temp = config_.use_temporal   ? config_.w_temporal    : 0.0;

    const double w_sum = w_sem + w_spa + w_obs + w_temp;
    if (w_sum < EPSILON) {
        // Every source disabled, or every enabled source carries zero weight:
        // no evidence about vacuity at all, so report full ignorance.
        return 1.0;
    }

    const double total = (w_sem * u_sem + w_spa * u_spa +
                          w_obs * u_obs + w_temp * u_temp) / w_sum;

    return std::clamp(total, 0.0, 1.0);
}

double UncertaintyDecomposer::computeFusedVacuityDST(
    double u_evi, double u_coh, double u_geo, double u_tem) const {

    // Four simple support functions over {ĉ, Θ}, all backing the same class.
    // Dempster's rule yields no conflict and an ignorance mass equal to the
    // product of the per-source ignorance masses (Eq. fused_vacuity).
    //
    // A disabled source contributes the multiplicative identity 1.0, which is
    // exactly the vacuous belief function: all mass on Θ, no information. So
    // ablating a source here is not a hack, it is the source saying nothing.
    const double m_evi = config_.use_evidential ? std::clamp(u_evi, 0.0, 1.0) : 1.0;
    const double m_coh = config_.use_coherence  ? std::clamp(u_coh, 0.0, 1.0) : 1.0;
    const double m_geo = config_.use_geometric  ? std::clamp(u_geo, 0.0, 1.0) : 1.0;
    const double m_tem = config_.use_temporal   ? std::clamp(u_tem, 0.0, 1.0) : 1.0;

    return std::clamp(m_evi * m_coh * m_geo * m_tem, 0.0, 1.0);
}

double UncertaintyDecomposer::fuseSources(
    double u_evi, double u_coh, double u_geo, double u_tem) const {
    if (config_.fusion_mode == FusionMode::DST) {
        return computeFusedVacuityDST(u_evi, u_coh, u_geo, u_tem);
    }
    return computeTotalUncertainty(u_evi, u_coh, u_geo, u_tem);
}

UncertaintyDecomposition UncertaintyDecomposer::decompose(
    const SemanticPoint& point,
    const std::vector<SemanticPoint>& neighbors,
    const Vector3d& sensor_origin) {
    
    UncertaintyDecomposition result;
    
    // Use pre-computed semantic uncertainty if available, otherwise compute
    if (point.uncertainty_semantic >= 0.0 && point.uncertainty_semantic <= 1.0) {
        result.semantic = point.uncertainty_semantic;
    } else if (!point.evidence.empty()) {
        result.semantic = computeSemanticUncertainty(point.evidence, 
                                                      static_cast<int>(point.evidence.size()));
    } else {
        result.semantic = 1.0;
    }
    
    // Compute other components
    result.spatial = computeSpatialUncertainty(point, neighbors);
    result.observation = computeObservationUncertainty(point.position, sensor_origin);
    result.temporal = computeTemporalUncertainty(point.position, point.semantic_class);

    // Source fusion (Eq. fused_vacuity, default DST; AVERAGING is the ablation).
    result.fused_vacuity = computeFusedVacuityDST(result.semantic, result.spatial,
                                                  result.observation, result.temporal);
    result.total = fuseSources(result.semantic, result.spatial,
                               result.observation, result.temporal);

    return result;
}

// =============================================================================
// Batch Processing
// =============================================================================

void UncertaintyDecomposer::processPointCloud(
    std::vector<SemanticPoint>& points,
    const Vector3d& sensor_origin) {

    if (points.empty()) return;

    const size_t num_points = points.size();
    const double inv_radius = 1.0 / config_.spatial_radius;

    // ── Phase 0: Build voxel grid for O(N) neighbor queries ──────────────────
    // Voxel side = spatial_radius so all neighbors within radius lie in ±1 voxel.
    auto voxelHash = [](int ix, int iy, int iz) -> size_t {
        size_t h = 0;
        h ^= std::hash<int>()(ix) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(iy) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(iz) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    };

    std::unordered_map<size_t, std::vector<int>> voxel_grid;
    voxel_grid.reserve(num_points);
    for (size_t i = 0; i < num_points; ++i) {
        int ix = static_cast<int>(std::floor(points[i].position.x() * inv_radius));
        int iy = static_cast<int>(std::floor(points[i].position.y() * inv_radius));
        int iz = static_cast<int>(std::floor(points[i].position.z() * inv_radius));
        voxel_grid[voxelHash(ix, iy, iz)].push_back(static_cast<int>(i));
    }

    // ── Phase 1 (parallel): U_sem, U_spa, U_obs — no mutex ──────────────────
    struct PartialResult { double u_sem, u_spa, u_obs; };
    std::vector<PartialResult> partial(num_points);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < num_points; ++i) {
        const SemanticPoint& pt = points[i];

        // Semantic uncertainty (use pre-computed value from segmentation if valid)
        double u_sem;
        if (pt.uncertainty_semantic >= 0.0 && pt.uncertainty_semantic <= 1.0) {
            u_sem = pt.uncertainty_semantic;
        } else if (!pt.evidence.empty()) {
            u_sem = computeSemanticUncertainty(pt.evidence,
                                               static_cast<int>(pt.evidence.size()));
        } else {
            u_sem = 1.0;
        }

        // Spatial uncertainty via voxel grid
        int ix = static_cast<int>(std::floor(pt.position.x() * inv_radius));
        int iy = static_cast<int>(std::floor(pt.position.y() * inv_radius));
        int iz = static_cast<int>(std::floor(pt.position.z() * inv_radius));

        // Collect neighbor indices + squared distances (needed for the
        // Gaussian coherence weighting) — avoid copying full SemanticPoints.
        int neighbor_indices[128];
        double neighbor_d2[128];
        int nb_count = 0;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = voxel_grid.find(voxelHash(ix+dx, iy+dy, iz+dz));
                    if (it == voxel_grid.end()) continue;
                    for (int j : it->second) {
                        if (j == static_cast<int>(i)) continue;
                        double d2 = (pt.position - points[j].position).squaredNorm();
                        if (d2 < config_.spatial_radius * config_.spatial_radius) {
                            if (nb_count < 128) {
                                neighbor_indices[nb_count] = j;
                                neighbor_d2[nb_count] = d2;
                                ++nb_count;
                            }
                        }
                    }
                }
            }
        }

        // Coherence. Two forms; the shipped one is the disagreement ratio.
        const double sigma_s = std::max(config_.coherence_sigma, EPSILON);
        const double inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
        double w_sum = 0.0, w_same = 0.0;
        for (int k = 0; k < nb_count; ++k) {
            const double w = std::exp(-neighbor_d2[k] * inv_2s2);
            w_sum += w;
            if (points[neighbor_indices[k]].semantic_class == pt.semantic_class)
                w_same += w;
        }

        double u_spa;
        if (config_.evidential_coherence) {
            // Dirichlet vacuity over the weighted class votes: treat the Gaussian
            // weight of each agreeing neighbour as evidence, so alpha_c = e_c + 1,
            // S = W + C with W = sum of all neighbour weights, and u = C/S.
            //
            // This is deliberately a different QUANTITY from the branch below. It
            // reports how much neighbourhood evidence exists, not how much of it
            // disagrees -- an ignorance mass, which is what Eq. fused_vacuity's
            // product requires. Disagreement is dissonance and reaches the map
            // through the conflict channel instead.
            //
            // No min_neighbors branch is needed: W -> 0 gives u -> 1 continuously,
            // where the ratio form had to special-case it with a hard 1.0.
            const double C = static_cast<double>(std::max(config_.num_classes, 1));
            u_spa = std::clamp(C / (w_sum + C), 0.0, 1.0);
        } else if (nb_count < config_.min_neighbors) {
            u_spa = 1.0;
        } else {
            u_spa = (w_sum < EPSILON)
                ? 1.0 : std::clamp(1.0 - w_same / w_sum, 0.0, 1.0);
        }

        // Geometric. The shipped call passes neither factor, so Eq. u_geo reduces to
        // its range term; these two flags supply them from the neighbour set that
        // was just collected, at no extra search cost.
        double density = -1.0;                    // -1 keeps the factor at 1.0
        Vector3d normal = Vector3d::Zero();       // zero keeps the factor at 1.0

        if (config_.geo_use_density) {
            // rho is a COUNT inside spatial_radius, which is how
            // config/benchmark_rellis.yaml documents max_density ("points inside
            // spatial_radius at ~10 m for an OS1-64 / VLP scan"). Note this differs
            // from computeLocalDensity(), which divides by the sphere volume and so
            // is ~30x larger; feeding that in would saturate rho/rho_max at 1.0 for
            // 89 % of points and do nothing. Measured median count here is 10.
            density = static_cast<double>(nb_count);
        }

        if (config_.geo_use_incidence && nb_count >= 3) {
            // PCA normal: the eigenvector of the neighbourhood covariance with the
            // smallest eigenvalue. The neighbours are already in hand, so this costs
            // one 3x3 accumulation and one symmetric eigendecomposition per point.
            Vector3d mean = pt.position;
            for (int k = 0; k < nb_count; ++k) mean += points[neighbor_indices[k]].position;
            mean /= static_cast<double>(nb_count + 1);

            Matrix3d cov = Matrix3d::Zero();
            Vector3d d0 = pt.position - mean;
            cov += d0 * d0.transpose();
            for (int k = 0; k < nb_count; ++k) {
                const Vector3d dk = points[neighbor_indices[k]].position - mean;
                cov += dk * dk.transpose();
            }
            cov /= static_cast<double>(nb_count + 1);

            Eigen::SelfAdjointEigenSolver<Matrix3d> es(cov);
            if (es.info() == Eigen::Success) {
                // Reject a degenerate neighbourhood: if the surface is not locally
                // planar the smallest eigenvalue is not separated from the middle
                // one and the "normal" is arbitrary. Leaving normal at zero keeps
                // the incidence factor at 1.0, i.e. claims nothing.
                const Vector3d ev = es.eigenvalues();          // ascending
                if (ev(2) > EPSILON && ev(1) > EPSILON && ev(0) / ev(1) < 0.5)
                    normal = es.eigenvectors().col(0);
                // The sign is irrelevant: Eq. u_geo uses |cos theta|.
            }
        }

        double u_obs = computeObservationUncertainty(pt.position, sensor_origin,
                                                    density, normal);

        partial[i] = {u_sem, u_spa, u_obs};
    }

    // ── Phase 2 (sequential): U_temp + total write-back ──────────────────────
    // Single lock for the whole batch — avoids N per-point lock/unlock cycles.
    double sum_sem = 0, sum_spa = 0, sum_obs = 0, sum_temp = 0, sum_total = 0;

    std::lock_guard<std::mutex> temp_lock(mutex_);
    for (size_t i = 0; i < num_points; ++i) {
        double u_temp = computeTemporalUncertainty_nolock(points[i].position,
                                                           points[i].semantic_class);
        double u_total = fuseSources(partial[i].u_sem, partial[i].u_spa,
                                     partial[i].u_obs, u_temp);

        points[i].uncertainty_semantic    = partial[i].u_sem;
        points[i].uncertainty_spatial     = partial[i].u_spa;
        points[i].uncertainty_observation = partial[i].u_obs;
        points[i].uncertainty_temporal    = u_temp;
        points[i].uncertainty_total       = u_total;

        sum_sem   += partial[i].u_sem;
        sum_spa   += partial[i].u_spa;
        sum_obs   += partial[i].u_obs;
        sum_temp  += u_temp;
        sum_total += u_total;
    }

    // ── Diagnostics (debug only — not on hot path) ───────────────────────────
    static int call_count = 0;
    if (++call_count % 30 == 1) {
        double n = static_cast<double>(num_points);
        ROS_DEBUG("[Uncertainty] n=%zu  sem=%.3f  spa=%.3f  obs=%.3f  temp=%.3f  total=%.3f",
                  num_points,
                  sum_sem/n, sum_spa/n, sum_obs/n, sum_temp/n, sum_total/n);
    }
}

void UncertaintyDecomposer::processPointCloudWithNeighbors(
    std::vector<SemanticPoint>& points,
    const std::vector<std::vector<int>>& neighbor_indices,
    const Vector3d& sensor_origin) {
    
    if (points.empty()) return;
    if (neighbor_indices.size() != points.size()) return;
    
    const size_t num_points = points.size();
    
    // Phase 1 (parallel): sem + spa + obs using indices, no neighbor copies
    struct PartialResult2 { double u_sem, u_spa, u_obs; };
    std::vector<PartialResult2> partial2(num_points);

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < num_points; ++i) {
        const SemanticPoint& pt = points[i];
        const std::vector<int>& nb = neighbor_indices[i];
        const int n_valid = static_cast<int>(num_points);

        // Semantic uncertainty
        double u_sem;
        if (pt.uncertainty_semantic >= 0.0 && pt.uncertainty_semantic <= 1.0) {
            u_sem = pt.uncertainty_semantic;
        } else if (!pt.evidence.empty()) {
            u_sem = computeSemanticUncertainty(pt.evidence,
                                               static_cast<int>(pt.evidence.size()));
        } else {
            u_sem = 1.0;
        }

        // Coherence (Eq. u_spatial): Gaussian-weighted same-class vote.
        const double sigma_s = std::max(config_.coherence_sigma, EPSILON);
        const double inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
        int nb_count = 0;
        double w_sum = 0.0, w_same = 0.0;
        for (int idx : nb) {
            if (idx < 0 || idx >= n_valid || idx == static_cast<int>(i)) continue;
            ++nb_count;
            double d2 = (pt.position - points[idx].position).squaredNorm();
            double w = std::exp(-d2 * inv_2s2);
            w_sum += w;
            if (points[idx].semantic_class == pt.semantic_class) w_same += w;
        }
        double u_spa = (nb_count < config_.min_neighbors || w_sum < EPSILON)
            ? 1.0
            : std::clamp(1.0 - w_same / w_sum, 0.0, 1.0);

        double u_obs = computeObservationUncertainty(pt.position, sensor_origin);
        partial2[i] = {u_sem, u_spa, u_obs};
    }

    // Phase 2 (sequential): temporal + write-back — single lock for whole batch
    std::lock_guard<std::mutex> temp_lock2(mutex_);
    for (size_t i = 0; i < num_points; ++i) {
        double u_temp  = computeTemporalUncertainty_nolock(points[i].position,
                                                            points[i].semantic_class);
        double u_total = fuseSources(partial2[i].u_sem, partial2[i].u_spa,
                                     partial2[i].u_obs, u_temp);
        points[i].uncertainty_semantic    = partial2[i].u_sem;
        points[i].uncertainty_spatial     = partial2[i].u_spa;
        points[i].uncertainty_observation = partial2[i].u_obs;
        points[i].uncertainty_temporal    = u_temp;
        points[i].uncertainty_total       = u_total;
    }
}

// =============================================================================
// History Management
// =============================================================================

void UncertaintyDecomposer::resetTemporalHistory() {
    std::lock_guard<std::mutex> lock(mutex_);
    temporal_history_.clear();
}

void UncertaintyDecomposer::clearTemporalHistoryInRegion(
    const Vector3d& min_pt,
    const Vector3d& max_pt) {

    std::lock_guard<std::mutex> lock(mutex_);

    // Clear all hashes that correspond to positions within the bounding box.
    // We enumerate the spatial grid cells that cover [min_pt, max_pt] and erase
    // matching entries. This is exact for the grid-based hash scheme used by
    // spatialHash() (floor(pos / temporal_resolution)).
    const double res = config_.temporal_resolution;
    const int x_min = static_cast<int>(std::floor(min_pt.x() / res));
    const int x_max = static_cast<int>(std::floor(max_pt.x() / res));
    const int y_min = static_cast<int>(std::floor(min_pt.y() / res));
    const int y_max = static_cast<int>(std::floor(max_pt.y() / res));
    const int z_min = static_cast<int>(std::floor(min_pt.z() / res));
    const int z_max = static_cast<int>(std::floor(max_pt.z() / res));

    for (int ix = x_min; ix <= x_max; ++ix) {
        for (int iy = y_min; iy <= y_max; ++iy) {
            for (int iz = z_min; iz <= z_max; ++iz) {
                size_t hash = 0;
                hash ^= std::hash<int>()(ix) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
                hash ^= std::hash<int>()(iy) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
                hash ^= std::hash<int>()(iz) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
                temporal_history_.erase(hash);
            }
        }
    }
}

size_t UncertaintyDecomposer::getTemporalHistorySize() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return temporal_history_.size();
}

// =============================================================================
// Configuration
// =============================================================================

void UncertaintyDecomposer::setWeights(double w_sem, double w_spa, 
                                        double w_obs, double w_temp) {
    config_.w_semantic = w_sem;
    config_.w_spatial = w_spa;
    config_.w_observation = w_obs;
    config_.w_temporal = w_temp;
    config_.normalizeWeights();
}

// =============================================================================
// Private Methods
// =============================================================================

size_t UncertaintyDecomposer::spatialHash(const Vector3d& position) const {
    // Discretize position to grid
    int x = static_cast<int>(std::floor(position.x() / config_.temporal_resolution));
    int y = static_cast<int>(std::floor(position.y() / config_.temporal_resolution));
    int z = static_cast<int>(std::floor(position.z() / config_.temporal_resolution));
    
    // Combine into hash
    size_t hash = 0;
    hash ^= std::hash<int>()(x) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<int>()(y) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    hash ^= std::hash<int>()(z) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    
    return hash;
}

std::vector<int> UncertaintyDecomposer::findNeighbors(
    const std::vector<SemanticPoint>& points,
    int query_idx,
    double radius) const {

    // Voxel-grid accelerated neighbor search — O(N) build + O(k) per query
    // instead of the original O(N) brute-force per query.
    const double inv_r = 1.0 / radius;
    auto vHash = [](int ix, int iy, int iz) -> size_t {
        size_t h = 0;
        h ^= std::hash<int>()(ix) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(iy) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>()(iz) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    };

    // Build grid (amortised over all queries via static thread-local cache
    // would be better, but for correctness we rebuild here — this function
    // is only used as a fallback; processPointCloud() already has its own
    // voxel grid in Phase 0).
    std::unordered_map<size_t, std::vector<int>> grid;
    grid.reserve(points.size());
    for (size_t i = 0; i < points.size(); ++i) {
        int ix = static_cast<int>(std::floor(points[i].position.x() * inv_r));
        int iy = static_cast<int>(std::floor(points[i].position.y() * inv_r));
        int iz = static_cast<int>(std::floor(points[i].position.z() * inv_r));
        grid[vHash(ix, iy, iz)].push_back(static_cast<int>(i));
    }

    const Vector3d& qp = points[query_idx].position;
    int qx = static_cast<int>(std::floor(qp.x() * inv_r));
    int qy = static_cast<int>(std::floor(qp.y() * inv_r));
    int qz = static_cast<int>(std::floor(qp.z() * inv_r));
    const double radius_sq = radius * radius;

    std::vector<int> neighbors;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                auto it = grid.find(vHash(qx + dx, qy + dy, qz + dz));
                if (it == grid.end()) continue;
                for (int j : it->second) {
                    if (j == query_idx) continue;
                    if ((points[j].position - qp).squaredNorm() < radius_sq) {
                        neighbors.push_back(j);
                    }
                }
            }
        }
    }
    return neighbors;
}

double UncertaintyDecomposer::computeLocalDensity(
    const std::vector<SemanticPoint>& points,
    int query_idx,
    double radius) const {

    auto neighbors = findNeighbors(points, query_idx, radius);

    // Density = number of points / volume of sphere
    double volume = (4.0 / 3.0) * M_PI * radius * radius * radius;

    return static_cast<double>(neighbors.size()) / volume;
}

} // namespace hesfm
