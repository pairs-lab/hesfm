/**
 * @file semantic_map.cpp
 * @brief Implementation of semantic map with log-odds update
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/semantic_map.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace hesfm {

namespace {

/// Open-addressing table from a voxel key to a dense id 0, 1, 2, ... (keys are never 0).
class KeyIndex {
public:
    explicit KeyIndex(size_t expected = 64) { rehash(std::max<size_t>(64, 2 * expected)); }

    /// Id of the key; a new key gets the next id.
    int insert(size_t key) {
        if (2 * (static_cast<size_t>(count_) + 1) > keys_.size()) rehash(2 * keys_.size());
        size_t at = slot(key);
        if (keys_[at] == 0) { keys_[at] = key; ids_[at] = count_++; }
        return ids_[at];
    }
    int size() const { return count_; }

private:
    size_t slot(size_t key) const {
        size_t at = (key * 0x9E3779B97F4A7C15ull) >> shift_;
        while (keys_[at] != 0 && keys_[at] != key) at = (at + 1) & (keys_.size() - 1);
        return at;
    }
    void rehash(size_t wanted) {
        int bits = 6;
        while ((size_t{1} << bits) < wanted) ++bits;
        std::vector<size_t> keys(size_t{1} << bits, 0);
        std::vector<int> ids(keys.size(), 0);
        keys.swap(keys_); ids.swap(ids_); shift_ = 64 - bits;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == 0) continue;
            const size_t at = slot(keys[i]);
            keys_[at] = keys[i]; ids_[at] = ids[i];
        }
    }
    std::vector<size_t> keys_;
    std::vector<int> ids_;
    int shift_ = 58, count_ = 0;
};

/// A misspelt mode would otherwise run a different method without a word.
const MapConfig& checked(const MapConfig& config) {
    const std::string &e = config.evidence, &f = config.fusion;
    if (e != "points" && e != "primitives" && e != "both") {
        throw std::invalid_argument("map.evidence must be points, primitives or both, not '" + e + "'");
    }
    if (f != "opinion" && f != "evidence" && f != "counts" && f != "log_odds") {
        throw std::invalid_argument("map.fusion must be opinion, evidence, counts or log_odds, not '" + f + "'");
    }
    if (f == "evidence" && e != "points") {
        throw std::invalid_argument("map.fusion evidence needs map.evidence points, a primitive has no evidence strength");
    }
    if (config.base_rate != "uniform" && config.base_rate != "class" && config.base_rate != "shape") {
        throw std::invalid_argument("map.base_rate must be uniform, class or shape, not '" + config.base_rate + "'");
    }
    if (config.base_rate != "uniform" && f == "log_odds") {
        throw std::invalid_argument("map.base_rate " + config.base_rate + " needs a cell with a vacuity, not map.fusion log_odds");
    }
    if (!(config.view_correlation >= 0.0 && config.view_correlation <= 1.0)) {
        throw std::invalid_argument("map.view_correlation must lie in [0, 1]");
    }
    if (config.reach_min >= 0.0 && !(config.reach_max > 0.0)) {
        throw std::invalid_argument("map.reach_max must be above 0");
    }
    return config;
}

/// Cells that keep a mean opinion, so that their vacuity comes from the network and not from a prior.
bool averages(const MapConfig& config) {
    return config.fusion == "opinion" || config.fusion == "evidence";
}

}  // namespace

// =============================================================================
// Constructors
// =============================================================================

SemanticMap::SemanticMap()
    : config_(), traversable_classes_(DEFAULT_TRAVERSABLE_CLASSES) {}

SemanticMap::SemanticMap(const MapConfig& config)
    : config_(checked(config)), traversable_classes_(DEFAULT_TRAVERSABLE_CLASSES) {
    // A table that doubles on the way stops the map for a moment, 0.1 s at 1.5 million cells. This one starts
    // with a bucket for every cell of the grid, but takes 32 MB at most.
    int nx, ny, nz;
    config_.getGridSize(nx, ny, nz);
    double cells = std::min(std::max(0.0, static_cast<double>(nx) * ny * nz), 4194304.0);
    if (config_.max_cells > 0) cells = std::min(cells, static_cast<double>(config_.max_cells));
    cells_.reserve(static_cast<size_t>(cells));
    recountLabels();
}

// =============================================================================
// Map Updates
// =============================================================================

void SemanticMap::update(const std::vector<GaussianPrimitive>& primitives,
                          const AdaptiveKernel& kernel) {
    
    if (primitives.empty()) return;
    
    // Compute max trace for length scale normalization
    double max_trace = 0.0;
    for (const auto& prim : primitives) {
        max_trace = std::max(max_trace, prim.covariance.trace());
    }
    
    update(primitives, kernel, max_trace);
}

void SemanticMap::update(const std::vector<GaussianPrimitive>& primitives,
                          const AdaptiveKernel& kernel,
                          double max_trace) {

    if (primitives.empty()) return;

    std::unique_lock<std::shared_mutex> lock(mutex_);

    // Track modified cells for deferred extended-attribute update
    std::unordered_set<size_t> modified_hashes;

    // Direct hash from grid indices (avoids position→index→hash round-trip);
    // SemanticMap::hashFromIndex is the same key, shared with the neighbour
    // lookups of gatherPlaneNeighbours().

    const double two_pi = 2.0 * M_PI;
    const double inv_two_pi = 1.0 / two_pi;
    const double reach_lambda = kernel.getConfig().reachability_lambda;
    const auto& trav_classes = kernel.getConfig().traversable_classes;
    const double lo_min = config_.log_odds_min;
    const double lo_max = config_.log_odds_max;
    const bool opinion = config_.fusion == "opinion";
    const bool sums_belief = opinion || config_.fusion == "counts";
    // Paper Wendland quintic κ_s(r)=(1−r)₊⁴(4r+1) vs legacy Gan trig kernel.
    const bool use_quintic = kernel.getConfig().use_paper_sparse_kernel;

    for (const auto& prim : primitives) {
        // Skip high uncertainty primitives
        if (prim.uncertainty > kernel.getConfig().uncertainty_threshold) {
            continue;
        }

        // ==== PRECOMPUTE per-primitive (ONCE, not per-cell) ====

        // Length scale shared by the bounding box AND the kernel. Under FA
        // gating this is the extent-adaptive trace-based ℓ_j.
        double length_scale = kernel.effectiveLengthScale(
            prim.covariance, max_trace, prim.uncertainty);

        // Inverse of the FA-gated kernel covariance Σ̃, computed
        // ONCE per primitive — the same Σ̃ AdaptiveKernel::compute() would use.
        Matrix3d cov_inv =
            (kernel.kernelCovariance(prim) + 0.001 * Matrix3d::Identity()).inverse();

        // Uncertainty-related weights (constant per primitive). κ_unc already
        // attenuates unreliable primitives, so no separate
        // confidence weight is applied — a (1−u)^β factor here would count the
        // same vacuity twice and diverge from AdaptiveKernel::compute().
        double k_unc = kernel.uncertaintyKernel(prim.uncertainty);
        double k_dyn = prim.is_dynamic ? 0.5 : 1.0;
        double kw = k_unc * k_dyn;  // combined per-primitive multiplier

        bool is_traversable = trav_classes.count(prim.semantic_class) > 0;

        // What the primitive adds to a cell's class evidence: its belief masses or probabilities
        VectorXd told = VectorXd::Zero(config_.num_classes);
        // Precompute log-odds for all classes (avoid 37× probToLogOdds per cell)
        VectorXd log_odds_obs(config_.num_classes);
        for (int c = 0; c < config_.num_classes; ++c) {
            double p = (c < static_cast<int>(prim.class_probabilities.size()))
                       ? prim.class_probabilities[c]
                       : config_.prior_prob;
            log_odds_obs(c) = probToLogOdds(p);
            told(c) = opinion ? (1.0 - prim.uncertainty) * p : p;
        }

        // Get bounding box of influence
        Vector3d min_bound, max_bound;
        kernel.getInfluenceBounds(prim, length_scale, min_bound, max_bound);

        // Clamp to map bounds
        min_bound.x() = std::max(min_bound.x(), config_.origin_x);
        min_bound.y() = std::max(min_bound.y(), config_.origin_y);
        min_bound.z() = std::max(min_bound.z(), config_.origin_z);
        max_bound.x() = std::min(max_bound.x(), config_.origin_x + config_.size_x);
        max_bound.y() = std::min(max_bound.y(), config_.origin_y + config_.size_y);
        max_bound.z() = std::min(max_bound.z(), config_.origin_z + config_.size_z);

        // Grid index ranges
        int ix_min = static_cast<int>(std::floor((min_bound.x() - config_.origin_x) / config_.resolution));
        int iy_min = static_cast<int>(std::floor((min_bound.y() - config_.origin_y) / config_.resolution));
        int iz_min = static_cast<int>(std::floor((min_bound.z() - config_.origin_z) / config_.resolution));
        int ix_max = static_cast<int>(std::floor((max_bound.x() - config_.origin_x) / config_.resolution));
        int iy_max = static_cast<int>(std::floor((max_bound.y() - config_.origin_y) / config_.resolution));
        int iz_max = static_cast<int>(std::floor((max_bound.z() - config_.origin_z) / config_.resolution));

        // ==== CELL LOOP (optimized: inline kernel, no per-cell SVD) ====
        // Kernel is evaluated at the CELL CENTER (origin + (i+0.5)·res), the
        // same point indexToPosition() reports and AdaptiveKernel is fed.
        for (int ix = ix_min; ix <= ix_max; ++ix) {
            double x = config_.origin_x + (ix + 0.5) * config_.resolution;
            double dx = x - prim.centroid.x();
            for (int iy = iy_min; iy <= iy_max; ++iy) {
                double y = config_.origin_y + (iy + 0.5) * config_.resolution;
                double dy = y - prim.centroid.y();
                for (int iz = iz_min; iz <= iz_max; ++iz) {
                    double z = config_.origin_z + (iz + 0.5) * config_.resolution;
                    double dz = z - prim.centroid.z();

                    // Inline Mahalanobis distance (uses precomputed cov_inv)
                    double d_sq = dx * (cov_inv(0,0)*dx + cov_inv(0,1)*dy + cov_inv(0,2)*dz)
                                + dy * (cov_inv(1,0)*dx + cov_inv(1,1)*dy + cov_inv(1,2)*dz)
                                + dz * (cov_inv(2,0)*dx + cov_inv(2,1)*dy + cov_inv(2,2)*dz);
                    double d_M = std::sqrt(std::max(0.0, d_sq));

                    // Compact support: skip cells outside length scale
                    if (d_M >= length_scale) continue;

                    // Inline sparse kernel — Wendland quintic (paper) or the
                    // legacy Gan trigonometric form, matching AdaptiveKernel.
                    double d_norm = d_M / length_scale;
                    double k_geo;
                    if (use_quintic) {
                        double omr = 1.0 - d_norm;
                        k_geo = omr * omr * omr * omr * (4.0 * d_norm + 1.0);
                    } else {
                        k_geo = ((2.0 + std::cos(two_pi * d_norm)) * (1.0 - d_norm) / 3.0
                                 + std::sin(two_pi * d_norm) * inv_two_pi);
                    }
                    if (k_geo < EPSILON) continue;

                    // Reachability kernel
                    double k_reach = is_traversable ? 1.0
                                   : std::exp(-reach_lambda * std::sqrt(dx*dx + dy*dy + dz*dz));

                    // Combined scale
                    double scale = k_geo * k_reach * kw;

                    // Get or create cell (direct hash, single lookup via try_emplace)
                    size_t hash = hashFromIndex(ix, iy, iz);
                    auto [it, inserted] = cells_.try_emplace(hash, config_.num_classes);
                    if (inserted) {
                        it->second.ix = ix;
                        it->second.iy = iy;
                        it->second.iz = iz;
                        it->second.position = config_.indexToPosition(ix, iy, iz);
                    }
                    MapCell& cell = it->second;

                    // On the cell's first touch this update, age what earlier frames told it, so
                    // the reported state is an exponential mean over update() calls rather than
                    // a lifetime mean (evidential_ema_decay 1 keeps the lifetime mean).
                    if (sums_belief) ensureBelief(cell);
                    if (modified_hashes.insert(hash).second) {
                        cell.vacuity_acc  *= config_.evidential_ema_decay;
                        cell.conflict_acc *= config_.evidential_ema_decay;
                        cell.weight_acc   *= config_.evidential_ema_decay;
                        cell.point_conflict *= config_.evidential_ema_decay;
                        cell.frame_conflict *= config_.evidential_ema_decay;
                        if (config_.evidence != "both") {  // else the points of this frame did it already
                            cell.views = config_.evidential_ema_decay * cell.views + 1.0;
                            cell.measured = true;
                        }
                        if (sums_belief) cell.belief *= config_.evidential_ema_decay;
                    }

                    if (sums_belief) {
                        cell.belief.noalias() += scale * told;
                    } else {
                        // Vectorized log-odds update (Eigen vector op)
                        cell.state.log_odds.noalias() += scale * log_odds_obs;
                        cell.state.log_odds = cell.state.log_odds.cwiseMax(lo_min).cwiseMin(lo_max);
                    }

                    cell.state.observation_count++;
                    cell.state.last_update_time = prim.timestamp;
                    cell.state.reachability = std::max(cell.state.reachability, prim.reachability);

                    cell.vacuity_acc  += scale * prim.uncertainty;
                    cell.conflict_acc += scale * prim.conflict;
                    cell.weight_acc   += scale;
                }
            }
        }
    }

    // ==== DEFERRED: extended attributes (single pass, once per cell) ====
    // Evaluated once, not per cell: outdoors, or with the doorway flag off,
    // this is false and the loop below does exactly what it did before the
    // geometry was wired in.
    const bool doorway_active = doorwayReasoningActive();
    for (size_t hash : modified_hashes) {
        auto it = cells_.find(hash);
        if (it == cells_.end()) continue;
        finalizeCell(it->second, doorway_active, /*update_dynamic=*/true);
        markDirty(hash, it->second);
    }
    if (learnsBaseRate()) renewBaseRates();

    total_observations_ += primitives.size();

    enforceMaxCells();
}

void SemanticMap::markDirty(size_t hash, MapCell& cell) {
    if (cell.dirty) return;
    cell.dirty = true;
    dirty_hashes_.push_back(hash);
}

void SemanticMap::enforceMaxCells() {
    // Enforce max_cells limit — prune lowest-confidence cells when exceeded
    if (config_.max_cells > 0 &&
        cells_.size() > static_cast<size_t>(config_.max_cells)) {
        std::vector<double> confidences;
        confidences.reserve(cells_.size());
        for (const auto& [h, c] : cells_) {
            confidences.push_back(confidenceOf(c));
        }
        size_t excess = cells_.size() - config_.max_cells;
        std::nth_element(confidences.begin(),
                         confidences.begin() + static_cast<long>(excess),
                         confidences.end());
        double cutoff = confidences[excess];

        auto it = cells_.begin();
        size_t removed = 0;
        while (it != cells_.end() && removed < excess) {
            if (confidenceOf(it->second) < cutoff) {
                it = cells_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        recountLabels();

        // The list of changed cells forgets the removed ones. Otherwise a cell that comes back would enter it
        // again, and the list would grow without end where nobody reads it.
        dirty_hashes_.clear();
        for (const auto& [h, c] : cells_) {
            if (c.dirty) dirty_hashes_.push_back(h);
        }
    }
}

// =============================================================================
// Functional / doorway derivation
// =============================================================================

size_t SemanticMap::hashFromIndex(int ix, int iy, int iz) {
    // One definition, shared with positionToHash() and MapCell::getHash().
    return voxelKey(ix, iy, iz);
}

bool SemanticMap::doorwayReasoningActive() const {
    // f_supp / f_door and the closed-door cost term are indoor
    // affordances. Outdoors (and with the flag off) nothing below runs, so the
    // outdoor path is exactly what it was before this was wired in.
    if (!functional_cfg_.enable) return false;
    if (!functional_cfg_.enable_doorway_reasoning) return false;
    if (functional_cfg_.environment != Environment::INDOOR) return false;
    // Nothing to fit a plane for if no cell can ever be a candidate.
    if (functional_cfg_.support_classes.empty() &&
        functional_cfg_.door_classes.empty()) return false;
    return functional_cfg_.plane_fit_radius > 0.0 && config_.resolution > 0.0;
}

void SemanticMap::preparePlaneOffsets() {
    const double res = config_.resolution;
    const double radius = functional_cfg_.plane_fit_radius;
    if (res <= 0.0 || radius <= 0.0) return;

    // Rebuild the offset sphere only when its shape changed.
    if (plane_offsets_.empty() || plane_offsets_res_ != res ||
        plane_offsets_radius_ != radius) {
        plane_offsets_.clear();
        plane_offsets_res_ = res;
        plane_offsets_radius_ = radius;
        const int R = static_cast<int>(std::floor(radius / res));
        const double r2 = radius * radius;
        plane_offsets_.reserve(static_cast<size_t>((2 * R + 1) * (2 * R + 1)));
        for (int dx = -R; dx <= R; ++dx) {
            for (int dy = -R; dy <= R; ++dy) {
                for (int dz = -R; dz <= R; ++dz) {
                    const double ex = dx * res, ey = dy * res, ez = dz * res;
                    if (ex * ex + ey * ey + ez * ez > r2) continue;
                    plane_offsets_.push_back({dx, dy, dz});
                }
            }
        }
    }
}

void SemanticMap::gatherPlaneNeighbours(const MapCell& cell, bool door,
                                        std::vector<Vector3d>& patch,
                                        std::vector<Vector3d>& wall) const {
    patch.clear();
    wall.clear();
    if (plane_offsets_.empty()) return;

    patch.reserve(plane_offsets_.size());
    if (door) wall.reserve(plane_offsets_.size());

    for (const auto& off : plane_offsets_) {
        const int nx = cell.ix + off[0];
        const int ny = cell.iy + off[1];
        const int nz = cell.iz + off[2];
        auto it = cells_.find(hashFromIndex(nx, ny, nz));
        if (it == cells_.end()) continue;
        const MapCell& nb = it->second;
        // cells_ is keyed by a hash of the index triple with no collision
        // resolution, so confirm the cell really is the neighbour asked for.
        // A collided cell lies somewhere else entirely and would corrupt the fit.
        if (nb.ix != nx || nb.iy != ny || nb.iz != nz) continue;
        if (!nb.measured) continue;  // the kernel fills a thick layer around a surface
        // The leaf is what carries the label of a door, also where a door counts as an obstacle.
        const int label = nb.state.getPredictedClass();
        if (!door || functional_cfg_.door_classes.count(label) > 0) {
            patch.push_back(nb.position);
        } else if (functional_cfg_.obstacle_classes.count(label) > 0) {
            wall.push_back(nb.position);
        }
    }
}

double SemanticMap::independentViews(const MapCell& cell) const {
    const double rho = config_.view_correlation, n = cell.views;
    return rho >= 1.0 || n <= 1.0 || !averages(config_) ? 1.0 : n / (1.0 + (n - 1.0) * rho);
}

int SemanticMap::shapeOf(const MapCell& cell, Vector3d& normal) {
    const std::array<double, 10>& q = cell.scatter;
    if (q[0] <= 0.0) return kShapes - 1;
    const double n = q[0];
    const Vector3d mean(q[1] / n, q[2] / n, q[3] / n);
    Matrix3d cov;
    cov << q[4], q[5], q[6], q[5], q[7], q[8], q[6], q[8], q[9];
    cov = cov / n - mean * mean.transpose();
    Eigen::SelfAdjointEigenSolver<Matrix3d> es;
    es.computeDirect(cov);
    const Vector3d s = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();  // spread of the points, ascending
    if (s(2) < 1e-4) return kShapes - 1;                           // a single place has no shape
    const double line = s(2) - s(1), plane = s(1) - s(0), volume = s(0);
    const int spread = line >= plane && line >= volume ? 0 : plane >= volume ? 1 : 2;
    double slope;
    if (spread == 0) {
        slope = std::asin(std::min(1.0, std::abs(es.eigenvectors()(2, 2))));  // of the line, which has no single normal
    } else {
        normal = es.eigenvectors().col(0);
        if (normal.z() < 0.0) normal = -normal;
        slope = std::acos(std::min(1.0, normal.z()));                         // of the plane
    }
    return 3 * std::min(5, static_cast<int>(180.0 / M_PI * slope / 15.0)) + spread;
}

int SemanticMap::placeOf(const MapCell& cell, int shape) const {
    const int label = cell.state.getPredictedClass();
    return cell.weight_acc > EPSILON && label >= 0 && label < config_.num_classes ? shape * config_.num_classes + label : -1;
}

void SemanticMap::recountLabels() {
    if (!learnsBaseRate()) return;
    label_cells_.assign(static_cast<size_t>(kShapes * config_.num_classes), 0);
    for (auto& entry : cells_) {
        MapCell& cell = entry.second;
        Vector3d normal;
        cell.place = placeOf(cell, keepsShapes() ? shapeOf(cell, normal) : kShapes - 1);
        cell.counted = showsLabel(cell) ? cell.place : -1;
        if (cell.counted >= 0) ++label_cells_[static_cast<size_t>(cell.counted)];
    }
    renewBaseRates();
}

void SemanticMap::renewBaseRates() {
    // The share of a class among the cells of one shape, drawn towards its share of the whole map with the
    // weight of K cells. The map starts with one cell of every class.
    const size_t K = static_cast<size_t>(config_.num_classes);
    if (label_cells_.size() != kShapes * K) return;
    std::vector<double> share(K, 1.0);
    double cells = static_cast<double>(K);
    for (size_t i = 0; i < label_cells_.size(); ++i) {
        share[i % K] += static_cast<double>(label_cells_[i]);
        cells += static_cast<double>(label_cells_[i]);
    }
    base_rate_.assign(kShapes * K, 0.0);
    base_free_.assign(kShapes, 0.0);
    for (size_t s = 0; s < static_cast<size_t>(kShapes); ++s) {
        double of_shape = 0.0;
        for (size_t c = 0; c < K; ++c) of_shape += static_cast<double>(label_cells_[s * K + c]);
        for (size_t c = 0; c < K; ++c) {
            base_rate_[s * K + c] = (static_cast<double>(label_cells_[s * K + c]) + K * share[c] / cells) / (of_shape + K);
        }
        for (int c : functional_cfg_.traversable_classes) {
            if (c >= 0 && c < config_.num_classes) base_free_[s] += base_rate_[s * K + static_cast<size_t>(c)];
        }
    }
}

double SemanticMap::confidenceOf(const MapCell& cell) const {
    if (!learnsBaseRate() || cell.place < 0) return cell.state.getConfidence();
    const double belief = std::clamp(1.0 - cell.vacuity - cell.conflict, 0.0, 1.0);
    return belief + cell.vacuity * base_rate_[static_cast<size_t>(cell.place)];
}

double SemanticMap::riskOf(const MapCell& cell) const {
    if (!functional_cfg_.enable) return cell.nav_cost < 0 ? 1.0 : cell.nav_cost / 100.0;  // the cost of the class
    const double a = learnsBaseRate() && cell.place >= 0
        ? base_free_[static_cast<size_t>(cell.place / config_.num_classes)] : -1.0;
    return functional_layer_.risk(cell.functional, cell.vacuity, cell.door_state == DoorState::CLOSED, a);
}

int8_t SemanticMap::costOf(const MapCell& cell) const {
    if (!learnsBaseRate() || cell.place < 0 || !functional_cfg_.enable) return cell.nav_cost;
    return static_cast<int8_t>(std::lround(100.0 * riskOf(cell)));
}

MapCell SemanticMap::copyOf(const MapCell& cell) const {
    MapCell copy = cell;
    copy.nav_cost = costOf(cell);
    return copy;
}

double SemanticMap::ignoranceOf(const MapCell& cell) const {
    return averages(config_) ? cell.vacuity_acc : config_.num_classes * config_.dirichlet_prior;
}

void SemanticMap::ensureBelief(MapCell& cell) const {
    const int K = config_.num_classes;
    if (cell.belief.size() == K) return;
    cell.belief = VectorXd::Zero(K);
    if (cell.weight_acc <= EPSILON || cell.state.log_odds.size() != K) return;
    // A cell restored from a file carries log p and its accumulators, and p^c = (g belief^c + ignorance / K) / S
    // with the number g of independent views
    const double ignorance = ignoranceOf(cell), g = independentViews(cell);
    const double S = config_.fusion == "opinion"  ? g * (cell.weight_acc - ignorance) + ignorance
                   : cell.vacuity > 0.0           ? ignorance / cell.vacuity
                                                  : cell.weight_acc;  // without any doubt the strength is lost
    const VectorXd p = cell.state.log_odds.array().exp().matrix();
    cell.belief = ((S * p.array() / p.sum() - ignorance / K) / g).cwiseMax(0.0).matrix();
}

void SemanticMap::integratePoints(const std::vector<SemanticPoint>& points,
                                  const Vector3d& sensor_origin, bool quintic) {
    if (points.empty()) return;
    const int K = config_.num_classes;
    const int stride = K + 3;  // class evidence, vacuity, number of points, conflict inside the points
    const bool shapes = keepsShapes();
    const int wide = stride + 1 + (shapes ? 10 : 0);  // and in a target cell the number of sources inside it and
                                                      // the scatter of the points around it
    const bool counts = config_.fusion == "counts";
    const bool by_evidence = config_.fusion == "evidence";
    const bool spreads = config_.reach_min >= 0.0;
    const double res = config_.resolution;
    const double reach_max = config_.reach_max;
    const double reach_min = std::min(reach_max, std::max(config_.reach_min, 1.5 * res));

    // 1. The points of one cell leave together, from their mean position.
    struct Source {
        Vector3d position = Vector3d::Zero();
        double range = 0.0, reach = 0.0, weight = 1.0;
        int ix = 0, iy = 0, iz = 0, cells = 0;
    };
    std::vector<Source> sources;
    std::vector<double> told;  // stride values per source
    KeyIndex source_of(points.size());
    double stamp = -std::numeric_limits<double>::infinity();
    for (const SemanticPoint& pt : points) {
        int ix, iy, iz;
        if (!config_.positionToIndex(pt.position, ix, iy, iz)) continue;
        const bool full = static_cast<int>(pt.evidence.size()) == K;
        const bool labeled = pt.semantic_class >= 0 && pt.semantic_class < K && std::isfinite(pt.uncertainty_semantic);
        if (!labeled && (!full || config_.one_hot)) continue;  // a point without an opinion
        const size_t i = static_cast<size_t>(source_of.insert(hashFromIndex(ix, iy, iz)));
        if (i == sources.size()) {
            sources.emplace_back();
            sources.back().ix = ix; sources.back().iy = iy; sources.back().iz = iz;
            told.resize(told.size() + static_cast<size_t>(stride), 0.0);
        }
        sources[i].position += pt.position;
        sources[i].range += (pt.position - sensor_origin).norm();
        stamp = std::max(stamp, pt.timestamp);

        // An evidential head gives b^c = e^c / S and u = K / S, with S = K + sum of e. A point has one
        // vote, or S votes when the cell keeps the mean of the evidence.
        double* m = &told[i * static_cast<size_t>(stride)];
        double S = K, u = std::clamp(pt.uncertainty_semantic, 0.0, 1.0);
        if (full) {
            for (double e : pt.evidence) S += std::max(0.0, e);
            u = K / S;
        }
        const double votes = by_evidence ? K / std::max(u, 1e-6) : 1.0;
        if (full && !config_.one_hot) {
            double all = 0.0, most = 0.0;
            for (int c = 0; c < K; ++c) {
                const double b = votes * ((std::max(0.0, pt.evidence[c]) + (counts ? 1.0 : 0.0)) / S);
                m[c] += b;
                all += b;
                most = std::max(most, b);
            }
            m[K + 2] += all - most;
        } else if (!full || S > K) {  // without any evidence there is no label to vote for
            m[pt.semantic_class] += votes * (counts ? 1.0 : 1.0 - u);
        }
        m[K] += votes * u;
        m[K + 1] += 1.0;
    }
    if (sources.empty()) return;

    // 2. Reach follows the range, and a longer reach spreads the same evidence thinner.
    for (size_t i = 0; i < sources.size(); ++i) {
        Source& q = sources[i];
        const double n = told[i * static_cast<size_t>(stride) + static_cast<size_t>(K) + 1];
        q.position /= n;
        q.reach = std::clamp(config_.reach_slope * q.range / n, reach_min, reach_max);
        q.weight = std::pow(reach_min / q.reach, config_.reach_dilution);
        q.cells = static_cast<int>(std::ceil(q.reach / res));
    }

    // 3. Spread. Every target cell belongs to the slab of its ix, and a slab adds its sources in
    // order, so the result does not depend on the number of threads.
    int nx, ny, nz;
    config_.getGridSize(nx, ny, nz);
    struct Slab { KeyIndex index; std::vector<double> sum; std::vector<std::array<int, 3>> cell; };
    constexpr int kSlabs = 32;
    std::vector<Slab> slabs(kSlabs);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < kSlabs; ++s) {
        Slab& slab = slabs[static_cast<size_t>(s)];
        const double* m = nullptr;
        auto add = [&](int ix, int iy, int iz, double k, double dx, double dy, double dz, bool own) {
            const size_t id = static_cast<size_t>(slab.index.insert(hashFromIndex(ix, iy, iz)));
            if (id == slab.cell.size()) {
                slab.cell.push_back({ix, iy, iz});
                slab.sum.resize(slab.sum.size() + static_cast<size_t>(wide), 0.0);
            }
            double* out = &slab.sum[id * static_cast<size_t>(wide)];
            for (int c = 0; c < stride; ++c) out[c] += k * m[c];
            out[stride] += own;
            if (!shapes) return;
            const double n = k * m[K + 1], x = n * dx, y = n * dy, z = n * dz;
            double* q = out + stride + 1;
            q[0] += n; q[1] += x; q[2] += y; q[3] += z;
            q[4] += x * dx; q[5] += x * dy; q[6] += x * dz; q[7] += y * dy; q[8] += y * dz; q[9] += z * dz;
        };
        for (size_t i = 0; i < sources.size(); ++i) {
            const Source& q = sources[i];
            m = &told[i * static_cast<size_t>(stride)];
            if (!spreads) {
                if (q.ix % kSlabs == s) {
                    const Vector3d d = config_.indexToPosition(q.ix, q.iy, q.iz) - q.position;
                    add(q.ix, q.iy, q.iz, 1.0, d.x(), d.y(), d.z(), true);
                }
                continue;
            }
            const double inv = 1.0 / q.reach;
            int first = q.ix - q.cells;
            first += ((s - first) % kSlabs + kSlabs) % kSlabs;
            for (int ix = first; ix <= q.ix + q.cells; ix += kSlabs) {
                if (ix < 0 || ix >= nx) continue;
                const double dx = config_.origin_x + (ix + 0.5) * res - q.position.x();
                for (int iy = std::max(0, q.iy - q.cells); iy <= std::min(ny - 1, q.iy + q.cells); ++iy) {
                    const double dy = config_.origin_y + (iy + 0.5) * res - q.position.y();
                    const double left = q.reach * q.reach - dx * dx - dy * dy;  // of the sphere in this column
                    if (left <= 0.0) continue;
                    const double z = (q.position.z() - config_.origin_z) / res - 0.5, half = std::sqrt(left) / res;
                    const int top = std::min(nz - 1, static_cast<int>(std::floor(z + half)));
                    for (int iz = std::max(0, static_cast<int>(std::ceil(z - half))); iz <= top; ++iz) {
                        const double dz = config_.origin_z + (iz + 0.5) * res - q.position.z();
                        const double r = std::sqrt(dx * dx + dy * dy + dz * dz) * inv;
                        if (r >= 1.0) continue;
                        const double t = 1.0 - r;
                        const double k = q.weight * (quintic
                            ? t * t * t * t * (4.0 * r + 1.0)
                            : (2.0 + std::cos(2.0 * M_PI * r)) * t / 3.0 + std::sin(2.0 * M_PI * r) / (2.0 * M_PI));
                        if (k >= EPSILON) add(ix, iy, iz, k, dx, dy, dz, ix == q.ix && iy == q.iy && iz == q.iz);
                    }
                }
            }
        }
    }

    // 4. One observation per cell and frame. All cells are looked up at once, the new ones join in order.
    std::unique_lock<std::shared_mutex> lock(mutex_);
    std::array<size_t, kSlabs + 1> start{};
    for (size_t s = 0; s < kSlabs; ++s) start[s + 1] = start[s] + slabs[s].cell.size();
    std::vector<std::pair<MapCell*, const double*>> touched(start[kSlabs]);
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t s = 0; s < kSlabs; ++s) {
        for (size_t id = 0; id < slabs[s].cell.size(); ++id) {
            const auto& c = slabs[s].cell[id];
            const auto it = cells_.find(hashFromIndex(c[0], c[1], c[2]));
            touched[start[s] + id] = {it == cells_.end() ? nullptr : &it->second,
                                      &slabs[s].sum[id * static_cast<size_t>(wide)]};
        }
    }
    for (size_t s = 0; s < kSlabs; ++s) {
        for (size_t id = 0; id < slabs[s].cell.size(); ++id) {
            MapCell*& cell = touched[start[s] + id].first;
            if (cell && cell->dirty) continue;
            const auto& c = slabs[s].cell[id];
            const size_t hash = hashFromIndex(c[0], c[1], c[2]);
            if (!cell) {
                cell = &cells_.try_emplace(hash, K).first->second;
                cell->ix = c[0]; cell->iy = c[1]; cell->iz = c[2];
                cell->position = config_.indexToPosition(c[0], c[1], c[2]);
            }
            markDirty(hash, *cell);
        }
    }
    const double keep = config_.evidential_ema_decay;
    const double lo_min = config_.log_odds_min, lo_max = config_.log_odds_max;
    const bool log_odds = config_.fusion == "log_odds";
    const auto fuse = [&](size_t i) {
        MapCell& cell = *touched[i].first;
        const Eigen::Map<const VectorXd> sum(touched[i].second, K);
        const double vacuity = touched[i].second[K], n = touched[i].second[K + 1];
        double all = 0.0, most = 0.0;  // Eigen would add in an order that follows the address of the sums
        for (int c = 0; c < K; ++c) {
            all += sum(c);
            most = std::max(most, sum(c));
        }
        if (log_odds) {
            // The projected probabilities of this frame's opinion, as one clamped log-odds step.
            for (int c = 0; c < K; ++c) {
                double& h = cell.state.log_odds(c);
                h = std::clamp(h + n * probToLogOdds((sum(c) + vacuity / K) / n), lo_min, lo_max);
            }
        } else {
            ensureBelief(cell);
            cell.belief = keep * cell.belief + sum;
            cell.point_conflict = keep * cell.point_conflict + touched[i].second[K + 2];
            cell.frame_conflict = keep * cell.frame_conflict + all - most;
        }
        cell.vacuity_acc = keep * cell.vacuity_acc + vacuity;
        cell.weight_acc = keep * cell.weight_acc + n;
        cell.views = keep * cell.views + 1.0;
        for (size_t j = 0; shapes && j < cell.scatter.size(); ++j) {
            cell.scatter[j] = keep * cell.scatter[j] + touched[i].second[static_cast<size_t>(stride) + 1 + j];
        }
        if (touched[i].second[stride] > 0.0) cell.measured = true;
        cell.state.observation_count++;
        cell.state.last_update_time = stamp;
        settleState(cell, /*update_dynamic=*/true);
    };
    if (doorwayReasoningActive()) {
        // A plane is fitted to the neighbours and their labels, so all labels of the frame come first.
        preparePlaneOffsets();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < touched.size(); ++i) fuse(i);
        #pragma omp parallel for schedule(dynamic, 256)
        for (size_t i = 0; i < touched.size(); ++i) settleCost(*touched[i].first, /*doorway_active=*/true);
    } else {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < touched.size(); ++i) {
            fuse(i);
            settleCost(*touched[i].first, /*doorway_active=*/false);
        }
    }
    if (learnsBaseRate()) renewBaseRates();
    total_observations_ += sources.size();
    enforceMaxCells();
}

void SemanticMap::finalizeCell(MapCell& cell, bool doorway_active, bool update_dynamic) {
    settleState(cell, update_dynamic);
    if (doorway_active) preparePlaneOffsets();
    settleCost(cell, doorway_active);
}

void SemanticMap::settleState(MapCell& cell, bool update_dynamic) {
    const int K = config_.num_classes;
    const bool opinion = config_.fusion != "log_odds" && cell.belief.size() == K && cell.weight_acc > EPSILON;
    const double ignorance = opinion ? ignoranceOf(cell) : 0.0, g = independentViews(cell);
    const double S = opinion ? g * cell.belief.sum() + ignorance : 0.0;
    if (opinion) {
        // The cell holds the opinion b = g belief / S, u = ignorance / S, with sum of b + u = 1 and the number g
        // of independent views. Its projected probability p^c = b^c + u / K is stored as a log, so that
        // p = softmax(log_odds). Every class has the same factor, so g never changes the label.
        cell.state.log_odds = ((g * cell.belief.array() + ignorance / K) / S).cwiseMax(1e-12).log().matrix();
    }
    const int pred_class = cell.state.getPredictedClass();

    if (update_dynamic) {
        cell.dynamic_status.update(pred_class, cell.state.last_update_time);
        cell.state.is_dynamic = cell.dynamic_status.is_dynamic;
    }
    cell.affordances.fromSemanticClass(pred_class);

    if (opinion) {
        // The conflict is the belief in the other classes: max b + conflict + u = 1
        cell.vacuity = std::clamp(ignorance / S, 0.0, 1.0);
        cell.conflict = std::clamp(g * (cell.belief.sum() - cell.belief.maxCoeff()) / S, 0.0, 1.0);
        const double in_points = g * cell.point_conflict / S, in_frames = g * cell.frame_conflict / S;
        cell.sources.point = static_cast<float>(in_points);
        cell.sources.space = static_cast<float>(std::max(0.0, in_frames - in_points));
        cell.sources.time = static_cast<float>(std::max(0.0, cell.conflict - in_frames));
    } else if (cell.weight_acc > EPSILON) {
        // Kernel-weighted means of the primitives' vacuity and conflict
        cell.vacuity = std::clamp(cell.vacuity_acc / cell.weight_acc, 0.0, 1.0);
        cell.conflict = std::clamp(cell.conflict_acc / cell.weight_acc, 0.0, 1.0);
        cell.sources = {0.0f, 0.0f, static_cast<float>(cell.conflict)};
    }

    if (learnsBaseRate()) {
        const int shape = keepsShapes() ? shapeOf(cell, cell.surface_normal) : kShapes - 1;
        cell.surface_normal_valid = cell.surface_normal_valid || hasNormal(shape);
        cell.place = placeOf(cell, shape);
        const int now = showsLabel(cell) ? cell.place : -1;
        if (now != cell.counted) {
            if (cell.counted >= 0) {
                #pragma omp atomic
                label_cells_[static_cast<size_t>(cell.counted)] -= 1;
            }
            if (now >= 0) {
                #pragma omp atomic
                label_cells_[static_cast<size_t>(now)] += 1;
            }
            cell.counted = now;
        }
    }
}

void SemanticMap::settleCost(MapCell& cell, bool doorway_active) {
    const bool opinion = config_.fusion != "log_odds" && cell.belief.size() == config_.num_classes
                         && cell.weight_acc > EPSILON;
    const int pred_class = cell.state.getPredictedClass();
    cell.door_state = DoorState::UNKNOWN;  // of the present label, an earlier door may be a wall by now
    if (functional_cfg_.enable) {
        // Evidential functional layer + costmap (the traversability,
        // obstacle_risk, support_surface, costmap) — derives the cost
        // directly from (p, u, δ) rather than a hand-coded class table.
        // For an opinion, p holds the belief masses instead of the probabilities.
        thread_local std::vector<double> p;  // reused from cell to cell
        p.resize(static_cast<size_t>(cell.state.log_odds.size()));
        Eigen::Map<VectorXd> probs(p.data(), cell.state.log_odds.size());
        if (opinion) {
            const double g = independentViews(cell);
            probs = g * cell.belief / (g * cell.belief.sum() + ignoranceOf(cell));
        } else {
            probs = cell.state.getProbabilities();
        }

        // Local geometry for the support-surface test and the door-state test. Without it
        // (outdoors, flag off, or no plane fit possible) n_z stays at the
        // permissive 1.0 and the door state stays unknown — the behaviour this
        // map had before the reasoner was wired in.
        double n_z = 1.0;
        bool door_closed = false;

        if (doorway_active) {
            const bool is_door =
                functional_cfg_.door_classes.count(pred_class) > 0;
            const bool is_support =
                functional_cfg_.support_classes.count(pred_class) > 0;
            const bool has_normal = keepsShapes() && cell.place >= 0 && hasNormal(cell.place / config_.num_classes);
            if (has_normal) n_z = cell.surface_normal.z();

            if ((is_door && cell.measured) || (is_support && !has_normal)) {
                // A plane needs three points however low the config goes.
                const int min_cells =
                    std::max(3, functional_cfg_.plane_fit_min_cells);
                std::vector<Vector3d> patch, wall_pts;
                gatherPlaneNeighbours(cell, is_door, patch, wall_pts);

                Plane local;
                Vector3d center;
                if (static_cast<int>(patch.size()) >= min_cells &&
                    DoorwayReasoner::fitPlane(patch, local, &center)) {
                    cell.surface_normal = local.normal;
                    cell.surface_normal_valid = true;
                    // Oriented into +z by fitPlane, so this is the |n_z| the
                    // horizontality test 1[n_z > τ_n] expects.
                    n_z = local.normal.z();

                    if (is_door && static_cast<int>(wall_pts.size()) >= min_cells) {
                        Plane wall_plane;
                        if (DoorwayReasoner::fitPlane(wall_pts, wall_plane)) {
                            // the door-state test. Above U_door this returns UNKNOWN,
                            // which is NOT closed and adds no cost.
                            cell.door_state = doorway_reasoner_.estimateDoorState(
                                local, center, wall_plane, cell.vacuity);
                            door_closed = (cell.door_state == DoorState::CLOSED);
                        }
                    }
                }
            }
        }

        if (opinion) {
            cell.functional = functional_layer_.computeFromBelief(p, cell.vacuity, n_z);
            cell.nav_cost = static_cast<int8_t>(std::lround(100.0 * riskOf(cell)));
        } else {
            cell.functional = functional_layer_.compute(p, cell.vacuity,
                                                        cell.conflict, n_z);
            double cost = functional_layer_.evidentialCost(
                cell.functional, cell.vacuity, cell.conflict, door_closed);
            cell.nav_cost = functional_layer_.costToOccupancy(cost);
        }
    } else {
        // Legacy discrete class→cost fallback.
        if (cell.affordances.has(AffordanceType::TRAVERSABLE)) {
            cell.nav_cost = 0;
        } else if (cell.affordances.has(AffordanceType::AVOIDABLE)) {
            cell.nav_cost = 100;
        } else if (traversable_classes_.count(pred_class) > 0) {
            cell.nav_cost = 0;
        } else if (cell.state.getConfidence() > 0.5) {
            cell.nav_cost = 100;
        }
    }
}

size_t SemanticMap::refreshFunctionalState() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const bool doorway_active = doorwayReasoningActive();
    size_t n = 0;
    for (auto& entry : cells_) {
        if (!entry.second.state.isObserved()) continue;
        if (config_.fusion != "log_odds") ensureBelief(entry.second);  // a loaded cell holds log p only
        finalizeCell(entry.second, doorway_active, /*update_dynamic=*/false);
        ++n;
    }
    if (learnsBaseRate()) renewBaseRates();
    return n;
}

void SemanticMap::updateCell(const Vector3d& position,
                              const std::vector<double>& class_probs,
                              double weight) {
    
    if (!config_.isInBounds(position)) return;
    
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    MapCell& cell = getOrCreateCell(position);
    cell.views += 1.0;
    cell.measured = true;

    if (config_.fusion != "log_odds") {
        // A plain distribution carries no vacuity: all of it is belief
        ensureBelief(cell);
        double all = 0.0, most = 0.0;
        for (int c = 0; c < config_.num_classes && c < static_cast<int>(class_probs.size()); ++c) {
            const double b = weight * class_probs[static_cast<size_t>(c)];
            cell.belief(c) += b;
            all += b;
            most = std::max(most, b);
        }
        cell.point_conflict += all - most;
        cell.frame_conflict += all - most;
        cell.weight_acc += weight;
        cell.state.observation_count++;
        finalizeCell(cell, doorwayReasoningActive(), /*update_dynamic=*/false);
        if (learnsBaseRate()) renewBaseRates();
        return;
    }
    
    for (int c = 0; c < config_.num_classes && c < static_cast<int>(class_probs.size()); ++c) {
        double log_odds_obs = probToLogOdds(class_probs[c]);
        cell.state.log_odds(c) += weight * log_odds_obs;
        cell.state.log_odds(c) = clampLogOdds(cell.state.log_odds(c));
    }
    
    cell.state.observation_count++;
}

void SemanticMap::applyTemporalDecay(double decay_rate, double current_time, double max_age) {
    std::unique_lock<std::shared_mutex> lock(mutex_);

    for (auto& [hash, cell] : cells_) {
        double age = current_time - cell.state.last_update_time;

        if (age > max_age && config_.fusion != "log_odds") {
            // An old opinion loses belief to ignorance: b shrinks and u grows by the same mass.
            // Old counts simply fade towards the prior.
            ensureBelief(cell);
            const double lost = decay_rate * cell.belief.sum();
            cell.belief *= 1.0 - decay_rate;
            cell.point_conflict *= 1.0 - decay_rate;
            cell.frame_conflict *= 1.0 - decay_rate;
            if (averages(config_)) cell.vacuity_acc += lost;
            else cell.weight_acc -= lost;
            cell.dynamic_status.decayTransitions(current_time);
            finalizeCell(cell, doorwayReasoningActive(), /*update_dynamic=*/false);
        } else if (age > max_age) {
            // Per-class decay: high-confidence classes decay slower.
            // This preserves well-established semantic labels while
            // allowing uncertain cells to return towards the prior.
            VectorXd probs = cell.state.getProbabilities();
            for (int c = 0; c < cell.state.log_odds.size(); ++c) {
                // Effective decay is reduced proportionally to class probability:
                //   decay_c = decay_rate * (1 - prob_c)
                // So the dominant class (prob ~1) barely decays, while low-
                // probability classes decay at nearly the full rate.
                double class_decay = decay_rate * (1.0 - probs(c));
                cell.state.log_odds(c) *= (1.0 - class_decay);
            }

            // Also decay dynamic status transitions
            cell.dynamic_status.decayTransitions(current_time);

            // Age the evidential accumulators of stale cells so their
            // reported vacuity/conflict relax instead of staying frozen at
            // the values of the last observation epoch.
            cell.vacuity_acc  *= (1.0 - decay_rate);
            cell.conflict_acc *= (1.0 - decay_rate);
            cell.weight_acc   *= (1.0 - decay_rate);
        }
    }
    if (learnsBaseRate()) renewBaseRates();
}

// =============================================================================
// Map Queries
// =============================================================================

std::optional<SemanticState> SemanticMap::query(const Vector3d& position) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    size_t hash = positionToHash(position);
    auto it = cells_.find(hash);
    
    if (it == cells_.end()) {
        return std::nullopt;
    }
    
    return it->second.state;
}

int SemanticMap::getClass(const Vector3d& position) const {
    auto state = query(position);
    if (!state || state->observation_count == 0) {
        return -1;
    }
    return state->getPredictedClass();
}

VectorXd SemanticMap::getProbabilities(const Vector3d& position) const {
    auto state = query(position);
    if (!state) {
        return VectorXd::Constant(config_.num_classes, config_.prior_prob);
    }
    return state->getProbabilities();
}

double SemanticMap::getConfidence(const Vector3d& position) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto it = cells_.find(positionToHash(position));
    return it == cells_.end() ? 0.0 : confidenceOf(it->second);
}

double SemanticMap::getConfidence(const MapCell& cell) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return confidenceOf(cell);
}

double SemanticMap::getRisk(const MapCell& cell) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return riskOf(cell);
}

double SemanticMap::getUncertainty(const Vector3d& position) const {
    return 1.0 - getConfidence(position);
}

bool SemanticMap::isTraversable(const Vector3d& position) const {
    int cls = getClass(position);
    if (cls < 0) return false;
    return traversable_classes_.count(cls) > 0;
}

bool SemanticMap::isObstacle(const Vector3d& position) const {
    auto cell = getCell(position);
    if (!cell) return false;
    if (!cell->state.isObserved()) return false;
    // Representation-independent occupancy test: a confidently classified
    // non-traversable cell blocks visibility/proximity regardless of whether
    // nav_cost holds the legacy binary {0,100} or the continuous evidential
    // cost (which is normalised and rarely reaches exactly 100). This matches
    // the legacy condition under which nav_cost was set to 100.
    int pred_class = cell->state.getPredictedClass();
    return getConfidence(*cell) > 0.5 &&
           traversable_classes_.count(pred_class) == 0;
}

std::optional<MapCell> SemanticMap::getCell(const Vector3d& position) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    size_t hash = positionToHash(position);
    auto it = cells_.find(hash);
    
    if (it == cells_.end()) {
        return std::nullopt;
    }
    
    return copyOf(it->second);
}

std::vector<MapCell> SemanticMap::getOccupiedCells() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    std::vector<MapCell> result;
    result.reserve(cells_.size());
    
    for (const auto& [hash, cell] : cells_) {
        if (cell.state.observation_count > 0) {
            result.push_back(copyOf(cell));
        }
    }
    
    return result;
}

SemanticMap::CellView SemanticMap::viewOf(const MapCell& cell) const {
    CellView v;
    v.x = static_cast<float>(cell.position.x());
    v.y = static_cast<float>(cell.position.y());
    v.z = static_cast<float>(cell.position.z());
    v.pred_class = static_cast<int8_t>(cell.state.getPredictedClass());
    v.confidence = static_cast<float>(confidenceOf(cell));
    v.vacuity    = static_cast<float>(cell.vacuity);
    v.conflict   = static_cast<float>(cell.conflict);
    v.sources    = cell.sources;
    v.trav       = static_cast<float>(cell.functional.traversable);
    v.obs        = static_cast<float>(cell.functional.obstacle);
    v.nav_cost   = costOf(cell);
    v.shape      = static_cast<int8_t>(keepsShapes() && cell.place >= 0 ? cell.place / config_.num_classes : -1);
    v.measured   = cell.measured;
    v.weight     = static_cast<float>(cell.weight_acc);
    return v;
}

std::vector<SemanticMap::CellView> SemanticMap::getCellViews() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    std::vector<CellView> result;
    result.reserve(cells_.size());
    for (const auto& [hash, cell] : cells_) {
        if (cell.state.observation_count > 0 && cell.weight_acc >= config_.occupied_weight) {
            result.push_back(viewOf(cell));
        }
    }
    return result;
}

std::vector<SemanticMap::CellView> SemanticMap::popDirtyViews() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    std::vector<CellView> result;
    result.reserve(dirty_hashes_.size());
    for (size_t hash : dirty_hashes_) {
        const auto it = cells_.find(hash);
        if (it == cells_.end()) continue;
        it->second.dirty = false;
        if (it->second.weight_acc >= config_.occupied_weight) result.push_back(viewOf(it->second));
    }
    dirty_hashes_.clear();
    return result;
}

std::vector<MapCell> SemanticMap::getCellsInBBox(
    const Vector3d& min_pt,
    const Vector3d& max_pt) const {
    
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    std::vector<MapCell> result;
    
    for (const auto& [hash, cell] : cells_) {
        const Vector3d& pos = cell.position;
        if (pos.x() >= min_pt.x() && pos.x() <= max_pt.x() &&
            pos.y() >= min_pt.y() && pos.y() <= max_pt.y() &&
            pos.z() >= min_pt.z() && pos.z() <= max_pt.z()) {
            result.push_back(copyOf(cell));
        }
    }
    
    return result;
}

std::vector<MapCell> SemanticMap::getCellsByClass(int semantic_class,
                                                   double min_confidence) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    std::vector<MapCell> result;
    
    for (const auto& [hash, cell] : cells_) {
        if (cell.state.getPredictedClass() == semantic_class &&
            confidenceOf(cell) >= min_confidence) {
            result.push_back(copyOf(cell));
        }
    }
    
    return result;
}

// =============================================================================
// Navigation Interface
// =============================================================================

std::vector<int8_t> SemanticMap::generateCostmap(
    double height_min,
    double height_max,
    int& width,
    int& height) const {
    
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    width = static_cast<int>(std::ceil(config_.size_x / config_.resolution));
    height = static_cast<int>(std::ceil(config_.size_y / config_.resolution));
    
    std::vector<int8_t> costmap(width * height, -1);  // Unknown
    
    for (const auto& [hash, cell] : cells_) {
        // Check height range
        if (cell.position.z() < height_min || cell.position.z() > height_max ||
            cell.weight_acc < config_.occupied_weight) {
            continue;
        }
        
        // Convert to grid coordinates
        int gx = static_cast<int>((cell.position.x() - config_.origin_x) / config_.resolution);
        int gy = static_cast<int>((cell.position.y() - config_.origin_y) / config_.resolution);
        
        if (gx < 0 || gx >= width || gy < 0 || gy >= height) continue;
        
        int idx = gy * width + gx;

        if (functional_cfg_.enable) {
            // Evidential costmap: project the per-cell continuous
            // cost set during update(), taking the most conservative (highest)
            // cost over the height column.
            int8_t c = costOf(cell);
            if (c < 0) continue;  // not yet costed → leave unknown
            if (costmap[idx] == -1 || c > costmap[idx]) costmap[idx] = c;
            continue;
        }

        // Legacy binary class-based cost.
        int pred_class = cell.state.getPredictedClass();
        double confidence = confidenceOf(cell);

        if (confidence < 0.3) {
            // Low confidence - keep as unknown unless already set
            if (costmap[idx] == -1) {
                costmap[idx] = -1;
            }
        } else if (traversable_classes_.count(pred_class) > 0) {
            // Traversable - free
            costmap[idx] = 0;
        } else {
            // Obstacle
            costmap[idx] = 100;
        }
    }
    
    return costmap;
}

std::vector<int8_t> SemanticMap::generateCostmap(
    const NavigationConfig& nav_config,
    int& width,
    int& height) const {
    
    return generateCostmap(nav_config.costmap_height_min,
                           nav_config.costmap_height_max,
                           width, height);
}

int8_t SemanticMap::getNavigationCost(const Vector3d& position) const {
    auto cell = getCell(position);
    if (!cell) return -1;
    return cell->nav_cost;
}

std::optional<Vector3d> SemanticMap::findNearestTraversable(
    const Vector3d& position,
    double max_distance) const {
    
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    double best_dist = std::numeric_limits<double>::max();
    std::optional<Vector3d> best_pos;
    
    for (const auto& [hash, cell] : cells_) {
        if (!cell.isTraversable(traversable_classes_)) continue;
        
        double dist = (cell.position - position).norm();
        if (dist < best_dist && dist < max_distance) {
            best_dist = dist;
            best_pos = cell.position;
        }
    }
    
    return best_pos;
}

// =============================================================================
// Map Management
// =============================================================================

void SemanticMap::reset() {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    cells_.clear();
    total_observations_ = 0;
    recountLabels();
}

void SemanticMap::resetRegion(const Vector3d& min_pt, const Vector3d& max_pt) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    auto it = cells_.begin();
    while (it != cells_.end()) {
        const Vector3d& pos = it->second.position;
        if (pos.x() >= min_pt.x() && pos.x() <= max_pt.x() &&
            pos.y() >= min_pt.y() && pos.y() <= max_pt.y() &&
            pos.z() >= min_pt.z() && pos.z() <= max_pt.z()) {
            it = cells_.erase(it);
        } else {
            ++it;
        }
    }
    recountLabels();
}

size_t SemanticMap::pruneByConfidence(double min_confidence) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    size_t count = 0;
    auto it = cells_.begin();
    while (it != cells_.end()) {
        if (confidenceOf(it->second) < min_confidence) {
            it = cells_.erase(it);
            count++;
        } else {
            ++it;
        }
    }
    recountLabels();
    
    return count;
}

size_t SemanticMap::pruneByObservationCount(int min_observations) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    
    size_t count = 0;
    auto it = cells_.begin();
    while (it != cells_.end()) {
        if (it->second.state.observation_count < min_observations) {
            it = cells_.erase(it);
            count++;
        } else {
            ++it;
        }
    }
    recountLabels();
    
    return count;
}

// =============================================================================
// Map I/O
// =============================================================================
//
// On-disk format (YAML-compatible, parsed by hand so the core keeps no
// yaml-cpp dependency on this path).
//
//   version 1  (a file with no `version:` key — everything written before
//              2026-09) stored only pos/class/confidence/observations, so a
//              reload rebuilt the argmax with a +5.0 log-odds bump and lost the
//              log-odds vector, the evidential state (vacuity, conflict, the
//              EMA accumulators), the functional attributes, nav_cost, the
//              surface normal, the door state, last_update_time, reachability
//              and the dynamic-object bookkeeping. load() still reads such a
//              file, defaults those fields exactly as it used to, and warns
//              naming every field it could not restore.
//
//   version 2  round-trips every field of MapCell and SemanticState. Doubles
//              are written with max_digits10 (17) significant digits, which is
//              exact for IEEE-754 binary64, and ±inf / nan are written in
//              YAML's canonical .inf / -.inf / .nan spelling. `class:` and
//              `confidence:` are still emitted, marked derived, so the file
//              stays readable and an older binary degrades to the version-1
//              reading of a version-2 file instead of failing.
//
// Only the yaml format is implemented. SaveMap.srv also advertises
// pcd/ply/bt/ot/msgpack; save() rejects those with an explicit message rather
// than returning false after writing nothing.

namespace {

/// Canonical text for a double that survives a round-trip through parseMapDouble.
std::string fmtMapDouble(double v) {
    if (std::isnan(v)) return ".nan";
    if (std::isinf(v)) return v > 0.0 ? ".inf" : "-.inf";
    std::ostringstream os;
    os << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
    return os.str();
}

std::string trimMapToken(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

/// Inverse of fmtMapDouble. Throws std::invalid_argument on garbage, which
/// load() catches and reports.
double parseMapDouble(const std::string& token) {
    const std::string s = trimMapToken(token);
    if (s == ".inf" || s == "+.inf" || s == ".Inf" || s == ".INF" ||
        s == "inf" || s == "+inf" || s == "Infinity")
        return std::numeric_limits<double>::infinity();
    if (s == "-.inf" || s == "-.Inf" || s == "-.INF" || s == "-inf" || s == "-Infinity")
        return -std::numeric_limits<double>::infinity();
    if (s == ".nan" || s == ".NaN" || s == ".NAN" || s == "nan")
        return std::numeric_limits<double>::quiet_NaN();
    return std::stod(s);
}

/// Text after the first ':' of "key: value".
std::string mapValueOf(const std::string& line) {
    size_t colon = line.find(':');
    if (colon == std::string::npos) return std::string();
    return trimMapToken(line.substr(colon + 1));
}

/// Comma-separated tokens of a flow sequence "[a, b, c]" anywhere in the line.
std::vector<std::string> parseMapList(const std::string& line) {
    std::vector<std::string> out;
    size_t open = line.find('[');
    size_t close = line.rfind(']');
    if (open == std::string::npos || close == std::string::npos || close < open) return out;
    const std::string body = line.substr(open + 1, close - open - 1);
    size_t pos = 0;
    while (pos <= body.size()) {
        size_t comma = body.find(',', pos);
        std::string tok = trimMapToken(body.substr(pos, comma == std::string::npos
                                                      ? std::string::npos : comma - pos));
        if (!tok.empty()) out.push_back(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

/// Keys that exist only in version 2, in the order they are written. Used to
/// tell the user which fields a legacy file could not supply.
const char* const kV2CellKeys[] = {
    "log_odds", "last_update", "is_dynamic", "reachability", "aff_values",
    "vacuity", "conflict", "ema", "sources", "views", "scatter", "measured", "nav_cost", "fa", "normal", "normal_valid",
    "door_state", "dyn", "reach", "aff_bits"
};

}  // namespace

bool SemanticMap::save(const std::string& filepath, const std::string& format) const {
    if (format != "yaml") {
        static const std::set<std::string> advertised =
            {"pcd", "ply", "bt", "ot", "msgpack"};
        std::cerr << "[hesfm map] save(): format '" << format << "' is "
                  << (advertised.count(format)
                          ? "advertised by SaveMap.srv but NOT implemented"
                          : "not a recognised map format")
                  << ". The only implemented format is 'yaml'. Nothing was written to '"
                  << filepath << "'." << std::endl;
        return false;
    }

    std::shared_lock<std::shared_mutex> lock(mutex_);

    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "[hesfm map] save(): cannot open '" << filepath
                  << "' for writing." << std::endl;
        return false;
    }

    file << "# HESFM Semantic Map\n";
    file << "# Full-state format. Doubles carry "
         << std::numeric_limits<double>::max_digits10
         << " significant digits (exact for binary64);\n";
    file << "# .inf / -.inf / .nan are YAML's canonical non-finite spellings.\n";
    file << "# Per-cell field order:\n";
    file << "#   log_odds     h_c for every class, full precision\n";
    file << "#   last_update  SemanticState::last_update_time\n";
    file << "#   ema          [vacuity_acc, conflict_acc, weight_acc]\n";
    file << "#   sources      [conflict inside points, conflict inside frames], sums like ema, then their share of\n";
    file << "#                conflict [point, space, time]\n";
    file << "#   views        frames that told the cell something\n";
    file << "#   scatter      sums over the points around the cell, of 1 and of the offset d from point to centre\n";
    file << "#                [n, x, y, z, xx, xy, xz, yy, yz, zz], only with base_rate shape\n";
    file << "#   measured     1 if a point lies inside the cell, for a map of primitives if a primitive reached it\n";
    file << "#   fa           FunctionalAttributes [traversable, obstacle, support, doorway, confidence]\n";
    file << "#   normal       fitted surface normal; normal_valid gates it\n";
    file << "#   door_state   0=open 1=closed 2=unknown (DoorState)\n";
    file << "#   dyn          DynamicObjectStatus [is_dynamic, transition_count, previous_class,\n";
    file << "#                last_transition_time, occupancy_confidence, observation_frames, occupied_frames]\n";
    file << "#   reach        ReachabilityInfo [is_reachable, probability, distance,\n";
    file << "#                last_evaluated, reachable_count, evaluation_count]\n";
    file << "#   class / confidence are DERIVED, the class from log_odds and the confidence also from the base\n";
    file << "#   rates of the whole map. They are read back only from a version-1 file.\n";
    file << "version: " << kMapFormatVersion << "\n";
    file << "resolution: " << fmtMapDouble(config_.resolution) << "\n";
    file << "origin: [" << fmtMapDouble(config_.origin_x) << ", "
         << fmtMapDouble(config_.origin_y) << ", "
         << fmtMapDouble(config_.origin_z) << "]\n";
    file << "size: [" << fmtMapDouble(config_.size_x) << ", "
         << fmtMapDouble(config_.size_y) << ", "
         << fmtMapDouble(config_.size_z) << "]\n";
    file << "num_classes: " << config_.num_classes << "\n";
    file << "log_odds_bounds: [" << fmtMapDouble(config_.log_odds_min) << ", "
         << fmtMapDouble(config_.log_odds_max) << "]\n";
    file << "prior_prob: " << fmtMapDouble(config_.prior_prob) << "\n";
    file << "fusion: " << config_.fusion << "\n";
    file << "dirichlet_prior: " << fmtMapDouble(config_.dirichlet_prior) << "\n";
    file << "view_correlation: " << fmtMapDouble(config_.view_correlation) << "\n";
    file << "base_rate: " << config_.base_rate << "\n";
    file << "evidential_ema_decay: " << fmtMapDouble(config_.evidential_ema_decay) << "\n";
    file << "total_observations: " << total_observations_ << "\n";
    file << "map_last_update_time: " << fmtMapDouble(last_update_time_) << "\n";
    file << "num_cells: " << cells_.size() << "\n";
    file << "cells:\n";

    for (const auto& [hash, cell] : cells_) {
        (void)hash;
        const SemanticState& st = cell.state;

        file << "  - pos: [" << fmtMapDouble(cell.position.x()) << ", "
             << fmtMapDouble(cell.position.y()) << ", "
             << fmtMapDouble(cell.position.z()) << "]\n";
        // Derived, for readability and for version-1 readers.
        file << "    class: " << st.getPredictedClass() << "\n";
        file << "    confidence: " << fmtMapDouble(confidenceOf(cell)) << "\n";
        file << "    observations: " << st.observation_count << "\n";

        file << "    log_odds: [";
        for (int i = 0; i < st.log_odds.size(); ++i) {
            if (i) file << ", ";
            file << fmtMapDouble(st.log_odds(i));
        }
        file << "]\n";
        file << "    last_update: " << fmtMapDouble(st.last_update_time) << "\n";
        file << "    is_dynamic: " << (st.is_dynamic ? 1 : 0) << "\n";
        file << "    reachability: " << fmtMapDouble(st.reachability) << "\n";
        if (!st.affordances.empty()) {
            file << "    aff_values: [";
            for (size_t i = 0; i < st.affordances.size(); ++i) {
                if (i) file << ", ";
                file << fmtMapDouble(st.affordances[i]);
            }
            file << "]\n";
        }

        file << "    vacuity: " << fmtMapDouble(cell.vacuity) << "\n";
        file << "    conflict: " << fmtMapDouble(cell.conflict) << "\n";
        file << "    ema: [" << fmtMapDouble(cell.vacuity_acc) << ", "
             << fmtMapDouble(cell.conflict_acc) << ", "
             << fmtMapDouble(cell.weight_acc) << "]\n";
        file << "    sources: [" << fmtMapDouble(cell.point_conflict) << ", " << fmtMapDouble(cell.frame_conflict) << ", "
             << fmtMapDouble(cell.sources.point) << ", " << fmtMapDouble(cell.sources.space) << ", "
             << fmtMapDouble(cell.sources.time) << "]\n";
        file << "    views: " << fmtMapDouble(cell.views) << "\n";
        if (keepsShapes()) {
            file << "    scatter: [";
            for (size_t i = 0; i < cell.scatter.size(); ++i) file << (i ? ", " : "") << fmtMapDouble(cell.scatter[i]);
            file << "]\n";
        }
        file << "    measured: " << (cell.measured ? 1 : 0) << "\n";
        file << "    nav_cost: " << static_cast<int>(costOf(cell)) << "\n";
        file << "    fa: [" << fmtMapDouble(cell.functional.traversable) << ", "
             << fmtMapDouble(cell.functional.obstacle) << ", "
             << fmtMapDouble(cell.functional.support) << ", "
             << fmtMapDouble(cell.functional.doorway) << ", "
             << fmtMapDouble(cell.functional.confidence) << "]\n";
        file << "    normal: [" << fmtMapDouble(cell.surface_normal.x()) << ", "
             << fmtMapDouble(cell.surface_normal.y()) << ", "
             << fmtMapDouble(cell.surface_normal.z()) << "]\n";
        file << "    normal_valid: " << (cell.surface_normal_valid ? 1 : 0) << "\n";
        file << "    door_state: " << static_cast<int>(cell.door_state) << "\n";
        file << "    dyn: [" << (cell.dynamic_status.is_dynamic ? 1 : 0) << ", "
             << cell.dynamic_status.transition_count << ", "
             << cell.dynamic_status.previous_class << ", "
             << fmtMapDouble(cell.dynamic_status.last_transition_time) << ", "
             << fmtMapDouble(cell.dynamic_status.occupancy_confidence) << ", "
             << cell.dynamic_status.observation_frames << ", "
             << cell.dynamic_status.occupied_frames << "]\n";
        file << "    reach: [" << (cell.reachability.is_reachable ? 1 : 0) << ", "
             << fmtMapDouble(cell.reachability.probability) << ", "
             << fmtMapDouble(cell.reachability.distance) << ", "
             << fmtMapDouble(cell.reachability.last_evaluated) << ", "
             << cell.reachability.reachable_count << ", "
             << cell.reachability.evaluation_count << "]\n";
        file << "    aff_bits: " << static_cast<unsigned>(cell.affordances.bits) << "\n";
    }

    file.close();
    if (!file) {
        std::cerr << "[hesfm map] save(): write to '" << filepath
                  << "' failed after " << cells_.size() << " cells." << std::endl;
        return false;
    }
    return true;
}

bool SemanticMap::load(const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "[hesfm map] load(): cannot open '" << filepath << "'."
                  << std::endl;
        return false;
    }

    std::unique_lock<std::shared_mutex> lock(mutex_);

    // The base rates follow the cells, whatever way the function is left.
    struct Recount { SemanticMap* map; ~Recount() { map->recountLabels(); } } recount{this};

    // Nothing below this point mutates the map until the file parses far
    // enough to know its version and geometry, but the cells themselves are
    // replaced in place — same contract as before.
    cells_.clear();
    dirty_hashes_.clear();
    total_observations_ = 0;
    loaded_format_version_ = 0;

    int version = 1;                  // no `version:` key == the legacy format
    bool in_cells = false;
    size_t skipped_out_of_bounds = 0;
    std::set<std::string> unknown_keys;
    std::set<std::string> seen_cell_keys;
    bool have_total_observations = false;
    bool have_correlation = false;    // an older file holds opinions of one view each
    size_t declared_total_observations = 0;

    // Scratch cell, flushed when the next "- pos:" or EOF arrives.
    bool have_cell = false;
    MapCell pending(config_.num_classes);
    int pending_class = 0;            // version-1 only

    auto commit = [&]() {
        if (!have_cell) return;
        int ix = 0, iy = 0, iz = 0;
        if (!positionToIndex(pending.position, ix, iy, iz)) {
            // Before the format was versioned this fell through
            // getOrCreateCell(), which ignores the bounds check and stored the
            // cell at uninitialised indices. Skipping and counting is the
            // honest behaviour.
            ++skipped_out_of_bounds;
            return;
        }
        const size_t hash = positionToHash(pending.position);

        if (version < kMapFormatVersion) {
            // Legacy reconstruction, exactly what load() did before the format
            // was versioned: bump the stored argmax by +5.0 on top of whatever
            // the cell already holds, copy the observation count, re-derive the
            // extended attributes, and leave every other field at its default.
            auto [it, inserted] = cells_.try_emplace(hash, config_.num_classes);
            MapCell& cell = it->second;
            if (inserted) {
                cell.ix = ix;
                cell.iy = iy;
                cell.iz = iz;
                cell.position = indexToPosition(ix, iy, iz);
            }
            if (pending_class >= 0 && pending_class < config_.num_classes) {
                cell.state.log_odds(pending_class) =
                    clampLogOdds(cell.state.log_odds(pending_class) + 5.0);
            }
            cell.state.observation_count = pending.state.observation_count;
            cell.updateFunctionalAttributes(0.0);
            return;
        }

        pending.ix = ix;
        pending.iy = iy;
        pending.iz = iz;
        pending.position = indexToPosition(ix, iy, iz);
        if (!have_correlation) {
            if (averages(config_)) ensureBelief(pending);  // while the cell still counts as one view
            const double n = pending.state.observation_count, keep = config_.evidential_ema_decay;
            pending.views = keep < 1.0 ? (1.0 - std::pow(keep, n)) / (1.0 - keep) : n;
        }
        cells_.insert_or_assign(hash, pending);
    };

    auto resetPending = [&]() {
        pending = MapCell(config_.num_classes);
        pending.measured = true;  // unless the file says otherwise
        pending_class = 0;
        have_cell = false;
    };

    std::string line;
    size_t line_no = 0;
    try {
        while (std::getline(file, line)) {
            ++line_no;
            size_t start = line.find_first_not_of(" \t");
            if (start == std::string::npos) continue;
            line = line.substr(start);
            if (line[0] == '#') continue;

            if (!in_cells) {
                if (line.rfind("cells:", 0) == 0) {
                    in_cells = true;
                } else if (line.rfind("version:", 0) == 0) {
                    version = std::stoi(mapValueOf(line));
                    if (version > kMapFormatVersion) {
                        std::cerr << "[hesfm map] load(): '" << filepath
                                  << "' declares format version " << version
                                  << " but this build writes version "
                                  << kMapFormatVersion
                                  << "; unknown per-cell fields will be skipped."
                                  << std::endl;
                    }
                } else if (line.rfind("resolution:", 0) == 0) {
                    config_.resolution = parseMapDouble(mapValueOf(line));
                } else if (line.rfind("num_classes:", 0) == 0) {
                    config_.num_classes = std::stoi(mapValueOf(line));
                    pending = MapCell(config_.num_classes);
                } else if (line.rfind("origin:", 0) == 0) {
                    auto v = parseMapList(line);
                    if (v.size() == 3) {
                        config_.origin_x = parseMapDouble(v[0]);
                        config_.origin_y = parseMapDouble(v[1]);
                        config_.origin_z = parseMapDouble(v[2]);
                    }
                } else if (line.rfind("size:", 0) == 0) {
                    auto v = parseMapList(line);
                    if (v.size() == 3) {
                        config_.size_x = parseMapDouble(v[0]);
                        config_.size_y = parseMapDouble(v[1]);
                        config_.size_z = parseMapDouble(v[2]);
                    }
                } else if (line.rfind("log_odds_bounds:", 0) == 0) {
                    auto v = parseMapList(line);
                    if (v.size() == 2) {
                        config_.log_odds_min = parseMapDouble(v[0]);
                        config_.log_odds_max = parseMapDouble(v[1]);
                    }
                } else if (line.rfind("prior_prob:", 0) == 0) {
                    config_.prior_prob = parseMapDouble(mapValueOf(line));
                } else if (line.rfind("fusion:", 0) == 0) {
                    MapConfig stored = config_;
                    stored.fusion = mapValueOf(line);
                    if (stored.fusion == "log_odds") stored.base_rate = "uniform";
                    config_ = checked(stored);
                } else if (line.rfind("view_correlation:", 0) == 0) {
                    MapConfig stored = config_;
                    stored.view_correlation = parseMapDouble(mapValueOf(line));
                    config_ = checked(stored);
                    have_correlation = true;
                } else if (line.rfind("base_rate:", 0) == 0) {
                    MapConfig stored = config_;
                    stored.base_rate = mapValueOf(line);
                    config_ = checked(stored);
                } else if (line.rfind("dirichlet_prior:", 0) == 0) {
                    config_.dirichlet_prior = parseMapDouble(mapValueOf(line));
                } else if (line.rfind("evidential_ema_decay:", 0) == 0) {
                    config_.evidential_ema_decay = parseMapDouble(mapValueOf(line));
                } else if (line.rfind("total_observations:", 0) == 0) {
                    declared_total_observations =
                        static_cast<size_t>(std::stoull(mapValueOf(line)));
                    have_total_observations = true;
                } else if (line.rfind("map_last_update_time:", 0) == 0) {
                    last_update_time_ = parseMapDouble(mapValueOf(line));
                }
                continue;
            }

            if (line.rfind("- pos:", 0) == 0) {
                commit();
                resetPending();
                auto v = parseMapList(line);
                if (v.size() == 3) {
                    pending.position = Vector3d(parseMapDouble(v[0]),
                                                parseMapDouble(v[1]),
                                                parseMapDouble(v[2]));
                    have_cell = true;
                }
                continue;
            }
            if (!have_cell) continue;

            if (line.rfind("class:", 0) == 0) {
                pending_class = std::stoi(mapValueOf(line));   // derived in v2
            } else if (line.rfind("confidence:", 0) == 0) {
                // Derived from log_odds; never read back.
            } else if (line.rfind("observations:", 0) == 0) {
                pending.state.observation_count = std::stoi(mapValueOf(line));
            } else if (line.rfind("log_odds:", 0) == 0) {
                seen_cell_keys.insert("log_odds");
                auto v = parseMapList(line);
                if (static_cast<int>(v.size()) == pending.state.log_odds.size()) {
                    for (size_t i = 0; i < v.size(); ++i)
                        pending.state.log_odds(static_cast<int>(i)) = parseMapDouble(v[i]);
                } else {
                    std::cerr << "[hesfm map] load(): line " << line_no << " of '"
                              << filepath << "' has " << v.size()
                              << " log-odds entries but the map has "
                              << pending.state.log_odds.size()
                              << " classes; cell left at the prior." << std::endl;
                }
            } else if (line.rfind("last_update:", 0) == 0) {
                seen_cell_keys.insert("last_update");
                pending.state.last_update_time = parseMapDouble(mapValueOf(line));
            } else if (line.rfind("is_dynamic:", 0) == 0) {
                seen_cell_keys.insert("is_dynamic");
                pending.state.is_dynamic = (std::stoi(mapValueOf(line)) != 0);
            } else if (line.rfind("reachability:", 0) == 0) {
                seen_cell_keys.insert("reachability");
                pending.state.reachability = parseMapDouble(mapValueOf(line));
            } else if (line.rfind("aff_values:", 0) == 0) {
                seen_cell_keys.insert("aff_values");
                auto v = parseMapList(line);
                pending.state.affordances.clear();
                pending.state.affordances.reserve(v.size());
                for (const auto& t : v) pending.state.affordances.push_back(parseMapDouble(t));
            } else if (line.rfind("vacuity:", 0) == 0) {
                seen_cell_keys.insert("vacuity");
                pending.vacuity = parseMapDouble(mapValueOf(line));
            } else if (line.rfind("conflict:", 0) == 0) {
                seen_cell_keys.insert("conflict");
                pending.conflict = parseMapDouble(mapValueOf(line));
            } else if (line.rfind("ema:", 0) == 0) {
                seen_cell_keys.insert("ema");
                auto v = parseMapList(line);
                if (v.size() == 3) {
                    pending.vacuity_acc  = parseMapDouble(v[0]);
                    pending.conflict_acc = parseMapDouble(v[1]);
                    pending.weight_acc   = parseMapDouble(v[2]);
                }
            } else if (line.rfind("sources:", 0) == 0) {
                seen_cell_keys.insert("sources");
                const auto v = parseMapList(line);
                if (v.size() == 5) {
                    pending.point_conflict = parseMapDouble(v[0]);
                    pending.frame_conflict = parseMapDouble(v[1]);
                    pending.sources = {static_cast<float>(parseMapDouble(v[2])), static_cast<float>(parseMapDouble(v[3])),
                                       static_cast<float>(parseMapDouble(v[4]))};
                }
            } else if (line.rfind("views:", 0) == 0) {
                seen_cell_keys.insert("views");
                pending.views = parseMapDouble(mapValueOf(line));
            } else if (line.rfind("scatter:", 0) == 0) {
                seen_cell_keys.insert("scatter");
                const auto v = parseMapList(line);
                for (size_t i = 0; v.size() == pending.scatter.size() && i < v.size(); ++i) {
                    pending.scatter[i] = parseMapDouble(v[i]);
                }
            } else if (line.rfind("measured:", 0) == 0) {
                seen_cell_keys.insert("measured");
                pending.measured = std::stoi(mapValueOf(line)) != 0;
            } else if (line.rfind("nav_cost:", 0) == 0) {
                seen_cell_keys.insert("nav_cost");
                pending.nav_cost = static_cast<int8_t>(std::stoi(mapValueOf(line)));
            } else if (line.rfind("fa:", 0) == 0) {
                seen_cell_keys.insert("fa");
                auto v = parseMapList(line);
                if (v.size() == 5) {
                    pending.functional.traversable = parseMapDouble(v[0]);
                    pending.functional.obstacle    = parseMapDouble(v[1]);
                    pending.functional.support     = parseMapDouble(v[2]);
                    pending.functional.doorway     = parseMapDouble(v[3]);
                    pending.functional.confidence  = parseMapDouble(v[4]);
                }
            } else if (line.rfind("normal:", 0) == 0) {
                seen_cell_keys.insert("normal");
                auto v = parseMapList(line);
                if (v.size() == 3)
                    pending.surface_normal = Vector3d(parseMapDouble(v[0]),
                                                      parseMapDouble(v[1]),
                                                      parseMapDouble(v[2]));
            } else if (line.rfind("normal_valid:", 0) == 0) {
                seen_cell_keys.insert("normal_valid");
                pending.surface_normal_valid = (std::stoi(mapValueOf(line)) != 0);
            } else if (line.rfind("door_state:", 0) == 0) {
                seen_cell_keys.insert("door_state");
                int ds = std::stoi(mapValueOf(line));
                if (ds >= 0 && ds <= static_cast<int>(DoorState::UNKNOWN))
                    pending.door_state = static_cast<DoorState>(ds);
            } else if (line.rfind("dyn:", 0) == 0) {
                seen_cell_keys.insert("dyn");
                auto v = parseMapList(line);
                if (v.size() == 7) {
                    pending.dynamic_status.is_dynamic = (std::stoi(v[0]) != 0);
                    pending.dynamic_status.transition_count = std::stoi(v[1]);
                    pending.dynamic_status.previous_class = std::stoi(v[2]);
                    pending.dynamic_status.last_transition_time = parseMapDouble(v[3]);
                    pending.dynamic_status.occupancy_confidence = parseMapDouble(v[4]);
                    pending.dynamic_status.observation_frames = std::stoi(v[5]);
                    pending.dynamic_status.occupied_frames = std::stoi(v[6]);
                }
            } else if (line.rfind("reach:", 0) == 0) {
                seen_cell_keys.insert("reach");
                auto v = parseMapList(line);
                if (v.size() == 6) {
                    pending.reachability.is_reachable = (std::stoi(v[0]) != 0);
                    pending.reachability.probability = parseMapDouble(v[1]);
                    pending.reachability.distance = parseMapDouble(v[2]);
                    pending.reachability.last_evaluated = parseMapDouble(v[3]);
                    pending.reachability.reachable_count = std::stoi(v[4]);
                    pending.reachability.evaluation_count = std::stoi(v[5]);
                }
            } else if (line.rfind("aff_bits:", 0) == 0) {
                seen_cell_keys.insert("aff_bits");
                pending.affordances.bits =
                    static_cast<uint16_t>(std::stoul(mapValueOf(line)));
            } else {
                size_t colon = line.find(':');
                if (colon != std::string::npos)
                    unknown_keys.insert(line.substr(0, colon));
            }
        }
        commit();
    } catch (const std::exception& e) {
        std::cerr << "[hesfm map] load(): parse error at line " << line_no
                  << " of '" << filepath << "': " << e.what()
                  << ". Map left with the " << cells_.size()
                  << " cells read so far." << std::endl;
        loaded_format_version_ = version;
        total_observations_ = cells_.size();
        return false;
    }

    loaded_format_version_ = version;
    total_observations_ = have_total_observations ? declared_total_observations
                                                  : cells_.size();
    if (!have_correlation && version >= kMapFormatVersion && averages(config_) && config_.view_correlation < 1.0) {
        // The file holds opinions of one view each, so the number of views has to enter the cells once.
        recountLabels();
        const bool doorway_active = doorwayReasoningActive();
        for (auto& entry : cells_) finalizeCell(entry.second, doorway_active, /*update_dynamic=*/false);
    }

    if (version < kMapFormatVersion) {
        std::ostringstream absent;
        bool first = true;
        for (const char* key : kV2CellKeys) {
            if (seen_cell_keys.count(key)) continue;
            if (!first) absent << ", ";
            absent << key;
            first = false;
        }
        std::cerr << "[hesfm map] load(): '" << filepath
                  << "' is format version " << version << " (this build writes "
                  << kMapFormatVersion << "). Absent per-cell fields, left at "
                     "their defaults: " << absent.str()
                  << ". The predicted class was rebuilt from a +5.0 log-odds bump, "
                     "so the evidential state of the saved map is NOT reproduced."
                  << std::endl;
    }
    if (skipped_out_of_bounds > 0) {
        std::cerr << "[hesfm map] load(): skipped " << skipped_out_of_bounds
                  << " cell(s) of '" << filepath
                  << "' that fall outside the map bounds." << std::endl;
    }
    if (!unknown_keys.empty()) {
        std::ostringstream keys;
        bool first = true;
        for (const auto& k : unknown_keys) {
            if (!first) keys << ", ";
            keys << k;
            first = false;
        }
        std::cerr << "[hesfm map] load(): ignored unrecognised per-cell key(s) in '"
                  << filepath << "': " << keys.str() << "." << std::endl;
    }

    return true;
}

std::vector<std::tuple<Vector3d, int, double>> SemanticMap::toPointCloud() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    std::vector<std::tuple<Vector3d, int, double>> points;
    points.reserve(cells_.size());
    
    for (const auto& [hash, cell] : cells_) {
        points.emplace_back(
            cell.position,
            cell.state.getPredictedClass(),
            confidenceOf(cell)
        );
    }
    
    return points;
}

// =============================================================================
// Statistics
// =============================================================================

double SemanticMap::getCoverage() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    // Total possible cells
    int nx, ny, nz;
    config_.getGridSize(nx, ny, nz);
    double total_cells = static_cast<double>(nx) * ny * nz;
    
    return static_cast<double>(cells_.size()) / total_cells;
}

double SemanticMap::getMeanConfidence() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    if (cells_.empty()) return 0.0;
    
    double sum = 0.0;
    for (const auto& [hash, cell] : cells_) {
        sum += confidenceOf(cell);
    }
    
    return sum / static_cast<double>(cells_.size());
}

double SemanticMap::getMeanUncertainty() const {
    return 1.0 - getMeanConfidence();
}

std::vector<int> SemanticMap::getClassDistribution() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    std::vector<int> distribution(config_.num_classes, 0);
    
    for (const auto& [hash, cell] : cells_) {
        int cls = cell.state.getPredictedClass();
        if (cls >= 0 && cls < config_.num_classes) {
            distribution[cls]++;
        }
    }
    
    return distribution;
}

size_t SemanticMap::getMemoryUsage() const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    
    size_t cell_size = sizeof(MapCell) + config_.num_classes * sizeof(double);
    return cells_.size() * cell_size + sizeof(*this);
}

// =============================================================================
// Configuration
// =============================================================================

void SemanticMap::setConfig(const MapConfig& config) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    config_ = checked(config);
    recountLabels();
}

// =============================================================================
// Private Methods
// =============================================================================

size_t SemanticMap::positionToHash(const Vector3d& position) const {
    int ix, iy, iz;
    if (!positionToIndex(position, ix, iy, iz)) {
        return 0;   // reserved: voxelKey() never returns 0
    }
    return voxelKey(ix, iy, iz);
}

bool SemanticMap::positionToIndex(const Vector3d& position,
                                   int& ix, int& iy, int& iz) const {
    if (!config_.isInBounds(position)) {
        return false;
    }
    
    ix = static_cast<int>(std::floor((position.x() - config_.origin_x) / config_.resolution));
    iy = static_cast<int>(std::floor((position.y() - config_.origin_y) / config_.resolution));
    iz = static_cast<int>(std::floor((position.z() - config_.origin_z) / config_.resolution));
    
    return true;
}

Vector3d SemanticMap::indexToPosition(int ix, int iy, int iz) const {
    return config_.indexToPosition(ix, iy, iz);
}

MapCell& SemanticMap::getOrCreateCell(const Vector3d& position) {
    size_t hash = positionToHash(position);
    
    auto it = cells_.find(hash);
    if (it == cells_.end()) {
        // Create new cell
        MapCell cell(config_.num_classes);
        int ix, iy, iz;
        positionToIndex(position, ix, iy, iz);
        cell.ix = ix;
        cell.iy = iy;
        cell.iz = iz;
        cell.position = indexToPosition(ix, iy, iz);
        
        cells_[hash] = cell;
        it = cells_.find(hash);
    }
    
    return it->second;
}

double SemanticMap::probToLogOdds(double prob) const {
    // Clamp to avoid log(0)
    prob = std::clamp(prob, EPSILON, 1.0 - EPSILON);
    return std::log(prob / config_.prior_prob);
}

double SemanticMap::logOddsToProb(double log_odds) const {
    return config_.prior_prob * std::exp(log_odds);
}

double SemanticMap::computeConfidenceWeight(double uncertainty, double entropy) const {
    double max_entropy = std::log(static_cast<double>(config_.num_classes));
    double w_unc = std::pow(1.0 - uncertainty, 2.0);
    double w_ent = std::pow(1.0 - entropy / max_entropy, 1.0);
    return w_unc * w_ent;
}

double SemanticMap::clampLogOdds(double log_odds) const {
    return std::clamp(log_odds, config_.log_odds_min, config_.log_odds_max);
}

} // namespace hesfm
