/**
 * @file metrics.h
 * @brief Exploration and map-quality metrics of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * All metrics are measured on V_obs, the ground-truth surface voxels a
 * noise-free camera can hit from the navigable mask (prepare.h).
 *
 *   C_s   sensor coverage: share of V_obs voxels hit so far by noise-free
 *         returns with a range inside [range_min, range_max].
 *   C_m   map coverage: share of V_obs voxels whose centre lies in an observed
 *         map cell.
 *   K     mean over V_obs of the map vacuity at the voxel centre, with an
 *         unobserved voxel counting 1 (the key "k" of the logs and results).
 *         It is a mean VACUITY: lower is better, 1 = nothing mapped. It is not
 *         a share of voxels whose label is known.
 *   Cov.Rate = (1/B) * integral of C_s over path length 0..B  (B = 20 m).
 *   EpAUC    = 1 - (1/B) * integral of K over path length 0..B.
 *         Trapezoid rule on the per-step samples; the last value is carried
 *         forward when the episode ends before B; the curve is cut at B by
 *         linear interpolation when a step crosses it.
 *   Cov.Rate without zero-path frames: the same integral of the C_s of every
 *         frame except those of planning steps that moved 0 m (fallback
 *         rotations, goals that only turn; executor.h). A check of Cov.Rate:
 *         turning on the spot after the start panorama earns nothing.
 *   mIoU  confusion matrix over the label-consistent V_obs voxels whose label
 *         is a scored class; unobserved counts as wrong (primary) or is left
 *         out (secondary). ECE, Brier and AUPRC follow hesfm_benchmark.
 *   AP_vac  average precision of misclassification detection ranked by the
 *         vacuity, the definition of scikit-learn's average_precision_score:
 *         sum over the thresholds of (R_n - R_{n-1}) P_n, every voxel with the
 *         same score at one threshold (scores quantised to 1/kScoreBins), no
 *         (recall 0, precision 1) anchor. A constant score gets the
 *         misclassification rate, the chance level. auprc_vacuity (the
 *         hesfm_benchmark trapezoid from (0, 1)) is kept for comparison; it
 *         gives a constant score 0.5 (1 + misclassification rate).
 *
 * The map is reached through a MapQuery callback, so nothing here depends on
 * the mapper. EvalAccumulator, computeEvalMetrics and evalMetricsJson are
 * copies of the accumulator of src/tools/hesfm_benchmark.cpp; the JSON has the
 * same keys, so scripts/benchmark/pool_folds.py pools episodes.
 */

#ifndef HESFM_HELIX_SIM_METRICS_H
#define HESFM_HELIX_SIM_METRICS_H

#include "helix_sim/camera.h"
#include "helix_sim/prepare.h"

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace helix_sim {

// =============================================================================
// Map access
// =============================================================================

/// What a metric needs from the map cell that holds a point.
struct CellSample {
    int pred_class = -1;
    double confidence = 0.0;  ///< max class probability
    double vacuity = 1.0;
    double conflict = 0.0;
};

/// Fills `sample` and returns true when the cell holding `centre` exists and
/// has been observed; returns false otherwise.
using MapQuery = std::function<bool(const Eigen::Vector3d& centre, CellSample& sample)>;

// =============================================================================
// Coverage
// =============================================================================

/// Accumulates the V_obs voxels hit by noise-free in-range returns.
class CoverageTracker {
public:
    explicit CoverageTracker(const VoxelSet& voxels);

    /// Add the noise-free hits of one frame. Returns the number of V_obs
    /// voxels hit for the first time.
    int addFrame(const RenderedFrame& frame);

    /// Add one noise-free in-range hit point. Returns true if it is the first
    /// hit of a V_obs voxel.
    bool addPoint(const Eigen::Vector3f& point);

    /// C_s = hit V_obs voxels / |V_obs| (0 when V_obs is empty).
    double coverage() const;

    std::size_t numObservable() const { return num_observable_; }
    std::size_t numHit() const { return num_hit_; }

    /// Per voxel of the set (same order as VoxelSet::voxels): 1 if hit.
    /// Only V_obs voxels are ever marked.
    const std::vector<uint8_t>& hitMask() const { return hit_; }

    /// Per voxel of the set (same order as VoxelSet::voxels): the number of the
    /// addFrame call that hit it first (1 = the first frame, saturates at
    /// 65535), 0 if never hit. A point added with addPoint outside addFrame
    /// takes the number of the last frame (0 before any frame).
    const std::vector<uint16_t>& firstFrame() const { return first_frame_; }

    /// Also record, for each range r_k [m], the first frame that hit a V_obs
    /// voxel with a noise-free return of range <= r_k (a close look). Call
    /// before the first frame. Nothing else changes.
    void setCloseRanges(const std::vector<double>& ranges);
    const std::vector<double>& closeRanges() const { return close_ranges_; }
    /// firstFrame() for the close looks of closeRanges()[k].
    const std::vector<uint16_t>& firstCloseFrame(std::size_t k) const { return first_close_[k]; }

    long long numInRangeHits() const { return num_in_range_hits_; }
    long long numHitsOutsideGt() const { return num_outside_gt_; }
    long long numHitsNotObservable() const { return num_not_observable_; }

private:
    const VoxelSet& voxels_;
    std::vector<uint8_t> hit_;
    std::vector<uint16_t> first_frame_;
    int frames_ = 0;  ///< addFrame calls so far
    std::vector<double> close_ranges_;
    std::vector<std::vector<uint16_t>> first_close_;
    std::size_t num_observable_ = 0;
    std::size_t num_hit_ = 0;
    long long num_in_range_hits_ = 0;
    long long num_outside_gt_ = 0;      ///< hit voxel is not in V_gt
    long long num_not_observable_ = 0;  ///< hit voxel is in V_gt but not in V_obs
};

struct MapCoverage {
    std::size_t num_voxels = 0;    ///< |V_obs|
    std::size_t num_observed = 0;  ///< V_obs voxels with an observed map cell
    double coverage = 0.0;         ///< C_m
    double mean_vacuity = 1.0;     ///< K, unobserved = 1
    double mean_observed_vacuity = 0.0;  ///< mean vacuity of the observed ones (0 if none)
};

/// C_m and K of the current map (queried at every V_obs voxel centre). With
/// `labelled_only` the V_obs voxels whose label is ignore are left out: a
/// model that gives no semantic point on ignore surfaces (M0) can never map
/// them, which bounds C_m and K over the full V_obs.
MapCoverage measureMapCoverage(const VoxelSet& voxels, const MapQuery& query,
                               bool labelled_only = false);

/// measureMapCoverage() of a growing map, over the whole V_obs: keeps the
/// answer of the map for every voxel and asks again only where it changed.
/// The sums run over the voxels in the same order, so the results are equal
/// bit by bit.
class MapCoverageCounter {
public:
    explicit MapCoverageCounter(const VoxelSet& voxels);

    /// Ask for every voxel.
    void reset(const MapQuery& query);
    /// Ask again for the voxels that contain the points [first, last), the
    /// centres of the changed map cells. Cells and voxels must coincide.
    void update(const MapQuery& query, const Eigen::Vector3d* first, const Eigen::Vector3d* last);

    /// The result of measureMapCoverage(voxels, query) for the same map.
    MapCoverage coverage() const;

private:
    void ask(const MapQuery& query, const GtVoxel& voxel, double& vacuity) const;

    const VoxelSet& voxels_;
    /// Per V_gt voxel its place in vacuity_, -1 = not in V_obs.
    std::vector<int32_t> place_;
    /// Per V_obs voxel the vacuity of its map cell in [0, 1], -1 = no cell.
    std::vector<double> vacuity_;
};

// =============================================================================
// Curves over path length (and, with the same rule, over simulated time:
// EpisodeResult::cov_time_auc and c_s_at_time)
// =============================================================================

/// (1/budget) * integral over [0, budget] of the piecewise-linear curve
/// through (length[i], value[i]). `length` must be non-decreasing. Before the
/// first sample the curve equals `initial_value`; after the last one it keeps
/// the last value. Returns `initial_value` for an empty curve.
double pathAverage(const std::vector<double>& length, const std::vector<double>& value,
                   double budget, double initial_value);

/// Value of the same curve at path length `at` (the later sample wins where
/// two samples share a length).
double valueAtLength(const std::vector<double>& length, const std::vector<double>& value,
                     double at, double initial_value);

/// Smallest path length at which the curve reaches `threshold`; -1 if it
/// never does.
double firstLengthReaching(const std::vector<double>& length, const std::vector<double>& value,
                           double threshold);

// =============================================================================
// Semantic evaluation (copied from hesfm_benchmark)
// =============================================================================

constexpr int kEceBins = 15;
constexpr int kScoreBins = 4096;  ///< AUPRC score histogram, score in [0, 1]

struct EvalAccumulator {
    int C = 0;
    std::vector<long long> confusion;      ///< [gt * C + pred], observed queries only
    std::vector<long long> unobserved_gt;  ///< per GT class: no observed cell
    std::array<double, kEceBins> ece_conf_sum{};
    std::array<long long, kEceBins> ece_correct{};
    std::array<long long, kEceBins> ece_n{};
    std::vector<long long> vac_pos, vac_neg, conf_pos, conf_neg;  ///< score histograms
    double vac_correct_sum = 0, vac_wrong_sum = 0;
    double conf_correct_sum = 0, conf_wrong_sum = 0;
    double brier_1mu_sum = 0, brier_maxprob_sum = 0;
    long long n_correct = 0, n_wrong = 0;

    explicit EvalAccumulator(int num_classes = 0) { init(num_classes); }

    void init(int num_classes);
    static int scoreBin(double s);
    void addObserved(int gt, int pred, double confidence, double vacuity, double conflict);
    void addUnobserved(int gt) { unobserved_gt[static_cast<std::size_t>(gt)]++; }
    void merge(const EvalAccumulator& o);
    long long observed() const { return n_correct + n_wrong; }
    long long unobserved() const;
};

/// Area under the precision-recall curve from a score histogram (sklearn
/// convention, see hesfm_benchmark). NaN when there are no positives.
double auprcFromHistogram(const std::vector<long long>& pos, const std::vector<long long>& neg);

/// Step-wise average precision from a score histogram (bin = threshold,
/// highest first): sum of (R_n - R_{n-1}) P_n, no (0, 1) anchor, the voxels
/// of one bin form one threshold. This is scikit-learn's
/// average_precision_score of the binned scores. NaN when there are no
/// positives.
double averagePrecisionFromHistogram(const std::vector<long long>& pos,
                                     const std::vector<long long>& neg);

struct EvalMetrics {
    std::vector<double> iou;  ///< per class, NaN if never in GT nor predicted
    double miou = 0;          ///< mean over the classes present in the evaluated GT
    double miou_excl = 0;     ///< the same, restricted to the scored classes
    double miou_protocol = 0; ///< mean over ALL scored classes, absent ones count 0
    bool miou_protocol_complete = false;
    int n_classes_averaged = 0;
    int n_classes_averaged_excl = 0;
    std::vector<int> miou_classes;
    std::vector<int> miou_missing;
    double acc = 0;
    double ece = 0;
    double brier_1mu = 0;
    double brier_maxprob = 0;
    double auprc_vacuity = 0;
    double auprc_conflict = 0;
    double ap_vacuity = 0;     ///< averagePrecisionFromHistogram of the vacuity
    double misclass_rate = 0;  ///< the chance level of auprc_vacuity and ap_vacuity
    double vac_correct = 0, vac_wrong = 0, conf_correct = 0, conf_wrong = 0;
    long long n_points = 0, n_observed = 0, n_unobserved = 0;
    std::vector<long long> confusion;
    std::vector<long long> unobserved_gt;
};

/// `count_unobserved`: an unobserved query is a miss of its GT class.
/// `excluded`: classes left out of the scored set.
EvalMetrics computeEvalMetrics(const EvalAccumulator& acc, bool count_unobserved,
                               const std::set<int>& excluded);

/// One JSON object with the keys of hesfm_benchmark's `metrics` block.
std::string evalMetricsJson(const EvalMetrics& m);

struct VoxelEvalCounts {
    long long queries = 0;           ///< voxels scored
    long long observed = 0;
    long long not_consistent = 0;    ///< V_obs voxels left out: mixed labels
    long long not_scored_class = 0;  ///< V_obs voxels left out: ignore or unscored class
};

/// Query the map at every label-consistent V_obs voxel whose label is in
/// `scored_classes` and add the result to `acc`.
void evaluateVoxels(const VoxelSet& voxels, const std::set<int>& scored_classes,
                    const MapQuery& query, EvalAccumulator& acc,
                    VoxelEvalCounts* counts = nullptr);

// ---- JSON helpers shared by the result writers ------------------------------

/// "%.6g", or null for a non-finite value (hesfm_benchmark jsonNum).
std::string jsonNumber(double value);
/// Quoted and escaped JSON string.
std::string jsonString(const std::string& text);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_METRICS_H
