/**
 * @file metrics.cpp
 * @brief Exploration and map-quality metrics of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <sstream>

namespace helix_sim {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

template <typename T, typename F>
std::string jsonList(const std::vector<T>& v, F fmt) {
    std::string out = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) {
            out += ", ";
        }
        out += fmt(v[i]);
    }
    return out + "]";
}

std::string jsonInt(long long v) { return std::to_string(v); }

}  // namespace

std::string jsonNumber(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", value);
    return buf;
}

std::string jsonString(const std::string& text) {
    std::string out = "\"";
    for (char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\t': out += "\\t"; break;
            case '\r': out += "\\r"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out + "\"";
}

// =============================================================================
// Coverage
// =============================================================================

CoverageTracker::CoverageTracker(const VoxelSet& voxels)
    : voxels_(voxels),
      hit_(voxels.size(), 0),
      first_frame_(voxels.size(), 0),
      num_observable_(voxels.numObservable()) {}

bool CoverageTracker::addPoint(const Eigen::Vector3f& point) {
    ++num_in_range_hits_;
    const int index = voxels_.findPoint(point);
    if (index < 0) {
        ++num_outside_gt_;
        return false;
    }
    if (!voxels_.voxels[static_cast<std::size_t>(index)].observable()) {
        ++num_not_observable_;
        return false;
    }
    if (hit_[static_cast<std::size_t>(index)] != 0) {
        return false;
    }
    hit_[static_cast<std::size_t>(index)] = 1;
    first_frame_[static_cast<std::size_t>(index)] = static_cast<uint16_t>(std::min(frames_, 65535));
    ++num_hit_;
    return true;
}

void CoverageTracker::setCloseRanges(const std::vector<double>& ranges) {
    close_ranges_ = ranges;
    first_close_.assign(ranges.size(), std::vector<uint16_t>(voxels_.size(), 0));
}

int CoverageTracker::addFrame(const RenderedFrame& frame) {
    ++frames_;
    int fresh = 0;
    const std::size_t n = static_cast<std::size_t>(frame.numPixels());
    const uint16_t tag = static_cast<uint16_t>(std::min(frames_, 65535));
    for (std::size_t i = 0; i < n; ++i) {
        if (frame.in_range[i] == 0) {
            continue;
        }
        if (addPoint(frame.point_true[i])) {
            ++fresh;
        }
        if (!close_ranges_.empty()) {
            const int index = voxels_.findPoint(frame.point_true[i]);
            if (index < 0 || !voxels_.voxels[static_cast<std::size_t>(index)].observable()) {
                continue;
            }
            const double range = static_cast<double>(frame.range_true[i]);
            for (std::size_t k = 0; k < close_ranges_.size(); ++k) {
                uint16_t& f = first_close_[k][static_cast<std::size_t>(index)];
                if (f == 0 && range <= close_ranges_[k]) {
                    f = tag;
                }
            }
        }
    }
    return fresh;
}

double CoverageTracker::coverage() const {
    return num_observable_ > 0
               ? static_cast<double>(num_hit_) / static_cast<double>(num_observable_)
               : 0.0;
}

MapCoverage measureMapCoverage(const VoxelSet& voxels, const MapQuery& query,
                               bool labelled_only) {
    MapCoverage out;
    double vacuity_sum = 0.0;
    double observed_vacuity_sum = 0.0;
    CellSample sample;
    for (const GtVoxel& v : voxels.voxels) {
        if (!v.observable() || (labelled_only && v.label == kIgnoreLabel)) {
            continue;
        }
        ++out.num_voxels;
        if (query(voxels.centre(v), sample)) {
            const double u = std::min(std::max(sample.vacuity, 0.0), 1.0);
            ++out.num_observed;
            vacuity_sum += u;
            observed_vacuity_sum += u;
        } else {
            vacuity_sum += 1.0;
        }
    }
    if (out.num_voxels > 0) {
        out.coverage = static_cast<double>(out.num_observed) / static_cast<double>(out.num_voxels);
        out.mean_vacuity = vacuity_sum / static_cast<double>(out.num_voxels);
    }
    if (out.num_observed > 0) {
        out.mean_observed_vacuity = observed_vacuity_sum / static_cast<double>(out.num_observed);
    }
    return out;
}

MapCoverageCounter::MapCoverageCounter(const VoxelSet& voxels)
    : voxels_(voxels), place_(voxels.size(), -1) {
    int32_t next = 0;
    for (std::size_t i = 0; i < voxels.size(); ++i) {
        if (voxels.voxels[i].observable()) {
            place_[i] = next++;
        }
    }
    vacuity_.assign(static_cast<std::size_t>(next), -1.0);
}

void MapCoverageCounter::ask(const MapQuery& query, const GtVoxel& voxel, double& vacuity) const {
    CellSample sample;
    vacuity = query(voxels_.centre(voxel), sample) ? std::min(std::max(sample.vacuity, 0.0), 1.0)
                                                   : -1.0;
}

void MapCoverageCounter::reset(const MapQuery& query) {
    for (std::size_t i = 0; i < place_.size(); ++i) {
        if (place_[i] >= 0) {
            ask(query, voxels_.voxels[i], vacuity_[static_cast<std::size_t>(place_[i])]);
        }
    }
}

void MapCoverageCounter::update(const MapQuery& query, const Eigen::Vector3d* first,
                                const Eigen::Vector3d* last) {
    for (; first != last; ++first) {
        const int i = voxels_.findPoint(*first);
        if (i >= 0 && place_[static_cast<std::size_t>(i)] >= 0) {
            ask(query, voxels_.voxels[static_cast<std::size_t>(i)],
                vacuity_[static_cast<std::size_t>(place_[static_cast<std::size_t>(i)])]);
        }
    }
}

MapCoverage MapCoverageCounter::coverage() const {
    MapCoverage out;
    double vacuity_sum = 0.0;
    double observed_vacuity_sum = 0.0;
    for (const double u : vacuity_) {
        if (u >= 0.0) {
            ++out.num_observed;
            vacuity_sum += u;
            observed_vacuity_sum += u;
        } else {
            vacuity_sum += 1.0;
        }
    }
    out.num_voxels = vacuity_.size();
    if (out.num_voxels > 0) {
        out.coverage = static_cast<double>(out.num_observed) / static_cast<double>(out.num_voxels);
        out.mean_vacuity = vacuity_sum / static_cast<double>(out.num_voxels);
    }
    if (out.num_observed > 0) {
        out.mean_observed_vacuity = observed_vacuity_sum / static_cast<double>(out.num_observed);
    }
    return out;
}

// =============================================================================
// Curves over path length
// =============================================================================

double pathAverage(const std::vector<double>& length, const std::vector<double>& value,
                   double budget, double initial_value) {
    const std::size_t n = std::min(length.size(), value.size());
    if (n == 0 || !(budget > 0.0)) {
        return initial_value;
    }
    double area = 0.0;
    if (length[0] > 0.0) {
        area += initial_value * std::min(length[0], budget);
    }
    for (std::size_t i = 1; i < n; ++i) {
        const double a = length[i - 1];
        const double b = std::max(length[i], a);
        if (a >= budget) {
            break;
        }
        if (b <= a) {
            continue;  // a jump: no width
        }
        if (b <= budget) {
            area += 0.5 * (value[i - 1] + value[i]) * (b - a);
        } else {
            const double at_budget =
                value[i - 1] + (value[i] - value[i - 1]) * (budget - a) / (b - a);
            area += 0.5 * (value[i - 1] + at_budget) * (budget - a);
        }
    }
    if (length[n - 1] < budget) {
        area += value[n - 1] * (budget - std::max(length[n - 1], 0.0));
    }
    return area / budget;
}

double valueAtLength(const std::vector<double>& length, const std::vector<double>& value,
                     double at, double initial_value) {
    const std::size_t n = std::min(length.size(), value.size());
    if (n == 0 || at < length[0]) {
        return initial_value;
    }
    if (at >= length[n - 1]) {
        return value[n - 1];
    }
    // Last sample with length <= at.
    std::size_t i = 0;
    while (i + 1 < n && length[i + 1] <= at) {
        ++i;
    }
    const double a = length[i];
    const double b = length[i + 1];
    if (b <= a) {
        return value[i];
    }
    return value[i] + (value[i + 1] - value[i]) * (at - a) / (b - a);
}

double firstLengthReaching(const std::vector<double>& length, const std::vector<double>& value,
                           double threshold) {
    const std::size_t n = std::min(length.size(), value.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (value[i] < threshold) {
            continue;
        }
        if (i == 0 || length[i] <= length[i - 1] || value[i] <= value[i - 1]) {
            return length[i];
        }
        // Linear interpolation inside the step that crosses the threshold.
        const double f = (threshold - value[i - 1]) / (value[i] - value[i - 1]);
        return length[i - 1] + std::min(std::max(f, 0.0), 1.0) * (length[i] - length[i - 1]);
    }
    return -1.0;
}

// =============================================================================
// Semantic evaluation (hesfm_benchmark accumulator)
// =============================================================================

void EvalAccumulator::init(int num_classes) {
    C = num_classes;
    confusion.assign(static_cast<std::size_t>(C) * C, 0);
    unobserved_gt.assign(static_cast<std::size_t>(C), 0);
    ece_conf_sum.fill(0.0);
    ece_correct.fill(0);
    ece_n.fill(0);
    vac_pos.assign(kScoreBins, 0);
    vac_neg.assign(kScoreBins, 0);
    conf_pos.assign(kScoreBins, 0);
    conf_neg.assign(kScoreBins, 0);
    vac_correct_sum = vac_wrong_sum = conf_correct_sum = conf_wrong_sum = 0.0;
    brier_1mu_sum = brier_maxprob_sum = 0.0;
    n_correct = n_wrong = 0;
}

int EvalAccumulator::scoreBin(double s) {
    if (!(s >= 0.0)) {
        s = 0.0;
    }
    if (s > 1.0) {
        s = 1.0;
    }
    const int b = static_cast<int>(s * kScoreBins);
    return std::min(b, kScoreBins - 1);
}

void EvalAccumulator::addObserved(int gt, int pred, double confidence, double vacuity,
                                  double conflict) {
    const bool correct = (gt == pred);
    confusion[static_cast<std::size_t>(gt) * C + pred]++;
    // ECE on the map cell's confidence of its predicted class.
    const double cf = std::min(std::max(confidence, 0.0), 1.0);
    const int eb = std::min(static_cast<int>(cf * kEceBins), kEceBins - 1);
    ece_conf_sum[eb] += cf;
    ece_correct[eb] += correct ? 1 : 0;
    ece_n[eb]++;
    // Brier scores (Conf = 1 - u; and Conf = max class probability).
    const double y = correct ? 1.0 : 0.0;
    const double vac = std::min(std::max(vacuity, 0.0), 1.0);
    brier_1mu_sum += (y - (1.0 - vac)) * (y - (1.0 - vac));
    brier_maxprob_sum += (y - cf) * (y - cf);
    // Misclassification-detection histograms (positive = wrong prediction).
    if (correct) {
        vac_neg[scoreBin(vacuity)]++;
        conf_neg[scoreBin(conflict)]++;
        vac_correct_sum += vacuity;
        conf_correct_sum += conflict;
        n_correct++;
    } else {
        vac_pos[scoreBin(vacuity)]++;
        conf_pos[scoreBin(conflict)]++;
        vac_wrong_sum += vacuity;
        conf_wrong_sum += conflict;
        n_wrong++;
    }
}

void EvalAccumulator::merge(const EvalAccumulator& o) {
    for (std::size_t i = 0; i < confusion.size(); ++i) {
        confusion[i] += o.confusion[i];
    }
    for (int c = 0; c < C; ++c) {
        unobserved_gt[c] += o.unobserved_gt[c];
    }
    for (int b = 0; b < kEceBins; ++b) {
        ece_conf_sum[b] += o.ece_conf_sum[b];
        ece_correct[b] += o.ece_correct[b];
        ece_n[b] += o.ece_n[b];
    }
    for (int b = 0; b < kScoreBins; ++b) {
        vac_pos[b] += o.vac_pos[b];
        vac_neg[b] += o.vac_neg[b];
        conf_pos[b] += o.conf_pos[b];
        conf_neg[b] += o.conf_neg[b];
    }
    vac_correct_sum += o.vac_correct_sum;
    vac_wrong_sum += o.vac_wrong_sum;
    conf_correct_sum += o.conf_correct_sum;
    conf_wrong_sum += o.conf_wrong_sum;
    brier_1mu_sum += o.brier_1mu_sum;
    brier_maxprob_sum += o.brier_maxprob_sum;
    n_correct += o.n_correct;
    n_wrong += o.n_wrong;
}

long long EvalAccumulator::unobserved() const {
    return std::accumulate(unobserved_gt.begin(), unobserved_gt.end(), 0LL);
}

double auprcFromHistogram(const std::vector<long long>& pos, const std::vector<long long>& neg) {
    const long long P = std::accumulate(pos.begin(), pos.end(), 0LL);
    if (P == 0) {
        return kNaN;
    }
    long long tp = 0;
    long long fp = 0;
    double prev_recall = 0.0;
    double prev_precision = 1.0;
    double area = 0.0;
    for (int b = kScoreBins - 1; b >= 0; --b) {
        if (pos[b] == 0 && neg[b] == 0) {
            continue;
        }
        tp += pos[b];
        fp += neg[b];
        const double recall = static_cast<double>(tp) / static_cast<double>(P);
        const double precision = static_cast<double>(tp) / static_cast<double>(tp + fp);
        area += (recall - prev_recall) * 0.5 * (precision + prev_precision);
        prev_recall = recall;
        prev_precision = precision;
    }
    return area;
}

double averagePrecisionFromHistogram(const std::vector<long long>& pos,
                                     const std::vector<long long>& neg) {
    const long long P = std::accumulate(pos.begin(), pos.end(), 0LL);
    if (P == 0) {
        return kNaN;
    }
    const std::size_t bins = std::min(pos.size(), neg.size());
    long long tp = 0;
    long long fp = 0;
    double prev_recall = 0.0;
    double ap = 0.0;
    for (std::size_t k = bins; k-- > 0;) {  // highest score first
        if (pos[k] == 0 && neg[k] == 0) {
            continue;
        }
        tp += pos[k];
        fp += neg[k];
        const double recall = static_cast<double>(tp) / static_cast<double>(P);
        const double precision = static_cast<double>(tp) / static_cast<double>(tp + fp);
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
    }
    return ap;
}

EvalMetrics computeEvalMetrics(const EvalAccumulator& a, bool count_unobserved,
                               const std::set<int>& excl) {
    const int C = a.C;
    EvalMetrics m;
    m.miou = m.miou_excl = m.miou_protocol = kNaN;
    m.acc = m.ece = m.brier_1mu = m.brier_maxprob = kNaN;
    m.auprc_vacuity = m.auprc_conflict = m.misclass_rate = kNaN;
    m.ap_vacuity = kNaN;
    m.vac_correct = m.vac_wrong = m.conf_correct = m.conf_wrong = kNaN;
    m.iou.assign(static_cast<std::size_t>(C), kNaN);
    std::vector<long long> tp(C, 0), fp(C, 0), fn(C, 0), gt_total(C, 0);
    long long correct = 0;
    long long total_obs = 0;
    for (int g = 0; g < C; ++g) {
        for (int p = 0; p < C; ++p) {
            const long long v = a.confusion[static_cast<std::size_t>(g) * C + p];
            total_obs += v;
            gt_total[g] += v;
            if (g == p) {
                tp[g] += v;
                correct += v;
            } else {
                fn[g] += v;
                fp[p] += v;
            }
        }
        gt_total[g] += a.unobserved_gt[g];
        if (count_unobserved) {
            fn[g] += a.unobserved_gt[g];
        }
    }
    const long long denom = count_unobserved ? total_obs + a.unobserved() : total_obs;
    m.confusion = a.confusion;
    m.unobserved_gt = a.unobserved_gt;
    m.n_observed = total_obs;
    m.n_unobserved = a.unobserved();
    m.n_points = denom;
    m.acc = denom > 0 ? static_cast<double>(correct) / static_cast<double>(denom) : kNaN;

    double sum = 0;
    double sum_excl = 0;
    double sum_proto = 0;
    int n = 0;
    int n_excl = 0;
    int n_proto = 0;
    for (int c = 0; c < C; ++c) {
        const long long u = tp[c] + fp[c] + fn[c];
        if (u > 0) {
            m.iou[c] = static_cast<double>(tp[c]) / static_cast<double>(u);
        }
        const bool in_protocol = !excl.count(c);
        if (in_protocol) {
            m.miou_classes.push_back(c);
            ++n_proto;
            sum_proto += std::isfinite(m.iou[c]) ? m.iou[c] : 0.0;
            if (gt_total[c] == 0) {
                m.miou_missing.push_back(c);
            }
        }
        if (gt_total[c] > 0 && std::isfinite(m.iou[c])) {
            sum += m.iou[c];
            n++;
            if (in_protocol) {
                sum_excl += m.iou[c];
                n_excl++;
            }
        }
    }
    m.miou = n > 0 ? sum / n : kNaN;
    m.miou_excl = n_excl > 0 ? sum_excl / n_excl : kNaN;
    m.miou_protocol = n_proto > 0 ? sum_proto / n_proto : kNaN;
    m.miou_protocol_complete = (n_proto > 0) && m.miou_missing.empty();
    m.n_classes_averaged = n;
    m.n_classes_averaged_excl = n_excl;

    if (total_obs > 0) {
        double ece = 0.0;
        for (int b = 0; b < kEceBins; ++b) {
            if (a.ece_n[b] == 0) {
                continue;
            }
            const double acc_b = static_cast<double>(a.ece_correct[b]) / a.ece_n[b];
            const double conf_b = a.ece_conf_sum[b] / a.ece_n[b];
            ece += (static_cast<double>(a.ece_n[b]) / total_obs) * std::fabs(acc_b - conf_b);
        }
        m.ece = ece;
        m.misclass_rate = static_cast<double>(a.n_wrong) / total_obs;
        m.brier_1mu = a.brier_1mu_sum / total_obs;
        m.brier_maxprob = a.brier_maxprob_sum / total_obs;
    }
    m.auprc_vacuity = auprcFromHistogram(a.vac_pos, a.vac_neg);
    m.auprc_conflict = auprcFromHistogram(a.conf_pos, a.conf_neg);
    m.ap_vacuity = averagePrecisionFromHistogram(a.vac_pos, a.vac_neg);
    if (a.n_correct > 0) {
        m.vac_correct = a.vac_correct_sum / a.n_correct;
        m.conf_correct = a.conf_correct_sum / a.n_correct;
    }
    if (a.n_wrong > 0) {
        m.vac_wrong = a.vac_wrong_sum / a.n_wrong;
        m.conf_wrong = a.conf_wrong_sum / a.n_wrong;
    }
    return m;
}

std::string evalMetricsJson(const EvalMetrics& m) {
    const auto intToString = [](int v) { return std::to_string(v); };
    std::ostringstream o;
    o << "{"
      << "\"iou\": " << jsonList(m.iou, jsonNumber) << ", "
      << "\"miou\": " << jsonNumber(m.miou) << ", "
      << "\"miou_excl_unpaved\": " << jsonNumber(m.miou_excl) << ", "
      << "\"miou_protocol\": " << jsonNumber(m.miou_protocol) << ", "
      << "\"miou_protocol_complete\": " << (m.miou_protocol_complete ? "true" : "false") << ", "
      << "\"miou_protocol_classes\": " << jsonList(m.miou_classes, intToString) << ", "
      << "\"miou_protocol_missing\": " << jsonList(m.miou_missing, intToString) << ", "
      << "\"n_classes_averaged\": " << m.n_classes_averaged << ", "
      << "\"n_classes_averaged_excl\": " << m.n_classes_averaged_excl << ", "
      << "\"miou_convention\": \"miou = classes present in the evaluated GT; "
         "miou_excl_unpaved = the same restricted to miou_protocol_classes; "
         "miou_protocol = all miou_protocol_classes with an absent class counted 0\", "
      << "\"acc\": " << jsonNumber(m.acc) << ", "
      << "\"ece\": " << jsonNumber(m.ece) << ", "
      << "\"brier_1mu\": " << jsonNumber(m.brier_1mu) << ", "
      << "\"brier_maxprob\": " << jsonNumber(m.brier_maxprob) << ", "
      << "\"auprc_vacuity\": " << jsonNumber(m.auprc_vacuity) << ", "
      << "\"auprc_conflict\": " << jsonNumber(m.auprc_conflict) << ", "
      << "\"ap_vacuity\": " << jsonNumber(m.ap_vacuity) << ", "
      << "\"misclass_rate\": " << jsonNumber(m.misclass_rate) << ", "
      << "\"vacuity_correct_mean\": " << jsonNumber(m.vac_correct) << ", "
      << "\"vacuity_wrong_mean\": " << jsonNumber(m.vac_wrong) << ", "
      << "\"conflict_correct_mean\": " << jsonNumber(m.conf_correct) << ", "
      << "\"conflict_wrong_mean\": " << jsonNumber(m.conf_wrong) << ", "
      << "\"n_points\": " << jsonInt(m.n_points) << ", "
      << "\"n_observed\": " << jsonInt(m.n_observed) << ", "
      << "\"n_unobserved\": " << jsonInt(m.n_unobserved) << ", "
      << "\"confusion\": " << jsonList(m.confusion, jsonInt) << ", "
      << "\"unobserved_gt\": " << jsonList(m.unobserved_gt, jsonInt) << ", "
      << "\"confusion_layout\": \"row-major gt*C+pred over observed queries; pool "
         "these across episodes, add unobserved_gt to each class fn, then compute IoU once\""
      << "}";
    return o.str();
}

void evaluateVoxels(const VoxelSet& voxels, const std::set<int>& scored_classes,
                    const MapQuery& query, EvalAccumulator& acc, VoxelEvalCounts* counts) {
    VoxelEvalCounts local;
    CellSample sample;
    for (const GtVoxel& v : voxels.voxels) {
        if (!v.observable()) {
            continue;
        }
        if (v.label >= acc.C || scored_classes.count(v.label) == 0) {
            ++local.not_scored_class;
            continue;
        }
        if (!v.consistent()) {
            ++local.not_consistent;
            continue;
        }
        ++local.queries;
        if (query(voxels.centre(v), sample) && sample.pred_class >= 0 &&
            sample.pred_class < acc.C) {
            ++local.observed;
            acc.addObserved(v.label, sample.pred_class, sample.confidence, sample.vacuity,
                            sample.conflict);
        } else {
            acc.addUnobserved(v.label);
        }
    }
    if (counts != nullptr) {
        *counts = local;
    }
}

}  // namespace helix_sim
