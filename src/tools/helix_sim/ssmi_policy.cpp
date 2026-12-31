/**
 * @file ssmi_policy.cpp
 * @brief SSMI exploration baseline (Asgharivaskasi and Atanasov, IEEE T-RO
 *        2023, arXiv 2112.04063) for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/ssmi_policy.h"

#include "helix_sim/executor.h"
#include "helix_sim/layers.h"
#include "helix_sim/navgrid.h"

#include "hesfm/helix_occupancy.h"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace helix_sim {

// =============================================================================
// Information kernel
// =============================================================================

namespace ssmi {

namespace {

double logSumExp(const double* v, int n) {
    double m = v[0];
    for (int i = 1; i < n; ++i) {
        m = std::max(m, v[i]);
    }
    if (!std::isfinite(m)) {
        return m;
    }
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += std::exp(v[i] - m);
    }
    return m + std::log(s);
}

}  // namespace

void increment(int slot, int slots, const Increments& inc, double* out) {
    out[0] = 0.0;
    for (int k = 1; k <= slots; ++k) {
        out[k] = inc.phi;
    }
    if (slot >= 1 && slot <= slots) {
        out[slot] = inc.psi;
    }
}

double fPaper(const double* phi, const double* h, int dim) {
    double post[kMaxSlots + 1];
    for (int i = 0; i < dim; ++i) {
        post[i] = phi[i] + h[i];
    }
    const double lse_h = logSumExp(h, dim);
    const double lse_post = logSumExp(post, dim);
    double dot = 0.0;
    for (int i = 0; i < dim; ++i) {
        dot += phi[i] * std::exp(post[i] - lse_post);
    }
    return lse_h - lse_post + dot;
}

void fRelease(const double* chi, int slots, const Increments& inc, double* out) {
    const int dim = slots + 1;
    double l[kMaxSlots + 1][kMaxSlots + 1];
    double e[kMaxSlots + 1][kMaxSlots + 1];
    double row_sum[kMaxSlots + 1];
    for (int j = 0; j < dim; ++j) {
        increment(j < slots ? j + 1 : 0, slots, inc, l[j]);
        row_sum[j] = 0.0;
        for (int c = 0; c < dim; ++c) {
            e[j][c] = std::exp(chi[c] + l[j][c]);
            row_sum[j] += e[j][c];
        }
    }
    double sum_exp_chi = 0.0;
    for (int c = 0; c < dim; ++c) {
        sum_exp_chi += std::exp(chi[c]);
    }
    // numpy: exp_term / np.sum(exp_term, axis=1) divides entry [j, c] by the
    // sum of ROW c (the (dim,) row sums broadcast along the columns).
    for (int j = 0; j < dim; ++j) {
        double value = std::log(sum_exp_chi * e[j][0] / row_sum[0]);
        for (int c = 1; c < dim; ++c) {
            value += e[j][c] / row_sum[c] * l[j][c];
        }
        out[j] = value;
    }
}

CellTerms cellTerms(const double* chi, int slots, const Increments& inc, Kernel kernel) {
    CellTerms t;
    t.slots = std::max(1, std::min(slots, kMaxSlots));
    const int dim = t.slots + 1;
    double e[kMaxSlots + 1];
    double s = 0.0;  // sum_k exp(chi_k - chi_0), chi_0 = 0
    for (int k = 1; k < dim; ++k) {
        e[k] = std::exp(chi[k] - chi[0]);
        s += e[k];
    }
    t.pi[0] = 1.0 / (1.0 + s);
    for (int k = 1; k < dim; ++k) {
        t.pi[k] = e[k] / (1.0 + s);
    }
    t.one_minus_pi0 = s / (1.0 + s);
    t.log_pi0 = -std::log1p(s);
    double buf[kMaxSlots + 1];
    if (kernel == Kernel::PAPER) {
        for (int k = 1; k < dim; ++k) {
            increment(k, t.slots, inc, buf);
            t.f_hit[k - 1] = fPaper(buf, chi, dim);
        }
        increment(0, t.slots, inc, buf);
        t.f_free = fPaper(buf, chi, dim);
    } else {
        fRelease(chi, t.slots, inc, buf);
        for (int k = 1; k < dim; ++k) {
            t.f_hit[k - 1] = buf[k - 1];
        }
        t.f_free = buf[t.slots];
    }
    return t;
}

void runSums(const CellTerms& terms, int width, double& s0, double& s1) {
    const double w = static_cast<double>(width);
    const double r = terms.one_minus_pi0;
    if (r < kLimitForm) {
        // q = 1 - r -> 1: sum q^j = w - r w (w-1) / 2 + O(r^2),
        // sum j q^j = w (w-1) / 2 - r (w-1) w (2w-1) / 6 + O(r^2).
        s0 = w - r * w * (w - 1.0) / 2.0;
        s1 = w * (w - 1.0) / 2.0 - r * (w - 1.0) * w * (2.0 * w - 1.0) / 6.0;
        return;
    }
    const double q = terms.pi[0];
    const double qw = std::exp(w * terms.log_pi0);
    const double a = -std::expm1(w * terms.log_pi0);  // 1 - q^w without cancellation
    s0 = a / r;
    // ((w-1) q^(w+1) - w q^w + q) / (1-q)^2 written as (q (1 - q^w) - w r q^w) / r^2.
    s1 = (q * a - w * r * qw) / (r * r);
}

void RayInformation::add(const CellTerms& terms, int width) {
    if (width <= 0) {
        return;
    }
    double s0 = 0.0;
    double s1 = 0.0;
    runSums(terms, width, s0, s1);
    double sum = 0.0;
    for (int k = 0; k < terms.slots; ++k) {
        // rho(q, k) Theta(q, k) of Eq. 15 without the pass factor.
        sum += terms.pi[k + 1] * ((free_ + terms.f_hit[k]) * s0 + terms.f_free * s1);
    }
    total_ += pass_ * sum;
    pass_ *= std::exp(static_cast<double>(width) * terms.log_pi0);
    free_ += static_cast<double>(width) * terms.f_free;
}

void RayInformation::pass(const CellTerms& terms, int width) {
    if (width <= 0) {
        return;
    }
    pass_ *= std::exp(static_cast<double>(width) * terms.log_pi0);
    free_ += static_cast<double>(width) * terms.f_free;
}

double rayInformationSrle(const std::vector<Run>& runs, int slots, const Increments& inc,
                          Kernel kernel) {
    RayInformation ray;
    for (const Run& run : runs) {
        ray.add(cellTerms(run.second.data(), slots, inc, kernel), run.first);
    }
    return ray.value();
}

double rayInformationCells(const std::vector<std::vector<double>>& cells, int slots,
                           const Increments& inc, Kernel kernel, int blind) {
    // Eq. 13 term by term: p(n, k) C(n, k), with its own softmax and f.
    const int dim = slots + 1;
    double total = 0.0;
    double pass = 1.0;
    double free_info = 0.0;
    double buf[kMaxSlots + 1];
    double f_rows[kMaxSlots + 1];
    int index = 0;
    for (const std::vector<double>& h : cells) {
        const double lse = logSumExp(h.data(), dim);
        if (kernel == Kernel::RELEASE) {
            fRelease(h.data(), slots, inc, f_rows);
        }
        const bool can_hit = index++ >= blind;
        for (int k = 1; can_hit && k < dim; ++k) {
            double f_hit = 0.0;
            if (kernel == Kernel::PAPER) {
                increment(k, slots, inc, buf);
                f_hit = fPaper(buf, h.data(), dim);
            } else {
                f_hit = f_rows[k - 1];
            }
            total += pass * std::exp(h[static_cast<std::size_t>(k)] - lse) * (free_info + f_hit);
        }
        pass *= std::exp(h[0] - lse);
        if (kernel == Kernel::PAPER) {
            increment(0, slots, inc, buf);
            free_info += fPaper(buf, h.data(), dim);
        } else {
            free_info += f_rows[slots];
        }
    }
    return total;
}

double scaleOccupancy(double log_odds, double lo, double hi) {
    double s = 0.0;
    if (log_odds < 0.0) {
        s = lo < 0.0 ? kClampLogOdds * log_odds / -lo : -kClampLogOdds;
    } else {
        s = hi > 0.0 ? kClampLogOdds * log_odds / hi : kClampLogOdds;
    }
    return std::min(std::max(s, -kClampLogOdds), kClampLogOdds);
}

void unknownChi(int slots, double* chi) {
    chi[0] = 0.0;
    for (int k = 1; k <= slots; ++k) {
        chi[k] = kUnknownSlot;
    }
}

void occupancyChi(double s, int slots, double* chi) {
    chi[0] = 0.0;
    const double value = s - std::log(static_cast<double>(slots));
    for (int k = 1; k <= slots; ++k) {
        chi[k] = value;
    }
}

void semanticChi(double s, const double* pmf, int slots, double* chi) {
    chi[0] = 0.0;
    for (int k = 1; k <= slots; ++k) {
        const double p = pmf[k - 1];
        const double value = p > 0.0 ? s + std::log(p) : -kClampLogOdds;
        chi[k] = std::min(std::max(value, -kClampLogOdds), kClampLogOdds);
    }
}

namespace {

/// Hull of the released default footprint, tricky_circle [m]
/// (footprint_points.py get_tricky_circular_footprint).
constexpr double kTrickyCircle[17][2] = {
    {0.22674791, 0.0},         {0.22129365, 0.14978179},  {0.21026903, 0.17772615},
    {0.13216534, 0.22714073},  {0.07048001, 0.22728987},  {-0.06165067, 0.2245},
    {-0.12432992, 0.2102427},  {-0.23903614, 0.16096445}, {-0.241, 0.15896477},
    {-0.241, -0.15896477},     {-0.23903614, -0.16096445}, {-0.12432992, -0.2102427},
    {-0.06165067, -0.2245},    {0.07048001, -0.22728987}, {0.13216534, -0.22714073},
    {0.21026903, -0.17772615}, {0.22129365, -0.14978179}};

}  // namespace

int releasedMaskRadius(double resolution) {
    // The first precomputed hull is the one of angle -pi: points.dot(R(-pi)),
    // R(a) = [[cos a, -sin a], [sin a, cos a]]; then ceil per coordinate in
    // pixels, the largest norm, ceil, + 1.
    const double c = std::cos(-M_PI);
    const double s = std::sin(-M_PI);
    double largest = 0.0;
    for (const auto& p : kTrickyCircle) {
        const double u = std::ceil((p[0] * c + p[1] * s) / resolution);
        const double v = std::ceil((-p[0] * s + p[1] * c) / resolution);
        largest = std::max(largest, std::sqrt(u * u + v * v));
    }
    return static_cast<int>(std::ceil(largest)) + 1;
}

double releasedGoalTolerance() {
    return releasedMaskRadius(kReleasedMapResolution) * kReleasedMapResolution;
}

double releasedRobotDisc() {
    return (releasedMaskRadius(kReleasedMapResolution) + 1) * kReleasedMapResolution;
}

int releasedRobotDiscCells(double resolution) {
    return static_cast<int>(std::lround(releasedRobotDisc() / resolution));
}

}  // namespace ssmi

// =============================================================================
// Helpers
// =============================================================================

namespace {

constexpr double kTickEps = 1e-9;  ///< [s] the executor's kTimeEps
constexpr double kArcEps = 1e-6;   ///< [m] the executor's kArcEps
constexpr uint8_t kUnknownCell = 0;
constexpr uint8_t kFreeCell = 1;
constexpr uint8_t kOccupiedCell = 2;  // occupied > free > unknown: a projection is a max

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

/// Six significant digits, for values from 1e-9 to 1e9 (information, scores).
std::string general(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", value);
    return buf;
}

bool parseNumber(const std::string& text, double& value) {
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return !text.empty() && !std::isspace(static_cast<unsigned char>(text[0])) &&
           end != nullptr && *end == '\0' && std::isfinite(value);
}

int floorDiv(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

const char* selectName(SsmiSelect select) {
    return select == SsmiSelect::RELEASE ? "release" : "paper";
}

const char* costName(SsmiCost cost) { return cost == SsmiCost::TIME ? "time" : "length"; }

/// Point at arc length `s` of a polyline (clamped to its ends), as the executor.
Eigen::Vector2d pointAtArc(const std::vector<Eigen::Vector2d>& waypoints, double s) {
    if (waypoints.empty()) {
        return Eigen::Vector2d::Zero();
    }
    double walked = 0.0;
    for (std::size_t i = 1; i < waypoints.size(); ++i) {
        const double seg = (waypoints[i] - waypoints[i - 1]).norm();
        if (seg > 0.0 && s <= walked + seg) {
            const double t = std::max(0.0, (s - walked) / seg);
            return waypoints[i - 1] + t * (waypoints[i] - waypoints[i - 1]);
        }
        walked += seg;
    }
    return waypoints.back();
}

// -----------------------------------------------------------------------------
// The flight-band projection (2D grids)
// -----------------------------------------------------------------------------

struct BandGrids {
    double res = 0.1;   ///< fine cell = voxel column [m]
    int ratio = 5;      ///< fine cells per frontier cell
    int x0 = 0, y0 = 0; ///< voxel key of fine cell (0, 0); multiples of ratio
    cv::Mat fine;       ///< CV_8U, rows = y, cols = x
    cv::Mat coarse;     ///< CV_8U, the frontier grid
    std::size_t band_voxels = 0;

    double fineX(int col) const { return (x0 + col + 0.5) * res; }
    double fineY(int row) const { return (y0 + row + 0.5) * res; }
    double coarseX(int col) const { return (x0 / ratio + col + 0.5) * res * ratio; }
    double coarseY(int row) const { return (y0 / ratio + row + 0.5) * res * ratio; }
    int fineCol(double x) const { return static_cast<int>(std::floor(x / res)) - x0; }
    int fineRow(double y) const { return static_cast<int>(std::floor(y / res)) - y0; }
};

/// Every voxel whose centre is in [z_lo, z_hi] projected onto its column:
/// occupied if one voxel is occupied, else free if one is free, else unknown;
/// the frontier grid takes the same maximum over ratio x ratio columns.
BandGrids projectBand(const hesfm::HelixOccupancy& occupancy, double z_lo, double z_hi, int ratio,
                      const RobotPose& robot) {
    BandGrids g;
    g.res = occupancy.resolution();
    g.ratio = std::max(1, ratio);
    const float threshold = occupancy.config().occupied_threshold;
    const hesfm::HelixVoxelKey rk = occupancy.keyOf(Eigen::Vector3d(robot.x, robot.y, robot.z));
    int min_x = rk.x, max_x = rk.x, min_y = rk.y, max_y = rk.y;
    const auto inBand = [&](const hesfm::HelixVoxelKey& k) {
        const double z = (k.z + 0.5) * g.res;
        return z >= z_lo - 1e-9 && z <= z_hi + 1e-9;
    };
    occupancy.forEachVoxel([&](const hesfm::HelixVoxelKey& key, float) {
        if (!inBand(key)) {
            return;
        }
        ++g.band_voxels;
        min_x = std::min(min_x, key.x);
        max_x = std::max(max_x, key.x);
        min_y = std::min(min_y, key.y);
        max_y = std::max(max_y, key.y);
    });
    // Two frontier cells of unknown around the known band.
    const int margin = 2 * g.ratio;
    g.x0 = floorDiv(min_x - margin, g.ratio) * g.ratio;
    g.y0 = floorDiv(min_y - margin, g.ratio) * g.ratio;
    const int x1 = (floorDiv(max_x + margin, g.ratio) + 1) * g.ratio;
    const int y1 = (floorDiv(max_y + margin, g.ratio) + 1) * g.ratio;
    g.fine = cv::Mat::zeros(y1 - g.y0, x1 - g.x0, CV_8U);
    occupancy.forEachVoxel([&](const hesfm::HelixVoxelKey& key, float value) {
        if (!inBand(key)) {
            return;
        }
        uint8_t& cell = g.fine.at<uint8_t>(key.y - g.y0, key.x - g.x0);
        cell = std::max(cell, value > threshold ? kOccupiedCell : kFreeCell);
    });
    g.coarse = cv::Mat::zeros(g.fine.rows / g.ratio, g.fine.cols / g.ratio, CV_8U);
    for (int r = 0; r < g.fine.rows; ++r) {
        const uint8_t* row = g.fine.ptr<uint8_t>(r);
        uint8_t* out = g.coarse.ptr<uint8_t>(r / g.ratio);
        for (int c = 0; c < g.fine.cols; ++c) {
            uint8_t& cell = out[c / g.ratio];
            cell = std::max(cell, row[c]);
        }
    }
    return g;
}

/// cleanup_map_for_planning of the released planner: free space closed with
/// 2 dilations + 2 erosions of a 3 x 3 cross, occupied cells put back.
void closeFreeSpace(cv::Mat& grid, const cv::Mat& cross) {
    cv::Mat free_mask = grid == kFreeCell;
    const cv::Mat occupied = grid == kOccupiedCell;
    cv::dilate(free_mask, free_mask, cross, cv::Point(-1, -1), 2);
    cv::erode(free_mask, free_mask, cross, cv::Point(-1, -1), 2);
    grid.setTo(kFreeCell, free_mask);
    grid.setTo(kOccupiedCell, occupied);
}

/// draw_circumscribed of the released planner: the robot disc is free.
void clearRobotDisc(cv::Mat& grid, int col, int row, int radius) {
    cv::circle(grid, cv::Point(col, row), radius, cv::Scalar(kFreeCell), cv::FILLED);
}

// -----------------------------------------------------------------------------
// Log-odds of the voxels a ray crosses
// -----------------------------------------------------------------------------

using HitSet = std::unordered_set<hesfm::HelixVoxelKey, hesfm::HelixVoxelKeyHash>;

/// Lazily filled table: voxel key -> entry (one CellTerms per distinct chi).
/// Entry 0 is the unknown voxel; occupancy-only voxels share an entry per
/// log-odds value; a hit voxel with a class PMF has its own. It also holds
/// the owner stamps of Eq. 12 (which kept ray of which frame used a voxel).
class VoxelTable {
public:
    VoxelTable(const hesfm::HelixOccupancy& occupancy, const MapSnapshot* snapshot,
               const HitSet* hits, const ssmi::Increments& increments, ssmi::Kernel kernel,
               const hesfm::HelixVoxelKey& lo, const hesfm::HelixVoxelKey& hi, bool owners)
        : occupancy_(occupancy), hits_(hits), increments_(increments), kernel_(kernel), lo_(lo) {
        nx_ = hi.x - lo.x + 1;
        ny_ = hi.y - lo.y + 1;
        nz_ = hi.z - lo.z + 1;
        cells_.assign(static_cast<std::size_t>(nx_) * ny_ * nz_, -1);
        if (owners) {
            owner_.assign(cells_.size(), -1);
        }
        double chi[ssmi::kSlots + 1];
        ssmi::unknownChi(ssmi::kSlots, chi);
        terms_.push_back(ssmi::cellTerms(chi, ssmi::kSlots, increments_, kernel_));
        if (snapshot != nullptr && hits != nullptr && !hits->empty()) {
            buildSemantic(*snapshot, hi);
        }
    }

    /// Index in the box, -1 outside it (the box holds every ray).
    int index(const hesfm::HelixVoxelKey& key) const {
        const int ix = key.x - lo_.x;
        const int iy = key.y - lo_.y;
        const int iz = key.z - lo_.z;
        if (ix < 0 || iy < 0 || iz < 0 || ix >= nx_ || iy >= ny_ || iz >= nz_) {
            return -1;
        }
        return static_cast<int>((static_cast<std::size_t>(iz) * ny_ + iy) * nx_ + ix);
    }

    int entry(const hesfm::HelixVoxelKey& key) { return entryAt(index(key), key); }

    int entryAt(int index, const hesfm::HelixVoxelKey& key) {
        if (index < 0) {
            return compute(key);  // not cached
        }
        int32_t& slot = cells_[static_cast<std::size_t>(index)];
        if (slot < 0) {
            slot = compute(key);
        }
        return slot;
    }

    bool hasOwners() const { return !owner_.empty(); }
    int32_t owner(int index) const { return owner_[static_cast<std::size_t>(index)]; }
    void setOwner(int index, int32_t stamp) { owner_[static_cast<std::size_t>(index)] = stamp; }

    const ssmi::CellTerms& terms(int entry) const {
        return terms_[static_cast<std::size_t>(entry)];
    }
    std::size_t entries() const { return terms_.size(); }
    std::size_t semanticVoxels() const { return semantic_.size(); }

private:
    struct Pmf {
        double p[ssmi::kSlots];
    };

    /// Mean class PMF of the surface cells in each hit voxel of the box
    /// (sorted by voxel, then cell: the sums do not depend on the hash order).
    void buildSemantic(const MapSnapshot& snapshot, const hesfm::HelixVoxelKey& hi) {
        const double res = occupancy_.resolution();
        const double view_res = snapshot.view.resolution();
        const double ratio_d = res / view_res;
        const int ratio = static_cast<int>(std::lround(ratio_d));
        const bool integer = ratio >= 1 && std::fabs(ratio * view_res - res) < 1e-9;
        struct Item {
            hesfm::HelixVoxelKey parent;
            hesfm::HelixVoxelKey child;
            const MapSnapshot::ClassTop3* top;
        };
        std::vector<Item> items;
        for (const auto& kv : snapshot.class_top3) {
            hesfm::HelixVoxelKey parent;
            if (integer) {
                parent.x = floorDiv(kv.first.x, ratio);
                parent.y = floorDiv(kv.first.y, ratio);
                parent.z = floorDiv(kv.first.z, ratio);
            } else {
                parent = occupancy_.keyOf(snapshot.view.centerOf(kv.first));
            }
            if (parent.x < lo_.x || parent.y < lo_.y || parent.z < lo_.z || parent.x > hi.x ||
                parent.y > hi.y || parent.z > hi.z) {
                continue;
            }
            if (hits_->count(parent) == 0) {
                continue;  // class slots only for a voxel that was hit (compute())
            }
            items.push_back({parent, kv.first, &kv.second});
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.parent != b.parent) {
                return a.parent < b.parent;
            }
            return a.child < b.child;
        });
        std::vector<std::pair<int, double>> mass;  // class id -> summed probability
        for (std::size_t i = 0; i < items.size();) {
            std::size_t j = i;
            mass.clear();
            for (; j < items.size() && items[j].parent == items[i].parent; ++j) {
                for (int s = 0; s < 3; ++s) {
                    const int cls = items[j].top->cls[s];
                    if (cls < 0) {
                        continue;
                    }
                    auto it = std::find_if(mass.begin(), mass.end(),
                                           [cls](const std::pair<int, double>& m) {
                                               return m.first == cls;
                                           });
                    if (it == mass.end()) {
                        mass.emplace_back(cls, 0.0);
                        it = mass.end() - 1;
                    }
                    it->second += static_cast<double>(items[j].top->p[s]);
                }
            }
            const double n = static_cast<double>(j - i);
            // Top three of the mean PMF (a tie: the lower class id), then the rest.
            std::sort(mass.begin(), mass.end(),
                      [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                          if (a.second != b.second) {
                              return a.second > b.second;
                          }
                          return a.first < b.first;
                      });
            Pmf pmf;
            double top = 0.0;
            for (int s = 0; s < 3; ++s) {
                pmf.p[s] = s < static_cast<int>(mass.size()) ? mass[static_cast<std::size_t>(s)].second / n
                                                             : 0.0;
                top += pmf.p[s];
            }
            pmf.p[3] = std::max(0.0, 1.0 - top);
            semantic_.emplace(items[i].parent, pmf);
            i = j;
        }
    }

    int compute(const hesfm::HelixVoxelKey& key) {
        const float* log_odds = occupancy_.find(key);
        if (log_odds == nullptr) {
            return 0;  // never touched: SSMI's unknown voxel
        }
        const hesfm::HelixOccupancyConfig& c = occupancy_.config();
        const double s = ssmi::scaleOccupancy(static_cast<double>(*log_odds),
                                              static_cast<double>(c.log_odds_min),
                                              static_cast<double>(c.log_odds_max));
        double chi[ssmi::kSlots + 1];
        // Class slots only for a voxel that was hit (SSMI: semantics from the
        // first hit on; buildSemantic keeps only those): a free voxel never
        // hit stays occupancy-only even where the kernel spread evidence.
        const auto sem = semantic_.find(key);
        if (sem != semantic_.end()) {
            ssmi::semanticChi(s, sem->second.p, ssmi::kSlots, chi);
            terms_.push_back(ssmi::cellTerms(chi, ssmi::kSlots, increments_, kernel_));
            return static_cast<int>(terms_.size() - 1);
        }
        uint32_t bits = 0;
        std::memcpy(&bits, log_odds, sizeof(bits));
        const auto known = by_log_odds_.find(bits);
        if (known != by_log_odds_.end()) {
            return known->second;
        }
        ssmi::occupancyChi(s, ssmi::kSlots, chi);
        terms_.push_back(ssmi::cellTerms(chi, ssmi::kSlots, increments_, kernel_));
        const int index = static_cast<int>(terms_.size() - 1);
        by_log_odds_.emplace(bits, index);
        return index;
    }

    const hesfm::HelixOccupancy& occupancy_;
    const HitSet* hits_;
    ssmi::Increments increments_;
    ssmi::Kernel kernel_;
    hesfm::HelixVoxelKey lo_;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<int32_t> cells_;
    std::vector<int32_t> owner_;  ///< Eq. 12 stamps, -1 = no kept ray
    std::vector<ssmi::CellTerms> terms_;
    std::unordered_map<uint32_t, int> by_log_odds_;
    std::unordered_map<hesfm::HelixVoxelKey, Pmf, hesfm::HelixVoxelKeyHash> semantic_;
};

struct RayCounters {
    long long rays = 0;
    long long dropped = 0;  ///< removed by Eq. 12
    long long runs = 0;
    long long voxels = 0;
};

/// Eq. 12 within one move: the stamps of the move's frames are
/// [first, first + frames); `current` is the frame being scored.
struct Claim {
    int32_t first = 0;
    int32_t current = 0;
};

/// Scratch buffers of rayInformation(), reused between rays.
struct RayScratch {
    std::vector<hesfm::HelixVoxelKey> near;
    std::vector<int> touched;
};

/// Information of one ray from the sensor at `origin` along `direction`
/// (unit) to range_max. The voxels it leaves before range_min pass or block
/// it but cannot be its hit voxel. With `claim` (Eq. 12): the ray is dropped
/// (false, value 0) when a voxel it traverses from range_min on (up to
/// range_max or to the end of the run in which its pass probability falls
/// below `cutoff`, where the traversal stops) carries the stamp of an earlier
/// frame of the move; a kept ray stamps those voxels with claim->current.
bool rayInformation(VoxelTable& table, const Eigen::Vector3d& origin,
                    const Eigen::Vector3d& direction, double range_min, double range_max,
                    double resolution, double cutoff, const Claim* claim, RayScratch& scratch,
                    RayCounters& counters, double& value) {
    value = 0.0;
    ++counters.rays;
    ssmi::RayInformation ray;
    const Eigen::Vector3d near_end = origin + range_min * direction;
    // ---- origin .. range_min: pass only (the voxel holding near_end starts the far part) ----
    if (range_min > 0.0) {
        scratch.near.clear();
        hesfm::helixTraverseVoxels(origin, near_end, resolution,
                                   [&](const hesfm::HelixVoxelKey& key, double) {
                                       scratch.near.push_back(key);
                                       return true;
                                   });
        if (!scratch.near.empty()) {
            scratch.near.pop_back();
        }
        int run = -1;
        int width = 0;
        for (const hesfm::HelixVoxelKey& key : scratch.near) {
            ++counters.voxels;
            const int e = table.entry(key);
            if (e == run) {
                ++width;
                continue;
            }
            if (width > 0) {
                ray.pass(table.terms(run), width);
                ++counters.runs;
            }
            run = e;
            width = 1;
        }
        if (width > 0) {
            ray.pass(table.terms(run), width);
            ++counters.runs;
        }
        if (ray.pass() < cutoff) {
            return true;  // blocked before the camera can return anything
        }
    }
    // ---- range_min .. range_max ----
    const bool test = claim != nullptr && table.hasOwners();
    scratch.touched.clear();
    bool dropped = false;
    int run = -1;
    int width = 0;
    hesfm::helixTraverseVoxels(
        near_end, origin + range_max * direction, resolution,
        [&](const hesfm::HelixVoxelKey& key, double) {
            ++counters.voxels;
            const int index = table.index(key);
            const int e = table.entryAt(index, key);
            if (e != run) {
                if (width > 0) {
                    ray.add(table.terms(run), width);
                    ++counters.runs;
                    if (ray.pass() < cutoff) {
                        width = 0;
                        return false;
                    }
                }
                run = e;
                width = 0;
            }
            if (test && index >= 0) {
                const int32_t owner = table.owner(index);
                if (owner >= claim->first && owner < claim->current) {
                    dropped = true;  // Eq. 12: meets a kept ray of an earlier frame
                    return false;
                }
                scratch.touched.push_back(index);
            }
            ++width;
            return true;
        });
    if (dropped) {
        ++counters.dropped;
        return false;
    }
    if (width > 0) {
        ray.add(table.terms(run), width);
        ++counters.runs;
    }
    if (test) {
        for (int index : scratch.touched) {
            table.setOwner(index, claim->current);
        }
    }
    value = ray.value();
    return true;
}

/// Where the executor's frames of the move will be. Frames in time
/// (executor.h): a tick of the mission clock in (t0, t0 + duration], the
/// robot moving evenly in position and yaw after plan_time; the time budget
/// ends the move at `max_time`; no frame at the goal. Frames in distance: one
/// every frame_spacing m and one at the goal.
std::vector<SsmiFrame> moveFrames(const SsmiConfig& c, const RobotPose& robot,
                                  const std::vector<Eigen::Vector2d>& path, double length,
                                  double goal_yaw, double start_time, double max_time) {
    std::vector<SsmiFrame> frames;
    const double dyaw = wrapAngle(goal_yaw - robot.yaw);
    const auto at = [&](double share) {
        SsmiFrame f;
        const Eigen::Vector2d p = pointAtArc(path, share * length);
        f.x = p.x();
        f.y = p.y();
        f.yaw = wrapAngle(robot.yaw + share * dyaw);
        return f;
    };
    if (c.frame_period > 0.0) {
        const double moving = c.goal_overhead + length / c.speed + std::fabs(dyaw) / c.yaw_rate;
        const double full = c.plan_time + moving;
        const double duration = std::min(full, max_time);
        for (double k = std::floor((start_time + kTickEps) / c.frame_period) + 1.0;; k += 1.0) {
            const double tau = k * c.frame_period - start_time;
            if (tau > duration + kTickEps) {
                break;
            }
            const double share =
                moving > 0.0
                    ? std::min(std::max((std::min(tau, duration) - c.plan_time) / moving, 0.0), 1.0)
                    : 1.0;
            frames.push_back(at(share));
        }
        return frames;
    }
    if (c.frame_spacing > 0.0) {
        for (int k = 1;; ++k) {
            const double s = k * c.frame_spacing;
            if (s >= length - kArcEps) {
                break;
            }
            frames.push_back(at(length > 0.0 ? s / length : 1.0));
        }
    }
    SsmiFrame goal;
    goal.x = path.back().x();
    goal.y = path.back().y();
    goal.yaw = wrapAngle(goal_yaw);
    frames.push_back(goal);
    return frames;
}

/// The voxel box that holds every ray of `frames` (flight height z).
void frameBox(const CameraModel& cam, const std::vector<Eigen::Vector3d>& rays, double z,
              const std::vector<SsmiFrame>& frames, Eigen::Vector3d& lo, Eigen::Vector3d& hi) {
    const Eigen::Matrix3d mount = cam.mountRotation();
    double dz_lo = 0.0;
    double dz_hi = 0.0;
    for (const Eigen::Vector3d& d : rays) {
        const double dz = (mount * d).z();  // a yaw does not change it
        dz_lo = std::min(dz_lo, dz);
        dz_hi = std::max(dz_hi, dz);
    }
    for (const SsmiFrame& f : frames) {
        lo = lo.cwiseMin(Eigen::Vector3d(f.x - cam.range_max, f.y - cam.range_max,
                                         z + cam.range_max * dz_lo));
        hi = hi.cwiseMax(Eigen::Vector3d(f.x + cam.range_max, f.y + cam.range_max,
                                         z + cam.range_max * dz_hi));
    }
}

/// Eq. 16 over the frames of one move, in order; Eq. 12 when the table has
/// owner stamps. `next_stamp` advances by the number of frames.
SsmiMoveInformation scoreMove(VoxelTable& table, const CameraModel& cam,
                              const std::vector<Eigen::Vector3d>& rays, double z,
                              const std::vector<SsmiFrame>& frames, double resolution,
                              double cutoff, int32_t& next_stamp, RayScratch& scratch,
                              RayCounters& counters) {
    SsmiMoveInformation out;
    Claim claim;
    claim.first = next_stamp;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        claim.current = claim.first + static_cast<int32_t>(f);
        const Eigen::Isometry3d body = makeBodyPose(frames[f].x, frames[f].y, z, frames[f].yaw);
        const Eigen::Matrix3d rotation = cam.sensorRotation(body);
        const Eigen::Vector3d origin = body.translation();
        for (const Eigen::Vector3d& d : rays) {
            double value = 0.0;
            if (rayInformation(table, origin, rotation * d, cam.range_min, cam.range_max,
                               resolution, cutoff, &claim, scratch, counters, value)) {
                out.information += value;
                ++out.rays_kept;
            } else {
                ++out.rays_dropped;
            }
        }
    }
    next_stamp = claim.first + static_cast<int32_t>(frames.size());
    return out;
}

std::string pointJson(const Eigen::Vector2d& p) {
    return "[" + fixed(p.x(), 3) + ", " + fixed(p.y(), 3) + "]";
}

std::string candidateJson(const SsmiCandidate& c, int rank) {
    std::ostringstream o;
    o << "{\"rank\": " << rank << ", \"score\": " << general(c.score)
      << ", \"information\": " << general(c.information) << ", \"cost\": " << general(c.cost)
      << ", \"length\": " << fixed(c.length, 3) << ", \"motion_time\": " << fixed(c.motion_time, 3)
      << ", \"frames\": " << c.frames << ", \"rays_kept\": " << c.rays_kept
      << ", \"rays_dropped\": " << c.rays_dropped << ", \"contour_points\": " << c.contour_points
      << ", \"frontier\": " << pointJson(c.frontier) << ", \"goal\": [" << fixed(c.goal.x(), 3)
      << ", " << fixed(c.goal.y(), 3) << ", " << fixed(c.yaw, 4) << "]}";
    return o.str();
}

}  // namespace

// =============================================================================
// Policy
// =============================================================================

void ssmiProtocolFrom(const SimConfig& config, SsmiConfig& out) {
    out.camera = config.camera;
    out.z_flight = config.z_flight;
    out.goal_overhead = config.goal_overhead_s;
    out.speed = config.speed_m_s;
    out.yaw_rate = config.yaw_rate_rad_s;
    out.plan_time = config.plan_time_s;
    out.frame_period = config.frame_period_s;
    out.frame_spacing = config.frame_spacing_m;
}

SsmiPolicy::SsmiPolicy(const SsmiConfig& config) : config_(config) {
    // A pixel grid over the whole frustum: the centres of rays_h x rays_v
    // equal blocks of the camera image.
    const CameraModel& cam = config_.camera;
    rays_.reserve(static_cast<std::size_t>(config_.rays_h) * config_.rays_v);
    for (int j = 0; j < config_.rays_v; ++j) {
        const double v = (j + 0.5) * cam.height / config_.rays_v;
        for (int i = 0; i < config_.rays_h; ++i) {
            const double u = (i + 0.5) * cam.width / config_.rays_h;
            rays_.push_back(cam.pixelRaySensor(u, v));
        }
    }
}

std::vector<SsmiCandidate> SsmiPolicy::rank(const PolicyInput& input, SsmiPlanInfo* info) const {
    SsmiPlanInfo local;
    SsmiPlanInfo& st = info != nullptr ? *info : local;
    st = SsmiPlanInfo();
    // The released goal tolerance (delta of oriented_astar: the footprint mask
    // radius on the released 0.5 m map, 3 cells) in metres, whatever the
    // frontier grid: our path search runs on the 0.1 m grid. Logged by every
    // plan, also one that ends before the path stage.
    const double tolerance_m =
        config_.goal_tolerance >= 0.0 ? config_.goal_tolerance : ssmi::releasedGoalTolerance();
    st.goal_tolerance = tolerance_m;
    std::vector<SsmiCandidate> out;
    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    if (layers == nullptr || layers->occupancy == nullptr) {
        st.no_goal_reason = "no_layers";
        return out;
    }
    const hesfm::HelixOccupancy& occupancy = *layers->occupancy;
    const RobotPose& robot = input.pose;
    const double res = occupancy.resolution();
    const int ratio = std::max(1, static_cast<int>(std::lround(config_.frontier_res / res)));
    const cv::Mat cross = cv::getStructuringElement(cv::MORPH_CROSS, cv::Size(3, 3));

    // ---- the flight band in 2D, as the released planner's map ----
    BandGrids g = projectBand(occupancy, robot.z - config_.band, robot.z + config_.band, ratio, robot);
    st.band_voxels = g.band_voxels;
    st.grid_w = g.coarse.cols;
    st.grid_h = g.coarse.rows;
    const int robot_col = g.fineCol(robot.x);
    const int robot_row = g.fineRow(robot.y);
    // draw_circumscribed before the frontiers: the released 2.0 m (the mask
    // radius + 1 cells of the 0.5 m map) on any frontier grid. The path grid
    // clears only the robot's own disc by the released rule at 0.1 m (6
    // cells = 0.6 m), so that paths keep the walls near the robot.
    st.robot_disc_cells = ssmi::releasedRobotDiscCells(res * ratio);
    st.path_disc_cells = ssmi::releasedMaskRadius(res) + 1;
    closeFreeSpace(g.coarse, cross);
    clearRobotDisc(g.coarse, robot_col / ratio, robot_row / ratio, st.robot_disc_cells);
    closeFreeSpace(g.fine, cross);
    clearRobotDisc(g.fine, robot_col, robot_row, st.path_disc_cells);

    // ---- frontiers: free cells with an unknown 4-neighbour (extract_frontiers) ----
    const cv::Mat free_mask = g.coarse == kFreeCell;
    const cv::Mat unknown_mask = g.coarse == kUnknownCell;
    if (cv::countNonZero(free_mask) == 0 || cv::countNonZero(unknown_mask) == 0) {
        st.no_goal_reason = "no_free_or_unknown";
        return out;
    }
    cv::Mat near_unknown;
    cv::dilate(unknown_mask, near_unknown, cross);
    near_unknown.setTo(255, g.coarse == kOccupiedCell);
    cv::Mat frontier = free_mask & near_unknown;
    cv::dilate(frontier, frontier, cross, cv::Point(-1, -1), 2);
    cv::erode(frontier, frontier, cross, cv::Point(-1, -1), 2);
    st.frontier_cells = cv::countNonZero(frontier);
    if (st.frontier_cells == 0) {
        st.no_goal_reason = "no_frontier_cells";
        return out;
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(frontier, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    st.contours = static_cast<int>(contours.size());
    for (const std::vector<cv::Point>& pts : contours) {
        st.contour_sizes.push_back(static_cast<int>(pts.size()));
    }
    std::sort(st.contour_sizes.begin(), st.contour_sizes.end(), std::greater<int>());

    std::vector<SsmiCandidate> candidates;
    for (std::size_t c = 0; c < contours.size(); ++c) {
        const std::vector<cv::Point>& pts = contours[c];
        if (static_cast<int>(pts.size()) < config_.min_contour) {
            continue;
        }
        Eigen::Vector2d mean = Eigen::Vector2d::Zero();
        for (const cv::Point& p : pts) {
            mean += Eigen::Vector2d(g.coarseX(p.x), g.coarseY(p.y));
        }
        mean /= static_cast<double>(pts.size());
        SsmiCandidate cand;
        double best = std::numeric_limits<double>::infinity();
        for (const cv::Point& p : pts) {
            const Eigen::Vector2d xy(g.coarseX(p.x), g.coarseY(p.y));
            const double d = (xy - mean).norm();
            if (d < best) {  // the first point on a tie (np.argmin)
                best = d;
                cand.frontier = xy;
            }
        }
        cand.contour = static_cast<int>(c);
        cand.contour_points = static_cast<int>(pts.size());
        cand.yaw = wrapAngle(std::atan2(cand.frontier.y() - robot.y, cand.frontier.x() - robot.x));
        candidates.push_back(cand);
    }
    st.contours_kept = static_cast<int>(candidates.size());
    if (candidates.empty()) {
        st.no_goal_reason = "no_contour_with_min_points";
        return out;
    }

    // ---- paths through known free space (one Dijkstra replaces one A* per goal) ----
    const int fw = g.fine.cols;
    const int fh = g.fine.rows;
    const int fr = static_cast<int>(std::ceil(config_.footprint / res - 1e-9));
    cv::Mat blocked = g.fine != kFreeCell;
    {
        // Disc footprint: every cell within `footprint` of the centre.
        const int k = std::max(0, fr);
        cv::Mat disc = cv::Mat::zeros(2 * k + 1, 2 * k + 1, CV_8U);
        const double r_cells = config_.footprint / res;
        for (int dy = -k; dy <= k; ++dy) {
            for (int dx = -k; dx <= k; ++dx) {
                if (dx * dx + dy * dy <= r_cells * r_cells + 1e-9) {
                    disc.at<uint8_t>(dy + k, dx + k) = 1;
                }
            }
        }
        cv::dilate(blocked, blocked, disc);
    }
    const int start_col = std::min(std::max(robot_col, 0), fw - 1);
    const int start_row = std::min(std::max(robot_row, 0), fh - 1);
    const int start = start_row * fw + start_col;
    std::vector<double> dist(static_cast<std::size_t>(fw) * fh, std::numeric_limits<double>::infinity());
    std::vector<int> parent(static_cast<std::size_t>(fw) * fh, -1);
    {
        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> open;
        dist[static_cast<std::size_t>(start)] = 0.0;
        open.push(Item(0.0, start));
        static const int kDx[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        static const int kDy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
        while (!open.empty()) {
            const Item top = open.top();
            open.pop();
            if (top.first > dist[static_cast<std::size_t>(top.second)]) {
                continue;
            }
            const int col = top.second % fw;
            const int row = top.second / fw;
            for (int n = 0; n < 8; ++n) {
                const int nc = col + kDx[n];
                const int nr = row + kDy[n];
                if (nc < 0 || nr < 0 || nc >= fw || nr >= fh || blocked.at<uint8_t>(nr, nc) != 0) {
                    continue;
                }
                const double step = (kDx[n] != 0 && kDy[n] != 0) ? res * std::sqrt(2.0) : res;
                const int ni = nr * fw + nc;
                const double nd = top.first + step;
                if (nd < dist[static_cast<std::size_t>(ni)]) {
                    dist[static_cast<std::size_t>(ni)] = nd;
                    parent[static_cast<std::size_t>(ni)] = top.second;
                    open.push(Item(nd, ni));
                }
            }
        }
    }
    const bool release = config_.select == SsmiSelect::RELEASE;
    const int window = static_cast<int>(std::ceil(tolerance_m / res + 1e-9));
    const double tolerance_sq = (tolerance_m / res) * (tolerance_m / res) + 1e-9;  // [cells^2]
    std::vector<SsmiCandidate> reachable;
    for (SsmiCandidate& cand : candidates) {
        const int gc = g.fineCol(cand.frontier.x());
        const int gr = g.fineRow(cand.frontier.y());
        int end = -1;
        for (int dy = -window; dy <= window; ++dy) {
            for (int dx = -window; dx <= window; ++dx) {
                const int c = gc + dx;
                const int r = gr + dy;
                if (c < 0 || r < 0 || c >= fw || r >= fh || dx * dx + dy * dy > tolerance_sq) {
                    continue;
                }
                const int i = r * fw + c;
                const double d = dist[static_cast<std::size_t>(i)];
                if (std::isfinite(d) && (end < 0 || d < dist[static_cast<std::size_t>(end)] ||
                                         (d == dist[static_cast<std::size_t>(end)] && i < end))) {
                    end = i;
                }
            }
        }
        if (end < 0) {
            ++st.unreachable;
            // How far the nearest reached cell is (a diagnostic for the log).
            double gap = std::numeric_limits<double>::infinity();
            for (int i = 0; i < fw * fh; ++i) {
                if (std::isfinite(dist[static_cast<std::size_t>(i)])) {
                    gap = std::min(gap, std::hypot(i % fw - gc, i / fw - gr) * res);
                }
            }
            st.unreachable_gaps.push_back(gap);
            continue;
        }
        std::vector<int> cells;
        for (int i = end; i != start && i >= 0; i = parent[static_cast<std::size_t>(i)]) {
            cells.push_back(i);
        }
        cand.path.clear();
        cand.path.emplace_back(robot.x, robot.y);
        for (auto it = cells.rbegin(); it != cells.rend(); ++it) {
            cand.path.emplace_back(g.fineX(*it % fw), g.fineY(*it / fw));
        }
        cand.length = pathLength(cand.path);
        cand.reachable = true;
        if (!(cand.length > config_.min_path)) {
            ++st.too_short;
            continue;
        }
        cand.goal = cand.path.back();
        if (release) {
            // The released A* gives every path pose the heading of the step
            // into it (8 directions, astar.cpp); path[-1] is scored and sent.
            const int prev = cells.size() >= 2 ? cells[1] : start;
            cand.yaw = std::atan2(static_cast<double>(end / fw - prev / fw),
                                  static_cast<double>(end % fw - prev % fw));
        }
        const double turn = std::fabs(wrapAngle(cand.yaw - robot.yaw));
        cand.motion_time = config_.plan_time + config_.goal_overhead +
                           cand.length / config_.speed + turn / config_.yaw_rate;
        reachable.push_back(cand);
    }
    if (reachable.empty()) {
        st.no_goal_reason = "no_reachable_candidate";
        return out;
    }

    // ---- information of every move (Eq. 16, Eq. 12) ----
    std::vector<std::vector<SsmiFrame>> frames(reachable.size());
    for (std::size_t i = 0; i < reachable.size(); ++i) {
        const SsmiCandidate& cand = reachable[i];
        if (release) {
            SsmiFrame goal;  // skip_pose 1000: the goal pose only
            goal.x = cand.goal.x();
            goal.y = cand.goal.y();
            goal.yaw = cand.yaw;
            frames[i].push_back(goal);
        } else {
            frames[i] = moveFrames(config_, robot, cand.path, cand.length, cand.yaw, input.sim_time,
                                   input.remaining_time);
        }
    }
    const CameraModel& cam = config_.camera;
    Eigen::Vector3d box_lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d box_hi = -box_lo;
    for (const std::vector<SsmiFrame>& list : frames) {
        frameBox(cam, rays_, robot.z, list, box_lo, box_hi);
    }
    if (!box_lo.allFinite()) {  // no frame at all (the budget ends first)
        box_lo = box_hi = Eigen::Vector3d(robot.x, robot.y, robot.z);
    }
    const hesfm::HelixVoxelKey key_lo = occupancy.keyOf(box_lo - Eigen::Vector3d::Constant(res));
    const hesfm::HelixVoxelKey key_hi = occupancy.keyOf(box_hi + Eigen::Vector3d::Constant(res));
    VoxelTable table(occupancy, input.snapshot, &hit_voxels_, config_.increments,
                     release ? ssmi::Kernel::RELEASE : ssmi::Kernel::PAPER, key_lo, key_hi,
                     config_.remove_overlap);
    RayCounters counters;
    RayScratch scratch;
    int32_t next_stamp = 0;
    for (std::size_t i = 0; i < reachable.size(); ++i) {
        SsmiCandidate& cand = reachable[i];
        const SsmiMoveInformation move = scoreMove(table, cam, rays_, robot.z, frames[i], res,
                                                   config_.ray_cutoff, next_stamp, scratch, counters);
        cand.frames = static_cast<int>(frames[i].size());
        cand.information = move.information;
        cand.rays_kept = move.rays_kept;
        cand.rays_dropped = move.rays_dropped;
        st.frames_scored += cand.frames;
        if (release) {
            cand.cost = 0.1 + static_cast<double>(cand.frames);
        } else {
            cand.cost = config_.cost == SsmiCost::TIME ? cand.motion_time : cand.length;
        }
        cand.score = cand.information / cand.cost;
        out.push_back(cand);
    }
    st.scored = static_cast<int>(out.size());
    st.rays_cast = counters.rays;
    st.rays_dropped = counters.dropped;
    st.runs = counters.runs;
    st.voxels = counters.voxels;
    st.table_entries = table.entries();
    st.semantic_voxels = table.semanticVoxels();

    // Paper: the largest I / J first. Release: the smallest score first.
    std::sort(out.begin(), out.end(), [release](const SsmiCandidate& a, const SsmiCandidate& b) {
        if (a.score != b.score) {
            return release ? a.score < b.score : a.score > b.score;
        }
        return a.contour < b.contour;
    });
    return out;
}

SsmiMoveInformation SsmiPolicy::scoreFrames(const PolicyInput& input,
                                            const std::vector<SsmiFrame>& frames) const {
    SsmiMoveInformation out;
    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    if (layers == nullptr || layers->occupancy == nullptr || frames.empty()) {
        return out;
    }
    const hesfm::HelixOccupancy& occupancy = *layers->occupancy;
    const double res = occupancy.resolution();
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d hi = -lo;
    frameBox(config_.camera, rays_, input.pose.z, frames, lo, hi);
    VoxelTable table(occupancy, input.snapshot, &hit_voxels_, config_.increments,
                     config_.select == SsmiSelect::RELEASE ? ssmi::Kernel::RELEASE
                                                           : ssmi::Kernel::PAPER,
                     occupancy.keyOf(lo - Eigen::Vector3d::Constant(res)),
                     occupancy.keyOf(hi + Eigen::Vector3d::Constant(res)), config_.remove_overlap);
    RayCounters counters;
    RayScratch scratch;
    int32_t next_stamp = 0;
    return scoreMove(table, config_.camera, rays_, input.pose.z, frames, res, config_.ray_cutoff,
                     next_stamp, scratch, counters);
}

void SsmiPolicy::recordHits(const hesfm::HelixOccupancy& occupancy) {
    const float threshold = occupancy.config().occupied_threshold;
    occupancy.forEachVoxel([&](const hesfm::HelixVoxelKey& key, float value) {
        if (value > threshold) {
            hit_voxels_.insert(key);
        }
    });
}

std::vector<Goal> SsmiPolicy::plan(const PolicyInput& input) {
    executed_ = -1;
    random_goals_ = 0;
    finished_ = false;
    examined_.clear();
    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    if (layers != nullptr && layers->occupancy != nullptr) {
        recordHits(*layers->occupancy);
    }
    candidates_ = rank(input, &info_);
    candidates_total_ += static_cast<long long>(candidates_.size());
    frames_total_ += info_.frames_scored;
    rays_dropped_total_ += info_.rays_dropped;
    if (candidates_.empty()) {
        auto it = std::find_if(no_goal_.begin(), no_goal_.end(),
                               [this](const std::pair<std::string, int>& kv) {
                                   return kv.first == info_.no_goal_reason;
                               });
        if (it == no_goal_.end()) {
            no_goal_.emplace_back(info_.no_goal_reason, 1);
        } else {
            ++it->second;
        }
    }
    std::vector<Goal> goals;
    goals.reserve(candidates_.size());
    for (const SsmiCandidate& c : candidates_) {
        Goal g;
        g.x = c.goal.x();
        g.y = c.goal.y();
        g.z = input.pose.z;
        g.yaw = c.yaw;
        g.type = "frontier";
        g.score = c.score;  // select=release: the smaller the better
        goals.push_back(g);
    }
    if (config_.after == AfterFrontiers::RANDOM) {
        RandomPolicy walk(config_.random);
        const std::vector<Goal> random = walk.plan(input);
        goals.insert(goals.end(), random.begin(), random.end());
        random_goals_ = static_cast<int>(random.size());
    } else if (goals.empty()) {
        // after=stop: the exploration ends when no frontier is left (no
        // contour of min_contour points); frontiers left but none reachable
        // or long enough are not an end (the executor's recovery rotation).
        const std::string& r = info_.no_goal_reason;
        finished_ = r == "no_free_or_unknown" || r == "no_frontier_cells" ||
                    r == "no_contour_with_min_points";
    }
    return goals;
}

void SsmiPolicy::onCycle(const CycleFeedback& feedback) {
    executed_ = feedback.executed;
    examined_ = feedback.examined;
    for (std::size_t i = 0; i < feedback.examined.size() && i < candidates_.size(); ++i) {
        for (int r = 0; r < kNumRejectReasons; ++r) {
            if (feedback.examined[i] == rejectReasonName(static_cast<RejectReason>(r))) {
                ++rejected_[static_cast<std::size_t>(r)];
            }
        }
    }
    ++after_.plans;
    after_.plans_without_frontier += candidates_.empty() ? 1 : 0;
    if (feedback.executed >= 0) {
        if (feedback.executed < static_cast<int>(candidates_.size())) {
            ++after_.executed_frontier;
        } else {
            ++after_.executed_random;
        }
    }
}

std::string SsmiPolicy::cycleJson() const {
    const SsmiPlanInfo& s = info_;
    std::string gaps;
    for (std::size_t i = 0; i < s.unreachable_gaps.size(); ++i) {
        gaps += (i ? ", " : "") + fixed(s.unreachable_gaps[i], 2);
    }
    std::string scores;
    for (std::size_t i = 0; i < candidates_.size(); ++i) {
        scores += (i ? ", " : "") + general(candidates_[i].score);
    }
    std::string sizes;  // the 32 largest
    for (std::size_t i = 0; i < s.contour_sizes.size() && i < 32; ++i) {
        sizes += (i ? ", " : "") + std::to_string(s.contour_sizes[i]);
    }
    std::ostringstream o;
    o << "{\"select\": \"" << selectName(config_.select) << "\", \"cost\": \""
      << (config_.select == SsmiSelect::RELEASE ? "poses" : costName(config_.cost)) << "\""
      << ", \"band_voxels\": " << s.band_voxels << ", \"grid\": [" << s.grid_w << ", " << s.grid_h
      << "], \"frontier_cells\": " << s.frontier_cells << ", \"contours\": " << s.contours
      << ", \"contour_sizes\": [" << sizes << "], \"contours_kept\": " << s.contours_kept
      << ", \"goal_tolerance\": " << fixed(s.goal_tolerance, 3)
      << ", \"robot_disc_cells\": " << s.robot_disc_cells
      << ", \"path_disc_cells\": " << s.path_disc_cells
      << ", \"unreachable\": " << s.unreachable << ", \"unreachable_gaps\": [" << gaps
      << "], \"too_short\": " << s.too_short << ", \"candidates\": " << s.scored
      << ", \"frames_scored\": " << s.frames_scored << ", \"rays\": " << s.rays_cast
      << ", \"rays_dropped\": " << s.rays_dropped
      << ", \"srle_runs\": " << s.runs << ", \"voxels\": " << s.voxels
      << ", \"table_entries\": " << s.table_entries
      << ", \"semantic_voxels\": " << s.semantic_voxels
      << ", \"hit_voxels\": " << hit_voxels_.size() << ", \"scores\": [" << scores
      << "], \"best\": ";
    if (!candidates_.empty()) {
        o << candidateJson(candidates_.front(), 0);
    } else {
        o << "null";
    }
    o << ", \"no_goal_reason\": ";
    if (s.no_goal_reason.empty()) {
        o << "null";
    } else {
        o << "\"" << s.no_goal_reason << "\"";
    }
    o << ", \"random_goals\": " << random_goals_;
    if (finished_) {
        o << ", \"finished\": true";  // after=stop, no frontier left
    }
    o << ", \"executed\": ";
    if (executed_ >= 0 && executed_ < static_cast<int>(candidates_.size())) {
        o << candidateJson(candidates_[static_cast<std::size_t>(executed_)], executed_);
    } else if (executed_ >= 0) {
        o << "{\"rank\": " << executed_ << ", \"kind\": \"random\"}";
    } else {
        o << "null";
    }
    o << ", \"rejected_before\": [";
    const std::size_t n = executed_ >= 0 ? static_cast<std::size_t>(executed_) : examined_.size();
    for (std::size_t i = 0; i < n && i < examined_.size(); ++i) {
        o << (i ? ", " : "") << "\"" << examined_[i] << "\"";
    }
    o << "]}";
    return o.str();
}

std::string SsmiPolicy::describeJson() const {
    const SsmiConfig& c = config_;
    std::ostringstream o;
    o << "{\"method\": \"SSMI (Asgharivaskasi and Atanasov, IEEE T-RO 2023, arXiv 2112.04063)\""
      << ", \"select\": \"" << selectName(c.select) << "\"";
    if (c.select == SsmiSelect::RELEASE) {
        o << ", \"ranking\": \"released planner: f with the broadcast row sums, goal frame only, "
             "I / (0.1 + poses), smallest first\"";
    } else {
        o << ", \"cost\": \"" << costName(c.cost) << "\", \"ranking\": \"I / J, largest first; J = "
          << (c.cost == SsmiCost::TIME ? "plan_time + goal_overhead + length / speed + turn / yaw_rate"
                                       : "path length")
          << "\"";
    }
    o << ", \"overlap\": \"" << (c.remove_overlap ? "remove (Eq. 12)" : "keep") << "\"";
    o << ", \"psi\": " << fixed(c.increments.psi, 4) << ", \"phi\": " << fixed(c.increments.phi, 4)
      << ", \"slots\": " << ssmi::kSlots << ", \"clamp\": " << fixed(ssmi::kClampLogOdds, 2)
      << ", \"unknown_slot\": " << fixed(ssmi::kUnknownSlot, 2)
      << ", \"min_contour\": " << c.min_contour << ", \"frontier_res\": " << fixed(c.frontier_res, 3)
      << ", \"band\": " << fixed(c.band, 3) << ", \"footprint\": " << fixed(c.footprint, 3)
      << ", \"goal_tolerance\": "
      << fixed(c.goal_tolerance >= 0.0 ? c.goal_tolerance : ssmi::releasedGoalTolerance(), 3)
      << ", \"robot_disc\": " << fixed(ssmi::releasedRobotDisc(), 3)
      << ", \"robot_disc_cells\": " << ssmi::releasedRobotDiscCells(c.frontier_res)
      << ", \"min_path\": " << fixed(c.min_path, 3) << ", \"rays\": [" << c.rays_h << ", "
      << c.rays_v << "], \"ray_cutoff\": " << general(c.ray_cutoff)
      << ", \"range\": [" << fixed(c.camera.range_min, 3) << ", " << fixed(c.camera.range_max, 3)
      << "], \"frame_period\": " << fixed(c.frame_period, 3)
      << ", \"after\": \"" << afterFrontiersName(c.after) << "\"";
    if (c.after == AfterFrontiers::RANDOM) {
        o << ", \"after_random\": {\"radius\": " << fixed(c.random.radius, 3)
          << ", \"candidates\": " << c.random.candidates << "}";
    }
    o << ",\n    \"plans\": " << after_.plans
      << ", \"plans_without_frontier_goal\": " << after_.plans_without_frontier
      << ", \"no_goal_reasons\": {";
    std::vector<std::pair<std::string, int>> reasons = no_goal_;
    std::sort(reasons.begin(), reasons.end());
    for (std::size_t i = 0; i < reasons.size(); ++i) {
        o << (i ? ", " : "") << "\"" << reasons[i].first << "\": " << reasons[i].second;
    }
    o << "}, \"goals_executed\": {\"frontier\": " << after_.executed_frontier
      << ", \"random\": " << after_.executed_random << "}, \"frontier_goals_rejected\": {";
    for (int r = 0; r < kNumRejectReasons; ++r) {
        o << (r ? ", " : "") << "\"" << rejectReasonName(static_cast<RejectReason>(r))
          << "\": " << rejected_[static_cast<std::size_t>(r)];
    }
    o << "}, \"candidates_scored\": " << candidates_total_ << ", \"frames_scored\": " << frames_total_
      << ", \"rays_dropped\": " << rays_dropped_total_ << ", \"hit_voxels\": " << hit_voxels_.size()
      << ", \"finished\": " << (finished_ ? "true" : "false") << "}";
    return o.str();
}

// =============================================================================
// Factory
// =============================================================================

std::unique_ptr<Policy> makeSsmiPolicy(const PolicyOptions& options) {
    SsmiConfig config;
    const SimConfig fallback = defaultSimConfig();
    const SimConfig& sim = options.config != nullptr ? *options.config : fallback;
    ssmiProtocolFrom(sim, config);
    bool cost_set = false;
    for (const auto& kv : options.params) {
        double value = 0.0;
        const bool number = parseNumber(kv.second, value);
        bool ok = true;
        if (kv.first == "select") {
            ok = kv.second == "paper" || kv.second == "release";
            config.select = kv.second == "release" ? SsmiSelect::RELEASE : SsmiSelect::PAPER;
        } else if (kv.first == "cost") {
            ok = kv.second == "length" || kv.second == "time";
            config.cost = kv.second == "time" ? SsmiCost::TIME : SsmiCost::LENGTH;
            cost_set = true;
        } else if (kv.first == "overlap") {
            ok = kv.second == "remove" || kv.second == "keep";
            config.remove_overlap = kv.second != "keep";
        } else if (kv.first == "min_contour") {
            ok = number && value >= 1.0 && value == std::floor(value);
            config.min_contour = static_cast<int>(value);
        } else if (kv.first == "frontier_res") {
            const double r = sim.free_space_resolution;
            ok = number && value > 0.0 && r > 0.0 &&
                 std::fabs(std::lround(value / r) * r - value) < 1e-9 && std::lround(value / r) >= 1;
            config.frontier_res = value;
        } else if (kv.first == "band") {
            ok = number && value > 0.0;
            config.band = value;
        } else if (kv.first == "footprint") {
            ok = number && value >= 0.0;
            config.footprint = value;
        } else if (kv.first == "goal_tolerance") {
            ok = number && value >= 0.0;
            config.goal_tolerance = value;
        } else if (kv.first == "min_path") {
            ok = number && value >= 0.0;
            config.min_path = value;
        } else if (kv.first == "rays") {
            int h = 0;
            int v = 0;
            char tail = 0;
            ok = std::sscanf(kv.second.c_str(), "%dx%d%c", &h, &v, &tail) == 2 && h >= 1 && v >= 1;
            config.rays_h = h;
            config.rays_v = v;
        } else if (kv.first == "psi") {
            ok = number;
            config.increments.psi = value;
        } else if (kv.first == "phi") {
            ok = number;
            config.increments.phi = value;
        } else if (kv.first == "ray_cutoff") {
            ok = number && value >= 0.0 && value < 1.0;
            config.ray_cutoff = value;
        } else if (kv.first == "after") {
            ok = parseAfterFrontiers(kv.second, config.after);
        } else {
            ok = false;
        }
        if (!ok) {
            if (options.error != nullptr) {
                *options.error = "ssmi: bad parameter " + kv.first + "=" + kv.second +
                                 " (select=paper|release, cost=length|time, overlap=remove|keep, "
                                 "min_contour >= 1, "
                                 "frontier_res = a multiple of the free-space voxel, band > 0, "
                                 "footprint >= 0, goal_tolerance >= 0, min_path >= 0, rays=<h>x<v>, psi=, "
                                 "phi=, "
                                 "0 <= ray_cutoff < 1, after=random|stop)";
            }
            return nullptr;
        }
    }
    if (config.select == SsmiSelect::RELEASE && cost_set && config.cost == SsmiCost::TIME) {
        if (options.error != nullptr) {
            *options.error = "ssmi: select=release scores I / (0.1 + poses); cost=time needs "
                             "select=paper";
        }
        return nullptr;
    }
    if (!(config.speed > 0.0) || !(config.yaw_rate > 0.0)) {
        if (options.error != nullptr) {
            *options.error = "ssmi: the clock needs speed > 0 and yaw_rate > 0";
        }
        return nullptr;
    }
    return std::unique_ptr<Policy>(new SsmiPolicy(config));
}

}  // namespace helix_sim
