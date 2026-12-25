/**
 * @file helix_planner.cpp
 * @brief Implementation of the HELIX four-priority goal selection
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>

namespace hesfm {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsedMs(const Clock::time_point& since) {
    return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

/// Wrap an angle to [-pi, pi].
inline double wrapAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}

/// Yaw of a pose: heading of the rotated +X axis projected to the xy-plane.
inline double yawOf(const Eigen::Isometry3d& pose) {
    const Eigen::Vector3d heading = pose.linear() * Eigen::Vector3d::UnitX();
    return std::atan2(heading.y(), heading.x());
}

inline Eigen::Isometry3d poseFromYaw(const Eigen::Vector3d& position, double yaw) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = position;
    pose.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return pose;
}

inline bool poseFinite(const Eigen::Isometry3d& pose) {
    return pose.matrix().allFinite();
}

inline bool termsFinite(const HelixTerms& t) {
    return std::isfinite(t.ig) && std::isfinite(t.sn) && std::isfinite(t.tr) &&
           std::isfinite(t.ur) && std::isfinite(t.mc) && std::isfinite(t.risk) &&
           std::isfinite(t.c3d) && std::isfinite(t.total);
}

/// A value in [0, 1) from a seed and three integers (splitmix64 steps).
inline double unitHash(uint64_t seed, int a, int b, int c) {
    uint64_t x = seed;
    for (uint64_t v : {static_cast<uint64_t>(static_cast<int64_t>(a)),
                       static_cast<uint64_t>(static_cast<int64_t>(b)),
                       static_cast<uint64_t>(static_cast<int64_t>(c))}) {
        x += v + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= x >> 31;
    }
    return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
}

/// Non-negative remainder of a / b for b > 0.
inline int floorMod(int a, int b) {
    const int r = a % b;
    return r < 0 ? r + b : r;
}

/// Floor division (the key of the coarse cell containing a fine cell).
inline int floorDiv(int a, int b) {
    int q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline double horizontalDistance(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return std::hypot(a.x() - b.x(), a.y() - b.y());
}

/// Landmarks in ascending id order, first occurrence of each id only.
std::vector<const HelixLandmark*> sortedById(const HelixLandmarkList& landmarks) {
    std::vector<const HelixLandmark*> sorted;
    sorted.reserve(landmarks.size());
    for (const auto& lm : landmarks) {
        sorted.push_back(&lm);
    }
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const HelixLandmark* a, const HelixLandmark* b) {
                         return a->id < b->id;
                     });
    sorted.erase(std::unique(sorted.begin(), sorted.end(),
                             [](const HelixLandmark* a, const HelixLandmark* b) {
                                 return a->id == b->id;
                             }),
                 sorted.end());
    return sorted;
}

void countReject(HelixTierStats& stats, HelixReject reason) {
    switch (reason) {
        case HelixReject::INVALID_VIEWPOINT: ++stats.rejected_invalid; break;
        case HelixReject::RISK_GATE:         ++stats.rejected_risk; break;
        case HelixReject::NON_FINITE:        ++stats.rejected_nonfinite; break;
        case HelixReject::DUPLICATE:         ++stats.rejected_duplicate; break;
        case HelixReject::AT_ROBOT:          ++stats.rejected_at_robot; break;
        case HelixReject::NONE:              break;
    }
}

inline size_t tierIndex(HelixGoalType type) {
    return std::min(static_cast<size_t>(type),
                    static_cast<size_t>(kHelixNumGoalTypes - 1));
}

// ── lattice cache geometry ──────────────────────────────────────────────────
//
// Everything is 2D (x, y): a change at any height marks the column. The
// cache works on coarse cells of edge kCacheCell (origin 0).

constexpr double kCacheCell = 0.25;  ///< [m]
/// Added to each side of a frustum's azimuth interval [rad] (2 deg): the
/// interval itself is exact (the cone of the four corner rays), this only
/// absorbs rounding.
constexpr double kCacheAngleMargin = 0.035;
/// Extra distance [m] added to a frame's footprint against rounding.
constexpr double kCacheSlack = 0.05;
const double kCacheHalfDiagonal = kCacheCell * std::sqrt(0.5);
/// Pending change reports kept between two plans; more (a policy that does
/// not reach the lattice for a long time) drops the cache instead.
constexpr size_t kCacheMaxFrames = 100000;
constexpr size_t kCacheMaxCells = 4000000;

inline int cacheIndex(double coordinate) {
    return static_cast<int>(std::floor(coordinate / kCacheCell));
}

inline double cacheCentre(int index) {
    return (static_cast<double>(index) + 0.5) * kCacheCell;
}

/// The horizontal footprint of a pinhole frustum: points within `range` of
/// the apex whose azimuth lies in [lo, hi] (hi - lo < pi), or the disc of
/// radius `range` (full).
struct CacheSector {
    Eigen::Vector2d apex = Eigen::Vector2d::Zero();
    double lo = 0.0;
    double hi = 0.0;
    double range = 0.0;
    bool full = true;
};

/// Azimuth interval of the cone spanned by @p dirs, projected to the
/// horizontal plane. The projection of the cone is the cone of the projected
/// rays; when they all lie within 90 deg of their mean direction it is the
/// interval between the extreme ones. False otherwise (a ray near vertical,
/// a cone wider than a half-plane): the caller uses the full disc.
bool azimuthInterval(const std::vector<Eigen::Vector3d>& dirs, double& lo, double& hi) {
    std::vector<Eigen::Vector2d> flat;
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    for (const Eigen::Vector3d& d : dirs) {
        Eigen::Vector2d v(d.x(), d.y());
        const double n = v.norm();
        if (!(n > 1e-9) || !v.allFinite()) {
            return false;
        }
        v /= n;
        flat.push_back(v);
        sum += v;
    }
    if (flat.empty() || !(sum.norm() > 1e-9)) {
        return false;
    }
    const double ref = std::atan2(sum.y(), sum.x());
    double rel_lo = std::numeric_limits<double>::infinity();
    double rel_hi = -std::numeric_limits<double>::infinity();
    for (const Eigen::Vector2d& v : flat) {
        const double rel = wrapAngle(std::atan2(v.y(), v.x()) - ref);
        if (!(std::fabs(rel) < 0.5 * M_PI - 1e-6)) {
            return false;
        }
        rel_lo = std::min(rel_lo, rel);
        rel_hi = std::max(rel_hi, rel);
    }
    lo = ref + rel_lo;
    hi = ref + rel_hi;
    return true;
}

/// The sector of an azimuth interval widened by kCacheAngleMargin on each
/// side; the full disc when that reaches a half turn.
CacheSector makeSector(const Eigen::Vector2d& apex, bool pointed, double lo, double hi,
                       double range) {
    CacheSector s;
    s.apex = apex;
    s.range = std::max(range, 0.0);
    s.lo = lo - kCacheAngleMargin;
    s.hi = hi + kCacheAngleMargin;
    s.full = !pointed || !(s.hi - s.lo < M_PI);
    return s;
}

/// Euclidean distance from @p p to the sector (0 inside).
double distanceToSector(const CacheSector& s, const Eigen::Vector2d& p) {
    const Eigen::Vector2d v = p - s.apex;
    const double r = v.norm();
    if (s.full || !(r > 0.0)) {
        return std::max(0.0, r - s.range);
    }
    const double mid = 0.5 * (s.lo + s.hi);
    const double half = 0.5 * (s.hi - s.lo);
    if (std::fabs(wrapAngle(std::atan2(v.y(), v.x()) - mid)) <= half) {
        return std::max(0.0, r - s.range);
    }
    // Angularly outside: the nearest point lies on one of the two edges (the
    // nearest point of the arc is an edge's end).
    double best = std::numeric_limits<double>::infinity();
    for (const double a : {s.lo, s.hi}) {
        const Eigen::Vector2d e(std::cos(a), std::sin(a));
        const double t = std::min(std::max(v.dot(e), 0.0), s.range);
        best = std::min(best, (v - t * e).norm());
    }
    return best;
}

/// Calls fn(ix, iy) for every coarse cell whose centre is within
/// @p dilation + half a cell diagonal of the sector: a superset of the cells
/// that meet the sector dilated by @p dilation. Row by row, ix ascending.
template <typename Fn>
void forEachCellNearSector(const CacheSector& s, double dilation, Fn&& fn) {
    const double reach = dilation + kCacheHalfDiagonal;
    // Bounding box: the apex, the two edge ends and the axis extremes of the arc.
    double x_lo = s.apex.x(), x_hi = s.apex.x(), y_lo = s.apex.y(), y_hi = s.apex.y();
    const auto add = [&](double a) {
        const double x = s.apex.x() + s.range * std::cos(a);
        const double y = s.apex.y() + s.range * std::sin(a);
        x_lo = std::min(x_lo, x); x_hi = std::max(x_hi, x);
        y_lo = std::min(y_lo, y); y_hi = std::max(y_hi, y);
    };
    if (s.full) {
        x_lo = s.apex.x() - s.range; x_hi = s.apex.x() + s.range;
        y_lo = s.apex.y() - s.range; y_hi = s.apex.y() + s.range;
    } else {
        add(s.lo);
        add(s.hi);
        for (int k = static_cast<int>(std::ceil(s.lo / (0.5 * M_PI)));
             k * 0.5 * M_PI <= s.hi; ++k) {
            add(k * 0.5 * M_PI);
        }
    }
    const int ix0 = cacheIndex(x_lo - reach), ix1 = cacheIndex(x_hi + reach);
    const int iy0 = cacheIndex(y_lo - reach), iy1 = cacheIndex(y_hi + reach);
    for (int iy = iy0; iy <= iy1; ++iy) {
        for (int ix = ix0; ix <= ix1; ++ix) {
            if (distanceToSector(s, Eigen::Vector2d(cacheCentre(ix), cacheCentre(iy))) <= reach) {
                fn(ix, iy);
            }
        }
    }
}

/// Calls fn(ix, iy) for every coarse cell that meets the closed box
/// [lo, hi] (2D), widened by a hair against rounding.
template <typename Fn>
void forEachCellInBox(const Eigen::Vector2d& lo, const Eigen::Vector2d& hi, Fn&& fn) {
    constexpr double kHair = 1e-6;
    const int ix0 = cacheIndex(lo.x() - kHair), ix1 = cacheIndex(hi.x() + kHair);
    const int iy0 = cacheIndex(lo.y() - kHair), iy1 = cacheIndex(hi.y() + kHair);
    for (int iy = iy0; iy <= iy1; ++iy) {
        for (int ix = ix0; ix <= ix1; ++ix) {
            fn(ix, iy);
        }
    }
}

}  // namespace

// =============================================================================
// Target memory
// =============================================================================

HelixTargetMemory::HelixTargetMemory(double radius, int max_attempts) {
    configure(radius, max_attempts);
}

void HelixTargetMemory::configure(double radius, int max_attempts) {
    radius_ = (std::isfinite(radius) && radius > 0.0) ? radius : 0.0;
    max_attempts_ = std::max(max_attempts, 0);
}

int HelixTargetMemory::nearest(const Eigen::Vector3d& target) const {
    int best = -1;
    double best_sq = radius_ * radius_;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const double d_sq = (entries_[i].position - target).squaredNorm();
        // Strict "<" after the first match: the earlier anchor wins a tie.
        if (d_sq <= radius_ * radius_ && (best < 0 || d_sq < best_sq)) {
            best = static_cast<int>(i);
            best_sq = d_sq;
        }
    }
    return best;
}

int HelixTargetMemory::note(const Eigen::Vector3d& target) {
    if (!enabled() || !target.allFinite()) {
        return 0;
    }
    const int index = nearest(target);
    if (index >= 0) {
        return ++entries_[static_cast<size_t>(index)].attempts;
    }
    Entry entry;
    entry.position = target;
    entry.attempts = 1;
    entries_.push_back(entry);
    return 1;
}

void HelixTargetMemory::block(const Eigen::Vector3d& target) {
    if (!enabled() || !target.allFinite()) {
        return;
    }
    const int index = nearest(target);
    if (index >= 0) {
        entries_[static_cast<size_t>(index)].refused = true;
        return;
    }
    Entry entry;
    entry.position = target;
    entry.refused = true;
    entries_.push_back(entry);
}

int HelixTargetMemory::attempts(const Eigen::Vector3d& target) const {
    int most = 0;
    if (!target.allFinite()) {
        return most;
    }
    for (const Entry& entry : entries_) {
        if ((entry.position - target).squaredNorm() <= radius_ * radius_) {
            most = std::max(most, entry.attempts);
        }
    }
    return most;
}

bool HelixTargetMemory::blocked(const Eigen::Vector3d& target) const {
    if (!enabled() || !target.allFinite()) {
        return false;
    }
    for (const Entry& entry : entries_) {
        if (blocks(entry) && (entry.position - target).squaredNorm() <= radius_ * radius_) {
            return true;
        }
    }
    return false;
}

size_t HelixTargetMemory::numBlocked() const {
    if (!enabled()) {
        return 0;
    }
    size_t count = 0;
    for (const Entry& entry : entries_) {
        count += blocks(entry) ? 1u : 0u;
    }
    return count;
}

// =============================================================================
// Construction
// =============================================================================

HelixPlanner::HelixPlanner() : HelixPlanner(HelixPlannerConfig()) {}

namespace {
HelixSearchPrior::Config searchPriorConfig(const HelixPlannerConfig& c) {
    HelixSearchPrior::Config p;
    p.beta_low = c.search_beta_low;
    p.beta_hide = c.search_beta_hide;
    p.z_low = c.search_z_low;
    p.radius = c.search_radius;
    p.cell = c.search_cell;
    p.min_confidence = c.search_min_confidence;
    p.classes = c.search_classes;
    return p;
}
}  // namespace

HelixPlanner::HelixPlanner(const HelixPlannerConfig& config)
    : config_(config),
      utility_(config.utility),
      targets_(config.target_memory_radius, config.target_max_attempts),
      unknown_(config.unknown_memory_cell, config.unknown_decay) {
    search_prior_.configure(searchPriorConfig(config));
}

void HelixPlanner::setConfig(const HelixPlannerConfig& config) {
    config_ = config;
    utility_.setConfig(config.utility);
    targets_.configure(config.target_memory_radius, config.target_max_attempts);
    unknown_.configure(config.unknown_memory_cell, config.unknown_decay);
    search_prior_.configure(searchPriorConfig(config));
    resetLatticeCache();  // the cached values and regions follow from the config
}

void HelixPlanner::reset() {
    lc_ = LcState();
    targets_.reset();
    unknown_.clear();
    viewpoint_visits_.clear();
    resetLatticeCache();
}

std::tuple<int, int, int> HelixPlanner::viewpointKey(const Eigen::Isometry3d& pose) const {
    const double cell = config_.lattice_spacing > 0.0 ? config_.lattice_spacing : 0.5;
    const int bins = std::max(1, config_.lattice_yaws);
    const double turn = (yawOf(pose) + M_PI) / (2.0 * M_PI);  // [0, 1]
    int bin = static_cast<int>(std::floor(turn * bins + 0.5)) % bins;  // nearest lattice heading
    if (bin < 0) {
        bin += bins;
    }
    return std::make_tuple(static_cast<int>(std::floor(pose.translation().x() / cell)),
                           static_cast<int>(std::floor(pose.translation().y() / cell)), bin);
}

int HelixPlanner::viewpointVisits(const Eigen::Isometry3d& pose) const {
    const auto it = viewpoint_visits_.find(viewpointKey(pose));
    return it == viewpoint_visits_.end() ? 0 : it->second;
}

// =============================================================================
// Lattice cache
// =============================================================================

uint32_t HelixPlanner::EpochGrid::at(int ix, int iy) const {
    const long long dx = static_cast<long long>(ix) - x0;
    const long long dy = static_cast<long long>(iy) - y0;
    if (dx < 0 || dy < 0 || dx >= nx || dy >= ny) {
        return 0;
    }
    return epochs[static_cast<size_t>(dy * nx + dx)];
}

void HelixPlanner::EpochGrid::mark(int ix, int iy, uint32_t epoch) {
    constexpr int kGrow = 64;
    if (nx == 0 || ix < x0 || iy < y0 || ix >= x0 + nx || iy >= y0 + ny) {
        const int new_x0 = (nx == 0) ? ix - kGrow : std::min(x0, ix - kGrow);
        const int new_y0 = (ny == 0) ? iy - kGrow : std::min(y0, iy - kGrow);
        const int new_x1 = (nx == 0) ? ix + kGrow : std::max(x0 + nx, ix + kGrow);
        const int new_y1 = (ny == 0) ? iy + kGrow : std::max(y0 + ny, iy + kGrow);
        std::vector<uint32_t> grown(static_cast<size_t>(new_x1 - new_x0) *
                                        static_cast<size_t>(new_y1 - new_y0),
                                    0u);
        for (int y = 0; y < ny; ++y) {
            for (int x = 0; x < nx; ++x) {
                grown[static_cast<size_t>(y + y0 - new_y0) * (new_x1 - new_x0) +
                      static_cast<size_t>(x + x0 - new_x0)] =
                    epochs[static_cast<size_t>(y) * nx + x];
            }
        }
        epochs.swap(grown);
        x0 = new_x0;
        y0 = new_y0;
        nx = new_x1 - new_x0;
        ny = new_y1 - new_y0;
    }
    uint32_t& e = epochs[static_cast<size_t>(iy - y0) * nx + static_cast<size_t>(ix - x0)];
    e = std::max(e, epoch);
}

void HelixPlanner::resetLatticeCache() {
    cache_ = LatticeCache();
}

void HelixPlanner::noteMapChanges(const HelixMapChanges& changes) {
    if (!config_.lattice_cache) {
        return;
    }
    // A frame without a finite origin and a finite positive range, or a
    // changed cell that is not finite, cannot be placed on the dirty grid:
    // then anything may have changed. So also when the reports pile up
    // without a plan (memory bound).
    bool placeable = true;
    for (const HelixMapChanges::Frame& f : changes.frames) {
        placeable = placeable && f.origin.allFinite() && std::isfinite(f.range) && f.range > 0.0;
    }
    for (const Eigen::Vector3d& p : changes.map_cells) {
        placeable = placeable && p.allFinite();
    }
    if (!placeable || cache_.frames.size() + changes.frames.size() > kCacheMaxFrames ||
        cache_.map_cells.size() + changes.map_cells.size() > kCacheMaxCells) {
        markAllMapChanged();
    }
    if (cache_.report == ChangeReport::ALL) {
        // The next plan recomputes everything: the reports are not needed.
        cache_.frames.clear();
        cache_.map_cells.clear();
        return;
    }
    cache_.report = ChangeReport::KNOWN;
    cache_.frames.insert(cache_.frames.end(), changes.frames.begin(), changes.frames.end());
    cache_.map_cells.insert(cache_.map_cells.end(), changes.map_cells.begin(),
                            changes.map_cells.end());
}

void HelixPlanner::markAllMapChanged() {
    cache_.report = ChangeReport::ALL;
}

size_t HelixPlanner::latticeCacheSize() const {
    size_t n = 0;
    for (const auto& entry : cache_.positions) {
        for (const CacheHeading& h : entry.second.headings) {
            n += h.computed ? 1u : 0u;
        }
    }
    return n;
}

uint32_t HelixPlanner::latticeCacheComputedAt(const Eigen::Isometry3d& pose) const {
    if (!(cache_.occ_resolution > 0.0)) {
        return 0;
    }
    const HelixVoxelKey key = helixVoxelKeyOf(pose.translation(), cache_.occ_resolution);
    const auto it = cache_.positions.find(std::make_tuple(key.x, key.y, key.z));
    if (it == cache_.positions.end() || it->second.headings.empty()) {
        return 0;
    }
    const int yaws = static_cast<int>(it->second.headings.size());
    const double turn = (yawOf(pose) + M_PI) / (2.0 * M_PI);
    const int k = floorMod(static_cast<int>(std::lround(turn * yaws)), yaws);
    const CacheHeading& h = it->second.headings[static_cast<size_t>(k)];
    return h.computed ? h.computed_at : 0;
}

bool HelixPlanner::regionChangedSince(const CacheRegion& region, uint32_t epoch) const {
    const EpochGrid& g = cache_.grid;
    for (size_t r = 0; r < region.spans.size(); ++r) {
        const int iy = region.row0 + static_cast<int>(r);
        if (iy < g.y0 || iy >= g.y0 + g.ny) {
            continue;
        }
        const int lo = std::max(region.spans[r].first, g.x0);
        const int hi = std::min(region.spans[r].second, g.x0 + g.nx - 1);
        const uint32_t* row = g.epochs.data() + static_cast<size_t>(iy - g.y0) * g.nx;
        for (int ix = lo; ix <= hi; ++ix) {
            if (row[ix - g.x0] > epoch) {
                return true;
            }
        }
    }
    return false;
}

void HelixPlanner::updateLatticeCache(const HelixMapView& map, const HelixOccupancy* occ,
                                      HelixPlanStats& st) const {
    LatticeCache& c = cache_;
    ++c.epoch;
    const double occ_resolution = occ != nullptr ? occ->resolution() : 0.0;
    // Without a report of every change since the last plan, or with another
    // map, nothing cached can be trusted.
    const bool clear = c.report != ChangeReport::KNOWN || c.map != &map || c.occ != occ ||
                       c.map_resolution != map.resolution() ||
                       c.occ_resolution != occ_resolution;
    size_t marked = 0;
    const auto mark = [&](int ix, int iy) {
        if (c.grid.at(ix, iy) < c.epoch) {
            ++marked;
        }
        c.grid.mark(ix, iy, c.epoch);
    };
    if (clear) {
        c.positions.clear();
        c.grid.clear();
        st.lattice_cache_cleared = true;
    } else {
        // 1. Free-space layer: a voxel a frame changed touches one of its
        //    rays, so its footprint lies within one voxel diagonal of the
        //    frame's sector.
        const double voxel_reach = occ_resolution * std::sqrt(2.0) + kCacheSlack;
        for (const HelixMapChanges::Frame& f : c.frames) {
            if (!f.origin.allFinite() || !std::isfinite(f.range)) {
                continue;
            }
            double lo = 0.0, hi = 0.0;
            const std::vector<Eigen::Vector3d> corners(f.corners.begin(), f.corners.end());
            const bool pointed = azimuthInterval(corners, lo, hi);
            forEachCellNearSector(makeSector(f.origin.head<2>(), pointed, lo, hi, f.range),
                                  voxel_reach, mark);
        }
        // 2. Map cells the mapper changed: every coarse cell their voxel meets.
        const double res = map.resolution();
        if (config_.lattice_cache_check) {
            // Diagnostic: the changed cells the frames alone do not cover.
            for (const Eigen::Vector3d& p : c.map_cells) {
                if (!p.allFinite()) {
                    continue;
                }
                const HelixVoxelKey k = map.keyOf(p);
                bool covered = true;
                forEachCellInBox(Eigen::Vector2d(k.x * res, k.y * res),
                                 Eigen::Vector2d((k.x + 1) * res, (k.y + 1) * res),
                                 [&](int ix, int iy) {
                                     covered = covered && c.grid.at(ix, iy) == c.epoch;
                                 });
                st.lattice_cache_cells_outside_frames += covered ? 0u : 1u;
            }
        }
        for (const Eigen::Vector3d& p : c.map_cells) {
            if (!p.allFinite()) {
                continue;
            }
            const HelixVoxelKey k = map.keyOf(p);
            forEachCellInBox(Eigen::Vector2d(k.x * res, k.y * res),
                             Eigen::Vector2d((k.x + 1) * res, (k.y + 1) * res), mark);
        }
    }
    // 3. Regions of the unknown-space memory that noteGoalAttempt() changed
    //    (after a clear there is nothing left for them to make stale).
    if (!clear) {
        const double cell = unknown_.cell();
        for (const HelixVoxelKey& k : c.unknown_regions) {
            forEachCellInBox(Eigen::Vector2d(k.x * cell, k.y * cell),
                             Eigen::Vector2d((k.x + 1) * cell, (k.y + 1) * cell), mark);
        }
        // 4. Cells where the search prior's furniture footprint changed: an
        //    unknown ray that enters space there now has another weight.
        const double pc = search_prior_.cell();
        for (const HelixSearchPrior::Cell& k : c.prior_cells) {
            forEachCellInBox(Eigen::Vector2d(k.first * pc, k.second * pc),
                             Eigen::Vector2d((k.first + 1) * pc, (k.second + 1) * pc), mark);
        }
    }
    st.lattice_cache_dirty_cells = marked;
    c.report = ChangeReport::NONE;
    c.frames.clear();
    c.map_cells.clear();
    c.unknown_regions.clear();
    c.prior_cells.clear();
    c.map = &map;
    c.occ = occ;
    c.map_resolution = map.resolution();
    c.occ_resolution = occ_resolution;
    if (c.repeat_discount.empty()) {
        c.repeat_discount = utility_.repeatDiscountTable();
    }
}

void HelixPlanner::noteGoalAttempt(const HelixCandidate& candidate) {
    // The camera looked into these regions of unknown space (any goal type).
    unknown_.note(candidate.unknown_points);
    if (config_.lattice_cache && unknown_.enabled()) {
        // Their weight changed: a cached IG that read one of them is stale.
        for (const Eigen::Vector3d& p : candidate.unknown_points) {
            if (p.allFinite()) {
                cache_.unknown_regions.push_back(unknown_.keyOf(p));
            }
        }
    }
    if (candidate.lattice) {
        // A lattice goal has no target to count; its viewpoints are used.
        if (config_.lattice_novelty > 0.0) {
            std::set<std::tuple<int, int, int>> used;
            for (const Eigen::Isometry3d& pose : candidate.path_poses) {
                used.insert(viewpointKey(pose));
            }
            used.insert(viewpointKey(candidate.pose));
            for (const auto& key : used) {
                ++viewpoint_visits_[key];
            }
        }
        return;
    }
    if (candidate.type == HelixGoalType::SEMANTIC_UNCERTAINTY ||
        candidate.type == HelixGoalType::FRONTIER) {
        targets_.note(candidate.target);
    }
}

void HelixPlanner::blockGoalTarget(const HelixCandidate& candidate) {
    if (candidate.type == HelixGoalType::SEMANTIC_UNCERTAINTY ||
        candidate.type == HelixGoalType::FRONTIER) {
        targets_.block(candidate.target);
    }
}

double HelixPlanner::rankScore(const HelixCandidate& candidate) const {
    const double numerator = candidate.terms.total + typeBonus(candidate.type);
    if (config_.rate_utility && numerator > 0.0 && candidate.terms.time > 0.0) {
        return numerator / candidate.terms.time;
    }
    return numerator;
}

int HelixPlanner::activeLoopClosureLandmark() const {
    return lc_.active ? static_cast<int>(lc_.landmark_id) : -1;
}

bool HelixPlanner::inLoopClosureCooldown(uint32_t landmark_id, double now_sec) const {
    return inCooldown(lc_, landmark_id, now_sec);
}

bool HelixPlanner::inCooldown(const LcState& lc, uint32_t landmark_id,
                              double now_sec) const {
    const auto it = lc.completed_at.find(landmark_id);
    return it != lc.completed_at.end() && (now_sec - it->second) < config_.lc_cooldown;
}

double HelixPlanner::typeBonus(HelixGoalType type) const {
    switch (type) {
        case HelixGoalType::LOOP_CLOSURE:         return config_.bonus_lc;
        case HelixGoalType::OBJECT_REOBSERVATION: return config_.bonus_reobs;
        case HelixGoalType::SEMANTIC_UNCERTAINTY: return config_.bonus_vacuity;
        case HelixGoalType::FRONTIER:             return config_.bonus_frontier;
    }
    return 0.0;
}

std::vector<double> HelixPlanner::frontierStandoffRadii() const {
    const double range = config_.utility.sensor.range;
    std::vector<double> radii;
    for (double factor : config_.frontier_standoff_factors) {
        if (std::isfinite(factor) && factor >= 0.0) {
            radii.push_back(factor * range);
        }
    }
    if (radii.empty()) {
        const double factor = config_.frontier_standoff_factor;
        radii.push_back(((std::isfinite(factor) && factor >= 0.0) ? factor : 0.7) * range);
    }
    return radii;
}

// =============================================================================
// Geometry helpers
// =============================================================================

Eigen::Isometry3d HelixPlanner::lookAt(const Eigen::Vector3d& position,
                                       const Eigen::Vector3d& target) {
    return poseFromYaw(position, std::atan2(target.y() - position.y(),
                                            target.x() - position.x()));
}

std::vector<Eigen::Isometry3d> HelixPlanner::ringViewpoints(const Eigen::Vector3d& target,
                                                            double radius,
                                                            double z,
                                                            int count) {
    const int n = std::max(count, 1);
    std::vector<Eigen::Isometry3d> poses;
    poses.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double angle = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(n);
        const Eigen::Vector3d position(target.x() + radius * std::cos(angle),
                                       target.y() + radius * std::sin(angle),
                                       z);
        // The target is at heading angle + pi from the sample.
        poses.push_back(poseFromYaw(position, wrapAngle(angle + M_PI)));
    }
    return poses;
}

double HelixPlanner::maxPositionVariance(const HelixLandmark& landmark) {
    return std::max(landmark.position_cov(0, 0),
                    std::max(landmark.position_cov(1, 1), landmark.position_cov(2, 2)));
}

bool HelixPlanner::rankedBefore(const HelixCandidate& a, const HelixCandidate& b) {
    if (a.score != b.score) return a.score > b.score;
    if (a.type != b.type) return a.type < b.type;
    if (a.target_landmark_id != b.target_landmark_id) {
        return a.target_landmark_id < b.target_landmark_id;
    }
    const Eigen::Vector3d pa = a.pose.translation();
    const Eigen::Vector3d pb = b.pose.translation();
    if (pa.x() != pb.x()) return pa.x() < pb.x();
    if (pa.y() != pb.y()) return pa.y() < pb.y();
    if (pa.z() != pb.z()) return pa.z() < pb.z();
    return yawOf(a.pose) < yawOf(b.pose);
}

// =============================================================================
// Clustering
// =============================================================================

std::vector<HelixCluster> HelixPlanner::greedyCluster(
        const std::vector<Eigen::Vector3d>& points,
        const std::vector<double>& weights,
        double radius,
        int min_size,
        int max_clusters) {
    const bool weighted = !points.empty() && weights.size() == points.size();
    const double radius_sq = radius * radius;

    std::vector<HelixCluster> clusters;
    for (size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d& p = points[i];
        HelixCluster* home = nullptr;
        for (auto& cluster : clusters) {
            if ((p - cluster.seed).squaredNorm() <= radius_sq) {
                home = &cluster;
                break;
            }
        }
        if (home == nullptr) {
            clusters.emplace_back();
            home = &clusters.back();
            home->seed = p;
        }
        home->members.push_back(p);
        if (weighted) {
            home->weights.push_back(weights[i]);
        }
    }

    const size_t min_members = static_cast<size_t>(std::max(min_size, 1));
    clusters.erase(std::remove_if(clusters.begin(), clusters.end(),
                                  [min_members](const HelixCluster& c) {
                                      return c.members.size() < min_members;
                                  }),
                   clusters.end());

    std::stable_sort(clusters.begin(), clusters.end(),
                     [](const HelixCluster& a, const HelixCluster& b) {
                         return a.members.size() > b.members.size();
                     });

    if (max_clusters > 0 && clusters.size() > static_cast<size_t>(max_clusters)) {
        clusters.resize(static_cast<size_t>(max_clusters));
    }

    for (auto& cluster : clusters) {
        Eigen::Vector3d sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d weighted_sum = Eigen::Vector3d::Zero();
        double weight_sum = 0.0;
        for (size_t i = 0; i < cluster.members.size(); ++i) {
            sum += cluster.members[i];
            if (weighted) {
                weighted_sum += cluster.weights[i] * cluster.members[i];
                weight_sum += cluster.weights[i];
            }
        }
        const double count = static_cast<double>(cluster.members.size());
        if (weighted && weight_sum > 0.0) {
            cluster.centroid = weighted_sum / weight_sum;
        } else {
            cluster.centroid = sum / count;
        }
        cluster.mean_vacuity = weighted ? weight_sum / count : 0.0;
    }
    return clusters;
}

std::vector<HelixCoarseCell> HelixPlanner::coarseCells(const HelixMapView& map,
                                                       int coarse_factor,
                                                       double repeat_decay) {
    const int factor = std::max(coarse_factor, 1);

    // rho = repeat_decay^n for the observation counts met so far.
    std::vector<double> discounts;
    const auto discount = [&](uint16_t num_obs) {
        while (discounts.size() <= num_obs) {
            discounts.push_back(helixRepeatDiscount(
                repeat_decay, static_cast<uint16_t>(discounts.size())));
        }
        return discounts[num_obs];
    };

    // Vacuity sums in 2^-32 fixed point: integer addition is exact, so the
    // mean does not depend on the hash iteration order of the map.
    constexpr double kScale = 4294967296.0;  // 2^32
    struct Sum {
        unsigned long long vacuity = 0;
        int count = 0;
    };
    std::unordered_map<HelixVoxelKey, Sum, HelixVoxelKeyHash> sums;
    for (const auto& entry : map.cells()) {
        const double vacuity = static_cast<double>(entry.second.vacuity);
        if (!std::isfinite(vacuity)) {
            continue;
        }
        HelixVoxelKey key;
        key.x = floorDiv(entry.first.x, factor);
        key.y = floorDiv(entry.first.y, factor);
        key.z = floorDiv(entry.first.z, factor);
        Sum& sum = sums[key];
        sum.vacuity += static_cast<unsigned long long>(std::llround(
            std::clamp(vacuity * discount(entry.second.num_obs), 0.0, 1.0) * kScale));
        ++sum.count;
    }

    const double coarse_resolution = map.resolution() * static_cast<double>(factor);
    std::vector<HelixCoarseCell> cells;
    cells.reserve(sums.size());
    for (const auto& entry : sums) {
        HelixCoarseCell cell;
        cell.key = entry.first;
        cell.center = helixVoxelCenter(entry.first, coarse_resolution);
        cell.num_cells = entry.second.count;
        cell.vacuity = static_cast<double>(entry.second.vacuity) /
                       static_cast<double>(entry.second.count) / kScale;
        cells.push_back(cell);
    }
    std::sort(cells.begin(), cells.end(),
              [](const HelixCoarseCell& a, const HelixCoarseCell& b) {
                  return a.key < b.key;
              });
    return cells;
}

std::vector<HelixCluster> HelixPlanner::keepUnblocked(std::vector<HelixCluster> clusters,
                                                      const HelixTargetMemory* memory,
                                                      int max_clusters,
                                                      size_t* num_blocked) {
    size_t blocked = 0;
    if (memory != nullptr && memory->enabled()) {
        const auto first_blocked = std::remove_if(
            clusters.begin(), clusters.end(),
            [memory](const HelixCluster& c) { return memory->blocked(c.centroid); });
        blocked = static_cast<size_t>(clusters.end() - first_blocked);
        clusters.erase(first_blocked, clusters.end());
    }
    if (max_clusters > 0 && clusters.size() > static_cast<size_t>(max_clusters)) {
        clusters.resize(static_cast<size_t>(max_clusters));
    }
    if (num_blocked != nullptr) {
        *num_blocked = blocked;
    }
    return clusters;
}

std::vector<HelixCluster> HelixPlanner::clusterVacuity(const HelixMapView& map,
                                                       size_t* num_seeds,
                                                       const HelixTargetMemory* memory,
                                                       size_t* num_blocked) const {
    std::vector<HelixCoarseCell> seeds;
    for (const auto& cell :
         coarseCells(map, config_.coarse_factor, utility_.config().repeat_decay)) {
        if (cell.vacuity > config_.tau_vacuity) {
            seeds.push_back(cell);
        }
    }
    std::sort(seeds.begin(), seeds.end(),
              [](const HelixCoarseCell& a, const HelixCoarseCell& b) {
                  if (a.vacuity != b.vacuity) return a.vacuity > b.vacuity;
                  return a.key < b.key;
              });
    if (num_seeds != nullptr) {
        *num_seeds = seeds.size();
    }

    std::vector<Eigen::Vector3d> points;
    std::vector<double> weights;
    points.reserve(seeds.size());
    weights.reserve(seeds.size());
    for (const auto& cell : seeds) {
        points.push_back(cell.center);
        weights.push_back(cell.vacuity);
    }
    // Every cluster first: a blocked one must not use up a max_clusters slot.
    return keepUnblocked(greedyCluster(points, weights, config_.cluster_radius,
                                       config_.min_cluster_size, 0),
                         memory, config_.max_clusters, num_blocked);
}

std::vector<HelixCluster> HelixPlanner::clusterFrontiers(const HelixMapView& map,
                                                         const HelixOccupancy* occ,
                                                         double robot_z,
                                                         size_t* num_frontier_cells,
                                                         bool* legacy_used,
                                                         const HelixTargetMemory* memory,
                                                         size_t* num_blocked) const {
    std::vector<Eigen::Vector3d> cells;
    if (occ != nullptr) {
        cells = occ->frontierVoxels(robot_z + config_.frontier_z_below,
                                    robot_z + config_.frontier_z_above);
    } else {
        cells = map.frontierCells(static_cast<int8_t>(
            std::min(std::max(config_.frontier_free_cost, 0), 100)));
    }
    if (num_frontier_cells != nullptr) {
        *num_frontier_cells = cells.size();
    }
    if (legacy_used != nullptr) {
        *legacy_used = (occ == nullptr);
    }
    return keepUnblocked(greedyCluster(cells, std::vector<double>(),
                                       config_.frontier_cluster_radius,
                                       config_.min_frontier_cluster, 0),
                         memory, config_.max_clusters, num_blocked);
}

// =============================================================================
// Candidate generation (unscored)
// =============================================================================

std::vector<HelixCandidate> HelixPlanner::loopClosureCandidates(
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        double now_sec) const {
    return loopClosureCandidatesFor(lc_, robot_pose, landmarks, now_sec);
}

std::vector<HelixCandidate> HelixPlanner::loopClosureCandidatesFor(
        const LcState& lc,
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        double now_sec) const {
    const Eigen::Vector3d robot = robot_pose.translation();
    const double standoff = std::max(config_.lc_standoff, 0.0);

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const HelixLandmark* lm : sortedById(landmarks)) {
        if (!lm->confirmed) continue;
        if (!(maxPositionVariance(*lm) > config_.tau_lc)) continue;
        if (inCooldown(lc, lm->id, now_sec)) continue;

        HelixCandidate c;
        c.type = HelixGoalType::LOOP_CLOSURE;
        c.target_landmark_id = static_cast<int>(lm->id);
        c.target = lm->position;
        c.group = group++;

        // The viewpoint already commanded for the active goal, as long as it
        // still stands off the landmark's current position and still faces it
        // (the landmark estimate may have moved since activation).
        if (lc.active && lc.landmark_id == lm->id) {
            const Eigen::Vector3d stored = lc.viewpoint.translation();
            const double d = horizontalDistance(stored, lm->position);
            const double bearing = std::atan2(lm->position.y() - stored.y(),
                                              lm->position.x() - stored.x());
            const double yaw_error =
                (d > 1e-6) ? std::fabs(wrapAngle(yawOf(lc.viewpoint) - bearing)) : 0.0;
            if (std::fabs(d - standoff) <= config_.lc_reach_dist &&
                yaw_error <= config_.lc_reach_yaw) {
                c.pose = lc.viewpoint;
                c.preferred = true;
                out.push_back(c);
            }
        }

        // Direct viewpoint: on the robot's side of the landmark.
        Eigen::Vector3d dir = robot - lm->position;
        dir.z() = 0.0;
        const double norm = dir.norm();
        if (norm < 1e-6) {
            dir = Eigen::Vector3d::UnitX();
        } else {
            dir /= norm;
        }
        Eigen::Vector3d viewpoint = lm->position + standoff * dir;
        viewpoint.z() = robot.z();
        c.pose = lookAt(viewpoint, lm->position);
        c.preferred = true;
        out.push_back(c);

        // Fallback ring at the same radius.
        c.preferred = false;
        for (const auto& pose : ringViewpoints(lm->position, standoff, robot.z(),
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::reobservationCandidates(
        const Eigen::Isometry3d& robot_pose,
        const HelixLandmarkList& landmarks,
        const std::set<uint32_t>& exclude_ids) const {
    const double z = robot_pose.translation().z();

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const HelixLandmark* lm : sortedById(landmarks)) {
        if (!lm->confirmed) continue;
        if (!(maxPositionVariance(*lm) > config_.tau_obs)) continue;
        if (exclude_ids.count(lm->id) > 0) continue;

        HelixCandidate c;
        c.type = HelixGoalType::OBJECT_REOBSERVATION;
        c.target_landmark_id = static_cast<int>(lm->id);
        c.target = lm->position;
        c.group = group++;
        for (const auto& pose : ringViewpoints(lm->position,
                                               std::max(config_.reobs_standoff, 0.0), z,
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::vacuityCandidates(
        const HelixMapView& map,
        const Eigen::Isometry3d& robot_pose,
        HelixPlanStats* stats) const {
    const double z = robot_pose.translation().z();

    size_t num_seeds = 0;
    size_t num_blocked = 0;
    const std::vector<HelixCluster> clusters =
        clusterVacuity(map, &num_seeds, &targets_, &num_blocked);
    if (stats != nullptr) {
        stats->num_high_vacuity_cells = num_seeds;
        stats->num_vacuity_clusters = clusters.size();
        stats->num_vacuity_clusters_blocked = num_blocked;
    }

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const auto& cluster : clusters) {
        HelixCandidate c;
        c.type = HelixGoalType::SEMANTIC_UNCERTAINTY;
        c.target_vacuity = cluster.mean_vacuity;
        c.target = cluster.centroid;
        c.group = group++;
        for (const auto& pose : ringViewpoints(cluster.centroid,
                                               std::max(config_.reobs_standoff, 0.0), z,
                                               config_.num_ring_viewpoints)) {
            c.pose = pose;
            out.push_back(c);
        }
    }
    return out;
}

std::vector<HelixCandidate> HelixPlanner::frontierCandidates(
        const HelixMapView& map,
        const HelixOccupancy* occ,
        const Eigen::Isometry3d& robot_pose,
        HelixPlanStats* stats) const {
    const double z = robot_pose.translation().z();

    size_t num_cells = 0;
    size_t num_blocked = 0;
    bool legacy = false;
    const std::vector<HelixCluster> clusters =
        clusterFrontiers(map, occ, z, &num_cells, &legacy, &targets_, &num_blocked);
    if (stats != nullptr) {
        stats->num_frontier_cells = num_cells;
        stats->num_frontier_clusters = clusters.size();
        stats->num_frontier_clusters_blocked = num_blocked;
        stats->legacy_frontiers_used = legacy;
    }

    const std::vector<double> radii = frontierStandoffRadii();

    std::vector<HelixCandidate> out;
    int group = 0;
    for (const auto& cluster : clusters) {
        HelixCandidate c;
        c.type = HelixGoalType::FRONTIER;
        c.target = cluster.centroid;
        c.group = group++;
        for (double radius : radii) {
            for (const auto& pose : ringViewpoints(cluster.centroid, radius, z,
                                                   config_.num_ring_viewpoints)) {
                c.pose = pose;
                out.push_back(c);
            }
        }
    }
    return out;
}

// =============================================================================
// Viewpoint lattice
// =============================================================================

double HelixPlanner::framesGain(const HelixMapView& map, const HelixOccupancy* occ,
                                const std::vector<Eigen::Isometry3d>& poses,
                                const HelixFreeMask* free_mask) const {
    std::vector<HelixUtility::RayStats> frames;
    frames.reserve(poses.size());
    for (const Eigen::Isometry3d& pose : poses) {
        frames.push_back(utility_.castRays(map, pose, occ, free_mask));
    }
    double unknown = 0.0;
    const double ig =
        frames.empty() ? 0.0
                       : utility_.informationGain(frames, map, unknown_.enabled() ? &unknown_ : nullptr, &unknown, nullptr,
                                                  search_prior_.enabled() ? &search_prior_ : nullptr);
    return utility_.config().weights.w_ig * ((config_.enable_p4 ? unknown : 0.0) +
                                             (config_.enable_p3 ? config_.lattice_hit_weight * (ig - unknown) : 0.0));
}

std::vector<Eigen::Vector3d> HelixPlanner::unknownPointsOf(const HelixMapView& map,
                                                           const HelixOccupancy* occ,
                                                           const Eigen::Isometry3d& robot_pose,
                                                           const Eigen::Isometry3d& viewpoint,
                                                           const HelixFreeMask* free_mask) const {
    std::vector<HelixUtility::RayStats> frames;
    for (const Eigen::Isometry3d& pose : utility_.pathFrames(robot_pose, viewpoint)) {
        frames.push_back(utility_.castRays(map, pose, occ, free_mask));
    }
    std::vector<Eigen::Vector3d> points;
    utility_.informationGain(frames, map, &unknown_, nullptr, &points);
    return points;
}

std::vector<HelixCandidate> HelixPlanner::latticeGoals(const HelixMapView& map,
                                                       const HelixOccupancy* occ,
                                                       const Eigen::Isometry3d& robot_pose,
                                                       HelixPlanStats* stats) const {
    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;
    std::vector<HelixCandidate> out;
    if (occ == nullptr || !(config_.enable_p3 || config_.enable_p4) || !poseFinite(robot_pose)) {
        return out;
    }
    const Clock::time_point t_first = Clock::now();
    HelixFreeMask mask;
    if (config_.lattice_free_mask) {
        mask.build(map, *occ);
    }
    const HelixFreeMask* free_mask = mask.empty() ? nullptr : &mask;
    st.ms_lattice_mask = elapsedMs(t_first);
    const double z = robot_pose.translation().z();
    const double res = occ->config().resolution;
    const int step = std::max(1, static_cast<int>(std::lround(config_.lattice_spacing / res)));
    const int yaws = std::max(1, config_.lattice_yaws);
    const HelixWeights& w = utility_.config().weights;
    HelixTierStats& frontier_stats = st.tier(HelixGoalType::FRONTIER);

    // A lattice goal is named after the larger part of its gain; with a tier
    // switched off its part of the gain is left out.
    const auto finish = [&](HelixCandidate& c) {
        const double unknown_part = config_.enable_p4 ? c.terms.ig_unknown : 0.0;
        const double hit_part =
            config_.enable_p3 ? config_.lattice_hit_weight * (c.terms.ig - c.terms.ig_unknown) : 0.0;
        c.type = (!config_.enable_p3 || (config_.enable_p4 && unknown_part >= hit_part))
                     ? HelixGoalType::FRONTIER
                     : HelixGoalType::SEMANTIC_UNCERTAINTY;
        c.terms.total -= w.w_ig * (c.terms.ig - (unknown_part + hit_part));
        if (config_.lattice_novelty > 0.0) {
            c.terms.total +=
                config_.lattice_novelty * std::pow(0.5, static_cast<double>(viewpointVisits(c.pose)));
        }
        c.score = rankScore(c);
        return termsFinite(c.terms) && std::isfinite(c.score);
    };

    HelixEvalOptions first_pass;
    first_pass.path_frames = false;
    first_pass.unknown_memory = unknown_.enabled() ? &unknown_ : nullptr;
    first_pass.have_point_costs = true;
    first_pass.free_mask = free_mask;
    // Search-and-rescue prior: the furniture footprint of this map; where it
    // changed, a cached gain read another weight and is stale.
    if (search_prior_.usesMap()) {
        const std::vector<HelixSearchPrior::Cell> changed = search_prior_.build(map);
        if (config_.lattice_cache) {
            cache_.prior_cells.insert(cache_.prior_cells.end(), changed.begin(), changed.end());
        }
    }
    first_pass.search_prior = search_prior_.enabled() ? &search_prior_ : nullptr;

    // Free voxels of the layer that holds the robot altitude, on the grid,
    // and the robot's own position (a turn on the spot is a viewpoint too).
    // grid_keys[i] is the grid cell of positions[i]; the robot's own
    // position, when it is off the grid, has none (it is never cached).
    std::vector<Eigen::Vector3d> positions;
    std::vector<HelixOccupancy::Key> grid_keys;
    const int layer = occ->keyOf(robot_pose.translation()).z;
    bool robot_on_grid = false;
    for (const HelixOccupancy::Key& key : occ->freeKeys(z - res, z + res)) {
        if (key.z != layer || floorMod(key.x, step) != 0 || floorMod(key.y, step) != 0) {
            continue;
        }
        Eigen::Vector3d position = occ->centerOf(key);
        position.z() = z;
        robot_on_grid = robot_on_grid || (position - robot_pose.translation()).norm() < 0.5 * res;
        positions.push_back(position);
        grid_keys.push_back(key);
    }
    if (utility_.config().allow_unknown_viewpoint && !positions.empty()) {
        // Optimistic: grid positions in unknown space within 1 m (in x and
        // y) of a known-free grid position.
        std::set<std::pair<int, int>> known;
        for (const Eigen::Vector3d& p : positions) {
            const HelixOccupancy::Key key = occ->keyOf(p);
            known.insert({key.x, key.y});
        }
        const int reach = std::max(1, static_cast<int>(std::lround(1.0 / (step * res))));
        std::set<std::pair<int, int>> added;
        for (const auto& cell : known) {
            for (int dx = -reach; dx <= reach; ++dx) {
                for (int dy = -reach; dy <= reach; ++dy) {
                    const std::pair<int, int> at(cell.first + dx * step, cell.second + dy * step);
                    if (known.count(at) != 0 || added.count(at) != 0) {
                        continue;
                    }
                    HelixOccupancy::Key key;
                    key.x = at.first;
                    key.y = at.second;
                    key.z = layer;
                    if (occ->state(key) != HelixOccState::UNKNOWN) {
                        continue;
                    }
                    added.insert(at);
                    Eigen::Vector3d position = occ->centerOf(key);
                    position.z() = z;
                    positions.push_back(position);
                    grid_keys.push_back(key);
                }
            }
        }
    }
    if (config_.lattice_sample > 0) {
        // Baseline: a random draw of the grid positions that pass the gates,
        // kept in the order of the grid.
        std::vector<std::pair<double, size_t>> order;
        order.reserve(positions.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            order.emplace_back(unitHash(lattice_seed_, grid_keys[i].x, grid_keys[i].y, -1), i);
        }
        std::sort(order.begin(), order.end());
        std::vector<size_t> drawn;
        for (const auto& entry : order) {
            if (drawn.size() >= static_cast<size_t>(config_.lattice_sample)) {
                break;
            }
            const Eigen::Vector3d& position = positions[entry.second];
            if (!targets_.blocked(position) &&
                utility_.viewpointValid(map, occ, position, free_mask) &&
                utility_.collisionRisk(map, position, robot_pose.translation(), occ, free_mask) <=
                    config_.risk_gate) {
                drawn.push_back(entry.second);
            }
        }
        std::sort(drawn.begin(), drawn.end());
        std::vector<Eigen::Vector3d> kept_positions;
        std::vector<HelixOccupancy::Key> kept_keys;
        robot_on_grid = false;
        for (const size_t i : drawn) {
            robot_on_grid =
                robot_on_grid || (positions[i] - robot_pose.translation()).norm() < 0.5 * res;
            kept_positions.push_back(positions[i]);
            kept_keys.push_back(grid_keys[i]);
        }
        positions = std::move(kept_positions);
        grid_keys = std::move(kept_keys);
    }
    if (config_.lattice_frontier_views) {
        // Baseline: circles around the frontier clusters, the viewpoints of
        // frontier-based planners, instead of the grid.
        const std::vector<double> radii = frontierStandoffRadii();
        std::vector<Eigen::Vector3d> around;
        for (const HelixCluster& cluster : clusterFrontiers(map, occ, z)) {
            for (const double radius : radii) {
                for (const Eigen::Isometry3d& pose : ringViewpoints(
                         cluster.centroid, radius, z, config_.num_ring_viewpoints)) {
                    const Eigen::Vector3d position = pose.translation();
                    if (!targets_.blocked(position) &&
                        utility_.viewpointValid(map, occ, position, free_mask) &&
                        utility_.collisionRisk(map, position, robot_pose.translation(), occ,
                                               free_mask) <= config_.risk_gate) {
                        around.push_back(position);
                    }
                }
            }
        }
        if (!around.empty()) {
            positions = std::move(around);
            grid_keys.clear();  // off the grid, so never cached
            robot_on_grid = false;
        }
    }
    const size_t num_grid = grid_keys.size();
    if (!robot_on_grid) {
        positions.push_back(robot_pose.translation());
    }

    // ── lattice cache: apply the changes, find each grid position's entry ──
    const bool use_cache = config_.lattice_cache;
    std::vector<CachePosition*> entries(positions.size(), nullptr);
    std::array<double, 256> novelty{};
    // The planner frustum's azimuth interval relative to the heading (the
    // cone of its four corner rays after the mount pitch).
    bool frustum_pointed = false;
    double frustum_lo = 0.0, frustum_hi = 0.0;
    if (use_cache) {
        updateLatticeCache(map, occ, st);
        novelty = HelixUtility::noveltyTable(map);
        const HelixSensorModel& sensor = utility_.config().sensor;
        const double half_w = std::tan(0.5 * std::clamp(sensor.fov_h, 1e-3, M_PI - 1e-3));
        const double half_h = std::tan(0.5 * std::clamp(sensor.fov_v, 1e-3, M_PI - 1e-3));
        const Eigen::Matrix3d mount =
            HelixUtility::sensorPose(sensor, Eigen::Isometry3d::Identity()).rotation();
        std::vector<Eigen::Vector3d> corners;
        for (const double sy : {-1.0, 1.0}) {
            for (const double sz : {-1.0, 1.0}) {
                corners.push_back(mount * Eigen::Vector3d(1.0, sy * half_w, sz * half_h).normalized());
            }
        }
        frustum_pointed = azimuthInterval(corners, frustum_lo, frustum_hi);
        for (size_t i = 0; i < num_grid; ++i) {
            const HelixOccupancy::Key& key = grid_keys[i];
            CachePosition& e = cache_.positions[std::make_tuple(key.x, key.y, key.z)];
            if (e.position != positions[i] || static_cast<int>(e.headings.size()) != yaws) {
                e = CachePosition();  // new, or another altitude
                e.position = positions[i];
                e.headings.resize(static_cast<size_t>(yaws));
                e.epoch = cache_.epoch;
            }
            entries[i] = &e;
        }
    }
    const uint32_t epoch = cache_.epoch;
    const double sensor_range = utility_.config().sensor.range;
    const double body_reach =
        std::max({utility_.config().robot_radius, utility_.config().clearance_radius, 0.0}) +
        kCacheCell;

    // The read region of a heading: the frustum's sector from the sensor
    // centre, dilated by one coarse cell (a ray reads a voxel whose centre
    // lies within half a voxel diagonal of it).
    const auto headingRegion = [&](const Eigen::Isometry3d& pose) {
        const Eigen::Isometry3d sensor = HelixUtility::sensorPose(utility_.config().sensor, pose);
        const double yaw = yawOf(pose);
        const CacheSector sector = makeSector(sensor.translation().head<2>(), frustum_pointed,
                                              yaw + frustum_lo, yaw + frustum_hi, sensor_range);
        CacheRegion region;
        bool first = true;
        forEachCellNearSector(sector, kCacheCell, [&](int ix, int iy) {
            if (first) {
                region.row0 = iy;
                first = false;
            }
            const size_t r = static_cast<size_t>(iy - region.row0);
            if (r >= region.spans.size()) {
                region.spans.resize(r + 1, std::make_pair(1, 0));  // (1, 0): empty
            }
            auto& span = region.spans[r];
            if (span.first > span.second) {
                span = std::make_pair(ix, ix);
            } else {
                span.first = std::min(span.first, ix);
                span.second = std::max(span.second, ix);
            }
        });
        return region;
    };
    // The read region of a position: the box of the body and clearance
    // balls, widened by one coarse cell.
    const auto positionRegion = [&](const Eigen::Vector3d& p) {
        CacheRegion region;
        const Eigen::Vector2d c = p.head<2>();
        const Eigen::Vector2d reach(body_reach, body_reach);
        bool first = true;
        forEachCellInBox(c - reach, c + reach, [&](int ix, int iy) {
            if (first) {
                region.row0 = iy;
                first = false;
            }
            const size_t r = static_cast<size_t>(iy - region.row0);
            if (r >= region.spans.size()) {
                region.spans.resize(r + 1, std::make_pair(ix, ix));
            }
            region.spans[r].first = std::min(region.spans[r].first, ix);
            region.spans[r].second = std::max(region.spans[r].second, ix);
        });
        return region;
    };

    // The part of evaluate(first_pass) that reads the map near the viewpoint
    // only (the ray cast and the gains that follow from it alone).
    const auto localGains = [&](const Eigen::Isometry3d& pose, const HelixEvalOptions& pass,
                                CacheHeading& h) {
        const HelixUtility::RayStats rays = utility_.castRays(map, pose, occ, free_mask);
        h.ig_unknown = 0.0;
        if (pass.unknown_memory != nullptr || pass.search_prior != nullptr) {
            h.ig = utility_.informationGain(rays, map, pass.unknown_memory, &h.ig_unknown,
                                            pass.search_prior);
        } else {
            h.ig = utility_.informationGain(rays);
            if (utility_.config().ig_counts_unknown && rays.num_rays > 0) {
                h.ig_unknown =
                    static_cast<double>(rays.num_unknown) / static_cast<double>(rays.num_rays);
            }
        }
        h.tr = utility_.taskRelevance(rays);
        h.removable = utility_.removableVacuity(rays);
        h.num_rays = rays.num_rays;
        h.num_unknown = rays.num_unknown;
        h.hits.resize(rays.hits.size());
        for (size_t j = 0; j < rays.hits.size(); ++j) {
            h.hits[j].num_obs = rays.hits[j].cell.num_obs;
            h.hits[j].pred_class = rays.hits[j].cell.pred_class;
        }
    };
    const auto sameGains = [](const CacheHeading& a, const CacheHeading& b) {
        if (!(a.ig == b.ig && a.ig_unknown == b.ig_unknown && a.tr == b.tr &&
              a.removable == b.removable && a.num_rays == b.num_rays &&
              a.num_unknown == b.num_unknown && a.hits.size() == b.hits.size())) {
            return false;
        }
        for (size_t j = 0; j < a.hits.size(); ++j) {
            if (a.hits[j].num_obs != b.hits[j].num_obs ||
                a.hits[j].pred_class != b.hits[j].pred_class) {
                return false;
            }
        }
        return true;
    };

    // ── first pass: every position, in parallel; results by position index
    //    so that the merged list has the serial order ──────────────────────
    struct PositionResult {
        int blocked = 0;
        int positions = 0;
        int generated = 0;
        int rejected_invalid = 0;
        int rejected_risk = 0;
        int rejected_at_robot = 0;
        int rejected_nonfinite = 0;
        int position_reused = 0;
        int position_computed = 0;
        int headings_reused = 0;
        int headings_computed = 0;
        int checked = 0;
        int mismatches = 0;
        std::vector<HelixCandidate> candidates;
    };
    std::vector<PositionResult> results(positions.size());
    const long num_positions = static_cast<long>(positions.size());

#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < num_positions; ++i) {
        const Eigen::Vector3d& position = positions[static_cast<size_t>(i)];
        PositionResult& r = results[static_cast<size_t>(i)];
        if (targets_.blocked(position)) {
            r.blocked = 1;
            continue;
        }
        CachePosition* e = entries[static_cast<size_t>(i)];
        if (e != nullptr) {
            if (!e->has_region) {
                e->region = positionRegion(position);
                e->has_region = true;
            }
            if (regionChangedSince(e->region, e->epoch)) {
                e->has_valid = e->has_clearance = e->has_c3d = false;
            }
            e->epoch = epoch;  // what it holds is valid now
            (e->has_valid ? r.position_reused : r.position_computed) = 1;
        }
        if (e != nullptr && config_.lattice_cache_check) {
            // Test aid: what is reused must equal a fresh value.
            if (e->has_valid) {
                ++r.checked;
                r.mismatches +=
                    utility_.viewpointValid(map, occ, position, free_mask) == e->valid ? 0 : 1;
            }
            if (e->has_clearance) {
                ++r.checked;
                r.mismatches +=
                    utility_.clearanceRisk(map, position, occ, free_mask) == e->clearance ? 0 : 1;
            }
            if (e->has_c3d) {
                ++r.checked;
                r.mismatches +=
                    utility_.costmap3D(map, position, occ, free_mask) == e->c3d ? 0 : 1;
            }
        }
        bool valid = false;
        if (e != nullptr) {
            if (!e->has_valid) {
                e->valid = utility_.viewpointValid(map, occ, position, free_mask);
                e->has_valid = true;
            }
            valid = e->valid;
        } else {
            valid = utility_.viewpointValid(map, occ, position, free_mask);
        }
        if (!valid) {
            r.generated += yaws;
            r.rejected_invalid += yaws;
            continue;
        }
        HelixEvalOptions pass = first_pass;
        if (e != nullptr) {
            if (!e->has_clearance) {
                e->clearance = utility_.clearanceRisk(map, position, occ, free_mask);
                e->has_clearance = true;
            }
            pass.risk = HelixUtility::combineRisk(
                e->clearance,
                utility_.approachRisk(map, position, robot_pose.translation(), occ, free_mask));
        } else {
            pass.risk =
                utility_.collisionRisk(map, position, robot_pose.translation(), occ, free_mask);
        }
        if (!(pass.risk <= config_.risk_gate)) {
            r.generated += yaws;
            r.rejected_risk += yaws;
            continue;
        }
        if (e != nullptr) {
            if (!e->has_c3d) {
                e->c3d = utility_.costmap3D(map, position, occ, free_mask);
                e->has_c3d = true;
            }
            pass.c3d = e->c3d;
        } else {
            pass.c3d = utility_.costmap3D(map, position, occ, free_mask);
        }
        r.positions = 1;

        const double dist = (position - robot_pose.translation()).norm();
        for (int k = 0; k < yaws; ++k) {
            HelixCandidate c;
            c.lattice = true;
            c.target = position;
            c.pose = poseFromYaw(position, -M_PI + (2.0 * M_PI * k) / yaws);
            if (config_.min_goal_dist > 0.0 && dist < config_.min_goal_dist &&
                std::fabs(wrapAngle(yawOf(c.pose) - yawOf(robot_pose))) < config_.min_goal_yaw) {
                ++r.generated;
                ++r.rejected_at_robot;
                continue;
            }
            if (e != nullptr) {
                CacheHeading& h = e->headings[static_cast<size_t>(k)];
                if (!h.has_region) {
                    h.region = headingRegion(c.pose);
                    h.has_region = true;
                }
                if (h.computed && regionChangedSince(h.region, h.epoch)) {
                    h.computed = false;
                }
                h.epoch = epoch;
                if (!h.computed) {
                    localGains(c.pose, pass, h);
                    h.computed = true;
                    h.computed_at = epoch;
                    ++r.headings_computed;
                } else {
                    ++r.headings_reused;
                    if (config_.lattice_cache_check) {
                        CacheHeading fresh;
                        localGains(c.pose, pass, fresh);
                        ++r.checked;
                        r.mismatches += sameGains(fresh, h) ? 0 : 1;
                    }
                }
                // The rest of evaluate(first_pass), every cycle.
                HelixTerms& t = c.terms;
                t.ig = h.ig;
                t.ig_unknown = h.ig_unknown;
                t.sn = utility_.semanticNovelty(h.num_rays, h.num_unknown, h.hits,
                                                cache_.repeat_discount, novelty);
                t.tr = h.tr;
                t.ur = utility_.uncertaintyReductionFrom(h.removable, map);
                t.mc = utility_.motionCost(c.pose, robot_pose);
                t.risk = pass.risk;
                t.c3d = pass.c3d;
                t.time = utility_.motionTime(c.pose, robot_pose);
                t.total = utility_.weightedTotal(t);
            } else {
                c.terms = utility_.evaluate(map, c.pose, robot_pose, occ, pass);
            }
            if (!finish(c)) {
                ++r.generated;
                ++r.rejected_nonfinite;
                continue;
            }
            if (config_.lattice_random) {
                const HelixOccupancy::Key cell = occ->keyOf(position);
                c.score = unitHash(lattice_seed_, cell.x, cell.y, k);
            }
            r.candidates.push_back(c);
        }
    }
    for (PositionResult& r : results) {
        st.num_lattice_blocked += static_cast<size_t>(r.blocked);
        st.num_lattice_positions += static_cast<size_t>(r.positions);
        frontier_stats.generated += r.generated;
        frontier_stats.rejected_invalid += r.rejected_invalid;
        frontier_stats.rejected_risk += r.rejected_risk;
        frontier_stats.rejected_at_robot += r.rejected_at_robot;
        frontier_stats.rejected_nonfinite += r.rejected_nonfinite;
        st.lattice_cache_positions_reused += static_cast<size_t>(r.position_reused);
        st.lattice_cache_positions_computed += static_cast<size_t>(r.position_computed);
        st.lattice_cache_headings_reused += static_cast<size_t>(r.headings_reused);
        st.lattice_cache_headings_computed += static_cast<size_t>(r.headings_computed);
        st.lattice_cache_checked += static_cast<size_t>(r.checked);
        st.lattice_cache_mismatches += static_cast<size_t>(r.mismatches);
        out.insert(out.end(), std::make_move_iterator(r.candidates.begin()),
                   std::make_move_iterator(r.candidates.end()));
    }
    std::sort(out.begin(), out.end(), rankedBefore);
    if (config_.lattice_keep_first_pass) {
        first_pass_ = out;
    }
    st.ms_lattice_first = elapsedMs(t_first);

    // Second pass on the best ones: the frames along the move.
    const Clock::time_point t_second = Clock::now();
    const size_t keep = static_cast<size_t>(std::max(config_.lattice_refine, 1));
    if (out.size() > keep) {
        for (size_t i = keep; i < out.size(); ++i) {
            HelixTierStats& tier = st.tier(out[i].type);
            ++tier.generated;
            ++tier.valid;
        }
        out.resize(keep);
    }
    const bool refine = !config_.lattice_random &&
                        (utility_.config().path_frame_spacing > 0.0 ||
                         utility_.config().path_frame_period > 0.0);
    // In parallel too, one slot per candidate, merged in list order.
    std::vector<char> survived(out.size(), 1);
    const long num_out = static_cast<long>(out.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < num_out; ++i) {
        HelixCandidate& c = out[static_cast<size_t>(i)];
        std::vector<HelixUtility::RayStats> frames;
        if (refine) {
            HelixEvalOptions second_pass = first_pass;
            second_pass.path_frames = true;
            second_pass.risk = c.terms.risk;
            second_pass.c3d = c.terms.c3d;
            if (use_cache) {
                // Cast the frames along the move once, for the gain and for
                // the unknown regions below (unknownPointsOf casts the same).
                for (const Eigen::Isometry3d& pose : utility_.pathFrames(robot_pose, c.pose)) {
                    frames.push_back(utility_.castRays(map, pose, occ, free_mask));
                }
                c.terms = utility_.evaluateWithFrames(map, c.pose, robot_pose, occ, second_pass,
                                                      frames);
            } else {
                c.terms = utility_.evaluate(map, c.pose, robot_pose, occ, second_pass);
            }
            if (!finish(c)) {
                survived[static_cast<size_t>(i)] = 0;
                continue;
            }
        }
        if (unknown_.enabled()) {
            if (use_cache && refine) {
                utility_.informationGain(frames, map, &unknown_, nullptr, &c.unknown_points);
            } else {
                c.unknown_points = unknownPointsOf(map, occ, robot_pose, c.pose, free_mask);
            }
        }
        if (config_.lattice_novelty > 0.0) {
            c.path_poses = utility_.pathFrames(robot_pose, c.pose);
        }
    }
    std::vector<HelixCandidate> refined;
    refined.reserve(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        HelixCandidate& c = out[i];
        if (refine) {
            ++st.num_lattice_refined;
            if (!survived[i]) {
                ++frontier_stats.generated;
                ++frontier_stats.rejected_nonfinite;
                continue;
            }
        }
        c.group = static_cast<int>(refined.size());
        HelixTierStats& tier = st.tier(c.type);
        ++tier.generated;
        ++tier.valid;
        ++tier.proposed;
        refined.push_back(std::move(c));
    }
    std::sort(refined.begin(), refined.end(), rankedBefore);
    st.ms_lattice_second = elapsedMs(t_second);
    return refined;
}

// =============================================================================
// Scoring and selection
// =============================================================================

bool HelixPlanner::scoreCandidate(const HelixMapView& map,
                                  const HelixOccupancy* occ,
                                  const Eigen::Isometry3d& robot_pose,
                                  HelixCandidate& candidate,
                                  HelixReject* reason) const {
    const auto reject = [reason](HelixReject why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    candidate.terms = HelixTerms();
    candidate.score = 0.0;

    if (!poseFinite(candidate.pose)) {
        return reject(HelixReject::NON_FINITE);
    }
    // A goal at the pose the robot already has moves the camera nowhere. A
    // loop-closure goal is exempt: it ends through its own reach test.
    if (config_.min_goal_dist > 0.0 && candidate.type != HelixGoalType::LOOP_CLOSURE &&
        poseFinite(robot_pose)) {
        const double dist = (candidate.pose.translation() - robot_pose.translation()).norm();
        const double dyaw = std::fabs(wrapAngle(yawOf(candidate.pose) - yawOf(robot_pose)));
        if (dist < config_.min_goal_dist && dyaw < config_.min_goal_yaw) {
            return reject(HelixReject::AT_ROBOT);
        }
    }
    if (!utility_.viewpointValid(map, occ, candidate.pose.translation())) {
        return reject(HelixReject::INVALID_VIEWPOINT);
    }

    if (unknown_.enabled()) {
        HelixEvalOptions options;
        options.unknown_memory = &unknown_;
        candidate.terms = utility_.evaluate(map, candidate.pose, robot_pose, occ, options);
    } else {
        candidate.terms = utility_.evaluate(map, candidate.pose, robot_pose, occ);
    }
    if (!termsFinite(candidate.terms)) {
        return reject(HelixReject::NON_FINITE);
    }
    if (!(candidate.terms.risk <= config_.risk_gate)) {
        return reject(HelixReject::RISK_GATE);
    }
    if (unknown_.enabled()) {
        candidate.unknown_points = unknownPointsOf(map, occ, robot_pose, candidate.pose);
    }

    candidate.score = rankScore(candidate);
    if (!std::isfinite(candidate.score)) {
        return reject(HelixReject::NON_FINITE);
    }
    if (reason != nullptr) {
        *reason = HelixReject::NONE;
    }
    return true;
}

std::vector<HelixCandidate> HelixPlanner::selectBest(
        const HelixMapView& map,
        const HelixOccupancy* occ,
        const Eigen::Isometry3d& robot_pose,
        const std::vector<HelixCandidate>& unscored,
        HelixTierStats* tier_stats) const {
    HelixTierStats local;
    HelixTierStats& stats = (tier_stats != nullptr) ? *tier_stats : local;

    std::map<int, std::vector<size_t>> groups;
    for (size_t i = 0; i < unscored.size(); ++i) {
        groups[unscored[i].group].push_back(i);
    }

    const auto evaluate = [&](HelixCandidate& c) {
        HelixReject reason = HelixReject::NONE;
        ++stats.generated;
        if (scoreCandidate(map, occ, robot_pose, c, &reason)) {
            ++stats.valid;
            return true;
        }
        countReject(stats, reason);
        return false;
    };

    std::vector<HelixCandidate> selected;
    for (const auto& group : groups) {
        bool found = false;
        HelixCandidate best;

        // Preferred viewpoints, in order: the first survivor wins.
        for (size_t index : group.second) {
            if (!unscored[index].preferred) continue;
            HelixCandidate c = unscored[index];
            if (evaluate(c)) {
                best = c;
                found = true;
                break;
            }
        }
        // Otherwise the best-scoring survivor of the rest.
        if (!found) {
            for (size_t index : group.second) {
                if (unscored[index].preferred) continue;
                HelixCandidate c = unscored[index];
                if (evaluate(c) && (!found || c.score > best.score)) {
                    best = c;
                    found = true;
                }
            }
        }
        if (found) {
            ++stats.proposed;
            selected.push_back(best);
        }
    }
    return selected;
}

std::vector<HelixCandidate> HelixPlanner::arbitrate(std::vector<HelixCandidate> scored,
                                                    int active_lc_landmark,
                                                    HelixPlanStats* stats) const {
    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;

    // 1. Non-finite guard (a NaN score would break the sort order).
    std::vector<HelixCandidate> ranked;
    ranked.reserve(scored.size());
    for (auto& c : scored) {
        if (!std::isfinite(c.score) || !poseFinite(c.pose)) {
            ++st.tiers[tierIndex(c.type)].rejected_nonfinite;
            continue;
        }
        ranked.push_back(std::move(c));
    }

    // 2. Rank.
    std::sort(ranked.begin(), ranked.end(), &HelixPlanner::rankedBefore);

    // 3. Loop-closure preemption of slot 0.
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (ranked[i].type != HelixGoalType::LOOP_CLOSURE) continue;
        if (active_lc_landmark >= 0 && ranked[i].target_landmark_id != active_lc_landmark) {
            continue;
        }
        std::rotate(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(i),
                    ranked.begin() + static_cast<std::ptrdiff_t>(i) + 1);
        st.lc_preempted = true;
        break;
    }

    // 4. Drop near-duplicates of better-placed candidates.
    std::vector<HelixCandidate> goals;
    goals.reserve(ranked.size());
    for (const auto& c : ranked) {
        bool duplicate = false;
        if (config_.dedup_dist >= 0.0) {
            const double yaw = yawOf(c.pose);
            for (const auto& kept : goals) {
                const double dist = (c.pose.translation() - kept.pose.translation()).norm();
                const double dyaw = std::fabs(wrapAngle(yaw - yawOf(kept.pose)));
                if (dist <= config_.dedup_dist && dyaw <= config_.dedup_yaw) {
                    duplicate = true;
                    break;
                }
            }
        }
        if (duplicate) {
            ++st.tiers[tierIndex(c.type)].rejected_duplicate;
        } else {
            goals.push_back(c);
        }
    }

    // 5. Top-K.
    if (config_.max_goals > 0 && goals.size() > static_cast<size_t>(config_.max_goals)) {
        goals.resize(static_cast<size_t>(config_.max_goals));
    }
    for (const auto& c : goals) {
        ++st.tiers[tierIndex(c.type)].returned;
    }
    return goals;
}

// =============================================================================
// Loop-closure lifecycle
// =============================================================================

HelixLcEnd HelixPlanner::updateLoopClosure(LcState& lc,
                                           const Eigen::Isometry3d& robot_pose,
                                           const HelixLandmarkList& landmarks,
                                           double now_sec) const {
    if (!lc.active) {
        return HelixLcEnd::NONE;
    }

    // (i) The trigger cleared: re-observed, no longer confirmed, or gone.
    const HelixLandmark* landmark = nullptr;
    for (const auto& lm : landmarks) {
        if (lm.id == lc.landmark_id) {
            landmark = &lm;
            break;
        }
    }
    if (landmark == nullptr || !landmark->confirmed ||
        !(maxPositionVariance(*landmark) > config_.tau_lc)) {
        lc.active = false;
        return HelixLcEnd::CLEARED;
    }

    // (ii) The robot reached the viewpoint.
    const double dist = (robot_pose.translation() - lc.viewpoint.translation()).norm();
    const double dyaw = std::fabs(wrapAngle(yawOf(robot_pose) - yawOf(lc.viewpoint)));
    if (dist <= config_.lc_reach_dist && dyaw <= config_.lc_reach_yaw) {
        lc.active = false;
        lc.completed_at[lc.landmark_id] = now_sec;
        return HelixLcEnd::REACHED;
    }

    // (iii) Timeout.
    if (now_sec - lc.activated_at >= config_.lc_timeout) {
        lc.active = false;
        lc.completed_at[lc.landmark_id] = now_sec;
        return HelixLcEnd::TIMEOUT;
    }
    return HelixLcEnd::NONE;
}

// =============================================================================
// Planning cycle
// =============================================================================

std::vector<HelixCandidate> HelixPlanner::plan(const HelixMapView& map,
                                               const HelixOccupancy* occ,
                                               const Eigen::Isometry3d& robot_pose,
                                               const HelixLandmarkList& landmarks,
                                               double now_sec,
                                               HelixPlanStats* stats) {
    return planImpl(map, occ, robot_pose, landmarks, now_sec, lc_, stats);
}

std::vector<HelixCandidate> HelixPlanner::preview(const HelixMapView& map,
                                                  const HelixOccupancy* occ,
                                                  const Eigen::Isometry3d& robot_pose,
                                                  const HelixLandmarkList& landmarks,
                                                  double now_sec,
                                                  HelixPlanStats* stats) const {
    LcState scratch = lc_;
    return planImpl(map, occ, robot_pose, landmarks, now_sec, scratch, stats);
}

std::vector<HelixCandidate> HelixPlanner::planImpl(const HelixMapView& map,
                                                   const HelixOccupancy* occ,
                                                   const Eigen::Isometry3d& robot_pose,
                                                   const HelixLandmarkList& landmarks,
                                                   double now_sec,
                                                   LcState& lc,
                                                   HelixPlanStats* stats) const {
    const Clock::time_point t_start = Clock::now();

    HelixPlanStats local;
    HelixPlanStats& st = (stats != nullptr) ? *stats : local;
    st = HelixPlanStats();
    st.total_map_vacuity = map.totalVacuity();
    st.mean_cell_vacuity = (map.size() > 0)
                               ? st.total_map_vacuity / static_cast<double>(map.size())
                               : 1.0;
    st.lc_active_landmark_id = lc.active ? static_cast<int>(lc.landmark_id) : -1;

    if (!poseFinite(robot_pose) || !std::isfinite(now_sec)) {
        st.input_valid = false;
        st.ms_total = elapsedMs(t_start);
        return {};
    }

    // ── loop-closure lifecycle ───────────────────────────────────────────
    if (lc.has_time && now_sec < lc.last_time) {
        lc = LcState();  // the clock went backwards
    }
    lc.has_time = true;
    lc.last_time = now_sec;

    if (!config_.enable_p1) {
        lc.active = false;
    } else if (lc.active) {
        const int id = static_cast<int>(lc.landmark_id);
        const HelixLcEnd end = updateLoopClosure(lc, robot_pose, landmarks, now_sec);
        if (end != HelixLcEnd::NONE) {
            st.lc_ended = end;
            st.lc_ended_landmark_id = id;
        }
    }
    for (auto it = lc.completed_at.begin(); it != lc.completed_at.end();) {
        if (now_sec - it->second >= config_.lc_cooldown) {
            it = lc.completed_at.erase(it);  // cooldown over
        } else {
            ++it;
        }
    }

    std::vector<HelixCandidate> scored;
    const auto append = [&scored](const std::vector<HelixCandidate>& more) {
        scored.insert(scored.end(), more.begin(), more.end());
    };

    // ── P1: loop closure ─────────────────────────────────────────────────
    Clock::time_point t = Clock::now();
    std::set<uint32_t> p1_handled;
    if (config_.enable_p1) {
        const std::vector<HelixCandidate> best = selectBest(
            map, occ, robot_pose,
            loopClosureCandidatesFor(lc, robot_pose, landmarks, now_sec),
            &st.tier(HelixGoalType::LOOP_CLOSURE));
        for (const auto& c : best) {
            p1_handled.insert(static_cast<uint32_t>(c.target_landmark_id));
        }
        append(best);
    }
    st.ms_p1 = elapsedMs(t);

    // ── P2: object re-observation ────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p2) {
        append(selectBest(map, occ, robot_pose,
                          reobservationCandidates(robot_pose, landmarks, p1_handled),
                          &st.tier(HelixGoalType::OBJECT_REOBSERVATION)));
    }
    st.ms_p2 = elapsedMs(t);

    // ── viewpoint lattice instead of the P3 and P4 rings ─────────────────
    const bool lattice = config_.enable_lattice && occ != nullptr &&
                         (config_.enable_p3 || config_.enable_p4);
    st.lattice_used = lattice;
    if (lattice) {
        t = Clock::now();
        append(latticeGoals(map, occ, robot_pose, &st));
        st.ms_p4 = elapsedMs(t);
    }

    // ── P3: semantic uncertainty ─────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p3 && !lattice) {
        append(selectBest(map, occ, robot_pose,
                          vacuityCandidates(map, robot_pose, &st),
                          &st.tier(HelixGoalType::SEMANTIC_UNCERTAINTY)));
    }
    st.ms_p3 = elapsedMs(t);

    // ── P4: frontier ─────────────────────────────────────────────────────
    t = Clock::now();
    if (config_.enable_p4 && !lattice) {
        append(selectBest(map, occ, robot_pose,
                          frontierCandidates(map, occ, robot_pose, &st),
                          &st.tier(HelixGoalType::FRONTIER)));
    }
    if (!lattice) {
        st.ms_p4 = elapsedMs(t);
    }

    // ── rank, preempt, de-duplicate, trim ────────────────────────────────
    t = Clock::now();
    std::vector<HelixCandidate> goals = arbitrate(
        std::move(scored), lc.active ? static_cast<int>(lc.landmark_id) : -1, &st);

    // The loop-closure goal returned on top is the active one.
    if (config_.enable_p1 && !goals.empty() &&
        goals.front().type == HelixGoalType::LOOP_CLOSURE) {
        const HelixCandidate& top = goals.front();
        if (!lc.active) {
            lc.active = true;
            lc.landmark_id = static_cast<uint32_t>(top.target_landmark_id);
            lc.viewpoint = top.pose;
            lc.activated_at = now_sec;
            st.lc_activated = true;
        } else if (static_cast<int>(lc.landmark_id) == top.target_landmark_id) {
            lc.viewpoint = top.pose;  // may have moved to a fallback viewpoint
        }
    }
    st.lc_active_landmark_id = lc.active ? static_cast<int>(lc.landmark_id) : -1;
    st.ms_rank = elapsedMs(t);
    st.ms_total = elapsedMs(t_start);
    return goals;
}

}  // namespace hesfm
