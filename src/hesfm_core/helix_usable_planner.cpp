/**
 * @file helix_usable_planner.cpp
 * @brief Goal selection by usable map per second, on top of any explorer.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_usable_planner.h"

#include "hesfm/helix_cpu_timer.h"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <utility>

namespace hesfm {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
/// Puts a motion behind all others and keeps the order among such motions.
constexpr double kBehind = 1e9;

using Clock = std::chrono::steady_clock;

double msSince(const Clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/// Largest planar standard deviation of a pose covariance.
double planarDeviation(const Eigen::Matrix3d& c) {
    const double mean = 0.5 * (c(0, 0) + c(1, 1));
    const double half = std::hypot(0.5 * (c(0, 0) - c(1, 1)), c(0, 1));
    return std::sqrt(std::max(mean + half, 0.0));
}

/// log det of a pose covariance, limited to a millimetre and a tenth of a
/// milliradian (the first pose has no covariance).
double logDet(const Eigen::Matrix3d& c) {
    const Eigen::Matrix3d floored = c + Eigen::Vector3d(1e-6, 1e-6, 1e-8).asDiagonal().toDenseMatrix();
    return std::log(std::max(floored.determinant(), 1e-30));
}

/// Covariance after a step from `from` to `to` with the covariance `step`.
Eigen::Matrix3d moved(const Eigen::Matrix3d& c, const HelixPlanarPose& from, const HelixPlanarPose& to,
                      const Eigen::Matrix3d& step) {
    Eigen::Matrix3d j = Eigen::Matrix3d::Identity();
    j(0, 2) = -(to.y - from.y);
    j(1, 2) = to.x - from.x;
    return j * c * j.transpose() + step;
}

}  // namespace

bool helixGoalRuleFromName(const std::string& name, HelixGoalRule& rule) {
    for (const HelixGoalRule r : {HelixGoalRule::PASSIVE, HelixGoalRule::USABLE, HelixGoalRule::TIMER,
                                  HelixGoalRule::DETOUR, HelixGoalRule::THRESHOLD, HelixGoalRule::TRACE,
                                  HelixGoalRule::PARETO}) {
        if (name == helixGoalRuleName(r)) {
            rule = r;
            return true;
        }
    }
    return false;
}

const char* helixGoalRuleName(HelixGoalRule rule) {
    switch (rule) {
        case HelixGoalRule::PASSIVE:
            return "passive";
        case HelixGoalRule::USABLE:
            return "usable";
        case HelixGoalRule::TIMER:
            return "timer";
        case HelixGoalRule::DETOUR:
            return "detour";
        case HelixGoalRule::THRESHOLD:
            return "threshold";
        case HelixGoalRule::TRACE:
            return "trace";
        case HelixGoalRule::PARETO:
            return "pareto";
    }
    return "";
}

// =============================================================================
// Paths through known-free space
// =============================================================================

int HelixFreePaths::cellAt(const Eigen::Vector2d& p) const {
    const int x = static_cast<int>(std::floor(p.x() / resolution_)) - x0_;
    const int y = static_cast<int>(std::floor(p.y() / resolution_)) - y0_;
    return (x < 0 || y < 0 || x >= nx_ || y >= ny_) ? -1 : y * nx_ + x;
}

void HelixFreePaths::build(const HelixOccupancy& occupancy, const Eigen::Vector2d& from, double z,
                           double margin) {
    resolution_ = occupancy.config().resolution;
    from_ = from;
    nx_ = ny_ = 0;
    open_.clear();
    length_.clear();
    parent_.clear();
    const int layer = helixVoxelKeyOf(Eigen::Vector3d(0.0, 0.0, z), resolution_).z;
    std::vector<HelixOccupancy::Key> free;
    for (const HelixOccupancy::Key& key : occupancy.freeKeys(z - resolution_, z + resolution_)) {
        if (key.z == layer) {
            free.push_back(key);
        }
    }
    if (free.empty()) {
        return;
    }
    int x1 = free.front().x, y1 = free.front().y;
    x0_ = x1;
    y0_ = y1;
    for (const HelixOccupancy::Key& k : free) {
        x0_ = std::min(x0_, k.x);
        y0_ = std::min(y0_, k.y);
        x1 = std::max(x1, k.x);
        y1 = std::max(y1, k.y);
    }
    nx_ = x1 - x0_ + 1;
    ny_ = y1 - y0_ + 1;
    // Cells whose square neighbourhood is free, by a summed-area table.
    std::vector<int> sum(static_cast<std::size_t>(nx_ + 1) * static_cast<std::size_t>(ny_ + 1), 0);
    std::vector<uint8_t> is_free(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_), 0);
    for (const HelixOccupancy::Key& k : free) {
        is_free[static_cast<std::size_t>(k.y - y0_) * static_cast<std::size_t>(nx_) +
                static_cast<std::size_t>(k.x - x0_)] = 1;
    }
    const auto at = [&](int x, int y) -> int& {
        return sum[static_cast<std::size_t>(y) * static_cast<std::size_t>(nx_ + 1) +
                   static_cast<std::size_t>(x)];
    };
    for (int y = 0; y < ny_; ++y) {
        for (int x = 0; x < nx_; ++x) {
            at(x + 1, y + 1) = at(x, y + 1) + at(x + 1, y) - at(x, y) +
                               is_free[static_cast<std::size_t>(y * nx_ + x)];
        }
    }
    const int r = std::max(0, static_cast<int>(std::lround(margin / resolution_)));
    open_.assign(is_free.size(), 0);
    for (int y = r; y + r < ny_; ++y) {
        for (int x = r; x + r < nx_; ++x) {
            const int inside = at(x + r + 1, y + r + 1) - at(x - r, y + r + 1) -
                               at(x + r + 1, y - r) + at(x - r, y - r);
            open_[static_cast<std::size_t>(y * nx_ + x)] = inside == (2 * r + 1) * (2 * r + 1) ? 1 : 0;
        }
    }
    // The robot stands somewhere, whatever the margin says: its surroundings
    // are open as far as they are free.
    const int sx = static_cast<int>(std::floor(from.x() / resolution_)) - x0_;
    const int sy = static_cast<int>(std::floor(from.y() / resolution_)) - y0_;
    for (int y = std::max(sy - 2 * r, 0); y <= std::min(sy + 2 * r, ny_ - 1); ++y) {
        for (int x = std::max(sx - 2 * r, 0); x <= std::min(sx + 2 * r, nx_ - 1); ++x) {
            open_[static_cast<std::size_t>(y * nx_ + x)] |= is_free[static_cast<std::size_t>(y * nx_ + x)];
        }
    }
    search(from);
}

void HelixFreePaths::search(const Eigen::Vector2d& from) {
    from_ = from;
    const int sx = static_cast<int>(std::floor(from.x() / resolution_)) - x0_;
    const int sy = static_cast<int>(std::floor(from.y() / resolution_)) - y0_;
    // Dijkstra over the eight neighbours.
    length_.assign(open_.size(), std::numeric_limits<float>::infinity());
    parent_.assign(open_.size(), -1);
    using Entry = std::pair<float, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    for (int y = std::max(sy - 3, 0); y <= std::min(sy + 3, ny_ - 1); ++y) {
        for (int x = std::max(sx - 3, 0); x <= std::min(sx + 3, nx_ - 1); ++x) {
            const int c = y * nx_ + x;
            if (open_[static_cast<std::size_t>(c)] != 0) {
                const float d = static_cast<float>(
                    std::hypot((x + x0_ + 0.5) * resolution_ - from.x(),
                               (y + y0_ + 0.5) * resolution_ - from.y()));
                length_[static_cast<std::size_t>(c)] = d;
                queue.emplace(d, c);
            }
        }
    }
    const float straight = static_cast<float>(resolution_);
    const float diagonal = straight * std::sqrt(2.0F);
    while (!queue.empty()) {
        const Entry top = queue.top();
        queue.pop();
        const int c = top.second;
        if (top.first > length_[static_cast<std::size_t>(c)]) {
            continue;
        }
        const int cx = c % nx_;
        const int cy = c / nx_;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int x = cx + dx;
                const int y = cy + dy;
                if ((dx == 0 && dy == 0) || x < 0 || y < 0 || x >= nx_ || y >= ny_) {
                    continue;
                }
                const int to = y * nx_ + x;
                if (open_[static_cast<std::size_t>(to)] == 0) {
                    continue;
                }
                const float d = top.first + (dx != 0 && dy != 0 ? diagonal : straight);
                if (d < length_[static_cast<std::size_t>(to)]) {
                    length_[static_cast<std::size_t>(to)] = d;
                    parent_[static_cast<std::size_t>(to)] = c;
                    queue.emplace(d, to);
                }
            }
        }
    }
}

int HelixFreePaths::nearestReached(const Eigen::Vector2d& p) const {
    if (length_.empty()) {
        return -1;
    }
    const int px = static_cast<int>(std::floor(p.x() / resolution_)) - x0_;
    const int py = static_cast<int>(std::floor(p.y() / resolution_)) - y0_;
    const int reach = static_cast<int>(std::lround(0.5 / resolution_));
    int best = -1;
    double best_d = kInfinity;
    for (int y = std::max(py - reach, 0); y <= std::min(py + reach, ny_ - 1); ++y) {
        for (int x = std::max(px - reach, 0); x <= std::min(px + reach, nx_ - 1); ++x) {
            const int c = y * nx_ + x;
            if (!std::isfinite(length_[static_cast<std::size_t>(c)])) {
                continue;
            }
            const double d = std::hypot(x - px, y - py);
            if (d < best_d && d <= reach) {
                best_d = d;
                best = c;
            }
        }
    }
    return best;
}

double HelixFreePaths::distance(const Eigen::Vector2d& to) const {
    const int c = nearestReached(to);
    if (c < 0) {
        return kInfinity;
    }
    const Eigen::Vector2d centre((c % nx_ + x0_ + 0.5) * resolution_, (c / nx_ + y0_ + 0.5) * resolution_);
    return std::max(length_[static_cast<std::size_t>(c)] + (to - centre).norm(), (to - from_).norm());
}

bool HelixFreePaths::lineFree(const Eigen::Vector2d& a, const Eigen::Vector2d& b) const {
    const int steps = std::max(1, static_cast<int>(std::ceil((b - a).norm() / (0.5 * resolution_))));
    for (int i = 0; i <= steps; ++i) {
        const int c = cellAt(a + (b - a) * (static_cast<double>(i) / steps));
        if (c < 0 || open_[static_cast<std::size_t>(c)] == 0) {
            return false;
        }
    }
    return true;
}

std::vector<Eigen::Vector2d> HelixFreePaths::path(const Eigen::Vector2d& to) const {
    std::vector<Eigen::Vector2d> cells;
    int c = nearestReached(to);
    if (c < 0) {
        return cells;
    }
    cells.push_back(to);
    for (; c >= 0; c = parent_[static_cast<std::size_t>(c)]) {
        cells.emplace_back((c % nx_ + x0_ + 0.5) * resolution_, (c / nx_ + y0_ + 0.5) * resolution_);
    }
    cells.push_back(from_);
    std::reverse(cells.begin(), cells.end());
    // Keep the corners only: from every kept point the farthest one in sight.
    std::vector<Eigen::Vector2d> out{cells.front()};
    std::size_t i = 0;
    while (i + 1 < cells.size()) {
        std::size_t j = cells.size() - 1;
        while (j > i + 1 && !lineFree(cells[i], cells[j])) {
            j = i + std::max<std::size_t>(1, (j - i) * 3 / 4);
        }
        out.push_back(cells[j]);
        i = j;
    }
    return out;
}

// =============================================================================
// Planner
// =============================================================================

HelixUsablePlanner::HelixUsablePlanner(const HelixUsablePlannerConfig& config)
    : config_(config), surface_(config.surface), table_(config.tolerance) {
    config_.schedule = config_.schedule || config_.rule != HelixGoalRule::USABLE;
    // The same share of the sets for every loop, in another order for each.
    constexpr std::size_t kSets = 32;
    std::mt19937 rng(1);
    draws_.assign(64, std::vector<double>(kSets));
    for (std::vector<double>& of : draws_) {
        for (std::size_t s = 0; s < kSets; ++s) {
            of[s] = (static_cast<double>(s) + 0.5) / static_cast<double>(kSets);
            std::swap(of[s], of[rng() % (s + 1)]);
        }
    }
}

int HelixUsablePlanner::addKeyframe(const HelixPlanarPose& pose, double z, double path_length,
                                    const HelixSurfelList& surfels) {
    const int added = surface_.addKeyframe(pose, z, path_length, surfels);
    if (static_cast<std::size_t>(surface_.size()) <= looked_.size()) {
        return added;  // an old keyframe, after clearSurface()
    }
    new_surface_ += added;
    looked_.push_back(flown_open_ && (flown_.source < 0 || flown_.glance_time >= 0.0) ? 1 : 0);
    if (kappa_gain_ <= 0.0 && !flown_open_) {
        // Before the first motion: a frame that sees only unknown space has
        // an explorer's gain of about 1.
        kappa_surface_ = static_cast<double>(new_surface_) / surface_.size();
    }
    return added;
}

void HelixUsablePlanner::noteFlown(const HelixMotionGoal& goal) {
    flown_ = goal;
    flown_open_ = true;
    flown_from_ = surface_.size();
}

bool HelixUsablePlanner::takeCovariance(const HelixLocalizer& backend) {
    std::vector<HelixPlanarPose> poses;
    for (int k = 0; k < surface_.size(); ++k) {
        poses.push_back(surface_.pose(k));
    }
    if (!accuracy_.update(backend.graph(), &poses)) {
        return false;
    }
    placeWhole(accuracy_);
    return true;
}

void HelixUsablePlanner::placeWhole(HelixAccuracyModel& model) const {
    if (!config_.whole_map) {
        return;
    }
    // First the place that fits all of the surface, then the one that fits
    // what is expected to be usable there.
    std::vector<Eigen::Matrix3d> all;
    for (int k = 0; k < surface_.size(); ++k) {
        all.push_back(surface_.placement(k));
    }
    model.place(all);
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<Eigen::Matrix3d> sure;
        for (int k = 0; k < surface_.size(); ++k) {
            sure.push_back(table_(helixPointCovariance(surface_.pose(k), model.marginal(k), surface_.centre(k))) *
                           all[static_cast<std::size_t>(k)]);
        }
        model.place(sure);
    }
}

void HelixUsablePlanner::settle(const HelixLocalizer& backend) {
    const std::vector<HelixLoopRecord>& loops = backend.loops();
    const std::size_t first = std::min(loops_seen_, loops.size());
    loops_seen_ = loops.size();
    if (flown_open_) {
        grown_ = 0.8 * grown_ + new_surface_;
        grown_time_ = 0.8 * grown_time_ + (surface_.size() - flown_from_) * config_.frame_period;
        // ---- surface per unit of gain ----
        // Explorer goals only: nobody counted the gain of a revisit.
        if (flown_.gain > 0.0 && flown_.source >= 0) {
            if (kappa_gain_ <= 0.0) {
                kappa_gain_ = 1.0;  // the start value counts like one frame
            }
            kappa_surface_ = 0.8 * kappa_surface_ + new_surface_;
            kappa_gain_ = 0.8 * kappa_gain_ + flown_.gain;
        }
        if (flown_.source < 0 || flown_.glance_time >= 0.0) {
            looked_back_ = surface_.size();
        }
        const bool closed = loops.size() > first;
        if (flown_.loops > 0) {
            promised_ += flown_.success;
            kept_ += closed ? 1 : 0;
        }
        const double fails = 1.0 - flown_.success * (1.0 + doubt_);  // if the back end works
        doubt_ = closed ? 1e-3 : flown_.loops > 0 ? std::min(doubt_ / std::max(fails, 1e-3), 1e6) : doubt_;
        flown_open_ = false;
    }
    new_surface_ = 0;
}

double HelixUsablePlanner::motionTime(double length, double turn) const {
    return config_.overhead + length / config_.speed + std::fabs(turn) / config_.yaw_rate;
}

std::vector<HelixPlanarPose> HelixUsablePlanner::motionFrames(const std::vector<Eigen::Vector2d>& path,
                                                              double yaw_from, double yaw_to, double since,
                                                              std::vector<double>* shares,
                                                              double glance_time, double glance_yaw) const {
    std::vector<HelixPlanarPose> frames;
    if (shares != nullptr) {
        shares->clear();
    }
    if (path.empty()) {
        return frames;
    }
    std::vector<double> arc(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i) {
        arc[i] = arc[i - 1] + (path[i] - path[i - 1]).norm();
    }
    const bool glance = glance_time >= 0.0;
    const double turn = helixWrapAngle((glance ? glance_yaw : yaw_to) - yaw_from);
    const double back = glance ? helixWrapAngle(yaw_to - glance_yaw) : 0.0;
    const double time = motionTime(arc.back(), std::fabs(turn) + std::fabs(back));
    const double aside = glance ? std::min(glance_time / time, 1.0) : 1.0;
    const auto headingAt = [&](double u) {
        return helixWrapAngle(u < aside ? yaw_from + u / aside * turn
                                        : yaw_from + turn + (u > aside ? (u - aside) / (1.0 - aside) : 0.0) * back);
    };
    const auto poseAt = [&](double u) {
        const double s = u * arc.back();
        std::size_t i = 1;
        while (i + 1 < arc.size() && arc[i] < s) {
            ++i;
        }
        HelixPlanarPose p(path.back().x(), path.back().y(), headingAt(u));
        if (path.size() > 1) {
            const double span = arc[i] - arc[i - 1];
            const double w = span > 1e-9 ? std::min(std::max((s - arc[i - 1]) / span, 0.0), 1.0) : 1.0;
            const Eigen::Vector2d q = path[i - 1] + w * (path[i] - path[i - 1]);
            p.x = q.x();
            p.y = q.y();
        }
        return p;
    };
    // The camera keeps its own clock.
    const double first = config_.frame_period - std::min(std::max(since, 0.0), config_.frame_period - 1e-6);
    for (int k = 0; first + k * config_.frame_period <= time + 1e-9; ++k) {
        const double share = std::min((first + k * config_.frame_period) / time, 1.0);
        frames.push_back(poseAt(share));
        if (shares != nullptr) {
            shares->push_back(share);
        }
    }
    return frames;
}

double HelixUsablePlanner::usable(const std::vector<Eigen::Matrix3d>& marginals) const {
    double sum = 0.0;
    for (std::size_t k = 0; k < marginals.size(); ++k) {
        const int i = static_cast<int>(k);
        const double w = surface_.weight(i);
        if (w > 1e-9) {
            sum += w * table_(helixPointCovariance(surface_.pose(i), marginals[k], surface_.centre(i)));
        }
    }
    return sum;
}

void HelixUsablePlanner::promise(HelixMotionGoal& goal, bool quick,
                                 HelixAccuracyModel::Prediction& prediction) const {
    const std::vector<HelixPredictedLoop>& loops = goal.promised;
    const std::size_t n = loops.size();
    std::vector<double> chance;
    double none = 1.0;
    for (const HelixPredictedLoop& l : loops) {
        chance.push_back(config_.may_fail ? helixLoopChance(l.overlap) : 1.0);
        none *= 1.0 - chance.back();
    }
    HelixAccuracyModel::Around around;
    if (!ahead_.empty()) {
        around.after = ahead_.gained(goal.frames.back().yaw);
    }
    const bool one = quick || !config_.may_fail;
    const bool every = n <= 5;
    const std::size_t sets = one ? 1 : every ? std::size_t{1} << n : draws_.front().size();
    const auto worth = [&](int k, const Eigen::Matrix3d& c) {
        const double w = surface_.weight(k);
        return w > 1e-9 ? w * table_(helixPointCovariance(surface_.pose(k), c, surface_.centre(k))) : 0.0;
    };
    std::vector<HelixPredictedLoop> closed;
    double some = 0.0, back = 0.0, paid = 0.0, clock = 0.0, trace = 0.0, log_det = 0.0;
    Eigen::Matrix3d head = Eigen::Matrix3d::Zero();
    for (std::size_t s = 0; s < sets; ++s) {
        double weight = one || every ? 1.0 : 1.0 / static_cast<double>(sets);
        closed.clear();
        for (std::size_t l = 0; l < n; ++l) {
            const bool in = one || (every ? ((s >> l) & 1U) != 0 : draws_[l % draws_.size()][s] < chance[l]);
            weight *= one || !every ? 1.0 : in ? chance[l] : 1.0 - chance[l];
            if (in) {
                closed.push_back(loops[l]);
            }
        }
        if (closed.empty()) {
            continue;
        }
        if (!quick) {
            accuracy_.predict(goal.frames, goal.odometry, closed, prediction, around);
        }
        const double gain = usable(prediction.marginals) - usable_alone_;
        some += weight;
        back += weight * gain;
        head += weight * prediction.head;
        for (const Eigen::Matrix3d& m : prediction.marginals) {
            trace += weight * m.trace();
            if (config_.rule == HelixGoalRule::PARETO) {
                log_det += weight * logDet(m) / static_cast<double>(prediction.marginals.size());
            }
        }
        if (quick) {
            continue;
        }
        // When does the surface come back? What a loop adds to the ones before it, at its time.
        double parts = 0.0, when = 0.0, before = 0.0;
        std::vector<Eigen::Matrix3d> now;
        for (int k = 0; k < accuracy_.size(); ++k) {
            now.push_back(accuracy_.marginal(k));
            before += worth(k, now.back());
        }
        for (const HelixAccuracyModel::Prediction::Change& change : prediction.changes) {
            if (change.loop < 0) {
                continue;
            }
            double after = 0.0;
            for (int k = 0; k < accuracy_.size(); ++k) {
                const Eigen::Matrix3d b = change.b.middleRows<3>(3 * k);
                Eigen::Matrix3d& c = now[static_cast<std::size_t>(k)];
                c.noalias() -= b * change.m * b.transpose();
                after += worth(k, c);
            }
            const double part = std::max(after - before, 0.0) + 1e-9;
            parts += part;
            when += part * goal.times[static_cast<std::size_t>(closed[static_cast<std::size_t>(change.loop)].frame)];
            before = after;
        }
        const double pays = weight * (std::max(gain, 0.0) + 1e-9);
        paid += pays;
        clock += pays * (parts > 0.0 ? when / parts : goal.time);
    }
    some = std::max(some, 1e-12);
    goal.success = config_.may_fail ? (1.0 - none) / (1.0 + doubt_) : 1.0;
    goal.usable_loops = usable_alone_ + back / some;
    goal.value_old = goal.success * (goal.usable_loops - usable_alone_);
    goal.repaired = quick ? goal.time : clock / std::max(paid, 1e-12);
    goal.trace_drop = trace_now_ - trace / some;
    goal.log_det_drop = config_.rule == HelixGoalRule::PARETO ? log_det_now_ - log_det / some : 0.0;
    // What the loops tell of the pose at the goal comes on top of what is known
    // of it without them.
    const HelixPlanarPose& from = goal.frames.back();
    goal.head_loops = helixMeasured(goal.head, moved(goal.by_odometry, from, goal.pose, goal.last_step),
                                    moved(head / some, from, goal.pose, goal.last_step));
    const double sure = sureOf(goal.pose, goal.head);
    goal.sure = sure + goal.success * (sureOf(goal.pose, goal.head_loops) - sure);
    goal.value_new = newSurface(goal) * goal.sure;
}

void HelixUsablePlanner::predictLoops(const HelixLocalizer& backend, const HelixPlanarPose& pose,
                                      double z, double path, int frame,
                                      std::vector<HelixPredictedLoop>& out) const {
    const HelixLocalizerConfig& rules = backend.config();
    HelixPredictedView view;
    surface_.predictView(pose, z, path - rules.loop_min_path, config_.min_overlap, view);
    if (view.overlaps.empty()) {
        return;
    }
    const double scale =
        std::min(surfels_, static_cast<double>(rules.registration.max_source)) /
        view.total;
    std::vector<double> used;
    for (const HelixPredictedView::Overlap& o : view.overlaps) {
        if (static_cast<int>(used.size()) >= rules.max_loops_per_keyframe) {
            break;
        }
        const double at = surface_.pathLength(o.keyframe);
        bool near = false;  // the second loop must be another visit, as in the back end
        for (double u : used) {
            near = near || std::fabs(u - at) < rules.loop_min_path;
        }
        if (near) {
            continue;
        }
        used.push_back(at);
        HelixPredictedLoop loop;
        loop.frame = frame;
        loop.keyframe = o.keyframe;
        loop.overlap = o.share;
        const std::pair<int, int> submap = submapOf(rules, o.keyframe);
        loop.information = helixRegistrationInformation(
            scale * surface_.normalMatrix(view, o.keyframe, submap.first, submap.second), rules.registration);
        if (rules.submap_error) {
            loop.information = helixAddCovariance(loop.information, submap_error_[static_cast<std::size_t>(o.keyframe)]);
        }
        out.push_back(loop);
    }
}

std::pair<int, int> HelixUsablePlanner::submapOf(const HelixLocalizerConfig& rules, int index) const {
    std::pair<int, int> range(index, index);
    const auto near = [&](int i) {
        return i >= 0 && i < surface_.size() && std::abs(i - index) <= rules.submap_keyframes &&
               std::fabs(surface_.pathLength(i) - surface_.pathLength(index)) <= rules.submap_path;
    };
    while (near(range.first - 1)) {
        --range.first;
    }
    while (near(range.second + 1)) {
        ++range.second;
    }
    return range;
}

void HelixUsablePlanner::measureErrors(const HelixLocalizerConfig& rules) {
    // Without a covariance nothing is known of the errors: they count as zero.
    submap_error_.assign(static_cast<std::size_t>(surface_.size()), Eigen::Matrix3d::Zero());
    step_xy_ = step_yaw_ = 1.0;
    if (accuracy_.size() != surface_.size()) {
        return;
    }
    for (int k = 0; k < accuracy_.size(); ++k) {
        const std::pair<int, int> submap = submapOf(rules, k);
        for (int i = submap.first; i <= submap.second; ++i) {
            submap_error_[static_cast<std::size_t>(k)] += accuracy_.relativeCovariance(k, i) / (submap.second - submap.first + 1);
        }
    }
    // The back end matches every frame with the ones before it, so a step is
    // better known than by its odometry. The mean of the last hundred.
    Eigen::Vector2d known = Eigen::Vector2d::Zero(), odometry = Eigen::Vector2d::Zero();
    for (int k = std::max(accuracy_.size() - 100, 1); k < accuracy_.size(); ++k) {
        const Eigen::Matrix3d c = accuracy_.relativeCovariance(k - 1, k);
        const Eigen::Matrix3d o = stepCovariance(rules, surface_.pathLength(k) - surface_.pathLength(k - 1),
                                                 accuracy_.pose(k - 1).between(accuracy_.pose(k)).yaw);
        known += Eigen::Vector2d(0.5 * (c(0, 0) + c(1, 1)), c(2, 2));
        odometry += Eigen::Vector2d(o(0, 0), o(2, 2));
    }
    if (odometry.minCoeff() > 0.0) {
        step_xy_ = std::min(known.x() / odometry.x(), 1.0);
        step_yaw_ = std::min(known.y() / odometry.y(), 1.0);
    }
}

std::vector<HelixPredictedLoop> HelixUsablePlanner::expectedLoops(const HelixLocalizer& backend,
                                                                  const HelixPlanarPose& pose,
                                                                  double z, double path) {
    surfels_ = surface_.meanVerticalSurfels();
    takeCovariance(backend);
    measureErrors(backend.config());
    std::vector<HelixPredictedLoop> out;
    predictLoops(backend, pose, z, path, 0, out);
    return out;
}

double HelixUsablePlanner::sureOf(const HelixPlanarPose& at, const Eigen::Matrix3d& head) const {
    // New surface lies ahead of the pose, at half the camera range.
    const double reach = 0.5 * config_.surface.range;
    const Eigen::Vector2d ahead(at.x + reach * std::cos(at.yaw), at.y + reach * std::sin(at.yaw));
    return table_(helixPointCovariance(at, ahead_.empty() ? head : ahead_.settled(at.yaw, head), ahead));
}

Eigen::Matrix3d HelixUsablePlanner::stepCovariance(const HelixLocalizerConfig& rules, double length,
                                                   double turn) const {
    const double xy = step_xy_ * (config_.q_xy * length + rules.odometry_floor_xy * rules.odometry_floor_xy);
    const double yaw = step_yaw_ * (config_.q_psi * length + config_.q_turn * std::fabs(turn) +
                                    rules.odometry_floor_yaw * rules.odometry_floor_yaw);
    return Eigen::Vector3d(xy, xy, yaw).asDiagonal();
}

void HelixUsablePlanner::lookAhead(const HelixLocalizer& backend, double time_left) {
    const int n = accuracy_.size();
    time_left_ = time_left > 0.0 ? time_left : (n - 1) * config_.frame_period;
    const int entries = std::min(std::max(static_cast<int>(std::ceil(time_left_ / 4.0)), 1), 100);
    later_step_ = std::max(time_left_ / entries, 1e-3);

    // ---- the graph without the loops that this planner flew for ----
    const HelixPoseGraph& graph = backend.graph();
    HelixPoseGraph own(backend.config().graph);
    for (const HelixPlanarPose& p : graph.poses()) {
        own.addPose(p);
    }
    std::size_t kept = 0;
    for (const HelixPoseFactor& f : graph.factors()) {
        if (!f.robust || (config_.own_loops && looked_[static_cast<std::size_t>(f.to)] == 0)) {
            own.addFactor(f);
            ++kept;
        }
    }
    HelixLookAhead::Mission mission;
    for (int k = 0; k < n; ++k) {
        mission.poses.push_back(accuracy_.pose(k));
        mission.centres.push_back(surface_.centre(k));
        mission.surface.push_back(surface_.weight(k));
    }
    if (config_.own_loops && kept == graph.factors().size()) {
        own_ = accuracy_;
    } else if (!own_.update(own, &mission.poses)) {
        return;
    } else if (config_.own_loops) {
        placeWhole(own_);  // without loops the errors stay a plain random walk
    }
    mission.covariance = [this](int i, int j) -> Eigen::Matrix3d { return own_.covariance().block<3, 3>(3 * i, 3 * j); };
    if (config_.own_loops) {
        for (int k = static_cast<int>(first_.size()); k < n; ++k) {
            first_.push_back(own_.marginal(k));
        }
        if (newest_.empty() || newest_.back() != n - 1) {
            newest_.push_back(n - 1);
        }
        mission.first = first_;
        mission.newest = newest_;
    }
    ahead_.build(mission, config_.frame_period, later_step_, entries);
}

void HelixUsablePlanner::lookLater(const HelixMotionGoal& loop) {
    const int entries = static_cast<int>(std::lround(time_left_ / later_step_));
    std::vector<Eigen::Matrix3d> odometry = loop.odometry;
    HelixAccuracyModel::Prediction prediction;
    HelixAccuracyModel::Around around;
    around.after = ahead_.gained(loop.frames.back().yaw);
    accuracy_.predict(loop.frames, odometry, loop.promised, prediction, around);
    const double all = usable(prediction.marginals) - usable_alone_;
    around.before = ahead_.gained(accuracy_.pose(accuracy_.size() - 1).yaw);
    fade_.assign(1, 1.0);
    // After 1, 2, 4, ... entries, linear in between.
    for (int at = 1; static_cast<int>(fade_.size()) <= entries; at = std::min(2 * at, entries)) {
        const HelixLookAhead::Later later = ahead_.later(at * later_step_);
        around.keep = Eigen::Vector3d(later.keep_xy, later.keep_xy, later.keep_yaw);
        odometry.front() = loop.odometry.front();
        odometry.front().diagonal() += Eigen::Vector3d(later.add_xy, later.add_xy, later.add_yaw);
        accuracy_.predict(loop.frames, odometry, loop.promised, prediction, around);
        const double share = std::max(usable(prediction.marginals) - usable_alone_, 0.0) / all;
        const double from = fade_.back();
        const int before = static_cast<int>(fade_.size()) - 1;
        for (int i = before + 1; i <= at; ++i) {
            fade_.push_back(from + (share - from) * (i - before) / (at - before));
        }
    }
}

double HelixUsablePlanner::usableAfter(const LaterLoop& loop, double later) const {
    const double at = std::max(later, 0.0) / later_step_;
    const std::size_t i = std::min(static_cast<std::size_t>(at), fade_.size() - 1);
    const std::size_t j = std::min(i + 1, fade_.size() - 1);
    const double w = std::min(at - static_cast<double>(i), 1.0);
    return usable_alone_ + loop.gain * ((1.0 - w) * fade_[i] + w * fade_[j]);
}

HelixLoopSchedule::State HelixUsablePlanner::stateAt(const HelixPlanarPose& at, const Eigen::Matrix3d& covariance,
                                                     double usable_then, double later,
                                                     const LaterLoop& loop) const {
    const double units = static_cast<double>(surface_.units());
    HelixLoopSchedule::State state;
    ahead_.shares(at.yaw, covariance, loop.head, table_, state.sure, state.kept);
    state.lost = units - usable_then;
    for (std::size_t i = 0; i < fade_.size(); ++i) {
        const double then = usableAfter(loop, later + static_cast<double>(i) * later_step_);
        state.stays.push_back(units - std::max(usable_then, then));
    }
    return state;
}

Eigen::Matrix3d HelixUsablePlanner::drifted(const Eigen::Matrix3d& covariance, const HelixPlanarPose& from,
                                            const HelixPlanarPose& to, double time, double length) const {
    Eigen::Matrix3d there = moved(covariance, from, to, Eigen::Matrix3d::Zero());
    if (!ahead_.empty()) {
        return ahead_.later(time).after(there);
    }
    const double yaw = step_yaw_ * (config_.q_psi * length +
                                    config_.q_turn * std::fabs(helixWrapAngle(to.yaw - from.yaw)));
    const double xy = step_xy_ * config_.q_xy * length + yaw * length * length / 3.0;
    there.diagonal() += Eigen::Vector3d(xy, xy, yaw);
    return there;
}

double HelixUsablePlanner::steadyRate() const {
    return config_.steady_rate && grown_time_ > 0.0 ? grown_ / grown_time_ : rate_;
}

double HelixUsablePlanner::behind(double time, double surface) const {
    return time - (rate_ > 0.0 ? surface / rate_ : 0.0);
}

void HelixUsablePlanner::follow(HelixMotionGoal& goal, const std::vector<Follower>& followers) const {
    const Eigen::Vector2d here(goal.pose.x, goal.pose.y);
    goal.next = -1;
    goal.value_next = goal.length_next = goal.time_next = 0.0;
    goal.surface = 0.0;
    goal.delay = config_.look_share * goal.time;
    double best = -kInfinity;
    for (const Follower& f : followers) {
        const double length = f.paths.distance(here);
        if (!std::isfinite(length)) {
            continue;
        }
        HelixMotionGoal pair = goal;
        pair.next = f.index;
        pair.pose_next = f.pose;
        pair.length_next = length;
        pair.time_next = motionTime(length, helixWrapAngle(f.pose.yaw - goal.pose.yaw));
        const double time = goal.time + pair.time_next;
        // Were the goal flown first, the loop would correct its surface a
        // little later: it counts with the pose uncertainty of today.
        pair.value_next = f.surface * sureOf(f.pose, carry(pair, goal.head));
        pair.surface = f.surface;
        pair.delay = config_.look_share * (time - f.time) + behind(f.time, f.surface);
        const double value = config_.schedule ? -pair.delay
                                              : (config_.loop_weight * goal.value_old + pair.value_next) / time;
        if (value > best) {
            best = value;
            goal.next = pair.next;
            goal.pose_next = pair.pose_next;
            goal.length_next = pair.length_next;
            goal.time_next = pair.time_next;
            goal.value_next = pair.value_next;
            goal.surface = pair.surface;
            goal.delay = pair.delay;
        }
    }
}

std::vector<HelixMotionGoal> HelixUsablePlanner::glancesOf(const HelixMotionGoal& goal, const HelixPlanarPose& robot,
                                                           double since) const {
    std::vector<HelixMotionGoal> out;
    const double turn = helixWrapAngle(goal.pose.yaw - robot.yaw);
    const double first = config_.frame_period - std::min(std::max(since, 0.0), config_.frame_period - 1e-6);
    std::vector<double> yaws;
    for (int h = 0; h < 8; ++h) {
        // Half a turn goes to either side, so it is offered as a little less than that to both.
        const double yaw = 0.25 * M_PI * h;
        const double least = std::min(std::cos(yaw - robot.yaw), std::cos(goal.pose.yaw - yaw));
        for (const double aside : least > std::cos(M_PI - 0.1) ? std::vector<double>{0.0} : std::vector<double>{-0.1, 0.1}) {
            yaws.push_back(helixWrapAngle(yaw + aside));
        }
    }
    for (const double yaw : yaws) {
        const double there = helixWrapAngle(yaw - robot.yaw);
        const double back = helixWrapAngle(goal.pose.yaw - yaw);
        const double time = motionTime(goal.length, std::fabs(there) + std::fabs(back));
        for (double at = first; at < time; at += config_.frame_period) {
            if (std::fabs(helixWrapAngle(there - std::min(at / goal.time, 1.0) * turn)) < 0.5 ||
                std::fabs(there) > config_.yaw_rate * at || std::fabs(back) > config_.yaw_rate * (time - at)) {
                continue;  // the camera looks there anyway, or cannot turn that fast
            }
            HelixMotionGoal g;
            g.pose = goal.pose;
            g.source = goal.source;
            g.gain = goal.gain;
            g.glance_time = at;
            g.glance_yaw = yaw;
            out.push_back(std::move(g));
        }
    }
    return out;
}

void HelixUsablePlanner::credit(HelixMotionGoal& goal, const std::vector<Follower>& followers, double since,
                                const FramesGain& gain) const {
    std::vector<HelixPlanarPose> frames = goal.frames;
    double alone = 0.0;
    double straight = 0.0, seen = 0.0;
    for (const Follower& f : followers) {
        if (f.index != (goal.source >= 0 ? goal.source : goal.next)) {
            continue;
        }
        if (goal.source < 0) {
            std::vector<Eigen::Vector2d> path = f.paths.path(Eigen::Vector2d(goal.pose.x, goal.pose.y));
            std::reverse(path.begin(), path.end());
            const std::vector<HelixPlanarPose> on = motionFrames(path, goal.pose.yaw, f.pose.yaw,
                                                                 std::fmod(since + goal.time, config_.frame_period));
            frames.insert(frames.end(), on.begin(), on.end());
        }
        frames.push_back(f.pose);  // the explorer counts the view at its goal
        alone = f.alone;
        straight = f.time;
        seen = f.surface;
        break;
    }
    double more = gain(frames) - alone;
    if (goal.source >= 0) {
        more = std::max(more, -goal.gain);
        goal.gain += more;
    }
    const double surface = surfacePerGain() * more;
    goal.surface += surface;
    goal.value_new += surface * goal.sure;
    goal.delay = behind(straight, seen) +
                 (goal.source < 0 ? config_.look_share : 1.0) * behind(goal.time + goal.time_next - straight, surface);
}

bool HelixUsablePlanner::nextOnTour(const HelixMotionGoal& goal, const std::vector<Follower>& followers) const {
    // The tour starts with the explorer's best goal and goes on to the nearest one left.
    const Eigen::Vector2d place(goal.pose.x, goal.pose.y);
    std::vector<const Follower*> left;
    for (const Follower& f : followers) {
        left.push_back(&f);
    }
    if (left.empty()) {
        return true;
    }
    const auto at = [](const Follower& f) { return Eigen::Vector2d(f.pose.x, f.pose.y); };
    const Follower* here = left.front();
    left.erase(left.begin());
    const double now = goal.length + here->paths.distance(place) - paths_.distance(at(*here));
    double later = kInfinity;
    while (!left.empty()) {
        const auto next = std::min_element(left.begin(), left.end(), [&](const Follower* a, const Follower* b) {
            return here->paths.distance(at(*a)) < here->paths.distance(at(*b));
        });
        later = std::min(later, here->paths.distance(place) + (*next)->paths.distance(place) - here->paths.distance(at(**next)));
        here = *next;
        left.erase(next);
    }
    return now <= std::min(later, here->paths.distance(place)) + 1e-9;
}

HelixLoopSchedule HelixUsablePlanner::scheduleFrom(double yaw, const Eigen::Matrix3d& head) const {
    HelixLoopSchedule::Input in;
    in.time_left = time_left_;
    in.rate = steadyRate();
    in.decline = config_.decline;
    in.step = later_step_;
    ahead_.shares(yaw, head, head, table_, in.fresh, in.kept);
    in.offers = later_offers_;
    in.stay = config_.offer_stay;
    HelixLoopSchedule schedule;
    schedule.set(in);
    return schedule;
}

void HelixUsablePlanner::noteOffer(const std::vector<HelixMotionGoal>& goals, const std::vector<HelixMotionGoal>& others) {
    // The cheapest motion that is expected to bring back at least half of what
    // the best one does. A loop that brings back only a part, or that may fail,
    // has to be repeated.
    double most = 0.0, worth = 0.0;
    for (const auto* list : {&goals, &others}) {
        for (const HelixMotionGoal& g : *list) {
            if (g.loops > 0) {
                most = std::max(most, g.usable_loops - usable_alone_);
                worth = std::max(worth, g.value_old);
            }
        }
    }
    PastOffer offer;
    offer.price = kInfinity;
    offer.weight = 1.0 - usable_alone_ / std::max<double>(1.0, static_cast<double>(surface_.units()));
    for (const auto* list : {&goals, &others}) {
        for (const HelixMotionGoal& g : *list) {
            const double delay = std::max(g.delay, 0.0);
            if (g.loops > 0 && g.value_old > 0.0 && g.value_old >= 0.5 * worth && delay * most / g.value_old < offer.price) {
                offer.price = delay * most / g.value_old;
                offer.late = config_.same_clock ? std::max(g.repaired - delay, 0.0) : 0.0;
            }
        }
    }
    offers_.push_back(offer);
}

std::vector<HelixLoopSchedule::Offer> HelixUsablePlanner::laterOffers(int& now) const {
    const PastOffer& last = offers_.back();
    now = HelixLoopSchedule::kNone;
    if (!config_.offers) {
        now = std::isfinite(last.price) ? 0 : now;
        return std::isfinite(last.price) ? std::vector<HelixLoopSchedule::Offer>{{last.price, 1.0, last.late}}
                                         : std::vector<HelixLoopSchedule::Offer>();
    }
    // Eight prices that stand for equal parts of the mission so far, weighted
    // by the surface that was out of tolerance.
    constexpr double kParts = 8.0;
    std::vector<PastOffer> sorted = offers_;
    if (config_.offer_prior > 0.0) {
        // At the start all old places are close and every loop is cheap. A few
        // typical offers keep the planner from waiting for more of these.
        double late = 0.0, sum = 0.0;
        for (const PastOffer& o : offers_) {
            late += o.weight * o.late;
            sum += o.weight;
        }
        for (const double share : {0.21, 0.52, 0.73, 0.88, 1.01, 1.16, 1.39, 2.10}) {
            sorted.push_back({share * config_.offer_typical, config_.offer_prior / 8.0, late / std::max(sum, 1e-9)});
        }
    }
    std::stable_sort(sorted.begin(), sorted.end(), [](const PastOffer& a, const PastOffer& b) { return a.price < b.price; });
    double all = 0.0;
    for (const PastOffer& o : sorted) {
        all += o.weight;
    }
    std::vector<HelixLoopSchedule::Offer> out;
    double before = 0.0;
    double part_of = -1.0;
    for (const PastOffer& o : sorted) {
        if (!std::isfinite(o.price) || o.weight <= 0.0) {
            continue;
        }
        const double chance = o.weight / all;
        if (const double k = std::floor(kParts * (before + 0.5 * chance)); k != part_of) {
            out.push_back({0.0, 0.0, 0.0});
            part_of = k;
        }
        if (std::isfinite(last.price) && o.price <= last.price) {
            now = static_cast<int>(out.size()) - 1;
        }
        HelixLoopSchedule::Offer& part = out.back();
        part.price = (part.price * part.chance + o.price * chance) / (part.chance + chance);
        part.late = (part.late * part.chance + o.late * chance) / (part.chance + chance);
        part.chance += chance;
        before += chance;
    }
    return out;
}

bool HelixUsablePlanner::plan(const std::vector<HelixMotionGoal>& revisits, HelixUsablePlannerStats& stats) {
    const HelixMotionGoal* most = nullptr;
    for (const HelixMotionGoal& g : revisits) {
        if (g.loops > 0 && g.value_old > 0.0 && (most == nullptr || g.value_old > most->value_old)) {
            most = &g;
        }
    }
    if (most == nullptr || ahead_.empty()) {
        return false;
    }
    lookLater(*most);
    if (config_.rule == HelixGoalRule::USABLE) {
        later_offers_ = laterOffers(offer_now_);
    } else {
        // The other rules say when to look back, and plan nothing after it. With
        // later loops in mind the best place would often be a cheap one for now.
        later_offers_.clear();
        offer_now_ = HelixLoopSchedule::kNone;
    }
    const int last = accuracy_.size() - 1;
    // Later loops do what the best one to be had now does, the one after which
    // the rest of the mission loses least. Their price is another matter.
    const auto consider = [&](const HelixMotionGoal& g) {
        LaterLoop loop;
        loop.gain = g.usable_loops - usable_alone_;
        loop.head = g.head_loops;
        const HelixLoopSchedule trial = scheduleFrom(g.pose.yaw, g.head_loops);
        const HelixLoopSchedule::State now =
            stateAt(accuracy_.pose(last), accuracy_.marginal(last), usable_alone_, 0.0, loop);
        const HelixLoopSchedule::Best best =
            trial.best(now, time_left_, config_.offer_stay > 0.0 ? offer_now_ : HelixLoopSchedule::kUnknown);
        if (best.loss < plan_.loss) {
            plan_ = best;
            now_ = now;
            later_ = loop;
            schedule_ = trial;
            return true;
        }
        return false;
    };
    plan_.loss = kInfinity;
    const HelixMotionGoal* chosen = nullptr;
    for (const HelixMotionGoal& g : revisits) {
        if (g.loops > 0 && g.value_old > 0.0 && consider(g)) {
            chosen = &g;
        }
    }
    if (chosen == nullptr) {
        return false;
    }
    if (chosen != most) {
        lookLater(*chosen);  // how its own gain fades
        plan_.loss = kInfinity;
        consider(*chosen);
    }
    double price = 0.0, chance = 0.0;
    for (const HelixLoopSchedule::Offer& o : later_offers_) {
        price += o.chance * o.price;
        chance += o.chance;
    }
    stats.loop_offer = std::isfinite(offers_.back().price) ? offers_.back().price : 0.0;
    stats.loop_time = price / std::max(chance, 1e-9);
    const std::vector<std::pair<double, double>> limits = schedule_.limits(now_, time_left_);
    stats.loop_limit = limits.empty() ? 0.0 : limits.front().second;
    stats.loop_share = usableAfter(later_, 0.0) / static_cast<double>(surface_.units());
    stats.loop_due = plan_.when;
    HelixLoopSchedule::State after;
    after.sure = schedule_.input().fresh;
    after.kept = schedule_.input().kept;
    stats.loop_spacing = schedule_.best(after, time_left_).when;
    return true;
}

void HelixUsablePlanner::judge(HelixMotionGoal& goal) const {
    const double units = static_cast<double>(surface_.units());
    const HelixPlanarPose& end = goal.next >= 0 ? goal.pose_next : goal.pose;
    const double both = std::min(goal.time + goal.time_next, time_left_);
    // Surface out of tolerance x time, when `usable_then` of the old one is
    // usable from `from` seconds on.
    const auto lossWith = [&](double usable_then, const Eigen::Matrix3d& head, double from) {
        const Eigen::Matrix3d there = carry(goal, head);
        const auto after = [&](const LaterLoop& loop, const HelixLoopSchedule& schedule) {
            HelixLoopSchedule::State state = stateAt(end, there, usable_then, both, loop);
            state.lost += goal.surface * (1.0 - sureOf(end, there));
            state.recent = goal.surface;
            state.behind = goal.delay;
            return schedule.best(state, time_left_ - both, offer_now_, both).loss;
        };
        // The next loop does later what can be done now, or it restores the
        // certainty at the end of this motion, when that is the better one.
        double least = after(later_, schedule_);
        if (config_.restore && sureOf(goal.pose, head) > sureOf(goal.pose, later_.head)) {
            LaterLoop back;
            back.head = head;
            least = std::min(least, after(back, scheduleFrom(goal.pose.yaw, head)));
        }
        return (units - usable_alone_) * from + (units - usable_then) * (both - from) + least;
    };
    double loss = lossWith(usable_alone_, goal.head, 0.0);
    if (goal.loops > 0) {
        const double from = std::min(config_.same_clock ? goal.repaired : goal.time, both);
        loss += goal.success * (lossWith(goal.usable_loops, goal.head_loops, from) - loss);
    }
    goal.loss = loss / time_left_;
    goal.score = -schedule_.delayLoss(goal.delay, time_left_) / time_left_ - config_.loop_weight * goal.loss;
}

double HelixUsablePlanner::expectedShare(const HelixLocalizer& backend) {
    if (!takeCovariance(backend)) {
        return 1.0;
    }
    std::vector<Eigen::Matrix3d> marginals;
    for (int k = 0; k < accuracy_.size(); ++k) {
        marginals.push_back(accuracy_.marginal(k));
    }
    return usable(marginals) / std::max<double>(1.0, static_cast<double>(surface_.units()));
}

void HelixUsablePlanner::evaluate(const HelixLocalizer& backend, double z, double path_now, double since_length,
                                  const std::vector<double>& lengths, HelixMotionGoal& goal,
                                  HelixAccuracyModel::Prediction& prediction) const {
    std::vector<HelixPredictedLoop>& loops = goal.promised;
    std::vector<Eigen::Matrix3d>& odometry = goal.odometry;
    loops.clear();
    odometry.clear();
    double before = 0.0;
    const HelixLocalizerConfig& rules = backend.config();
    for (std::size_t f = 0; f < goal.frames.size(); ++f) {
        const HelixPlanarPose& last = f > 0 ? goal.frames[f - 1] : accuracy_.pose(accuracy_.size() - 1);
        odometry.push_back(stepCovariance(rules, lengths[f] - before, last.between(goal.frames[f]).yaw));
        before = lengths[f];
        if (config_.path_loops || f + 1 == goal.frames.size()) {
            predictLoops(backend, goal.frames[f], z, path_now + lengths[f], static_cast<int>(f), loops);
        }
    }
    // Without a loop no keyframe changes and the last pose only drifts.
    const Eigen::Matrix3d now = accuracy_.marginal(accuracy_.size() - 1);
    const HelixPlanarPose& end = goal.pose;
    Eigen::Matrix3d head = drifted(now, accuracy_.pose(accuracy_.size() - 1), end, goal.time, since_length + goal.length);
    if (goal.glance_time >= 0.0) {
        // The look aside turns more than the mission does on average.
        const double turn = std::fabs(helixWrapAngle(goal.glance_yaw - robot_.yaw)) + std::fabs(helixWrapAngle(end.yaw - goal.glance_yaw));
        head(2, 2) += step_yaw_ * config_.q_turn * (turn - std::fabs(helixWrapAngle(end.yaw - robot_.yaw)));
    }
    goal.head = goal.head_loops = head;
    goal.sure = sureOf(end, head);
    goal.surface = newSurface(goal);
    goal.value_new = goal.surface * goal.sure;
    goal.delay = goal.source < 0 ? config_.look_share * goal.time : behind(goal.time, goal.surface);
    goal.loops = 0;
    goal.success = 1.0;
    goal.value_old = goal.repaired = 0.0;
    goal.usable_loops = usable_alone_;
    goal.trace_drop = goal.log_det_drop = 0.0;
    if (!loops.empty()) {
        HelixAccuracyModel::Around around;
        if (!ahead_.empty()) {
            around.after = ahead_.gained(goal.frames.back().yaw);
        }
        accuracy_.predict(goal.frames, odometry, loops, prediction, around);
        goal.loops = prediction.loops;
        // The back end tries only the loops inside its gate.
        std::vector<HelixPredictedLoop> tried;
        for (HelixAccuracyModel::Prediction::Change& change : prediction.changes) {
            if (change.loop >= 0) {
                tried.push_back(loops[static_cast<std::size_t>(change.loop)]);
                change.loop = static_cast<int>(tried.size()) - 1;
            }
        }
        loops = std::move(tried);
    }
    if (goal.loops > 0) {
        goal.by_odometry = now;
        for (std::size_t f = 0; f < goal.frames.size(); ++f) {
            goal.by_odometry = moved(goal.by_odometry, f > 0 ? goal.frames[f - 1] : accuracy_.pose(accuracy_.size() - 1),
                                     goal.frames[f], odometry[f]);
        }
        goal.last_step = stepCovariance(rules, std::max(since_length + goal.length - before, 0.0),
                                        goal.frames.back().between(end).yaw);
        promise(goal, true, prediction);
    }
    goal.deviation = planarDeviation(goal.head_loops);
    goal.head_drop = now.trace() - goal.head_loops.trace();
}

bool HelixUsablePlanner::due() const {
    const bool explored = flown_.source >= 0;  // at most one loop between two goals of the explorer
    switch (config_.rule) {
        case HelixGoalRule::PASSIVE:
            return false;
        case HelixGoalRule::USABLE:
            return config_.twice || explored;
        case HelixGoalRule::TIMER:
            return explored && (surface_.size() - looked_back_) * config_.frame_period >= config_.interval;
        case HelixGoalRule::THRESHOLD:
            return explored && head_deviation_ > config_.max_deviation;
        case HelixGoalRule::DETOUR:
        case HelixGoalRule::TRACE:
        case HelixGoalRule::PARETO:
            return explored;
    }
    return false;
}

void HelixUsablePlanner::score(HelixMotionGoal& g) const {
    if (config_.rule == HelixGoalRule::USABLE) {
        // Greedy; the schedule needs the whole list, see judge().
        g.score = (g.value_new + config_.loop_weight * g.value_old + g.value_next) /
                  std::max(g.time + g.time_next, 1e-6);
    } else {
        g.score = g.source >= 0 && g.glance_time < 0.0 ? g.gain / std::max(g.time, 1e-6)
                                : g.success * g.trace_drop / std::max(g.delay, config_.look_share);
    }
}

void HelixUsablePlanner::compromise(std::vector<HelixMotionGoal>& goals) const {
    // Two objectives, the delay of the exploration and the expected drop of the
    // graph's uncertainty, scaled to [0, 1] over their Pareto front. The motion
    // of the front nearest to the point at `priority` along it is taken.
    std::vector<Eigen::Vector2d> at;
    for (const HelixMotionGoal& g : goals) {
        at.emplace_back(g.delay, -g.success * g.log_det_drop);
    }
    std::vector<std::size_t> front;
    for (std::size_t i = 0; i < at.size(); ++i) {
        const bool dominated = std::any_of(at.begin(), at.end(), [&](const Eigen::Vector2d& o) {
            return o.x() <= at[i].x() && o.y() <= at[i].y() && o != at[i];
        });
        if (!dominated) {
            front.push_back(i);
        }
    }
    std::sort(front.begin(), front.end(), [&](std::size_t i, std::size_t j) {
        return at[i].x() != at[j].x() ? at[i].x() < at[j].x() : i < j;
    });
    const Eigen::Vector2d low(at[front.front()].x(), at[front.back()].y());
    const Eigen::Vector2d span = (Eigen::Vector2d(at[front.back()].x(), at[front.front()].y()) - low).cwiseMax(1e-12);
    for (Eigen::Vector2d& p : at) {
        p = (p - low).cwiseQuotient(span);
    }
    double left = 0.0;
    for (std::size_t i = 1; i < front.size(); ++i) {
        left += config_.priority * (at[front[i]] - at[front[i - 1]]).norm();
    }
    Eigen::Vector2d target = at[front.front()];
    for (std::size_t i = 1; i < front.size() && left > 0.0; ++i) {
        const Eigen::Vector2d step = at[front[i]] - at[front[i - 1]];
        target = at[front[i - 1]] + std::min(left / std::max(step.norm(), 1e-12), 1.0) * step;
        left -= step.norm();
    }
    for (std::size_t i = 0; i < goals.size(); ++i) {
        const bool chosen = std::find(front.begin(), front.end(), i) != front.end();
        goals[i].score = -(at[i] - target).norm() - (chosen ? 0.0 : kBehind);
    }
}

std::vector<HelixMotionGoal> HelixUsablePlanner::rank(const HelixLocalizer& backend,
                                                      const HelixOccupancy& occupancy,
                                                      const HelixPlanarPose& robot, double z,
                                                      const std::vector<HelixMotionGoal>& explorer,
                                                      const std::vector<HelixMotionGoal>& views,
                                                      HelixUsablePlannerStats* stats,
                                                      double time_left, double since, const FramesGain& gain) {
    settle(backend);
    robot_ = robot;
    HelixUsablePlannerStats local;
    HelixUsablePlannerStats& st = stats != nullptr ? *stats : local;
    st = HelixUsablePlannerStats();
    const HelixCpuTimer cpu(st.ms_cpu);
    explained_.clear();
    ahead_.clear();
    schedule_ = HelixLoopSchedule();
    std::vector<HelixMotionGoal> goals = explorer;
    st.explorer_goals = static_cast<int>(goals.size());

    // ---- what is known now ----
    Clock::time_point t0 = Clock::now();
    accuracy_.setGate(backend.config().max_prior_xy, backend.config().max_prior_yaw);
    const bool accurate = takeCovariance(backend);
    measureErrors(backend.config());
    // The surface of the last decision, with other accuracies.
    std::vector<double> before;
    const auto stillUsable = [&](const std::vector<double>& weights, const std::vector<Eigen::Matrix3d>& marginals) {
        double sum = 0.0;
        for (std::size_t k = 0; k < std::min(weights.size(), marginals.size()); ++k) {
            const int i = static_cast<int>(k);
            sum += weights[k] * table_(helixPointCovariance(surface_.pose(i), marginals[k], surface_.centre(i)));
        }
        return sum;
    };
    if (accurate) {
        std::vector<Eigen::Matrix3d> marginals;
        trace_now_ = log_det_now_ = 0.0;
        for (int k = 0; k < accuracy_.size(); ++k) {
            marginals.push_back(accuracy_.marginal(k));
            trace_now_ += marginals.back().trace();
            log_det_now_ += logDet(marginals.back()) / accuracy_.size();
        }
        usable_now_ = usable(marginals);
        before.swap(surface_before_);
        st.came_old = st.came_lasting = before.empty() ? 0.0 : stillUsable(before, marginals) - usable_before_;
        for (int k = 0; k < surface_.size(); ++k) {
            surface_before_.push_back(std::max(surface_.weight(k), 0.0));
        }
        usable_before_ = usable_now_;
        head_deviation_ = planarDeviation(marginals.back());
        surfels_ = surface_.meanVerticalSurfels();
        surface_.prepareViews();
        st.usable_share = usable_now_ / std::max<double>(1.0, static_cast<double>(surface_.units()));
        st.head_deviation = head_deviation_;
    }
    st.kappa = kappa();
    st.success = promised_ > 0.0 ? kept_ / promised_ : 1.0;
    st.step_share = step_xy_;
    st.ms_covariance = msSince(t0);
    t0 = Clock::now();
    paths_.build(occupancy, Eigen::Vector2d(robot.x, robot.y), z, config_.path_margin);
    st.ms_paths = msSince(t0);
    // The newest keyframe was taken up to one frame period ago.
    const double since_length = accurate ? robot.distanceTo(surface_.pose(surface_.size() - 1)) : 0.0;
    const double path_now = accurate ? surface_.pathLength(surface_.size() - 1) : 0.0;

    // All frames of a motion and what they bring.
    const auto complete = [&](HelixMotionGoal& g, HelixAccuracyModel::Prediction& prediction) {
        const Eigen::Vector2d to(g.pose.x, g.pose.y);
        std::vector<Eigen::Vector2d> path = paths_.path(to);
        if (path.empty()) {
            // The explorer may know better (space next to the known-free one).
            path = {Eigen::Vector2d(robot.x, robot.y), to};
        }
        g.length = 0.0;
        for (std::size_t i = 1; i < path.size(); ++i) {
            g.length += (path[i] - path[i - 1]).norm();
        }
        const bool glance = g.glance_time >= 0.0;
        g.time = motionTime(g.length, !glance ? helixWrapAngle(g.pose.yaw - robot.yaw)
                                              : std::fabs(helixWrapAngle(g.glance_yaw - robot.yaw)) +
                                                    std::fabs(helixWrapAngle(g.pose.yaw - g.glance_yaw)));
        std::vector<double> lengths;
        g.frames = motionFrames(path, robot.yaw, g.pose.yaw, since, &lengths, g.glance_time, g.glance_yaw);
        g.times.clear();
        for (double& l : lengths) {
            g.times.push_back(l * g.time);
            l = since_length + g.length * l;
        }
        if (g.gain < 0.0) {
            // An explorer that has another gain, or none.
            std::vector<HelixPlanarPose> views = g.frames;
            views.push_back(g.pose);
            g.gain = gain ? gain(views) : 0.0;
        }
        if (!accurate) {
            g.value_new = g.gain;
            return;
        }
        evaluate(backend, z, path_now, since_length, lengths, g, prediction);
    };

    // ---- the explorer's goals ----
    t0 = Clock::now();
    const bool ours = config_.rule == HelixGoalRule::USABLE;
    const bool by_graph = config_.rule == HelixGoalRule::TRACE || config_.rule == HelixGoalRule::PARETO;
    const bool judged = !by_graph && config_.rule != HelixGoalRule::PASSIVE && accurate;
    const bool schedule = judged && config_.schedule;
    usable_alone_ = usable_now_;
    if (judged) {
        lookAhead(backend, config_.know_time ? time_left : 0.0);
        if (!ahead_.empty()) {
            HelixAccuracyModel::Prediction prediction;
            HelixAccuracyModel::Around around;
            around.after = ahead_.gained(accuracy_.pose(accuracy_.size() - 1).yaw);
            accuracy_.predict({}, {}, {}, prediction, around);
            usable_alone_ = usable(prediction.marginals);
            st.came_lasting = before.empty() ? 0.0 : stillUsable(before, prediction.marginals) - alone_before_;
        }
        st.comes_alone = usable_alone_ - usable_now_;
    }
    alone_before_ = usable_alone_;
    st.due = accurate && due();
    double best_gain_rate = 0.0;
    const long num_goals = static_cast<long>(goals.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < num_goals; ++i) {
        HelixAccuracyModel::Prediction prediction;
        complete(goals[static_cast<std::size_t>(i)], prediction);
    }
    for (const HelixMotionGoal& g : goals) {
        best_gain_rate = std::max(best_gain_rate, g.gain / std::max(g.time, 1e-6));
    }
    rate_ = surfacePerGain() * best_gain_rate;
    st.gain_rate = best_gain_rate;
    st.rate = steadyRate();
    for (HelixMotionGoal& g : goals) {
        g.surface = newSurface(g);
        g.delay = behind(g.time, g.surface);
        score(g);
    }
    st.ms_paths += msSince(t0);
    if (!st.due) {
        std::stable_sort(goals.begin(), goals.end(),
                         [](const HelixMotionGoal& a, const HelixMotionGoal& b) { return a.score > b.score; });
        return goals;
    }

    t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < num_goals; ++i) {
        HelixMotionGoal& g = goals[static_cast<std::size_t>(i)];
        if (g.loops > 0) {
            HelixAccuracyModel::Prediction prediction;
            promise(g, false, prediction);
            score(g);
        }
    }

    if (gain) {
        std::vector<HelixPlanarPose> all;
        for (const HelixMotionGoal& g : goals) {
            all.insert(all.end(), g.frames.begin(), g.frames.end());
            all.push_back(g.pose);
        }
        st.gain_all = gain(all);
    }

    // ---- the explorer goals that may follow a revisit ----
    std::vector<Follower> followers;
    if (config_.detour) {
        std::vector<int> order;
        for (std::size_t i = 0; i < goals.size(); ++i) {
            order.push_back(static_cast<int>(i));
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const HelixMotionGoal& p = goals[static_cast<std::size_t>(a)];
            const HelixMotionGoal& q = goals[static_cast<std::size_t>(b)];
            return p.gain * q.time > q.gain * p.time;
        });
        for (const int i : order) {
            const HelixMotionGoal& g = goals[static_cast<std::size_t>(i)];
            if (static_cast<int>(followers.size()) >= config_.followers || g.gain <= 0.0) {
                break;
            }
            bool apart = true;
            for (const Follower& f : followers) {
                apart = apart && std::hypot(f.pose.x - g.pose.x, f.pose.y - g.pose.y) >= config_.follower_spacing;
            }
            if (apart) {
                followers.push_back({g.source, g.pose, g.time, g.surface, 0.0, paths_});
                followers.back().paths.search(Eigen::Vector2d(g.pose.x, g.pose.y));
                if (gain) {
                    std::vector<HelixPlanarPose> frames = g.frames;
                    frames.push_back(g.pose);
                    followers.back().alone = gain(frames);
                }
            }
        }
    }
    st.ms_paths += msSince(t0);

    // ---- the revisit goals ----
    t0 = Clock::now();
    std::vector<HelixMotionGoal> kept;
    for (const HelixMotionGoal& v : config_.revisit ? views : std::vector<HelixMotionGoal>()) {
        const double d = paths_.distance(Eigen::Vector2d(v.pose.x, v.pose.y));
        const double turn = helixWrapAngle(v.pose.yaw - robot.yaw);
        if (!std::isfinite(d) || (d < 0.3 && std::fabs(turn) < 0.35)) {
            continue;  // out of reach, or the robot is there
        }
        HelixMotionGoal g;
        g.pose = v.pose;
        g.time = motionTime(d, turn);
        kept.push_back(std::move(g));
    }
    std::stable_sort(kept.begin(), kept.end(),
                     [](const HelixMotionGoal& a, const HelixMotionGoal& b) { return a.time < b.time; });
    kept.resize(std::min(kept.size(), static_cast<std::size_t>(std::max(config_.max_views, 1))));
    st.revisit_views = static_cast<int>(kept.size());
    for (const HelixMotionGoal& g : goals) {
        // The first follower is the explorer's best goal.
        const auto end = config_.rerank || followers.empty() ? followers.end() : followers.begin() + 1;
        if (config_.glance && (ours || config_.glance_all) && gain && std::any_of(followers.begin(), end, [&](const Follower& f) {
                return f.index == g.source;
            })) {
            for (HelixMotionGoal& look : glancesOf(g, robot, since)) {
                kept.push_back(std::move(look));
                ++st.glance_views;
            }
        }
    }
    const auto worthOf = [&](const HelixMotionGoal& g) {
        return config_.rule == HelixGoalRule::TRACE    ? g.success * g.trace_drop
               : config_.rule == HelixGoalRule::PARETO ? g.success * g.log_det_drop
                                                       : g.value_old;
    };
    /// Keep the motions for which `good` holds after `work` on them, side by side.
    const auto filter = [&](const std::function<bool(HelixMotionGoal&)>& work) {
        std::vector<char> good(kept.size(), 0);
        const long all = static_cast<long>(kept.size());
#pragma omp parallel for schedule(dynamic, 8)
        for (long i = 0; i < all; ++i) {
            good[static_cast<std::size_t>(i)] = work(kept[static_cast<std::size_t>(i)]);
        }
        std::size_t in = 0;
        for (std::size_t i = 0; i < kept.size(); ++i) {
            if (good[i] != 0) {
                if (in != i) {
                    kept[in] = std::move(kept[i]);
                }
                ++in;
            }
        }
        kept.resize(in);
    };
    /// First the motions that no other one beats in delay, in what they bring
    /// back and in the certainty they give, then those that one beats, ...
    const auto shortlist = [&](int size) {
        std::vector<Eigen::Vector3d> of;
        for (const HelixMotionGoal& g : kept) {
            of.emplace_back(-g.delay, worthOf(g), sureOf(g.pose, g.head_loops));
        }
        std::vector<std::pair<long, std::size_t>> order;
        for (std::size_t i = 0; i < kept.size(); ++i) {
            order.emplace_back(std::count_if(of.begin(), of.end(), [&](const Eigen::Vector3d& o) {
                return (o.array() >= of[i].array()).all() && o != of[i];
            }), i);
        }
        std::sort(order.begin(), order.end());
        std::vector<HelixMotionGoal> best;
        for (std::size_t i = 0; i < order.size() && static_cast<int>(i) < std::max(size, 1); ++i) {
            best.push_back(std::move(kept[order[i].second]));
        }
        kept = std::move(best);
    };
    filter([&](HelixMotionGoal& g) {
        HelixAccuracyModel::Prediction prediction;
        complete(g, prediction);
        if (g.loops == 0 || worthOf(g) <= 0.0) {
            return false;
        }
        if (g.source < 0) {
            follow(g, followers);
        }
        return true;
    });
    shortlist(config_.judged);
    filter([&](HelixMotionGoal& g) {
        HelixAccuracyModel::Prediction prediction;
        promise(g, false, prediction);
        if (gain && (g.source >= 0 || config_.side_view)) {
            credit(g, followers, since, gain);
        }
        score(g);
        return config_.rule != HelixGoalRule::PARETO || g.source >= 0 || nextOnTour(g, followers);
    });
    if (config_.rule == HelixGoalRule::DETOUR) {
        // A detour is allowed for a loop that is worth it. A place has to bring
        // half of what the best one does, as in noteOffer().
        double worth = 0.0;
        for (const HelixMotionGoal& g : kept) {
            worth = std::max(worth, g.value_old);
        }
        filter([&](HelixMotionGoal& g) { return g.delay <= config_.max_delay && g.value_old >= 0.5 * worth; });
    }
    for (const HelixMotionGoal& g : kept) {
        ++(g.source < 0 ? st.revisit_goals : st.glance_goals);
        st.trace_drop = std::max(st.trace_drop, g.trace_drop);
    }
    st.ms_first = msSince(t0);

    // ---- when ----
    t0 = Clock::now();
    if (schedule) {
        noteOffer(goals, kept);
    }
    // Without a loop to be had the explorer's order holds.
    const bool planned = schedule && plan(kept, st);
    if (ours) {
        const auto own = std::max_element(goals.begin(), goals.end(), [](const HelixMotionGoal& a, const HelixMotionGoal& b) {
            return a.delay > b.delay;
        });
        for (auto g = goals.begin(); g != goals.end(); ++g) {
            if (planned && (config_.rerank || g == own)) {
                judge(*g);
            } else if (schedule) {
                g->score = -rate_ * g->delay - (planned ? kBehind : 0.0);
            }
        }
        for (HelixMotionGoal& g : kept) {
            if (planned) {
                judge(g);
            } else if (schedule) {
                g.score = -kInfinity;
            }
        }
    } else if (config_.rule == HelixGoalRule::PARETO) {
        // On the front only what the explorer would fly as well.
        for (HelixMotionGoal& g : goals) {
            g.score -= 2.0 * kBehind;
        }
        std::vector<HelixMotionGoal> pool = kept;
        std::vector<std::size_t> from;
        for (std::size_t i = 0; i < goals.size(); ++i) {
            if (goals[i].gain / std::max(goals[i].time, 1e-6) >= 0.9 * best_gain_rate) {
                pool.push_back(goals[i]);
                from.push_back(i);
            }
        }
        if (!pool.empty()) {
            compromise(pool);
        }
        for (std::size_t i = 0; i < kept.size(); ++i) {
            kept[i].score = pool[i].score;
        }
        for (std::size_t i = 0; i < from.size(); ++i) {
            goals[from[i]].score = pool[kept.size() + i].score;
        }
    } else {
        // The revisits that the rule asks for go first, the others last.
        for (HelixMotionGoal& g : kept) {
            const bool back = config_.rule == HelixGoalRule::TRACE
                                  ? config_.trace_factor * g.success * g.trace_drop > best_gain_rate
                                  : planned;
            if (planned) {
                judge(g);
            }
            g.score -= back ? 0.0 : 2.0 * kBehind;
        }
        for (HelixMotionGoal& g : goals) {
            g.score -= kBehind;
        }
    }
    for (HelixMotionGoal& g : kept) {
        goals.push_back(std::move(g));
    }
    std::stable_sort(goals.begin(), goals.end(),
                     [](const HelixMotionGoal& a, const HelixMotionGoal& b) { return a.score > b.score; });
    st.ms_second = msSince(t0);
    if (config_.explain && !goals.empty()) {
        HelixMotionGoal first = goals.front();
        HelixAccuracyModel::Prediction prediction;
        complete(first, prediction);
        if (first.loops > 0) {
            explained_ = prediction.marginals;
        }
    }
    return goals;
}

std::string HelixUsablePlanner::explainJson(const std::vector<HelixMotionGoal>& ranked) const {
    std::ostringstream o;
    o << std::setprecision(7);
    const auto list = [&](const std::vector<double>& values) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            o << (i > 0 ? ", " : "[") << (std::isfinite(values[i]) ? values[i] : -1e30);
        }
        o << (values.empty() ? "[]" : "]");
    };
    o << "{\"time_left\": " << time_left_ << ", \"rate\": " << rate_ << ", \"units\": " << surface_.units()
      << ", \"usable\": " << usable_now_ << ", \"keyframes\": [";
    // x, y, yaw, weight, centre, probability now and then, position covariance now and then
    const int n = accuracy_.size() == surface_.size() ? surface_.size() : 0;
    for (int k = 0; k < n; ++k) {
        const HelixPlanarPose& p = surface_.pose(k);
        const Eigen::Vector2d c = surface_.weight(k) > 1e-9 ? surface_.centre(k) : Eigen::Vector2d(p.x, p.y);
        const Eigen::Matrix3d now = accuracy_.marginal(k);
        const Eigen::Matrix3d then = static_cast<std::size_t>(k) < explained_.size() ? explained_[static_cast<std::size_t>(k)] : now;
        o << (k > 0 ? ", " : "");
        list({p.x, p.y, p.yaw, surface_.weight(k), c.x(), c.y(), table_(helixPointCovariance(p, now, c)),
              table_(helixPointCovariance(p, then, c)), now(0, 0), now(0, 1), now(1, 1), then(0, 0), then(0, 1), then(1, 1)});
    }
    // source, pose, time, delay, new, old and next value, loops, views of old places, success, loss, score, follower and its
    // pose, length, probability that new surface is usable from there without and with the loops
    o << "], \"motions\": [";
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        const HelixMotionGoal& g = ranked[i];
        o << (i > 0 ? ", " : "");
        list({static_cast<double>(g.source), g.pose.x, g.pose.y, g.pose.yaw, g.time, g.delay, g.value_new, g.value_old,
              g.value_next, static_cast<double>(g.loops), static_cast<double>(g.promised.size()), g.success, g.loss, g.score,
              static_cast<double>(g.next), g.pose_next.x, g.pose_next.y, g.pose_next.yaw, g.length, sureOf(g.pose, g.head),
              sureOf(g.pose, g.head_loops)});
    }
    o << "], \"frames\": [";
    for (std::size_t f = 0; !ranked.empty() && f < ranked.front().frames.size(); ++f) {
        const HelixPlanarPose& p = ranked.front().frames[f];
        o << (f > 0 ? ", " : "");
        list({p.x, p.y, p.yaw});
    }
    o << "], \"loop_keyframes\": ";
    std::vector<double> promised;
    if (!ranked.empty()) {
        for (const HelixPredictedLoop& l : ranked.front().promised) {
            promised.push_back(l.keyframe);
        }
    }
    list(promised);
    // tables of the schedule: usable shares after a loop, one entry for every `step` seconds
    const HelixLoopSchedule::Input& in = schedule_.input();
    const auto pairs = [&](const std::vector<std::pair<double, double>>& values) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            o << (i > 0 ? ", " : "[");
            list({values[i].first, values[i].second});
        }
        o << (values.empty() ? "[]" : "]");
    };
    // what a loop cost at every decision so far, and the prices that later ones are drawn from
    std::vector<std::pair<double, double>> offers;
    for (const PastOffer& offer : offers_) {
        offers.emplace_back(offer.price, offer.weight);
    }
    o << ", \"step\": " << in.step << ", \"offers\": ";
    pairs(offers);
    std::vector<std::pair<double, double>> later;
    for (const HelixLoopSchedule::Offer& offer : in.offers) {
        later.emplace_back(offer.price, offer.chance);
    }
    o << ", \"later\": ";
    pairs(later);
    o << ", \"offer_now\": " << offer_now_ << ", \"offer_stay\": " << in.stay;
    o << ", \"fade\": ";
    list(fade_);
    o << ", \"sure\": ";
    list(in.fresh);
    o << ", \"kept\": ";
    list(in.kept);
    // the most that a loop may cost, against the seconds until it
    o << ", \"limits\": ";
    pairs(in.time_left > 0.0 ? schedule_.limits(now_, time_left_) : std::vector<std::pair<double, double>>());
    o << "}";
    return o.str();
}

}  // namespace hesfm
