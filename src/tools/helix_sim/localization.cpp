/**
 * @file localization.cpp
 * @brief Localisation of a simulated episode: odometry with drift, the pose
 *        graph back end, and the usable coverage of the map it gives.
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/localization.h"

#include "helix_sim/metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace helix_sim {

using hesfm::HelixPlanarPose;

namespace {

std::string listJson(const std::vector<double>& values, const char* format) {
    std::string out = "[";
    char buf[64];
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::snprintf(buf, sizeof(buf), format, values[i]);
        out += (i > 0 ? ", " : "") + std::string(buf);
    }
    return out + "]";
}

}  // namespace

std::vector<int32_t> observedVoxels(const RenderedFrame& frame, const VoxelSet& voxels) {
    std::vector<int32_t> hits;
    for (std::size_t p = 0; p < frame.in_range.size(); ++p) {
        if (frame.in_range[p] == 0) {
            continue;
        }
        const int v = voxels.findPoint(frame.point_true[p]);
        if (v >= 0 && voxels.voxels[static_cast<std::size_t>(v)].observable()) {
            hits.push_back(v);
        }
    }
    std::sort(hits.begin(), hits.end());
    hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
    return hits;
}

void frameSurfels(const RenderedFrame& frame, const HelixPlanarPose& pose, double z,
                  const hesfm::HelixSurfelConfig& config, hesfm::HelixSurfelList& out) {
    const HelixPlanarPose inverse = pose.inverse();
    std::vector<Eigen::Vector3d> points;
    points.reserve(frame.returns.size());
    for (const int32_t p : frame.returns) {
        points.push_back(inverse.apply(frame.point_noisy[static_cast<std::size_t>(p)].cast<double>()));
    }
    hesfm::helixExtractSurfels(points, Eigen::Vector3d(0.0, 0.0, z), config, out);
}

UsableCoverage::UsableCoverage(const VoxelSet& voxels) : observable_(voxels.numObservable()) {
    centre_.reserve(voxels.size());
    for (const GtVoxel& v : voxels.voxels) {
        centre_.push_back(voxels.centre(v).head<2>().cast<float>());
    }
}

std::vector<double> UsableCoverage::shares(const std::vector<SeenFrame>& frames, std::size_t count,
                                           const std::vector<HelixPlanarPose>& estimates,
                                           const std::vector<double>& eps) {
    sum_.assign(centre_.size(), Eigen::Vector2d::Zero());
    sum_sq_.assign(centre_.size(), 0.0);
    seen_.assign(centre_.size(), 0);
    back_.clear();
    for (std::size_t i = 0; i < count; ++i) {
        // The displacement field of keyframe i: p -> E_i T_i^-1 p - p.
        const HelixPlanarPose g = estimates[i].compose(frames[i].pose.inverse());
        if (i % 10 == 0) {
            back_.push_back(g.inverse());
        }
        const double c1 = std::cos(g.yaw) - 1.0;
        const double s = std::sin(g.yaw);
        for (const int32_t v : frames[i].hits) {
            const Eigen::Vector2f& p = centre_[static_cast<std::size_t>(v)];
            const double dx = c1 * p.x() - s * p.y() + g.x;
            const double dy = s * p.x() + c1 * p.y() + g.y;
            sum_[static_cast<std::size_t>(v)] += Eigen::Vector2d(dx, dy);
            sum_sq_[static_cast<std::size_t>(v)] += dx * dx + dy * dy;
            ++seen_[static_cast<std::size_t>(v)];
        }
    }
    std::vector<std::size_t> good(eps.size(), 0);
    all_.clear();
    for (std::size_t v = 0; v < seen_.size(); ++v) {
        if (seen_[v] == 0) {
            continue;
        }
        const double ms = sum_sq_[v] / seen_[v];
        for (std::size_t j = 0; j < eps.size(); ++j) {
            good[j] += ms <= eps[j] * eps[j] ? 1U : 0U;
        }
        // The mean of the points that the keyframes give and their variance
        // about it, which a rigid motion does not change.
        const Eigen::Vector2d mean = sum_[v] / seen_[v];
        const Eigen::Vector2d p = centre_[v].cast<double>();
        all_.voxel.push_back(static_cast<uint32_t>(v));
        all_.px.push_back(p.x());
        all_.py.push_back(p.y());
        all_.qx.push_back(p.x() + mean.x());
        all_.qy.push_back(p.y() + mean.y());
        all_.variance.push_back(std::max(ms - mean.squaredNorm(), 0.0));
    }
    constexpr std::size_t kPart = 4000;  ///< voxels for the search
    part_.clear();
    for (std::size_t i = 0; i < all_.voxel.size(); i += std::max<std::size_t>(all_.voxel.size() / kPart, 1)) {
        part_.add(all_, i);
    }
    std::vector<double> out;
    for (const std::size_t g : good) {
        out.push_back(static_cast<double>(g) /
                      static_cast<double>(std::max<std::size_t>(observable_, 1)));
    }
    return out;
}

void UsableCoverage::Seen::clear() {
    voxel.clear();
    for (std::vector<double>* column : {&px, &py, &qx, &qy, &variance}) {
        column->clear();
    }
}

void UsableCoverage::Seen::add(const Seen& other, std::size_t i) {
    voxel.push_back(other.voxel[i]);
    px.push_back(other.px[i]);
    py.push_back(other.py[i]);
    qx.push_back(other.qx[i]);
    qy.push_back(other.qy[i]);
    variance.push_back(other.variance[i]);
}

HelixPlanarPose UsableCoverage::fit(const Seen& voxels, const HelixPlanarPose* start, double eps) {
    constexpr int kTrims = 10;
    HelixPlanarPose motion = start != nullptr ? *start : HelixPlanarPose();
    double before = 0.0;
    const std::size_t size = voxels.voxel.size();
    const double* px = voxels.px.data();
    const double* py = voxels.py.data();
    const double* qx = voxels.qx.data();
    const double* qy = voxels.qy.data();
    const double* variance = voxels.variance.data();
    for (int trim = start != nullptr ? 1 : 0; trim <= kTrims; ++trim) {
        const double limit = trim == 0 ? 1e18 : 2.25 * eps * eps;
        const double c = std::cos(motion.yaw);
        const double s = std::sin(motion.yaw);
        const double x = motion.x;
        const double y = motion.y;
        double n = 0.0;
        double from_x = 0.0;
        double from_y = 0.0;
        double to_x = 0.0;
        double to_y = 0.0;
        double dot = 0.0;
        double cross = 0.0;
#pragma omp simd reduction(+ : n, from_x, from_y, to_x, to_y, dot, cross)
        for (std::size_t i = 0; i < size; ++i) {
            const double dx = c * qx[i] - s * qy[i] + x - px[i];
            const double dy = s * qx[i] + c * qy[i] + y - py[i];
            const double w = variance[i] + dx * dx + dy * dy > limit ? 0.0 : 1.0;
            n += w;
            from_x += w * qx[i];
            from_y += w * qy[i];
            to_x += w * px[i];
            to_y += w * py[i];
            dot += w * (qx[i] * px[i] + qy[i] * py[i]);
            cross += w * (qx[i] * py[i] - qy[i] * px[i]);
        }
        if (n < 3.0 || (trim > 1 && n == before)) {
            break;
        }
        before = n;
        motion.yaw = std::atan2(cross - (from_x * to_y - from_y * to_x) / n, dot - (from_x * to_x + from_y * to_y) / n);
        motion.x = (to_x - std::cos(motion.yaw) * from_x + std::sin(motion.yaw) * from_y) / n;
        motion.y = (to_y - std::sin(motion.yaw) * from_x - std::cos(motion.yaw) * from_y) / n;
    }
    return motion;
}

std::size_t UsableCoverage::good(const Seen& voxels, const HelixPlanarPose& motion, double eps) {
    const double c = std::cos(motion.yaw);
    const double s = std::sin(motion.yaw);
    const double limit = eps * eps;
    const double x = motion.x;
    const double y = motion.y;
    const double* px = voxels.px.data();
    const double* py = voxels.py.data();
    const double* qx = voxels.qx.data();
    const double* qy = voxels.qy.data();
    const double* variance = voxels.variance.data();
    double count = 0.0;
    const std::size_t size = voxels.voxel.size();
#pragma omp simd reduction(+ : count)
    for (std::size_t i = 0; i < size; ++i) {
        const double dx = c * qx[i] - s * qy[i] + x - px[i];
        const double dy = s * qx[i] + c * qy[i] + y - py[i];
        count += variance[i] + dx * dx + dy * dy <= limit ? 1.0 : 0.0;
    }
    return static_cast<std::size_t>(count);
}

HelixPlanarPose UsableCoverage::placement(double eps) const {
    const HelixPlanarPose whole = fit(all_, nullptr, eps);
    HelixPlanarPose best = whole;
    std::size_t most = good(part_, whole, eps);
    for (const HelixPlanarPose& start : back_) {
        const HelixPlanarPose motion = fit(part_, &start, eps);
        if (const std::size_t count = good(part_, motion, eps); count > most) {
            most = count;
            best = motion;
        }
    }
    best = fit(all_, &best, eps);
    return good(all_, best, eps) > good(all_, whole, eps) ? best : whole;
}

double UsableCoverage::placedShare(const HelixPlanarPose& motion, double eps) const {
    return static_cast<double>(good(all_, motion, eps)) /
           static_cast<double>(std::max<std::size_t>(observable_, 1));
}

std::vector<float> UsableCoverage::displacements(const HelixPlanarPose& motion) const {
    const double c = std::cos(motion.yaw);
    const double s = std::sin(motion.yaw);
    std::vector<float> out(seen_.size(), -1.0F);
    for (std::size_t i = 0; i < all_.voxel.size(); ++i) {
        const double dx = c * all_.qx[i] - s * all_.qy[i] + motion.x - all_.px[i];
        const double dy = s * all_.qx[i] + c * all_.qy[i] + motion.y - all_.py[i];
        out[all_.voxel[i]] = static_cast<float>(std::sqrt(all_.variance[i] + dx * dx + dy * dy));
    }
    return out;
}

namespace {

/// Points in cubic cells, for "is one within this distance".
class PointCells {
public:
    PointCells(const std::vector<Eigen::Vector3f>& points, float cell) : points_(points), cell_(cell) {
        cells_.reserve(points.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            cells_.push_back({key(points[i], 0, 0, 0), static_cast<uint32_t>(i)});
        }
        std::sort(cells_.begin(), cells_.end());
        start_.reserve(cells_.size() / 2);
        for (std::size_t i = 0; i < cells_.size(); ++i) {
            if (i == 0 || cells_[i].first != cells_[i - 1].first) {
                start_.emplace(cells_[i].first, static_cast<uint32_t>(i));
            }
        }
    }
    /// `distance` at most the cell.
    bool near(const Eigen::Vector3f& p, float distance) const {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const uint64_t k = key(p, dx, dy, dz);
                    const auto it = start_.find(k);
                    if (it == start_.end()) {
                        continue;
                    }
                    for (std::size_t i = it->second; i < cells_.size() && cells_[i].first == k; ++i) {
                        if ((points_[cells_[i].second] - p).squaredNorm() <= distance * distance) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    }

private:
    uint64_t key(const Eigen::Vector3f& p, int dx, int dy, int dz) const {
        const auto at = [&](float v, int d) {
            return static_cast<uint64_t>(static_cast<int64_t>(std::floor(v / cell_)) + d + (1 << 20));
        };
        return (at(p.x(), dx) << 42) | (at(p.y(), dy) << 21) | at(p.z(), dz);
    }
    const std::vector<Eigen::Vector3f>& points_;
    float cell_;
    std::vector<std::pair<uint64_t, uint32_t>> cells_;
    std::unordered_map<uint64_t, uint32_t> start_;
};

}  // namespace

MapScores::MapScores(const VoxelSet& voxels) : num_observable_(voxels.numObservable()) {
    centre_.reserve(voxels.size());
    for (const GtVoxel& v : voxels.voxels) {
        centre_.push_back(voxels.centre(v).cast<float>());
        observable_.push_back(v.observable() ? 1 : 0);
    }
}

std::vector<Eigen::Vector4f> MapScores::points(const std::vector<SeenFrame>& frames, std::size_t count,
                                               const std::vector<HelixPlanarPose>& estimates) const {
    constexpr float kFine = 0.025F;
    std::unordered_set<uint64_t> taken;
    std::vector<Eigen::Vector4f> map;
    for (std::size_t i = 0; i < count; ++i) {
        const HelixPlanarPose g = estimates[i].compose(frames[i].pose.inverse());
        const float c = static_cast<float>(std::cos(g.yaw));
        const float s = static_cast<float>(std::sin(g.yaw));
        for (const int32_t v : frames[i].hits) {
            const Eigen::Vector3f& p = centre_[static_cast<std::size_t>(v)];
            const Eigen::Vector3f q(c * p.x() - s * p.y() + static_cast<float>(g.x),
                                    s * p.x() + c * p.y() + static_cast<float>(g.y), p.z());
            const auto at = [&](float a) {
                return static_cast<uint64_t>(static_cast<int64_t>(std::floor(a / kFine)) + (1 << 20));
            };
            if (taken.insert((at(q.x()) << 42) | (at(q.y()) << 21) | at(q.z())).second) {
                map.emplace_back(q.x(), q.y(), q.z(), (q - p).norm());
            }
        }
    }
    return map;
}

std::vector<MapScores::Score> MapScores::scores(const std::vector<SeenFrame>& frames, std::size_t count,
                                                const std::vector<HelixPlanarPose>& estimates,
                                                const std::vector<double>& distances) const {
    std::vector<Eigen::Vector3f> map;
    for (const Eigen::Vector4f& p : points(frames, count, estimates)) {
        map.push_back(p.head<3>());
    }
    std::vector<Score> out;
    for (const double distance : distances) {
        const float d = static_cast<float>(distance);
        const PointCells built(map, d);
        const PointCells truth(centre_, d);
        std::size_t complete = 0;
        for (std::size_t v = 0; v < centre_.size(); ++v) {
            complete += observable_[v] != 0 && built.near(centre_[v], d) ? 1U : 0U;
        }
        std::size_t precise = 0;
        for (const Eigen::Vector3f& p : map) {
            precise += truth.near(p, d) ? 1U : 0U;
        }
        Score score;
        score.completion = static_cast<double>(complete) / static_cast<double>(std::max<std::size_t>(num_observable_, 1));
        score.precision = static_cast<double>(precise) / static_cast<double>(std::max<std::size_t>(map.size(), 1));
        out.push_back(score);
    }
    return out;
}

uint64_t odometryDrawSeed(uint64_t draw) {
    return SimRng(0x9e3779b97f4a7c15ULL).fork(draw + 1).state();
}

TrajectoryFit fitTrajectory(const std::vector<SeenFrame>& frames, const std::vector<HelixPlanarPose>& estimates) {
    TrajectoryFit fit;
    if (estimates.empty()) {
        return fit;
    }
    const double n = static_cast<double>(estimates.size());
    Eigen::Vector2d from = Eigen::Vector2d::Zero();
    Eigen::Vector2d to = Eigen::Vector2d::Zero();
    for (std::size_t i = 0; i < estimates.size(); ++i) {
        from += Eigen::Vector2d(estimates[i].x, estimates[i].y) / n;
        to += Eigen::Vector2d(frames[i].pose.x, frames[i].pose.y) / n;
    }
    double dot = 0.0;
    double cross = 0.0;
    double sq = 0.0;
    for (std::size_t i = 0; i < estimates.size(); ++i) {
        const Eigen::Vector2d a = Eigen::Vector2d(estimates[i].x, estimates[i].y) - from;
        const Eigen::Vector2d b = Eigen::Vector2d(frames[i].pose.x, frames[i].pose.y) - to;
        dot += a.dot(b);
        cross += a.x() * b.y() - a.y() * b.x();
        sq += a.squaredNorm() + b.squaredNorm();
    }
    // The best rotation leaves |a|^2 + |b|^2 - 2 |(dot, cross)| in total.
    fit.error = std::sqrt(std::max(sq - 2.0 * std::hypot(dot, cross), 0.0) / n);
    fit.motion.yaw = std::atan2(cross, dot);
    const Eigen::Vector2d shift = to - Eigen::Rotation2Dd(fit.motion.yaw) * from;
    fit.motion.x = shift.x();
    fit.motion.y = shift.y();
    return fit;
}

int countFalseLoops(const hesfm::HelixLocalizer& localizer, const std::vector<SeenFrame>& frames) {
    int count = 0;
    for (const hesfm::HelixLoopRecord& l : localizer.loops()) {
        const Eigen::Vector3d e = hesfm::helixFactorError(
            frames[static_cast<std::size_t>(l.from)].pose, frames[static_cast<std::size_t>(l.to)].pose,
            l.registration.measurement);
        const bool far = std::hypot(e.x(), e.y()) > 0.15 || std::fabs(e.z()) > 0.0524;
        count += far && e.dot(l.registration.information * e) > 16.27 ? 1 : 0;
    }
    return count;
}

bool parseLocalization(const std::string& text, LocalizationConfig& config, std::string& error) {
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ';')) {
        if (item.empty()) {
            continue;
        }
        const std::size_t at = item.find('=');
        const std::string key = item.substr(0, at);
        const std::string value = at == std::string::npos ? "" : item.substr(at + 1);
        char* end = nullptr;
        const double number = std::strtod(value.c_str(), &end);
        if (value.empty() || *end != '\0' || !std::isfinite(number) || number < 0.0) {
            error = "--loc wants key=number[;key=number], got \"" + item + "\"";
            return false;
        }
        if (key == "q_xy") config.drift.q_xy = number;
        else if (key == "q_psi") config.drift.q_psi = number;
        else if (key == "q_turn") config.drift.q_turn = number;
        else if (key == "bias_scale") config.drift.bias_scale = number;
        else if (key == "bias_psi") config.drift.bias_psi = number;
        else if (key == "believed") config.believed = number;
        else if (key == "draw") config.draw = static_cast<uint64_t>(number);
        else if (key == "sequential") config.backend.sequential = number != 0.0;
        else if (key == "loops") config.backend.loops = number != 0.0;
        else if (key == "per_view") config.backend.per_view = number != 0.0;
        else if (key == "covariance_scale") config.backend.registration.covariance_scale = number;
        else if (key == "max_contradiction") config.backend.registration.max_contradiction = number;
        else if (key == "time_step") config.time_step = number;
        else if (key == "replays") config.replays = static_cast<int>(number);
        else if (key == "first_draw") config.first_draw = static_cast<uint64_t>(number);
        else {
            error = "--loc: unknown key \"" + key + "\"";
            return false;
        }
    }
    return true;
}

LocalizationLayer::LocalizationLayer(const LocalizationConfig& config, const VoxelSet& voxels)
    : config_(config), voxels_(voxels), drift_(config.drift, odometryDrawSeed(config.draw)),
      backend_(config.backend), coverage_(voxels), usable_(config.eps.size()), placed_(config.eps.size()) {}

void LocalizationLayer::onFrame(const FrameObservation& o) {
    const auto t0 = std::chrono::steady_clock::now();
    const Eigen::Vector3d p = o.body_pose.translation();
    const Eigen::Matrix3d r = o.body_pose.linear();
    Keyframe k;
    k.pose = HelixPlanarPose(p.x(), p.y(), std::atan2(r(1, 0), r(0, 0)));
    k.z = p.z();
    k.path = o.path_length;
    frameSurfels(*o.rendered, k.pose, k.z, config_.surfels, k.surfels);
    SeenFrame seen;
    seen.pose = k.pose;
    seen.hits = observedVoxels(*o.rendered, voxels_);
    add(std::move(k), std::move(seen), o.sim_time);
    ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void LocalizationLayer::add(Keyframe k, SeenFrame seen, double time) {
    RobotPose truth;
    truth.x = k.pose.x;
    truth.y = k.pose.y;
    truth.z = k.z;
    truth.yaw = k.pose.yaw;
    const RobotPose e = drift_.advance(truth, k.path);
    const HelixPlanarPose odometry(e.x, e.y, e.yaw);
    const bool first = keyframes_.empty();
    const double ds = first ? 0.0 : k.path - keyframes_.back().path;
    const HelixPlanarPose step = first ? HelixPlanarPose() : previous_.between(odometry);
    const int index = backend_.addKeyframe(step, config_.believed * config_.drift.step(ds, step.yaw), k.path,
                                           k.surfels, k.pose, k.z);
    previous_ = odometry;
    keyframes_.push_back(std::move(k));
    frames_.push_back(std::move(seen));
    frame_times_.push_back(time);

    const HelixPlanarPose& now = backend_.pose(index);
    const HelixPlanarPose& t = frames_.back().pose;
    error_ = std::hypot(now.x - t.x, now.y - t.y);
    yaw_error_ = std::fabs(hesfm::helixWrapAngle(now.yaw - t.yaw));
    error_sum_ += error_;
    time_ = time;
    sampled_ = false;
    if (time_ + 1e-9 >= next_sample_) {
        sample();
    }
}

void LocalizationLayer::sample() {
    const std::vector<double> now =
        coverage_.shares(frames_, frames_.size(), backend_.graph().poses(), config_.eps);
    times_.push_back(time_);
    for (std::size_t j = 0; j < now.size(); ++j) {
        usable_[j].push_back(now[j]);
        placed_[j].push_back(coverage_.placedShare(coverage_.placement(config_.eps[j]), config_.eps[j]));
    }
    next_sample_ = time_ + config_.time_step;
    sampled_ = true;
}

void LocalizationLayer::finish() {
    if (!frames_.empty() && !sampled_) {
        sample();
    }
    for (int d = 0; d < config_.replays; ++d) {
        replay(config_.first_draw + static_cast<uint64_t>(d));
    }
}

void LocalizationLayer::replay(uint64_t draw) {
    LocalizationConfig config = config_;
    config.draw = draw;
    config.replays = 0;
    LocalizationLayer other(config, voxels_);
    for (std::size_t i = 0; i < frames_.size(); ++i) {
        other.add(keyframes_[i], frames_[i], frame_times_[i]);
    }
    other.finish();
    Replay r;
    r.draw = draw;
    r.times = std::move(other.times_);
    r.usable = std::move(other.usable_);
    r.placed = std::move(other.placed_);
    r.final_error = other.error_;
    r.rmse_final = other.rmseFinal();
    std::vector<HelixPlanarPose> placed = other.backend_.graph().poses();
    const TrajectoryFit fit = fitTrajectory(other.frames_, placed);
    r.trajectory_error = fit.error;
    for (HelixPlanarPose& p : placed) {
        p = fit.motion.compose(p);
    }
    r.map = MapScores(voxels_).scores(other.frames_, other.frames_.size(), placed, {config_.eps.front()}).front();
    r.loops_added = other.backend_.stats().loops_added;
    r.false_loops = countFalseLoops(other.backend_, other.frames_);
    replays_.push_back(std::move(r));
}

double LocalizationLayer::rmseFinal() const {
    double sq = 0.0;
    for (std::size_t i = 0; i < frames_.size(); ++i) {
        const HelixPlanarPose& e = backend_.pose(static_cast<int>(i));
        sq += std::pow(e.x - frames_[i].pose.x, 2) + std::pow(e.y - frames_[i].pose.y, 2);
    }
    return std::sqrt(sq / std::max<double>(1.0, static_cast<double>(frames_.size())));
}

std::vector<double> LocalizationLayer::auc(const std::vector<std::vector<double>>& curves, double time_range) const {
    std::vector<double> out;
    for (const std::vector<double>& u : curves) {
        out.push_back(times_.empty() ? 0.0 : pathAverage(times_, u, time_range, 0.0));
    }
    return out;
}

std::string LocalizationLayer::cycleJson() const {
    char buf[256];
    const hesfm::HelixLocalizerStats& s = backend_.stats();
    std::snprintf(buf, sizeof(buf),
                  "{\"keyframes\": %d, \"error\": %.4f, \"yaw_error\": %.5f, \"loops_tried\": %d, "
                  "\"loops_added\": %d}",
                  backend_.size(), error_, yaw_error_, s.loops_tried, s.loops_added);
    return buf;
}

std::string LocalizationLayer::resultJson(double time_range) const {
    const double n = std::max<double>(1.0, static_cast<double>(frames_.size()));
    const hesfm::HelixLocalizerStats& s = backend_.stats();
    const auto lasts = [](const std::vector<std::vector<double>>& curves) {
        std::vector<double> end;
        for (const std::vector<double>& u : curves) {
            end.push_back(u.empty() ? 0.0 : u.back());
        }
        return end;
    };
    const auto curvesJson = [](const std::vector<std::vector<double>>& curves) {
        std::string all = "[";
        for (std::size_t j = 0; j < curves.size(); ++j) {
            all += (j > 0 ? ", " : "") + listJson(curves[j], "%.4f");
        }
        return all + "]";
    };
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "{\"q_xy\": %.8f, \"q_psi\": %.8f, \"q_turn\": %.8f, \"believed\": %.3f, \"draw\": %llu, \"sequential\": %s, "
                  "\"loops\": %s, \"covariance_scale\": %.3f, \"keyframes\": %zu, "
                  "\"final_error\": %.5f, \"final_yaw_error\": %.6f, \"mean_error\": %.5f, "
                  "\"rmse_final\": %.5f, \"sequential_added\": %d, \"loops_tried\": %d, "
                  "\"loops_added\": %d, \"false_loops\": %d, \"rejected_registration\": %d, "
                  "\"rejected_gate\": %d",
                  config_.drift.q_xy, config_.drift.q_psi, config_.drift.q_turn, config_.believed,
                  static_cast<unsigned long long>(config_.draw),
                  config_.backend.sequential ? "true" : "false",
                  config_.backend.loops ? "true" : "false",
                  config_.backend.registration.covariance_scale, frames_.size(), error_, yaw_error_,
                  error_sum_ / n, rmseFinal(), s.sequential_added, s.loops_tried, s.loops_added,
                  countFalseLoops(backend_, frames_), s.rejected_registration, s.rejected_gate);
    std::string out = buf;
    std::snprintf(buf, sizeof(buf), ", \"bias_scale\": %.6f, \"bias_psi\": %.8f, \"first_draw\": %llu",
                  config_.drift.bias_scale, config_.drift.bias_psi,
                  static_cast<unsigned long long>(config_.first_draw));
    out += buf;
    out += ",\n     \"eps\": " + listJson(config_.eps, "%.3f");
    out += ", \"usable_auc\": " + listJson(usableAuc(time_range), "%.6f");
    out += ", \"usable_end\": " + listJson(lasts(usable_), "%.6f");
    out += ", \"placed_auc\": " + listJson(placedAuc(time_range), "%.6f");
    out += ", \"placed_end\": " + listJson(lasts(placed_), "%.6f");
    out += ",\n     \"curve\": {\"time\": " + listJson(times_, "%.2f") + ", \"usable\": " + curvesJson(usable_) +
           ", \"placed\": " + curvesJson(placed_) + "}";
    if (!replays_.empty()) {
        out += ",\n     \"replays\": [";
        for (std::size_t i = 0; i < replays_.size(); ++i) {
            const Replay& r = replays_[i];
            const auto aucs = [&](const std::vector<std::vector<double>>& curves) {
                std::vector<double> all;
                for (const std::vector<double>& u : curves) {
                    all.push_back(pathAverage(r.times, u, time_range, 0.0));
                }
                return all;
            };
            std::snprintf(buf, sizeof(buf),
                          "%s\n      {\"draw\": %llu, \"final_error\": %.5f, \"rmse_final\": %.5f, "
                          "\"trajectory_error\": %.5f, \"completion\": %.5f, \"precision\": %.5f, "
                          "\"loops_added\": %d, \"false_loops\": %d",
                          i > 0 ? "," : "", static_cast<unsigned long long>(r.draw), r.final_error,
                          r.rmse_final, r.trajectory_error, r.map.completion, r.map.precision, r.loops_added,
                          r.false_loops);
            out += buf;
            out += ", \"usable_auc\": " + listJson(aucs(r.usable), "%.6f") +
                   ", \"usable_end\": " + listJson(lasts(r.usable), "%.6f") +
                   ", \"placed_auc\": " + listJson(aucs(r.placed), "%.6f") +
                   ", \"placed_end\": " + listJson(lasts(r.placed), "%.6f") +
                   ", \"curve\": " + curvesJson(r.usable) +  // at the times of "curve"
                   ", \"placed\": " + curvesJson(r.placed) + "}";
        }
        out += "]";
    }
    return out + "}";
}

}  // namespace helix_sim
