/**
 * @file self_calibration.cpp
 * @brief Implementation of the calibration from the disagreement of a semantic map
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/self_calibration.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hesfm {

bool CameraModel::project(const Eigen::Vector3d& p, double& u, double& v) const {
    if (p.z() < 0.1) return false;
    const double x = p.x() / p.z(), y = p.y() / p.z(), r2 = x * x + y * y;
    for (double s = r2; s > 0.1; s *= 0.8)                                      // no ray beyond the first fold of the lens model
        if (1.0 + s * (3.0 * lens[0] + s * (5.0 * lens[1] + s * 7.0 * lens[4])) <= 0.0) return false;
    const double radial = 1.0 + r2 * (lens[0] + r2 * (lens[1] + r2 * lens[4]));
    u = fx * (x * radial + 2.0 * lens[2] * x * y + lens[3] * (r2 + 2.0 * x * x)) + cx;
    v = fy * (y * radial + lens[2] * (r2 + 2.0 * y * y) + 2.0 * lens[3] * x * y) + cy;
    return u >= 0.0 && u < width && v >= 0.0 && v < height;
}

SelfCalibration::SelfCalibration(const CameraModel& camera, const Eigen::Isometry3d& camera_from_lidar,
                                 const SelfCalibrationConfig& config)
    : camera_(camera), given_(camera_from_lidar), config_(config) {
    if (camera.width <= 0 || camera.height <= 0 || camera.fx <= 0.0 || camera.fy <= 0.0)
        throw std::invalid_argument("SelfCalibration needs a valid camera");
    if (!(config.cell > 0.0 && config.rotation_step > 0.0 && config.shift_step > 0.0))
        throw std::invalid_argument("SelfCalibration needs positive cells and steps");
}

void SelfCalibration::clear() {
    grids_.clear();
    seen_.clear();
    sampled_ = false;
    classes_ = 0;
}

Eigen::Isometry3d SelfCalibration::toTransform(const Correction& correction) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d turn = correction.head<3>() * M_PI / 180.0;
    if (turn.norm() > 1e-12) T.linear() = Eigen::AngleAxisd(turn.norm(), turn.normalized()).toRotationMatrix();
    T.translation() = correction.tail<3>();
    return T;
}

std::vector<char> SelfCalibration::hidden(const std::vector<Eigen::Vector3f>& points) const {
    std::vector<char> gone(points.size(), 0);
    if (config_.hidden_angle <= 0.0) return gone;
    // Nearest range in a grid of directions seen from the camera. Its position matters here, its rotation does not.
    const double step = config_.hidden_angle * M_PI / 180.0;
    const int cols = static_cast<int>(2.0 * M_PI / step) + 3, rows = static_cast<int>(M_PI / step) + 3;
    std::vector<float> nearest(static_cast<size_t>(rows) * cols, std::numeric_limits<float>::infinity()), range(points.size());
    std::vector<int> at(points.size(), -1);
    for (size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d q = given_ * points[i].cast<double>();
        range[i] = static_cast<float>(q.norm());
        if (!std::isfinite(range[i]) || range[i] < 1e-3f) continue;
        const int col = 1 + static_cast<int>((std::atan2(q.x(), q.z()) + M_PI) / step);
        const int row = 1 + static_cast<int>((std::asin(std::clamp(q.y() / range[i], -1.0, 1.0)) + M_PI / 2.0) / step);
        at[i] = row * cols + col;
        nearest[at[i]] = std::min(nearest[at[i]], range[i]);
    }
    for (size_t i = 0; i < points.size(); ++i) {
        float near = at[i] < 0 ? 0.0f : range[i];
        for (int row = -cols; at[i] >= 0 && row <= cols; row += cols)
            for (int col = -1; col <= 1; ++col) near = std::min(near, nearest[at[i] + row + col]);
        gone[i] = at[i] < 0 || near < 0.9f * range[i] - 0.3f;                    // also some far ground, there are enough points
    }
    return gone;
}

bool SelfCalibration::nearView(const Eigen::Vector3f& point) const {
    const Eigen::Vector3d q = given_ * point.cast<double>();
    const double wide = std::max(camera_.cx, camera_.width - camera_.cx) / camera_.fx;
    const double high = std::max(camera_.cy, camera_.height - camera_.cy) / camera_.fy;
    return q.z() > 0.1 && std::abs(q.x()) < 1.45 * wide * q.z() && std::abs(q.y()) < 1.45 * high * q.z();
}

void SelfCalibration::addFrame(const std::vector<Eigen::Vector3f>& lidar_points,
                               const std::vector<Eigen::Vector3f>& map_points, const std::vector<float>& beliefs,
                               int rows, int cols) {
    if (lidar_points.size() != map_points.size()) throw std::invalid_argument("addFrame needs each point in both frames");
    if (rows <= 0 || cols <= 0 || beliefs.empty() || beliefs.size() % (size_t(rows) * cols) != 0)
        throw std::invalid_argument("addFrame needs rows x cols x classes beliefs");
    const int classes = static_cast<int>(beliefs.size() / (size_t(rows) * cols));
    if (classes_ != 0 && classes != classes_) throw std::invalid_argument("addFrame got another number of classes");
    classes_ = classes;

    const int32_t frame = static_cast<int32_t>(grids_.size());
    Grid grid{rows, cols, std::vector<Eigen::half>(beliefs.size())};
    for (size_t i = 0; i < beliefs.size(); ++i) {                               // a pixel without a finite belief is unseen
        grid.values[i] = Eigen::half(beliefs[i]);
        if (!std::isfinite(static_cast<float>(grid.values[i])))
            grid.values[i - i % classes] = Eigen::half(std::numeric_limits<float>::quiet_NaN());
    }
    grids_.push_back(std::move(grid));

    // One random point of the frame in every cell. A cell then holds one opinion per frame.
    std::mt19937_64 random(config_.seed * 1000003ULL + static_cast<uint64_t>(frame));
    const std::vector<char> gone = hidden(lidar_points);
    const double reach = config_.cell * (1 << 20);                              // the index of a cell has 21 bits per axis
    std::vector<Seen> now;
    now.reserve(lidar_points.size());
    for (size_t i = 0; i < lidar_points.size(); ++i) {
        const double range = lidar_points[i].norm();
        if (gone[i] || !(range > config_.min_range && range < config_.max_range) || !nearView(lidar_points[i])) continue;
        if (!(map_points[i].array().abs() < reach).all()) continue;
        int64_t cell = 0;
        for (int a = 0; a < 3; ++a)
            cell = (cell << 21) | ((static_cast<int64_t>(std::floor(map_points[i][a] / config_.cell)) + (1 << 20)) & 0x1FFFFF);
        now.push_back({cell, random(), frame, lidar_points[i]});
    }
    std::sort(now.begin(), now.end(), [](const Seen& a, const Seen& b) {
        return a.cell != b.cell ? a.cell < b.cell : a.order < b.order;
    });
    now.erase(std::unique(now.begin(), now.end(), [](const Seen& a, const Seen& b) { return a.cell == b.cell; }), now.end());
    seen_.insert(seen_.end(), now.begin(), now.end());
    sampled_ = false;
}

void SelfCalibration::sample() {
    std::sort(seen_.begin(), seen_.end(), [](const Seen& a, const Seen& b) {
        return a.cell != b.cell ? a.cell < b.cell : a.frame < b.frame;
    });
    // Cells that at least two frames see, in random order. Every second one is for the check.
    struct Run { size_t first, last; uint64_t order; };
    std::vector<Run> runs;
    std::mt19937_64 random(config_.seed);
    for (size_t i = 0, j; i < seen_.size(); i = j) {
        for (j = i; j < seen_.size() && seen_[j].cell == seen_[i].cell;) ++j;
        if (j - i > 1) runs.push_back({i, j, random()});
    }
    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.order < b.order; });

    const size_t budget = static_cast<size_t>(std::max(1, config_.points_per_frame)) * grids_.size();
    for (size_t half = 0; half < 2; ++half) {
        std::vector<std::pair<size_t, uint32_t>> chosen;                        // index in seen_, cell
        uint32_t cells = 0;
        for (size_t r = half; r < runs.size() && chosen.size() < budget; r += 2, ++cells)
            for (size_t i = runs[r].first; i < runs[r].last; ++i) chosen.emplace_back(i, cells);
        // Points frame by frame, so that one image after the other is read
        std::sort(chosen.begin(), chosen.end(), [this](const auto& a, const auto& b) {
            const int32_t fa = seen_[a.first].frame, fb = seen_[b.first].frame;
            return fa != fb ? fa < fb : a.second < b.second;
        });
        Cells& out = half == 0 ? search_ : check_;
        out.point.resize(chosen.size());
        out.frame.resize(chosen.size());
        out.member.resize(chosen.size());
        out.start.assign(cells + 1, 0);
        for (size_t i = 0; i < chosen.size(); ++i) {
            out.point[i] = seen_[chosen[i].first].point;
            out.frame[i] = seen_[chosen[i].first].frame;
            ++out.start[chosen[i].second + 1];
        }
        std::partial_sum(out.start.begin(), out.start.end(), out.start.begin());
        std::vector<uint32_t> next(out.start.begin(), out.start.end() - 1);
        for (size_t i = 0; i < chosen.size(); ++i) out.member[next[chosen[i].second]++] = static_cast<uint32_t>(i);
    }
    values_.resize(std::max(search_.point.size(), check_.point.size()) * classes_);
    inside_.resize(std::max(search_.point.size(), check_.point.size()));
    sampled_ = true;
}

double SelfCalibration::share(const Cells& cells, const Correction& correction) {
    ++evaluations_;
    const Eigen::Isometry3d T = toTransform(correction) * given_;
    const long points = static_cast<long>(cells.point.size()), count_cells = static_cast<long>(cells.start.size()) - 1;
    const int K = classes_;

    #pragma omp parallel for schedule(static)
    for (long i = 0; i < points; ++i) {
        double u, v;
        inside_[i] = camera_.project(T * cells.point[i].cast<double>(), u, v);
        if (!inside_[i]) continue;
        const Grid& grid = grids_[cells.frame[i]];                              // whole numbers are pixel centers
        const int col = std::min(static_cast<int>((u + 0.5) * grid.cols / camera_.width), grid.cols - 1);
        const int row = std::min(static_cast<int>((v + 0.5) * grid.rows / camera_.height), grid.rows - 1);
        const Eigen::half* belief = &grid.values[(static_cast<size_t>(row) * grid.cols + col) * K];
        for (int k = 0; k < K; ++k) values_[i * K + k] = static_cast<float>(belief[k]);
        inside_[i] = !std::isnan(values_[i * K]);
    }

    // Variance of the beliefs around the mean of their cell, over the variance around the mean of all
    double inner = 0.0, square = 0.0, count = 0.0;
    Eigen::VectorXd sum = Eigen::VectorXd::Zero(K);
    #pragma omp parallel
    {
        double my_inner = 0.0, my_square = 0.0, my_count = 0.0;
        Eigen::VectorXd my_sum = Eigen::VectorXd::Zero(K), s(K);
        #pragma omp for schedule(static) nowait
        for (long c = 0; c < count_cells; ++c) {
            s.setZero();
            double q = 0.0;
            int n = 0;
            for (uint32_t j = cells.start[c]; j < cells.start[c + 1]; ++j) {
                const uint32_t i = cells.member[j];
                if (!inside_[i]) continue;
                const Eigen::Map<const Eigen::VectorXf> b(&values_[size_t(i) * K], K);
                s += b.cast<double>();
                q += b.squaredNorm();
                ++n;
            }
            if (n < 2) continue;
            my_inner += q - s.squaredNorm() / n;
            my_square += q;
            my_sum += s;
            my_count += n;
        }
        #pragma omp critical
        {
            inner += my_inner;
            square += my_square;
            sum += my_sum;
            count += my_count;
        }
    }
    const double total = count > 0.0 ? square - sum.squaredNorm() / count : 0.0;
    return total > 1e-12 ? inner / total : 1.0;
}

double SelfCalibration::unexplained(const Correction& correction) {
    if (!sampled_) sample();
    return share(check_, correction);
}

double SelfCalibration::cost(const Correction& correction) {
    const double value = share(search_, correction);
    if (config_.shift_scale <= 0.0) return value;
    return value * (1.0 + correction.tail<3>().squaredNorm() / (config_.shift_scale * config_.shift_scale));
}

SelfCalibration::Result SelfCalibration::run(const Correction& start) {
    Result result;
    result.frames = grids_.size();
    result.camera_from_lidar = given_;
    evaluations_ = 0;
    if (grids_.empty()) return result;
    if (!sampled_) sample();
    result.points = search_.point.size();
    result.cells = search_.start.size() - 1;
    if (search_.point.empty()) return result;

    // One axis after the other, with three step sizes
    Correction x = start;
    for (const double scale : {1.0, 0.4, 0.2}) {
        double best = cost(x);
        for (bool moved = true; moved && !stop_;) {
            moved = false;
            for (int axis = 0; axis < 6; ++axis) {
                const double step = scale * (axis < 3 ? config_.rotation_step : config_.shift_step);
                const double limit = (axis < 3 ? config_.max_rotation : config_.max_shift) + 1e-9;
                for (const double sign : {-1.0, 1.0}) {
                    bool forward = false;
                    while (!stop_) {
                        Correction next = x;
                        next[axis] += sign * step;
                        if (std::abs(next[axis]) > limit) break;
                        const double value = cost(next);
                        if (value >= best - 1e-12) break;
                        x = next;
                        best = value;
                        forward = moved = true;
                    }
                    if (forward) break;                                         // the other side is known to be worse
                }
            }
        }
    }
    if (stop_) {
        result.evaluations = evaluations_;
        return result;
    }

    // The given calibration stays unless the found one explains clearly more of the cells that the search did not use
    result.before = result.after = unexplained(Correction::Zero());
    const double found = unexplained(x);
    if (found * (1.0 + config_.min_gain) < result.before) result.after = found;
    else x.setZero();
    result.correction = x;
    result.camera_from_lidar = toTransform(x) * given_;

    // A wrong time stamp or a scene without structure leaves a flat measure. The share must rise on every axis.
    result.rise = 1e9;
    for (int axis = 0; axis < 3; ++axis) {
        for (const double sign : {-1.0, 1.0}) {
            Correction turned = x;
            turned[axis] += sign * config_.check_angle;
            result.rise = std::min(result.rise, unexplained(turned) / std::max(result.after, 1e-9) - 1.0);
        }
    }
    // A result is at a limit when one more of the finest steps would pass it. The limit 0 fixes an axis.
    const auto inside = [](double value, double step, double limit) { return limit <= 0.0 || value + 0.2 * step <= limit + 1e-9; };
    result.accepted = inside(x.head<3>().cwiseAbs().maxCoeff(), config_.rotation_step, config_.max_rotation) &&
                      inside(x.tail<3>().cwiseAbs().maxCoeff(), config_.shift_step, config_.max_shift) && result.rise >= config_.min_rise;
    result.evaluations = evaluations_;
    return result;
}

}  // namespace hesfm
