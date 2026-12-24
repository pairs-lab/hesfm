/**
 * @file helix_usable_map.cpp
 * @brief Usable map: surface that is seen AND placed within a tolerance.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_usable_map.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace hesfm {

namespace {

/// Standard deviations of a planar covariance, larger one first.
void principalDeviations(const Eigen::Matrix2d& c, double& large, double& small) {
    const double mean = 0.5 * (c(0, 0) + c(1, 1));
    const double half = std::hypot(0.5 * (c(0, 0) - c(1, 1)), 0.5 * (c(0, 1) + c(1, 0)));
    large = std::sqrt(std::max(mean + half, 0.0));
    small = std::sqrt(std::max(mean - half, 0.0));
}

/// Pr(|e| <= 1) for independent zero-mean normals with these deviations.
double withinUnit(double large, double small) {
    // x = large u; for every x the other coordinate stays below sqrt(1 - x^2).
    constexpr double kReach = 6.0;
    if (large * kReach <= 1.0) {
        return 1.0;
    }
    // 16-point Gauss-Legendre on [0, min(1 / large, reach)], twice for the
    // symmetric half.
    static const double kNode[8] = {0.0950125098376374, 0.2816035507792589, 0.4580167776572274,
                                    0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
                                    0.9445750230732326, 0.9894009349916499};
    static const double kWeight[8] = {0.1894506104550685, 0.1826034150449236, 0.1691565193950025,
                                      0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
                                      0.0622535239386479, 0.0271524594117541};
    const double top = std::min(1.0 / large, kReach);
    const double inverse = small > 0.0 ? 1.0 / (std::sqrt(2.0) * small) : 0.0;
    double sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        for (const double sign : {-1.0, 1.0}) {
            const double u = 0.5 * top * (1.0 + sign * kNode[i]);
            const double rest = std::sqrt(std::max(0.0, 1.0 - large * large * u * u));
            const double other = small > 0.0 ? std::erf(rest * inverse) : 1.0;
            sum += kWeight[i] * std::exp(-0.5 * u * u) * other;
        }
    }
    return std::min(1.0, sum * 0.5 * top * 2.0 / std::sqrt(2.0 * M_PI));
}

constexpr double kTableLow = 0.05;   ///< deviation / tolerance at the first step
constexpr double kTableHigh = 50.0;  ///< and at the last one

int quadrantOf(float nx, float ny) {
    if (std::fabs(nx) >= std::fabs(ny)) {
        return nx >= 0.0F ? 0 : 1;
    }
    return ny >= 0.0F ? 2 : 3;
}

uint64_t unitKey(const Eigen::Vector3f& p, double inverse, int side) {
    const auto pack = [&](float v) {
        return static_cast<uint64_t>(static_cast<int64_t>(std::floor(v * inverse)) + (1 << 19)) &
               0xfffffU;
    };
    return (pack(p.x()) << 42) | (pack(p.y()) << 22) | (pack(p.z()) << 2) |
           static_cast<uint64_t>(side);
}

}  // namespace

// =============================================================================
// Tolerance
// =============================================================================

double helixWithinTolerance(const Eigen::Matrix2d& covariance, double tolerance) {
    if (!(tolerance > 0.0)) {
        return 0.0;
    }
    double large = 0.0;
    double small = 0.0;
    principalDeviations(covariance, large, small);
    return withinUnit(large / tolerance, small / tolerance);
}

HelixToleranceTable::HelixToleranceTable(double tolerance) : tolerance_(tolerance) {
    value_.resize(static_cast<std::size_t>(kSteps) * kSteps);
    const double step = std::log(kTableHigh / kTableLow) / (kSteps - 1);
    for (int i = 0; i < kSteps; ++i) {
        for (int j = 0; j < kSteps; ++j) {
            const double a = kTableLow * std::exp(step * i);
            const double b = kTableLow * std::exp(step * j);
            value_[static_cast<std::size_t>(i) * kSteps + static_cast<std::size_t>(j)] =
                withinUnit(std::max(a, b), std::min(a, b));
        }
    }
}

double HelixToleranceTable::operator()(const Eigen::Matrix2d& covariance) const {
    double large = 0.0;
    double small = 0.0;
    principalDeviations(covariance, large, small);
    const double scale = (kSteps - 1) / std::log(kTableHigh / kTableLow);
    const auto position = [&](double deviation) {
        const double at = scale * std::log(std::max(deviation / tolerance_, 1e-9) / kTableLow);
        return std::min(std::max(at, 0.0), kSteps - 1.000001);
    };
    const double a = position(large);
    const double b = position(small);
    const int i = static_cast<int>(a);
    const int j = static_cast<int>(b);
    const double u = a - i;
    const double v = b - j;
    const double* row = &value_[static_cast<std::size_t>(i) * kSteps + static_cast<std::size_t>(j)];
    return (1.0 - u) * ((1.0 - v) * row[0] + v * row[1]) +
           u * ((1.0 - v) * row[kSteps] + v * row[kSteps + 1]);
}

// =============================================================================
// Surfaces
// =============================================================================

HelixSurfaceGrid::HelixSurfaceGrid(const HelixSurfaceGridConfig& config) : config_(config) {
    // The rays of a pinhole camera, evenly spaced on the image, body frame.
    const int nh = std::max(config_.rays_h, 1);
    const int nv = std::max(config_.rays_v, 1);
    const double half_w = std::tan(0.5 * config_.fov_h);
    const double half_h = std::tan(0.5 * config_.fov_v);
    const double c = std::cos(config_.pitch_down);
    const double s = std::sin(config_.pitch_down);
    for (int v = 0; v < nv; ++v) {
        for (int h = 0; h < nh; ++h) {
            const double y = half_w * (1.0 - 2.0 * (h + 0.5) / nh);
            const double z = half_h * (1.0 - 2.0 * (v + 0.5) / nv);
            const Eigen::Vector3d d = Eigen::Vector3d(1.0, y, z).normalized();
            rays_.emplace_back(static_cast<float>(c * d.x() + s * d.z()), static_cast<float>(d.y()),
                               static_cast<float>(-s * d.x() + c * d.z()));
        }
    }
}

long HelixSurfaceGrid::locate(int x, int y, int z) const {
    x -= low_.x();
    y -= low_.y();
    z -= low_.z();
    if (x < 0 || y < 0 || z < 0 || x >= dims_.x() || y >= dims_.y() || z >= dims_.z()) {
        return -1;
    }
    return (static_cast<long>(z) * dims_.y() + y) * dims_.x() + x;
}

void HelixSurfaceGrid::grow(const Eigen::Vector3i& low, const Eigen::Vector3i& high) {
    Eigen::Vector3i new_low = low;
    Eigen::Vector3i new_high = high;
    if (!grid_.empty()) {
        new_low = new_low.cwiseMin(low_);
        new_high = new_high.cwiseMax(low_ + dims_ - Eigen::Vector3i::Ones());
        if (new_low == low_ && new_high == low_ + dims_ - Eigen::Vector3i::Ones()) {
            return;
        }
    }
    // Room to spare: a grid that grows by one cell at a time is copied often.
    const int spare = static_cast<int>(std::ceil(5.0 / config_.cell));
    for (int a = 0; a < 2; ++a) {
        new_low(a) -= (grid_.empty() || new_low(a) < low_(a)) ? spare : 0;
        new_high(a) += (grid_.empty() || new_high(a) >= low_(a) + dims_(a)) ? spare : 0;
    }
    const Eigen::Vector3i new_dims = new_high - new_low + Eigen::Vector3i::Ones();
    std::vector<std::array<int32_t, 4>> grown(
        static_cast<std::size_t>(new_dims.x()) * static_cast<std::size_t>(new_dims.y()) *
            static_cast<std::size_t>(new_dims.z()),
        std::array<int32_t, 4>{{-1, -1, -1, -1}});
    for (int z = 0; z < dims_.z(); ++z) {
        for (int y = 0; y < dims_.y(); ++y) {
            const std::size_t from = static_cast<std::size_t>((static_cast<long>(z) * dims_.y() + y) * dims_.x());
            const long to = ((static_cast<long>(z) + low_.z() - new_low.z()) * new_dims.y() + y +
                             low_.y() - new_low.y()) * new_dims.x() + low_.x() - new_low.x();
            std::copy(grid_.begin() + static_cast<std::ptrdiff_t>(from),
                      grid_.begin() + static_cast<std::ptrdiff_t>(from) + dims_.x(),
                      grown.begin() + to);
        }
    }
    grid_.swap(grown);
    low_ = new_low;
    dims_ = new_dims;
}

int HelixSurfaceGrid::addKeyframe(const HelixPlanarPose& pose, double path_length,
                                  const HelixSurfelList& surfels) {
    const int index = size();
    keyframes_.emplace_back();
    keyframes_.back().pose = pose;
    keyframes_.back().path = path_length;
    HelixSurfelList moved;
    helixTransformSurfels(surfels, pose, moved);

    // ---- units: who holds which surface ----
    int added = 0;
    const double inverse_unit = 1.0 / config_.unit;
    for (const HelixSurfel& s : moved) {
        const int side = std::fabs(s.normal.z()) > 0.7071F ? 0 : quadrantOf(s.normal.x(), s.normal.y());
        std::vector<int>& seen = units_[unitKey(s.position, inverse_unit, side)];
        if (!seen.empty() && seen.back() == index) {
            continue;
        }
        const Eigen::Vector2d p = s.position.head<2>().cast<double>();
        const double m = static_cast<double>(seen.size());
        for (int k : seen) {
            // From 1/m to 1/(m+1) of this unit.
            const double less = 1.0 / m - 1.0 / (m + 1.0);
            Keyframe& other = keyframes_[static_cast<std::size_t>(k)];
            other.weight -= less;
            other.moment -= less * p;
        }
        added += seen.empty() ? 1 : 0;
        seen.push_back(index);
        keyframes_.back().weight += 1.0 / (m + 1.0);
        keyframes_.back().moment += p / (m + 1.0);
    }

    // ---- view grid: vertical surfaces only ----
    std::vector<const HelixSurfel*> vertical;
    Eigen::Vector3i low = Eigen::Vector3i::Constant(1 << 28);
    Eigen::Vector3i high = Eigen::Vector3i::Constant(-(1 << 28));
    const float inverse = static_cast<float>(1.0 / config_.cell);
    for (const HelixSurfel& s : moved) {
        if (std::hypot(s.normal.x(), s.normal.y()) <
            static_cast<float>(config_.min_horizontal_normal)) {
            continue;
        }
        vertical.push_back(&s);
        for (int a = 0; a < 3; ++a) {
            const int v = static_cast<int>(std::floor(s.position(a) * inverse));
            low(a) = std::min(low(a), v);
            high(a) = std::max(high(a), v);
        }
    }
    keyframes_.back().vertical = static_cast<int>(vertical.size());
    if (vertical.empty()) {
        return added;
    }
    grow(low, high);
    for (const HelixSurfel* s : vertical) {
        const long at = locate(static_cast<int>(std::floor(s->position.x() * inverse)),
                               static_cast<int>(std::floor(s->position.y() * inverse)),
                               static_cast<int>(std::floor(s->position.z() * inverse)));
        int32_t& slot = grid_[static_cast<std::size_t>(at)]
                             [static_cast<std::size_t>(quadrantOf(s->normal.x(), s->normal.y()))];
        if (slot < 0) {
            slot = static_cast<int32_t>(cells_.size());
            cells_.emplace_back();
        }
        Cell& cell = cells_[static_cast<std::size_t>(slot)];
        cell.normal += s->normal;
        cell.position += s->position;
        cell.precision += 1.0F / (s->sigma * s->sigma);
        ++cell.count;
        if (cell.seen.empty() || cell.seen.back() != index) {
            cell.seen.push_back(index);
        }
    }
    return added;
}

Eigen::Vector2d HelixSurfaceGrid::centre(int index) const {
    const Keyframe& k = keyframes_[static_cast<std::size_t>(index)];
    if (k.weight < 1e-9) {
        return Eigen::Vector2d(k.pose.x, k.pose.y);
    }
    return k.moment / k.weight;
}

double HelixSurfaceGrid::meanVerticalSurfels() const {
    double sum = 0.0;
    int n = 0;
    for (const Keyframe& k : keyframes_) {
        sum += k.vertical;
        n += k.vertical > 0 ? 1 : 0;
    }
    return n > 0 ? sum / n : 0.0;
}

void HelixSurfaceGrid::predictView(const HelixPlanarPose& pose, double z, double max_path,
                                   double min_overlap, HelixPredictedView& out) const {
    out.pose = pose;
    out.ends.clear();
    out.overlaps.clear();
    // Path lengths only grow: the keyframes 0 .. newest are old enough.
    int newest = -1;
    while (newest + 1 < size() && keyframes_[static_cast<std::size_t>(newest + 1)].path <= max_path) {
        ++newest;
    }
    if (grid_.empty() || newest < 0) {
        return;
    }
    const float cy = static_cast<float>(std::cos(pose.yaw));
    const float sy = static_cast<float>(std::sin(pose.yaw));
    const float inverse = static_cast<float>(1.0 / config_.cell);
    const float step = static_cast<float>(0.5 * config_.cell);
    const int steps = static_cast<int>(config_.range / step);
    for (const Eigen::Vector3f& ray : rays_) {
        const Eigen::Vector3f d(cy * ray.x() - sy * ray.y(), sy * ray.x() + cy * ray.y(), ray.z());
        long last = -1;
        for (int k = 2; k <= steps; ++k) {
            const float r = step * static_cast<float>(k);
            const long at = locate(
                static_cast<int>(std::floor((static_cast<float>(pose.x) + r * d.x()) * inverse)),
                static_cast<int>(std::floor((static_cast<float>(pose.y) + r * d.y()) * inverse)),
                static_cast<int>(std::floor((static_cast<float>(z) + r * d.z()) * inverse)));
            if (at < 0 || at == last) {
                continue;
            }
            last = at;
            int32_t end = -1;
            bool any = false;
            float best = -0.1F;  // the surface must face the camera
            for (const int32_t c : grid_[static_cast<std::size_t>(at)]) {
                if (c < 0) {
                    continue;
                }
                any = true;
                const Cell& cell = cells_[static_cast<std::size_t>(c)];
                const float facing = cell.normal.dot(d) / static_cast<float>(cell.count);
                if (facing < best) {
                    best = facing;
                    end = c;
                }
            }
            if (any) {
                if (end >= 0) {
                    out.ends.push_back(end);
                }
                break;  // a surface, seen from the front or from behind
            }
        }
    }
    if (out.ends.size() < rays_.size() / 20) {
        return;
    }
    count_.assign(static_cast<std::size_t>(size()), 0);
    touched_.clear();
    for (const int32_t c : out.ends) {
        for (const int k : cells_[static_cast<std::size_t>(c)].seen) {
            if (k > newest) {
                break;
            }
            if (count_[static_cast<std::size_t>(k)]++ == 0) {
                touched_.push_back(k);
            }
        }
    }
    const double total = static_cast<double>(out.ends.size());
    for (const int k : touched_) {
        const double share = count_[static_cast<std::size_t>(k)] / total;
        if (share >= min_overlap) {
            out.overlaps.push_back({k, share});
        }
    }
    std::sort(out.overlaps.begin(), out.overlaps.end(),
              [](const HelixPredictedView::Overlap& a, const HelixPredictedView::Overlap& b) {
                  return a.share != b.share ? a.share > b.share : a.keyframe < b.keyframe;
              });
}

Eigen::Matrix3d HelixSurfaceGrid::normalMatrix(const HelixPredictedView& view, int keyframe) const {
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    const HelixPlanarPose& from = keyframes_[static_cast<std::size_t>(keyframe)].pose;
    const double c = std::cos(from.yaw);
    const double s = std::sin(from.yaw);
    for (const int32_t e : view.ends) {
        const Cell& cell = cells_[static_cast<std::size_t>(e)];
        if (!std::binary_search(cell.seen.begin(), cell.seen.end(), keyframe)) {
            continue;
        }
        const Eigen::Vector3d n = cell.normal.cast<double>().normalized();
        const Eigen::Vector3d p = cell.position.cast<double>() / cell.count;
        const Eigen::Vector3d a(c * n.x() + s * n.y(), -s * n.x() + c * n.y(),
                                -n.x() * (p.y() - view.pose.y) + n.y() * (p.x() - view.pose.x));
        // Two surfels meet, each with the noise of the cell.
        h += 0.5 * static_cast<double>(cell.precision) / cell.count * a * a.transpose();
    }
    return h;
}

// =============================================================================
// Accuracy along a motion
// =============================================================================

bool HelixAccuracyModel::update(const HelixPoseGraph& graph,
                                const std::vector<HelixPlanarPose>* poses) {
    poses_ = poses != nullptr ? *poses : graph.poses();
    if (static_cast<int>(poses_.size()) != graph.size() || !graph.covariance(covariance_)) {
        poses_.clear();
        return false;
    }
    return !poses_.empty();
}

void HelixAccuracyModel::set(const std::vector<HelixPlanarPose>& poses,
                             const Eigen::MatrixXd& covariance) {
    poses_ = poses;
    covariance_ = covariance;
}

Eigen::Matrix2d HelixAccuracyModel::relativePointCovariance(int from, int to,
                                                            const Eigen::Vector2d& point) const {
    const auto lever = [&](const HelixPlanarPose& p) {
        Eigen::Matrix<double, 2, 3> g;
        g << 1.0, 0.0, -(point.y() - p.y), 0.0, 1.0, point.x() - p.x;
        return g;
    };
    const Eigen::Matrix<double, 2, 3> gi = lever(pose(from));
    const Eigen::Matrix<double, 2, 3> gj = lever(pose(to));
    const Eigen::Matrix3d cross = covariance_.block<3, 3>(3 * to, 3 * from);
    const Eigen::Matrix2d mixed = gj * cross * gi.transpose();
    const Eigen::Matrix2d world = gj * marginal(to) * gj.transpose() +
                                  gi * marginal(from) * gi.transpose() - mixed - mixed.transpose();
    const Eigen::Rotation2Dd turn(-pose(from).yaw);
    return turn.toRotationMatrix() * world * turn.toRotationMatrix().transpose();
}

Eigen::Matrix3d HelixAccuracyModel::relativeCovariance(int from, int to) const {
    Eigen::Matrix3d jf, jt;
    helixFactorError(pose(from), pose(to), HelixPlanarPose(), &jf, &jt);
    const Eigen::Matrix3d mixed = jf * covariance_.block<3, 3>(3 * from, 3 * to) * jt.transpose();
    return jf * marginal(from) * jf.transpose() + jt * marginal(to) * jt.transpose() + mixed +
           mixed.transpose();
}

void HelixAccuracyModel::predict(const std::vector<HelixPlanarPose>& frames,
                                 const std::vector<Eigen::Matrix3d>& odometry,
                                 const std::vector<HelixPredictedLoop>& loops,
                                 Prediction& out) const {
    const int n = size();
    out.marginals.resize(static_cast<std::size_t>(n));
    out.frames.clear();
    out.loops = 0;
    if (n == 0) {
        return;
    }
    // The head (the frame being taken) against all keyframes: `cross` is
    // 3 x 3n, `head` its own covariance. Every loop l is a rank-3 change
    // S <- S - B_l M_l B_l^T of the joint covariance, kept in that form.
    Eigen::Matrix<double, 3, Eigen::Dynamic> cross = covariance_.middleRows(3 * (n - 1), 3);
    Eigen::Matrix3d head = marginal(n - 1);
    HelixPlanarPose at = poses_.back();
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, 3>> change;
    std::vector<Eigen::Matrix3d> middle;
    std::size_t next = 0;
    for (std::size_t f = 0; f < frames.size(); ++f) {
        // ---- the step ----
        const HelixPlanarPose& to = frames[f];
        Eigen::Matrix3d step = Eigen::Matrix3d::Identity();
        step(0, 2) = -(to.y - at.y);
        step(1, 2) = to.x - at.x;
        Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
        turn(0, 0) = turn(1, 1) = std::cos(at.yaw);
        turn(1, 0) = std::sin(at.yaw);
        turn(0, 1) = -turn(1, 0);
        cross = (step * cross).eval();
        head = step * head * step.transpose() + turn * odometry[f] * turn.transpose();
        at = to;
        // ---- its loops ----
        for (; next < loops.size() && loops[next].frame == static_cast<int>(f); ++next) {
            const HelixPredictedLoop& loop = loops[next];
            const int i = 3 * loop.keyframe;
            Eigen::Matrix3d ji, jf;
            const HelixPlanarPose& from = poses_[static_cast<std::size_t>(loop.keyframe)];
            helixFactorError(from, to, from.between(to), &ji, &jf);
            // Covariance of every keyframe with the error of the factor.
            Eigen::Matrix<double, Eigen::Dynamic, 3> b = covariance_.middleCols(i, 3) * ji.transpose();
            for (std::size_t l = 0; l < change.size(); ++l) {
                b.noalias() -= change[l] * (middle[l] * change[l].middleRows<3>(i).transpose() *
                                            ji.transpose());
            }
            const Eigen::Matrix3d head_i = cross.middleCols<3>(i);
            b.noalias() += cross.transpose() * jf.transpose();
            const Eigen::Matrix3d bh = head_i * ji.transpose() + head * jf.transpose();
            const Eigen::Matrix3d p = ji * b.middleRows<3>(i) + jf * bh;
            if (std::max(p(0, 0), p(1, 1)) > gate_xy_ * gate_xy_ || p(2, 2) > gate_yaw_ * gate_yaw_) {
                continue;
            }
            ++out.loops;
            // (P + L^-1)^-1 for an information L that may be singular.
            Eigen::Matrix3d m =
                (Eigen::Matrix3d::Identity() + loop.information * p).partialPivLu().solve(loop.information);
            m = 0.5 * (m + m.transpose()).eval();
            cross.noalias() -= (bh * m) * b.transpose();
            head -= bh * m * bh.transpose();
            change.push_back(std::move(b));
            middle.push_back(m);
        }
        out.frames.push_back(head);
    }
    out.head = head;
    for (int k = 0; k < n; ++k) {
        Eigen::Matrix3d s = marginal(k);
        for (std::size_t l = 0; l < change.size(); ++l) {
            const Eigen::Matrix3d b = change[l].middleRows<3>(3 * k);
            s.noalias() -= b * middle[l] * b.transpose();
        }
        out.marginals[static_cast<std::size_t>(k)] = s;
    }
}

Eigen::Matrix2d helixPointCovariance(const HelixPlanarPose& pose, const Eigen::Matrix3d& covariance,
                                     const Eigen::Vector2d& point) {
    Eigen::Matrix<double, 2, 3> j;
    j << 1.0, 0.0, -(point.y() - pose.y), 0.0, 1.0, point.x() - pose.x;
    return j * covariance * j.transpose();
}

}  // namespace hesfm
