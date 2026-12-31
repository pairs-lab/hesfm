/**
 * @file helix_registration.cpp
 * @brief Planar registration of depth frames through surfels.
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/helix_registration.h"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace hesfm {

namespace {

struct Moments {
    int count = 0;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    Eigen::Matrix3d outer = Eigen::Matrix3d::Zero();  ///< lower triangle

    void add(const Eigen::Vector3d& p) {
        ++count;
        sum += p;
        outer.selfadjointView<Eigen::Lower>().rankUpdate(p);
    }
    void add(const Moments& o) {
        count += o.count;
        sum += o.sum;
        outer += o.outer;
    }
};

uint64_t packKey(int x, int y, int z) {
    constexpr int kOffset = 1 << 20;
    return (static_cast<uint64_t>(x + kOffset) << 42) | (static_cast<uint64_t>(y + kOffset) << 21) |
           static_cast<uint64_t>(z + kOffset);
}

struct Cell {
    int x = 0;
    int y = 0;
    int z = 0;
    Moments moments;
};

}  // namespace

void helixExtractSurfels(const std::vector<Eigen::Vector3d>& points, const Eigen::Vector3d& sensor,
                         const HelixSurfelConfig& config, HelixSurfelList& out) {
    out.clear();
    if (!(config.voxel > 0.0)) {
        return;
    }
    const double inverse = 1.0 / config.voxel;
    std::unordered_map<uint64_t, int> lookup;
    lookup.reserve(points.size() / 4 + 16);
    std::vector<Cell> cells;
    for (const Eigen::Vector3d& p : points) {
        if (!p.allFinite() || (p - sensor).squaredNorm() > config.max_range * config.max_range) {
            continue;
        }
        const int x = static_cast<int>(std::floor(p.x() * inverse));
        const int y = static_cast<int>(std::floor(p.y() * inverse));
        const int z = static_cast<int>(std::floor(p.z() * inverse));
        const auto inserted = lookup.emplace(packKey(x, y, z), static_cast<int>(cells.size()));
        if (inserted.second) {
            Cell c;
            c.x = x;
            c.y = y;
            c.z = z;
            cells.push_back(c);
        }
        cells[static_cast<std::size_t>(inserted.first->second)].moments.add(p - sensor);
    }
    struct Keyed {
        uint64_t key;
        HelixSurfel surfel;
    };
    std::vector<Keyed> kept;
    kept.reserve(cells.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen;
    for (const Cell& c : cells) {
        if (c.moments.count < config.min_points) {
            continue;
        }
        Moments block;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto it = lookup.find(packKey(c.x + dx, c.y + dy, c.z + dz));
                    if (it != lookup.end()) {
                        block.add(cells[static_cast<std::size_t>(it->second)].moments);
                    }
                }
            }
        }
        if (block.count < config.min_support) {
            continue;
        }
        const double n = static_cast<double>(block.count);
        const Eigen::Vector3d mean = block.sum / n;
        Eigen::Matrix3d covariance = block.outer.selfadjointView<Eigen::Lower>();
        covariance = covariance / n - mean * mean.transpose();
        eigen.computeDirect(covariance);
        const double trace = std::max(covariance.trace(), 1e-12);
        if (eigen.info() != Eigen::Success ||
            std::max(eigen.eigenvalues()(0), 0.0) > config.max_planarity * trace) {
            continue;
        }
        const double count = static_cast<double>(c.moments.count);
        const Eigen::Vector3d relative = c.moments.sum / count;  // from the sensor
        Eigen::Vector3d normal = eigen.eigenvectors().col(0).normalized();
        if (normal.dot(relative) > 0.0) {
            normal = -normal;
        }
        const double range = relative.norm();
        const double noise = config.sigma_base + config.sigma_quadratic * range * range;
        HelixSurfel s;
        s.position = (relative + sensor).cast<float>();
        s.normal = normal.cast<float>();
        s.sigma = static_cast<float>(
            std::sqrt(noise * noise / count + config.sigma_floor * config.sigma_floor));
        // Error of the smallest eigenvector towards the horizontal tangent
        // (first-order perturbation of the covariance of n points).
        const double flat = std::hypot(normal.x(), normal.y());
        if (flat > 1e-6) {
            const Eigen::Vector3d tangent(-normal.y() / flat, normal.x() / flat, 0.0);
            const double least = std::max(eigen.eigenvalues()(0), 0.0);
            double variance = 0.0;
            for (int i = 1; i < 3; ++i) {
                const double along = tangent.dot(eigen.eigenvectors().col(i));
                const double gap = std::max(eigen.eigenvalues()(i) - least, 1e-12);
                variance += along * along * least * eigen.eigenvalues()(i) / (n * gap * gap);
            }
            s.turn = static_cast<float>(std::min(std::sqrt(variance), 1.0));
        }
        kept.push_back({packKey(c.x, c.y, c.z), s});
    }
    std::sort(kept.begin(), kept.end(),
              [](const Keyed& a, const Keyed& b) { return a.key < b.key; });
    out.reserve(kept.size());
    for (const Keyed& k : kept) {
        out.push_back(k.surfel);
    }
}

void helixTransformSurfels(const HelixSurfelList& in, const HelixPlanarPose& t,
                           HelixSurfelList& out) {
    const float c = static_cast<float>(std::cos(t.yaw));
    const float s = static_cast<float>(std::sin(t.yaw));
    const float tx = static_cast<float>(t.x);
    const float ty = static_cast<float>(t.y);
    out.resize(in.size());
    for (std::size_t i = 0; i < in.size(); ++i) {
        const Eigen::Vector3f& p = in[i].position;
        const Eigen::Vector3f& n = in[i].normal;
        out[i].position = Eigen::Vector3f(c * p.x() - s * p.y() + tx, s * p.x() + c * p.y() + ty, p.z());
        out[i].normal = Eigen::Vector3f(c * n.x() - s * n.y(), s * n.x() + c * n.y(), n.z());
        out[i].sigma = in[i].sigma;
        out[i].turn = in[i].turn;
        out[i].view = in[i].view;
    }
}

void HelixSurfelIndex::build(const HelixSurfelList& surfels, double cell) {
    surfels_.clear();
    start_.clear();
    nx_ = ny_ = nz_ = 0;
    cell_ = cell;
    if (surfels.empty() || !(cell > 0.0)) {
        return;
    }
    Eigen::Vector3f lo = surfels.front().position;
    Eigen::Vector3f hi = lo;
    for (const HelixSurfel& s : surfels) {
        lo = lo.cwiseMin(s.position);
        hi = hi.cwiseMax(s.position);
    }
    origin_ = lo;
    const float inverse = static_cast<float>(1.0 / cell);
    nx_ = static_cast<int>((hi.x() - lo.x()) * inverse) + 1;
    ny_ = static_cast<int>((hi.y() - lo.y()) * inverse) + 1;
    nz_ = static_cast<int>((hi.z() - lo.z()) * inverse) + 1;
    std::vector<int32_t> cell_of(surfels.size());
    start_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_) *
                          static_cast<std::size_t>(nz_) + 1, 0);
    for (std::size_t i = 0; i < surfels.size(); ++i) {
        const Eigen::Vector3f d = (surfels[i].position - lo) * inverse;
        const int x = std::min(static_cast<int>(d.x()), nx_ - 1);
        const int y = std::min(static_cast<int>(d.y()), ny_ - 1);
        const int z = std::min(static_cast<int>(d.z()), nz_ - 1);
        cell_of[i] = (x * ny_ + y) * nz_ + z;
        ++start_[static_cast<std::size_t>(cell_of[i]) + 1];
    }
    for (std::size_t c = 1; c < start_.size(); ++c) {
        start_[c] += start_[c - 1];
    }
    std::vector<int32_t> next(start_.begin(), start_.end() - 1);
    surfels_.resize(surfels.size());
    for (std::size_t i = 0; i < surfels.size(); ++i) {
        surfels_[static_cast<std::size_t>(next[static_cast<std::size_t>(cell_of[i])]++)] = surfels[i];
    }
}

const HelixSurfel* HelixSurfelIndex::nearest(const Eigen::Vector3f& point,
                                             const Eigen::Vector3f& normal, float radius,
                                             float max_dz, float min_cos) const {
    if (surfels_.empty()) {
        return nullptr;
    }
    const float inverse = static_cast<float>(1.0 / cell_);
    const Eigen::Vector3f d = point - origin_;
    const int x0 = std::max(static_cast<int>(std::floor((d.x() - radius) * inverse)), 0);
    const int x1 = std::min(static_cast<int>(std::floor((d.x() + radius) * inverse)), nx_ - 1);
    const int y0 = std::max(static_cast<int>(std::floor((d.y() - radius) * inverse)), 0);
    const int y1 = std::min(static_cast<int>(std::floor((d.y() + radius) * inverse)), ny_ - 1);
    const int z0 = std::max(static_cast<int>(std::floor((d.z() - max_dz) * inverse)), 0);
    const int z1 = std::min(static_cast<int>(std::floor((d.z() + max_dz) * inverse)), nz_ - 1);
    if (z0 > z1) {
        return nullptr;
    }
    const HelixSurfel* best = nullptr;
    float best_sq = radius * radius;
    for (int x = x0; x <= x1; ++x) {
        for (int y = y0; y <= y1; ++y) {
            const std::size_t row = static_cast<std::size_t>((x * ny_ + y) * nz_);
            const int32_t begin = start_[row + static_cast<std::size_t>(z0)];
            const int32_t end = start_[row + static_cast<std::size_t>(z1) + 1];
            for (int32_t i = begin; i < end; ++i) {
                const HelixSurfel& s = surfels_[static_cast<std::size_t>(i)];
                const float dz = s.position.z() - point.z();
                if (std::fabs(dz) > max_dz) {
                    continue;
                }
                const float dx = s.position.x() - point.x();
                const float dy = s.position.y() - point.y();
                const float sq = dx * dx + dy * dy + dz * dz;
                if (sq < best_sq && s.normal.dot(normal) >= min_cos) {
                    best_sq = sq;
                    best = &s;
                }
            }
        }
    }
    return best;
}

namespace {

constexpr int kColumns = 120;                      ///< 3 degrees of azimuth
constexpr int kRows = 60;                          ///< 3 degrees of elevation
constexpr float kCellAngle = 0.05235987755982988F;

/// Column and row of a direction, as real numbers.
void directionCell(const Eigen::Vector3f& d, float range, float& column, float& row) {
    column = (std::atan2(d.y(), d.x()) + 3.14159265358979F) / kCellAngle;
    row = (std::asin(std::min(std::max(d.z() / range, -1.0F), 1.0F)) + 1.57079632679490F) / kCellAngle;
}

}  // namespace

void HelixFreeView::build(const HelixSurfelList& surfels, const Eigen::Vector3f& sensor) {
    sensor_ = sensor;
    range_.clear();
    farthest_.clear();
    if (surfels.empty()) {
        return;
    }
    std::vector<float> nearest(static_cast<std::size_t>(kColumns * kRows), 0.0F);
    for (const HelixSurfel& s : surfels) {
        const Eigen::Vector3f d = s.position - sensor;
        const float range = d.norm();
        if (range < 0.1F) {
            continue;
        }
        float column = 0.0F;
        float row = 0.0F;
        directionCell(d, range, column, row);
        // Every cell the surfel (half a voxel diagonal) reaches into.
        const float reach = std::min(0.07F / range / kCellAngle, 4.0F);
        const float flat = std::max(std::hypot(d.x(), d.y()) / range, 0.2F);
        const int r0 = std::max(static_cast<int>(std::floor(row - reach)), 0);
        const int r1 = std::min(static_cast<int>(std::floor(row + reach)), kRows - 1);
        const int c0 = static_cast<int>(std::floor(column - reach / flat));
        const int c1 = static_cast<int>(std::floor(column + reach / flat));
        for (int r = r0; r <= r1; ++r) {
            for (int c = c0; c <= c1; ++c) {
                float& v = nearest[static_cast<std::size_t>(r * kColumns + (c + kColumns) % kColumns)];
                v = v > 0.0F ? std::min(v, range) : range;
            }
        }
    }
    // A pose error of a few centimetres moves a direction by about one cell:
    // a claim of free space holds for the neighbours too.
    farthest_ = nearest;
    range_.assign(nearest.size(), 0.0F);
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kColumns; ++c) {
            const std::size_t at = static_cast<std::size_t>(r * kColumns + c);
            if (!(nearest[at] > 0.0F)) {
                continue;
            }
            float least = nearest[at];
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (r + dr < 0 || r + dr >= kRows) {
                        continue;
                    }
                    const float v = nearest[static_cast<std::size_t>((r + dr) * kColumns + (c + dc + kColumns) % kColumns)];
                    least = v > 0.0F ? std::min(least, v) : least;
                }
            }
            range_[at] = least;
        }
    }
}

HelixFreeView::Seen HelixFreeView::test(const Eigen::Vector3f& point, float margin) const {
    if (range_.empty()) {
        return Seen::Nothing;
    }
    const Eigen::Vector3f d = point - sensor_;
    const float range = d.norm();
    if (range < 0.1F) {
        return Seen::Nothing;
    }
    float column = 0.0F;
    float row = 0.0F;
    directionCell(d, range, column, row);
    const int r = std::min(std::max(static_cast<int>(row), 0), kRows - 1);
    const int c = std::min(std::max(static_cast<int>(column), 0), kColumns - 1);
    const std::size_t at = static_cast<std::size_t>(r * kColumns + c);
    if (!(range_[at] > 0.0F)) {
        return Seen::Nothing;
    }
    if (range + margin < range_[at]) {
        return Seen::Through;
    }
    return range <= farthest_[at] + margin ? Seen::Surface : Seen::Nothing;
}

Eigen::Matrix3d helixRegistrationInformation(const Eigen::Matrix3d& hessian,
                                             const HelixRegistrationConfig& config) {
    const Eigen::Matrix3d h = 0.5 * (hessian + hessian.transpose()) /
                              std::max(config.covariance_scale, 1e-9);
    // (H^-1 + F)^-1 = H - H (H + F^-1)^-1 H, valid for a singular H too.
    Eigen::Matrix3d floor_information = Eigen::Matrix3d::Zero();
    floor_information(0, 0) = 1.0 / (config.floor_xy * config.floor_xy);
    floor_information(1, 1) = floor_information(0, 0);
    floor_information(2, 2) = 1.0 / (config.floor_yaw * config.floor_yaw);
    const Eigen::Matrix3d sum = h + floor_information;
    const Eigen::Matrix3d out = h - h * sum.ldlt().solve(h);
    return 0.5 * (out + out.transpose());
}

namespace {

/// The surfels of `source` that a registration uses: only those whose normal
/// has a horizontal part carry information.
std::vector<const HelixSurfel*> usedSurfels(const HelixSurfelList& source, const HelixRegistrationConfig& config,
                                            int most) {
    std::vector<const HelixSurfel*> used;
    used.reserve(source.size());
    const float min_horizontal = static_cast<float>(config.min_horizontal_normal);
    for (const HelixSurfel& s : source) {
        if (std::hypot(s.normal.x(), s.normal.y()) >= min_horizontal) {
            used.push_back(&s);
        }
    }
    if (most > 0 && static_cast<int>(used.size()) > most) {
        std::vector<const HelixSurfel*> fewer;
        fewer.reserve(static_cast<std::size_t>(most));
        const double stride = static_cast<double>(used.size()) / most;
        for (int i = 0; i < most; ++i) {
            fewer.push_back(used[static_cast<std::size_t>(i * stride)]);
        }
        used.swap(fewer);
    }
    return used;
}

/// `h` minus the part that noise makes up, with no direction below zero.
Eigen::Matrix3d withoutNoise(const Eigen::Matrix3d& h, const Eigen::Matrix3d& noise) {
    if (noise.trace() <= 0.0) {
        return h;
    }
    // In units where a metre and a radian weigh about the same (lever arm 2 m).
    const Eigen::Vector3d unit(1.0, 1.0, 0.5);
    const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(unit.asDiagonal() * (h - noise) * unit.asDiagonal());
    const Eigen::Matrix3d v = unit.cwiseInverse().asDiagonal() * eigen.eigenvectors();
    return v * eigen.eigenvalues().cwiseMax(0.0).asDiagonal() * v.transpose();
}

/// The iteration from `start` with a correspondence radius that begins at
/// `radius`; the prior stays at `initial`.
HelixRegistration refine(const std::vector<const HelixSurfel*>& used, const HelixSurfelIndex& target,
                         const HelixPlanarPose& initial, const Eigen::Matrix3d& prior,
                         const HelixPlanarPose& start, double radius,
                         const HelixRegistrationConfig& config) {
    HelixRegistration out;
    out.pose = start;
    Eigen::Matrix3d prior_information = Eigen::Matrix3d::Zero();
    {
        Eigen::Matrix3d p = 0.5 * (prior + prior.transpose());
        p.diagonal() += Eigen::Vector3d(1e-6, 1e-6, 1e-7);
        prior_information = p.inverse();
        if (!prior_information.allFinite()) {
            prior_information.setZero();
        }
    }

    HelixPlanarPose x = start;
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d h_noise = Eigen::Matrix3d::Zero();  // the part of h that noisy normals make up
    struct ViewTerms {
        Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
        Eigen::Matrix3d h_noise = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        int pairs = 0;
    };
    std::vector<ViewTerms> views;  // the same for the pairs with each view of the target
    // One pass over the pairs at pose x: normal equations and inlier count.
    auto accumulate = [&](double r, Eigen::Vector3d& g, int& inliers, double& sum_sq) {
        h.setZero();
        h_noise.setZero();
        g.setZero();
        inliers = 0;
        sum_sq = 0.0;
        views.clear();
        const double c = std::cos(x.yaw);
        const double s = std::sin(x.yaw);
        const float cf = static_cast<float>(c);
        const float sf = static_cast<float>(s);
        for (const HelixSurfel* surfel : used) {
            const Eigen::Vector3f& p = surfel->position;
            const Eigen::Vector3f& n = surfel->normal;
            const Eigen::Vector3f q(cf * p.x() - sf * p.y() + static_cast<float>(x.x),
                                    sf * p.x() + cf * p.y() + static_cast<float>(x.y), p.z());
            const Eigen::Vector3f m(cf * n.x() - sf * n.y(), sf * n.x() + cf * n.y(), n.z());
            const HelixSurfel* t = target.nearest(q, m, static_cast<float>(r),
                                                  static_cast<float>(config.max_dz),
                                                  static_cast<float>(config.min_cos));
            if (t == nullptr) {
                continue;
            }
            // The mean normal of the pair: symmetric, less noisy than one.
            const Eigen::Vector3d normal = (t->normal + m).cast<double>().normalized();
            const Eigen::Vector3d delta = (q - t->position).cast<double>();
            const double residual = normal.dot(delta);
            const double variance = static_cast<double>(surfel->sigma) * surfel->sigma +
                                    static_cast<double>(t->sigma) * t->sigma;
            // Huber weight at three standard deviations, never below 2 cm.
            const double limit = std::max(3.0 * std::sqrt(variance), 0.02);
            const double a = std::fabs(residual);
            const double weight = (a <= limit ? 1.0 : limit / a) / variance;
            const Eigen::Vector3d j(normal.x(), normal.y(),
                                    normal.x() * -(q.y() - x.y) + normal.y() * (q.x() - x.x));
            h.selfadjointView<Eigen::Lower>().rankUpdate(j, weight);
            // The mean of two normals has a quarter of the summed variances.
            const Eigen::Vector3d k(-normal.y(), normal.x(),
                                    normal.y() * (q.y() - x.y) + normal.x() * (q.x() - x.x));
            const double turn = 0.25 * weight * (static_cast<double>(surfel->turn) * surfel->turn +
                                                 static_cast<double>(t->turn) * t->turn);
            h_noise.selfadjointView<Eigen::Lower>().rankUpdate(k, turn);
            g += weight * residual * j;
            ++inliers;
            sum_sq += residual * residual;
            views.resize(std::max(views.size(), static_cast<std::size_t>(t->view) + 1));
            ViewTerms& view = views[static_cast<std::size_t>(t->view)];
            view.h += weight * j * j.transpose();
            view.h_noise += turn * k * k.transpose();
            view.g += weight * residual * j;
            ++view.pairs;
        }
        h = h.selfadjointView<Eigen::Lower>();
        h_noise = h_noise.selfadjointView<Eigen::Lower>();
    };

    Eigen::Vector3d g;
    int inliers = 0;
    double sum_sq = 0.0;
    for (int it = 0; it < config.max_iterations; ++it) {
        accumulate(radius, g, inliers, sum_sq);
        ++out.iterations;
        if (inliers < config.min_inliers) {
            out.inliers = inliers;
            return out;
        }
        const Eigen::Vector3d offset(x.x - initial.x, x.y - initial.y,
                                     helixWrapAngle(x.yaw - initial.yaw));
        // The prior only holds what the geometry leaves free.
        const Eigen::Matrix3d a = h / config.covariance_scale + prior_information;
        const Eigen::Vector3d b = g / config.covariance_scale + prior_information * offset;
        const Eigen::Vector3d step = a.ldlt().solve(-b);
        if (!step.allFinite()) {
            return out;
        }
        x.x += step.x();
        x.y += step.y();
        x.yaw = helixWrapAngle(x.yaw + step.z());
        const bool small = std::hypot(step.x(), step.y()) < config.tolerance_xy &&
                           std::fabs(step.z()) < config.tolerance_yaw;
        if (small && radius <= config.min_radius * 1.0001) {
            break;
        }
        radius = std::max(radius * config.radius_decay, config.min_radius);
    }
    accumulate(config.min_radius, g, inliers, sum_sq);
    // At x the pull of the prior balances the pull of the surfaces, and of all
    // views. One step on some surfaces alone gives their own optimum (exact for
    // linear residuals); directions they do not see at all stay.
    const auto alone = [&](const Eigen::Matrix3d& of, const Eigen::Vector3d& pull) {
        Eigen::Matrix3d a = of / config.covariance_scale;
        a.diagonal() += Eigen::Vector3d(1.0, 1.0, 8.0);
        const Eigen::Vector3d d = a.ldlt().solve(-pull / config.covariance_scale);
        return d.allFinite() ? HelixPlanarPose(x.x + d.x(), x.y + d.y(), helixWrapAngle(x.yaw + d.z())) : x;
    };
    out.measurement = config.independent ? alone(h, g) : x;
    for (const ViewTerms& v : views) {
        HelixRegistration::View view;
        view.pairs = v.pairs;
        view.measurement = alone(v.h, v.g);
        view.information = helixRegistrationInformation(withoutNoise(v.h, config.normal_noise * v.h_noise), config);
        out.views.push_back(view);
    }

    // The common part of the two views.
    int common = 0;
    {
        const float c = static_cast<float>(std::cos(x.yaw));
        const float s = static_cast<float>(std::sin(x.yaw));
        for (const HelixSurfel* surfel : used) {
            const Eigen::Vector3f& p = surfel->position;
            const Eigen::Vector3f& n = surfel->normal;
            const Eigen::Vector3f q(c * p.x() - s * p.y() + static_cast<float>(x.x),
                                    s * p.x() + c * p.y() + static_cast<float>(x.y), p.z());
            const Eigen::Vector3f m(c * n.x() - s * n.y(), s * n.x() + c * n.y(), n.z());
            common += target.nearest(q, m, static_cast<float>(config.overlap_radius),
                                     static_cast<float>(config.max_dz), 0.5F) != nullptr
                          ? 1
                          : 0;
        }
    }
    out.pose = x;
    out.inliers = inliers;
    out.common = common;
    out.inlier_ratio = common > 0 ? static_cast<double>(inliers) / common : 0.0;
    out.rms = inliers > 0 ? std::sqrt(sum_sq / inliers) : 0.0;
    out.information = helixRegistrationInformation(withoutNoise(h, config.normal_noise * h_noise), config);
    out.accepted = inliers >= config.min_inliers && out.inlier_ratio >= config.min_inlier_ratio &&
                   out.rms <= config.max_rms;
    return out;
}

/// Share of the surfels, of both sides, that would stand where the other side
/// looked through when the source is at `pose` in the target frame.
double contradiction(const std::vector<const HelixSurfel*>& source, const HelixSurfelList& target,
                     const HelixPlanarPose& pose, const HelixFreeSpace& space, double margin) {
    const float m = static_cast<float>(margin);
    int through = 0;
    int surface = 0;
    const auto count = [&](const std::vector<HelixFreeSpace::View>& views, const Eigen::Vector3f& p) {
        bool hit = false;
        for (const HelixFreeSpace::View& v : views) {
            const Eigen::Vector3d q = v.pose.inverse().apply(p.cast<double>());
            const HelixFreeView::Seen seen = v.view->test(q.cast<float>(), m);
            if (seen == HelixFreeView::Seen::Through) {
                ++through;
                return;
            }
            hit = hit || seen == HelixFreeView::Seen::Surface;
        }
        surface += hit ? 1 : 0;
    };
    for (const HelixSurfel* s : source) {
        count(space.target, pose.apply(s->position.cast<double>()).cast<float>());
    }
    if (space.source != nullptr && !source.empty()) {
        const std::vector<HelixFreeSpace::View> own{{pose, space.source}};
        const std::size_t step = std::max<std::size_t>(1, target.size() / 1500);
        for (std::size_t i = 0; i < target.size(); i += step) {
            count(own, target[i].position);
        }
    }
    return through + surface > 0 ? static_cast<double>(through) / (through + surface) : 0.0;
}

}  // namespace

HelixRegistration helixRegister(const HelixSurfelList& source, const HelixSurfelIndex& target,
                                const HelixPlanarPose& initial, const Eigen::Matrix3d& prior,
                                const HelixRegistrationConfig& config, const HelixFreeSpace* free_space) {
    HelixRegistration none;
    none.pose = initial;
    const auto check = [&](HelixRegistration r, const std::vector<const HelixSurfel*>& used) {
        if (free_space != nullptr && r.accepted) {
            r.contradiction = contradiction(used, target.surfels(), r.pose, *free_space, config.free_margin);
            r.accepted = r.contradiction <= config.max_contradiction;
        }
        return r;
    };
    const std::vector<const HelixSurfel*> used = usedSurfels(source, config, config.max_source);
    if (target.empty() || static_cast<int>(used.size()) < config.min_inliers) {
        return none;
    }
    const double sigma_x = std::sqrt(std::max(prior(0, 0), 0.0));
    const double sigma_y = std::sqrt(std::max(prior(1, 1), 0.0));
    const double sigma_yaw = std::sqrt(std::max(prior(2, 2), 0.0));
    if (std::max(sigma_x, sigma_y) <= config.search_from_xy && sigma_yaw <= config.search_from_yaw) {
        const double radius = 2.0 * std::hypot(sigma_x, sigma_y) + 4.0 * sigma_yaw;
        return check(refine(used, target, initial, prior, initial,
                            std::min(std::max(radius, config.min_radius), config.max_radius), config), used);
    }

    // ---- a grid over the prior, scored by the surfels that find a partner ----
    struct Start {
        HelixPlanarPose pose;
        int score = 0;
    };
    const std::vector<const HelixSurfel*> few = usedSurfels(source, config, 200);
    Eigen::Matrix3d spread = 0.5 * (prior + prior.transpose());
    spread.diagonal() += Eigen::Vector3d(1e-4, 1e-4, 1e-5);
    const Eigen::Matrix3d inverse = spread.inverse();
    const auto cells = [&](double sigma, double step) {
        return static_cast<int>(std::ceil(config.search_reach * sigma / step));
    };
    const int nx = cells(sigma_x, config.search_step_xy);
    const int ny = cells(sigma_y, config.search_step_xy);
    const int na = cells(sigma_yaw, config.search_step_yaw);
    const float reach = static_cast<float>(0.7 * config.search_step_xy);
    std::vector<Start> starts;
    for (int a = -na; a <= na; ++a) {
        for (int i = -nx; i <= nx; ++i) {
            for (int j = -ny; j <= ny; ++j) {
                const Eigen::Vector3d d(i * config.search_step_xy, j * config.search_step_xy,
                                        a * config.search_step_yaw);
                if ((i != 0 || j != 0 || a != 0) &&
                    d.dot(inverse * d) > config.search_reach * config.search_reach) {
                    continue;
                }
                Start start;
                start.pose = HelixPlanarPose(initial.x + d.x(), initial.y + d.y(),
                                             helixWrapAngle(initial.yaw + d.z()));
                const float c = static_cast<float>(std::cos(start.pose.yaw));
                const float s = static_cast<float>(std::sin(start.pose.yaw));
                for (const HelixSurfel* surfel : few) {
                    const Eigen::Vector3f& p = surfel->position;
                    const Eigen::Vector3f& n = surfel->normal;
                    const Eigen::Vector3f q(c * p.x() - s * p.y() + static_cast<float>(start.pose.x),
                                            s * p.x() + c * p.y() + static_cast<float>(start.pose.y), p.z());
                    const Eigen::Vector3f m(c * n.x() - s * n.y(), s * n.x() + c * n.y(), n.z());
                    start.score += target.nearest(q, m, reach, static_cast<float>(config.max_dz),
                                                  static_cast<float>(config.min_cos)) != nullptr
                                       ? 1
                                       : 0;
                }
                starts.push_back(start);
            }
        }
    }
    std::stable_sort(starts.begin(), starts.end(),
                     [](const Start& a, const Start& b) { return a.score > b.score; });

    // ---- refine the best ones that are apart ----
    std::vector<Start> chosen;
    std::vector<HelixRegistration> solutions;
    for (const Start& start : starts) {
        if (static_cast<int>(chosen.size()) >= config.search_starts) {
            break;
        }
        bool apart = true;
        for (const Start& c : chosen) {
            apart = apart && (std::max(std::fabs(c.pose.x - start.pose.x), std::fabs(c.pose.y - start.pose.y)) >
                                  1.5 * config.search_step_xy ||
                              std::fabs(helixWrapAngle(c.pose.yaw - start.pose.yaw)) > 1.5 * config.search_step_yaw);
        }
        if (!apart) {
            continue;
        }
        chosen.push_back(start);
        const HelixRegistration r =
            check(refine(used, target, initial, prior, start.pose, 2.0 * config.search_step_xy, config), used);
        if (r.accepted) {
            solutions.push_back(r);
        }
    }
    if (solutions.empty()) {
        return none;
    }
    HelixRegistration best = solutions.front();
    for (const HelixRegistration& r : solutions) {
        best = r.inliers > best.inliers ? r : best;
    }
    for (const HelixRegistration& r : solutions) {
        // Different where the best one claims to know the pose.
        const Eigen::Vector3d d(r.pose.x - best.pose.x, r.pose.y - best.pose.y,
                                helixWrapAngle(r.pose.yaw - best.pose.yaw));
        if (d.dot(best.information * d) > 25.0 && r.inliers > config.search_ambiguity * best.inliers) {
            best.accepted = false;
        }
    }
    return best;
}

}  // namespace hesfm
