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
#include <cstring>

namespace hesfm {

namespace {

/// Natural logarithm of x >= 1, error below 1e-12. Only steps that a compiler
/// can do for several numbers at a time.
inline double logOf(double x) {
    // x = 2^e m with m in [sqrt(1/2), sqrt(2)), and log m = 2 atanh((m - 1) / (m + 1)).
    uint64_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint64_t e = (bits - 0x3fe6a09e667f3bcdULL) >> 52;
    const uint64_t rest = bits - (e << 52);
    const uint64_t shifted = e | 0x4330000000000000ULL;  // e + 2^52
    double m, power;
    std::memcpy(&m, &rest, sizeof(m));
    std::memcpy(&power, &shifted, sizeof(power));
    const double t = (m - 1.0) / (m + 1.0);
    const double s = t * t;
    const double series =
        1.0 + s * (1.0 / 3 + s * (1.0 / 5 + s * (1.0 / 7 + s * (1.0 / 9 + s * (1.0 / 11 + s * (1.0 / 13 + s / 15))))));
    return 2.0 * t * series + 0.6931471805599453 * (power - 4503599627370496.0);
}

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
constexpr double kTableSpan = 6.907755278982137;  ///< log of the last one / the first, 1000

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
    const double first = std::max(kTableLow * tolerance_, 1e-12);
    scale_ = 1.0 / (first * first);
    value_.resize(static_cast<std::size_t>(kSteps) * kSteps);
    const double step = kTableSpan / (kSteps - 1);
    for (int i = 0; i < kSteps; ++i) {
        for (int j = 0; j < kSteps; ++j) {
            const double a = kTableLow * std::exp(step * i);
            const double b = kTableLow * std::exp(step * j);
            value_[static_cast<std::size_t>(i) * kSteps + static_cast<std::size_t>(j)] =
                withinUnit(std::max(a, b), std::min(a, b));
        }
    }
}

inline double HelixToleranceTable::lookup(double xx, double xy, double yy) const {
    // The variances along the two axes, 1 at the first step of the table.
    const double mean = 0.5 * (xx + yy);
    const double apart = 0.5 * (xx - yy);
    const double half = std::sqrt(apart * apart + xy * xy);
    const double large = std::max((mean + half) * scale_, 1.0);
    const double small = std::max((mean - half) * scale_, 1.0);
    const double steps = 0.5 * (kSteps - 1) / kTableSpan;
    const double a = std::min(steps * logOf(large), kSteps - 1.000001);
    const double b = std::min(steps * logOf(small), kSteps - 1.000001);
    const int i = static_cast<int>(a);
    const int j = static_cast<int>(b);
    const double u = a - i;
    const double v = b - j;
    const double* value = value_.data();
    const int at = i * kSteps + j;
    return (1.0 - u) * ((1.0 - v) * value[at] + v * value[at + 1]) +
           u * ((1.0 - v) * value[at + kSteps] + v * value[at + kSteps + 1]);
}

double HelixToleranceTable::operator()(const Eigen::Matrix2d& covariance) const {
    return lookup(covariance(0, 0), 0.5 * (covariance(0, 1) + covariance(1, 0)), covariance(1, 1));
}

void HelixToleranceTable::within(const double* xx, const double* xy, const double* yy, double* out, int n) const {
#pragma omp simd
    for (int i = 0; i < n; ++i) {
        out[i] = lookup(xx[i], xy[i], yy[i]);
    }
}

double helixLogDeterminant(const Eigen::Matrix3d& covariance) {
    const Eigen::Matrix3d floored = covariance + Eigen::Vector3d(1e-6, 1e-6, 1e-8).asDiagonal().toDenseMatrix();
    return std::log(std::max(floored.determinant(), 1e-30));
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

int32_t HelixSurfaceGrid::placeAt(int x, int y, int band, int side) {
    const auto pack = [](int v, int bits) { return static_cast<uint64_t>(v + (1 << (bits - 1))) & ((1ULL << bits) - 1); };
    const uint64_t key = (pack(x, 24) << 34) | (pack(y, 24) << 10) | (pack(band, 8) << 2) | static_cast<uint64_t>(side);
    const auto entry = place_index_.emplace(key, static_cast<int32_t>(places_.size()));
    if (entry.second) {
        places_.emplace_back();
    }
    return entry.first->second;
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
    std::vector<uint8_t> grown_known(grown.size(), 0);
    for (int z = 0; z < dims_.z(); ++z) {
        for (int y = 0; y < dims_.y(); ++y) {
            const std::size_t from = static_cast<std::size_t>((static_cast<long>(z) * dims_.y() + y) * dims_.x());
            const long to = ((static_cast<long>(z) + low_.z() - new_low.z()) * new_dims.y() + y +
                             low_.y() - new_low.y()) * new_dims.x() + low_.x() - new_low.x();
            std::copy(grid_.begin() + static_cast<std::ptrdiff_t>(from),
                      grid_.begin() + static_cast<std::ptrdiff_t>(from) + dims_.x(),
                      grown.begin() + to);
            std::copy(known_.begin() + static_cast<std::ptrdiff_t>(from),
                      known_.begin() + static_cast<std::ptrdiff_t>(from) + dims_.x(),
                      grown_known.begin() + to);
        }
    }
    grid_.swap(grown);
    known_.swap(grown_known);
    low_ = new_low;
    dims_ = new_dims;
}

void HelixSurfaceGrid::see(const HelixPlanarPose& pose, double z, const HelixSurfelList& surfels) {
    // Finer than the rays of a predicted view: 0.17 m apart at 4 m.
    const int nh = 2 * std::max(config_.rays_h, 1);
    const int nv = 5 * std::max(config_.rays_v, 1) / 2;
    const float half_w = static_cast<float>(std::tan(0.5 * config_.fov_h));
    const float half_h = static_cast<float>(std::tan(0.5 * config_.fov_v));
    const float c = static_cast<float>(std::cos(config_.pitch_down));
    const float s = static_cast<float>(std::sin(config_.pitch_down));
    std::vector<float> ranges(static_cast<std::size_t>(nh * nv), -1.0F);
    for (const HelixSurfel& surfel : surfels) {
        const Eigen::Vector3f p = surfel.position - Eigen::Vector3f(0.0F, 0.0F, static_cast<float>(z));
        const float ahead = c * p.x() - s * p.z();
        if (ahead <= 0.05F) {
            continue;
        }
        const int h = static_cast<int>(std::floor(0.5F * (1.0F - p.y() / (ahead * half_w)) * static_cast<float>(nh)));
        const int v = static_cast<int>(std::floor(0.5F * (1.0F - (s * p.x() + c * p.z()) / (ahead * half_h)) * static_cast<float>(nv)));
        if (h >= 0 && h < nh && v >= 0 && v < nv) {
            float& r = ranges[static_cast<std::size_t>(v * nh + h)];
            r = std::max(r, p.norm());  // along a wall the far end counts
        }
    }
    const float reach = static_cast<float>(config_.range);
    const float inverse = static_cast<float>(1.0 / config_.cell);
    const float cy = static_cast<float>(std::cos(pose.yaw));
    const float sy = static_cast<float>(std::sin(pose.yaw));
    const Eigen::Vector3f eye(static_cast<float>(pose.x), static_cast<float>(pose.y), static_cast<float>(z));
    const auto cellOf = [&](const Eigen::Vector3f& p) {
        return Eigen::Vector3i((p * inverse).array().floor().cast<int>());
    };
    grow(cellOf(eye - Eigen::Vector3f::Constant(reach)), cellOf(eye + Eigen::Vector3f::Constant(reach)));
    for (int v = 0; v < nv; ++v) {
        for (int h = 0; h < nh; ++h) {
            const float y = half_w * (1.0F - 2.0F * (static_cast<float>(h) + 0.5F) / static_cast<float>(nh));
            const float up = half_h * (1.0F - 2.0F * (static_cast<float>(v) + 0.5F) / static_cast<float>(nv));
            const Eigen::Vector3f b = Eigen::Vector3f(c + s * up, y, -s + c * up).normalized();
            const Eigen::Vector3f d(cy * b.x() - sy * b.y(), sy * b.x() + cy * b.y(), b.z());
            // Between surfels an empty direction is a gap of the sampling,
            // elsewhere there is nothing within the range.
            float end = ranges[static_cast<std::size_t>(v * nh + h)];
            if (end < 0.0F) {
                for (int dv = std::max(v - 1, 0); dv <= std::min(v + 1, nv - 1); ++dv) {
                    for (int dh = std::max(h - 1, 0); dh <= std::min(h + 1, nh - 1); ++dh) {
                        end = std::max(end, ranges[static_cast<std::size_t>(dv * nh + dh)]);
                    }
                }
                end = end < 0.0F ? reach : end;
            }
            for (float r = 0.0F; r <= end; r += 0.5F * static_cast<float>(config_.cell)) {
                const Eigen::Vector3i at = cellOf(eye + r * d);
                uint8_t& cell = known_[static_cast<std::size_t>(locate(at.x(), at.y(), at.z()))];
                cell = std::max<uint8_t>(cell, 1);
            }
        }
    }
    // The surfaces themselves. What lies flat ends a ray as a wall does, but no
    // view is registered with it.
    for (const HelixSurfel& surfel : surfels) {
        const Eigen::Vector3f& n = surfel.normal;
        const Eigen::Vector3f& p = surfel.position;
        const Eigen::Vector3i at = cellOf(Eigen::Vector3f(static_cast<float>(pose.x) + cy * p.x() - sy * p.y(),
                                                          static_cast<float>(pose.y) + sy * p.x() + cy * p.y(), p.z()));
        if (const long i = locate(at.x(), at.y(), at.z()); i >= 0) {
            const bool flat = std::hypot(n.x(), n.y()) < static_cast<float>(config_.min_horizontal_normal);
            uint8_t& cell = known_[static_cast<std::size_t>(i)];
            cell = std::max<uint8_t>(cell, flat ? 2 : 1);
        }
    }
}

int HelixSurfaceGrid::addKeyframe(const HelixPlanarPose& pose, double z, double path_length,
                                  const HelixSurfelList& surfels) {
    const int index = size();
    keyframes_.emplace_back();
    keyframes_.back().pose = pose;
    keyframes_.back().path = path_length;
    HelixSurfelList moved;
    helixTransformSurfels(surfels, pose, moved);
    clear_.clear();
    see(pose, z, surfels);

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
            other.square -= less * p.squaredNorm();
        }
        added += seen.empty() ? 1 : 0;
        seen.push_back(index);
        keyframes_.back().weight += 1.0 / (m + 1.0);
        keyframes_.back().moment += p / (m + 1.0);
        keyframes_.back().square += p.squaredNorm() / (m + 1.0);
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
    const auto placeOf = [&](double v) { return static_cast<int>(std::floor(v / config_.place)); };
    std::vector<std::array<int, 4>> shown;
    for (const HelixSurfel* s : vertical) {
        const int side = quadrantOf(s->normal.x(), s->normal.y());
        shown.push_back({{placeOf(s->position.x()), placeOf(s->position.y()),
                          static_cast<int>(std::floor(s->position.z())), side}});
        const Eigen::Vector3i cell_index(static_cast<int>(std::floor(s->position.x() * inverse)),
                                         static_cast<int>(std::floor(s->position.y() * inverse)),
                                         static_cast<int>(std::floor(s->position.z() * inverse)));
        const long at = locate(cell_index.x(), cell_index.y(), cell_index.z());
        int32_t& slot = grid_[static_cast<std::size_t>(at)][static_cast<std::size_t>(side)];
        if (slot < 0) {
            slot = static_cast<int32_t>(cells_.size());
            cells_.emplace_back();
            const Eigen::Vector3d middle = (cell_index.cast<double>().array() + 0.5) * config_.cell;
            cells_.back().place = placeAt(placeOf(middle.x()), placeOf(middle.y()),
                                          static_cast<int>(std::floor(middle.z())), side);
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
    std::sort(shown.begin(), shown.end());
    shown.erase(std::unique(shown.begin(), shown.end()), shown.end());
    for (const std::array<int, 4>& s : shown) {
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                std::vector<int>& by = places_[static_cast<std::size_t>(placeAt(s[0] + dx, s[1] + dy, s[2], s[3]))];
                if (by.empty() || by.back() != index) {
                    by.push_back(index);
                }
            }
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

Eigen::Matrix3d HelixSurfaceGrid::placement(int index) const {
    const Keyframe& k = keyframes_[static_cast<std::size_t>(index)];
    Eigen::Matrix3d a;
    a << k.weight, 0.0, -k.moment.y(), 0.0, k.weight, k.moment.x(), -k.moment.y(), k.moment.x(), k.square;
    return a;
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

void HelixSurfaceGrid::prepareViews() {
    // Chessboard distance to the next cell that is not free, 0 at the border:
    // one sweep forwards and one backwards over the neighbours done before.
    constexpr uint8_t kMost = 32;
    std::vector<uint8_t> away(grid_.size(), 0);
    for (const int d : {-1, 1}) {
        const auto order = [&](int i, int size) { return d < 0 ? i : size - 1 - i; };
        for (int k = 1; k + 1 < dims_.z(); ++k) {
            for (int j = 1; j + 1 < dims_.y(); ++j) {
                const std::size_t row = static_cast<std::size_t>(
                    (static_cast<long>(order(k, dims_.z())) * dims_.y() + order(j, dims_.y())) * dims_.x());
                uint8_t* line = away.data() + row;
                const std::ptrdiff_t y = static_cast<std::ptrdiff_t>(d) * dims_.x();
                const std::ptrdiff_t z = y * dims_.y();
                for (int i = 1; i + 1 < dims_.x(); ++i) {
                    uint8_t* here = line + order(i, dims_.x());
                    if (d < 0) {
                        const std::size_t cell = static_cast<std::size_t>(here - away.data());
                        const std::array<int32_t, 4>& g = grid_[cell];
                        *here = known_[cell] == 1 && std::max(std::max(g[0], g[1]), std::max(g[2], g[3])) < 0 ? kMost : 0;
                    }
                    if (*here == 0) {
                        continue;
                    }
                    uint8_t least = std::min<uint8_t>(here[d], static_cast<uint8_t>(*here - 1));
                    for (const std::ptrdiff_t side : {y, z - dims_.x(), z, z + dims_.x()}) {
                        least = std::min(least, std::min(here[side], std::min(here[side - 1], here[side + 1])));
                    }
                    *here = static_cast<uint8_t>(least + 1);
                }
            }
        }
    }
    for (uint8_t& cells : away) {
        cells = cells > 0 ? static_cast<uint8_t>(cells - 1) : 0;
    }
    clear_.swap(away);
}

void HelixSurfaceGrid::predictView(const HelixPlanarPose& pose, double z, double max_path,
                                   double min_overlap, HelixPredictedView& out) const {
    out.pose = pose;
    out.ends.clear();
    out.unknown = 0;
    out.total = 0.0;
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
        long last = -2;
        int height = 0, unseen = 0;
        bool flat = false;
        for (int k = 2; k <= steps; ++k) {
            const float r = step * static_cast<float>(k);
            const int up = static_cast<int>(std::floor((static_cast<float>(z) + r * d.z()) * inverse));
            const long at = locate(static_cast<int>(std::floor((static_cast<float>(pose.x) + r * d.x()) * inverse)),
                                   static_cast<int>(std::floor((static_cast<float>(pose.y) + r * d.y()) * inverse)), up);
            if (at == last && at >= 0) {
                continue;
            }
            if (flat && up != height) {
                break;  // through a floor or a table
            }
            const int known = at < 0 ? 0 : known_[static_cast<std::size_t>(at)];
            last = at;
            height = up;
            flat = known == 2;
            unseen = known == 0 ? unseen + 1 : 0;
            if (known == 0) {
                if (unseen == 2) {  // one alone is a gap between the rays of a frame
                    ++out.unknown;
                    break;
                }
                continue;
            }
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
            if (!clear_.empty() && clear_[static_cast<std::size_t>(at)] > 1) {
                k += 2 * clear_[static_cast<std::size_t>(at)] - 2;  // the next ones are free as well
            }
        }
    }
    if (out.ends.size() < rays_.size() / 20) {
        return;
    }
    out.count.assign(static_cast<std::size_t>(size()), 0);
    out.touched.clear();
    // Many rays end at one place.
    out.places.resize(places_.size(), 0);
    out.places_touched.clear();
    for (const int32_t c : out.ends) {
        const int32_t place = cells_[static_cast<std::size_t>(c)].place;
        if (out.places[static_cast<std::size_t>(place)]++ == 0) {
            out.places_touched.push_back(place);
        }
    }
    for (const int place : out.places_touched) {
        const int rays = out.places[static_cast<std::size_t>(place)];
        out.places[static_cast<std::size_t>(place)] = 0;
        for (const int k : places_[static_cast<std::size_t>(place)]) {
            if (k > newest) {
                break;
            }
            int& count = out.count[static_cast<std::size_t>(k)];
            if (count == 0) {
                out.touched.push_back(k);
            }
            count += rays;
        }
    }
    out.total = static_cast<double>(out.ends.size()) + out.unknown;
    for (const int k : out.touched) {
        const double share = out.count[static_cast<std::size_t>(k)] / out.total;
        if (share >= min_overlap) {
            out.overlaps.push_back({k, share});
        }
    }
    std::sort(out.overlaps.begin(), out.overlaps.end(),
              [](const HelixPredictedView::Overlap& a, const HelixPredictedView::Overlap& b) {
                  return a.share != b.share ? a.share > b.share : a.keyframe < b.keyframe;
              });
}

Eigen::Matrix3d HelixSurfaceGrid::normalMatrix(const HelixPredictedView& view, int keyframe, int first,
                                               int last) const {
    Eigen::Matrix3d h = Eigen::Matrix3d::Zero();
    const HelixPlanarPose& from = keyframes_[static_cast<std::size_t>(keyframe)].pose;
    const double c = std::cos(from.yaw);
    const double s = std::sin(from.yaw);
    for (const int32_t e : view.ends) {
        const Cell& cell = cells_[static_cast<std::size_t>(e)];
        const auto by = std::lower_bound(cell.seen.begin(), cell.seen.end(), first);
        if (by == cell.seen.end() || *by > last) {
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

double helixLoopChance(double overlap) { return 1.0 / (1.0 + std::exp(0.1 - 2.8 * (overlap - 0.5))); }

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

namespace {

/// Motion of a pose when the whole map is displaced, its inverse for sign = -1.
Eigen::Matrix3d liftOf(const HelixPlanarPose& pose, double sign) {
    Eigen::Matrix3d l = Eigen::Matrix3d::Identity();
    l(0, 2) = -sign * pose.y;
    l(1, 2) = sign * pose.x;
    return l;
}

}  // namespace

bool HelixAccuracyModel::fitOf(const std::vector<Eigen::Matrix3d>& placement,
                               Eigen::Matrix<double, 3, Eigen::Dynamic>& fit) const {
    const int n = size();
    Eigen::Matrix3d all = Eigen::Matrix3d::Zero();
    for (const Eigen::Matrix3d& a : placement) {
        all += a;
    }
    const double held = all(0, 0);
    if (static_cast<int>(placement.size()) != n || held < 1e-9) {
        return false;
    }
    // At least a spread of 0.1 m, so that a single spot does not turn the map.
    all(2, 2) = std::max(all(2, 2), all.block<2, 1>(0, 2).squaredNorm() / held + 0.01 * held);
    // A displacement g of the whole map moves pose k by L_k g. Pose errors e
    // displace the surface of keyframe k by the rigid motion L_k^-1 e_k, and
    // the fit to all of them is g = all^-1 sum_k placement_k L_k^-1 e_k.
    const Eigen::Matrix3d inverse = all.inverse();
    fit.resize(3, 3 * n);
    for (int k = 0; k < n; ++k) {
        fit.middleCols<3>(3 * k) = inverse * placement[static_cast<std::size_t>(k)] * liftOf(pose(k), -1.0);
    }
    return true;
}

std::vector<Eigen::Matrix3d> HelixAccuracyModel::placed(const std::vector<Eigen::Matrix3d>& placement) const {
    std::vector<Eigen::Matrix3d> out;
    Eigen::Matrix<double, 3, Eigen::Dynamic> fit;
    const bool fits = fitOf(placement, fit);
    Eigen::Matrix<double, 3, Eigen::Dynamic> g(3, 3 * size());
    Eigen::Matrix3d of = Eigen::Matrix3d::Zero();
    if (fits) {
        g.noalias() = fit * covariance_;
        of = g * fit.transpose();
    }
    for (int k = 0; k < size(); ++k) {
        out.push_back(marginal(k));
        if (fits) {
            const Eigen::Matrix3d l = liftOf(pose(k), 1.0);
            const Eigen::Matrix3d mixed = l * g.middleCols<3>(3 * k);
            out.back() += l * of * l.transpose() - mixed - mixed.transpose();
        }
    }
    return out;
}

void HelixAccuracyModel::place(const std::vector<Eigen::Matrix3d>& placement) {
    const int n = size();
    Eigen::Matrix<double, 3, Eigen::Dynamic> fit;
    if (!fitOf(placement, fit)) {
        return;
    }
    Eigen::Matrix<double, Eigen::Dynamic, 3> lift(3 * n, 3);
    for (int k = 0; k < n; ++k) {
        lift.middleRows<3>(3 * k) = liftOf(pose(k), 1.0);
    }
    // S <- (I - lift fit) S (I - lift fit)^T, as two rank-3 changes.
    Eigen::Matrix<double, 3, Eigen::Dynamic> g = fit * covariance_;
    const Eigen::Matrix3d of = g * fit.transpose();
    g -= 0.5 * of * lift.transpose();
    covariance_.noalias() -= lift * g;
    covariance_.noalias() -= g.transpose() * lift.transpose();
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
    out.changes.clear();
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
            for (const Prediction::Change& c : out.changes) {
                b.noalias() -= c.b * (c.m * c.b.middleRows<3>(i).transpose() * ji.transpose());
            }
            const Eigen::Matrix3d head_i = cross.middleCols<3>(i);
            b.noalias() += cross.transpose() * jf.transpose();
            const Eigen::Matrix3d bh = head_i * ji.transpose() + head * jf.transpose();
            const Eigen::Matrix3d p = ji * b.middleRows<3>(i) + jf * bh;
            if (!passes(p)) {
                continue;
            }
            ++out.loops;
            // (P + L^-1)^-1 for an information L that may be singular.
            Eigen::Matrix3d m =
                (Eigen::Matrix3d::Identity() + loop.information * p).partialPivLu().solve(loop.information);
            m = 0.5 * (m + m.transpose()).eval();
            cross.noalias() -= (bh * m) * b.transpose();
            head -= bh * m * bh.transpose();
            out.changes.push_back({static_cast<int>(next), std::move(b), m});
        }
        out.frames.push_back(head);
    }
    out.head = head;
    for (int k = 0; k < n; ++k) {
        Eigen::Matrix3d s = marginal(k);
        for (const Prediction::Change& c : out.changes) {
            const Eigen::Matrix3d b = c.b.middleRows<3>(3 * k);
            s.noalias() -= b * c.m * b.transpose();
        }
        out.marginals[static_cast<std::size_t>(k)] = s;
    }
}

// =============================================================================
// Accuracy further ahead
// =============================================================================

namespace {

/// Displacement of the position `at` + `arm` by a rigid displacement about `at`.
Eigen::Matrix3d leverOf(const Eigen::Vector2d& arm) {
    Eigen::Matrix3d j = Eigen::Matrix3d::Identity();
    j(0, 2) = -arm.y();
    j(1, 2) = arm.x();
    return j;
}

Eigen::Matrix2d displacement(const Eigen::Matrix3d& covariance, const Eigen::Vector2d& arm) {
    return helixPointCovariance(HelixPlanarPose(), covariance, arm);
}

Eigen::Matrix3d turned(double yaw, const Eigen::Matrix3d& covariance) {
    Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
    turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(yaw).toRotationMatrix();
    return turn * covariance * turn.transpose();
}

/// The part of a symmetric matrix with positive eigenvalues.
Eigen::Matrix3d positivePart(const Eigen::Matrix3d& m) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> parts(0.5 * (m + m.transpose()));
    return parts.eigenvectors() * parts.eigenvalues().cwiseMax(0.0).asDiagonal() * parts.eigenvectors().transpose();
}

/// Covariance after an information was added to it, for a covariance that may be singular.
Eigen::Matrix3d informed(const Eigen::Matrix3d& covariance, const Eigen::Matrix3d& information) {
    const Eigen::Matrix3d out =
        (Eigen::Matrix3d::Identity() + covariance * information).partialPivLu().solve(covariance);
    return 0.5 * (out + out.transpose());
}

/// G such that a measurement which makes `before` as certain as `after`, where
/// that is more certain, takes C G C^T off a pose with the covariance C to it.
Eigen::Matrix3d gainOf(const Eigen::Matrix3d& before, const Eigen::Matrix3d& after) {
    const Eigen::LLT<Eigen::Matrix3d> root(before + 1e-12 * Eigen::Matrix3d::Identity());
    const Eigen::Matrix3d inverse = root.matrixL().solve(Eigen::Matrix3d::Identity());
    const Eigen::Matrix3d part = Eigen::Matrix3d::Identity() - inverse * after * inverse.transpose();
    return inverse.transpose() * positivePart(part) * inverse;
}

}  // namespace

Eigen::Matrix3d HelixLookAhead::Later::after(const Eigen::Matrix3d& covariance) const {
    const Eigen::DiagonalMatrix<double, 3> keep(keep_xy, keep_xy, keep_yaw);
    Eigen::Matrix3d out = keep * covariance * keep;
    out.diagonal() += Eigen::Vector3d(add_xy, add_xy, add_yaw);
    return out;
}

void HelixLookAhead::build(const Mission& mission, double period, double step, int entries) {
    constexpr std::size_t kSamples = 6;
    constexpr int kViews = 6;  // of every sample, for one entry of `kept`
    samples_.clear();
    closings_.clear();
    step_ = step;
    later_.assign(static_cast<std::size_t>(std::max(entries, 0)), Later());
    const int last = static_cast<int>(mission.poses.size()) - 1;
    if (last < 1 || entries < 1) {
        return;
    }
    // Every entry at first, later about every fifth of the time.
    for (int i = 0; i < entries; i = std::min(std::max(i + 1, static_cast<int>(1.2 * (i + 1))),
                                              std::max(entries - 1, i + 1))) {
        Closing closing;
        closing.entry = i;
        const int views = std::min(i + 1, kViews);
        for (int k = 0; k < views; ++k) {
            closing.views.push_back((2 * k + 1) * (i + 1) / (2 * views));
        }
        closings_.push_back(closing);
    }
    for (Later& l : later_) {
        l.keep_xy = l.keep_yaw = 0.0;
    }

    /// A run repeats the mission from keyframe `first` on, at another place.
    struct Run {
        int first = 0;
        HelixPlanarPose moved;      // the mission's map in the frame of now
        Eigen::Matrix3d inverse;    // of the covariance of its first pose
    };
    const std::size_t samples = std::min(kSamples, static_cast<std::size_t>(last));
    for (std::size_t c = 0; c < samples; ++c) {
        const int start = static_cast<int>(static_cast<std::size_t>(last) * c / samples);
        std::vector<Run> runs;
        // Error of a keyframe as a displacement about the place of now.
        const auto carried = [&](const Run& run, int k) -> Eigen::Matrix3d {
            const HelixPlanarPose p = run.moved.compose(mission.poses[static_cast<std::size_t>(k)]);
            Eigen::Matrix3d turn = Eigen::Matrix3d::Identity();
            turn.topLeftCorner<2, 2>() = Eigen::Rotation2Dd(run.moved.yaw).toRotationMatrix();
            return leverOf(Eigen::Vector2d(-p.x, -p.y)) * turn;
        };
        // The whole map may also be off by a tenth of a millimetre. This changes
        // no relative accuracy and keeps a pose that is known exactly in order.
        const Eigen::Matrix3d whole = Eigen::Vector3d(1e-8, 1e-8, 1e-10).asDiagonal();
        const auto joint = [&](const Run& run, int a, int b) -> Eigen::Matrix3d {
            return carried(run, a) * mission.covariance(a, b) * carried(run, b).transpose() + whole;
        };
        const auto begin = [&](int keyframe, const HelixPlanarPose& at) {
            Run run;
            run.first = keyframe;
            run.moved = at.compose(mission.poses[static_cast<std::size_t>(keyframe)].inverse());
            run.inverse = joint(run, keyframe, keyframe).inverse();
            runs.push_back(run);
        };
        const auto stopAt = [&](int k) {
            const Run& run = runs.back();
            const HelixPlanarPose p = run.moved.compose(mission.poses[static_cast<std::size_t>(k)]);
            Stop stop;
            stop.run = static_cast<int>(runs.size()) - 1;
            stop.keyframe = k;
            stop.at = Eigen::Vector2d(p.x, p.y);
            const Eigen::Matrix3d cross = joint(run, k, run.first);
            stop.keep = cross * run.inverse;
            const Eigen::Matrix3d add = joint(run, k, k) - stop.keep * cross.transpose();
            stop.add = 0.5 * (add + add.transpose());
            return stop;
        };
        /// Covariance of the noise of two stops of the same run.
        const auto noise = [&](const Stop& a, const Stop& b) -> Eigen::Matrix3d {
            const Run& run = runs[static_cast<std::size_t>(a.run)];
            return joint(run, a.keyframe, b.keyframe) - a.keep * joint(run, b.keyframe, run.first).transpose();
        };
        Sample sample;
        begin(start, HelixPlanarPose());
        // The covariance of the first pose of every run, and of a stop after it.
        std::vector<Eigen::Matrix3d> starts{joint(runs.front(), start, start)};
        const auto known = [&](const Stop& stop) -> Eigen::Matrix3d {
            return stop.keep * starts[static_cast<std::size_t>(stop.run)] * stop.keep.transpose() + stop.add;
        };

        int at = start;
        long done = 0;
        double surface = 0.0;
        Eigen::Vector2d centre = Eigen::Vector2d::Zero();
        const auto fly = [&](double until) {
            for (; done < std::lround(until / period); ++done) {
                if (at == last) {
                    sample.runs.push_back(stopAt(last));
                    starts.push_back(known(sample.runs.back()));
                    begin(0, runs.back().moved.compose(mission.poses[static_cast<std::size_t>(last)]));
                    at = 0;
                }
                ++at;
                const std::size_t k = static_cast<std::size_t>(at);
                surface += mission.surface[k];
                const Eigen::Vector3d seen = runs.back().moved.apply(Eigen::Vector3d(mission.centres[k].x(), mission.centres[k].y(), 0.0));
                centre = seen.head<2>();
            }
        };
        std::size_t next = 0;
        for (int i = 0; i < entries; ++i) {
            surface = 0.0;
            fly((i + 0.5) * step);
            View view;
            view.stop = stopAt(at);
            view.centre = centre;
            fly((i + 1.0) * step);
            view.surface = surface;
            sample.views.push_back(view);
            const Stop end = stopAt(at);
            if (next < closings_.size() && closings_[next].entry == i) {
                sample.ends.push_back(end);
                ++next;
            }
            // The same relation without the start, about the place of the later pose.
            Eigen::Matrix3d keep = end.keep;
            for (int r = end.run - 1; r >= 0; --r) {
                keep = keep * sample.runs[static_cast<std::size_t>(r)].keep;
            }
            const Eigen::Matrix3d there = leverOf(end.at);
            const Eigen::Matrix3d back = leverOf(-end.at);
            const Eigen::Matrix3d part = there * keep * back;
            const Eigen::Matrix3d before = there * starts.front() * there.transpose();
            const Eigen::Matrix3d after = there * known(end) * there.transpose();
            Later& later = later_[static_cast<std::size_t>(i)];
            const double share = 1.0 / static_cast<double>(samples);
            const double keep_xy = std::min(std::max(0.5 * (part(0, 0) + part(1, 1)), 0.0), 1.0);
            const double keep_yaw = std::min(std::max(part(2, 2), 0.0), 1.0);
            later.keep_xy += share * keep_xy;
            later.keep_yaw += share * keep_yaw;
            later.add_xy += share * 0.5 * (after(0, 0) + after(1, 1) - keep_xy * keep_xy * (before(0, 0) + before(1, 1)));
            later.add_yaw += share * (after(2, 2) - keep_yaw * keep_yaw * before(2, 2));
        }
        for (std::size_t x = 0; x < closings_.size(); ++x) {
            const Stop& end = sample.ends[x];
            for (const int i : closings_[x].views) {
                const Stop& stop = sample.views[static_cast<std::size_t>(i)].stop;
                sample.shared.push_back(noise(stop, stop.run == end.run ? end : sample.runs[static_cast<std::size_t>(stop.run)]));
            }
        }
        samples_.push_back(std::move(sample));
    }
    for (Later& l : later_) {
        l.add_xy = std::max(l.add_xy, 0.0);
        l.add_yaw = std::max(l.add_yaw, 0.0);
    }
}

HelixLookAhead::Later HelixLookAhead::later(double time) const {
    if (later_.empty()) {
        return Later();
    }
    const double at = std::min(std::max(time, 0.0) / step_, static_cast<double>(later_.size()));
    const std::size_t i = std::min(static_cast<std::size_t>(at), later_.size() - 1);
    const double w = at - static_cast<double>(i);
    const Later from = i > 0 ? later_[i - 1] : Later();
    const Later& to = later_[i];
    Later out;
    out.keep_xy = (1.0 - w) * from.keep_xy + w * to.keep_xy;
    out.keep_yaw = (1.0 - w) * from.keep_yaw + w * to.keep_yaw;
    out.add_xy = (1.0 - w) * from.add_xy + w * to.add_xy;
    out.add_yaw = (1.0 - w) * from.add_yaw + w * to.add_yaw;
    return out;
}

std::vector<Eigen::Matrix3d> HelixLookAhead::starts(const Sample& sample, const Eigen::Matrix3d& now) const {
    std::vector<Eigen::Matrix3d> from{now};
    for (const Stop& r : sample.runs) {
        from.push_back(r.keep * from.back() * r.keep.transpose() + r.add);
    }
    return from;
}

namespace {
constexpr double kSurface = 1e-3;  // a view without new surface still counts a little
}  // namespace

std::vector<double> HelixLookAhead::sure(double yaw, const Eigen::Matrix3d& now,
                                         const HelixToleranceTable& table) const {
    std::vector<double> out(later_.size(), 0.0), sum(later_.size(), 0.0);
    for (const Sample& sample : samples_) {
        const std::vector<Eigen::Matrix3d> from = starts(sample, turned(-yaw, now));
        for (std::size_t i = 0; i < out.size(); ++i) {
            const View& v = sample.views[i];
            out[i] += (v.surface + kSurface) * table(displacement(v.stop.after(from), v.centre));
            sum[i] += v.surface + kSurface;
        }
    }
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] /= sum[i];
    }
    return out;
}

std::vector<double> HelixLookAhead::kept(double yaw, const Eigen::Matrix3d& now, const Eigen::Matrix3d& closed,
                                         const HelixToleranceTable& table) const {
    const Eigen::Matrix3d end = turned(-yaw, closed);
    const std::size_t entries = later_.size();
    std::vector<double> sum(closings_.size(), 0.0);
    std::vector<double> total(closings_.size(), 0.0);
    std::vector<double> alone(entries);
    std::vector<Eigen::Matrix3d> covariances(entries);
    for (const Sample& sample : samples_) {
        const std::vector<Eigen::Matrix3d> from = starts(sample, turned(-yaw, now));
        for (std::size_t i = 0; i < entries; ++i) {
            covariances[i] = sample.views[i].stop.after(from);
            alone[i] = table(displacement(covariances[i], sample.views[i].centre));
        }
        std::size_t next = 0;
        for (std::size_t x = 0; x < closings_.size(); ++x) {
            const Stop& at = sample.ends[x];
            const Eigen::Matrix3d back = leverOf(-at.at);
            const Eigen::Matrix3d gain = gainOf(at.after(from), back * end * back.transpose());
            for (const int i : closings_[x].views) {
                const View& v = sample.views[static_cast<std::size_t>(i)];
                Eigen::Matrix3d cross = v.stop.keep * from[static_cast<std::size_t>(v.stop.run)];
                if (v.stop.run == at.run) {
                    cross = cross * at.keep.transpose() + sample.shared[next++];
                } else {
                    cross = cross * sample.runs[static_cast<std::size_t>(v.stop.run)].keep.transpose() + sample.shared[next++];
                    for (int r = v.stop.run + 1; r < at.run; ++r) {
                        cross = cross * sample.runs[static_cast<std::size_t>(r)].keep.transpose();
                    }
                    cross = cross * at.keep.transpose();
                }
                const double both = table(displacement(covariances[static_cast<std::size_t>(i)] - cross * gain * cross.transpose(), v.centre));
                sum[x] += (v.surface + kSurface) * std::max(both, alone[static_cast<std::size_t>(i)]);
                total[x] += v.surface + kSurface;
            }
        }
    }
    std::vector<double> out(entries, 0.0);
    std::size_t before = 0;
    for (std::size_t x = 0; x < closings_.size(); ++x) {
        const std::size_t at = static_cast<std::size_t>(closings_[x].entry);
        out[at] = sum[x] / total[x];
        for (std::size_t i = before + 1; i < at; ++i) {
            out[i] = out[before] + (out[at] - out[before]) * static_cast<double>(i - before) / static_cast<double>(at - before);
        }
        before = at;
    }
    return out;
}

Eigen::Matrix3d helixMeasured(const Eigen::Matrix3d& known, const Eigen::Matrix3d& before,
                              const Eigen::Matrix3d& after) {
    const Eigen::Matrix3d floor = Eigen::Vector3d(1e-12, 1e-12, 1e-14).asDiagonal();
    return informed(known, positivePart((after + floor).inverse() - (before + floor).inverse()));
}

Eigen::Matrix2d helixPointCovariance(const HelixPlanarPose& pose, const Eigen::Matrix3d& covariance,
                                     const Eigen::Vector2d& point) {
    Eigen::Matrix<double, 2, 3> j;
    j << 1.0, 0.0, -(point.y() - pose.y), 0.0, 1.0, point.x() - pose.x;
    return j * covariance * j.transpose();
}

}  // namespace hesfm
