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
        }
    }
    if (out.ends.size() < rays_.size() / 20) {
        return;
    }
    out.count.assign(static_cast<std::size_t>(size()), 0);
    out.touched.clear();
    for (const int32_t c : out.ends) {
        for (const int k : places_[static_cast<std::size_t>(cells_[static_cast<std::size_t>(c)].place)]) {
            if (k > newest) {
                break;
            }
            if (out.count[static_cast<std::size_t>(k)]++ == 0) {
                out.touched.push_back(k);
            }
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

void HelixPromiseCurve::note(double overlap, bool kept) {
    notes_.emplace_back(overlap - 0.5, kept);
    const Eigen::Vector2d weight = spread().cwiseAbs2().cwiseInverse();
    // Newton's method on a convex function, from the curve so far.
    for (int k = 0; k < 20; ++k) {
        Eigen::Vector2d slope = weight.cwiseProduct(at_ - mean());
        Eigen::Matrix2d bend = weight.asDiagonal();
        for (const auto& [x, y] : notes_) {
            const Eigen::Vector2d v(1.0, x);
            const double p = 1.0 / (1.0 + std::exp(-at_.dot(v)));
            slope += (p - (y ? 1.0 : 0.0)) * v;
            bend += p * (1.0 - p) * v * v.transpose();
        }
        const Eigen::Vector2d step = bend.ldlt().solve(slope);
        at_ -= step;
        if (step.cwiseAbs().maxCoeff() < 1e-9) {
            break;
        }
    }
}

double HelixPromiseCurve::operator()(double overlap) const {
    return 1.0 / (1.0 + std::exp(-at_(0) - at_(1) * (overlap - 0.5)));
}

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

void HelixAccuracyModel::place(const std::vector<Eigen::Matrix3d>& placement) {
    const int n = size();
    Eigen::Matrix3d all = Eigen::Matrix3d::Zero();
    for (const Eigen::Matrix3d& a : placement) {
        all += a;
    }
    const double held = all(0, 0);
    if (static_cast<int>(placement.size()) != n || held < 1e-9) {
        return;
    }
    // At least a spread of 0.1 m, so that a single spot does not turn the map.
    all(2, 2) = std::max(all(2, 2), all.block<2, 1>(0, 2).squaredNorm() / held + 0.01 * held);
    // A displacement g of the whole map moves pose k by L_k g. Pose errors e
    // displace the surface of keyframe k by the rigid motion L_k^-1 e_k, and
    // the fit to all of them is g = all^-1 sum_k placement_k L_k^-1 e_k.
    const Eigen::Matrix3d inverse = all.inverse();
    Eigen::Matrix<double, Eigen::Dynamic, 3> lift(3 * n, 3);
    Eigen::Matrix<double, 3, Eigen::Dynamic> fit(3, 3 * n);
    for (int k = 0; k < n; ++k) {
        Eigen::Matrix3d l = Eigen::Matrix3d::Identity();
        l(0, 2) = -pose(k).y;
        l(1, 2) = pose(k).x;
        lift.middleRows<3>(3 * k) = l;
        l(0, 2) = -l(0, 2);
        l(1, 2) = -l(1, 2);
        fit.middleCols<3>(3 * k) = inverse * placement[static_cast<std::size_t>(k)] * l;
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

}  // namespace

void HelixLookAhead::build(const std::vector<Step>& mission, double period, double step, int entries,
                           const Relative& relative) {
    constexpr std::size_t kSamples = 6;
    constexpr int kViews = 6;  // of every sample, for one entry of `kept`
    samples_.clear();
    closings_.clear();
    step_ = step;
    drift_.assign(static_cast<std::size_t>(std::max(entries, 0)), Eigen::Matrix3d::Zero());
    away_.assign(drift_.size() + 1, 0.0);
    if (mission.empty() || entries < 1) {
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

    /// The robot some steps after now. A run is a stretch of the mission that
    /// is repeated without a break.
    struct Stop {
        HelixPlanarPose at;    // frame of now
        std::size_t run = 0;
        int keyframe = 0;
        Eigen::Matrix3d odometry = Eigen::Matrix3d::Zero();  // since now, about the place of now
    };
    const std::size_t n = mission.size();
    const std::size_t samples = std::min(kSamples, n);
    for (std::size_t c = 0; c < samples; ++c) {
        Stop now;
        now.keyframe = static_cast<int>(n * c / samples);
        std::vector<Stop> starts{now}, ends;            // of the runs
        std::vector<Eigen::Matrix3d> before{now.odometry};  // D from now to the start of a run
        const auto inRun = [&](const Stop& a, const Stop& b) -> Eigen::Matrix3d {
            if (a.keyframe == b.keyframe) {
                return Eigen::Matrix3d::Zero();
            }
            const Eigen::Matrix3d back = leverOf(Eigen::Vector2d(-b.at.x, -b.at.y));
            return back * turned(a.at.yaw, relative(a.keyframe, b.keyframe)) * back.transpose();
        };
        const auto between = [&](const Stop& a, const Stop& b) -> Eigen::Matrix3d {
            if (!relative) {
                return b.odometry - a.odometry;
            }
            if (a.run == b.run) {
                return inRun(a, b);
            }
            return inRun(a, ends[a.run]) + before[b.run] - before[a.run + 1] + inRun(starts[b.run], b);
        };

        Stop at = now;
        long done = 0;
        double surface = 0.0;
        Eigen::Vector2d centre = Eigen::Vector2d::Zero();
        const auto fly = [&](double until) {
            for (; done < std::lround(until / period); ++done) {
                if (at.keyframe == static_cast<int>(n)) {
                    ends.push_back(at);
                    before.push_back(before.back() + (relative ? inRun(starts.back(), at) : Eigen::Matrix3d::Zero().eval()));
                    at.keyframe = 0;
                    ++at.run;
                    starts.push_back(at);
                }
                const Step& s = mission[static_cast<std::size_t>(at.keyframe)];
                const Eigen::Matrix3d noise = turned(at.at.yaw, s.odometry);
                at.at = at.at.compose(s.motion);
                ++at.keyframe;
                const Eigen::Matrix3d back = leverOf(Eigen::Vector2d(-at.at.x, -at.at.y));
                at.odometry += back * noise * back.transpose();
                surface += s.surface;
                centre = Eigen::Vector2d(at.at.x, at.at.y) + Eigen::Rotation2Dd(at.at.yaw) * s.centre;
            }
        };
        Sample sample;
        std::vector<Stop> middle, end;
        for (int i = 0; i < entries; ++i) {
            surface = 0.0;
            fly((i + 0.5) * step);
            View view;
            view.at = Eigen::Vector2d(at.at.x, at.at.y);
            view.centre = centre;
            middle.push_back(at);
            fly((i + 1.0) * step);
            view.surface = surface;
            sample.views.push_back(view);
            end.push_back(at);
            away_[static_cast<std::size_t>(i) + 1] += std::hypot(at.at.x, at.at.y) / static_cast<double>(samples);
        }
        ends.push_back(at);  // of the last run, never asked for
        for (int i = 0; i < entries; ++i) {
            const std::size_t k = static_cast<std::size_t>(i);
            sample.views[k].drift = between(now, middle[k]);
            const Eigen::Matrix3d there = leverOf(Eigen::Vector2d(end[k].at.x, end[k].at.y));
            drift_[k] += there * between(now, end[k]) * there.transpose() / static_cast<double>(samples);
        }
        for (const Closing& closing : closings_) {
            for (const int i : closing.views) {
                sample.rest.push_back(between(middle[static_cast<std::size_t>(i)], end[static_cast<std::size_t>(closing.entry)]));
            }
        }
        samples_.push_back(std::move(sample));
    }
}

Eigen::Matrix3d HelixLookAhead::driftAfter(double time) const {
    const double at = std::min(std::max(time, 0.0) / step_, static_cast<double>(drift_.size()));
    const std::size_t i = std::min(static_cast<std::size_t>(at), drift_.size() - 1);
    const double w = at - static_cast<double>(i);
    const Eigen::Matrix3d from = i > 0 ? drift_[i - 1] : Eigen::Matrix3d::Zero().eval();
    return (1.0 - w) * from + w * drift_[i];
}

void HelixLookAhead::shares(double yaw, const Eigen::Matrix3d& now, const Eigen::Matrix3d& closed,
                            const HelixToleranceTable& table, std::vector<double>& sure,
                            std::vector<double>& kept) const {
    constexpr double kSurface = 1e-3;  // a view without new surface still counts a little
    const Eigen::Matrix3d start = turned(-yaw, now);
    const Eigen::Matrix3d end = turned(-yaw, closed);
    // The part of `start` that a loop closure can take away.
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> parts;
    parts.computeDirect(0.5 * (start - end + (start - end).transpose()));
    const Eigen::Matrix3d open = parts.eigenvectors() * parts.eigenvalues().cwiseMax(0.0).asDiagonal() *
                                 parts.eigenvectors().transpose();
    const std::size_t entries = drift_.size();
    std::vector<double> sum(entries, 0.0);
    std::vector<double> kept_sum(closings_.size(), 0.0);
    std::vector<double> kept_total(closings_.size(), 0.0);
    std::vector<double> alone(entries);
    sure.assign(entries, 0.0);
    for (const Sample& sample : samples_) {
        for (std::size_t i = 0; i < entries; ++i) {
            const View& v = sample.views[i];
            alone[i] = table(displacement(start + v.drift, v.centre));
            sure[i] += (v.surface + kSurface) * alone[i];
            sum[i] += v.surface + kSurface;
        }
        std::size_t next = 0;
        for (std::size_t x = 0; x < closings_.size(); ++x) {
            for (const int i : closings_[x].views) {
                const View& v = sample.views[static_cast<std::size_t>(i)];
                const Eigen::Matrix3d part = open + v.drift;
                const Eigen::Matrix3d whole = part + sample.rest[next++] + 1e-12 * Eigen::Matrix3d::Identity();
                const double both = table(displacement(end, v.centre - v.at) +
                                          displacement(part - part * whole.inverse() * part, v.centre));
                kept_sum[x] += (v.surface + kSurface) * std::max(both, alone[static_cast<std::size_t>(i)]);
                kept_total[x] += v.surface + kSurface;
            }
        }
    }
    kept.assign(entries, 0.0);
    std::size_t before = 0;
    for (std::size_t x = 0; x < closings_.size(); ++x) {
        const std::size_t at = static_cast<std::size_t>(closings_[x].entry);
        kept[at] = kept_sum[x] / kept_total[x];
        for (std::size_t i = before + 1; i < at; ++i) {
            kept[i] = kept[before] + (kept[at] - kept[before]) * static_cast<double>(i - before) /
                                         static_cast<double>(at - before);
        }
        before = at;
    }
    for (std::size_t i = 0; i < entries; ++i) {
        sure[i] /= sum[i];
    }
}

Eigen::Matrix2d helixPointCovariance(const HelixPlanarPose& pose, const Eigen::Matrix3d& covariance,
                                     const Eigen::Vector2d& point) {
    Eigen::Matrix<double, 2, 3> j;
    j << 1.0, 0.0, -(point.y() - pose.y), 0.0, 1.0, point.x() - pose.x;
    return j * covariance * j.transpose();
}

}  // namespace hesfm
