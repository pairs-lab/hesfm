/**
 * @file bvh.cpp
 * @brief Median-split BVH and ray-triangle intersection (see bvh.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/bvh.h"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace helix_sim {

namespace {

constexpr int kStackSize = 128;

inline Eigen::Vector3d toDouble(const float* p) {
    return Eigen::Vector3d(static_cast<double>(p[0]), static_cast<double>(p[1]),
                           static_cast<double>(p[2]));
}

}  // namespace

// =============================================================================
// Build
// =============================================================================

void Bvh::build(const std::vector<Eigen::Vector3f>& vertices,
                const std::vector<std::array<int32_t, 3>>& faces, int max_leaf_size) {
    nodes_.clear();
    tris_.clear();
    tri_id_.clear();
    slot_of_.clear();
    max_depth_ = 0;

    const int n = static_cast<int>(faces.size());
    if (n == 0) {
        return;
    }
    max_leaf_size = std::max(1, std::min(max_leaf_size, 65535));

    std::vector<Eigen::Vector3f> centroids(n);
    for (int i = 0; i < n; ++i) {
        centroids[i] =
            (vertices[faces[i][0]] + vertices[faces[i][1]] + vertices[faces[i][2]]) / 3.0f;
    }
    tri_id_.resize(n);
    std::iota(tri_id_.begin(), tri_id_.end(), 0);
    nodes_.reserve(static_cast<std::size_t>(2 * n));
    buildNode(0, n, 0, max_leaf_size, centroids, vertices, faces);
    nodes_.shrink_to_fit();
    if (max_depth_ >= kStackSize - 2) {
        throw std::runtime_error("Bvh::build: tree too deep for the traversal stack");
    }

    tris_.resize(n);
    slot_of_.resize(n);
    for (int slot = 0; slot < n; ++slot) {
        const auto& f = faces[tri_id_[slot]];
        for (int k = 0; k < 3; ++k) {
            tris_[slot].v0[k] = vertices[f[0]][k];
            tris_[slot].v1[k] = vertices[f[1]][k];
            tris_[slot].v2[k] = vertices[f[2]][k];
        }
        slot_of_[tri_id_[slot]] = slot;
    }
}

int Bvh::buildNode(int begin, int end, int depth, int max_leaf_size,
                   const std::vector<Eigen::Vector3f>& centroids,
                   const std::vector<Eigen::Vector3f>& vertices,
                   const std::vector<std::array<int32_t, 3>>& faces) {
    max_depth_ = std::max(max_depth_, depth);

    const float big = std::numeric_limits<float>::max();
    Eigen::Vector3f lo = Eigen::Vector3f::Constant(big);
    Eigen::Vector3f hi = Eigen::Vector3f::Constant(-big);
    Eigen::Vector3f clo = lo;
    Eigen::Vector3f chi = hi;
    for (int i = begin; i < end; ++i) {
        const int id = tri_id_[i];
        for (int k = 0; k < 3; ++k) {
            lo = lo.cwiseMin(vertices[faces[id][k]]);
            hi = hi.cwiseMax(vertices[faces[id][k]]);
        }
        clo = clo.cwiseMin(centroids[id]);
        chi = chi.cwiseMax(centroids[id]);
    }

    const int index = static_cast<int>(nodes_.size());
    nodes_.emplace_back();
    for (int k = 0; k < 3; ++k) {
        // Outward padding keeps the slab test conservative.
        nodes_[index].bounds[k] = lo[k] - (1e-5f + 1e-6f * std::fabs(lo[k]));
        nodes_[index].bounds[3 + k] = hi[k] + (1e-5f + 1e-6f * std::fabs(hi[k]));
    }

    const int count = end - begin;
    if (count <= max_leaf_size) {
        nodes_[index].offset = begin;
        nodes_[index].count = static_cast<uint16_t>(count);
        nodes_[index].axis = 0;
        return index;
    }

    int axis = 0;
    (chi - clo).maxCoeff(&axis);
    const int mid = begin + count / 2;
    std::nth_element(tri_id_.begin() + begin, tri_id_.begin() + mid, tri_id_.begin() + end,
                     [&centroids, axis](int32_t a, int32_t b) {
                         const float ca = centroids[a][axis];
                         const float cb = centroids[b][axis];
                         return ca < cb || (ca == cb && a < b);
                     });

    buildNode(begin, mid, depth + 1, max_leaf_size, centroids, vertices, faces);
    const int right = buildNode(mid, end, depth + 1, max_leaf_size, centroids, vertices, faces);
    nodes_[index].offset = right;
    nodes_[index].count = 0;
    nodes_[index].axis = static_cast<uint16_t>(axis);
    return index;
}

// =============================================================================
// Intersection
// =============================================================================

bool Bvh::intersectTriangle(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                            const Eigen::Vector3d& v0, const Eigen::Vector3d& v1,
                            const Eigen::Vector3d& v2, double t_min, double t_max, double& t,
                            double& u, double& v, bool& backface) {
    const Eigen::Vector3d e1 = v1 - v0;
    const Eigen::Vector3d e2 = v2 - v0;
    const Eigen::Vector3d p = direction.cross(e2);
    const double det = e1.dot(p);
    if (det == 0.0 || !std::isfinite(det)) {
        return false;  // parallel ray or degenerate triangle
    }
    const double inv_det = 1.0 / det;
    const Eigen::Vector3d s = origin - v0;
    const double uu = s.dot(p) * inv_det;
    if (!(uu >= 0.0 && uu <= 1.0)) {
        return false;
    }
    const Eigen::Vector3d q = s.cross(e1);
    const double vv = direction.dot(q) * inv_det;
    if (!(vv >= 0.0 && uu + vv <= 1.0)) {
        return false;
    }
    const double tt = e2.dot(q) * inv_det;
    if (!(tt > t_min && tt <= t_max)) {
        return false;
    }
    t = tt;
    u = uu;
    v = vv;
    backface = det < 0.0;
    return true;
}

bool Bvh::testSlot(int slot, const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                   double t_min, RayHit& best) const {
    const Tri& tri = tris_[slot];
    double t, u, v;
    bool backface;
    if (!intersectTriangle(origin, direction, toDouble(tri.v0), toDouble(tri.v1),
                           toDouble(tri.v2), t_min, best.t, t, u, v, backface)) {
        return false;
    }
    // t <= best.t here. Equal t resolves to the lower triangle id.
    const int id = tri_id_[slot];
    if (t < best.t || best.tri < 0 || id < best.tri) {
        best.tri = id;
        best.t = t;
        best.u = u;
        best.v = v;
        best.backface = backface;
    }
    return true;
}

namespace {

/// Largest ray parameter used internally: keeps the slab test finite, so a
/// ray parallel to a slab and outside it (entry = +inf) is always rejected.
constexpr double kHuge = 1e300;

/// Per-ray constants of the slab test.
struct RaySlab {
    Eigen::Vector3d origin;
    Eigen::Vector3d inv;  ///< 1 / direction, +-inf for a zero component
    int negative[3];      ///< 1 if the ray runs towards -axis

    RaySlab(const Eigen::Vector3d& o, const Eigen::Vector3d& d)
        : origin(o), inv(1.0 / d.x(), 1.0 / d.y(), 1.0 / d.z()) {
        for (int a = 0; a < 3; ++a) {
            negative[a] = inv[a] < 0.0 ? 1 : 0;  // from inv, so -0.0 counts as negative
        }
    }
};

/// Slab test of a ray against a padded node box, restricted to [t_min, t_max]
/// with t_max finite. `bounds` is {lo[3], hi[3]}.
/// A zero direction component gives +-inf or NaN (0 * inf, origin exactly on
/// the box plane); std::max(lo, x) and std::min(hi, x) keep lo / hi when x is
/// NaN, so a NaN never rejects and never corrupts the interval.
inline bool slab(const float* bounds, const RaySlab& ray, double t_min, double t_max) {
    double lo = t_min;
    double hi = t_max;
    for (int a = 0; a < 3; ++a) {
        const double near_plane = static_cast<double>(bounds[3 * ray.negative[a] + a]);
        const double far_plane = static_cast<double>(bounds[3 * (1 - ray.negative[a]) + a]);
        lo = std::max(lo, (near_plane - ray.origin[a]) * ray.inv[a]);
        hi = std::min(hi, (far_plane - ray.origin[a]) * ray.inv[a]);
    }
    return lo <= hi;
}

}  // namespace

RayHit Bvh::closestHit(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                       double t_max, double t_min, BvhStats* stats) const {
    RayHit best;
    best.t = std::min(t_max, kHuge);
    if (nodes_.empty()) {
        best.t = std::numeric_limits<double>::infinity();
        return best;
    }
    const RaySlab ray(origin, direction);

    int stack[kStackSize];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int index = stack[--sp];
        const Node& node = nodes_[index];
        if (stats != nullptr) {
            ++stats->nodes_visited;
        }
        // Nodes whose entry distance equals best.t are still visited, so that
        // an equal-depth triangle with a lower id can win.
        if (!slab(node.bounds, ray, t_min, best.t)) {
            continue;
        }
        if (node.count > 0) {
            if (stats != nullptr) {
                stats->triangles_tested += node.count;
            }
            for (int slot = node.offset; slot < node.offset + node.count; ++slot) {
                testSlot(slot, origin, direction, t_min, best);
            }
        } else {
            const int left = index + 1;
            const int right = node.offset;
            if (direction[node.axis] >= 0.0) {
                stack[sp++] = right;
                stack[sp++] = left;
            } else {
                stack[sp++] = left;
                stack[sp++] = right;
            }
        }
    }
    if (best.tri < 0) {
        best.t = std::numeric_limits<double>::infinity();
    }
    return best;
}

bool Bvh::occluded(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction, double t_max,
                   double t_min) const {
    if (nodes_.empty()) {
        return false;
    }
    t_max = std::min(t_max, kHuge);
    const RaySlab ray(origin, direction);
    int stack[kStackSize];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int index = stack[--sp];
        const Node& node = nodes_[index];
        if (!slab(node.bounds, ray, t_min, t_max)) {
            continue;
        }
        if (node.count > 0) {
            for (int slot = node.offset; slot < node.offset + node.count; ++slot) {
                const Tri& tri = tris_[slot];
                double t, u, v;
                bool backface;
                if (intersectTriangle(origin, direction, toDouble(tri.v0), toDouble(tri.v1),
                                      toDouble(tri.v2), t_min, t_max, t, u, v, backface)) {
                    return true;
                }
            }
        } else {
            stack[sp++] = node.offset;
            stack[sp++] = index + 1;
        }
    }
    return false;
}

RayHit Bvh::bruteForceClosestHit(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                                 double t_max, double t_min) const {
    RayHit best;
    best.t = std::min(t_max, kHuge);
    const int n = static_cast<int>(tris_.size());
    for (int slot = 0; slot < n; ++slot) {
        testSlot(slot, origin, direction, t_min, best);
    }
    if (best.tri < 0) {
        best.t = std::numeric_limits<double>::infinity();
    }
    return best;
}

Eigen::Vector3d Bvh::triangleNormal(int tri) const {
    if (tri < 0 || tri >= static_cast<int>(slot_of_.size())) {
        return Eigen::Vector3d::Zero();
    }
    const Tri& t = tris_[slot_of_[tri]];
    const Eigen::Vector3d v0 = toDouble(t.v0);
    const Eigen::Vector3d n = (toDouble(t.v1) - v0).cross(toDouble(t.v2) - v0);
    const double norm = n.norm();
    if (!(norm > 0.0)) {
        return Eigen::Vector3d::Zero();
    }
    return n / norm;
}

}  // namespace helix_sim
