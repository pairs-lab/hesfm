/**
 * @file bvh.h
 * @brief Bounding volume hierarchy over a triangle mesh for ray casting.
 * @author Anonymous Authors
 * @date 2026
 *
 * BVH split by the surface area heuristic, depth-first node layout, near-child-first traversal.
 * Triangle data is stored in single precision (as in the mesh files); all ray
 * arithmetic is done in double precision, so a ray through a shared edge does
 * not leak between two triangles.
 *
 * Determinism: the result of closestHit does not depend on the traversal
 * order. Two triangles hit at exactly the same t resolve to the lower
 * triangle id, and bruteForceClosestHit applies the same rule.
 *
 * Barycentric convention: hit point = (1 - u - v) * v0 + u * v1 + v * v2.
 */

#ifndef HESFM_HELIX_SIM_BVH_H
#define HESFM_HELIX_SIM_BVH_H

#include <Eigen/Core>

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace helix_sim {

/// Result of a ray query. tri == -1 means no hit.
struct RayHit {
    int tri = -1;      ///< index into the `faces` array given to build()
    double t = std::numeric_limits<double>::infinity();  ///< ray parameter
    double u = 0.0;    ///< barycentric weight of vertex 1
    double v = 0.0;    ///< barycentric weight of vertex 2
    bool backface = false;  ///< ray hits the side the normal points away from

    bool valid() const { return tri >= 0; }
};

/// Optional traversal counters of closestHit (accumulated, never reset).
struct BvhStats {
    long long nodes_visited = 0;
    long long triangles_tested = 0;
};

class Bvh {
public:
    /// Build over `faces` (indices into `vertices`). Degenerate triangles are
    /// kept in the tree but can never be hit.
    void build(const std::vector<Eigen::Vector3f>& vertices,
               const std::vector<std::array<int32_t, 3>>& faces, int max_leaf_size = 4);

    /// Closest intersection with t in (t_min, t_max]. `direction` need not be
    /// unit; t is measured in units of its length. t_max above 1e300 is
    /// treated as 1e300.
    RayHit closestHit(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                      double t_max = std::numeric_limits<double>::infinity(),
                      double t_min = 0.0, BvhStats* stats = nullptr) const;

    /// True if any triangle is hit with t in (t_min, t_max]. Early exit.
    bool occluded(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction, double t_max,
                  double t_min = 0.0) const;

    /// Reference implementation: tests every triangle. Same result as
    /// closestHit (used by the unit tests and as an independent check).
    RayHit bruteForceClosestHit(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                                double t_max = std::numeric_limits<double>::infinity(),
                                double t_min = 0.0) const;

    /// Unit geometric normal (v1 - v0) x (v2 - v0) of a triangle; zero for a
    /// degenerate triangle.
    Eigen::Vector3d triangleNormal(int tri) const;

    /// Ray-triangle test (Moller-Trumbore, double precision). On a hit with
    /// t in (t_min, t_max] fills t, u, v, backface and returns true.
    static bool intersectTriangle(const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                                  const Eigen::Vector3d& v0, const Eigen::Vector3d& v1,
                                  const Eigen::Vector3d& v2, double t_min, double t_max,
                                  double& t, double& u, double& v, bool& backface);

    std::size_t numTriangles() const { return tri_id_.size(); }
    std::size_t numNodes() const { return nodes_.size(); }
    int maxDepth() const { return max_depth_; }
    bool empty() const { return nodes_.empty(); }

private:
    struct Node {
        float bounds[6];  ///< padded box: lo[3], hi[3]
        /// Inner node: index of the right child (the left child is this + 1).
        /// Leaf: index of its first triangle slot.
        int32_t offset;
        uint16_t count;  ///< number of triangles, 0 for an inner node
        uint16_t axis;   ///< split axis of an inner node
    };

    /// Triangle vertices in leaf order.
    struct Tri {
        float v0[3];
        float v1[3];
        float v2[3];
    };

    int buildNode(int begin, int end, int depth, int max_leaf_size,
                  const std::vector<Eigen::Vector3f>& centroids,
                  const std::vector<Eigen::Vector3f>& vertices,
                  const std::vector<std::array<int32_t, 3>>& faces);

    bool testSlot(int slot, const Eigen::Vector3d& origin, const Eigen::Vector3d& direction,
                  double t_min, RayHit& best) const;

    std::vector<Node> nodes_;
    std::vector<Tri> tris_;         ///< leaf order
    std::vector<int32_t> tri_id_;   ///< leaf slot -> original triangle id
    std::vector<int32_t> slot_of_;  ///< original triangle id -> leaf slot
    int max_depth_ = 0;
};

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_BVH_H
