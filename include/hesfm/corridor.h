/**
 * @file corridor.h
 * @brief Tractography-style affordance corridor extraction for HESFM
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 *
 * Implements Sec. III-F: mirroring diffusion tractography, navigable
 * "affordance corridors" are traced by integrating a streamline along the
 * fractional-anisotropy- and traversability-weighted principal axes of the
 * map's Gaussian primitives, terminating where evidence becomes undirected
 * (low FA), where conflict marks a semantic boundary, where traversability
 * collapses, or on sharp turns (Eq. dir_field, corridor_stop).
 */

#ifndef HESFM_CORRIDOR_H_
#define HESFM_CORRIDOR_H_

#include "hesfm/types.h"
#include "hesfm/config.h"
#include <vector>

namespace hesfm {

/**
 * @brief Extracts affordance corridors from a set of Gaussian primitives.
 *
 * Primitives are expected to carry geometry (centroid, covariance), the cached
 * fractional anisotropy, conflict δ, vacuity u, and the functional attribute
 * f_trav (set by FunctionalLayer). The extractor performs no map I/O; it works
 * purely on the supplied primitive set so it is straightforward to unit-test.
 */
class CorridorExtractor {
public:
    CorridorExtractor();
    explicit CorridorExtractor(const CorridorConfig& config);
    ~CorridorExtractor() = default;

    /**
     * @brief Trace a single corridor from a seed pose along the evidential
     *        direction field (Eq. dir_field), stopping per Eq. corridor_stop.
     *
     * @param primitives   Map primitives (traversable ones drive the field).
     * @param seed         Seed position s₀ (e.g. the robot pose).
     * @param init_heading Incoming heading d_prev; pass a zero vector to let
     *                     the extractor pick the local dominant direction.
     * @return The traced corridor (may be empty/short if the seed is unusable).
     */
    Corridor trace(const std::vector<GaussianPrimitive>& primitives,
                   const Vector3d& seed,
                   const Vector3d& init_heading) const;

    /**
     * @brief Trace corridors from several seeds/headings and keep the valid ones.
     *
     * If @p headings is empty, each seed is traced both along and against the
     * local dominant direction.
     */
    std::vector<Corridor> extract(const std::vector<GaussianPrimitive>& primitives,
                                  const std::vector<Vector3d>& seeds,
                                  const std::vector<Vector3d>& headings = {}) const;

    const CorridorConfig& getConfig() const { return config_; }
    void setConfig(const CorridorConfig& config) { config_ = config; }

    /**
     * @brief Snap a seed to the nearest traversable, anisotropic primitive.
     *
     * The robot/camera pose typically floats above the traversable surface,
     * outside the kernel's search radius; tractography analogously seeds
     * inside the white-matter mask rather than at arbitrary positions.
     * Returns the original seed unchanged if no suitable primitive exists
     * within @p max_snap_distance.
     */
    Vector3d snapSeed(const std::vector<GaussianPrimitive>& primitives,
                      const Vector3d& seed,
                      double max_snap_distance = 3.0) const;

private:
    CorridorConfig config_;

    /// Influence-weighted local state of the direction field at a query point.
    struct LocalState {
        Vector3d direction = Vector3d::Zero();  ///< d(x), unit (or zero)
        double sum_weight = 0.0;                ///< Σ κ over active primitives
        double mean_fa = 0.0;                   ///< κ-weighted mean FA
        double mean_conflict = 0.0;             ///< κ-weighted mean δ
        double mean_ftrav = 0.0;                ///< κ-weighted mean f_trav
        double mean_lambda2 = 0.0;              ///< κ-weighted mean λ₂ (half-width)
        double mean_confidence = 0.0;           ///< κ-weighted mean (1−u−δ)
    };

    /// Evaluate the direction field and local averages at @p x.
    LocalState evaluate(const std::vector<GaussianPrimitive>& primitives,
                        const Vector3d& x,
                        const Vector3d& prev_dir) const;
};

} // namespace hesfm

#endif // HESFM_CORRIDOR_H_
