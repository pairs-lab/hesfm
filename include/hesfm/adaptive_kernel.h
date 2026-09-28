/**
 * @file adaptive_kernel.h
 * @brief Adaptive anisotropic kernel for HESFM BKI
 * @author Anonymous Authors
 * @date 2026
 * 
 * Implements the composite kernel function:
 * k̃(x, G_j) = k_geo(x, μ_j, Σ_j, l_j) · k_unc(u_j) · k_reach(c_j, d) · f_filter(u_j)
 * 
 * Components:
 * - k_geo: Geometric kernel using Mahalanobis distance with sparse support
 * - k_unc: Uncertainty gating function
 * - k_reach: Reachability-based influence
 * - f_filter: Binary filter for high uncertainty
 */

#ifndef HESFM_ADAPTIVE_KERNEL_H_
#define HESFM_ADAPTIVE_KERNEL_H_

#include "hesfm/types.h"
#include "hesfm/config.h"

namespace hesfm {

/**
 * @brief Adaptive anisotropic kernel module
 * 
 * Computes kernel values between query positions and Gaussian primitives
 * for Bayesian Kernel Inference map updates.
 * 
 * @code
 * KernelConfig config;
 * config.length_scale_min = 0.1;
 * config.length_scale_max = 0.5;
 * 
 * AdaptiveKernel kernel(config);
 * 
 * Vector3d query = ...;
 * GaussianPrimitive primitive = ...;
 * double k_val = kernel.compute(query, primitive, max_trace);
 * @endcode
 */
class AdaptiveKernel {
public:
    // =========================================================================
    // Constructors
    // =========================================================================
    
    /**
     * @brief Default constructor
     */
    AdaptiveKernel();
    
    /**
     * @brief Constructor with configuration
     */
    explicit AdaptiveKernel(const KernelConfig& config);
    
    /**
     * @brief Destructor
     */
    ~AdaptiveKernel() = default;
    
    // =========================================================================
    // Main Kernel Interface
    // =========================================================================
    
    /**
     * @brief Compute full adaptive kernel value
     * 
     * k̃(x, G) = k_geo · k_unc · k_reach · f_filter
     * 
     * @param query_point Query position
     * @param primitive Gaussian primitive
     * @param max_trace Maximum covariance trace for length scale normalization
     * @return Kernel value in [0, 1]
     */
    double compute(const Vector3d& query_point,
                   const GaussianPrimitive& primitive,
                   double max_trace) const;
    
    /**
     * @brief Compute kernel for multiple query points
     * 
     * @param query_points Vector of query positions
     * @param primitive Gaussian primitive
     * @param max_trace Maximum covariance trace
     * @return Vector of kernel values
     */
    std::vector<double> computeBatch(const std::vector<Vector3d>& query_points,
                                      const GaussianPrimitive& primitive,
                                      double max_trace) const;
    
    /**
     * @brief Compute kernel for all primitive-cell pairs
     * 
     * @param primitives Vector of Gaussian primitives
     * @param cell_positions Vector of cell center positions
     * @param max_trace Maximum covariance trace
     * @return Matrix of kernel values [num_primitives x num_cells]
     */
    MatrixXd computeKernelMatrix(const std::vector<GaussianPrimitive>& primitives,
                                  const std::vector<Vector3d>& cell_positions,
                                  double max_trace) const;
    
    // =========================================================================
    // Individual Kernel Components
    // =========================================================================
    
    /**
     * @brief Sparse kernel function with compact support
     * 
     * Wendland's compactly supported kernel:
     * k'(d, l) = ((2 + cos(2πd/l))(1 - d/l))/3 + sin(2πd/l)/(2π)  for d < l
     * k'(d, l) = 0  for d >= l
     * 
     * @param distance Distance value
     * @param length_scale Length scale parameter
     * @return Kernel value in [0, 1]
     */
    double sparseKernel(double distance, double length_scale) const;

    /**
     * @brief Wendland C2 quintic sparse kernel (Eq. geo_factor).
     *
     * κ_s(r) = (1 − r)₊⁴ (4r + 1), r = distance/length_scale, zero for r ≥ 1.
     * This is the paper's geometric factor; selected when
     * KernelConfig::use_paper_sparse_kernel is true (the default of
     * sparseKernel() dispatches here).
     */
    double sparseKernelQuintic(double distance, double length_scale) const;

    /**
     * @brief RBF (Gaussian) kernel
     * 
     * k_rbf(d, l) = exp(-d²/(2l²))
     * 
     * @param distance Distance value
     * @param length_scale Length scale parameter
     * @return Kernel value in [0, 1]
     */
    double rbfKernel(double distance, double length_scale) const;
    
    /**
     * @brief Geometric kernel using Mahalanobis distance
     * 
     * d_M = √((x - μ)ᵀ Σ⁻¹ (x - μ))
     * k_geo = sparse_kernel(d_M, l)
     * 
     * @param query Query position
     * @param primitive Gaussian primitive (centroid + covariance)
     * @param length_scale Adaptive length scale
     * @return Kernel value in [0, 1]
     */
    double geometricKernel(const Vector3d& query,
                           const GaussianPrimitive& primitive,
                           double length_scale) const;
    
    /**
     * @brief Uncertainty gating kernel
     * 
     * k_unc(u) = exp(-γ(u - u_low)²)  for u < u_threshold
     * k_unc(u) = 0                     for u >= u_threshold
     * 
     * @param uncertainty Uncertainty value
     * @return Gating weight in [0, 1]
     */
    double uncertaintyKernel(double uncertainty) const;
    
    /**
     * @brief Reachability-based kernel
     * 
     * k_reach(c, d) = 1                        if c ∈ traversable
     * k_reach(c, d) = exp(-λ_reach * d)        otherwise
     * 
     * @param semantic_class Semantic class of primitive
     * @param distance Euclidean distance to query
     * @return Reachability weight in [0, 1]
     */
    double reachabilityKernel(int semantic_class, double distance) const;
    
    /**
     * @brief Binary filter for high uncertainty
     * 
     * f_filter(u) = 1 if u < u_threshold, 0 otherwise
     * 
     * @param uncertainty Uncertainty value
     * @return 1 or 0
     */
    double filterFunction(double uncertainty) const;
    
    // =========================================================================
    // Length Scale Computation
    // =========================================================================
    
    /**
     * @brief Compute the paper's extent-adaptive length scale (Eq. adaptive_length)
     *
     * l = l_min + (l_max - l_min) * (trace(Σ) / max_trace)^(1/3)
     *
     * Larger primitives (higher trace) get larger length scales for smoother
     * influence regions. This is a *Mahalanobis* multiplier, so the metric
     * reach it implies, ℓ_j·σ_{j,i}, grows with the primitive on both factors
     * (≈ size^{4/3}). effectiveLengthScale() therefore bounds the result in
     * metres with KernelConfig::max_support_radius; this raw form is exposed
     * for tests and for the fixed/adaptive ablation.
     *
     * @param covariance Covariance matrix
     * @param max_trace Maximum trace for normalization
     * @return Adaptive length scale (uncapped)
     */
    double computeAdaptiveLengthScale(const Matrix3d& covariance, double max_trace) const;

    /**
     * @brief Largest axis-aligned half-width the support reaches per unit ℓ.
     *
     * The support ellipsoid { x : (x−μ)ᵀ Σ̃⁻¹ (x−μ) < ℓ² } has exact half-width
     * ℓ·√(Σ̃_ii) along world axis i, so its Euclidean reach is
     * ℓ · max_i √(Σ̃_ii). This returns that max_i √(Σ̃_ii) factor, in metres
     * per unit ℓ, using the same FA-gated, regularised covariance the kernel
     * evaluates.
     */
    double supportReachPerUnitLengthScale(const Matrix3d& covariance) const;

    /**
     * @brief Clamp a length scale so the support stays inside the metric bounds.
     *
     * Shrinks ℓ until the support reaches at most
     * KernelConfig::max_support_radius metres, then grows it until it reaches
     * at least KernelConfig::min_support_radius. The ellipsoid keeps its shape
     * (a single scalar scales it), so the kernel and getInfluenceBounds stay
     * in exact agreement.
     */
    double clampLengthScaleToSupportRadius(double length_scale,
                                           const Matrix3d& covariance) const;

    /**
     * @brief Compute uncertainty-adaptive length scale (EvSemMap-inspired)
     *
     * Extends the base geometric length scale with a vacuity-driven factor,
     * following E²-BKI Eq. 8 (support radius ℓ·β·e^{1−u_j}, i.e. 0.408 m at
     * u=0 shrinking to 0.15 m at u=1):
     *
     *   l_adaptive = l_base * exp(-1 + b * (1 - uncertainty))
     *
     * A confident primitive propagates further; an uncertain one stays local
     * instead of smearing its doubt over its neighbours. Used only when FA
     * gating is off (the paper's ℓ_j has no vacuity term — that lives in
     * κ_unc — so the FA-gated path uses computeAdaptiveLengthScale()).
     *
     * @param covariance Covariance matrix
     * @param max_trace Maximum trace for normalization
     * @param uncertainty Primitive uncertainty [0, 1]
     * @return Adaptive length scale
     */
    double computeUncertaintyAdaptiveLengthScale(
        const Matrix3d& covariance, double max_trace, double uncertainty) const;

    /**
     * @brief Compute length scales for all primitives
     */
    std::vector<double> computeAllLengthScales(
        const std::vector<GaussianPrimitive>& primitives,
        double max_trace) const;

    /**
     * @brief Effective length scale used by the geometric factor.
     *
     * When FA gating is enabled (paper mode), this is the extent-adaptive
     * trace-based length scale ℓ_j (Eq. adaptive_length) — or a constant
     * ℓ_max under LengthScaleMode::FIXED; reliability is then handled
     * separately by κ_unc, avoiding double-counting. When FA gating is
     * disabled, falls back to the legacy uncertainty-scaled length scale.
     *
     * The result is then clamped by clampLengthScaleToSupportRadius() so the
     * support never exceeds max_support_radius metres. This is the single
     * value both the kernel and getInfluenceBounds() must be given, which is
     * what keeps the evaluated kernel and its bounding box consistent.
     */
    double effectiveLengthScale(const Matrix3d& covariance,
                                double max_trace,
                                double uncertainty) const;

    /**
     * @brief Covariance used by the kernel's geometric factor.
     *
     * Returns the fractional-anisotropy-gated covariance Σ̃ (Eq. fa_gate) when
     * KernelConfig::use_fa_gating is true, otherwise the raw covariance. This
     * is the single source of truth shared by AdaptiveKernel and the inlined
     * map update so both evaluate the same kernel.
     */
    Matrix3d kernelCovariance(const GaussianPrimitive& primitive) const;
    
    // =========================================================================
    // Confidence Weighting
    // =========================================================================
    
    /**
     * @brief Compute confidence weight for map update
     * 
     * w(u, H) = (1 - u)^β * (1 - H/H_max)^γ
     * 
     * @param uncertainty Primitive uncertainty
     * @param entropy Entropy of class distribution
     * @param max_entropy Maximum possible entropy
     * @return Confidence weight
     */
    double computeConfidenceWeight(double uncertainty,
                                    double entropy,
                                    double max_entropy) const;
    
    /**
     * @brief Simplified confidence weight using only uncertainty
     */
    double computeConfidenceWeight(double uncertainty) const;
    
    // =========================================================================
    // Utility Methods
    // =========================================================================
    
    /**
     * @brief Compute Mahalanobis distance
     */
    double mahalanobisDistance(const Vector3d& point,
                                const Vector3d& mean,
                                const Matrix3d& covariance) const;
    
    /**
     * @brief Check if query is within kernel support
     */
    bool isInSupport(const Vector3d& query,
                     const GaussianPrimitive& primitive,
                     double length_scale) const;
    
    /**
     * @brief Get bounding box of kernel influence
     *
     * @param length_scale MUST be the value effectiveLengthScale() returned
     *        for this primitive; the box is the exact AABB of the support
     *        ellipsoid that ℓ defines, so passing anything else makes the box
     *        and the evaluated kernel disagree.
     */
    void getInfluenceBounds(const GaussianPrimitive& primitive,
                            double length_scale,
                            Vector3d& min_bound,
                            Vector3d& max_bound) const;
    
    // =========================================================================
    // Configuration
    // =========================================================================
    
    const KernelConfig& getConfig() const { return config_; }
    void setConfig(const KernelConfig& config) { config_ = config; }
    
    void setLengthScaleBounds(double l_min, double l_max) {
        config_.length_scale_min = l_min;
        config_.length_scale_max = l_max;
    }

    /// Hard cap, in metres, on the Euclidean half-width of a primitive's
    /// influence (0 disables it). See KernelConfig::max_support_radius.
    void setMaxSupportRadius(double radius) {
        config_.max_support_radius = radius;
    }
    
    void setUncertaintyThreshold(double threshold) {
        config_.uncertainty_threshold = threshold;
    }
    
    void setTraversableClasses(const std::set<int>& classes) {
        config_.traversable_classes = classes;
    }

private:
    KernelConfig config_;

    /// Isotropic regulariser (m²) added to the kernel covariance before it is
    /// inverted. Must match the one SemanticMap::update() uses, or the support
    /// the map evaluates and the box getInfluenceBounds() returns differ.
    static constexpr double kCovRegularization = 1e-3;

    /**
     * @brief Safely invert covariance matrix with regularization
     */
    Matrix3d safeInverse(const Matrix3d& covariance) const;

    /**
     * @brief FA-gated covariance Σ̃ of a bare covariance matrix (Eq. fa_gate).
     *
     * Same quantity kernelCovariance() returns for a primitive, but computed
     * from Σ alone. Uses the closed form Σ̃ = FA·Σ + (1−FA)·(tr Σ/3)·I, which
     * is identical to V Λ̃ Vᵀ because the isotropic part is basis-free, and
     * the invariant form of FA (Eq. fa), so no eigendecomposition is needed.
     */
    Matrix3d gatedCovariance(const Matrix3d& covariance) const;

    /// Fractional anisotropy (Eq. fa) from matrix invariants:
    /// FA² = (3/2)·(tr(Σ²) − (tr Σ)²/3) / tr(Σ²).
    static double fractionalAnisotropy(const Matrix3d& covariance);
};

} // namespace hesfm

#endif // HESFM_ADAPTIVE_KERNEL_H_
