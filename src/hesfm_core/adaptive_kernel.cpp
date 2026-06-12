/**
 * @file adaptive_kernel.cpp
 * @brief Implementation of adaptive anisotropic kernel
 * @author Thanh Nguyen Canh <thanhnc@jaist.ac.jp>
 * @date 2026
 */

#include "hesfm/adaptive_kernel.h"
#include <cmath>
#include <algorithm>

namespace hesfm {

// =============================================================================
// Constructors
// =============================================================================

AdaptiveKernel::AdaptiveKernel()
    : config_() {}

AdaptiveKernel::AdaptiveKernel(const KernelConfig& config)
    : config_(config) {}

// =============================================================================
// Main Kernel Interface
// =============================================================================

double AdaptiveKernel::compute(const Vector3d& query_point,
                                const GaussianPrimitive& primitive,
                                double max_trace) const {

    // Hard vacuity cutoff u_max: reject the most uncertain primitives entirely.
    if (filterFunction(primitive.uncertainty) < 0.5) {
        return 0.0;
    }

    // Extent-adaptive length scale ℓ_j (Eq. adaptive_length under FA gating).
    double length_scale = effectiveLengthScale(
        primitive.covariance, max_trace, primitive.uncertainty);

    // Geometric factor on the FA-gated Mahalanobis distance (Eq. geo_factor).
    double k_geo = geometricKernel(query_point, primitive, length_scale);
    if (k_geo < EPSILON) {
        return 0.0;
    }

    // Uncertainty gating κ_unc (Eq. unc_factor).
    double k_unc = uncertaintyKernel(primitive.uncertainty);

    // Reachability factor κ_reach (Eq. reach_factor).
    double distance = (query_point - primitive.centroid).norm();
    double k_reach = reachabilityKernel(primitive.semantic_class, distance);

    // Dynamic object attenuation (implementation extra, not in the paper kernel).
    double k_dyn = primitive.is_dynamic ? 0.5 : 1.0;

    // Combined kernel: κ = κ_geo · κ_unc · κ_reach · k_dyn
    return k_geo * k_unc * k_reach * k_dyn;
}

std::vector<double> AdaptiveKernel::computeBatch(
    const std::vector<Vector3d>& query_points,
    const GaussianPrimitive& primitive,
    double max_trace) const {
    
    std::vector<double> kernel_values(query_points.size());

    // Pre-compute common values
    double length_scale = effectiveLengthScale(
        primitive.covariance, max_trace, primitive.uncertainty);
    double k_unc = uncertaintyKernel(primitive.uncertainty);
    double k_dyn = primitive.is_dynamic ? 0.5 : 1.0;
    double filter = filterFunction(primitive.uncertainty);

    if (filter < 0.5) {
        std::fill(kernel_values.begin(), kernel_values.end(), 0.0);
        return kernel_values;
    }

    // Pre-compute inverse of the (FA-gated) kernel covariance
    Matrix3d cov_inv = safeInverse(kernelCovariance(primitive));
    
    #pragma omp parallel for
    for (size_t i = 0; i < query_points.size(); ++i) {
        // Mahalanobis distance
        Vector3d diff = query_points[i] - primitive.centroid;
        double d_M = std::sqrt(diff.transpose() * cov_inv * diff);
        
        // Sparse kernel
        double k_geo = sparseKernel(d_M, length_scale);
        
        if (k_geo < EPSILON) {
            kernel_values[i] = 0.0;
            continue;
        }
        
        // Reachability
        double distance = diff.norm();
        double k_reach = reachabilityKernel(primitive.semantic_class, distance);
        
        kernel_values[i] = k_geo * k_unc * k_reach * k_dyn;
    }
    
    return kernel_values;
}

MatrixXd AdaptiveKernel::computeKernelMatrix(
    const std::vector<GaussianPrimitive>& primitives,
    const std::vector<Vector3d>& cell_positions,
    double max_trace) const {
    
    MatrixXd K(primitives.size(), cell_positions.size());
    K.setZero();
    
    #pragma omp parallel for
    for (size_t j = 0; j < primitives.size(); ++j) {
        auto row = computeBatch(cell_positions, primitives[j], max_trace);
        for (size_t i = 0; i < cell_positions.size(); ++i) {
            K(j, i) = row[i];
        }
    }
    
    return K;
}

// =============================================================================
// Individual Kernel Components
// =============================================================================

double AdaptiveKernel::sparseKernel(double distance, double length_scale) const {
    if (config_.use_paper_sparse_kernel) {
        return sparseKernelQuintic(distance, length_scale);
    }

    // Compact support: kernel is zero outside length scale
    if (distance >= length_scale) {
        return 0.0;
    }

    double d_norm = distance / length_scale;
    double two_pi = 2.0 * M_PI;

    // Gan et al. trigonometric sparse kernel (C2 smooth)
    // k'(d, l) = ((2 + cos(2πd/l))(1 - d/l))/3 + sin(2πd/l)/(2π)
    double term1 = (2.0 + std::cos(two_pi * d_norm)) * (1.0 - d_norm) / 3.0;
    double term2 = std::sin(two_pi * d_norm) / two_pi;

    return std::max(0.0, term1 + term2);
}

double AdaptiveKernel::sparseKernelQuintic(double distance, double length_scale) const {
    // Wendland C2 quintic with compact support (Eq. geo_factor):
    //   κ_s(r) = (1 − r)₊⁴ (4r + 1),  r = distance/length_scale.
    if (length_scale < EPSILON || distance >= length_scale) {
        return 0.0;
    }
    double r = distance / length_scale;
    double one_minus_r = 1.0 - r;
    double one_minus_r4 = one_minus_r * one_minus_r * one_minus_r * one_minus_r;
    return one_minus_r4 * (4.0 * r + 1.0);
}

double AdaptiveKernel::rbfKernel(double distance, double length_scale) const {
    // Gaussian RBF kernel
    // k_rbf(d, l) = exp(-d²/(2l²))
    double scaled_dist = distance / length_scale;
    return std::exp(-0.5 * scaled_dist * scaled_dist);
}

double AdaptiveKernel::geometricKernel(const Vector3d& query,
                                        const GaussianPrimitive& primitive,
                                        double length_scale) const {
    // Mahalanobis distance using the FA-gated kernel covariance (Eq. geo_factor)
    double d_M = mahalanobisDistance(query, primitive.centroid, kernelCovariance(primitive));

    // Apply sparse kernel
    return sparseKernel(d_M, length_scale);
}

double AdaptiveKernel::uncertaintyKernel(double uncertainty) const {
    // Hard cutoff u_max: drop the most uncertain primitives (Eq. unc_factor).
    if (uncertainty > config_.uncertainty_threshold) {
        return 0.0;
    }

    // Soft onset at τ_u: unattenuated below τ_u, Gaussian decay above it.
    //   κ_unc(u) = exp(−γ (u − τ_u)₊²).
    double excess = std::max(0.0, uncertainty - config_.uncertainty_onset);
    return std::exp(-config_.gamma * excess * excess);
}

double AdaptiveKernel::reachabilityKernel(int semantic_class, double distance) const {
    // Traversable classes get full influence
    if (config_.traversable_classes.count(semantic_class) > 0) {
        return 1.0;
    }
    
    // Non-traversable: exponential decay with distance
    return std::exp(-config_.reachability_lambda * distance);
}

double AdaptiveKernel::filterFunction(double uncertainty) const {
    // Binary filter
    return (uncertainty < config_.uncertainty_threshold) ? 1.0 : 0.0;
}

// =============================================================================
// Length Scale Computation
// =============================================================================

double AdaptiveKernel::computeAdaptiveLengthScale(
    const Matrix3d& covariance,
    double max_trace) const {

    if (max_trace < EPSILON) {
        return config_.length_scale_min;
    }

    double trace = covariance.trace();

    // Cube root scaling for 3D
    double ratio = std::pow(trace / max_trace, 1.0 / 3.0);
    ratio = std::clamp(ratio, 0.0, 1.0);

    return config_.length_scale_min +
           (config_.length_scale_max - config_.length_scale_min) * ratio;
}

double AdaptiveKernel::computeUncertaintyAdaptiveLengthScale(
    const Matrix3d& covariance,
    double max_trace,
    double uncertainty) const {

    // Base geometric length scale
    double base_ls = computeAdaptiveLengthScale(covariance, max_trace);

    // Adaptive scaling: certain observations → tight kernel (precise mapping).
    //                  uncertain observations → expanded kernel (fill observation gaps).
    // adaptive_factor = exp(-1 + 3 * uncertainty)
    //   uncertainty=0.0 → exp(-1)   = 0.37 → clamped to 0.5 (tight, certain)
    //   uncertainty=0.3 → exp(-0.1) = 0.90 → near-baseline
    //   uncertainty=0.5 → exp(+0.5) = 1.65 → moderate expansion
    //   uncertainty=0.7 → exp(+1.1) = 3.00 → clamped to 2.0 (wide, uncertain)
    constexpr double b = 3.0;
    double adaptive_factor = std::exp(-1.0 + b * uncertainty);
    adaptive_factor = std::clamp(adaptive_factor, 0.5, 2.0);

    double ls = base_ls * adaptive_factor;
    return std::clamp(ls, config_.length_scale_min, config_.length_scale_max * 2.0);
}

double AdaptiveKernel::effectiveLengthScale(
    const Matrix3d& covariance,
    double max_trace,
    double uncertainty) const {

    // Paper mode (FA gating on): extent-adaptive trace-based ℓ_j only; the
    // uncertainty is handled by κ_unc, so it must not also inflate ℓ.
    if (config_.use_fa_gating) {
        return computeAdaptiveLengthScale(covariance, max_trace);
    }
    // Legacy mode: uncertainty-expanded length scale.
    return computeUncertaintyAdaptiveLengthScale(covariance, max_trace, uncertainty);
}

Matrix3d AdaptiveKernel::kernelCovariance(const GaussianPrimitive& primitive) const {
    if (config_.use_fa_gating) {
        // Use the cached FA when available, else compute it on the fly.
        double fa = (primitive.fractional_anisotropy > 0.0)
                    ? primitive.fractional_anisotropy
                    : primitive.computeFractionalAnisotropy();
        return primitive.faGatedCovariance(fa);
    }
    return primitive.covariance;
}

std::vector<double> AdaptiveKernel::computeAllLengthScales(
    const std::vector<GaussianPrimitive>& primitives,
    double max_trace) const {
    
    std::vector<double> scales(primitives.size());
    
    for (size_t i = 0; i < primitives.size(); ++i) {
        scales[i] = computeAdaptiveLengthScale(primitives[i].covariance, max_trace);
    }
    
    return scales;
}

// =============================================================================
// Confidence Weighting
// =============================================================================

double AdaptiveKernel::computeConfidenceWeight(
    double uncertainty,
    double entropy,
    double max_entropy) const {
    
    // Weight decreases with uncertainty
    double w_unc = std::pow(1.0 - uncertainty, config_.confidence_weight_beta);
    
    // Weight decreases with entropy
    double normalized_entropy = (max_entropy > EPSILON) ? (entropy / max_entropy) : 0.0;
    double w_ent = std::pow(1.0 - normalized_entropy, config_.entropy_weight_gamma);
    
    return w_unc * w_ent;
}

double AdaptiveKernel::computeConfidenceWeight(double uncertainty) const {
    // Simplified version using only uncertainty
    return std::pow(1.0 - uncertainty, config_.confidence_weight_beta);
}

// =============================================================================
// Utility Methods
// =============================================================================

double AdaptiveKernel::mahalanobisDistance(
    const Vector3d& point,
    const Vector3d& mean,
    const Matrix3d& covariance) const {
    
    Vector3d diff = point - mean;
    Matrix3d cov_inv = safeInverse(covariance);
    
    double d_sq = diff.transpose() * cov_inv * diff;
    return std::sqrt(std::max(0.0, d_sq));
}

bool AdaptiveKernel::isInSupport(const Vector3d& query,
                                  const GaussianPrimitive& primitive,
                                  double length_scale) const {
    
    double d_M = mahalanobisDistance(query, primitive.centroid, primitive.covariance);
    return d_M < length_scale;
}

void AdaptiveKernel::getInfluenceBounds(
    const GaussianPrimitive& primitive,
    double length_scale,
    Vector3d& min_bound,
    Vector3d& max_bound) const {
    
    // Axis-aligned bounding box of the Mahalanobis support ellipsoid
    //   { x : (x−μ)ᵀ Σ̃⁻¹ (x−μ) < ℓ² },
    // whose exact half-width along world axis k is ℓ·√(Σ̃_kk). Using the
    // (FA-gated) kernel covariance keeps the bound consistent with the kernel
    // actually evaluated, and the diagonal form is exact for the rotated
    // ellipsoid (not the heuristic per-eigenvalue assignment it replaces).
    Matrix3d cov = kernelCovariance(primitive);

    // Enforce a minimum Euclidean influence so that tight, homogeneous clusters
    // (small covariance) still update at least a local neighbourhood of cells.
    const double min_eucl = std::sqrt(0.01) * config_.length_scale_min;  // ~0.15m
    Vector3d extent;
    for (int i = 0; i < 3; ++i) {
        double mahal_extent = length_scale * std::sqrt(std::max(cov(i, i), EPSILON));
        extent(i) = std::max(mahal_extent, min_eucl);
    }

    min_bound = primitive.centroid - extent;
    max_bound = primitive.centroid + extent;
}

// =============================================================================
// Private Methods
// =============================================================================

Matrix3d AdaptiveKernel::safeInverse(const Matrix3d& covariance) const {
    // Add regularization for numerical stability
    Matrix3d regularized = covariance + EPSILON * Matrix3d::Identity();
    
    // Check condition number
    Eigen::JacobiSVD<Matrix3d> svd(regularized);
    double cond = svd.singularValues()(0) / svd.singularValues()(2);
    
    if (cond > 1e6) {
        // Ill-conditioned: add more regularization
        regularized = covariance + 0.001 * Matrix3d::Identity();
    }
    
    return regularized.inverse();
}

} // namespace hesfm
