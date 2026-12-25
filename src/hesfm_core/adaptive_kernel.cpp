/**
 * @file adaptive_kernel.cpp
 * @brief Implementation of adaptive anisotropic kernel
 * @author Anonymous Authors
 * @date 2026
 */

#include "hesfm/adaptive_kernel.h"
#include <cmath>
#include <algorithm>
#include <limits>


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

    // Extent-adaptive length scale ℓ_j (the adaptive length scale under FA gating).
    double length_scale = effectiveLengthScale(
        primitive.covariance, max_trace, primitive.uncertainty);

    // Geometric factor on the FA-gated Mahalanobis distance.
    double k_geo = geometricKernel(query_point, primitive, length_scale);
    if (k_geo < EPSILON) {
        return 0.0;
    }

    // Uncertainty gating κ_unc.
    double k_unc = uncertaintyKernel(primitive.uncertainty);

    // Reachability factor κ_reach.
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
    // Wendland C2 quintic with compact support:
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
    // Mahalanobis distance using the FA-gated kernel covariance
    double d_M = mahalanobisDistance(query, primitive.centroid, kernelCovariance(primitive));

    // Apply sparse kernel
    return sparseKernel(d_M, length_scale);
}

double AdaptiveKernel::uncertaintyKernel(double uncertainty) const {
    // Hard cutoff u_max: drop the most uncertain primitives.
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

    // Vacuity scaling, following E²-BKI Eq. 8, whose support radius is
    // ℓ·β·e^{1−u_j}: a CONFIDENT primitive propagates further, an uncertain
    // one stays local rather than smearing its doubt over its neighbours.
    // adaptive_factor = exp(-1 + b * (1 - uncertainty))
    //   uncertainty=0.0 → exp(+2.0) = 7.39 → clamped to 2.0 (wide, certain)
    //   uncertainty=0.3 → exp(+1.1) = 3.00 → clamped to 2.0
    //   uncertainty=2/3 → exp( 0.0) = 1.00 → baseline
    //   uncertainty=1.0 → exp(-1.0) = 0.37 → clamped to 0.5 (tight, uncertain)
    constexpr double b = 3.0;
    double adaptive_factor = std::exp(-1.0 + b * (1.0 - uncertainty));
    adaptive_factor = std::clamp(adaptive_factor, 0.5, 2.0);

    double ls = base_ls * adaptive_factor;
    return std::clamp(ls, config_.length_scale_min, config_.length_scale_max * 2.0);
}

double AdaptiveKernel::supportReachPerUnitLengthScale(
    const Matrix3d& covariance) const {

    // Half-width along world axis i is ℓ·√(Σ̃_ii + ε); the Euclidean reach of
    // the support is ℓ times the largest of the three.
    Matrix3d cov = gatedCovariance(covariance);
    double reach = 0.0;
    for (int i = 0; i < 3; ++i) {
        reach = std::max(reach,
                         std::sqrt(std::max(cov(i, i) + kCovRegularization, EPSILON)));
    }
    return reach;
}

double AdaptiveKernel::clampLengthScaleToSupportRadius(
    double length_scale,
    const Matrix3d& covariance) const {

    const bool cap = config_.max_support_radius > 0.0;
    const bool floor = config_.min_support_radius > 0.0;
    if (!cap && !floor) {
        return length_scale;
    }

    double reach_per_l = supportReachPerUnitLengthScale(covariance);
    if (reach_per_l < EPSILON) {
        return length_scale;
    }

    // ℓ is a Mahalanobis multiplier, so the metric reach ℓ·max_i √(Σ̃_ii)
    // grows with the primitive on BOTH factors. Scaling ℓ down is the
    // shape-preserving way to bound that reach in metres: the support stays
    // the same ellipsoid, just smaller, so the kernel and its AABB agree.
    //
    // The cap is on the halo BEYOND support_core_sigma standard deviations,
    // so a large cluster still covers the points it was built from — capping
    // the whole support instead shrinks it to a ball around the centroid and
    // the map loses coverage (98.6 % → 85.4 % at an absolute 0.5 m cap).
    if (cap) {
        const double max_l = std::max(config_.support_core_sigma, 0.0)
                             + config_.max_support_radius / reach_per_l;
        length_scale = std::min(length_scale, max_l);
    }
    if (floor) {
        length_scale = std::max(length_scale, config_.min_support_radius / reach_per_l);
    }
    return length_scale;
}

double AdaptiveKernel::effectiveLengthScale(
    const Matrix3d& covariance,
    double max_trace,
    double uncertainty) const {

    double length_scale;
    if (config_.use_fa_gating) {
        switch (config_.length_scale_mode) {
        case LengthScaleMode::METRIC:
            // State the support in metres and let ℓ follow: the reach is
            // support_core_sigma·σ_max + max_support_radius, so
            // ℓ = support_core_sigma + max_support_radius / σ_max. With no cap
            // configured there is no metric law to apply, so fall back to the
            // the adaptive length scale.
            if (config_.max_support_radius > 0.0) {
                const double reach_per_l = supportReachPerUnitLengthScale(covariance);
                length_scale = std::max(config_.support_core_sigma, 0.0)
                               + config_.max_support_radius
                                 / std::max(reach_per_l, EPSILON);
            } else {
                length_scale = computeAdaptiveLengthScale(covariance, max_trace);
            }
            break;
        case LengthScaleMode::FIXED:
            // Drop the extent term entirely (ablation).
            length_scale = config_.length_scale_max;
            break;
        case LengthScaleMode::ADAPTIVE:
        default:
            // Paper mode: extent-adaptive trace-based ℓ_j;
            // the uncertainty is handled by κ_unc, so it must not also inflate ℓ.
            length_scale = computeAdaptiveLengthScale(covariance, max_trace);
            break;
        }
    } else {
        // Legacy mode: vacuity-scaled length scale.
        length_scale = computeUncertaintyAdaptiveLengthScale(
            covariance, max_trace, uncertainty);
    }

    // the adaptive length scale keeps ℓ_j growing with the primitive's extent, as
    // the paper specifies; this is what stops that growth from turning into an
    // unbounded metric reach. For anything above a ~0.5 m primitive the cap is
    // the binding constraint, which is the intended behaviour.
    return clampLengthScaleToSupportRadius(length_scale, covariance);
}

Matrix3d AdaptiveKernel::kernelCovariance(const GaussianPrimitive& primitive) const {
    if (config_.shape == "sphere") {
        return primitive.covariance.trace() / 3.0 * Matrix3d::Identity();
    }
    if (config_.shape == "raw") return primitive.covariance;
    if (config_.use_fa_gating) {
        // Use the cached FA when available, else compute it on the fly.
        double fa = (primitive.fractional_anisotropy > 0.0)
                    ? primitive.fractional_anisotropy
                    : primitive.computeFractionalAnisotropy();
        return primitive.faGatedCovariance(fa);
    }
    return primitive.covariance;
}

double AdaptiveKernel::fractionalAnisotropy(const Matrix3d& covariance) {
    // FA² = (3/2)·‖λ − λ̄‖² / ‖λ‖², and for a symmetric Σ both are matrix
    // invariants: ‖λ‖² = tr(Σ²) = ‖Σ‖_F², ‖λ − λ̄‖² = tr(Σ²) − (tr Σ)²/3.
    const double frob_sq = covariance.squaredNorm();
    if (frob_sq < EPSILON) {
        return 0.0;
    }
    const double tr = covariance.trace();
    const double dev_sq = frob_sq - tr * tr / 3.0;
    if (dev_sq <= 0.0) {
        return 0.0;
    }
    return std::clamp(std::sqrt(1.5 * dev_sq / frob_sq), 0.0, 1.0);
}

Matrix3d AdaptiveKernel::gatedCovariance(const Matrix3d& covariance) const {
    const double mean = covariance.trace() / 3.0;
    if (config_.force_isotropic || config_.anisotropy_gate == "none") {
        // A sphere of the same mean extent. Applied before gating because gating
        // a sphere does nothing (every shape coefficient is 0 by construction).
        return mean * Matrix3d::Identity();
    }
    if (!config_.use_fa_gating) {
        return covariance;
    }
    // Σ̃ = g·Σ + (1−g)·λ̄·I. g = 1 keeps the raw ellipsoid, g = 0 gives a sphere.
    double g;
    if (config_.anisotropy_gate == "planar") {
        // Westin's planar coefficient c_p = 2(λ2−λ3)/λ1. A disk scores high and
        // keeps its shape; a needle scores LOW and collapses toward a sphere.
        // This is the distinction fractional anisotropy cannot make, and it
        // matters because a LiDAR sweep makes needle-shaped clusters along its
        // scan lines that are an artifact of the sensor, not of the scene.
        Eigen::SelfAdjointEigenSolver<Matrix3d> es(covariance);
        const Vector3d l = es.eigenvalues();              // ascending
        const double l1 = std::max(l(2), 1e-12);
        g = std::clamp(2.0 * (std::max(l(1), 0.0) - std::max(l(0), 0.0)) / l1, 0.0, 1.0);
    } else {
        g = fractionalAnisotropy(covariance);             // the FA gate, the default
    }
    return g * covariance + (1.0 - g) * mean * Matrix3d::Identity();
}

std::vector<double> AdaptiveKernel::computeAllLengthScales(
    const std::vector<GaussianPrimitive>& primitives,
    double max_trace) const {

    std::vector<double> scales(primitives.size());

    // The same ℓ_j the map update uses, metric cap included — a caller that
    // pairs these with getInfluenceBounds() must not get an uncapped value.
    for (size_t i = 0; i < primitives.size(); ++i) {
        scales[i] = effectiveLengthScale(primitives[i].covariance, max_trace,
                                         primitives[i].uncertainty);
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
    
    // Same (FA-gated) covariance the geometric factor uses, so "in support"
    // means exactly "κ_geo > 0".
    double d_M = mahalanobisDistance(query, primitive.centroid,
                                     kernelCovariance(primitive));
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

    // Hard metric cap (KernelConfig::max_support_radius), per axis:
    // support_core_sigma·σ_i + max_support_radius. effectiveLengthScale() has
    // normally already shrunk ℓ enough that this cannot bind — it shrinks ℓ
    // using the LARGEST axis, so every axis is inside its own cap — and it is
    // a safety net for a caller that passed an unclamped ℓ, costing a
    // truncated box rather than an unbounded one.
    const bool capped = config_.max_support_radius > 0.0;

    Vector3d extent;
    for (int i = 0; i < 3; ++i) {
        // + kCovRegularization: SemanticMap::update() inverts Σ̃ + εI, so the
        // support it evaluates is that slightly larger ellipsoid. Using the
        // same ε here keeps the box from truncating the kernel.
        const double sigma_i = std::sqrt(std::max(cov(i, i) + kCovRegularization, EPSILON));
        const double cap_i = capped
            ? std::max(config_.support_core_sigma, 0.0) * sigma_i + config_.max_support_radius
            : std::numeric_limits<double>::infinity();
        extent(i) = std::min(std::max(length_scale * sigma_i, min_eucl), cap_i);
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
