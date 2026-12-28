/**
 * @file config.h
 * @brief Configuration structures for HESFM
 * @author Anonymous Authors
 * @date 2026
 * 
 * Contains all configuration structures for the HESFM framework components.
 */

#ifndef HESFM_CONFIG_H_
#define HESFM_CONFIG_H_

#include "hesfm/types.h"
#include <string>

namespace hesfm {

// =============================================================================
// Uncertainty Configuration
// =============================================================================

/**
 * @brief Configuration for uncertainty decomposition
 */
/**
 * @brief How the four uncertainty sources are fused into a single vacuity.
 *
 * DST       : Dempster–Shafer combination of four simple support functions
 *             over {ĉ, Θ}. All sources back the same
 *             class, so combination has no conflict and reduces to the
 *             product u = ∏_s u^s — the paper's default.
 * AVERAGING : linear weighted sum Σ_s w_s u^s — the "→ averaging" ablation
 *             (Table: uncertainty ablation).
 */
enum class FusionMode { DST, AVERAGING };

/**
 * @brief Deployment environment.
 *
 * Traversability and obstacle risk are defined in every environment; the
 * support-surface and doorway affordances are instantiated only where such
 * structures exist, i.e. in structured indoor scenes. OUTDOOR disables the
 * f_supp / f_door computation and the closed-door costmap term.
 */
enum class Environment { INDOOR, OUTDOOR };

struct UncertaintyConfig {
    /// How to fuse the four sources (default: paper's DST combination).
    FusionMode fusion_mode = FusionMode::DST;

    /// Uncertainty weights — only used by the AVERAGING ablation (sum to 1.0)
    double w_semantic = 0.4;      ///< Weight for evidential uncertainty u^evi
    double w_spatial = 0.2;       ///< Weight for coherence uncertainty u^coh
    double w_observation = 0.25;  ///< Weight for geometric uncertainty u^geo
    double w_temporal = 0.15;     ///< Weight for temporal uncertainty u^tem

    /// @name Per-source ablation switches
    ///
    /// All default true, so the shipped configuration fuses all four sources and
    /// every published number reproduces bit-identically. Disabling a source
    /// removes only its CONTRIBUTION TO THE FUSION; the source is still computed,
    /// because computeTemporalUncertainty mutates the temporal history and
    /// skipping it would change the remaining sources' values on later points and
    /// confound the ablation.
    ///
    /// The neutral element differs by fusion mode. In DST the fused vacuity is
    /// the product u^evi·u^coh·u^geo·u^tem, so a disabled source contributes 1.0.
    /// In AVERAGING the fused vacuity is a weighted mean, so a disabled source's
    /// weight is set to zero and the REMAINING WEIGHTS ARE RENORMALISED to sum to
    /// one — otherwise removing a source would also shrink the total, confounding
    /// "this source carried information" with "there is less uncertainty now".
    /// @{
    bool use_evidential = true;   ///< u^evi, the network's Dirichlet vacuity
    bool use_coherence  = true;   ///< u^coh, the neighbourhood same-class vote
    bool use_geometric  = true;   ///< u^geo, range / density / incidence
    bool use_temporal   = true;   ///< u^tem, label instability over revisits
    /// @}

    /// @name Source repairs, motivated by a measured defect
    ///
    /// All default FALSE, so the shipped configuration and every published number
    /// are unchanged. Each addresses one finding from instrumenting the mapper over
    /// 1.08 M points:
    ///
    ///  - u^coh takes one of its two ENDPOINTS for 86.9 % of points: exactly 0 when
    ///    the neighbourhood is unanimous (68.5 %) and exactly 1 when fewer than
    ///    min_neighbors fall inside spatial_radius (18.4 %).
    ///  - u^tem takes one of {0.0, 0.5} for 97.6 % of points: 0.5 is a hard-coded
    ///    constant on a cell's first observation (65.0 %) and 0 whenever every
    ///    revisit agreed (32.5 %).
    ///  - Together those exact zeros make the DST product exactly zero for 74.4 % of
    ///    points, so the fused vacuity cannot rank anything.
    ///  - u^geo never receives its density or incidence factor: all call sites of
    ///    computeObservationUncertainty pass two arguments, and computeLocalDensity
    ///    has no caller at all.
    ///
    /// The diagnosis is a TYPE ERROR. Dempster's rule combines *ignorance masses* --
    /// how much belief is uncommitted -- but the shipped u^coh and u^tem are
    /// *disagreement ratios*. A disagreement of 0 means "the neighbours I sampled
    /// happened to agree", which is evidence; an ignorance mass of 0 asserts
    /// certainty and annihilates the product. Under `evidential_coherence` and
    /// `evidential_temporal` each source instead reports the Dirichlet vacuity
    /// u = C/S over its own evidence, which is the same form u^evi already uses, is
    /// 1 when there is no evidence and approaches 0 without reaching it. The
    /// disagreement these sources measure is dissonance, not vacuity, and belongs in
    /// the conflict mass the map already carries separately.
    /// @{
    /// C in the Dirichlet vacuity u = C/S used by the two evidential forms above.
    /// Cross-filled from map.num_classes by HESFMConfig::loadFromYAML, the same way
    /// primitives.num_classes is, so it cannot silently disagree with the map.
    int num_classes = DEFAULT_NUM_CLASSES;

    bool evidential_coherence = false;  ///< u^coh = C/(W+C), W = total neighbour weight
    bool evidential_temporal  = false;  ///< u^tem = C/(N+C), N = observations of the cell
    bool geo_use_density      = false;  ///< feed rho/rho_max, rho = neighbours in spatial_radius
    bool geo_use_incidence    = false;  ///< feed |cos theta| from a PCA neighbourhood normal
    /// @}

    /// True when any source repair is active, i.e. the configuration is not the one
    /// the published tables were produced with.
    bool anySourceRepair() const {
        return evidential_coherence || evidential_temporal ||
               geo_use_density || geo_use_incidence;
    }

    /// Number of sources currently enabled (0-4).
    int numEnabledSources() const {
        return (use_evidential ? 1 : 0) + (use_coherence ? 1 : 0) +
               (use_geometric ? 1 : 0) + (use_temporal ? 1 : 0);
    }

    /// Spatial uncertainty parameters
    double spatial_radius = 0.2;  ///< Neighborhood radius (meters)
    int min_neighbors = 3;        ///< Minimum neighbors for valid computation
    /// σ_s of the Gaussian distance weighting in the coherence vote,
    /// w_j = exp(−‖x_j−x_i‖²/2σ_s²). Nearby neighbours
    /// dominate the same-class vote; defaults to spatial_radius/2.
    double coherence_sigma = 0.1;

    /// Observation uncertainty coefficients
    double sigma_range = 0.5;
    double sigma_density = 0.3;
    double sigma_angle = 0.2;
    double max_density = 100.0;

    /// Geometric uncertainty. When true, use the multiplicative
    /// reliability form u^geo = 1 − exp(−r²/2σ_r²)·(ρ/ρ_max)·|cosθ|; when
    /// false, fall back to the additive σ-weighted sum.
    bool use_paper_geometric = true;
    double geo_range_sigma = 3.0;  ///< σ_r length scale (meters) in exp term
    
    /// Temporal tracking
    double temporal_resolution = 0.05;  ///< Spatial hash resolution
    int temporal_window = 10;           ///< Number of observations to track
    
    /**
     * @brief Validate that weights sum to 1.0
     */
    bool validateWeights() const {
        double sum = w_semantic + w_spatial + w_observation + w_temporal;
        return std::abs(sum - 1.0) < 0.001;
    }
    
    /**
     * @brief Normalize weights to sum to 1.0
     */
    void normalizeWeights() {
        double sum = w_semantic + w_spatial + w_observation + w_temporal;
        if (sum > 0) {
            w_semantic /= sum;
            w_spatial /= sum;
            w_observation /= sum;
            w_temporal /= sum;
        }
    }
};

// =============================================================================
// Gaussian Primitive Configuration
// =============================================================================

/**
 * @brief Configuration for Gaussian primitive construction
 */
struct PrimitiveConfig {
    /// Target number of primitives per frame
    int target_primitives = 128;
    
    /// Minimum points required to form a primitive
    int min_points_per_primitive = 5;
    
    /// Maximum points per primitive (for efficiency)
    int max_points_per_primitive = 1000;
    
    /// DST conflict threshold (high conflict may trigger splitting)
    double conflict_threshold = 0.3;
    
    /// Covariance regularization to prevent singularity
    double regularization = 0.001;
    
    /// Lambda for uncertainty weighting in clustering
    double uncertainty_weight_lambda = 1.0;
    
    /// K-means parameters
    int kmeans_max_iter = 100;
    double kmeans_tolerance = 1e-4;

    /// Reuse the previous frame's primitives as seeds for the next frame.
    /// This avoids full K-means rebuilds on every cloud while still emitting
    /// a fresh primitive set for the current observation.
    bool use_incremental_updates = true;

    /// Maximum association distance when matching new points to prior
    /// primitives during incremental updates.
    double incremental_max_distance = 0.5;

    /// Optional safety valve: force a full primitive rebuild every N clouds.
    /// Set to 0 to keep using the incremental path indefinitely.
    int full_rebuild_interval = 0;
    
    /// Cluster inside each predicted class instead of running one spatial
    /// K-Means over the whole cloud (E2-BKI Sec. IV-B: "class-partitioned"
    /// K-Means++). A single spatial K-Means lets a large ground cluster
    /// absorb the minority classes beside it, so their primitives never form.
    /// The per-class budget is target_primitives shared in proportion to each
    /// class's point count, with at least one cluster per class that has
    /// enough points. false = legacy spatial-only clustering (ablation).
    bool class_partitioned = true;

    /// Conflict-driven split (delta_max): a cluster whose
    /// DST conflict reaches conflict_threshold straddles a class boundary and
    /// is SPLIT into one primitive per member class (2-means along the
    /// principal axis when a single class is responsible) instead of being
    /// dropped. false reproduces the legacy drop filter, i.e. the paper's
    /// "w/o conflict-driven split" ablation row.
    bool split_on_conflict = true;

    /// How many times a conflicted cluster may be split again before its
    /// children are accepted as they are. Bounds the recursion; 0 disables
    /// re-splitting of the children.
    int max_split_depth = 2;

    /// Voxel size, in METRES, used to share the frame's cluster budget between
    /// classes by the SPACE each class occupies rather than by how many returns
    /// it produced. LiDAR density falls off with range, so a point-count share
    /// gives a sparse, spread-out class too few clusters; each of them then
    /// spans metres, and because the kernel's support half-width is
    /// l_j * sigma_i that one primitive smears its class across the map -
    /// which is why class-partitioned clustering on its own trades minority
    /// classes for the dominant ones instead of gaining outright.
    /// Measured on RELLIS-3D seq 00004 (Ouster, last.pth, 256 clusters),
    /// class-partitioned + conflict split:
    ///   point-count share   mIoU 0.266  Acc 0.647  0.83 M cells  343 ms/frame
    ///   volume share 0.2 m  mIoU 0.320  Acc 0.749  0.54 M cells  165 ms/frame
    /// every per-class IoU improves. 0 restores the point-count share.
    double budget_voxel = 0.2;

    /// Upper bound, in METRES, on a primitive's largest principal standard
    /// deviation. A cluster above it is halved along its principal axis until
    /// every part fits (or would fall below min_points_per_primitive). The
    /// kernel's support half-width is l_j * sigma_i with l_j itself growing
    /// with the cluster's trace, so an unbounded sigma makes a large cluster's
    /// influence grow superlinearly with its size and overwrite the small
    /// clusters beside it. 0 disables the cap (the historical behaviour).
    double max_extent = 0.0;

    /// Seed for the K-Means++ RNG. -1 keeps the legacy behaviour of seeding
    /// from std::random_device, which makes a run irreproducible (two
    /// RELLIS-3D seq 00004 runs differing only in the seed measured mIoU
    /// 0.270 vs 0.262); any value >= 0 is used verbatim and makes the whole
    /// benchmark run reproduce metric for metric.
    long long random_seed = -1;

    /// Number of semantic classes
    int num_classes = DEFAULT_NUM_CLASSES;
};

// =============================================================================
// Adaptive Kernel Configuration
// =============================================================================

/**
 * @brief Length-scale policy for the geometric factor's ℓ_j.
 *
 * METRIC   : the support is stated in METRES —
 *            reach = support_core_sigma·σ_max + max_support_radius — and ℓ_j
 *            is whatever Mahalanobis multiplier realises it. This is the
 *            default because it is what measures best on RELLIS-3D (see
 *            max_support_radius), and it is the only mode whose support is
 *            calibrated to the primitive's own size AND bounded in metres,
 *            like E²-BKI's ellipsoid support (Eq. 8).
 * ADAPTIVE : the paper's extent-adaptive length scale,
 *            ℓ_j = ℓ_min + (ℓ_max−ℓ_min)·(tr Σ_j / max_k tr Σ_k)^{1/3},
 *            still bounded by max_support_radius. Both factors of the metric
 *            reach ℓ_j·σ_i grow with the primitive here, so the cap is the
 *            binding constraint for anything but the smallest clusters.
 * FIXED    : ℓ_j ≡ length_scale_max for every primitive — the ablation that
 *            removes the extent dependence.
 */
enum class LengthScaleMode { ADAPTIVE, FIXED, METRIC };

/**
 * @brief Configuration for adaptive anisotropic kernel
 */
struct KernelConfig {
    /// Length scale bounds. NOTE: ℓ is a *Mahalanobis* multiplier (standard
    /// deviations of the FA-gated primitive covariance), not a distance in
    /// metres; max_support_radius below is what bounds the support in metres.
    double length_scale_min = 0.1;
    double length_scale_max = 0.5;

    /// Which ℓ_j the geometric factor uses (only when use_fa_gating is true;
    /// with FA gating off the legacy uncertainty-scaled ℓ is used instead).
    /// Measured on RELLIS-3D seq 00004 (Ouster, last.pth frames, whole
    /// sequence, all-queries): METRIC 0.333 mIoU / 0.782 Acc, ADAPTIVE with
    /// the same 0.5 m cap 0.285 / 0.680, ADAPTIVE uncapped 0.266 / 0.649.
    LengthScaleMode length_scale_mode = LengthScaleMode::METRIC;

    /// Hard cap on the Euclidean half-width of a primitive's influence, in
    /// metres, measured BEYOND the core support_core_sigma·σ (see below).
    /// E²-BKI's ellipsoid support is metric (ℓ·β·e^{1−u} ∈ [0.15, 0.408] m,
    /// Eq. 8), whereas HESFM's length scale is a Mahalanobis multiplier, so
    /// ℓ_j·σ_{j,i} grows with the primitive on both factors: a large cluster
    /// gets a bigger σ and, by the adaptive length scale, a bigger ℓ, and its reach
    /// grows roughly as size^{4/3} — a 2 m grass cluster reaches 8 m under
    /// ℓ∈[1,4] and overwrites the dirt patch beside it. This cap shrinks ℓ_j
    /// until max_i ℓ_j·√(Σ̃_j,ii) ≤ support_core_sigma·σ_max + max_support_radius,
    /// so the support keeps its shape and still covers the points the
    /// primitive was built from, but its halo is bounded in metres.
    /// 0 (or negative) disables the cap.
    ///
    /// Swept on RELLIS-3D seq 00004 at support_core_sigma = 1 (all-queries
    /// mIoU / Acc / map coverage): 0.2 → 0.311 / 0.708 / 90 %,
    /// 0.4 → 0.325 / 0.767, 0.5 → 0.333 / 0.782 / 98.5 %,
    /// 0.6 → 0.328 / 0.785, 1.0 → 0.322 / 0.793 / 99.8 %. The optimum is a
    /// plateau; 0.5 m (2.5 voxels at the 0.2 m benchmark resolution) is the
    /// mIoU peak and costs the least time.
    double max_support_radius = 0.5;

    /// Mahalanobis radius, in standard deviations of Σ̃, that the support
    /// always keeps whatever the metric cap says. Without it the cap shrinks a
    /// large cluster to a ball around its centroid and the map stops covering
    /// the cluster's own points (measured: map coverage 98.6 % → 85.4 % at a
    /// 0.5 m absolute cap). 0 makes max_support_radius an absolute cap on the
    /// whole support, i.e. a uniform metric support for every primitive.
    /// Swept at max_support_radius = 0.5 m: 0 → 0.318 mIoU, 0.5 → 0.328,
    /// 1.0 → 0.333, 1.5 → 0.325, 2.0 → 0.327, 3.0 → 0.319.
    double support_core_sigma = 1.0;

    /// Metric floor on the Euclidean half-width, in metres: ℓ_j is grown until
    /// the support reaches at least this far along its major axis, so a tight
    /// cluster — which the adaptive length scale gives the *smallest* multiplier to —
    /// still updates a local neighbourhood instead of falling between voxel
    /// centres. Applied after the cap; keep ≤ max_support_radius.
    /// 0 disables it (the AABB-only min_eucl floor still applies).
    double min_support_radius = 0.0;

    /// Uncertainty gating parameters
    double uncertainty_threshold = 0.7;  ///< Hard cutoff u_max (kernel=0 above this)
    double uncertainty_low = 0.3;        ///< Low uncertainty reference (legacy κ_unc)
    double gamma = 2.0;                  ///< Gating sharpness γ

    /// Soft onset τ_u of the paper κ_unc: the kernel is
    /// unattenuated for u ≤ τ_u and decays as exp(−γ(u−τ_u)²) above it.
    double uncertainty_onset = 0.3;

    /// Kernel of a Gaussian primitive (MapConfig::evidence "primitives" or "both"): "gated" pulls the
    /// covariance towards a sphere where its fractional anisotropy is low, "raw" keeps the ellipsoid
    /// (the shape of E2-BKI) and "sphere" replaces it by a sphere of the same mean extent.
    std::string shape = "gated";

    /// The three options below choose the covariance the LENGTH SCALE is computed from, not the shape.
    /// anisotropy_gate "fa" gates it by the fractional anisotropy, "planar" by Westin's planar
    /// coefficient 2 (l2 - l3) / l1, and "none" (or force_isotropic) uses the sphere of the same mean
    /// extent, so that a long primitive does not get a shorter reach. use_fa_gating false takes the
    /// raw covariance and also switches shape "gated" to the raw ellipsoid.
    bool use_fa_gating = true;
    std::string anisotropy_gate = "fa";
    bool force_isotropic = false;

    /// Sparse geometric kernel form. When true, use the paper's Wendland
    /// quintic κ_s(r)=(1−r)₊⁴(4r+1); when false, the legacy
    /// Gan et al. trigonometric sparse kernel.
    bool use_paper_sparse_kernel = true;

    /// Reachability kernel parameter
    double reachability_lambda = 1.0;

    /// Confidence weighting parameters
    double confidence_weight_beta = 2.0;
    double entropy_weight_gamma = 1.0;

    /// Traversable classes for reachability
    std::set<int> traversable_classes = DEFAULT_TRAVERSABLE_CLASSES;
};

// =============================================================================
// Semantic Map Configuration
// =============================================================================

/**
 * @brief Configuration for semantic map
 */
struct MapConfig {
    /// Frame IDs
    std::string frame_id = "map";
    std::string sensor_frame_id = "camera_color_optical_frame";
    
    /// Map resolution (voxel size in meters)
    double resolution = 0.05;
    
    /// Map origin (minimum corner)
    double origin_x = -10.0;
    double origin_y = -10.0;
    double origin_z = -0.5;
    
    /// Map dimensions (meters)
    double size_x = 20.0;
    double size_y = 20.0;
    double size_z = 3.0;
    
    /// Number of semantic classes
    int num_classes = DEFAULT_NUM_CLASSES;
    
    /// Log-odds bounds
    double log_odds_min = LOG_ODDS_MIN;
    double log_odds_max = LOG_ODDS_MAX;

    /// EMA decay applied to each cell's vacuity/conflict accumulators on its
    /// first touch per update() call, so the reported u(x)/δ(x) track recent
    /// scene conditions instead of a lifetime cumulative mean. 1.0 = no decay.
    double evidential_ema_decay = 0.9;

    /// What feeds the map: "points" (HESFM, every point through the range-following kernel below),
    /// "primitives" (Gaussian primitives in the manner of E2-BKI, also used by HELIX) or "both".
    std::string evidence = "primitives";

    /// What a cell keeps.
    ///   "opinion"  (HESFM) the kernel-weighted mean of the belief masses b = e / S and vacuities
    ///              u = K / S it was told. The label is the largest belief, the conflict is the
    ///              belief in the other classes, and seeing a cell often never hides a doubt.
    ///   "evidence" the kernel-weighted mean of the evidence e, the averaging fusion of subjective
    ///              logic. A point weighs by its strength S, so the probabilities are better calibrated
    ///              but rare classes, of which the network is less sure, lose votes. Points only.
    ///   "counts"   Dirichlet counts, alpha^c = dirichlet_prior + sum of kappa p^c (S-BKI, EBS).
    ///   "log_odds" clamped log-odds (the primitive map, also used by HELIX).
    std::string fusion = "log_odds";
    double dirichlet_prior = 1.0;

    /// The views of a cell are not independent: the same network looks at the same place again. n views whose
    /// errors correlate with rho count as n / (1 + (n - 1) rho) independent ones (the design effect), and the
    /// evidence of the mean opinion grows with this number, so u falls with every view, but never below the
    /// share that 1 / rho independent views leave. Views that contradict each other show as conflict.
    /// 1 = n views are worth one ("opinion" and "evidence").
    double view_correlation = 1.0;

    /// Base rate, what the vacuity of a cell falls back on. It decides the confidence b + a u of the label and
    /// the navigation risk, the label itself stays the largest belief.
    ///   "uniform" a = 1 / K, and 1 - risk_aversion for the traversable classes together.
    ///   "class"   the share of the class among the measured cells of the map. No label from outside is needed.
    ///   "shape"   (HESFM) the same share among the cells whose surface has the same shape, that is, whether the
    ///             measured points around the cell spread along a line, a plane or a volume, and the slope of
    ///             this line or plane in steps of 15 degrees.
    /// The last two need a cell with a vacuity, not "log_odds".
    std::string base_rate = "uniform";

    /// Range-following kernel. A sensor samples at a fixed angle, so the gap between its points
    /// grows with range: a point at range r reaches clamp(reach_slope * r, reach_min, reach_max)
    /// metres and its weight falls as (reach_min / reach)^reach_dilution. reach_min is at least 1.5
    /// cells, the smallest reach that always covers the neighbouring cell centres (so 0 means 1.5 cells),
    /// unless reach_max is smaller. A negative one switches the kernel off, so that a point tells only its
    /// own cell (the control).
    /// reach_slope 0 gives every point reach_min, the fixed length scale of S-BKI.
    double reach_min = 0.0;
    double reach_max = 1.0;
    double reach_slope = 0.04;
    double reach_dilution = 2.0;
    /// Points vote for their label only, instead of adding their class distribution (S-BKI).
    bool one_hot = false;

    /// Effective number of points (sum of kernel weights) that must have told a cell before the views
    /// and the costmap show it. A kernel reaches a little past the surface it was measured on, and
    /// query() still answers there. 0 shows every cell.
    double occupied_weight = 0.0;
    
    /// Prior probability (uniform: 1/num_classes)
    double prior_prob = 1.0 / DEFAULT_NUM_CLASSES;
    
    /// Maximum number of cells (memory limit)
    size_t max_cells = 1000000;
    
    /**
     * @brief Get grid dimensions
     */
    void getGridSize(int& nx, int& ny, int& nz) const {
        nx = static_cast<int>(std::ceil(size_x / resolution));
        ny = static_cast<int>(std::ceil(size_y / resolution));
        nz = static_cast<int>(std::ceil(size_z / resolution));
    }
    
    /**
     * @brief Check if position is within map bounds
     */
    bool isInBounds(const Vector3d& pos) const {
        return pos.x() >= origin_x && pos.x() < origin_x + size_x &&
               pos.y() >= origin_y && pos.y() < origin_y + size_y &&
               pos.z() >= origin_z && pos.z() < origin_z + size_z;
    }
    
    /**
     * @brief Convert position to grid indices
     */
    bool positionToIndex(const Vector3d& pos, int& ix, int& iy, int& iz) const {
        if (!isInBounds(pos)) return false;
        ix = static_cast<int>(std::floor((pos.x() - origin_x) / resolution));
        iy = static_cast<int>(std::floor((pos.y() - origin_y) / resolution));
        iz = static_cast<int>(std::floor((pos.z() - origin_z) / resolution));
        return true;
    }
    
    /**
     * @brief Convert grid indices to position (cell center)
     */
    Vector3d indexToPosition(int ix, int iy, int iz) const {
        return Vector3d(
            origin_x + (ix + 0.5) * resolution,
            origin_y + (iy + 0.5) * resolution,
            origin_z + (iz + 0.5) * resolution
        );
    }
};

// =============================================================================
// Navigation Configuration
// =============================================================================

/**
 * @brief Configuration for navigation costmap generation
 */
struct NavigationConfig {
    /// Height range for 2D costmap projection
    double costmap_height_min = 0.0;
    double costmap_height_max = 0.5;
    
    /// Cost values
    int8_t free_cost = 0;
    int8_t unknown_cost = -1;
    int8_t obstacle_cost = 100;
    
    /// Inflation parameters
    double inflation_radius = 0.3;
    double cost_scaling_factor = 10.0;
    
    /// Minimum confidence for cost assignment
    double min_confidence = 0.3;
    
    /// Traversable classes
    std::set<int> traversable_classes = DEFAULT_TRAVERSABLE_CLASSES;
};

// =============================================================================
// Functional Layer Configuration
// =============================================================================

/**
 * @brief Configuration for the continuous functional layer and the evidential
 *        costmap that replaces hand-coded class→cost tables.
 *
 * Class index sets follow SUN RGB-D 37-class ordering (see types.h).
 */
struct FunctionalConfig {
    /// Master enable. When false, the map falls back to the discrete
    /// affordance/class-cost logic (back-compatible behaviour).
    bool enable = true;

    /// Deployment environment: f_trav/f_obs everywhere;
    /// f_supp/f_door instantiated indoors only.
    Environment environment = Environment::INDOOR;

    /// Y_trav: classes a robot may drive over.
    std::set<int> traversable_classes = {1, 19};        // floor, floor_mat
    /// Y_obs: classes that elevate obstacle risk.
    std::set<int> obstacle_classes    = {0, 30};        // wall, person
    /// Y_supp: classes that can support placed objects.
    std::set<int> support_classes     = {6, 13, 11};    // table, desk, counter
    /// C_door: door object classes.
    std::set<int> door_classes        = {7};            // door

    /// Obstacle-risk weights.
    double lambda_u     = 0.3;   ///< λ_u  on vacuity
    double lambda_delta = 0.3;   ///< λ_δ  on conflict

    /// Share of the vacuity counted as risk under "opinion" fusion: cost = 1 - Bel(Y_trav)
    /// - (1 - risk_aversion) u. 1 treats the unknown as a hazard, 0 as free. With a MapConfig::base_rate
    /// from the map, the base rate of the traversable classes takes the place of 1 - risk_aversion.
    double risk_aversion = 0.5;

    /// Support-surface near-horizontal threshold τ_n on n_z.
    double normal_z_threshold = 0.9;

    /// Evidential costmap weights.
    double w_trav = 1.0;   ///< weight on (1 − f_trav)
    double w_obs  = 1.0;   ///< weight on f_obs
    double w_unc  = 0.5;   ///< weight on vacuity u
    double w_conf = 0.5;   ///< weight on (1 − confidence)
    double w_door = 1.0;   ///< weight on closed-door indicator

    /// Unified doorway-score weights (sum to 1).
    double w_door_sem  = 0.4;   ///< w_sem on Σ p^c (door classes)
    double w_door_trav = 0.3;   ///< w_trav on traversal evidence
    double w_door_geo  = 0.3;   ///< w_geo on geometric opening

    /// Doorway-state thresholds.
    double door_theta_thresh = 0.0873;  ///< τ_θ coplanarity angle (≈5°, radians)
    /// τ_d coplanarity distance (meters).  A closed leaf is NOT flush with its
    /// wall: it hangs inside the reveal, so its fitted plane sits a median
    /// 0.137 m (p75 0.157, max 0.219) from the wall plane on the 18 closed
    /// MultiScan leaves, and the reconstructed leaf is itself 0.063 m thick.
    /// The former default of 0.05 m was therefore below the physical scale of
    /// the quantity it bounds and only 4 of 27 leaves could pass it, which left
    /// the door-state test at chance.  Raised above the measured maximum.  Note the
    /// distance term buys nothing even so: τ_d = ∞ scores the same as the best
    /// finite cell, so this is a loose sanity bound, not a discriminator.
    /// Measured by scripts/benchmark/multiscan_door_eval.py.
    double door_dist_thresh  = 0.25;
    double door_vacuity_thresh = 0.7;   ///< U_door above which state is "unknown"
    double door_proximity    = 0.5;     ///< τ_prox door↔crossing match (meters)

    /// Geometric opening dimensions, meters.
    double door_width_min  = 0.7;
    double door_width_max  = 1.2;
    double door_height_min = 1.8;
    double door_height_max = 2.5;

    /// Derive n_z and the door state
    /// from the live map's own geometry: SemanticMap::update() fits a local
    /// plane by PCA over the measured neighbours of every support-class or
    /// door-class cell it touches. Only ever active when environment ==
    /// INDOOR; with it false the map keeps the legacy behaviour (n_z = 1, door
    /// state unknown), so the horizontality test and the closed-door cost term
    /// never fire.
    bool enable_doorway_reasoning = true;

    /// Radius of that local plane fit, in meters.
    double plane_fit_radius = 0.30;

    /// Minimum number of measured neighbour cells a plane fit needs. Below it
    /// the fit is declined and the legacy fallback applies. Never below 3.
    int plane_fit_min_cells = 6;
};

// =============================================================================
// Affordance Corridor Configuration (tractography)
// =============================================================================

/**
 * @brief Configuration for tractography-style affordance corridor extraction.
 */
struct CorridorConfig {
    bool enable = true;

    double step = 0.1;            ///< Integration step h (meters)
    int max_steps = 200;          ///< Maximum streamline samples per corridor
    double search_radius = 0.6;   ///< Radius for active-primitive neighborhood (m)

    /// Stopping rules.
    double fa_min = 0.15;         ///< Stop where mean FA falls below this
    double conflict_max = 0.6;    ///< Stop where conflict δ exceeds this (= δ_max)
    double f_trav_min = 0.3;      ///< Stop where traversability falls below this
    double angle_max = 0.785;     ///< Stop on turns sharper than this (≈45°, rad)

    /// Half-width ω = κ_ω √(λ̄₂) of the swept tube.
    double half_width_scale = 1.5;  ///< κ_ω
    double half_width_max = 1.5;    ///< clamp (meters)
};

// =============================================================================
// Exploration Configuration
// =============================================================================

/**
 * @brief Configuration for EMI-based exploration
 */
struct ExplorationConfig {
    /// Maximum exploration distance
    double max_distance = 10.0;
    
    /// Minimum information gain threshold
    double min_info_gain = 0.1;
    
    /// Maximum number of goals to generate
    int max_goals = 10;
    
    /// Sensor parameters for visibility
    double sensor_range = 6.0;
    double sensor_fov_horizontal = 1.2;  // radians (~69 degrees)
    double sensor_fov_vertical = 0.9;    // radians (~52 degrees)
    
    /// Safety constraints
    double min_obstacle_distance = 0.5;
    
    /// Utility weights
    double weight_info_gain = 1.0;
    double weight_distance = 0.3;
    double weight_uncertainty = 0.5;
    
    /// Frontier detection
    int min_frontier_size = 10;
};

// =============================================================================
// Processing Configuration
// =============================================================================

/**
 * @brief Configuration for processing pipeline
 */
struct ProcessingConfig {
    /// Publishing rates (Hz)
    double map_publish_rate = 2.0;
    double costmap_publish_rate = 5.0;
    double primitive_publish_rate = 10.0;
    
    /// Point cloud processing
    int downsample_factor = 2;
    double voxel_filter_size = 0.02;
    
    /// Threading
    int num_threads = 4;
    bool use_async_processing = true;
    
    /// Sensor parameters
    SensorModel sensor_model;
};

// =============================================================================
// Master Configuration
// =============================================================================

/**
 * @brief Master configuration containing all sub-configurations
 */
struct HESFMConfig {
    UncertaintyConfig uncertainty;
    PrimitiveConfig primitive;
    KernelConfig kernel;
    MapConfig map;
    NavigationConfig navigation;
    FunctionalConfig functional;
    CorridorConfig corridor;
    ExplorationConfig exploration;
    ProcessingConfig processing;
    
    /**
     * @brief Load configuration from ROS parameter server
     * @param nh NodeHandle with namespace
     */
    void loadFromROS(/* ros::NodeHandle& nh */);
    
    /**
     * @brief Save configuration to YAML file
     * @param filepath Path to output file
     */
    bool saveToYAML(const std::string& filepath) const;
    
    /**
     * @brief Load configuration from YAML file
     * @param filepath Path to input file
     */
    bool loadFromYAML(const std::string& filepath);
};

} // namespace hesfm

#endif // HESFM_CONFIG_H_
