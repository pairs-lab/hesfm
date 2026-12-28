/**
 * @file types.h
 * @brief Core type definitions for HESFM
 * @author Anonymous Authors
 * @date 2026
 * 
 * This file contains all fundamental data structures used throughout
 * the HESFM framework, including semantic points, Gaussian primitives,
 * semantic states, and configuration structures.
 */

#ifndef HESFM_TYPES_H_
#define HESFM_TYPES_H_

#include <Eigen/Core>
#include <Eigen/Dense>
#include <vector>
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <set>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <cstdint>

namespace hesfm {

// =============================================================================
// Eigen Type Aliases
// =============================================================================

using Vector2d = Eigen::Vector2d;
using Vector3d = Eigen::Vector3d;
using Vector4d = Eigen::Vector4d;
using VectorXd = Eigen::VectorXd;
using Matrix3d = Eigen::Matrix3d;
using Matrix4d = Eigen::Matrix4d;
using MatrixXd = Eigen::MatrixXd;
using Quaterniond = Eigen::Quaterniond;

// =============================================================================
// Constants
// =============================================================================

/// Default number of semantic classes (NYUv2 40-class)
constexpr int DEFAULT_NUM_CLASSES = 37;

/// Number of semantic classes for each dataset
constexpr int NYUV2_NUM_CLASSES   = 40;
constexpr int SUNRGBD_NUM_CLASSES = 37;

/// Maximum log-odds value to prevent overflow
constexpr double LOG_ODDS_MAX = 10.0;

/// Minimum log-odds value to prevent underflow
constexpr double LOG_ODDS_MIN = -10.0;

/// Small epsilon for numerical stability
constexpr double EPSILON = 1e-10;

/// NYUv2 class names (40 classes, indices 0-39, void excluded)
const std::vector<std::string> NYUV2_CLASS_NAMES = {
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table",
    "door", "window", "bookshelf", "picture", "counter", "blinds",
    "desk", "shelves", "curtain", "dresser", "pillow", "mirror",
    "floor_mat", "clothes", "ceiling", "books", "fridge",
    "television", "paper", "towel", "shower_curtain", "box",
    "whiteboard", "person", "night_stand", "toilet", "sink",
    "lamp", "bathtub", "bag", "otherstructure", "otherfurniture",
    "otherprop"
};

/// SUN RGB-D class names (37 classes, indices 0-36, void excluded)
/// Order matches ESANet CLASS_NAMES_ENGLISH[1:] (index 0 = void skipped)
const std::vector<std::string> SUNRGBD_CLASS_NAMES = {
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table",
    "door", "window", "bookshelf", "picture", "counter", "blinds",
    "desk", "shelves", "curtain", "dresser", "pillow", "mirror",
    "floor_mat", "clothes", "ceiling", "books", "fridge",
    "tv", "paper", "towel", "shower_curtain", "box",
    "whiteboard", "person", "night_stand", "toilet", "sink",
    "lamp", "bathtub", "bag"
};

/// NYUv2 class colors (RGB) — must match NYUv2ColorPalette.COLORS in semantic_segmentation_node.py
const std::vector<std::array<uint8_t,3>> NYUV2_CLASS_COLORS = {
    {128,128,128},{139,119,101},{244,164, 96},{255,182,193},{255,215,  0},
    {220, 20, 60},{255,140,  0},{139, 69, 19},{135,206,235},{160, 82, 45},
    {255,105,180},{  0,128,128},{210,180,140},{ 70,130,180},{188,143,143},
    {147,112,219},{222,184,135},{255,228,225},{192,192,192},{139,119,101},
    {128,  0,128},{245,245,245},{139, 90, 43},{173,216,230},{  0,  0,139},
    {255,255,224},{240,255,255},{176,224,230},{210,105, 30},{255,255,255},
    {255,  0,  0},{ 85,107, 47},{255,255,240},{176,196,222},{255,250,205},
    {224,255,255},{ 75,  0,130},{169,169,169},{105,105,105},{128,128,  0}
};

/// SUN RGB-D class colors (RGB) — must match SUNRGBDColorPalette.COLORS in semantic_segmentation_node.py
const std::vector<std::array<uint8_t,3>> SUNRGBD_CLASS_COLORS = {
    {119,119,119},{244,243,131},{137, 28,157},{150,255,255},{ 54,114,113},
    {  0,  0,176},{255, 69,  0},{ 87,112,255},{  0,163, 33},{255,150,255},
    {255,180, 10},{101, 70, 86},{ 38,230,  0},{255,120, 70},{117, 41,121},
    {150,255,  0},{132,  0,255},{ 24,209,255},{191,130, 35},{219,200,109},
    {154, 62, 86},{255,190,190},{255,  0,255},{152,163, 55},{192, 79,212},
    {230,230,230},{ 53,130, 64},{155,249,152},{ 87, 64, 34},{214,209,175},
    {170,  0, 59},{255,  0,  0},{193,195,234},{ 70, 72,115},{255,255,  0},
    { 52, 57,131},{ 12, 83, 45}
};

/// NYUv2 traversable class indices (floor=1, floor_mat=19)
const std::set<int> DEFAULT_TRAVERSABLE_CLASSES = {1, 19};

/// SUN RGB-D traversable class indices (floor=1, floor_mat=19)
const std::set<int> SUNRGBD_TRAVERSABLE_CLASSES = {1, 19};

// =============================================================================
// Affordance Types
// =============================================================================

/**
 * @brief Affordance categories for semantic classes
 *
 * Each semantic class maps to a set of affordances describing what
 * actions the robot can perform at/with that region.
 */
enum class AffordanceType : uint8_t {
    TRAVERSABLE   = 0,  ///< Robot can drive over this surface
    PLACEABLE     = 1,  ///< Robot can place objects on this surface
    OPENABLE      = 2,  ///< Robot can open this (door, drawer, fridge)
    SITTABLE      = 3,  ///< Object supports sitting (chair, sofa, bed)
    SUPPORTIVE    = 4,  ///< Structural support (wall, ceiling, column)
    CONTAINABLE   = 5,  ///< Can contain/store objects (cabinet, shelf, box)
    MANIPULABLE   = 6,  ///< Robot can pick up / move (bag, box, books, clothes)
    VIEWABLE      = 7,  ///< Information source (tv, whiteboard, picture, mirror)
    AVOIDABLE     = 8,  ///< Dynamic/dangerous, must avoid (person)
    NUM_AFFORDANCES = 9
};

/// Number of affordance types
constexpr int NUM_AFFORDANCE_TYPES = static_cast<int>(AffordanceType::NUM_AFFORDANCES);

/**
 * @brief Static lookup table: semantic class index -> bitset of affordances
 *
 * SUN RGB-D 37-class mapping. Each entry is a vector of AffordanceType values
 * that apply to that class. The index matches SUNRGBD_CLASS_NAMES.
 */
inline const std::vector<std::vector<AffordanceType>>& getDefaultAffordanceTable() {
    // Built once: every updated cell looks its class up here.
    static const std::vector<std::vector<AffordanceType>> built = [] {
    std::vector<std::vector<AffordanceType>> table(SUNRGBD_NUM_CLASSES);
    // 0: wall           -> SUPPORTIVE
    table[0]  = {AffordanceType::SUPPORTIVE};
    // 1: floor          -> TRAVERSABLE
    table[1]  = {AffordanceType::TRAVERSABLE};
    // 2: cabinet        -> CONTAINABLE, OPENABLE
    table[2]  = {AffordanceType::CONTAINABLE, AffordanceType::OPENABLE};
    // 3: bed            -> SITTABLE, PLACEABLE
    table[3]  = {AffordanceType::SITTABLE, AffordanceType::PLACEABLE};
    // 4: chair          -> SITTABLE
    table[4]  = {AffordanceType::SITTABLE};
    // 5: sofa           -> SITTABLE
    table[5]  = {AffordanceType::SITTABLE};
    // 6: table          -> PLACEABLE
    table[6]  = {AffordanceType::PLACEABLE};
    // 7: door           -> OPENABLE
    table[7]  = {AffordanceType::OPENABLE};
    // 8: window         -> SUPPORTIVE
    table[8]  = {AffordanceType::SUPPORTIVE};
    // 9: bookshelf      -> CONTAINABLE
    table[9]  = {AffordanceType::CONTAINABLE};
    // 10: picture       -> VIEWABLE
    table[10] = {AffordanceType::VIEWABLE};
    // 11: counter       -> PLACEABLE
    table[11] = {AffordanceType::PLACEABLE};
    // 12: blinds        -> (none)
    table[12] = {};
    // 13: desk          -> PLACEABLE
    table[13] = {AffordanceType::PLACEABLE};
    // 14: shelves       -> CONTAINABLE
    table[14] = {AffordanceType::CONTAINABLE};
    // 15: curtain       -> (none)
    table[15] = {};
    // 16: dresser       -> CONTAINABLE, OPENABLE, PLACEABLE
    table[16] = {AffordanceType::CONTAINABLE, AffordanceType::OPENABLE, AffordanceType::PLACEABLE};
    // 17: pillow        -> MANIPULABLE
    table[17] = {AffordanceType::MANIPULABLE};
    // 18: mirror        -> VIEWABLE
    table[18] = {AffordanceType::VIEWABLE};
    // 19: floor_mat     -> TRAVERSABLE
    table[19] = {AffordanceType::TRAVERSABLE};
    // 20: clothes       -> MANIPULABLE
    table[20] = {AffordanceType::MANIPULABLE};
    // 21: ceiling       -> SUPPORTIVE
    table[21] = {AffordanceType::SUPPORTIVE};
    // 22: books         -> MANIPULABLE
    table[22] = {AffordanceType::MANIPULABLE};
    // 23: fridge        -> CONTAINABLE, OPENABLE
    table[23] = {AffordanceType::CONTAINABLE, AffordanceType::OPENABLE};
    // 24: tv            -> VIEWABLE
    table[24] = {AffordanceType::VIEWABLE};
    // 25: paper         -> MANIPULABLE
    table[25] = {AffordanceType::MANIPULABLE};
    // 26: towel         -> MANIPULABLE
    table[26] = {AffordanceType::MANIPULABLE};
    // 27: shower_curtain -> (none)
    table[27] = {};
    // 28: box           -> CONTAINABLE, MANIPULABLE
    table[28] = {AffordanceType::CONTAINABLE, AffordanceType::MANIPULABLE};
    // 29: whiteboard    -> VIEWABLE
    table[29] = {AffordanceType::VIEWABLE};
    // 30: person        -> AVOIDABLE
    table[30] = {AffordanceType::AVOIDABLE};
    // 31: night_stand   -> PLACEABLE, CONTAINABLE
    table[31] = {AffordanceType::PLACEABLE, AffordanceType::CONTAINABLE};
    // 32: toilet        -> (none)
    table[32] = {};
    // 33: sink          -> (none)
    table[33] = {};
    // 34: lamp          -> (none)
    table[34] = {};
    // 35: bathtub       -> CONTAINABLE
    table[35] = {AffordanceType::CONTAINABLE};
    // 36: bag           -> CONTAINABLE, MANIPULABLE
    table[36] = {AffordanceType::CONTAINABLE, AffordanceType::MANIPULABLE};
    return table;
    }();
    return built;
}

/// Human-readable affordance names
inline const char* affordanceTypeName(AffordanceType t) {
    switch (t) {
        case AffordanceType::TRAVERSABLE:  return "traversable";
        case AffordanceType::PLACEABLE:    return "placeable";
        case AffordanceType::OPENABLE:     return "openable";
        case AffordanceType::SITTABLE:     return "sittable";
        case AffordanceType::SUPPORTIVE:   return "supportive";
        case AffordanceType::CONTAINABLE:  return "containable";
        case AffordanceType::MANIPULABLE:  return "manipulable";
        case AffordanceType::VIEWABLE:     return "viewable";
        case AffordanceType::AVOIDABLE:    return "avoidable";
        default:                           return "unknown";
    }
}

// =============================================================================
// Dynamic Object Status
// =============================================================================

/**
 * @brief Tracks dynamic status of a map cell over time
 *
 * Uses a sliding-window approach: stores the last N predicted classes
 * and timestamps to detect changes (dynamic objects) versus stable regions.
 */
struct DynamicObjectStatus {
    /// Has the cell's dominant class changed recently?
    bool is_dynamic = false;

    /// Number of class transitions detected in the observation window
    int transition_count = 0;

    /// Previous dominant class (for change detection)
    int previous_class = -1;

    /// Timestamp when the class last changed
    double last_transition_time = 0.0;

    /// Occupancy confidence: exponential moving average of occupancy observations
    /// 1.0 = always occupied, 0.0 = never occupied
    double occupancy_confidence = 0.0;

    /// Number of frames this cell was observed
    int observation_frames = 0;

    /// Number of frames this cell was occupied
    int occupied_frames = 0;

    // -------------------------------------------------------------------------
    // Methods
    // -------------------------------------------------------------------------

    /**
     * @brief Update dynamic status with a new observation
     * @param current_class   Predicted class from this frame
     * @param current_time    Current timestamp
     * @param transition_window  Time window for counting transitions (seconds)
     * @param ema_alpha       Exponential moving average smoothing factor
     */
    void update(int current_class, double current_time,
                double transition_window = 10.0, double ema_alpha = 0.1) {

        observation_frames++;

        // Detect class transition
        if (previous_class >= 0 && current_class != previous_class) {
            // Only count as transition if within the window
            if (current_time - last_transition_time < transition_window) {
                transition_count++;
            }
            last_transition_time = current_time;
        }

        // Mark dynamic if enough transitions observed
        // Threshold: 2+ transitions within the window
        is_dynamic = (transition_count >= 2);

        // Update occupancy confidence via EMA
        double occupied = (current_class >= 0) ? 1.0 : 0.0;
        occupancy_confidence = ema_alpha * occupied
                             + (1.0 - ema_alpha) * occupancy_confidence;

        previous_class = current_class;
    }

    /**
     * @brief Decay transition count over time (call periodically)
     */
    void decayTransitions(double current_time, double transition_window = 10.0) {
        if (current_time - last_transition_time > transition_window) {
            transition_count = std::max(0, transition_count - 1);
            if (transition_count < 2) {
                is_dynamic = false;
            }
        }
    }

    /**
     * @brief Reset dynamic status
     */
    void reset() {
        is_dynamic = false;
        transition_count = 0;
        previous_class = -1;
        last_transition_time = 0.0;
        occupancy_confidence = 0.0;
        observation_frames = 0;
        occupied_frames = 0;
    }
};

// =============================================================================
// Reachability Information
// =============================================================================

/**
 * @brief Reachability state for a map cell
 *
 * Tracks whether a cell is reachable by the robot, considering traversability
 * of surrounding cells and geometric constraints. Reachability influences the
 * adaptive kernel gating: unreachable areas receive lower update weight.
 */
struct ReachabilityInfo {
    /// Is this cell reachable from the robot's current position?
    bool is_reachable = false;

    /// Reachability probability [0, 1] — 1.0 = certainly reachable
    double probability = 0.5;

    /// Shortest traversable distance from robot (meters); INF if unreachable
    double distance = std::numeric_limits<double>::infinity();

    /// Timestamp of last reachability evaluation
    double last_evaluated = 0.0;

    /// Number of times this cell was evaluated as reachable
    int reachable_count = 0;

    /// Total number of reachability evaluations
    int evaluation_count = 0;

    void update(bool reachable, double dist, double current_time) {
        evaluation_count++;
        if (reachable) {
            reachable_count++;
            distance = std::min(distance, dist);
        }
        probability = static_cast<double>(reachable_count) / evaluation_count;
        is_reachable = (probability > 0.5);
        last_evaluated = current_time;
    }

    void reset() {
        is_reachable = false;
        probability = 0.5;
        distance = std::numeric_limits<double>::infinity();
        last_evaluated = 0.0;
        reachable_count = 0;
        evaluation_count = 0;
    }
};

// =============================================================================
// Affordance Bitset
// =============================================================================

/**
 * @brief Compact bitset encoding active affordances for a map cell.
 *
 * Packed into a uint16_t for memory efficiency (one bit per AffordanceType).
 */
struct AffordanceBitset {
    uint16_t bits = 0;

    bool has(AffordanceType t) const { return (bits >> static_cast<uint8_t>(t)) & 1; }
    void set(AffordanceType t)       { bits |= (1 << static_cast<uint8_t>(t)); }
    void clear(AffordanceType t)     { bits &= ~(1 << static_cast<uint8_t>(t)); }
    void clearAll()                  { bits = 0; }

    /// Populate from semantic class using the default affordance table
    void fromSemanticClass(int cls) {
        clearAll();
        const auto& table = getDefaultAffordanceTable();
        if (cls >= 0 && cls < static_cast<int>(table.size())) {
            for (auto aff : table[cls]) {
                set(aff);
            }
        }
    }

    /// Count number of active affordances
    int count() const {
        int c = 0;
        for (int i = 0; i < NUM_AFFORDANCE_TYPES; ++i)
            c += (bits >> i) & 1;
        return c;
    }
};

// =============================================================================
// Uncertainty Decomposition Structure
// =============================================================================

/**
 * @brief Multi-source uncertainty decomposition result
 * 
 * Contains individual uncertainty components and the weighted total:
 * U_total = w_sem*U_sem + w_spa*U_spa + w_obs*U_obs + w_temp*U_temp
 */
struct UncertaintyDecomposition {
    double semantic = 0.0;      ///< Evidential vacuity u^evi from F-EDL: U = K/S
    double spatial = 0.0;       ///< Coherence uncertainty u^coh (local consistency)
    double observation = 0.0;   ///< Geometric uncertainty u^geo (sensor model)
    double temporal = 0.0;      ///< Temporal uncertainty u^tem (cross-frame stability)
    double total = 0.0;         ///< Fused vacuity used downstream (DST or averaging)

    /// DST-fused vacuity. For four same-class simple
    /// support functions, Dempster's rule reduces to the product of the
    /// per-source ignorance masses: u = u^evi · u^coh · u^geo · u^tem.
    double fused_vacuity = 1.0;

    UncertaintyDecomposition() = default;

    UncertaintyDecomposition(double sem, double spa, double obs, double temp, double tot)
        : semantic(sem), spatial(spa), observation(obs), temporal(temp), total(tot),
          fused_vacuity(tot) {}
};

// =============================================================================
// Functional Attributes (HESFM functional layer)
// =============================================================================

/**
 * @brief Continuous functional attributes derived from the evidential state.
 *
 * Replaces the discrete class→affordance/cost tables of prior work. Each
 * attribute lies in [0,1] and is read directly from (p, u, δ) plus geometry:
 *  - traversable   : f_trav = Σ_{c∈Y_trav} p^c (1-u)(1-δ)
 *  - obstacle risk : f_obs  = Σ_{c∈Y_obs} p^c + λ_u u + λ_δ δ
 *  - support       : f_supp = 1[n_z>τ_n] Σ_{c∈Y_supp} p^c (1-u)
 *  - doorway       : f_door = w_sem Σ p^c + w_trav f^trav + w_geo f^geo
 */
struct FunctionalAttributes {
    double traversable = 0.0;   ///< f_trav  ∈ [0,1]
    double obstacle    = 0.0;   ///< f_obs   ∈ [0,1]
    double support     = 0.0;   ///< f_supp  ∈ [0,1]
    double doorway     = 0.0;   ///< f_door  ∈ [0,1]
    double confidence  = 0.0;   ///< c = 1 - u - δ ∈ [0,1]
};

// =============================================================================
// Geometric Plane and Doorway State (doorway reasoning)
// =============================================================================

/**
 * @brief Oriented plane π = (n, d) with implicit form nᵀx + d = 0.
 */
struct Plane {
    Vector3d normal = Vector3d::UnitZ();  ///< Unit normal n
    double d = 0.0;                       ///< Signed offset

    /// Signed distance of a point to the plane (nᵀx + d).
    double signedDistance(const Vector3d& x) const {
        return normal.dot(x) + d;
    }
};

/**
 * @brief Estimated traversal state of a detected door instance.
 */
enum class DoorState : uint8_t {
    OPEN    = 0,  ///< The leaf is turned against its wall or away from it
    CLOSED  = 1,  ///< The leaf is parallel to its wall and close to it
    UNKNOWN = 2   ///< No plane of leaf or wall, or too much vacuity to decide
};

inline const char* doorStateName(DoorState s) {
    switch (s) {
        case DoorState::OPEN:    return "open";
        case DoorState::CLOSED:  return "closed";
        default:                 return "unknown";
    }
}

// =============================================================================
// Affordance Corridor (tractography-style navigable structure)
// =============================================================================

/**
 * @brief A navigable corridor traced along principal axes of traversable
 *        primitives. The corridor is the tube
 *        swept about the centerline, with per-segment half-width and confidence.
 */
struct Corridor {
    /// Ordered centerline samples (world coordinates).
    std::vector<Vector3d> centerline;
    /// Half-width ω(s_k) = κ_ω √(λ̄₂) at each centerline sample (meters).
    std::vector<double> half_width;
    /// Confidence c(s_k) = 1 - u - δ at each centerline sample.
    std::vector<double> confidence;

    /// Number of samples on the centerline.
    size_t size() const { return centerline.size(); }
    /// Whether the corridor is long enough to be useful (>=2 samples).
    bool isValid() const { return centerline.size() >= 2; }
    /// Polyline arc length of the centerline (meters).
    double length() const {
        double L = 0.0;
        for (size_t i = 1; i < centerline.size(); ++i)
            L += (centerline[i] - centerline[i - 1]).norm();
        return L;
    }
};

// =============================================================================
// Semantic Point Structure
// =============================================================================

/**
 * @brief A single 3D point with semantic label and uncertainty information
 * 
 * Represents point-level semantic information before aggregation into
 * Gaussian primitives. Contains full uncertainty decomposition.
 */
struct SemanticPoint {
    /// 3D position in world/sensor frame
    Vector3d position = Vector3d::Zero();
    
    /// Predicted semantic class (0 to num_classes-1)
    int semantic_class = 0;

    /// Confidence for predicted class (replaces full class_probabilities vector).
    /// Background probability = (1 - semantic_confidence) / (num_classes - 1).
    /// Full distribution is materialized on demand in GaussianPrimitiveBuilder.
    float semantic_confidence = 0.9f;
    
    /// Evidence values from EDL (optional, for computing semantic uncertainty)
    std::vector<double> evidence;
    
    /// Multi-source uncertainty components
    double uncertainty_semantic = 1.0;
    double uncertainty_spatial = 1.0;
    double uncertainty_observation = 1.0;
    double uncertainty_temporal = 0.5;
    double uncertainty_total = 1.0;
    
    /// Depth value from sensor (meters)
    double depth = 0.0;
    
    /// RGB color
    uint8_t r = 0, g = 0, b = 0;
    
    /// Surface normal (if available)
    Vector3d normal = Vector3d::Zero();
    
    /// Is this point on a traversable surface?
    bool is_traversable = false;
    
    /// Timestamp of observation
    double timestamp = 0.0;
    
    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------
    
    SemanticPoint() = default;
    
    SemanticPoint(const Vector3d& pos, int cls, double unc = 1.0)
        : position(pos), semantic_class(cls), uncertainty_total(unc) {}
    
    // -------------------------------------------------------------------------
    // Utility Methods
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get confidence as 1 - uncertainty
     */
    double getConfidence() const {
        return 1.0 - uncertainty_total;
    }
    
    /**
     * @brief Get weight for aggregation (inverse uncertainty)
     */
    double getWeight(double lambda = 1.0) const {
        return 1.0 / (uncertainty_total + lambda * 0.1);
    }
    
    /**
     * @brief Check if point has valid data
     */
    bool isValid() const {
        return std::isfinite(position.x()) && 
               std::isfinite(position.y()) && 
               std::isfinite(position.z()) &&
               depth > 0.0;
    }
};

// =============================================================================
// Gaussian Primitive Structure
// =============================================================================

/**
 * @brief A Gaussian primitive aggregating multiple semantic points
 * 
 * Core representation in the hierarchical HESFM framework:
 * G = (μ, Σ, p, u) where μ=centroid, Σ=covariance, p=class probs, u=uncertainty
 */
struct GaussianPrimitive {
    /// Unique identifier
    uint32_t id = 0;
    
    /// Centroid position (mean of aggregated points)
    Vector3d centroid = Vector3d::Zero();
    
    /// Covariance matrix (3x3)
    Matrix3d covariance = Matrix3d::Identity() * 0.01;
    
    /// Predicted semantic class
    int semantic_class = 0;
    
    /// Aggregated class probability distribution (DST fusion result)
    std::vector<double> class_probabilities;
    
    /// Aggregated uncertainty (primitive vacuity u_j)
    double uncertainty = 1.0;

    /// DST conflict measure: K = Σ_{A∩B=∅} m1(A)*m2(B)
    double conflict = 0.0;

    /// Fractional anisotropy FA_j ∈ [0,1] of the covariance ellipsoid.
    /// FA→1 for needle/disk-like structure, FA→0 for a sphere.
    /// Set at build time by GaussianPrimitiveBuilder::computePrimitive.
    double fractional_anisotropy = 0.0;

    /// Continuous functional attributes f_j. Populated by the
    /// FunctionalLayer after the primitive's evidential state is known.
    FunctionalAttributes functional;

    /// Number of points aggregated
    int point_count = 0;
    
    /// Sum of point weights
    double total_weight = 0.0;
    
    /// Adaptive kernel length scale
    double length_scale = 0.1;
    
    /// Is this primitive from a dynamic object?
    bool is_dynamic = false;
    
    /// Reachability probability [0, 1]
    double reachability = 0.5;
    
    /// Affordance values (application-specific)
    std::vector<double> affordances;
    
    /// Timestamp of creation
    double timestamp = 0.0;
    
    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------
    
    GaussianPrimitive() = default;
    
    GaussianPrimitive(uint32_t id_, const Vector3d& cent, int cls)
        : id(id_), centroid(cent), semantic_class(cls) {}
    
    // -------------------------------------------------------------------------
    // Geometric Methods
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get eigenvalues of covariance matrix
     */
    Vector3d getEigenvalues() const {
        Eigen::SelfAdjointEigenSolver<Matrix3d> solver(covariance);
        return solver.eigenvalues();
    }
    
    /**
     * @brief Get eigenvectors as quaternion (orientation)
     */
    Quaterniond getOrientation() const {
        Eigen::SelfAdjointEigenSolver<Matrix3d> solver(covariance);
        Matrix3d R = solver.eigenvectors();
        // Ensure right-handed coordinate system
        if (R.determinant() < 0) {
            R.col(2) *= -1;
        }
        return Quaterniond(R);
    }
    
    /**
     * @brief Compute adaptive length scale based on covariance
     * l = l_min + (l_max - l_min) * (trace(Σ) / max_trace)^(1/3)
     */
    double computeAdaptiveLengthScale(double l_min, double l_max, double max_trace) const {
        double trace = covariance.trace();
        double ratio = std::pow(trace / std::max(max_trace, EPSILON), 1.0/3.0);
        return l_min + (l_max - l_min) * std::clamp(ratio, 0.0, 1.0);
    }
    
    /**
     * @brief Compute Mahalanobis distance to a point
     */
    double mahalanobisDistance(const Vector3d& point) const {
        Vector3d diff = point - centroid;
        Matrix3d cov_inv = (covariance + EPSILON * Matrix3d::Identity()).inverse();
        return std::sqrt(diff.transpose() * cov_inv * diff);
    }
    
    /**
     * @brief Get volume of the ellipsoid (4/3 * π * √det(Σ))
     */
    double getVolume() const {
        return (4.0 / 3.0) * M_PI * std::sqrt(std::max(covariance.determinant(), EPSILON));
    }

    // -------------------------------------------------------------------------
    // Diffusion-tensor analogues
    // -------------------------------------------------------------------------

    /**
     * @brief Fractional anisotropy of the covariance ellipsoid.
     *
     * FA = sqrt(3/2) · ‖λ − λ̄·1‖₂ / ‖λ‖₂ ∈ [0,1], with λ the eigenvalues
     * and λ̄ their mean. Measures how directional the primitive is:
     * FA→1 for a needle/disk, FA→0 for an isotropic sphere.
     */
    double computeFractionalAnisotropy() const {
        Vector3d lambda = getEigenvalues().cwiseMax(0.0);  // PSD: clamp tiny negatives
        double norm = lambda.norm();
        if (norm < EPSILON) return 0.0;
        double mean = lambda.sum() / 3.0;
        Vector3d dev = lambda - Vector3d::Constant(mean);
        double fa = std::sqrt(1.5) * dev.norm() / norm;
        return std::clamp(fa, 0.0, 1.0);
    }

    /**
     * @brief Fractional-anisotropy-gated covariance Σ̃.
     *
     * Pulls the eigenvalues toward their mean in proportion to (1−FA):
     *   λ̃_d = FA·λ_d + (1−FA)·λ̄,   Σ̃ = V Λ̃ Vᵀ.
     * A strongly structured primitive (FA→1) keeps its anisotropic shape; a
     * weakly structured one (FA→0) collapses to an isotropic sphere of equal
     * mean extent so evidence does not propagate along a spurious direction.
     *
     * @param fa Fractional anisotropy to gate with (use the cached field).
     */
    Matrix3d faGatedCovariance(double fa) const {
        Eigen::SelfAdjointEigenSolver<Matrix3d> solver(covariance);
        Vector3d lambda = solver.eigenvalues().cwiseMax(EPSILON);
        double mean = lambda.sum() / 3.0;
        Vector3d gated = fa * lambda + (1.0 - fa) * Vector3d::Constant(mean);
        gated = gated.cwiseMax(EPSILON);  // strictly positive definite
        const Matrix3d& V = solver.eigenvectors();
        return V * gated.asDiagonal() * V.transpose();
    }

    /// Convenience overload using the cached fractional_anisotropy field.
    Matrix3d faGatedCovariance() const { return faGatedCovariance(fractional_anisotropy); }

    /**
     * @brief Principal axis v_{j,1}: eigenvector of the largest eigenvalue.
     *
     * Used to seed/steer tractography-style affordance corridors.
     * SelfAdjointEigenSolver returns eigenvalues ascending, so the principal
     * direction is the last eigenvector column.
     */
    Vector3d principalAxis() const {
        Eigen::SelfAdjointEigenSolver<Matrix3d> solver(covariance);
        return solver.eigenvectors().col(2).normalized();
    }

    /// Second eigenvalue λ₂ (lateral extent), used for corridor half-width.
    double secondEigenvalue() const {
        Vector3d lambda = getEigenvalues();
        return std::max(lambda(1), 0.0);  // ascending order → middle value
    }

    // -------------------------------------------------------------------------
    // Semantic Methods
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get confidence (max probability)
     */
    double getConfidence() const {
        if (class_probabilities.empty()) return 0.0;
        return *std::max_element(class_probabilities.begin(), class_probabilities.end());
    }
    
    /**
     * @brief Get entropy of class distribution
     */
    double getEntropy() const {
        double entropy = 0.0;
        for (double p : class_probabilities) {
            if (p > EPSILON) {
                entropy -= p * std::log(p);
            }
        }
        return entropy;
    }
    
    /**
     * @brief Check if conflict is below threshold
     */
    bool isConsistent(double threshold = 0.3) const {
        return conflict < threshold;
    }
};

// =============================================================================
// Semantic State Structure
// =============================================================================

/**
 * @brief Extended semantic state for map cells
 * 
 * Uses log-odds representation for efficient Bayesian updates:
 * h_c = log(P(c) / P_prior(c))
 */
struct SemanticState {
    /// Log-odds values for each class
    VectorXd log_odds;
    
    /// Number of observations integrated
    int observation_count = 0;
    
    /// Timestamp of last update
    double last_update_time = 0.0;
    
    /// Is this cell associated with a dynamic object?
    bool is_dynamic = false;
    
    /// Reachability probability [0, 1]
    double reachability = 0.5;
    
    /// Affordance values
    std::vector<double> affordances;
    
    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------
    
    SemanticState(int num_classes = DEFAULT_NUM_CLASSES)
        : log_odds(VectorXd::Zero(num_classes)) {}
    
    // -------------------------------------------------------------------------
    // Methods
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get class probabilities via softmax
     */
    VectorXd getProbabilities() const {
        VectorXd exp_odds = log_odds.array().exp();
        return exp_odds / exp_odds.sum();
    }
    
    /**
     * @brief Get predicted class (argmax)
     */
    int getPredictedClass() const {
        int max_idx = 0;
        log_odds.maxCoeff(&max_idx);
        return max_idx;
    }
    
    /**
     * @brief Get prediction confidence
     */
    double getConfidence() const {
        return getProbabilities().maxCoeff();
    }
    
    /**
     * @brief Get entropy of distribution
     */
    double getEntropy() const {
        VectorXd probs = getProbabilities();
        double entropy = 0.0;
        for (int i = 0; i < probs.size(); ++i) {
            if (probs(i) > EPSILON) {
                entropy -= probs(i) * std::log(probs(i));
            }
        }
        return entropy;
    }
    
    /**
     * @brief Get maximum possible entropy (for normalization)
     */
    double getMaxEntropy() const {
        return std::log(static_cast<double>(log_odds.size()));
    }
    
    /**
     * @brief Get normalized entropy [0, 1]
     */
    double getNormalizedEntropy() const {
        return getEntropy() / getMaxEntropy();
    }
    
    /**
     * @brief Check if cell has been observed
     */
    bool isObserved() const {
        return observation_count > 0;
    }
    
    /**
     * @brief Reset state
     */
    void reset() {
        log_odds.setZero();
        observation_count = 0;
        last_update_time = 0.0;
        is_dynamic = false;
        reachability = 0.5;
        affordances.clear();
    }
};

// =============================================================================
// Map Cell Structure
// =============================================================================

/**
 * @brief A single cell in the semantic map
 */
/// Bijective voxel key for the map's cell table.
///
/// This is deliberately NOT a hash. The table was previously keyed by
/// hash_combine over (ix,iy,iz) and none of the lookups re-checked the index
/// afterwards, so two distinct voxels that collided silently shared one cell:
/// the later insert destroyed the earlier one, and a query for an unmapped
/// voxel could be answered by a cell belonging to somewhere else entirely.
/// Measured on a KITTI-360 map before this change, 2,352,816 distinct voxels
/// collapsed onto 2,130,289 keys (9.46 % colliding) and only 37 of the 64 bits
/// were ever set; a 0.4 m STONE map collided at 1.34 %. The rate grows with the
/// number of occupied voxels, so the biggest maps were the worst affected.
///
/// 21 bits per axis represent |index| < 2^20, i.e. +/- 209 km at 0.2 m and
/// +/- 52 km at 0.05 m. Key 0 is reserved for "position not in bounds", so the
/// packed value is offset by one.
inline std::size_t voxelKey(int ix, int iy, int iz) {
    constexpr std::int64_t kOff   = static_cast<std::int64_t>(1) << 20;
    constexpr std::int64_t kRange = static_cast<std::int64_t>(1) << 21;
    const std::int64_t x = static_cast<std::int64_t>(ix) + kOff;
    const std::int64_t y = static_cast<std::int64_t>(iy) + kOff;
    const std::int64_t z = static_cast<std::int64_t>(iz) + kOff;
    if (x < 0 || x >= kRange || y < 0 || y >= kRange || z < 0 || z >= kRange) {
        // Folding out-of-range indices onto a shared sentinel would reintroduce
        // exactly the aliasing this replaces, so it is fatal rather than quiet.
        throw std::out_of_range("hesfm::voxelKey: voxel index outside the "
                                "representable grid (|i| must be < 2^20)");
    }
    return static_cast<std::size_t>((x << 42) | (y << 21) | z) + 1u;
}

/**
 * @brief The conflict of a cell by source. The three parts sum to MapCell::conflict.
 *
 * The largest entry of a sum is at most the sum of the largest entries. So the conflict inside the points is
 * at most the conflict inside the frames, and this is at most the conflict of the cell. The two differences
 * arise between the points of a frame and between the frames.
 */
struct ConflictSources {
    float point = 0.0f;  ///< inside single points, the network itself hesitates between classes
    float space = 0.0f;  ///< between the points of one frame, as at the border of two objects
    float time = 0.0f;   ///< between frames, the place looked different from another view
};

struct MapCell {
    /// Grid indices
    int ix = 0, iy = 0, iz = 0;

    /// Center position in world frame
    Vector3d position = Vector3d::Zero();

    /// Semantic state
    SemanticState state;

    /// Navigation cost [-1=unknown, 0=free, 100=lethal]
    int8_t nav_cost = -1;

    /// Fused vacuity u(x) accumulated from the primitives that touched this
    /// cell (kernel-weighted, EMA across frames). 1.0 = fully uncertain.
    double vacuity = 1.0;

    /// Conflict mass δ(x) accumulated from the primitives.
    /// Rises at semantic boundaries.
    double conflict = 0.0;

    /// The conflict by source. Only points fill it, the conflict that primitives bring counts as time.
    ConflictSources sources;

    /// Continuous functional attributes f(x), derived from the
    /// evidential state (p, u, δ) by the FunctionalLayer during map update.
    FunctionalAttributes functional;

    /// Local surface normal, from the scatter of the measured points around
    /// the cell (MapConfig::base_rate "shape"), or fitted by PCA to the measured
    /// cells of its neighbourhood during the map update. Oriented into the +z
    /// hemisphere, so n_z = surface_normal.z() ∈ [0,1] is exactly the
    /// horizontality measure 1[n_z > τ_n] of the support-surface test. Meaningful
    /// only when surface_normal_valid; otherwise the map falls back to the
    /// permissive n_z = 1 and this stays at its default.
    Vector3d surface_normal = Vector3d::UnitZ();
    bool surface_normal_valid = false;

    /// Door traversal state, cached so publishers can expose
    /// it without refitting planes. Stays UNKNOWN unless the cell's predicted
    /// class is a door class, plane fits succeeded for both the door patch and
    /// its supporting wall, and the local vacuity is at or below U_door — an
    /// UNKNOWN door is NOT a closed one and adds no cost.
    DoorState door_state = DoorState::UNKNOWN;

    /// Kernel-weighted EMA accumulators for the fused vacuity and conflict.
    /// On a cell's first touch per SemanticMap::update() call, all three are
    /// multiplied by MapConfig::evidential_ema_decay before the new frame's
    /// contributions are added, so vacuity_acc/weight_acc and conflict_acc/weight_acc
    /// track recent scene conditions (weight_acc stays bounded by the geometric series).
    /// These means are the reported vacuity and conflict under "log_odds". The other
    /// fusions report the opinion that SemanticMap derives from the sums and the views.
    double vacuity_acc = 0.0;
    double conflict_acc = 0.0;
    double weight_acc = 0.0;

    /// Kernel-weighted sums of the conflict inside the points and of the conflict inside the frames, which
    /// give the sources of the conflict. They fade like the accumulators above.
    double point_conflict = 0.0, frame_conflict = 0.0;

    /// Number of frames that told the cell something. It fades like the accumulators above.
    double views = 0.0;

    /// Kernel-weighted number of measured points around the cell, and sums of the offset d from every point
    /// to the centre and of d d^T (n, x, y, z, xx, xy, xz, yy, yz, zz), kept for MapConfig::base_rate "shape".
    std::array<double, 10> scatter{};

    /// A point was measured inside the cell. The others are filled by the kernel and say nothing about how
    /// common a class is or where a surface lies. In a map of primitives, every cell that one reached counts.
    bool measured = false;

    /// Shape and label of the cell as an index into the class shares of the map, -1 = not settled yet, and
    /// where the cell is counted there, -1 = nowhere.
    int place = -1, counted = -1;

    /// In the list of SemanticMap::popDirtyViews().
    bool dirty = false;

    /// Kernel-weighted sum of the class evidence the cell was told: belief masses under "opinion"
    /// fusion, evidence under "evidence", class probabilities under "counts" (empty under "log_odds"). finalizeCell() derives
    /// p, u and the conflict from it and stores log p as the log-odds, so p = softmax(log_odds).
    VectorXd belief;

    /// Extended functional attributes (HESFM innovation #4)
    DynamicObjectStatus dynamic_status;
    ReachabilityInfo reachability;
    AffordanceBitset affordances;

    // -------------------------------------------------------------------------
    // Constructors
    // -------------------------------------------------------------------------

    MapCell(int num_classes = DEFAULT_NUM_CLASSES) : state(num_classes) {}

    MapCell(int x, int y, int z, int num_classes = DEFAULT_NUM_CLASSES)
        : ix(x), iy(y), iz(z), state(num_classes) {}

    // -------------------------------------------------------------------------
    // Methods
    // -------------------------------------------------------------------------

    /**
     * @brief Check if cell is traversable
     */
    bool isTraversable(const std::set<int>& traversable_classes = DEFAULT_TRAVERSABLE_CLASSES) const {
        if (!state.isObserved()) return false;
        int pred_class = state.getPredictedClass();
        return traversable_classes.count(pred_class) > 0;
    }

    /**
     * @brief Check if cell is an obstacle
     *
     * Threshold-based on nav_cost so it works for both the legacy binary
     * {0,100} costmap and the continuous evidential cost in [0,100], where
     * exactly 100 is rarely produced.
     */
    bool isObstacle(double confidence_threshold = 0.5,
                    int8_t cost_threshold = 50) const {
        if (!state.isObserved()) return false;
        return state.getConfidence() >= confidence_threshold &&
               nav_cost >= cost_threshold;
    }

    /**
     * @brief Update extended functional attributes from current semantic state
     */
    void updateFunctionalAttributes(double current_time) {
        int pred_class = state.getPredictedClass();
        // Update dynamic status
        dynamic_status.update(pred_class, current_time);
        // Update affordance bitset from predicted class
        affordances.fromSemanticClass(pred_class);
    }

    /**
     * @brief Get hash key for map storage
     */
    size_t getHash() const { return voxelKey(ix, iy, iz); }
};

// =============================================================================
// Sensor Model Structure
// =============================================================================

/**
 * @brief Sensor observation model parameters
 */
struct SensorModel {
    /// Maximum reliable range (meters)
    double max_range = 6.0;
    
    /// Minimum range (meters)
    double min_range = 0.1;
    
    /// Range measurement standard deviation
    double range_sigma = 0.02;
    
    /// Angular measurement standard deviation
    double angular_sigma = 0.01;
    
    /// Radius for local density computation
    double density_radius = 0.1;
    
    /// Maximum expected point density
    double max_density = 100.0;
    
    /// Coefficients for observation uncertainty
    double sigma_range = 0.5;
    double sigma_density = 0.3;
    double sigma_angle = 0.2;
    
    /// Camera intrinsics
    double fx = 386.0;
    double fy = 386.0;
    double cx = 320.0;
    double cy = 240.0;
    int width = 640;
    int height = 480;
};

// =============================================================================
// Exploration Goal Structure
// =============================================================================

/**
 * @brief Exploration goal based on Extended Mutual Information
 */
struct ExplorationGoal {
    /// Goal position
    Vector3d position = Vector3d::Zero();
    
    /// Goal orientation (viewing direction)
    Quaterniond orientation = Quaterniond::Identity();
    
    /// Extended Mutual Information value
    double emi_value = 0.0;
    
    /// Expected information gain
    double expected_info_gain = 0.0;
    
    /// Uncertainty reduction potential
    double uncertainty_reduction = 0.0;
    
    /// Distance from current robot position
    double distance = 0.0;
    
    /// Overall utility score
    double utility_score = 0.0;
    
    /// Rank among candidates (1 = best)
    int rank = 0;
    
    /// Is this goal reachable?
    bool is_reachable = true;
    
    /// Is this goal still valid?
    bool is_valid = true;
    
    /// Frontier ID (if applicable)
    int frontier_id = -1;
    
    /// Number of unknown cells visible
    int num_unknown_visible = 0;
    
    /**
     * @brief Compare by utility (for sorting)
     */
    bool operator<(const ExplorationGoal& other) const {
        return utility_score > other.utility_score; // Higher is better
    }
};

} // namespace hesfm

#endif // HESFM_TYPES_H_