/**
 * @file ssmi_policy.h
 * @brief SSMI exploration baseline for the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * Re-implementation of SSMI from the paper:
 *   A. Asgharivaskasi and N. Atanasov, "Semantic OcTree Mapping and Shannon
 *   Mutual Information Computation for Robot Exploration", IEEE Transactions
 *   on Robotics 39(3), 2023 (arXiv 2112.04063).
 * The released code (github.com/ExistentialRobotics/SSMI, BSD-2) was read for
 * its defaults and conventions only; no code is copied from it.
 *
 * Map. Every 0.1 m voxel of the free-space layer (PlannerLayers::occupancy)
 * gets SSMI's multi-class log-odds vector chi = [0, chi_1, chi_2, chi_3,
 * chi_o]: the free class is the pivot, three slots hold the three most likely
 * classes and the last one lumps the others (SSMI stores three classes).
 *   - voxel never touched by a ray: chi_k = -0.1 for every slot (SSMI's
 *     LOGINIT, Semantics.h);
 *   - touched voxel, occupancy log-odds L: s(L) = 9.21 L / |L_min| for L < 0
 *     and 9.21 L / L_max for L >= 0 maps our clamp [L_min, L_max] = [-2, 3.5]
 *     onto SSMI's +-9.21 = logit(0.9999) (raw L would make free space
 *     semi-opaque: p_occ(-2) = 0.12 per voxel);
 *       * with HESFM surface cells (0.05 m) inside the voxel: chi_k =
 *         clamp(s(L) + log P_k, +-9.21), P = the mean class PMF of those
 *         cells (top-3 + the rest, MapSnapshot::class_top3) reduced to its
 *         own top-3 + others; an occupied voxel thus borrows the PMF of the
 *         surface cells in it;
 *       * else every slot s(L) - log 4 (SSMI's occupancy-only node,
 *         SemanticOcTree.hxx get_ray_RLE).
 *   A voxel the free-space layer does not know stays unknown even if a HESFM
 *   cell lies in it (the kernel can spread evidence there; SSMI only gives
 *   semantics to a voxel a ray reached).
 *
 * Information of one ray. The inverse observation increments are the
 * released defaults: a hit of slot k adds [0, phi, ..., psi at k, ..., phi],
 * a pass adds [0, phi, phi, phi, phi], psi = 1.0, phi = -0.1. f(phi, h) =
 * log(1'e^h / 1'e^(phi + h)) + phi' softmax(phi + h) (Eq. 13). A ray of the
 * camera (range_min to range_max along the ray) is run-length encoded over
 * the voxels it crosses (SRLE, Def. 3: consecutive voxels with an identical
 * chi form one run) and its information is the closed form of Prop. 3 /
 * Eq. 15, with the limit form when 1 - pi_0 < 1e-8. Voxels closer than
 * range_min are not part of the ray (the camera returns nothing there).
 *
 * Information of a move (Eq. 16): the sum over the rays (a rays_h x rays_v
 * pixel grid over the full frustum of the camera, 64 x 48 = 3072 by
 * default) and over the frames the executor will take along the move: one
 * at every tick of the mission clock (frame_period) while the robot moves
 * evenly over the motion time, as the executor does, plus the goal frame.
 * Like the released planner, overlapping rays are not removed.
 *
 * Candidates (Alg. 1; released planner): the voxels of the flight band
 * (z_flight +- band) are projected onto a 2D grid of frontier_res (0.5 m):
 * a cell is occupied if one of its voxels is, else free if one is free, else
 * unknown. Free space is closed (2 dilations + 2 erosions, 3 x 3 cross), the
 * robot's circumscribed disc is cleared, frontier cells are free cells with
 * an unknown 4-neighbour, the frontier mask is closed (2 + 2), and every
 * contour (OpenCV findContours, RETR_LIST, CHAIN_APPROX_NONE) with at least
 * min_contour points gives one goal: the contour point nearest the contour
 * mean, yaw = bearing from the robot. The path to it runs through known free
 * space only, on the same projection at the 0.1 m voxel size (8-connected,
 * Euclidean step cost, disc footprint of footprint m); the goal is reached
 * within goal_tolerance of the frontier point (default: the released delta,
 * ceil(footprint / 0.5 m) + 1 = 2 cells of the 0.5 m map = 1.0 m) and the
 * goal pose is the end of the path; paths of min_path m or less are dropped.
 *
 * Selection (Eq. 3): score = I / J with J = the path length (cost=length,
 * the paper's choice) or our clock time of the motion (cost=time); the
 * candidates are returned by decreasing score (the executor tries them in
 * order). select=release is the released planner as a sensitivity row: its
 * f (the 5 x 5 softmax divided by the row sums broadcast along the columns,
 * semantic_exploration_node.py compute_f), the goal frame only (skip_pose
 * 1000), score = I / (0.1 + poses) and the MINIMUM score first (line 258).
 *
 * After the last frontier (after=random|stop, default random): the released
 * planner flies to a random free pose when no frontier path exists
 * (get_failsafe_path); here the candidates of the benchmark's random walk
 * follow the frontier goals, as nearest_frontier after=random does.
 *
 * --policy-set keys: select=paper|release, cost=length|time, min_contour=,
 * frontier_res=, band=, footprint=, goal_tolerance=, min_path=, rays=<h>x<v>,
 * psi=, phi=, ray_cutoff=, after=random|stop.
 */

#ifndef HESFM_HELIX_SIM_SSMI_POLICY_H
#define HESFM_HELIX_SIM_SSMI_POLICY_H

#include "helix_sim/baselines.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/policies.h"

#include <Eigen/Core>

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace helix_sim {
namespace ssmi {

// =============================================================================
// Information kernel (paper Sec. V and VI)
// =============================================================================

constexpr int kMaxSlots = 8;            ///< class slots a kernel accepts
constexpr int kSlots = 4;               ///< SSMI: 3 stored classes + others
constexpr double kClampLogOdds = 9.21;  ///< logit(0.9999), SSMI's clamp
constexpr double kUnknownSlot = -0.1;   ///< SSMI's LOGINIT
/// Below this 1 - pi_0 the run sums of Prop. 3 use their limit form.
constexpr double kLimitForm = 1e-8;

/// Inverse observation increments (released defaults, octomap_generator.yaml).
struct Increments {
    double psi = 1.0;   ///< the observed class of a hit
    double phi = -0.1;  ///< every other class of a hit, and every class of a pass
};

/// Which f the kernel uses.
enum class Kernel {
    PAPER,    ///< Eq. 13
    RELEASE,  ///< released compute_f: softmax rows divided by the broadcast row sums
};

/// The increment of a hit of `slot` (1..slots), or of a pass (slot 0):
/// `out` gets slots + 1 values, out[0] = 0.
void increment(int slot, int slots, const Increments& inc, double* out);

/// f(phi, h) of Eq. 13 for vectors of `dim` entries (= KL(softmax(phi + h) ||
/// softmax(h)) >= 0).
double fPaper(const double* phi, const double* h, int dim);

/// The released f for every increment row at once: out[j], j = 0..slots-1,
/// for a hit of slot j + 1, out[slots] for a pass.
void fRelease(const double* chi, int slots, const Increments& inc, double* out);

/// What the closed form needs of one voxel (one SRLE run).
struct CellTerms {
    int slots = kSlots;
    double pi[kMaxSlots + 1] = {};     ///< softmax(chi)
    double one_minus_pi0 = 0.0;        ///< 1 - pi[0], without cancellation
    double log_pi0 = 0.0;              ///< log pi[0]
    double f_hit[kMaxSlots] = {};      ///< f of a hit of slot k + 1
    double f_free = 0.0;               ///< f of a pass
};

/// `chi` has slots + 1 entries with chi[0] = 0.
CellTerms cellTerms(const double* chi, int slots, const Increments& inc,
                    Kernel kernel = Kernel::PAPER);

/// Prop. 3 / Eq. 15 accumulated run by run along a ray.
class RayInformation {
public:
    /// Add a run of `width` voxels with the same log-odds.
    void add(const CellTerms& terms, int width);
    double value() const { return total_; }
    /// prod pi_0^w of the runs so far: the probability the ray passes them.
    double pass() const { return pass_; }

private:
    double total_ = 0.0;
    double pass_ = 1.0;  ///< a_0 of the release
    double free_ = 0.0;  ///< sum_j w_j f(free, chi_j): b_0
};

/// sum_{j<w} q^j and sum_{j<w} j q^j for q = pi_0 (exact closed forms, limit
/// form below kLimitForm).
void runSums(const CellTerms& terms, int width, double& s0, double& s1);

/// One run of a semantic run-length encoding: (width, chi).
using Run = std::pair<int, std::vector<double>>;

/// Information of one ray from its SRLE (Prop. 3), every chi of slots + 1.
double rayInformationSrle(const std::vector<Run>& runs, int slots, const Increments& inc,
                          Kernel kernel = Kernel::PAPER);

/// Information of one ray cell by cell (Eq. 13, the brute force).
double rayInformationCells(const std::vector<std::vector<double>>& cells, int slots,
                           const Increments& inc, Kernel kernel = Kernel::PAPER);

// =============================================================================
// Map -> log-odds (file header)
// =============================================================================

/// s(L): our occupancy log-odds clamp [lo, hi] (lo < 0 < hi) onto +-9.21.
double scaleOccupancy(double log_odds, double lo, double hi);

/// Unknown voxel: [0, -0.1, ...].
void unknownChi(int slots, double* chi);

/// Occupancy-only voxel: every slot s - log(slots).
void occupancyChi(double s, int slots, double* chi);

/// Voxel with a class PMF `pmf` (slots entries, summing to 1): chi_k =
/// clamp(s + log pmf_k, +-9.21).
void semanticChi(double s, const double* pmf, int slots, double* chi);

}  // namespace ssmi

// =============================================================================
// Policy
// =============================================================================

enum class SsmiSelect {
    PAPER,    ///< Eq. 13 f, frames along the move, max I / J
    RELEASE,  ///< released planner: broadcast f, goal frame, min I / (0.1 + poses)
};

enum class SsmiCost {
    LENGTH,  ///< J = path length (Eq. 3 with the paper's choice)
    TIME,    ///< J = plan_time + goal_overhead + length / speed + turn / yaw_rate
};

struct SsmiConfig {
    SsmiSelect select = SsmiSelect::PAPER;
    SsmiCost cost = SsmiCost::LENGTH;
    ssmi::Increments increments;
    int min_contour = 20;             ///< released min_frontier_size
    double frontier_res = 0.5;        ///< [m] the released 2D map (octree leaf 0.5 m)
    double band = 0.3;                ///< [m] half height of the flight band
    double footprint = 0.24;          ///< [m] disc footprint radius (released tricky_circle)
    /// [m] the path may end this far from the frontier point; < 0: the
    /// released delta (mask radius on the frontier grid, 1.0 m at 0.5 m).
    double goal_tolerance = -1.0;
    double min_path = 0.2;            ///< [m] shorter paths are dropped (released planner)
    int rays_h = 64;                  ///< rays across the frustum
    int rays_v = 48;                  ///< rays down the frustum
    /// A ray stops once the probability that it passes the runs so far is
    /// below this (what is left is at most this times a few nat).
    double ray_cutoff = 1e-12;
    AfterFrontiers after = AfterFrontiers::RANDOM;
    RandomPolicyConfig random;        ///< the random walk of after=random

    // ---- protocol (from the simulator configuration) ----
    CameraModel camera;
    double z_flight = 1.2;
    double goal_overhead = 0.0;       ///< [s]
    double speed = 0.5;               ///< [m/s]
    double yaw_rate = 0.6;            ///< [rad/s]
    double plan_time = 2.0;           ///< [s]
    double frame_period = 0.0;        ///< [s] > 0: frames in time
    double frame_spacing = 0.5;       ///< [m] frames in distance (frame_period 0)
};

/// The protocol part of an SsmiConfig from a simulator configuration.
void ssmiProtocolFrom(const SimConfig& config, SsmiConfig& out);

/// One frontier candidate of a planning step.
struct SsmiCandidate {
    int contour = -1;              ///< index in the contour list
    int contour_points = 0;
    Eigen::Vector2d frontier = Eigen::Vector2d::Zero();  ///< contour point nearest the mean
    Eigen::Vector2d goal = Eigen::Vector2d::Zero();      ///< end of the path
    double yaw = 0.0;              ///< bearing robot -> frontier point
    bool reachable = false;
    std::vector<Eigen::Vector2d> path;  ///< robot first
    double length = 0.0;           ///< [m]
    double motion_time = 0.0;      ///< [s] plan_time + goal_overhead + length / speed + turn / yaw_rate
    int frames = 0;                ///< frames scored
    double information = 0.0;      ///< [nat] I
    double cost = 0.0;             ///< J
    double score = 0.0;            ///< I / J (release: I / (0.1 + poses))
};

/// What one planning step found.
struct SsmiPlanInfo {
    std::size_t band_voxels = 0;
    int grid_w = 0, grid_h = 0;              ///< frontier grid [cells]
    int frontier_cells = 0;                  ///< after the closing
    int contours = 0;
    int contours_kept = 0;                   ///< with >= min_contour points
    double goal_tolerance = 0.0;             ///< [m] used in this step
    int unreachable = 0;                     ///< no path through known free space
    /// [m] for each unreachable candidate: frontier point -> nearest reached cell.
    std::vector<double> unreachable_gaps;
    int too_short = 0;                       ///< path <= min_path
    int scored = 0;
    int frames_scored = 0;
    long long rays_cast = 0;
    long long runs = 0;                      ///< SRLE runs over all rays
    long long voxels = 0;                    ///< voxels crossed over all rays
    std::size_t table_entries = 0;           ///< distinct log-odds vectors used
    std::size_t semantic_voxels = 0;         ///< voxels with a class PMF in the table box
    /// Why no frontier goal was offered ("" when one was): no_layers,
    /// no_free_or_unknown, no_frontier_cells, no_contour_with_min_points,
    /// no_reachable_candidate.
    std::string no_goal_reason;
};

class SsmiPolicy : public Policy {
public:
    explicit SsmiPolicy(const SsmiConfig& config);

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return "ssmi"; }
    void onCycle(const CycleFeedback& feedback) override;
    std::string describeJson() const override;
    std::string cycleJson() const override;

    /// The frontier candidates of a planning step, best first (unreachable and
    /// too short ones are left out). `info` gets what the step found.
    std::vector<SsmiCandidate> rank(const PolicyInput& input, SsmiPlanInfo* info = nullptr) const;

    const SsmiConfig& config() const { return config_; }
    const std::vector<SsmiCandidate>& lastCandidates() const { return candidates_; }
    const SsmiPlanInfo& lastInfo() const { return info_; }

private:
    SsmiConfig config_;
    std::vector<Eigen::Vector3d> rays_;  ///< unit rays, sensor frame
    std::vector<SsmiCandidate> candidates_;
    SsmiPlanInfo info_;
    int executed_ = -1;
    int random_goals_ = 0;
    std::vector<std::string> examined_;
    // ---- counters of the episode ----
    AfterCounters after_;
    std::array<int, 4> rejected_{{0, 0, 0, 0}};  ///< frontier goals by RejectReason
    std::vector<std::pair<std::string, int>> no_goal_;  ///< reason -> plans
    long long candidates_total_ = 0;
    long long frames_total_ = 0;
};

std::unique_ptr<Policy> makeSsmiPolicy(const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_SSMI_POLICY_H
