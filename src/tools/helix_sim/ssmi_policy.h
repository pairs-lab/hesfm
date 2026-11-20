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
 * its defaults and conventions only; no code is copied from it, only values:
 * its default parameters and the hull vertices of its default footprint
 * (tricky_circle, footprint_points.py).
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
 *       * a voxel that was hit (a planning step of the episode saw it with
 *         L > occupied_threshold; SSMI sets a node's semantics at its first
 *         hit and keeps them under free updates) and has HESFM surface cells
 *         (0.05 m) inside it: chi_k = clamp(s(L) + log P_k, +-9.21), P = the
 *         mean class PMF of those cells (top-3 + the rest,
 *         MapSnapshot::class_top3) reduced to its own top-3 + others;
 *       * else every slot s(L) - log 4 (SSMI's node without semantics,
 *         SemanticOcTree.hxx get_ray_RLE), also for a free voxel where the
 *         HESFM kernel spread class evidence.
 *   A voxel the free-space layer does not know stays unknown even if a HESFM
 *   cell lies in it.
 *
 * Information of one ray. The inverse observation increments are the
 * released defaults: a hit of slot k adds [0, phi, ..., psi at k, ..., phi],
 * a pass adds [0, phi, phi, phi, phi], psi = 1.0, phi = -0.1. f(phi, h) =
 * log(1'e^h / 1'e^(phi + h)) + phi' softmax(phi + h) (Eq. 13). A ray of the
 * camera runs from the sensor to range_max and is run-length encoded over the
 * voxels it crosses (SRLE, Def. 3: consecutive voxels with an identical chi
 * form one run); its information is the closed form of Prop. 3 / Eq. 15, with
 * the limit form when 1 - pi_0 < 1e-8. The voxels the ray leaves before
 * range_min can block it and add their pass term f(free) to the later hits,
 * but cannot be the hit voxel (the camera returns nothing there).
 *
 * Information of a move (Eq. 16): the sum over the rays (a rays_h x rays_v
 * pixel grid over the full frustum of the camera, 64 x 48 = 3072 by
 * default) of the frames the executor will take along the move. Frames in
 * time (frame_period > 0): one at every tick of the mission clock while the
 * robot moves evenly over the motion time, as the executor does, up to the
 * time left in the budget, and no extra frame at the goal; frames in
 * distance: every frame_spacing m plus the goal.
 *
 * Eq. 12 (overlap=remove, the default), within one move: the kept rays of
 * two different frames never cross a common voxel, so the kept observations
 * are independent and Prop. 2 sums them. The frames are taken in time order;
 * a ray is removed when one of the voxels it tests was marked by a kept ray
 * of an EARLIER frame of the same move, and a kept ray marks the voxels it
 * tests. The voxels a ray tests are those it traverses from range_min on
 * until it stops: at range_max, or at the end of the run in which its pass
 * probability falls below ray_cutoff (its information stops there too: the
 * ray reaches the rest of R(r_max) with a probability below ray_cutoff). Not
 * tested: the rays
 * of one frame against each other (Eq. 13 sums the B rays of an observation,
 * which all start in the sensor voxel and cross the same voxels near it),
 * and the voxels before range_min (that shared zone of a frame; testing it
 * would remove every ray of a later frame whose sensor voxel an earlier ray
 * crossed, e.g. all the rays of a turn on the spot). Moves do not interact.
 * overlap=keep scores every ray (the released planner scores one frame per
 * path and removes nothing).
 *
 * Candidates (Alg. 1; released planner): the voxels of the flight band
 * (z_flight +- band) are projected onto a 2D grid of frontier_res (0.5 m):
 * a cell is occupied if one of its voxels is, else free if one is free, else
 * unknown. Free space is closed (2 dilations + 2 erosions, 3 x 3 cross), the
 * robot's disc is cleared, walls included (draw_circumscribed: the released
 * mask radius + 1 = 4 cells of the released 0.5 m map = 2.0 m; 2.0 m in
 * whole cells whatever frontier_res is, releasedRobotDisc()), frontier cells
 * are free cells with an unknown 4-neighbour, the frontier mask is closed
 * (2 + 2), and every contour (OpenCV findContours, RETR_LIST,
 * CHAIN_APPROX_NONE) with at least min_contour points gives one goal: the
 * contour point nearest the contour mean, yaw = bearing from the robot. The
 * path to it runs through known free space only, on the same projection at
 * the 0.1 m voxel size (8-connected, Euclidean step cost, disc footprint of
 * footprint m). On this path grid only the robot's own disc by the released
 * rule at 0.1 m is cleared (mask radius 5 + 1 = 6 cells = 0.6 m): the
 * release plans on its 0.5 m map, where the 2.0 m disc lets A* cross the
 * walls within 2 m of the robot; this path search keeps them. The goal is
 * reached within goal_tolerance of the frontier point (default: the
 * released delta, the mask radius of the released footprint on the released
 * 0.5 m map, 3 cells = 1.5 m, whatever frontier_res is) and the goal pose is
 * the end of the path; paths of min_path m or less are dropped. The released
 * mask radius is that of footprints.py for the default tricky_circle
 * footprint: ceil(max ||ceil(R(-pi) p / res)||) + 1 cells
 * (releasedMaskRadius()).
 *
 * Selection (Eq. 3): score = I / J with J = the path length (cost=length,
 * the paper's choice) or our clock time of the motion (cost=time); the
 * candidates are returned by decreasing score (the executor tries them in
 * order). select=release is the released planner as a sensitivity row: its
 * f (the 5 x 5 softmax divided by the row sums broadcast along the columns,
 * semantic_exploration_node.py compute_f), the goal frame only (skip_pose
 * 1000) with the heading of the last A* step (one of 8 directions, also the
 * goal yaw), score = I / (0.1 + poses) and the MINIMUM score first (line 258).
 *
 * After the last frontier (after=random|stop, default random): the released
 * planner flies to a random free pose when no frontier path exists
 * (get_failsafe_path); here the candidates of the benchmark's random walk
 * follow the frontier goals, as nearest_frontier after=random does. With
 * after=stop the plan is empty and, when no frontier is left (no contour of
 * min_contour points: the paper's exploration ends there), finished() is
 * true and the executor ends the episode ("policy_finished"); when frontiers
 * are left but none is reachable, finished() is false (the executor's
 * recovery rotation).
 *
 * --policy-set keys: select=paper|release, cost=length|time,
 * overlap=remove|keep, min_contour=, frontier_res=, band=, footprint=,
 * goal_tolerance=, min_path=, rays=<h>x<v>, psi=, phi=, ray_cutoff=,
 * after=random|stop.
 */

#ifndef HESFM_HELIX_SIM_SSMI_POLICY_H
#define HESFM_HELIX_SIM_SSMI_POLICY_H

#include "helix_sim/baselines.h"
#include "helix_sim/camera.h"
#include "helix_sim/episode.h"
#include "helix_sim/policies.h"

#include "hesfm/helix_occupancy.h"

#include <Eigen/Core>

#include <array>
#include <memory>
#include <string>
#include <unordered_set>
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
    /// Add a run that the ray can pass but not hit (nearer than range_min):
    /// its pass probability and its f(free) apply to the later runs.
    void pass(const CellTerms& terms, int width);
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

/// Information of one ray cell by cell (Eq. 13, the brute force). The first
/// `blind` cells can block the ray but cannot be its hit cell.
double rayInformationCells(const std::vector<std::vector<double>>& cells, int slots,
                           const Increments& inc, Kernel kernel = Kernel::PAPER, int blind = 0);

// =============================================================================
// Released footprint (footprint_points.py, footprints.py)
// =============================================================================

/// The released planner's map resolution (octomap_generator.yaml) [m].
constexpr double kReleasedMapResolution = 0.5;

/// Mask radius [cells] of the released default footprint (tricky_circle) on a
/// map of `resolution`: CustomFootprint._add_new_masks, ceil(max over the
/// hull of ||ceil(p R(-pi) / resolution)||) + 1. 3 at 0.5 m, 5 at 0.1 m.
int releasedMaskRadius(double resolution);

/// The released goal tolerance (delta of oriented_astar, in cells of the
/// 0.5 m map) in metres: releasedMaskRadius(0.5) * 0.5 = 1.5 m.
double releasedGoalTolerance();

/// The radius of the robot disc that the released planner clears before it
/// extracts frontiers (draw_circumscribed: mask radius + 1 cells of the
/// 0.5 m map) in metres: (releasedMaskRadius(0.5) + 1) * 0.5 = 2.0 m.
double releasedRobotDisc();

/// releasedRobotDisc() in whole cells of a grid of `resolution` (nearest):
/// 4 at 0.5 m, 20 at 0.1 m.
int releasedRobotDiscCells(double resolution);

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
    /// Eq. 12: remove the rays of a later frame of a move that meet a voxel
    /// of a kept ray of an earlier frame (overlap=remove); false: keep all.
    bool remove_overlap = true;
    ssmi::Increments increments;
    int min_contour = 20;             ///< released min_frontier_size
    double frontier_res = 0.5;        ///< [m] the released 2D map (octree leaf 0.5 m)
    double band = 0.3;                ///< [m] half height of the flight band
    /// [m] disc footprint radius of the path search (the half width of the
    /// released tricky_circle); the robot discs and the default tolerance
    /// follow the released footprint instead (releasedMaskRadius()).
    double footprint = 0.24;
    /// [m] the path may end this far from the frontier point; < 0: the
    /// released delta, releasedGoalTolerance() = 1.5 m for any frontier_res.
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

/// A frame pose of a move (body at the flight height).
struct SsmiFrame {
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

/// The information of the frames of one move.
struct SsmiMoveInformation {
    double information = 0.0;  ///< [nat] I
    long long rays_kept = 0;
    long long rays_dropped = 0;  ///< removed by Eq. 12
};

/// One frontier candidate of a planning step.
struct SsmiCandidate {
    int contour = -1;              ///< index in the contour list
    int contour_points = 0;
    Eigen::Vector2d frontier = Eigen::Vector2d::Zero();  ///< contour point nearest the mean
    Eigen::Vector2d goal = Eigen::Vector2d::Zero();      ///< end of the path
    /// bearing robot -> frontier point (select=release: heading of the last path step)
    double yaw = 0.0;
    bool reachable = false;
    std::vector<Eigen::Vector2d> path;  ///< robot first
    double length = 0.0;           ///< [m]
    double motion_time = 0.0;      ///< [s] plan_time + goal_overhead + length / speed + turn / yaw_rate
    int frames = 0;                ///< frames scored
    long long rays_kept = 0;
    long long rays_dropped = 0;    ///< removed by Eq. 12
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
    std::vector<int> contour_sizes;          ///< points of every contour, largest first
    double goal_tolerance = 0.0;             ///< [m] used in this step
    int robot_disc_cells = 0;                ///< radius cleared on the frontier grid [cells]
    int path_disc_cells = 0;                 ///< radius cleared on the path grid [cells]
    int unreachable = 0;                     ///< no path through known free space
    /// [m] for each unreachable candidate: frontier point -> nearest reached cell.
    std::vector<double> unreachable_gaps;
    int too_short = 0;                       ///< path <= min_path
    int scored = 0;
    int frames_scored = 0;
    long long rays_cast = 0;
    long long rays_dropped = 0;              ///< removed by Eq. 12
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
    /// after=stop and the last plan found no frontier (no contour of
    /// min_contour points): the method's exploration is over.
    bool finished() const override { return finished_; }

    /// The frontier candidates of a planning step, best first (unreachable and
    /// too short ones are left out). `info` gets what the step found. The
    /// class slots use the voxels recorded as hit so far (plan() records them).
    std::vector<SsmiCandidate> rank(const PolicyInput& input, SsmiPlanInfo* info = nullptr) const;

    /// Eq. 16 (with Eq. 12 when remove_overlap) over `frames`, in this order,
    /// on the map of `input`, as rank() scores a move.
    SsmiMoveInformation scoreFrames(const PolicyInput& input,
                                    const std::vector<SsmiFrame>& frames) const;

    /// Record the voxels of `occupancy` with log-odds > occupied_threshold as
    /// hit (they keep their class slots from then on, as SSMI's nodes).
    void recordHits(const hesfm::HelixOccupancy& occupancy);
    std::size_t hitVoxels() const { return hit_voxels_.size(); }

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
    bool finished_ = false;
    /// Voxels seen occupied at a planning step of the episode.
    std::unordered_set<hesfm::HelixVoxelKey, hesfm::HelixVoxelKeyHash> hit_voxels_;
    std::vector<std::string> examined_;
    // ---- counters of the episode ----
    AfterCounters after_;
    std::array<int, 4> rejected_{{0, 0, 0, 0}};  ///< frontier goals by RejectReason
    std::vector<std::pair<std::string, int>> no_goal_;  ///< reason -> plans
    long long candidates_total_ = 0;
    long long frames_total_ = 0;
    long long rays_dropped_total_ = 0;
};

std::unique_ptr<Policy> makeSsmiPolicy(const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_SSMI_POLICY_H
