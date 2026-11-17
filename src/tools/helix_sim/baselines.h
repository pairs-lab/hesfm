/**
 * @file baselines.h
 * @brief Frontier baselines of the HELIX teleport simulator.
 * @author Anonymous Authors
 * @date 2026
 *
 * Both baselines read the same input as HELIX: the free-space layer and the
 * map view. They share HELIX's tier-4 frontier clustering
 * (hesfm::HelixPlanner::clusterFrontiers with the planner's parameters: the
 * flight band, the cluster radius, the minimum size and the cluster cap) and
 * its viewpoint validity (hesfm::HelixUtility::viewpointValid). A method
 * differs only in how it picks a viewpoint per cluster and how it ranks the
 * clusters. Both also keep HELIX's target memory (hesfm::HelixTargetMemory
 * with the planner's target_memory_radius and target_max_attempts, and the
 * two rules of helix_policy.h): the cluster of a blocked target is skipped.
 *
 *   nearest_frontier  Yamauchi 1997. Per cluster: ring samples around the
 *                     centroid facing it, at the first radius of
 *                     (1.0, 1.5, 0.5) m that has a valid sample; all samples
 *                     of one ring are equally near the centroid, so the valid
 *                     one nearest to the robot is taken (the lower sample
 *                     index wins a tie). Clusters are ranked by the
 *                     straight-line horizontal distance from the robot to the
 *                     centroid, nearest first (ranking=centroid, the default)
 *                     or from the robot to the viewpoint it would fly to
 *                     (ranking=viewpoint), or by the clock time of the motion
 *                     to that viewpoint, goal_overhead + distance / speed +
 *                     |yaw change| / yaw_rate with the clock of the active
 *                     configuration, shortest first (ranking=time).
 *                     --policy-set radii=r1:r2:... sets the radii and their
 *                     order.
 *
 *   fuel_style        The planning signal of FUEL (Zhou et al. 2021),
 *                     re-implemented, greedy instead of a tour. Per cluster:
 *                     the valid ring samples at 1.0, 1.5 and 2.0 m; the
 *                     coverage of a sample is the number of the cluster's
 *                     frontier voxels inside the camera frustum, within range
 *                     and reached by a ray through free space
 *                     (HelixOccupancy::castRay); the sample with the largest
 *                     coverage is kept if it covers at least min_coverage
 *                     voxels (ties: the lower time cost, then the earlier
 *                     sample). Clusters are ranked by the time cost
 *                     max(distance / speed, |yaw change| / yaw_rate),
 *                     smallest first. speed and yaw_rate default to the clock
 *                     of the active configuration (--policy-set speed=,
 *                     yaw_rate= set them); the reported cost of a goal adds
 *                     the per-motion overhead of that clock (a constant: it
 *                     changes no ranking).
 *
 * After the last frontier (--policy-set after=stop|random, both baselines).
 * stop (the default): a plan without a frontier goal is empty, the executor
 * rotates in place and the episode ends with "no_goal". random: every plan
 * is the frontier goals, best first, followed by the candidates of the
 * oracle-feasible random walk (the `random` policy with its defaults, drawn
 * from the same seeded policy stream of the episode). The executor takes the
 * first goal that qualifies, so a random goal is flown only when no frontier
 * goal is left or none qualifies, and the method returns to frontier goals
 * as soon as one qualifies again. The plan is then never empty: there is no
 * "no_goal" stop, the budget ends the episode. Goal::type tells the two
 * kinds apart ("frontier", "random"); the result counts them.
 *
 * The third baseline, entropy_ig, is a HELIX method (helix_policy.h).
 *
 * Without a free-space layer (PolicyInput::extra == nullptr) both return no
 * goal.
 */

#ifndef HESFM_HELIX_SIM_BASELINES_H
#define HESFM_HELIX_SIM_BASELINES_H

#include "helix_sim/episode.h"
#include "helix_sim/helix_policy.h"
#include "helix_sim/policies.h"

#include "hesfm/helix_planner.h"

#include <memory>
#include <string>
#include <vector>

namespace helix_sim {

/// What a frontier baseline found in one planning step.
struct FrontierPlanInfo {
    std::size_t frontier_cells = 0;
    std::size_t clusters = 0;
    int viewpoints_tested = 0;
    int viewpoints_valid = 0;
    int clusters_without_viewpoint = 0;
    std::size_t blocked_clusters = 0;  ///< skipped by the target memory
};

/// One ranked goal of a frontier baseline.
struct FrontierGoal {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();  ///< of the cluster it looks at
    int cluster = -1;       ///< index in the cluster list
    int cluster_size = 0;   ///< frontier voxels
    double radius = 0.0;    ///< ring radius of the viewpoint [m]
    double distance = 0.0;  ///< robot -> centroid, horizontal [m]
    int coverage = 0;       ///< fuel_style: visible frontier voxels of the cluster
    /// The ranking key: nearest_frontier the distance robot -> centroid or
    /// robot -> viewpoint [m], or the clock time of the motion [s] (see
    /// FrontierRanking); fuel_style a time [s].
    double cost = 0.0;
};

/// The clock a baseline estimates the time of a motion with: the executor's
/// (ExecutorConfig goal_overhead, speed, yaw_rate).
struct BaselineClock {
    double goal_overhead = 0.0;  ///< [s] per motion
    double speed = 0.5;          ///< [m/s]
    double yaw_rate = 0.6;       ///< [rad/s]
};

/// The clock of a simulator configuration.
BaselineClock baselineClockFrom(const SimConfig& config);

/// Clock time of one motion over `distance` metres with a yaw change of
/// `abs_turn` radians: goal_overhead + distance / speed + abs_turn / yaw_rate.
double motionTime(const BaselineClock& clock, double distance, double abs_turn);

/// What a frontier baseline does when it has no frontier goal (file header).
enum class AfterFrontiers {
    STOP,    ///< an empty plan
    RANDOM,  ///< the random walk's candidates follow the frontier goals
};

/// "stop" / "random"; false for anything else.
bool parseAfterFrontiers(const std::string& text, AfterFrontiers& after);
const char* afterFrontiersName(AfterFrontiers after);

/// Counters of the after=random mode of one episode.
struct AfterCounters {
    int plans = 0;                   ///< planning steps
    int plans_without_frontier = 0;  ///< of them: no frontier goal in the plan
    int executed_frontier = 0;       ///< goals flown, by kind
    int executed_random = 0;
};

// =============================================================================
// nearest_frontier
// =============================================================================

/// How nearest_frontier ranks the clusters.
enum class FrontierRanking {
    CENTROID,   ///< horizontal distance robot -> cluster centroid
    VIEWPOINT,  ///< horizontal distance robot -> the viewpoint of the cluster
    TIME,       ///< clock time of the motion robot pose -> viewpoint pose
};

/// "centroid" / "viewpoint" / "time"; false for anything else.
bool parseFrontierRanking(const std::string& text, FrontierRanking& ranking);
const char* frontierRankingName(FrontierRanking ranking);

/// Smallest ring radius --policy-set radii= accepts [m]: one map voxel (a
/// smaller ring is the cluster centroid itself).
constexpr double kMinFrontierRadius = 0.05;

/// "r1:r2:..." -> radii (at least one, every one finite and >= kMinFrontierRadius).
bool parseRadii(const std::string& text, std::vector<double>& radii);

struct NearestFrontierConfig {
    std::vector<double> radii = {1.0, 1.5, 0.5};  ///< [m], tried in this order
    int num_angles = 12;
    FrontierRanking ranking = FrontierRanking::CENTROID;
    BaselineClock clock;                          ///< for ranking=time
    AfterFrontiers after = AfterFrontiers::STOP;
    RandomPolicyConfig random;                    ///< the random walk of after=random
};

class NearestFrontierPolicy : public Policy {
public:
    explicit NearestFrontierPolicy(const HelixPolicyConfig& helix,
                                   const NearestFrontierConfig& config = NearestFrontierConfig());

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return "nearest_frontier"; }
    void onCycle(const CycleFeedback& feedback) override;
    std::string describeJson() const override;
    std::string cycleJson() const override;

    /// The ranked goals of a planning step (what plan() turns into Goals).
    /// Clusters the target memory blocks are skipped.
    std::vector<FrontierGoal> rank(const hesfm::HelixMapView& map,
                                   const hesfm::HelixOccupancy& occupancy,
                                   const RobotPose& robot, FrontierPlanInfo* info = nullptr) const;

    const std::vector<FrontierGoal>& lastGoals() const { return goals_; }
    const hesfm::HelixTargetMemory& targetMemory() const { return memory_; }
    const NearestFrontierConfig& config() const { return config_; }
    const AfterCounters& afterCounters() const { return after_; }

private:
    HelixPolicyConfig helix_;
    NearestFrontierConfig config_;
    hesfm::HelixPlanner planner_;
    hesfm::HelixTargetMemory memory_;
    std::vector<FrontierGoal> goals_;
    FrontierPlanInfo info_;
    int executed_ = -1;
    long long blocked_total_ = 0;
    AfterCounters after_;
    int random_goals_ = 0;  ///< random candidates in the last plan
};

// =============================================================================
// fuel_style
// =============================================================================

struct FuelStyleConfig {
    std::vector<double> radii = {1.0, 1.5, 2.0};  ///< [m]
    int num_angles = 12;
    int min_coverage = 5;   ///< frontier voxels a viewpoint must see
    double speed = 0.5;     ///< [m/s], the executor's
    double yaw_rate = 0.6;  ///< [rad/s], the executor's
    /// [s] per motion, the executor's: added to the cost of every goal (it
    /// changes no ranking).
    double goal_overhead = 0.0;
    AfterFrontiers after = AfterFrontiers::STOP;
    RandomPolicyConfig random;  ///< the random walk of after=random
};

class FuelStylePolicy : public Policy {
public:
    explicit FuelStylePolicy(const HelixPolicyConfig& helix,
                             const FuelStyleConfig& config = FuelStyleConfig());

    std::vector<Goal> plan(const PolicyInput& input) override;
    std::string name() const override { return "fuel_style"; }
    void onCycle(const CycleFeedback& feedback) override;
    std::string describeJson() const override;
    std::string cycleJson() const override;

    /// Clusters the target memory blocks are skipped.
    std::vector<FrontierGoal> rank(const hesfm::HelixMapView& map,
                                   const hesfm::HelixOccupancy& occupancy,
                                   const RobotPose& robot, FrontierPlanInfo* info = nullptr) const;

    /// Frontier voxels of `members` seen from `viewpoint`: inside the
    /// frustum, within range, and reached through free space.
    int coverage(const hesfm::HelixOccupancy& occupancy, const Eigen::Isometry3d& viewpoint,
                 const std::vector<Eigen::Vector3d>& members) const;

    const std::vector<FrontierGoal>& lastGoals() const { return goals_; }
    const FuelStyleConfig& config() const { return config_; }
    const hesfm::HelixTargetMemory& targetMemory() const { return memory_; }
    const AfterCounters& afterCounters() const { return after_; }

private:
    HelixPolicyConfig helix_;
    FuelStyleConfig config_;
    hesfm::HelixPlanner planner_;
    hesfm::HelixTargetMemory memory_;
    std::vector<FrontierGoal> goals_;
    FrontierPlanInfo info_;
    int executed_ = -1;
    long long blocked_total_ = 0;
    AfterCounters after_;
    int random_goals_ = 0;  ///< random candidates in the last plan
};

/// Factories used by the policy registry.
std::unique_ptr<Policy> makeNearestFrontierPolicy(const PolicyOptions& options);
std::unique_ptr<Policy> makeFuelStylePolicy(const PolicyOptions& options);

}  // namespace helix_sim

#endif  // HESFM_HELIX_SIM_BASELINES_H
