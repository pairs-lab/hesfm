/*
 * Copyright 2015 Andreas Bircher, ASL, ETH Zurich, Switzerland
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0

 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * MODIFIED FILE (2026, Anonymous Authors). A plain C++ port, without ROS, of
 * the receding-horizon next-best-view planner of
 *   https://github.com/ethz-asl/nbvplanner, commit 5c07657,
 * made from these upstream files (pristine copies in upstream/):
 *   nbvplanner/include/nbvplanner/tree.h    Params, Node, TreeBase
 *   nbvplanner/include/nbvplanner/tree.hpp  gainFound, getCounter
 *   nbvplanner/include/nbvplanner/rrt.h     RrtTree
 *   nbvplanner/include/nbvplanner/nbvp.hpp  FOV normals, planner loop, defaults
 *   nbvplanner/src/rrt.cpp                  iterate, initialize, getBestEdge,
 *                                           gain, memorizeBestBranch,
 *                                           getPathBackToPrevious, clear
 * Every change against upstream is listed in NOTICE (same folder). The map
 * (volumetric_mapping::OctomapManager upstream) and the random numbers
 * (rand() upstream) are interfaces here; the HELIX simulator implements them.
 */

#ifndef HESFM_HELIX_SIM_NBVP_NBVP_PLANNER_H
#define HESFM_HELIX_SIM_NBVP_NBVP_PLANNER_H

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <stack>
#include <string>
#include <vector>

namespace nbvInspection {

/// volumetric_mapping::OctomapWorld::CellStatus.
enum class CellStatus { kFree = 0, kOccupied = 1, kUnknown = 2 };

/// The part of volumetric_mapping::OctomapManager the planner calls
/// (MODIFIED: an interface instead of the octomap class).
class MapInterface {
public:
    virtual ~MapInterface() = default;
    virtual double getResolution() const = 0;
    /// Status of the voxel that contains `point`.
    virtual CellStatus getCellStatusPoint(const Eigen::Vector3d& point) const = 0;
    /// Status of the box swept from `start` to `end` (the first non-free voxel decides).
    virtual CellStatus getLineStatusBoundingBox(const Eigen::Vector3d& start,
                                                const Eigen::Vector3d& end,
                                                const Eigen::Vector3d& bounding_box_size) const = 0;
    /// kOccupied if an occupied voxel lies between `view_point` and `voxel_to_test`.
    virtual CellStatus getVisibility(const Eigen::Vector3d& view_point,
                                     const Eigen::Vector3d& voxel_to_test,
                                     bool stop_at_unknown_cell) const = 0;
};

/// MODIFIED: replaces rand() / RAND_MAX (a seeded stream of the caller).
class RandomSource {
public:
    virtual ~RandomSource() = default;
    /// Uniform in [0, 1].
    virtual double uniform01() = 0;
};

/// x, y, z, yaw (rrt.h).
typedef Eigen::Vector4d StateVec;

/// tree.h Params, without the ROS members (publisher, frames, logging,
/// throttles) and without the mesh inspection terms. The defaults are the
/// defaults of nbvp.hpp setParams(), except where a comment says otherwise.
struct Params {
    std::vector<double> camPitch_ = {15.0};       ///< [deg], positive = down
    std::vector<double> camHorizontal_ = {90.0};  ///< [deg]
    std::vector<double> camVertical_ = {60.0};    ///< [deg]
    std::vector<std::vector<Eigen::Vector3d> > camBoundNormals_;

    /// Gain of an unknown voxel. MODIFIED: the free, occupied, probabilistic
    /// and area coefficients are 0 in the defaults and in exploration.yaml
    /// and are not ported.
    double igUnmapped_ = 1.0;
    double gainRange_ = 1.0;         ///< [m]
    double degressiveCoeff_ = 0.25;  ///< lambda
    double zero_gain_ = 0.0;

    double dOvershoot_ = 0.5;        ///< [m]
    double extensionRange_ = 1.0;    ///< [m]
    int initIterations_ = 15;
    int cuttoffIterations_ = 200;
    /// tree/exact_root (true in the defaults and in exploration.yaml): the
    /// trees after the first two are rooted at the planned end of the last
    /// best edge instead of the pose of the caller.
    bool exact_root_ = true;
    /// MODIFIED: 1000 was a literal in the planner loop (nbvp.hpp line 196).
    int maxFailedIterationsFactor_ = 1000;

    /// Exploration box (no default upstream: bbx/minX ... are required).
    double minX_ = 0.0;
    double minY_ = 0.0;
    double minZ_ = 0.0;
    double maxX_ = 0.0;
    double maxY_ = 0.0;
    double maxZ_ = 0.0;
    Eigen::Vector3d boundingBox_ = Eigen::Vector3d(0.5, 0.5, 0.3);  ///< robot box [m]

    /// MODIFIED (new): planar tree. Samples, nodes and edges have z =
    /// planarZ_; the gain stays 3D.
    bool planar_ = false;
    double planarZ_ = 0.0;
    /// MODIFIED (new, a labelled variant, off by default): when the failed
    /// iterations pass the limit and some node has a gain above zero_gain_,
    /// return the first edge of the best branch (and remember the branch)
    /// instead of the path back to the previous point.
    bool limitBestEdge_ = false;
};

/// nbvp.hpp lines 64-89: the inward normals of the four side planes of each
/// camera frustum (bottom, top, right, left) in the body frame at yaw 0.
std::vector<std::vector<Eigen::Vector3d> > cameraBoundNormals(
    const std::vector<double>& pitch_deg, const std::vector<double>& horizontal_deg,
    const std::vector<double>& vertical_deg);

/// tree.h Node. MODIFIED: the tree lives in a vector, parent and children
/// are indices (-1 = none) instead of owning pointers.
struct Node {
    StateVec state_ = StateVec::Zero();
    int parent_ = -1;
    std::vector<int> children_;
    double gain_ = 0.0;
    double distance_ = 0.0;
};

/// Counters of one tree construction (MODIFIED: new, diagnostics only).
struct TreeStats {
    int iterations = 0;          ///< iterate() calls
    int edges_free = 0;          ///< edges whose box line check was kFree (nodes added)
    int edges_occupied = 0;      ///< rejected: an occupied voxel
    int edges_unknown = 0;       ///< rejected: an unknown voxel
    int memory_offered = 0;      ///< remembered branch nodes offered by initialize()
    int memory_reinserted = 0;   ///< of them inserted again
    long long gain_evaluations = 0;
};

/// What one planner call may change between calls (MODIFIED: new): the
/// history of the path back, the remembered best branch and exact_root_.
struct TreeMemory {
    std::stack<StateVec> history;
    std::vector<StateVec> branch;
    StateVec exact_root = StateVec::Zero();
};

/// rrt.h RrtTree (with TreeBase of tree.h).
class RrtTree {
public:
    RrtTree() = default;

    void setParams(const Params& params) { params_ = params; }
    const Params& params() const { return params_; }
    /// MODIFIED: replaces the OctomapManager pointer (not owned).
    void setMap(const MapInterface* map) { manager_ = map; }
    /// MODIFIED: replaces rand() (not owned).
    void setRandom(RandomSource* random) { random_ = random; }
    /// MODIFIED: replaces setStateFromPoseMsg / setStateFromOdometryMsg.
    void setRoot(const StateVec& root) { root_ = root; }

    void iterate(int iterations);
    void initialize();
    /// The first edge of the best branch: {root state, state of the root's
    /// child} (upstream: the poses of samplePath between them).
    std::vector<StateVec> getBestEdge();
    /// MODIFIED (new, the whole_branch variant): the whole best branch, root
    /// first. Pushes the root to the history like getBestEdge(); exact_root_
    /// becomes the end of the branch.
    std::vector<StateVec> getBestBranch();
    double gain(const StateVec& state);
    /// {root, previous point} or empty (upstream: samplePath between them).
    std::vector<StateVec> getPathBackToPrevious();
    void memorizeBestBranch();
    /// MODIFIED (new, the whole_branch variant): forget the remembered branch.
    void forgetBestBranch() { bestBranchMemory_.clear(); }
    void clear();

    bool gainFound() const { return bestGain_ > params_.zero_gain_; }
    int getCounter() const { return counter_; }

    // ---- MODIFIED (new): read access for logs and tests ----
    const std::vector<Node>& nodes() const { return nodes_; }
    int bestNode() const { return bestNode_; }
    double bestGain() const { return bestGain_; }
    const std::vector<StateVec>& bestBranchMemory() const { return bestBranchMemory_; }
    std::size_t historySize() const { return history_.size(); }
    /// MODIFIED (new): the history, the remembered branch and exact_root_,
    /// and setting them back (a goal the executor refused, see
    /// Planner::undoLastPlan).
    TreeMemory memory() const { return TreeMemory{history_, bestBranchMemory_, exact_root_}; }
    void restoreMemory(const TreeMemory& memory) {
        history_ = memory.history;
        bestBranchMemory_ = memory.branch;
        exact_root_ = memory.exact_root;
    }
    /// The root of the trees after the first two (exact_root_).
    const StateVec& exactRoot() const { return exact_root_; }
    /// initialize() calls so far (upstream iterationCount_).
    int iterationCount() const { return iterationCount_; }
    const TreeStats& stats() const { return stats_; }
    /// Depth of a node (the root is 0).
    int depth(int node) const;

private:
    /// Connect `newState` to its nearest node (steer, box line check) and
    /// add it with a recomputed gain. Shared by iterate() and initialize()
    /// (upstream repeats the code). Returns false when the edge is not free.
    bool connect(StateVec newState, bool sample_yaw);
    /// Exact nearest node by 3D distance (upstream: kd_nearest3 of the kdtree
    /// library). -1 when the tree is empty.
    int nearest(const StateVec& state) const;
    double uniform(double lo, double hi);

    Params params_;
    const MapInterface* manager_ = nullptr;
    RandomSource* random_ = nullptr;

    int counter_ = 0;
    double bestGain_ = 0.0;
    int bestNode_ = -1;
    int rootNode_ = -1;
    StateVec root_ = StateVec::Zero();
    StateVec exact_root_ = StateVec::Zero();  ///< tree.h: the planned end of the last edge
    int iterationCount_ = 0;                  ///< rrt.cpp: trees initialized so far
    std::vector<Node> nodes_;
    std::stack<StateVec> history_;
    std::vector<StateVec> bestBranchMemory_;
    TreeStats stats_;
};

/// What one planner call did (MODIFIED: new; upstream answers a ROS service).
enum class PlanOutcome {
    BEST_EDGE,        ///< the first edge of the best branch
    BEST_BRANCH,      ///< the whole best branch (the whole_branch variant)
    /// too many failed iterations, a gain was found, and the limitBestEdge_
    /// variant is on: the first edge of the best branch
    LIMIT_BEST_EDGE,
    PATH_BACK,        ///< too many failed iterations: back to the previous point
    /// too many failed iterations and no previous point: an empty path, a
    /// temporary failure (upstream's exploration node hovers 1 s and asks again)
    PATH_BACK_EMPTY,
    NO_GAIN_DONE,     ///< more than cuttoffIterations nodes without gain: exploration ends
    FINISHED,         ///< exploration ended in an earlier call: no planning
    NO_MAP,           ///< no map (upstream: "Octomap is empty")
};
const char* planOutcomeName(PlanOutcome outcome);

struct PlanResult {
    PlanOutcome outcome = PlanOutcome::NO_MAP;
    /// The states to fly through, the root first (empty: no motion).
    std::vector<StateVec> path;
    int loop_count = 0;  ///< iterations of the planner loop
    /// the failed-iteration limit was hit and the limitBestEdge_ variant
    /// extracted the best branch (MODIFIED: new)
    bool limit_hit = false;
    int nodes = 0;       ///< tree nodes, the root excluded (getCounter)
    double best_gain = 0.0;
    int best_depth = 0;  ///< edges from the root to the best node
    double best_distance = 0.0;  ///< [m] along the tree to the best node
    /// the root of the tree this call built (false: no tree, e.g. FINISHED)
    bool has_tree_root = false;
    StateVec tree_root = StateVec::Zero();
    TreeStats stats;
};

/// nbvp.hpp nbvPlanner without ROS: the planner loop of plannerCallback
/// (lines 160-219) and the FOV normals of the constructor (lines 64-89).
class Planner {
public:
    explicit Planner(const Params& params);

    /// One plannerCallback at the pose `root`. `whole_branch` (MODIFIED, a
    /// variant): return the whole best branch instead of its first edge and
    /// remember nothing.
    PlanResult plan(const MapInterface& map, RandomSource& random, const StateVec& root,
                    bool whole_branch = false);

    /// MODIFIED (new): the robot did not fly the path of the last plan()
    /// (the simulator's executor refused its goal). Sets the history and
    /// exact_root_ back to what they were when that tree started, so the next
    /// tree starts where the refused one did. After a refused edge of the
    /// best branch the remembered branch is forgotten: inserted again from
    /// the same root it would offer the refused edge again. After a refused
    /// path back the branch stays as it was (a path back does not change it).
    /// Upstream flies every answer, so it has no counterpart.
    void undoLastPlan();

    /// Exploration ended ("No gain found, shutting down").
    bool finished() const { return finished_; }
    const Params& params() const { return params_; }
    const RrtTree& tree() const { return tree_; }

private:
    Params params_;
    RrtTree tree_;
    bool finished_ = false;
    TreeMemory before_last_plan_;
    PlanOutcome last_outcome_ = PlanOutcome::NO_MAP;  ///< of the last plan()
};

}  // namespace nbvInspection

#endif  // HESFM_HELIX_SIM_NBVP_NBVP_PLANNER_H
