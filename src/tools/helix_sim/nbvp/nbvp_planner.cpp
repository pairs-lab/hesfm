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
 * MODIFIED FILE (2026, Anonymous Authors). Ported from nbvplanner/src/rrt.cpp,
 * nbvplanner/include/nbvplanner/tree.hpp and nbvplanner/include/nbvplanner/
 * nbvp.hpp of https://github.com/ethz-asl/nbvplanner, commit 5c07657 (pristine
 * copies in upstream/). The ROS parts (tf, markers, logging, services, the
 * mesh inspection and the multi-agent collision check) are removed; every
 * other change is marked "MODIFIED" below and listed in NOTICE.
 */

#include "helix_sim/nbvp/nbvp_planner.h"

#include <algorithm>
#include <cmath>

// rrt.h
#define SQ(x) ((x) * (x))
#define SQRT2 0.70711

namespace nbvInspection {

namespace {
constexpr double kPi = 3.14159265358979323846;  // M_PI
}  // namespace

// =============================================================================
// nbvp.hpp lines 64-89 (constructor of nbvPlanner)
// =============================================================================

std::vector<std::vector<Eigen::Vector3d> > cameraBoundNormals(
    const std::vector<double>& pitch_deg, const std::vector<double>& horizontal_deg,
    const std::vector<double>& vertical_deg) {
    using Eigen::AngleAxisd;
    using Eigen::Vector3d;
    std::vector<std::vector<Eigen::Vector3d> > out;
    // MODIFIED: upstream falls back to the default camera when the three
    // lists differ in length (setParams); here the shortest length is used.
    const std::size_t n = std::min(pitch_deg.size(), std::min(horizontal_deg.size(),
                                                              vertical_deg.size()));
    // Precompute the camera field of view boundaries. The normals of the separating hyperplanes are stored
    for (std::size_t i = 0; i < n; i++) {
        double pitch = kPi * pitch_deg[i] / 180.0;
        double camTop = (pitch - kPi * vertical_deg[i] / 360.0) + kPi / 2.0;
        double camBottom = (pitch + kPi * vertical_deg[i] / 360.0) - kPi / 2.0;
        double side = kPi * (horizontal_deg[i]) / 360.0 - kPi / 2.0;
        Vector3d bottom(cos(camBottom), 0.0, -sin(camBottom));
        Vector3d top(cos(camTop), 0.0, -sin(camTop));
        Vector3d right(cos(side), sin(side), 0.0);
        Vector3d left(cos(side), -sin(side), 0.0);
        AngleAxisd m = AngleAxisd(pitch, Vector3d::UnitY());
        Vector3d rightR = m * right;
        Vector3d leftR = m * left;
        rightR.normalize();
        leftR.normalize();
        std::vector<Eigen::Vector3d> camBoundNormals;
        camBoundNormals.push_back(bottom);
        camBoundNormals.push_back(top);
        camBoundNormals.push_back(rightR);
        camBoundNormals.push_back(leftR);
        out.push_back(camBoundNormals);
    }
    return out;
}

// =============================================================================
// rrt.cpp
// =============================================================================

double RrtTree::uniform(double lo, double hi) {
    // MODIFIED: rand() / RAND_MAX replaced by the caller's seeded stream.
    return lo + (hi - lo) * random_->uniform01();
}

int RrtTree::nearest(const StateVec& state) const {
    // MODIFIED: an exact linear search instead of kd_nearest3 (same nearest
    // node; on an exact tie the node inserted first wins). Yaw is not part of
    // the distance, as in the 3D kd-tree.
    int best = -1;
    double best_d2 = 0.0;
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        const StateVec& s = nodes_[i].state_;
        const double d2 = SQ(s[0] - state[0]) + SQ(s[1] - state[1]) + SQ(s[2] - state[2]);
        if (best < 0 || d2 < best_d2) {
            best = static_cast<int>(i);
            best_d2 = d2;
        }
    }
    return best;
}

int RrtTree::depth(int node) const {
    int d = 0;
    while (node >= 0 && nodes_[static_cast<std::size_t>(node)].parent_ >= 0) {
        node = nodes_[static_cast<std::size_t>(node)].parent_;
        ++d;
    }
    return d;
}

bool RrtTree::connect(StateVec newState, bool sample_yaw) {
    // Find nearest neighbour
    const int newParent = nearest(newState);
    if (newParent < 0) {
        return false;
    }
    const StateVec parentState = nodes_[static_cast<std::size_t>(newParent)].state_;

    // Check for collision of new connection plus some overshoot distance.
    Eigen::Vector3d origin(parentState[0], parentState[1], parentState[2]);
    Eigen::Vector3d direction(newState[0] - origin[0], newState[1] - origin[1],
                              newState[2] - origin[2]);
    if (direction.norm() > params_.extensionRange_) {
        direction = params_.extensionRange_ * direction.normalized();
    }
    newState[0] = origin[0] + direction[0];
    newState[1] = origin[1] + direction[1];
    newState[2] = origin[2] + direction[2];
    const CellStatus status = manager_->getLineStatusBoundingBox(
        origin, direction + origin + direction.normalized() * params_.dOvershoot_,
        params_.boundingBox_);
    // MODIFIED: the multi-agent check (multiagent::isInCollision) is not
    // ported: one robot.
    if (status != CellStatus::kFree) {
        if (status == CellStatus::kOccupied) {
            ++stats_.edges_occupied;
        } else {
            ++stats_.edges_unknown;
        }
        return false;
    }
    ++stats_.edges_free;
    if (sample_yaw) {
        // Sample the new orientation
        newState[3] = 2.0 * kPi * (random_->uniform01() - 0.5);
    }
    // Create new node and insert into tree
    Node newNode;
    newNode.state_ = newState;
    newNode.parent_ = newParent;
    newNode.distance_ = nodes_[static_cast<std::size_t>(newParent)].distance_ + direction.norm();
    newNode.gain_ = nodes_[static_cast<std::size_t>(newParent)].gain_ +
                    gain(newNode.state_) * exp(-params_.degressiveCoeff_ * newNode.distance_);
    const int index = static_cast<int>(nodes_.size());
    nodes_.push_back(newNode);
    nodes_[static_cast<std::size_t>(newParent)].children_.push_back(index);

    // Update best IG and node if applicable
    if (newNode.gain_ > bestGain_) {
        bestGain_ = newNode.gain_;
        bestNode_ = index;
    }
    counter_++;
    return true;
}

void RrtTree::iterate(int /*iterations*/) {
    // In this function a new configuration is sampled and added to the tree.
    ++stats_.iterations;
    StateVec newState = StateVec::Zero();

    // MODIFIED: upstream samples uniformly in a sphere around the root whose
    // radius is the diagonal of the exploration box and throws away the
    // samples outside the box shrunk by half the robot box (softBounds
    // false, the default). With the root inside the box the sphere covers the
    // box, so a kept sample is uniform over the shrunk box: it is drawn there
    // directly. Planar tree (MODIFIED, new): z is the flight height.
    newState[0] = uniform(params_.minX_ + 0.5 * params_.boundingBox_.x(),
                          params_.maxX_ - 0.5 * params_.boundingBox_.x());
    newState[1] = uniform(params_.minY_ + 0.5 * params_.boundingBox_.y(),
                          params_.maxY_ - 0.5 * params_.boundingBox_.y());
    if (params_.planar_) {
        newState[2] = params_.planarZ_;
    } else {
        newState[2] = uniform(params_.minZ_ + 0.5 * params_.boundingBox_.z(),
                              params_.maxZ_ - 0.5 * params_.boundingBox_.z());
    }
    connect(newState, true);
}

void RrtTree::initialize() {
    // This function is to initialize the tree, including insertion of remainder of previous best branch.
    Node root;
    root.distance_ = 0.0;
    root.gain_ = params_.zero_gain_;
    root.parent_ = -1;
    // exact_root (its default, true): the first two trees at the pose of the
    // caller (upstream: the odometry; here: the executed pose), every later
    // tree at exact_root_, the planned end of the last edge getBestEdge
    // returned. A path back does not update it.
    if (params_.exact_root_) {
        if (iterationCount_ <= 1) {
            exact_root_ = root_;
        }
        root.state_ = exact_root_;
    } else {
        root.state_ = root_;
    }
    if (params_.planar_) {
        root.state_[2] = params_.planarZ_;
    }
    nodes_.clear();
    nodes_.push_back(root);
    rootNode_ = 0;
    iterationCount_++;

    // Insert all nodes of the remainder of the previous best branch, checking for collisions and
    // recomputing the gain.
    for (std::vector<StateVec>::const_reverse_iterator iter = bestBranchMemory_.rbegin();
         iter != bestBranchMemory_.rend(); ++iter) {
        ++stats_.memory_offered;
        if (connect(*iter, false)) {
            ++stats_.memory_reinserted;
        }
    }
}

std::vector<StateVec> RrtTree::getBestEdge() {
    // This function returns the first edge of the best branch
    std::vector<StateVec> ret;
    int current = bestNode_;
    if (current >= 0 && nodes_[static_cast<std::size_t>(current)].parent_ >= 0) {
        while (nodes_[static_cast<std::size_t>(current)].parent_ != rootNode_ &&
               nodes_[static_cast<std::size_t>(current)].parent_ >= 0) {
            current = nodes_[static_cast<std::size_t>(current)].parent_;
        }
        const int parent = nodes_[static_cast<std::size_t>(current)].parent_;
        // MODIFIED: the two end states instead of samplePath() between them.
        ret.push_back(nodes_[static_cast<std::size_t>(parent)].state_);
        ret.push_back(nodes_[static_cast<std::size_t>(current)].state_);
        history_.push(nodes_[static_cast<std::size_t>(parent)].state_);
        exact_root_ = nodes_[static_cast<std::size_t>(current)].state_;
    }
    return ret;
}

std::vector<StateVec> RrtTree::getBestBranch() {
    // MODIFIED (new): the whole_branch variant.
    std::vector<StateVec> ret;
    int current = bestNode_;
    if (current >= 0 && nodes_[static_cast<std::size_t>(current)].parent_ >= 0) {
        while (current >= 0) {
            ret.push_back(nodes_[static_cast<std::size_t>(current)].state_);
            current = nodes_[static_cast<std::size_t>(current)].parent_;
        }
        std::reverse(ret.begin(), ret.end());
        history_.push(ret.front());
        exact_root_ = ret.back();  // the planned end of the returned path
    }
    return ret;
}

double RrtTree::gain(const StateVec& state) {
    // This function computes the gain
    ++stats_.gain_evaluations;
    double gain = 0.0;
    const double disc = manager_->getResolution();
    Eigen::Vector3d origin(state[0], state[1], state[2]);
    Eigen::Vector3d vec;
    double rangeSq = pow(params_.gainRange_, 2.0);
    // MODIFIED: the plane normals rotated by the yaw (and normalised) are
    // computed once per call, not once per point and plane (same values).
    std::vector<std::vector<Eigen::Vector3d> > normals = params_.camBoundNormals_;
    for (std::vector<Eigen::Vector3d>& planes : normals) {
        for (Eigen::Vector3d& n : planes) {
            const Eigen::Vector3d normal = Eigen::AngleAxisd(state[3], Eigen::Vector3d::UnitZ()) * n;
            n = normal.normalized();
        }
    }
    // Iterate over all nodes within the allowed distance
    for (vec[0] = std::max(state[0] - params_.gainRange_, params_.minX_);
         vec[0] < std::min(state[0] + params_.gainRange_, params_.maxX_); vec[0] += disc) {
        for (vec[1] = std::max(state[1] - params_.gainRange_, params_.minY_);
             vec[1] < std::min(state[1] + params_.gainRange_, params_.maxY_); vec[1] += disc) {
            for (vec[2] = std::max(state[2] - params_.gainRange_, params_.minZ_);
                 vec[2] < std::min(state[2] + params_.gainRange_, params_.maxZ_); vec[2] += disc) {
                Eigen::Vector3d dir = vec - origin;
                // Skip if distance is too large
                if (dir.transpose().dot(dir) > rangeSq) {
                    continue;
                }
                bool insideAFieldOfView = false;
                // Check that voxel center is inside one of the fields of view.
                for (const std::vector<Eigen::Vector3d>& planes : normals) {
                    bool inThisFieldOfView = true;
                    for (const Eigen::Vector3d& normal : planes) {
                        double val = dir.dot(normal);
                        if (val < SQRT2 * disc) {
                            inThisFieldOfView = false;
                            break;
                        }
                    }
                    if (inThisFieldOfView) {
                        insideAFieldOfView = true;
                        break;
                    }
                }
                if (!insideAFieldOfView) {
                    continue;
                }
                // Check cell status and add to the gain considering the corresponding factor.
                // MODIFIED: upstream calls getCellProbabilityPoint(vec, &probability);
                // the probability is unused there (the probabilistic gain is a TODO)
                // and both look the point up with the same octree search.
                const CellStatus node = manager_->getCellStatusPoint(vec);
                if (node == CellStatus::kUnknown) {
                    // Rayshooting to evaluate inspectability of cell
                    if (CellStatus::kOccupied != manager_->getVisibility(origin, vec, false)) {
                        gain += params_.igUnmapped_;
                    }
                }
                // MODIFIED: free and occupied voxels add igFree_ and
                // igOccupied_ upstream, both 0 (defaults and exploration.yaml).
            }
        }
    }
    // Scale with volume
    gain *= pow(disc, 3.0);
    // MODIFIED: no mesh, so no inspectable-area gain (igArea_ 0 in exploration.yaml).
    return gain;
}

std::vector<StateVec> RrtTree::getPathBackToPrevious() {
    std::vector<StateVec> ret;
    if (history_.empty()) {
        return ret;
    }
    // MODIFIED: the two end states instead of samplePath() between them. As
    // upstream the path back starts at the pose of the caller (root_), and
    // exact_root_ is not changed.
    ret.push_back(root_);
    ret.push_back(history_.top());
    history_.pop();
    return ret;
}

void RrtTree::memorizeBestBranch() {
    bestBranchMemory_.clear();
    int current = bestNode_;
    while (current >= 0 && nodes_[static_cast<std::size_t>(current)].parent_ >= 0 &&
           nodes_[static_cast<std::size_t>(nodes_[static_cast<std::size_t>(current)].parent_)]
                   .parent_ >= 0) {
        bestBranchMemory_.push_back(nodes_[static_cast<std::size_t>(current)].state_);
        current = nodes_[static_cast<std::size_t>(current)].parent_;
    }
}

void RrtTree::clear() {
    nodes_.clear();
    rootNode_ = -1;

    counter_ = 0;
    bestGain_ = params_.zero_gain_;
    bestNode_ = -1;
    stats_ = TreeStats();
}

// =============================================================================
// nbvp.hpp plannerCallback (lines 160-219)
// =============================================================================

const char* planOutcomeName(PlanOutcome outcome) {
    switch (outcome) {
        case PlanOutcome::BEST_EDGE:
            return "best_edge";
        case PlanOutcome::BEST_BRANCH:
            return "best_branch";
        case PlanOutcome::LIMIT_BEST_EDGE:
            return "limit_best_edge";
        case PlanOutcome::PATH_BACK:
            return "path_back";
        case PlanOutcome::PATH_BACK_EMPTY:
            return "path_back_empty";
        case PlanOutcome::NO_GAIN_DONE:
            return "no_gain_done";
        case PlanOutcome::FINISHED:
            return "finished";
        case PlanOutcome::NO_MAP:
            return "no_map";
    }
    return "unknown";
}

Planner::Planner(const Params& params) : params_(params) {
    params_.camBoundNormals_ =
        cameraBoundNormals(params_.camPitch_, params_.camHorizontal_, params_.camVertical_);
    tree_.setParams(params_);
}

PlanResult Planner::plan(const MapInterface& map, RandomSource& random, const StateVec& root,
                         bool whole_branch) {
    PlanResult result;
    const auto fill = [&](PlanOutcome outcome) {
        result.outcome = outcome;
        last_outcome_ = outcome;  // MODIFIED (new): for undoLastPlan()
        result.nodes = tree_.getCounter();
        result.best_gain = tree_.bestGain();
        result.best_depth = tree_.depth(tree_.bestNode());
        result.best_distance =
            tree_.bestNode() >= 0
                ? tree_.nodes()[static_cast<std::size_t>(tree_.bestNode())].distance_
                : 0.0;
        result.has_tree_root = !tree_.nodes().empty();
        if (result.has_tree_root) {
            result.tree_root = tree_.nodes().front().state_;
        }
        result.stats = tree_.stats();
    };
    // Check that planner is ready to compute path.
    if (finished_) {
        // upstream: "Exploration finished. Not planning any further moves."
        result.outcome = PlanOutcome::FINISHED;
        last_outcome_ = result.outcome;
        return result;
    }
    tree_.setMap(&map);
    tree_.setRandom(&random);
    tree_.setRoot(root);

    // Clear old tree and reinitialize.
    tree_.clear();
    tree_.initialize();
    // MODIFIED (new): kept for undoLastPlan(): the history, the remembered
    // branch and exact_root_ as this tree starts (initialize() changes only
    // exact_root_, and only for the first two trees).
    before_last_plan_ = tree_.memory();
    // Iterate the tree construction method.
    int loopCount = 0;
    bool limit_hit = false;  // MODIFIED (new): the limitBestEdge_ variant
    while (!tree_.gainFound() || tree_.getCounter() < params_.initIterations_) {
        if (tree_.getCounter() > params_.cuttoffIterations_) {
            // "No gain found, shutting down" (upstream: ros::shutdown()).
            finished_ = true;
            result.loop_count = loopCount;
            fill(PlanOutcome::NO_GAIN_DONE);
            return result;
        }
        if (loopCount > params_.maxFailedIterationsFactor_ * (tree_.getCounter() + 1)) {
            if (params_.limitBestEdge_ && tree_.gainFound()) {
                // MODIFIED (new, a labelled variant): the best edge found so
                // far, extracted below as after a full tree.
                limit_hit = true;
                break;
            }
            // "Exceeding maximum failed iterations, return to previous point!"
            result.path = tree_.getPathBackToPrevious();
            result.loop_count = loopCount;
            fill(result.path.empty() ? PlanOutcome::PATH_BACK_EMPTY : PlanOutcome::PATH_BACK);
            return result;
        }
        tree_.iterate(1);
        loopCount++;
    }
    result.loop_count = loopCount;
    result.limit_hit = limit_hit;
    if (whole_branch) {
        // MODIFIED (new): the whole_branch variant flies to the best node.
        result.path = tree_.getBestBranch();
        tree_.forgetBestBranch();
        fill(PlanOutcome::BEST_BRANCH);
    } else {
        // Extract the best edge.
        result.path = tree_.getBestEdge();
        tree_.memorizeBestBranch();
        fill(limit_hit ? PlanOutcome::LIMIT_BEST_EDGE : PlanOutcome::BEST_EDGE);
    }
    // The multi-agent segment of upstream is not ported (one robot).
    return result;
}

void Planner::undoLastPlan() {
    // MODIFIED (new): a goal the simulator's executor refused (see the header).
    tree_.restoreMemory(before_last_plan_);
    if (last_outcome_ == PlanOutcome::BEST_EDGE || last_outcome_ == PlanOutcome::LIMIT_BEST_EDGE ||
        last_outcome_ == PlanOutcome::BEST_BRANCH) {
        tree_.forgetBestBranch();
    }
}

}  // namespace nbvInspection
