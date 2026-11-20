/**
 * @file nbvp_policy.cpp
 * @brief NBVP policy of the HELIX teleport simulator (see nbvp_policy.h).
 * @author Anonymous Authors
 * @date 2026
 */

#include "helix_sim/nbvp_policy.h"

#include "helix_sim/layers.h"
#include "helix_sim/nbvp_map.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace helix_sim {

namespace {

std::string fixed(double value, int digits) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, value);
    return buf;
}

bool parseNumber(const std::string& text, double& value) {
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return !text.empty() && !std::isspace(static_cast<unsigned char>(text[0])) &&
           end != nullptr && *end == '\0' && std::isfinite(value);
}

bool parseCount(const std::string& text, int& value) {
    double number = 0.0;
    if (!parseNumber(text, number) || number < 0.0 || number > 1e9 ||
        number != std::floor(number)) {
        return false;
    }
    value = static_cast<int>(number);
    return true;
}

bool parseBool(const std::string& text, bool& value) {
    if (text == "true" || text == "1") {
        value = true;
        return true;
    }
    if (text == "false" || text == "0") {
        value = false;
        return true;
    }
    return false;
}

/// The seeded policy stream as the planner's random source.
class SimRngSource : public nbvInspection::RandomSource {
public:
    explicit SimRngSource(SimRng& rng) : rng_(rng) {}
    double uniform01() override { return rng_.uniform(); }

private:
    SimRng& rng_;
};

const char* outcomeReason(nbvInspection::PlanOutcome outcome) {
    using nbvInspection::PlanOutcome;
    switch (outcome) {
        case PlanOutcome::BEST_EDGE:
            return "the first edge of the best branch";
        case PlanOutcome::BEST_BRANCH:
            return "the whole best branch (whole_branch variant)";
        case PlanOutcome::LIMIT_BEST_EDGE:
            return "more than 1000 (n + 1) iterations with a gain: the first edge of the best "
                   "branch (on_limit=best_edge variant)";
        case PlanOutcome::PATH_BACK:
            return "more than 1000 (n + 1) iterations: back to the previous point";
        case PlanOutcome::PATH_BACK_EMPTY:
            return "more than 1000 (n + 1) iterations and no previous point in every try: "
                   "no goal (a temporary failure, not the end)";
        case PlanOutcome::NO_GAIN_DONE:
            return "more than cutoff_iterations nodes and no gain above zero_gain: "
                   "exploration finished";
        case PlanOutcome::FINISHED:
            return "exploration finished in an earlier step: no planning";
        case PlanOutcome::NO_MAP:
            return "no map";
    }
    return "";
}

}  // namespace

NbvpPolicyConfig nbvpConfigFrom(const SimConfig& config) {
    NbvpPolicyConfig c;
    c.margin_xy = config.bounds_margin_xy;
    c.z_flight = config.z_flight;
    c.cam_pitch_deg = config.camera.mount_pitch_deg;
    c.cam_hfov_deg = config.camera.hfov_deg;
    c.cam_vfov_deg = config.camera.vfov_deg;
    return c;
}

bool applyNbvpParams(const std::map<std::string, std::string>& params, NbvpPolicyConfig& c,
                     std::string* error) {
    const auto fail = [&](const std::string& what) {
        if (error != nullptr) {
            *error = "nbvp: " + what;
        }
        return false;
    };
    for (const auto& kv : params) {
        const std::string& key = kv.first;
        double v = 0.0;
        const bool number = parseNumber(kv.second, v);
        bool ok = false;
        if (key == "gain_range") {
            ok = number && v > 0.0 && ((c.gain_range = v), true);
        } else if (key == "lambda") {
            ok = number && v >= 0.0 && ((c.lambda = v), true);
        } else if (key == "extension_range") {
            ok = number && v > 0.0 && ((c.extension_range = v), true);
        } else if (key == "bbx_x") {
            ok = number && v >= 0.0 && ((c.bbx_x = v), true);
        } else if (key == "bbx_y") {
            ok = number && v >= 0.0 && ((c.bbx_y = v), true);
        } else if (key == "bbx_z") {
            ok = number && v >= 0.0 && ((c.bbx_z = v), true);
        } else if (key == "overshoot") {
            ok = number && v >= 0.0 && ((c.overshoot = v), true);
        } else if (key == "initial_iterations") {
            ok = parseCount(kv.second, c.initial_iterations);
        } else if (key == "cutoff_iterations") {
            ok = parseCount(kv.second, c.cutoff_iterations);
        } else if (key == "zero_gain") {
            ok = number && ((c.zero_gain = v), true);
        } else if (key == "margin_xy") {
            ok = number && v > 0.0 && ((c.margin_xy = v), true);
        } else if (key == "z_min") {
            ok = number && ((c.z_min = v), true);
        } else if (key == "z_max") {
            ok = number && ((c.z_max = v), true);
        } else if (key == "whole_branch") {
            ok = parseBool(kv.second, c.whole_branch);
        } else if (key == "exact_root") {
            ok = parseBool(kv.second, c.exact_root);
        } else if (key == "empty_retries") {
            ok = parseCount(kv.second, c.empty_retries);
        } else if (key == "on_limit") {
            ok = kv.second == "path_back" || kv.second == "best_edge";
            c.limit_best_edge = kv.second == "best_edge";
        }
        if (!ok) {
            return fail("bad parameter " + key + "=" + kv.second +
                        " (gain_range > 0, lambda >= 0, extension_range > 0, bbx_x, bbx_y, "
                        "bbx_z >= 0, overshoot >= 0, initial_iterations, cutoff_iterations and "
                        "empty_retries integers >= 0, zero_gain, margin_xy > 0, z_min, "
                        "z_max, whole_branch=true|false, exact_root=true|false, "
                        "on_limit=path_back|best_edge)");
        }
    }
    if (!(c.z_min < c.z_max)) {
        return fail("z_min must be below z_max");
    }
    if (!(c.bbx_x < 2.0 * c.margin_xy) || !(c.bbx_y < 2.0 * c.margin_xy)) {
        return fail("the robot box must fit into the exploration box");
    }
    if (c.z_flight < c.z_min + 0.5 * c.bbx_z || c.z_flight > c.z_max - 0.5 * c.bbx_z) {
        return fail("the flight height " + fixed(c.z_flight, 3) +
                    " m must lie in [z_min + bbx_z / 2, z_max - bbx_z / 2]");
    }
    return true;
}

nbvInspection::Params nbvpParams(const NbvpPolicyConfig& c, double start_x, double start_y) {
    nbvInspection::Params p;
    p.camPitch_ = {c.cam_pitch_deg};
    p.camHorizontal_ = {c.cam_hfov_deg};
    p.camVertical_ = {c.cam_vfov_deg};
    p.igUnmapped_ = 1.0;
    p.gainRange_ = c.gain_range;
    p.degressiveCoeff_ = c.lambda;
    p.zero_gain_ = c.zero_gain;
    p.dOvershoot_ = c.overshoot;
    p.extensionRange_ = c.extension_range;
    p.initIterations_ = c.initial_iterations;
    p.cuttoffIterations_ = c.cutoff_iterations;
    p.exact_root_ = c.exact_root;
    p.minX_ = start_x - c.margin_xy;
    p.maxX_ = start_x + c.margin_xy;
    p.minY_ = start_y - c.margin_xy;
    p.maxY_ = start_y + c.margin_xy;
    p.minZ_ = c.z_min;
    p.maxZ_ = c.z_max;
    p.boundingBox_ = Eigen::Vector3d(c.bbx_x, c.bbx_y, c.bbx_z);
    p.planar_ = true;
    p.planarZ_ = c.z_flight;
    p.limitBestEdge_ = c.limit_best_edge;
    return p;
}

NbvpPolicy::NbvpPolicy(const NbvpPolicyConfig& config) : config_(config) {}

std::vector<Goal> NbvpPolicy::plan(const PolicyInput& input) {
    using nbvInspection::PlanOutcome;
    step_ = input.step;
    pose_x_ = input.pose.x;
    pose_y_ = input.pose.y;
    last_ = nbvInspection::PlanResult();
    reason_.clear();
    has_goal_ = false;
    goal_ = Goal();
    edge_length_ = 0.0;
    executed_ = -2;
    rejected_.clear();
    tries_ = 0;
    iterations_step_ = 0;
    undone_ = false;
    ++cycles_;

    std::vector<Goal> goals;
    const PlannerLayers* layers = static_cast<const PlannerLayers*>(input.extra);
    const hesfm::HelixOccupancy* occupancy = layers != nullptr ? layers->occupancy : nullptr;
    if (occupancy == nullptr || input.rng == nullptr || occupancy->size() == 0) {
        last_.outcome = PlanOutcome::NO_MAP;
        reason_ = occupancy == nullptr ? "no free-space layer"
                                       : (input.rng == nullptr ? "no random stream"
                                                               : "the free-space layer is empty");
        ++outcomes_[nbvInspection::planOutcomeName(last_.outcome)];
        ++empty_unfinished_;
        return goals;
    }
    if (!planner_) {
        // The exploration box is centred on the start pose, like the map box.
        start_x_ = input.pose.x;
        start_y_ = input.pose.y;
        planner_.reset(new nbvInspection::Planner(nbvpParams(config_, start_x_, start_y_)));
    }
    const HelixNbvpMap map(*occupancy);
    SimRngSource random(*input.rng);
    // The executed pose (upstream: the odometry). It roots the first two trees
    // and every path back; later trees start at the planned end of the last
    // edge (exact_root, see the file header).
    const nbvInspection::StateVec root(input.pose.x, input.pose.y, config_.z_flight,
                                       input.pose.yaw);
    // An empty path back is a temporary failure upstream: the exploration
    // node hovers 1 s and calls the planner again with a fresh tree. The map
    // does not change while the robot hovers, so the calls are made here, in
    // this step, at most empty_retries more times (see the file header).
    while (true) {
        last_ = planner_->plan(map, random, root, config_.whole_branch);
        ++tries_;
        iterations_step_ += last_.loop_count;
        iterations_total_ += last_.loop_count;
        nodes_total_ += last_.nodes;
        gain_evaluations_total_ += last_.stats.gain_evaluations;
        if (last_.outcome != PlanOutcome::PATH_BACK_EMPTY || tries_ > config_.empty_retries) {
            break;
        }
    }
    ++outcomes_[nbvInspection::planOutcomeName(last_.outcome)];
    if (tries_ > 1) {
        retries_total_ += tries_ - 1;
        ++retried_steps_;
        retry_goals_ += last_.path.size() >= 2 ? 1 : 0;
    }
    if (last_.outcome == PlanOutcome::NO_GAIN_DONE) {
        finished_step_ = input.step;
    }

    if (last_.path.size() >= 2) {
        const nbvInspection::StateVec& to = last_.path.back();
        goal_.x = to[0];
        goal_.y = to[1];
        goal_.z = config_.z_flight;
        goal_.yaw = to[3];
        switch (last_.outcome) {
            case PlanOutcome::BEST_BRANCH:
                goal_.type = "nbvp_branch";
                goal_.score = last_.best_gain;
                break;
            case PlanOutcome::PATH_BACK:
                goal_.type = "nbvp_back";
                goal_.score = 0.0;
                break;
            case PlanOutcome::LIMIT_BEST_EDGE:
                goal_.type = "nbvp_limit";
                goal_.score = last_.best_gain;
                break;
            default:
                goal_.type = "nbvp";
                goal_.score = last_.best_gain;
                break;
        }
        edge_length_ = std::hypot(to[0] - root[0], to[1] - root[1]);
        has_goal_ = true;
        goals.push_back(goal_);
    } else {
        reason_ = outcomeReason(last_.outcome);
        if (!planner_->finished()) {
            ++empty_unfinished_;
        }
    }
    return goals;
}

void NbvpPolicy::onCycle(const CycleFeedback& feedback) {
    executed_ = feedback.executed;
    if (feedback.executed >= 0) {
        ++goals_executed_;
    } else if (!feedback.examined.empty()) {
        rejected_ = feedback.examined.front();
        ++rejected_by_reason_[rejected_];
    }
    if (feedback.executed < 0 && has_goal_ && planner_) {
        // The robot did not fly this step's goal: its history entry, the
        // planned root of the next tree and the remembered branch must not
        // stay as if it had.
        planner_->undoLastPlan();
        undone_ = true;
        ++undone_total_;
    }
}

std::string NbvpPolicy::cycleJson() const {
    std::ostringstream o;
    const nbvInspection::TreeStats& s = last_.stats;
    o << "{\"outcome\": \"" << nbvInspection::planOutcomeName(last_.outcome) << "\", \"reason\": \""
      << (has_goal_ ? outcomeReason(last_.outcome) : reason_) << "\""
      << ", \"tries\": " << tries_ << ", \"iterations_all_tries\": " << iterations_step_
      << ", \"iterations\": " << last_.loop_count << ", \"nodes\": " << last_.nodes
      << ", \"edges\": {\"free\": " << s.edges_free << ", \"occupied\": " << s.edges_occupied
      << ", \"unknown\": " << s.edges_unknown << "}"
      << ", \"memory\": {\"offered\": " << s.memory_offered
      << ", \"reinserted\": " << s.memory_reinserted << ", \"kept\": "
      << (planner_ ? planner_->tree().bestBranchMemory().size() : 0) << "}"
      << ", \"history\": " << (planner_ ? planner_->tree().historySize() : 0)
      << ", \"gain_evaluations\": " << s.gain_evaluations
      << ", \"best_gain\": " << fixed(last_.best_gain, 6) << ", \"best_depth\": " << last_.best_depth
      << ", \"best_distance\": " << fixed(last_.best_distance, 4) << ", \"tree_root\": ";
    // The root of the tree (exact_root: the planned end of the last edge
    // after the first two trees) and its distance from the robot.
    if (last_.has_tree_root) {
        o << "{\"x\": " << fixed(last_.tree_root[0], 4) << ", \"y\": "
          << fixed(last_.tree_root[1], 4) << ", \"offset\": "
          << fixed(std::hypot(last_.tree_root[0] - pose_x_, last_.tree_root[1] - pose_y_), 4)
          << "}";
    } else {
        o << "null";
    }
    o << ", \"goal\": ";
    if (has_goal_) {
        o << "{\"type\": \"" << goal_.type << "\", \"x\": " << fixed(goal_.x, 4)
          << ", \"y\": " << fixed(goal_.y, 4) << ", \"yaw\": " << fixed(goal_.yaw, 4)
          << ", \"length\": " << fixed(edge_length_, 4) << ", \"waypoints\": "
          << last_.path.size() << "}";
    } else {
        o << "null";
    }
    o << ", \"executed\": ";
    if (executed_ == -2) {
        o << "null";
    } else {
        o << (executed_ >= 0 ? "true" : "false");
    }
    o << ", \"rejected\": ";
    if (rejected_.empty()) {
        o << "null";
    } else {
        o << "\"" << rejected_ << "\"";
    }
    o << ", \"undone\": " << (undone_ ? "true" : "false") << "}";
    return o.str();
}

std::string NbvpPolicy::describeJson() const {
    const NbvpPolicyConfig& c = config_;
    std::ostringstream o;
    o << "{\"source\": \"github.com/ethz-asl/nbvplanner 5c07657 (Apache-2.0), plain C++ port "
         "in src/tools/helix_sim/nbvp\""
      << ", \"gain_range\": " << fixed(c.gain_range, 4) << ", \"lambda\": " << fixed(c.lambda, 4)
      << ", \"extension_range\": " << fixed(c.extension_range, 4) << ", \"robot_box\": ["
      << fixed(c.bbx_x, 3) << ", " << fixed(c.bbx_y, 3) << ", " << fixed(c.bbx_z, 3) << "]"
      << ", \"overshoot\": " << fixed(c.overshoot, 4)
      << ", \"initial_iterations\": " << c.initial_iterations
      << ", \"cutoff_iterations\": " << c.cutoff_iterations
      << ", \"max_failed_iterations_factor\": 1000"
      << ", \"zero_gain\": " << fixed(c.zero_gain, 6) << ", \"margin_xy\": " << fixed(c.margin_xy, 3)
      << ", \"z_min\": " << fixed(c.z_min, 3) << ", \"z_max\": " << fixed(c.z_max, 3)
      << ", \"z_flight\": " << fixed(c.z_flight, 3) << ", \"camera\": {\"pitch_deg\": "
      << fixed(c.cam_pitch_deg, 3) << ", \"hfov_deg\": " << fixed(c.cam_hfov_deg, 3)
      << ", \"vfov_deg\": " << fixed(c.cam_vfov_deg, 3) << "}"
      << ", \"planar\": true, \"whole_branch\": " << (c.whole_branch ? "true" : "false")
      << ", \"exact_root\": " << (c.exact_root ? "true" : "false")
      << ", \"empty_retries\": " << c.empty_retries
      << ", \"on_limit\": \"" << (c.limit_best_edge ? "best_edge" : "path_back") << "\""
      << ", \"box\": ";
    if (planner_) {
        const nbvInspection::Params& p = planner_->params();
        o << "[" << fixed(p.minX_, 3) << ", " << fixed(p.maxX_, 3) << ", " << fixed(p.minY_, 3)
          << ", " << fixed(p.maxY_, 3) << ", " << fixed(p.minZ_, 3) << ", " << fixed(p.maxZ_, 3)
          << "]";
    } else {
        o << "null";
    }
    o << ",\n    \"cycles\": " << cycles_ << ", \"outcomes\": {";
    bool first = true;
    for (const auto& kv : outcomes_) {
        o << (first ? "" : ", ") << "\"" << kv.first << "\": " << kv.second;
        first = false;
    }
    o << "}, \"goals_executed\": " << goals_executed_ << ", \"rejected\": {";
    first = true;
    for (const auto& kv : rejected_by_reason_) {
        o << (first ? "" : ", ") << "\"" << kv.first << "\": " << kv.second;
        first = false;
    }
    o << "}, \"iterations_total\": " << iterations_total_ << ", \"nodes_total\": " << nodes_total_
      << ", \"gain_evaluations_total\": " << gain_evaluations_total_
      << ", \"retries_total\": " << retries_total_ << ", \"retried_steps\": " << retried_steps_
      << ", \"retry_goals\": " << retry_goals_ << ", \"empty_unfinished\": " << empty_unfinished_
      << ", \"refused_undone\": " << undone_total_
      << ", \"finished\": " << (finished() ? "true" : "false") << ", \"finished_step\": ";
    if (finished_step_ >= 0) {
        o << finished_step_;
    } else {
        o << "null";
    }
    o << "}";
    return o.str();
}

std::unique_ptr<Policy> makeNbvpPolicy(const PolicyOptions& options) {
    const SimConfig fallback = defaultSimConfig();
    NbvpPolicyConfig config = nbvpConfigFrom(options.config != nullptr ? *options.config : fallback);
    if (!applyNbvpParams(options.params, config, options.error)) {
        return nullptr;
    }
    return std::unique_ptr<Policy>(new NbvpPolicy(config));
}

}  // namespace helix_sim
