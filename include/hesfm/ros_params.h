/**
 * @file ros_params.h
 * @brief Shared ROS parameter loading for the HESFM evidential extensions
 * @author Anonymous Authors
 * @date 2026
 *
 * Header-only helper used by both hesfm_mapper_node and HESFMMapperNodelet to
 * load the optional parts (FA gating, DST source fusion, functional layer,
 * affordance corridors) from the ROS parameter server into HESFMConfig.
 * Keeping the list in one place prevents node/nodelet drift.
 */

#ifndef HESFM_ROS_PARAMS_H_
#define HESFM_ROS_PARAMS_H_

#include <ros/ros.h>
#include <string>
#include <vector>
#include <set>
#include "hesfm/config.h"

namespace hesfm {

/// Read a YAML int list into a std::set<int>, keeping @p out unchanged if absent.
inline void loadClassSetParam(const ros::NodeHandle& pnh,
                              const std::string& name,
                              std::set<int>& out) {
    std::vector<int> v;
    if (pnh.getParam(name, v)) {
        out = std::set<int>(v.begin(), v.end());
    }
}

/// The classes a robot can drive on. functional/traversable_classes is the key to use, @p navigation holds the
/// value of the older navigation/traversable_classes.
inline std::vector<int> traversableClasses(const ros::NodeHandle& pnh, const HESFMConfig& config,
                                           const std::vector<int>& navigation) {
    const std::set<int>& set = config.functional.traversable_classes;
    return pnh.hasParam("functional/traversable_classes") ? std::vector<int>(set.begin(), set.end()) : navigation;
}

/**
 * @brief Load the evidential-extension parameters (kernel FA gating, source
 *        fusion, EMA decay, functional layer, corridors) into @p config.
 *
 * Call AFTER the legacy parameter loading so the new keys override defaults
 * but never clobber values the caller has already set elsewhere.
 */
inline void loadEvidentialParams(const ros::NodeHandle& pnh, HESFMConfig& config) {
    // --- Kernel: FA gating + paper kernel forms ---------------
    pnh.param("kernel/uncertainty_onset", config.kernel.uncertainty_onset,
              config.kernel.uncertainty_onset);
    pnh.param("kernel/use_fa_gating", config.kernel.use_fa_gating,
              config.kernel.use_fa_gating);
    pnh.param("kernel/use_paper_sparse_kernel", config.kernel.use_paper_sparse_kernel,
              config.kernel.use_paper_sparse_kernel);
    pnh.param("kernel/shape", config.kernel.shape, config.kernel.shape);
    pnh.param("kernel/anisotropy_gate", config.kernel.anisotropy_gate, config.kernel.anisotropy_gate);
    std::string length;
    if (pnh.getParam("kernel/length_scale_mode", length)) {
        config.kernel.length_scale_mode = length == "fixed"  ? LengthScaleMode::FIXED
                                        : length == "metric" ? LengthScaleMode::METRIC
                                                             : LengthScaleMode::ADAPTIVE;
    }

    // --- Uncertainty: source fusion + geometric form ----------
    std::string fusion_mode =
        (config.uncertainty.fusion_mode == FusionMode::DST) ? "dst" : "averaging";
    pnh.param<std::string>("uncertainty/fusion_mode", fusion_mode, fusion_mode);
    config.uncertainty.fusion_mode =
        (fusion_mode == "averaging" || fusion_mode == "avg" ||
         fusion_mode == "linear" || fusion_mode == "sum")
            ? FusionMode::AVERAGING : FusionMode::DST;
    pnh.param("uncertainty/use_paper_geometric", config.uncertainty.use_paper_geometric,
              config.uncertainty.use_paper_geometric);
    pnh.param("uncertainty/geo_range_sigma", config.uncertainty.geo_range_sigma,
              config.uncertainty.geo_range_sigma);
    pnh.param("uncertainty/coherence_sigma", config.uncertainty.coherence_sigma,
              config.uncertainty.coherence_sigma);
    // Per-source ablation switches. Without these four the flags would parse from
    // YAML and from the benchmark's --set but be silently ignored by the ROS
    // nodes, which is the silent-no-op failure mode that made conflict-driven
    // splitting look implemented when it was inert.
    pnh.param("uncertainty/use_evidential", config.uncertainty.use_evidential,
              config.uncertainty.use_evidential);
    pnh.param("uncertainty/use_coherence", config.uncertainty.use_coherence,
              config.uncertainty.use_coherence);
    pnh.param("uncertainty/use_geometric", config.uncertainty.use_geometric,
              config.uncertainty.use_geometric);
    pnh.param("uncertainty/use_temporal", config.uncertainty.use_temporal,
              config.uncertainty.use_temporal);

    // --- Map: evidential accumulator aging ---------------------------------
    pnh.param("map/evidential_ema_decay", config.map.evidential_ema_decay,
              config.map.evidential_ema_decay);
    // What feeds the map, how a cell fuses it, and the range-following kernel
    pnh.param("map/evidence", config.map.evidence, config.map.evidence);
    pnh.param("map/fusion", config.map.fusion, config.map.fusion);
    pnh.param("map/dirichlet_prior", config.map.dirichlet_prior, config.map.dirichlet_prior);
    pnh.param("map/view_correlation", config.map.view_correlation, config.map.view_correlation);
    pnh.param("map/base_rate", config.map.base_rate, config.map.base_rate);
    pnh.param("map/reach_min", config.map.reach_min, config.map.reach_min);
    pnh.param("map/reach_max", config.map.reach_max, config.map.reach_max);
    pnh.param("map/reach_slope", config.map.reach_slope, config.map.reach_slope);
    pnh.param("map/reach_dilution", config.map.reach_dilution, config.map.reach_dilution);
    pnh.param("map/one_hot", config.map.one_hot, config.map.one_hot);
    pnh.param("map/occupied_weight", config.map.occupied_weight, config.map.occupied_weight);
    pnh.param("functional/risk_aversion", config.functional.risk_aversion,
              config.functional.risk_aversion);

    // --- Functional layer + evidential costmap ----------------
    pnh.param("functional/enable", config.functional.enable, config.functional.enable);
    // Deployment environment: f_supp/f_door indoors only.
    std::string environment =
        (config.functional.environment == Environment::OUTDOOR) ? "outdoor" : "indoor";
    pnh.param<std::string>("functional/environment", environment, environment);
    config.functional.environment =
        (environment == "outdoor" || environment == "offroad" || environment == "off-road")
            ? Environment::OUTDOOR : Environment::INDOOR;
    loadClassSetParam(pnh, "functional/traversable_classes",
                      config.functional.traversable_classes);
    loadClassSetParam(pnh, "functional/obstacle_classes",
                      config.functional.obstacle_classes);
    loadClassSetParam(pnh, "functional/support_classes",
                      config.functional.support_classes);
    loadClassSetParam(pnh, "functional/door_classes",
                      config.functional.door_classes);
    pnh.param("functional/lambda_u", config.functional.lambda_u,
              config.functional.lambda_u);
    pnh.param("functional/lambda_delta", config.functional.lambda_delta,
              config.functional.lambda_delta);
    pnh.param("functional/normal_z_threshold", config.functional.normal_z_threshold,
              config.functional.normal_z_threshold);
    pnh.param("functional/w_trav", config.functional.w_trav, config.functional.w_trav);
    pnh.param("functional/w_obs",  config.functional.w_obs,  config.functional.w_obs);
    pnh.param("functional/w_unc",  config.functional.w_unc,  config.functional.w_unc);
    pnh.param("functional/w_conf", config.functional.w_conf, config.functional.w_conf);
    pnh.param("functional/w_door", config.functional.w_door, config.functional.w_door);
    pnh.param("functional/w_door_sem",  config.functional.w_door_sem,
              config.functional.w_door_sem);
    pnh.param("functional/w_door_trav", config.functional.w_door_trav,
              config.functional.w_door_trav);
    pnh.param("functional/w_door_geo",  config.functional.w_door_geo,
              config.functional.w_door_geo);
    pnh.param("functional/door_theta_thresh", config.functional.door_theta_thresh,
              config.functional.door_theta_thresh);
    pnh.param("functional/door_dist_thresh", config.functional.door_dist_thresh,
              config.functional.door_dist_thresh);
    pnh.param("functional/door_vacuity_thresh", config.functional.door_vacuity_thresh,
              config.functional.door_vacuity_thresh);
    pnh.param("functional/door_proximity", config.functional.door_proximity,
              config.functional.door_proximity);
    pnh.param("functional/door_width_min",  config.functional.door_width_min,
              config.functional.door_width_min);
    pnh.param("functional/door_width_max",  config.functional.door_width_max,
              config.functional.door_width_max);
    pnh.param("functional/door_height_min", config.functional.door_height_min,
              config.functional.door_height_min);
    pnh.param("functional/door_height_max", config.functional.door_height_max,
              config.functional.door_height_max);

    // --- Affordance corridors (tractography) -------------------
    pnh.param("corridor/enable", config.corridor.enable, config.corridor.enable);
    pnh.param("corridor/step", config.corridor.step, config.corridor.step);
    pnh.param("corridor/max_steps", config.corridor.max_steps, config.corridor.max_steps);
    pnh.param("corridor/search_radius", config.corridor.search_radius,
              config.corridor.search_radius);
    pnh.param("corridor/fa_min", config.corridor.fa_min, config.corridor.fa_min);
    pnh.param("corridor/conflict_max", config.corridor.conflict_max,
              config.corridor.conflict_max);
    pnh.param("corridor/f_trav_min", config.corridor.f_trav_min,
              config.corridor.f_trav_min);
    pnh.param("corridor/angle_max", config.corridor.angle_max, config.corridor.angle_max);
    pnh.param("corridor/half_width_scale", config.corridor.half_width_scale,
              config.corridor.half_width_scale);
    pnh.param("corridor/half_width_max", config.corridor.half_width_max,
              config.corridor.half_width_max);
}

} // namespace hesfm

#endif // HESFM_ROS_PARAMS_H_
