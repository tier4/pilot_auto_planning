// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "autoware/trajectory_modifier/trajectory_modifier_plugins/model_planning_factor_id.hpp"

#include <autoware_utils_geometry/geometry.hpp>

#include <autoware_internal_planning_msgs/msg/safety_factor_array.hpp>

#include <memory>
#include <string>

namespace autoware::trajectory_modifier::plugin
{

void ModelPlanningFactorID::apply_params(const TrajectoryModifierParams & params)
{
  enabled_ = params.use_model_planning_factor_id;
  params_ = params.model_planning_factor_id;
  detection_config_.stop_velocity_threshold = params_.stop_velocity_threshold;
  detection_config_.stop_keep_duration_threshold = params_.stop_keep_duration_threshold;
  detection_config_.slowdown_accel_threshold = params_.slowdown_accel_threshold;
}

void ModelPlanningFactorID::on_initialize(const TrajectoryModifierParams & params)
{
  init_planning_factor_interface("diffusion_planner");
  apply_params(params);
}

void ModelPlanningFactorID::update_params(const TrajectoryModifierParams & params)
{
  apply_params(params);
}

std::string ModelPlanningFactorID::infer_stop_reason(
  const geometry_msgs::msg::Pose & stop_pose, const TrajectoryModifierData & input) const
{
  if (!params_.inference_mode.enable) {
    return "";
  }
  const auto front_pose = autoware_utils_geometry::calc_offset_pose(
    stop_pose, context_->vehicle_info.max_longitudinal_offset_m, 0.0, 0.0);

  std::string reason;
  if (input.lanelet_map) {
    const auto stop_line_reason = utils::find_stop_line_reason(
      *input.lanelet_map, front_pose, params_.inference_mode.stop_line_search_distance);
    reason = stop_line_reason.value_or("");
  }
  if (
    input.predicted_objects &&
    utils::is_object_ahead(
      *input.predicted_objects, front_pose, context_->vehicle_info.vehicle_width_m,
      params_.inference_mode.obstacle_search_distance)) {
    reason += reason.empty() ? "obstacle" : ", obstacle";
  }
  return reason.empty() ? "unknown" : reason;
}

void ModelPlanningFactorID::add_detected_factors(
  const TrajectoryPoints & traj_points, const TrajectoryModifierData & input)
{
  const auto result = utils::detect_planning_factors(traj_points, detection_config_);

  if (params_.enable_stop && result.stop) {
    const auto & stop = *result.stop;
    planning_factor_interface_->add(
      traj_points, stop.ego_pose, stop.stop_pose, PlanningFactor::STOP,
      autoware_internal_planning_msgs::msg::SafetyFactorArray{}, true, 0.0, 0.0,
      infer_stop_reason(stop.stop_pose, input));
  }

  if (params_.enable_slowdown && result.slowdown) {
    const auto & slowdown = *result.slowdown;
    planning_factor_interface_->add(
      traj_points, slowdown.ego_pose, slowdown.start_pose, slowdown.end_pose,
      PlanningFactor::SLOW_DOWN, autoware_internal_planning_msgs::msg::SafetyFactorArray{}, true,
      slowdown.start_velocity, slowdown.end_velocity);
  }
}

ProcessingResult ModelPlanningFactorID::process(
  TrajectoryPoints & traj_points, TrajectoryModifierData & input)
{
  autoware_utils_debug::ScopedTimeTrack st("ModelPlanningFactorID::process", *get_time_keeper());

  if (!enabled_ || (!params_.enable_stop && !params_.enable_slowdown) || traj_points.empty()) {
    return ProcessingResult::Unchanged;
  }
  add_detected_factors(traj_points, input);
  return ProcessingResult::Unchanged;
}

void ModelPlanningFactorID::publish_planning_factor()
{
  if (!enabled_ || (!params_.enable_stop && !params_.enable_slowdown)) {
    return;
  }
  TrajectoryModifierPluginBase::publish_planning_factor();
}

}  // namespace autoware::trajectory_modifier::plugin

#include <pluginlib/class_list_macros.hpp>
PLUGINLIB_EXPORT_CLASS(
  autoware::trajectory_modifier::plugin::ModelPlanningFactorID,
  autoware::trajectory_modifier::plugin::TrajectoryModifierPluginBase)
