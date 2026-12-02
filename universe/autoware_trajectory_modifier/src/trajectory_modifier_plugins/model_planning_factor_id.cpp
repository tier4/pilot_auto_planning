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

#include <autoware/motion_utils/trajectory/trajectory.hpp>

#include <autoware_internal_planning_msgs/msg/safety_factor_array.hpp>

#include <memory>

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
  virtual_wall_pub_ = make_publisher<visualization_msgs::msg::MarkerArray>(
    "~/model_planning_factor_id/virtual_wall", rclcpp::QoS{1});
  apply_params(params);
}

void ModelPlanningFactorID::update_params(const TrajectoryModifierParams & params)
{
  apply_params(params);
}

void ModelPlanningFactorID::add_detected_factors(const TrajectoryPoints & traj_points)
{
  last_detection_ = utils::detect_planning_factors(traj_points, detection_config_);
  const auto & result = last_detection_;

  if (params_.enable_stop && result.stop) {
    const auto & stop = *result.stop;
    planning_factor_interface_->add(
      traj_points, stop.ego_pose, stop.stop_pose, PlanningFactor::STOP,
      autoware_internal_planning_msgs::msg::SafetyFactorArray{});
  }

  if (params_.enable_slowdown && result.slowdown) {
    const auto & slowdown = *result.slowdown;
    planning_factor_interface_->add(
      traj_points, slowdown.ego_pose, slowdown.start_pose, slowdown.end_pose,
      PlanningFactor::SLOW_DOWN, autoware_internal_planning_msgs::msg::SafetyFactorArray{}, true,
      slowdown.start_velocity, slowdown.end_velocity);
  }
}

void ModelPlanningFactorID::add_virtual_walls(const TrajectoryPoints & traj_points)
{
  using autoware::motion_utils::VirtualWall;
  using autoware::motion_utils::VirtualWallType;

  // Factor poses are base_link poses; shift the wall to the vehicle front like other modules.
  const double front_offset = context_ ? context_->vehicle_info.max_longitudinal_offset_m : 0.0;
  const bool is_driving_forward =
    autoware::motion_utils::isDrivingForward(traj_points).value_or(true);

  auto make_wall = [&](
                     const geometry_msgs::msg::Pose & pose, const char * detail, const char * ns,
                     const VirtualWallType style) {
    VirtualWall wall;
    wall.pose = pose;
    wall.text = kWallModuleName;
    wall.detail = detail;
    wall.ns = ns;
    wall.style = style;
    wall.longitudinal_offset = front_offset;
    wall.is_driving_forward = is_driving_forward;
    return wall;
  };

  if (params_.enable_stop && last_detection_.stop) {
    virtual_wall_creator_.add_virtual_wall(make_wall(
      last_detection_.stop->stop_pose, kStopWallDetail, kStopWallNamespace, VirtualWallType::stop));
  }
  if (params_.enable_slowdown && last_detection_.slowdown) {
    virtual_wall_creator_.add_virtual_wall(make_wall(
      last_detection_.slowdown->start_pose, kSlowdownWallDetail, kSlowdownWallNamespace,
      VirtualWallType::slowdown));
  }
}

void ModelPlanningFactorID::publish_virtual_walls()
{
  if (!virtual_wall_pub_) {
    return;
  }
  // Always publish: with no walls queued this emits DELETE markers for stale walls.
  virtual_wall_pub_(virtual_wall_creator_.create_markers(now()));
}

ProcessingResult ModelPlanningFactorID::process(
  TrajectoryPoints & traj_points, TrajectoryModifierData & input)
{
  const bool draw_walls = input.candidate_index == 0U;

  if (!enabled_ || traj_points.empty()) {
    if (draw_walls) {
      publish_virtual_walls();
    }
    return ProcessingResult::Unchanged;
  }

  add_detected_factors(traj_points);
  if (draw_walls) {
    add_virtual_walls(traj_points);
    publish_virtual_walls();
  }
  return ProcessingResult::Unchanged;
}

}  // namespace autoware::trajectory_modifier::plugin

#include <pluginlib/class_list_macros.hpp>
PLUGINLIB_EXPORT_CLASS(
  autoware::trajectory_modifier::plugin::ModelPlanningFactorID,
  autoware::trajectory_modifier::plugin::TrajectoryModifierPluginBase)
