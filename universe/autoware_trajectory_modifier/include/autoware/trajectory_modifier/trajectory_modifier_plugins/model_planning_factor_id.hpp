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

#ifndef AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_PLUGINS__MODEL_PLANNING_FACTOR_ID_HPP_
#define AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_PLUGINS__MODEL_PLANNING_FACTOR_ID_HPP_

#include "autoware/trajectory_modifier/trajectory_modifier_plugin_base.hpp"
#include "autoware/trajectory_modifier/trajectory_modifier_utils/planning_factor_utils.hpp"

#include <autoware/motion_utils/marker/virtual_wall_marker_creator.hpp>

#include <visualization_msgs/msg/marker_array.hpp>

namespace autoware::trajectory_modifier::plugin
{

/**
 * @brief Inspection-only plugin that labels stop / slowdown implied by the planner trajectory.
 *
 * Learning-based planners emit a pose sequence without an explicit planning-factor.
 * This plugin reads the current trajectory kinematics, does not mutate points, and
 * publishes `/planning/planning_factors/diffusion_planner` with factor `module`
 * `diffusion_planner` so existing RViz / FOA / API consumers stay aligned.
 *
 * Load it immediately after `TrajectoryTimeSequenceRawOptimizer` and before
 * ExternalVelocityLimit / object-stop plugins so labels describe the post-TSO
 * model output, not later velocity capping or ObstacleStop / TrafficLightStop
 * insertions.
 *
 * Detected factors are also visualized as RViz virtual walls on
 * `~/model_planning_factor_id/virtual_wall`, each factor type with its own label and style.
 * Walls are drawn for the first candidate only so candidates do not overwrite each other.
 */
class ModelPlanningFactorID : public TrajectoryModifierPluginBase
{
public:
  ModelPlanningFactorID() = default;

  /**
   * @brief Detect stop/slowdown and queue planning factors. Never mutates @p traj_points.
   * @return Always `Unchanged` (inspection only). The host still publishes queued factors.
   */
  ProcessingResult process(TrajectoryPoints & traj_points, TrajectoryModifierData & input) override;

  void update_params(const TrajectoryModifierParams & params) override;

protected:
  void on_initialize(const TrajectoryModifierParams & params) override;

private:
  void apply_params(const TrajectoryModifierParams & params);
  void add_detected_factors(const TrajectoryPoints & traj_points);
  void add_virtual_walls(const TrajectoryPoints & traj_points);
  void publish_virtual_walls();

  // Labels shown on the RViz virtual walls (rendered as "<module>(<detail>)").
  static constexpr const char * kWallModuleName = "diffusion_planner";
  static constexpr const char * kStopWallDetail = "stop";
  static constexpr const char * kSlowdownWallDetail = "slow_down";
  static constexpr const char * kStopWallNamespace = "model_planning_factor_id/stop";
  static constexpr const char * kSlowdownWallNamespace = "model_planning_factor_id/slow_down";

  TrajectoryModifierParams::ModelPlanningFactorId params_{};
  utils::PlanningFactorDetectionConfig detection_config_{};
  utils::PlanningFactorDetectionResult last_detection_{};

  PublisherHandle<visualization_msgs::msg::MarkerArray> virtual_wall_pub_;
  autoware::motion_utils::VirtualWallMarkerCreator virtual_wall_creator_;
};

}  // namespace autoware::trajectory_modifier::plugin

#endif  // AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_PLUGINS__MODEL_PLANNING_FACTOR_ID_HPP_
