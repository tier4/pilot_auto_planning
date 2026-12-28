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

#ifndef AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_UTILS__PLANNING_FACTOR_UTILS_HPP_
#define AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_UTILS__PLANNING_FACTOR_UTILS_HPP_

#include <autoware_perception_msgs/msg/predicted_objects.hpp>
#include <autoware_planning_msgs/msg/trajectory_point.hpp>
#include <geometry_msgs/msg/pose.hpp>

#include <lanelet2_core/Forward.h>

#include <optional>
#include <string>
#include <vector>

namespace autoware::trajectory_modifier::utils
{

/**
 * @brief Thresholds for stop / slowdown detection on a pose-sequence trajectory.
 *
 * Ported from `autoware_diffusion_planner` so any learning-based planner that
 * outputs a sequence of poses can be labeled through trajectory_modifier instead
 * of inside the model node.
 */
struct PlanningFactorDetectionConfig
{
  double stop_velocity_threshold{0.1};       // [m/s]
  double stop_keep_duration_threshold{1.0};  // [s]
  double slowdown_accel_threshold{-0.3};     // [m/s^2]
};

struct DetectedStopFactor
{
  geometry_msgs::msg::Pose ego_pose;
  geometry_msgs::msg::Pose stop_pose;
};

struct DetectedSlowdownFactor
{
  geometry_msgs::msg::Pose ego_pose;
  geometry_msgs::msg::Pose start_pose;
  geometry_msgs::msg::Pose end_pose;
  double start_velocity;
  double end_velocity;
};

struct PlanningFactorDetectionResult
{
  std::optional<DetectedStopFactor> stop;
  std::optional<DetectedSlowdownFactor> slowdown;
};

/**
 * @brief Inspect trajectory kinematics and report the first valid stop and slowdown.
 *
 * Stop: first point at or below `stop_velocity_threshold` that stays at/below
 * that speed for at least `stop_keep_duration_threshold` (no resume in between).
 * Slowdown: first contiguous run of points whose `acceleration_mps2` is below
 * `slowdown_accel_threshold`; if the run never ends, the last point is the end.
 */
PlanningFactorDetectionResult detect_planning_factors(
  const std::vector<autoware_planning_msgs::msg::TrajectoryPoint> & points,
  const PlanningFactorDetectionConfig & config);

/**
 * @brief Find the stop reason from `stop_line`s within @p search_distance ahead of or behind
 * @p front_pose along its heading.
 * @return the subtypes of the regulatory elements referring to them joined by ", ",
 * "stop_line" if none refers to them, or std::nullopt if no stop line is found
 */
std::optional<std::string> find_stop_line_reason(
  const lanelet::LaneletMap & lanelet_map, const geometry_msgs::msg::Pose & front_pose,
  double search_distance);

/**
 * @brief Check whether any object overlaps the area of @p width that extends @p search_distance
 * ahead of @p front_pose.
 */
bool is_object_ahead(
  const autoware_perception_msgs::msg::PredictedObjects & objects,
  const geometry_msgs::msg::Pose & front_pose, double width, double search_distance);

}  // namespace autoware::trajectory_modifier::utils

#endif  // AUTOWARE__TRAJECTORY_MODIFIER__TRAJECTORY_MODIFIER_UTILS__PLANNING_FACTOR_UTILS_HPP_
