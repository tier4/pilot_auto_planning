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

#ifndef AUTOWARE__MPPI_OPTIMIZER__INPUT_COLLISION_GATE_HPP_
#define AUTOWARE__MPPI_OPTIMIZER__INPUT_COLLISION_GATE_HPP_

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"
#include "autoware/mppi_optimizer/first_order_dubins_mppi_vehicle_params.hpp"

#include <autoware_perception_msgs/msg/predicted_objects.hpp>
#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <autoware_planning_msgs/msg/trajectory.hpp>

#include <vector>

namespace autoware::mppi_optimizer
{

struct InputCollisionConditions
{
  bool road_border{false};
  bool static_object{false};
  bool dynamic_object{false};
};

/**
 * Obstacle margin in the obstacle's own box axes: `lateral` along its sides, `longitudinal` along
 * its heading (front and back). Implicitly constructible from one value for isotropic margins.
 */
struct ObstacleMargin
{
  // NOLINTNEXTLINE(runtime/explicit): a scalar margin is the isotropic special case.
  ObstacleMargin(const float isotropic = 0.0F) : lateral(isotropic), longitudinal(isotropic) {}
  ObstacleMargin(const float lateral_margin, const float longitudinal_margin)
  : lateral(lateral_margin), longitudinal(longitudinal_margin)
  {
  }

  float lateral;
  float longitudinal;
};

struct InputCollisionResult
{
  bool road_border{false};
  bool static_object{false};
  bool vegetation{false};
  bool dynamic_object{false};

  [[nodiscard]] bool triggered() const
  {
    return road_border || static_object || vegetation || dynamic_object;
  }
};

/**
 * Check the input prefix that MPPI can replace, using the optimizer's collision geometry
 * inflated by the supplied activation margins.
 *
 * - `static_objects` are stationary avoidance targets checked at their current pose.
 * - `predicted_objects` are moving targets checked against time-aligned predicted poses
 *   (or constant-velocity fallback when a path is missing). `dynamic_obstacle_horizon_s`
 *   caps the prediction time; zero uses the full modifiable prefix (same as the cost horizon).
 * - Static and dynamic obstacles use separate activation margins.
 */
[[nodiscard]] InputCollisionResult checkInputTrajectoryCollisions(
  const autoware_planning_msgs::msg::Trajectory & trajectory,
  const autoware_perception_msgs::msg::TrackedObjects & static_objects,
  const std::vector<Segment> & road_borders, const FirstOrderDubinsMppiVehicleParams & vehicle,
  ObstacleMargin static_obstacle_margin, ObstacleMargin dynamic_obstacle_margin,
  float road_border_margin, InputCollisionConditions conditions,
  const std::vector<VegetationPoint> & vegetation_points = {}, float vegetation_margin = 0.0F,
  const autoware_perception_msgs::msg::PredictedObjects * predicted_objects = nullptr,
  float dynamic_obstacle_horizon_s = 0.0F);

}  // namespace autoware::mppi_optimizer

#endif  // AUTOWARE__MPPI_OPTIMIZER__INPUT_COLLISION_GATE_HPP_
