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

#include "in_lane_mrm_trajectory_modifier.hpp"

#include <string>

namespace autoware::in_lane_mrm_planner
{

void InLaneMrmTrajectoryModifier::initialize(
  autoware::agnocast_wrapper::Node * node, const VehicleInfo & vehicle_info, const Params & params,
  const std::string & debug_ns)
{
  obstacle_stop_planner_.initialize(node, vehicle_info, params, debug_ns);
  road_border_stop_planner_.initialize(node, vehicle_info, params, debug_ns);
}

void InLaneMrmTrajectoryModifier::update_params(const Params & params)
{
  obstacle_stop_planner_.update_params(params);
  road_border_stop_planner_.update_params(params);
}

void InLaneMrmTrajectoryModifier::set_objects(const PredictedObjects & objects)
{
  objects_ = objects;
}

void InLaneMrmTrajectoryModifier::set_lanelet_map(const lanelet::LaneletMapPtr & lanelet_map_ptr)
{
  road_border_stop_planner_.set_lanelet_map(lanelet_map_ptr);
}

ModifierStopPoints InLaneMrmTrajectoryModifier::apply(
  TrajectoryPoints & points, const Odometry & odom, const AccelWithCovarianceStamped & accel)
{
  ModifierStopPoints stop_points;
  obstacle_stop_planner_.set_input(odom, accel, objects_);
  stop_points.obstacle_stop = obstacle_stop_planner_.apply(points);
  // Phase2: stop before the footprint interferes with a map road border (REQ-003)
  if (const auto contact = road_border_stop_planner_.apply(points, odom)) {
    if (contact->stop_index) {
      stop_points.road_border_stop = contact->stop_arc_length;
    }
  }
  return stop_points;
}

void InLaneMrmTrajectoryModifier::publish_planning_factor()
{
  obstacle_stop_planner_.publish_planning_factor();
  road_border_stop_planner_.publish_planning_factor();
}

void InLaneMrmTrajectoryModifier::publish_latched(
  const TrajectoryPoints & latched_points, const Odometry & odom)
{
  road_border_stop_planner_.publish_latched(latched_points, odom);
}

}  // namespace autoware::in_lane_mrm_planner
