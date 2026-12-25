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

#include "trajectory_planner/reference_path_following_planner/reference_path_following_planner.hpp"

#include <autoware/trajectory/utils/closest.hpp>
#include <autoware/trajectory/utils/pretty_build.hpp>
#include <autoware_utils_geometry/geometry.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace autoware::safety_planner::experimental
{

namespace
{
//! Straight along +x for straight_m from the origin, a left turn by 90 deg, then 80 m straight
PathPointTrajectory make_path_with_a_turn(const int straight_m, const double radius_m)
{
  std::vector<PathPointWithLaneId> points;
  const auto add = [&](const double x, const double y, const double yaw) {
    auto & pose = points.emplace_back().point.pose;
    pose.position.x = x;
    pose.position.y = y;
    pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(yaw);
  };
  for (int i = 0; i < straight_m; ++i) {
    add(i, 0.0, 0.0);
  }
  const int num_arc_points = static_cast<int>(std::ceil(radius_m * M_PI_2));
  for (int i = 0; i <= num_arc_points; ++i) {
    const double yaw = M_PI_2 * i / num_arc_points;
    add(straight_m + radius_m * std::sin(yaw), radius_m * (1.0 - std::cos(yaw)), yaw);
  }
  for (int i = 1; i <= 80; ++i) {
    add(straight_m + radius_m, radius_m + i, M_PI_2);
  }
  return *autoware::experimental::trajectory::pretty_build(points);
}

Constraint make_scalar_bound(
  const Hardness hardness, const BoundedQuantity quantity, const double min, const double max)
{
  Constraint constraint;
  constraint.hardness = hardness;
  constraint.payload = ScalarBound{quantity, min, max};
  return constraint;
}

//! The path of the first cycle, the ego 5 m along path, ego_y beside it and parallel to it
PathPointTrajectory optimize_path(
  const PathPointTrajectory & path, const double ego_y, const double speed_mps)
{
  SafetyPlannerInput input;
  auto & vehicle = input.vehicle_info;
  vehicle.wheel_base_m = 4.76;
  vehicle.max_steer_angle_rad = 0.64;
  vehicle.max_longitudinal_offset_m = 5.7;
  vehicle.min_longitudinal_offset_m = -1.5;
  vehicle.max_lateral_offset_m = 1.15;
  vehicle.min_lateral_offset_m = -1.15;
  input.odometry.pose.pose.position.x = 5.0;
  input.odometry.pose.pose.position.y = ego_y;
  input.odometry.twist.twist.linear.x = speed_mps;
  const std::vector<Constraint> constraints{
    make_scalar_bound(Hardness::SOFT, BoundedQuantity::LON_ACCEL, -1.0, 1.0),
    make_scalar_bound(Hardness::SOFT, BoundedQuantity::LAT_ACCEL, -INF, 0.8),
    make_scalar_bound(Hardness::HARD, BoundedQuantity::STEER_RATE, -INF, 0.256)};
  Params params;
  auto & lateral_optimization = params.reference_path_following_planner.lateral_optimization;
  lateral_optimization.enable = true;
  lateral_optimization.lateral_jerk_weight = 3.0e-3;
  ReferencePathFollowingPlanner planner;
  planner.on_initialize(std::make_shared<autoware_utils_debug::TimeKeeper>(), params);
  TrajectoryPlannerDebug debug;
  return planner.optimize_path(PlannerContext(input, path), constraints, debug).value().value();
}
}  // namespace

// Without the lateral jerk in the objective the path is back after 20 m at any speed
TEST(ReferencePathFollowingPlanner, TakesItsTimeToReturnAtSpeed)
{
  const auto shifted = optimize_path(make_path_with_a_turn(160, 50.0), 1.5, 11.0);
  EXPECT_GT(shifted.compute(5.0 + 20.0).point.pose.position.y, 0.75);
  EXPECT_NEAR(shifted.compute(5.0 + 50.0).point.pose.position.y, 0.0, 0.2);
}

// The lateral jerk is weighted at the speed the ego takes the turn at. At its speed now the path
// would cut the turn by 2 m
TEST(ReferencePathFollowingPlanner, DoesNotCutATurnAheadOfAFastEgo)
{
  const auto path = make_path_with_a_turn(45, 10.0);
  double max_distance = 0.0;
  for (const auto & point : optimize_path(path, 0.0, 8.0).restore()) {
    const auto & position = point.point.pose.position;
    const auto s = autoware::experimental::trajectory::closest(path, position);
    max_distance = std::max(
      max_distance,
      autoware_utils_geometry::calc_distance2d(path.compute(s).point.pose.position, position));
  }
  EXPECT_LT(max_distance, 0.5);
}

}  // namespace autoware::safety_planner::experimental
