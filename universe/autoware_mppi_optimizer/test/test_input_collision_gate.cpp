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

#include "autoware/mppi_optimizer/detail/trajectory_utils.hpp"
#include "autoware/mppi_optimizer/input_collision_gate.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace autoware::mppi_optimizer
{
namespace
{

Trajectory make_trajectory(const std::vector<double> & x_positions)
{
  Trajectory trajectory;
  trajectory.header.frame_id = "map";
  for (std::size_t index = 0; index < x_positions.size(); ++index) {
    autoware_planning_msgs::msg::TrajectoryPoint point;
    point.pose.position.x = x_positions[index];
    point.pose.orientation.w = 1.0;
    const auto tick = static_cast<std::uint32_t>(index);
    point.time_from_start.sec = static_cast<std::int32_t>(tick / 10U);
    point.time_from_start.nanosec = static_cast<std::uint32_t>((tick % 10U) * 100000000U);
    trajectory.points.push_back(point);
  }
  return trajectory;
}

TrackedObjects make_static_object(const double x, const double y = 0.0)
{
  TrackedObjects objects;
  objects.header.frame_id = "map";
  autoware_perception_msgs::msg::TrackedObject object;
  object.kinematics.pose_with_covariance.pose.position.x = x;
  object.kinematics.pose_with_covariance.pose.position.y = y;
  object.kinematics.pose_with_covariance.pose.orientation.w = 1.0;
  object.shape.dimensions.x = 0.4;
  object.shape.dimensions.y = 0.4;
  objects.objects.push_back(object);
  return objects;
}

FirstOrderDubinsMppiVehicleParams make_vehicle()
{
  FirstOrderDubinsMppiVehicleParams vehicle;
  vehicle.ego_length = 1.0F;
  vehicle.ego_width = 1.0F;
  vehicle.ego_axle_to_box_center = 0.0F;
  return vehicle;
}

TEST(InputCollisionGate, DetectsRoadBorderBetweenTrajectoryPoints)
{
  const auto trajectory = make_trajectory({0.0, 3.0});
  const std::vector<Segment> borders{{1.5F, -2.0F, 1.5F, 2.0F}};
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {true, false});
  EXPECT_TRUE(collision.road_border);
  EXPECT_FALSE(collision.static_object);
}

TEST(InputCollisionGate, DetectsVegetationBetweenTrajectoryPoints)
{
  const auto trajectory = make_trajectory({0.0, 3.0});
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, true},
    {{1.5F, 0.0F}}, 0.2F);
  EXPECT_TRUE(collision.vegetation);
  EXPECT_TRUE(collision.triggered());
}

TEST(InputCollisionGate, DetectsCentimeterScaleBorderAtLargeMapCoordinates)
{
  constexpr double map_x = 88800.12345;
  auto trajectory = make_trajectory({map_x, map_x + 0.02});
  for (auto & point : trajectory.points) {
    point.pose.position.y = 42800.54321;
  }
  const std::vector<Segment> borders{{map_x + 0.01, 42800.0, map_x + 0.01, 42801.0}};
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {true, false});
  EXPECT_TRUE(collision.road_border);

  const double just_outside = trajectory.points.front().pose.position.y + 0.501;
  const std::vector<Segment> clear_border{{map_x - 1.0, just_outside, map_x + 1.0, just_outside}};
  const auto clear = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, clear_border, make_vehicle(), 0.0F, 0.0F, 0.0F, {true, false});
  EXPECT_FALSE(clear.road_border);
}

TEST(InputCollisionGate, DetectsStaticObjectBetweenTrajectoryPoints)
{
  const auto trajectory = make_trajectory({0.0, 3.0});
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, make_static_object(1.5), {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, true});
  EXPECT_FALSE(collision.road_border);
  EXPECT_TRUE(collision.static_object);
}

TEST(InputCollisionGate, RespectsIndependentConditionToggles)
{
  const auto trajectory = make_trajectory({0.0, 3.0});
  const auto objects = make_static_object(1.5);
  const std::vector<Segment> borders{{1.5F, -2.0F, 1.5F, 2.0F}};
  EXPECT_FALSE(checkInputTrajectoryCollisions(
                 trajectory, objects, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, false})
                 .triggered());
  EXPECT_TRUE(checkInputTrajectoryCollisions(
                trajectory, objects, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {true, false})
                .road_border);
  EXPECT_TRUE(checkInputTrajectoryCollisions(
                trajectory, objects, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, true})
                .static_object);
}

TEST(InputCollisionGate, UsesConfiguredCollisionMargins)
{
  const auto trajectory = make_trajectory({0.0, 0.0});
  const auto objects = make_static_object(1.2);
  const std::vector<Segment> borders{{1.0F, -2.0F, 1.0F, 2.0F}};
  EXPECT_FALSE(checkInputTrajectoryCollisions(
                 trajectory, objects, borders, make_vehicle(), 0.0F, 0.0F, 0.0F, {true, true})
                 .triggered());
  EXPECT_TRUE(checkInputTrajectoryCollisions(
                trajectory, objects, borders, make_vehicle(), 0.0F, 0.0F, 0.6F, {true, false})
                .road_border);
  EXPECT_TRUE(checkInputTrajectoryCollisions(
                trajectory, objects, borders, make_vehicle(), 0.6F, 0.6F, 0.0F, {false, true})
                .static_object);
}

TEST(InputCollisionGate, ObstacleMarginDependsOnTheObstacleAxis)
{
  // The 1 m ego box (half 0.5) is 0.5 m from the 0.4 m object's face in both tests below.
  const auto trajectory = make_trajectory({0.0, 0.0});
  const auto ahead = make_static_object(1.2);
  const auto abreast = make_static_object(0.0, 1.2);
  const auto check = [&trajectory](const TrackedObjects & objects, const ObstacleMargin margin) {
    return checkInputTrajectoryCollisions(
             trajectory, objects, {}, make_vehicle(), margin, margin, 0.0F, {false, true})
      .static_object;
  };

  // The object's front/back face is hit only by a longitudinal margin...
  EXPECT_TRUE(check(ahead, {0.0F, 0.6F}));
  EXPECT_FALSE(check(ahead, {0.6F, 0.0F}));
  // ...and its side only by a lateral one.
  EXPECT_TRUE(check(abreast, {0.6F, 0.0F}));
  EXPECT_FALSE(check(abreast, {0.0F, 0.6F}));
  // A scalar margin stays isotropic.
  EXPECT_TRUE(check(ahead, 0.6F));
  EXPECT_TRUE(check(abreast, 0.6F));
  EXPECT_FALSE(check(ahead, 0.4F));
}

TEST(InputCollisionGate, RejectsNegativeObstacleMargin)
{
  const auto trajectory = make_trajectory({0.0, 0.0});
  EXPECT_THROW(
    (void)checkInputTrajectoryCollisions(
      trajectory, make_static_object(1.2), {}, make_vehicle(), ObstacleMargin{0.1F, -0.1F},
      ObstacleMargin{0.1F, -0.1F}, 0.0F, {false, true}),
    std::invalid_argument);
}

TEST(InputCollisionGate, IgnoresCollisionOutsideModifiablePrefix)
{
  std::vector<double> x_positions;
  for (std::size_t index = 0; index <= 80U; ++index) {
    x_positions.push_back(2.0 * static_cast<double>(index));
  }
  const std::vector<Segment> borders{{160.0F, -2.0F, 160.0F, 2.0F}};
  const auto collision = checkInputTrajectoryCollisions(
    make_trajectory(x_positions), TrackedObjects{}, borders, make_vehicle(), 0.0F, 0.0F, 0.0F,
    {true, false});
  EXPECT_FALSE(collision.triggered());
}

PredictedObjects make_crossing_prediction()
{
  PredictedObjects objects;
  objects.header.frame_id = "map";
  autoware_perception_msgs::msg::PredictedObject object;
  object.kinematics.initial_pose_with_covariance.pose.position.x = 1.5;
  object.kinematics.initial_pose_with_covariance.pose.position.y = -2.0;
  object.kinematics.initial_pose_with_covariance.pose.orientation.w = 1.0;
  object.shape.dimensions.x = 0.4;
  object.shape.dimensions.y = 0.4;
  autoware_perception_msgs::msg::PredictedPath path;
  path.confidence = 1.0F;
  path.time_step.nanosec = 100000000U;  // 0.1 s
  geometry_msgs::msg::Pose start = object.kinematics.initial_pose_with_covariance.pose;
  geometry_msgs::msg::Pose mid = start;
  mid.position.y = 0.0;
  geometry_msgs::msg::Pose end = start;
  end.position.y = 2.0;
  path.path = {start, mid, end};
  object.kinematics.predicted_paths.push_back(path);
  objects.objects.push_back(object);
  return objects;
}

TEST(InputCollisionGate, DetectsDynamicObjectOnPredictedPath)
{
  // Ego drives along +x. The predicted object crosses y through the ego path at t ~= 0.1 s,
  // so the current-pose static check would miss it while the dynamic check should hit.
  const auto trajectory = make_trajectory({0.0, 1.0, 2.0, 3.0});
  const auto predictions = make_crossing_prediction();
  EXPECT_FALSE(checkInputTrajectoryCollisions(
                 trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F,
                 {false, false, false}, {}, 0.0F, &predictions)
                 .triggered());
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, false, true}, {},
    0.0F, &predictions);
  EXPECT_TRUE(collision.dynamic_object);
  EXPECT_FALSE(collision.static_object);
  EXPECT_TRUE(collision.triggered());
}

TEST(InputCollisionGate, DynamicHorizonDoesNotTruncateVegetation)
{
  const auto trajectory = make_trajectory({0.0, 1.0, 2.0, 3.0});
  const PredictedObjects predictions;
  const auto hit = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, true, true},
    {{3, 0}}, 0.0F, &predictions, 0.05F);
  EXPECT_TRUE(hit.vegetation);
  EXPECT_FALSE(hit.dynamic_object);
}

TEST(InputCollisionGate, DynamicObjectRespectsPredictionHorizon)
{
  const auto trajectory = make_trajectory({0.0, 1.0, 2.0, 3.0});
  const auto predictions = make_crossing_prediction();
  // Crossing happens around 0.1 s; a horizon below that should not activate.
  const auto missed = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, false, true}, {},
    0.0F, &predictions, 0.05F);
  EXPECT_FALSE(missed.triggered());
  const auto hit = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, false, true}, {},
    0.0F, &predictions, 0.2F);
  EXPECT_TRUE(hit.dynamic_object);
}

TEST(InputCollisionGate, DynamicObjectConstantVelocityFallback)
{
  PredictedObjects objects;
  objects.header.frame_id = "map";
  autoware_perception_msgs::msg::PredictedObject object;
  object.kinematics.initial_pose_with_covariance.pose.position.x = 1.5;
  object.kinematics.initial_pose_with_covariance.pose.position.y = -1.5;
  object.kinematics.initial_pose_with_covariance.pose.orientation.z = 0.70710678;
  object.kinematics.initial_pose_with_covariance.pose.orientation.w = 0.70710678;  // +y
  object.kinematics.initial_twist_with_covariance.twist.linear.x = 10.0;  // m/s along heading
  object.shape.dimensions.x = 0.4;
  object.shape.dimensions.y = 0.4;
  objects.objects.push_back(object);

  const auto trajectory = make_trajectory({0.0, 1.0, 2.0, 3.0});
  const auto collision = checkInputTrajectoryCollisions(
    trajectory, TrackedObjects{}, {}, make_vehicle(), 0.0F, 0.0F, 0.0F, {false, false, true}, {},
    0.0F, &objects);
  EXPECT_TRUE(collision.dynamic_object);
}

}  // namespace
}  // namespace autoware::mppi_optimizer
