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

#include "constraint_generator/obstacle_slow_down_utils.hpp"

#include <autoware/motion_utils/distance/distance.hpp>
#include <autoware/vehicle_info_utils/vehicle_info.hpp>

#include <autoware_perception_msgs/msg/object_classification.hpp>
#include <autoware_perception_msgs/msg/predicted_object.hpp>
#include <autoware_perception_msgs/msg/shape.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
using autoware::safety_planner::experimental::obstacle_slow_down::Motion;
using autoware::safety_planner::experimental::obstacle_slow_down::ObjectTypeSpecificParams;
using autoware::safety_planner::experimental::obstacle_slow_down::Side;
using autoware::safety_planner::experimental::obstacle_slow_down::SlowDownInterval;
using autoware::safety_planner::experimental::obstacle_slow_down::SlowDownParameters;
using autoware::safety_planner::experimental::obstacle_slow_down::SlowDownPlanner;
using autoware::safety_planner::experimental::obstacle_slow_down::TrajectoryPoints;
using autoware::safety_planner::experimental::obstacle_slow_down::validate_parameters;
using autoware::safety_planner::experimental::obstacle_slow_down::VelocityInterpolationParam;
using autoware::vehicle_info_utils::VehicleInfo;
using autoware_perception_msgs::msg::ObjectClassification;
using autoware_perception_msgs::msg::PredictedObject;
using autoware_perception_msgs::msg::PredictedObjects;
using autoware_perception_msgs::msg::Shape;
using autoware_planning_msgs::msg::TrajectoryPoint;

constexpr double EGO_VELOCITY = 10.0;
constexpr double OBJECT_X = 40.0;
// The car is 2 m wide and the ego 1.8 m, so the clearance to the ego band is |y| - 1.9
constexpr double NEAR_Y = 2.4;  // clearance 0.5 m: inside the entry clearance 0.9 m
constexpr int ENTRY_NUM = 5;
constexpr int EXIT_NUM = 5;
constexpr double CYCLE_S = 0.1;
constexpr int CONFIRMATION_CYCLES = 5;
constexpr double CONFIRMATION_TIME_S = CONFIRMATION_CYCLES * CYCLE_S;
// The ego slower than both nominal velocities at the clearance 0.5 m (stationary 5.5 m/s, moving
// 4.3 m/s), so the output is the nominal velocity of the motion class
constexpr double SLOW_EGO_VELOCITY = 3.0;
// Close enough to start inside the reaction range of the slow ego (~13 m)
constexpr double CLOSE_OBJECT_X = 20.0;
constexpr double MOVING_SPEED = 1.0;     // above the threshold 0.5 + 0.1
constexpr double CREEPING_SPEED = 0.45;  // between 0.4 and 0.6: keeps the current class
// between the nominal velocities of the moving (4.3 m/s) and the stationary (5.5 m/s) class
constexpr double CLASS_BOUNDARY_VELOCITY = 4.9;
// clearance 1.15 m: observed, but never enters the slow down condition (entry clearance 0.9 m)
constexpr double OBSERVED_ONLY_Y = 1.15 + 1.9;
constexpr double REACTION_RANGE_MARGIN_M = 7.0;
constexpr double MAX_REACTION_RANGE_M = 100.0;

// The X2 configuration before the 2026-11-30 tuning of the stationary curve, for CAR and UNKNOWN
SlowDownParameters make_params()
{
  SlowDownParameters p;
  p.obstacle_filtering.object_types = {ObjectClassification::CAR};
  p.obstacle_filtering.min_lat_margin = -10.0;
  p.obstacle_filtering.max_lat_margin = 1.0;
  p.obstacle_filtering.lat_hysteresis_margin = 0.2;
  p.obstacle_filtering.max_lat_velocity = 3.0;
  p.obstacle_filtering.successive_num_to_entry_slow_down_condition = ENTRY_NUM;
  p.obstacle_filtering.successive_num_to_exit_slow_down_condition = EXIT_NUM;

  auto & s = p.slow_down_planning;
  s.slow_down_min_acc = -1.0;
  s.slow_down_min_jerk = -1.0;
  s.lpf_gain_slow_down_vel = 0.0;
  s.lpf_gain_lateral_distance = 0.8;
  s.lpf_gain_dist_to_slow_down = 0.8;
  s.time_margin_on_target_velocity = 1.5;
  s.moving_object_speed_threshold = 0.5;
  s.moving_object_hysteresis_range = 0.1;
  s.time_to_confirm_moving = CONFIRMATION_TIME_S;
  s.time_to_confirm_stationary = CONFIRMATION_TIME_S;
  s.reaction_range_deceleration = 1.0;
  s.reaction_range_jerk = 3.0;
  s.reaction_range_delay_time = 0.5;
  s.reaction_range_margin = REACTION_RANGE_MARGIN_M;
  ObjectTypeSpecificParams class_params;
  for (const auto side : {Side::Left, Side::Right}) {
    auto & row = class_params.velocity_params[static_cast<std::size_t>(side)];
    row[static_cast<std::size_t>(Motion::Moving)] = VelocityInterpolationParam{0.2, 1.5, 2.0, 12.0};
    row[static_cast<std::size_t>(Motion::Static)] = VelocityInterpolationParam{0.2, 1.8, 4.0, 12.0};
  }
  s.object_type_specific_params[ObjectClassification::CAR] = class_params;
  s.object_type_specific_params[ObjectClassification::UNKNOWN] = class_params;

  auto & t = p.trajectory_polygon;
  t.decimate_trajectory_step_length = 2.0;
  t.goal_extended_trajectory_length = 6.0;
  t.ego_nearest_dist_threshold = 3.0;
  t.ego_nearest_yaw_threshold = 1.046;
  t.enable_to_consider_current_pose = true;
  t.time_to_convergence = 1.5;
  return p;
}

VehicleInfo make_vehicle_info()
{
  // width 1.8 m, front of the ego 3.8 m ahead of the rear axle
  return autoware::vehicle_info_utils::createVehicleInfo(
    0.4, 0.2, 2.8, 1.6, 1.0, 1.0, 0.1, 0.1, 1.5, 0.6);
}

TrajectoryPoints make_straight_trajectory()
{
  TrajectoryPoints trajectory;
  for (double x = 0.0; x <= 150.0 + 1e-6; x += 1.0) {
    TrajectoryPoint point;
    point.pose.position.x = x;
    point.pose.orientation.w = 1.0;
    point.longitudinal_velocity_mps = static_cast<float>(EGO_VELOCITY);
    trajectory.push_back(point);
  }
  return trajectory;
}

// 4 m x 2 m car at (x, y), heading and moving with `speed` along the trajectory
PredictedObject make_car(
  const double x, const double y, const std::uint8_t id,
  const std::uint8_t label = ObjectClassification::CAR, const double speed = 0.0)
{
  PredictedObject object;
  object.object_id.uuid.fill(id);
  auto & pose = object.kinematics.initial_pose_with_covariance.pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.orientation.w = 1.0;
  object.shape.type = Shape::BOUNDING_BOX;
  object.shape.dimensions.x = 4.0;
  object.shape.dimensions.y = 2.0;
  object.shape.dimensions.z = 1.5;
  ObjectClassification classification;
  classification.label = label;
  classification.probability = 1.0;
  object.classification.push_back(classification);
  object.kinematics.initial_twist_with_covariance.twist.linear.x = speed;
  return object;
}

//! The car near the slow ego that the motion class tests watch
std::vector<PredictedObject> close_car(const double speed, const double y = NEAR_Y)
{
  return {make_car(CLOSE_OBJECT_X, y, 1, ObjectClassification::CAR, speed)};
}

//! [m] reaction range at the ego velocity, as obstacle_slow_down computes it
double reaction_range_m(const double ego_velocity)
{
  const auto stop_distance =
    autoware::motion_utils::calculate_stop_distance(ego_velocity, 0.0, 1.0, 3.0, 0.5);
  return std::min(stop_distance.value() + REACTION_RANGE_MARGIN_M, MAX_REACTION_RANGE_M);
}

class ObstacleSlowDownUtilsTest : public ::testing::Test
{
protected:
  std::vector<SlowDownInterval> plan(
    const std::vector<PredictedObject> & objects, const int cycle = 0,
    const double ego_velocity = EGO_VELOCITY)
  {
    PredictedObjects msg;
    msg.objects = objects;
    // whole cycles in nanoseconds, so that the confirmation times are reached exactly
    const rclcpp::Time stamp(
      static_cast<int64_t>(cycle) * static_cast<int64_t>(CYCLE_S * 1e9), RCL_ROS_TIME);
    msg.header.stamp = stamp;
    geometry_msgs::msg::Pose ego_pose;
    ego_pose.orientation.w = 1.0;
    return planner_.plan(
      trajectory_, msg, ego_pose, ego_velocity, 0.0, vehicle_info_, stamp, params_);
  }

  //! Velocity of the single slow down of the cycle, NaN when there is none
  double planned_velocity(
    const std::vector<PredictedObject> & objects, const int cycle,
    const double ego_velocity = SLOW_EGO_VELOCITY)
  {
    const auto intervals = plan(objects, cycle, ego_velocity);
    return intervals.size() == 1U ? intervals.front().velocity
                                  : std::numeric_limits<double>::quiet_NaN();
  }

  //! Runs the cycles needed to enter the slow down condition and returns the last output
  std::vector<SlowDownInterval> plan_until_entry(
    const std::vector<PredictedObject> & objects, const double ego_velocity = EGO_VELOCITY)
  {
    std::vector<SlowDownInterval> intervals;
    for (int i = 0; i < ENTRY_NUM; ++i) {
      intervals = plan(objects, 0, ego_velocity);
    }
    return intervals;
  }

  //! Enters the slow down condition from `cycle` on and returns the velocity of the entry cycle;
  //! `cycle` is left at the next cycle
  double enter(const std::vector<PredictedObject> & objects, int & cycle)
  {
    for (int k = 0; k < ENTRY_NUM - 1; ++k, ++cycle) planned_velocity(objects, cycle);
    return planned_velocity(objects, cycle++);
  }

  //! Observes the car moving beside the slow down band for three cycles from `cycle` on
  void observe_moving_beside(int & cycle)
  {
    for (int k = 0; k < 3; ++k, ++cycle) {
      EXPECT_TRUE(plan(close_car(MOVING_SPEED, OBSERVED_ONLY_Y), cycle).empty());
    }
  }

  const VehicleInfo & vehicle_info() const { return vehicle_info_; }

private:
  SlowDownParameters params_{make_params()};
  VehicleInfo vehicle_info_{make_vehicle_info()};
  TrajectoryPoints trajectory_{make_straight_trajectory()};
  SlowDownPlanner planner_;
};

}  // namespace

TEST(ObstacleSlowDownValidateParameters, AcceptsLegacyDefaults)
{
  EXPECT_NO_THROW(validate_parameters(make_params()));
}

TEST(ObstacleSlowDownValidateParameters, RejectsInconsistentParameters)
{
  auto no_types = make_params();
  no_types.obstacle_filtering.object_types.clear();
  EXPECT_THROW(validate_parameters(no_types), std::invalid_argument);

  auto missing_class = make_params();
  missing_class.obstacle_filtering.object_types.push_back(ObjectClassification::PEDESTRIAN);
  EXPECT_THROW(validate_parameters(missing_class), std::invalid_argument);

  auto inverted_margin = make_params();
  inverted_margin.slow_down_planning.object_type_specific_params[ObjectClassification::CAR]
    .velocity_params[0][0]
    .max_lat_margin = 0.1;
  EXPECT_THROW(validate_parameters(inverted_margin), std::invalid_argument);

  auto negative_confirmation = make_params();
  negative_confirmation.slow_down_planning.time_to_confirm_stationary = -0.1;
  EXPECT_THROW(validate_parameters(negative_confirmation), std::invalid_argument);

  auto no_deceleration = make_params();
  no_deceleration.slow_down_planning.reaction_range_deceleration = 0.0;
  EXPECT_THROW(validate_parameters(no_deceleration), std::invalid_argument);
}

TEST_F(ObstacleSlowDownUtilsTest, SlowsDownAfterSuccessiveEntryCycles)
{
  const std::vector objects{make_car(OBJECT_X, NEAR_Y, 1)};
  for (int i = 0; i < ENTRY_NUM - 1; ++i) {
    EXPECT_TRUE(plan(objects).empty()) << "cycle " << i;
  }
  const auto intervals = plan(objects);
  ASSERT_EQ(intervals.size(), 1U);
  const auto & interval = intervals.front();
  EXPECT_EQ(interval.uuid, objects.front().object_id);
  // Nominal 5.5 m/s from the clearance 0.5 m; the jerk limited braking reaches only ~7.6 m/s
  // by the start of the interval
  EXPECT_GT(interval.velocity, 5.5);
  EXPECT_LT(interval.velocity, EGO_VELOCITY);
  // The ego front reaches the velocity before the car (rear end at x = 38) and keeps it until
  // the car (front end at x = 42) is passed
  EXPECT_LT(interval.start_s, OBJECT_X - 2.0 - vehicle_info().max_longitudinal_offset_m);
  EXPECT_GT(interval.end_s, interval.start_s);
  EXPECT_LE(interval.end_s, OBJECT_X + 2.0);
}

TEST_F(ObstacleSlowDownUtilsTest, IgnoresObjectsOutOfScope)
{
  // far beside the path, on the centerline (left to obstacle_stop), behind the ego, disabled class
  EXPECT_TRUE(plan_until_entry({make_car(OBJECT_X, 6.0, 1)}).empty());
  EXPECT_TRUE(plan_until_entry({make_car(OBJECT_X, 0.0, 2)}).empty());
  EXPECT_TRUE(plan_until_entry({make_car(-20.0, NEAR_Y, 3)}).empty());
  EXPECT_TRUE(
    plan_until_entry({make_car(OBJECT_X, NEAR_Y, 4, ObjectClassification::UNKNOWN)}).empty());
}

TEST_F(ObstacleSlowDownUtilsTest, ReleasesAfterSuccessiveExitCycles)
{
  ASSERT_EQ(plan_until_entry({make_car(OBJECT_X, NEAR_Y, 1)}).size(), 1U);

  // clearance 1.15 m: beyond the retention clearance 1.1 m, but still within the expanded band
  const std::vector away{make_car(OBJECT_X, 1.15 + 1.9, 1)};
  for (int i = 0; i < EXIT_NUM - 1; ++i) {
    EXPECT_EQ(plan(away).size(), 1U) << "cycle " << i;
  }
  EXPECT_TRUE(plan(away).empty());
}

TEST_F(ObstacleSlowDownUtilsTest, KeepsSlowingDownInsideHysteresis)
{
  ASSERT_EQ(plan_until_entry({make_car(OBJECT_X, NEAR_Y, 1)}).size(), 1U);

  // clearance 1.0 m: above the entry clearance 0.9 m, below the retention clearance 1.1 m
  const std::vector between{make_car(OBJECT_X, 1.0 + 1.9, 1)};
  for (int i = 0; i < EXIT_NUM + 1; ++i) {
    EXPECT_EQ(plan(between).size(), 1U) << "cycle " << i;
  }
}

TEST_F(ObstacleSlowDownUtilsTest, SwitchesToMovingOnlyAfterConfirmationTime)
{
  int cycle = 0;
  const double stationary_velocity = enter(close_car(0.0), cycle);
  ASSERT_GT(stationary_velocity, CLASS_BOUNDARY_VELOCITY);

  for (int k = 0; k < CONFIRMATION_CYCLES; ++k, ++cycle) {
    EXPECT_NEAR(planned_velocity(close_car(MOVING_SPEED), cycle), stationary_velocity, 1e-6)
      << "cycle " << k;
  }
  EXPECT_LT(planned_velocity(close_car(MOVING_SPEED), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, IgnoresSingleCycleSpeedSpike)
{
  int cycle = 0;
  const double stationary_velocity = enter(close_car(0.0), cycle);
  ASSERT_GT(stationary_velocity, CLASS_BOUNDARY_VELOCITY);

  EXPECT_NEAR(planned_velocity(close_car(2.0), cycle++), stationary_velocity, 1e-6);
  for (int k = 0; k < 2 * CONFIRMATION_CYCLES; ++k, ++cycle) {
    EXPECT_NEAR(planned_velocity(close_car(0.0), cycle), stationary_velocity, 1e-6)
      << "cycle " << k;
  }
}

TEST_F(ObstacleSlowDownUtilsTest, SwitchesToStationaryOnlyAfterConfirmationTime)
{
  int cycle = 0;  // moving from the first observation
  const double moving_velocity = enter(close_car(MOVING_SPEED), cycle);
  ASSERT_LT(moving_velocity, CLASS_BOUNDARY_VELOCITY);

  for (int k = 0; k < CONFIRMATION_CYCLES; ++k, ++cycle) {
    EXPECT_NEAR(planned_velocity(close_car(0.0), cycle), moving_velocity, 1e-6) << "cycle " << k;
  }
  EXPECT_GT(planned_velocity(close_car(0.0), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, RestartsConfirmationWhenTheSpeedComesBack)
{
  int cycle = 0;
  enter(close_car(MOVING_SPEED), cycle);

  for (int k = 0; k < CONFIRMATION_CYCLES - 1; ++k, ++cycle)
    planned_velocity(close_car(0.0), cycle);
  EXPECT_LT(planned_velocity(close_car(MOVING_SPEED), cycle++), CLASS_BOUNDARY_VELOCITY);
  for (int k = 0; k < CONFIRMATION_CYCLES; ++k, ++cycle) {
    EXPECT_LT(planned_velocity(close_car(0.0), cycle), CLASS_BOUNDARY_VELOCITY) << "cycle " << k;
  }
  EXPECT_GT(planned_velocity(close_car(0.0), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, DoesNotConfirmAcrossObservationGaps)
{
  // two speed spikes with the car unobserved in between for the confirmation time
  int cycle = 0;
  plan(close_car(0.0), cycle++);
  plan(close_car(2.0), cycle++);
  for (int k = 0; k < CONFIRMATION_CYCLES - 1; ++k, ++cycle) plan({}, cycle);
  plan(close_car(2.0), cycle++);
  // the car re-enters the slow down condition while standing still: still stationary
  for (int k = 0; k < ENTRY_NUM - 2; ++k, ++cycle) planned_velocity(close_car(0.0), cycle);
  EXPECT_GT(planned_velocity(close_car(0.0), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, KeepsMotionClassWhileNoSlowDownIsPlanned)
{
  int cycle = 0;
  observe_moving_beside(cycle);
  // a creeping speed keeps the moving class, it would be stationary for a new object
  EXPECT_LT(enter(close_car(CREEPING_SPEED), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, KeepsMotionClassOverShortObservationGaps)
{
  int cycle = 0;
  observe_moving_beside(cycle);
  cycle += CONFIRMATION_CYCLES;  // not observed for 0.5 s
  EXPECT_LT(enter(close_car(CREEPING_SPEED), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, ForgetsMotionClassOfObjectsUnseenForLong)
{
  int cycle = 0;
  observe_moving_beside(cycle);
  // longer than the 1 s retention after the last observation
  for (int k = 0; k < 11; ++k, ++cycle) plan({}, cycle);
  EXPECT_GT(enter(close_car(CREEPING_SPEED), cycle), CLASS_BOUNDARY_VELOCITY);
}

TEST_F(ObstacleSlowDownUtilsTest, StartsSlowDownOnlyWithinReactionRange)
{
  // on the straight path the start of the slow down is the car position minus a fixed offset
  const auto reference = plan_until_entry({make_car(OBJECT_X, NEAR_Y, 1)});
  ASSERT_EQ(reference.size(), 1U);
  const double start_offset = OBJECT_X - reference.front().start_s;

  for (const auto & [ego_velocity, id] : {std::pair{EGO_VELOCITY, 2}, std::pair{16.0, 4}}) {
    // 16 m/s: the stopping distance is longer than the 100 m cap
    const double range = reaction_range_m(ego_velocity);
    const auto inside = static_cast<std::uint8_t>(id);
    const auto outside = static_cast<std::uint8_t>(id + 1);
    EXPECT_EQ(
      plan_until_entry({make_car(range - 0.5 + start_offset, NEAR_Y, inside)}, ego_velocity).size(),
      1U)
      << "ego " << ego_velocity << " m/s, start 0.5 m inside the range " << range << " m";
    EXPECT_TRUE(
      plan_until_entry({make_car(range + 0.5 + start_offset, NEAR_Y, outside)}, ego_velocity)
        .empty())
      << "ego " << ego_velocity << " m/s, start 0.5 m beyond the range " << range << " m";
  }

  // stopped ego: only the margin 7 m; the slow down for a car at x = 40 would start ~26 m ahead
  EXPECT_TRUE(plan_until_entry({make_car(OBJECT_X, NEAR_Y, 6)}, 0.0).empty());
}

TEST_F(ObstacleSlowDownUtilsTest, KeepsSlowDownWhenTheReactionRangeShrinks)
{
  const std::vector objects{make_car(OBJECT_X, NEAR_Y, 1)};
  ASSERT_EQ(plan_until_entry(objects).size(), 1U);

  // the ego has slowed down to a stop: the slow down already in progress is kept
  EXPECT_EQ(plan(objects, 0, 0.0).size(), 1U);
}
