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

// Trajectory selector (Phase3, in_lane_mrm_planner_trajectory_selector design).

#include "mrm_stop_velocity_planner.hpp"
#include "trajectory_selector.hpp"

#include <autoware_utils/geometry/geometry.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

namespace autoware::in_lane_mrm_planner
{
namespace
{

Params make_params()
{
  Params params;
  auto & v = params.mrm_velocity;
  v.profiles.moderate.target_deceleration = -3.0;
  v.profiles.moderate.target_jerk = -5.0;
  v.profiles.moderate.max_jerk_relaxation = -10.0;
  v.profiles.moderate.max_deceleration_relaxation = -4.0;
  v.profiles.emergency.target_deceleration = -6.0;
  v.profiles.emergency.target_jerk = -20.0;
  v.profiles.emergency.max_jerk_relaxation = -30.0;
  v.profiles.emergency.max_deceleration_relaxation = -8.0;
  v.step_jerk_relaxation = -5.0;
  v.step_deceleration_relaxation = -1.0;
  v.decel_resample_range = 2.0;
  v.decel_resample_interval = 0.1;
  v.brake_delay_time = 0.5;
  return params;
}

// Straight trajectory along x with a stop point (zero velocity) at `stop_x` [m].
TrajectoryPoints make_trajectory(const double length, const double stop_x)
{
  TrajectoryPoints points;
  for (double x = 0.0; x <= length + 1e-6; x += 0.5) {
    TrajectoryPoint p;
    p.pose.position.x = x;
    p.pose.orientation = autoware_utils::create_quaternion_from_yaw(0.0);
    p.longitudinal_velocity_mps = x < stop_x - 1e-6 ? 10.0F : 0.0F;
    points.push_back(p);
  }
  return points;
}

Odometry make_odometry(const double velocity)
{
  Odometry odom;
  odom.pose.pose.orientation = autoware_utils::create_quaternion_from_yaw(0.0);
  odom.twist.twist.linear.x = velocity;
  return odom;
}

AccelWithCovarianceStamped make_accel(const double ax)
{
  AccelWithCovarianceStamped accel;
  accel.accel.accel.linear.x = ax;
  return accel;
}

CandidateEvaluation make_evaluation(
  const CandidateKind kind, const bool can_stop, const double required_deceleration)
{
  CandidateEvaluation evaluation;
  evaluation.kind = kind;
  evaluation.stop.can_stop_with_target = can_stop;
  evaluation.stop.required_deceleration = required_deceleration;
  return evaluation;
}

constexpr auto kLaneCenter = CandidateKind::LANE_CENTER;
constexpr auto kKeepOffset = CandidateKind::KEEP_OFFSET;

}  // namespace

// MRM-STOP-VER-008: the highest priority candidate that stops with moderate.
TEST(TrajectorySelectorTest, PicksTheHighestPriorityCandidateThatStopsWithModerate)
{
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, true, -2.0), make_evaluation(kKeepOffset, true, -1.0)}),
    0U);
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -5.0), make_evaluation(kKeepOffset, true, -2.5)}),
    1U);
  // The priority follows the order of `candidates`.
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kKeepOffset, true, -2.0), make_evaluation(kLaneCenter, true, -1.0)}),
    0U);
}

// MRM-STOP-VER-008: none stops with moderate -> the weakest required deceleration.
TEST(TrajectorySelectorTest, PicksTheWeakestRequiredDecelerationWhenNoneStops)
{
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -6.0), make_evaluation(kKeepOffset, false, -4.0)}),
    1U);
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -4.0), make_evaluation(kKeepOffset, false, -6.0)}),
    0U);
}

// MRM-STOP-VER-008: a tie goes to the higher priority.
TEST(TrajectorySelectorTest, TieGoesToTheHigherPriority)
{
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -5.0), make_evaluation(kKeepOffset, false, -5.0)}),
    0U);
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -5.0),
       make_evaluation(
         kKeepOffset, false, -5.0 + 0.5 * TrajectorySelector::kRequiredDecelerationTolerance)}),
    0U);
}

// The k60_yaw3 Psim case: both meet the parked car and need almost the same deceleration
// (-4.2600 / -4.2576). The difference is far below the tolerance, so lane_center is kept.
TEST(TrajectorySelectorTest, AlmostEqualDecelerationsGoToTheHigherPriority)
{
  const std::vector<CandidateEvaluation> evaluations{
    make_evaluation(kLaneCenter, false, -4.2600), make_evaluation(kKeepOffset, false, -4.2576)};
  EXPECT_EQ(TrajectorySelector::select(evaluations, 0.5), 0U);
  // With a tiny tolerance the weaker one wins, which is what happened before.
  EXPECT_EQ(TrajectorySelector::select(evaluations, 1e-3), 1U);
  // Weaker by more than the tolerance: the lower priority wins.
  EXPECT_EQ(
    TrajectorySelector::select(
      {make_evaluation(kLaneCenter, false, -5.0), make_evaluation(kKeepOffset, false, -4.4)}, 0.5),
    1U);
}

TEST(TrajectorySelectorTest, SingleAndNoCandidate)
{
  EXPECT_EQ(TrajectorySelector::select({make_evaluation(kKeepOffset, false, -9.0)}), 0U);
  EXPECT_FALSE(TrajectorySelector::select({}).has_value());
}

TEST(TrajectorySelectorTest, ParsesCandidates)
{
  EXPECT_EQ(
    parse_candidate_kinds({"lane_center", "keep_offset"}),
    (std::vector<CandidateKind>{kLaneCenter, kKeepOffset}));
  EXPECT_EQ(
    parse_candidate_kinds({"keep_offset", "lane_center"}),
    (std::vector<CandidateKind>{kKeepOffset, kLaneCenter}));
  EXPECT_EQ(parse_candidate_kinds({"keep_offset"}), (std::vector<CandidateKind>{kKeepOffset}));
  EXPECT_EQ(
    parse_candidate_kinds({"unknown", "lane_center", "lane_center"}),
    (std::vector<CandidateKind>{kLaneCenter}));
  EXPECT_EQ(parse_candidate_kinds({}), (std::vector<CandidateKind>{kKeepOffset}));
}

// MRM-STOP-VER-008: the stop judgment of each candidate.
TEST(StopEvaluationTest, FarStopPointStopsWithModerate)
{
  const MrmStopVelocityPlanner planner(make_params());
  const auto evaluation =
    planner.evaluate_stop(make_trajectory(100.0, 80.0), make_odometry(10.0), make_accel(0.0));
  EXPECT_TRUE(evaluation.can_stop_with_target);
  EXPECT_NEAR(evaluation.distance_to_stop_point, 80.0, 1e-6);
  // A weaker deceleration than the target is enough.
  EXPECT_GT(evaluation.required_deceleration, -3.0);
  EXPECT_LE(
    planner.required_stop_distance(10.0, 0.0, -5.0, evaluation.required_deceleration),
    evaluation.distance_to_stop_point + 1e-3);
  EXPECT_GT(
    planner.required_stop_distance(10.0, 0.0, -5.0, evaluation.required_deceleration + 0.01),
    evaluation.distance_to_stop_point);
}

TEST(StopEvaluationTest, NearStopPointNeedsAStrongerDeceleration)
{
  const MrmStopVelocityPlanner planner(make_params());
  const auto evaluation =
    planner.evaluate_stop(make_trajectory(100.0, 20.0), make_odometry(10.0), make_accel(0.0));
  EXPECT_FALSE(evaluation.can_stop_with_target);
  EXPECT_LT(evaluation.required_deceleration, -3.0);
  EXPECT_GT(
    evaluation.required_deceleration, MrmStopVelocityPlanner::kStrongestRequiredDeceleration);
  EXPECT_LE(
    planner.required_stop_distance(10.0, 0.0, -5.0, evaluation.required_deceleration),
    evaluation.distance_to_stop_point + 1e-3);
}

TEST(StopEvaluationTest, ImpossibleStopReportsTheSearchLimit)
{
  const MrmStopVelocityPlanner planner(make_params());
  // The brake delay alone (0.5 s at 10 m/s) is longer than the distance to the stop point.
  const auto evaluation =
    planner.evaluate_stop(make_trajectory(100.0, 3.0), make_odometry(10.0), make_accel(0.0));
  EXPECT_FALSE(evaluation.can_stop_with_target);
  EXPECT_DOUBLE_EQ(
    evaluation.required_deceleration, MrmStopVelocityPlanner::kStrongestRequiredDeceleration);
}

TEST(StopEvaluationTest, StandstillStops)
{
  const MrmStopVelocityPlanner planner(make_params());
  const auto evaluation =
    planner.evaluate_stop(make_trajectory(100.0, 1.0), make_odometry(0.0), make_accel(0.0));
  EXPECT_TRUE(evaluation.can_stop_with_target);
  EXPECT_DOUBLE_EQ(evaluation.required_deceleration, 0.0);
}

// MRM-STOP-VER-008 with the evaluation: during avoidance the lane_center candidate meets the
// parked car right ahead while keep_offset passes it; keep_offset is selected.
TEST(TrajectorySelectorTest, SelectsKeepOffsetDuringAvoidance)
{
  const MrmStopVelocityPlanner planner(make_params());
  const auto odom = make_odometry(16.7);
  const auto accel = make_accel(0.0);
  const auto lane_center = planner.evaluate_stop(make_trajectory(150.0, 25.0), odom, accel);
  const auto keep_offset = planner.evaluate_stop(make_trajectory(150.0, 150.0), odom, accel);
  const auto selected = TrajectorySelector::select(
    {CandidateEvaluation{kLaneCenter, lane_center}, CandidateEvaluation{kKeepOffset, keep_offset}});
  ASSERT_TRUE(selected.has_value());
  EXPECT_EQ(*selected, 1U);

  // Both meet the car: the same required deceleration, so the higher priority (lane_center).
  const auto both = planner.evaluate_stop(make_trajectory(150.0, 25.0), odom, accel);
  EXPECT_EQ(
    TrajectorySelector::select(
      {CandidateEvaluation{kLaneCenter, lane_center}, CandidateEvaluation{kKeepOffset, both}}),
    0U);
}

// MRM-STOP-VER-009: the candidate latched first is kept on a re-latch.
TEST(SelectedCandidateTrackerTest, KeepsTheLatchedCandidateOnReLatch)
{
  SelectedCandidateTracker tracker;
  EXPECT_FALSE(tracker.latched_kind().has_value());

  tracker.on_candidate_updated(StopProfile::MODERATE, kLaneCenter);
  tracker.on_candidate_updated(StopProfile::EMERGENCY, kLaneCenter);
  tracker.on_latched(StopProfile::MODERATE);
  ASSERT_TRUE(tracker.latched_kind().has_value());
  EXPECT_EQ(*tracker.latched_kind(), kLaneCenter);

  // The node re-plans only latched_kind() for the re-latch, so the emergency candidate is the
  // same kind.
  tracker.on_candidate_updated(StopProfile::EMERGENCY, *tracker.latched_kind());
  tracker.on_latched(StopProfile::EMERGENCY);
  EXPECT_EQ(*tracker.latched_kind(), kLaneCenter);

  tracker.on_unlatched();
  EXPECT_FALSE(tracker.latched_kind().has_value());
  EXPECT_EQ(*tracker.candidate_kind(StopProfile::MODERATE), kLaneCenter);
}

TEST(SelectedCandidateTrackerTest, LatchesTheKindOfTheStoredCandidate)
{
  SelectedCandidateTracker tracker;
  tracker.on_candidate_updated(StopProfile::MODERATE, kKeepOffset);
  tracker.on_candidate_updated(StopProfile::EMERGENCY, kLaneCenter);
  tracker.on_latched(StopProfile::MODERATE);
  EXPECT_EQ(*tracker.latched_kind(), kKeepOffset);
}

TEST(MaxLateralAccelerationTest, MatchesACircle)
{
  constexpr double radius = 50.0;
  TrajectoryPoints points;
  for (double s = 0.0; s <= 60.0; s += 0.5) {
    TrajectoryPoint p;
    const double theta = s / radius;
    p.pose.position.x = radius * std::sin(theta);
    p.pose.position.y = radius * (1.0 - std::cos(theta));
    p.pose.orientation = autoware_utils::create_quaternion_from_yaw(theta);
    points.push_back(p);
  }
  EXPECT_NEAR(max_lateral_acceleration(points, 0, points.size() - 1, 10.0), 100.0 / radius, 0.01);
  // Slowing down with -3 m/s^2 the largest value is near the start: v^2 = 100 - 6 s, and the first
  // point with a curvature (s = 0.5 m) gives (100 - 3) / radius.
  EXPECT_NEAR(
    max_lateral_acceleration(points, 0, points.size() - 1, 10.0, -3.0), 97.0 / radius, 0.05);
  // Stops within the first meter: almost nothing left.
  EXPECT_LT(max_lateral_acceleration(points, 0, points.size() - 1, 1.0, -3.0), 0.01);
  EXPECT_DOUBLE_EQ(max_lateral_acceleration(make_trajectory(50.0, 50.0), 0, 100, 10.0), 0.0);
}

}  // namespace autoware::in_lane_mrm_planner
