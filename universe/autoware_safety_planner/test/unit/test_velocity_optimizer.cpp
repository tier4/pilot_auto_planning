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

#include "utils/velocity_optimizer.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace autoware::safety_planner
{

namespace
{
constexpr double DS = 1.0;
//! The QP bounds are soft; this is what the slack costs leave over them
constexpr double TOLERANCE = 0.05;

void expect_within_limits(
  const VelocityOptimizerResult & result, const std::vector<double> & v_max,
  const VelocityOptimizerParams & params, const std::size_t from = 0)
{
  for (std::size_t i = from; i < v_max.size(); ++i) {
    EXPECT_LE(result.v[i], v_max[i] + TOLERANCE) << "i=" << i;
    EXPECT_GE(result.a[i], params.a_min - TOLERANCE) << "i=" << i;
    EXPECT_LE(result.a[i], params.a_max + TOLERANCE) << "i=" << i;
  }
}

//! The vehicle's nominal jerk limits, with the package's acceleration range and weights
VelocityOptimizerParams make_vehicle_params()
{
  VelocityOptimizerParams params;
  params.j_min = -0.6;
  params.j_max = 0.6;
  return params;
}

constexpr double TIME_STEP_S = 0.1;
constexpr std::size_t NUM_POINTS = 201;

//! Along x from the origin, with the speed limit v_limit everywhere
PathPointTrajectory make_straight_path(const double length, const double v_limit)
{
  std::vector<PathPointWithLaneId> points;
  for (int i = 0; i <= 10; ++i) {
    auto & p = points.emplace_back();
    p.point.pose.position.x = length * i / 10.0;
    p.point.pose.orientation.w = 1.0;
  }
  auto path = *PathPointTrajectory::Builder{}.build(points);
  path.longitudinal_velocity_mps() = v_limit;
  return path;
}

VelocityPlanningParams make_params()
{
  VelocityPlanningParams params;
  params.resolution_m = 1.0;
  params.max_length_m = 150.0;
  params.lat_accel = 1.0;
  params.steer_rate = std::numeric_limits<double>::infinity();
  params.wheel_base_m = 2.8;
  return params;
}

//! A path through the given points every 1 m, headed along it, with the speed limit v_limit
PathPointTrajectory make_path(
  const std::vector<std::pair<double, double>> & xy, const double v_limit)
{
  std::vector<PathPointWithLaneId> points;
  for (std::size_t i = 0; i < xy.size(); ++i) {
    const auto & a = xy[i == 0 ? 0 : i - 1];
    const auto & b = xy[i == 0 ? 1 : i];
    const double yaw = std::atan2(b.second - a.second, b.first - a.first);
    auto & p = points.emplace_back();
    p.point.pose.position.x = xy[i].first;
    p.point.pose.position.y = xy[i].second;
    p.point.pose.orientation.z = std::sin(yaw / 2.0);
    p.point.pose.orientation.w = std::cos(yaw / 2.0);
  }
  auto path = *PathPointTrajectory::Builder{}.build(points);
  path.longitudinal_velocity_mps() = v_limit;
  return path;
}

//! The slowest speed of the first 6 s of the plan from 10 m/s along the path, the steer rate the
//! only binding limit (the path end, a stop, beyond the reach)
double slowest_speed(
  const PathPointTrajectory & path, const double steer_rate, const double steer_rate_window_m)
{
  constexpr std::size_t CHECKED_POINTS = 61;
  auto params = make_params();
  params.lat_accel = 1.0e3;
  params.steer_rate = steer_rate;
  params.steer_rate_window_m = steer_rate_window_m;
  const auto points = plan_velocity(path, 0.0, {10.0, 0.0}, params, NUM_POINTS, TIME_STEP_S);
  EXPECT_TRUE(points);
  double slowest = std::numeric_limits<double>::infinity();
  const auto plan = points.value_or(TrajectoryPoints{});
  for (std::size_t k = 0; k < std::min(plan.size(), CHECKED_POINTS); ++k) {
    slowest = std::min(slowest, static_cast<double>(plan[k].longitudinal_velocity_mps));
  }
  return slowest;
}
}  // namespace

TEST(OptimizeVelocity, AcceleratesToTheLimitFromRest)
{
  const std::vector<double> v_max(200, 10.0);
  const VelocityOptimizerParams params;
  const auto result = optimize_velocity(v_max, DS, 0.0, 0.0, params);
  ASSERT_TRUE(result);
  expect_within_limits(*result, v_max, params);
  EXPECT_NEAR(result->v.back(), 10.0, TOLERANCE);
}

TEST(OptimizeVelocity, ChoosesTheInitialAccelerationUnderABoundAhead)
{
  // A start from rest without a0: the first acceleration is the QP's, and a bound on the next
  // grid point (a steer rate limit right ahead) holds it down
  std::vector<double> v_max(50, 10.0);
  v_max[1] = 0.5;
  const VelocityOptimizerParams params;
  const auto result = optimize_velocity(v_max, DS, 0.3, std::nullopt, params);
  ASSERT_TRUE(result);
  expect_within_limits(*result, v_max, params);
  EXPECT_LE(result->a[0], (0.5 * 0.5 - 0.3 * 0.3) / (2.0 * DS) + TOLERANCE);
  EXPECT_GT(result->a[0], 0.0);
}

TEST(OptimizeVelocity, BrakesAtTheNominalDecelerationFromAboveTheLimit)
{
  // The ego is over the limit by a little, as when it touches the speed limit: no braking harder
  // than a_min, and no stop
  const std::vector<double> v_max(100, 9.72);
  const VelocityOptimizerParams params;
  const auto result = optimize_velocity(v_max, DS, 9.9, 0.0, params);
  ASSERT_TRUE(result);
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), params.a_min - TOLERANCE);
  EXPECT_GT(*std::min_element(result->v.begin(), result->v.end()), 9.0);
  expect_within_limits(*result, v_max, params, 20);
}

TEST(OptimizeVelocity, ShedsAnAccelerationAboveTheLimitAtTheJerkLimit)
{
  // The ego accelerating past a_max below the speed limit, as the controller overshoots: the plan
  // starts at a0 and brings it down to a_max no faster than j_min allows
  const std::vector<double> v_max(151, 11.11);
  VelocityOptimizerParams params;
  params.j_min = -0.6;
  params.j_max = 0.6;
  constexpr double V0 = 10.03;
  constexpr double A0 = 1.12;
  const auto result = optimize_velocity(v_max, DS, V0, A0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], A0, 1.0e-3);
  // j = da/ds * v; the QP holds the jerk rows to within its tolerance
  const double start_jerk = (result->a[1] - result->a[0]) / DS * V0;
  EXPECT_GE(start_jerk, params.j_min - 0.2);
  expect_within_limits(*result, v_max, params, 3);
}

TEST(OptimizeVelocity, HoldsAnA0AboveTheRangeAndReachesTheLimit)
{
  // The measured acceleration above a_max taken as a0 on a free road: the
  // plan starts at a0 and still accelerates to the limit instead of slowing down
  const std::vector<double> v_max(151, 11.11);
  const auto params = make_vehicle_params();
  constexpr double A0 = 1.575;
  const auto result = optimize_velocity(v_max, DS, 6.88, A0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], A0, 1.0e-3);
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), -TOLERANCE);
  EXPECT_NEAR(result->v.back(), 11.11, TOLERANCE);
}

TEST(OptimizeVelocity, HoldsAnA0BelowTheRangeAndReachesTheLimit)
{
  // Braking harder than a_min at the start on a free road: released at the jerk limit, then up to
  // the limit
  const std::vector<double> v_max(151, 11.11);
  const auto params = make_vehicle_params();
  constexpr double A0 = -1.6;
  const auto result = optimize_velocity(v_max, DS, 8.0, A0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], A0, 1.0e-3);
  EXPECT_NEAR(result->v.back(), 11.11, TOLERANCE);
}

TEST(OptimizeVelocity, BrakesAtTheMeanDecelerationWhenA0StopsInsideTheFirstInterval)
{
  // v0^2 + 2 ds a0 < 0: held over the first interval, a0 would drive b below 0. The start brakes
  // at the deceleration that stops at the end of the interval, and the plan then accelerates
  const std::vector<double> v_max(151, 11.11);
  const auto params = make_vehicle_params();
  constexpr double V0 = 0.517;
  const auto result = optimize_velocity(v_max, DS, V0, -0.635, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], -V0 * V0 / (2.0 * DS), 1.0e-3);
  EXPECT_NEAR(result->v.back(), 11.11, TOLERANCE);
}

TEST(OptimizeVelocity, PlansWhenTheCapsAheadAreBelowTheFastestBraking)
{
  // Above the caps of the next metres while braking: no plan, even at a_min and
  // j_min, gets under them. The caps out of reach rise to the fastest braking, and the plan brakes
  // within the limits
  std::vector<double> v_max(151, 11.11);
  const std::vector<double> head{7.4565, 7.3931, 7.6397, 8.7023, 9.7941};
  std::copy(head.begin(), head.end(), v_max.begin());
  const auto params = make_vehicle_params();
  constexpr double A0 = -0.788;
  const auto result = optimize_velocity(v_max, DS, 7.70, A0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], A0, 1.0e-3);
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), params.a_min - TOLERANCE);
  expect_within_limits(*result, v_max, params, 10);
}

TEST(OptimizeVelocity, ReleasesAnA0BelowTheRangeWhenJudgingAStopAhead)
{
  // Braking at a0 below a_min with caps under the braking curve right ahead and a stop at 31 m:
  // released at j_max, the start stops at 30 m, so the stop is in reach and the caps rise to the
  // braking curve. Snapped to a_min at once, the start would seem to need 32 m: the caps would stay
  // out of reach and the plan would brake far beyond a0 and the jerk limit
  constexpr std::size_t STOP_INDEX = 31;
  std::vector<double> v_max(STOP_INDEX + 1, 11.11);
  std::fill(v_max.begin() + 1, v_max.begin() + 4, 6.5);
  v_max[STOP_INDEX] = 0.0;
  const auto params = make_vehicle_params();
  constexpr double V0 = 8.0;
  constexpr double A0 = -1.6;
  const auto result = optimize_velocity(v_max, DS, V0, A0, params);
  ASSERT_TRUE(result);
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), A0 - TOLERANCE);
  for (std::size_t i = 0; i + 1 < result->v.size(); ++i) {
    const double jerk =
      0.5 * (result->v[i] + result->v[i + 1]) * (result->a[i + 1] - result->a[i]) / DS;
    EXPECT_GE(jerk, params.j_min - 0.1) << "i=" << i;
    EXPECT_LE(jerk, params.j_max + 0.1) << "i=" << i;
  }
  EXPECT_NEAR(result->v.back(), 0.0, TOLERANCE);
}

TEST(OptimizeVelocity, KeepsAStopAtTheReachOfTheQpsOwnBraking)
{
  // Accelerating on a free road with a stop at 51 m: braking with the jerk linearized at its own
  // speed just stops there, the QP's own braking (linearized at the free-road ref) does not. The
  // caps stay as they are, and the plan stops at the stop point
  constexpr std::size_t STOP_INDEX = 51;
  std::vector<double> v_max(STOP_INDEX + 1, 11.11);
  v_max[STOP_INDEX] = 0.0;
  const auto params = make_vehicle_params();
  const auto result = optimize_velocity(v_max, DS, 7.0, 1.0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->v[STOP_INDEX], 0.0, TOLERANCE);
}

TEST(OptimizeVelocity, RaisesCapsBelowTheBrakingWithAFreeA0)
{
  // a0 left to the QP above the caps of the next metres: the braking starts at a_min, the caps rise
  // to it, and the plan stays within the acceleration and jerk limits
  std::vector<double> v_max(151, 11.11);
  std::fill(v_max.begin() + 1, v_max.begin() + 4, 6.5);
  const auto params = make_vehicle_params();
  const auto result = optimize_velocity(v_max, DS, 8.0, std::nullopt, params);
  ASSERT_TRUE(result);
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), params.a_min - TOLERANCE);
  for (std::size_t i = 0; i + 1 < result->v.size(); ++i) {
    const double jerk =
      0.5 * (result->v[i] + result->v[i + 1]) * (result->a[i + 1] - result->a[i]) / DS;
    EXPECT_GE(jerk, params.j_min - 0.1) << "i=" << i;
    EXPECT_LE(jerk, params.j_max + 0.1) << "i=" << i;
  }
  EXPECT_NEAR(result->v.back(), 11.11, TOLERANCE);
}

TEST(OptimizeVelocity, BringsAnA0AboveTheRangeDownWithinTheJerkLimitBeforeAStop)
{
  // a0 above a_max with a stop at 60 m in reach: a comes down at the jerk limit, the plan stops
  constexpr std::size_t STOP_INDEX = 60;
  std::vector<double> v_max(STOP_INDEX + 1, 11.11);
  v_max[STOP_INDEX] = 0.0;
  const auto params = make_vehicle_params();
  constexpr double A0 = 1.5;
  const auto result = optimize_velocity(v_max, DS, 6.0, A0, params);
  ASSERT_TRUE(result);
  EXPECT_NEAR(result->a[0], A0, 1.0e-3);
  EXPECT_LE(result->a[10], params.a_max + TOLERANCE);
  // In reach: the plan brakes no harder than a_min, unlike the fallback for a stop out of reach
  EXPECT_GE(*std::min_element(result->a.begin(), result->a.end()), params.a_min - TOLERANCE);
  for (std::size_t i = 0; i < STOP_INDEX; ++i) {
    const double jerk =
      0.5 * (result->v[i] + result->v[i + 1]) * (result->a[i + 1] - result->a[i]) / DS;
    EXPECT_GE(jerk, params.j_min - 0.1) << "i=" << i;
  }
  EXPECT_NEAR(result->v[STOP_INDEX], 0.0, TOLERANCE);
}

TEST(OptimizeVelocity, KeepsBrakingTowardsAStopOutOfReach)
{
  // A stop 29 m ahead at 10 m/s, out of reach of the nominal braking: the caps are not raised (the
  // stop would be lifted), and the plan brakes harder than a_min towards it
  constexpr std::size_t STOP_INDEX = 29;
  std::vector<double> v_max(STOP_INDEX + 1, 11.11);
  v_max[STOP_INDEX] = 0.0;
  const auto params = make_vehicle_params();
  const auto result = optimize_velocity(v_max, DS, 10.0, 0.0, params);
  ASSERT_TRUE(result);
  EXPECT_LT(*std::min_element(result->a.begin(), result->a.end()), params.a_min);
  EXPECT_LT(result->v[STOP_INDEX], 0.3);
}

TEST(OptimizeVelocity, StopsAtTheFirstStopPoint)
{
  // 65 m before a stop at 9.4 m/s needs about 0.7 m/s^2, within the nominal 1.0
  std::vector<double> v_max(66, 9.72);
  v_max[65] = 0.0;
  const VelocityOptimizerParams params;
  const auto result = optimize_velocity(v_max, DS, 9.4, 0.0, params);
  ASSERT_TRUE(result);
  expect_within_limits(*result, v_max, params);
  EXPECT_NEAR(result->v.back(), 0.0, TOLERANCE);
}

TEST(PlanVelocity, StaysUnderTheSpeedLimitAndStopsAtThePathEnd)
{
  const auto path = make_straight_path(60.0, 10.0);
  const auto points = plan_velocity(path, 0.0, {5.0, 0.0}, make_params(), NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  ASSERT_EQ(points->size(), NUM_POINTS);
  for (std::size_t k = 0; k < points->size(); ++k) {
    const auto & point = (*points)[k];
    EXPECT_NEAR(rclcpp::Duration(point.time_from_start).seconds(), k * TIME_STEP_S, 1e-9);
    EXPECT_LE(point.longitudinal_velocity_mps, 10.0 + TOLERANCE) << "k=" << k;
    EXPECT_NEAR(point.pose.position.y, 0.0, 1e-6);
    if (k > 0) {
      EXPECT_GE(point.pose.position.x, (*points)[k - 1].pose.position.x - 1e-6) << "k=" << k;
    }
  }
  EXPECT_NEAR(points->front().longitudinal_velocity_mps, 5.0, TOLERANCE);
  EXPECT_NEAR(points->back().longitudinal_velocity_mps, 0.0, TOLERANCE);
  EXPECT_LE(points->back().pose.position.x, 60.0 + 1e-6);
}

TEST(PlanVelocity, KeepsASpeedLimitShorterThanTheGridSpacing)
{
  // [30.3, 30.7] holds no grid point (resolution_m = 1); the grid points on both sides take it
  auto path = make_straight_path(100.0, 10.0);
  path.longitudinal_velocity_mps().range(30.3, 30.7).set(2.0);
  path.longitudinal_velocity_mps().at(30.7).set(10.0);
  const auto points = plan_velocity(path, 0.0, {5.0, 0.0}, make_params(), NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  bool passed = false;
  for (const auto & point : *points) {
    if (point.pose.position.x >= 30.3 && point.pose.position.x <= 30.7) {
      passed = true;
      EXPECT_LE(point.longitudinal_velocity_mps, 2.0 + TOLERANCE) << "x=" << point.pose.position.x;
    }
  }
  EXPECT_TRUE(passed);
}

TEST(PlanVelocity, StopsBeforeTheStopLine)
{
  auto path = make_straight_path(100.0, 10.0);
  path.set_stopline(40.0);
  const auto points = plan_velocity(path, 0.0, {5.0, 0.0}, make_params(), NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  EXPECT_LE(points->back().pose.position.x, 40.0 + 1e-6);
  EXPECT_NEAR(points->back().longitudinal_velocity_mps, 0.0, TOLERANCE);
}

TEST(PlanVelocity, CapsTheLateralAcceleration)
{
  // Half a circle of radius R: v^2 / R stays within lat_accel
  constexpr double R = 20.0;
  std::vector<PathPointWithLaneId> path_points;
  for (int i = 0; i <= 36; ++i) {
    const double theta = M_PI * i / 36.0;
    auto & p = path_points.emplace_back();
    p.point.pose.position.x = R * std::sin(theta);
    p.point.pose.position.y = R * (1.0 - std::cos(theta));
    p.point.pose.orientation.z = std::sin(theta / 2.0);
    p.point.pose.orientation.w = std::cos(theta / 2.0);
  }
  auto path = *PathPointTrajectory::Builder{}.build(path_points);
  path.longitudinal_velocity_mps() = 10.0;
  const auto params = make_params();
  const auto points = plan_velocity(path, 0.0, {4.0, 0.0}, params, NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  double fastest = 0.0;
  for (const auto & point : *points) {
    EXPECT_LE(point.longitudinal_velocity_mps, std::sqrt(params.lat_accel * R) + 0.1);
    fastest = std::max(fastest, static_cast<double>(point.longitudinal_velocity_mps));
  }
  EXPECT_GT(fastest, std::sqrt(params.lat_accel * R) - 0.3);
}

TEST(PlanVelocity, StaysStoppedWithTheStopWithinTheResolution)
{
  // From standstill (a0 left to the QP) the path up to the stop is laid out at zero speed, so
  // that the trajectory keeps a direction
  auto path = make_straight_path(100.0, 10.0);
  path.set_stopline(10.5);
  const auto points =
    plan_velocity(path, 10.0, {0.3, std::nullopt}, make_params(), NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  for (const auto & point : *points) {
    EXPECT_EQ(point.longitudinal_velocity_mps, 0.0);
  }
  EXPECT_NEAR(points->front().pose.position.x, 10.0, 1e-6);
  EXPECT_NEAR(points->back().pose.position.x, 10.5, 1e-6);
}

TEST(PlanVelocity, BrakesAtAMinWhenMovingPastTheStop)
{
  auto path = make_straight_path(100.0, 10.0);
  path.set_stopline(10.0);
  const auto params = make_params();
  const auto points = plan_velocity(path, 10.0, {0.5, 0.0}, params, NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  for (const auto & point : *points) {
    EXPECT_EQ(point.longitudinal_velocity_mps, 0.0);
    EXPECT_EQ(point.acceleration_mps2, static_cast<float>(params.optimizer.a_min));
  }
}

TEST(PlanVelocity, StartsFromStandstillWithTheStopBeyondTheResolution)
{
  auto path = make_straight_path(100.0, 10.0);
  path.set_stopline(30.0);
  const auto points =
    plan_velocity(path, 10.0, {0.3, std::nullopt}, make_params(), NUM_POINTS, TIME_STEP_S);
  ASSERT_TRUE(points);
  const auto fastest = std::max_element(
    points->begin(), points->end(), [](const TrajectoryPoint & x, const TrajectoryPoint & y) {
      return x.longitudinal_velocity_mps < y.longitudinal_velocity_mps;
    });
  EXPECT_GT(fastest->longitudinal_velocity_mps, 1.0);
  EXPECT_LE(points->back().pose.position.x, 30.0 + 1e-6);
}

TEST(PlanVelocity, KeepsTheSpeedOverAWiggleShorterThanTheSteerRateWindow)
{
  // A straight path with one point 1 cm aside: the spline rings its curvature, -0.044 at it and
  // +0.028 1 m aside, dying out within 3 m of it, which read between neighboring grid points takes
  // the speed down
  std::vector<std::pair<double, double>> xy;
  for (int i = 0; i <= 300; ++i) {
    xy.emplace_back(i, i == 40 ? 0.01 : 0.0);
  }
  const auto path = make_path(xy, 10.0);
  EXPECT_LT(slowest_speed(path, 0.25, 0.0), 8.0);
  EXPECT_GT(slowest_speed(path, 0.25, 5.0), 9.5);
}

TEST(PlanVelocity, ReadsTheSameSteerRateOverAnyWindowOnAUniformRamp)
{
  // The curvature grows along the arc length at a constant rate from 40 m to 60 m, then stays: the
  // steer rate it takes is the same over any window
  constexpr double CURVATURE_RATE = 0.01;  // [1/m^2]
  std::vector<std::pair<double, double>> xy{{0.0, 0.0}};
  double yaw = 0.0;
  for (int i = 1; i <= 300; ++i) {
    const double s = std::min(i - 0.5, 60.0);
    yaw += s > 40.0 ? CURVATURE_RATE * (s - 40.0) : 0.0;
    xy.emplace_back(xy.back().first + std::cos(yaw), xy.back().second + std::sin(yaw));
  }
  const auto path = make_path(xy, 10.0);
  const double over_one = slowest_speed(path, 0.1, 1.0);
  EXPECT_LT(over_one, 9.0);
  EXPECT_NEAR(slowest_speed(path, 0.1, 3.0), over_one, 0.1 * over_one);
}

}  // namespace autoware::safety_planner
