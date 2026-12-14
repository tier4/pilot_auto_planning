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

// Tests of the Phase3 step A connection path (mrm-design-documentation
// in_lane_mrm_planner_connection_path.adoc, MRM-STOP-VER-001 to 004 and 007).

#include "in_lane_mrm_trajectory_planner.hpp"
#include "path_planner.hpp"

#include <autoware_utils/geometry/geometry.hpp>
#include <autoware_utils/math/normalization.hpp>
#include <autoware_utils_debug/time_keeper.hpp>
#include <rclcpp/rclcpp.hpp>

#include <gtest/gtest.h>
#include <tf2/utils.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

namespace autoware::in_lane_mrm_planner
{
namespace
{

constexpr double kph = 1.0 / 3.6;
constexpr double deg = M_PI / 180.0;

TrajectoryShiftParams design_params()
{
  // Provisional values of the design (parameter table).
  TrajectoryShiftParams p;
  p.minimum_shift_length = 0.0;
  p.minimum_shift_yaw = 0.0;
  p.minimum_shift_distance = 5.0;
  p.maximum_shift_distance = 100.0;
  p.min_speed_for_curvature = 2.77;
  p.lateral_accel_limit = 1.0;
  p.lateral_jerk_limit = 1.0;
  return p;
}

// Independent quintic (same boundary conditions as the implementation) for dense-sampling checks.
struct Quintic
{
  double a[6];
  double d2(const double s) const
  {
    return 2 * a[2] + 6 * a[3] * s + 12 * a[4] * s * s + 20 * a[5] * s * s * s;
  }
  double d3(const double s) const { return 6 * a[3] + 24 * a[4] * s + 60 * a[5] * s * s; }
};

Quintic make_quintic(const double d, const double psi, const double k0, const double L)
{
  const double q = std::tan(std::clamp(psi, -M_PI / 4.0, M_PI / 4.0));
  const double L2 = L * L;
  const double L3 = L2 * L;
  return Quintic{
    {d, q, k0 / 2.0, -(20.0 * d + 12.0 * q * L + 3.0 * k0 * L2) / (2.0 * L3),
     (30.0 * d + 16.0 * q * L + 3.0 * k0 * L2) / (2.0 * L3 * L),
     -(12.0 * d + 6.0 * q * L + k0 * L2) / (2.0 * L3 * L2)}};
}

std::pair<double, double> sampled_peaks(const Quintic & c, const double L)
{
  double p2 = 0.0;
  double p3 = 0.0;
  constexpr int n = 4000;
  for (int i = 0; i <= n; ++i) {
    const double s = L * i / n;
    p2 = std::max(p2, std::abs(c.d2(s)));
    p3 = std::max(p3, std::abs(c.d3(s)));
  }
  return {p2, p3};
}

Trajectory make_straight_trajectory(const double length, const double spacing)
{
  Trajectory traj;
  traj.header.frame_id = "map";
  for (double x = 0.0; x <= length + 1e-9; x += spacing) {
    TrajectoryPoint p;
    p.pose.position.x = x;
    p.pose.orientation = autoware_utils::create_quaternion_from_yaw(0.0);
    p.longitudinal_velocity_mps = 10.0;
    traj.points.push_back(p);
  }
  return traj;
}

// Left-turning arc of radius R starting at the origin heading +x.
Trajectory make_arc_trajectory(const double radius, const double length, const double spacing)
{
  Trajectory traj;
  traj.header.frame_id = "map";
  for (double s = 0.0; s <= length + 1e-9; s += spacing) {
    const double th = s / radius;
    TrajectoryPoint p;
    p.pose.position.x = radius * std::sin(th);
    p.pose.position.y = radius * (1.0 - std::cos(th));
    p.pose.orientation = autoware_utils::create_quaternion_from_yaw(th);
    p.longitudinal_velocity_mps = 10.0;
    traj.points.push_back(p);
  }
  return traj;
}

geometry_msgs::msg::Pose make_pose(const double x, const double y, const double yaw)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.orientation = autoware_utils::create_quaternion_from_yaw(yaw);
  return pose;
}

// Arc length from the first point until the output rejoins the input trajectory points.
double connection_end_arc_length(const Trajectory & out, const Trajectory & in)
{
  double s = 0.0;
  for (size_t i = 1; i < out.points.size(); ++i) {
    s += autoware_utils::calc_distance2d(out.points.at(i - 1).pose, out.points.at(i).pose);
    const auto & p = out.points.at(i).pose.position;
    const bool on_input = std::any_of(in.points.begin(), in.points.end(), [&](const auto & q) {
      return std::hypot(q.pose.position.x - p.x, q.pose.position.y - p.y) < 1e-9;
    });
    if (on_input) {
      return s;
    }
  }
  return s;
}

}  // namespace

// MRM-STOP-VER-001: the length never exceeds the maximum; below the maximum, the quintic's peak
// lateral acceleration and jerk fit within the limits.
TEST(ConnectionLengthTest, LimitsAreMetBelowTheMaximumLength)
{
  const auto params = design_params();
  for (const double v_kph : {10.0, 20.0, 30.0, 40.0, 60.0}) {
    for (const double d : {-1.0, -0.3, 0.0, 0.05, 0.5, 1.2}) {
      for (const double psi_deg : {-13.0, -3.0, -1.0, 0.0, 0.5, 2.0, 3.0, 5.0, 13.0, 60.0}) {
        for (const double k0 : {-0.02, 0.0, 0.005}) {
          const double v = v_kph * kph;
          const double L =
            compute_connection_length(ConnectionStart{d, psi_deg * deg, k0}, v, params);
          ASSERT_GE(L, params.minimum_shift_distance);
          ASSERT_LE(L, params.maximum_shift_distance + 1e-9);
          if (L >= params.maximum_shift_distance - 1e-9) {
            continue;
          }
          const auto [p2, p3] = sampled_peaks(make_quintic(d, psi_deg * deg, k0, L), L);
          const double accel_limit = std::max(params.lateral_accel_limit, v * v * std::abs(k0));
          EXPECT_LE(v * v * p2, accel_limit * 1.001)
            << "v=" << v_kph << " d=" << d << " psi=" << psi_deg << " k0=" << k0 << " L=" << L;
          EXPECT_LE(v * v * v * p3, params.lateral_jerk_limit * 1.001)
            << "v=" << v_kph << " d=" << d << " psi=" << psi_deg << " k0=" << k0 << " L=" << L;
        }
      }
    }
  }
}

// The design's comparison table (quintic column) and the maximum-length cap.
TEST(ConnectionLengthTest, MatchesTheDesignTable)
{
  const auto params = design_params();
  EXPECT_NEAR(compute_connection_length({0.0, 3.0 * deg, 0.0}, 30.0 * kph, params), 33.0, 1.0);
  EXPECT_NEAR(compute_connection_length({0.0, 3.0 * deg, 0.0}, 60.0 * kph, params), 93.0, 1.0);
  EXPECT_NEAR(compute_connection_length({0.5, 0.0, 0.0}, 60.0 * kph, params), 52.0, 1.0);
  // 121 m is needed for 5 deg at 60 km/h: capped by the maximum length.
  EXPECT_DOUBLE_EQ(compute_connection_length({0.0, 5.0 * deg, 0.0}, 60.0 * kph, params), 100.0);
}

TEST(ConnectionLengthTest, SmallDeviationUsesTheMinimumLength)
{
  const auto params = design_params();
  EXPECT_DOUBLE_EQ(
    compute_connection_length({0.0, 0.0, 0.0}, 60.0 * kph, params), params.minimum_shift_distance);
}

// MRM-STOP-VER-002: the connection starts at ego (position and heading) and ends on the trajectory.
TEST(ShiftTrajectoryToEgoTest, StartsAtEgoAndRejoinsTheTrajectory)
{
  const auto traj = make_straight_trajectory(200.0, 1.0);
  const auto params = design_params();
  const double v = 30.0 * kph;
  const auto ego = make_pose(20.3, 0.6, 3.0 * deg);
  const auto out = PathPlanner::shift_trajectory_to_ego(traj, ego, v, 0.0, params, 0.5);

  ASSERT_GE(out.points.size(), 3U);
  EXPECT_NEAR(out.points.front().pose.position.x, ego.position.x, 1e-9);
  EXPECT_NEAR(out.points.front().pose.position.y, ego.position.y, 1e-9);
  EXPECT_NEAR(tf2::getYaw(out.points.front().pose.orientation), 3.0 * deg, 1e-9);
  // The second point already follows the ego heading.
  EXPECT_NEAR(tf2::getYaw(out.points.at(1).pose.orientation), 3.0 * deg, 0.2 * deg);

  const double L = compute_connection_length({0.6, 3.0 * deg, 0.0}, v, params);
  EXPECT_NEAR(connection_end_arc_length(out, traj), L, 1.5);

  // Continuous in position and heading: no kink between consecutive points.
  for (size_t i = 2; i < out.points.size(); ++i) {
    const auto & a = out.points.at(i - 2).pose.position;
    const auto & b = out.points.at(i - 1).pose.position;
    const auto & c = out.points.at(i).pose.position;
    const double h1 = std::atan2(b.y - a.y, b.x - a.x);
    const double h2 = std::atan2(c.y - b.y, c.x - b.x);
    EXPECT_LT(std::abs(autoware_utils::normalize_radian(h2 - h1)), 1.0 * deg) << "i=" << i;
  }
  // The lateral offset decays to the trajectory without overshooting the far side.
  for (const auto & p : out.points) {
    EXPECT_GT(p.pose.position.y, -0.05);
  }
}

// MRM-STOP-VER-003: with the thresholds at 0, small deviations are still connected.
TEST(ShiftTrajectoryToEgoTest, ConnectsSmallDeviationsWithZeroThresholds)
{
  const auto traj = make_straight_trajectory(100.0, 1.0);
  const auto ego = make_pose(10.0, 0.02, 0.5 * deg);
  const auto out =
    PathPlanner::shift_trajectory_to_ego(traj, ego, 30.0 * kph, 0.0, design_params(), 0.5);
  EXPECT_NEAR(out.points.front().pose.position.y, 0.02, 1e-9);
  EXPECT_NEAR(tf2::getYaw(out.points.front().pose.orientation), 0.5 * deg, 1e-9);

  // The Phase2 thresholds skip the same case.
  auto phase2 = design_params();
  phase2.minimum_shift_length = 0.5;
  phase2.minimum_shift_yaw = 0.349;
  const auto skipped =
    PathPlanner::shift_trajectory_to_ego(traj, ego, 30.0 * kph, 0.0, phase2, 0.5);
  EXPECT_EQ(skipped.points.size(), traj.points.size());
}

// MRM-STOP-VER-007: on a bend without deviation, the connection does not add the curvature of the
// bend a second time.
TEST(ShiftTrajectoryToEgoTest, NoCurvatureJumpOnABendWithoutDeviation)
{
  const double radius = 200.0;
  const auto traj = make_arc_trajectory(radius, 250.0, 1.0);
  const double v = 60.0 * kph;
  const double th = 30.0 / radius;
  const auto ego = make_pose(radius * std::sin(th), radius * (1.0 - std::cos(th)), th);
  const auto out =
    PathPlanner::shift_trajectory_to_ego(traj, ego, v, v / radius, design_params(), 0.5);

  // Every output point stays on the arc (relative curvature 0 -> no lateral offset added).
  for (const auto & p : out.points) {
    const double r = std::hypot(p.pose.position.x, p.pose.position.y - radius);
    EXPECT_NEAR(r, radius, 0.01);
  }
}

TEST(ShiftTrajectoryToEgoTest, LowSpeedFadesTheRelativeCurvature)
{
  const auto traj = make_straight_trajectory(100.0, 1.0);
  const auto ego = make_pose(10.0, 0.0, 0.0);
  // At standstill yaw_rate / v is meaningless: a large yaw rate must not bend the connection.
  const auto out = PathPlanner::shift_trajectory_to_ego(traj, ego, 0.0, 0.5, design_params(), 0.5);
  for (const auto & p : out.points) {
    EXPECT_NEAR(p.pose.position.y, 0.0, 1e-6);
  }
}

// The connection is capped by the trajectory length (Phase2 behavior).
TEST(ShiftTrajectoryToEgoTest, CappedByTheTrajectoryLength)
{
  const auto traj = make_straight_trajectory(40.0, 1.0);
  const auto ego = make_pose(1.0, 0.0, 5.0 * deg);
  const auto out =
    PathPlanner::shift_trajectory_to_ego(traj, ego, 60.0 * kph, 0.0, design_params(), 0.5);
  ASSERT_GE(out.points.size(), 2U);
  EXPECT_LE(out.points.back().pose.position.x, 40.0 + 1e-6);
}

// MRM-STOP-VER-004: parameter updates reach the connection path.
TEST(InLaneMrmTrajectoryPlannerTest, UpdateParamsReachesTheConnection)
{
  Params params;
  params.path_planning.path_shift.enable = true;
  params.path_planning.path_shift.minimum_shift_length = 0.0;
  params.path_planning.path_shift.minimum_shift_yaw = 0.0;
  params.path_planning.path_shift.minimum_shift_distance = 5.0;
  params.path_planning.path_shift.maximum_shift_distance = 100.0;
  params.path_planning.path_shift.min_speed_for_curvature = 2.77;
  params.path_planning.path_shift.lateral_accel_limit = 1.0;
  params.path_planning.path_shift.lateral_jerk_limit = 1.0;
  params.path_planning.output.delta_arc_length = 0.5;

  VehicleInfo vehicle_info;
  PathPlanner path_planner(
    rclcpp::get_logger("test"), std::make_shared<rclcpp::Clock>(),
    std::make_shared<autoware_utils_debug::TimeKeeper>(), params, vehicle_info);
  InLaneMrmTrajectoryPlanner planner(path_planner, params, vehicle_info);

  const auto traj = make_straight_trajectory(200.0, 1.0);
  Odometry odom;
  odom.pose.pose = make_pose(10.0, 0.0, 3.0 * deg);
  odom.twist.twist.linear.x = 60.0 * kph;

  const auto before = planner.connect_to_ego(traj, odom);
  EXPECT_NEAR(connection_end_arc_length(before, traj), 93.0, 1.5);

  params.path_planning.path_shift.maximum_shift_distance = 40.0;
  planner.update_params(params);
  const auto after = planner.connect_to_ego(traj, odom);
  EXPECT_NEAR(connection_end_arc_length(after, traj), 40.0, 1.5);
}

}  // namespace autoware::in_lane_mrm_planner
