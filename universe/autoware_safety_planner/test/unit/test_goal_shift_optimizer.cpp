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

#include "utils/reference_path_smoother.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace autoware::safety_planner
{

namespace
{
//! The ramp the goal connection lays down: 0 to l_goal, flat at both ends
std::vector<double> quintic_ramp(const std::size_t n, const double l_goal)
{
  std::vector<double> profile;
  profile.reserve(n + 1);
  for (std::size_t i = 0; i <= n; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(n);
    profile.push_back(l_goal * u * u * u * (10.0 - 15.0 * u + 6.0 * u * u));
  }
  return profile;
}

//! The curvature of the path the offsets describe, as optimize_goal_shift bounds it
double max_curvature_of(
  const std::vector<double> & profile, const std::vector<double> & curvature, const double ds)
{
  double result = 0.0;
  for (std::size_t i = 1; i + 1 < profile.size(); ++i) {
    const double k = curvature[i];
    const double a = 1.0 - k * profile[i];
    const double dl = (profile[i + 1] - profile[i - 1]) / (2.0 * ds);
    const double ddl = (profile[i - 1] - 2.0 * profile[i] + profile[i + 1]) / (ds * ds);
    result = std::max(
      result, std::abs((a * a * k + a * ddl + 2.0 * k * dl * dl) / std::pow(a * a + dl * dl, 1.5)));
  }
  return result;
}

//! Samples every ds along a centerline from the origin heading +x whose curvature at arc length s
//! is curvature(s), integrated finely so that the frames lie on it
std::vector<Pose2d> frames_along(
  const std::function<double(double)> & curvature, const std::size_t n, const double ds)
{
  constexpr int SUBSTEPS = 1000;
  const double h = ds / SUBSTEPS;
  std::vector<Pose2d> frames;
  double x = 0.0;
  double y = 0.0;
  double heading = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    frames.push_back({Point2d{x, y}, heading});
    for (int k = 0; k < SUBSTEPS; ++k) {
      const double s = static_cast<double>(i) * ds + (k + 0.5) * h;
      const double mid = heading + 0.5 * curvature(s) * h;
      x += h * std::cos(mid);
      y += h * std::sin(mid);
      heading += curvature(s) * h;
    }
  }
  return frames;
}

//! The curvature of the circle through each three samples, the measure the frames bound
double max_polyline_curvature_of(
  const std::vector<double> & profile, const std::vector<Pose2d> & frames)
{
  double result = 0.0;
  for (std::size_t i = 1; i + 1 < profile.size(); ++i) {
    result = std::max(result, std::abs(offset_polyline_curvature_at(profile, frames, i, 0.0)));
  }
  return result;
}
}  // namespace

TEST(OffsetPolylineCurvature, IsTheCurvatureOfTheOffsetCircle)
{
  struct Case
  {
    double curvature;
    double offset;
  };
  // Samples offset by l from a circle of curvature k lie on the concentric circle k / (1 - k l)
  for (const auto & c : {Case{0.1, 0.0}, Case{0.1, 1.5}, Case{-0.1, 1.5}, Case{0.0, 0.7}}) {
    const auto frames = frames_along([&](double) { return c.curvature; }, 5, 1.0);
    const std::vector<double> offsets(frames.size(), c.offset);
    EXPECT_NEAR(
      offset_polyline_curvature_at(offsets, frames, 2, 0.1),
      c.curvature / (1.0 - c.curvature * c.offset), 1.0e-6)
      << "k " << c.curvature << " l " << c.offset;
  }
}

TEST(OffsetPolylineCurvature, IsUndeterminedWhereTheSamplesCloseUp)
{
  // Offset by the radius towards the center, every sample of a circle lands on its center
  const auto frames = frames_along([](double) { return 1.0; }, 5, 0.5);
  const std::vector<double> offsets(frames.size(), 1.0);
  EXPECT_TRUE(std::isnan(offset_polyline_curvature_at(offsets, frames, 2, 0.05)));
}

TEST(ArcOffsetOnNormal, FollowsTheArcToTheNormal)
{
  // Straight on a straight centerline: the heading error extrapolated by its tangent
  const Pose2d straight{Point2d{1.0, 0.0}, 0.0};
  const auto on_straight = arc_offset_on_normal(0.0, 0.0, 0.2, 0.0, straight, 4.0);
  ASSERT_TRUE(on_straight.has_value());
  EXPECT_NEAR(*on_straight, std::tan(0.2), 1.0e-6);

  // Along a circle at its own curvature, the arc is the circle itself
  constexpr double k = -0.5;
  const auto frames = frames_along([&](double) { return k; }, 2, 1.0);
  const auto on_circle = arc_offset_on_normal(0.0, 0.0, 0.0, k, frames[1], 4.0);
  ASSERT_TRUE(on_circle.has_value());
  EXPECT_NEAR(*on_circle, 0.0, 1.0e-6);

  // A normal farther than the arc length reaches
  const Pose2d far{Point2d{10.0, 0.0}, 0.0};
  EXPECT_FALSE(arc_offset_on_normal(0.0, 0.0, 0.0, 0.0, far, 4.0).has_value());
}

TEST(OptimizeGoalShift, BoundsTheCurvatureOfTheSamplesWithFrames)
{
  constexpr double ds = 1.0;
  constexpr double limit = 0.13;
  const auto nominal = quintic_ramp(10, 3.0);
  const std::vector<double> straight(nominal.size(), 0.0);
  const auto frames = frames_along([](double) { return 0.0; }, nominal.size(), ds);
  const std::vector<double> lo(nominal.size(), -10.0);
  const std::vector<double> hi(nominal.size(), 10.0);
  const auto with_frames = optimize_goal_shift(
    nominal, straight, ds, limit, lo, hi, 1.0e-6, true, {}, 0.0, std::nullopt, {}, nullptr, frames);
  ASSERT_TRUE(with_frames.has_value());
  EXPECT_LT(max_polyline_curvature_of(*with_frames, frames), limit + 1.0e-3);
  // On a gentle centerline the two measures of the curvature give about the same path
  const auto without_frames = optimize_goal_shift(nominal, straight, ds, limit, lo, hi);
  ASSERT_TRUE(without_frames.has_value());
  for (std::size_t i = 0; i < nominal.size(); ++i) {
    EXPECT_NEAR((*with_frames)[i], (*without_frames)[i], 0.05) << i;
  }
}

TEST(OptimizeGoalShift, HoldsTheStartOnASharplyTurningCenterline)
{
  // A centerline bent sharply right at the ego, as a blend through the ego pose leaves it (k
  // from -1.7 at the ego to -0.3 one meter on), and the ego heading 0.18 rad left of it: the
  // second sample on the arc of the ego at the start curvature, as the planner sets it. The
  // previous cycle is stood in for by the profile under the Frenet curvature
  constexpr double ds = 1.0;
  constexpr double limit = 0.149;
  constexpr std::size_t n = 30;
  const auto curvature_at = [](const double s) { return -1.7 * std::exp(-s / 0.6); };
  const auto frames = frames_along(curvature_at, n, ds);
  std::vector<double> curvature;
  for (std::size_t i = 0; i < n; ++i) {
    curvature.push_back(curvature_at(static_cast<double>(i) * ds));
  }
  const auto second = arc_offset_on_normal(0.0, 0.0, 0.18, -limit, frames[1], 4.0 * ds);
  ASSERT_TRUE(second.has_value());
  std::vector<double> nominal(n, 0.0);
  nominal[1] = *second;
  const std::vector<double> lo(n, -10.0);
  const std::vector<double> hi(n, 10.0);
  const auto previous = optimize_goal_shift(nominal, curvature, ds, limit, lo, hi, 1.0e-3);
  ASSERT_TRUE(previous.has_value());
  const auto shifted = optimize_goal_shift(
    nominal, curvature, ds, limit, lo, hi, 1.0e-3, true, *previous, 0.0, -limit,
    std::vector<double>(n, 0.06), nullptr, frames);
  ASSERT_TRUE(shifted.has_value());
  EXPECT_LT(max_polyline_curvature_of(*shifted, frames), limit + 1.0e-3);
  EXPECT_NEAR(offset_polyline_curvature_at(*shifted, frames, 1, 0.0), -limit, 1.0e-3);
}

TEST(OptimizeGoalShift, KeepsTheSamplesOffTheCenterOfCurvature)
{
  // A left circle of radius 2: 1 - k l >= 0.2 caps the offset towards the center at 1.6 m
  constexpr double ds = 1.0;
  constexpr double k = 0.5;
  const auto nominal = quintic_ramp(12, 0.0);
  const std::vector<double> curvature(nominal.size(), k);
  const auto frames = frames_along([&](double) { return k; }, nominal.size(), ds);
  std::vector<double> lo(nominal.size(), -10.0);
  const std::vector<double> hi(nominal.size(), 10.0);
  const auto solve = [&](const std::vector<double> & lower) {
    return optimize_goal_shift(
      nominal, curvature, ds, 10.0, lower, hi, 1.0e-6, true, {}, 0.0, std::nullopt, {}, nullptr,
      frames);
  };
  lo[6] = 1.5;
  const auto within = solve(lo);
  ASSERT_TRUE(within.has_value());
  for (std::size_t i = 2; i < within->size(); ++i) {
    EXPECT_LE((*within)[i], 1.6 + 1.0e-6) << i;
  }
  lo[6] = 1.8;
  EXPECT_FALSE(solve(lo).has_value());
}

TEST(OptimizeGoalShift, BringsTheRampWithinTheCurvatureBound)
{
  constexpr double ds = 1.0;
  constexpr double limit = 0.13;
  const auto nominal = quintic_ramp(10, 3.0);
  const std::vector<double> straight(nominal.size(), 0.0);
  ASSERT_GT(max_curvature_of(nominal, straight, ds), limit);

  const std::vector<double> lo(nominal.size(), -10.0);
  const std::vector<double> hi(nominal.size(), 10.0);
  const auto optimized = optimize_goal_shift(nominal, straight, ds, limit, lo, hi);
  ASSERT_TRUE(optimized.has_value());
  EXPECT_LT(max_curvature_of(*optimized, straight, ds), limit + 1.0e-3);
  // The ends are kept, so the goal pose the ramp reaches is unchanged
  const auto n = nominal.size();
  EXPECT_NEAR(optimized->front(), nominal.front(), 1.0e-6);
  EXPECT_NEAR(optimized->back(), nominal.back(), 1.0e-6);
  EXPECT_NEAR((*optimized)[1] - optimized->front(), nominal[1] - nominal.front(), 1.0e-6);
  EXPECT_NEAR(optimized->back() - (*optimized)[n - 2], nominal.back() - nominal[n - 2], 1.0e-6);
}

TEST(OptimizeGoalShift, ReportsAnInfeasibleBound)
{
  constexpr double ds = 1.0;
  const auto nominal = quintic_ramp(10, 3.0);
  const std::vector<double> straight(nominal.size(), 0.0);
  // 3 m of shift over 10 m needs 4 * 3 / 10^2 = 0.12 1/m even at the bang-bang optimum
  const std::vector<double> lo(nominal.size(), -10.0);
  const std::vector<double> hi(nominal.size(), 10.0);
  EXPECT_FALSE(optimize_goal_shift(nominal, straight, ds, 0.05, lo, hi).has_value());
}

TEST(OptimizeGoalShift, ReportsAnInfeasibleProblemWithFreeBounds)
{
  const auto nominal = quintic_ramp(10, 3.0);
  const std::vector<double> straight(nominal.size(), 0.0);
  const std::vector<double> hi(nominal.size(), INF);
  // The shift of ReportsAnInfeasibleBound with no border on either side: demanded by the held end,
  // then by the bound of the last sample with the end left free
  for (const bool hold_end : {true, false}) {
    std::vector<double> lo(nominal.size(), -INF);
    if (!hold_end) {
      lo.back() = nominal.back();
    }
    LateralOptimizationDiagnostics diagnostics;
    const auto shifted = optimize_goal_shift(
      nominal, straight, 1.0, 0.04, lo, hi, 1.0e-6, hold_end, {}, 0.0, std::nullopt, {},
      &diagnostics);
    EXPECT_FALSE(shifted.has_value()) << "hold_end: " << hold_end;
    // OSQP primal infeasible
    EXPECT_EQ(diagnostics.osqp_status, -3) << "hold_end: " << hold_end;
  }
}

TEST(OptimizeGoalShift, ReportsCrossedBoundsWithoutSolving)
{
  const auto nominal = quintic_ramp(10, 3.0);
  const std::vector<double> straight(nominal.size(), 0.0);
  // A corridor narrower than the footprint and the clearance: OSQP refuses the setup
  std::vector<double> lo(nominal.size(), -10.0);
  std::vector<double> hi(nominal.size(), 10.0);
  lo[5] = 0.9;
  hi[5] = 0.8;
  EXPECT_FALSE(optimize_goal_shift(nominal, straight, 1.0, 0.13, lo, hi).has_value());
}

TEST(OptimizeGoalShift, ReportsHowItEnded)
{
  constexpr double ds = 1.0;
  struct Case
  {
    const char * name;
    std::size_t n;
    double max_curvature;
    bool crossed_bounds;
    std::size_t num_frames;  //!< 0: no frames
    bool close_up;
    LateralOptimizationStatus status;
    std::int32_t osqp_status;
    std::size_t num_rate_weights{0};
  };
  // A ramp the bound admits, one it does not (OSQP primal infeasible), crossed bounds, two frames
  // on the same point, too few samples, frames not one per sample and rate weights without frames
  const std::vector<Case> cases{
    {"solved", 10, 0.13, false, 0, false, LateralOptimizationStatus::SOLVED, 1},
    {"infeasible", 10, 0.05, false, 0, false, LateralOptimizationStatus::OSQP_FAILED, -3},
    {"crossed bounds", 10, 0.13, true, 0, false, LateralOptimizationStatus::BOUNDS_INVERTED, 0},
    {"close up", 10, 0.5, false, 11, true, LateralOptimizationStatus::DEGENERATE_SAMPLES, 0},
    {"too short", 2, 0.13, false, 0, false, LateralOptimizationStatus::TOO_SHORT, 0},
    {"frames", 10, 0.13, false, 5, false, LateralOptimizationStatus::INVALID_INPUT, 0},
    {"rate weights", 10, 0.13, false, 0, false, LateralOptimizationStatus::INVALID_INPUT, 0, 11},
  };
  for (const auto & c : cases) {
    const auto nominal = quintic_ramp(c.n, c.close_up ? 0.0 : 3.0);
    const std::vector<double> straight(nominal.size(), 0.0);
    std::vector<double> lo(nominal.size(), -10.0);
    std::vector<double> hi(nominal.size(), 10.0);
    if (c.crossed_bounds) {
      lo[5] = 0.9;
      hi[5] = 0.8;
    }
    auto frames = frames_along([](double) { return 0.0; }, c.num_frames, ds);
    if (c.close_up) {
      frames[5] = frames[4];
    }
    LateralOptimizationDiagnostics diagnostics;
    const auto shifted = optimize_goal_shift(
      nominal, straight, ds, c.max_curvature, lo, hi, 1.0e-6, true, {}, 0.0, std::nullopt, {},
      &diagnostics, frames, std::vector<double>(c.num_rate_weights, 1.0));
    EXPECT_EQ(shifted.has_value(), c.status == LateralOptimizationStatus::SOLVED) << c.name;
    EXPECT_EQ(diagnostics.status, c.status) << c.name;
    EXPECT_EQ(diagnostics.osqp_status, c.osqp_status) << c.name;
  }
}

namespace
{
constexpr double MAX_CURVATURE = 0.15;

//! The ego beside a straight centerline of 150 m, parallel to it, the wheels straight
struct EgoBesideTheCenterline
{
  double offset_m;
  double previous_offset_m{0.0};      //!< of the previous output, along the path
  double previous_end_offset_m{0.0};  //!< of its last sample
  double speed_mps{6.0};
  double lateral_jerk_weight{0.0};
  bool first_sample_missing{false};  //!< of the previous output, which began at the ego
};

std::optional<std::vector<double>> optimize_return(const EgoBesideTheCenterline & ego)
{
  constexpr std::size_t n = 151;
  std::vector<double> nominal(n, 0.0);
  nominal[0] = ego.offset_m;
  nominal[1] = ego.offset_m;
  const std::vector<double> straight(n, 0.0);
  const std::vector<double> lo(n, -4.0);
  const std::vector<double> hi(n, 4.0);
  std::vector<double> previous(n, ego.previous_offset_m);
  previous.back() = ego.previous_end_offset_m;
  if (ego.first_sample_missing) {
    previous.front() = std::numeric_limits<double>::quiet_NaN();
  }
  const std::vector<double> max_curvature_rates(n, 0.06 / ego.speed_mps);
  std::vector<double> curvature_rate_weights;
  if (ego.lateral_jerk_weight > 0.0) {
    curvature_rate_weights.assign(n, ego.lateral_jerk_weight * std::pow(ego.speed_mps, 6));
  }
  return optimize_goal_shift(
    nominal, straight, 1.0, MAX_CURVATURE, lo, hi, 1.0e-3, true, previous, 0.0, 0.0,
    max_curvature_rates, nullptr, frames_along([](double) { return 0.0; }, n, 1.0),
    curvature_rate_weights);
}
}  // namespace

// The curvature rate weighted by v^6 is the lateral jerk v^3 k': the ego comes back in the same
// time at any speed, with about the same lateral jerk. The QP has to be solved to its optimum for
// it, whose weights grow with v^6, next to bounds and steer rate limits that are not active
TEST(OptimizeGoalShift, ReturnsInTheSameTimeAtAnySpeedWithTheLateralJerkWeighted)
{
  constexpr double return_time_s = 4.3;
  for (const double v : {7.0, 11.0, 16.0, 20.0}) {
    const auto l = optimize_return({1.0, 0.0, 0.0, v, 3.0e-3});
    ASSERT_TRUE(l.has_value()) << v;
    const auto frames = frames_along([](double) { return 0.0; }, l->size(), 1.0);
    double max_lateral_jerk = 0.0;
    for (std::size_t i = 1; i + 2 < l->size(); ++i) {
      const double curvature_rate = offset_polyline_curvature_at(*l, frames, i + 1, 0.0) -
                                    offset_polyline_curvature_at(*l, frames, i, 0.0);
      max_lateral_jerk = std::max(max_lateral_jerk, std::abs(v * v * v * curvature_rate));
    }
    EXPECT_LT(max_lateral_jerk, 0.6) << v;
    EXPECT_GT(max_lateral_jerk, 0.4) << v;
    EXPECT_NEAR((*l)[static_cast<std::size_t>(std::lround(v * return_time_s))], 0.0, 0.1) << v;
  }
}

// The first linearization point has no step in it: on a step the curvature rows exclude each other
TEST(OptimizeGoalShift, SolvesWithTheEgoOrTheEndOffThePreviousOutput)
{
  // The ego beside the centerline the previous output follows, one lane beside it, on the previous
  // output one lane beside it, the same without its first sample, and with the end of the previous
  // output read behind a turn
  for (const auto & ego :
       {EgoBesideTheCenterline{1.5}, EgoBesideTheCenterline{3.5},
        EgoBesideTheCenterline{3.5, 3.5, 3.5},
        EgoBesideTheCenterline{3.5, 3.5, 3.5, 6.0, 0.0, true},
        EgoBesideTheCenterline{0.0, 0.0, -25.0}}) {
    const auto l = optimize_return(ego);
    ASSERT_TRUE(l.has_value()) << ego.offset_m << " " << ego.previous_end_offset_m;
    EXPECT_NEAR((*l)[60], 0.0, 0.05) << ego.offset_m << " " << ego.previous_end_offset_m;
    EXPECT_LT(
      max_polyline_curvature_of(*l, frames_along([](double) { return 0.0; }, l->size(), 1.0)),
      MAX_CURVATURE + 1.0e-3)
      << ego.offset_m << " " << ego.previous_end_offset_m;
  }
}

}  // namespace autoware::safety_planner
