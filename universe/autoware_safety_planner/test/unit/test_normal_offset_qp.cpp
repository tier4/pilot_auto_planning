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

#include <Eigen/Core>
#include <autoware/osqp_interface/csc_matrix_conv.hpp>
#include <autoware/osqp_interface/osqp_interface.hpp>
#include <autoware/trajectory/utils/pretty_build.hpp>
#include <autoware_utils_geometry/geometry.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/primitives/Lanelet.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace autoware::safety_planner
{

namespace
{
constexpr double DEVIATION_WEIGHT = 0.001;

struct Samples
{
  std::vector<double> xs;
  std::vector<double> ys;
  std::vector<double> yaws;
};

//! 216 points 1 m apart along a winding road from (x0, y0), with a 0.8 m step in the middle
Samples make_samples(const double x0, const double y0)
{
  constexpr int NUM_POINTS = 216;
  Samples samples;
  double x = x0;
  double y = y0;
  for (int i = 0; i < NUM_POINTS; ++i) {
    const double yaw = 0.4 * std::sin(i / 25.0) + 0.002 * i;
    samples.xs.push_back(x);
    samples.ys.push_back(y + (i < NUM_POINTS / 2 ? 0.0 : 0.8));
    samples.yaws.push_back(yaw);
    x += std::cos(yaw);
    y += std::sin(yaw);
  }
  return samples;
}

//! At the origin and at map coordinates, where the second differences cancel
const std::array<std::pair<double, double>, 2> ORIGINS{{{0.0, 0.0}, {65000.0, 42000.0}}};

//! P and q of smooth_reference_path as the dense products of D2 and N
std::pair<Eigen::MatrixXd, std::vector<double>> dense_qp(const Samples & samples)
{
  const int n = static_cast<int>(samples.xs.size());
  Eigen::MatrixXd d2 = Eigen::MatrixXd::Zero(2 * (n - 2), 2 * n);
  for (int i = 0; i + 2 < n; ++i) {
    for (const int dim : {0, 1}) {
      d2(i + dim * (n - 2), i + dim * n) = 1.0;
      d2(i + dim * (n - 2), i + 1 + dim * n) = -2.0;
      d2(i + dim * (n - 2), i + 2 + dim * n) = 1.0;
    }
  }
  Eigen::VectorXd p_ref(2 * n);
  Eigen::MatrixXd n_matrix = Eigen::MatrixXd::Zero(2 * n, n);
  for (int i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    p_ref(i) = samples.xs[k];
    p_ref(n + i) = samples.ys[k];
    n_matrix(i, i) = -std::sin(samples.yaws[k]);
    n_matrix(n + i, i) = std::cos(samples.yaws[k]);
  }
  const Eigen::MatrixXd dn = d2 * n_matrix;
  const Eigen::MatrixXd p_matrix =
    2.0 * (dn.transpose() * dn + DEVIATION_WEIGHT * Eigen::MatrixXd::Identity(n, n));
  const Eigen::VectorXd q = 2.0 * dn.transpose() * (d2 * p_ref);
  return {p_matrix, std::vector<double>(q.data(), q.data() + n)};
}

std::vector<double> solve(
  osqp_interface::CSC_Matrix p_upper, osqp_interface::CSC_Matrix a, const std::vector<double> & q,
  const std::vector<double> & lower, const std::vector<double> & upper)
{
  osqp_interface::OSQPInterface solver(1.0e-6, true);
  solver.initializeProblem(std::move(p_upper), std::move(a), q, lower, upper);
  const auto result = solver.optimize();
  EXPECT_EQ(result.solution_status, OSQP_SOLVED);
  return result.primal_solution;
}

//! smooth_reference_path as it was built from the dense products of D2 and N
std::optional<PathPointTrajectory> smooth_reference_path_dense(
  const PathPointTrajectory & path, const lanelet::ConstLanelets & lanelets,
  const double vehicle_half_width_m, const double clearance_m)
{
  //! [m] resampling interval, 1 m as in the EB; an uneven spacing makes the QP unstable
  constexpr double RESAMPLE_INTERVAL_M = 1.0;
  //! weight on the deviation from the original position (lat_error_weight of the EB); against a
  //! smoothing term of 1 it acts as a regularizer
  constexpr double LAT_ERROR_WEIGHT = 0.001;
  //! number of trailing points held fixed, to keep the position and heading of the goal
  constexpr std::size_t NUM_FIXED_TAIL = 2;
  constexpr double OSQP_EPS_ABS = 1.0e-6;

  // Resample every 1 m, with the last sample pinned to the end of the path, i.e. the goal
  std::vector<double> ss;
  for (double s = 0.0; s < path.length() - 0.5 * RESAMPLE_INTERVAL_M; s += RESAMPLE_INTERVAL_M) {
    ss.push_back(s);
  }
  ss.push_back(path.length());
  const auto n = ss.size();
  if (n < 5) {
    return std::nullopt;  // too short for a second difference
  }
  auto points = path.restore();  // used as the carrier of the type and the lane_ids only
  points.clear();
  points.reserve(n);
  for (const double s : ss) {
    points.push_back(path.compute(s));
  }

  // The variables are the normal offsets lambda_i of the points; as in the EB nothing moves
  // longitudinally. With p = p_ref + N lambda the objective |D2 p|^2 + w|lambda|^2 becomes
  // 0.5 lambda' P lambda + q' lambda, P = 2(N'D2'D2 N + w I), q = 2 N'D2'D2 p_ref
  const int ni = static_cast<int>(n);
  Eigen::MatrixXd d2 = Eigen::MatrixXd::Zero(2 * (ni - 2), 2 * ni);
  for (int i = 0; i + 2 < ni; ++i) {
    for (const int dim : {0, 1}) {
      d2(i + dim * (ni - 2), i + dim * ni) = 1.0;
      d2(i + dim * (ni - 2), i + 1 + dim * ni) = -2.0;
      d2(i + dim * (ni - 2), i + 2 + dim * ni) = 1.0;
    }
  }
  Eigen::VectorXd p_ref(2 * ni);
  Eigen::MatrixXd n_matrix = Eigen::MatrixXd::Zero(2 * ni, ni);
  for (int i = 0; i < ni; ++i) {
    const auto & pos = points[static_cast<std::size_t>(i)].point.pose.position;
    const double yaw = path.azimuth(ss[static_cast<std::size_t>(i)]);
    p_ref(i) = pos.x;
    p_ref(ni + i) = pos.y;
    n_matrix(i, i) = -std::sin(yaw);
    n_matrix(ni + i, i) = std::cos(yaw);
  }
  const Eigen::MatrixXd dn = d2 * n_matrix;
  const Eigen::MatrixXd p_matrix =
    2.0 * (dn.transpose() * dn + LAT_ERROR_WEIGHT * Eigen::MatrixXd::Identity(ni, ni));
  const Eigen::VectorXd q_eigen = 2.0 * dn.transpose() * (d2 * p_ref);
  const std::vector<double> q_vector(q_eigen.data(), q_eigen.data() + ni);

  std::vector<double> lower(n);
  std::vector<double> upper(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (i + NUM_FIXED_TAIL >= n) {
      lower[i] = 0.0;
      upper[i] = 0.0;
      continue;
    }
    const auto [room_right, room_left] =
      lateral_room(points[i].point.pose.position, lanelets, vehicle_half_width_m);
    lower[i] = -std::min(clearance_m, room_right);
    upper[i] = std::min(clearance_m, room_left);
  }
  const Eigen::MatrixXd a_matrix = Eigen::MatrixXd::Identity(ni, ni);

  osqp_interface::OSQPInterface solver(OSQP_EPS_ABS, true);
  const auto result = solver.optimize(p_matrix, a_matrix, q_vector, lower, upper);
  if (
    result.solution_status != OSQP_SOLVED ||
    static_cast<int>(result.primal_solution.size()) != ni) {
    return std::nullopt;
  }
  for (const double value : result.primal_solution) {
    if (!std::isfinite(value)) {
      return std::nullopt;
    }
  }

  for (int i = 0; i < ni; ++i) {
    auto & pos = points[static_cast<std::size_t>(i)].point.pose.position;
    pos.x += n_matrix(i, i) * result.primal_solution[static_cast<std::size_t>(i)];
    pos.y += n_matrix(ni + i, i) * result.primal_solution[static_cast<std::size_t>(i)];
  }
  // Recompute the headings from the neighboring points, so that the orientation returned by
  // compute() does not describe the positions from before the smoothing
  for (std::size_t i = 0; i < n; ++i) {
    const auto & p0 = points[i == 0 ? i : i - 1].point.pose.position;
    const auto & p1 = points[i + 1 < n ? i + 1 : i].point.pose.position;
    points[i].point.pose.orientation =
      autoware_utils_geometry::create_quaternion_from_yaw(std::atan2(p1.y - p0.y, p1.x - p0.x));
  }
  return experimental::trajectory::pretty_build(points);
}

//! A road of a 60 m radius turn then a straight, at map coordinates, 6 m wide; its centerline
//! steps 0.8 m sideways at the joint of two lanelets in the straight
struct Road
{
  PathPointTrajectory path;
  lanelet::ConstLanelets lanelets;
};

Road make_road()
{
  constexpr double X0 = 65000.0;
  constexpr double Y0 = 42000.0;
  constexpr double RADIUS_M = 60.0;
  constexpr double TURN_M = 80.0;
  constexpr double LENGTH_M = 215.0;
  constexpr double HALF_WIDTH_M = 3.0;
  const auto pose_at = [&](const double s) {
    if (s <= TURN_M) {
      const double yaw = s / RADIUS_M;
      return std::array<double, 3>{
        X0 + RADIUS_M * std::sin(yaw), Y0 + RADIUS_M * (1.0 - std::cos(yaw)), yaw};
    }
    const double yaw = TURN_M / RADIUS_M;
    return std::array<double, 3>{
      X0 + RADIUS_M * std::sin(yaw) + (s - TURN_M) * std::cos(yaw),
      Y0 + RADIUS_M * (1.0 - std::cos(yaw)) + (s - TURN_M) * std::sin(yaw), yaw};
  };
  Road road;
  lanelet::Id id = 1;
  std::vector<PathPointWithLaneId> points;
  lanelet::LineString3d left(id++);
  lanelet::LineString3d right(id++);
  for (int i = 0; i <= static_cast<int>(LENGTH_M); ++i) {
    const auto [x, y, yaw] = pose_at(i);
    const double step = i < 150 ? 0.0 : 0.8;
    auto & p = points.emplace_back();
    p.point.pose.position.x = x - std::sin(yaw) * step;
    p.point.pose.position.y = y + std::cos(yaw) * step;
    p.point.pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(yaw);
    left.push_back(
      lanelet::Point3d(id++, x - std::sin(yaw) * HALF_WIDTH_M, y + std::cos(yaw) * HALF_WIDTH_M));
    right.push_back(
      lanelet::Point3d(id++, x + std::sin(yaw) * HALF_WIDTH_M, y - std::cos(yaw) * HALF_WIDTH_M));
  }
  road.path = *PathPointTrajectory::Builder{}.build(points);
  road.lanelets = {lanelet::ConstLanelet(lanelet::Lanelet(id++, left, right))};
  return road;
}
}  // namespace

TEST(BuildNormalOffsetQp, MatchesTheDenseProducts)
{
  for (const auto & [x0, y0] : ORIGINS) {
    const auto samples = make_samples(x0, y0);
    const std::size_t n = samples.xs.size();
    const auto [dense_p, dense_q] = dense_qp(samples);
    const auto expected_p = osqp_interface::calCSCMatrixTrapezoidal(dense_p);
    const auto expected_a = osqp_interface::calCSCMatrix(Eigen::MatrixXd::Identity(n, n));
    const auto qp = build_normal_offset_qp(samples.xs, samples.ys, samples.yaws, DEVIATION_WEIGHT);

    EXPECT_EQ(qp.p_upper.m_col_idxs, expected_p.m_col_idxs) << x0;
    EXPECT_EQ(qp.p_upper.m_row_idxs, expected_p.m_row_idxs) << x0;
    ASSERT_EQ(qp.p_upper.m_vals.size(), expected_p.m_vals.size()) << x0;
    for (std::size_t i = 0; i < expected_p.m_vals.size(); ++i) {
      EXPECT_NEAR(qp.p_upper.m_vals[i], expected_p.m_vals[i], 1.0e-12) << x0 << " " << i;
    }
    ASSERT_EQ(qp.q.size(), n) << x0;
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_NEAR(qp.q[i], dense_q[i], 1.0e-9) << x0 << " " << i;
    }
    EXPECT_EQ(qp.a.m_vals, expected_a.m_vals) << x0;
    EXPECT_EQ(qp.a.m_row_idxs, expected_a.m_row_idxs) << x0;
    EXPECT_EQ(qp.a.m_col_idxs, expected_a.m_col_idxs) << x0;
  }
}

// The same QP for the solver: the offsets agree, with the room bounds active at the step
TEST(BuildNormalOffsetQp, SolvesToTheDenseSolution)
{
  for (const auto & [x0, y0] : ORIGINS) {
    const auto samples = make_samples(x0, y0);
    const std::size_t n = samples.xs.size();
    std::vector<double> lower(n, -0.3);
    std::vector<double> upper(n, 0.3);
    lower[n - 2] = lower[n - 1] = upper[n - 2] = upper[n - 1] = 0.0;
    const auto [dense_p, dense_q] = dense_qp(samples);
    auto qp = build_normal_offset_qp(samples.xs, samples.ys, samples.yaws, DEVIATION_WEIGHT);

    const auto expected = solve(
      osqp_interface::calCSCMatrixTrapezoidal(dense_p),
      osqp_interface::calCSCMatrix(Eigen::MatrixXd::Identity(n, n)), dense_q, lower, upper);
    const auto offsets = solve(std::move(qp.p_upper), std::move(qp.a), qp.q, lower, upper);
    ASSERT_EQ(offsets.size(), n) << x0;
    ASSERT_EQ(expected.size(), n) << x0;
    double max_offset = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      EXPECT_NEAR(offsets[i], expected[i], 1.0e-9) << x0 << " " << i;
      max_offset = std::max(max_offset, std::abs(offsets[i]));
    }
    EXPECT_NEAR(max_offset, 0.3, 1.0e-6) << x0;
  }
}

// The whole smoother, from the path to the smoothed trajectory, against the dense build
TEST(SmoothReferencePath, MatchesTheDenseBuild)
{
  const auto road = make_road();
  const auto smoothed = smooth_reference_path(road.path, road.lanelets, 1.2, 1.0);
  const auto expected = smooth_reference_path_dense(road.path, road.lanelets, 1.2, 1.0);
  ASSERT_TRUE(smoothed.has_value());
  ASSERT_TRUE(expected.has_value());
  const auto points = smoothed->restore();
  const auto expected_points = expected->restore();
  ASSERT_EQ(points.size(), expected_points.size());
  double max_shift = 0.0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto & p = points[i].point.pose;
    const auto & e = expected_points[i].point.pose;
    EXPECT_NEAR(p.position.x, e.position.x, 1.0e-8) << i;
    EXPECT_NEAR(p.position.y, e.position.y, 1.0e-8) << i;
    EXPECT_NEAR(
      autoware_utils_geometry::get_rpy(p).z, autoware_utils_geometry::get_rpy(e).z, 1.0e-8)
      << i;
    const auto original =
      road.path.compute(smoothed->get_underlying_bases()[i]).point.pose.position;
    max_shift =
      std::max(max_shift, std::hypot(p.position.x - original.x, p.position.y - original.y));
  }
  // The step is smoothed out, so the comparison covers points the QP moved
  EXPECT_GT(max_shift, 0.1);
}

}  // namespace autoware::safety_planner
