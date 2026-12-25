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

#include "reference_path_smoother.hpp"

#include "csc_matrix.hpp"
#include "frenet_utils.hpp"

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <autoware/osqp_interface/osqp_interface.hpp>
#include <autoware/trajectory/utils/pretty_build.hpp>
#include <autoware_utils_geometry/geometry.hpp>
#include <autoware_utils_math/normalization.hpp>

#include <lanelet2_core/geometry/Lanelet.h>
#include <lanelet2_core/geometry/Polygon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace autoware::safety_planner
{

std::pair<double, double> lateral_room(
  const geometry_msgs::msg::Point & position, const lanelet::ConstLanelets & lanelets,
  const double vehicle_half_width_m)
{
  //! [m] clearance kept between the footprint and the lane bound
  constexpr double LANE_MARGIN_M = 0.3;

  const lanelet::BasicPoint2d p{position.x, position.y};
  const lanelet::ConstLanelet * nearest = nullptr;
  double nearest_dist = std::numeric_limits<double>::max();
  for (const auto & lanelet : lanelets) {
    const double dist = lanelet::geometry::distance2d(lanelet.polygon2d(), p);
    if (dist < nearest_dist) {
      nearest_dist = dist;
      nearest = &lanelet;
    }
  }
  if (!nearest || nearest_dist > 0.0) {
    return {0.0, 0.0};
  }
  const double left = lanelet::geometry::distance2d(nearest->leftBound2d(), p);
  const double right = lanelet::geometry::distance2d(nearest->rightBound2d(), p);
  return {
    std::max(0.0, right - vehicle_half_width_m - LANE_MARGIN_M),
    std::max(0.0, left - vehicle_half_width_m - LANE_MARGIN_M)};
}

NormalOffsetQp build_normal_offset_qp(
  const std::vector<double> & xs, const std::vector<double> & ys, const std::vector<double> & yaws,
  const double deviation_weight)
{
  using SparseMatrix = Eigen::SparseMatrix<double>;
  const auto n = static_cast<Eigen::Index>(xs.size());
  const Eigen::Map<const Eigen::VectorXd> x(xs.data(), n);
  const Eigen::Map<const Eigen::VectorXd> y(ys.data(), n);
  const Eigen::Map<const Eigen::VectorXd> yaw(yaws.data(), n);
  const Eigen::VectorXd normal_x = -yaw.array().sin();
  const Eigen::VectorXd normal_y = yaw.array().cos();

  std::vector<Eigen::Triplet<double>> d2_entries;
  d2_entries.reserve(static_cast<std::size_t>(3 * n));
  for (Eigen::Index i = 0; i + 2 < n; ++i) {
    d2_entries.emplace_back(i, i, 1.0);
    d2_entries.emplace_back(i, i + 1, -2.0);
    d2_entries.emplace_back(i, i + 2, 1.0);
  }
  SparseMatrix d2(n - 2, n);
  d2.setFromTriplets(d2_entries.begin(), d2_entries.end());
  SparseMatrix identity(n, n);
  identity.setIdentity();

  // D2 N split into the rows on x and the rows on y
  const SparseMatrix dn_x = d2 * normal_x.asDiagonal();
  const SparseMatrix dn_y = d2 * normal_y.asDiagonal();
  const SparseMatrix p =
    2.0 * (SparseMatrix(dn_x.transpose() * dn_x) + SparseMatrix(dn_y.transpose() * dn_y) +
           deviation_weight * identity);
  const SparseMatrix p_upper = p.triangularView<Eigen::Upper>();
  const Eigen::VectorXd q = 2.0 * (dn_x.transpose() * (d2 * x) + dn_y.transpose() * (d2 * y));

  return {to_csc(p_upper), std::vector<double>(q.data(), q.data() + n), to_csc(identity)};
}

std::optional<PathPointTrajectory> smooth_reference_path(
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

  // The variables are the normal offsets of the points; as in the EB nothing moves longitudinally
  std::vector<double> xs(n);
  std::vector<double> ys(n);
  std::vector<double> yaws(n);
  for (std::size_t i = 0; i < n; ++i) {
    xs[i] = points[i].point.pose.position.x;
    ys[i] = points[i].point.pose.position.y;
    yaws[i] = path.azimuth(ss[i]);
  }
  auto qp = build_normal_offset_qp(xs, ys, yaws, LAT_ERROR_WEIGHT);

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
  osqp_interface::OSQPInterface solver(OSQP_EPS_ABS, true);
  solver.initializeProblem(std::move(qp.p_upper), std::move(qp.a), qp.q, lower, upper);
  const auto result = solver.optimize();
  if (result.solution_status != OSQP_SOLVED || result.primal_solution.size() != n) {
    return std::nullopt;
  }
  for (const double value : result.primal_solution) {
    if (!std::isfinite(value)) {
      return std::nullopt;
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    auto & pos = points[i].point.pose.position;
    pos.x -= std::sin(yaws[i]) * result.primal_solution[i];
    pos.y += std::cos(yaws[i]) * result.primal_solution[i];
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

namespace
{
//! The curvature of the circle through samples i - 1, i, i + 1 and its derivative by the offset of
//! each of them
struct PolylineCurvature
{
  double value;
  std::array<double, 3> gradient;
};

//! nullopt when two of the three samples are closer than min_spacing: the circle through them is
//! then undetermined, and a zero row would drop the curvature bound unnoticed
std::optional<PolylineCurvature> polyline_curvature(
  const std::vector<double> & lateral_offsets, const std::vector<Pose2d> & reference_poses,
  const std::size_t i, const double min_spacing)
{
  using Vector = std::array<double, 2>;
  const auto cross = [](const Vector & a, const Vector & b) { return a[0] * b[1] - a[1] * b[0]; };
  const auto dot = [](const Vector & a, const Vector & b) { return a[0] * b[0] + a[1] * b[1]; };
  std::array<Vector, 3> q{};
  std::array<Vector, 3> normal{};
  for (std::size_t j = 0; j < 3; ++j) {
    const auto & reference = reference_poses[i - 1 + j];
    const double l = lateral_offsets[i - 1 + j];
    normal[j] = {-std::sin(reference.yaw), std::cos(reference.yaw)};
    q[j] = {reference.position.x() + l * normal[j][0], reference.position.y() + l * normal[j][1]};
  }
  const Vector u{q[1][0] - q[0][0], q[1][1] - q[0][1]};
  const Vector v{q[2][0] - q[1][0], q[2][1] - q[1][1]};
  const Vector w{q[2][0] - q[0][0], q[2][1] - q[0][1]};
  const double a = std::hypot(u[0], u[1]);
  const double b = std::hypot(v[0], v[1]);
  const double d = std::hypot(w[0], w[1]);
  const double shortest = std::min({a, b, d});
  if (!(shortest >= min_spacing) || shortest <= 0.0) {
    return std::nullopt;
  }
  // kappa = 2 (u x w) / (|u| |v| |w|); q_j moves along its normal with l_j
  const double product = a * b * d;
  const double value = 2.0 * cross(u, w) / product;
  const std::array<double, 3> d_cross{
    cross(v, normal[0]), cross(normal[1], w), cross(u, normal[2])};
  const std::array<double, 3> d_a{-dot(u, normal[0]) / a, dot(u, normal[1]) / a, 0.0};
  const std::array<double, 3> d_b{0.0, -dot(v, normal[1]) / b, dot(v, normal[2]) / b};
  const std::array<double, 3> d_d{-dot(w, normal[0]) / d, 0.0, dot(w, normal[2]) / d};
  PolylineCurvature result{value, {}};
  for (std::size_t j = 0; j < 3; ++j) {
    result.gradient[j] =
      2.0 * d_cross[j] / product - value * (d_a[j] / a + d_b[j] / b + d_d[j] / d);
  }
  return result;
}

Pose2d pose_on_arc(
  const double x, const double y, const double yaw, const double curvature, const double arc_length)
{
  constexpr double STRAIGHT_CURVATURE = 1.0e-6;
  const double end_yaw = yaw + curvature * arc_length;
  if (std::abs(curvature) < STRAIGHT_CURVATURE) {
    return Pose2d{Point2d{x + arc_length * std::cos(yaw), y + arc_length * std::sin(yaw)}, end_yaw};
  }
  return Pose2d{
    Point2d{
      x + (std::sin(end_yaw) - std::sin(yaw)) / curvature,
      y - (std::cos(end_yaw) - std::cos(yaw)) / curvature},
    end_yaw};
}
}  // namespace

double offset_polyline_curvature_at(
  const std::vector<double> & lateral_offsets, const std::vector<Pose2d> & reference_poses,
  const std::size_t i, const double min_spacing)
{
  std::array<geometry_msgs::msg::Point, 3> q;
  for (std::size_t j = 0; j < 3; ++j) {
    const auto & reference = reference_poses[i - 1 + j];
    const double l = lateral_offsets[i - 1 + j];
    q[j].x = reference.position.x() - l * std::sin(reference.yaw);
    q[j].y = reference.position.y() + l * std::cos(reference.yaw);
  }
  const double shortest = std::min(
    {autoware_utils_geometry::calc_distance2d(q[0], q[1]),
     autoware_utils_geometry::calc_distance2d(q[1], q[2]),
     autoware_utils_geometry::calc_distance2d(q[0], q[2])});
  if (!(shortest >= min_spacing) || shortest <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return autoware_utils_geometry::calc_curvature(q[0], q[1], q[2]);
}

std::optional<double> arc_offset_on_normal(
  const double x, const double y, const double yaw, const double curvature,
  const Pose2d & reference_pose, const double max_arc_length)
{
  constexpr double STRAIGHT_CURVATURE = 1.0e-6;
  const double tangent_x = std::cos(reference_pose.yaw);
  const double tangent_y = std::sin(reference_pose.yaw);
  const double reference_x = reference_pose.position.x();
  const double reference_y = reference_pose.position.y();
  // With t the tangent at reference_pose r, h = (cos yaw, sin yaw), m its left normal and
  // theta = curvature * u, the arc from p0 = (x, y) is
  //   p(u) = p0 + (sin(theta) h + (1 - cos(theta)) m) / curvature
  // and crosses the normal at r where t . (p(u) - r) = 0, i.e. with a = t . h, b = t . m,
  // c = t . (p0 - r) (a^2 + b^2 = 1):
  //   a sin(theta) - b cos(theta) = -(b + curvature c)
  //   <=> sin(theta - phi) = d,  phi = atan2(b, a),  d = -(b + curvature c)
  // so theta = phi + asin(d) or phi + pi - asin(d), wrapped into [0, 2 pi) with the sign of the
  // curvature; none when |d| > 1. On a straight line (curvature -> 0): c + a u = 0
  const double a = tangent_x * std::cos(yaw) + tangent_y * std::sin(yaw);
  const double b = -tangent_x * std::sin(yaw) + tangent_y * std::cos(yaw);
  const double c = tangent_x * (x - reference_x) + tangent_y * (y - reference_y);

  std::optional<double> arc_length;
  const auto take = [&](const double u) {
    if (u >= 0.0 && u <= max_arc_length && (!arc_length || u < *arc_length)) {
      arc_length = u;
    }
  };
  if (std::abs(curvature) < STRAIGHT_CURVATURE) {
    take(-c / a);
  } else {
    const double d = -(b + curvature * c);
    if (std::abs(d) > 1.0) {
      return std::nullopt;
    }
    const double phi = std::atan2(b, a);
    const double alpha = std::asin(d);
    const double sign = curvature > 0.0 ? 1.0 : -1.0;
    for (const double theta : {phi + alpha, phi + M_PI - alpha}) {
      take(sign * autoware_utils_math::normalize_radian(sign * theta, 0.0) / curvature);
    }
  }
  if (!arc_length) {
    return std::nullopt;
  }
  const auto p = pose_on_arc(x, y, yaw, curvature, *arc_length).position;
  return -tangent_y * (p.x() - reference_x) + tangent_x * (p.y() - reference_y);
}

std::optional<std::vector<double>> optimize_goal_shift(
  const std::vector<double> & nominal, const std::vector<double> & centerline_curvature,
  const double ds, const double max_curvature, const std::vector<double> & lower_bound,
  const std::vector<double> & upper_bound, const double deviation_weight, const bool hold_end,
  const std::vector<double> & previous, const double previous_weight,
  const std::optional<double> start_curvature, const std::vector<double> & max_curvature_rates,
  LateralOptimizationDiagnostics * diagnostics, const std::vector<Pose2d> & reference_poses,
  const std::vector<double> & curvature_rate_weights)
{
  LateralOptimizationDiagnostics unused;
  LateralOptimizationDiagnostics & report = diagnostics ? *diagnostics : unused;
  report = LateralOptimizationDiagnostics{};
  const auto fail =
    [&](const LateralOptimizationStatus status) -> std::optional<std::vector<double>> {
    report.status = status;
    return std::nullopt;
  };

  //! The curvature of the offset path is nonlinear in l through 1 - k_ref l and l'; both are
  //! frozen at the profile of the previous pass and the QP re-run. k_ref * l reaches ~1 on the
  //! tight lanelets this is for, so linearizing those terms away is not enough
  constexpr int NUM_PASSES = 3;
  constexpr double CONVERGED_M = 1.0e-3;
  constexpr double OSQP_EPS_ABS = 1.0e-4;
  constexpr double OSQP_EPS_REL = 1.0e-3;

  //! 1 - k l of the samples from the third on is kept at least this: the normals of the centerline
  //! meet at its center of curvature, where the samples would close up and fold over
  constexpr double MARGIN_RATIO_TO_CURVATURE_CENTER = 0.2;
  //! [ds] three samples closer than this give no curvature
  constexpr double MIN_SAMPLE_SPACING = 0.1;

  const auto n = nominal.size();
  if (n < 4) {
    return fail(
      LateralOptimizationStatus::TOO_SHORT);  // the end conditions leave nothing to optimize
  }
  const bool use_curvature_in_map = !reference_poses.empty();
  if (
    (use_curvature_in_map && reference_poses.size() != n) ||
    (!previous.empty() && previous.size() != n) ||
    (!max_curvature_rates.empty() && max_curvature_rates.size() != n) ||
    (!curvature_rate_weights.empty() &&
     (!use_curvature_in_map || curvature_rate_weights.size() != n))) {
    return fail(LateralOptimizationStatus::INVALID_INPUT);
  }
  const int ni = static_cast<int>(n);
  // Each weighted curvature rate z_i = sqrt(weight_i) (k_{i+1} - k_i) / ds is a variable behind the
  // offsets. Multiplied out into P the weights (v^6 for a lateral jerk) are the largest numbers
  // there, and OSQP, whose tolerance is relative to those, stops far from the optimum
  const int num_weighted_rates = curvature_rate_weights.empty() ? 0 : ni - 3;
  const int num_variables = ni + num_weighted_rates;

  Eigen::MatrixXd d2 = Eigen::MatrixXd::Zero(ni - 2, ni);
  for (int i = 0; i + 2 < ni; ++i) {
    d2(i, i) = 1.0;
    d2(i, i + 1) = -2.0;
    d2(i, i + 2) = 1.0;
  }
  // deviation_weight also keeps P positive definite; the second difference alone is singular on
  // constants and ramps
  Eigen::MatrixXd p_matrix = 2.0 * Eigen::MatrixXd::Identity(num_variables, num_variables);
  p_matrix.topLeftCorner(ni, ni) =
    2.0 * (d2.transpose() * d2 + deviation_weight * Eigen::MatrixXd::Identity(ni, ni));
  std::vector<double> q_vector(static_cast<std::size_t>(num_variables), 0.0);
  for (std::size_t i = 0; i < previous.size(); ++i) {
    if (std::isfinite(previous[i])) {
      p_matrix(static_cast<int>(i), static_cast<int>(i)) += 2.0 * previous_weight;
      q_vector[i] = -2.0 * previous_weight * previous[i];
    }
  }

  // Rows: the value and the slope at each end, the offset of every point, the curvature of every
  // interior point, then the change of the curvature between consecutive interior points when it
  // is limited, and the z_i. The second difference at the ends is left free on purpose: pinning it
  // at the start of the ramp takes away the freedom the tight lanelets need
  constexpr int NUM_END_CONDITIONS = 4;
  const bool limit_rate = !max_curvature_rates.empty();
  const int curvature_row = NUM_END_CONDITIONS + ni;
  const int rate_row = curvature_row + ni - 2;
  const int weighted_rate_row = rate_row + (limit_rate ? ni - 3 : 0);
  const int num_rows = weighted_rate_row + num_weighted_rates;
  Eigen::MatrixXd a_matrix = Eigen::MatrixXd::Zero(num_rows, num_variables);
  a_matrix(0, 0) = 1.0;
  a_matrix(1, 0) = -1.0;
  a_matrix(1, 1) = 1.0;
  a_matrix(2, ni - 1) = 1.0;
  a_matrix(3, ni - 2) = -1.0;
  a_matrix(3, ni - 1) = 1.0;
  a_matrix.block(NUM_END_CONDITIONS, 0, ni, ni) = Eigen::MatrixXd::Identity(ni, ni);
  std::vector<double> lower(static_cast<std::size_t>(num_rows));
  std::vector<double> upper(static_cast<std::size_t>(num_rows));
  const std::array<double, NUM_END_CONDITIONS> end_conditions{
    nominal.front(), nominal[1] - nominal.front(), nominal.back(), nominal.back() - nominal[n - 2]};
  for (std::size_t row = 0; row < NUM_END_CONDITIONS; ++row) {
    const bool free = !hold_end && row >= 2;
    lower[row] = free ? -std::numeric_limits<double>::infinity() : end_conditions[row];
    upper[row] = free ? std::numeric_limits<double>::infinity() : end_conditions[row];
  }
  for (std::size_t i = 0; i < n; ++i) {
    lower[NUM_END_CONDITIONS + i] = lower_bound[i];
    upper[NUM_END_CONDITIONS + i] = upper_bound[i];
    // The first two samples are pinned to the ego and left as they are
    if (use_curvature_in_map && i >= 2) {
      const double k_ref = centerline_curvature[i];
      if (k_ref > 0.0) {
        upper[NUM_END_CONDITIONS + i] =
          std::min(upper[NUM_END_CONDITIONS + i], (1.0 - MARGIN_RATIO_TO_CURVATURE_CENTER) / k_ref);
      } else if (k_ref < 0.0) {
        lower[NUM_END_CONDITIONS + i] =
          std::max(lower[NUM_END_CONDITIONS + i], (1.0 - MARGIN_RATIO_TO_CURVATURE_CENTER) / k_ref);
      }
    }
  }

  osqp_interface::OSQPInterface solver(OSQP_EPS_ABS, true);
  // The default 1e-4 takes thousands of iterations when the curvature rate is tight (the steer
  // rate at speed), past the iteration limit; 1e-3 is well under a millimeter on the offsets
  solver.updateEpsRel(OSQP_EPS_REL);
  if (num_weighted_rates > 0) {
    // OSQP's scaling evens out the rows of the z_i, which grow with v^3, at the cost of the
    // offsets: ten times the iterations, past their limit at speed
    solver.updateScaling(0);
  }
  std::vector<double> profile = nominal;
  // The previous output is the linearization point, a missing sample held at the one before it (in
  // front at the first there is, 0 without any): the nominal falls off the ego to the centerline in
  // one step, and the curvature rows linearized on a step are infeasible. The last two samples can
  // lie on another leg of it, past its end
  const auto end = previous.empty() ? previous.end() : previous.end() - 2;
  const auto first =
    std::find_if(previous.begin(), end, [](const double l) { return std::isfinite(l); });
  double held = first == end ? 0.0 : *first;
  for (std::size_t i = 0; i < previous.size(); ++i) {
    if (i + 2 < n && std::isfinite(previous[i])) {
      held = previous[i];
    }
    profile[i] = held;
  }
  std::vector<double> dual;
  for (int pass = 0; pass < NUM_PASSES; ++pass) {
    // The exact curvature of the offset path, with a = 1 - k_ref l and l' from the previous pass:
    // (a^2 k_ref + a l'' + 2 k_ref l'^2) / (a^2 + l'^2)^(3/2). Only l'' is a variable, so the row
    // carries the a and the rest goes into the bounds. The start curvature is held at the second
    // sample, the first one with a second difference
    std::vector<double> coefficient(n, 0.0);  // curvature_i = coefficient_i * l''_i + offset_i
    std::vector<double> offset(n, 0.0);
    // With the reference poses, the curvature of the circle through the three samples, linearized
    // at the previous pass in all three offsets: curvature_i = gradient_i . (l_{i-1}, l_i, l_{i+1})
    // + offset_i
    std::vector<std::array<double, 3>> gradient(n, {0.0, 0.0, 0.0});
    for (int i = 1; use_curvature_in_map && i + 1 < ni; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const auto curvature =
        polyline_curvature(profile, reference_poses, idx, MIN_SAMPLE_SPACING * ds);
      if (!curvature) {
        return fail(LateralOptimizationStatus::DEGENERATE_SAMPLES);
      }
      gradient[idx] = curvature->gradient;
      offset[idx] = curvature->value;
      const int row = curvature_row + i - 1;
      for (int j = 0; j < 3; ++j) {
        const auto jdx = static_cast<std::size_t>(j);
        offset[idx] -= gradient[idx][jdx] * profile[idx - 1 + jdx];
        a_matrix(row, i - 1 + j) = gradient[idx][jdx];
      }
      const double limit = i == 1 && start_curvature
                             ? std::clamp(*start_curvature, -max_curvature, max_curvature)
                             : max_curvature;
      lower[static_cast<std::size_t>(row)] =
        (i == 1 && start_curvature ? limit : -limit) - offset[idx];
      upper[static_cast<std::size_t>(row)] = limit - offset[idx];
    }
    for (int i = 1; use_curvature_in_map && limit_rate && i + 2 < ni; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const int row = rate_row + i - 1;
      a_matrix(row, i - 1) = -gradient[idx][0];
      a_matrix(row, i) = gradient[idx + 1][0] - gradient[idx][1];
      a_matrix(row, i + 1) = gradient[idx + 1][1] - gradient[idx][2];
      a_matrix(row, i + 2) = gradient[idx + 1][2];
      const double constant = offset[idx + 1] - offset[idx];
      lower[static_cast<std::size_t>(row)] = -max_curvature_rates[idx] * ds - constant;
      upper[static_cast<std::size_t>(row)] = max_curvature_rates[idx] * ds - constant;
    }
    for (int i = 1; i <= num_weighted_rates; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const int row = weighted_rate_row + i - 1;
      const double scale = std::sqrt(curvature_rate_weights[idx]) / ds;
      a_matrix(row, i - 1) = -scale * gradient[idx][0];
      a_matrix(row, i) = scale * (gradient[idx + 1][0] - gradient[idx][1]);
      a_matrix(row, i + 1) = scale * (gradient[idx + 1][1] - gradient[idx][2]);
      a_matrix(row, i + 2) = scale * gradient[idx + 1][2];
      a_matrix(row, ni + i - 1) = -1.0;
      lower[static_cast<std::size_t>(row)] = -scale * (offset[idx + 1] - offset[idx]);
      upper[static_cast<std::size_t>(row)] = lower[static_cast<std::size_t>(row)];
    }
    for (int i = 1; !use_curvature_in_map && i + 1 < ni; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const double k_ref = centerline_curvature[idx];
      const double a = 1.0 - k_ref * profile[idx];
      const double dl = (profile[idx + 1] - profile[idx - 1]) / (2.0 * ds);
      const double denominator = std::pow(a * a + dl * dl, 1.5);
      const double constant = a * a * k_ref + 2.0 * k_ref * dl * dl;
      coefficient[idx] = a / (denominator * ds * ds);
      offset[idx] = constant / denominator;
      const int row = curvature_row + i - 1;
      a_matrix(row, i - 1) = a / (ds * ds);
      a_matrix(row, i) = -2.0 * a / (ds * ds);
      a_matrix(row, i + 1) = a / (ds * ds);
      const double limit = i == 1 && start_curvature
                             ? std::clamp(*start_curvature, -max_curvature, max_curvature)
                             : max_curvature;
      lower[static_cast<std::size_t>(row)] =
        (i == 1 && start_curvature ? limit : -limit) * denominator - constant;
      upper[static_cast<std::size_t>(row)] = limit * denominator - constant;
    }
    for (int i = 1; !use_curvature_in_map && limit_rate && i + 2 < ni; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const int row = rate_row + i - 1;
      a_matrix(row, i - 1) = -coefficient[idx];
      a_matrix(row, i) = coefficient[idx + 1] + 2.0 * coefficient[idx];
      a_matrix(row, i + 1) = -2.0 * coefficient[idx + 1] - coefficient[idx];
      a_matrix(row, i + 2) = coefficient[idx + 1];
      const double constant = offset[idx + 1] - offset[idx];
      lower[static_cast<std::size_t>(row)] = -max_curvature_rates[idx] * ds - constant;
      upper[static_cast<std::size_t>(row)] = max_curvature_rates[idx] * ds - constant;
    }

    for (std::size_t row = 0; row < lower.size(); ++row) {
      // OSQP takes 1e30 as "no bound". With inf its test for an infeasible problem multiplies
      // inf * 0, never holds, and the problem runs to the iteration limit
      lower[row] = std::max(lower[row], -osqp_interface::INF);
      upper[row] = std::min(upper[row], osqp_interface::INF);
      if (!(lower[row] <= upper[row])) {
        return fail(LateralOptimizationStatus::BOUNDS_INVERTED);
      }
    }

    // Started from the previous pass, not cold: the passes differ by the linearization only, and
    // from zero each takes thousands of iterations at a corner beyond the steering at speed
    solver.initializeProblem(p_matrix, a_matrix, q_vector, lower, upper);
    if (pass > 0) {
      solver.setWarmStart(profile, dual);
    }
    const auto result = solver.optimize();
    report.osqp_status = static_cast<std::int32_t>(result.solution_status);
    if (
      result.solution_status != OSQP_SOLVED ||
      static_cast<int>(result.primal_solution.size()) != num_variables) {
      return fail(LateralOptimizationStatus::OSQP_FAILED);
    }
    double change = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (!std::isfinite(result.primal_solution[i])) {
        return fail(LateralOptimizationStatus::NON_FINITE);
      }
      change = std::max(change, std::abs(result.primal_solution[i] - profile[i]));
    }
    profile = result.primal_solution;
    dual = result.lagrange_multipliers;
    if (change < CONVERGED_M) {
      break;
    }
  }
  profile.resize(n);  // without the z_i
  return profile;
}

std::vector<PathPointWithLaneId> shift_path_points(
  const PathPointTrajectory & path, const std::vector<double> & arc_lengths,
  const std::vector<double> & offsets)
{
  std::vector<PathPointWithLaneId> points;
  for (std::size_t i = 0; i < arc_lengths.size(); ++i) {
    const auto shifted = to_world_pose(path, arc_lengths[i], offsets[i]);
    auto point = path.compute(arc_lengths[i]);
    point.point.pose.position.x = shifted.position.x();
    point.point.pose.position.y = shifted.position.y();
    points.push_back(point);
  }
  // The headings have to describe the shifted positions, not the centerline they came from
  for (std::size_t i = 1; i < points.size(); ++i) {
    const auto & p0 = points[i - 1].point.pose.position;
    const auto & p1 = points[i + 1 < points.size() ? i + 1 : i].point.pose.position;
    points[i].point.pose.orientation =
      autoware_utils_geometry::create_quaternion_from_yaw(std::atan2(p1.y - p0.y, p1.x - p0.x));
  }
  return points;
}

std::vector<PathPointWithLaneId> points_on_arc(
  const PathPointWithLaneId & start, const double curvature, const double interval,
  const std::size_t count)
{
  const auto & position = start.point.pose.position;
  const double yaw = autoware_utils_geometry::get_rpy(start.point.pose).z;
  std::vector<PathPointWithLaneId> points;
  points.reserve(count);
  for (std::size_t k = 1; k <= count; ++k) {
    const auto pose =
      pose_on_arc(position.x, position.y, yaw, curvature, static_cast<double>(k) * interval);
    auto point = start;
    point.point.pose.position.x = pose.position.x();
    point.point.pose.position.y = pose.position.y();
    point.point.pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(pose.yaw);
    points.push_back(point);
  }
  if (interval < 0.0) {
    std::reverse(points.begin(), points.end());
  }
  return points;
}

}  // namespace autoware::safety_planner
