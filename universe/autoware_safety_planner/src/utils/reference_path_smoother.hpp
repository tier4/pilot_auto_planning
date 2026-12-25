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

#ifndef UTILS__REFERENCE_PATH_SMOOTHER_HPP_
#define UTILS__REFERENCE_PATH_SMOOTHER_HPP_

#include "../constraint.hpp"
#include "../type_alias.hpp"

#include <autoware/osqp_interface/csc_matrix_conv.hpp>

#include <lanelet2_core/primitives/Lanelet.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace autoware::safety_planner
{

//! How far a point may move to each side before the footprint reaches the bound of the lanelet it
//! lies in: {right, left}. A point outside every lanelet cannot move
std::pair<double, double> lateral_room(
  const geometry_msgs::msg::Point & position, const lanelet::ConstLanelets & lanelets,
  double vehicle_half_width_m);

//! The QP of smooth_reference_path in the normal offsets lambda of the points (xs, ys):
//! 0.5 lambda' P lambda + q' lambda with P = 2 (N'D2'D2 N + w I), q = 2 N'D2'D2 p, where D2 takes
//! the second differences of x and y and N moves point i along its normal (-sin yaw_i, cos yaw_i),
//! subject to one box row per offset
struct NormalOffsetQp
{
  osqp_interface::CSC_Matrix p_upper;  //!< upper triangle of P, nonzero only for |j - k| <= 2
  std::vector<double> q;
  osqp_interface::CSC_Matrix a;  //!< the identity
};

//! The NormalOffsetQp of at least three points
NormalOffsetQp build_normal_offset_qp(
  const std::vector<double> & xs, const std::vector<double> & ys, const std::vector<double> & yaws,
  double deviation_weight);

//! Smooths the reference_path with an elastic band QP, formulated as in the EB of
//! autoware_path_smoother: minimize the sum of squared second differences of the points resampled
//! every 1 m, each point free to move along its normal only. The travel is limited to the smaller
//! of +-clearance_m and the distance to the lane bounds minus vehicle_half_width_m and a margin.
//! The last two points (the goal position and heading) are held fixed. Returns nullopt when the
//! QP does not solve or there are too few points.
std::optional<PathPointTrajectory> smooth_reference_path(
  const PathPointTrajectory & path, const lanelet::ConstLanelets & lanelets,
  double vehicle_half_width_m, double clearance_m);

//! How optimize_goal_shift ended. The values are published as they are: new ones are appended only
enum class LateralOptimizationStatus : std::int32_t {
  SOLVED = 0,
  BOUNDS_INVERTED = 1,     //!< a lower bound above its upper bound; OSQP is not run
  OSQP_FAILED = 2,         //!< OSQP did not report solved
  NON_FINITE = 3,          //!< OSQP reported solved with a non-finite offset
  TOO_SHORT = 4,           //!< fewer samples than the end conditions take
  DEGENERATE_SAMPLES = 5,  //!< three samples closed up at the linearization point
  INVALID_INPUT = 6,       //!< an optional input not one per sample, or rate weights without poses
};

struct LateralOptimizationDiagnostics
{
  LateralOptimizationStatus status{LateralOptimizationStatus::SOLVED};
  std::int32_t osqp_status{0};  //!< OSQP status code of the last pass; 0 when OSQP was not run
};

//! Refines a lateral offset profile l_i (spacing ds) laid over a centerline of the given
//! curvature: minimizes the sum of squared second differences plus deviation_weight times the sum
//! of squared offsets, keeps the value and the slope at both ends of `nominal` (so the goal pose
//! it reaches is unchanged), holds the curvature of the resulting path within max_curvature and
//! every offset inside [lower_bound, upper_bound]. Unless hold_end, the end of the profile is left
//! free. previous_weight times the squared offset from previous is added at every finite entry of
//! previous. The curvature is linearized first at previous, a missing entry (NaN) taken from the
//! one before it, at the centerline when all are missing; at nominal when previous is empty. With
//! start_curvature the curvature of the resulting path at the second sample is held at it (clamped
//! to max_curvature), and the change of the curvature between consecutive samples within
//! max_curvature_rates [1/m per m]. curvature_rate_weights[i] times the squared change of the
//! curvature per meter from sample i to i + 1 is added to the objective; it needs reference_poses.
//! Returns nullopt when the QP does not solve, which is also how an infeasible problem reports
//! itself. With reference_poses (the reference_path pose at each sample), the curvature is that of
//! the circle through three consecutive samples placed at their offsets
//! (offset_polyline_curvature_at) instead of the one from centerline_curvature and the differences
//! of the offsets, and the samples from the third on are kept off the center of curvature of the
//! centerline (1 - k l >= 0.2). The problem is reported as not solved when three consecutive
//! samples close up there. How it ended is written to diagnostics unless null
std::optional<std::vector<double>> optimize_goal_shift(
  const std::vector<double> & nominal, const std::vector<double> & centerline_curvature, double ds,
  double max_curvature, const std::vector<double> & lower_bound,
  const std::vector<double> & upper_bound, double deviation_weight = 1.0e-6, bool hold_end = true,
  const std::vector<double> & previous = {}, double previous_weight = 0.0,
  std::optional<double> start_curvature = std::nullopt,
  const std::vector<double> & max_curvature_rates = {},
  LateralOptimizationDiagnostics * diagnostics = nullptr,
  const std::vector<Pose2d> & reference_poses = {},
  const std::vector<double> & curvature_rate_weights = {});

//! Signed curvature (left turn positive) of the circle through samples i - 1, i and i + 1, each at
//! its reference_path pose moved by its lateral offset along the left normal. NaN when two of the
//! three are closer than min_spacing
double offset_polyline_curvature_at(
  const std::vector<double> & lateral_offsets, const std::vector<Pose2d> & reference_poses,
  std::size_t i, double min_spacing);

//! Offset along the left normal at reference_pose (on the reference_path) at which the arc from
//! (x, y) heading yaw with the given curvature first crosses that normal, within max_arc_length
//! along the arc; nullopt when it does not
std::optional<double> arc_offset_on_normal(
  double x, double y, double yaw, double curvature, const Pose2d & reference_pose,
  double max_arc_length);

//! The points of path at arc_lengths, each moved by its offset along the left normal of the
//! centerline, their headings recomputed from their neighbors except the first, which keeps the
//! heading of the centerline
std::vector<PathPointWithLaneId> shift_path_points(
  const PathPointTrajectory & path, const std::vector<double> & arc_lengths,
  const std::vector<double> & offsets);

//! Copies of start moved to arc length k * interval (k = 1, ..., count; negative: behind) along
//! the arc from its pose with the given curvature and headed along it, in the order of travel
std::vector<PathPointWithLaneId> points_on_arc(
  const PathPointWithLaneId & start, double curvature, double interval, std::size_t count);

}  // namespace autoware::safety_planner

#endif  // UTILS__REFERENCE_PATH_SMOOTHER_HPP_
