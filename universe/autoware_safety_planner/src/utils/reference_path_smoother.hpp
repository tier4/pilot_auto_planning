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

#include "../type_alias.hpp"

#include <lanelet2_core/primitives/Lanelet.h>

#include <cstdint>
#include <limits>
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
  BOUNDS_INVERTED = 1,  //!< a lower bound above its upper bound; OSQP is not run
  OSQP_FAILED = 2,      //!< OSQP did not report solved
  NON_FINITE = 3,       //!< OSQP reported solved with a non-finite offset
  TOO_SHORT = 4,        //!< fewer samples than the end conditions take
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
//! previous (empty: none). With start_curvature the curvature of the resulting path at the second
//! sample is held at it (clamped to max_curvature), and the change of the curvature between
//! consecutive samples within max_curvature_rate [1/m per m]. Returns nullopt when the QP does not
//! solve, which is also how an infeasible problem reports itself. How it ended is written to
//! diagnostics unless null
std::optional<std::vector<double>> optimize_goal_shift(
  const std::vector<double> & nominal, const std::vector<double> & centerline_curvature, double ds,
  double max_curvature, const std::vector<double> & lower_bound,
  const std::vector<double> & upper_bound, double deviation_weight = 1.0e-6, bool hold_end = true,
  const std::vector<double> & previous = {}, double previous_weight = 0.0,
  std::optional<double> start_curvature = std::nullopt,
  double max_curvature_rate = std::numeric_limits<double>::infinity(),
  LateralOptimizationDiagnostics * diagnostics = nullptr);

//! The points of path with the stretch from arc_lengths.front() on replaced by the samples at
//! arc_lengths, each moved by its offset along the left normal of the centerline, their headings
//! recomputed from their neighbors. The points before arc_lengths.front() are kept as they are
std::vector<PathPointWithLaneId> shift_path_points(
  const PathPointTrajectory & path, const std::vector<double> & arc_lengths,
  const std::vector<double> & offsets);

}  // namespace autoware::safety_planner

#endif  // UTILS__REFERENCE_PATH_SMOOTHER_HPP_
