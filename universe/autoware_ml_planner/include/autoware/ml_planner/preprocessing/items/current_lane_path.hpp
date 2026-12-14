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

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__CURRENT_LANE_PATH_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__CURRENT_LANE_PATH_HPP_

#include <xtensor/xarray.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace autoware::ml_planner::preprocess
{

/// One point of a current-lane path, x and y in the map frame in meters; NaN where the path has
/// no point.
using PathPoint = std::array<double, 2>;

/**
 * @brief The stored tracks of earlier drives, and the current-lane path they give for an ego pose.
 *
 * The tracks are points constants::LANE_TRACK_POINT_SPACING_M apart along each stored drive. The
 * current-lane path of a pose is the median of the drives that passed through the ego's position
 * with the ego's heading on the way to the same goal. This is the same rule as the one that makes
 * the current-lane paths of the training data, so both must change together.
 */
class LaneTracks
{
public:
  /// No stored drives: no pose has a current-lane path.
  LaneTracks() = default;

  /**
   * @brief Load the tracks from a .npy file.
   * @param file Path of a (P, 7) float64 array, see the other constructor. An empty path gives no
   * stored drives.
   */
  explicit LaneTracks(const std::string & file);

  /**
   * @brief Take the tracks from an array.
   * @param points (P, 7) x, y in the map frame in meters, heading in radians, drive number, part
   * number, goal x, goal y in the map frame (NaN for an unknown goal). The points of one part (a
   * drive without a gap) are in driving order and follow each other without a row of another part.
   */
  explicit LaneTracks(const xt::xarray<double> & points);

  /// Number of stored track points.
  size_t size() const { return x_.size(); }

  /**
   * @brief Build the current-lane path of one pose.
   *
   * The bundle is every stored drive that has a point within constants::CURRENT_LANE_RADIUS_M of
   * the ego with a heading within constants::CURRENT_LANE_HEADING_RAD of the ego's and a goal
   * within constants::CURRENT_LANE_SAME_GOAL_M of the ego's goal, and that goes on for
   * constants::ROUTE_SUBGOAL_DISTANCE_M from its point nearest to the ego. Each path point is the
   * median of the bundle's drives that far along their own tracks.
   *
   * @param x Ego x in the map frame, in meters.
   * @param y Ego y in the map frame, in meters.
   * @param yaw Ego heading in the map frame, in radians.
   * @param goal_x Goal x in the map frame, in meters.
   * @param goal_y Goal y in the map frame, in meters.
   * @return constants::CURRENT_LANE_PATH_POINTS points constants::CURRENT_LANE_PATH_STEP_M apart,
   * the point at the ego's place at index constants::CURRENT_LANE_PATH_POINTS_BEHIND; a point that
   * fewer than constants::CURRENT_LANE_MIN_DRIVES drives reach is NaN. Empty when the bundle has
   * fewer drives than that.
   */
  std::vector<PathPoint> create_path(
    double x, double y, double yaw, double goal_x, double goal_y) const;

private:
  // Track points, one entry per point
  std::vector<double> x_;
  std::vector<double> y_;
  std::vector<double> heading_;
  std::vector<int32_t> drive_;
  std::vector<int32_t> part_;
  std::vector<double> goal_x_;
  std::vector<double> goal_y_;
  // Grid over the points: the sorted keys of the cells that hold a point, and for cell i the
  // points cell_points_[cell_start_[i]] .. cell_points_[cell_start_[i + 1] - 1]
  std::vector<int64_t> cell_key_;
  std::vector<uint32_t> cell_start_;
  std::vector<uint32_t> cell_points_;
};

/**
 * @brief Turn a current-lane path into route waypoints in the ego frame.
 *
 * The waypoints are the path points around the ego's place, up to the first missing point on each
 * side.
 *
 * @param path The path of LaneTracks::create_path.
 * @param x Ego x in the map frame, in meters.
 * @param y Ego y in the map frame, in meters.
 * @param yaw Ego heading in the map frame, in radians.
 * @return (NUM_ROUTE_WAYPOINTS, POSE_DIM) x, y, cos, sin in the ego frame, in meters, all-zero
 * rows after the last point; the heading of a point is the direction to the next point. Nothing
 * when the path is empty, has no point at the ego's place, or has fewer than
 * constants::CURRENT_LANE_PATH_MIN_POINTS_AHEAD points ahead of the ego.
 */
std::optional<xt::xarray<float>> create_route_waypoints_on_current_lane_path(
  const std::vector<PathPoint> & path, double x, double y, double yaw);

}  // namespace autoware::ml_planner::preprocess

#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__CURRENT_LANE_PATH_HPP_
