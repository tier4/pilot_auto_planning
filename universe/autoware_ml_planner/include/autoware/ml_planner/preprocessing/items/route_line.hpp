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

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_LINE_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_LINE_HPP_

#include <Eigen/Dense>
#include <xtensor/xarray.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace autoware::ml_planner::preprocess
{

/// The line of a route; the lane centre line to drive lies within ROUTE_WAYPOINT_TOLERANCE_M of it.
struct RouteLine
{
  /// Points in driving order in the map frame, in meters; two or more, or none for no line.
  std::vector<Eigen::Vector3d> points;
  /// Distance along the line (in x and y) from the first point to each point.
  std::vector<double> arc;
};

/**
 * @brief Make a route line from its points; a point that repeats the one before it is left out.
 * @throws std::invalid_argument when fewer than two points are left or a point is not finite.
 */
RouteLine make_route_line(const std::vector<Eigen::Vector3d> & points);

/// One stored route: the start and the goal it belongs to, and its line in the map frame.
struct StoredRoute
{
  double start_x{0.0};
  double start_y{0.0};
  double goal_x{0.0};
  double goal_y{0.0};
  RouteLine line;
};

/**
 * @brief Make a stored route from its line.
 * @throws std::invalid_argument when make_route_line does or the start or the goal is not finite.
 */
StoredRoute make_stored_route(
  double start_x, double start_y, double goal_x, double goal_y,
  const std::vector<Eigen::Vector3d> & points);

/**
 * @brief The line with points added on its straight parts, so that no two neighbors are far apart.
 * @param line Points in driving order.
 * @param max_spacing_m Largest distance (in x and y) between two neighbors, above zero.
 */
std::vector<Eigen::Vector3d> densify_line(
  const std::vector<Eigen::Vector3d> & line, double max_spacing_m);

/**
 * @brief The stored routes as one table, the form of the stored route file.
 *
 * The table has three float64 columns. Row 0 holds the number of routes R and of points P (and
 * 0). Then come two rows per route: the start (x, y) with the route's first point row, and the
 * goal (x, y) with its number of points. Then come P point rows (x, y, z) in the map frame in
 * meters, the routes one after the other.
 */
xt::xarray<double> pack_stored_route_table(const std::vector<StoredRoute> & routes);

/**
 * @brief The stored routes of a table of pack_stored_route_table.
 * @throws std::invalid_argument when the table does not have this layout.
 */
std::vector<StoredRoute> unpack_stored_route_table(const xt::xarray<double> & table);

/**
 * @brief Load the stored routes of a .npy file.
 * @param file Path of a float64 table of pack_stored_route_table. An empty path gives no route.
 * @throws std::runtime_error with the path when the file cannot be read or has another layout.
 */
std::vector<StoredRoute> load_stored_routes(const std::string & file);

/// A place on a route line.
struct RoutePlace
{
  double arc_m{0.0};       ///< Distance along the line from its first point.
  double distance_m{0.0};  ///< Distance from the position to this place.
  bool heading_ok{false};  ///< The line direction there is within the heading limit.
};

/**
 * @brief Find the place of a pose on the whole line (the first search), as the training code does.
 *
 * The place is the nearest point of the earliest stretch within ROUTE_PLACE_STRETCH_M and
 * ROUTE_PLACE_HEADING_RAD of the pose, so a later pass of the line is not taken. Without such a
 * stretch: the nearest point with such a direction, else the nearest point.
 */
RoutePlace find_place_on_whole_line(const RouteLine & line, double x, double y, double yaw);

/**
 * @brief Find the place of a position between two distances along the line.
 * @return The point of the line from from_arc_m to to_arc_m nearest to the position.
 */
RoutePlace find_place_in_window(
  const RouteLine & line, double from_arc_m, double to_arc_m, double x, double y);

/// The stored route picked for a route message.
struct StoredRoutePick
{
  size_t route{0};       ///< Index of the stored route.
  bool by_start{false};  ///< Picked by start and goal; false: by the goal and the ego's place.
  RoutePlace place;      ///< The ego's place on its line (first search).
};

/**
 * @brief Pick the stored route of a route message.
 *
 * Of the routes with the same goal, the one with the nearest start (within
 * constants::STORED_ROUTE_SAME_START_M) is picked; without one, the one whose line passes nearest
 * to the ego (within constants::ROUTE_LINE_LOST_DISTANCE_M, heading within the limit).
 *
 * @return Nothing when no stored route fits.
 */
std::optional<StoredRoutePick> pick_stored_route(
  const std::vector<StoredRoute> & routes, double start_x, double start_y, double goal_x,
  double goal_y, double x, double y, double yaw);

/**
 * @brief The route waypoints input of the model.
 *
 * Row k is the point k * ROUTE_WAYPOINT_SPACING_M after the ego's place, measured along the line
 * in x and y of the ego frame as in training, with the direction of its line part; rows past the
 * line end are zero.
 *
 * @param line Route line in the map frame; without points the input is zero.
 * @param place_arc_m The ego's place on the line (distance along it).
 * @param map_to_ego Transform from the map frame to the ego frame.
 * @return (NUM_ROUTE_WAYPOINTS, POSE_DIM), in meters, not normalized.
 */
xt::xarray<float> create_route_waypoints(
  const RouteLine & line, double place_arc_m, const Eigen::Matrix4d & map_to_ego);

/// What the follower did in its last update.
struct RouteLineStatus
{
  bool searched_whole_line{false};  ///< The place came from the first search.
  double arc_m{0.0};                ///< The ego's place along the line.
  double distance_m{0.0};           ///< Distance of the ego from the line.
};

/**
 * @brief Keeps the ego's place on a route line.
 *
 * After the first search it searches only a window around the furthest place reached, so the place
 * cannot jump to another pass of the line. When the ego is lost, it does the first search again.
 */
class RouteLineFollower
{
public:
  /// No line: every update fails.
  RouteLineFollower() = default;

  explicit RouteLineFollower(RouteLine line);

  const RouteLine & line() const { return line_; }

  /**
   * @brief Update the place with the ego pose of one frame.
   * @param x Ego x in the map frame, in meters (y the same).
   * @param yaw Ego heading in the map frame, in radians.
   * @return false when there is no line or the pose is not finite; the status is then unchanged.
   */
  bool update(double x, double y, double yaw);

  const RouteLineStatus & status() const { return status_; }

private:
  RouteLine line_;
  RouteLineStatus status_;
  bool has_place_{false};
  double furthest_arc_m_{0.0};
};

}  // namespace autoware::ml_planner::preprocess

#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_LINE_HPP_
