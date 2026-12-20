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

// Parts of autoware_ml_planner_stored_route_tool without ROS or map files, so they can be tested.

#ifndef AUTOWARE__ML_PLANNER__TOOLS__ROUTE_LINE_TOOLS_HPP_
#define AUTOWARE__ML_PLANNER__TOOLS__ROUTE_LINE_TOOLS_HPP_

#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/items/route_line.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace autoware::ml_planner::tools
{

/// Centre lines in the map frame (x, y in meters), sorted into square cells for distance queries.
class CenterlineGrid
{
public:
  /**
   * @param centerlines Lines of two or more points; shorter ones are left out.
   * @param cell_m Side of a cell in meters, above zero.
   */
  explicit CenterlineGrid(
    const std::vector<std::vector<Eigen::Vector2d>> & centerlines, double cell_m = 10.0);

  /// Distance in x and y to the nearest centre line, or max_m when none is within max_m.
  double distance(double x, double y, double max_m) const;

  /// As distance, counting only centre line parts within max_heading_rad of yaw.
  double distance_in_direction(
    double x, double y, double yaw, double max_heading_rad, double max_m) const;

private:
  using Cell = std::pair<int64_t, int64_t>;
  struct Part
  {
    Eigen::Vector2d from;
    Eigen::Vector2d to;
    double yaw;
  };
  Cell cell_of(double x, double y) const;
  double nearest(
    double x, double y, double max_m, const std::function<bool(const Part &)> & use) const;

  double cell_m_;
  std::vector<Part> parts_;
  std::map<Cell, std::vector<size_t>> cells_;
};

/// A stretch of a line that is further than the tolerance from every centre line.
struct OutsideStretch
{
  double start_arc_m{0.0};
  double end_arc_m{0.0};
  double largest_distance_m{0.0};
  Eigen::Vector2d middle{0.0, 0.0};  ///< Map x, y of the line point nearest to the stretch middle.
};

/// Result of check_line_against_lanes.
struct LaneCheck
{
  double length_m{0.0};
  double share_within{0.0};  ///< Share of the line length within the tolerance of a centre line.
  double largest_distance_m{0.0};
  std::vector<OutsideStretch> outside;  ///< Stretches of at least min_stretch_m.
};

/**
 * @brief Check a route line against lane centre lines.
 *
 * A line point is outside when it is further than tolerance_m from every centre line within
 * max_heading_rad of the line's direction there, so a crossing or an oncoming lane does not count.
 * It does not find a lane of the route that the line misses. Stretches shorter than min_stretch_m
 * are left out; distances are capped at max_distance_m.
 */
LaneCheck check_line_against_lanes(
  const preprocess::RouteLine & line, const CenterlineGrid & lanes,
  double tolerance_m = ROUTE_WAYPOINT_TOLERANCE_M, double min_stretch_m = 1.0,
  double max_distance_m = 100.0, double max_heading_rad = 30.0 * M_PI / 180.0);

/**
 * @brief The line of a recorded drive.
 *
 * Positions closer than min_step_m to the last kept one are left out (standstill and jitter), the
 * rest is averaged over smoothing_m of arc and densified to at most spacing_m between points.
 *
 * @param positions Ego positions in the map frame, in time order.
 * @return The line, empty when fewer than two positions are kept.
 */
std::vector<Eigen::Vector3d> line_from_positions(
  const std::vector<Eigen::Vector3d> & positions, double min_step_m = 0.5, double smoothing_m = 2.0,
  double spacing_m = 0.5);

/**
 * @brief A stored route from a recorded drive, from its first to its last position.
 * @throws std::invalid_argument when the drive gives no line.
 */
preprocess::StoredRoute stored_route_from_positions(const std::vector<Eigen::Vector3d> & positions);

/**
 * @brief The map_projector_info.yaml of a map, as the map loader takes it.
 * @param map_file The lanelet2_map.osm.
 * @param given_file The file given on the command line, or empty for the one next to map_file.
 * @throws std::runtime_error naming the file when it does not exist.
 */
std::string map_projector_info_file(const std::string & map_file, const std::string & given_file);

/// Distance in x and y from a position to a line of one or more points (infinity without points).
double distance_to_line(const std::vector<Eigen::Vector3d> & line, double x, double y);

/**
 * @brief Check that the start and goal of a route message are within max_distance_m of the centre
 * lines of the first and last route lanelets.
 * @return Empty when they are, else what does not fit.
 */
std::string route_ends_off_the_lanelets(
  const std::vector<Eigen::Vector3d> & first_centerline,
  const std::vector<Eigen::Vector3d> & last_centerline, const Eigen::Vector2d & start,
  const Eigen::Vector2d & goal, double max_distance_m = 5.0);

/**
 * @brief Refuse an option that the sub-command does not read, so a misspelled option is noticed.
 * @param command The sub-command: export, check, check-map or from-poses.
 * @param options The options without their leading "--".
 * @throws std::invalid_argument for an unknown option or command.
 */
void require_known_options(
  const std::string & command, const std::map<std::string, std::string> & options);

}  // namespace autoware::ml_planner::tools

#endif  // AUTOWARE__ML_PLANNER__TOOLS__ROUTE_LINE_TOOLS_HPP_
