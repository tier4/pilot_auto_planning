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

#include "autoware/ml_planner/preprocessing/items/route_line.hpp"

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"

#include <xtensor/xbuilder.hpp>
#include <xtensor/xnpy.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace autoware::ml_planner::preprocess
{
namespace
{
constexpr size_t table_columns = 3;
constexpr size_t header_rows = 1;
constexpr size_t rows_per_route = 2;
constexpr double min_length_m = 1e-9;
// A route line point this far past the line end is still placed at the end, as in the training code
constexpr double line_end_tolerance_m = 1e-4;

double planar_distance(const Eigen::Vector3d & a, const Eigen::Vector3d & b)
{
  return std::hypot(b.x() - a.x(), b.y() - a.y());
}

// A count or row number of the table: a whole number from low to below high
int64_t table_number(const double value, const int64_t low, const int64_t high)
{
  if (!(value >= static_cast<double>(low) && value < static_cast<double>(high) &&
        value == std::floor(value))) {
    throw std::invalid_argument("unpack_stored_route_table: a count or row number is out of range");
  }
  return static_cast<int64_t>(value);
}

double angle_difference(const double a, const double b)
{
  return std::abs(std::remainder(a - b, 2.0 * M_PI));
}

// The point of line part i (points i and i + 1) nearest to a position, with the part's share t
// kept between t_low and t_high
RoutePlace project_on_part(
  const RouteLine & line, const size_t i, const double x, const double y, const double t_low,
  const double t_high)
{
  const Eigen::Vector3d & from = line.points[i];
  const Eigen::Vector3d & to = line.points[i + 1];
  const double step_x = to.x() - from.x();
  const double step_y = to.y() - from.y();
  const double squared_length = step_x * step_x + step_y * step_y;
  double t = 0.0;
  if (squared_length > min_length_m * min_length_m) {
    t = ((x - from.x()) * step_x + (y - from.y()) * step_y) / squared_length;
  }
  t = std::clamp(t, t_low, t_high);
  RoutePlace place;
  place.arc_m = line.arc[i] + t * (line.arc[i + 1] - line.arc[i]);
  place.distance_m = std::hypot(x - (from.x() + t * step_x), y - (from.y() + t * step_y));
  return place;
}
}  // namespace

RouteLine make_route_line(const std::vector<Eigen::Vector3d> & points)
{
  RouteLine line;
  for (const Eigen::Vector3d & point : points) {
    if (!point.allFinite()) {
      throw std::invalid_argument("make_route_line: a line point is not finite");
    }
    if (!line.points.empty() && planar_distance(line.points.back(), point) < min_length_m) {
      continue;
    }
    line.arc.push_back(
      line.points.empty() ? 0.0 : line.arc.back() + planar_distance(line.points.back(), point));
    line.points.push_back(point);
  }
  if (line.points.size() < 2) {
    throw std::invalid_argument("make_route_line: the line needs two or more different points");
  }
  return line;
}

StoredRoute make_stored_route(
  const double start_x, const double start_y, const double goal_x, const double goal_y,
  const std::vector<Eigen::Vector3d> & points)
{
  if (
    !std::isfinite(start_x) || !std::isfinite(start_y) || !std::isfinite(goal_x) ||
    !std::isfinite(goal_y)) {
    throw std::invalid_argument("make_stored_route: the start or the goal is not finite");
  }
  StoredRoute route;
  route.start_x = start_x;
  route.start_y = start_y;
  route.goal_x = goal_x;
  route.goal_y = goal_y;
  route.line = make_route_line(points);
  return route;
}

std::vector<Eigen::Vector3d> densify_line(
  const std::vector<Eigen::Vector3d> & line, const double max_spacing_m)
{
  if (!(max_spacing_m > 0.0)) {
    throw std::invalid_argument("densify_line: the spacing must be above zero");
  }
  std::vector<Eigen::Vector3d> points;
  if (line.empty()) {
    return points;
  }
  points.push_back(line.front());
  for (size_t i = 1; i < line.size(); ++i) {
    const Eigen::Vector3d from = points.back();
    const double length = planar_distance(from, line[i]);
    if (length < min_length_m) {
      continue;
    }
    // The smallest number of equal steps that are not longer than the spacing
    const auto steps = static_cast<size_t>(std::ceil(length / max_spacing_m - 1e-9));
    for (size_t step = 1; step < steps; ++step) {
      const double t = static_cast<double>(step) / static_cast<double>(steps);
      points.push_back(from + t * (line[i] - from));
    }
    points.push_back(line[i]);
  }
  return points;
}

xt::xarray<double> pack_stored_route_table(const std::vector<StoredRoute> & routes)
{
  size_t num_points = 0;
  for (const StoredRoute & route : routes) {
    num_points += route.line.points.size();
  }
  const size_t first_point_row = header_rows + rows_per_route * routes.size();
  xt::xarray<double> table = xt::zeros<double>({first_point_row + num_points, table_columns});
  table(0, 0) = static_cast<double>(routes.size());
  table(0, 1) = static_cast<double>(num_points);
  size_t point_row = 0;
  for (size_t r = 0; r < routes.size(); ++r) {
    const StoredRoute & route = routes[r];
    const size_t row = header_rows + rows_per_route * r;
    table(row, 0) = route.start_x;
    table(row, 1) = route.start_y;
    table(row, 2) = static_cast<double>(point_row);
    table(row + 1, 0) = route.goal_x;
    table(row + 1, 1) = route.goal_y;
    table(row + 1, 2) = static_cast<double>(route.line.points.size());
    for (const Eigen::Vector3d & point : route.line.points) {
      table(first_point_row + point_row, 0) = point.x();
      table(first_point_row + point_row, 1) = point.y();
      table(first_point_row + point_row, 2) = point.z();
      ++point_row;
    }
  }
  return table;
}

std::vector<StoredRoute> unpack_stored_route_table(const xt::xarray<double> & table)
{
  if (
    table.dimension() != 2 || table.shape()[0] < header_rows || table.shape()[1] != table_columns) {
    throw std::invalid_argument(
      "unpack_stored_route_table: the table must be a (1 + 2 R + P, 3) array");
  }
  constexpr int64_t most_rows = int64_t{1} << 31;
  const int64_t num_routes = table_number(table(0, 0), 0, most_rows);
  const int64_t num_points = table_number(table(0, 1), 0, most_rows);
  table_number(table(0, 2), 0, 1);
  const size_t first_point_row = header_rows + rows_per_route * static_cast<size_t>(num_routes);
  if (table.shape()[0] != first_point_row + static_cast<size_t>(num_points)) {
    throw std::invalid_argument(
      "unpack_stored_route_table: the number of rows does not fit the counts in row 0");
  }
  std::vector<StoredRoute> routes;
  routes.reserve(static_cast<size_t>(num_routes));
  int64_t next_point = 0;
  for (int64_t r = 0; r < num_routes; ++r) {
    const size_t row = header_rows + rows_per_route * static_cast<size_t>(r);
    const int64_t first = table_number(table(row, 2), next_point, next_point + 1);
    const int64_t count = table_number(table(row + 1, 2), 2, num_points - first + 1);
    std::vector<Eigen::Vector3d> points;
    points.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
      const size_t point_row = first_point_row + static_cast<size_t>(first + i);
      points.emplace_back(table(point_row, 0), table(point_row, 1), table(point_row, 2));
    }
    try {
      routes.push_back(make_stored_route(
        table(row, 0), table(row, 1), table(row + 1, 0), table(row + 1, 1), points));
    } catch (const std::invalid_argument & error) {
      throw std::invalid_argument(
        "unpack_stored_route_table: route " + std::to_string(r) + ": " + error.what());
    }
    next_point = first + count;
  }
  if (next_point != num_points) {
    throw std::invalid_argument("unpack_stored_route_table: some point rows belong to no route");
  }
  return routes;
}

std::vector<StoredRoute> load_stored_routes(const std::string & file)
{
  if (file.empty()) {
    return {};
  }
  try {
    return unpack_stored_route_table(xt::load_npy<double>(file));
  } catch (const std::exception & error) {
    throw std::runtime_error("stored_routes_file '" + file + "': " + error.what());
  }
}

RoutePlace find_place_on_whole_line(
  const RouteLine & line, const double x, const double y, const double yaw)
{
  constexpr double infinity = std::numeric_limits<double>::infinity();
  RoutePlace in_stretch{0.0, infinity, true};
  RoutePlace with_heading{0.0, infinity, true};
  RoutePlace any{0.0, infinity, false};
  bool in_fitting_stretch = false;
  for (size_t i = 0; i + 1 < line.points.size(); ++i) {
    const double step_x = line.points[i + 1].x() - line.points[i].x();
    const double step_y = line.points[i + 1].y() - line.points[i].y();
    if (std::hypot(step_x, step_y) < min_length_m) {
      continue;
    }
    RoutePlace place = project_on_part(line, i, x, y, 0.0, 1.0);
    if (place.distance_m < any.distance_m) {
      any = place;
    }
    const bool heading_ok =
      angle_difference(std::atan2(step_y, step_x), yaw) <= ROUTE_PLACE_HEADING_RAD;
    if (!heading_ok) {
      if (in_fitting_stretch) {
        break;  // the earliest stretch that fits has ended
      }
      continue;
    }
    place.heading_ok = true;
    if (place.distance_m < with_heading.distance_m) {
      with_heading = place;
    }
    if (place.distance_m <= ROUTE_PLACE_STRETCH_M) {
      in_fitting_stretch = true;
      if (place.distance_m < in_stretch.distance_m) {
        in_stretch = place;
      }
    } else if (in_fitting_stretch) {
      break;  // the earliest stretch that fits has ended
    }
  }
  if (in_fitting_stretch) {
    return in_stretch;
  }
  if (with_heading.distance_m < infinity) {
    return with_heading;
  }
  return any;
}

RoutePlace find_place_in_window(
  const RouteLine & line, const double from_arc_m, const double to_arc_m, const double x,
  const double y)
{
  const double from = std::clamp(from_arc_m, 0.0, line.arc.back());
  const double to = std::clamp(to_arc_m, from, line.arc.back());
  // The first line part that ends at or after the window start
  const auto first_end = std::lower_bound(line.arc.begin() + 1, line.arc.end(), from);
  size_t i = static_cast<size_t>(std::distance(line.arc.begin(), first_end)) - 1;
  RoutePlace nearest{from, std::numeric_limits<double>::infinity(), false};
  for (; i + 1 < line.points.size() && line.arc[i] <= to; ++i) {
    const double length = line.arc[i + 1] - line.arc[i];
    if (length < min_length_m) {
      continue;
    }
    const double t_low = std::clamp((from - line.arc[i]) / length, 0.0, 1.0);
    const double t_high = std::clamp((to - line.arc[i]) / length, t_low, 1.0);
    const RoutePlace place = project_on_part(line, i, x, y, t_low, t_high);
    if (place.distance_m < nearest.distance_m) {
      nearest = place;
    }
  }
  return nearest;
}

std::optional<StoredRoutePick> pick_stored_route(
  const std::vector<StoredRoute> & routes, const double start_x, const double start_y,
  const double goal_x, const double goal_y, const double x, const double y, const double yaw)
{
  std::optional<size_t> by_start;
  double nearest_start = 0.0;
  std::optional<StoredRoutePick> by_place;
  for (size_t r = 0; r < routes.size(); ++r) {
    const StoredRoute & route = routes[r];
    if (
      std::hypot(route.goal_x - goal_x, route.goal_y - goal_y) >
      constants::STORED_ROUTE_SAME_GOAL_M) {
      continue;
    }
    const double start_distance = std::hypot(route.start_x - start_x, route.start_y - start_y);
    // A tie goes to the earlier route, as in the pick by place
    if (
      start_distance <= constants::STORED_ROUTE_SAME_START_M &&
      (!by_start || start_distance < nearest_start)) {
      nearest_start = start_distance;
      by_start = r;
    }
    const RoutePlace place = find_place_on_whole_line(route.line, x, y, yaw);
    if (
      place.heading_ok && place.distance_m <= constants::ROUTE_LINE_LOST_DISTANCE_M &&
      (!by_place || place.distance_m < by_place->place.distance_m)) {
      by_place = StoredRoutePick{r, false, place};
    }
  }
  if (by_start) {
    return StoredRoutePick{
      *by_start, true, find_place_on_whole_line(routes[*by_start].line, x, y, yaw)};
  }
  return by_place;
}

xt::xarray<float> create_route_waypoints(
  const RouteLine & line, const double place_arc_m, const Eigen::Matrix4d & map_to_ego)
{
  xt::xarray<float> input =
    xt::zeros<float>({static_cast<size_t>(NUM_ROUTE_WAYPOINTS), static_cast<size_t>(POSE_DIM)});
  if (line.points.size() < 2) {
    return input;
  }
  const auto to_ego = [&map_to_ego](const Eigen::Vector3d & point) {
    return Eigen::Vector2d(
      (map_to_ego * Eigen::Vector4d(point.x(), point.y(), point.z(), 1.0)).head<2>());
  };
  // The part the place lies on: the last one that starts at or before it
  const double place = std::clamp(place_arc_m, 0.0, line.arc.back());
  const auto after = std::upper_bound(line.arc.begin(), line.arc.end() - 1, place);
  size_t part = static_cast<size_t>(std::distance(line.arc.begin(), after)) - 1;
  part = std::min(part, line.points.size() - 2);
  const double share =
    std::clamp((place - line.arc[part]) / (line.arc[part + 1] - line.arc[part]), 0.0, 1.0);
  // The points are measured along the line in x and y of the ego frame, as the training code does
  // with the stored route in the ego frame; on a slope this differs from x and y of the map.
  Eigen::Vector2d from =
    to_ego(line.points[part] + share * (line.points[part + 1] - line.points[part]));
  Eigen::Vector2d to = to_ego(line.points[part + 1]);
  double from_arc = 0.0;
  for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
    const double target = static_cast<double>(k) * ROUTE_WAYPOINT_SPACING_M;
    // Go on to the next part while it starts at or before the target
    while (part + 2 < line.points.size() && from_arc + (to - from).norm() <= target) {
      from_arc += (to - from).norm();
      ++part;
      from = to;
      to = to_ego(line.points[part + 1]);
    }
    const Eigen::Vector2d step = to - from;
    const double length = step.norm();
    if (target > from_arc + length + line_end_tolerance_m) {
      break;  // The line ends before this point: it and the ones after it stay zero
    }
    const double fraction =
      length < min_length_m ? 0.0 : std::clamp((target - from_arc) / length, 0.0, 1.0);
    const Eigen::Vector2d position = from + fraction * step;
    // The direction of the part; at the line end the place may leave no length of the last part
    const Eigen::Vector2d direction =
      length < min_length_m
        ? Eigen::Vector2d((to_ego(line.points[part + 1]) - to_ego(line.points[part])).normalized())
        : Eigen::Vector2d(step / length);
    input(k, X) = static_cast<float>(position.x());
    input(k, Y) = static_cast<float>(position.y());
    input(k, ROUTE_WAYPOINT_IDX_COS) = static_cast<float>(direction.x());
    input(k, ROUTE_WAYPOINT_IDX_SIN) = static_cast<float>(direction.y());
  }
  return input;
}

RouteLineFollower::RouteLineFollower(RouteLine line) : line_(std::move(line))
{
}

bool RouteLineFollower::update(const double x, const double y, const double yaw)
{
  if (line_.points.size() < 2 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw)) {
    return false;
  }
  status_.searched_whole_line = false;
  RoutePlace place;
  if (has_place_) {
    place = find_place_in_window(
      line_, furthest_arc_m_ - constants::ROUTE_LINE_WINDOW_BEHIND_M,
      furthest_arc_m_ + constants::ROUTE_LINE_WINDOW_AHEAD_M, x, y);
  }
  if (!has_place_ || place.distance_m > constants::ROUTE_LINE_LOST_DISTANCE_M) {
    // The first search, or lost: the first search again
    place = find_place_on_whole_line(line_, x, y, yaw);
    status_.searched_whole_line = true;
    has_place_ = true;
    furthest_arc_m_ = place.arc_m;
  } else {
    furthest_arc_m_ = std::max(furthest_arc_m_, place.arc_m);
  }
  status_.arc_m = place.arc_m;
  status_.distance_m = place.distance_m;
  return true;
}

}  // namespace autoware::ml_planner::preprocess
