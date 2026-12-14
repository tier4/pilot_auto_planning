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

#include "autoware/ml_planner/preprocessing/items/current_lane_path.hpp"

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"

#include <xtensor/xnpy.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace autoware::ml_planner::preprocess
{
namespace
{
constexpr size_t track_columns = 7;
constexpr size_t table_columns = 2;
constexpr size_t table_header_rows = 2;
constexpr double min_length_m = 1e-6;
constexpr double not_a_number = std::numeric_limits<double>::quiet_NaN();

// The grid cell of a position: cells as wide as the search radius, so the points within the
// radius of a position lie in its cell or one of the eight around it
int64_t cell_index(const double position)
{
  return static_cast<int64_t>(std::floor(position / constants::CURRENT_LANE_RADIUS_M));
}

int64_t cell_key(const int64_t cell_x, const int64_t cell_y)
{
  return cell_x * (int64_t{1} << 32) + cell_y;
}

// Median of the values; the mean of the two middle values for an even number
double median(std::vector<double> & values)
{
  std::sort(values.begin(), values.end());
  return 0.5 * (values[(values.size() - 1) / 2] + values[values.size() / 2]);
}

xt::xarray<double> load_track_file(const std::string & file)
{
  if (file.empty()) {
    return xt::zeros<double>({size_t{0}, track_columns});
  }
  try {
    return unpack_lane_track_table(xt::load_npy<double>(file));
  } catch (const std::exception & error) {
    throw std::runtime_error("current_lane_tracks_file '" + file + "': " + error.what());
  }
}

// A count or row number of the track table: a whole number from low to below high
int64_t table_number(const double value, const int64_t low, const int64_t high)
{
  if (!(value >= static_cast<double>(low) && value < static_cast<double>(high) &&
        value == std::floor(value))) {
    throw std::invalid_argument("unpack_lane_track_table: a count or row number is out of range");
  }
  return static_cast<int64_t>(value);
}

// The first point rows of the parts or goal runs: the first is 0, each is above the one before
std::vector<int64_t> section_starts(
  const xt::xarray<double> & table, const size_t first_row, const int64_t count,
  const int64_t num_points)
{
  std::vector<int64_t> starts;
  for (int64_t i = 0; i < count; ++i) {
    const int64_t low = starts.empty() ? 0 : starts.back() + 1;
    const int64_t start =
      table_number(table(first_row + static_cast<size_t>(i), 0), low, num_points);
    if (starts.empty() && start != 0) {
      throw std::invalid_argument(
        "unpack_lane_track_table: the first part or goal run must start at point 0");
    }
    starts.push_back(start);
  }
  return starts;
}
}  // namespace

xt::xarray<double> unpack_lane_track_table(const xt::xarray<double> & table)
{
  if (
    table.dimension() != 2 || table.shape()[0] < table_header_rows ||
    table.shape()[1] != table_columns) {
    throw std::invalid_argument(
      "unpack_lane_track_table: the table must be a (2 + P + K + R + G, 2) array");
  }
  constexpr int64_t most_rows = int64_t{1} << 31;
  const int64_t num_points = table_number(table(0, 0), 0, most_rows);
  const int64_t num_parts = table_number(table(0, 1), 0, most_rows);
  const int64_t num_runs = table_number(table(1, 0), 0, most_rows);
  const int64_t num_goals = table_number(table(1, 1), 0, most_rows);
  const size_t first_part_row = table_header_rows + static_cast<size_t>(num_points);
  const size_t first_run_row = first_part_row + static_cast<size_t>(num_parts);
  const size_t first_goal_row = first_run_row + static_cast<size_t>(num_runs);
  if (
    table.shape()[0] != first_goal_row + static_cast<size_t>(num_goals) ||
    (num_points > 0 && (num_parts == 0 || num_runs == 0))) {
    throw std::invalid_argument("unpack_lane_track_table: the row counts do not match the table");
  }
  const auto part_starts = section_starts(table, first_part_row, num_parts, num_points);
  const auto run_starts = section_starts(table, first_run_row, num_runs, num_points);

  const auto num_rows = static_cast<size_t>(num_points);
  xt::xarray<double> points = xt::zeros<double>({num_rows, track_columns});
  size_t part = 0;
  size_t run = 0;
  for (size_t point = 0; point < num_rows; ++point) {
    const auto at = static_cast<int64_t>(point);
    while (part + 1 < part_starts.size() && part_starts[part + 1] <= at) {
      ++part;
    }
    while (run + 1 < run_starts.size() && run_starts[run + 1] <= at) {
      ++run;
    }
    const int64_t goal = table_number(table(first_run_row + run, 1), -1, num_goals);
    points(point, 0) = table(table_header_rows + point, 0);
    points(point, 1) = table(table_header_rows + point, 1);
    points(point, 3) = table(first_part_row + part, 1);
    points(point, 4) = static_cast<double>(part);
    points(point, 5) =
      goal < 0 ? not_a_number : table(first_goal_row + static_cast<size_t>(goal), 0);
    points(point, 6) =
      goal < 0 ? not_a_number : table(first_goal_row + static_cast<size_t>(goal), 1);
  }
  // The heading: from the point before to the point after in the same part
  for (size_t point = 0; point < num_rows; ++point) {
    const bool has_before = point > 0 && points(point - 1, 4) == points(point, 4);
    const bool has_after = point + 1 < num_rows && points(point + 1, 4) == points(point, 4);
    const size_t before = has_before ? point - 1 : point;
    const size_t after = has_after ? point + 1 : point;
    points(point, 2) =
      before == after
        ? not_a_number
        : std::atan2(points(after, 1) - points(before, 1), points(after, 0) - points(before, 0));
  }
  return points;
}

LaneTracks::LaneTracks(const std::string & file) : LaneTracks(load_track_file(file))
{
}

LaneTracks::LaneTracks(const xt::xarray<double> & points)
{
  if (points.dimension() != 2 || points.shape()[1] != track_columns) {
    throw std::invalid_argument("LaneTracks: the track points must be a (P, 7) array");
  }
  const size_t num_points = points.shape()[0];
  if (num_points > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("LaneTracks: too many track points");
  }
  x_.resize(num_points);
  y_.resize(num_points);
  heading_.resize(num_points);
  drive_.resize(num_points);
  part_.resize(num_points);
  goal_x_.resize(num_points);
  goal_y_.resize(num_points);
  std::vector<int64_t> keys(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    const bool whole_numbers = points(i, 3) == std::floor(points(i, 3)) &&
                               points(i, 4) == std::floor(points(i, 4)) &&
                               std::abs(points(i, 3)) <= std::numeric_limits<int32_t>::max() &&
                               std::abs(points(i, 4)) <= std::numeric_limits<int32_t>::max();
    if (!std::isfinite(points(i, 0)) || !std::isfinite(points(i, 1)) || !whole_numbers) {
      throw std::invalid_argument(
        "LaneTracks: a track point has a position that is not finite, or a drive or part that is "
        "not a whole number");
    }
    x_[i] = points(i, 0);
    y_[i] = points(i, 1);
    heading_[i] = points(i, 2);
    drive_[i] = static_cast<int32_t>(points(i, 3));
    part_[i] = static_cast<int32_t>(points(i, 4));
    goal_x_[i] = points(i, 5);
    goal_y_[i] = points(i, 6);
    keys[i] = cell_key(cell_index(x_[i]), cell_index(y_[i]));
  }

  // Sort the points by cell, and keep where each cell starts
  cell_points_.resize(num_points);
  std::iota(cell_points_.begin(), cell_points_.end(), uint32_t{0});
  std::sort(cell_points_.begin(), cell_points_.end(), [&keys](const uint32_t a, const uint32_t b) {
    return keys[a] != keys[b] ? keys[a] < keys[b] : a < b;
  });
  for (size_t i = 0; i < num_points; ++i) {
    const int64_t key = keys[cell_points_[i]];
    if (cell_key_.empty() || cell_key_.back() != key) {
      cell_key_.push_back(key);
      cell_start_.push_back(static_cast<uint32_t>(i));
    }
  }
  cell_start_.push_back(static_cast<uint32_t>(num_points));
}

std::vector<PathPoint> LaneTracks::create_path(
  const double x, const double y, const double yaw, const double goal_x, const double goal_y) const
{
  if (x_.empty() || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw)) {
    return {};
  }

  // The nearest point of each stored drive that passed here with the ego's heading and goal
  struct Hit
  {
    int32_t drive;
    double distance;
    int64_t point;
  };
  std::vector<Hit> hits;
  const int64_t center_x = cell_index(x);
  const int64_t center_y = cell_index(y);
  for (int64_t cell_x = center_x - 1; cell_x <= center_x + 1; ++cell_x) {
    for (int64_t cell_y = center_y - 1; cell_y <= center_y + 1; ++cell_y) {
      const int64_t key = cell_key(cell_x, cell_y);
      const auto cell = std::lower_bound(cell_key_.begin(), cell_key_.end(), key);
      if (cell == cell_key_.end() || *cell != key) {
        continue;
      }
      const size_t index = static_cast<size_t>(cell - cell_key_.begin());
      for (uint32_t i = cell_start_[index]; i < cell_start_[index + 1]; ++i) {
        const int64_t point = cell_points_[i];
        const double distance = std::hypot(x_[point] - x, y_[point] - y);
        if (!(distance <= constants::CURRENT_LANE_RADIUS_M)) {
          continue;
        }
        const double turn = std::remainder(heading_[point] - yaw, 2.0 * M_PI);
        if (!(std::abs(turn) < constants::CURRENT_LANE_HEADING_RAD)) {
          continue;
        }
        // An unknown goal (NaN) never matches
        const double goal_distance = std::hypot(goal_x_[point] - goal_x, goal_y_[point] - goal_y);
        if (!(goal_distance < constants::CURRENT_LANE_SAME_GOAL_M)) {
          continue;
        }
        hits.push_back({drive_[point], distance, point});
      }
    }
  }
  std::sort(hits.begin(), hits.end(), [](const Hit & a, const Hit & b) {
    if (a.drive != b.drive) {
      return a.drive < b.drive;
    }
    return a.distance != b.distance ? a.distance < b.distance : a.point < b.point;
  });

  // The bundle: the drives that go on for the subgoal distance, with no end or gap before that
  const auto last = static_cast<int64_t>(x_.size()) - 1;
  const auto reach = static_cast<int64_t>(
    std::llround(constants::ROUTE_SUBGOAL_DISTANCE_M / constants::LANE_TRACK_POINT_SPACING_M));
  std::vector<int64_t> bundle;
  for (size_t i = 0; i < hits.size(); ++i) {
    if (i > 0 && hits[i].drive == hits[i - 1].drive) {
      continue;
    }
    const int64_t point = hits[i].point;
    if (point + reach <= last && part_[point + reach] == part_[point]) {
      bundle.push_back(point);
    }
  }
  if (bundle.size() < static_cast<size_t>(constants::CURRENT_LANE_MIN_DRIVES)) {
    return {};
  }

  // The path: at each step the median of the bundle's drives that have a point there
  std::vector<PathPoint> path(
    constants::CURRENT_LANE_PATH_POINTS, PathPoint{not_a_number, not_a_number});
  std::vector<double> step_x;
  std::vector<double> step_y;
  for (int64_t step = 0; step < constants::CURRENT_LANE_PATH_POINTS; ++step) {
    // A step between two track points takes the middle of the two
    const double offset = static_cast<double>(step - constants::CURRENT_LANE_PATH_POINTS_BEHIND) *
                          constants::CURRENT_LANE_PATH_STEP_M /
                          constants::LANE_TRACK_POINT_SPACING_M;
    const auto offset_low = static_cast<int64_t>(std::floor(offset));
    const auto offset_high = static_cast<int64_t>(std::ceil(offset));
    step_x.clear();
    step_y.clear();
    for (const int64_t point : bundle) {
      const int64_t low = point + offset_low;
      const int64_t high = point + offset_high;
      if (low < 0 || high > last || part_[low] != part_[point] || part_[high] != part_[point]) {
        continue;
      }
      step_x.push_back(0.5 * (x_[low] + x_[high]));
      step_y.push_back(0.5 * (y_[low] + y_[high]));
    }
    if (step_x.size() >= static_cast<size_t>(constants::CURRENT_LANE_MIN_DRIVES)) {
      path[step] = {median(step_x), median(step_y)};
    }
  }
  return path;
}

std::optional<xt::xarray<float>> create_route_waypoints_on_current_lane_path(
  const std::vector<PathPoint> & path, const double x, const double y, const double yaw)
{
  const auto at_ego = static_cast<size_t>(constants::CURRENT_LANE_PATH_POINTS_BEHIND);
  if (path.size() <= at_ego || !std::isfinite(path[at_ego][0])) {
    return std::nullopt;
  }
  size_t first = at_ego;
  while (first > 0 && std::isfinite(path[first - 1][0])) {
    --first;
  }
  size_t end = at_ego + 1;
  while (end < path.size() && std::isfinite(path[end][0])) {
    ++end;
  }
  if (end - (at_ego + 1) < static_cast<size_t>(constants::CURRENT_LANE_PATH_MIN_POINTS_AHEAD)) {
    return std::nullopt;
  }
  if (end - first > static_cast<size_t>(NUM_ROUTE_WAYPOINTS)) {
    throw std::invalid_argument(
      "create_route_waypoints_on_current_lane_path: the path has too many points");
  }

  xt::xarray<float> waypoints =
    xt::zeros<float>({static_cast<size_t>(NUM_ROUTE_WAYPOINTS), static_cast<size_t>(POSE_DIM)});
  const double cos_yaw = std::cos(yaw);
  const double sin_yaw = std::sin(yaw);
  double direction_x = 1.0;
  double direction_y = 0.0;
  for (size_t i = first; i < end; ++i) {
    // The heading of a point is the direction to the next one; the last point keeps the heading
    // of the point before it
    if (i + 1 < end) {
      const double step_x = path[i + 1][0] - path[i][0];
      const double step_y = path[i + 1][1] - path[i][1];
      const double length = std::max(std::hypot(step_x, step_y), min_length_m);
      direction_x = step_x / length;
      direction_y = step_y / length;
    }
    const double offset_x = path[i][0] - x;
    const double offset_y = path[i][1] - y;
    const size_t row = i - first;
    waypoints(row, X) = static_cast<float>(offset_x * cos_yaw + offset_y * sin_yaw);
    waypoints(row, Y) = static_cast<float>(-offset_x * sin_yaw + offset_y * cos_yaw);
    waypoints(row, 2) = static_cast<float>(direction_x * cos_yaw + direction_y * sin_yaw);
    waypoints(row, 3) = static_cast<float>(-direction_x * sin_yaw + direction_y * cos_yaw);
  }
  return waypoints;
}

}  // namespace autoware::ml_planner::preprocess
