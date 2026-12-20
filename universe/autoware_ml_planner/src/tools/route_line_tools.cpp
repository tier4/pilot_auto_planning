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

#include "autoware/ml_planner/tools/route_line_tools.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace autoware::ml_planner::tools
{
namespace
{
double distance_to_part(
  const Eigen::Vector2d & point, const Eigen::Vector2d & from, const Eigen::Vector2d & to)
{
  const Eigen::Vector2d step = to - from;
  const double squared_length = step.squaredNorm();
  double t = 0.0;
  if (squared_length > 0.0) {
    t = std::clamp((point - from).dot(step) / squared_length, 0.0, 1.0);
  }
  return (point - (from + t * step)).norm();
}
}  // namespace

CenterlineGrid::CenterlineGrid(
  const std::vector<std::vector<Eigen::Vector2d>> & centerlines, const double cell_m)
: cell_m_(cell_m)
{
  if (!(cell_m > 0.0)) {
    throw std::invalid_argument("CenterlineGrid: the cell size must be above zero");
  }
  for (const std::vector<Eigen::Vector2d> & centerline : centerlines) {
    for (size_t i = 0; i + 1 < centerline.size(); ++i) {
      const Eigen::Vector2d & from = centerline[i];
      const Eigen::Vector2d & to = centerline[i + 1];
      const size_t index = parts_.size();
      parts_.push_back(Part{from, to, std::atan2(to.y() - from.y(), to.x() - from.x())});
      const Cell low = cell_of(std::min(from.x(), to.x()), std::min(from.y(), to.y()));
      const Cell high = cell_of(std::max(from.x(), to.x()), std::max(from.y(), to.y()));
      for (int64_t cx = low.first; cx <= high.first; ++cx) {
        for (int64_t cy = low.second; cy <= high.second; ++cy) {
          cells_[{cx, cy}].push_back(index);
        }
      }
    }
  }
}

CenterlineGrid::Cell CenterlineGrid::cell_of(const double x, const double y) const
{
  return {
    static_cast<int64_t>(std::floor(x / cell_m_)), static_cast<int64_t>(std::floor(y / cell_m_))};
}

double CenterlineGrid::distance(const double x, const double y, const double max_m) const
{
  return nearest(x, y, max_m, [](const Part &) { return true; });
}

double CenterlineGrid::distance_in_direction(
  const double x, const double y, const double yaw, const double max_heading_rad,
  const double max_m) const
{
  return nearest(x, y, max_m, [yaw, max_heading_rad](const Part & part) {
    return std::abs(std::remainder(part.yaw - yaw, 2.0 * M_PI)) <= max_heading_rad;
  });
}

double CenterlineGrid::nearest(
  const double x, const double y, const double max_m,
  const std::function<bool(const Part &)> & use) const
{
  const Eigen::Vector2d point(x, y);
  const Cell center = cell_of(x, y);
  double best = std::numeric_limits<double>::infinity();
  // After ring r every part within r cells of the point has been seen
  for (int64_t ring = 0;; ++ring) {
    for (int64_t cx = center.first - ring; cx <= center.first + ring; ++cx) {
      for (int64_t cy = center.second - ring; cy <= center.second + ring; ++cy) {
        if (std::max(std::abs(cx - center.first), std::abs(cy - center.second)) != ring) {
          continue;
        }
        const auto itr = cells_.find({cx, cy});
        if (itr == cells_.end()) {
          continue;
        }
        for (const size_t index : itr->second) {
          const Part & part = parts_[index];
          if (use(part)) {
            best = std::min(best, distance_to_part(point, part.from, part.to));
          }
        }
      }
    }
    const double covered_m = static_cast<double>(ring) * cell_m_;
    if (best <= covered_m || covered_m >= max_m) {
      break;
    }
  }
  return std::min(best, max_m);
}

LaneCheck check_line_against_lanes(
  const preprocess::RouteLine & line, const CenterlineGrid & lanes, const double tolerance_m,
  const double min_stretch_m, const double max_distance_m, const double max_heading_rad)
{
  LaneCheck check;
  const size_t num_points = line.points.size();
  if (num_points < 2) {
    return check;
  }
  check.length_m = line.arc.back();
  std::vector<double> distances(num_points);
  std::vector<bool> within(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    // The direction of the part that starts at the point (of the last part at the line end)
    const size_t part = std::min(i, num_points - 2);
    const double yaw = std::atan2(
      line.points[part + 1].y() - line.points[part].y(),
      line.points[part + 1].x() - line.points[part].x());
    distances[i] = lanes.distance_in_direction(
      line.points[i].x(), line.points[i].y(), yaw, max_heading_rad, max_distance_m);
    within[i] = distances[i] <= tolerance_m;
    check.largest_distance_m = std::max(check.largest_distance_m, distances[i]);
  }
  double within_m = 0.0;
  for (size_t i = 0; i + 1 < num_points; ++i) {
    const double ends_within = (within[i] ? 0.5 : 0.0) + (within[i + 1] ? 0.5 : 0.0);
    within_m += ends_within * (line.arc[i + 1] - line.arc[i]);
  }
  check.share_within = check.length_m > 0.0 ? within_m / check.length_m : 0.0;

  for (size_t first = 0; first < num_points;) {
    if (within[first]) {
      ++first;
      continue;
    }
    size_t last = first;
    while (last + 1 < num_points && !within[last + 1]) {
      ++last;
    }
    OutsideStretch stretch;
    stretch.start_arc_m = line.arc[first];
    stretch.end_arc_m = line.arc[last];
    const double middle_arc = 0.5 * (stretch.start_arc_m + stretch.end_arc_m);
    size_t middle = first;
    for (size_t i = first; i <= last; ++i) {
      stretch.largest_distance_m = std::max(stretch.largest_distance_m, distances[i]);
      if (std::abs(line.arc[i] - middle_arc) < std::abs(line.arc[middle] - middle_arc)) {
        middle = i;
      }
    }
    stretch.middle = line.points[middle].head<2>();
    if (stretch.end_arc_m - stretch.start_arc_m >= min_stretch_m) {
      check.outside.push_back(stretch);
    }
    first = last + 1;
  }
  return check;
}

std::vector<Eigen::Vector3d> line_from_positions(
  const std::vector<Eigen::Vector3d> & positions, const double min_step_m, const double smoothing_m,
  const double spacing_m)
{
  std::vector<Eigen::Vector3d> kept;
  for (const Eigen::Vector3d & position : positions) {
    if (!position.allFinite()) {
      throw std::invalid_argument("line_from_positions: a position is not finite");
    }
    if (kept.empty() || (position - kept.back()).head<2>().norm() >= min_step_m) {
      kept.push_back(position);
    }
  }
  if (kept.size() < 2) {
    return {};
  }
  std::vector<double> arc(kept.size(), 0.0);
  for (size_t i = 1; i < kept.size(); ++i) {
    arc[i] = arc[i - 1] + (kept[i] - kept[i - 1]).head<2>().norm();
  }
  // Moving average over smoothing_m of arc centred on each point
  const double half_window = 0.5 * smoothing_m;
  std::vector<Eigen::Vector3d> smoothed(kept.size());
  size_t low = 0;
  size_t high = 0;
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < kept.size(); ++i) {
    while (high < kept.size() && arc[high] <= arc[i] + half_window) {
      sum += kept[high];
      ++high;
    }
    while (arc[low] < arc[i] - half_window) {
      sum -= kept[low];
      ++low;
    }
    smoothed[i] = sum / static_cast<double>(high - low);
  }
  return preprocess::densify_line(smoothed, spacing_m);
}

preprocess::StoredRoute stored_route_from_positions(const std::vector<Eigen::Vector3d> & positions)
{
  const std::vector<Eigen::Vector3d> line = line_from_positions(positions);
  if (line.size() < 2) {
    throw std::invalid_argument("the drive is shorter than two points 0.5 m apart");
  }
  return preprocess::make_stored_route(
    positions.front().x(), positions.front().y(), positions.back().x(), positions.back().y(), line);
}

std::string map_projector_info_file(const std::string & map_file, const std::string & given_file)
{
  const std::string file =
    given_file.empty()
      ? (std::filesystem::path(map_file).parent_path() / "map_projector_info.yaml").string()
      : given_file;
  if (!std::filesystem::exists(file)) {
    throw std::runtime_error(
      "map projector info '" + file +
      "' is missing: give the map's map_projector_info.yaml with --map-projector-info");
  }
  return file;
}

double distance_to_line(const std::vector<Eigen::Vector3d> & line, const double x, const double y)
{
  const Eigen::Vector2d point(x, y);
  if (line.size() == 1) {
    return (line.front().head<2>() - point).norm();
  }
  double nearest = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i + 1 < line.size(); ++i) {
    nearest = std::min(nearest, distance_to_part(point, line[i].head<2>(), line[i + 1].head<2>()));
  }
  return nearest;
}

std::string route_ends_off_the_lanelets(
  const std::vector<Eigen::Vector3d> & first_centerline,
  const std::vector<Eigen::Vector3d> & last_centerline, const Eigen::Vector2d & start,
  const Eigen::Vector2d & goal, const double max_distance_m)
{
  const double start_distance = distance_to_line(first_centerline, start.x(), start.y());
  const double goal_distance = distance_to_line(last_centerline, goal.x(), goal.y());
  if (start_distance <= max_distance_m && goal_distance <= max_distance_m) {
    return "";
  }
  std::ostringstream text;
  text << "the start is " << start_distance << " m from the first route lanelet and the goal "
       << goal_distance << " m from the last one (at most " << max_distance_m
       << " m): the map projection or the route does not fit the map";
  return text.str();
}

void require_known_options(
  const std::string & command, const std::map<std::string, std::string> & options)
{
  // The options each sub-command reads (map loading: map, map-projector-info,
  // center-line-resolution)
  static const std::map<std::string, std::set<std::string>> known = {
    {"export", {"map", "routes", "out", "map-projector-info", "center-line-resolution"}},
    {"check",
     {"map", "routes", "stored", "route", "poses", "out", "map-projector-info",
      "center-line-resolution"}},
    {"check-map", {"stored-routes", "map", "out", "map-projector-info", "center-line-resolution"}},
    {"from-poses", {"poses", "out", "name"}}};
  const auto itr = known.find(command);
  if (itr == known.end()) {
    throw std::invalid_argument("unknown command '" + command + "'");
  }
  for (const auto & option : options) {
    if (itr->second.count(option.first) == 0) {
      throw std::invalid_argument("unknown option: --" + option.first);
    }
  }
}

}  // namespace autoware::ml_planner::tools
