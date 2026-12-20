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

// Tool for the stored route file of the planner node (stored_routes_file).
//
//   export      Write the stored route file of a map from the preferred lanelets of its routes.
//   check       Compare the route_waypoints input of a stored route with the one of the lanelet
//               route on recorded ego poses.
//   check-map   Find the stretches of the stored routes that are further than the route line
//               tolerance from every road lanelet centre line of about the same direction in a
//               map (after a map update).
//   from-poses  Write a stored route file with the line of one recorded drive, without a map.
//
// The map is loaded as the map loader does (projection of the map's map_projector_info.yaml,
// centerlines from the waypoints or resampled at the centerline resolution), so the lines equal the
// ones the node builds from the map topic.
//
// Routes file (JSON):
//   {"map_version": "<text>",
//    "routes": [{"name": "<text>", "start": {"x": 0.0, "y": 0.0}, "goal": {"x": 0.0, "y": 0.0},
//                "preferred_lanelet_ids": [1, 2, 3]}]}
// start and goal are the positions of the route message in the map frame, in meters.
//
// Poses file (CSV, one header line): x,y,z,qx,qy,qz,qw of the ego in the map frame, in driving
// order.

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/items/map.hpp"
#include "autoware/ml_planner/preprocessing/items/route_line.hpp"
#include "autoware/ml_planner/tools/route_line_tools.hpp"
#include "autoware/ml_planner/utils/utils.hpp"

#include <autoware/geography_utils/lanelet2_projector.hpp>
#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware/map_projection_loader/map_projection_loader.hpp>
#include <autoware_lanelet2_extension/utility/query.hpp>
#include <autoware_lanelet2_extension/utility/utilities.hpp>
#include <nlohmann/json.hpp>
#include <xtensor/xnpy.hpp>

#include <autoware_map_msgs/msg/map_projector_info.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <geometry_msgs/msg/pose.hpp>

#include <lanelet2_io/Io.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using autoware::ml_planner::preprocess::LaneSegmentContext;
using autoware::ml_planner::preprocess::StoredRoute;
using autoware_planning_msgs::msg::LaneletRoute;

const char * const usage =
  "usage:\n"
  "  autoware_ml_planner_stored_route_tool export --map <lanelet2_map.osm>\n"
  "      --routes <routes.json> --out <stored_routes.npy>\n"
  "      [--map-projector-info <yaml>] [--center-line-resolution <m>]\n"
  "  autoware_ml_planner_stored_route_tool check --map <lanelet2_map.osm>\n"
  "      --routes <routes.json> --stored <stored_routes.npy> --route <name> --poses <poses.csv>\n"
  "      --out <result.csv> [--map-projector-info <yaml>]\n"
  "      [--center-line-resolution <m>]\n"
  "  autoware_ml_planner_stored_route_tool check-map --stored-routes <stored_routes.npy>\n"
  "      --map <lanelet2_map.osm> [--out <stretches.csv>]\n"
  "      [--map-projector-info <yaml>] [--center-line-resolution <m>]\n"
  "  autoware_ml_planner_stored_route_tool from-poses --poses <poses.csv> --out "
  "<stored_routes.npy>\n"
  "      [--name <text>]\n"
  "--map-projector-info: the map's projection, default map_projector_info.yaml next to the map\n"
  "exit code: 0 done (check-map: no stretch outside), 1 check-map found stretches outside, 2 "
  "error\n";

struct RouteEntry
{
  std::string name;
  LaneletRoute route;
};

std::map<std::string, std::string> parse_options(const int argc, char ** argv)
{
  std::map<std::string, std::string> options;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    if (key.rfind("--", 0) != 0) {
      throw std::invalid_argument("unexpected argument '" + key + "'");
    }
    if (!options.emplace(key.substr(2), argv[i + 1]).second) {
      throw std::invalid_argument("option " + key + " is given twice");
    }
  }
  if (argc % 2 != 0) {
    throw std::invalid_argument("the last option has no value");
  }
  return options;
}

std::string required(const std::map<std::string, std::string> & options, const std::string & key)
{
  const auto itr = options.find(key);
  if (itr == options.end()) {
    throw std::invalid_argument("missing option --" + key);
  }
  return itr->second;
}

// The map as the node gets it from the map topic, with the projection of its
// map_projector_info.yaml as the map projection loader reads it
std::shared_ptr<const lanelet::LaneletMap> load_map(
  const std::map<std::string, std::string> & options)
{
  const std::string file = required(options, "map");
  const std::string info_file = autoware::ml_planner::tools::map_projector_info_file(
    file, options.count("map-projector-info") ? options.at("map-projector-info") : "");
  const double center_line_resolution =
    options.count("center-line-resolution") ? std::stod(options.at("center-line-resolution")) : 5.0;
  if (!(center_line_resolution > 0.0)) {
    throw std::invalid_argument("--center-line-resolution must be above zero");
  }
  const autoware_map_msgs::msg::MapProjectorInfo projector_info =
    autoware::map_projection_loader::load_info_from_yaml(info_file);
  std::cout << "map " << file << ": projection " << projector_info.projector_type
            << (projector_info.mgrs_grid.empty() ? "" : " " + projector_info.mgrs_grid) << " ("
            << info_file << ")" << std::endl;
  const std::unique_ptr<lanelet::Projector> projector =
    autoware::geography_utils::get_lanelet2_projector(projector_info);
  lanelet::ErrorMessages errors;
  const lanelet::LaneletMapPtr map = lanelet::load(file, *projector, &errors);
  if (!errors.empty()) {
    throw std::runtime_error("map '" + file + "': " + errors.front());
  }
  lanelet::utils::overwriteLaneletsCenterlineWithWaypoints(map, center_line_resolution, false);
  return autoware::experimental::lanelet2_utils::from_autoware_map_msgs(
    autoware::experimental::lanelet2_utils::to_autoware_map_msgs(map));
}

nlohmann::json load_json(const std::string & file)
{
  std::ifstream stream(file);
  if (!stream) {
    throw std::runtime_error("cannot open '" + file + "'");
  }
  return nlohmann::json::parse(stream);
}

std::vector<RouteEntry> read_routes(const nlohmann::json & document)
{
  std::vector<RouteEntry> entries;
  for (const nlohmann::json & item : document.at("routes")) {
    RouteEntry entry;
    entry.name = item.at("name").get<std::string>();
    entry.route.start_pose.position.x = item.at("start").at("x").get<double>();
    entry.route.start_pose.position.y = item.at("start").at("y").get<double>();
    entry.route.goal_pose.position.x = item.at("goal").at("x").get<double>();
    entry.route.goal_pose.position.y = item.at("goal").at("y").get<double>();
    for (const nlohmann::json & id : item.at("preferred_lanelet_ids")) {
      autoware_planning_msgs::msg::LaneletSegment segment;
      segment.preferred_primitive.id = id.get<int64_t>();
      segment.primitives.push_back(segment.preferred_primitive);
      entry.route.segments.push_back(segment);
    }
    entries.push_back(entry);
  }
  return entries;
}

// The largest distance between two neighboring points of the route's line: a large value is a
// place where two lanelets of the list do not follow each other
double largest_step(const std::vector<Eigen::Vector3d> & line)
{
  double largest = 0.0;
  for (size_t i = 1; i < line.size(); ++i) {
    largest =
      std::max(largest, std::hypot(line[i].x() - line[i - 1].x(), line[i].y() - line[i - 1].y()));
  }
  return largest;
}

StoredRoute make_route(
  const LaneSegmentContext & context, const RouteEntry & entry, double & largest_step_m)
{
  // A lanelet that is not in this map would leave a hole in the line that nobody sees
  std::string missing;
  std::vector<std::vector<Eigen::Vector3d>> centerlines;
  for (const autoware_planning_msgs::msg::LaneletSegment & segment : entry.route.segments) {
    LaneletRoute one_lanelet;
    one_lanelet.segments.push_back(segment);
    centerlines.push_back(context.create_route_line(one_lanelet));
    if (centerlines.back().empty()) {
      missing += " " + std::to_string(segment.preferred_primitive.id);
    }
  }
  if (!missing.empty()) {
    throw std::runtime_error(
      "route '" + entry.name +
      "': lanelets that are not in the map (another map version?):" + missing);
  }
  if (centerlines.empty()) {
    throw std::runtime_error("route '" + entry.name + "' has no lanelet");
  }
  const std::string off = autoware::ml_planner::tools::route_ends_off_the_lanelets(
    centerlines.front(), centerlines.back(),
    {entry.route.start_pose.position.x, entry.route.start_pose.position.y},
    {entry.route.goal_pose.position.x, entry.route.goal_pose.position.y});
  if (!off.empty()) {
    throw std::runtime_error("route '" + entry.name + "': " + off);
  }
  const std::vector<Eigen::Vector3d> route_line = context.create_route_line(entry.route);
  largest_step_m = largest_step(route_line);
  const std::vector<Eigen::Vector3d> line = autoware::ml_planner::preprocess::densify_line(
    route_line, autoware::ml_planner::constants::STORED_ROUTE_POINT_SPACING_M);
  try {
    return autoware::ml_planner::preprocess::make_stored_route(
      entry.route.start_pose.position.x, entry.route.start_pose.position.y,
      entry.route.goal_pose.position.x, entry.route.goal_pose.position.y, line);
  } catch (const std::invalid_argument & error) {
    throw std::runtime_error("route '" + entry.name + "': " + error.what());
  }
}

// Write the stored route file and its .json summary next to it
void write_route_file(
  const std::string & out, const std::vector<StoredRoute> & routes, const nlohmann::json & summary)
{
  xt::dump_npy(out, autoware::ml_planner::preprocess::pack_stored_route_table(routes));
  // Read the file back, so a file that the node would refuse is found here
  const size_t read_back = autoware::ml_planner::preprocess::load_stored_routes(out).size();
  if (read_back != routes.size()) {
    throw std::runtime_error("the written file gives another number of routes");
  }
  const std::string summary_file =
    (out.size() > 4 && out.substr(out.size() - 4) == ".npy" ? out.substr(0, out.size() - 4) : out) +
    ".json";
  std::ofstream summary_out(summary_file);
  summary_out << summary.dump(1) << std::endl;
  if (!summary_out) {
    throw std::runtime_error("cannot write '" + summary_file + "'");
  }
  std::cout << "wrote " << out << " (" << routes.size() << " routes) and " << summary_file
            << std::endl;
}

int export_routes(const std::map<std::string, std::string> & options)
{
  const std::string out = required(options, "out");
  const nlohmann::json document = load_json(required(options, "routes"));
  const std::vector<RouteEntry> entries = read_routes(document);
  const LaneSegmentContext context(load_map(options));

  std::vector<StoredRoute> routes;
  nlohmann::json summary;
  summary["map_version"] = document.value("map_version", "");
  summary["max_point_spacing_m"] = autoware::ml_planner::constants::STORED_ROUTE_POINT_SPACING_M;
  summary["routes"] = nlohmann::json::array();
  for (const RouteEntry & entry : entries) {
    double largest_step_m = 0.0;
    const StoredRoute route = make_route(context, entry, largest_step_m);
    const Eigen::Vector3d & end = route.line.points.back();
    nlohmann::json item;
    item["name"] = entry.name;
    item["start"] = {{"x", route.start_x}, {"y", route.start_y}};
    item["goal"] = {{"x", route.goal_x}, {"y", route.goal_y}};
    item["points"] = route.line.points.size();
    item["length_m"] = route.line.arc.back();
    item["lanelets"] = entry.route.segments.size();
    item["line_end_to_goal_m"] = std::hypot(end.x() - route.goal_x, end.y() - route.goal_y);
    item["largest_step_m"] = largest_step_m;
    summary["routes"].push_back(item);
    std::cout << "route '" << entry.name << "': " << route.line.points.size() << " points, "
              << std::fixed << std::setprecision(1) << route.line.arc.back()
              << " m, largest step between lanelets " << largest_step_m << " m" << std::endl;
    routes.push_back(route);
  }
  write_route_file(out, routes, summary);
  return 0;
}

std::vector<geometry_msgs::msg::Pose> read_poses(const std::string & file)
{
  std::ifstream stream(file);
  if (!stream) {
    throw std::runtime_error("cannot open '" + file + "'");
  }
  std::vector<geometry_msgs::msg::Pose> poses;
  std::string line;
  std::getline(stream, line);  // header
  while (std::getline(stream, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream cells(line);
    std::string cell;
    std::vector<double> values;
    while (std::getline(cells, cell, ',')) {
      values.push_back(std::stod(cell));
    }
    if (values.size() < 7) {
      throw std::runtime_error("poses file: a line has fewer than 7 values");
    }
    geometry_msgs::msg::Pose pose;
    pose.position.x = values[0];
    pose.position.y = values[1];
    pose.position.z = values[2];
    pose.orientation.x = values[3];
    pose.orientation.y = values[4];
    pose.orientation.z = values[5];
    pose.orientation.w = values[6];
    poses.push_back(pose);
  }
  return poses;
}

// Largest distance in x and y between the valid rows of two route_waypoints inputs, per row; rows
// valid in only one of them count in mismatched_rows
double route_line_difference(
  const xt::xarray<float> & a, const xt::xarray<float> & b, std::vector<double> & row_max,
  size_t & mismatched_rows)
{
  namespace ml_planner = autoware::ml_planner;
  double largest = 0.0;
  for (int64_t k = 0; k < ml_planner::NUM_ROUTE_WAYPOINTS; ++k) {
    // A valid row has a unit direction, a zero row has none
    const bool a_valid =
      std::hypot(
        a(k, ml_planner::ROUTE_WAYPOINT_IDX_COS), a(k, ml_planner::ROUTE_WAYPOINT_IDX_SIN)) > 0.5F;
    const bool b_valid =
      std::hypot(
        b(k, ml_planner::ROUTE_WAYPOINT_IDX_COS), b(k, ml_planner::ROUTE_WAYPOINT_IDX_SIN)) > 0.5F;
    if (a_valid != b_valid) {
      ++mismatched_rows;
    }
    if (!a_valid || !b_valid) {
      continue;
    }
    const double difference = std::hypot(
      static_cast<double>(a(k, ml_planner::X)) - static_cast<double>(b(k, ml_planner::X)),
      static_cast<double>(a(k, ml_planner::Y)) - static_cast<double>(b(k, ml_planner::Y)));
    const auto row = static_cast<size_t>(k);
    row_max[row] = std::max(row_max[row], difference);
    largest = std::max(largest, difference);
  }
  return largest;
}

int check_route(const std::map<std::string, std::string> & options)
{
  namespace ml_planner = autoware::ml_planner;
  namespace preprocess = autoware::ml_planner::preprocess;
  namespace utils = autoware::ml_planner::utils;
  const std::string name = required(options, "route");
  const std::vector<RouteEntry> entries = read_routes(load_json(required(options, "routes")));
  const auto entry = std::find_if(
    entries.begin(), entries.end(), [&](const RouteEntry & e) { return e.name == name; });
  if (entry == entries.end()) {
    throw std::runtime_error("route '" + name + "' is not in the routes file");
  }
  const LaneSegmentContext context(load_map(options));
  const std::vector<StoredRoute> stored_routes =
    preprocess::load_stored_routes(required(options, "stored"));
  const std::vector<geometry_msgs::msg::Pose> poses = read_poses(required(options, "poses"));
  if (poses.empty()) {
    throw std::runtime_error("the poses file has no pose");
  }

  // The two lines as the node chooses them for this route message: the stored route picked at
  // the first pose, and the line of the route's lanelets
  const geometry_msgs::msg::Point & start = entry->route.start_pose.position;
  const geometry_msgs::msg::Point & goal = entry->route.goal_pose.position;
  const geometry_msgs::msg::Pose & first_pose = poses.front();
  const std::optional<preprocess::StoredRoutePick> pick = preprocess::pick_stored_route(
    stored_routes, start.x, start.y, goal.x, goal.y, first_pose.position.x, first_pose.position.y,
    utils::yaw_from_quaternion(first_pose.orientation));
  if (!pick) {
    throw std::runtime_error("no stored route fits route '" + name + "' at the first pose");
  }
  preprocess::RouteLineFollower stored(stored_routes[pick->route].line);
  preprocess::RouteLineFollower lanelet(
    preprocess::make_route_line(context.create_route_line(entry->route)));
  std::cout << "stored route " << pick->route << " (picked by "
            << (pick->by_start ? "start and goal" : "goal and ego place") << ")" << std::endl;

  std::ofstream out(required(options, "out"));
  out << "pose,stored_arc_m,stored_distance_m,stored_whole_line_search,lanelet_arc_m,"
         "lanelet_distance_m,lanelet_whole_line_search,max_difference_m\n";
  out << std::fixed << std::setprecision(4);
  std::vector<double> differences;
  std::vector<double> row_max(static_cast<size_t>(ml_planner::NUM_ROUTE_WAYPOINTS), 0.0);
  size_t mismatched_rows = 0;
  size_t whole_line_searches = 0;
  double largest_line_distance = 0.0;
  for (size_t i = 0; i < poses.size(); ++i) {
    const geometry_msgs::msg::Pose & pose = poses[i];
    const Eigen::Matrix4d map_to_ego = utils::inverse(utils::pose_to_matrix4d(pose));
    const double yaw = utils::yaw_from_quaternion(pose.orientation);
    stored.update(pose.position.x, pose.position.y, yaw);
    lanelet.update(pose.position.x, pose.position.y, yaw);
    const preprocess::RouteLineStatus & stored_status = stored.status();
    const preprocess::RouteLineStatus & lanelet_status = lanelet.status();
    const double difference = route_line_difference(
      preprocess::create_route_waypoints(stored.line(), stored_status.arc_m, map_to_ego),
      preprocess::create_route_waypoints(lanelet.line(), lanelet_status.arc_m, map_to_ego), row_max,
      mismatched_rows);
    differences.push_back(difference);
    whole_line_searches += stored_status.searched_whole_line ? 1 : 0;
    largest_line_distance = std::max(largest_line_distance, stored_status.distance_m);
    out << i << "," << stored_status.arc_m << "," << stored_status.distance_m << ","
        << (stored_status.searched_whole_line ? 1 : 0) << "," << lanelet_status.arc_m << ","
        << lanelet_status.distance_m << "," << (lanelet_status.searched_whole_line ? 1 : 0) << ","
        << difference << "\n";
  }

  std::cout << "poses " << poses.size() << ", whole-line searches on the stored line "
            << whole_line_searches << ", rows valid in only one of the two inputs "
            << mismatched_rows << std::endl;
  std::sort(differences.begin(), differences.end());
  std::cout << std::fixed << std::setprecision(4) << "largest row difference per pose [m]: median "
            << differences[differences.size() / 2] << ", 99 % "
            << differences[(differences.size() - 1) * 99 / 100] << ", max " << differences.back()
            << std::endl;
  std::cout << "largest difference per row over all poses [m]:";
  for (const double value : row_max) {
    std::cout << " " << value;
  }
  std::cout << std::endl;
  std::cout << "largest distance of the ego from the stored line [m]: " << largest_line_distance
            << std::endl;
  return 0;
}
int check_map(const std::map<std::string, std::string> & options)
{
  namespace tools = autoware::ml_planner::tools;
  const std::string map_file = required(options, "map");
  const std::vector<StoredRoute> routes =
    autoware::ml_planner::preprocess::load_stored_routes(required(options, "stored-routes"));
  const std::shared_ptr<const lanelet::LaneletMap> map = load_map(options);
  const double tolerance_m = autoware::ml_planner::ROUTE_WAYPOINT_TOLERANCE_M;

  std::vector<std::vector<Eigen::Vector2d>> centerlines;
  for (const lanelet::ConstLanelet & lanelet :
       lanelet::utils::query::roadLanelets(lanelet::utils::query::laneletLayer(map))) {
    std::vector<Eigen::Vector2d> centerline;
    for (const lanelet::ConstPoint3d & point : lanelet.centerline()) {
      centerline.emplace_back(point.x(), point.y());
    }
    centerlines.push_back(centerline);
  }
  const tools::CenterlineGrid lanes(centerlines);
  std::cout << "map " << map_file << ": " << centerlines.size() << " road lanelets; "
            << routes.size() << " stored routes" << std::endl;

  std::ofstream out;
  if (options.count("out")) {
    out.open(options.at("out"));
    if (!out) {
      throw std::runtime_error("cannot write '" + options.at("out") + "'");
    }
    out << "route,start_arc_m,end_arc_m,largest_distance_m,middle_x,middle_y\n";
    out << std::fixed << std::setprecision(3);
  }
  size_t stretches = 0;
  std::cout << std::fixed << std::setprecision(1);
  std::cout << "Tested: each stored line point lies within " << tolerance_m
            << " m (ROUTE_WAYPOINT_TOLERANCE_M) of a road lanelet centre line of its direction"
            << std::endl;
  for (size_t r = 0; r < routes.size(); ++r) {
    const StoredRoute & route = routes[r];
    const tools::LaneCheck check = tools::check_line_against_lanes(route.line, lanes, tolerance_m);
    std::cout << "route " << r << ": " << check.length_m << " m, " << 100.0 * check.share_within
              << " % within " << tolerance_m << " m of a lane centre line, largest distance "
              << std::setprecision(2) << check.largest_distance_m << " m" << std::setprecision(1)
              << std::endl;
    if (check.outside.empty()) {
      std::cout << "  OK: the route can stay as it is." << std::endl;
      continue;
    }
    for (const tools::OutsideStretch & stretch : check.outside) {
      std::cout << "  OFF THE LANES from " << stretch.start_arc_m << " m to " << stretch.end_arc_m
                << " m along the line (up to " << std::setprecision(2) << stretch.largest_distance_m
                << std::setprecision(1) << " m from every lane centre line, around map x "
                << stretch.middle.x() << ", y " << stretch.middle.y() << ")" << std::endl;
      if (out.is_open()) {
        out << r << "," << stretch.start_arc_m << "," << stretch.end_arc_m << ","
            << stretch.largest_distance_m << "," << stretch.middle.x() << "," << stretch.middle.y()
            << "\n";
      }
    }
    std::cout << "  TO DO: the line and the lanes of this map differ there (the map changed, or "
                 "the drive left the lane centre). Export this route again from its lanelets on "
                 "this map (export) and run check-map again."
              << std::endl;
    stretches += check.outside.size();
  }
  if (stretches == 0) {
    std::cout << "OK: every stored route fits this map." << std::endl;
  } else {
    std::cout << "NOT OK: " << stretches
              << " stretches are off the lanes; do not use this stored route file with this map "
                 "until the routes above are exported again."
              << std::endl;
  }
  return stretches == 0 ? 0 : 1;
}

// Positions of a CSV with a header line and x, y, z as its first three columns
std::vector<Eigen::Vector3d> read_positions(const std::string & file)
{
  std::ifstream stream(file);
  if (!stream) {
    throw std::runtime_error("cannot open '" + file + "'");
  }
  std::vector<Eigen::Vector3d> positions;
  std::string line;
  std::getline(stream, line);  // header
  while (std::getline(stream, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream cells(line);
    std::string cell;
    std::vector<double> values;
    while (values.size() < 3 && std::getline(cells, cell, ',')) {
      values.push_back(std::stod(cell));
    }
    if (values.size() < 3) {
      throw std::runtime_error("poses file: a line has fewer than 3 values");
    }
    positions.emplace_back(values[0], values[1], values[2]);
  }
  return positions;
}

int from_poses(const std::map<std::string, std::string> & options)
{
  const std::string poses_file = required(options, "poses");
  const std::string out = required(options, "out");
  const std::string name = options.count("name") ? options.at("name") : poses_file;
  const std::vector<Eigen::Vector3d> positions = read_positions(poses_file);
  if (positions.empty()) {
    throw std::runtime_error("the poses file has no pose");
  }
  const StoredRoute route = autoware::ml_planner::tools::stored_route_from_positions(positions);

  nlohmann::json summary;
  summary["map_version"] = "";
  summary["source"] = "recorded drive";
  summary["max_point_spacing_m"] = autoware::ml_planner::constants::STORED_ROUTE_POINT_SPACING_M;
  const Eigen::Vector3d & end = route.line.points.back();
  nlohmann::json item;
  item["name"] = name;
  item["start"] = {{"x", route.start_x}, {"y", route.start_y}};
  item["goal"] = {{"x", route.goal_x}, {"y", route.goal_y}};
  item["poses"] = positions.size();
  item["points"] = route.line.points.size();
  item["length_m"] = route.line.arc.back();
  item["line_end_to_goal_m"] = std::hypot(end.x() - route.goal_x, end.y() - route.goal_y);
  summary["routes"] = nlohmann::json::array({item});
  std::cout << "route '" << name << "': " << positions.size() << " poses, "
            << route.line.points.size() << " points, " << std::fixed << std::setprecision(1)
            << route.line.arc.back() << " m" << std::endl;
  write_route_file(out, {route}, summary);
  return 0;
}
}  // namespace

int main(int argc, char ** argv)
{
  try {
    if (argc < 2) {
      throw std::invalid_argument("missing command");
    }
    const std::string command = argv[1];
    const std::map<std::string, std::string> options = parse_options(argc, argv);
    autoware::ml_planner::tools::require_known_options(command, options);
    if (command == "export") {
      return export_routes(options);
    }
    if (command == "check") {
      return check_route(options);
    }
    if (command == "check-map") {
      return check_map(options);
    }
    if (command == "from-poses") {
      return from_poses(options);
    }
    throw std::invalid_argument("unknown command '" + command + "'");
  } catch (const std::invalid_argument & error) {
    std::cerr << error.what() << "\n" << usage;
    return 2;
  } catch (const std::exception & error) {
    std::cerr << "error: " << error.what() << std::endl;
    return 2;
  }
}
