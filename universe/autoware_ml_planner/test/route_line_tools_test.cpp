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

#include "autoware/ml_planner/preprocessing/items/route_line.hpp"

#include <Eigen/Dense>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace autoware::ml_planner::test
{
using autoware::ml_planner::preprocess::densify_line;
using autoware::ml_planner::preprocess::make_route_line;
using autoware::ml_planner::preprocess::RouteLine;
using autoware::ml_planner::preprocess::StoredRoute;
using autoware::ml_planner::tools::CenterlineGrid;
using autoware::ml_planner::tools::check_line_against_lanes;
using autoware::ml_planner::tools::distance_to_line;
using autoware::ml_planner::tools::LaneCheck;
using autoware::ml_planner::tools::line_from_positions;
using autoware::ml_planner::tools::map_projector_info_file;
using autoware::ml_planner::tools::require_known_options;
using autoware::ml_planner::tools::route_ends_off_the_lanelets;
using autoware::ml_planner::tools::stored_route_from_positions;

namespace
{
// Two lanes on y = 0, from x = 0 to 100 and from x = 150 to 200, and a lane on y = 3.5 near x = 300
CenterlineGrid make_lanes()
{
  return CenterlineGrid(
    {{{0.0, 0.0}, {50.0, 0.0}, {100.0, 0.0}},
     {{150.0, 0.0}, {200.0, 0.0}},
     {{290.0, 3.5}, {310.0, 3.5}}});
}

RouteLine straight_line(const double from_x, const double to_x)
{
  return make_route_line(
    densify_line({Eigen::Vector3d(from_x, 0.0, 0.0), Eigen::Vector3d(to_x, 0.0, 0.0)}, 0.5));
}
}  // namespace

TEST(RouteLineToolsTest, GridGivesTheDistanceToTheNearestCentreLine)
{
  const CenterlineGrid lanes = make_lanes();
  EXPECT_NEAR(lanes.distance(40.0, 2.0, 100.0), 2.0, 1e-9);
  EXPECT_NEAR(lanes.distance(125.0, 0.0, 100.0), 25.0, 1e-9);
  EXPECT_NEAR(lanes.distance(300.0, 0.0, 100.0), 3.5, 1e-9);
  // Further than the limit: the limit
  EXPECT_NEAR(lanes.distance(1000.0, 1000.0, 50.0), 50.0, 1e-9);
}

TEST(RouteLineToolsTest, CentreLineOfAnotherDirectionDoesNotCount)
{
  // One lane along y through x = 50, crossing a line along x
  const CenterlineGrid lanes({{{50.0, -20.0}, {50.0, 20.0}}});
  EXPECT_NEAR(lanes.distance(50.0, 0.0, 100.0), 0.0, 1e-9);
  EXPECT_NEAR(lanes.distance_in_direction(50.0, 0.0, 0.0, M_PI / 6.0, 100.0), 100.0, 1e-9);
  EXPECT_NEAR(lanes.distance_in_direction(50.0, 0.0, M_PI / 2.0, M_PI / 6.0, 100.0), 0.0, 1e-9);
  // An oncoming lane does not count either
  EXPECT_NEAR(lanes.distance_in_direction(50.0, 0.0, -M_PI / 2.0, M_PI / 6.0, 100.0), 100.0, 1e-9);
  const LaneCheck check = check_line_against_lanes(straight_line(40.0, 60.0), lanes);
  EXPECT_NEAR(check.share_within, 0.0, 1e-9);
}

TEST(RouteLineToolsTest, LineOutsideTheLanesGivesOneStretch)
{
  const LaneCheck check = check_line_against_lanes(straight_line(0.0, 200.0), make_lanes(), 0.5);
  EXPECT_NEAR(check.length_m, 200.0, 1e-9);
  ASSERT_EQ(check.outside.size(), 1U);
  // Points at x = 100.5 and 149.5 are 0.5 m from a lane, within the tolerance
  EXPECT_NEAR(check.outside[0].start_arc_m, 101.0, 1e-9);
  EXPECT_NEAR(check.outside[0].end_arc_m, 149.0, 1e-9);
  EXPECT_NEAR(check.outside[0].largest_distance_m, 25.0, 1e-9);
  EXPECT_NEAR(check.outside[0].middle.x(), 125.0, 1e-9);
  EXPECT_NEAR(check.largest_distance_m, 25.0, 1e-9);
  // 48 m between outside points and two 0.5 m parts with one end outside
  EXPECT_NEAR(check.share_within, (200.0 - 48.0 - 0.5) / 200.0, 1e-9);
  // With a tolerance of 30 m the whole line is within
  const LaneCheck wide = check_line_against_lanes(straight_line(0.0, 200.0), make_lanes(), 30.0);
  EXPECT_TRUE(wide.outside.empty());
  EXPECT_NEAR(wide.share_within, 1.0, 1e-9);
}

TEST(RouteLineToolsTest, DefaultToleranceIsTheRouteLineTolerance)
{
  const LaneCheck by_default = check_line_against_lanes(straight_line(0.0, 200.0), make_lanes());
  const LaneCheck explicit_tolerance =
    check_line_against_lanes(straight_line(0.0, 200.0), make_lanes(), ROUTE_WAYPOINT_TOLERANCE_M);
  ASSERT_EQ(by_default.outside.size(), 1U);
  ASSERT_EQ(explicit_tolerance.outside.size(), 1U);
  EXPECT_DOUBLE_EQ(by_default.outside[0].start_arc_m, explicit_tolerance.outside[0].start_arc_m);
  EXPECT_DOUBLE_EQ(by_default.outside[0].end_arc_m, explicit_tolerance.outside[0].end_arc_m);
  EXPECT_DOUBLE_EQ(by_default.share_within, explicit_tolerance.share_within);
  // The first point outside is the first one further than the tolerance beyond the lane end
  EXPECT_GT(by_default.outside[0].start_arc_m, 100.0 + ROUTE_WAYPOINT_TOLERANCE_M);
  EXPECT_LE(by_default.outside[0].start_arc_m, 100.0 + ROUTE_WAYPOINT_TOLERANCE_M + 0.5);
}

TEST(RouteLineToolsTest, StretchShorterThanOneMetreIsLeftOut)
{
  // From x = 99 to 101.5: only the points at x = 101 and 101.5 are outside, 0.5 m apart
  const LaneCheck check = check_line_against_lanes(straight_line(99.0, 101.5), make_lanes(), 0.5);
  EXPECT_TRUE(check.outside.empty());
  EXPECT_NEAR(check.largest_distance_m, 1.5, 1e-9);
  EXPECT_LT(check.share_within, 1.0);
}

TEST(RouteLineToolsTest, NoisyDriveWithAStopGivesAStraightLine)
{
  // 0.4 m per pose along y = 0 with a few cm of jitter, a stop of 100 poses at x = 50, then on
  std::vector<Eigen::Vector3d> positions;
  int k = 0;
  const auto noise = [](const int i) {
    return 0.05 * std::sin(1.7 * i) + 0.03 * std::sin(4.3 * i);
  };
  for (double x = 0.0; x <= 50.0; x += 0.4, ++k) {
    positions.emplace_back(x + 0.02 * std::sin(2.9 * k), noise(k), 1.0);
  }
  for (int i = 0; i < 100; ++i, ++k) {
    positions.emplace_back(50.0 + 0.05 * std::sin(3.1 * k), 0.05 * std::cos(2.3 * k), 1.0);
  }
  for (double x = 50.4; x <= 100.0; x += 0.4, ++k) {
    positions.emplace_back(x + 0.02 * std::sin(2.9 * k), noise(k), 1.0);
  }

  const std::vector<Eigen::Vector3d> line = line_from_positions(positions);
  ASSERT_GE(line.size(), 190U);
  for (size_t i = 0; i < line.size(); ++i) {
    EXPECT_LT(std::abs(line[i].y()), 0.03) << "point " << i;
    EXPECT_NEAR(line[i].z(), 1.0, 1e-9);
    if (i > 0) {
      const Eigen::Vector3d step = line[i] - line[i - 1];
      EXPECT_LE(step.head<2>().norm(), 0.5 + 1e-9);
      // No kink: every part runs east within 4 degrees
      EXPECT_LT(std::abs(std::atan2(step.y(), step.x())), 4.0 * M_PI / 180.0) << "point " << i;
    }
  }
  // The ends are averaged over 1 m of arc on one side only
  EXPECT_LT(line.front().x(), 1.0);
  EXPECT_GT(line.back().x(), 98.5);

  const StoredRoute route = stored_route_from_positions(positions);
  EXPECT_DOUBLE_EQ(route.start_x, positions.front().x());
  EXPECT_DOUBLE_EQ(route.start_y, positions.front().y());
  EXPECT_DOUBLE_EQ(route.goal_x, positions.back().x());
  EXPECT_DOUBLE_EQ(route.goal_y, positions.back().y());
  EXPECT_EQ(route.line.points.size(), line.size());
}

TEST(RouteLineToolsTest, StandingDriveGivesNoRoute)
{
  const std::vector<Eigen::Vector3d> positions(50, Eigen::Vector3d(1.0, 2.0, 0.0));
  EXPECT_TRUE(line_from_positions(positions).empty());
  EXPECT_THROW(stored_route_from_positions(positions), std::invalid_argument);
}

TEST(RouteLineToolsTest, ProjectorInfoIsTheFileNextToTheMapOrTheGivenOne)
{
  // A folder in the build directory with a map and its map_projector_info.yaml
  const std::filesystem::path folder =
    std::filesystem::current_path() / "route_line_tools_test_map_folder";
  std::filesystem::create_directories(folder);
  std::ofstream(folder / "lanelet2_map.osm") << "<osm/>\n";
  std::ofstream(folder / "map_projector_info.yaml") << "projector_type: TransverseMercator\n";
  const std::string map_file = (folder / "lanelet2_map.osm").string();
  EXPECT_EQ(map_projector_info_file(map_file, ""), (folder / "map_projector_info.yaml").string());
  EXPECT_EQ(map_projector_info_file(map_file, map_file), map_file);
  // A missing file is named in the error, there is no default projection
  const std::string missing = (folder / "no_such_projector_info.yaml").string();
  try {
    map_projector_info_file(map_file, missing);
    FAIL() << "no error for a missing file";
  } catch (const std::runtime_error & error) {
    EXPECT_NE(std::string(error.what()).find(missing), std::string::npos);
  }
  EXPECT_THROW(
    map_projector_info_file((folder / "sub" / "lanelet2_map.osm").string(), ""),
    std::runtime_error);
}

TEST(RouteLineToolsTest, RouteEndsMustLieNearTheFirstAndLastLanelet)
{
  const std::vector<Eigen::Vector3d> first = {{0.0, 0.0, 0.0}, {50.0, 0.0, 0.0}};
  const std::vector<Eigen::Vector3d> last = {{100.0, 0.0, 0.0}, {100.0, 50.0, 0.0}};
  EXPECT_NEAR(distance_to_line(first, 20.0, 3.0), 3.0, 1e-9);
  EXPECT_NEAR(distance_to_line(first, -4.0, 3.0), 5.0, 1e-9);
  EXPECT_TRUE(std::isinf(distance_to_line({}, 0.0, 0.0)));
  EXPECT_EQ(route_ends_off_the_lanelets(first, last, {10.0, 4.9}, {104.9, 30.0}), "");
  // A start 140 km away (a map loaded with another projection) and a goal 6 m beside the lanelet
  const std::string far_start =
    route_ends_off_the_lanelets(first, last, {140000.0, 0.0}, {100.0, 30.0});
  EXPECT_NE(far_start.find("projection"), std::string::npos);
  EXPECT_NE(route_ends_off_the_lanelets(first, last, {10.0, 0.0}, {106.0, 30.0}), "");
}

TEST(RouteLineToolsTest, EverySubCommandRefusesAnUnknownOption)
{
  // Per sub-command: its full set of options, which must pass
  const std::map<std::string, std::map<std::string, std::string>> all_options = {
    {"export",
     {{"map", "m.osm"},
      {"routes", "r.json"},
      {"out", "o.npy"},
      {"map-projector-info", "p.yaml"},
      {"center-line-resolution", "5"}}},
    {"check",
     {{"map", "m.osm"},
      {"routes", "r.json"},
      {"stored", "s.npy"},
      {"route", "a"},
      {"poses", "p.csv"},
      {"out", "o.csv"},
      {"map-projector-info", "p.yaml"},
      {"center-line-resolution", "5"}}},
    {"check-map",
     {{"stored-routes", "s.npy"},
      {"map", "m.osm"},
      {"out", "o.csv"},
      {"map-projector-info", "p.yaml"},
      {"center-line-resolution", "5"}}},
    {"from-poses", {{"poses", "p.csv"}, {"out", "o.npy"}, {"name", "lap"}}}};
  for (const auto & [command, options] : all_options) {
    EXPECT_NO_THROW(require_known_options(command, options)) << command;
    // Options that no sub-command reads, one of them misspelled
    for (const std::string unknown : {"tolerance", "tolerence"}) {
      std::map<std::string, std::string> with_unknown = options;
      with_unknown[unknown] = "0.5";
      try {
        require_known_options(command, with_unknown);
        ADD_FAILURE() << command << " accepted --" << unknown;
      } catch (const std::invalid_argument & error) {
        EXPECT_EQ(std::string(error.what()), "unknown option: --" + unknown) << command;
      }
    }
  }
  // An option of another sub-command is unknown too
  EXPECT_THROW(
    require_known_options("from-poses", {{"poses", "p.csv"}, {"tolerance", "1.0"}}),
    std::invalid_argument);
  EXPECT_THROW(require_known_options("convert", {}), std::invalid_argument);
}

}  // namespace autoware::ml_planner::test
