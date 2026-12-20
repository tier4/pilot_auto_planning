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
#include "autoware/ml_planner/preprocessing/items/map.hpp"
#include "autoware/ml_planner/preprocessing/preprocessing_utils.hpp"

#include <Eigen/Geometry>
#include <xtensor/xarray.hpp>
#include <xtensor/xbuilder.hpp>

#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <autoware_planning_msgs/msg/lanelet_segment.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/LineString.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autoware::ml_planner::test
{
using autoware::ml_planner::constants::STORED_ROUTE_POINT_SPACING_M;
using autoware::ml_planner::preprocess::create_route_waypoints;
using autoware::ml_planner::preprocess::densify_line;
using autoware::ml_planner::preprocess::find_place_in_window;
using autoware::ml_planner::preprocess::find_place_on_whole_line;
using autoware::ml_planner::preprocess::LaneSegmentContext;
using autoware::ml_planner::preprocess::load_stored_routes;
using autoware::ml_planner::preprocess::make_route_line;
using autoware::ml_planner::preprocess::make_stored_route;
using autoware::ml_planner::preprocess::normalize_input_data;
using autoware::ml_planner::preprocess::pack_stored_route_table;
using autoware::ml_planner::preprocess::pick_stored_route;
using autoware::ml_planner::preprocess::RouteLine;
using autoware::ml_planner::preprocess::RouteLineFollower;
using autoware::ml_planner::preprocess::RoutePlace;
using autoware::ml_planner::preprocess::StoredRoute;
using autoware::ml_planner::preprocess::StoredRoutePick;
using autoware::ml_planner::preprocess::TensorMap;
using autoware::ml_planner::preprocess::unpack_stored_route_table;
using autoware_planning_msgs::msg::LaneletRoute;
using autoware_planning_msgs::msg::LaneletSegment;

namespace
{
constexpr double tolerance = 1e-6;
constexpr double row_tolerance = 1e-4;
using Corners = std::vector<std::pair<double, double>>;

std::vector<Eigen::Vector3d> to_points(const Corners & corners)
{
  std::vector<Eigen::Vector3d> points;
  for (const auto & corner : corners) {
    points.emplace_back(corner.first, corner.second, 0.0);
  }
  return points;
}

// A stored route along the corners, start at the first and goal at the last corner
StoredRoute make_route(const Corners & corners)
{
  return make_stored_route(
    corners.front().first, corners.front().second, corners.back().first, corners.back().second,
    densify_line(to_points(corners), STORED_ROUTE_POINT_SPACING_M));
}

Eigen::Matrix4d map_to_ego(const double x, const double y, const double yaw)
{
  Eigen::Isometry3d ego_to_map = Eigen::Isometry3d::Identity();
  ego_to_map.translate(Eigen::Vector3d(x, y, 0.0));
  ego_to_map.rotate(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
  return ego_to_map.inverse().matrix();
}

void expect_row(
  const xt::xarray<float> & rows, const int64_t k, const double x, const double y,
  const double cos_yaw, const double sin_yaw)
{
  EXPECT_NEAR(rows(k, X), x, row_tolerance) << "row " << k;
  EXPECT_NEAR(rows(k, Y), y, row_tolerance) << "row " << k;
  EXPECT_NEAR(rows(k, ROUTE_WAYPOINT_IDX_COS), cos_yaw, row_tolerance) << "row " << k;
  EXPECT_NEAR(rows(k, ROUTE_WAYPOINT_IDX_SIN), sin_yaw, row_tolerance) << "row " << k;
}

void expect_zero_from(const xt::xarray<float> & rows, const int64_t first)
{
  for (int64_t k = first; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, 0.0, 0.0, 0.0, 0.0);
  }
}

lanelet::Lanelet make_straight_lanelet(
  const double start_x, const double start_y, const double end_x, const double end_y)
{
  constexpr double half_lane_width = 1.75;
  const double length = std::hypot(end_x - start_x, end_y - start_y);
  // left normal of the lanelet direction
  const double normal_x = -(end_y - start_y) / length * half_lane_width;
  const double normal_y = (end_x - start_x) / length * half_lane_width;

  const auto make_bound = [&](const double offset_x, const double offset_y) {
    return lanelet::LineString3d(
      lanelet::utils::getId(),
      {lanelet::Point3d(lanelet::utils::getId(), start_x + offset_x, start_y + offset_y, 0.0),
       lanelet::Point3d(lanelet::utils::getId(), end_x + offset_x, end_y + offset_y, 0.0)});
  };

  lanelet::Lanelet lanelet(
    lanelet::utils::getId(), make_bound(normal_x, normal_y), make_bound(-normal_x, -normal_y));
  lanelet.setAttribute("subtype", "road");
  return lanelet;
}

// All model inputs but route_line, as zeros, for normalize_input_data
TensorMap make_other_inputs()
{
  TensorMap input_data_map;
  for (const char * key :
       {"ego_agent_past", "neighbor_agents_past", "goal_pose", "lanes", "intersection_area",
        "stop_lines", "road_borders", "lanes_speed_limit", "agent_shape", "ego_shape"}) {
    input_data_map[key] = xt::zeros<float>({size_t{1}, size_t{4}});
  }
  return input_data_map;
}

LaneletSegment make_route_segment(const lanelet::Id id)
{
  LaneletSegment segment;
  segment.preferred_primitive.id = id;
  segment.primitives.resize(1);
  segment.primitives.front().id = id;
  return segment;
}
}  // namespace

TEST(RouteLineTest, DenseLineKeepsEveryPointOfTheLine)
{
  const std::vector<Eigen::Vector3d> line = densify_line(
    {Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(3.0, 0.0, 4.0),
     Eigen::Vector3d(3.0, 1.2, 4.0)},
    0.5);
  // 3 m in six steps of 0.5 m, then 1.2 m in three steps of 0.4 m; the repeated point is left out
  ASSERT_EQ(line.size(), 10U);
  EXPECT_NEAR(line[1].x(), 0.5, tolerance);
  EXPECT_NEAR(line[1].z(), 1.5, tolerance);
  EXPECT_NEAR(line[6].x(), 3.0, tolerance);
  EXPECT_NEAR(line[6].y(), 0.0, tolerance);
  EXPECT_NEAR(line[7].y(), 0.4, tolerance);
  EXPECT_NEAR(line.back().y(), 1.2, tolerance);
  EXPECT_THROW(densify_line(line, 0.0), std::invalid_argument);
}

TEST(RouteLineTest, RouteLineLeavesOutRepeatedPoints)
{
  const RouteLine line =
    make_route_line(to_points({{0.0, 0.0}, {3.0, 0.0}, {3.0, 0.0}, {3.0, 4.0}}));
  ASSERT_EQ(line.points.size(), 3U);
  EXPECT_NEAR(line.arc.back(), 7.0, tolerance);
  EXPECT_THROW(make_route_line(to_points({{1.0, 1.0}, {1.0, 1.0}})), std::invalid_argument);
  EXPECT_THROW(make_route_line({}), std::invalid_argument);
}

TEST(RouteLineTest, TableGivesTheRoutesBack)
{
  const std::vector<StoredRoute> routes = {
    make_route({{0.0, 0.0}, {10.0, 0.0}}), make_route({{5.0, 5.0}, {5.0, 9.0}, {8.0, 9.0}})};
  const xt::xarray<double> table = pack_stored_route_table(routes);
  // Two rows per route: start with the first point row, goal with the number of points
  ASSERT_EQ(
    table.shape()[0],
    1 + 2 * routes.size() + routes[0].line.points.size() + routes[1].line.points.size());
  EXPECT_DOUBLE_EQ(table(1, 2), 0.0);
  EXPECT_DOUBLE_EQ(table(2, 2), static_cast<double>(routes[0].line.points.size()));
  EXPECT_DOUBLE_EQ(table(3, 2), static_cast<double>(routes[0].line.points.size()));
  EXPECT_DOUBLE_EQ(table(4, 2), static_cast<double>(routes[1].line.points.size()));
  const std::vector<StoredRoute> read = unpack_stored_route_table(table);
  ASSERT_EQ(read.size(), 2U);
  EXPECT_EQ(read[0].line.points.size(), routes[0].line.points.size());
  EXPECT_DOUBLE_EQ(read[1].start_x, 5.0);
  EXPECT_DOUBLE_EQ(read[1].goal_y, 9.0);
  EXPECT_DOUBLE_EQ(read[1].line.points.back().x(), 8.0);
  EXPECT_NEAR(read[1].line.arc.back(), 7.0, tolerance);
}

TEST(RouteLineTest, TableWithWrongRowsIsRefused)
{
  xt::xarray<double> table = pack_stored_route_table({make_route({{0.0, 0.0}, {10.0, 0.0}})});
  xt::xarray<double> wrong_count = table;
  wrong_count(0, 1) += 1.0;
  EXPECT_THROW(unpack_stored_route_table(wrong_count), std::invalid_argument);
  xt::xarray<double> one_point = table;
  one_point(2, 2) = 1.0;
  EXPECT_THROW(unpack_stored_route_table(one_point), std::invalid_argument);
  xt::xarray<double> two_columns = xt::zeros<double>({size_t{1}, size_t{2}});
  EXPECT_THROW(unpack_stored_route_table(two_columns), std::invalid_argument);
  EXPECT_TRUE(unpack_stored_route_table(xt::zeros<double>({size_t{1}, size_t{3}})).empty());
}

TEST(RouteLineTest, MissingFileStopsWithItsPath)
{
  EXPECT_TRUE(load_stored_routes("").empty());
  try {
    load_stored_routes("/no/such/stored_routes.npy");
    FAIL() << "a missing file must throw";
  } catch (const std::runtime_error & error) {
    EXPECT_NE(std::string(error.what()).find("/no/such/stored_routes.npy"), std::string::npos);
  }
}

TEST(RouteLineTest, RouteIsPickedByStartAndGoal)
{
  // Two routes to one goal from two starts, and a route to another goal
  const std::vector<StoredRoute> routes = {
    make_route({{0.0, 0.0}, {100.0, 0.0}}), make_route({{0.0, 50.0}, {100.0, 50.0}, {100.0, 0.0}}),
    make_route({{0.0, 0.0}, {0.0, 100.0}})};
  const std::optional<StoredRoutePick> first =
    pick_stored_route(routes, 2.0, 1.0, 100.5, 0.5, 2.0, 1.0, 0.0);
  ASSERT_TRUE(first.has_value());
  EXPECT_EQ(first->route, 0U);
  EXPECT_TRUE(first->by_start);
  const std::optional<StoredRoutePick> second =
    pick_stored_route(routes, 3.0, 48.0, 100.0, 0.0, 3.0, 48.0, 0.0);
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->route, 1U);
  // The goal is more than 2 m from every stored goal
  EXPECT_FALSE(pick_stored_route(routes, 0.0, 0.0, 100.0, 3.0, 0.0, 0.0, 0.0).has_value());
}

TEST(RouteLineTest, WithoutAStoredStartTheLineThatPassesTheEgoIsPicked)
{
  const std::vector<StoredRoute> routes = {
    make_route({{0.0, 0.0}, {100.0, 0.0}}), make_route({{0.0, 50.0}, {100.0, 50.0}, {100.0, 0.0}})};
  // The route message starts 40 m along the second line, 60 m from both stored starts
  const std::optional<StoredRoutePick> pick =
    pick_stored_route(routes, 40.0, 110.0, 100.0, 0.0, 40.0, 51.0, 0.0);
  ASSERT_TRUE(pick.has_value());
  EXPECT_EQ(pick->route, 1U);
  EXPECT_FALSE(pick->by_start);
  EXPECT_NEAR(pick->place.arc_m, 40.0, tolerance);
  // No line with this goal within 10 m of the ego in its direction
  EXPECT_FALSE(pick_stored_route(routes, 40.0, 110.0, 100.0, 0.0, 40.0, 25.0, 0.0).has_value());
  EXPECT_FALSE(pick_stored_route(routes, 40.0, 110.0, 100.0, 0.0, 40.0, 51.0, M_PI).has_value());
}

TEST(RouteLineTest, OppositeDirectionIsToldApartByTheHeading)
{
  // Out along y = 0, back along y = 3.5
  const RouteLine line = make_route({{0.0, 0.0}, {200.0, 0.0}, {200.0, 3.5}, {0.0, 3.5}}).line;
  const RoutePlace out = find_place_on_whole_line(line, 50.0, 2.5, 0.0);
  EXPECT_NEAR(out.arc_m, 50.0, tolerance);
  EXPECT_TRUE(out.heading_ok);
  const RoutePlace back = find_place_on_whole_line(line, 50.0, 1.0, M_PI);
  EXPECT_NEAR(back.arc_m, 200.0 + 3.5 + 150.0, tolerance);
  EXPECT_NEAR(back.distance_m, 2.5, tolerance);
}

TEST(RouteLineTest, CrossingIsToldApartByTheHeading)
{
  // East through (50, 0), a loop, then north through (50, 0)
  const RouteLine line =
    make_route({{0.0, 0.0}, {100.0, 0.0}, {100.0, -50.0}, {50.0, -50.0}, {50.0, 50.0}}).line;
  EXPECT_NEAR(find_place_on_whole_line(line, 50.0, 0.0, 0.0).arc_m, 50.0, tolerance);
  EXPECT_NEAR(find_place_on_whole_line(line, 50.0, 0.0, M_PI / 2.0).arc_m, 250.0, tolerance);
}

TEST(RouteLineTest, SameDirectionTwiceTakesTheEarlierPassInTheFirstSearch)
{
  // East along y = 0, around the block, east again along y = 3 (a lane beside the first pass)
  const RouteLine line =
    make_route({{0.0, 0.0}, {100.0, 0.0}, {100.0, 60.0}, {0.0, 60.0}, {0.0, 3.0}, {100.0, 3.0}})
      .line;
  // The ego is on the second pass, but both passes are within 5 m in its direction
  EXPECT_NEAR(find_place_on_whole_line(line, 50.0, 3.0, 0.0).arc_m, 50.0, tolerance);
  // The window keeps the second pass once the ego has come to it along the line
  const RoutePlace later = find_place_in_window(line, 362.0, 427.0, 50.0, 3.0);
  EXPECT_NEAR(later.arc_m, 100.0 + 60.0 + 100.0 + 57.0 + 50.0, tolerance);
  EXPECT_NEAR(later.distance_m, 0.0, tolerance);
}

TEST(RouteLineTest, LoopThatEndsAtItsStartBeginsAtTheStart)
{
  const RouteLine line =
    make_route({{0.0, 0.0}, {100.0, 0.0}, {100.0, 100.0}, {-20.0, 100.0}, {-20.0, 0.0}, {4.0, 0.0}})
      .line;
  EXPECT_NEAR(find_place_on_whole_line(line, 1.0, 0.0, 0.0).arc_m, 1.0, tolerance);
}

TEST(RouteLineTest, FollowerStaysOnItsSideOfATurnAround)
{
  // Out along y = 0, turn around at x = 100, back along y = 6
  RouteLineFollower follower(make_route({{0.0, 0.0}, {100.0, 0.0}, {100.0, 6.0}, {0.0, 6.0}}).line);
  for (double x = 0.0; x <= 97.0; x += 1.0) {
    // 2.5 m from its own side, 3.5 m from the way back
    ASSERT_TRUE(follower.update(x, 2.5, 0.0));
    EXPECT_NEAR(follower.status().arc_m, x, tolerance) << "x " << x;
  }
  // On the way back the place is on the second side
  ASSERT_TRUE(follower.update(60.0, 6.0, M_PI));
  EXPECT_NEAR(follower.status().arc_m, 146.0, tolerance);
  EXPECT_FALSE(follower.status().searched_whole_line);
  // The furthest place only moves forward: a pose back on the first side does not pull it back
  ASSERT_TRUE(follower.update(60.0, 0.0, 0.0));
  EXPECT_NEAR(follower.status().arc_m, 146.0, tolerance);
  EXPECT_NEAR(follower.status().distance_m, 6.0, tolerance);
}

TEST(RouteLineTest, FollowerSearchesTheWholeLineAgainWhenLost)
{
  RouteLineFollower follower(make_route({{0.0, 0.0}, {500.0, 0.0}}).line);
  ASSERT_TRUE(follower.update(10.0, 0.0, 0.0));
  EXPECT_TRUE(follower.status().searched_whole_line);
  ASSERT_TRUE(follower.update(12.0, 6.0, 0.0));
  EXPECT_FALSE(follower.status().searched_whole_line);
  EXPECT_NEAR(follower.status().distance_m, 6.0, tolerance);
  // 300 m further along the line, outside the window: lost, found by the first search
  ASSERT_TRUE(follower.update(310.0, 1.0, 0.0));
  EXPECT_TRUE(follower.status().searched_whole_line);
  EXPECT_NEAR(follower.status().arc_m, 310.0, tolerance);
  ASSERT_TRUE(follower.update(311.0, 1.0, 0.0));
  EXPECT_FALSE(follower.status().searched_whole_line);
}

TEST(RouteLineTest, FollowerWithoutALineOrAPoseGivesNoPlace)
{
  RouteLineFollower none;
  EXPECT_FALSE(none.update(1.0, 0.0, 0.0));
  RouteLineFollower follower(make_route({{0.0, 0.0}, {100.0, 0.0}}).line);
  EXPECT_FALSE(follower.update(std::nan(""), 0.0, 0.0));
  // A new follower (a new route message) starts with the first search
  ASSERT_TRUE(follower.update(30.0, 0.0, 0.0));
  EXPECT_TRUE(follower.status().searched_whole_line);
  EXPECT_NEAR(follower.status().arc_m, 30.0, tolerance);
}

TEST(RouteLineTest, InputRowsOnAStraightLine)
{
  const RouteLine line = make_route_line(to_points({{-50.0, 0.0}, {300.0, 0.0}}));
  // The ego 1 m left of the line; its place is at x = 10, 60 m along the line
  const xt::xarray<float> rows = create_route_waypoints(line, 60.0, map_to_ego(10.0, 1.0, 0.0));
  ASSERT_EQ(rows.shape(0), static_cast<size_t>(NUM_ROUTE_WAYPOINTS));
  ASSERT_EQ(rows.shape(1), static_cast<size_t>(POSE_DIM));
  for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, ROUTE_WAYPOINT_SPACING_M * static_cast<double>(k), -1.0, 1.0, 0.0);
  }
}

TEST(RouteLineTest, InputRowsPastTheLineEndAreZero)
{
  // The line ends 32 m ahead of the place: rows at 0, 5, ..., 30 m are valid
  const RouteLine line = make_route_line(to_points({{0.0, 0.0}, {42.0, 0.0}}));
  const xt::xarray<float> rows = create_route_waypoints(line, 10.0, map_to_ego(10.0, 0.0, 0.0));
  for (int64_t k = 0; k < 7; ++k) {
    expect_row(rows, k, ROUTE_WAYPOINT_SPACING_M * static_cast<double>(k), 0.0, 1.0, 0.0);
  }
  expect_zero_from(rows, 7);
  // A row exactly at the line end is kept, with the direction of the last part
  const xt::xarray<float> at_end = create_route_waypoints(line, 42.0, map_to_ego(42.0, 0.0, 0.0));
  expect_row(at_end, 0, 0.0, 0.0, 1.0, 0.0);
  expect_zero_from(at_end, 1);
  const xt::xarray<float> ending =
    create_route_waypoints(line, 12.0 + 5e-5, map_to_ego(12.0, 0.0, 0.0));
  expect_row(ending, 6, 30.0, 0.0, 1.0, 0.0);
  expect_zero_from(ending, 7);
  expect_zero_from(create_route_waypoints(line, 12.001, map_to_ego(12.0, 0.0, 0.0)), 6);
  // Without a line the input is zero
  expect_zero_from(create_route_waypoints(RouteLine{}, 0.0, map_to_ego(0.0, 0.0, 0.0)), 0);
}

TEST(RouteLineTest, InputIsInTheFrameOfARotatedEgo)
{
  // The line runs east, the ego at its place faces north: east in the map is -y for the ego
  const RouteLine line = make_route_line(to_points({{0.0, 0.0}, {200.0, 0.0}}));
  const xt::xarray<float> rows =
    create_route_waypoints(line, 10.0, map_to_ego(10.0, 0.0, M_PI / 2.0));
  for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, 0.0, -ROUTE_WAYPOINT_SPACING_M * static_cast<double>(k), 0.0, -1.0);
  }
}

TEST(RouteLineTest, InputStartsAtThePlaceInTheMiddleOfACurve)
{
  // A quarter circle of 40 m radius around (0, 40), from (0, 0) east to (40, 40) north
  constexpr double radius = 40.0;
  std::vector<Eigen::Vector3d> points;
  for (int i = 0; i <= 90; ++i) {
    const double angle = static_cast<double>(i) * M_PI / 180.0;
    points.emplace_back(radius * std::sin(angle), radius - radius * std::cos(angle), 0.0);
  }
  const RouteLine line = make_route_line(points);
  // The ego on the line point at 45 degrees, facing along the line
  const Eigen::Vector3d & middle = line.points[45];
  const double yaw = M_PI / 4.0;
  RouteLineFollower follower(line);
  ASSERT_TRUE(follower.update(middle.x(), middle.y(), yaw));
  EXPECT_NEAR(follower.status().arc_m, line.arc[45], tolerance);
  EXPECT_NEAR(follower.status().distance_m, 0.0, tolerance);
  const xt::xarray<float> rows =
    create_route_waypoints(line, follower.status().arc_m, map_to_ego(middle.x(), middle.y(), yaw));
  // Row 0 is the place; the line part from it turns half a degree further left
  const double part_yaw = 0.5 * M_PI / 180.0;
  expect_row(rows, 0, 0.0, 0.0, std::cos(part_yaw), std::sin(part_yaw));
  // The line is about 62.8 m long, 31.4 m of it ahead of the place: rows 0 to 6
  EXPECT_NEAR(
    std::hypot(rows(6, ROUTE_WAYPOINT_IDX_COS), rows(6, ROUTE_WAYPOINT_IDX_SIN)), 1.0,
    row_tolerance);
  expect_zero_from(rows, 7);
  // Row 6 is 30 m along the curve, close to the chord of 30 m of arc: it turns left
  EXPECT_GT(rows(6, Y), 10.0F);
}

TEST(RouteLineTest, InputOfTheLaneletRouteLine)
{
  // Two 100 m lanelets on y = 0, split into 33.3 m segments; ego at (50, 0.5) heading east
  const lanelet::Lanelet first = make_straight_lanelet(0.0, 0.0, 100.0, 0.0);
  const lanelet::Lanelet second = make_straight_lanelet(100.0, 0.0, 200.0, 0.0);
  auto lanelet_map = std::make_shared<lanelet::LaneletMap>();
  lanelet_map->add(first);
  lanelet_map->add(second);
  const LaneSegmentContext context(lanelet_map);

  LaneletRoute route;
  route.segments = {make_route_segment(first.id()), make_route_segment(second.id())};
  const RouteLine line = make_route_line(context.create_route_line(route));
  EXPECT_NEAR(line.points.front().x(), 0.0, tolerance);
  EXPECT_NEAR(line.arc.back(), 200.0, tolerance);

  RouteLineFollower follower(line);
  ASSERT_TRUE(follower.update(50.0, 0.5, 0.0));
  EXPECT_NEAR(follower.status().arc_m, 50.0, tolerance);
  const xt::xarray<float> rows =
    create_route_waypoints(line, follower.status().arc_m, map_to_ego(50.0, 0.5, 0.0));
  for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, ROUTE_WAYPOINT_SPACING_M * static_cast<double>(k), -0.5, 1.0, 0.0);
  }
}

TEST(RouteLineTest, NormalizationScalesPositions)
{
  TensorMap input_data_map = make_other_inputs();
  xt::xarray<float> rows = xt::zeros<float>(
    {size_t{1}, static_cast<size_t>(NUM_ROUTE_WAYPOINTS), static_cast<size_t>(POSE_DIM)});
  rows(0, 0, X) = 25.0F;
  rows(0, 0, Y) = -10.0F;
  rows(0, 0, ROUTE_WAYPOINT_IDX_COS) = 0.6F;
  rows(0, 0, ROUTE_WAYPOINT_IDX_SIN) = 0.8F;
  input_data_map["route_waypoints"] = rows;
  normalize_input_data(input_data_map);
  const xt::xarray<float> & normalized = input_data_map.at("route_waypoints");
  EXPECT_NEAR(normalized(0, 0, X), 25.0 / POSITION_SCALE, tolerance);
  EXPECT_NEAR(normalized(0, 0, Y), -10.0 / POSITION_SCALE, tolerance);
  EXPECT_NEAR(normalized(0, 0, ROUTE_WAYPOINT_IDX_COS), 0.6, tolerance);
  EXPECT_NEAR(normalized(0, 0, ROUTE_WAYPOINT_IDX_SIN), 0.8, tolerance);
  for (int64_t k = 1; k < NUM_ROUTE_WAYPOINTS; ++k) {
    for (int64_t c = 0; c < POSE_DIM; ++c) {
      EXPECT_EQ(normalized(0, k, c), 0.0F);
    }
  }
}

// The same rows as the training code's test (test_route_line.py in DiffusionPlanner2): a left turn
// of radius 30 m, 60 m and a straight line, from 10 m behind the ego, ego at the origin heading +x.
TEST(RouteLineTest, InputRowsMatchTheTrainingCode)
{
  for (const double radius : {30.0, 60.0, 0.0}) {
    const auto point_at = [radius](const double arc) {
      if (radius == 0.0) {
        return Eigen::Vector3d(arc, 0.0, 0.0);
      }
      return Eigen::Vector3d(
        radius * std::sin(arc / radius), radius * (1.0 - std::cos(arc / radius)), 0.0);
    };
    std::vector<Eigen::Vector3d> points;
    for (double arc = -10.0; arc <= 120.0; arc += STORED_ROUTE_POINT_SPACING_M) {
      points.push_back(point_at(arc));
    }
    const RouteLine line = make_route_line(points);
    const RoutePlace place = find_place_on_whole_line(line, 0.0, 0.0, 0.0);
    const xt::xarray<float> rows =
      create_route_waypoints(line, place.arc_m, map_to_ego(0.0, 0.0, 0.0));
    for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
      const double arc = static_cast<double>(k) * ROUTE_WAYPOINT_SPACING_M;
      const double heading = radius == 0.0 ? 0.0 : arc / radius;
      const Eigen::Vector3d expected = point_at(arc);
      EXPECT_NEAR(rows(k, X), expected.x(), 0.02) << "radius " << radius << " row " << k;
      EXPECT_NEAR(rows(k, Y), expected.y(), 0.02) << "radius " << radius << " row " << k;
      EXPECT_NEAR(rows(k, ROUTE_WAYPOINT_IDX_COS), std::cos(heading), 0.02) << "row " << k;
      EXPECT_NEAR(rows(k, ROUTE_WAYPOINT_IDX_SIN), std::sin(heading), 0.02) << "row " << k;
    }
  }
}

// The same rows as the training code's lane change test: the centre line steps 3 m to the left at
// x = 38 and the rows keep their spacing along it
TEST(RouteLineTest, InputRowsKeepTheirSpacingAcrossALaneChange)
{
  const RouteLine line = make_route({{-10.0, 0.0}, {38.0, 0.0}, {38.0, 3.0}, {150.0, 3.0}}).line;
  const RoutePlace place = find_place_on_whole_line(line, 0.0, 0.0, 0.0);
  EXPECT_NEAR(place.arc_m, 10.0, tolerance);
  const xt::xarray<float> rows =
    create_route_waypoints(line, place.arc_m, map_to_ego(0.0, 0.0, 0.0));
  for (int64_t k = 0; k < 8; ++k) {
    expect_row(rows, k, 5.0 * static_cast<double>(k), 0.0, 1.0, 0.0);
  }
  expect_row(rows, 8, 38.0, 2.0, 0.0, 1.0);
  for (int64_t k = 9; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, 5.0 * static_cast<double>(k) - 3.0, 3.0, 1.0, 0.0);
  }
}

// On a slope the points are measured along the line in the ego frame, as the training code does
TEST(RouteLineTest, InputOnASlopeIsMeasuredInTheEgoFrame)
{
  const double grade = 0.10;
  const double pitch = std::atan(grade);
  std::vector<Eigen::Vector3d> points;
  for (double x = -10.0; x <= 120.0; x += STORED_ROUTE_POINT_SPACING_M) {
    points.emplace_back(x, 0.0, grade * x);
  }
  const RouteLine line = make_route_line(points);
  Eigen::Isometry3d ego_to_map = Eigen::Isometry3d::Identity();
  ego_to_map.rotate(Eigen::AngleAxisd(-pitch, Eigen::Vector3d::UnitY()));
  const RoutePlace place = find_place_on_whole_line(line, 0.0, 0.0, 0.0);
  const xt::xarray<float> rows =
    create_route_waypoints(line, place.arc_m, ego_to_map.inverse().matrix());
  for (int64_t k = 0; k < NUM_ROUTE_WAYPOINTS; ++k) {
    expect_row(rows, k, static_cast<double>(k) * ROUTE_WAYPOINT_SPACING_M, 0.0, 1.0, 0.0);
  }
}

}  // namespace autoware::ml_planner::test
