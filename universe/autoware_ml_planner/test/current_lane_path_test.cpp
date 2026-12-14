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

#include <xtensor/xarray.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace autoware::ml_planner::test
{
using autoware::ml_planner::constants::CURRENT_LANE_PATH_POINTS;
using autoware::ml_planner::constants::CURRENT_LANE_PATH_POINTS_BEHIND;
using autoware::ml_planner::constants::CURRENT_LANE_PATH_STEP_M;
using autoware::ml_planner::preprocess::create_route_waypoints_on_current_lane_path;
using autoware::ml_planner::preprocess::LaneTracks;
using autoware::ml_planner::preprocess::PathPoint;
using autoware::ml_planner::preprocess::unpack_lane_track_table;

namespace
{
constexpr double tolerance = 1e-6;
constexpr double goal_x = 500.0;
constexpr double goal_y = 0.0;

using TrackRows = std::vector<std::array<double, 7>>;

// One drive along +x: points 2 m apart from x = start to x = end at the given y
void add_drive(
  TrackRows & rows, const int drive, const double y, const double start, const double end,
  const double drive_goal_x = goal_x)
{
  for (double x = start; x <= end + 0.5; x += 2.0) {
    rows.push_back(
      {x, y, 0.0, static_cast<double>(drive), static_cast<double>(drive), drive_goal_x, goal_y});
  }
}

// One drive along -x at the given y, from x = start down to x = end
void add_opposite_drive(
  TrackRows & rows, const int drive, const double y, const double start, const double end)
{
  for (double x = start; x >= end - 0.5; x -= 2.0) {
    rows.push_back(
      {x, y, M_PI, static_cast<double>(drive), static_cast<double>(drive), goal_x, goal_y});
  }
}

LaneTracks make_tracks(const TrackRows & rows)
{
  xt::xarray<double> points = xt::zeros<double>({rows.size(), size_t{7}});
  for (size_t i = 0; i < rows.size(); ++i) {
    for (size_t column = 0; column < 7; ++column) {
      points(i, column) = rows[i][column];
    }
  }
  return LaneTracks(points);
}

// Three drives in the ego's lane, 0.4 m right, 0.1 m left and 0.3 m left of the ego
TrackRows three_drives(const double start = -20.0, const double end = 120.0)
{
  TrackRows rows;
  add_drive(rows, 0, -0.4, start, end);
  add_drive(rows, 1, 0.1, start, end);
  add_drive(rows, 2, 0.3, start, end);
  return rows;
}
}  // namespace

TEST(CurrentLanePathTest, TrackTableGivesThePointsWithTheirHeading)
{
  // Drive 7: a part of three points that turns left, then a part of one point; drive 9: one point.
  // Goal runs: points 0-1 goal row 1, points 2-3 no goal, point 4 goal row 0
  const xt::xarray<double> table = {{5.0, 3.0}, {3.0, 2.0},    {0.0, 0.0},   {2.0, 0.0},
                                    {2.0, 2.0}, {10.0, 10.0},  {20.0, 20.0}, {0.0, 7.0},
                                    {3.0, 7.0}, {4.0, 9.0},    {0.0, 1.0},   {2.0, -1.0},
                                    {4.0, 0.0}, {500.0, 0.25}, {-1.0, 2.0}};
  const auto points = unpack_lane_track_table(table);
  ASSERT_EQ(points.shape()[0], 5u);
  ASSERT_EQ(points.shape()[1], 7u);
  EXPECT_NEAR(points(2, 0), 2.0, tolerance);
  EXPECT_NEAR(points(2, 1), 2.0, tolerance);
  EXPECT_NEAR(points(0, 2), 0.0, tolerance);
  EXPECT_NEAR(points(1, 2), M_PI / 4.0, tolerance);
  EXPECT_NEAR(points(2, 2), M_PI / 2.0, tolerance);
  EXPECT_TRUE(std::isnan(points(3, 2)));
  EXPECT_TRUE(std::isnan(points(4, 2)));
  EXPECT_NEAR(points(2, 3), 7.0, tolerance);
  EXPECT_NEAR(points(3, 3), 7.0, tolerance);
  EXPECT_NEAR(points(4, 3), 9.0, tolerance);
  EXPECT_NEAR(points(2, 4), 0.0, tolerance);
  EXPECT_NEAR(points(3, 4), 1.0, tolerance);
  EXPECT_NEAR(points(4, 4), 2.0, tolerance);
  EXPECT_NEAR(points(1, 5), -1.0, tolerance);
  EXPECT_NEAR(points(1, 6), 2.0, tolerance);
  EXPECT_TRUE(std::isnan(points(2, 5)));
  EXPECT_TRUE(std::isnan(points(3, 6)));
  EXPECT_NEAR(points(4, 5), 500.0, tolerance);
  EXPECT_NEAR(points(4, 6), 0.25, tolerance);
}

TEST(CurrentLanePathTest, TrackTableWithWrongRowsIsRefused)
{
  // Two points announced, one present
  const xt::xarray<double> missing_point = {
    {2.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 7.0}, {0.0, -1.0}};
  EXPECT_THROW(unpack_lane_track_table(missing_point), std::invalid_argument);
  // The first part does not start at point 0
  const xt::xarray<double> late_part = {{2.0, 1.0}, {1.0, 0.0}, {0.0, 0.0},
                                        {2.0, 0.0}, {1.0, 7.0}, {0.0, -1.0}};
  EXPECT_THROW(unpack_lane_track_table(late_part), std::invalid_argument);
  // A goal row that does not exist
  const xt::xarray<double> missing_goal = {
    {1.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 7.0}, {0.0, 3.0}};
  EXPECT_THROW(unpack_lane_track_table(missing_goal), std::invalid_argument);
  // A count that is not a whole number
  const xt::xarray<double> broken_count = {
    {1.5, 1.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 7.0}, {0.0, -1.0}};
  EXPECT_THROW(unpack_lane_track_table(broken_count), std::invalid_argument);
}

TEST(CurrentLanePathTest, MissingTrackFileStopsWithItsPath)
{
  const std::string file = "/no_such_folder/current_lane_tracks.npy";
  std::string message;
  try {
    const LaneTracks tracks(file);
  } catch (const std::runtime_error & error) {
    message = error.what();
  }
  EXPECT_NE(message.find(file), std::string::npos) << message;
}

TEST(CurrentLanePathTest, TrackPointWithoutAPositionOrWholeDriveIsRefused)
{
  TrackRows rows = three_drives();
  rows[5][0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(make_tracks(rows), std::invalid_argument);
  rows = three_drives();
  rows[5][3] = 0.5;
  EXPECT_THROW(make_tracks(rows), std::invalid_argument);
}

TEST(CurrentLanePathTest, EgoPoseThatIsNotFiniteGivesNoPath)
{
  const LaneTracks tracks = make_tracks(three_drives());
  const double not_finite = std::numeric_limits<double>::quiet_NaN();
  EXPECT_TRUE(tracks.create_path(not_finite, 0.0, 0.0, goal_x, goal_y).empty());
  EXPECT_TRUE(tracks.create_path(0.0, 0.0, not_finite, goal_x, goal_y).empty());
}

TEST(CurrentLanePathTest, PathIsTheMedianOfTheDrivesInTheEgosLane)
{
  const std::vector<PathPoint> path =
    make_tracks(three_drives()).create_path(0.0, 0.0, 0.0, goal_x, goal_y);

  ASSERT_EQ(path.size(), static_cast<size_t>(CURRENT_LANE_PATH_POINTS));
  for (size_t step = 0; step < path.size(); ++step) {
    const double along =
      (static_cast<double>(step) - CURRENT_LANE_PATH_POINTS_BEHIND) * CURRENT_LANE_PATH_STEP_M;
    EXPECT_NEAR(path[step][0], along, tolerance) << "step " << step;
    EXPECT_NEAR(path[step][1], 0.1, tolerance) << "step " << step;
  }
}

TEST(CurrentLanePathTest, FewerThanThreeDrivesGiveNoPath)
{
  TrackRows rows;
  add_drive(rows, 0, -0.4, -20.0, 120.0);
  add_drive(rows, 1, 0.1, -20.0, 120.0);

  EXPECT_TRUE(make_tracks(rows).create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());
  EXPECT_TRUE(LaneTracks().create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());
}

TEST(CurrentLanePathTest, DrivesOfAnotherLaneGoalOrDirectionAreNotUsed)
{
  // In the next lane, 3 m to the left
  TrackRows next_lane = three_drives();
  for (auto & row : next_lane) {
    row[1] += 3.0;
  }
  EXPECT_TRUE(make_tracks(next_lane).create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());

  // On the way to another goal
  TrackRows other_goal;
  add_drive(other_goal, 0, -0.4, -20.0, 120.0, goal_x + 100.0);
  add_drive(other_goal, 1, 0.1, -20.0, 120.0, goal_x + 100.0);
  add_drive(other_goal, 2, 0.3, -20.0, 120.0, goal_x + 100.0);
  EXPECT_TRUE(make_tracks(other_goal).create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());

  // Against the ego's direction
  TrackRows opposite;
  add_opposite_drive(opposite, 0, -0.4, 120.0, -120.0);
  add_opposite_drive(opposite, 1, 0.1, 120.0, -120.0);
  add_opposite_drive(opposite, 2, 0.3, 120.0, -120.0);
  EXPECT_TRUE(make_tracks(opposite).create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());
}

TEST(CurrentLanePathTest, ADriveThatEndsBeforeTheSubgoalDistanceIsNotInTheBundle)
{
  // The drive 0.3 m left ends 40 m ahead: two drives are left
  TrackRows rows;
  add_drive(rows, 0, -0.4, -20.0, 120.0);
  add_drive(rows, 1, 0.1, -20.0, 120.0);
  add_drive(rows, 2, 0.3, -20.0, 40.0);
  EXPECT_TRUE(make_tracks(rows).create_path(0.0, 0.0, 0.0, goal_x, goal_y).empty());

  // With one more full drive the path is the median of the three full ones
  add_drive(rows, 3, -0.2, -20.0, 120.0);
  const std::vector<PathPoint> path = make_tracks(rows).create_path(0.0, 0.0, 0.0, goal_x, goal_y);
  ASSERT_EQ(path.size(), static_cast<size_t>(CURRENT_LANE_PATH_POINTS));
  EXPECT_NEAR(path[CURRENT_LANE_PATH_POINTS_BEHIND][1], -0.2, tolerance);
}

TEST(CurrentLanePathTest, AStepTheDrivesDoNotReachIsMissing)
{
  // The drives start 4 m behind the ego: no point 5 m or 10 m behind
  const std::vector<PathPoint> path =
    make_tracks(three_drives(-4.0, 120.0)).create_path(0.0, 0.0, 0.0, goal_x, goal_y);

  ASSERT_EQ(path.size(), static_cast<size_t>(CURRENT_LANE_PATH_POINTS));
  EXPECT_TRUE(std::isnan(path[0][0]));
  EXPECT_TRUE(std::isnan(path[1][0]));
  EXPECT_NEAR(path[2][0], 0.0, tolerance);

  // The waypoints start at the ego's place
  const auto waypoints = create_route_waypoints_on_current_lane_path(path, 0.0, 0.0, 0.0);
  ASSERT_TRUE(waypoints.has_value());
  EXPECT_NEAR((*waypoints)(0, X), 0.0, tolerance);
  EXPECT_NEAR((*waypoints)(0, Y), 0.1, tolerance);
}

TEST(CurrentLanePathTest, RouteWaypointsAreThePathInTheEgoFrame)
{
  // The ego stands at (0.4, -0.2) and is turned 0.2 rad to the left of the lane
  const double x = 0.4;
  const double y = -0.2;
  const double yaw = 0.2;
  const std::vector<PathPoint> path =
    make_tracks(three_drives()).create_path(x, y, yaw, goal_x, goal_y);
  const auto waypoints = create_route_waypoints_on_current_lane_path(path, x, y, yaw);

  ASSERT_TRUE(waypoints.has_value());
  ASSERT_EQ(waypoints->shape()[0], static_cast<size_t>(NUM_ROUTE_WAYPOINTS));
  ASSERT_EQ(waypoints->shape()[1], static_cast<size_t>(POSE_DIM));
  // The drives' points nearest to the ego are at x = 0: the path points are 5 m apart on
  // y = 0.1 and point along +x
  const float tolerance_f = 1e-4F;
  for (size_t row = 0; row < static_cast<size_t>(CURRENT_LANE_PATH_POINTS); ++row) {
    const double dx = static_cast<double>((*waypoints)(row, X)) * std::cos(yaw) -
                      static_cast<double>((*waypoints)(row, Y)) * std::sin(yaw);
    const double dy = static_cast<double>((*waypoints)(row, X)) * std::sin(yaw) +
                      static_cast<double>((*waypoints)(row, Y)) * std::cos(yaw);
    EXPECT_NEAR(dy + y, 0.1, tolerance_f) << "row " << row;
    if (row > 0) {
      const double before_x = static_cast<double>((*waypoints)(row - 1, X)) * std::cos(yaw) -
                              static_cast<double>((*waypoints)(row - 1, Y)) * std::sin(yaw);
      EXPECT_NEAR(dx - before_x, CURRENT_LANE_PATH_STEP_M, tolerance_f) << "row " << row;
    }
    EXPECT_NEAR((*waypoints)(row, 2), std::cos(yaw), tolerance_f) << "row " << row;
    EXPECT_NEAR((*waypoints)(row, 3), -std::sin(yaw), tolerance_f) << "row " << row;
  }
  // Rows after the path are zero
  for (size_t row = CURRENT_LANE_PATH_POINTS; row < static_cast<size_t>(NUM_ROUTE_WAYPOINTS);
       ++row) {
    for (size_t column = 0; column < static_cast<size_t>(POSE_DIM); ++column) {
      EXPECT_EQ((*waypoints)(row, column), 0.0F);
    }
  }
}

TEST(CurrentLanePathTest, PathWithoutEnoughPointsAheadGivesNoWaypoints)
{
  const double missing = std::numeric_limits<double>::quiet_NaN();
  std::vector<PathPoint> path =
    make_tracks(three_drives()).create_path(0.0, 0.0, 0.0, goal_x, goal_y);
  ASSERT_EQ(path.size(), static_cast<size_t>(CURRENT_LANE_PATH_POINTS));

  EXPECT_FALSE(create_route_waypoints_on_current_lane_path({}, 0.0, 0.0, 0.0).has_value());

  // A missing point 40 m ahead: 7 points ahead of the ego are left
  std::vector<PathPoint> short_path = path;
  short_path[CURRENT_LANE_PATH_POINTS_BEHIND + 8] = {missing, missing};
  EXPECT_FALSE(create_route_waypoints_on_current_lane_path(short_path, 0.0, 0.0, 0.0).has_value());

  // No point at the ego's place
  path[CURRENT_LANE_PATH_POINTS_BEHIND] = {missing, missing};
  EXPECT_FALSE(create_route_waypoints_on_current_lane_path(path, 0.0, 0.0, 0.0).has_value());
}

}  // namespace autoware::ml_planner::test
