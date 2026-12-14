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

#include "autoware/ml_planner/preprocessing/items/route_subgoal.hpp"

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"

#include <xtensor/xarray.hpp>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace autoware::ml_planner::test
{
using autoware::ml_planner::constants::ROUTE_SUBGOAL_DISTANCE_M;
using autoware::ml_planner::preprocess::create_route_subgoal;

namespace
{
constexpr double tolerance = 1e-4;

// Route waypoints through the given points, heading along x, with zero rows after them
xt::xarray<float> make_waypoints(const std::vector<std::pair<float, float>> & points)
{
  xt::xarray<float> waypoints =
    xt::zeros<float>({static_cast<size_t>(NUM_ROUTE_WAYPOINTS), static_cast<size_t>(POSE_DIM)});
  for (size_t k = 0; k < points.size(); ++k) {
    waypoints(k, X) = points[k].first;
    waypoints(k, Y) = points[k].second;
    waypoints(k, 2) = 1.0F;
  }
  return waypoints;
}

// Points 5 m apart along x from `start` to `end`, 1 m left of the ego
std::vector<std::pair<float, float>> straight(const float start, const float end)
{
  std::vector<std::pair<float, float>> points;
  for (float x = start; x <= end + 0.5F; x += 5.0F) {
    points.emplace_back(x, 1.0F);
  }
  return points;
}
}  // namespace

TEST(RouteSubgoalTest, SubgoalIsAFixedDistanceAheadOfTheEgoOnTheRoute)
{
  // The route starts 12 m behind the ego: the distance counts from the ego
  const xt::xarray<float> subgoal = create_route_subgoal(make_waypoints(straight(-12.0F, 88.0F)));

  ASSERT_EQ(subgoal.shape(0), static_cast<size_t>(NUM_ROUTE_SUBGOALS));
  ASSERT_EQ(subgoal.shape(1), static_cast<size_t>(ROUTE_SUBGOAL_DIM));
  EXPECT_NEAR(subgoal(0, X), ROUTE_SUBGOAL_DISTANCE_M, tolerance);
  EXPECT_NEAR(subgoal(0, Y), 1.0, tolerance);
}

TEST(RouteSubgoalTest, DistanceIsMeasuredAlongATurningRoute)
{
  // 20 m ahead, then a left turn: the rest of the distance runs along y
  const xt::xarray<float> subgoal =
    create_route_subgoal(make_waypoints({{0.0F, 0.0F}, {20.0F, 0.0F}, {20.0F, 60.0F}}));

  EXPECT_NEAR(subgoal(0, X), 20.0, tolerance);
  EXPECT_NEAR(subgoal(0, Y), ROUTE_SUBGOAL_DISTANCE_M - 20.0, tolerance);
}

TEST(RouteSubgoalTest, ShortRouteGivesItsEnd)
{
  const xt::xarray<float> subgoal = create_route_subgoal(make_waypoints(straight(-10.0F, 30.0F)));

  EXPECT_NEAR(subgoal(0, X), 30.0, tolerance);
  EXPECT_NEAR(subgoal(0, Y), 1.0, tolerance);
}

TEST(RouteSubgoalTest, FrameWithoutARouteGivesZero)
{
  const xt::xarray<float> subgoal = create_route_subgoal(make_waypoints({}));

  EXPECT_EQ(subgoal(0, X), 0.0F);
  EXPECT_EQ(subgoal(0, Y), 0.0F);
}

}  // namespace autoware::ml_planner::test
