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

#include "../../../src/filters/safety/collision_check_filter/parameter.hpp"
#include "../../../src/filters/safety/collision_check_filter/road_following.hpp"
#include "../../../src/filters/safety/collision_check_filter/trajectory_utils.hpp"

#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware/motion_utils/trajectory/trajectory.hpp>
#include <autoware_utils_geometry/geometry.hpp>
#include <tl_expected/expected.hpp>

#include <autoware_planning_msgs/msg/lanelet_primitive.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <autoware_planning_msgs/msg/lanelet_segment.hpp>
#include <autoware_planning_msgs/msg/trajectory_point.hpp>
#include <geometry_msgs/msg/pose.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/Polygon.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autoware::trajectory_validator::plugin::safety
{
namespace
{
using autoware_planning_msgs::msg::LaneletPrimitive;
using autoware_planning_msgs::msg::LaneletRoute;
using autoware_planning_msgs::msg::LaneletSegment;
using IdLists = std::vector<std::vector<lanelet::Id>>;

constexpr double k_half_width = 1.5;

// Builds a small lanelet map in code. Equal coordinates give the same point object, and equal
// start and end points give the same bound object. So a lanelet that starts at the end points of
// another lanelet follows it in the routing graph, and two lanelets side by side share a bound.
class TestMap
{
public:
  // Adds a lanelet with straight bounds. `left` and `right` are the start and end points.
  lanelet::Lanelet add_lanelet(
    const lanelet::Id id, const std::pair<lanelet::BasicPoint2d, lanelet::BasicPoint2d> & left,
    const std::pair<lanelet::BasicPoint2d, lanelet::BasicPoint2d> & right,
    const std::string & turn_direction = "")
  {
    lanelet::Lanelet lanelet(id, bound(left), bound(right));
    lanelet.attributes()[lanelet::AttributeNamesString::Subtype] =
      lanelet::AttributeValueString::Road;
    lanelet.attributes()[lanelet::AttributeNamesString::Location] =
      lanelet::AttributeValueString::Urban;
    lanelet.attributes()["one_way"] = "yes";
    if (!turn_direction.empty()) {
      lanelet.attributes()["turn_direction"] = turn_direction;
    }
    map_->add(lanelet);
    return lanelet;
  }

  // Adds a lanelet that runs along the x axis from `x_start` to `x_end`, centered on `y`.
  lanelet::Lanelet add_straight_lanelet(
    const lanelet::Id id, const double x_start, const double x_end, const double y = 0.0)
  {
    return add_lanelet(
      id, {{x_start, y + k_half_width}, {x_end, y + k_half_width}},
      {{x_start, y - k_half_width}, {x_end, y - k_half_width}});
  }

  // Adds an intersection area polygon that spans the road (4.5 m to each side of y = 0) from
  // `x_start` to `x_end`.
  lanelet::Polygon3d add_intersection_area(
    const lanelet::Id id, const double x_start, const double x_end)
  {
    const double half_road_width = 3.0 * k_half_width;
    lanelet::Polygon3d polygon(
      id, {point({x_start, -half_road_width}), point({x_end, -half_road_width}),
           point({x_end, half_road_width}), point({x_start, half_road_width})});
    polygon.attributes()[lanelet::AttributeNamesString::Type] = "intersection_area";
    map_->add(polygon);
    return polygon;
  }

  [[nodiscard]] const lanelet::LaneletMap & map() const { return *map_; }

  [[nodiscard]] std::shared_ptr<const lanelet::LaneletMap> map_ptr() const { return map_; }

  [[nodiscard]] lanelet::routing::RoutingGraphConstPtr routing_graph() const
  {
    return autoware::experimental::lanelet2_utils::instantiate_routing_graph_and_traffic_rules(map_)
      .first;
  }

private:
  lanelet::Point3d point(const lanelet::BasicPoint2d & p)
  {
    const auto key = std::make_pair(
      static_cast<int64_t>(std::llround(p.x() * 1000.0)),
      static_cast<int64_t>(std::llround(p.y() * 1000.0)));
    const auto it = points_.find(key);
    if (it != points_.end()) {
      return it->second;
    }
    const lanelet::Point3d new_point(next_id_++, p.x(), p.y(), 0.0);
    points_.emplace(key, new_point);
    return new_point;
  }

  lanelet::LineString3d bound(const std::pair<lanelet::BasicPoint2d, lanelet::BasicPoint2d> & ends)
  {
    const auto start = point(ends.first);
    const auto end = point(ends.second);
    const auto key = std::make_pair(start.id(), end.id());
    const auto it = bounds_.find(key);
    if (it != bounds_.end()) {
      return it->second;
    }
    const lanelet::LineString3d new_bound(next_id_++, {start, end});
    bounds_.emplace(key, new_bound);
    return new_bound;
  }

  lanelet::LaneletMapPtr map_{std::make_shared<lanelet::LaneletMap>()};
  std::map<std::pair<int64_t, int64_t>, lanelet::Point3d> points_;
  std::map<std::pair<lanelet::Id, lanelet::Id>, lanelet::LineString3d> bounds_;
  lanelet::Id next_id_{1000};
};

// Each inner vector is one route segment. Its first id is the preferred lanelet.
LaneletRoute make_route(const IdLists & segments)
{
  LaneletRoute route;
  for (const auto & ids : segments) {
    LaneletSegment segment;
    segment.preferred_primitive.id = ids.front();
    segment.preferred_primitive.primitive_type = "lane";
    for (const auto id : ids) {
      LaneletPrimitive primitive;
      primitive.id = id;
      primitive.primitive_type = "lane";
      segment.primitives.push_back(primitive);
    }
    route.segments.push_back(segment);
  }
  return route;
}

// Returns the route as the shared pointer that the validator context holds.
LaneletRoute::ConstSharedPtr make_route_ptr(const IdLists & segments)
{
  return std::make_shared<const LaneletRoute>(make_route(segments));
}

// A sample map, not a real map: a lane shift at a branch point on a road with two lanes. All
// lanes are 3 m wide. The left lane is lanelets 1, 3, and 6. The right lane is lanelets 5, 7,
// and 4. Lanelets side by side share a bound. Lanelet 1 ends at a branch point. Lanelet 2
// (route) starts there and shifts one lane to the right in 10 m, so it ends where lanelet 4
// starts. Lanelet 2 overlaps lanelet 3 (branch) in one wedge and lanelet 7 in another wedge.
TestMap make_lane_shift_map()
{
  TestMap test_map;
  test_map.add_straight_lanelet(1, 0.0, 20.0);
  test_map.add_lanelet(
    2, {{20.0, k_half_width}, {30.0, -k_half_width}},
    {{20.0, -k_half_width}, {30.0, -3.0 * k_half_width}});
  test_map.add_straight_lanelet(3, 20.0, 30.0);
  test_map.add_straight_lanelet(4, 30.0, 50.0, -2.0 * k_half_width);
  test_map.add_straight_lanelet(5, 0.0, 20.0, -2.0 * k_half_width);
  test_map.add_straight_lanelet(6, 30.0, 50.0);
  test_map.add_straight_lanelet(7, 20.0, 30.0, -2.0 * k_half_width);
  return test_map;
}

// Lanelets 1, 2, and 3 run along the x axis, 10 m each, from x = 0 m to x = 30 m. Lanelet 2 turns
// left. Polygon 100 is an intersection area from `area_x_start` to `area_x_end`. With
// `turn_has_area_attribute`, lanelet 2 has the intersection_area attribute of polygon 100.
TestMap make_turn_map_with_area(
  const double area_x_start, const double area_x_end, const bool turn_has_area_attribute)
{
  TestMap test_map;
  test_map.add_straight_lanelet(1, 0.0, 10.0);
  auto turn_lanelet = test_map.add_lanelet(
    2, {{10.0, k_half_width}, {20.0, k_half_width}}, {{10.0, -k_half_width}, {20.0, -k_half_width}},
    "left");
  test_map.add_straight_lanelet(3, 20.0, 30.0);
  const auto area = test_map.add_intersection_area(100, area_x_start, area_x_end);
  if (turn_has_area_attribute) {
    turn_lanelet.attributes()["intersection_area"] = std::to_string(area.id());
  }
  return test_map;
}

// Returns the lanelet ids of each chain, with the chains sorted, so a test does not depend on
// the order of the chains.
IdLists to_sorted_ids(const std::vector<lanelet::ConstLanelets> & chains)
{
  IdLists ids;
  ids.reserve(chains.size());
  for (const auto & chain : chains) {
    std::vector<lanelet::Id> lanelet_ids;
    lanelet_ids.reserve(chain.size());
    for (const auto & lanelet : chain) {
      lanelet_ids.push_back(lanelet.id());
    }
    ids.push_back(lanelet_ids);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

// Returns the sorted lanelet ids of the chains, or no chain for an error.
IdLists chain_ids(const tl::expected<std::vector<lanelet::ConstLanelets>, std::string> & result)
{
  return result.has_value() ? to_sorted_ids(*result) : IdLists{};
}

// Returns the error of a result, or "no error" for a value. So a test checks an error with
// EXPECT_EQ, and the next case of the test also runs when the result has a value.
template <typename T>
std::string error_of(const tl::expected<T, std::string> & result)
{
  return result.has_value() ? std::string{"no error"} : result.error();
}

TEST(BuildLaneletChains, NewChainAfterTurnOrLaneChange)
{
  // The map has no intersection area, so a turn lanelet ends a chain and is in no chain. Lanelet 2
  // turns right.
  TestMap turn_map;
  turn_map.add_straight_lanelet(1, 0.0, 10.0);
  turn_map.add_lanelet(
    2, {{10.0, k_half_width}, {20.0, k_half_width}}, {{10.0, -k_half_width}, {20.0, -k_half_width}},
    "right");
  turn_map.add_straight_lanelet(3, 20.0, 30.0);
  const auto turn_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {3}}), turn_map.map(), turn_map.routing_graph());
  EXPECT_EQ(chain_ids(turn_chains), (IdLists{{1}, {3}})) << error_of(turn_chains);

  // A lane change target starts a new chain. Lanes 1-2 and 3-4 run side by side. The route changes
  // lane from 1 to 4, so lanelet 4 is in the second segment, but its previous lanelet 3 is not in
  // the route.
  TestMap lane_change_map;
  lane_change_map.add_straight_lanelet(1, 0.0, 10.0);
  lane_change_map.add_straight_lanelet(2, 10.0, 20.0);
  lane_change_map.add_straight_lanelet(3, 0.0, 10.0, 2.0 * k_half_width);
  lane_change_map.add_straight_lanelet(4, 10.0, 20.0, 2.0 * k_half_width);
  const auto lane_change_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2, 4}}), lane_change_map.map(), lane_change_map.routing_graph());
  EXPECT_EQ(chain_ids(lane_change_chains), (IdLists{{1, 2}, {4}})) << error_of(lane_change_chains);
}

TEST(BuildLaneletChains, BranchPointBranchesTheChain)
{
  // The end of lanelet 1 is a branch point. Its branches are lanelet 2 (straight) and lanelet 3
  // (bends to the left). The route holds both, so the chain {1} stays and a branched chain starts
  // per branch.
  TestMap branch_map;
  branch_map.add_straight_lanelet(1, 0.0, 10.0);
  branch_map.add_straight_lanelet(2, 10.0, 20.0);
  branch_map.add_lanelet(
    3, {{10.0, k_half_width}, {20.0, 3.0 * k_half_width}},
    {{10.0, -k_half_width}, {20.0, k_half_width}});
  const auto branch_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2, 3}}), branch_map.map(), branch_map.routing_graph());
  EXPECT_EQ(chain_ids(branch_chains), (IdLists{{1}, {1, 2}, {1, 3}})) << error_of(branch_chains);

  // In the lane shift map, lanelets side by side share a bound. The route takes lanelet 2 at the
  // branch point, not lanelet 3, so the chains are {1} and {1, 2, 4}.
  const auto shift_map = make_lane_shift_map();
  const auto & layer = shift_map.map().laneletLayer;
  for (const auto & [left_id, right_id] :
       {std::pair<lanelet::Id, lanelet::Id>{1, 5}, std::pair<lanelet::Id, lanelet::Id>{3, 7},
        std::pair<lanelet::Id, lanelet::Id>{6, 4}}) {
    EXPECT_EQ(layer.get(left_id).rightBound().id(), layer.get(right_id).leftBound().id());
  }
  const auto shift_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {4}}), shift_map.map(), shift_map.routing_graph());
  EXPECT_EQ(chain_ids(shift_chains), (IdLists{{1}, {1, 2, 4}})) << error_of(shift_chains);

  // update makes one lane chain for each chain.
  road_following::RoadFollowingChecker checker;
  EXPECT_EQ(
    error_of(checker.update(
      make_route_ptr({{1}, {2}, {4}}), shift_map.map_ptr(), shift_map.routing_graph())),
    "no error");
  std::vector<lanelet::ConstLanelets> chain_lanelets;
  for (const auto & chain : checker.chains()) {
    chain_lanelets.push_back(chain.lanelets);
  }
  EXPECT_EQ(to_sorted_ids(chain_lanelets), (IdLists{{1}, {1, 2, 4}}));
}

TEST(BuildLaneletChains, GraphOfMapCopyGivesSameChains)
{
  // The selector makes two copies of the map message: the route lanelets come from one copy, and
  // the routing graph from the other copy. The chains are the same as with one copy.
  const auto shift_map = make_lane_shift_map();
  const auto shift_map_copy = make_lane_shift_map();
  const auto chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {4}}), shift_map.map(), shift_map_copy.routing_graph());
  EXPECT_EQ(chain_ids(chains), (IdLists{{1}, {1, 2, 4}})) << error_of(chains);
}

TEST(BuildLaneletChains, TurnLaneletOutsideIntersectionAreaJoinsChain)
{
  // A turn pocket before an intersection: the area starts where turn lanelet 2 ends.
  const auto pocket_map = make_turn_map_with_area(20.0, 30.0, false);
  const auto pocket_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {3}}), pocket_map.map(), pocket_map.routing_graph());
  EXPECT_EQ(chain_ids(pocket_chains), (IdLists{{1, 2, 3}})) << error_of(pocket_chains);

  // The area edge is 0.1 m inside turn lanelet 2, so only 0.3 m2 of the lanelet is in the area.
  const auto edge_map = make_turn_map_with_area(19.9, 30.0, false);
  const auto edge_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {3}}), edge_map.map(), edge_map.routing_graph());
  EXPECT_EQ(chain_ids(edge_chains), (IdLists{{1, 2, 3}})) << error_of(edge_chains);
}

TEST(BuildLaneletChains, TurnLaneletInIntersectionAreaEndsChain)
{
  // Turn lanelet 2 has no intersection_area attribute, but 15 m2 of it is in the area.
  const auto overlap_map = make_turn_map_with_area(15.0, 25.0, false);
  const auto overlap_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {3}}), overlap_map.map(), overlap_map.routing_graph());
  EXPECT_EQ(chain_ids(overlap_chains), (IdLists{{1}, {3}})) << error_of(overlap_chains);

  // Turn lanelet 2 has the intersection_area attribute. The area only touches its end.
  const auto attribute_map = make_turn_map_with_area(20.0, 30.0, true);
  const auto attribute_chains = road_following::build_lanelet_chains(
    make_route({{1}, {2}, {3}}), attribute_map.map(), attribute_map.routing_graph());
  EXPECT_EQ(chain_ids(attribute_chains), (IdLists{{1}, {3}})) << error_of(attribute_chains);
}

using XyPoints = std::vector<std::pair<double, double>>;

XyPoints to_xy(const lanelet::ConstLineString2d & line)
{
  XyPoints points;
  for (const auto & point : line) {
    points.emplace_back(point.x(), point.y());
  }
  return points;
}

XyPoints to_xy(const lanelet::CompoundPolygon2d & polygon)
{
  XyPoints points;
  for (const auto & point : polygon) {
    points.emplace_back(point.x(), point.y());
  }
  return points;
}

TEST(BuildLaneChain, LaneShiftChainShape)
{
  // The chain {1, 2, 4} of the lane shift map. is_following_lane reads the centerline of the chain
  // shape for the front lateral deviation test, and the polygon for the containment test.
  const auto test_map = make_lane_shift_map();
  const auto & layer = test_map.map().laneletLayer;
  const lanelet::ConstLanelets lanelets{layer.get(1), layer.get(2), layer.get(4)};

  const auto result = road_following::build_lane_chain(lanelets);

  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(to_sorted_ids({result->lanelets}), (IdLists{{1, 2, 4}}));
  constexpr double y4 = -2.0 * k_half_width;

  // Through both wedges, the centerline follows lanelet 2, not lanelet 3 or 7. Lanelet2 gives each
  // lanelet centerline a midpoint, so the chain centerline has 7 points.
  EXPECT_EQ(
    to_xy(result->shape.centerline2d()),
    (XyPoints{
      {0.0, 0.0}, {10.0, 0.0}, {20.0, 0.0}, {25.0, y4 / 2.0}, {30.0, y4}, {40.0, y4}, {50.0, y4}}));

  // The polygon is the left bounds in driving order, then the right bounds back to the start. A
  // joint point of two lanelets is in the polygon once.
  const XyPoints expected{{0.0, k_half_width},       {20.0, k_half_width},
                          {30.0, y4 + k_half_width}, {50.0, y4 + k_half_width},
                          {50.0, y4 - k_half_width}, {30.0, y4 - k_half_width},
                          {20.0, -k_half_width},     {0.0, -k_half_width}};
  EXPECT_EQ(to_xy(result->shape.polygon2d()), expected);
}

TEST(BuildLaneChain, EmptyChainGivesError)
{
  const auto result = road_following::build_lane_chain(lanelet::ConstLanelets{});

  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), "cannot combine an empty chain");
}

// The footprint of the J6 Gen2 vehicle (j6_gen2_description, vehicle_info.param.yaml) with the
// default road following margin, built as generate_ego_trajectory in trajectory_utils.cpp does.
// The base link is at the rear axle center. The footprint is 2.23 m wide, so 0.39 m of a 3 m lane
// is free on each side.
trajectory::footprint::EgoDimensions make_ego_dimensions()
{
  constexpr double wheel_base = 4.76012;
  constexpr double front_overhang = 0.95099;
  constexpr double rear_overhang = 1.52579;
  constexpr double vehicle_width = 1.754 + 0.32358 + 0.34983;  // wheel tread and both overhangs
  const auto margin = RoadFollowingParams{}.ego_footprint_margin;
  return {
    wheel_base + front_overhang + margin.front, rear_overhang + margin.rear,
    vehicle_width + 2.0 * margin.lateral};
}

// is_following_lane reads only max_longitudinal_offset_m, the front of make_ego_dimensions.
VehicleInfo make_vehicle_info()
{
  VehicleInfo vehicle_info;
  vehicle_info.max_longitudinal_offset_m =
    make_ego_dimensions().front_offset - RoadFollowingParams{}.ego_footprint_margin.front;
  return vehicle_info;
}

// Returns a TrajectoryData with one sample for each pose and the ego footprint on each sample.
// The test helper `create_trajectory_data` in test_trajectory_utilities.cpp builds its data the
// same way.
TrajectoryData make_ego_trajectory(const PoseTrajectory & poses, const TimeTrajectory & times)
{
  TravelDistanceTrajectory distances;
  for (size_t i = 0; i < poses.size(); ++i) {
    distances.push_back(autoware::motion_utils::calcSignedArcLength(poses, 0, i));
  }
  auto footprints =
    trajectory::footprint::compute_footprint_trajectory(poses, make_ego_dimensions());
  return TrajectoryData{
    TrajectoryIdentification{"test"}, times, std::move(distances), poses, std::move(footprints)};
}

// Returns `count` samples on the x axis at a constant `speed`, one sample every `time_step`
// seconds. The first sample is at x = 0 and has the time `start_time`.
TrajectoryData make_straight_trajectory(
  const double speed, const double time_step, const size_t count, const double start_time = 0.0)
{
  TimeTrajectory times;
  PoseTrajectory poses;
  for (size_t i = 0; i < count; ++i) {
    const double time = static_cast<double>(i) * time_step;
    times.push_back(start_time + time);
    geometry_msgs::msg::Pose pose;
    pose.position.x = speed * time;
    pose.orientation.w = 1.0;
    poses.push_back(pose);
  }
  return make_ego_trajectory(poses, times);
}

TEST(FindWindowEnd, EndsAtFirstSampleOverBoth)
{
  // 4 m/s, one sample per second. Sample 4 is the first over 3 s (16 m). Sample 8 is the first
  // over 30 m (32 m, 8 s), so the 30 m limit sets the end.
  EXPECT_EQ(
    road_following::find_window_end(make_straight_trajectory(4.0, 1.0, 12), RoadFollowingParams{}),
    8U);

  // 20 m/s, one sample per 0.7 s. Sample 3 is the first over 30 m (42 m). Sample 5 is the first
  // over 3 s (3.5 s, 70 m), so the 3 s limit sets the end.
  EXPECT_EQ(
    road_following::find_window_end(make_straight_trajectory(20.0, 0.7, 8), RoadFollowingParams{}),
    5U);

  // The same case with the first sample at 10 s. Each time is over 3 s, so a function that does
  // not subtract the first time returns 3, the first sample over 30 m.
  EXPECT_EQ(
    road_following::find_window_end(
      make_straight_trajectory(20.0, 0.7, 8, 10.0), RoadFollowingParams{}),
    5U);

  // 20 m/s, one sample per 0.5 s. The last sample is at 40 m and 2 s, so no sample is over 3 s,
  // and the end is the size.
  const auto short_trajectory = make_straight_trajectory(20.0, 0.5, 5);
  EXPECT_EQ(
    road_following::find_window_end(short_trajectory, RoadFollowingParams{}),
    short_trajectory.size());
}

geometry_msgs::msg::Pose make_pose(const double x, const double y, const double yaw)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = x;
  pose.position.y = y;
  pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(yaw);
  return pose;
}

// Returns a TrajectoryData with one sample for each pose, 0.1 s apart as the CCF time resolution.
TrajectoryData make_ego_trajectory(const PoseTrajectory & poses)
{
  TimeTrajectory times;
  for (size_t i = 0; i < poses.size(); ++i) {
    times.push_back(0.1 * static_cast<double>(i));
  }
  return make_ego_trajectory(poses, times);
}

// The chain {1, 2, 4} of the lane shift map. Lanelet 1 runs on the x axis from x = 0 to 20 m.
road_following::LaneChain make_lane_shift_chain(const TestMap & test_map)
{
  const auto & layer = test_map.map().laneletLayer;
  return road_following::build_lane_chain({layer.get(1), layer.get(2), layer.get(4)}).value();
}

// The chain of the one lanelet `id` of `test_map`.
road_following::LaneChain make_one_lanelet_chain(const TestMap & test_map, const lanelet::Id id)
{
  return road_following::build_lane_chain({test_map.map().laneletLayer.get(id)}).value();
}

// Lanelet 2 lies between lanelets 1 and 3 and has the given turn direction. The geometry is
// straight, as in NewChainAfterTurnOrLaneChange.
TestMap make_intersection_map(const std::string & turn_direction)
{
  TestMap test_map;
  test_map.add_straight_lanelet(1, 0.0, 20.0);
  test_map.add_lanelet(
    2, {{20.0, k_half_width}, {40.0, k_half_width}}, {{20.0, -k_half_width}, {40.0, -k_half_width}},
    turn_direction);
  test_map.add_straight_lanelet(3, 40.0, 80.0);
  return test_map;
}

// One straight lanelet 1, 5 m wide, from x = 0 to 40 m on the x axis. The J6 footprint has 1.39 m
// free on each side, so the lateral and heading limits fail before the footprint leaves the lane.
TestMap make_wide_lane_map()
{
  constexpr double half_width = 2.5;
  TestMap test_map;
  test_map.add_lanelet(
    1, {{0.0, half_width}, {40.0, half_width}}, {{0.0, -half_width}, {40.0, -half_width}});
  return test_map;
}

TEST(IsFollowingLane, OnlyFootprintInChainGivesTrue)
{
  const auto test_map = make_lane_shift_map();
  const auto chain = make_lane_shift_chain(test_map);

  // The samples are on the chain centerline, with its heading, in lanelets 1, 2, and 4.
  const double shift_yaw = std::atan2(-3.0, 10.0);
  const auto on_centerline = make_ego_trajectory(
    {make_pose(5.0, 0.0, 0.0), make_pose(15.0, 0.0, 0.0), make_pose(25.0, -1.5, shift_yaw),
     make_pose(40.0, -3.0, 0.0)});
  EXPECT_TRUE(
    road_following::is_following_lane(
      chain, on_centerline, on_centerline.size(), make_vehicle_info(), RoadFollowingParams{}));

  // An offset of 0.45 m puts one side of the footprint 0.06 m outside the chain polygon. The front
  // lateral deviation stays under 0.8 m, so only the containment test fails.
  const auto over_left = make_ego_trajectory({make_pose(10.0, 0.45, 0.0)});
  const auto over_right = make_ego_trajectory({make_pose(10.0, -0.45, 0.0)});
  EXPECT_FALSE(
    road_following::is_following_lane(
      chain, over_left, 1U, make_vehicle_info(), RoadFollowingParams{}));
  EXPECT_FALSE(
    road_following::is_following_lane(
      chain, over_right, 1U, make_vehicle_info(), RoadFollowingParams{}));

  // The chain ends at x = 50 m. The front of the footprint is 5.71 m ahead of the base link: at
  // x = 49.71 m for a base link at x = 44 m, and at x = 50.21 m for a base link at x = 44.5 m.
  // Both base links are on the centerline, so only the containment test fails.
  const auto front_inside = make_ego_trajectory({make_pose(44.0, -3.0, 0.0)});
  const auto front_past_end = make_ego_trajectory({make_pose(44.5, -3.0, 0.0)});
  EXPECT_TRUE(
    road_following::is_following_lane(
      chain, front_inside, 1U, make_vehicle_info(), RoadFollowingParams{}));
  EXPECT_FALSE(
    road_following::is_following_lane(
      chain, front_past_end, 1U, make_vehicle_info(), RoadFollowingParams{}));

  // The chain {3} of the intersection map starts at x = 40 m, after the turn lanelet 2. The rear of
  // the footprint is 1.53 m behind the base link: at x = 40.47 m for a base link at x = 42 m, and
  // at x = 39.47 m, in the turn lanelet, for a base link at x = 41 m.
  const auto intersection_map = make_intersection_map("right");
  const auto after_turn_chain = make_one_lanelet_chain(intersection_map, 3);
  const auto rear_inside = make_ego_trajectory({make_pose(42.0, 0.0, 0.0)});
  const auto rear_in_turn = make_ego_trajectory({make_pose(41.0, 0.0, 0.0)});
  EXPECT_TRUE(
    road_following::is_following_lane(
      after_turn_chain, rear_inside, 1U, make_vehicle_info(), RoadFollowingParams{}));
  EXPECT_FALSE(
    road_following::is_following_lane(
      after_turn_chain, rear_in_turn, 1U, make_vehicle_info(), RoadFollowingParams{}));
}

TEST(IsFollowingLane, FrontLateralDeviationOverLimitGivesFalse)
{
  // In the 5 m lane, the footprint stays inside the chain polygon in each case below. The front
  // lateral deviation is lateral_distance + heading_deviation * L, with the front of the footprint
  // L = 5.711 m ahead of the base link. Its limit is 0.8 m.
  const auto test_map = make_wide_lane_map();
  const auto chain = make_one_lanelet_chain(test_map, 1);
  const auto vehicle_info = make_vehicle_info();
  const RoadFollowingParams params{};

  // With the heading 0, the front lateral deviation is the lateral distance: 0.7 m is under the
  // limit, and 0.9 m is over it. Right of the centerline, the distance is negative, so only the
  // size of the sum counts.
  const auto under_limit = make_ego_trajectory({make_pose(10.0, 0.7, 0.0)});
  const auto over_limit = make_ego_trajectory({make_pose(10.0, 0.9, 0.0)});
  const auto right_under_limit = make_ego_trajectory({make_pose(10.0, -0.7, 0.0)});
  const auto right_over_limit = make_ego_trajectory({make_pose(10.0, -0.9, 0.0)});
  EXPECT_TRUE(road_following::is_following_lane(chain, under_limit, 1U, vehicle_info, params));
  EXPECT_FALSE(road_following::is_following_lane(chain, over_limit, 1U, vehicle_info, params));
  EXPECT_TRUE(
    road_following::is_following_lane(chain, right_under_limit, 1U, vehicle_info, params));
  EXPECT_FALSE(
    road_following::is_following_lane(chain, right_over_limit, 1U, vehicle_info, params));

  // On the centerline, the heading deviation 0.05 rad gives 0.29 m at the front, and 0.15 rad gives
  // 0.86 m. To the right, the deviation is negative, so only the size of the sum counts.
  const auto heading_under_limit = make_ego_trajectory({make_pose(10.0, 0.0, 0.05)});
  const auto heading_over_limit = make_ego_trajectory({make_pose(10.0, 0.0, 0.15)});
  const auto heading_right_under_limit = make_ego_trajectory({make_pose(10.0, 0.0, -0.05)});
  const auto heading_right_over_limit = make_ego_trajectory({make_pose(10.0, 0.0, -0.15)});
  EXPECT_TRUE(
    road_following::is_following_lane(chain, heading_under_limit, 1U, vehicle_info, params));
  EXPECT_FALSE(
    road_following::is_following_lane(chain, heading_over_limit, 1U, vehicle_info, params));
  EXPECT_TRUE(
    road_following::is_following_lane(chain, heading_right_under_limit, 1U, vehicle_info, params));
  EXPECT_FALSE(
    road_following::is_following_lane(chain, heading_right_over_limit, 1U, vehicle_info, params));

  // 1.0 m left of the centerline, the heading -0.12 rad turns back to it: 1.0 - 0.12 * L = 0.31 m.
  // 0.5 m left of the centerline, the heading 0.06 rad turns away from it: 0.5 + 0.06 * L = 0.84 m.
  const auto turning_back = make_ego_trajectory({make_pose(10.0, 1.0, -0.12)});
  const auto turning_away = make_ego_trajectory({make_pose(10.0, 0.5, 0.06)});
  EXPECT_TRUE(road_following::is_following_lane(chain, turning_back, 1U, vehicle_info, params));
  EXPECT_FALSE(road_following::is_following_lane(chain, turning_away, 1U, vehicle_info, params));

  // The 5 m lane of west_map goes west, from x = 40 m to 0, so its centerline angle is pi. The
  // heading -pi + 0.05 rad is 0.05 rad from pi, and -pi + 0.15 rad is 0.15 rad from pi. Without
  // the wrap of the difference to [-pi, pi], both differences are near -2 pi.
  constexpr double half_width = 2.5;
  TestMap west_map;
  west_map.add_lanelet(
    1, {{40.0, -half_width}, {0.0, -half_width}}, {{40.0, half_width}, {0.0, half_width}});
  const auto west_chain = make_one_lanelet_chain(west_map, 1);
  const auto west_under_limit = make_ego_trajectory({make_pose(20.0, 0.0, -M_PI + 0.05)});
  const auto west_over_limit = make_ego_trajectory({make_pose(20.0, 0.0, -M_PI + 0.15)});
  EXPECT_TRUE(
    road_following::is_following_lane(west_chain, west_under_limit, 1U, vehicle_info, params));
  EXPECT_FALSE(
    road_following::is_following_lane(west_chain, west_over_limit, 1U, vehicle_info, params));
}

TEST(IsFollowingLane, TestsOnlyWindowSamples)
{
  const auto test_map = make_lane_shift_map();
  const auto chain = make_lane_shift_chain(test_map);

  // The footprint of the only sample leaves the chain polygon on the left. A window of one sample
  // tests it. An empty window tests nothing.
  const auto one_sample = make_ego_trajectory({make_pose(10.0, 0.45, 0.0)});
  EXPECT_FALSE(
    road_following::is_following_lane(
      chain, one_sample, 1U, make_vehicle_info(), RoadFollowingParams{}));
  EXPECT_TRUE(
    road_following::is_following_lane(
      chain, one_sample, 0U, make_vehicle_info(), RoadFollowingParams{}));

  // Sample 0 is on the centerline of lanelet 1. The footprint of sample 1 leaves the chain polygon
  // on the left. A window that ends at sample 1 does not test it.
  const auto two_samples =
    make_ego_trajectory({make_pose(3.0, 0.0, 0.0), make_pose(10.0, 0.45, 0.0)});
  EXPECT_TRUE(
    road_following::is_following_lane(
      chain, two_samples, 1U, make_vehicle_info(), RoadFollowingParams{}));
  EXPECT_FALSE(
    road_following::is_following_lane(
      chain, two_samples, 2U, make_vehicle_info(), RoadFollowingParams{}));
}

// Returns `count` samples every 1 m along y = `y` from x = `x_start`, with yaw 0 and 0.1 s apart,
// so at 10 m/s. The window ends at the first sample over 30 m and 3 s, which is sample 31.
TrajectoryData make_straight_path(const double x_start, const double y, const size_t count)
{
  PoseTrajectory poses;
  for (size_t i = 0; i < count; ++i) {
    poses.push_back(make_pose(x_start + static_cast<double>(i), y, 0.0));
  }
  return make_ego_trajectory(poses);
}

// A road with two lanes from x = 0 to 60 m. The left lane is lanelets 1 and 2 on y = 0. The right
// lane is lanelets 3 and 4 on y = -3 m.
TestMap make_two_lane_map()
{
  TestMap test_map;
  test_map.add_straight_lanelet(1, 0.0, 30.0);
  test_map.add_straight_lanelet(2, 30.0, 60.0);
  test_map.add_straight_lanelet(3, 0.0, 30.0, -2.0 * k_half_width);
  test_map.add_straight_lanelet(4, 30.0, 60.0, -2.0 * k_half_width);
  return test_map;
}

road_following::RoadFollowingChecker make_checker(const TestMap & test_map, const IdLists & route)
{
  road_following::RoadFollowingChecker checker;
  const auto updated =
    checker.update(make_route_ptr(route), test_map.map_ptr(), test_map.routing_graph());
  EXPECT_TRUE(updated.has_value()) << updated.error();
  return checker;
}

TEST(IsRoadFollowing, OnlyTheRouteLaneGivesTrue)
{
  // The route is the left lane, lanelets 1 and 2.
  const auto test_map = make_two_lane_map();
  const auto checker = make_checker(test_map, {{1}, {2}});

  // Ego drives on the centerline of the left lane. The window ends at x = 36 m, inside lanelet 2.
  EXPECT_TRUE(checker.is_road_following(
    make_straight_path(5.0, 0.0, 40), make_vehicle_info(), RoadFollowingParams{}));

  // Ego drives on the centerline of the right lane, so its footprint is outside the chain polygon.
  EXPECT_FALSE(checker.is_road_following(
    make_straight_path(5.0, -2.0 * k_half_width, 40), make_vehicle_info(), RoadFollowingParams{}));

  // Ego changes from the left lane (route) to the right lane between x = 15 m and 35 m. The
  // footprint leaves the polygon of the left lane.
  PoseTrajectory poses;
  for (size_t i = 0; i < 40; ++i) {
    const double x = 5.0 + static_cast<double>(i);
    const double u = std::clamp((x - 15.0) / 20.0, 0.0, 1.0);
    const double y = -1.5 * (1.0 - std::cos(M_PI * u));
    const double yaw = std::atan(-1.5 * M_PI / 20.0 * std::sin(M_PI * u));
    poses.push_back(make_pose(x, y, yaw));
  }
  EXPECT_FALSE(checker.is_road_following(
    make_ego_trajectory(poses), make_vehicle_info(), RoadFollowingParams{}));
}

TEST(IsRoadFollowing, TurnLaneletBreaksTheChain)
{
  // Lanelet 2 is a turn lanelet, so it is in no chain, and the chains are {1} and {3}.
  const auto turn_map = make_intersection_map("right");
  const auto turn_checker = make_checker(turn_map, {{1}, {2}, {3}});

  // The first footprint is in lanelet 2, so it is outside the polygons of both chains.
  EXPECT_FALSE(turn_checker.is_road_following(
    make_straight_path(25.0, 0.0, 40), make_vehicle_info(), RoadFollowingParams{}));

  // The chain {1} ends at x = 20 m, before the turn lanelet 2. The front of the footprint passes
  // the end at sample 10 (base link at x = 15 m), so the footprint leaves the chain polygon.
  EXPECT_FALSE(turn_checker.is_road_following(
    make_straight_path(5.0, 0.0, 40), make_vehicle_info(), RoadFollowingParams{}));

  // Lanelet 2 has turn_direction straight, as a lanelet that goes straight through an
  // intersection. It is not a turn lanelet, so the chain {1, 2, 3} continues.
  const auto straight_map = make_intersection_map("straight");
  const auto straight_checker = make_checker(straight_map, {{1}, {2}, {3}});
  EXPECT_TRUE(straight_checker.is_road_following(
    make_straight_path(5.0, 0.0, 40), make_vehicle_info(), RoadFollowingParams{}));

  // A route of turn lanelets only gives no chain. This route is valid, so it is not an error. With
  // no chain, no chain can pass, so the result is false.
  TestMap turn_only_map;
  turn_only_map.add_lanelet(
    1, {{0.0, k_half_width}, {10.0, k_half_width}}, {{0.0, -k_half_width}, {10.0, -k_half_width}},
    "right");
  road_following::RoadFollowingChecker turn_only_checker;
  EXPECT_EQ(
    error_of(turn_only_checker.update(
      make_route_ptr({{1}}), turn_only_map.map_ptr(), turn_only_map.routing_graph())),
    "no error");
  EXPECT_TRUE(turn_only_checker.chains().empty());
  EXPECT_FALSE(turn_only_checker.is_road_following(
    make_ego_trajectory({make_pose(5.0, 0.0, 0.0)}), make_vehicle_info(), RoadFollowingParams{}));
}

TEST(IsRoadFollowing, FollowsOneBranchGivesTrue)
{
  // Lanelet 1 ends at a branch point with the next lanelets 2 (straight) and 3 (bends to the left
  // by 4 m in 40 m). The route takes lanelet 2, so the chains are {1} and {1, 2}. Ego goes
  // straight. The chain {1} fails past its end, but the chain {1, 2} passes.
  TestMap test_map;
  test_map.add_straight_lanelet(1, 0.0, 20.0);
  test_map.add_straight_lanelet(2, 20.0, 60.0);
  test_map.add_lanelet(
    3, {{20.0, k_half_width}, {60.0, k_half_width + 4.0}},
    {{20.0, -k_half_width}, {60.0, -k_half_width + 4.0}});
  const auto checker = make_checker(test_map, {{1}, {2}});
  const auto trajectory = make_straight_path(5.0, 0.0, 40);

  EXPECT_TRUE(checker.is_road_following(trajectory, make_vehicle_info(), RoadFollowingParams{}));
}

TEST(CheckerUpdate, BuildsOnlyForNewRouteOrMap)
{
  // Before the first update, the checker has no chain, so the result is false.
  const road_following::RoadFollowingChecker new_checker{};
  EXPECT_TRUE(new_checker.chains().empty());
  EXPECT_FALSE(new_checker.is_road_following(
    make_ego_trajectory({make_pose(5.0, 0.0, 0.0)}), make_vehicle_info(), RoadFollowingParams{}));

  // Each case below builds once, then calls update with a null routing graph. A build gives the
  // error "the routing graph is missing", so the result shows whether update builds.
  const auto test_map = make_lane_shift_map();
  const auto route = make_route_ptr({{1}, {2}, {4}});

  // For the same route pointer and map pointer, update builds nothing.
  road_following::RoadFollowingChecker same_inputs_checker;
  EXPECT_EQ(
    error_of(same_inputs_checker.update(route, test_map.map_ptr(), test_map.routing_graph())),
    "no error");
  EXPECT_EQ(error_of(same_inputs_checker.update(route, test_map.map_ptr(), nullptr)), "no error");
  EXPECT_EQ(same_inputs_checker.chains().size(), 2U);

  // A new route message is a new route, also with the same lanelets.
  road_following::RoadFollowingChecker new_route_checker;
  EXPECT_EQ(
    error_of(new_route_checker.update(route, test_map.map_ptr(), test_map.routing_graph())),
    "no error");
  EXPECT_EQ(
    error_of(
      new_route_checker.update(make_route_ptr({{1}, {2}, {4}}), test_map.map_ptr(), nullptr)),
    "the routing graph is missing");

  // A new map object is a new map, also with the same lanelets.
  const auto new_map = make_lane_shift_map();
  road_following::RoadFollowingChecker new_map_checker;
  EXPECT_EQ(
    error_of(new_map_checker.update(route, test_map.map_ptr(), test_map.routing_graph())),
    "no error");
  EXPECT_EQ(
    error_of(new_map_checker.update(route, new_map.map_ptr(), nullptr)),
    "the routing graph is missing");
}

TEST(CheckerUpdate, FailedBuildKeepsNoChain)
{
  const auto test_map = make_lane_shift_map();
  const auto route = make_route_ptr({{1}, {2}, {4}});
  const auto lanelet_map = test_map.map_ptr();
  const auto routing_graph = test_map.routing_graph();

  // A null input gives an error with its name. Each case uses a new checker, so each update builds.
  road_following::RoadFollowingChecker no_route_checker;
  road_following::RoadFollowingChecker no_map_checker;
  road_following::RoadFollowingChecker no_graph_checker;
  EXPECT_EQ(
    error_of(no_route_checker.update(nullptr, lanelet_map, routing_graph)), "the route is missing");
  EXPECT_EQ(
    error_of(no_map_checker.update(route, nullptr, routing_graph)), "the lanelet map is missing");
  EXPECT_EQ(
    error_of(no_graph_checker.update(route, lanelet_map, nullptr)), "the routing graph is missing");

  // build_lanelet_chains fails for a route lanelet that is not in the map. update returns that
  // reason as it is, and the failed build drops the 2 chains of the route before.
  const auto bad_route = make_route_ptr({{1}, {99}});
  road_following::RoadFollowingChecker checker;
  EXPECT_EQ(error_of(checker.update(route, lanelet_map, routing_graph)), "no error");
  EXPECT_EQ(checker.chains().size(), 2U);
  EXPECT_EQ(
    error_of(checker.update(bad_route, lanelet_map, routing_graph)),
    "route lanelet 99 is not in the map");
  EXPECT_TRUE(checker.chains().empty());

  // For the same route and map, the next update builds nothing and gives no error, so CCF logs
  // the reason once. The checker still has no chain.
  EXPECT_EQ(error_of(checker.update(bad_route, lanelet_map, routing_graph)), "no error");
  EXPECT_TRUE(checker.chains().empty());
}

// Returns a candidate with one point every 1 m on the x axis from x = 0, with the given times.
CandidateTrajectory make_candidate(const std::vector<double> & times)
{
  CandidateTrajectory candidate;
  for (size_t i = 0; i < times.size(); ++i) {
    autoware_planning_msgs::msg::TrajectoryPoint point;
    point.pose = make_pose(static_cast<double>(i), 0.0, 0.0);
    point.time_from_start = rclcpp::Duration::from_seconds(times.at(i));
    candidate.points.push_back(point);
  }
  return candidate;
}

TEST(BuildRoadFollowingTrajectoryData, StartsAtTrajectoryStamp)
{
  VehicleInfo vehicle_info;
  vehicle_info.max_longitudinal_offset_m = 4.0;
  vehicle_info.min_longitudinal_offset_m = -1.0;
  vehicle_info.vehicle_width_m = 2.0;
  const EgoFootprintMargin margin{0.5, 1.0, 0.5};  // lateral, front, rear
  const auto build = [&](const std::vector<double> & times) {
    return road_following::build_road_following_trajectory_data(
      make_candidate(times), vehicle_info, margin);
  };

  // Points behind ego have a negative time, so the samples start at the first time of 0 s or more.
  const auto trimmed = build({-1.0, -0.5, 0.0, 0.5});
  EXPECT_EQ(trimmed.getTimes(), (TimeTrajectory{0.0, 0.5}));
  EXPECT_EQ(trimmed.getDistances(), (TravelDistanceTrajectory{0.0, 1.0}));
  EXPECT_DOUBLE_EQ(trimmed.getPoses().front().position.x, 2.0);
  // Each margin moves its own edge of the footprint box of sample 0 at x = 2 m.
  const auto & box = trimmed.get_or_compute_envelope(IndexRange{0U, 0U});
  EXPECT_DOUBLE_EQ(box.max_corner().x(), 7.0);
  EXPECT_DOUBLE_EQ(box.min_corner().x(), 0.5);
  EXPECT_DOUBLE_EQ(box.max_corner().y(), 1.5);
  EXPECT_DOUBLE_EQ(box.min_corner().y(), -1.5);

  // With only negative times, the last point stays.
  const auto last_only = build({-1.0, -0.5});
  EXPECT_EQ(last_only.getTimes(), (TimeTrajectory{-0.5}));
  EXPECT_EQ(last_only.getDistances(), (TravelDistanceTrajectory{0.0}));
  EXPECT_DOUBLE_EQ(last_only.getPoses().front().position.x, 1.0);

  // A stopped candidate keeps every point, also points with the same time.
  const auto stopped = build({0.0, 0.0, 0.0});
  EXPECT_EQ(stopped.getTimes(), (TimeTrajectory{0.0, 0.0, 0.0}));
  EXPECT_EQ(stopped.getDistances(), (TravelDistanceTrajectory{0.0, 1.0, 2.0}));
  EXPECT_DOUBLE_EQ(stopped.getPoses().front().position.x, 0.0);

  EXPECT_THROW(static_cast<void>(build({})), std::invalid_argument);
}
}  // namespace
}  // namespace autoware::trajectory_validator::plugin::safety
