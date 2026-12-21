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

#ifndef FILTERS__SAFETY__COLLISION_CHECK_FILTER__ROAD_FOLLOWING_HPP_
#define FILTERS__SAFETY__COLLISION_CHECK_FILTER__ROAD_FOLLOWING_HPP_

#include "parameter.hpp"
#include "trajectory_utils.hpp"

#include <rclcpp/time.hpp>
#include <tl_expected/expected.hpp>

#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_routing/Forward.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace autoware::trajectory_validator::plugin::safety::road_following
{
using autoware_planning_msgs::msg::LaneletRoute;

/**
 * @brief One chain with its combined shape.
 */
struct LaneChain
{
  lanelet::ConstLanelets lanelets;  // joined by next only, in driving order
  lanelet::ConstLanelet shape;      // combine_lanelets_shape(lanelets)
};

/**
 * @brief Split the route lanelets into chains that "next" joins, in driving order.
 * @return The chains, or the reason when a route lanelet id is not in the map.
 */
[[nodiscard]] tl::expected<std::vector<lanelet::ConstLanelets>, std::string> build_lanelet_chains(
  const LaneletRoute & route, const lanelet::LaneletMap & lanelet_map,
  const lanelet::routing::RoutingGraphConstPtr & routing_graph);

/**
 * @brief Combine the lanelets of one chain into one shape.
 * @return The lane chain, or the reason when the chain is empty.
 */
[[nodiscard]] tl::expected<LaneChain, std::string> build_lane_chain(
  const lanelet::ConstLanelets & lanelets);

/**
 * @brief Build the road following samples: one sample for each trajectory point from the trajectory
 * stamp.
 * @return The samples from the first point with a time of 0 s or more. With only negative times,
 * the last point. An empty trajectory throws std::invalid_argument.
 */
[[nodiscard]] TrajectoryData build_road_following_trajectory_data(
  const CandidateTrajectory & candidate_trajectory, const VehicleInfo & vehicle_info,
  const EgoFootprintMargin & ego_footprint_margin);

/**
 * @brief Find the end of the window that the road following tests check.
 * @return The index of the first sample with an arc length over `window_distance` and a time over
 * `window_time`, or `trajectory.size()` when no sample is over both limits.
 */
[[nodiscard]] size_t find_window_end(
  const TrajectoryData & trajectory, const RoadFollowingParams & params);

/**
 * @brief Test if the window samples follow one chain.
 * @return True when every window sample passes the containment test and the front lateral
 * deviation test. An empty window gives true.
 */
[[nodiscard]] bool is_following_lane(
  const LaneChain & chain, const TrajectoryData & trajectory, size_t window_end,
  const VehicleInfo & vehicle_info, const RoadFollowingParams & params);

inline constexpr char k_chain_polygon_marker_ns[] = "road_following/chain_polygon";
inline constexpr char k_chain_centerline_marker_ns[] = "road_following/chain_centerline";

/**
 * @brief Create the debug markers of the lane chains.
 * @return Two markers for each chain, the polygon first. No chain gives no marker.
 */
[[nodiscard]] visualization_msgs::msg::MarkerArray create_chain_markers(
  const std::vector<LaneChain> & chains, const rclcpp::Time & stamp);

/**
 * @brief The road following test of one route. It keeps the lane chains of the last route and map.
 */
class RoadFollowingChecker
{
public:
  /**
   * @brief Build the chains again when the route or the map is new.
   * @return The reason when a new build fails: an input is null or a step of the chain build fails.
   * A route of turn lanelets only gives no chain and no error.
   */
  [[nodiscard]] tl::expected<void, std::string> update(
    const LaneletRoute::ConstSharedPtr & route,
    const std::shared_ptr<const lanelet::LaneletMap> & lanelet_map,
    const lanelet::routing::RoutingGraphConstPtr & routing_graph);

  /**
   * @brief Test if the candidate trajectory follows the road.
   * @return True when one chain passes is_following_lane.
   */
  [[nodiscard]] bool is_road_following(
    const TrajectoryData & trajectory, const VehicleInfo & vehicle_info,
    const RoadFollowingParams & params) const;

  [[nodiscard]] const std::vector<LaneChain> & chains() const;  // for tests and debug markers

private:
  // The checker keeps the route and the map, so both stay alive, and a new object cannot get the
  // address of a kept one.
  LaneletRoute::ConstSharedPtr route_;
  std::shared_ptr<const lanelet::LaneletMap> lanelet_map_;
  std::vector<LaneChain> chains_;
};
}  // namespace autoware::trajectory_validator::plugin::safety::road_following

#endif  // FILTERS__SAFETY__COLLISION_CHECK_FILTER__ROAD_FOLLOWING_HPP_
