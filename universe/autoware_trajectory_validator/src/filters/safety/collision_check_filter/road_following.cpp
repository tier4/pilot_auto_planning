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

#include "road_following.hpp"

#include "trajectory_utils.hpp"

#include <autoware/lanelet2_utils/geometry.hpp>
#include <autoware/lanelet2_utils/intersection.hpp>
#include <autoware/lanelet2_utils/topology.hpp>
#include <autoware/motion_utils/trajectory/trajectory.hpp>
#include <autoware_utils_geometry/boost_geometry.hpp>
#include <autoware_utils_math/normalization.hpp>
#include <rclcpp/duration.hpp>

#include <geometry_msgs/msg/point.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <boost/geometry/algorithms/area.hpp>
#include <boost/geometry/algorithms/correct.hpp>
#include <boost/geometry/algorithms/intersection.hpp>
#include <boost/geometry/algorithms/within.hpp>

#include <lanelet2_core/geometry/Lanelet.h>
#include <lanelet2_core/geometry/Polygon.h>
#include <lanelet2_core/primitives/Polygon.h>
#include <lanelet2_routing/RoutingGraph.h>
#include <tf2/utils.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace autoware::trajectory_validator::plugin::safety::road_following
{
namespace
{
[[nodiscard]] bool contains_lanelet(
  const lanelet::ConstLanelets & lanelets, const lanelet::ConstLanelet & lanelet)
{
  return std::any_of(lanelets.begin(), lanelets.end(), [&](const auto & candidate) {
    return candidate.id() == lanelet.id();
  });
}

[[nodiscard]] bool is_turn_lanelet(const lanelet::ConstLanelet & lanelet)
{
  return autoware::experimental::lanelet2_utils::is_left_direction(lanelet) ||
         autoware::experimental::lanelet2_utils::is_right_direction(lanelet);
}

[[nodiscard]] bool is_intersection_area(const lanelet::ConstPolygon3d & polygon)
{
  const std::string polygon_type = polygon.attributeOr("type", "");
  return polygon_type == "intersection_area";
}

[[nodiscard]] autoware_utils_geometry::Polygon2d to_polygon2d(
  const lanelet::BasicPolygon2d & points)
{
  autoware_utils_geometry::Polygon2d polygon;
  for (const auto & point : points) {
    polygon.outer().emplace_back(point.x(), point.y());
  }
  boost::geometry::correct(polygon);
  return polygon;
}

[[nodiscard]] bool is_in_intersection_area(
  const lanelet::ConstLanelet & lanelet, const lanelet::LaneletMap & lanelet_map)
{
  if (lanelet.hasAttribute("intersection_area")) {
    return true;
  }
  const auto lanelet_polygon = to_polygon2d(lanelet.polygon2d().basicPolygon());
  const auto nearby_polygons =
    lanelet_map.polygonLayer.search(lanelet::geometry::boundingBox2d(lanelet));
  return std::any_of(nearby_polygons.begin(), nearby_polygons.end(), [&](const auto & polygon) {
    if (!is_intersection_area(polygon)) {
      return false;
    }
    autoware_utils_geometry::MultiPolygon2d overlap;

    boost::geometry::intersection(
      lanelet_polygon, to_polygon2d(lanelet::utils::to2D(polygon.basicPolygon())), overlap);
    // Ignore a small overlap that comes from a map drawing error at the area edge.
    constexpr double k_min_area_overlap_m2 = 1.0;
    return boost::geometry::area(overlap) > k_min_area_overlap_m2;
  });
}

// The route lanelets can come from another map copy, so look up the graph lanelet by id.
[[nodiscard]] lanelet::ConstLanelets next_lanelets_of(
  const lanelet::ConstLanelet & lanelet,
  const lanelet::routing::RoutingGraphConstPtr & routing_graph)
{
  const auto & graph_lanelets = routing_graph->passableSubmap()->laneletLayer;
  const auto graph_lanelet_it = graph_lanelets.find(lanelet.id());
  if (graph_lanelet_it == graph_lanelets.end()) {
    return {};
  }
  return autoware::experimental::lanelet2_utils::following_lanelets(
    *graph_lanelet_it, routing_graph);
}

[[nodiscard]] bool is_sub_chain(
  const lanelet::ConstLanelets & chain, const lanelet::ConstLanelets & longer_chain)
{
  const auto has_same_id = [](const auto & lhs, const auto & rhs) { return lhs.id() == rhs.id(); };
  return chain.size() < longer_chain.size() &&
         std::search(
           longer_chain.begin(), longer_chain.end(), chain.begin(), chain.end(), has_same_id) !=
           longer_chain.end();
}

[[nodiscard]] std::vector<lanelet::ConstLanelets> remove_sub_chains(
  const std::vector<lanelet::ConstLanelets> & chains)
{
  std::vector<lanelet::ConstLanelets> kept_chains;
  std::copy_if(
    chains.begin(), chains.end(), std::back_inserter(kept_chains), [&chains](const auto & chain) {
      return std::none_of(chains.begin(), chains.end(), [&chain](const auto & longer_chain) {
        return is_sub_chain(chain, longer_chain);
      });
    });
  return kept_chains;
}
}  // namespace

tl::expected<std::vector<lanelet::ConstLanelets>, std::string> build_lanelet_chains(
  const LaneletRoute & route, const lanelet::LaneletMap & lanelet_map,
  const lanelet::routing::RoutingGraphConstPtr & routing_graph)
{
  // Without intersection areas in the map, a turn lanelet can be in an intersection.
  const bool map_has_intersection_areas = std::any_of(
    lanelet_map.polygonLayer.begin(), lanelet_map.polygonLayer.end(),
    [](const auto & polygon) { return is_intersection_area(polygon); });
  std::vector<lanelet::ConstLanelets> chains;
  for (const auto & segment : route.segments) {
    for (const auto & primitive : segment.primitives) {
      const auto lanelet_it = lanelet_map.laneletLayer.find(primitive.id);
      if (lanelet_it == lanelet_map.laneletLayer.end()) {
        return tl::make_unexpected(
          "route lanelet " + std::to_string(primitive.id) + " is not in the map");
      }
      const auto & lanelet = *lanelet_it;
      if (
        is_turn_lanelet(lanelet) &&
        (!map_has_intersection_areas || is_in_intersection_area(lanelet, lanelet_map))) {
        continue;
      }

      bool found_target_chain = false;
      std::vector<lanelet::ConstLanelets> branched_chains;
      for (auto & chain : chains) {
        const auto next_lanelets = next_lanelets_of(chain.back(), routing_graph);
        if (!contains_lanelet(next_lanelets, lanelet)) {
          continue;
        }
        found_target_chain = true;
        if (next_lanelets.size() >= 2) {
          // A branch point: copy the chain for this branch. The original chain stops at the branch
          // point.
          auto branched_chain = chain;
          branched_chain.push_back(lanelet);
          branched_chains.push_back(std::move(branched_chain));
        } else {
          chain.push_back(lanelet);
        }
      }
      chains.insert(chains.end(), branched_chains.begin(), branched_chains.end());
      if (!found_target_chain) {
        chains.push_back({lanelet});
      }
    }
  }
  return remove_sub_chains(chains);
}

tl::expected<LaneChain, std::string> build_lane_chain(const lanelet::ConstLanelets & lanelets)
{
  const auto shape = autoware::experimental::lanelet2_utils::combine_lanelets_shape(lanelets);
  if (!shape) {
    return tl::make_unexpected("cannot combine an empty chain");
  }
  return LaneChain{lanelets, *shape};
}

TrajectoryData build_road_following_trajectory_data(
  const CandidateTrajectory & candidate_trajectory, const VehicleInfo & vehicle_info,
  const EgoFootprintMargin & ego_footprint_margin)
{
  auto trajectory_ahead = candidate_trajectory;
  auto & points = trajectory_ahead.points;
  if (!points.empty()) {
    // Points behind ego have a negative time. The search stops before the last point, so one
    // point stays.
    const auto first_ahead = std::find_if(
      points.begin(), std::prev(points.end()),
      [](const auto & point) { return rclcpp::Duration(point.time_from_start).seconds() >= 0.0; });
    points.erase(points.begin(), first_ahead);
  }
  PoseTrajectory poses;
  for (const auto & point : points) {
    poses.push_back(point.pose);
  }
  auto footprints = trajectory::footprint::compute_footprint_trajectory(
    poses, trajectory::footprint::EgoDimensions{
             vehicle_info.max_longitudinal_offset_m + ego_footprint_margin.front,
             -vehicle_info.min_longitudinal_offset_m + ego_footprint_margin.rear,
             vehicle_info.vehicle_width_m + 2.0 * ego_footprint_margin.lateral});
  return TrajectoryData(
    TrajectoryIdentification{"EGO"}, trajectory::serialize_times(trajectory_ahead),
    trajectory::serialize_distances(trajectory_ahead), std::move(poses), std::move(footprints));
}

size_t find_window_end(const TrajectoryData & trajectory, const RoadFollowingParams & params)
{
  const auto & times = trajectory.getTimes();
  const auto & poses = trajectory.getPoses();
  for (size_t i = 0; i < trajectory.size(); ++i) {
    const double arc_length = autoware::motion_utils::calcSignedArcLength(poses, 0, i);
    const double time = times.at(i) - times.front();
    if (arc_length > params.window_distance && time > params.window_time) {
      return i;
    }
  }
  return trajectory.size();
}

bool is_following_lane(
  const LaneChain & chain, const TrajectoryData & trajectory, const size_t window_end,
  const VehicleInfo & vehicle_info, const RoadFollowingParams & params)
{
  if (window_end == 0U) {
    return true;
  }

  const size_t last = std::min(window_end, trajectory.size()) - 1U;
  // Lanelet2 registers CompoundPolygon2d as a clockwise open ring, so it needs no correct().
  const auto chain_polygon = chain.shape.polygon2d();
  for (size_t i = 0; i <= last; ++i) {
    if (!boost::geometry::within(
          trajectory.get_or_compute_convex(IndexRange{i, i}), chain_polygon)) {
      return false;
    }

    const auto & pose = trajectory.getPoses().at(i);
    const double lateral_distance =
      autoware::experimental::lanelet2_utils::get_lateral_distance_to_centerline(chain.shape, pose);
    const lanelet::BasicPoint3d position(pose.position.x, pose.position.y, pose.position.z);
    const double centerline_angle =
      autoware::experimental::lanelet2_utils::get_lanelet_angle(chain.shape, position);
    const double heading_deviation =
      autoware_utils_math::normalize_radian(tf2::getYaw(pose.orientation) - centerline_angle);
    const double front_lateral_deviation =
      lateral_distance + heading_deviation * vehicle_info.max_longitudinal_offset_m;
    if (std::abs(front_lateral_deviation) > params.max_front_lateral_deviation) {
      return false;
    }
  }
  return true;
}

tl::expected<void, std::string> RoadFollowingChecker::update(
  const LaneletRoute::ConstSharedPtr & route,
  const std::shared_ptr<const lanelet::LaneletMap> & lanelet_map,
  const lanelet::routing::RoutingGraphConstPtr & routing_graph)
{
  if (route == route_ && lanelet_map == lanelet_map_) {
    return {};
  }
  route_ = route;
  lanelet_map_ = lanelet_map;
  chains_.clear();

  if (!route) {
    return tl::make_unexpected("the route is missing");
  }
  if (!lanelet_map) {
    return tl::make_unexpected("the lanelet map is missing");
  }
  if (!routing_graph) {
    return tl::make_unexpected("the routing graph is missing");
  }

  const auto lanelet_chains = build_lanelet_chains(*route, *lanelet_map, routing_graph);
  if (!lanelet_chains) {
    return tl::make_unexpected(lanelet_chains.error());
  }

  std::vector<LaneChain> lane_chains;
  lane_chains.reserve(lanelet_chains->size());
  for (const auto & chain : *lanelet_chains) {
    auto lane_chain = build_lane_chain(chain);
    if (!lane_chain) {
      return tl::make_unexpected(lane_chain.error());
    }
    lane_chains.push_back(std::move(*lane_chain));
  }
  chains_ = std::move(lane_chains);
  return {};
}

visualization_msgs::msg::MarkerArray create_chain_markers(
  const std::vector<LaneChain> & chains, const rclcpp::Time & stamp)
{
  // Chains 0 to 5: 6 hues 60 degrees apart, red to magenta. Chains 6 to 11: the same, lighter.
  const auto make_color = [](const size_t chain_index) {
    const auto hue_step = static_cast<double>(chain_index % 6);
    const double white = (chain_index / 6) % 2 == 0 ? 0.2 : 0.6;
    const auto channel = [white](const double value) {
      return static_cast<float>(white + (1.0 - white) * std::clamp(value, 0.0, 1.0));
    };
    std_msgs::msg::ColorRGBA color;
    color.r = channel(std::abs(hue_step - 3.0) - 1.0);
    color.g = channel(2.0 - std::abs(hue_step - 2.0));
    color.b = channel(2.0 - std::abs(hue_step - 4.0));
    color.a = 0.9F;
    return color;
  };
  const auto make_line = [&stamp](
                           const char * ns, const int id, const std_msgs::msg::ColorRGBA & color) {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = "map";
    marker.header.stamp = stamp;
    marker.ns = ns;
    marker.id = id;
    marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
    marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = 0.1;
    marker.color = color;
    return marker;
  };
  const auto to_point = [](const lanelet::ConstPoint3d & lanelet_point) {
    geometry_msgs::msg::Point point;
    point.x = lanelet_point.x();
    point.y = lanelet_point.y();
    point.z = lanelet_point.z();
    return point;
  };

  visualization_msgs::msg::MarkerArray markers;
  markers.markers.reserve(2 * chains.size());
  for (size_t i = 0; i < chains.size(); ++i) {
    const auto id = static_cast<int>(i);
    const auto color = make_color(i);
    auto polygon = make_line(k_chain_polygon_marker_ns, id, color);
    for (const auto & point : chains[i].shape.polygon3d()) {
      polygon.points.push_back(to_point(point));
    }
    if (!polygon.points.empty()) {
      polygon.points.push_back(polygon.points.front());
    }
    auto centerline = make_line(k_chain_centerline_marker_ns, id, color);
    for (const auto & point : chains[i].shape.centerline()) {
      centerline.points.push_back(to_point(point));
    }
    markers.markers.push_back(std::move(polygon));
    markers.markers.push_back(std::move(centerline));
  }
  return markers;
}

bool RoadFollowingChecker::is_road_following(
  const TrajectoryData & trajectory, const VehicleInfo & vehicle_info,
  const RoadFollowingParams & params) const
{
  const size_t window_end = find_window_end(trajectory, params);
  return std::any_of(chains_.begin(), chains_.end(), [&](const LaneChain & chain) {
    return is_following_lane(chain, trajectory, window_end, vehicle_info, params);
  });
}

const std::vector<LaneChain> & RoadFollowingChecker::chains() const
{
  return chains_;
}
}  // namespace autoware::trajectory_validator::plugin::safety::road_following
