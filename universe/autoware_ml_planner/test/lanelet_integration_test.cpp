// Copyright 2024 TIER IV, Inc.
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

#include "autoware/ml_planner/ml_planner_core.hpp"
#include "autoware/ml_planner/utils/utils.hpp"

#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware_test_utils/autoware_test_utils.hpp>
#include <diffusion_planner_adapter/map.hpp>
#include <rclcpp/rclcpp.hpp>
#include <t4scene_generation/generator.hpp>

#include <autoware_map_msgs/msg/lanelet_map_bin.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/BasicRegulatoryElements.h>
#include <lanelet2_routing/RoutingGraph.h>
#include <lanelet2_traffic_rules/TrafficRulesFactory.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using autoware_map_msgs::msg::LaneletMapBin;
using ::diffusion_planner::adapter::convert_to_internal_lanelet_map;

class LaneletIntegrationTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    // Get the path to the lanelet2_map.osm file in the tests folder
    const std::string package_name = "autoware_ml_planner";
    const std::string map_filename = "lanelet2_map.osm";
    const std::string test_map_path =
      autoware::test_utils::get_absolute_path_to_lanelet_map(package_name, map_filename);

    // Create HADMapBin message from the OSM file
    map_bin_msg_ = autoware::test_utils::make_map_bin_msg(test_map_path, 1.0);

    // Convert HADMapBin to lanelet map
    lanelet_map_ptr_ = autoware::experimental::lanelet2_utils::from_autoware_map_msgs(map_bin_msg_);
  }

  void TearDown() override { lanelet_map_ptr_.reset(); }

  LaneletMapBin map_bin_msg_;
  std::shared_ptr<const lanelet::LaneletMap> lanelet_map_ptr_;
};

TEST_F(LaneletIntegrationTest, ConvertToLaneSegmentsBasic)
{
  using ::diffusion_planner::adapter::POINTS_PER_SEGMENT;
  auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_ptr_);

  // Basic assertions
  EXPECT_FALSE(lane_segments.lane_segments.empty()) << "Lane segments should not be empty";

  // Check that each lane segment has the expected number of points
  for (const auto & segment : lane_segments.lane_segments) {
    EXPECT_EQ(segment.centerline.size(), static_cast<size_t>(POINTS_PER_SEGMENT))
      << "Lane polyline should have " << POINTS_PER_SEGMENT << " points";

    // Each boundary should have the expected number of points
    EXPECT_EQ(segment.left_boundary.size(), static_cast<size_t>(POINTS_PER_SEGMENT))
      << "Left boundary should have " << POINTS_PER_SEGMENT << " points";

    EXPECT_EQ(segment.right_boundary.size(), static_cast<size_t>(POINTS_PER_SEGMENT))
      << "Right boundary should have " << POINTS_PER_SEGMENT << " points";
  }
}

TEST_F(LaneletIntegrationTest, ConvertToLaneSegmentsAttributes)
{
  auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_ptr_);

  EXPECT_FALSE(lane_segments.lane_segments.empty());

  // Check various attributes
  for (const auto & segment : lane_segments.lane_segments) {
    // Check ID is valid
    EXPECT_GT(segment.id, 0) << "Lane segment ID should be positive";
  }
}

TEST_F(LaneletIntegrationTest, ConvertToLaneSegmentsConsistency)
{
  auto lane_segments_1 = convert_to_internal_lanelet_map(lanelet_map_ptr_);
  auto lane_segments_2 = convert_to_internal_lanelet_map(lanelet_map_ptr_);

  EXPECT_EQ(lane_segments_1.lane_segments.size(), lane_segments_2.lane_segments.size())
    << "Multiple calls should produce the same number of segments";

  // Check that segments are in the same order with same IDs
  for (size_t i = 0; i < lane_segments_1.lane_segments.size(); ++i) {
    EXPECT_EQ(lane_segments_1.lane_segments[i].id, lane_segments_2.lane_segments[i].id)
      << "Segment IDs should be consistent across calls";

    EXPECT_EQ(
      lane_segments_1.lane_segments[i].centerline.size(),
      lane_segments_2.lane_segments[i].centerline.size())
      << "Polyline sizes should be consistent";
  }
}

TEST_F(LaneletIntegrationTest, CheckForNaNAndInfiniteValues)
{
  auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_ptr_);

  EXPECT_FALSE(lane_segments.lane_segments.empty());

  for (const auto & segment : lane_segments.lane_segments) {
    // Check polyline points
    const auto & waypoints = segment.centerline;
    for (size_t i = 0; i < waypoints.size(); ++i) {
      const auto & point = waypoints[i];

      // Check for NaN
      EXPECT_FALSE(std::isnan(point.x()))
        << "NaN found in x coordinate at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isnan(point.y()))
        << "NaN found in y coordinate at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isnan(point.z()))
        << "NaN found in z coordinate at point " << i << " of segment " << segment.id;

      // Check for infinite values
      EXPECT_FALSE(std::isinf(point.x()))
        << "Infinite value found in x coordinate at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isinf(point.y()))
        << "Infinite value found in y coordinate at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isinf(point.z()))
        << "Infinite value found in z coordinate at point " << i << " of segment " << segment.id;
    }

    // Check boundaries
    EXPECT_FALSE(segment.left_boundary.empty()) << "Left boundary should not be empty";
    for (size_t i = 0; i < segment.left_boundary.size(); ++i) {
      const auto & point = segment.left_boundary[i];
      EXPECT_FALSE(std::isnan(point.x()) || std::isnan(point.y()) || std::isnan(point.z()))
        << "NaN found in left boundary at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isinf(point.x()) || std::isinf(point.y()) || std::isinf(point.z()))
        << "Infinite value found in left boundary at point " << i << " of segment " << segment.id;
    }

    EXPECT_FALSE(segment.right_boundary.empty()) << "Right boundary should not be empty";
    for (size_t i = 0; i < segment.right_boundary.size(); ++i) {
      const auto & point = segment.right_boundary[i];
      EXPECT_FALSE(std::isnan(point.x()) || std::isnan(point.y()) || std::isnan(point.z()))
        << "NaN found in right boundary at point " << i << " of segment " << segment.id;
      EXPECT_FALSE(std::isinf(point.x()) || std::isinf(point.y()) || std::isinf(point.z()))
        << "Infinite value found in right boundary at point " << i << " of segment " << segment.id;
    }
  }
}

TEST_F(LaneletIntegrationTest, CheckReasonableCoordinateRanges)
{
  // First, get the bounds from the original lanelet map
  float min_x = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float min_y = std::numeric_limits<float>::max();
  float max_y = std::numeric_limits<float>::lowest();
  float min_z = std::numeric_limits<float>::max();
  float max_z = std::numeric_limits<float>::lowest();

  // Calculate bounds from the original lanelet map
  for (const auto & lanelet : lanelet_map_ptr_->laneletLayer) {
    // Check centerline points
    for (const auto & point : lanelet.centerline3d()) {
      min_x = std::min(min_x, static_cast<float>(point.x()));
      max_x = std::max(max_x, static_cast<float>(point.x()));
      min_y = std::min(min_y, static_cast<float>(point.y()));
      max_y = std::max(max_y, static_cast<float>(point.y()));
      min_z = std::min(min_z, static_cast<float>(point.z()));
      max_z = std::max(max_z, static_cast<float>(point.z()));
    }

    // Check left boundary points
    for (const auto & point : lanelet.leftBound3d()) {
      min_x = std::min(min_x, static_cast<float>(point.x()));
      max_x = std::max(max_x, static_cast<float>(point.x()));
      min_y = std::min(min_y, static_cast<float>(point.y()));
      max_y = std::max(max_y, static_cast<float>(point.y()));
      min_z = std::min(min_z, static_cast<float>(point.z()));
      max_z = std::max(max_z, static_cast<float>(point.z()));
    }

    // Check right boundary points
    for (const auto & point : lanelet.rightBound3d()) {
      min_x = std::min(min_x, static_cast<float>(point.x()));
      max_x = std::max(max_x, static_cast<float>(point.x()));
      min_y = std::min(min_y, static_cast<float>(point.y()));
      max_y = std::max(max_y, static_cast<float>(point.y()));
      min_z = std::min(min_z, static_cast<float>(point.z()));
      max_z = std::max(max_z, static_cast<float>(point.z()));
    }
  }

  // Add small tolerance for floating point comparisons and potential interpolation overshoot
  const float tolerance = 0.1f;  // 10cm tolerance
  const float min_x_allowed = min_x - tolerance;
  const float max_x_allowed = max_x + tolerance;
  const float min_y_allowed = min_y - tolerance;
  const float max_y_allowed = max_y + tolerance;
  const float min_z_allowed = min_z - tolerance;
  const float max_z_allowed = max_z + tolerance;

  // Now convert and check that interpolated points are within bounds
  auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_ptr_);

  EXPECT_FALSE(lane_segments.lane_segments.empty());

  // Check all interpolated points are within the original map bounds
  for (const auto & segment : lane_segments.lane_segments) {
    const auto & waypoints = segment.centerline;

    for (size_t i = 0; i < waypoints.size(); ++i) {
      const auto & point = waypoints[i];

      // Check coordinate ranges
      EXPECT_GE(point.x(), min_x_allowed)
        << "Interpolated X coordinate below original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.x() << ", Min allowed: " << min_x_allowed;
      EXPECT_LE(point.x(), max_x_allowed)
        << "Interpolated X coordinate above original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.x() << ", Max allowed: " << max_x_allowed;
      EXPECT_GE(point.y(), min_y_allowed)
        << "Interpolated Y coordinate below original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.y() << ", Min allowed: " << min_y_allowed;
      EXPECT_LE(point.y(), max_y_allowed)
        << "Interpolated Y coordinate above original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.y() << ", Max allowed: " << max_y_allowed;
      EXPECT_GE(point.z(), min_z_allowed)
        << "Interpolated Z coordinate below original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.z() << ", Min allowed: " << min_z_allowed;
      EXPECT_LE(point.z(), max_z_allowed)
        << "Interpolated Z coordinate above original map bounds at point " << i << " of segment "
        << segment.id << ". Value: " << point.z() << ", Max allowed: " << max_z_allowed;
    }

    // Also check boundaries
    for (size_t i = 0; i < segment.left_boundary.size(); ++i) {
      const auto & point = segment.left_boundary[i];
      EXPECT_GE(point.x(), min_x_allowed)
        << "Left boundary X out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_LE(point.x(), max_x_allowed)
        << "Left boundary X out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_GE(point.y(), min_y_allowed)
        << "Left boundary Y out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_LE(point.y(), max_y_allowed)
        << "Left boundary Y out of bounds at point " << i << " of segment " << segment.id;
    }

    for (size_t i = 0; i < segment.right_boundary.size(); ++i) {
      const auto & point = segment.right_boundary[i];
      EXPECT_GE(point.x(), min_x_allowed)
        << "Right boundary X out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_LE(point.x(), max_x_allowed)
        << "Right boundary X out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_GE(point.y(), min_y_allowed)
        << "Right boundary Y out of bounds at point " << i << " of segment " << segment.id;
      EXPECT_LE(point.y(), max_y_allowed)
        << "Right boundary Y out of bounds at point " << i << " of segment " << segment.id;
    }
  }
}

TEST_F(LaneletIntegrationTest, LaneTensorHoldsBoundaryPoints)
{
  using ::diffusion_planner::adapter::LB_X;
  using ::diffusion_planner::adapter::LB_Y;
  using ::diffusion_planner::adapter::NUM_SEGMENTS_IN_LANE;
  using ::diffusion_planner::adapter::POINTS_PER_SEGMENT;
  using ::diffusion_planner::adapter::RB_X;
  using ::diffusion_planner::adapter::RB_Y;
  using ::diffusion_planner::adapter::SEGMENT_POINT_DIM;

  const ::diffusion_planner::adapter::LaneSegmentContext context(lanelet_map_ptr_);
  const auto lane_segments = convert_to_internal_lanelet_map(lanelet_map_ptr_);
  ASSERT_FALSE(lane_segments.lane_segments.empty());

  // Ego at the first point of the first lane; map to ego frame by translation only
  const auto & origin = lane_segments.lane_segments.front().centerline.front();
  Eigen::Matrix4d map_to_ego = Eigen::Matrix4d::Identity();
  map_to_ego(0, 3) = -origin.x();
  map_to_ego(1, 3) = -origin.y();
  map_to_ego(2, 3) = -origin.z();
  const auto indices = context.select_lane_segment_indices(map_to_ego, NUM_SEGMENTS_IN_LANE);
  ASSERT_FALSE(indices.empty());

  const auto [lanes, lane_types, speed_limits] =
    context.create_tensor_data_from_indices(map_to_ego, indices, NUM_SEGMENTS_IN_LANE);
  ASSERT_EQ(lanes.shape(2), static_cast<size_t>(SEGMENT_POINT_DIM));

  // Each point holds the left and right boundary points in the ego frame, without the centerline
  constexpr double tolerance_m = 1e-4;
  for (size_t s = 0; s < std::min(indices.size(), static_cast<size_t>(NUM_SEGMENTS_IN_LANE)); ++s) {
    const auto & segment = lane_segments.lane_segments[indices[s]];
    for (int64_t p = 0; p < POINTS_PER_SEGMENT; ++p) {
      EXPECT_NEAR(lanes(s, p, LB_X), segment.left_boundary[p].x() - origin.x(), tolerance_m);
      EXPECT_NEAR(lanes(s, p, LB_Y), segment.left_boundary[p].y() - origin.y(), tolerance_m);
      EXPECT_NEAR(lanes(s, p, RB_X), segment.right_boundary[p].x() - origin.x(), tolerance_m);
      EXPECT_NEAR(lanes(s, p, RB_Y), segment.right_boundary[p].y() - origin.y(), tolerance_m);
    }
  }
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}

TEST(LaneletRouteTrafficLightIntegration, UsesTheOnlinePerGroupSelection)
{
  using autoware::ml_planner::LaneletRoute;
  using autoware::ml_planner::MLPlannerCore;
  using autoware::ml_planner::MLPlannerParams;
  using autoware::ml_planner::Odometry;
  using autoware::ml_planner::TrackedObjects;
  using autoware_perception_msgs::msg::TrafficLightElement;
  using autoware_perception_msgs::msg::TrafficLightGroupArray;

  const auto line = [](double x0, double y0, double x1, double y1) {
    return lanelet::LineString3d(
      lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), x0, y0, 0.0),
                                lanelet::Point3d(lanelet::utils::getId(), x1, y1, 0.0)});
  };
  lanelet::Lanelet lane(lanelet::utils::getId(), line(0, 2, 30, 2), line(0, -2, 30, -2));
  lane.setAttribute(lanelet::AttributeName::Subtype, lanelet::AttributeValueString::Road);
  const auto light_id = lanelet::utils::getId();
  lane.addRegulatoryElement(lanelet::TrafficLight::make(light_id, {}, {line(15, 2, 15, -2)}));
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(lane);

  MLPlannerParams params{};
  params.batch_size = 1;
  params.noise_scale_list = {0.0};
  params.traffic_light_group_msg_timeout_seconds = 6.0;
  MLPlannerCore core(params, {});
  core.set_map(map);

  auto route = std::make_shared<LaneletRoute>();
  route->header.frame_id = "map";
  route->header.stamp.sec = 1;
  route->goal_pose.orientation.w = 1.0;
  auto & segment = route->segments.emplace_back();
  segment.preferred_primitive.id = lane.id();
  segment.primitives = {segment.preferred_primitive};
  auto odometry = std::make_shared<Odometry>();
  odometry->header.frame_id = "map";
  odometry->child_frame_id = "base_link";
  odometry->header.stamp.sec = 1;
  odometry->header.stamp.nanosec = 200'000'000;
  odometry->pose.pose.orientation.w = 1.0;
  const auto report = [](int64_t id, uint32_t nanosec, uint8_t color) {
    TrafficLightGroupArray msg;
    msg.stamp.sec = 1;
    msg.stamp.nanosec = nanosec;
    auto & group = msg.traffic_light_groups.emplace_back();
    group.traffic_light_group_id = id;
    auto & element = group.elements.emplace_back();
    element.color = color;
    element.shape = TrafficLightElement::CIRCLE;
    element.status = TrafficLightElement::SOLID_ON;
    element.confidence = 0.9F;
    return msg;
  };
  const auto other = report(lanelet::utils::getId(), 100'000'000, TrafficLightElement::RED);
  const auto on_route = report(light_id, 0, TrafficLightElement::GREEN);
  const auto future = report(light_id, 250'000'000, TrafficLightElement::RED);
  t4scene::ros2::generation::SceneBuilder builder(autoware::ml_planner::utils::scene_config_path());
  const auto anchor = rclcpp::Time(odometry->header.stamp).nanoseconds();
  // The route group arrives after another group's newer-stamped report.
  ASSERT_TRUE(builder.ingest(other, anchor));
  ASSERT_TRUE(builder.ingest(on_route, anchor));
  ASSERT_TRUE(builder.ingest(future, anchor));
  ASSERT_TRUE(builder.ingest(*route, anchor));
  ASSERT_TRUE(builder.ingest(*odometry, anchor));
  autoware_vehicle_msgs::msg::SteeringReport steering;
  steering.stamp = odometry->header.stamp;
  ASSERT_TRUE(builder.ingest(steering, anchor));
  autoware_vehicle_msgs::msg::TurnIndicatorsReport indicator;
  indicator.stamp = odometry->header.stamp;
  indicator.report = autoware_vehicle_msgs::msg::TurnIndicatorsReport::DISABLE;
  ASSERT_TRUE(builder.ingest(indicator, anchor));
  const auto signals =
    builder.build_window(anchor, {"online"}, anchor).current_frame().traffic_lights;
  ASSERT_TRUE(signals && signals->group_ids && signals->element_timestamps_ns);
  ASSERT_EQ(signals->group_ids->size(), 2U);
  EXPECT_EQ(signals->element_timestamps_ns->at(0), 1'100'000'000);
  EXPECT_EQ(signals->element_timestamps_ns->at(1), 1'000'000'000);
  constexpr t4scene::Transform3D identity{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                          0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
  const auto compute = [&](const Odometry::ConstSharedPtr & current) {
    const auto time = rclcpp::Time(current->header.stamp).nanoseconds();
    builder.discard_before(time - builder.window_retention_ns());
    auto scene = builder.build_window(time, {"route-traffic-light"}, time);
    scene.global_origin_3d = identity;
    scene.ego->shape.emplace();
    scene.ego->shape->length = 4.5;
    scene.ego->shape->width = 2.0;
    scene.ego->shape->wheel_base = 2.8;
    scene.ego->shape->base_link_to_front = 3.5;
    scene.map.emplace();
    scene.map->global_origin_3d = identity;
    scene.map->lanelet_map = map;
    scene.map->has_elevation = true;
    return core.create_input_data(scene, current, TrackedObjects{}, route);
  };
  const auto first = compute(odometry);
  ASSERT_TRUE(first.has_value()) << first.error();
  EXPECT_FLOAT_EQ(first->at("lane_traffic_light_past")(0, 0, 30, 0), 1.0F);  // GREEN
  EXPECT_EQ(core.get_first_traffic_light_on_route(), on_route.traffic_light_groups.front());

  const auto expect_unknown = [&](const Odometry::ConstSharedPtr & current) {
    const auto result = compute(current);
    ASSERT_TRUE(result.has_value()) << result.error();
    EXPECT_FLOAT_EQ(result->at("lane_traffic_light_past")(0, 0, 30, 3), 1.0F);  // UNKNOWN
    const auto expired = core.get_first_traffic_light_on_route();
    EXPECT_EQ(expired.traffic_light_group_id, light_id);
    ASSERT_EQ(expired.elements.size(), 1U);
    EXPECT_EQ(expired.elements.front().color, TrafficLightElement::UNKNOWN);
  };

  // The runtime timeout may be stricter than the online profile.
  auto stricter = params;
  stricter.traffic_light_group_msg_timeout_seconds = 0.1;
  core.update_params(stricter);
  expect_unknown(odometry);

  // A long runtime timeout cannot extend the profile's 200 ms validity.
  core.update_params(params);
  auto later = std::make_shared<Odometry>(*odometry);
  ++later->header.stamp.nanosec;
  ASSERT_TRUE(builder.ingest(*later, anchor + 1));
  expect_unknown(later);
}
