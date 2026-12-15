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

#include "scenario/scene.hpp"

#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware/point_types/types.hpp>
#include <rclcpp/rclcpp.hpp>

#include <autoware_internal_planning_msgs/msg/candidate_trajectories.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <lanelet2_core/LaneletMap.h>

#include <chrono>
#include <memory>
#include <utility>

namespace autoware::mppi_optimizer::scenario
{
using Map = autoware_map_msgs::msg::LaneletMapBin;
using Route = autoware_planning_msgs::msg::LaneletRoute;
using Candidates = autoware_internal_planning_msgs::msg::CandidateTrajectories;
using Accel = geometry_msgs::msg::AccelWithCovarianceStamped;
using Steering = autoware_vehicle_msgs::msg::SteeringReport;

// Construct a simple synthetic lane around the ideal path, independent of injected noise.
std::pair<Map, Route> fixture(const Path & path)
{
  auto boundary = [&](double offset) {
    lanelet::LineString3d line(lanelet::utils::getId());
    line.setAttribute("type", "road_border");
    const int n = static_cast<int>(std::ceil(path.length()));
    for (int i = -1; i <= n; ++i) {
      const auto p = path.at(std::max(0, i) * path.length() / n);
      const double dx = i < 0 ? -10 : 0;
      line.push_back(
        lanelet::Point3d(
          lanelet::utils::getId(), p.x + dx * std::cos(p.yaw) - offset * std::sin(p.yaw),
          p.y + dx * std::sin(p.yaw) + offset * std::cos(p.yaw), p.z));
    }
    return line;
  };
  lanelet::Lanelet lane(lanelet::utils::getId(), boundary(3.5), boundary(-3.5));
  lane.setAttribute("type", "lanelet");
  lane.setAttribute("subtype", "road");
  lane.setAttribute("location", "urban");
  lane.setAttribute("one_way", "yes");
  lane.setAttribute("speed_limit", "50");
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(lane);
  auto bin = autoware::experimental::lanelet2_utils::to_autoware_map_msgs(map);
  bin.header.frame_id = "map";
  Route route;
  route.header = bin.header;
  route.start_pose = message(path.at(0));
  route.goal_pose = message(path.at(path.length()));
  route.uuid.uuid[0] = 1;
  auto & segment = route.segments.emplace_back();
  segment.preferred_primitive.id = lane.id();
  segment.preferred_primitive.primitive_type = "lane";
  segment.primitives.push_back(segment.preferred_primitive);
  return {bin, route};
}

sensor_msgs::msg::PointCloud2 vegetationCloud(const Scene & scene)
{
  sensor_msgs::msg::PointCloud2 cloud;
  sensor_msgs::PointCloud2Modifier fields(cloud);
  using Field = sensor_msgs::msg::PointField;
  fields.setPointCloud2Fields(
    4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32, "class_id", 1,
    Field::UINT8);
  cloud.point_step = 16;  // Pad each record to keep XYZ aligned.
  cloud.height = 1;
  fields.resize(scene.vegetation.size());
  if (scene.vegetation.empty()) return cloud;
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<uint8_t> id(cloud, "class_id");
  for (const auto & p : scene.vegetation) {
    *x = p.x;
    *y = p.y;
    *z = scene.initial.pose.z + 1.0;
    *id = static_cast<uint8_t>(autoware::point_types::PointCloudClassification::VEGETATION);
    ++x;
    ++y;
    ++z;
    ++id;
  }
  return cloud;
}

void publish()
{
  auto node = std::make_shared<rclcpp::Node>("mppi_scenario_publisher");
  const Scene scene(YAML::LoadFile(node->declare_parameter<std::string>("scenario", "")));
  const Path path(scene.geometry);
  const auto qos = rclcpp::QoS(1).transient_local();
  auto map = node->create_publisher<Map>("map", qos);
  auto route = node->create_publisher<Route>("route", qos);
  auto odom = node->create_publisher<Odometry>("odometry", 1);
  auto accel = node->create_publisher<Accel>("acceleration", 1);
  auto steer = node->create_publisher<Steering>("steering", 1);
  auto tracked = node->create_publisher<TrackedObjects>("tracked_objects", 1);
  auto predictions = node->create_publisher<PredictedObjects>("predictions", 1);
  auto cloud = vegetationCloud(scene);
  auto pointcloud = node->create_publisher<sensor_msgs::msg::PointCloud2>(
    "pointcloud", rclcpp::SensorDataQoS().keep_last(1));
  auto candidates = node->create_publisher<Candidates>("reference_trajectories", 1);
  auto [bin, route_msg] = fixture(path);
  bin.header.stamp = node->now();
  route_msg.header = bin.header;
  map->publish(bin);
  route->publish(route_msg);
  const auto & ego = scene.initial;
  int tick = 0;
  auto timer = node->create_wall_timer(std::chrono::milliseconds(100), [&]() {
    auto ref = scene.reference(path, ego.pose, tick++);
    ref.header.stamp = node->now();
    Odometry state;
    state.header = ref.header;
    state.child_frame_id = "base_link";
    state.pose.pose = message(ego.pose);
    state.twist.twist.linear.x = ego.speed;
    odom->publish(state);
    Accel a;
    a.header = state.header;
    a.header.frame_id = "base_link";
    a.accel.accel.linear.x = ego.accel;
    accel->publish(a);
    Steering w;
    w.stamp = state.header.stamp;
    w.steering_tire_angle = ego.steer;
    steer->publish(w);
    auto objects = scene.objects(0);
    objects.header = state.header;
    tracked->publish(objects);
    predictions->publish(scene.predictions(objects, 0));
    cloud.header = state.header;
    pointcloud->publish(cloud);
    Candidates msg;
    auto & candidate = msg.candidate_trajectories.emplace_back();
    candidate.header = ref.header;
    candidate.points = ref.points;
    candidates->publish(msg);
  });
  rclcpp::spin(node);
}
}  // namespace autoware::mppi_optimizer::scenario

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    autoware::mppi_optimizer::scenario::publish();
  } catch (const std::exception & e) {
    RCLCPP_ERROR(rclcpp::get_logger("mppi_scenario_publisher"), "%s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
