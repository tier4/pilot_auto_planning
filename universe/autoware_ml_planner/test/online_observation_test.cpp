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

#include "autoware/ml_planner/ml_planner_node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace autoware::ml_planner
{
class OnlineObservationTest : public ::testing::Test
{
protected:
  static constexpr int64_t second = 1'000'000'000;

  static rclcpp::NodeOptions node_options()
  {
    const auto params = ament_index_cpp::get_package_share_directory("autoware_test_utils") +
                        "/config/test_vehicle_info.param.yaml";
    return rclcpp::NodeOptions().arguments({"--ros-args", "--params-file", params});
  }

  template <typename Message, typename Check>
  void publish_and_poll(
    rclcpp::Publisher<Message> & publisher, const Message & message, int receipt, Check check)
  {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < deadline) {
      if (publisher.get_subscription_count() > 0) {
        publisher.publish(message);
        node_->poll_scene_inputs(receipt * second);
        if (check()) {
          return;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    FAIL() << "No expected observation on " << publisher.get_topic_name();
  }

  void SetUp() override { node_ = std::make_shared<MLPlanner>(node_options()); }

  int anchor() const { return node_->odometry_ ? node_->odometry_->header.stamp.sec : -1; }

  double speed() const { return node_->odometry_->twist.twist.linear.x; }

  auto window(int receipt) const
  {
    return node_->scene_builder_->build_window_with_route(
      anchor() * second, {"test"}, receipt * second);
  }

  bool retains_tracking(int stamp) const { return node_->tracked_batches_.count(stamp * second); }

  std::shared_ptr<MLPlanner> node_;
};

TEST_F(OnlineObservationTest, PolledMessagesUseDecisionTimeAndKeepFirstPeriodicMeasurement)
{
  auto source = std::make_shared<rclcpp::Node>("online_observation_source");
  auto odometry = source->create_publisher<Odometry>("ml_planner/input/odometry", rclcpp::QoS{1});

  Odometry msg;
  msg.header.frame_id = "map";
  msg.child_frame_id = "base_link";
  msg.pose.pose.orientation.w = 1.0;
  msg.header.stamp.sec = 10;
  msg.twist.twist.linear.x = 2.0;
  publish_and_poll(*odometry, msg, 20, [&] { return anchor() == 10; });
  ASSERT_EQ(anchor(), 10);
  EXPECT_EQ(speed(), 2.0);

  // The header precedes both decisions, but only the second decision has polled it.
  auto route = source->create_publisher<LaneletRoute>(
    "ml_planner/input/route", rclcpp::QoS{1}.transient_local());
  LaneletRoute route_msg;
  route_msg.header = msg.header;
  route_msg.goal_pose.orientation.w = 1.0;
  auto & segment = route_msg.segments.emplace_back();
  segment.preferred_primitive.id = 101;
  segment.primitives = {segment.preferred_primitive};
  publish_and_poll(*route, route_msg, 21, [&] { return window(21).active_route != nullptr; });
  EXPECT_FALSE(window(20).active_route);
  ASSERT_TRUE(window(21).active_route);
  EXPECT_EQ(window(21).active_route->segments.front().preferred_primitive.id, 101);

  route_msg.header.stamp.sec = 9;
  segment.preferred_primitive.id = 102;
  segment.primitives = {segment.preferred_primitive};
  publish_and_poll(*route, route_msg, 22, [&] {
    const auto active = window(22).active_route;
    return active && active->segments.front().preferred_primitive.id == 102;
  });
  ASSERT_TRUE(window(22).active_route);
  EXPECT_EQ(window(22).active_route->segments.front().preferred_primitive.id, 102);

  msg.twist.twist.linear.x = 99.0;
  odometry->publish(msg);
  // A different topic establishes a later poll while the original stamp remains active.
  auto tracking =
    source->create_publisher<TrackedObjects>("ml_planner/input/tracked_objects", rclcpp::QoS{1});
  TrackedObjects tracked;
  tracked.header = msg.header;
  publish_and_poll(*tracking, tracked, 23, [&] { return retains_tracking(10); });
  EXPECT_TRUE(retains_tracking(10));
  EXPECT_EQ(speed(), 2.0);

  msg.header.stamp.sec = 16;
  msg.twist.twist.linear.x = 3.0;
  publish_and_poll(*odometry, msg, 24, [&] { return anchor() == 16; });
  EXPECT_EQ(anchor(), 16);
  EXPECT_FALSE(retains_tracking(10));
}

TEST_F(OnlineObservationTest, FreshTrafficSignalBecomesVisibleOnlyAfterPolling)
{
  using autoware_perception_msgs::msg::TrafficLightGroupArray;
  auto source = std::make_shared<rclcpp::Node>("late_traffic_light_source");
  auto odometry = source->create_publisher<Odometry>("ml_planner/input/odometry", rclcpp::QoS{1});
  Odometry pose;
  pose.header.frame_id = "map";
  pose.child_frame_id = "base_link";
  pose.header.stamp.sec = 15;
  pose.pose.pose.orientation.w = 1.0;
  publish_and_poll(*odometry, pose, 15, [&] { return anchor() == 15; });

  auto signals = source->create_publisher<TrafficLightGroupArray>(
    "ml_planner/input/traffic_signals", rclcpp::QoS{10});
  TrafficLightGroupArray report;
  report.stamp.sec = 14;
  report.stamp.nanosec = 900'000'000;
  publish_and_poll(*signals, report, 16, [&] {
    const auto scene = window(16).scene;
    return scene.traffic_lights &&
           scene.traffic_lights->timestamps_ns->get(scene.current_index) == 14'900'000'000;
  });
  const auto before = window(15).scene;
  ASSERT_TRUE(before.traffic_lights);
  EXPECT_FALSE(before.traffic_lights->available.at(before.current_index));
}

TEST_F(OnlineObservationTest, RejectsInvalidTrafficLightTimeoutAtStartupAndRuntime)
{
  constexpr auto name = "traffic_light_group_msg_timeout_seconds";
  for (const double invalid :
       {-1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    auto options = node_options();
    options.append_parameter_override(name, invalid);
    EXPECT_THROW(std::make_shared<MLPlanner>(options), std::invalid_argument);
    EXPECT_FALSE(node_->set_parameter(rclcpp::Parameter(name, invalid)).successful);
    EXPECT_DOUBLE_EQ(node_->get_parameter(name).as_double(), 0.2);
  }
  EXPECT_TRUE(node_->set_parameter(rclcpp::Parameter(name, 0.0)).successful);
  EXPECT_DOUBLE_EQ(node_->get_parameter(name).as_double(), 0.0);
}
}  // namespace autoware::ml_planner
