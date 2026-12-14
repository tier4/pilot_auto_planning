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

#include "autoware/ml_planner/preprocessing/items/traffic_signals.hpp"

#include "autoware/ml_planner/dimensions.hpp"

#include <Eigen/Core>
#include <rclcpp/time.hpp>

#include <autoware_perception_msgs/msg/traffic_light_element.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <deque>
#include <set>
#include <vector>

namespace autoware::ml_planner::test
{

using autoware_perception_msgs::msg::TrafficLightElement;
using autoware_perception_msgs::msg::TrafficLightGroup;
using autoware_perception_msgs::msg::TrafficLightGroupArray;

constexpr int64_t PAST_STEPS = 31;
constexpr int64_t FUTURE_STEPS = 80;
constexpr double STEP_S = 0.1;
constexpr double TIMEOUT_S = 0.2;
constexpr int64_t FRAME_NS = 100'000'000'000;  // frame time 100 s
// State channels
constexpr int64_t GREEN = 0;
constexpr int64_t AMBER = 1;
constexpr int64_t RED = 2;
constexpr int64_t UNKNOWN = 3;
constexpr int64_t LEFT_ARROW = 4;
constexpr int64_t UP_ARROW = 5;
constexpr int64_t RIGHT_ARROW = 6;

TrafficLightElement element(const uint8_t color, const uint8_t shape, const float confidence = 1.0F)
{
  TrafficLightElement out;
  out.color = color;
  out.shape = shape;
  out.status = TrafficLightElement::SOLID_ON;
  out.confidence = confidence;
  return out;
}

TrafficLightGroup group(const int64_t id, const std::vector<TrafficLightElement> & elements)
{
  TrafficLightGroup out;
  out.traffic_light_group_id = id;
  out.elements = elements;
  return out;
}

TrafficLightGroupArray report(const int64_t stamp_ns, const std::vector<TrafficLightGroup> & groups)
{
  TrafficLightGroupArray msg;
  msg.stamp = rclcpp::Time(stamp_ns, RCL_ROS_TIME);
  msg.traffic_light_groups = groups;
  return msg;
}

// A vehicle light x m ahead of the ego, facing it, used by one group.
preprocess::TrafficLightTokenEntry light(const double x, const int64_t group_id)
{
  preprocess::TrafficLightTokenEntry entry;
  entry.position = Eigen::Vector3d(x, 0.0, 0.0);
  entry.facing = Eigen::Vector2d(-1.0, 0.0);
  entry.group_ids = {group_id};
  return entry;
}

preprocess::TrafficLightTokens build(
  const std::vector<preprocess::TrafficLightTokenEntry> & lights,
  const std::deque<TrafficLightGroupArray> & messages)
{
  preprocess::TrafficLightTokenTable table;
  table.lights = lights;
  const preprocess::MessageView<TrafficLightGroupArray> view(messages);
  return preprocess::create_traffic_light_tokens(
    table, view, Eigen::Matrix4d::Identity(), rclcpp::Time(FRAME_NS, RCL_ROS_TIME), PAST_STEPS,
    FUTURE_STEPS, STEP_S, TIMEOUT_S);
}

// The channels that are set in one state vector.
std::set<int64_t> set_channels(const xt::xarray<float> & states, const size_t slot, const size_t t)
{
  std::set<int64_t> out;
  for (int64_t c = 0; c < TRAFFIC_LIGHT_STATE_DIM; ++c) {
    if (states(slot, t, static_cast<size_t>(c)) > 0.5F) {
      out.insert(c);
    }
  }
  return out;
}

TEST(TrafficLightTokensTest, ReducesEachReportToOneState)
{
  using E = TrafficLightElement;
  const std::deque<TrafficLightGroupArray> messages = {report(
    FRAME_NS - 50'000'000,
    {group(1, {element(E::RED, E::CIRCLE), element(E::GREEN, E::RIGHT_ARROW)}),
     group(2, {element(E::GREEN, E::CIRCLE, 0.4F), element(E::RED, E::CIRCLE, 0.9F)}),
     group(3, {element(E::AMBER, E::UNKNOWN)}), group(4, {element(E::GREEN, E::LEFT_ARROW)})})};

  const auto tokens =
    build({light(10.0, 1), light(20.0, 2), light(30.0, 3), light(40.0, 4)}, messages);

  const size_t now = PAST_STEPS - 1;
  EXPECT_EQ(set_channels(tokens.past, 0, now), (std::set<int64_t>{RED, RIGHT_ARROW}));
  // The circle with the highest confidence gives the colour.
  EXPECT_EQ(set_channels(tokens.past, 1, now), (std::set<int64_t>{RED}));
  // A known colour of unknown shape counts as a circle when there is no circle.
  EXPECT_EQ(set_channels(tokens.past, 2, now), (std::set<int64_t>{AMBER}));
  EXPECT_EQ(set_channels(tokens.past, 3, now), (std::set<int64_t>{UNKNOWN, LEFT_ARROW}));
}

TEST(TrafficLightTokensTest, FutureHoldsTheStateAndAmberTurnsRedAfterThreeSeconds)
{
  using E = TrafficLightElement;
  // One report per past grid time: light 1 green with the up arrow, light 2 green and amber for
  // the last 10 steps (1 s).
  std::deque<TrafficLightGroupArray> messages;
  for (int64_t t = 0; t < PAST_STEPS; ++t) {
    const int64_t stamp_ns = FRAME_NS - (PAST_STEPS - 1 - t) * 100'000'000;
    const uint8_t second_color = t >= PAST_STEPS - 10 ? E::AMBER : E::GREEN;
    messages.push_back(report(
      stamp_ns, {group(1, {element(E::GREEN, E::CIRCLE), element(E::GREEN, E::UP_ARROW)}),
                 group(2, {element(second_color, E::CIRCLE)})}));
  }

  const auto tokens = build({light(10.0, 1), light(20.0, 2)}, messages);

  for (size_t t = 0; t < static_cast<size_t>(FUTURE_STEPS); ++t) {
    EXPECT_EQ(set_channels(tokens.future, 0, t), (std::set<int64_t>{GREEN, UP_ARROW}));
    // 10 steps of amber in the past: 20 more steps of amber, then red.
    EXPECT_EQ(set_channels(tokens.future, 1, t), (std::set<int64_t>{t < 20 ? AMBER : RED}));
    EXPECT_TRUE(set_channels(tokens.future, 2, t).empty());
  }
}

TEST(TrafficLightTokensTest, BuildsTheTokensOfOneFrame)
{
  using E = TrafficLightElement;
  // One report 0.05 s before the frame: the last past step is red, the earlier ones have no
  // report yet and are unknown.
  const std::deque<TrafficLightGroupArray> messages = {
    report(FRAME_NS - 50'000'000, {group(100, {element(E::RED, E::CIRCLE)})})};
  preprocess::TrafficLightTokenEntry near = light(10.0, 100);
  near.position.y() = 2.0;

  // The light 500 m ahead is outside the map box: one token, the other slots stay zero.
  const auto tokens = build({light(500.0, 200), near}, messages);

  const std::vector<float> expected = {10.0F, 2.0F, -1.0F, 0.0F, 0.0F};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(tokens.lights(0, i), expected[i], 1e-6);
    EXPECT_EQ(tokens.lights(1, i), 0.0F);
  }
  EXPECT_EQ(set_channels(tokens.past, 0, PAST_STEPS - 1), (std::set<int64_t>{RED}));
  EXPECT_EQ(set_channels(tokens.past, 0, PAST_STEPS - 2), (std::set<int64_t>{UNKNOWN}));
  EXPECT_TRUE(set_channels(tokens.past, 1, PAST_STEPS - 1).empty());
  EXPECT_EQ(tokens.lights.shape(0), static_cast<size_t>(NUM_TRAFFIC_LIGHT_TOKENS));
}

}  // namespace autoware::ml_planner::test
