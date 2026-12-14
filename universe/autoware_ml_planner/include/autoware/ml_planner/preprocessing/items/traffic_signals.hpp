// Copyright 2025 TIER IV, Inc.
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

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__TRAFFIC_SIGNALS_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__TRAFFIC_SIGNALS_HPP_

#include "autoware/ml_planner/preprocessing/message_view.hpp"

#include <Eigen/Core>
#include <rclcpp/duration.hpp>
#include <rclcpp/time.hpp>
#include <xtensor/xarray.hpp>

#include <autoware_perception_msgs/msg/detail/traffic_light_group__struct.hpp>
#include <autoware_perception_msgs/msg/detail/traffic_light_group_array__struct.hpp>
#include <autoware_perception_msgs/msg/traffic_signal.hpp>

#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_traffic_rules/TrafficRules.h>

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace autoware::ml_planner::preprocess
{
/**
 * @brief Represents a traffic signal with a timestamp.
 */
struct TrafficSignalStamped
{
  builtin_interfaces::msg::Time stamp;                      ///< Timestamp of the signal.
  autoware_perception_msgs::msg::TrafficLightGroup signal;  ///< Traffic light group.
};

/**
 * @brief Builds a traffic signal map from a window of TrafficLightGroupArray messages.
 *
 * Stateless: the result is fully determined by the given messages and time.
 * For each traffic light group id, the latest signal in the window is kept;
 * signals older than time_threshold_seconds relative to current_time are
 * discarded.
 *
 * @param msgs Chronological window of TrafficLightGroupArray messages.
 * @param current_time The reference time used for the age check.
 * @param time_threshold_seconds Signals older than this threshold (in seconds) are discarded.
 * @return Map of the latest valid traffic signal per lanelet ID.
 */
std::map<lanelet::Id, TrafficSignalStamped> create_traffic_signal_map(
  const std::deque<autoware_perception_msgs::msg::TrafficLightGroupArray> & msgs,
  const rclcpp::Time & current_time, const double time_threshold_seconds);

// Traffic-light tokens: one token per physical traffic light of the map. The rules here must
// stay equal to the ones that made the model's training data, or the model sees inputs it was
// not trained on.

/// One physical light of the map.
struct TrafficLightTokenEntry
{
  Eigen::Vector3d position;   ///< Mean of the line string points, map frame.
  Eigen::Vector2d facing;     ///< Unit vector the light faces, map frame (after the flip check).
  bool is_pedestrian{false};  ///< All groups of the light belong to a crosswalk.
  std::vector<int64_t> group_ids;  ///< Traffic light regulatory elements that refer to it.
};

/// All physical lights of one map, sorted by id.
struct TrafficLightTokenTable
{
  std::vector<TrafficLightTokenEntry> lights;
};

/// The tokens of one frame.
struct TrafficLightTokens
{
  /// (NUM_TRAFFIC_LIGHT_TOKENS, TRAFFIC_LIGHT_TOKEN_DIM), x and y in metres (not normalized).
  xt::xarray<float> lights;
  /// (NUM_TRAFFIC_LIGHT_TOKENS, num_past_steps, TRAFFIC_LIGHT_STATE_DIM), 0 / 1.
  xt::xarray<float> past;
  /// (NUM_TRAFFIC_LIGHT_TOKENS, num_future_steps, TRAFFIC_LIGHT_STATE_DIM), 0 / 1.
  xt::xarray<float> future;
};

/**
 * @brief Read every physical traffic light of the map (once per map).
 */
TrafficLightTokenTable build_traffic_light_token_table(
  const std::shared_ptr<const lanelet::LaneletMap> & lanelet_map_ptr);

/**
 * @brief Build the tokens of one frame.
 *
 * Lights inside the map box of the ego frame (LANE_MASK_FORWARD_M ahead, LANE_MASK_BACKWARD_M
 * behind, LANE_MASK_RANGE_M to each side), nearest first, at most NUM_TRAFFIC_LIGHT_TOKENS, no
 * height filter. The state of a light at a past grid time is merged from the reports of its
 * groups: all known reports equal -> that state, otherwise unknown. A report is valid at a grid
 * time when it is the newest one at or before it and not older than timeout_s. The future holds
 * the current state; an amber circle lasts 3 s in total and then turns into a red circle.
 *
 * Past grid: current_time - (num_past_steps - 1 - t) * time_step_s, so the last step is the frame
 * time. Future grid: current_time + (t + 1) * time_step_s.
 */
TrafficLightTokens create_traffic_light_tokens(
  const TrafficLightTokenTable & table,
  const MessageView<autoware_perception_msgs::msg::TrafficLightGroupArray> & traffic_signals_msgs,
  const Eigen::Matrix4d & map_to_ego_transform, const rclcpp::Time & current_time,
  const int64_t num_past_steps, const int64_t num_future_steps, const double time_step_s,
  const double timeout_s);

}  // namespace autoware::ml_planner::preprocess
#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__TRAFFIC_SIGNALS_HPP_
