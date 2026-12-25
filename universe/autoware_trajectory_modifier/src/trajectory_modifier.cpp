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

#include "autoware/trajectory_modifier/trajectory_modifier.hpp"

#include "autoware/trajectory_modifier/utils.hpp"

#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware_utils_system/stop_watch.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include <autoware_internal_debug_msgs/msg/float64_stamped.hpp>

#include <cctype>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

namespace autoware::trajectory_modifier
{
namespace
{
std::string processing_time_topic(const std::string & name)
{
  // Convert plugin class names to snake_case, keeping acronyms such as MPT together.
  std::string topic = "modifier_";
  for (std::size_t i = 0; i < name.size(); ++i) {
    const auto ch = static_cast<unsigned char>(name[i]);
    if (i > 0 && std::isupper(ch)) {
      const bool starts_word =
        i + 1 < name.size() && std::islower(static_cast<unsigned char>(name[i + 1]));
      if (!std::isupper(static_cast<unsigned char>(name[i - 1])) || starts_word) {
        topic += '_';
      }
    }
    topic += static_cast<char>(std::tolower(ch));
  }
  return topic + "/processing_time_ms";
}
}  // namespace

TrajectoryModifier::TrajectoryModifier(const rclcpp::NodeOptions & options)
: Node{"trajectory_modifier", options},
  param_listener_{
    std::make_unique<trajectory_modifier_params::ParamListener>(get_node_parameters_interface())},
  params_{param_listener_->get_params()},
  plugin_loader_{
    "autoware_trajectory_modifier",
    "autoware::trajectory_modifier::plugin::TrajectoryModifierPluginBase"},
  context_{std::make_shared<TrajectoryModifierContext>(this)}
{
  sub_map_ = create_subscription<autoware_map_msgs::msg::LaneletMapBin>(
    "~/input/vector_map", rclcpp::QoS{1}.transient_local(),
    std::bind(&TrajectoryModifier::on_map, this, std::placeholders::_1));
  trajectories_sub_ = create_subscription<CandidateTrajectories>(
    "~/input/trajectories", 1,
    std::bind(&TrajectoryModifier::on_trajectories, this, std::placeholders::_1));
  trajectories_pub_ = create_publisher<CandidateTrajectories>("~/output/trajectories", 1);
  trajectory_pub_ = create_publisher<Trajectory>("~/output/trajectory", 1);

  sub_current_odometry_ =
    namespace_polling::create_polling_subscriber<Odometry>(this, "~/input/odometry");
  sub_current_acceleration_ =
    namespace_polling::create_polling_subscriber<Acceleration>(this, "~/input/acceleration");
  sub_current_steering_ =
    namespace_polling::create_polling_subscriber<SteeringReport>(this, "~/input/steering_status");
  sub_objects_ =
    namespace_polling::create_polling_subscriber<PredictedObjects>(this, "~/input/objects");
  sub_tracked_objects_ =
    namespace_polling::create_polling_subscriber<TrackedObjects>(this, "~/input/tracked_objects");
  sub_pointcloud_ = namespace_polling::create_polling_subscriber<PointCloud2>(
    this, "~/input/pointcloud", autoware_utils_rclcpp::single_depth_sensor_qos());
  sub_traffic_lights_ = namespace_polling::create_polling_subscriber<
    autoware_perception_msgs::msg::TrafficLightGroupArray>(this, "~/input/traffic_signals");
  sub_route_ =
    namespace_polling::create_polling_subscriber<autoware_planning_msgs::msg::LaneletRoute>(
      this, "~/input/route", rclcpp::QoS{1}.transient_local());

  debug_processing_time_detail_pub_ = create_publisher<autoware_utils_debug::ProcessingTimeDetail>(
    "~/debug/processing_time_detail_ms", 1);
  debug_publisher_ =
    std::make_shared<autoware_utils_debug::BasicDebugPublisher<autoware::agnocast_wrapper::Node>>(
      this, "~/debug");
  time_keeper_ =
    std::make_shared<autoware_utils_debug::TimeKeeper>(debug_processing_time_detail_pub_);

  load_plugins();
  RCLCPP_INFO(get_logger(), "TrajectoryModifier initialized with %zu plugins", plugins_.size());
}

void TrajectoryModifier::on_map(
  // cppcheck-suppress unknownMacro ; defined by the agnocast wrapper headers
  AUTOWARE_MESSAGE_CONST_SHARED_PTR(autoware_map_msgs::msg::LaneletMapBin) msg)
{
  autoware_utils_debug::ScopedTimeTrack st(__func__, *time_keeper_);
  lanelet_map_bin_ptr_ = msg;
  lanelet_map_ptr_ = autoware::experimental::lanelet2_utils::remove_const(
    autoware::experimental::lanelet2_utils::from_autoware_map_msgs(*msg));
}

void TrajectoryModifier::load_plugins()
{
  plugins_.clear();
  for (std::size_t index = 0; index < params_.plugin_names.size(); ++index) {
    const auto & class_name = params_.plugin_names.at(index);
    if (!class_name.empty()) {
      load_plugin(class_name, index);
    }
  }
}

void TrajectoryModifier::load_plugin(
  const std::string & class_name, const std::size_t pipeline_index)
{
  try {
    auto modifier_plugin = plugin_loader_.createSharedInstance(class_name);
    const auto instance_name = class_name + "#" + std::to_string(pipeline_index);
    modifier_plugin->initialize(class_name, instance_name, this, time_keeper_, context_, params_);
    plugins_.push_back(std::move(modifier_plugin));
    RCLCPP_INFO(
      get_logger(), "Loaded trajectory modifier plugin '%s' as '%s'", class_name.c_str(),
      instance_name.c_str());
  } catch (const pluginlib::PluginlibException & error) {
    RCLCPP_ERROR(
      get_logger(), "Failed to load trajectory modifier plugin '%s': %s", class_name.c_str(),
      error.what());
  }
}

void TrajectoryModifier::update_params()
{
  try {
    auto updated_params = param_listener_->get_params();
    const bool pipeline_changed = updated_params.plugin_names != params_.plugin_names;
    params_ = std::move(updated_params);
    if (pipeline_changed) {
      load_plugins();
      return;
    }
    for (auto & modifier_plugin : plugins_) {
      modifier_plugin->update_params(params_);
    }
  } catch (const std::exception & error) {
    RCLCPP_WARN(get_logger(), "Failed to update parameters: %s", error.what());
  }
}

tl::expected<TrajectoryModifierData, std::string> TrajectoryModifier::make_input_data()
{
  TrajectoryModifierData data;
  context_->refresh_external_velocity_limit();
  data.has_external_velocity_limit_snapshot = true;
  data.external_velocity_limit = context_->external_velocity_limit.active_limit();
  data.external_velocity_limit_clear_revision = context_->external_velocity_limit.clear_revision();
  context_->refresh_scenario_max_velocity();
  data.has_scenario_max_velocity_snapshot = true;
  data.scenario_max_velocity = context_->scenario_max_velocity();
  data.current_odometry = sub_current_odometry_->take_data();
  data.current_acceleration = sub_current_acceleration_->take_data();
  data.current_steering = sub_current_steering_->take_data();
  data.predicted_objects = sub_objects_->take_data();
  data.tracked_objects = sub_tracked_objects_->take_data();
  data.obstacle_pointcloud = sub_pointcloud_->take_data();
  data.route = sub_route_->take_data();
  data.traffic_light_signals = sub_traffic_lights_->take_data();
  data.lanelet_map = lanelet_map_ptr_;
  data.lanelet_map_bin = lanelet_map_bin_ptr_;

  if (!data.current_odometry || !data.current_acceleration) {
    return tl::make_unexpected("Data is not ready: odometry or acceleration is not set");
  }
  if (!data.predicted_objects) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000, "Missing data: predicted_objects is not set");
  }
  if (!data.obstacle_pointcloud) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000, "Missing data: obstacle_pointcloud is not set");
  }
  if (!data.route) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Missing data: route is not set");
  }
  if (!data.traffic_light_signals) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000, "Missing data: traffic_light_signals is not set");
  }
  if (!data.lanelet_map) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Missing data: lanelet_map is not set");
  }
  return data;
}

void TrajectoryModifier::publish_processing_time(const double processing_time_ms)
{
  debug_publisher_->publish<autoware_internal_debug_msgs::msg::Float64Stamped>(
    "processing_time_ms", processing_time_ms);
}

void TrajectoryModifier::on_trajectories(AUTOWARE_MESSAGE_CONST_SHARED_PTR(CandidateTrajectories)
                                           msg)
{
  autoware_utils_debug::ScopedTimeTrack st(__func__, *time_keeper_);
  autoware_utils_system::StopWatch<std::chrono::milliseconds> stop_watch;
  stop_watch.tic(__func__);

  if (param_listener_->is_old(params_)) {
    update_params();
  }

  const auto input = make_input_data();
  if (!input) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", input.error().c_str());
    publish_processing_time(stop_watch.toc(__func__));
    return;
  }

  CandidateTrajectories output = *msg;
  std::string modified_instances;
  // Sum each plugin's calls across candidates and repeated pipeline entries.
  std::unordered_map<std::string, double> plugin_processing_time_ms;
  for (std::size_t candidate_index = 0; candidate_index < output.candidate_trajectories.size();
       ++candidate_index) {
    auto & candidate = output.candidate_trajectories.at(candidate_index);
    auto data = input.value();
    data.candidate_header = candidate.header;
    data.candidate_index = candidate_index;
    data.candidate_count = output.candidate_trajectories.size();
    for (auto & modifier_plugin : plugins_) {
      const auto & plugin_name = modifier_plugin->get_short_name();
      stop_watch.tic(plugin_name);
      const auto result = modifier_plugin->process(candidate.points, data);
      plugin_processing_time_ms[plugin_name] += stop_watch.toc(plugin_name);
      modifier_plugin->publish_debug_data("trajectory_" + std::to_string(candidate_index));
      // Always publish so inspection-only plugins (ModelPlanningFactorID) can emit factors
      // without mutating the trajectory. An empty publish also clears stale factors.
      modifier_plugin->publish_planning_factor();
      if (result != plugin::ProcessingResult::Modified) {
        continue;
      }
      if (!modified_instances.empty()) {
        modified_instances += ", ";
      }
      modified_instances += plugin_name;
    }
    if (candidate.points.size() < 3) {
      candidate.points =
        autoware::trajectory_modifier::utils::generate_three_point_stopped_trajectory(
          candidate.points, *data.current_odometry);
    }
  }

  if (!modified_instances.empty()) {
    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 1000, "Trajectory was modified by %s",
      modified_instances.c_str());
  }

  trajectories_pub_->publish(output);
  if (output.candidate_trajectories.empty()) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000,
      "Received an empty candidate trajectory array; skipping selected trajectory output");
    publish_processing_time(stop_watch.toc(__func__));
    return;
  }

  Trajectory selected;
  selected.header = output.candidate_trajectories.front().header;
  selected.points = output.candidate_trajectories.front().points;
  trajectory_pub_->publish(selected);
  publish_processing_time(stop_watch.toc(__func__));
  for (const auto & [plugin_name, elapsed_ms] : plugin_processing_time_ms) {
    debug_publisher_->publish<autoware_internal_debug_msgs::msg::Float64Stamped>(
      processing_time_topic(plugin_name), elapsed_ms);
  }
}

}  // namespace autoware::trajectory_modifier

RCLCPP_COMPONENTS_REGISTER_NODE(autoware::trajectory_modifier::TrajectoryModifier)
