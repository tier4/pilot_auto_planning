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

#ifndef AUTOWARE__ML_PLANNER__ML_PLANNER_NODE_HPP_
#define AUTOWARE__ML_PLANNER__ML_PLANNER_NODE_HPP_

#include "autoware/ml_planner/ml_planner_core.hpp"
#include "autoware/ml_planner/utils/planning_factor_utils.hpp"

#include <autoware/agnocast_wrapper/node.hpp>
#include <autoware/agnocast_wrapper/polling_subscriber.hpp>
#include <autoware/lanelet2_utils/conversion.hpp>
#include <autoware/planning_factor_interface/planning_factor_interface.hpp>
#include <autoware/vehicle_info_utils/vehicle_info.hpp>
#include <autoware_utils/ros/polling_subscriber.hpp>
#include <autoware_utils/ros/update_param.hpp>
#include <autoware_utils/system/time_keeper.hpp>
#include <autoware_utils_diagnostics/diagnostics_interface.hpp>
#include <autoware_utils_system/stop_watch.hpp>
#include <autoware_vehicle_info_utils/vehicle_info_utils.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/subscription.hpp>
#include <rclcpp/timer.hpp>
#include <t4scene_generation/generator.hpp>

#include <autoware_internal_debug_msgs/msg/float64_stamped.hpp>
#include <autoware_internal_planning_msgs/msg/candidate_trajectories.hpp>
#include <autoware_map_msgs/msg/lanelet_map_bin.hpp>
#include <autoware_perception_msgs/msg/predicted_objects.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>
#include <autoware_planning_msgs/msg/trajectory.hpp>
#include <autoware_vehicle_msgs/msg/steering_report.hpp>
#include <autoware_vehicle_msgs/msg/turn_indicators_command.hpp>
#include <geometry_msgs/msg/accel_with_covariance_stamped.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/int32.hpp>
#include <std_srvs/srv/set_bool.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace autoware::ml_planner
{
using autoware_internal_planning_msgs::msg::CandidateTrajectories;
using autoware_map_msgs::msg::LaneletMapBin;
using autoware_perception_msgs::msg::PredictedObjects;
using autoware_planning_msgs::msg::Trajectory;
using autoware_vehicle_msgs::msg::SteeringReport;
using autoware_vehicle_msgs::msg::TurnIndicatorsCommand;
using HADMapBin = autoware_map_msgs::msg::LaneletMapBin;
using autoware::vehicle_info_utils::VehicleInfo;
using autoware_internal_planning_msgs::msg::PlanningFactor;
using DiagnosticsInterface =
  autoware_utils_diagnostics::BasicDiagnosticsInterface<autoware::agnocast_wrapper::Node>;
using PlanningFactorInterface =
  autoware::planning_factor_interface::PlanningFactorInterfaceT<autoware::agnocast_wrapper::Node>;
using geometry_msgs::msg::Pose;
using rcl_interfaces::msg::SetParametersResult;
using unique_identifier_msgs::msg::UUID;
using visualization_msgs::msg::MarkerArray;

struct MLPlannerDebugParams
{
  bool publish_debug_route{true};
  bool publish_debug_map{false};
  bool publish_debug_linestrings{true};
};

struct MLPlannerPlanningFactorParams
{
  bool enable_stop{false};
  bool enable_slowdown{false};
  PlanningFactorDetectionConfig detection_config;
};

/**
 * @class MLPlanner
 * @brief Main class for the diffusion-based trajectory planner node in Autoware.
 *
 * Handles parameter setup, map and route processing, ONNX model inference, and publishing of
 * planned trajectories and debug information.
 *
 * @note This class integrates with ROS 2, ONNX Runtime, and Autoware-specific utilities for
 * autonomous vehicle trajectory planning.
 *
 * @section Responsibilities
 * - Parameter management and dynamic reconfiguration
 * - Map and route data handling
 * - Preprocessing and normalization of input data for inference
 * - Running inference using ONNX models
 * - Postprocessing and publishing of predicted trajectories and debug markers
 * - Managing subscriptions and publishers for required topics
 *
 * @section Members
 * @brief
 * - set_up_params: Initialize and declare node parameters.
 * - load_model: Load TensorRT model via core.
 * - on_timer: Timer callback for periodic processing and publishing.
 * - on_map: Callback for receiving and processing map data.
 * - publish_debug_markers: Publish visualization markers for debugging.
 * - publish_first_traffic_light_on_route: Publish first traffic light for debug.
 * - on_parameter: Callback for dynamic parameter updates.
 *
 * @section Internal State
 * @brief
 * - core_: Core logic instance handling inference and state management.
 * - params_, debug_params_: Node and debug parameters.
 * - ROS 2 node elements: timer_, publishers, subscriptions, and time_keeper_.
 * - generator_uuid_: Unique identifier for the planner instance.
 * - vehicle_info_: Vehicle-specific parameters.
 */
class MLPlanner : public autoware::agnocast_wrapper::Node
{
public:
  explicit MLPlanner(const rclcpp::NodeOptions & options);

private:
  friend class OnlineObservationTest;

  /**
   * @brief Initialize and declare node parameters.
   */
  void set_up_params();

  /**
   * @brief Load TensorRT model from model.base_model_directory and the ONNX filename.
   *
   * @throws std::runtime_error if the model path is invalid or engine setup fails.
   */
  void load_model();

  /**
   * @brief Timer callback for periodic processing and publishing.
   */
  void on_timer();

  void poll_scene_inputs(int64_t decision_ns);

  tl::expected<TensorMap, std::string> build_scene_input(int64_t decision_ns);

  /**
   * @brief Callback for receiving and processing map data.
   * @param map_msg The received map message.
   */
  void on_map(const AUTOWARE_MESSAGE_CONST_SHARED_PTR(HADMapBin) & map_msg);

  /**
   * @brief Publish visualization markers for debugging.
   * @param input_data_map Input data used for inference.
   * @param ego_to_map_transform Transform from ego to map frame for visualization.
   */
  void publish_debug_markers(
    const TensorMap & input_data_map, const Eigen::Matrix4d & ego_to_map_transform,
    const rclcpp::Time & timestamp) const;

  /**
   * @brief Publish the first traffic light on the route (from ego forward) for debug.
   * @param frame_context Context of the current frame (ego pose).
   */
  void publish_first_traffic_light_on_route() const;

  /**
   * @brief Publish planning factors (stop/slowdown) derived from the trajectory.
   * @param trajectory The planned trajectory.
   */
  void publish_planning_factor(const Trajectory & trajectory);

  /**
   * @brief Callback for dynamic parameter updates.
   * @param parameters Updated parameters.
   * @return Result of parameter update.
   */
  SetParametersResult on_parameter(const std::vector<rclcpp::Parameter> & parameters);

  /**
   * @brief Callback for the start service. While enabled, the ego velocity entries of
   * the model input (ego_agent_past) are overwritten with 1 m/s so the model plans as if
   * the vehicle were already moving. The override ends automatically once the measured ego
   * velocity reaches that value.
   */
  void on_start_service(
    const std_srvs::srv::SetBool::Request::SharedPtr request,
    const std_srvs::srv::SetBool::Response::SharedPtr response);

  // Node parameters
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr set_param_res_;
  MLPlannerParams params_;
  MLPlannerDebugParams debug_params_;

  // Node elements
  AUTOWARE_TIMER_PTR timer_;
  AUTOWARE_PUBLISHER_PTR(autoware_utils::ProcessingTimeDetail)
  debug_processing_time_detail_pub_;
  AUTOWARE_PUBLISHER_PTR(autoware_internal_debug_msgs::msg::Float64Stamped)
  debug_processing_time_pub_;
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_trajectory_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(CandidateTrajectories) pub_trajectories_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(PredictedObjects) pub_objects_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_lane_marker_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_linestring_marker_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_route_marker_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(TurnIndicatorsCommand) pub_turn_indicators_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(autoware_perception_msgs::msg::TrafficLightGroup)
  pub_traffic_signal_{nullptr};
  AUTOWARE_PUBLISHER_PTR(std_msgs::msg::Float64) pub_inference_time_ { nullptr };
  // Trajectory optimization debug topics (published when the optimizer runs)
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_raw_trajectory_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(std_msgs::msg::Int32) pub_optimization_status_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(std_msgs::msg::Float64) pub_optimization_time_ { nullptr };
  // Road border avoidance debug topics (published when the avoidance runs)
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_avoidance_trajectory_ { nullptr };
  AUTOWARE_PUBLISHER_PTR(std_msgs::msg::Int32) pub_avoidance_shifted_count_ { nullptr };
  // Stop point fixing debug topic (published when the fixing is enabled)
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_pre_stop_fixing_trajectory_ { nullptr };

  // Start service: while enabled, ego velocity in the model input is overwritten (1 m/s).
  // Cleared automatically once the measured ego velocity reaches that value.
  AUTOWARE_SERVICE_PTR(std_srvs::srv::SetBool) srv_start_ { nullptr };
  bool start_velocity_override_enabled_{false};

  // Rewrite tracked objects whose class the model does not support into PEDESTRIAN, at the node
  // boundary. Kept here rather than in MLPlannerParams so that the preprocessing pipeline, which
  // is shared with offline training-data generation, stays untouched.
  bool remap_unsupported_objects_to_pedestrian_{false};
  mutable std::shared_ptr<autoware_utils::TimeKeeper> time_keeper_{nullptr};

  template <typename MessageT>
  using BufferingPollingSubscriber = autoware::agnocast_wrapper::polling::PollingSubscriber<
    MessageT, autoware_utils::polling_policy::All>;

  template <typename MessageT>
  using NewestPollingSubscriber = autoware::agnocast_wrapper::polling::PollingSubscriber<
    MessageT, autoware_utils::polling_policy::Newest>;

  // Retain several observations between planning ticks for window resampling.
  BufferingPollingSubscriber<Odometry>::SharedPtr sub_current_odometry_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      Odometry, autoware_utils::polling_policy::All>(this, "~/input/odometry", rclcpp::QoS{5});
  BufferingPollingSubscriber<TrackedObjects>::SharedPtr sub_tracked_objects_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      TrackedObjects, autoware_utils::polling_policy::All>(
      this, "~/input/tracked_objects", rclcpp::QoS{2});
  BufferingPollingSubscriber<autoware_perception_msgs::msg::TrafficLightGroupArray>::SharedPtr
    sub_traffic_signals_ = autoware::agnocast_wrapper::polling::create_polling_subscriber<
      autoware_perception_msgs::msg::TrafficLightGroupArray, autoware_utils::polling_policy::All>(
      this, "~/input/traffic_signals", rclcpp::QoS{10});
  BufferingPollingSubscriber<TurnIndicatorsReport>::SharedPtr sub_turn_indicators_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      TurnIndicatorsReport, autoware_utils::polling_policy::All>(
      this, "~/input/turn_indicators", rclcpp::QoS{5});
  BufferingPollingSubscriber<SteeringReport>::SharedPtr sub_steering_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      SteeringReport, autoware_utils::polling_policy::All>(
      this, "~/input/steering_status", rclcpp::QoS{5});
  NewestPollingSubscriber<geometry_msgs::msg::AccelWithCovarianceStamped>::SharedPtr
    sub_acceleration_ = autoware::agnocast_wrapper::polling::create_polling_subscriber<
      geometry_msgs::msg::AccelWithCovarianceStamped, autoware_utils::polling_policy::Newest>(
      this, "~/input/acceleration");
  NewestPollingSubscriber<LaneletRoute>::SharedPtr route_subscriber_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      LaneletRoute, autoware_utils::polling_policy::Newest>(
      this, "~/input/route", rclcpp::QoS{1}.transient_local());
  NewestPollingSubscriber<LaneletMapBin>::SharedPtr vector_map_subscriber_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      LaneletMapBin, autoware_utils::polling_policy::Newest>(
      this, "~/input/vector_map", rclcpp::QoS{1}.transient_local());
  AUTOWARE_SUBSCRIPTION_PTR(HADMapBin) sub_map_;
  UUID generator_uuid_;
  VehicleInfo vehicle_info_;

  // Messages held here (and in core_) must be released before the subscriptions that delivered
  // them, so keep these members declared after the subscribers.
  std::unique_ptr<t4scene::ros2::generation::SceneBuilder> scene_builder_;
  int64_t scene_retention_ns_{};
  Odometry::ConstSharedPtr odometry_;
  std::map<int64_t, TrackedObjects::ConstSharedPtr> tracked_batches_;
  double current_steering_angle_rad_{};
  t4scene::EgoShape ego_shape_;

  // Core logic instance
  std::unique_ptr<MLPlannerCore> core_;

  std::unique_ptr<DiagnosticsInterface> diagnostics_inference_;
  std::shared_ptr<const lanelet::LaneletMap> lanelet_map_ptr_{nullptr};

  std::unique_ptr<autoware_utils_system::StopWatch<std::chrono::milliseconds>> stop_watch_ptr_;

  std::unique_ptr<PlanningFactorInterface> planning_factor_interface_;
  MLPlannerPlanningFactorParams planning_factor_params_;
};

}  // namespace autoware::ml_planner
#endif  // AUTOWARE__ML_PLANNER__ML_PLANNER_NODE_HPP_
