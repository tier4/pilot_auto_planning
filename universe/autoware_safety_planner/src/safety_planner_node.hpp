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

#ifndef SAFETY_PLANNER_NODE_HPP_
#define SAFETY_PLANNER_NODE_HPP_

#include "constraint_generator/constraint_generator_interface.hpp"
#include "context.hpp"
#include "safety_planner.hpp"
#include "type_alias.hpp"

#include <autoware/agnocast_wrapper/node.hpp>
#include <autoware/agnocast_wrapper/polling_subscriber.hpp>
#include <autoware/agnocast_wrapper/tf2.hpp>
#include <autoware/planning_factor_interface/planning_factor_interface.hpp>
#include <autoware_safety_planner/safety_planner_parameters.hpp>
#include <autoware_utils/ros/polling_subscriber.hpp>
#include <autoware_utils_debug/time_keeper.hpp>
#include <autoware_utils_system/stop_watch.hpp>
#include <autoware_utils_uuid/uuid_helper.hpp>
#include <autoware_vehicle_info_utils/vehicle_info_utils.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tl/expected.hpp>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::safety_planner
{

class SafetyPlannerNode : public autoware::agnocast_wrapper::Node
{
  using PlanningFactorInterface =
    autoware::planning_factor_interface::PlanningFactorInterfaceT<autoware::agnocast_wrapper::Node>;

public:
  explicit SafetyPlannerNode(const rclcpp::NodeOptions & options);

private:
  /**
   ***********************************************************
   * @defgroup Node general
   * @{
   */

  /**
   * @brief aggregated input data consumed each planning cycle
   */
  struct InputData
  {
    LaneletRoute::ConstSharedPtr route_ptr;
    LaneletMapBin::ConstSharedPtr lanelet_map_bin_ptr;
    Odometry::ConstSharedPtr odometry_ptr;
    AccelWithCovarianceStamped::ConstSharedPtr acceleration_ptr;
    PredictedObjects::ConstSharedPtr predicted_objects_ptr;
    PointCloud2::ConstSharedPtr obstacle_pointcloud_ptr;
    SteeringReport::ConstSharedPtr steering_ptr;
    VelocityLimit::ConstSharedPtr external_velocity_limit_ptr;
  };

  bool is_data_ready(const InputData & input_data);
  InputData take_data();
  void on_timer();

  AUTOWARE_TIMER_PTR timer_;
  std::shared_ptr<::safety_planner::ParamListener> param_listener_;
  const UUID normal_generator_uuid_;
  const UUID cautious_generator_uuid_;
  const VehicleInfo vehicle_info_;
  std::shared_ptr<TimeKeeper> time_keeper_;
  safety_planner::Params params_;

  std::unique_ptr<SafetyPlanner> planner_;

private:
  /**
   ***********************************************************
   * @defgroup Interface
   * @{
   */
  autoware::agnocast_wrapper::polling::PollingSubscriber<
    LaneletRoute, autoware_utils::polling_policy::Newest>::SharedPtr route_subscriber_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      LaneletRoute, autoware_utils::polling_policy::Newest>(
      this, "~/input/route", rclcpp::QoS{1}.transient_local());
  LaneletRoute::ConstSharedPtr route_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<
    LaneletMapBin, autoware_utils::polling_policy::Newest>::SharedPtr vector_map_subscriber_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<
      LaneletMapBin, autoware_utils::polling_policy::Newest>(
      this, "~/input/vector_map", rclcpp::QoS{1}.transient_local());
  LaneletMapBin::ConstSharedPtr lanelet_map_bin_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<Odometry>::SharedPtr odometry_subscriber_ =
    autoware::agnocast_wrapper::polling::create_polling_subscriber<Odometry>(
      this, "~/input/odometry");
  Odometry::ConstSharedPtr odometry_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<AccelWithCovarianceStamped>::SharedPtr
    acceleration_subscriber_ =
      autoware::agnocast_wrapper::polling::create_polling_subscriber<AccelWithCovarianceStamped>(
        this, "~/input/acceleration");
  AccelWithCovarianceStamped::ConstSharedPtr acceleration_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<PredictedObjects>::SharedPtr
    objects_subscriber_ =
      autoware::agnocast_wrapper::polling::create_polling_subscriber<PredictedObjects>(
        this, "~/input/objects");
  PredictedObjects::ConstSharedPtr predicted_objects_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<SteeringReport>::SharedPtr
    steering_subscriber_ =
      autoware::agnocast_wrapper::polling::create_polling_subscriber<SteeringReport>(
        this, "~/input/steering");
  SteeringReport::ConstSharedPtr steering_ptr_;

  autoware::agnocast_wrapper::polling::PollingSubscriber<PointCloud2>::SharedPtr
    pointcloud_subscriber_ =
      autoware::agnocast_wrapper::polling::create_polling_subscriber<PointCloud2>(
        this, "~/input/pointcloud", autoware_utils::single_depth_sensor_qos());
  PointCloud2::ConstSharedPtr obstacle_pointcloud_ptr_;

  //! Latched by the publisher (the API adaptor, rviz), so the QoS has to be transient_local to get
  //! the limit that was set before this node came up
  autoware::agnocast_wrapper::polling::PollingSubscriber<VelocityLimit>::SharedPtr
    external_velocity_limit_subscriber_ =
      autoware::agnocast_wrapper::polling::create_polling_subscriber<VelocityLimit>(
        this, "~/input/external_velocity_limit_mps", rclcpp::QoS{1}.transient_local());
  VelocityLimit::ConstSharedPtr external_velocity_limit_ptr_;

  autoware::agnocast_wrapper::Buffer tf_buffer_;
  autoware::agnocast_wrapper::TransformListener tf_listener_;

  AUTOWARE_PUBLISHER_PTR(autoware_utils_debug::ProcessingTimeDetail)
  debug_processing_time_detail_pub_;
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_debug_normal_trajectory_;
  AUTOWARE_PUBLISHER_PTR(Trajectory) pub_debug_cautious_trajectory_;
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_debug_marker_;
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_debug_normal_constraints_marker_;
  AUTOWARE_PUBLISHER_PTR(MarkerArray) pub_debug_cautious_constraints_marker_;
  AUTOWARE_PUBLISHER_PTR(CandidateTrajectories) pub_candidate_trajectories_;

  std::unique_ptr<PlanningFactorInterface> normal_planning_factor_interface_;
  std::unique_ptr<PlanningFactorInterface> cautious_planning_factor_interface_;

  //! Both sides go out in one CandidateTrajectories, each under its own generator_id
  void publish_trajectories(const SafetyPlannerResult & result) const;
  void publish_debug_markers(const SafetyPlannerResult::Debug & debug) const;
  void publish_constraint_generator_debug_markers(
    const std::map<std::string, ConstraintGeneratorOutput> & constraints) const;
  std::map<std::string, AUTOWARE_PUBLISHER_PTR(MarkerArray)> constraint_debug_marker_publishers_;
  void publish_constraints_markers(
    const std::map<std::string, ConstraintGeneratorOutput> & constraints) const;
  void publish_planner_debug_trajectories(const SafetyPlannerResult::Debug & debug);
  void publish_planner_debug_trajectories(
    const std::string & side, const TrajectoryPlannerDebug & debug);
  std::map<std::string, AUTOWARE_PUBLISHER_PTR(Trajectory)> planner_debug_trajectory_pubs_;
  std::map<std::string, AUTOWARE_PUBLISHER_PTR(Int32MultiArrayStamped)> planner_debug_status_pubs_;

  /** @* */

private:
  /**
   ***********************************************************
   * @defgroup Context
   * @{
   */

  bool update_input(const InputData & input_data);
  bool update_route_manager(const InputData & input_data);
  SafetyPlannerInput input_;

  std::optional<UUID> route_uuid_of_route_manager_;
  LaneletMapBin::ConstSharedPtr map_ptr_of_route_manager_;

  /** @* */
};

}  // namespace autoware::safety_planner

#endif  // SAFETY_PLANNER_NODE_HPP_
