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

#include "autoware/trajectory_modifier/trajectory_modifier_plugins/model_planning_factor_id.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <autoware_test_utils/autoware_test_utils.hpp>
#include <autoware_trajectory_modifier/trajectory_modifier_param.hpp>
#include <rclcpp/rclcpp.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>

#include <memory>
#include <string>
#include <vector>

namespace
{
using autoware::trajectory_modifier::TrajectoryModifierContext;
using autoware::trajectory_modifier::TrajectoryModifierData;
using autoware::trajectory_modifier::plugin::ModelPlanningFactorID;
using autoware::trajectory_modifier::plugin::ProcessingResult;
using autoware::trajectory_modifier::plugin::TrajectoryPoints;
using autoware_internal_planning_msgs::msg::PlanningFactor;
using autoware_internal_planning_msgs::msg::PlanningFactorArray;
using autoware_perception_msgs::msg::PredictedObject;
using autoware_perception_msgs::msg::PredictedObjects;
using autoware_perception_msgs::msg::Shape;
using autoware_planning_msgs::msg::TrajectoryPoint;

TrajectoryPoint make_point(
  const double time_from_start_sec, const double x, const float velocity, const float accel)
{
  TrajectoryPoint p;
  p.time_from_start.sec = static_cast<int32_t>(time_from_start_sec);
  p.time_from_start.nanosec =
    static_cast<uint32_t>((time_from_start_sec - static_cast<int32_t>(time_from_start_sec)) * 1e9);
  p.pose.position.x = x;
  p.pose.position.y = 0.0;
  p.pose.position.z = 0.0;
  p.pose.orientation.w = 1.0;
  p.longitudinal_velocity_mps = velocity;
  p.acceleration_mps2 = accel;
  return p;
}

TrajectoryPoints make_stop_trajectory()
{
  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  trajectory.push_back(make_point(0.5, 1.0, 2.0f, -0.2f));
  trajectory.push_back(make_point(1.0, 2.0, 1.0f, -0.2f));
  trajectory.push_back(make_point(1.5, 3.0, 0.05f, -0.1f));
  trajectory.push_back(make_point(2.0, 4.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(2.5, 5.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(3.0, 6.0, 0.0f, 0.0f));
  return trajectory;
}

std::shared_ptr<lanelet::LaneletMap> make_map_with_stop_line(
  const double x, const std::string & reg_elem_subtype)
{
  lanelet::LineString3d stop_line(
    lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), x, -2.0, 0.0),
                              lanelet::Point3d(lanelet::utils::getId(), x, 2.0, 0.0)});
  stop_line.attributes()[lanelet::AttributeName::Type] = lanelet::AttributeValueString::StopLine;
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(stop_line);
  if (!reg_elem_subtype.empty()) {
    auto reg_elem = std::make_shared<lanelet::GenericRegulatoryElement>(lanelet::utils::getId());
    reg_elem->addParameter(lanelet::RoleName::RefLine, stop_line);
    reg_elem->attributes()[lanelet::AttributeName::Subtype] = reg_elem_subtype;
    map->add(reg_elem);
  }
  return map;
}

// 4 m x 2 m box whose rear face is at x
PredictedObjects::ConstSharedPtr make_object_at(const double x)
{
  PredictedObject object;
  object.kinematics.initial_pose_with_covariance.pose.position.x = x + 2.0;
  object.shape.type = Shape::BOUNDING_BOX;
  object.shape.dimensions.x = 4.0;
  object.shape.dimensions.y = 2.0;
  auto objects = std::make_shared<PredictedObjects>();
  objects->objects.push_back(object);
  return objects;
}

}  // namespace

class ModelPlanningFactorIDIntegrationTest : public ::testing::Test
{
protected:
  void SetUp() override
  {
    rclcpp::init(0, nullptr);

    auto node_options = rclcpp::NodeOptions{};
    const auto autoware_test_utils_dir =
      ament_index_cpp::get_package_share_directory("autoware_test_utils");
    autoware::test_utils::updateNodeOptions(
      node_options, {autoware_test_utils_dir + "/config/test_vehicle_info.param.yaml"});

    node_ = std::make_shared<rclcpp::Node>("test_model_planning_factor_id_node", node_options);
    time_keeper_ = std::make_shared<autoware_utils_debug::TimeKeeper>();

    params_.use_model_planning_factor_id = true;
    params_.model_planning_factor_id.enable_stop = true;
    params_.model_planning_factor_id.enable_slowdown = true;
    params_.model_planning_factor_id.stop_velocity_threshold = 0.1;
    params_.model_planning_factor_id.stop_keep_duration_threshold = 1.0;
    params_.model_planning_factor_id.slowdown_accel_threshold = -0.3;
    params_.model_planning_factor_id.inference_mode.enable = true;
    params_.model_planning_factor_id.inference_mode.stop_line_search_distance = 5.0;
    params_.model_planning_factor_id.inference_mode.obstacle_search_distance = 10.0;

    context_ = std::make_shared<TrajectoryModifierContext>(node_.get());
    plugin_ = std::make_unique<ModelPlanningFactorID>();
    plugin_->initialize(
      "test_model_planning_factor_id", node_.get(), time_keeper_, context_, params_);
  }

  void TearDown() override
  {
    rclcpp::shutdown();
    plugin_.reset();
    context_.reset();
    node_.reset();
  }

  double front_x_at_stop() const
  {
    constexpr double stop_x = 3.0;
    return stop_x + context_->vehicle_info.max_longitudinal_offset_m;
  }

  std::string stop_reason(TrajectoryModifierData data)
  {
    auto trajectory = make_stop_trajectory();
    plugin_->process(trajectory, data);

    const auto factors = plugin_->get_planning_factors();
    EXPECT_EQ(factors.size(), 1u);
    return factors.empty() ? "" : factors.front().detail;
  }

  std::string stop_reason_with_stop_line_at(
    const double offset_from_front, const std::string & reg_elem_subtype = "")
  {
    TrajectoryModifierData data;
    data.lanelet_map =
      make_map_with_stop_line(front_x_at_stop() + offset_from_front, reg_elem_subtype);
    return stop_reason(data);
  }

  std::string stop_reason_with_object_at(const double offset_from_front)
  {
    TrajectoryModifierData data;
    data.predicted_objects = make_object_at(front_x_at_stop() + offset_from_front);
    return stop_reason(data);
  }

  std::shared_ptr<rclcpp::Node> node_;
  std::shared_ptr<autoware_utils_debug::TimeKeeper> time_keeper_;
  std::unique_ptr<ModelPlanningFactorID> plugin_;
  trajectory_modifier_params::Params params_;
  std::shared_ptr<TrajectoryModifierContext> context_;
};

TEST_F(ModelPlanningFactorIDIntegrationTest, DoesNotMutateTrajectory)
{
  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  trajectory.push_back(make_point(0.5, 1.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(1.5, 2.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(2.5, 3.0, 0.0f, 0.0f));
  const auto original_size = trajectory.size();
  const auto original_v0 = trajectory.front().longitudinal_velocity_mps;
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  EXPECT_EQ(trajectory.size(), original_size);
  EXPECT_FLOAT_EQ(trajectory.front().longitudinal_velocity_mps, original_v0);
}

TEST_F(ModelPlanningFactorIDIntegrationTest, PublishesStopFactorFromInputTrajectory)
{
  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  trajectory.push_back(make_point(0.5, 1.0, 2.0f, -0.2f));
  trajectory.push_back(make_point(1.0, 2.0, 1.0f, -0.2f));
  trajectory.push_back(make_point(1.5, 3.0, 0.05f, -0.1f));
  trajectory.push_back(make_point(2.0, 4.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(2.5, 5.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(3.0, 6.0, 0.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);

  const auto factors = plugin_->get_planning_factors();
  ASSERT_EQ(factors.size(), 1u);
  EXPECT_EQ(factors.front().behavior, PlanningFactor::STOP);
  EXPECT_EQ(factors.front().module, "diffusion_planner");
  EXPECT_EQ(factors.front().detail, "unknown");
  ASSERT_FALSE(factors.front().control_points.empty());
  EXPECT_DOUBLE_EQ(factors.front().control_points.front().pose.position.x, 3.0);
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopBeforeStopLine)
{
  EXPECT_EQ(stop_reason_with_stop_line_at(2.0), "stop_line");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopPastStopLine)
{
  EXPECT_EQ(stop_reason_with_stop_line_at(-2.0), "stop_line");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopWithRegulatoryElementSubtype)
{
  EXPECT_EQ(stop_reason_with_stop_line_at(2.0, "traffic_light"), "traffic_light");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopFarFromStopLineAsUnknown)
{
  const double search_distance =
    params_.model_planning_factor_id.inference_mode.stop_line_search_distance;
  EXPECT_EQ(stop_reason_with_stop_line_at(search_distance + 1.0), "unknown");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopBehindObject)
{
  EXPECT_EQ(stop_reason_with_object_at(6.0), "obstacle");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopFarFromObjectAsUnknown)
{
  const double search_distance =
    params_.model_planning_factor_id.inference_mode.obstacle_search_distance;
  EXPECT_EQ(stop_reason_with_object_at(search_distance + 1.0), "unknown");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, LabelsStopWithStopLineAndObject)
{
  TrajectoryModifierData data;
  data.lanelet_map = make_map_with_stop_line(front_x_at_stop() + 2.0, "crosswalk");
  data.predicted_objects = make_object_at(front_x_at_stop() + 6.0);
  EXPECT_EQ(stop_reason(data), "crosswalk, obstacle");
}

TEST_F(ModelPlanningFactorIDIntegrationTest, InferenceModeDisabledLeavesDetailEmpty)
{
  params_.model_planning_factor_id.inference_mode.enable = false;
  plugin_->update_params(params_);
  EXPECT_TRUE(stop_reason_with_stop_line_at(2.0, "traffic_light").empty());
}

TEST_F(ModelPlanningFactorIDIntegrationTest, PublishesSlowdownFactorWhenEnabled)
{
  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 5.0f, 0.0f));
  trajectory.push_back(make_point(0.5, 1.0, 4.5f, -0.1f));
  trajectory.push_back(make_point(1.0, 2.0, 3.5f, -0.5f));
  trajectory.push_back(make_point(1.5, 3.0, 2.5f, -0.5f));
  trajectory.push_back(make_point(2.0, 4.0, 2.0f, -0.1f));
  trajectory.push_back(make_point(2.5, 5.0, 2.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);

  const auto factors = plugin_->get_planning_factors();
  ASSERT_EQ(factors.size(), 1u);
  EXPECT_EQ(factors.front().behavior, PlanningFactor::SLOW_DOWN);
  EXPECT_TRUE(factors.front().detail.empty());
  ASSERT_EQ(factors.front().control_points.size(), 2u);
  EXPECT_DOUBLE_EQ(factors.front().control_points.front().pose.position.x, 2.0);
  EXPECT_DOUBLE_EQ(factors.front().control_points.back().pose.position.x, 4.0);
}

TEST_F(ModelPlanningFactorIDIntegrationTest, DisabledPluginEmitsNoFactors)
{
  params_.use_model_planning_factor_id = false;
  plugin_->update_params(params_);

  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 0.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  EXPECT_TRUE(plugin_->get_planning_factors().empty());
}

TEST_F(ModelPlanningFactorIDIntegrationTest, StopDisabledSkipsStopFactor)
{
  params_.model_planning_factor_id.enable_stop = false;
  plugin_->update_params(params_);

  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  trajectory.push_back(make_point(1.5, 3.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(2.5, 4.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(3.5, 5.0, 0.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  EXPECT_TRUE(plugin_->get_planning_factors().empty());
}

TEST_F(ModelPlanningFactorIDIntegrationTest, DisabledPluginDoesNotPublishPlanningFactorMessage)
{
  size_t received_count = 0;
  auto sub = node_->create_subscription<PlanningFactorArray>(
    "/planning/planning_factors/diffusion_planner", rclcpp::QoS{10},
    [&received_count](const PlanningFactorArray::ConstSharedPtr) { ++received_count; });

  params_.use_model_planning_factor_id = false;
  plugin_->update_params(params_);

  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 0.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  plugin_->publish_planning_factor();
  rclcpp::spin_some(node_);
  EXPECT_EQ(received_count, 0u);

  // Re-enabling should resume publishing.
  params_.use_model_planning_factor_id = true;
  plugin_->update_params(params_);
  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  plugin_->publish_planning_factor();
  rclcpp::spin_some(node_);
  EXPECT_EQ(received_count, 1u);
}

TEST_F(
  ModelPlanningFactorIDIntegrationTest, BothFactorFlagsDisabledDoesNotPublishPlanningFactorMessage)
{
  size_t received_count = 0;
  auto sub = node_->create_subscription<PlanningFactorArray>(
    "/planning/planning_factors/diffusion_planner", rclcpp::QoS{10},
    [&received_count](const PlanningFactorArray::ConstSharedPtr) { ++received_count; });

  params_.model_planning_factor_id.enable_stop = false;
  params_.model_planning_factor_id.enable_slowdown = false;
  plugin_->update_params(params_);

  TrajectoryPoints trajectory;
  trajectory.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  trajectory.push_back(make_point(1.5, 3.0, 0.0f, 0.0f));
  trajectory.push_back(make_point(2.5, 4.0, 0.0f, 0.0f));
  TrajectoryModifierData data;

  EXPECT_EQ(plugin_->process(trajectory, data), ProcessingResult::Unchanged);
  plugin_->publish_planning_factor();
  rclcpp::spin_some(node_);
  EXPECT_EQ(received_count, 0u);
}
