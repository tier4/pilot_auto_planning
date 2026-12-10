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

#include <autoware/agnocast_wrapper/node.hpp>
#include <autoware/agnocast_wrapper/tf2.hpp>
#include <autoware_utils_geometry/geometry.hpp>
#include <autoware_utils_uuid/uuid_helper.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <tf2/exceptions.hpp>

#include <autoware_internal_planning_msgs/msg/candidate_trajectories.hpp>
#include <autoware_planning_msgs/msg/trajectory.hpp>
#include <autoware_vehicle_msgs/msg/turn_indicators_command.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <unique_identifier_msgs/msg/uuid.hpp>

#include <utility>

namespace autoware::meteor_trajectory_adapter
{
using autoware_internal_planning_msgs::msg::CandidateTrajectories;
using autoware_planning_msgs::msg::Trajectory;
using autoware_vehicle_msgs::msg::TurnIndicatorsCommand;

class MeteorTrajectoryAdapter : public autoware::agnocast_wrapper::Node
{
public:
  explicit MeteorTrajectoryAdapter(const rclcpp::NodeOptions & options)
  : Node("meteor_trajectory_adapter", options),
    tf_buffer_(get_clock()),
    tf_listener_(tf_buffer_),
    generator_id_(autoware_utils_uuid::generate_uuid()),
    pub_candidates_(create_publisher<CandidateTrajectories>("~/output/candidates", 1)),
    sub_trajectory_(create_subscription<Trajectory>(
      "~/input/trajectory", 1,
      [this](const AUTOWARE_MESSAGE_CONST_SHARED_PTR(Trajectory) & msg) { on_trajectory(msg); }))
  {
  }

private:
  void on_trajectory(const AUTOWARE_MESSAGE_CONST_SHARED_PTR(Trajectory) & msg)
  {
    const rclcpp::Time stamp(msg->header.stamp, get_clock()->get_clock_type());
    if (stamp.nanoseconds() == 0 || msg->points.empty()) {
      return;
    }

    geometry_msgs::msg::TransformStamped transform;
    try {
      transform = tf_buffer_.lookupTransform("map", msg->header.frame_id, stamp);
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000, "METEOR trajectory transform unavailable: %s",
        error.what());
      return;
    }

    auto output = ALLOCATE_OUTPUT_MESSAGE_UNIQUE(pub_candidates_);
    auto & candidate = output->candidate_trajectories.emplace_back();
    candidate.header = msg->header;
    candidate.header.frame_id = "map";
    candidate.generator_id = generator_id_;
    candidate.points = msg->points;
    candidate.turn_indicators_command.stamp = msg->header.stamp;
    candidate.turn_indicators_command.command = TurnIndicatorsCommand::NO_COMMAND;
    for (auto & point : candidate.points) {
      point.pose = autoware_utils_geometry::transform_pose(point.pose, transform);
    }

    auto & generator = output->generator_info.emplace_back();
    generator.generator_id = generator_id_;
    generator.generator_name.data = "METEOR_ego";
    pub_candidates_->publish(std::move(output));
  }

  autoware::agnocast_wrapper::Buffer tf_buffer_;
  autoware::agnocast_wrapper::TransformListener tf_listener_;
  const unique_identifier_msgs::msg::UUID generator_id_;
  autoware::agnocast_wrapper::Publisher<CandidateTrajectories>::SharedPtr pub_candidates_;
  autoware::agnocast_wrapper::Subscription<Trajectory>::SharedPtr sub_trajectory_;
};
}  // namespace autoware::meteor_trajectory_adapter

RCLCPP_COMPONENTS_REGISTER_NODE(autoware::meteor_trajectory_adapter::MeteorTrajectoryAdapter)