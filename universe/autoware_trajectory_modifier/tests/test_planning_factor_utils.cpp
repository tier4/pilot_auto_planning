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

#include "autoware/trajectory_modifier/trajectory_modifier_utils/planning_factor_utils.hpp"

#include <autoware_utils_geometry/geometry.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace autoware::trajectory_modifier::utils::test
{

using autoware_perception_msgs::msg::PredictedObject;
using autoware_perception_msgs::msg::PredictedObjects;
using autoware_perception_msgs::msg::Shape;
using autoware_planning_msgs::msg::TrajectoryPoint;

namespace
{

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
  p.longitudinal_velocity_mps = velocity;
  p.acceleration_mps2 = accel;
  return p;
}

}  // namespace

class PlanningFactorUtilsTest : public ::testing::Test
{
protected:
  PlanningFactorDetectionConfig config_;

  void SetUp() override
  {
    config_.stop_velocity_threshold = 0.1;
    config_.stop_keep_duration_threshold = 1.0;
    config_.slowdown_accel_threshold = -0.3;
  }
};

TEST_F(PlanningFactorUtilsTest, EmptyPoints)
{
  std::vector<TrajectoryPoint> points;
  const auto result = detect_planning_factors(points, config_);
  EXPECT_FALSE(result.stop.has_value());
  EXPECT_FALSE(result.slowdown.has_value());
}

TEST_F(PlanningFactorUtilsTest, NoStopNoSlowdown)
{
  std::vector<TrajectoryPoint> points;
  for (int i = 0; i < 10; ++i) {
    points.push_back(make_point(i * 0.5, i * 1.0, 5.0f, 0.0f));
  }
  const auto result = detect_planning_factors(points, config_);
  EXPECT_FALSE(result.stop.has_value());
  EXPECT_FALSE(result.slowdown.has_value());
}

TEST_F(PlanningFactorUtilsTest, StopDetected)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  points.push_back(make_point(0.5, 1.0, 2.0f, -0.2f));
  points.push_back(make_point(1.0, 2.0, 1.0f, -0.2f));
  points.push_back(make_point(1.5, 3.0, 0.05f, -0.1f));
  points.push_back(make_point(2.0, 4.0, 0.0f, 0.0f));
  points.push_back(make_point(2.5, 5.0, 0.0f, 0.0f));
  points.push_back(make_point(3.0, 6.0, 0.0f, 0.0f));

  const auto result = detect_planning_factors(points, config_);
  ASSERT_TRUE(result.stop.has_value());
  EXPECT_DOUBLE_EQ(result.stop->ego_pose.position.x, 0.0);
  EXPECT_DOUBLE_EQ(result.stop->stop_pose.position.x, 3.0);
  EXPECT_FALSE(result.slowdown.has_value());
}

TEST_F(PlanningFactorUtilsTest, StopInvalidatedByVelocityResume)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 3.0f, 0.0f));
  points.push_back(make_point(0.5, 1.0, 0.05f, -0.1f));
  points.push_back(make_point(0.8, 2.0, 0.5f, 0.1f));
  points.push_back(make_point(1.0, 3.0, 2.0f, 0.1f));

  const auto result = detect_planning_factors(points, config_);
  EXPECT_FALSE(result.stop.has_value());
}

TEST_F(PlanningFactorUtilsTest, SlowdownDetected)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 5.0f, 0.0f));
  points.push_back(make_point(0.5, 1.0, 4.5f, -0.1f));
  points.push_back(make_point(1.0, 2.0, 3.5f, -0.5f));
  points.push_back(make_point(1.5, 3.0, 2.5f, -0.5f));
  points.push_back(make_point(2.0, 4.0, 2.0f, -0.1f));
  points.push_back(make_point(2.5, 5.0, 2.0f, 0.0f));

  const auto result = detect_planning_factors(points, config_);
  EXPECT_FALSE(result.stop.has_value());
  ASSERT_TRUE(result.slowdown.has_value());
  EXPECT_DOUBLE_EQ(result.slowdown->ego_pose.position.x, 0.0);
  EXPECT_DOUBLE_EQ(result.slowdown->start_pose.position.x, 2.0);
  EXPECT_DOUBLE_EQ(result.slowdown->end_pose.position.x, 4.0);
  EXPECT_DOUBLE_EQ(result.slowdown->start_velocity, 3.5);
  EXPECT_DOUBLE_EQ(result.slowdown->end_velocity, 2.0);
}

TEST_F(PlanningFactorUtilsTest, BothStopAndSlowdown)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 5.0f, 0.0f));
  points.push_back(make_point(0.5, 1.0, 3.0f, -0.5f));
  points.push_back(make_point(1.0, 2.0, 1.0f, -0.5f));
  points.push_back(make_point(1.5, 3.0, 0.5f, -0.1f));
  points.push_back(make_point(2.0, 4.0, 0.05f, -0.05f));
  points.push_back(make_point(2.5, 5.0, 0.0f, 0.0f));
  points.push_back(make_point(3.0, 6.0, 0.0f, 0.0f));
  points.push_back(make_point(3.5, 7.0, 0.0f, 0.0f));

  const auto result = detect_planning_factors(points, config_);

  ASSERT_TRUE(result.stop.has_value());
  EXPECT_DOUBLE_EQ(result.stop->stop_pose.position.x, 4.0);

  ASSERT_TRUE(result.slowdown.has_value());
  EXPECT_DOUBLE_EQ(result.slowdown->start_pose.position.x, 1.0);
  EXPECT_DOUBLE_EQ(result.slowdown->end_pose.position.x, 3.0);
}

TEST_F(PlanningFactorUtilsTest, SlowdownWithoutEnd)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 5.0f, 0.0f));
  points.push_back(make_point(0.5, 1.0, 3.0f, -0.5f));
  points.push_back(make_point(1.0, 2.0, 1.0f, -0.5f));
  points.push_back(make_point(1.5, 3.0, 0.5f, -0.5f));

  const auto result = detect_planning_factors(points, config_);
  ASSERT_TRUE(result.slowdown.has_value());
  EXPECT_DOUBLE_EQ(result.slowdown->start_pose.position.x, 1.0);
  EXPECT_DOUBLE_EQ(result.slowdown->end_pose.position.x, 3.0);
  EXPECT_DOUBLE_EQ(result.slowdown->start_velocity, 3.0);
  EXPECT_DOUBLE_EQ(result.slowdown->end_velocity, 0.5);
}

TEST_F(PlanningFactorUtilsTest, SingleStoppedPoint)
{
  std::vector<TrajectoryPoint> points;
  points.push_back(make_point(0.0, 0.0, 0.0f, 0.0f));

  const auto result = detect_planning_factors(points, config_);
  ASSERT_TRUE(result.stop.has_value());
  EXPECT_DOUBLE_EQ(result.stop->ego_pose.position.x, 0.0);
  EXPECT_DOUBLE_EQ(result.stop->stop_pose.position.x, 0.0);
}

class StopLineReasonTest : public ::testing::Test
{
protected:
  static constexpr double stop_line_x = 10.0;
  static constexpr double search_distance = 5.0;

  void SetUp() override { map_.add(stop_line_); }

  static lanelet::LineString3d make_line(
    const double x0, const double y0, const double x1, const double y1, const std::string & type)
  {
    lanelet::LineString3d line(
      lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), x0, y0, 0.0),
                                lanelet::Point3d(lanelet::utils::getId(), x1, y1, 0.0)});
    line.attributes()[lanelet::AttributeName::Type] = type;
    return line;
  }

  static geometry_msgs::msg::Pose make_pose(const double x, const double y, const double yaw = 0.0)
  {
    geometry_msgs::msg::Pose pose;
    pose.position.x = x;
    pose.position.y = y;
    pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(yaw);
    return pose;
  }

  void add_regulatory_element(const std::string & subtype)
  {
    auto reg_elem = std::make_shared<lanelet::GenericRegulatoryElement>(lanelet::utils::getId());
    reg_elem->addParameter(lanelet::RoleName::RefLine, stop_line_);
    reg_elem->attributes()[lanelet::AttributeName::Subtype] = subtype;
    map_.add(reg_elem);
  }

  lanelet::LineString3d stop_line_{
    make_line(stop_line_x, -2.0, stop_line_x, 2.0, lanelet::AttributeValueString::StopLine)};
  lanelet::LaneletMap map_;
};

TEST_F(StopLineReasonTest, StopLineAheadWithinDistance)
{
  EXPECT_EQ(
    find_stop_line_reason(map_, make_pose(stop_line_x - 4.0, 0.0), search_distance), "stop_line");
}

TEST_F(StopLineReasonTest, StopLineAheadBeyondDistance)
{
  EXPECT_FALSE(find_stop_line_reason(map_, make_pose(stop_line_x - 6.0, 0.0), search_distance));
}

TEST_F(StopLineReasonTest, StopLineBehindWithinDistance)
{
  EXPECT_EQ(
    find_stop_line_reason(map_, make_pose(stop_line_x + 2.0, 0.0), search_distance), "stop_line");
}

TEST_F(StopLineReasonTest, StopLineBehindBeyondDistance)
{
  EXPECT_FALSE(find_stop_line_reason(map_, make_pose(stop_line_x + 6.0, 0.0), search_distance));
}

TEST_F(StopLineReasonTest, StopLineOfAnotherLane)
{
  EXPECT_FALSE(find_stop_line_reason(map_, make_pose(stop_line_x - 2.0, 4.0), search_distance));
}

TEST_F(StopLineReasonTest, SearchFollowsHeading)
{
  const double x = stop_line_x - 4.0;
  EXPECT_TRUE(find_stop_line_reason(map_, make_pose(x, -4.0, M_PI_4), 6.0));
  EXPECT_FALSE(find_stop_line_reason(map_, make_pose(x, -4.0, 0.0), 6.0));
}

TEST_F(StopLineReasonTest, IgnoresOtherLineTypes)
{
  lanelet::LaneletMap map;
  map.add(make_line(stop_line_x, -2.0, stop_line_x, 2.0, "line_thin"));
  EXPECT_FALSE(find_stop_line_reason(map, make_pose(stop_line_x - 2.0, 0.0), search_distance));
}

TEST_F(StopLineReasonTest, EmptyMap)
{
  const lanelet::LaneletMap map;
  EXPECT_FALSE(find_stop_line_reason(map, make_pose(stop_line_x - 2.0, 0.0), search_distance));
}

TEST_F(StopLineReasonTest, UsesRegulatoryElementSubtype)
{
  add_regulatory_element("traffic_light");
  EXPECT_EQ(
    find_stop_line_reason(map_, make_pose(stop_line_x - 2.0, 0.0), search_distance),
    "traffic_light");
}

TEST_F(StopLineReasonTest, JoinsMultipleSubtypes)
{
  add_regulatory_element("traffic_light");
  add_regulatory_element("crosswalk");
  add_regulatory_element("traffic_light");
  EXPECT_EQ(
    find_stop_line_reason(map_, make_pose(stop_line_x - 2.0, 0.0), search_distance),
    "crosswalk, traffic_light");
}

class ObjectAheadTest : public ::testing::Test
{
protected:
  static constexpr double width = 2.0;
  static constexpr double search_distance = 10.0;

  // 4 m x 2 m box centered at (x, y)
  static PredictedObjects make_object(const double x, const double y)
  {
    PredictedObject object;
    object.kinematics.initial_pose_with_covariance.pose.position.x = x;
    object.kinematics.initial_pose_with_covariance.pose.position.y = y;
    object.shape.type = Shape::BOUNDING_BOX;
    object.shape.dimensions.x = 4.0;
    object.shape.dimensions.y = 2.0;
    PredictedObjects objects;
    objects.objects.push_back(object);
    return objects;
  }

  geometry_msgs::msg::Pose front_pose_;
};

TEST_F(ObjectAheadTest, ObjectWithinDistance)
{
  EXPECT_TRUE(is_object_ahead(make_object(11.0, 0.0), front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, ObjectBeyondDistance)
{
  EXPECT_FALSE(is_object_ahead(make_object(13.0, 0.0), front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, ObjectBehind)
{
  EXPECT_FALSE(is_object_ahead(make_object(-3.0, 0.0), front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, ObjectPartlyInWidth)
{
  EXPECT_TRUE(is_object_ahead(make_object(5.0, 1.5), front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, ObjectOfAnotherLane)
{
  EXPECT_FALSE(is_object_ahead(make_object(5.0, 3.0), front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, SearchFollowsHeading)
{
  const auto objects = make_object(0.0, 5.0);
  EXPECT_FALSE(is_object_ahead(objects, front_pose_, width, search_distance));
  front_pose_.orientation = autoware_utils_geometry::create_quaternion_from_yaw(M_PI_2);
  EXPECT_TRUE(is_object_ahead(objects, front_pose_, width, search_distance));
}

TEST_F(ObjectAheadTest, NoObjects)
{
  EXPECT_FALSE(is_object_ahead(PredictedObjects{}, front_pose_, width, search_distance));
}

}  // namespace autoware::trajectory_modifier::utils::test
