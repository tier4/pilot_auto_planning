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

#include "autoware/mppi_optimizer/detail/vegetation_filter.hpp"
#include "autoware/mppi_optimizer/mppi_debug_trajectory_io.hpp"
#include "autoware/mppi_optimizer/trajectory_mppi_optimizer.hpp"

#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <gtest/gtest.h>

#include <cstring>

namespace autoware::mppi_optimizer::plugin
{
TEST(TrajectoryMppiOptimizer, InvalidVegetationTimestampsAreRejectedEvenWithoutAgeLimit)
{
  using Status = detail::VegetationCloudTime::Status;
  const rclcpp::Time now(10, 0, RCL_ROS_TIME);
  for (const double max_age_s : {0.0, 0.5}) {
    builtin_interfaces::msg::Time stamp;
    stamp.sec = -1;
    EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, max_age_s).status, Status::invalid);
    stamp.sec = 9;
    stamp.nanosec = 1'000'000'000U;
    EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, max_age_s).status, Status::invalid);
  }
}

TEST(TrajectoryMppiOptimizer, VegetationFreshnessAllowsBoundedClockSkew)
{
  using Status = detail::VegetationCloudTime::Status;
  const rclcpp::Time now(10, 0, RCL_ROS_TIME);
  builtin_interfaces::msg::Time stamp;
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.0).status, Status::valid);
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.5).status, Status::unstamped);

  stamp.sec = 9;
  stamp.nanosec = 500'000'000U;
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.5).status, Status::valid);
  --stamp.nanosec;
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.5).status, Status::stale);
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.0).status, Status::valid);

  stamp.sec = 10;
  stamp.nanosec = 100'000'000U;
  const auto boundary = detail::checkVegetationCloudTime(stamp, now, 0.5);
  EXPECT_EQ(boundary.status, Status::valid);
  EXPECT_DOUBLE_EQ(boundary.age_ms, -100.0);
  ++stamp.nanosec;
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.5).status, Status::future);
  EXPECT_EQ(detail::checkVegetationCloudTime(stamp, now, 0.0).status, Status::valid);
}

TEST(TrajectoryMppiOptimizer, VegetationFiltering)
{
  sensor_msgs::msg::PointCloud2 cloud;
  sensor_msgs::PointCloud2Modifier fields(cloud);
  using Field = sensor_msgs::msg::PointField;
  fields.setPointCloud2Fields(
    4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32, "class_id", 1,
    Field::UINT8);
  cloud.height = 1;
  cloud.point_step = 16;
  fields.resize(7);
  ASSERT_TRUE(detail::supportedVegetationLayout(cloud));
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<uint8_t> id(cloud, "class_id");
  const auto vegetation =
    static_cast<uint8_t>(autoware::point_types::PointCloudClassification::VEGETATION);
  auto add = [&](float px, float py, float pz, uint8_t label) {
    *x = px;
    *y = py;
    *z = pz;
    *id = label;
    ++x;
    ++y;
    ++z;
    ++id;
  };
  add(5, 1, 0.25, vegetation);
  add(5, 0, 2, vegetation);
  add(5, 0, 1, 0);
  add(5, 0, 0, vegetation);
  add(5, 0, 3, vegetation);
  add(10.9, 0.9, 1, vegetation);
  add(NAN, 0, 1, vegetation);
  Trajectory ref;
  ref.points.resize(2);
  ref.points[0].pose.position.x = 100;
  ref.points[1].pose.position.x = 110;
  Eigen::Affine3d tf = Eigen::Affine3d::Identity();
  tf.translation() = Eigen::Vector3d(100, 0, 5);
  std::size_t classified{};
  const auto selected = detail::selectVegetationPoints(cloud, ref, tf, 5.25, 7, 1, classified);
  ASSERT_EQ(selected.size(), 2U);
  EXPECT_EQ(classified, 5U);
  EXPECT_DOUBLE_EQ(selected[0].x, 105);
  EXPECT_DOUBLE_EQ(selected[0].y, 1);
  cloud.fields.back().offset = cloud.point_step;
  EXPECT_FALSE(detail::supportedVegetationLayout(cloud));
  cloud.fields.pop_back();
  EXPECT_FALSE(detail::supportedVegetationLayout(cloud));
}

TEST(TrajectoryMppiOptimizer, PackedVegetationAndShortSegments)
{
  sensor_msgs::msg::PointCloud2 cloud;
  sensor_msgs::PointCloud2Modifier fields(cloud);
  using Field = sensor_msgs::msg::PointField;
  fields.setPointCloud2Fields(
    4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32, "z", 1, Field::FLOAT32, "class_id", 1,
    Field::UINT8);
  ASSERT_EQ(cloud.point_step, 13U);
  cloud.width = cloud.height = 2;
  cloud.row_step = cloud.width * cloud.point_step;
  cloud.data.resize(cloud.height * cloud.row_step);
  ASSERT_TRUE(detail::supportedVegetationLayout(cloud));
  const float xyz[] = {1.0F, 2.0F, 3.0F};
  for (std::size_t row = 0; row < cloud.height; ++row) {
    auto * bytes = cloud.data.data() + row * cloud.row_step + cloud.point_step;
    std::memcpy(bytes, xyz, sizeof(xyz));
    bytes[12] =
      static_cast<uint8_t>(autoware::point_types::PointCloudClassification::VEGETATION);
  }
  Eigen::Affine3d tf = Eigen::Affine3d::Identity();
  tf.translation() = Eigen::Vector3d(-1, -2, 0);
  Trajectory ref;
  ref.points.resize(2);
  for (const double length : {0.0, 1e-160}) {
    ref.points[1].pose.position.x = length;
    std::size_t classified{};
    const auto selected = detail::selectVegetationPoints(cloud, ref, tf, 3, 3, 0, classified);
    EXPECT_EQ(classified, 2U);
    EXPECT_EQ(selected.size(), 2U);
  }
}

TEST(TrajectoryMppiOptimizer, VegetationLogRoundTrip)
{
  const auto dir = std::filesystem::temp_directory_path() /
                   ("mppi_vegetation_" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  MppiDebugTrajectoryLogger logger;
  logger.configure(true, dir.string());
  const std::vector<VegetationPoint> points{{88800.123456789, -123.456789012}, {2, 3}};
  auto log = [&](const std::vector<VegetationPoint> & cloud) {
    logger.logFrame(
      Trajectory{}, Trajectory{}, Trajectory{}, {}, 0, {}, {}, {}, {}, TrackedObjects{}, 0, 0, 0, 0,
      {}, {}, 0, 0, {}, {}, {}, -1, cloud);
  };
  log(points);
  log({});
  const auto path = (dir / "000000_vegetation.csv").string();
  const auto loaded = loadMppiDebugVegetationCsv(path);
  ASSERT_EQ(loaded.size(), points.size());
  EXPECT_EQ(loaded.front().x, points.front().x);
  EXPECT_EQ(loaded.front().y, points.front().y);
  EXPECT_TRUE(loadMppiDebugVegetationCsv((dir / "000001_vegetation.csv").string()).empty());
  EXPECT_TRUE(loadMppiDebugVegetationCsv((dir / "older_log.csv").string()).empty());
  std::ofstream(path) << "x,y\r\n1,2\r\n3,4\r\n";
  const auto crlf = loadMppiDebugVegetationCsv(path);
  ASSERT_EQ(crlf.size(), 2U);
  EXPECT_DOUBLE_EQ(crlf.front().x, 1);
  EXPECT_DOUBLE_EQ(crlf.back().y, 4);
  std::ofstream(path) << "x,y\n1,2,3\n";
  EXPECT_THROW(loadMppiDebugVegetationCsv(path), std::runtime_error);
  std::filesystem::remove_all(dir);
}

TEST(TrajectoryMppiOptimizer, SecondaryCandidateBypassesInitializationAndPreservesPoints)
{
  TrajectoryMppiOptimizer optimizer;
  autoware::trajectory_modifier::TrajectoryModifierData data;
  data.candidate_index = 1U;
  TrajectoryPoints points(2);
  points[0].pose.position.x = 42.0;
  points[1].longitudinal_velocity_mps = 1.5F;
  const auto original = points;
  // No node/context/parameter listener: touching primary-cycle state would fail this call.
  EXPECT_EQ(
    optimizer.process(points, data),
    autoware::trajectory_modifier::plugin::ProcessingResult::Unchanged);
  EXPECT_EQ(points, original);
  data.candidate_index = 9U;
  EXPECT_EQ(
    optimizer.process(points, data),
    autoware::trajectory_modifier::plugin::ProcessingResult::Unchanged);
  EXPECT_EQ(points, original);
}
}  // namespace autoware::mppi_optimizer::plugin
