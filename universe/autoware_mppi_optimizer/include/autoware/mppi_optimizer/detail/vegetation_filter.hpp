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

#ifndef AUTOWARE__MPPI_OPTIMIZER__DETAIL__VEGETATION_FILTER_HPP_
#define AUTOWARE__MPPI_OPTIMIZER__DETAIL__VEGETATION_FILTER_HPP_

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"

#include <Eigen/Geometry>
#include <autoware/point_types/types.hpp>
#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/time.hpp>

#include <sensor_msgs/msg/point_cloud2.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace autoware::mppi_optimizer::detail
{
struct VegetationCloudTime
{
  enum class Status { valid, invalid, unstamped, stale, future };
  Status status;
  double age_ms;
};

inline VegetationCloudTime checkVegetationCloudTime(
  const builtin_interfaces::msg::Time & stamp, const rclcpp::Time & now, const double max_age_s)
{
  using Status = VegetationCloudTime::Status;
  // Check both fields before rclcpp can throw on negative seconds or normalize invalid nanoseconds.
  if (stamp.sec < 0 || stamp.nanosec >= 1'000'000'000U) return {Status::invalid, 0.0};
  if (stamp.sec == 0 && stamp.nanosec == 0) {
    return {max_age_s > 0.0 ? Status::unstamped : Status::valid, 0.0};
  }

  const auto age = now - rclcpp::Time(stamp, now.get_clock_type());
  const double age_ms = age.nanoseconds() * 1e-6;
  if (max_age_s > 0.0) {
    // Allow the same clock skew as MPC predictions, but reject cached clouds after a clock reset.
    constexpr double kFutureToleranceMs = 100.0;
    if (age_ms < -kFutureToleranceMs) return {Status::future, age_ms};
    if (age_ms > max_age_s * 1000.0) return {Status::stale, age_ms};
  }
  return {Status::valid, age_ms};
}

inline const sensor_msgs::msg::PointField * vegetationField(
  const sensor_msgs::msg::PointCloud2 & cloud, const std::string & name, const std::uint8_t type,
  const std::uint32_t size)
{
  const auto it = std::find_if(cloud.fields.begin(), cloud.fields.end(), [&](const auto & field) {
    return field.name == name && field.datatype == type && field.count == 1U &&
           field.offset <= cloud.point_step && size <= cloud.point_step - field.offset;
  });
  return it == cloud.fields.end() ? nullptr : &*it;
}

inline bool supportedVegetationLayout(const sensor_msgs::msg::PointCloud2 & cloud)
{
  using Field = sensor_msgs::msg::PointField;
  return !cloud.is_bigendian && cloud.point_step > 0 &&
         cloud.row_step == static_cast<std::size_t>(cloud.width) * cloud.point_step &&
         cloud.data.size() == static_cast<std::size_t>(cloud.row_step) * cloud.height &&
         vegetationField(cloud, "x", Field::FLOAT32, 4) &&
         vegetationField(cloud, "y", Field::FLOAT32, 4) &&
         vegetationField(cloud, "z", Field::FLOAT32, 4) &&
         vegetationField(cloud, "class_id", Field::UINT8, 1);
}

inline std::vector<VegetationPoint> selectVegetationPoints(
  const sensor_msgs::msg::PointCloud2 & cloud,
  const autoware_planning_msgs::msg::Trajectory & trajectory,
  const Eigen::Affine3d & cloud_to_trajectory, const double minimum_z, const double maximum_z,
  const double corridor_radius, std::size_t & classified)
{
  classified = 0;
  std::vector<VegetationPoint> result;
  if (trajectory.points.empty() || cloud.data.empty()) return result;
  const std::size_t trajectory_count = trajectory.points.size();
  struct Segment
  {
    double x, y, dx, dy, inverse_length_squared;
  };
  std::vector<Segment> segments;
  segments.reserve(trajectory_count);
  double minimum_x = std::numeric_limits<double>::infinity();
  double maximum_x = -minimum_x;
  double minimum_y = minimum_x;
  double maximum_y = -minimum_x;
  for (std::size_t i = 0; i < trajectory_count; ++i) {
    const auto & point = trajectory.points[i];
    const auto & a = point.pose.position;
    const auto & b = trajectory.points[std::min(i + 1, trajectory_count - 1)].pose.position;
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double length_squared = dx * dx + dy * dy;
    const double inverse_length_squared =
      length_squared > std::numeric_limits<double>::min() ? 1.0 / length_squared : 0.0;
    segments.push_back({a.x, a.y, dx, dy, inverse_length_squared});
    minimum_x = std::min(minimum_x, point.pose.position.x);
    maximum_x = std::max(maximum_x, point.pose.position.x);
    minimum_y = std::min(minimum_y, point.pose.position.y);
    maximum_y = std::max(maximum_y, point.pose.position.y);
  }
  const double radius_squared = corridor_radius * corridor_radius;
  using Field = sensor_msgs::msg::PointField;
  const auto * x = vegetationField(cloud, "x", Field::FLOAT32, 4);
  const auto * y = vegetationField(cloud, "y", Field::FLOAT32, 4);
  const auto * z = vegetationField(cloud, "z", Field::FLOAT32, 4);
  const auto * class_id = vegetationField(cloud, "class_id", Field::UINT8, 1);
  if (!x || !y || !z || !class_id) return result;
  const auto vegetation_class =
    static_cast<std::uint8_t>(autoware::point_types::PointCloudClassification::VEGETATION);
  result.reserve(
    std::min<std::size_t>(static_cast<std::size_t>(cloud.width) * cloud.height, 4096U));
  for (std::size_t row = 0; row < cloud.height; ++row) {
    const auto * data = cloud.data.data() + row * cloud.row_step;
    for (std::size_t col = 0; col < cloud.width; ++col) {
      const auto * bytes = data + col * cloud.point_step;
      if (bytes[class_id->offset] != vegetation_class) continue;
      float fx, fy, fz;
      std::memcpy(&fx, bytes + x->offset, sizeof(fx));
      std::memcpy(&fy, bytes + y->offset, sizeof(fy));
      std::memcpy(&fz, bytes + z->offset, sizeof(fz));
      if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) continue;
      ++classified;
      const Eigen::Vector3d point = cloud_to_trajectory * Eigen::Vector3d(fx, fy, fz);
      if (
        !point.allFinite() || point.z() < minimum_z || point.z() > maximum_z ||
        point.x() < minimum_x - corridor_radius || point.x() > maximum_x + corridor_radius ||
        point.y() < minimum_y - corridor_radius || point.y() > maximum_y + corridor_radius) {
        continue;
      }
      // Corridor membership only needs one matching segment, including a degenerate stop.
      for (const auto & segment : segments) {
        const double px = point.x() - segment.x, py = point.y() - segment.y;
        const double t =
          std::clamp((px * segment.dx + py * segment.dy) * segment.inverse_length_squared, 0.0, 1.0);
        const double ex = px - t * segment.dx, ey = py - t * segment.dy;
        if (ex * ex + ey * ey <= radius_squared) {
          result.push_back({point.x(), point.y()});
          break;
        }
      }
    }
  }
  return result;
}
}  // namespace autoware::mppi_optimizer::detail
#endif  // AUTOWARE__MPPI_OPTIMIZER__DETAIL__VEGETATION_FILTER_HPP_
