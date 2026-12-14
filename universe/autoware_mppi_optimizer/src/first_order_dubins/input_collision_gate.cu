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

#include "autoware/mppi_optimizer/detail/trajectory_utils.hpp"
#include "autoware/mppi_optimizer/input_collision_gate.hpp"
#include "autoware/mppi_optimizer/predicted_objects_obstacles.hpp"

#include <mppi/cost_functions/path_tracking_geometry.cuh>
#include <mppi/cost_functions/sat.cuh>

#include <tf2/utils.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace autoware::mppi_optimizer
{
namespace
{

constexpr double kMaxFootprintTravelPerSampleM = 0.1;
constexpr double kTwoPi = 6.283185307179586;

struct Pose2d
{
  float x;
  float y;
  float yaw;
};

struct StaticObstacle
{
  float x;
  float y;
  float cos_yaw;
  float sin_yaw;
  float half_length;
  float half_width;
};

struct DynamicObstacle
{
  float half_length;
  float half_width;
  bool has_path{false};
  float path_dt{0.0F};
  std::vector<Pose2d> path;
  Pose2d initial{};
  float speed{0.0F};
};

struct RoadSegments
{
  std::vector<float> x0, y0, x1, y1;
};

template <class Pose>
Pose2d to_pose2d(const Pose & pose, const detail::LocalFrame & frame)
{
  const auto & q = pose.orientation;
  const double norm_squared = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (
    !std::isfinite(pose.position.x) || !std::isfinite(pose.position.y) ||
    !std::isfinite(norm_squared) || norm_squared <= 0.0) {
    throw std::invalid_argument("MPPI input collision gate received an invalid pose");
  }
  const Pose2d result{
    frame.x(pose.position.x), frame.y(pose.position.y), static_cast<float>(tf2::getYaw(q))};
  if (!std::isfinite(result.x) || !std::isfinite(result.y) || !std::isfinite(result.yaw)) {
    throw std::invalid_argument("MPPI input collision gate received an invalid pose");
  }
  return result;
}

RoadSegments make_road_segments(
  const std::vector<Segment> & segments, const detail::LocalFrame & frame)
{
  RoadSegments result;
  result.x0.reserve(segments.size());
  result.y0.reserve(segments.size());
  result.x1.reserve(segments.size());
  result.y1.reserve(segments.size());
  for (const auto & segment : segments) {
    if (
      !std::isfinite(segment.x0) || !std::isfinite(segment.y0) || !std::isfinite(segment.x1) ||
      !std::isfinite(segment.y1)) {
      throw std::invalid_argument("MPPI input collision gate received an invalid road border");
    }
    result.x0.push_back(frame.x(segment.x0));
    result.y0.push_back(frame.y(segment.y0));
    result.x1.push_back(frame.x(segment.x1));
    result.y1.push_back(frame.y(segment.y1));
  }
  return result;
}

std::vector<StaticObstacle> make_static_obstacles(
  const autoware_perception_msgs::msg::TrackedObjects & objects, const detail::LocalFrame & frame)
{
  std::vector<StaticObstacle> result;
  result.reserve(objects.objects.size());
  for (const auto & object : objects.objects) {
    const auto pose = to_pose2d(object.kinematics.pose_with_covariance.pose, frame);
    float length = kDefaultObstacleLength;
    float width = kDefaultObstacleWidth;
    obstacleFootprintFromShape(object.shape, length, width);
    if (!std::isfinite(length) || !std::isfinite(width)) {
      throw std::invalid_argument("MPPI input collision gate received an invalid object shape");
    }
    result.push_back(
      {pose.x, pose.y, std::cos(pose.yaw), std::sin(pose.yaw), length * 0.5F, width * 0.5F});
  }
  return result;
}

std::vector<DynamicObstacle> make_dynamic_obstacles(
  const autoware_perception_msgs::msg::PredictedObjects & objects, const detail::LocalFrame & frame)
{
  std::vector<DynamicObstacle> result;
  result.reserve(static_cast<std::size_t>(predictedObjectObstacleCount(objects)));
  for (const auto & object : objects.objects) {
    float length = kDefaultObstacleLength;
    float width = kDefaultObstacleWidth;
    obstacleFootprintFromShape(object.shape, length, width);
    if (!std::isfinite(length) || !std::isfinite(width)) {
      throw std::invalid_argument("MPPI input collision gate received an invalid object shape");
    }
    auto selected = selectPredictedPaths(object);
    if (selected.empty()) {
      selected.push_back(nullptr);
    }
    for (const auto * path : selected) {
      DynamicObstacle obstacle;
      obstacle.half_length = length * 0.5F;
      obstacle.half_width = width * 0.5F;
      const auto & initial = object.kinematics.initial_pose_with_covariance.pose;
      const double speed = object.kinematics.initial_twist_with_covariance.twist.linear.x;
      if (path) {
        const float path_dt = durationSeconds(path->time_step);
        if (
          path->path.empty() || !std::isfinite(path_dt) || path_dt <= 0.0F ||
          path->time_step.nanosec >= 1000000000U) {
          throw std::invalid_argument(
            "MPPI input collision gate received an empty or invalid predicted path");
        }
        for (const auto & pose : path->path) {
          validateObstaclePose(pose);
        }
        obstacle.has_path = true;
        obstacle.path_dt = path_dt;
        obstacle.path.reserve(path->path.size());
        for (const auto & pose : path->path) {
          obstacle.path.push_back(to_pose2d(pose, frame));
        }
      } else {
        validateObstaclePose(initial);
        if (!std::isfinite(speed)) {
          throw std::invalid_argument(
            "MPPI input collision gate received an invalid object velocity");
        }
        obstacle.has_path = false;
        obstacle.initial = to_pose2d(initial, frame);
        obstacle.speed = static_cast<float>(speed);
      }
      result.push_back(std::move(obstacle));
    }
  }
  return result;
}

Pose2d sample_dynamic_obstacle(const DynamicObstacle & obstacle, const double time_s)
{
  if (!std::isfinite(time_s) || time_s < 0.0) {
    throw std::invalid_argument("MPPI input collision gate received an invalid sample time");
  }
  if (!obstacle.has_path) {
    const float cos_yaw = std::cos(obstacle.initial.yaw);
    const float sin_yaw = std::sin(obstacle.initial.yaw);
    return {
      obstacle.initial.x + obstacle.speed * cos_yaw * static_cast<float>(time_s),
      obstacle.initial.y + obstacle.speed * sin_yaw * static_cast<float>(time_s),
      obstacle.initial.yaw};
  }
  const double sample = std::min(
    time_s / static_cast<double>(obstacle.path_dt), static_cast<double>(obstacle.path.size() - 1));
  const std::size_t lower = static_cast<std::size_t>(sample);
  const std::size_t upper = std::min(lower + 1U, obstacle.path.size() - 1U);
  const float ratio = static_cast<float>(sample - static_cast<double>(lower));
  const auto & a = obstacle.path[lower];
  const auto & b = obstacle.path[upper];
  const float yaw_delta = std::remainder(b.yaw - a.yaw, kTwoPi);
  return {a.x + (b.x - a.x) * ratio, a.y + (b.y - a.y) * ratio, a.yaw + yaw_delta * ratio};
}

bool intersects_road_border(
  const Pose2d & pose, const RoadSegments & segments,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const float margin)
{
  if (segments.x0.empty()) return false;
  const float half_length = vehicle.ego_length * 0.5F;
  return checkRectSegmentIntersections(
    pose.x, pose.y, pose.yaw, vehicle.ego_axle_to_box_center + half_length,
    half_length - vehicle.ego_axle_to_box_center, vehicle.ego_width * 0.5F,
    vehicle.ego_width * 0.5F, margin, segments.x0.data(), segments.y0.data(), segments.x1.data(),
    segments.y1.data(), static_cast<int>(segments.x0.size()));
}

bool oriented_box_hits_obstacle(
  const Pose2d & pose, const float obstacle_x, const float obstacle_y, const float obstacle_cos,
  const float obstacle_sin, const float obstacle_half_length, const float obstacle_half_width,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const ObstacleMargin & margin)
{
  const float cos_yaw = std::cos(pose.yaw);
  const float sin_yaw = std::sin(pose.yaw);
  const float center_x = pose.x + vehicle.ego_axle_to_box_center * cos_yaw;
  const float center_y = pose.y + vehicle.ego_axle_to_box_center * sin_yaw;
  // Same split as the optimizer's collision check: the ego box is inflated by the smaller margin
  // and each obstacle is grown along its own axes by the remainder.
  const float ego_margin = std::min(margin.lateral, margin.longitudinal);
  const float obstacle_length_growth = margin.longitudinal - ego_margin;
  const float obstacle_width_growth = margin.lateral - ego_margin;
  return mppi::cost::detail::orientedBoxesOverlap(
    center_x, center_y, cos_yaw, sin_yaw, vehicle.ego_length * 0.5F + ego_margin,
    vehicle.ego_width * 0.5F + ego_margin, obstacle_x, obstacle_y, obstacle_cos, obstacle_sin,
    obstacle_half_length + obstacle_length_growth, obstacle_half_width + obstacle_width_growth);
}

bool intersects_static_object(
  const Pose2d & pose, const std::vector<StaticObstacle> & objects,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const ObstacleMargin & margin)
{
  for (const auto & object : objects) {
    if (oriented_box_hits_obstacle(
          pose, object.x, object.y, object.cos_yaw, object.sin_yaw, object.half_length,
          object.half_width, vehicle, margin)) {
      return true;
    }
  }
  return false;
}

bool intersects_dynamic_object(
  const Pose2d & pose, const double time_s, const std::vector<DynamicObstacle> & objects,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const ObstacleMargin & margin)
{
  for (const auto & object : objects) {
    const auto sampled = sample_dynamic_obstacle(object, time_s);
    if (oriented_box_hits_obstacle(
          pose, sampled.x, sampled.y, std::cos(sampled.yaw), std::sin(sampled.yaw),
          object.half_length, object.half_width, vehicle, margin)) {
      return true;
    }
  }
  return false;
}

bool intersects_vegetation(
  const Pose2d & pose, const std::vector<VegetationPoint> & points,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const float margin)
{
  if (points.empty()) return false;
  const float cos_yaw = std::cos(pose.yaw);
  const float sin_yaw = std::sin(pose.yaw);
  const float center_x = pose.x + vehicle.ego_axle_to_box_center * cos_yaw;
  const float center_y = pose.y + vehicle.ego_axle_to_box_center * sin_yaw;
  const float half_length = vehicle.ego_length * 0.5F + margin;
  const float half_width = vehicle.ego_width * 0.5F + margin;
  for (const auto & point : points) {
    const float dx = point.x - center_x;
    const float dy = point.y - center_y;
    if (
      std::abs(dx * cos_yaw + dy * sin_yaw) <= half_length &&
      std::abs(-dx * sin_yaw + dy * cos_yaw) <= half_width) {
      return true;
    }
  }
  return false;
}

void check_pose(
  const Pose2d & pose, const double time_s, const RoadSegments & segments,
  const std::vector<StaticObstacle> & objects, const std::vector<DynamicObstacle> & dynamic_objects,
  const std::vector<VegetationPoint> & vegetation_points,
  const FirstOrderDubinsMppiVehicleParams & vehicle, const ObstacleMargin & static_obstacle_margin,
  const ObstacleMargin & dynamic_obstacle_margin, const float border_margin,
  const float vegetation_margin, const InputCollisionConditions conditions,
  InputCollisionResult & result)
{
  if (conditions.road_border && !result.road_border) {
    result.road_border = intersects_road_border(pose, segments, vehicle, border_margin);
  }
  if (conditions.static_object && !result.static_object) {
    result.static_object = intersects_static_object(pose, objects, vehicle, static_obstacle_margin);
  }
  if (conditions.static_object && !result.vegetation) {
    result.vegetation = intersects_vegetation(pose, vegetation_points, vehicle, vegetation_margin);
  }
  if (conditions.dynamic_object && !result.dynamic_object) {
    result.dynamic_object =
      intersects_dynamic_object(pose, time_s, dynamic_objects, vehicle, dynamic_obstacle_margin);
  }
}

std::size_t interpolation_steps(
  const Pose2d & start, const Pose2d & end, const FirstOrderDubinsMppiVehicleParams & vehicle)
{
  const double yaw_change = std::remainder(end.yaw - start.yaw, kTwoPi);
  const double front = vehicle.ego_axle_to_box_center + vehicle.ego_length * 0.5F;
  const double rear = vehicle.ego_axle_to_box_center - vehicle.ego_length * 0.5F;
  const double corner_radius =
    std::hypot(std::max(std::abs(front), std::abs(rear)), vehicle.ego_width * 0.5F);
  const double footprint_travel =
    std::hypot(end.x - start.x, end.y - start.y) + corner_radius * std::abs(yaw_change);
  if (!std::isfinite(footprint_travel) || footprint_travel > 10000.0) {
    throw std::invalid_argument("MPPI input collision gate received an invalid point gap");
  }
  return std::max<std::size_t>(
    1U, static_cast<std::size_t>(std::ceil(footprint_travel / kMaxFootprintTravelPerSampleM)));
}

bool valid_obstacle_margin(const ObstacleMargin & margin)
{
  return std::isfinite(margin.lateral) && margin.lateral >= 0.0F &&
         std::isfinite(margin.longitudinal) && margin.longitudinal >= 0.0F;
}

void validate_geometry(
  const FirstOrderDubinsMppiVehicleParams & vehicle, const ObstacleMargin & static_obstacle_margin,
  const ObstacleMargin & dynamic_obstacle_margin, const float border_margin)
{
  if (
    !std::isfinite(vehicle.ego_length) || vehicle.ego_length <= 0.0F ||
    !std::isfinite(vehicle.ego_width) || vehicle.ego_width <= 0.0F ||
    !std::isfinite(vehicle.ego_axle_to_box_center) ||
    !valid_obstacle_margin(static_obstacle_margin) ||
    !valid_obstacle_margin(dynamic_obstacle_margin) || !std::isfinite(border_margin) ||
    border_margin < 0.0F) {
    throw std::invalid_argument("MPPI input collision gate received invalid vehicle geometry");
  }
}

double trajectory_time_s(
  const autoware_planning_msgs::msg::Trajectory & trajectory, const std::size_t index)
{
  if (index >= trajectory.points.size()) {
    throw std::invalid_argument("MPPI input collision gate trajectory index is out of range");
  }
  const auto & time = trajectory.points[index].time_from_start;
  if (time.sec < 0 || time.nanosec >= 1000000000U) {
    return static_cast<double>(index) * detail::kMppiDt;
  }
  return static_cast<double>(time.sec) + static_cast<double>(time.nanosec) * 1.0e-9;
}

}  // namespace

InputCollisionResult checkInputTrajectoryCollisions(
  const autoware_planning_msgs::msg::Trajectory & trajectory,
  const autoware_perception_msgs::msg::TrackedObjects & static_objects,
  const std::vector<Segment> & road_borders, const FirstOrderDubinsMppiVehicleParams & vehicle,
  const ObstacleMargin static_obstacle_margin, const ObstacleMargin dynamic_obstacle_margin,
  const float road_border_margin, const InputCollisionConditions conditions,
  const std::vector<VegetationPoint> & vegetation_points, const float vegetation_margin,
  const autoware_perception_msgs::msg::PredictedObjects * predicted_objects,
  const float dynamic_obstacle_horizon_s)
{
  InputCollisionResult result;
  if (
    (!conditions.road_border && !conditions.static_object && !conditions.dynamic_object) ||
    trajectory.points.empty()) {
    return result;
  }
  validate_geometry(vehicle, static_obstacle_margin, dynamic_obstacle_margin, road_border_margin);
  if (!std::isfinite(vegetation_margin) || vegetation_margin < 0.0F) {
    throw std::invalid_argument("MPPI input collision gate received an invalid vegetation margin");
  }
  if (!std::isfinite(dynamic_obstacle_horizon_s) || dynamic_obstacle_horizon_s < 0.0F) {
    throw std::invalid_argument(
      "MPPI input collision gate received an invalid dynamic obstacle horizon");
  }
  if (conditions.dynamic_object && predicted_objects == nullptr) {
    throw std::invalid_argument(
      "MPPI input collision gate requires predicted objects when the dynamic trigger is enabled");
  }
  detail::LocalFrame frame;
  const auto & first_position = trajectory.points.front().pose.position;
  frame.reset(first_position.x, first_position.y, trajectory.header.frame_id);
  const auto segments =
    conditions.road_border ? make_road_segments(road_borders, frame) : RoadSegments{};
  const auto objects = conditions.static_object ? make_static_obstacles(static_objects, frame)
                                                : std::vector<StaticObstacle>{};
  const auto dynamic_objects = conditions.dynamic_object
                                 ? make_dynamic_obstacles(*predicted_objects, frame)
                                 : std::vector<DynamicObstacle>{};
  std::vector<VegetationPoint> local_vegetation;
  if (conditions.static_object) {
    local_vegetation.reserve(vegetation_points.size());
    for (const auto & point : vegetation_points) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
        throw std::invalid_argument(
          "MPPI input collision gate received an invalid vegetation point");
      }
      local_vegetation.push_back({frame.x(point.x), frame.y(point.y)});
    }
  }
  if (
    segments.x0.empty() && objects.empty() && local_vegetation.empty() && dynamic_objects.empty()) {
    return result;
  }
  const std::size_t count =
    std::min(trajectory.points.size(), static_cast<std::size_t>(detail::kMppiHorizon));
  const double horizon_s = dynamic_obstacle_horizon_s > 0.0F
                             ? static_cast<double>(dynamic_obstacle_horizon_s)
                             : static_cast<double>(detail::kMppiHorizon) * detail::kMppiDt;
  auto previous = to_pose2d(trajectory.points.front().pose, frame);
  double previous_time = trajectory_time_s(trajectory, 0U);
  if (!(conditions.dynamic_object && previous_time > horizon_s)) {
    check_pose(
      previous, previous_time, segments, objects, dynamic_objects, local_vegetation, vehicle,
      static_obstacle_margin, dynamic_obstacle_margin, road_border_margin, vegetation_margin,
      conditions, result);
  }
  for (std::size_t index = 1U; index < count && !result.triggered(); ++index) {
    const auto next = to_pose2d(trajectory.points[index].pose, frame);
    const double next_time = trajectory_time_s(trajectory, index);
    if (conditions.dynamic_object && next_time > horizon_s && previous_time > horizon_s) {
      previous = next;
      previous_time = next_time;
      continue;
    }
    const auto steps = interpolation_steps(previous, next, vehicle);
    const float yaw_change = std::remainder(next.yaw - previous.yaw, kTwoPi);
    for (std::size_t step = 1U; step <= steps && !result.triggered(); ++step) {
      const float ratio = static_cast<float>(step) / static_cast<float>(steps);
      const Pose2d pose{
        previous.x + (next.x - previous.x) * ratio, previous.y + (next.y - previous.y) * ratio,
        previous.yaw + yaw_change * ratio};
      const double time_s =
        previous_time + (next_time - previous_time) * static_cast<double>(ratio);
      if (conditions.dynamic_object && time_s > horizon_s) {
        continue;
      }
      check_pose(
        pose, time_s, segments, objects, dynamic_objects, local_vegetation, vehicle,
        static_obstacle_margin, dynamic_obstacle_margin, road_border_margin, vegetation_margin,
        conditions, result);
    }
    previous = next;
    previous_time = next_time;
  }
  return result;
}

}  // namespace autoware::mppi_optimizer
