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

// The GPU fast paths (mppi/core/gpu_optimizations.cuh, the register-resident dynamics, the split
// obstacle map, the road-border / obstacle broad phases and the projection candidate ranges)
// against the reference kernels they replace. The reference is the original code path, selected
// with mppi::kernels::setGpuOptimizations(0) and the interface's set*Enabled(false) switches; the
// fast configuration is the default (every path on). Both run the same scenes with the same sampler
// seed, and every optimizer output is compared: optimized controls, output trajectory, baseline
// cost and the per-iteration rollout population diagnostics (weight sum, effective sample size,
// violation counts). They must be bitwise identical, except with kWideMinMaxWeight, which changes
// the rounding of the weight sums: then they must agree within a tolerance.

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"

#include <mppi/core/gpu_optimizations.cuh>

#include <autoware_perception_msgs/msg/shape.hpp>
#include <autoware_perception_msgs/msg/tracked_objects.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::mppi_optimizer
{
namespace
{
constexpr std::size_t kPoints = 80;
// Tolerance of the runs with kWideMinMaxWeight: about 20 times the largest difference seen (5e-7).
constexpr double kRelTol = 1.0e-5;
constexpr std::int64_t kCountTol = 16;

Trajectory makeTrajectory(const double curvature)
{
  Trajectory trajectory;
  trajectory.header.frame_id = "map";
  double x = 0.0;
  double y = 0.0;
  double yaw = 0.0;
  for (std::size_t i = 0; i < kPoints; ++i) {
    autoware_planning_msgs::msg::TrajectoryPoint point;
    point.pose.position.x = x;
    point.pose.position.y = y;
    point.pose.orientation.z = std::sin(0.5 * yaw);
    point.pose.orientation.w = std::cos(0.5 * yaw);
    point.longitudinal_velocity_mps = 5.0F;
    point.time_from_start.sec = static_cast<std::int32_t>(i / 10U);
    point.time_from_start.nanosec = static_cast<std::uint32_t>((i % 10U) * 100000000U);
    trajectory.points.push_back(point);
    x += 0.5 * std::cos(yaw);
    y += 0.5 * std::sin(yaw);
    yaw += 0.5 * curvature;
  }
  return trajectory;
}

Odometry makeOdometry()
{
  Odometry odometry;
  odometry.header.frame_id = "map";
  odometry.pose.pose.orientation.w = 1.0;
  odometry.twist.twist.linear.x = 5.0;
  return odometry;
}

TrackedObjects makeParkedObstacles(const std::size_t count, const double clearance)
{
  TrackedObjects objects;
  objects.header.frame_id = "map";
  objects.objects.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto & object = objects.objects[i];
    object.object_id.uuid[0] = static_cast<std::uint8_t>(i + 1);
    object.existence_probability = 1.0F;
    auto & pose = object.kinematics.pose_with_covariance.pose;
    pose.position.x = 2.0 + 4.0 * static_cast<double>(i / 2);
    pose.position.y = (i % 2 == 0 ? 1.0 : -1.0) * clearance;
    pose.orientation.w = 1.0;
    object.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
    object.shape.dimensions.x = 1.5;
    object.shape.dimensions.y = 0.8;
    object.shape.dimensions.z = 1.0;
  }
  return objects;
}

/** Constant-velocity traffic on both sides of the path, at headings that differ from the path's,
 * so that the obstacles vary over the horizon and their boxes are rotated. */
TrackedObjects makeMovingObstacles(const std::size_t count)
{
  constexpr double pi = 3.14159265358979323846;
  TrackedObjects objects;
  objects.header.frame_id = "map";
  objects.objects.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto & object = objects.objects[i];
    object.object_id.uuid[0] = static_cast<std::uint8_t>(i + 1);
    object.existence_probability = 1.0F;
    const bool oncoming = i % 2 != 0;
    auto & pose = object.kinematics.pose_with_covariance.pose;
    pose.position.x = -10.0 + 5.0 * static_cast<double>(i / 2);
    pose.position.y = oncoming ? -5.5 : 5.5;
    const double yaw = (oncoming ? pi : 0.0) + 0.25 * (static_cast<double>(i % 5) - 2.0);
    pose.orientation.z = std::sin(0.5 * yaw);
    pose.orientation.w = std::cos(0.5 * yaw);
    object.kinematics.twist_with_covariance.twist.linear.x = 0.5 + 0.1 * static_cast<double>(i % 4);
    object.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
    object.shape.dimensions.x = 4.0;
    object.shape.dimensions.y = 1.7;
    object.shape.dimensions.z = 1.5;
  }
  return objects;
}

std::vector<Segment> makeCorridor(const double half_width, const std::size_t per_side)
{
  std::vector<Segment> borders;
  for (std::size_t i = 0; i < per_side; ++i) {
    const double x0 = -5.0 + 50.0 * static_cast<double>(i) / static_cast<double>(per_side);
    const double x1 = -5.0 + 50.0 * static_cast<double>(i + 1) / static_cast<double>(per_side);
    borders.push_back({x0, half_width, x1, half_width});
    borders.push_back({x0, -half_width, x1, -half_width});
  }
  return borders;
}

struct Scene
{
  std::string name;
  Trajectory trajectory;
  TrackedObjects objects;
  std::vector<Segment> borders;
};

std::vector<Scene> scenes()
{
  std::vector<Scene> s;
  s.push_back({"free_space", makeTrajectory(0.0), TrackedObjects{}, {}});
  s.push_back({"parked_obstacles", makeTrajectory(0.0), makeParkedObstacles(16, 2.2), {}});
  s.push_back(
    {"curve_obstacles_corridor", makeTrajectory(0.001), makeParkedObstacles(12, 2.0),
     makeCorridor(3.5, 32)});
  s.push_back({"moving_traffic", makeTrajectory(0.0), makeMovingObstacles(24), {}});
  return s;
}

template <class T>
std::uint64_t bits(const T value)
{
  std::uint64_t out = 0;
  static_assert(sizeof(T) <= sizeof(out));
  std::memcpy(&out, &value, sizeof(T));
  return out;
}

/** Everything the optimizer returns that depends on the rollouts. */
struct Outputs
{
  std::vector<double> values;        // controls, trajectory, costs, weight sums
  std::vector<std::int64_t> counts;  // rollout population counts
};

/** The fast paths of one run; the defaults are the optimizer's defaults (every path on). */
struct FastPaths
{
  unsigned vendor = mppi::kernels::kAllGpuOptimizations;
  bool split_obstacle_map = true;
  bool road_border_broadphase = true;
  bool obstacle_mask = true;
  bool projection_range = true;
};

/** The reference kernels: every fast path off. */
FastPaths referencePaths()
{
  FastPaths paths;
  paths.vendor = 0U;
  paths.split_obstacle_map = false;
  paths.road_border_broadphase = false;
  paths.obstacle_mask = false;
  paths.projection_range = false;
  return paths;
}

/** Runs `cycles` optimizer calls on a fresh interface with the given fast paths. */
std::vector<Outputs> run(const Scene & scene, const FastPaths & paths, const int cycles)
{
  mppi::kernels::setGpuOptimizations(paths.vendor);
  FirstOrderDubinsMppiInterface interface;
  interface.setSplitObstacleMapEnabled(paths.split_obstacle_map);
  interface.setRoadBorderBroadphaseEnabled(paths.road_border_broadphase);
  interface.setObstacleMaskEnabled(paths.obstacle_mask);
  interface.setProjectionRangeEnabled(paths.projection_range);
  // Startup timing can select a different rollout kernel for each fresh interface.
  // Force split rollouts on both sides and keep the default cooperative output stores.
  interface.setCooperativeDynamicsOutputStoresForBenchmark(true);
  // A car-sized vehicle: with the default small one, nearly every rollout leaves the lateral
  // boundary at this speed and the weights are computed from a handful of rollouts.
  FirstOrderDubinsMppiVehicleParams vehicle;
  vehicle.wheel_base = 2.75F;
  vehicle.ego_length = 4.5F;
  vehicle.ego_width = 1.8F;
  vehicle.ego_axle_to_box_center = 1.4F;
  interface.setVehicleParams(vehicle);
  FirstOrderDubinsMppiCostParams costs;
  costs.max_iter = 3;
  interface.setCostParams(costs);
  std::vector<Outputs> out;
  for (int cycle = 0; cycle < cycles; ++cycle) {
    const auto result = interface.optimizeTrajectory(
      scene.trajectory, makeOdometry(), std::nullopt, std::nullopt, scene.objects, scene.borders,
      {}, {});
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    Outputs o;
    std::vector<float> accel, steer;
    EXPECT_TRUE(interface.copyLastOptimizedControl(accel, steer));
    EXPECT_FALSE(accel.empty());
    o.values.insert(o.values.end(), accel.begin(), accel.end());
    o.values.insert(o.values.end(), steer.begin(), steer.end());
    for (const auto & p : result.trajectory.points) {
      for (const double v :
           {p.pose.position.x, p.pose.position.y, p.pose.orientation.z, p.pose.orientation.w,
            static_cast<double>(p.longitudinal_velocity_mps),
            static_cast<double>(p.acceleration_mps2),
            static_cast<double>(p.front_wheel_angle_rad)}) {
        o.values.push_back(v);
      }
    }
    o.values.push_back(result.debug.baseline_cost);
    o.values.push_back(result.debug.max_rollout_cost);
    o.counts.push_back(result.debug.eligible_rollout_count);
    for (const auto & d : result.debug.rollout_iteration_diagnostics) {
      o.values.push_back(d.weight_sum);
      o.values.push_back(d.effective_sample_size);
      for (const auto n :
           {d.eligible_count, d.nonfinite_count, d.unsafe_count, d.lateral_violation_count,
            d.obstacle_violation_count, d.road_border_violation_count}) {
        o.counts.push_back(n);
      }
    }
    out.push_back(std::move(o));
  }
  mppi::kernels::setGpuOptimizations(mppi::kernels::kAllGpuOptimizations);
  return out;
}

class GpuFastPaths : public ::testing::Test
{
protected:
  void SetUp() override
  {
    int device_count = 0;
    const cudaError_t error = cudaGetDeviceCount(&device_count);
    if (error == cudaErrorNoDevice || (error == cudaSuccess && device_count == 0)) {
      GTEST_SKIP() << "A CUDA device is required";
    }
    ASSERT_EQ(error, cudaSuccess) << cudaGetErrorString(error);
  }
};

/** How far a run may be from the reference. Zero: bitwise identical. */
struct Tolerance
{
  double relative = 0.0;   // of max(1, |reference|), per value
  std::int64_t count = 0;  // rollouts, per population count
};

/** kWideMinMaxWeight adds the weights in another order, so its results differ by rounding; a
 * rollout at a safety margin may then change sides. Every other path is bitwise identical. */
Tolerance toleranceOf(const FastPaths & paths)
{
  return (paths.vendor & mppi::kernels::kWideMinMaxWeight) != 0U ? Tolerance{kRelTol, kCountTol}
                                                                 : Tolerance{};
}

void expectEqual(
  const std::vector<Outputs> & reference, const std::vector<Outputs> & fast,
  const Tolerance & tolerance)
{
  ASSERT_EQ(reference.size(), fast.size());
  for (std::size_t c = 0; c < reference.size(); ++c) {
    SCOPED_TRACE("cycle " + std::to_string(c));
    ASSERT_EQ(reference[c].values.size(), fast[c].values.size());
    ASSERT_EQ(reference[c].counts.size(), fast[c].counts.size());
    for (std::size_t i = 0; i < reference[c].values.size(); ++i) {
      const double a = reference[c].values[i];
      const double b = fast[c].values[i];
      if (tolerance.relative == 0.0) {
        EXPECT_EQ(bits(a), bits(b)) << "value " << i;
      } else {
        EXPECT_NEAR(a, b, tolerance.relative * std::max(1.0, std::abs(a))) << "value " << i;
      }
    }
    for (std::size_t i = 0; i < reference[c].counts.size(); ++i) {
      EXPECT_LE(std::abs(reference[c].counts[i] - fast[c].counts[i]), tolerance.count)
        << "count " << i;
    }
  }
}

TEST_F(GpuFastPaths, DefaultPathsMatchReferenceKernels)
{
  constexpr int kCycles = 3;
  for (const auto & scene : scenes()) {
    SCOPED_TRACE(scene.name);
    expectEqual(
      run(scene, referencePaths(), kCycles), run(scene, FastPaths{}, kCycles),
      toleranceOf(FastPaths{}));
  }
}

/** The reference kernels with one model-side fast path on. */
FastPaths only(bool FastPaths::* path)
{
  FastPaths paths = referencePaths();
  paths.*path = true;
  return paths;
}

/** The reference kernels with the given vendor fast paths on. */
FastPaths vendorOnly(const unsigned mask)
{
  FastPaths paths = referencePaths();
  paths.vendor = mask;
  return paths;
}

TEST_F(GpuFastPaths, EachPathAloneMatchesReferenceKernels)
{
  // One fast path at a time (with the paths it needs).
  namespace opt = mppi::kernels;
  constexpr int kCycles = 2;
  const std::vector<std::pair<const char *, FastPaths>> paths{
    {"register dynamics", vendorOnly(opt::kRegisterDynamics)},
    {"coalesced noise", vendorOnly(opt::kCoalescedNoise)},
    {"flat cost", vendorOnly(opt::kFlatCost)},
    {"fused noise and controls", vendorOnly(opt::kFusedNoiseControls)},
    {"wide min/max weight", vendorOnly(opt::kWideMinMaxWeight)},
    {"dense terminal cost", vendorOnly(opt::kFlatCost | opt::kDenseTerminalCost)},
    {"split obstacle map", only(&FastPaths::split_obstacle_map)},
    {"road-border broad phase", only(&FastPaths::road_border_broadphase)},
    {"obstacle masks", only(&FastPaths::obstacle_mask)},
    {"projection ranges", only(&FastPaths::projection_range)},
  };
  for (const auto & scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const auto reference = run(scene, referencePaths(), kCycles);
    for (const auto & [name, fast] : paths) {
      SCOPED_TRACE(name);
      expectEqual(reference, run(scene, fast, kCycles), toleranceOf(fast));
    }
  }
}

}  // namespace
}  // namespace autoware::mppi_optimizer
