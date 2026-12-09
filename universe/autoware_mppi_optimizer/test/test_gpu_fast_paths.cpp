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
// obstacle map, road-border broad phase, and projection candidate ranges) against the reference
// kernels they replace. The
// reference is the original code path, selected with mppi::kernels::setGpuOptimizations(0) and the
// interface's set*Enabled(false) switches; the fast configuration is the default (every path on).
// Both run the same scenes with the same sampler seed, and every optimizer output must be bitwise
// identical: optimized controls, output trajectory, baseline cost and the per-iteration rollout
// population diagnostics (weight sum, effective sample size, violation counts).

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"

#include <mppi/core/gpu_optimizations.cuh>

#include <autoware_perception_msgs/msg/shape.hpp>
#include <autoware_perception_msgs/msg/tracked_objects.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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
    {"curve_obstacles_corridor", makeTrajectory(0.02), makeParkedObstacles(12, 2.0),
     makeCorridor(3.5, 32)});
  auto moving = makeParkedObstacles(8, 3.0);
  for (auto & object : moving.objects) {
    object.kinematics.twist_with_covariance.twist.linear.x = 1.0;
  }
  s.push_back({"moving_obstacles", makeTrajectory(0.0), moving, makeCorridor(3.5, 16)});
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

/** Everything the optimizer returns that depends on the rollouts, as exact bit patterns. */
struct Outputs
{
  std::vector<float> accel;
  std::vector<float> steer;
  std::vector<std::uint64_t> trajectory;
  std::vector<std::uint64_t> diagnostics;
};

/** The fast paths of one run; the defaults are the optimizer's defaults (every path on). */
struct FastPaths
{
  unsigned vendor = mppi::kernels::kAllGpuOptimizations;
  bool force_split = true;
  bool split_obstacle_map = true;
  bool road_border_broadphase = true;
  bool projection_range = true;
};

/** The reference kernels: every fast path off. */
FastPaths referencePaths()
{
  FastPaths paths;
  paths.vendor = 0U;
  paths.split_obstacle_map = false;
  paths.road_border_broadphase = false;
  paths.projection_range = false;
  return paths;
}

/** Runs `cycles` optimizer calls on a fresh interface with the given fast paths. */
std::vector<Outputs> run(const Scene & scene, const FastPaths & paths, const int cycles)
{
  const mppi::kernels::ScopedGpuOptimizations mask(paths.vendor);
  FirstOrderDubinsMppiInterface interface;
  if (paths.force_split) interface.forceSplitRolloutsForBenchmark();
  interface.setPerformanceInstrumentationEnabled(
    (paths.vendor & mppi::kernels::kTimePipeline) != 0);
  interface.setSplitObstacleMapEnabled(paths.split_obstacle_map);
  interface.setRoadBorderBroadphaseEnabled(paths.road_border_broadphase);
  interface.setProjectionRangeEnabled(paths.projection_range);
  FirstOrderDubinsMppiVehicleParams vehicle;
  interface.setVehicleParams(vehicle);
  FirstOrderDubinsMppiCostParams costs;
  costs.max_iter = 3;
  interface.setCostParams(costs);
  std::vector<Outputs> out;
  for (int cycle = 0; cycle < cycles; ++cycle) {
    auto objects = scene.objects;
    if (scene.name == "moving_obstacles" && cycle > 0) {
      // Exercise varying-to-invariant poses, yaw invalidation, and count changes on one interface.
      objects.objects.pop_back();
      for (auto & object : objects.objects) {
        object.kinematics.twist_with_covariance.twist.linear.x = cycle == 1 ? 0.0 : 2.0;
        auto & orientation = object.kinematics.pose_with_covariance.pose.orientation;
        orientation.z = std::sin(0.125 * cycle);
        orientation.w = std::cos(0.125 * cycle);
      }
    }
    const auto result = interface.optimizeTrajectory(
      scene.trajectory, makeOdometry(), std::nullopt, std::nullopt, objects, scene.borders, {}, {});
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto dispatch = interface.performanceReport();
    if (paths.force_split) {
      EXPECT_EQ(dispatch.kernel, "split");
    }
    const unsigned rollout_bits = mppi::kernels::kRegisterDynamics | mppi::kernels::kFlatCost |
                                  mppi::kernels::kDenseTerminalCost | mppi::kernels::kTimePipeline;
    if (paths.force_split) {
      EXPECT_EQ(dispatch.effective_gpu_optimizations & rollout_bits, paths.vendor & rollout_bits)
        << "Required rollout path did not execute: " << dispatch.rollout_fallback;
    }
    if (dispatch.pipeline_chunks > 0) {
      for (const char * name : {"MPPI/rollout_dynamics_chunk", "MPPI/rollout_cost_chunk"}) {
        const auto phase = std::find_if(
          dispatch.phases.begin(), dispatch.phases.end(),
          [name](const auto & value) { return value.name == name; });
        EXPECT_NE(phase, dispatch.phases.end());
        if (phase != dispatch.phases.end()) {
          EXPECT_EQ(
            phase->gpu_calls, static_cast<std::size_t>(dispatch.pipeline_chunks * costs.max_iter));
        }
      }
    }
    EXPECT_FALSE(dispatch.projection_range_enabled);
    EXPECT_FALSE(dispatch.road_border_broadphase_enabled);

    Outputs o;
    EXPECT_TRUE(interface.copyLastOptimizedControl(o.accel, o.steer));
    for (const auto & p : result.trajectory.points) {
      for (const double v :
           {p.pose.position.x, p.pose.position.y, p.pose.orientation.z, p.pose.orientation.w}) {
        o.trajectory.push_back(bits(v));
      }
      for (const float v :
           {p.longitudinal_velocity_mps, p.acceleration_mps2, p.front_wheel_angle_rad}) {
        o.trajectory.push_back(bits(v));
      }
    }
    o.diagnostics.push_back(bits(result.debug.baseline_cost));
    o.diagnostics.push_back(bits(result.debug.max_rollout_cost));
    o.diagnostics.push_back(static_cast<std::uint64_t>(result.debug.eligible_rollout_count));
    for (const auto & d : result.debug.rollout_iteration_diagnostics) {
      o.diagnostics.push_back(bits(d.weight_sum));
      o.diagnostics.push_back(bits(d.effective_sample_size));
      for (const auto n :
           {d.eligible_count, d.nonfinite_count, d.unsafe_count, d.lateral_violation_count,
            d.obstacle_violation_count, d.road_border_violation_count}) {
        o.diagnostics.push_back(static_cast<std::uint64_t>(n));
      }
    }
    out.push_back(std::move(o));
  }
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

void expectBitwiseEqual(const std::vector<Outputs> & reference, const std::vector<Outputs> & fast)
{
  ASSERT_EQ(reference.size(), fast.size());
  for (std::size_t c = 0; c < reference.size(); ++c) {
    SCOPED_TRACE("cycle " + std::to_string(c));
    ASSERT_FALSE(reference[c].accel.empty());
    EXPECT_EQ(reference[c].accel.size(), fast[c].accel.size());
    for (std::size_t i = 0; i < reference[c].accel.size() && i < fast[c].accel.size(); ++i) {
      EXPECT_EQ(bits(reference[c].accel[i]), bits(fast[c].accel[i])) << "accel " << i;
      EXPECT_EQ(bits(reference[c].steer[i]), bits(fast[c].steer[i])) << "steer " << i;
    }
    EXPECT_EQ(reference[c].trajectory, fast[c].trajectory);
    EXPECT_EQ(reference[c].diagnostics, fast[c].diagnostics);
  }
}

TEST_F(GpuFastPaths, DefaultPathsAreBitwiseIdenticalToReferenceKernels)
{
  constexpr int kCycles = 3;
  for (const auto & scene : scenes()) {
    SCOPED_TRACE(scene.name);
    expectBitwiseEqual(run(scene, referencePaths(), kCycles), run(scene, FastPaths{}, kCycles));
  }
}

TEST_F(GpuFastPaths, AutomaticSelectionRetainsOutputParity)
{
  auto reference = referencePaths();
  reference.force_split = false;
  FastPaths fast;
  fast.force_split = false;
  const auto scene = scenes().front();
  expectBitwiseEqual(run(scene, reference, 2), run(scene, fast, 2));
}

/** The reference kernels with one model-side fast path on. */
FastPaths only(bool FastPaths::*path)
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

TEST_F(GpuFastPaths, EachPathAloneIsBitwiseIdenticalToReferenceKernels)
{
  // One fast path at a time (with the paths it needs), so that the paths the default configuration
  // bypasses (full outputs, whole-horizon flat cost) are covered too.
  namespace opt = mppi::kernels;
  constexpr int kCycles = 2;
  const std::vector<std::pair<const char *, FastPaths>> paths{
    {"register dynamics", vendorOnly(opt::kRegisterDynamics)},
    {"coalesced noise", vendorOnly(opt::kCoalescedNoise)},
    {"flat cost", vendorOnly(opt::kFlatCost)},
    {"fused noise and controls", vendorOnly(opt::kFusedNoiseControls)},
    {"staged min/max weight", vendorOnly(opt::kStagedMinMaxWeight)},
    {"time pipeline", vendorOnly(opt::kRegisterDynamics | opt::kFlatCost | opt::kTimePipeline)},
    {"dense terminal cost", vendorOnly(opt::kFlatCost | opt::kDenseTerminalCost)},
    {"split obstacle map", only(&FastPaths::split_obstacle_map)},
    {"road-border exhaustive fallback", only(&FastPaths::road_border_broadphase)},
    {"projection range fallback", only(&FastPaths::projection_range)},
  };
  for (const auto & scene : scenes()) {
    SCOPED_TRACE(scene.name);
    const auto reference = run(scene, referencePaths(), kCycles);
    for (const auto & [name, fast] : paths) {
      SCOPED_TRACE(name);
      expectBitwiseEqual(reference, run(scene, fast, kCycles));
    }
  }
}

}  // namespace
}  // namespace autoware::mppi_optimizer
