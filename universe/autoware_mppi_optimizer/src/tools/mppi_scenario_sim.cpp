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

#include "scenario/metrics.hpp"
#include "scenario/parameters.hpp"
#include "scenario/plant.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace autoware::mppi_optimizer::scenario
{
namespace fs = std::filesystem;

struct Options
{
  bool frame = false;
  std::string scenario, info, simulator;
  fs::path output{"mppi_results"};
  std::string params = ament_index_cpp::get_package_share_directory("autoware_mppi_optimizer") +
                       "/config/mppi_optimizer.param.yaml";
  Options(int argc, char ** argv)
  {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--frame") {
        frame = true;
        continue;
      }
      if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + arg);
      const std::string value = argv[++i];
      if (arg == "--scenario")
        scenario = value;
      else if (arg == "--out-dir")
        output = value;
      else if (arg == "--params-yaml")
        params = value;
      else if (arg == "--simulator-yaml")
        simulator = value;
      else if (arg == "--vehicle-info-yaml")
        info = value;
      else
        throw std::invalid_argument("Unknown argument " + arg);
    }
    if (scenario.empty()) throw std::invalid_argument("Supply --scenario FILE");
  }
};

std::ofstream file(const fs::path & path)
{
  std::ofstream stream;
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream.open(path);
  stream << std::setprecision(15);
  return stream;
}

int run(const Options & args)
{
  const auto root = YAML::LoadFile(args.scenario);
  const Scene scene(root);
  const Path path(scene.geometry);
  auto p = loadParameters(args.params, args.info, args.simulator, root["optimizer"]);
  // Keep the standalone run self-contained even if the plugin enables its CSV logger.
  p.runtime.enable_debug_trajectory_log = false;
  FirstOrderDubinsMppiInterface solver;
  solver.setVehicleParams(p.vehicle);
  solver.setCostParams(p.cost);
  solver.setRuntimeOptions(p.runtime);
  fs::create_directories(args.output);
  auto geometry = file(args.output / "geometry.csv");
  geometry << "type,x,y,yaw,v,length,width,x1,y1\n";
  for (const auto & b : scene.borders)
    geometry << "border," << b.x0 << ',' << b.y0 << ",,,,," << b.x1 << ',' << b.y1 << '\n';
  for (const auto & o : scene.obstacles)
    geometry << "object," << o.initial.x << ',' << o.initial.y << ',' << o.initial.yaw << ','
             << o.speed << ',' << o.length << ',' << o.width << ",,\n";
  for (const auto & p : scene.vegetation)
    geometry << "vegetation," << p.x << ',' << p.y << ",,,,,,\n";
  auto tracks = file(args.output / "objects.csv");
  tracks << "tick,id,x,y,yaw,length,width\n";
  auto horizons = file(args.output / "horizons.csv");
  horizons << "tick,step,ref_x,ref_y,ref_v,x,y,v,status\n";
  auto cycles = file(args.output / "cycles.csv");
  cycles << "tick,t,x,y,yaw,v,accel,steer,status,reason,eligible,unsafe_fraction,ess,lambda,seed,"
            "reset,ms\n";
  auto plant = file(args.output / "plant.csv");
  plant << "t,x,y,yaw,v,accel,steer,accel_cmd,steer_cmd,lateral_error,heading_error,progress\n";
  State ego = scene.initial;
  Plant model(root["plant"], p.vehicle, ego);
  const auto start = path.project(ego.pose.x, ego.pose.y).s;
  Metrics metrics;
  auto actual_vehicle = p.vehicle;
  actual_vehicle.wheel_base = model.wheelBase();
  int last_tick = 0;
  auto record = [&](int k, FirstOrderDubinsMppiControl cmd) {
    last_tick = k;
    const auto position = path.project(ego.pose.x, ego.pose.y);
    const double yaw_error = std::remainder(ego.pose.yaw - path.at(position.s).yaw, 2 * M_PI);
    double target = scene.geometry.type == "stop"
                      ? scene.speed * std::sqrt(std::max(0.0, 1 - position.s / path.length()))
                      : scene.speed;
    if (scene.limits.max_velocity)
      target = std::min<double>(target, *scene.limits.max_velocity);
    metrics.observe(
      scene, actual_vehicle, ego, k * dt, position.lateral, yaw_error, position.s - start, target);
    plant << k * dt << ',' << ego.pose.x << ',' << ego.pose.y << ',' << ego.pose.yaw << ','
          << ego.speed << ',' << ego.accel << ',' << ego.steer << ',' << cmd.accel_cmd << ','
          << cmd.steer_cmd << ',' << position.lateral << ',' << yaw_error << ','
          << position.s - start << '\n';
  };
  record(0, {});
  const double seconds = number(root, "duration_s", dt);
  if (seconds < dt || seconds > 3600 || std::abs(seconds / dt - std::round(seconds / dt)) > 1e-6)
    throw std::invalid_argument("duration_s must be a positive multiple of 0.1 up to 3600");
  const int steps = args.frame ? 1 : static_cast<int>(std::lround(seconds / dt));
  std::string status, reason;
  for (int tick = 0; tick < steps; ++tick) {
    auto ref = scene.reference(path, ego.pose, tick);
    ref.header.stamp = rclcpp::Time(1000000000LL + tick * 100000000LL);
    Odometry odom;
    odom.header = ref.header;
    odom.pose.pose = message(ego.pose);
    odom.twist.twist.linear.x = ego.speed;
    geometry_msgs::msg::AccelWithCovarianceStamped accel;
    accel.accel.accel.linear.x = ego.accel;
    autoware_vehicle_msgs::msg::SteeringReport steer;
    steer.steering_tire_angle = ego.steer;
    auto objects = scene.objects(tick * dt);
    objects.header = ref.header;
    const auto result = solver.optimizeTrajectory(
      ref, odom, accel, steer, objects, scene.borders, {}, scene.limits, {}, false, std::nullopt,
      {}, false, {}, scene.vegetation, scene.predictions(objects, tick * dt));
    const auto & d = result.debug;
    metrics.times.push_back(d.timing.total_ms);
    reason = to_string(d.validation.reasons);
    status = d.was_rejected                      ? "rejected"
             : result.optimized_point_count == 0 ? "skipped"
             : !d.validation.isValid()           ? "invalid"
                                                 : "accepted";
    metrics.reference.horizon(scene, p.vehicle, ref, tick * dt);
    if (status == "accepted") {
      metrics.optimized.horizon(scene, p.vehicle, result.trajectory, tick * dt);
      metrics.forecast.horizon(scene, p.vehicle, result.trajectory, tick * dt, true);
    }
    for (size_t i = 0; i < ref.points.size(); ++i) {
      const auto & a = ref.points[i];
      const auto & b = result.trajectory.points.at(i);
      horizons << tick << ',' << i + 1 << ',' << a.pose.position.x << ',' << a.pose.position.y
               << ',' << a.longitudinal_velocity_mps << ',' << b.pose.position.x << ','
               << b.pose.position.y << ',' << b.longitudinal_velocity_mps << ',' << status << '\n';
    }
    const auto & ess = d.iteration_effective_sample_sizes;
    metrics.attempt(status == "rejected");
    metrics.min_eligible = std::min(metrics.min_eligible, d.eligible_rollout_count);
    if (!ess.empty()) metrics.min_ess = std::min(metrics.min_ess, static_cast<double>(ess.back()));
    cycles << tick << ',' << tick * dt << ',' << ego.pose.x << ',' << ego.pose.y << ','
           << ego.pose.yaw << ',' << ego.speed << ',' << ego.accel << ',' << ego.steer << ','
           << status << ',' << to_string(d.validation.reasons) << ',' << d.eligible_rollout_count
           << ',' << d.unsafe_rollout_fraction << ',' << (ess.empty() ? 0 : ess.back()) << ','
           << d.lambda_used << ',' << to_string(d.nominal_seed_source) << ','
           << to_string(d.nominal_reset_reason) << ',' << d.timing.total_ms << '\n';
    if (status == "accepted" && !d.applied_plant.valid)
      throw std::runtime_error("Missing plant snapshot");
    // An initially parked vehicle can remain held while traffic clears.
    // After any accepted command, a rejection must terminate the run.
    if (
      scene.hold_stopped && !args.frame && status == "rejected" &&
      metrics.held_steps == static_cast<size_t>(tick)) {
      ++metrics.held_steps;
      record(tick + 1, {});
      continue;
    }
    if (status != "accepted") {
      std::cerr << "Stopped at tick " << tick << ": " << status << " ("
                << to_string(d.validation.reasons) << ")\n";
      break;
    }
    const auto & next = d.applied_plant;
    ego = model.advance(ego, next);
    record(tick + 1, next.applied_control);
  }
  for (int k = 0; k <= last_tick + detail::kMppiHorizon; ++k) {
    for (const auto & o : scene.obstacles) {
      const auto pose = o.at(k * dt);
      tracks << k << ',' << o.id << ',' << pose.x << ',' << pose.y << ',' << pose.yaw << ','
             << o.length << ',' << o.width << '\n';
    }
  }
  horizons.close();
  cycles.close();
  plant.close();
  geometry.close();
  tracks.close();
  auto report = metrics.report(
    args.frame ? YAML::Node(YAML::NodeType::Undefined) : root["evaluation"], status, reason);
  report["vegetation_points"] = scene.vegetation.size();
  report["iterations"] = p.cost.max_iter;
  const auto performance = solver.performanceReport();
  report["seed"] = performance.seed;
  report["vehicle_length_m"] = p.vehicle.ego_length;
  report["vehicle_width_m"] = p.vehicle.ego_width;
  report["axle_offset_m"] = p.vehicle.ego_axle_to_box_center;
  if (performance.rollouts > 0)
    report["min_eligible_fraction"] =
      static_cast<double>(metrics.min_eligible) / performance.rollouts;
  auto summary = file(args.output / "summary.yaml");
  summary << report << '\n';
  summary.close();
  std::cout << report << "\n";
  return report["passed"].as<bool>() ? 0 : 1;
}
}  // namespace autoware::mppi_optimizer::scenario

int main(int argc, char ** argv)
{
  using namespace autoware::mppi_optimizer::scenario;
  if (argc == 1 || std::string(argv[1]) == "--help") {
    std::cout << "mppi_scenario_sim --scenario FILE [--frame] [--out-dir DIR] [--params-yaml FILE] "
                 "[--vehicle-info-yaml FILE --simulator-yaml FILE]\n";
    return argc == 1 ? 2 : 0;
  }
  int devices = 0;
  const auto error = cudaGetDeviceCount(&devices);
  if (error == cudaErrorNoDevice || (error == cudaSuccess && devices == 0)) {
    std::cerr << "Scenario requires a CUDA device\n";
    return 77;
  }
  if (error != cudaSuccess) {
    std::cerr << cudaGetErrorString(error) << "\n";
    return 2;
  }
  rclcpp::init(0, nullptr);
  int code = 2;
  try {
    code = run(Options(argc, argv));
  } catch (const std::exception & e) {
    std::cerr << "Scenario error: " << e.what() << '\n';
  }
  rclcpp::shutdown();
  return code;
}
