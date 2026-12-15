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

#ifndef SCENARIO__SCENE_HPP_
#define SCENARIO__SCENE_HPP_

#include "reference.hpp"

#include <autoware_perception_msgs/msg/object_classification.hpp>

#include <yaml-cpp/yaml.h>

#include <initializer_list>
#include <optional>
#include <random>

namespace autoware::mppi_optimizer::scenario
{
inline void keys(const YAML::Node & node, std::initializer_list<std::string> allowed)
{
  if (!node) return;
  if (!node.IsMap()) throw std::invalid_argument("Expected a YAML mapping");
  for (const auto & entry : node) {
    const auto key = entry.first.as<std::string>();
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      throw std::invalid_argument("Unknown scenario key " + key);
    }
  }
}

inline double number(const YAML::Node & node, const std::string & key, double fallback)
{
  const double value = node && node[key] ? node[key].as<double>() : fallback;
  if (!std::isfinite(value)) throw std::invalid_argument("Nonfinite or missing " + key);
  return value;
}

struct State
{
  Pose pose;
  double speed{}, accel{}, steer{};
};

struct Object
{
  Pose initial;
  double length, width, speed;
  std::string id;
  struct Knot
  {
    double time, speed, lateral;
  };
  std::vector<Knot> knots;
  std::string prediction;

  explicit Object(const YAML::Node & item, size_t index)
  : initial{number(item, "x", NAN), number(item, "y", NAN), number(item, "yaw_deg", 0) * M_PI / 180},
    length(number(item, "length_m", 4.5)),
    width(number(item, "width_m", 1.8)),
    speed(number(item, "velocity_mps", 0)),
    id(item["id"].as<std::string>("object_" + std::to_string(index))),
    prediction(item["prediction"].as<std::string>("constant_velocity"))
  {
    keys(
      item,
      {"id", "x", "y", "yaw_deg", "length_m", "width_m", "velocity_mps", "motion", "prediction"});
    if (length <= 0 || width <= 0) throw std::invalid_argument("Invalid obstacle size");
    if (prediction != "scripted" && prediction != "constant_velocity" && prediction != "frozen")
      throw std::invalid_argument("Unknown prediction model " + prediction);
    const auto motion = item["motion"];
    if (!motion) return;
    keys(motion, {"type", "states"});
    if (
      motion["type"].as<std::string>() != "piecewise" || !motion["states"].IsSequence() ||
      motion["states"].size() < 2 || item["velocity_mps"])
      throw std::invalid_argument("Specify at least two piecewise states instead of velocity_mps");
    for (const auto & k : motion["states"]) {
      keys(k, {"time_s", "velocity_mps", "lateral_m"});
      const Knot knot{
        number(k, "time_s", NAN), number(k, "velocity_mps", NAN),
        number(k, "lateral_m", knots.empty() ? 0 : knots.back().lateral)};
      if (
        (knots.empty() && (knot.time != 0 || knot.lateral != 0)) ||
        (!knots.empty() && knot.time <= knots.back().time) || knot.speed < 0)
        throw std::invalid_argument(
          "Motion starts at zero time and offset and needs increasing times and nonnegative "
          "speeds");
      if (
        !knots.empty() && knot.lateral != knots.back().lateral &&
        (knot.speed == 0 || knots.back().speed == 0))
        throw std::invalid_argument("Changing lateral_m requires positive velocity at both knots");
      knots.push_back(knot);
    }
    speed = knots.front().speed;
  }

  // Integrate piecewise linear longitudinal speed exactly in the initial frame.
  // Cubic lateral transitions have zero lateral velocity at the knots.
  State state(double t) const
  {
    double x = 0, y = 0, vx = speed, vy = 0, start = 0;
    for (size_t i = 1; i < knots.size() && t > start; ++i) {
      const auto & a = knots[i - 1];
      const auto & b = knots[i];
      const double interval = b.time - a.time;
      const double delta = std::min(t, b.time) - start;
      const double u = delta / interval;
      vx = a.speed + u * (b.speed - a.speed);
      x += (a.speed + vx) * delta / 2;
      y = a.lateral + (b.lateral - a.lateral) * u * u * (3 - 2 * u);
      vy = (b.lateral - a.lateral) * 6 * u * (1 - u) / interval;
      start += delta;
    }
    x += vx * (t - start);
    const double c = std::cos(initial.yaw), s = std::sin(initial.yaw);
    const double angle = knots.empty() ? 0 : std::atan2(vy, vx);
    return {
      {initial.x + c * x - s * y, initial.y + s * x + c * y, initial.yaw + angle},
      knots.empty() ? speed : std::hypot(vx, vy)};
  }

  Pose at(double time) const { return state(time).pose; }

  Pose forecast(double now, double ahead) const
  {
    if (prediction == "scripted") return at(now + ahead);
    auto current = state(now);
    const double d = prediction == "frozen" ? 0 : current.speed * ahead;
    current.pose.x += d * std::cos(current.pose.yaw);
    current.pose.y += d * std::sin(current.pose.yaw);
    return current.pose;
  }
};

inline geometry_msgs::msg::Pose message(const Pose & p)
{
  geometry_msgs::msg::Pose out;
  out.position.x = p.x;
  out.position.y = p.y;
  out.position.z = p.z;
  out.orientation.z = std::sin(p.yaw / 2);
  out.orientation.w = std::cos(p.yaw / 2);
  return out;
}

struct Perturbation
{
  unsigned seed = 1;
  int jump_tick = -1, count = detail::kMppiHorizon;
  double lateral = 0, yaw = 0, velocity = 0, jitter = 0, jump = 0;

  explicit Perturbation(const YAML::Node & node)
  {
    if (!node) return;
    keys(
      node, {"seed", "lateral_m", "yaw_deg", "velocity_mps", "frame_jitter_m", "jump_tick",
             "jump_m", "points"});
    seed = node["seed"].as<unsigned>(1);
    jump_tick = node["jump_tick"].as<int>(-1);
    count = node["points"].as<int>(detail::kMppiHorizon);
    lateral = number(node, "lateral_m", 0);
    yaw = number(node, "yaw_deg", 0) * M_PI / 180;
    velocity = number(node, "velocity_mps", 0);
    jitter = number(node, "frame_jitter_m", 0);
    jump = number(node, "jump_m", 0);
    if (std::min({lateral, yaw, velocity, jitter}) < 0 || (jump != 0 && jump_tick < 0))
      throw std::invalid_argument("Noise amplitudes must be nonnegative and jumps need jump_tick");
  }

  void apply(Trajectory & ref, int tick) const
  {
    std::seed_seq seeds{seed, static_cast<unsigned>(tick)};
    std::mt19937 engine(seeds);
    auto noise = [&]() { return 2.0 * engine() / engine.max() - 1; };
    const double shift = jitter * noise() + (jump_tick >= 0 && tick >= jump_tick ? jump : 0);
    for (auto & pt : ref.points) {
      auto & q = pt.pose.orientation;
      const double heading = 2 * std::atan2(q.z, q.w);
      const double offset = shift + lateral * noise();
      pt.pose.position.x -= std::sin(heading) * offset;
      pt.pose.position.y += std::cos(heading) * offset;
      const double angle = heading + yaw * noise();
      q.z = std::sin(angle / 2);
      q.w = std::cos(angle / 2);
      pt.longitudinal_velocity_mps =
        std::max(0.0, pt.longitudinal_velocity_mps + velocity * noise());
    }
  }
};

struct Scene
{
  Geometry geometry;
  Perturbation perturbation;
  double speed;
  State initial;
  std::vector<Object> obstacles;
  std::vector<VegetationPoint> vegetation;
  std::string pass_target;
  bool hold_stopped = false;
  std::optional<Path> bypass;
  int begin_tick = 0, end_tick = std::numeric_limits<int>::max();
  std::vector<Segment> borders;
  FirstOrderDubinsMppiKinematicLimits limits;

  explicit Scene(const YAML::Node & root) : perturbation(root["perturbation"])
  {
    keys(
      root, {"reference", "ego", "road", "obstacles", "vegetation", "optimizer", "duration_s",
             "evaluation", "perturbation", "plant", "velocity_limit_mps", "pass_target", "maneuver",
             "hold_stopped_on_rejection"});
    const auto ref = root["reference"];
    keys(
      ref, {"type", "length_m", "radius_m", "amplitude_m", "wavelength_m", "transition_m",
            "velocity_mps", "x", "y", "yaw_deg", "map", "lanelet_ids"});
    if (!ref) throw std::invalid_argument("Missing reference");
    geometry.type = ref["type"].as<std::string>();
    geometry.length = number(ref, "length_m", 150);
    geometry.radius = number(ref, "radius_m", 40);
    geometry.amplitude = number(ref, "amplitude_m", 2);
    geometry.wavelength = number(ref, "wavelength_m", 50);
    geometry.transition = number(ref, "transition_m", 35);
    geometry.origin = {
      number(ref, "x", 0), number(ref, "y", 0), number(ref, "yaw_deg", 0) * M_PI / 180};
    if (geometry.type == "lanelet") {
      geometry.center =
        centerline(ref["map"].as<std::string>(), ref["lanelet_ids"].as<std::vector<int64_t>>());
      const Path path(geometry);
      geometry.origin = path.at(0);
      geometry.length = path.length();
    }
    if (const auto maneuver = root["maneuver"]) {
      keys(maneuver, {"offset_m", "center_m", "begin_tick", "end_tick"});
      auto alternate = geometry;
      alternate.type = "bypass";
      alternate.amplitude = number(maneuver, "offset_m", NAN);
      alternate.transition = number(maneuver, "center_m", NAN);
      begin_tick = maneuver["begin_tick"].as<int>(0);
      end_tick = maneuver["end_tick"].as<int>(end_tick);
      if (
        geometry.type != "straight" || begin_tick < 0 || end_tick <= begin_tick ||
        2 * alternate.transition > geometry.length)
        throw std::invalid_argument(
          "Expected a bypass within a straight reference and valid ticks");
      bypass.emplace(alternate);
    }
    speed = number(ref, "velocity_mps", 5);
    if (speed <= 0) throw std::invalid_argument("Reference speed must be positive");
    const auto ego = root["ego"];
    keys(ego, {"x", "y", "yaw_deg", "velocity_mps", "acceleration_mps2", "steering_rad"});
    initial = {
      {number(ego, "x", geometry.origin.x), number(ego, "y", geometry.origin.y),
       number(ego, "yaw_deg", geometry.origin.yaw * 180 / M_PI) * M_PI / 180},
      number(ego, "velocity_mps", speed),
      number(ego, "acceleration_mps2", 0),
      number(ego, "steering_rad", 0)};
    initial.pose.z = geometry.origin.z;
    hold_stopped = root["hold_stopped_on_rejection"].as<bool>(false);
    if (hold_stopped && (initial.speed != 0 || initial.accel != 0 || initial.steer != 0))
      throw std::invalid_argument(
        "Holding on rejection requires a stationary start with zero steering");
    if (root["velocity_limit_mps"]) {
      limits.max_velocity = number(root, "velocity_limit_mps", 0);
      if (*limits.max_velocity < 0) throw std::invalid_argument("Negative velocity limit");
    }
    const auto road = root["road"];
    keys(road, {"left_border_m", "right_border_m", "segments"});
    if (road) {
      for (const auto & key : {"left_border_m", "right_border_m"}) {
        if (!road[key]) continue;
        const double y = number(road, key, 0);
        borders.push_back({geometry.origin.x - 10, y, geometry.origin.x + geometry.length + 10, y});
      }
      if (road["segments"] && !road["segments"].IsSequence())
        throw std::invalid_argument("Expected road segments");
      for (const auto & item : road["segments"]) {
        const auto v = item.as<std::vector<double>>();
        if (
          v.size() != 4 ||
          !std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }) ||
          (v[0] == v[2] && v[1] == v[3]))
          throw std::invalid_argument("Invalid border segment");
        borders.push_back({v[0], v[1], v[2], v[3]});
      }
    }
    if (root["vegetation"] && !root["vegetation"].IsSequence())
      throw std::invalid_argument("Expected a vegetation list");
    for (const auto & item : root["vegetation"]) {
      keys(item, {"x", "y", "x1", "y1", "count"});
      const double x = number(item, "x", NAN), y = number(item, "y", NAN);
      const bool line = item["x1"] || item["y1"] || item["count"];
      const double x1 = number(item, "x1", line ? NAN : x);
      const double y1 = number(item, "y1", line ? NAN : y);
      const int count = item["count"].as<int>(line ? 0 : 1);
      if (count < (line ? 2 : 1) || (line && x == x1 && y == y1))
        throw std::invalid_argument("Vegetation lines need distinct endpoints and count >= 2");
      for (int i = 0; i < count; ++i) {
        const double t = line ? static_cast<double>(i) / (count - 1) : 0;
        vegetation.push_back({(1 - t) * x + t * x1, (1 - t) * y + t * y1});
      }
    }
    if (root["obstacles"] && !root["obstacles"].IsSequence())
      throw std::invalid_argument("Expected an obstacle list");
    for (const auto & item : root["obstacles"]) {
      Object o(item, obstacles.size());
      if (
        o.id.empty() || (!vegetation.empty() && o.id == "vegetation") ||
        o.id.find_first_not_of(
          "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") !=
          std::string::npos ||
        std::any_of(
          obstacles.begin(), obstacles.end(), [&](const auto & other) { return other.id == o.id; }))
        throw std::invalid_argument("Invalid or duplicate object id " + o.id);
      obstacles.push_back(o);
    }
    if (root["pass_target"]) {
      pass_target = root["pass_target"].as<std::string>();
      if (std::none_of(obstacles.begin(), obstacles.end(), [&](const Object & o) {
            return o.id == pass_target && o.speed == 0 && o.knots.empty();
          }))
        throw std::invalid_argument("pass_target must name a stationary obstacle");
    }
  }

  Trajectory reference(const Path & path, const Pose & ego, int tick) const
  {
    // Keep the scoring path fixed when a planner changes its intended maneuver.
    const bool active = bypass && tick >= begin_tick && tick < end_tick;
    const auto & reference_path = active ? *bypass : path;
    const auto s = reference_path.project(ego.x, ego.y).s;
    auto ref = reference_path.horizon(s, speed, geometry.type == "stop", perturbation.count);
    perturbation.apply(ref, tick);
    return ref;
  }

  PredictedObjects predictions(const TrackedObjects & tracked, double time) const
  {
    PredictedObjects msg;
    msg.header = tracked.header;
    for (size_t i = 0; i < obstacles.size(); ++i) {
      const auto & o = obstacles[i];
      // Preserve the solver's tracked-object fallback as the default.
      if (o.prediction == "constant_velocity") continue;
      const auto & src = tracked.objects.at(i);
      auto & obj = msg.objects.emplace_back();
      obj.object_id = src.object_id;
      obj.shape = src.shape;
      obj.classification = src.classification;
      obj.existence_probability = src.existence_probability;
      obj.kinematics.initial_pose_with_covariance = src.kinematics.pose_with_covariance;
      obj.kinematics.initial_twist_with_covariance = src.kinematics.twist_with_covariance;
      auto & path = obj.kinematics.predicted_paths.emplace_back();
      path.time_step = duration(1);
      path.confidence = 1;
      for (int step = 0; step <= detail::kMppiHorizon; ++step)
        path.path.push_back(message(o.forecast(time, step * dt)));
    }
    return msg;
  }

  TrackedObjects objects(double time) const
  {
    TrackedObjects msg;
    msg.header.frame_id = "map";
    for (const auto & o : obstacles) {
      auto & obj = msg.objects.emplace_back();
      obj.object_id.uuid[0] = static_cast<uint8_t>(msg.objects.size());
      obj.existence_probability = 1;
      auto & cls = obj.classification.emplace_back();
      cls.label = autoware_perception_msgs::msg::ObjectClassification::CAR;
      cls.probability = 1;
      const auto current = o.state(time);
      obj.kinematics.pose_with_covariance.pose = message(current.pose);
      obj.kinematics.twist_with_covariance.twist.linear.x = current.speed;
      obj.shape.type = autoware_perception_msgs::msg::Shape::BOUNDING_BOX;
      obj.shape.dimensions.x = o.length;
      obj.shape.dimensions.y = o.width;
      obj.shape.dimensions.z = 1.5;
    }
    return msg;
  }
};
}  // namespace autoware::mppi_optimizer::scenario
#endif  // SCENARIO__SCENE_HPP_
