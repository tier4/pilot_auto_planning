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

#ifndef SCENARIO__METRICS_HPP_
#define SCENARIO__METRICS_HPP_

#include "scene.hpp"

#include <boost/geometry/algorithms/distance.hpp>
#include <boost/geometry/geometries/point_xy.hpp>
#include <boost/geometry/geometries/polygon.hpp>
#include <boost/geometry/geometries/segment.hpp>
#include <boost/geometry/strategies/strategies.hpp>

#include <map>
#include <numeric>

namespace autoware::mppi_optimizer::scenario
{
namespace bg = boost::geometry;
using Point = bg::model::d2::point_xy<double>;
using Box = bg::model::polygon<Point>;

inline Box footprint(const Pose & p, double length, double width, double offset = 0)
{
  Box box;
  const double c = std::cos(p.yaw), s = std::sin(p.yaw);
  auto add = [&](double x, double y) {
    box.outer().emplace_back(p.x + c * (x + offset) - s * y, p.y + s * (x + offset) + c * y);
  };
  add(length / 2, width / 2);
  add(length / 2, -width / 2);
  add(-length / 2, -width / 2);
  add(-length / 2, width / 2);
  add(length / 2, width / 2);
  return box;
}

struct Clearance
{
  double clearance = std::numeric_limits<double>::infinity();
  double border = std::numeric_limits<double>::infinity();

  std::map<std::string, double> objects;

  void include(const std::string & id, double distance)
  {
    clearance = std::min(clearance, distance);
    auto it = objects.emplace(id, distance).first;
    it->second = std::min(it->second, distance);
  }

  void update(
    const Scene & scene, const FirstOrderDubinsMppiVehicleParams & v, const Pose & pose, double t,
    double ahead = 0)
  {
    if (scene.obstacles.empty() && scene.borders.empty() && scene.vegetation.empty()) return;
    const auto car = footprint(pose, v.ego_length, v.ego_width, v.ego_axle_to_box_center);
    for (const auto & o : scene.obstacles) {
      include(
        o.id, bg::distance(
                car, footprint(ahead > 0 ? o.forecast(t, ahead) : o.at(t), o.length, o.width)));
    }
    if (!scene.vegetation.empty()) {
      // Measure physical point-to-footprint clearance independently of MPPI's inflated box.
      double nearest = std::numeric_limits<double>::infinity();
      for (const auto & p : scene.vegetation)
        nearest = std::min(nearest, bg::distance(car, Point(p.x, p.y)));
      include("vegetation", nearest);
    }
    for (const auto & b : scene.borders) {
      border =
        std::min(border, bg::distance(car, bg::model::segment<Point>({b.x0, b.y0}, {b.x1, b.y1})));
    }
  }

  void horizon(
    const Scene & scene, const FirstOrderDubinsMppiVehicleParams & v, const Trajectory & trajectory,
    double t, bool forecast = false)
  {
    for (size_t i = 0; i < trajectory.points.size(); ++i) {
      const auto & pose = trajectory.points[i].pose;
      update(
        scene, v,
        {pose.position.x, pose.position.y, 2 * std::atan2(pose.orientation.z, pose.orientation.w)},
        forecast ? t : t + (i + 1) * dt, forecast ? (i + 1) * dt : 0);
    }
  }
};

// The executed trace includes t=0. Use independent box geometry, without solver margins.
struct Metrics
{
  size_t samples = 0;
  size_t held_steps = 0, rejection_streak = 0, max_rejection_streak = 0;

  void attempt(bool rejected)
  {
    rejection_streak = rejected ? rejection_streak + 1 : 0;
    max_rejection_streak = std::max(max_rejection_streak, rejection_streak);
  }
  double lateral_sq = 0, yaw_sq = 0, velocity_sq = 0, max_error = 0, final_error = 0, progress = 0;
  double max_jerk = 0, max_steer_rate = 0, max_lateral_accel = 0, max_accel = 0, overspeed = 0;
  Clearance actual, reference, optimized, forecast;
  double max_lateral_jerk = 0, previous_lateral_accel = 0, jerk_sq = 0;
  size_t collisions = 0;
  State previous;
  double stopped_s = 0, pass_s = -1, return_s = -1;
  bool yielded = false, has_target = false;
  int steer_sign = 0, reversals = 0;
  int min_eligible = std::numeric_limits<int>::max();
  double min_ess = std::numeric_limits<double>::infinity();

  // A pass is complete when the entire ego footprint has cleared the far end
  // of the target along the road's initial heading (straight-road fixtures).
  void observePass(
    const Scene & scene, const FirstOrderDubinsMppiVehicleParams & v, const State & ego, double t,
    double lateral)
  {
    if (scene.pass_target.empty()) return;
    has_target = true;
    if (pass_s < 0) {
      if (ego.speed < 0.8 * scene.speed) yielded = true;
      const auto & target = *std::find_if(
        scene.obstacles.begin(), scene.obstacles.end(),
        [&](const auto & o) { return o.id == scene.pass_target; });
      const double a = scene.geometry.origin.yaw;
      auto extent = [a](double yaw, double length, double width) {
        return (length * std::abs(std::cos(yaw - a)) + width * std::abs(std::sin(yaw - a))) / 2;
      };
      const double separation = (ego.pose.x - target.initial.x) * std::cos(a) +
                                (ego.pose.y - target.initial.y) * std::sin(a) +
                                v.ego_axle_to_box_center * std::cos(ego.pose.yaw - a);
      if (
        separation <= extent(ego.pose.yaw, v.ego_length, v.ego_width) +
                        extent(target.initial.yaw, target.length, target.width))
        return;
      pass_s = t;
    }
    if (std::abs(lateral) > 0.3)
      return_s = -1;
    else if (return_s < 0)
      return_s = t;
  }

  std::string outcome(const std::string & status) const
  {
    if (collisions) return "collision";
    if (status != "accepted") return status;
    if (pass_s >= 0) return yielded ? "yielded_and_passed" : "passed";
    if (previous.speed <= 0.2) return "stopped";
    return has_target ? "timeout" : "completed";
  }

  std::vector<double> times;

  void observe(
    const Scene & scene, const FirstOrderDubinsMppiVehicleParams & v, const State & ego, double t,
    double lateral, double heading, double distance, double target_speed)
  {
    for (double x :
         {ego.pose.x, ego.pose.y, ego.pose.yaw, ego.speed, ego.accel, ego.steer, lateral, heading,
          distance}) {
      if (!std::isfinite(x)) throw std::runtime_error("Nonfinite simulation state");
    }
    const double lateral_accel = ego.speed * ego.speed * std::tan(ego.steer) / v.wheel_base;
    if (samples > 0) {
      max_lateral_jerk =
        std::max(max_lateral_jerk, std::abs(lateral_accel - previous_lateral_accel) / dt);
      jerk_sq += std::pow((ego.accel - previous.accel) / dt, 2);
      max_jerk = std::max(max_jerk, std::abs(ego.accel - previous.accel) / dt);
      max_steer_rate = std::max(max_steer_rate, std::abs(ego.steer - previous.steer) / dt);
    }
    if (samples && ego.speed <= 0.2) stopped_s += dt;
    if (std::abs(ego.steer) > 0.01) {
      const int sign = ego.steer > 0 ? 1 : -1;
      if (steer_sign && sign != steer_sign) ++reversals;
      steer_sign = sign;
    }
    observePass(scene, v, ego, t, lateral);
    ++samples;
    previous = ego;
    progress = distance;
    final_error = std::abs(lateral);
    max_error = std::max(max_error, final_error);
    max_accel = std::max(max_accel, std::abs(ego.accel));
    previous_lateral_accel = lateral_accel;
    max_lateral_accel = std::max(max_lateral_accel, std::abs(lateral_accel));
    lateral_sq += lateral * lateral;
    yaw_sq += heading * heading;
    velocity_sq += std::pow(ego.speed - target_speed, 2);
    if (scene.limits.max_velocity)
      overspeed = std::max(overspeed, ego.speed - *scene.limits.max_velocity);
    Clearance sample;
    sample.update(scene, v, ego.pose, t);
    if (std::min(sample.clearance, sample.border) <= 0) ++collisions;
    for (const auto & [id, d] : sample.objects) actual.include(id, d);
    actual.border = std::min(actual.border, sample.border);
  }

  YAML::Node report(const YAML::Node & eval, const std::string & status, const std::string & reason)
  {
    keys(
      eval,
      {"expected_status", "outcomes", "max_consecutive_rejections", "reason", "min_progress_m",
       "max_rms_lateral_m", "max_final_lateral_m", "max_jerk_mps3", "min_clearance_m",
       "min_border_m", "max_overspeed_mps", "require_collision_free", "max_final_speed_mps",
       "min_horizon_clearance_m", "min_horizon_border_m", "max_lateral_jerk_mps3"});
    const std::string expected =
      eval && eval["expected_status"] ? eval["expected_status"].as<std::string>() : "accepted";
    const double rms = std::sqrt(lateral_sq / samples);
    YAML::Node out;
    out["status"] = status;
    const auto result = outcome(status);
    out["outcome"] = result;
    out["stopped_s"] = stopped_s;
    out["steering_reversals"] = reversals;
    if (pass_s >= 0) out["pass_s"] = pass_s;
    if (return_s >= 0) out["return_after_pass_s"] = return_s - pass_s;
    if (std::isfinite(min_ess)) out["min_ess"] = min_ess;
    for (const auto & [id, distance] : actual.objects) {
      out["objects"][id]["executed_m"] = distance;
      if (forecast.objects.count(id)) out["objects"][id]["predicted_m"] = forecast.objects.at(id);
      if (reference.objects.count(id)) out["objects"][id]["reference_m"] = reference.objects.at(id);
      if (optimized.objects.count(id)) out["objects"][id]["horizon_m"] = optimized.objects.at(id);
    }
    out["reason"] = reason;
    out["cycles"] = times.size();
    out["executed_steps"] = samples - 1 - held_steps;
    out["held_steps"] = held_steps;
    out["max_consecutive_rejections"] = max_rejection_streak;
    const auto clearance = actual.clearance;
    const auto border = actual.border;
    out["collision_samples"] = collisions;
    out["final_speed_mps"] = previous.speed;
    out["max_lateral_jerk_mps3"] = max_lateral_jerk;
    out["rms_jerk_mps3"] = samples > 1 ? std::sqrt(jerk_sq / (samples - 1)) : 0.0;
    if (std::isfinite(reference.clearance)) out["reference_clearance_m"] = reference.clearance;
    if (std::isfinite(reference.border)) out["reference_border_m"] = reference.border;
    if (std::isfinite(optimized.clearance)) out["min_horizon_clearance_m"] = optimized.clearance;
    if (std::isfinite(optimized.border)) out["min_horizon_border_m"] = optimized.border;
    out["progress_m"] = progress;
    out["rms_lateral_m"] = rms;
    out["max_lateral_m"] = max_error;
    out["final_lateral_m"] = final_error;
    out["rms_heading_rad"] = std::sqrt(yaw_sq / samples);
    out["rms_speed_mps"] = std::sqrt(velocity_sq / samples);
    out["max_jerk_mps3"] = max_jerk;
    out["max_accel_mps2"] = max_accel;
    out["max_lateral_accel_mps2"] = max_lateral_accel;
    out["max_steer_rate_radps"] = max_steer_rate;
    out["max_overspeed_mps"] = overspeed;
    if (std::isfinite(clearance)) out["min_clearance_m"] = clearance;
    if (std::isfinite(border)) out["min_border_m"] = border;
    if (!times.empty()) {
      std::sort(times.begin(), times.end());
      out["mean_ms"] = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
      out["p99_ms"] = times.at(static_cast<size_t>(std::ceil(0.99 * times.size())) - 1);
    }
    std::vector<std::string> failures;
    if (eval && eval["outcomes"]) {
      if (eval["expected_status"])
        throw std::invalid_argument("Choose outcomes or expected_status");
      const auto allowed = eval["outcomes"].as<std::vector<std::string>>();
      if (std::find(allowed.begin(), allowed.end(), result) == allowed.end())
        failures.push_back("outcome");
    } else if (status != expected)
      failures.push_back("expected " + expected);
    if (eval && eval["reason"] && reason != eval["reason"].as<std::string>())
      failures.push_back("reason");
    auto check = [&](const std::string & key, double value, bool minimum = false) {
      if (!eval || !eval[key]) return;
      const double limit = number(eval, key, 0);
      if (!std::isfinite(value) || (minimum ? value < limit : value > limit))
        failures.push_back(key);
    };
    check("max_consecutive_rejections", max_rejection_streak);
    check("max_final_speed_mps", previous.speed);
    check("min_horizon_clearance_m", optimized.clearance, true);
    check("min_horizon_border_m", optimized.border, true);
    check("max_lateral_jerk_mps3", max_lateral_jerk);
    check("min_progress_m", progress, true);
    check("max_rms_lateral_m", rms);
    check("max_final_lateral_m", final_error);
    check("max_jerk_mps3", max_jerk);
    check("max_overspeed_mps", overspeed);
    check("min_clearance_m", clearance, true);
    check("min_border_m", border, true);
    if (
      (!eval || eval["require_collision_free"].as<bool>(true)) && std::min(clearance, border) <= 0)
      failures.push_back("collision");
    out["failures"] = failures;
    out["passed"] = failures.empty();
    return out;
  }
};
}  // namespace autoware::mppi_optimizer::scenario
#endif  // SCENARIO__METRICS_HPP_
