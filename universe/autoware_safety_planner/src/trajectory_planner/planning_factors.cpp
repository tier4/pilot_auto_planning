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

#include "planning_factors.hpp"

#include "../utils/frenet_utils.hpp"

#include <autoware_utils_uuid/uuid_helper.hpp>

#include <algorithm>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace autoware::safety_planner
{

namespace
{

//! Returns a string describing the source of the constraint.
std::string detail_of(const Source & source)
{
  if (source.plugin_name.empty()) {
    return source.detail;
  }
  if (source.detail.empty()) {
    return source.plugin_name;
  }
  return source.plugin_name + ": " + source.detail;
}

//! Object id and position of the predicted object named by the constraint. Empty when that object
//! is not in the current predictions.
SafetyFactorArray safety_factors_of(const Constraint & constraint, const PlannerContext & context)
{
  SafetyFactorArray safety_factors;
  safety_factors.is_safe = true;
  if (!context.predicted_objects) {
    return safety_factors;
  }

  for (const auto & object : context.predicted_objects->objects) {
    if (autoware_utils_uuid::to_hex_string(object.object_id) != constraint.source.target_id) {
      continue;
    }
    SafetyFactor factor;
    factor.type = SafetyFactor::OBJECT;
    factor.object_id = object.object_id;
    factor.is_safe = false;
    factor.points.push_back(object.kinematics.initial_pose_with_covariance.pose.position);
    safety_factors.is_safe = false;
    safety_factors.detail = constraint.source.detail;
    safety_factors.factors.push_back(std::move(factor));
    break;
  }
  return safety_factors;
}

//! The same bar stop_target_s / the MPPI reference stop at: the nearest one closed within the
//! horizon, at the rear-axle arc length where the footprint front touches it
const StopBarEntry * nearest_stop_bar(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const double horizon_s, const double s_ego, double & s_stop)
{
  const double front = context.vehicle_info.max_longitudinal_offset_m;
  const StopBarEntry * nearest = nullptr;
  s_stop = context.reference_path.length();
  for (const auto & bar : compiled_constraints.stop_bars) {
    if (bar.time.t1 < 0.0 || bar.time.t0 > horizon_s) {
      continue;
    }
    if (bar.raw_index >= compiled_constraints.raw_constraints.size()) {
      continue;
    }
    const double s_axle = bar.s_stop - front;
    if (s_axle < s_stop) {
      s_stop = s_axle;
      nearest = &bar;
    }
  }
  s_stop = std::max(s_stop, s_ego);
  return nearest;
}

StopFactorData stop_factor_of(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const double horizon_s, const double s_ego)
{
  const auto & path = context.reference_path;
  StopFactorData stop;
  double s_stop = path.length();

  if (
    const auto * bar = nearest_stop_bar(context, compiled_constraints, horizon_s, s_ego, s_stop)) {
    const auto & constraint = compiled_constraints.raw_constraints[bar->raw_index];
    stop.safety_factors = safety_factors_of(constraint, context);
    stop.detail = detail_of(constraint.source);
  } else {
    stop.safety_factors.is_safe = true;
  }

  stop.distance = s_stop - s_ego;
  stop.control_point_pose = path.compute(std::clamp(s_stop, 0.0, path.length())).point.pose;
  return stop;
}

//! The projected speed limit zones that name an object in the current predictions and are not
//! yet behind the ego, ascending in start distance
std::vector<SlowDownFactorData> slow_down_factors_of(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const double s_ego)
{
  std::vector<SlowDownFactorData> slow_downs;
  if (!context.predicted_objects) {
    return slow_downs;
  }
  std::unordered_set<std::string> object_ids;
  for (const auto & object : context.predicted_objects->objects) {
    object_ids.insert(autoware_utils_uuid::to_hex_string(object.object_id));
  }

  const auto & path = context.reference_path;
  for (const auto & bound : compiled_constraints.scalar_bounds) {
    if (bound.s1 <= s_ego || bound.raw_index >= compiled_constraints.raw_constraints.size()) {
      continue;
    }
    const auto & constraint = compiled_constraints.raw_constraints[bound.raw_index];
    if (
      !std::holds_alternative<SpeedLimitZone>(constraint.payload) ||
      object_ids.count(constraint.source.target_id) == 0) {
      continue;
    }

    const double s_start = std::max(bound.s0, s_ego);
    SlowDownFactorData slow_down;
    slow_down.start_distance = s_start - s_ego;
    slow_down.end_distance = bound.s1 - s_ego;
    slow_down.start_pose = path.compute(s_start).point.pose;
    slow_down.end_pose = path.compute(bound.s1).point.pose;
    slow_down.velocity_mps = bound.max;
    slow_down.safety_factors = safety_factors_of(constraint, context);
    slow_down.detail = detail_of(constraint.source);
    slow_downs.push_back(std::move(slow_down));
  }
  std::stable_sort(slow_downs.begin(), slow_downs.end(), [](const auto & a, const auto & b) {
    return a.start_distance < b.start_distance;
  });
  return slow_downs;
}

}  // namespace

PlanningFactorData create_planning_factor_data(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const double horizon_s)
{
  const double s_ego = compute_ego_frenet_state(context).s;

  PlanningFactorData planning_factor_data;
  planning_factor_data.stop = stop_factor_of(context, compiled_constraints, horizon_s, s_ego);
  planning_factor_data.slow_downs = slow_down_factors_of(context, compiled_constraints, s_ego);
  return planning_factor_data;
}

}  // namespace autoware::safety_planner
