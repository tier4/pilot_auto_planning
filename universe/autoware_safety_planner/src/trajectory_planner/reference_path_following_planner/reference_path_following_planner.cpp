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

#include "reference_path_following_planner.hpp"

#include "../../utils/frenet_utils.hpp"
#include "../../utils/reference_path_smoother.hpp"
#include "../../utils/velocity_optimizer.hpp"
#include "../frenet_sampling_based_planner/compiled_constraints_utils.hpp"
#include "../frenet_sampling_based_planner/constraints_compiler.hpp"
#include "../planning_factors.hpp"

#include <autoware/trajectory/utils/pretty_build.hpp>
#include <autoware_utils_geometry/geometry.hpp>
#include <autoware_utils_math/normalization.hpp>
#include <autoware_utils_visualization/marker_helper.hpp>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::safety_planner::experimental
{

namespace
{

rclcpp::Logger logger()
{
  return rclcpp::get_logger("safety_planner.reference_path_following_planner");
}

rclcpp::Clock & steady_clock()
{
  static rclcpp::Clock clock(RCL_STEADY_TIME);
  return clock;
}

//! Upper bound of the global HARD ScalarBound constraints on quantity; INF when there is none
double global_hard_bound_max(
  const CompiledConstraints & compiled_constraints, const BoundedQuantity quantity)
{
  double max = INF;
  for (const auto & bound : compiled_constraints.scalar_bounds) {
    if (
      bound.quantity == quantity && bound.s0 == -INF && bound.s1 == INF &&
      compiled_constraints.raw_constraints[bound.raw_index].hardness == Hardness::HARD) {
      max = std::min(max, bound.max);
    }
  }
  return max;
}

//! [m/s^2] The nominal lateral acceleration limit, within the global HARD one
double nominal_lateral_acceleration(const CompiledConstraints & compiled_constraints)
{
  return std::min(
    collect_kinematic_limits(compiled_constraints).a_lat_nom,
    global_hard_bound_max(compiled_constraints, BoundedQuantity::LAT_ACCEL));
}

//! [m/s] Returns the speed at which the ego takes the curve at each sample ss within
//! max_lateral_acceleration (corner speed), clamped to the speeds reachable from ego_speed by
//! braking at deceleration. The corner speed is the highest speed at which the ego takes the
//! curvature of the sample within max_lateral_acceleration and reaches the corner speed of every
//! sample ahead by braking at deceleration
std::vector<double> calc_assumed_speeds(
  const std::vector<double> & ss, const std::vector<double> & reference_curvature,
  const double ego_speed, const double deceleration, const double max_lateral_acceleration)
{
  constexpr std::size_t CURVATURE_HALF_WINDOW = 2;
  const auto n = std::min(ss.size(), reference_curvature.size());
  const double v0 = std::max(ego_speed, 0.0);
  std::vector<double> corner_speeds(n, INF);
  for (std::size_t i = n; i-- > 0;) {
    const std::size_t lo = i >= CURVATURE_HALF_WINDOW ? i - CURVATURE_HALF_WINDOW : 0;
    const std::size_t hi = std::min(n - 1, i + CURVATURE_HALF_WINDOW);
    double sum = 0.0;
    for (std::size_t j = lo; j <= hi; ++j) {
      sum += reference_curvature[j];
    }
    const double curvature = std::abs(sum / static_cast<double>(hi - lo + 1));
    double v = curvature > 0.0 ? std::sqrt(max_lateral_acceleration / curvature) : INF;
    if (i + 1 < n) {
      v = std::min(
        v,
        std::sqrt(
          corner_speeds[i + 1] * corner_speeds[i + 1] + 2.0 * deceleration * (ss[i + 1] - ss[i])));
    }
    corner_speeds[i] = v;
  }
  std::vector<double> speeds(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double reachable =
      std::sqrt(std::max(v0 * v0 - 2.0 * deceleration * (ss[i] - ss.front()), 0.0));
    speeds[i] = std::max(reachable, std::min(v0, corner_speeds[i]));
  }
  return speeds;
}

//! The speed limit baked into path, from s0, drawn along it as a stairstep line at its value
//! [m/s] above the road, with the value at the ego as a text
MarkerArray make_speed_limit_markers(
  const PathPointTrajectory & path, const double s0, const builtin_interfaces::msg::Time & stamp)
{
  using autoware_utils_visualization::create_default_marker;
  using autoware_utils_visualization::create_marker_color;
  using autoware_utils_visualization::create_marker_scale;

  const auto point_at = [&](const double s, const double v) {
    auto point = path.compute(s).point.pose.position;
    point.z += v;
    return point;
  };
  const auto speed_limit_at = [&](const double s) {
    return static_cast<double>(path.compute(s).point.longitudinal_velocity_mps);
  };

  auto line = create_default_marker(
    "map", stamp, "reference_path_following_speed_limit", 0, Marker::LINE_STRIP,
    create_marker_scale(0.1, 0.0, 0.0), create_marker_color(0.0, 1.0, 1.0, 0.8));
  double v = speed_limit_at(s0);
  line.points.push_back(point_at(s0, v));
  for (const double s : path.get_underlying_bases()) {
    if (s <= s0) {
      continue;
    }
    line.points.push_back(point_at(s, v));
    v = speed_limit_at(s);
    line.points.push_back(point_at(s, v));
  }

  auto text = create_default_marker(
    "map", stamp, "reference_path_following_speed_limit_at_ego", 0, Marker::TEXT_VIEW_FACING,
    create_marker_scale(0.0, 0.0, 1.0), create_marker_color(0.0, 1.0, 1.0, 0.999));
  text.pose.position = line.points.front();
  text.pose.position.z += 1.0;
  char buf[32];
  std::snprintf(buf, sizeof(buf), "speed_limit %.2f m/s", speed_limit_at(s0));
  text.text = buf;

  MarkerArray markers;
  markers.markers.push_back(std::move(line));
  markers.markers.push_back(std::move(text));
  return markers;
}

//! A text at the ego saying why the planner did not do what it was asked
Marker make_failure_marker(
  const PlannerContext & context, const std::string & ns, const char * text)
{
  auto marker = autoware_utils_visualization::create_default_marker(
    "map", context.odometry.header.stamp, ns, 0, Marker::TEXT_VIEW_FACING,
    autoware_utils_visualization::create_marker_scale(0.0, 0.0, 1.0),
    autoware_utils_visualization::create_marker_color(1.0, 0.0, 0.0, 0.999));
  marker.pose = context.odometry.pose.pose;
  marker.text = text;
  return marker;
}

//! The lateral offsets [m] the HARD lateral bounds leave to the reference path at the samples ss
//! ahead of s0: {lower, upper}. At each sample the footprint is laid along the tangent and
//! measured as a rigid rectangle in the frame there (make_boundary_profile), where a shift along
//! the normal is a plain translation in y, so unlike the (s, l) box the bounds hold on a curve.
//! The heading the shift adds is not compensated, as in footprint_sl_box. Behind s0 nothing is
//! bounded
std::pair<std::vector<double>, std::vector<double>> lateral_room_within_hard_bounds(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const std::vector<double> & ss, const double s0, const double clearance_m)
{
  std::vector<const LateralBoundEntry *> hard_bounds;
  for (const auto & bound : compiled_constraints.lateral_bounds) {
    if (compiled_constraints.raw_constraints[bound.raw_index].hardness == Hardness::HARD) {
      hard_bounds.push_back(&bound);
    }
  }
  const auto & vehicle_info = context.vehicle_info;
  const double x_min = vehicle_info.min_longitudinal_offset_m;
  const double x_max = vehicle_info.max_longitudinal_offset_m;
  std::vector<double> lower(ss.size(), -INF);
  std::vector<double> upper(ss.size(), INF);
  for (std::size_t i = 0; i < ss.size(); ++i) {
    if (ss[i] < s0) {
      continue;
    }
    // One bin: only the extreme over the footprint length is needed. The s window is the one of
    // the sampling planner, twice the footprint, which keeps the other leg of a hairpin out
    const auto profile = make_boundary_profile(
      hard_bounds, to_world_pose(context.reference_path, ss[i], 0.0), x_min, x_max,
      ss[i] + 2.0 * x_min, ss[i] + 2.0 * x_max, x_max - x_min);
    upper[i] = profile.left_min - vehicle_info.max_lateral_offset_m - clearance_m;
    lower[i] = profile.right_max - vehicle_info.min_lateral_offset_m + clearance_m;
  }
  return {std::move(lower), std::move(upper)};
}

//! The offsets at the samples ss of path where its normal there crosses previous, the crossing
//! nearest to the one at the sample before (to start_offset at the first); NaN where it does not
//! cross. Measured along the normal rather than by projecting the points of previous onto path,
//! which puts their feet off on a curve. Not the nearest to the centerline: with the ego near the
//! center of curvature of a tight centerline the normals also cross the other leg of previous
std::vector<double> project_onto_normals(
  const PathPointTrajectory & path, const std::vector<double> & ss,
  const PathPointTrajectory & previous, const double start_offset)
{
  const auto points = previous.restore();
  std::vector<double> offsets(ss.size(), std::numeric_limits<double>::quiet_NaN());
  double hint = start_offset;
  for (std::size_t i = 0; i < ss.size(); ++i) {
    const auto & origin = path.compute(ss[i]).point.pose.position;
    const double yaw = path.azimuth(ss[i]);
    // (along the tangent, along the normal) of a point of previous
    const auto to_local = [&](const geometry_msgs::msg::Point & q) {
      const double dx = q.x - origin.x;
      const double dy = q.y - origin.y;
      return std::pair{
        std::cos(yaw) * dx + std::sin(yaw) * dy, -std::sin(yaw) * dx + std::cos(yaw) * dy};
    };
    for (std::size_t j = 0; j + 1 < points.size(); ++j) {
      const auto [x0, y0] = to_local(points[j].point.pose.position);
      const auto [x1, y1] = to_local(points[j + 1].point.pose.position);
      if ((x0 > 0.0) == (x1 > 0.0)) {
        continue;
      }
      const double l = y0 + x0 / (x0 - x1) * (y1 - y0);
      if (std::isnan(offsets[i]) || std::abs(l - hint) < std::abs(offsets[i] - hint)) {
        offsets[i] = l;
      }
    }
    if (std::isfinite(offsets[i])) {
      hint = offsets[i];
    }
  }
  return offsets;
}

//! A LINE_LIST of the finite bounds, each side drawn between consecutive samples
MarkerArray make_lateral_room_markers(
  const PathPointTrajectory & path, const std::vector<double> & ss,
  const std::vector<double> & lower, const std::vector<double> & upper,
  const builtin_interfaces::msg::Time & stamp)
{
  auto marker = autoware_utils_visualization::create_default_marker(
    "map", stamp, "reference_path_following_lateral_room", 0, Marker::LINE_LIST,
    autoware_utils_visualization::create_marker_scale(0.1, 0.0, 0.0),
    autoware_utils_visualization::create_marker_color(1.0, 0.5, 0.0, 0.8));
  for (const auto * side : {&lower, &upper}) {
    for (std::size_t i = 0; i + 1 < ss.size(); ++i) {
      if (!std::isfinite((*side)[i]) || !std::isfinite((*side)[i + 1])) {
        continue;
      }
      for (const std::size_t j : {i, i + 1}) {
        const auto pose = to_world_pose(path, ss[j], (*side)[j]);
        geometry_msgs::msg::Point point;
        point.x = pose.position.x();
        point.y = pose.position.y();
        point.z = path.compute(ss[j]).point.pose.position.z;
        marker.points.push_back(point);
      }
    }
  }
  MarkerArray markers;
  markers.markers.push_back(std::move(marker));
  return markers;
}

//! (v0, a0) as the VelocitySmoother of autoware_minimum_rule_based_planner. Below engage_mps the
//! profile starts at engage_mps with the acceleration left to the QP: the first grid interval runs
//! at a0 (b' = 2a), so from (0, 0) it takes tens of seconds to leave it. Otherwise a0 is the one
//! planned at the ego in previous_trajectory rather than a_ego, which carries the response of the
//! controller back into the plan, unless the velocity planned there is off v_ego by over 3 m/s
InitialMotion calc_initial_motion(
  const double v_ego, const double a_ego, const std::optional<Trajectory> & previous_trajectory,
  const geometry_msgs::msg::Point & ego_position, const double engage_mps)
{
  if (v_ego < engage_mps) {
    return {engage_mps, std::nullopt};
  }
  InitialMotion initial{v_ego, a_ego};
  if (previous_trajectory && !previous_trajectory->points.empty()) {
    const auto & points = previous_trajectory->points;
    const auto nearest = std::min_element(
      points.begin(), points.end(), [&](const TrajectoryPoint & x, const TrajectoryPoint & y) {
        return autoware_utils_geometry::calc_squared_distance2d(x, ego_position) <
               autoware_utils_geometry::calc_squared_distance2d(y, ego_position);
      });
    constexpr double MAX_VELOCITY_DEVIATION_MPS = 3.0;
    if (std::abs(nearest->longitudinal_velocity_mps - v_ego) <= MAX_VELOCITY_DEVIATION_MPS) {
      initial.a = nearest->acceleration_mps2;
    }
  }
  return initial;
}

}  // namespace

void ReferencePathFollowingPlanner::on_initialize(
  const std::shared_ptr<autoware_utils_debug::TimeKeeper> time_keeper, const Params & params)
{
  TrajectoryPlannerInterface::on_initialize(time_keeper, params);
  const TurnSignalParams turn_signal_params{
    params.turn_signal.search_distance, params.turn_signal.min_blink_duration,
    params.turn_signal.stopped_velocity_threshold, params.turn_signal.heading_align_threshold};
  normal_turn_indicator_decider_.update_params(turn_signal_params);
  cautious_turn_indicator_decider_.update_params(turn_signal_params);
}

PathOptimizationResult ReferencePathFollowingPlanner::optimize_path(
  const PlannerContext & context, const std::vector<Constraint> & constraints,
  TrajectoryPlannerDebug & debug)
{
  autoware_utils_debug::ScopedTimeTrack st(__func__, *time_keeper_);

  if (!params_.reference_path_following_planner.lateral_optimization.enable) {
    return PathOptimizationResult{std::nullopt};
  }
  auto phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>(
    "compile_constraint_list", *time_keeper_);
  const auto compiled_constraints = compile_constraint_list(
    context, constraints, time_keeper_.get(), BoundaryProjectionMode::HARD_ONLY);
  phase.reset();

  phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>(
    "shift_path_within_hard_bounds", *time_keeper_);
  previous_path_ =
    shift_path_within_hard_bounds(context, compiled_constraints, previous_path_, debug);
  phase.reset();
  if (!previous_path_) {
    return tl::make_unexpected(std::string{"lateral QP did not solve"});
  }
  return PathOptimizationResult{previous_path_};
}

TrajectoryPlannerResult ReferencePathFollowingPlanner::plan_trajectories(
  const TrajectoryPlannerInput & input)
{
  autoware_utils_debug::ScopedTimeTrack st(__func__, *time_keeper_);

  TrajectoryPlannerResult result;
  {
    autoware_utils_debug::ScopedTimeTrack side_st("plan_normal", *time_keeper_);
    std::tie(result.normal_trajectory, result.normal_planning_factor_data) = plan_one_side(
      normal_turn_indicator_decider_, input.context, input.normal_constraints,
      input.path_optimization_failure, normal_previous_trajectory_, result.normal_debug);
  }
  const bool cautious_differs = std::any_of(
    input.cautious_constraints.begin(), input.cautious_constraints.end(),
    [](const Constraint & constraint) { return constraint.certainty == Certainty::POSSIBLE; });
  if (cautious_differs) {
    autoware_utils_debug::ScopedTimeTrack side_st("plan_cautious", *time_keeper_);
    std::tie(result.cautious_trajectory, result.cautious_planning_factor_data) = plan_one_side(
      cautious_turn_indicator_decider_, input.context, input.cautious_constraints,
      input.path_optimization_failure, cautious_previous_trajectory_, result.cautious_debug);
  } else {
    // Not left empty, since the node publishes the cautious candidate every cycle
    result.cautious_trajectory = result.normal_trajectory;
    result.cautious_planning_factor_data = result.normal_planning_factor_data;
    result.cautious_debug = result.normal_debug;
    cautious_previous_trajectory_ = normal_previous_trajectory_;
  }
  return result;
}

std::pair<PlannedTrajectory, PlanningFactorData> ReferencePathFollowingPlanner::plan_one_side(
  TurnIndicatorDecider & turn_indicator_decider, const PlannerContext & context,
  const std::vector<Constraint> & constraints,
  const std::optional<std::string> & path_optimization_failure,
  std::optional<Trajectory> & previous_trajectory, TrajectoryPlannerDebug & debug) const
{
  const auto & p = params_.reference_path_following_planner;
  const auto & vo = p.velocity_optimizer;

  // context.reference_path is the path the velocity is planned on, so the arc length of every
  // projected view refers to it
  auto phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>(
    "compile_constraint_list", *time_keeper_);
  const auto compiled_constraints = compile_constraint_list(
    context, constraints, time_keeper_.get(), BoundaryProjectionMode::NONE);
  phase.reset();

  phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>(
    "create_planning_factor_data", *time_keeper_);
  const auto planning_factor_data =
    create_planning_factor_data(context, compiled_constraints, params_.trajectory_horizon_s);
  phase.reset();

  phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>("plan_velocity", *time_keeper_);
  const auto limits = collect_kinematic_limits(compiled_constraints);
  const double nominal_jerk =
    std::min(limits.j_nom, global_hard_bound_max(compiled_constraints, BoundedQuantity::LON_JERK));

  const double s0 = compute_ego_frenet_state(context).s;
  const double s_stop =
    stop_target_s(context, compiled_constraints, params_.trajectory_horizon_s, s0);
  const double v_ego = std::max(0.0, context.odometry.twist.twist.linear.x);

  auto path = context.reference_path;
  auto & speed_limit = path.longitudinal_velocity_mps();
  speed_limit = limits.v_hard;
  for (const auto & bound : compiled_constraints.scalar_bounds) {
    if (bound.quantity != BoundedQuantity::VELOCITY || (bound.s0 == -INF && bound.s1 == INF)) {
      continue;
    }
    const double z0 = std::clamp(bound.s0, 0.0, path.length());
    const double z1 = std::clamp(bound.s1, 0.0, path.length());
    if (z0 >= z1) {
      continue;
    }
    const double after = speed_limit.compute(z1);
    speed_limit.range(z0, z1).clamp(bound.max);
    speed_limit.at(z1).set(after);
  }
  path.set_stopline(std::min(s_stop, path.length()));
  debug.markers["reference_path_following_speed_limit"] =
    make_speed_limit_markers(path, s0, context.odometry.header.stamp);

  VelocityPlanningParams vp_params;
  vp_params.resolution_m = vo.resolution_m;
  vp_params.max_length_m = vo.max_length_m;
  vp_params.lat_accel = nominal_lateral_acceleration(compiled_constraints);
  vp_params.steer_rate = global_hard_bound_max(compiled_constraints, BoundedQuantity::STEER_RATE);
  vp_params.wheel_base_m = context.vehicle_info.wheel_base_m;
  vp_params.steer_rate_window_m = vo.steer_rate_window_m;
  vp_params.optimizer.a_min = limits.a_nom_min;
  vp_params.optimizer.a_max = limits.a_nom_max;
  vp_params.optimizer.j_min = -nominal_jerk;
  vp_params.optimizer.j_max = nominal_jerk;
  vp_params.optimizer.jerk_weight = vo.weights.jerk;
  vp_params.optimizer.over_v_weight = vo.weights.over_velocity;
  vp_params.optimizer.over_a_weight = vo.weights.over_acceleration;
  vp_params.optimizer.over_j_weight = vo.weights.over_jerk;
  const double a_ego = context.acceleration.accel.accel.linear.x;
  auto initial = calc_initial_motion(
    v_ego, a_ego, previous_trajectory, context.odometry.pose.pose.position,
    s_stop - s0 < vo.resolution_m ? 0.0 : params_.engage_velocity.velocity_hard_mps);
  // Beyond the nominal range the planned acceleration is a violation of the soft bound (a brake
  // for a kink in the path), not a decision; pinned as the start it compounds from cycle to cycle
  if (initial.a && (*initial.a < limits.a_nom_min || *initial.a > limits.a_nom_max)) {
    initial.a = a_ego;
  }
  const auto num_points =
    static_cast<std::size_t>(std::round(params_.trajectory_horizon_s / p.time_step_s)) + 1;
  std::optional<TrajectoryPoints> points;
  if (!path_optimization_failure) {
    points = plan_velocity(path, s0, initial, vp_params, num_points, p.time_step_s);
  }
  phase.reset();

  phase = std::make_unique<autoware_utils_debug::ScopedTimeTrack>("to_trajectory", *time_keeper_);
  Trajectory trajectory;
  trajectory.header.frame_id = "map";
  trajectory.header.stamp = context.odometry.header.stamp;
  if (points) {
    trajectory.points = std::move(*points);
  } else {
    const auto failure = path_optimization_failure.value_or("velocity QP did not solve");
    RCLCPP_WARN_THROTTLE(logger(), steady_clock(), 5000, "%s", failure.c_str());
    // No fallback on purpose: the failure has to be visible downstream, so
    // only the ego point is output and the reason is recorded as a marker. That holds for the
    // lateral QP too, although it stops the ego where the road is narrower than the footprint with
    // its clearance
    TrajectoryPoint point;
    point.pose = context.odometry.pose.pose;
    trajectory.points.push_back(point);
    debug.markers["reference_path_following_failure"].markers.push_back(
      make_failure_marker(context, "reference_path_following_failure", failure.c_str()));
  }
  phase.reset();

  autoware_utils_debug::ScopedTimeTrack turn_st("decide_turn_indicators", *time_keeper_);
  const auto turn_indicators = turn_indicator_decider.decide(context, trajectory);
  previous_trajectory = trajectory;
  return {PlannedTrajectory{std::move(trajectory), turn_indicators}, planning_factor_data};
}

std::optional<PathPointTrajectory> ReferencePathFollowingPlanner::shift_path_within_hard_bounds(
  const PlannerContext & context, const CompiledConstraints & compiled_constraints,
  const std::optional<PathPointTrajectory> & previous_path, TrajectoryPlannerDebug & debug) const
{
  //! [m] sample spacing, 1 m as in the elastic band; an uneven spacing makes the QP unstable
  constexpr double SAMPLE_INTERVAL_M = 1.0;
  const auto & p = params_.reference_path_following_planner.lateral_optimization;
  const auto & path = context.reference_path;
  const auto & stamp = context.odometry.header.stamp;

  // The QP starts at the ego, at its offset and heading, so the path also connects the ego back to
  // the centerline wherever it is off it
  const auto ego = compute_ego_frenet_state(context);
  const double end_s = std::min(path.length(), ego.s + p.max_length_m);
  std::vector<double> ss;
  for (double s = ego.s; s < end_s - 0.5 * SAMPLE_INTERVAL_M; s += SAMPLE_INTERVAL_M) {
    ss.push_back(s);
  }
  ss.push_back(end_s);
  std::vector<Pose2d> reference_poses;
  reference_poses.reserve(ss.size());
  const auto reference_points = path.compute(ss);
  const auto azimuths = path.azimuth(ss);
  for (std::size_t i = 0; i < ss.size(); ++i) {
    const auto & position = reference_points[i].point.pose.position;
    reference_poses.push_back({Point2d{position.x, position.y}, azimuths[i]});
  }
  //! [m] three samples closer than this give no curvature (the circle through them is undetermined)
  constexpr double MIN_SAMPLE_SPACING_M = 0.1 * SAMPLE_INTERVAL_M;
  // l' = (1 - k l) tan(dyaw), as the tangent of the shifted path is (1 - k l) t + l' n
  const double ego_slope =
    (1.0 - path.curvature(ego.s) * ego.l) *
    std::tan(
      autoware_utils_math::normalize_radian(
        autoware_utils_geometry::get_rpy(context.odometry.pose.pose).z - path.azimuth(ego.s)));
  // The path starts at the curvature the wheels are at, and turns them no faster than the steer
  // rate allows at the ego speed: a return to the centerline that needs full opposite lock right
  // at the ego is otherwise planned, and plan_velocity then brakes to a crawl for it
  const double wheel_base = context.vehicle_info.wheel_base_m;
  // The previous output measured on this cycle's reference_path, so that the shift does not
  // jump between cycles where the bounds leave it a choice
  const auto previous =
    previous_path ? project_onto_normals(path, ss, *previous_path, ego.l) : std::vector<double>{};
  const double ego_curvature = [&]() {
    //! [m] beyond this from the ego the previous output is not being followed (a new route or pose)
    constexpr double MAX_PREVIOUS_GAP_M = 1.0;
    if (
      p.ego_curvature_policy == "previous_path" && previous.size() >= 3 &&
      std::abs(previous[0] - ego.l) < MAX_PREVIOUS_GAP_M && std::isfinite(previous[1]) &&
      std::isfinite(previous[2])) {
      // The path planned in the previous cycle is continued instead, so that the response of the
      // steering is not carried back into the plan. Its curvature at ss[1] as the QP takes it,
      // where the QP holds it: not off the spline or at the ego, so that the previous output read
      // back is a fixed point
      const double curvature =
        offset_polyline_curvature_at(previous, reference_poses, 1, MIN_SAMPLE_SPACING_M);
      if (std::isfinite(curvature)) {
        return curvature;
      }
    }
    return std::tan(context.steering.steering_tire_angle) / wheel_base;
  }();
  //! [m/s] below this the steer rate per meter is not tightened further
  constexpr double MIN_SPEED_FOR_STEER_RATE_MPS = 1.0;

  const double steerable_curvature = p.curvature_margin *
                                     std::tan(context.vehicle_info.max_steer_angle_rad) /
                                     context.vehicle_info.wheel_base_m;
  const auto & ego_pose = context.odometry.pose.pose;
  const double ego_yaw = autoware_utils_geometry::get_rpy(ego_pose).z;
  const double start_curvature =
    std::clamp(ego_curvature, -steerable_curvature, steerable_curvature);

  LateralOptimizationReport report;
  const auto adopt = [&](const LateralAttempt attempt) {
    report.adopted = attempt;
    debug.solver_statuses[LATERAL_STATUS_NAME] = to_status_array(report);
  };
  std::optional<std::vector<double>> offsets;
  if (ss.size() < 4) {
    // Too short for the end conditions of the QP (the ego within ~3 m of the path end): the path
    // is continued straight along the ego heading, and is not connected to the goal
    offsets.emplace();
    for (const double s : ss) {
      offsets->push_back(ego.l + (s - ego.s) * ego_slope);
    }
    adopt(LateralAttempt::SHORT_STRAIGHT);
  } else {
    std::vector<double> nominal(ss.size(), 0.0);
    nominal[0] = ego.l;
    // On the arc of the ego, which holds the ego heading however the reference_path turns before
    // the second sample; the slope extrapolated over the interval takes it as straight. The arc
    // has the start curvature of the QP of the attempt
    const auto second_offset = [&](const double max_curvature) {
      const auto offset = arc_offset_on_normal(
        ego_pose.position.x, ego_pose.position.y, ego_yaw,
        std::clamp(ego_curvature, -max_curvature, max_curvature), reference_poses[1],
        4.0 * SAMPLE_INTERVAL_M);
      return offset ? *offset : ego.l + ego_slope * (ss[1] - ss[0]);
    };
    nominal[1] = second_offset(steerable_curvature);

    auto lateral_room_st = std::make_unique<autoware_utils_debug::ScopedTimeTrack>(
      "lateral_room_within_hard_bounds", *time_keeper_);
    auto [lower, upper] =
      lateral_room_within_hard_bounds(context, compiled_constraints, ss, ego.s, p.clearance_m);
    lateral_room_st.reset();
    // The first two samples are pinned to the ego, which may already be inside the clearance
    for (std::size_t i = 0; i < 2; ++i) {
      lower[i] = std::min(lower[i], nominal[i]);
      upper[i] = std::max(upper[i], nominal[i]);
    }
    // The end of the path is held on the centerline (it is the goal when the goal is in the
    // window), so the run of samples up to it whose bounds exclude the centerline admits it
    // instead: a goal within the clearance of a curb (on a shoulder) would otherwise make the QP
    // infeasible and take the shift everywhere else with it. The path is followed as it is there
    for (std::size_t i = ss.size(); i-- > 0 && (lower[i] > 0.0 || upper[i] < 0.0);) {
      lower[i] = std::min(lower[i], 0.0);
      upper[i] = std::max(upper[i], 0.0);
    }
    debug.markers["reference_path_following_lateral_room"] =
      make_lateral_room_markers(path, ss, lower, upper, stamp);
    std::vector<double> curvature;
    curvature.reserve(ss.size());
    double curvature_max = 0.0;
    for (std::size_t i = 0; i < ss.size(); ++i) {
      curvature.push_back(path.curvature(ss[i]));
      curvature_max = std::max(curvature_max, std::abs(curvature.back()));
    }
    const auto limits = collect_kinematic_limits(compiled_constraints);
    const auto speeds = calc_assumed_speeds(
      ss, curvature, context.odometry.twist.twist.linear.x, -limits.a_nom_min,
      nominal_lateral_acceleration(compiled_constraints));
    const double steer_rate =
      global_hard_bound_max(compiled_constraints, BoundedQuantity::STEER_RATE);
    std::vector<double> max_curvature_rates;
    max_curvature_rates.reserve(speeds.size());
    for (const double v : speeds) {
      max_curvature_rates.push_back(
        steer_rate / (std::max(v, MIN_SPEED_FOR_STEER_RATE_MPS) * wheel_base));
    }
    // A centerline beyond the steering (a kink between lanelets in a rotary) is shifted to within
    // it where the bounds leave the room. Where they do not, the whole QP is infeasible, and it is
    // solved again no tighter than the centerline already is, so the shift off the bounds
    // elsewhere is not lost with it. The limit is one scalar, so that retry admits the corner's
    // curvature everywhere; a per sample limit is not worth the change to the QP. Last, the end
    // is left free: a path from the ego that does not reach the goal is taken over none
    const double relaxed_curvature = std::max(steerable_curvature, curvature_max * 1.001);
    const auto solve = [&](
                         const LateralAttempt attempt, const double max_curvature,
                         const bool hold_end, const bool continuous_steer) {
      auto attempt_nominal = nominal;
      auto attempt_lower = lower;
      auto attempt_upper = upper;
      attempt_nominal[1] = second_offset(continuous_steer ? max_curvature : steerable_curvature);
      attempt_lower[1] = std::min(attempt_lower[1], attempt_nominal[1]);
      attempt_upper[1] = std::max(attempt_upper[1], attempt_nominal[1]);
      LateralOptimizationDiagnostics diagnostics;
      auto solved = optimize_goal_shift(
        attempt_nominal, curvature, SAMPLE_INTERVAL_M, max_curvature, attempt_lower, attempt_upper,
        p.deviation_weight, hold_end, previous, p.stability_weight,
        continuous_steer ? std::make_optional(ego_curvature) : std::nullopt,
        continuous_steer ? max_curvature_rates : std::vector<double>{}, &diagnostics,
        reference_poses);
      report.attempts[static_cast<std::size_t>(attempt)] = {true, diagnostics};
      if (solved) {
        adopt(attempt);
      }
      return solved;
    };
    {
      autoware_utils_debug::ScopedTimeTrack qp_st("solve_lateral_qp", *time_keeper_);
      offsets = solve(LateralAttempt::STEERABLE, steerable_curvature, true, true);
      if (!offsets && curvature_max > steerable_curvature) {
        offsets = solve(LateralAttempt::RELAXED_CURVATURE, relaxed_curvature, true, true);
      }
      if (!offsets) {
        offsets = solve(LateralAttempt::END_FREE, relaxed_curvature, false, true);
      }
      // The steer continuity is given up last: the steer rate at speed can leave no room between
      // the bounds (the wheels turned towards a curb close ahead)
      if (!offsets) {
        offsets = solve(LateralAttempt::NO_STEER_CONTINUITY, relaxed_curvature, false, false);
      }
      if (!offsets) {
        adopt(LateralAttempt::FAILED);
      }
    }
  }
  std::optional<PathPointTrajectory> shifted;
  if (offsets) {
    autoware_utils_debug::ScopedTimeTrack build_st("build_shifted_path", *time_keeper_);
    // Behind the ego on the same arc, not at offsets along the normals: those swing round where the
    // reference_path turns sharply at the ego, and an offset extrapolated along them lands far off
    // to the side. The arc comes back near the ego only beyond pi / its curvature (~21 m), past
    // reference_path.backward_length_m
    // Beyond max_length_m the reference_path is followed at the offset the solution ends with (the
    // centerline, unless the end is left free)
    auto path_ss = ss;
    auto path_offsets = *offsets;
    for (double s = end_s + SAMPLE_INTERVAL_M; s < path.length() + 0.5 * SAMPLE_INTERVAL_M;
         s += SAMPLE_INTERVAL_M) {
      path_ss.push_back(std::min(s, path.length()));
      path_offsets.push_back(offsets->back());
    }
    auto ahead = shift_path_points(path, path_ss, path_offsets);
    ahead.front().point.pose.orientation =
      autoware_utils_geometry::create_quaternion_from_yaw(ego_yaw);
    const auto count = static_cast<std::size_t>(std::floor(ego.s / SAMPLE_INTERVAL_M));
    auto points = points_on_arc(ahead.front(), start_curvature, -SAMPLE_INTERVAL_M, count);
    points.insert(points.end(), ahead.begin(), ahead.end());
    shifted = autoware::experimental::trajectory::pretty_build(points);
  }
  // A shift leaves the path about as long as it was. Off the route (manual driving) the heading
  // error to the reference_path nears 90 deg, where tan() in ego_slope and the linearized QP mean
  // nothing: offsets of up to 1e15 m came out as solved, and sampling a path that long took the
  // node down with a bad_alloc. That is a failure of the shift like any other
  constexpr double MAX_LENGTH_RATIO = 3.0;
  if (shifted && !(shifted->length() <= MAX_LENGTH_RATIO * path.length())) {
    shifted.reset();
    adopt(LateralAttempt::FAILED);
  }
  if (!shifted) {
    return std::nullopt;
  }
  auto marker = autoware_utils_visualization::create_default_marker(
    "map", stamp, "reference_path_following_shifted_path", 0, Marker::LINE_STRIP,
    autoware_utils_visualization::create_marker_scale(0.15, 0.0, 0.0),
    autoware_utils_visualization::create_marker_color(1.0, 0.0, 1.0, 0.8));
  for (const auto & point : shifted->restore()) {
    marker.points.push_back(point.point.pose.position);
  }
  debug.markers["reference_path_following_shifted_path"].markers.push_back(std::move(marker));
  return shifted;
}

std::vector<std::int32_t> to_status_array(const LateralOptimizationReport & report)
{
  constexpr std::int32_t NOT_TRIED = -1;
  std::vector<std::int32_t> status;
  status.reserve(1 + 2 * NUM_LATERAL_ATTEMPTS);
  status.push_back(static_cast<std::int32_t>(report.adopted));
  for (const auto & attempt : report.attempts) {
    status.push_back(
      attempt.tried ? static_cast<std::int32_t>(attempt.diagnostics.status) : NOT_TRIED);
    status.push_back(attempt.diagnostics.osqp_status);
  }
  return status;
}

}  // namespace autoware::safety_planner::experimental

PLUGINLIB_EXPORT_CLASS(
  autoware::safety_planner::experimental::ReferencePathFollowingPlanner,
  autoware::safety_planner::TrajectoryPlannerInterface)
