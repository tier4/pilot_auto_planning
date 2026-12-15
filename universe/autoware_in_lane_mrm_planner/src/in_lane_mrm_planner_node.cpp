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

#include "in_lane_mrm_planner_node.hpp"

#include "trajectory_sanitizer.hpp"

#include <autoware/motion_utils/trajectory/trajectory.hpp>
#include <autoware_utils_debug/time_keeper.hpp>
#include <autoware_vehicle_info_utils/vehicle_info_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::in_lane_mrm_planner
{

namespace
{
// Final safety net before publishing: points closer than this violate the strictly increasing
// arc-length assumption of downstream consumers (e.g. MPC spline resampling) and are removed.
constexpr double kMinPublishPointInterval = 1e-3;  // [m]
enum class StatusReasonCode : int32_t {
  PUBLISHED_OK = 0,
  WAITING_MAP = 1,
  WAITING_ROUTE = 2,
  WAITING_ODOMETRY = 3,
  WAITING_ACCEL = 4,
  PLAN_FAILED_UPDATE_CURRENT_LANELET = 10,
  PLAN_FAILED_BACKWARD_LANELETS = 11,
  PLAN_FAILED_FORWARD_LANELETS = 12,
  PLAN_FAILED_INVALID_S_RANGE = 13,
  PLAN_FAILED_GENERATE_PATH = 14,
  PLAN_FAILED_NO_OUTPUT = 15,
  VALIDATION_FAILED_POINT_COUNT = 20,
  VALIDATION_FAILED_NON_FINITE = 21,
  LATCHED_OUTPUT_PUBLISHED = 30,
  LATCHED_WITHOUT_CANDIDATE = 31,
  UNKNOWN = 99,
};

int to_reason_code(const PathPlanner::PlanFailureCode code)
{
  using Code = PathPlanner::PlanFailureCode;
  switch (code) {
    case Code::UPDATE_CURRENT_LANELET_FAILED:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_UPDATE_CURRENT_LANELET);
    case Code::BACKWARD_LANELETS_FAILED:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_BACKWARD_LANELETS);
    case Code::FORWARD_LANELETS_FAILED:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_FORWARD_LANELETS);
    case Code::INVALID_S_RANGE:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_INVALID_S_RANGE);
    case Code::LANELET_SEQUENCE_EMPTY:
    case Code::NO_PATH_POINTS:
    case Code::TRAJECTORY_BUILD_FAILED:
    case Code::TRAJECTORY_TOO_SHORT_AFTER_CROP:
    case Code::FINALIZED_PATH_EMPTY:
    case Code::GENERATE_PATH_FAILED:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_GENERATE_PATH);
    case Code::NONE:
    default:
      return static_cast<int>(StatusReasonCode::PLAN_FAILED_NO_OUTPUT);
  }
}

int to_reason_code(const InLaneMrmTrajectoryValidator::FailureCode code)
{
  using Code = InLaneMrmTrajectoryValidator::FailureCode;
  switch (code) {
    case Code::INSUFFICIENT_POINT_COUNT:
      return static_cast<int>(StatusReasonCode::VALIDATION_FAILED_POINT_COUNT);
    case Code::NON_FINITE_VALUES:
      return static_cast<int>(StatusReasonCode::VALIDATION_FAILED_NON_FINITE);
    case Code::NONE:
    default:
      return static_cast<int>(StatusReasonCode::UNKNOWN);
  }
}
}  // namespace

InLaneMrmPlannerNode::InLaneMrmPlannerNode(const rclcpp::NodeOptions & options)
: Node("in_lane_mrm_planner", options),
  param_listener_(
    std::make_shared<::in_lane_mrm_planner::ParamListener>(get_node_parameters_interface())),
  params_(param_listener_->get_params()),
  vehicle_info_(autoware::vehicle_info_utils::VehicleInfoUtils(*this).getVehicleInfo()),
  time_keeper_(std::make_shared<autoware_utils_debug::TimeKeeper>()),
  velocity_planner_(params_),
  trajectory_validator_(params_)
{
  route_subscriber_ = namespace_polling::create_polling_subscriber<
    LaneletRoute, namespace_polling::polling_policy::Newest>(
    this, "~/input/route", rclcpp::QoS{1}.transient_local());
  vector_map_subscriber_ = namespace_polling::create_polling_subscriber<
    LaneletMapBin, namespace_polling::polling_policy::Newest>(
    this, "~/input/vector_map", rclcpp::QoS{1}.transient_local());
  kinematic_state_subscriber_ =
    namespace_polling::create_polling_subscriber<Odometry>(this, "~/input/kinematic_state");
  acceleration_subscriber_ =
    namespace_polling::create_polling_subscriber<AccelWithCovarianceStamped>(
      this, "~/input/acceleration");
  objects_subscriber_ =
    namespace_polling::create_polling_subscriber<PredictedObjects>(this, "~/input/objects");
  trigger_subscriber_ = namespace_polling::create_polling_subscriber<InLaneStopTrigger>(
    this, "~/input/trigger", rclcpp::QoS{1}.reliable().transient_local());

  path_planner_ =
    std::make_unique<PathPlanner>(get_logger(), get_clock(), time_keeper_, params_, vehicle_info_);
  trajectory_planner_ =
    std::make_unique<InLaneMrmTrajectoryPlanner>(*path_planner_, params_, vehicle_info_);

  trajectory_smoother_.initialize(this, params_);
  for (const auto kind : kAllCandidateKinds) {
    modifier(kind).initialize(this, vehicle_info_, params_, to_string(kind));
  }
  update_candidate_kinds();

  pub_trajectory_ = create_publisher<Trajectory>("~/output/trajectory", 1);
  pub_debug_status_ = create_publisher<Float32MultiArrayStamped>("~/debug/planner_status", 1);
  pub_debug_candidates_ =
    create_publisher<visualization_msgs::msg::MarkerArray>("~/debug/candidate_trajectories", 1);

  timer_ = autoware::agnocast_wrapper::create_timer(
    this, get_clock(), rclcpp::Rate(params_.planning_frequency_hz).period(),
    std::bind(&InLaneMrmPlannerNode::on_timer, this));

  RCLCPP_INFO(get_logger(), "InLaneMrmPlannerNode started.");
}

void InLaneMrmPlannerNode::on_timer()
{
  autoware_utils_debug::ScopedTimeTrack st(__func__, *time_keeper_);
  const auto cycle_start = now();
  DebugStatus status{};

  const auto input_data = take_data();
  status.data_ready = is_data_ready(input_data);
  status.trigger_active = input_data.trigger_ptr && input_data.trigger_ptr->trigger;
  if (input_data.trigger_ptr) {
    status.requested_profile = input_data.trigger_ptr->profile;
  }
  status.is_latched = trajectory_latcher_.is_latched();
  status.has_latest_candidate = trajectory_latcher_.has_latest_candidate();
  if (const auto latched_profile = trajectory_latcher_.latched_profile()) {
    status.latched_profile = to_trigger_profile(*latched_profile);
  }
  if (input_data.odometry_ptr) {
    status.odom_vx = input_data.odometry_ptr->twist.twist.linear.x;
  }
  path_planner_->set_planner_data(input_data.lanelet_map_bin_ptr, input_data.route_ptr);

  if (param_listener_->is_old(params_)) {
    update_params();
  }

  if (!status.data_ready) {
    if (!input_data.lanelet_map_bin_ptr) {
      status.reason_code = static_cast<int>(StatusReasonCode::WAITING_MAP);
    } else if (!input_data.route_ptr) {
      status.reason_code = static_cast<int>(StatusReasonCode::WAITING_ROUTE);
    } else if (!input_data.odometry_ptr) {
      status.reason_code = static_cast<int>(StatusReasonCode::WAITING_ODOMETRY);
    } else if (!input_data.acceleration_ptr) {
      status.reason_code = static_cast<int>(StatusReasonCode::WAITING_ACCEL);
    } else {
      status.reason_code = static_cast<int>(StatusReasonCode::UNKNOWN);
    }
    status.cycle_time_ms = (now() - cycle_start).seconds() * 1e3;
    publish_debug_status(status);
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "Waiting for map, route, odometry, or acceleration.");
    return;
  }

  const auto & odom = *input_data.odometry_ptr;
  const auto & accel = *input_data.acceleration_ptr;
  PredictedObjects empty_objects;
  const auto & live_objects = input_data.objects_ptr ? *input_data.objects_ptr : empty_objects;

  const bool trigger_active = status.trigger_active;
  const StopProfile requested_profile =
    trigger_active ? resolve_requested_profile(*input_data.trigger_ptr) : kStandbyStopProfile;
  const auto trigger_edges = trigger_edge_detector_.update(trigger_active);
  if (trigger_edges.rising) {
    objects_latcher_.latch(live_objects, params_.latch.use_latched_objects);
  }
  if (trigger_edges.falling) {
    objects_latcher_.unlatch();
  }

  const auto action =
    decide_latch_action(trigger_active, requested_profile, trajectory_latcher_.latched_profile());
  if (action == LatchAction::UNLATCH) {
    trajectory_latcher_.unlatch();
    candidate_tracker_.on_unlatched();
    RCLCPP_INFO(get_logger(), "In-lane stop trigger released; trajectory unlatched.");
  }
  // On the trigger, freeze the candidate that was published as hot standby in the previous cycle
  // (planned from all profiles every cycle). If none is stored yet, retry after planning below.
  bool latched_now = false;
  if (action == LatchAction::LATCH && trajectory_latcher_.latch(requested_profile)) {
    latched_now = true;
    candidate_tracker_.on_latched(requested_profile);
    log_latched(requested_profile);
  }

  // Candidates are planned while unlatched. A profile change while latched (e.g. moderate ->
  // emergency) re-plans from the current state and re-latches only a candidate planned in this
  // cycle, so that a stale pre-trigger candidate is never latched.
  const bool need_plan = !trajectory_latcher_.is_latched() || action == LatchAction::RE_LATCH;
  ProfileFlags planned_profiles{};
  if (need_plan) {
    // A re-latch keeps the candidate selected at the first latch (MRM-STOP-VER-009).
    planned_profiles =
      plan_candidates(odom, accel, live_objects, candidate_tracker_.latched_kind(), status);
  }

  if (action == LatchAction::LATCH && !latched_now) {
    if (trajectory_latcher_.latch(requested_profile)) {
      candidate_tracker_.on_latched(requested_profile);
      log_latched(requested_profile);
    } else {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "In-lane stop triggered but no %s candidate is available yet; retrying.",
        to_string(requested_profile));
    }
  }
  if (action == LatchAction::RE_LATCH) {
    const auto previous = trajectory_latcher_.latched_profile();
    if (planned_profiles.at(to_index(requested_profile))) {
      trajectory_latcher_.latch(requested_profile);
      candidate_tracker_.on_latched(requested_profile);
      RCLCPP_INFO(
        get_logger(), "In-lane stop profile changed; re-latched %s -> %s.",
        previous ? to_string(*previous) : "none", to_string(requested_profile));
    } else {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "In-lane stop profile changed to %s but planning failed; keeping the %s trajectory and "
        "retrying.",
        to_string(requested_profile), previous ? to_string(*previous) : "none");
    }
  }

  std::optional<Trajectory> trajectory_to_publish;
  if (trajectory_latcher_.is_latched()) {
    trajectory_to_publish = trajectory_latcher_.output();
    status.plan_ok = true;
    status.validation_ok = true;
    status.reason_code = trajectory_to_publish
                           ? static_cast<int>(StatusReasonCode::LATCHED_OUTPUT_PUBLISHED)
                           : static_cast<int>(StatusReasonCode::LATCHED_WITHOUT_CANDIDATE);
  } else if (planned_profiles.at(to_index(kStandbyStopProfile))) {
    trajectory_to_publish = trajectory_latcher_.output();
    status.reason_code = trajectory_to_publish
                           ? static_cast<int>(StatusReasonCode::PUBLISHED_OK)
                           : static_cast<int>(StatusReasonCode::PLAN_FAILED_NO_OUTPUT);
  }

  // Candidates (and their stop reasons) are not re-planned while latched; keep publishing the stop
  // reasons of the latched trajectory so that they stay visible until the trigger is released.
  if (trajectory_latcher_.is_latched() && !need_plan && trajectory_to_publish) {
    modifier(candidate_tracker_.latched_kind().value_or(CandidateKind::KEEP_OFFSET))
      .publish_latched(trajectory_to_publish->points, odom);
  }

  if (trajectory_to_publish) {
    status.published_points = trajectory_to_publish->points.size();
    auto published = *trajectory_to_publish;
    published.header.stamp = now();
    if (published.header.frame_id.empty()) {
      published.header.frame_id = odom.header.frame_id;
    }
    pub_trajectory_->publish(published);
  }

  status.is_latched = trajectory_latcher_.is_latched();
  status.has_latest_candidate = trajectory_latcher_.has_latest_candidate();
  status.latched_profile = InLaneStopTrigger::PROFILE_UNKNOWN;
  if (const auto latched_profile = trajectory_latcher_.latched_profile()) {
    status.latched_profile = to_trigger_profile(*latched_profile);
  }
  if (const auto latched_kind = candidate_tracker_.latched_kind()) {
    status.latched_candidate = static_cast<uint8_t>(*latched_kind);
  }
  status.cycle_time_ms = (now() - cycle_start).seconds() * 1e3;
  publish_debug_status(status);
}

InLaneMrmPlannerNode::ProfileFlags InLaneMrmPlannerNode::plan_candidates(
  const Odometry & odom, const AccelWithCovarianceStamped & accel,
  const PredictedObjects & live_objects, const std::optional<CandidateKind> forced_kind,
  DebugStatus & status)
{
  ProfileFlags planned{};

  const auto kinds = forced_kind ? std::vector<CandidateKind>{*forced_kind} : candidate_kinds_;
  const auto planned_candidates = trajectory_planner_->plan(odom, kinds);
  if (!planned_candidates || planned_candidates->empty()) {
    status.reason_code = to_reason_code(path_planner_->last_failure_code());
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Trajectory planning failed.");
    return planned;
  }
  status.plan_ok = true;

  // Shape of each candidate: EB smoother, connection path, obstacle stop and road border stop.
  // Then judge whether it stops before its first stop point with the moderate profile.
  const auto objects = objects_latcher_.objects_for_planning(live_objects);
  const auto & lanelet_map_ptr = path_planner_->route_context().lanelet_map_ptr;
  const double v0 = std::max(0.0, odom.twist.twist.linear.x);
  const auto standby_limits = velocity_planner_.profile_limits(kStandbyStopProfile);
  std::vector<Trajectory> shaped;
  std::vector<CandidateEvaluation> evaluations;
  shaped.reserve(planned_candidates->size());
  evaluations.reserve(planned_candidates->size());
  for (const auto & candidate : *planned_candidates) {
    auto traj = candidate.trajectory;
    trajectory_smoother_.smooth(traj.points, odom.pose.pose);
    // Connect ego after smoothing: the smoother moves each point by up to clearance_for_smooth and
    // would flatten a connection of a few centimeters (Phase3 step A).
    traj = trajectory_planner_->connect_to_ego(traj, odom);
    auto & candidate_modifier = modifier(candidate.kind);
    candidate_modifier.set_objects(objects);
    candidate_modifier.set_lanelet_map(lanelet_map_ptr);
    candidate_modifier.apply(traj.points, odom, accel);

    const auto stop =
      velocity_planner_.evaluate_stop(traj.points, odom, accel, kStandbyStopProfile);
    evaluations.push_back(CandidateEvaluation{candidate.kind, stop});

    const size_t i = to_index(candidate.kind);
    status.can_stop_with_target.at(i) = stop.can_stop_with_target ? 1.0F : 0.0F;
    status.required_deceleration.at(i) = static_cast<float>(stop.required_deceleration);
    if (traj.points.size() >= 2) {
      const size_t ego_idx =
        autoware::motion_utils::findNearestSegmentIndex(traj.points, odom.pose.pose.position);
      const size_t stop_idx = MrmStopVelocityPlanner::find_constraint_stop_index(traj.points)
                                .value_or(traj.points.size() - 1);
      status.max_lateral_acceleration.at(i) = static_cast<float>(max_lateral_acceleration(
        traj.points, ego_idx, stop_idx, v0, standby_limits.target_deceleration));
    }
    shaped.push_back(std::move(traj));
  }

  const size_t selected =
    TrajectorySelector::select(
      evaluations, params_.trajectory_selector.required_deceleration_tolerance)
      .value_or(0);
  const auto selected_kind = evaluations.at(selected).kind;
  status.selected_candidate = static_cast<uint8_t>(selected_kind);
  status.planned_points = shaped.at(selected).points.size();
  modifier(selected_kind).publish_planning_factor();
  publish_candidate_markers(shaped, evaluations, selected);
  if (selected_kind != last_selected_kind_) {
    RCLCPP_INFO(
      get_logger(),
      "Trajectory selector: %s -> %s (can stop with moderate: %s, required %.2f m/s^2).",
      last_selected_kind_ ? to_string(*last_selected_kind_) : "none", to_string(selected_kind),
      evaluations.at(selected).stop.can_stop_with_target ? "yes" : "no",
      evaluations.at(selected).stop.required_deceleration);
    last_selected_kind_ = selected_kind;
  }

  // Velocity profiles and validation only for the selected candidate (as many as in Phase2).
  const auto & base_traj = shaped.at(selected);
  for (const auto profile : kAllStopProfiles) {
    auto traj = base_traj;
    velocity_planner_.apply(traj.points, odom, accel, profile);

    const size_t sanitized = remove_overlap_points(traj.points, kMinPublishPointInterval);
    if (sanitized > 0) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "Removed %zu overlapping trajectory point(s) (%s).",
        sanitized, to_string(profile));
    }

    const auto validation = trajectory_validator_.validate(traj.points);
    if (profile == kStandbyStopProfile) {
      status.sanitized_points = sanitized;
      status.validation_ok = validation.ok;
      if (!validation.ok) {
        status.reason_code = to_reason_code(validation.code);
      }
    }
    if (!validation.ok) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "Trajectory validation failed (%s): %s",
        to_string(profile), validation.reason.c_str());
      continue;
    }

    traj.header.stamp = now();
    traj.header.frame_id = odom.header.frame_id;
    trajectory_latcher_.update_candidate(profile, traj);
    candidate_tracker_.on_candidate_updated(profile, selected_kind);
    planned.at(to_index(profile)) = true;
  }
  return planned;
}

void InLaneMrmPlannerNode::update_candidate_kinds()
{
  candidate_kinds_ = parse_candidate_kinds(params_.trajectory_selector.candidates);
  // lane_center relies on the connection path to start at ego; without it the candidate would start
  // at the centerline, away from ego.
  if (!params_.path_planning.path_shift.enable) {
    const auto it =
      std::find(candidate_kinds_.begin(), candidate_kinds_.end(), CandidateKind::LANE_CENTER);
    if (it != candidate_kinds_.end()) {
      candidate_kinds_.erase(it);
      RCLCPP_WARN(
        get_logger(),
        "path_planning.path_shift.enable is false; the lane_center candidate is not planned.");
    }
    if (candidate_kinds_.empty()) {
      candidate_kinds_.push_back(CandidateKind::KEEP_OFFSET);
    }
  }
}

InLaneMrmTrajectoryModifier & InLaneMrmPlannerNode::modifier(const CandidateKind kind)
{
  return trajectory_modifiers_.at(to_index(kind));
}

void InLaneMrmPlannerNode::log_latched(const StopProfile profile)
{
  const auto kind = candidate_tracker_.latched_kind();
  RCLCPP_INFO(
    get_logger(), "In-lane stop triggered; latched the %s profile (%s candidate).",
    to_string(profile), kind ? to_string(*kind) : "unknown");
}

StopProfile InLaneMrmPlannerNode::resolve_requested_profile(const InLaneStopTrigger & trigger)
{
  if (const auto profile = from_trigger_profile(trigger.profile)) {
    return *profile;
  }
  RCLCPP_ERROR_THROTTLE(
    get_logger(), *get_clock(), 5000,
    "In-lane stop trigger requested unknown profile %u; using the %s profile.",
    static_cast<unsigned>(trigger.profile), to_string(kFallbackStopProfile));
  return kFallbackStopProfile;
}

InLaneMrmPlannerNode::InputData InLaneMrmPlannerNode::take_data()
{
  InputData input_data;

  if (const auto msg = route_subscriber_->take_data()) {
    if (!msg->segments.empty()) {
      route_ptr_ = msg;
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Received empty route; ignoring.");
    }
  }
  input_data.route_ptr = route_ptr_;

  if (const auto msg = vector_map_subscriber_->take_data()) {
    lanelet_map_bin_ptr_ = msg;
  }
  input_data.lanelet_map_bin_ptr = lanelet_map_bin_ptr_;

  if (const auto msg = kinematic_state_subscriber_->take_data()) {
    odometry_ptr_ = msg;
  }
  input_data.odometry_ptr = odometry_ptr_;

  if (const auto msg = acceleration_subscriber_->take_data()) {
    acceleration_ptr_ = msg;
  }
  input_data.acceleration_ptr = acceleration_ptr_;

  if (const auto msg = objects_subscriber_->take_data()) {
    objects_ptr_ = msg;
  }
  input_data.objects_ptr = objects_ptr_;

  if (const auto msg = trigger_subscriber_->take_data()) {
    trigger_ptr_ = msg;
  }
  input_data.trigger_ptr = trigger_ptr_;

  return input_data;
}

bool InLaneMrmPlannerNode::is_data_ready(const InputData & input_data) const
{
  return input_data.lanelet_map_bin_ptr && input_data.route_ptr && input_data.odometry_ptr &&
         input_data.acceleration_ptr;
}

void InLaneMrmPlannerNode::update_params()
{
  params_ = param_listener_->get_params();
  path_planner_->update_params(params_);
  trajectory_planner_->update_params(params_);
  for (auto & trajectory_modifier : trajectory_modifiers_) {
    trajectory_modifier.update_params(params_);
  }
  update_candidate_kinds();
  velocity_planner_.update_params(params_);
  trajectory_validator_.update_params(params_);
}

// Every candidate as a line: green if it stops before its first stop point with the moderate
// profile, red if not. The selected one is drawn thicker. Markers stay at the last plan, so after
// the latch they show the candidates the latch was decided from.
void InLaneMrmPlannerNode::publish_candidate_markers(
  const std::vector<Trajectory> & candidates, const std::vector<CandidateEvaluation> & evaluations,
  const size_t selected)
{
  using visualization_msgs::msg::Marker;
  visualization_msgs::msg::MarkerArray markers;
  Marker clear;
  clear.action = Marker::DELETEALL;
  markers.markers.push_back(clear);
  const auto stamp = now();
  for (size_t i = 0; i < candidates.size() && i < evaluations.size(); ++i) {
    const auto & points = candidates.at(i).points;
    if (points.empty()) {
      continue;
    }
    const auto & evaluation = evaluations.at(i);
    const bool ok = evaluation.stop.can_stop_with_target;
    Marker line;
    line.header.frame_id = "map";
    line.header.stamp = stamp;
    line.ns = std::string{to_string(evaluation.kind)};
    line.id = 0;
    line.type = Marker::LINE_STRIP;
    line.action = Marker::ADD;
    line.pose.orientation.w = 1.0;
    line.scale.x = i == selected ? 0.4 : 0.2;
    line.color.r = ok ? 0.0F : 1.0F;
    line.color.g = ok ? 1.0F : 0.0F;
    line.color.b = 0.0F;
    line.color.a = 0.9F;
    for (const auto & point : points) {
      auto p = point.pose.position;
      p.z += 0.3;
      line.points.push_back(p);
    }
    markers.markers.push_back(line);

    Marker text;
    text.header = line.header;
    text.ns = line.ns + "/text";
    text.id = 0;
    text.type = Marker::TEXT_VIEW_FACING;
    text.action = Marker::ADD;
    text.pose.position = points.back().pose.position;
    text.pose.position.z += 2.0 + 1.5 * static_cast<double>(i);
    text.pose.orientation.w = 1.0;
    text.scale.z = 1.2;
    text.color = line.color;
    text.color.a = 1.0F;
    char buf[96];
    std::snprintf(
      buf, sizeof(buf), "%s%s %s %.2f", i == selected ? "* " : "", to_string(evaluation.kind),
      ok ? "OK" : "NG", evaluation.stop.required_deceleration);
    text.text = buf;
    markers.markers.push_back(text);
  }
  pub_debug_candidates_->publish(markers);
}

void InLaneMrmPlannerNode::publish_debug_status(const DebugStatus & status)
{
  Float32MultiArrayStamped msg;
  msg.stamp = now();
  msg.data = {
    static_cast<float>(status.reason_code),
    status.trigger_active ? 1.0F : 0.0F,
    status.is_latched ? 1.0F : 0.0F,
    status.has_latest_candidate ? 1.0F : 0.0F,
    status.data_ready ? 1.0F : 0.0F,
    status.plan_ok ? 1.0F : 0.0F,
    status.validation_ok ? 1.0F : 0.0F,
    static_cast<float>(status.planned_points),
    static_cast<float>(status.published_points),
    static_cast<float>(status.cycle_time_ms),
    static_cast<float>(status.odom_vx),
    static_cast<float>(status.sanitized_points),
    static_cast<float>(status.requested_profile),
    static_cast<float>(status.latched_profile),
    static_cast<float>(status.selected_candidate),
    static_cast<float>(status.latched_candidate),
  };
  for (const auto kind : kAllCandidateKinds) {
    const size_t i = to_index(kind);
    msg.data.push_back(status.can_stop_with_target.at(i));
    msg.data.push_back(status.required_deceleration.at(i));
    msg.data.push_back(status.max_lateral_acceleration.at(i));
  }
  pub_debug_status_->publish(msg);
}

}  // namespace autoware::in_lane_mrm_planner

#include <rclcpp_components/register_node_macro.hpp>
RCLCPP_COMPONENTS_REGISTER_NODE(autoware::in_lane_mrm_planner::InLaneMrmPlannerNode)
