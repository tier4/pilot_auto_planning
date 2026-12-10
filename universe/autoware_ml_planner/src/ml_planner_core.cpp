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

#include "autoware/ml_planner/ml_planner_core.hpp"

#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/inference/initial_noise.hpp"
#include "autoware/ml_planner/inference/single_step_inference.hpp"
#include "autoware/ml_planner/postprocessing/postprocessing_utils.hpp"
#include "autoware/ml_planner/utils/utils.hpp"

#include <diffusion_planner_adapter/scene_input_builder.hpp>

#ifdef AUTOWARE_ML_PLANNER_USE_ONNXRUNTIME
#include "autoware/ml_planner/inference/onnxruntime_inference.hpp"
#endif

#include <autoware_utils_uuid/uuid_helper.hpp>

#include <autoware_internal_planning_msgs/msg/candidate_trajectory.hpp>
#include <autoware_internal_planning_msgs/msg/generator_info.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace autoware::ml_planner
{
namespace
{
// The node's runtime timeout may tighten the SDK profile. Mask only this
// consumer's view; Array handles retain the original data and source masks.
void apply_traffic_light_timeout(t4scene::T4Scene & scene, const double timeout_s)
{
  if (!scene.traffic_lights || !scene.traffic_lights->values.element_colors) {
    return;
  }
  auto & signals = *scene.traffic_lights;
  auto & values = signals.values;
  if (!values.element_offsets) {
    return;
  }
  std::vector<uint8_t> missing(values.element_colors->size());
  for (size_t i = 0; i < missing.size(); ++i) {
    missing[i] = values.element_colors->masked(i);
  }
  for (size_t row = 0; row < scene.timestamps_ns.size(); ++row) {
    const auto batch_stamp = signals.timestamps_ns ? signals.timestamps_ns->get(row) : std::nullopt;
    for (auto group = signals.group_offsets.at(row); group < signals.group_offsets.at(row + 1);
         ++group) {
      for (auto i = values.element_offsets->at(group); i < values.element_offsets->at(group + 1);
           ++i) {
        auto stamp =
          values.element_timestamps_ns ? values.element_timestamps_ns->get(i) : std::nullopt;
        if (!stamp) {
          stamp = batch_stamp;
        }
        const auto time = scene.timestamps_ns.at(row);
        if (!stamp || *stamp > time || static_cast<double>(time - *stamp) > timeout_s * 1e9) {
          missing.at(i) = 1;
        }
      }
    }
  }
  values.element_colors->set_mask(std::move(missing));
}

#ifdef AUTOWARE_ML_PLANNER_USE_ACADOS
bool optimization_params_changed(
  const optimization::TrajectoryOptimizationParams & lhs,
  const optimization::TrajectoryOptimizationParams & rhs)
{
  return lhs.enable != rhs.enable || lhs.weight_longitudinal != rhs.weight_longitudinal ||
         lhs.weight_lateral != rhs.weight_lateral || lhs.weight_yaw != rhs.weight_yaw ||
         lhs.weight_velocity != rhs.weight_velocity ||
         lhs.weight_steering_angle != rhs.weight_steering_angle ||
         lhs.weight_acceleration != rhs.weight_acceleration || lhs.weight_jerk != rhs.weight_jerk ||
         lhs.weight_steering_rate != rhs.weight_steering_rate ||
         lhs.terminal_weight_scale != rhs.terminal_weight_scale ||
         lhs.goal.weight_longitudinal != rhs.goal.weight_longitudinal ||
         lhs.goal.weight_lateral != rhs.goal.weight_lateral ||
         lhs.goal.weight_yaw != rhs.goal.weight_yaw ||
         lhs.goal.weight_velocity != rhs.goal.weight_velocity ||
         lhs.goal.snap_distance_m != rhs.goal.snap_distance_m ||
         lhs.goal.unlatch_horizon_s != rhs.goal.unlatch_horizon_s ||
         lhs.goal.unlatch_min_speed_mps != rhs.goal.unlatch_min_speed_mps ||
         lhs.min_velocity_mps != rhs.min_velocity_mps ||
         lhs.max_velocity_mps != rhs.max_velocity_mps ||
         lhs.min_acceleration_mps2 != rhs.min_acceleration_mps2 ||
         lhs.max_acceleration_mps2 != rhs.max_acceleration_mps2 ||
         lhs.min_jerk_mps3 != rhs.min_jerk_mps3 || lhs.max_jerk_mps3 != rhs.max_jerk_mps3 ||
         lhs.max_steering_rate_rps != rhs.max_steering_rate_rps ||
         lhs.max_lateral_acceleration_mps2 != rhs.max_lateral_acceleration_mps2 ||
         lhs.max_sqp_iterations != rhs.max_sqp_iterations ||
         lhs.temporal_consistency.enable != rhs.temporal_consistency.enable ||
         lhs.temporal_consistency.weight_longitudinal !=
           rhs.temporal_consistency.weight_longitudinal ||
         lhs.temporal_consistency.weight_lateral != rhs.temporal_consistency.weight_lateral ||
         lhs.temporal_consistency.weight_yaw != rhs.temporal_consistency.weight_yaw ||
         lhs.temporal_consistency.weight_velocity != rhs.temporal_consistency.weight_velocity ||
         lhs.temporal_consistency.decay_time_constant_s !=
           rhs.temporal_consistency.decay_time_constant_s ||
         lhs.temporal_consistency.far_weight_ratio != rhs.temporal_consistency.far_weight_ratio;
}
#endif

bool road_border_avoidance_params_changed(
  const postprocess::RoadBorderAvoidanceParams & lhs,
  const postprocess::RoadBorderAvoidanceParams & rhs)
{
  return lhs.enable != rhs.enable || lhs.start_time_s != rhs.start_time_s ||
         lhs.footprint_margin_m != rhs.footprint_margin_m ||
         lhs.search_radius_m != rhs.search_radius_m || lhs.shift_step_m != rhs.shift_step_m ||
         lhs.max_lateral_shift_m != rhs.max_lateral_shift_m ||
         lhs.propagate_shift != rhs.propagate_shift;
}
}  // namespace

#ifdef AUTOWARE_ML_PLANNER_USE_ONNXRUNTIME
namespace
{
bool is_onnxruntime_backend(const std::string & backend)
{
  return backend == "ort_cpu" || backend == "ort_cuda" || backend == "ort_tensorrt";
}

std::string onnxruntime_execution_provider_from_backend(const std::string & backend)
{
  if (backend == "ort_cpu") {
    return "cpu";
  }
  if (backend == "ort_cuda") {
    return "cuda";
  }
  if (backend == "ort_tensorrt") {
    return "tensorrt";
  }
  throw std::invalid_argument(
    "Unsupported model.backend '" + backend +
    "'. Expected 'tensorrt', 'ort_cpu', 'ort_cuda', or 'ort_tensorrt'.");
}
}  // namespace
#endif

MLPlannerCore::MLPlannerCore(const MLPlannerParams & params, const VehicleInfo & vehicle_info)
: params_(params), vehicle_info_(vehicle_info)
{
  if (
    params_.batch_size < 1 || params_.batch_size > 2 ||
    params_.noise_scale_list.size() != static_cast<size_t>(params_.batch_size)) {
    throw std::invalid_argument(
      "batch_size must be 1 or 2 and noise_scale must contain exactly batch_size values");
  }
#ifdef AUTOWARE_ML_PLANNER_USE_ACADOS
  if (params_.trajectory_optimization.enable) {
    trajectory_optimizer_ = std::make_unique<optimization::TrajectoryOptimizer>(
      params_.trajectory_optimization, vehicle_info, static_cast<size_t>(params_.batch_size));
  }
#endif
  if (params_.road_border_avoidance.enable) {
    road_border_avoidance_ = std::make_unique<postprocess::RoadBorderAvoidance>(
      params_.road_border_avoidance, vehicle_info);
  }
}

void MLPlannerCore::resolve_model_paths()
{
  const std::filesystem::path base_dir(params_.base_model_directory);
  params_.model_path = (base_dir / params_.onnx_model_filename).string();
}

void MLPlannerCore::load_model()
{
  resolve_model_paths();
  ml_planner_inference_.reset();
  if (params_.backend == "tensorrt") {
    ml_planner_inference_ = std::make_unique<SingleStepInference>(
      params_.model_path, params_.plugins_path, params_.batch_size, params_.trt_precision,
      params_.use_cuda_graph);
#ifdef AUTOWARE_ML_PLANNER_USE_ONNXRUNTIME
  } else if (is_onnxruntime_backend(params_.backend)) {
    ml_planner_inference_ = std::make_unique<OnnxruntimeSingleStepInference>(
      params_.model_path, onnxruntime_execution_provider_from_backend(params_.backend),
      params_.plugins_path);
#endif
  } else {
    throw std::invalid_argument(
      "Unsupported model.backend '" + params_.backend +
      "'. ONNX Runtime support is not available in this build.");
  }
}

void MLPlannerCore::update_params(const MLPlannerParams & params)
{
  if (
    params.batch_size < 1 || params.batch_size > 2 ||
    params.noise_scale_list.size() != static_cast<size_t>(params.batch_size)) {
    throw std::invalid_argument(
      "batch_size must be 1 or 2 and noise_scale must contain exactly batch_size values");
  }
#ifdef AUTOWARE_ML_PLANNER_USE_ACADOS
  const bool rebuild_optimizer =
    params.batch_size != params_.batch_size ||
    optimization_params_changed(params.trajectory_optimization, params_.trajectory_optimization);
#endif
  const bool rebuild_avoidance = road_border_avoidance_params_changed(
    params.road_border_avoidance, params_.road_border_avoidance);

  params_ = params;

#ifdef AUTOWARE_ML_PLANNER_USE_ACADOS
  if (rebuild_optimizer) {
    trajectory_optimizer_.reset();
    if (params_.trajectory_optimization.enable) {
      trajectory_optimizer_ = std::make_unique<optimization::TrajectoryOptimizer>(
        params_.trajectory_optimization, vehicle_info_, static_cast<size_t>(params_.batch_size));
    }
  }
#endif

  if (rebuild_avoidance) {
    road_border_avoidance_.reset();
    if (params_.road_border_avoidance.enable) {
      road_border_avoidance_ = std::make_unique<postprocess::RoadBorderAvoidance>(
        params_.road_border_avoidance, vehicle_info_);
      if (lanelet_map_ptr_) {
        road_border_avoidance_->set_map(*lanelet_map_ptr_);
      }
    }
  }
}

void MLPlannerCore::set_map(const std::shared_ptr<const lanelet::LaneletMap> & lanelet_map_ptr)
{
  lanelet_map_ptr_ = lanelet_map_ptr;
  lane_segment_context_ = ::diffusion_planner::adapter::build_map_context(lanelet_map_ptr);
  if (road_border_avoidance_ && lanelet_map_ptr) {
    road_border_avoidance_->set_map(*lanelet_map_ptr);
  }
}

tl::expected<TensorMap, std::string> MLPlannerCore::create_input_data(
  const t4scene::T4Scene & scene, Odometry::ConstSharedPtr odometry,
  const TrackedObjects & tracked_objects, LaneletRoute::ConstSharedPtr route)
{
  if (!lane_segment_context_) {
    return tl::unexpected(std::string{"Map context is unavailable"});
  }

  auto model_scene = scene;
  apply_traffic_light_timeout(model_scene, params_.traffic_light_group_msg_timeout_seconds);
  ::diffusion_planner::adapter::BuilderParam builder_param;
  builder_param.route_type = params_.route_type;
  auto input = ::diffusion_planner::adapter::build_scene_input(
    model_scene, *lane_segment_context_, builder_param);
  if (!input) {
    return tl::unexpected(input.error());
  }

  // The SDK keeps the track ID but does not retain ROS covariances or existence
  // probabilities. Use the original batch only to populate PredictedObjects.
  std::unordered_map<std::string, const autoware_perception_msgs::msg::TrackedObject *> by_id;
  for (const auto & object : tracked_objects.objects) {
    by_id.emplace(autoware_utils_uuid::to_hex_string(object.object_id), &object);
  }
  std::vector<TrackedObject> selected;
  selected.reserve(input->selected_track_ids.size());
  for (auto track_id : input->selected_track_ids) {
    track_id.erase(std::remove(track_id.begin(), track_id.end(), '-'), track_id.end());
    const auto found = by_id.find(track_id);
    if (found == by_id.end()) {
      return tl::unexpected(std::string{"No source object for selected track " + track_id});
    }
    selected.push_back(*found->second);
  }

  odometry_ = std::move(odometry);
  route_ptr_ = std::move(route);
  first_traffic_light_on_route_ = select_first_traffic_light_on_route(model_scene);
  selected_agents_ = std::move(selected);
  ego_to_map_ = input->ego_to_map;
  const auto & single_input_data_map = input->tensors;

  // Replicate for batch
  TensorMap input_data_map;
  for (auto & [key, value] : single_input_data_map) {
    input_data_map[key] = utils::replicate_for_batch(value, params_.batch_size);
  }

  // Initial Gaussian noise for the sampler embedded in the ONNX graph.
  input_data_map["initial_noise"] = create_initial_noise(params_.noise_scale_list);

  return input_data_map;
}

rclcpp::Time MLPlannerCore::frame_time() const
{
  return rclcpp::Time(odometry_->header.stamp);
}

InferenceResult MLPlannerCore::run_inference(const TensorMap & input_data_map)
{
  if (!ml_planner_inference_) {
    return tl::unexpected(std::string{"Model not loaded"});
  }
  return ml_planner_inference_->infer(input_data_map);
}

PlannerOutput MLPlannerCore::create_planner_output(
  const InferenceOutput & inference_output, const rclcpp::Time & timestamp,
  const UUID & generator_uuid, const double current_steering_angle_rad,
  const double current_acceleration_mps2)
{
  const Odometry & kinematic_state = *odometry_;

  const auto & raw_predictions = inference_output.trajectory;
  const auto & turn_indicator_logits = inference_output.turn_indicator_logits;
  const auto expected_logits_size =
    static_cast<size_t>(params_.batch_size * TURN_INDICATOR_OUTPUT_DIM);
  if (turn_indicator_logits.size() != expected_logits_size) {
    throw std::runtime_error(
      "turn_indicator_logits size mismatch: expected " + std::to_string(expected_logits_size) +
      ", got " + std::to_string(turn_indicator_logits.size()));
  }
  const std::vector<float> denormalized_predictions =
    inference_output.is_denormalized ? raw_predictions
                                     : postprocess::denormalize_prediction(raw_predictions);

  const auto agent_poses = postprocess::parse_predictions(denormalized_predictions, ego_to_map_);

  PlannerOutput output;
  // Trajectory and CandidateTrajectories
  for (int i = 0; i < params_.batch_size; i++) {
    auto trajectory = postprocess::create_ego_trajectory(
      agent_poses, timestamp, kinematic_state.pose.pose.position, i);

    if (i == 0) {
      // Keep the untouched model output for the debug topics.
      output.raw_trajectory = trajectory;
    }

    if (road_border_avoidance_) {
      auto avoidance_result = road_border_avoidance_->adjust(trajectory, kinematic_state.pose.pose);
      if (i == 0) {
        output.avoidance_debug.active = true;
        output.avoidance_debug.shifted_points =
          static_cast<int>(avoidance_result.num_shifted_points);
        output.avoidance_debug.unresolved_points =
          static_cast<int>(avoidance_result.num_unresolved_points);
        output.avoidance_adjusted_trajectory = avoidance_result.trajectory;
      }
      trajectory = std::move(avoidance_result.trajectory);
    }

    // A candidate whose optimization failed is dropped entirely rather than falling back to
    // the raw model output (see PlannerOutput::trajectory).
    bool optimization_failed = false;

#ifdef AUTOWARE_ML_PLANNER_USE_ACADOS
    if (trajectory_optimizer_) {
      std::optional<geometry_msgs::msg::Pose> goal_pose;
      if (route_ptr_) {
        goal_pose = route_ptr_->goal_pose;
      }
      auto optimization_result = trajectory_optimizer_->optimize(
        trajectory, kinematic_state, current_steering_angle_rad, current_acceleration_mps2,
        static_cast<size_t>(i), goal_pose);
      if (i == 0) {
        output.optimization_debug.attempted = true;
        output.optimization_debug.optimized = optimization_result.optimized;
        output.optimization_debug.solver_status = optimization_result.solver_status;
        output.optimization_debug.solve_time_ms = optimization_result.solve_time_ms;
      }
      optimization_failed = !optimization_result.optimized;
      trajectory = std::move(optimization_result.trajectory);
    }
#else
    (void)current_steering_angle_rad;
    (void)current_acceleration_mps2;
#endif

    // cppcheck-suppress knownConditionTrueFalse ; only set when built with acados
    if (optimization_failed) {
      continue;
    }

    if (params_.stop_point_fixing.enable) {
      if (i == 0) {
        output.pre_stop_fixing_trajectory = trajectory;
      }
      postprocess::fix_stop_points(trajectory, params_.stop_point_fixing);
    }

    if (i == 0) {
      // Use the first trajectory as the main output trajectory
      output.trajectory = trajectory;
    }

    // TurnIndicatorsCommand
    const auto logits_begin =
      turn_indicator_logits.begin() + static_cast<std::ptrdiff_t>(i * TURN_INDICATOR_OUTPUT_DIM);
    const std::vector<float> batch_logits(logits_begin, logits_begin + TURN_INDICATOR_OUTPUT_DIM);
    if (!std::all_of(batch_logits.begin(), batch_logits.end(), [](const float value) {
          return std::isfinite(value);
        })) {
      throw std::runtime_error("turn_indicator_logits contains a non-finite value");
    }
    const auto selected_class = static_cast<uint8_t>(std::distance(
      batch_logits.begin(), std::max_element(batch_logits.begin(), batch_logits.end())));
    TurnIndicatorsCommand turn_indicators_command;
    turn_indicators_command.stamp = timestamp;
    if (selected_class == TURN_INDICATOR_OUTPUT_DISABLE) {
      turn_indicators_command.command = TurnIndicatorsCommand::DISABLE;
    } else if (selected_class == TURN_INDICATOR_OUTPUT_ENABLE_LEFT) {
      turn_indicators_command.command = TurnIndicatorsCommand::ENABLE_LEFT;
    } else {
      turn_indicators_command.command = TurnIndicatorsCommand::ENABLE_RIGHT;
    }

    if (i == 0) {
      // Publish the first trajectory's command on the standalone turn indicator topic.
      turn_indicators_command.command = turn_indicator_hold_.apply(
        turn_indicators_command.command, timestamp, params_.turn_indicator_hold_duration_sec);
      output.turn_indicators_command = turn_indicators_command;
    }

    autoware_internal_planning_msgs::msg::CandidateTrajectory candidate_trajectory;
    candidate_trajectory.header = trajectory.header;
    candidate_trajectory.generator_id = generator_uuid;
    candidate_trajectory.points = trajectory.points;
    candidate_trajectory.turn_indicators_command = turn_indicators_command;

    std_msgs::msg::String generator_name_msg;
    generator_name_msg.data = std::string("MLPlanner_batch_") + std::to_string(i);

    autoware_internal_planning_msgs::msg::GeneratorInfo generator_info;
    generator_info.generator_id = generator_uuid;
    generator_info.generator_name = generator_name_msg;

    output.candidate_trajectories.candidate_trajectories.push_back(candidate_trajectory);
    output.candidate_trajectories.generator_info.push_back(generator_info);
  }

  // PredictedObjects
  // Use the first prediction as the main predicted objects
  constexpr int64_t batch_idx = 0;
  output.predicted_objects =
    postprocess::create_predicted_objects(agent_poses, selected_agents_, timestamp, batch_idx);

  return output;
}

autoware_perception_msgs::msg::TrafficLightGroup MLPlannerCore::get_first_traffic_light_on_route()
  const
{
  return first_traffic_light_on_route_;
}

autoware_perception_msgs::msg::TrafficLightGroup MLPlannerCore::select_first_traffic_light_on_route(
  const t4scene::T4Scene & scene) const
{
  using autoware_perception_msgs::msg::TrafficLightGroup;
  if (!lane_segment_context_ || !route_ptr_ || !odometry_) {
    return TrafficLightGroup{};
  }

  const geometry_msgs::msg::Pose & pose_center = odometry_->pose.pose;

  const double center_x = pose_center.position.x;
  const double center_y = pose_center.position.y;
  const double center_yaw = utils::yaw_from_quaternion(pose_center.orientation);

  const Eigen::Matrix4d map_to_ego_transform = utils::inverse(utils::pose_to_matrix4d(pose_center));

  const auto segment_indices = lane_segment_context_->select_route_segment_indices(
    utils::preferred_lane_ids(*route_ptr_), map_to_ego_transform, center_x, center_y, center_yaw,
    NUM_SEGMENTS_IN_ROUTE);

  for (const auto & entry : lane_segment_context_->get_traffic_light_ids(segment_indices)) {
    const auto light_id = entry.first;
    if (light_id == ::diffusion_planner::adapter::LaneSegment::TRAFFIC_LIGHT_ID_NONE) {
      continue;
    }
    TrafficLightGroup result;
    result.traffic_light_group_id = light_id;
    const auto row = scene.current_index;
    const auto & signals = scene.traffic_lights;
    if (
      signals && signals->available.at(row) && signals->values.group_ids &&
      signals->values.element_offsets) {
      const auto & values = signals->values;
      const auto first_group = signals->group_offsets.at(row);
      const auto last_group = signals->group_offsets.at(row + 1);
      for (auto group = first_group; group < last_group; ++group) {
        if (values.group_ids->at(group) != light_id) {
          continue;
        }
        for (auto i = values.element_offsets->at(group); i < values.element_offsets->at(group + 1);
             ++i) {
          const auto get = [i](const auto & column) {
            return column ? column->get(i) : decltype(column->get(i)){};
          };
          if (!get(values.element_colors)) {
            continue;
          }
          auto & element = result.elements.emplace_back();
          element.color = static_cast<uint8_t>(get(values.element_colors).value_or(0));
          element.shape = static_cast<uint8_t>(get(values.element_shapes).value_or(0));
          element.status = static_cast<uint8_t>(get(values.element_statuses).value_or(0));
          element.confidence = static_cast<float>(get(values.element_confidences).value_or(0.0));
        }
        break;
      }
    }
    if (result.elements.empty()) {
      result.elements.emplace_back();
    }
    return result;
  }

  return TrafficLightGroup{};
}

int64_t MLPlannerCore::count_valid_elements(
  const TensorMap & input_data_map, const std::string & data_key) const
{
  const int64_t batch_idx = 0;

  if (data_key == "lanes") {
    return postprocess::count_valid_elements(
      input_data_map.at("lanes"), LANES_SHAPE[1], LANES_SHAPE[2], LANES_SHAPE[3], batch_idx);
  } else if (data_key == "route_waypoints") {
    return postprocess::count_valid_elements(
      input_data_map.at("route_waypoints"), ROUTE_WAYPOINTS_SHAPE[1], 1, ROUTE_WAYPOINTS_SHAPE[2],
      batch_idx);
  } else if (data_key == "intersection_area") {
    return postprocess::count_valid_elements(
      input_data_map.at("intersection_area"), INTERSECTION_AREA_SHAPE[1],
      INTERSECTION_AREA_SHAPE[2], INTERSECTION_AREA_SHAPE[3], batch_idx);
  } else if (data_key == "stop_lines") {
    return postprocess::count_valid_elements(
      input_data_map.at("stop_lines"), STOP_LINES_SHAPE[1], STOP_LINES_SHAPE[2],
      STOP_LINES_SHAPE[3], batch_idx);
  } else if (data_key == "road_borders") {
    return postprocess::count_valid_elements(
      input_data_map.at("road_borders"), ROAD_BORDERS_SHAPE[1], ROAD_BORDERS_SHAPE[2],
      ROAD_BORDERS_SHAPE[3], batch_idx);
  } else if (data_key == "neighbor_agents_past") {
    return postprocess::count_valid_elements(
      input_data_map.at("neighbor_agents_past"), NEIGHBOR_SHAPE[1], NEIGHBOR_SHAPE[2],
      NEIGHBOR_SHAPE[3], batch_idx);
  }

  throw std::invalid_argument("Unknown data_key '" + data_key + "' in count_valid_elements()");
}

}  // namespace autoware::ml_planner
