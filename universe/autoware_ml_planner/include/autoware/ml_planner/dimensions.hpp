// Copyright 2025 TIER IV, Inc.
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

#ifndef AUTOWARE__ML_PLANNER__DIMENSIONS_HPP_
#define AUTOWARE__ML_PLANNER__DIMENSIONS_HPP_

#include <diffusion_planner_adapter/dimensions.hpp>

#include <array>
#include <cstdint>

namespace autoware::ml_planner
{
using ::diffusion_planner::adapter::INTERSECTION_AREA_SHAPE;
using ::diffusion_planner::adapter::LANE_TYPES_SHAPE;
using ::diffusion_planner::adapter::LANES_SHAPE;
using ::diffusion_planner::adapter::LANES_SPEED_LIMIT_SHAPE;
using ::diffusion_planner::adapter::LB_X;
using ::diffusion_planner::adapter::LB_Y;
using ::diffusion_planner::adapter::NUM_INTERSECTION_AREAS;
using ::diffusion_planner::adapter::NUM_ROAD_BORDERS;
using ::diffusion_planner::adapter::NUM_ROUTE_WAYPOINTS;
using ::diffusion_planner::adapter::NUM_SEGMENTS_IN_LANE;
using ::diffusion_planner::adapter::NUM_SEGMENTS_IN_ROUTE;
using ::diffusion_planner::adapter::NUM_STOP_LINES;
using ::diffusion_planner::adapter::RB_X;
using ::diffusion_planner::adapter::RB_Y;
using ::diffusion_planner::adapter::ROAD_BORDERS_SHAPE;
using ::diffusion_planner::adapter::ROUTE_WAYPOINT_SPACING_M;
using ::diffusion_planner::adapter::ROUTE_WAYPOINTS_SHAPE;
using ::diffusion_planner::adapter::STOP_LINES_SHAPE;

inline constexpr int64_t MAX_NUM_NEIGHBORS = 320;
inline constexpr int64_t MAX_NUM_AGENTS = MAX_NUM_NEIGHBORS + 1;  // Including ego
inline constexpr int64_t HIDDEN_DIM = 256;
inline constexpr int64_t ENCODING_TOKEN_NUM =
  MAX_NUM_NEIGHBORS + NUM_SEGMENTS_IN_LANE + NUM_SEGMENTS_IN_ROUTE + NUM_INTERSECTION_AREAS +
  NUM_STOP_LINES + NUM_ROAD_BORDERS + 3;  // goal_pose, ego_shape, ego_history
// Traffic light state encoding:
// [GREEN, AMBER, RED, UNKNOWN/no-data, WHITE or no light, is-arrow flag]
// The first five slots are a one-hot color encoding; the last slot is set
// when the decisive element is an arrow (e.g. green arrow vs. green circle).
inline constexpr int64_t TRAFFIC_LIGHT_ONE_HOT_DIM = 6;

inline constexpr int64_t EGO_AGENT_PAST_IDX_X = 0;
inline constexpr int64_t EGO_AGENT_PAST_IDX_Y = 1;
inline constexpr int64_t EGO_AGENT_PAST_IDX_COS = 2;
inline constexpr int64_t EGO_AGENT_PAST_IDX_SIN = 3;
inline constexpr int64_t EGO_AGENT_PAST_IDX_VELOCITY = 4;
inline constexpr int64_t EGO_AGENT_PAST_IDX_STEERING = 5;
inline constexpr int64_t EGO_AGENT_PAST_IDX_YAW_RATE = 6;
inline constexpr int64_t EGO_HISTORY_DIM = 7;

// Index for each field
inline constexpr int64_t X = 0;
inline constexpr int64_t Y = 1;

inline constexpr int64_t INPUT_T = 30;
inline constexpr int64_t INPUT_T_WITH_CURRENT = INPUT_T + 1;  // Including current time step
// Time window of raw message history buffers: the 31-step 0.1 s input grid
// span plus a margin for the bracketing message and stamp jitter.
inline constexpr double HISTORY_WINDOW_S = 0.1 * static_cast<double>(INPUT_T_WITH_CURRENT) + 0.5;
inline constexpr int64_t OUTPUT_T = 80;  // Output timestamp number
inline constexpr int64_t POSE_DIM = 4;   // x, y, cos(yaw), sin(yaw)
inline constexpr std::array<int64_t, 4> OUTPUT_SHAPE = {1, MAX_NUM_AGENTS, OUTPUT_T, POSE_DIM};

inline constexpr int64_t TURN_INDICATOR_OUTPUT_DISABLE = 0;
inline constexpr int64_t TURN_INDICATOR_OUTPUT_ENABLE_LEFT = 1;
inline constexpr int64_t TURN_INDICATOR_OUTPUT_ENABLE_RIGHT = 2;
inline constexpr int64_t TURN_INDICATOR_OUTPUT_DIM = 3;
inline constexpr std::array<int64_t, 2> TURN_INDICATOR_LOGIT_SHAPE = {1, TURN_INDICATOR_OUTPUT_DIM};

inline constexpr std::array<int64_t, 4> INITIAL_NOISE_SHAPE = {
  1, MAX_NUM_AGENTS, OUTPUT_T, POSE_DIM};
// Model inputs
inline constexpr std::array<int64_t, 3> EGO_HISTORY_SHAPE = {1, INPUT_T + 1, EGO_HISTORY_DIM};
inline constexpr std::array<int64_t, 4> NEIGHBOR_SHAPE = {
  1, MAX_NUM_NEIGHBORS, INPUT_T + 1, POSE_DIM};
inline constexpr std::array<int64_t, 3> AGENT_SHAPE_SHAPE = {1, MAX_NUM_NEIGHBORS, 2};
inline constexpr std::array<int64_t, 3> AGENT_LABEL_SHAPE = {1, MAX_NUM_NEIGHBORS, 3};
inline constexpr std::array<int64_t, 2> GOAL_POSE_SHAPE = {1, POSE_DIM};
// ego_shape: [base_link_to_front, vehicle_length, vehicle_width, wheel_base]
inline constexpr int64_t EGO_SHAPE_DIM = 4;
inline constexpr std::array<int64_t, 2> EGO_SHAPE_SHAPE = {1, EGO_SHAPE_DIM};
inline constexpr std::array<int64_t, 2> TURN_INDICATORS_SHAPE = {1, INPUT_T + 1};
// Per-segment history of the associated traffic light state
inline constexpr std::array<int64_t, 4> LANE_TRAFFIC_LIGHT_PAST_SHAPE = {
  1, NUM_SEGMENTS_IN_LANE, INPUT_T + 1, TRAFFIC_LIGHT_ONE_HOT_DIM};
inline constexpr std::array<int64_t, 4> LANE_TRAFFIC_LIGHT_FUTURE_SHAPE = {
  1, NUM_SEGMENTS_IN_LANE, OUTPUT_T, TRAFFIC_LIGHT_ONE_HOT_DIM};

inline constexpr float POSITION_SCALE = 50.0F;
inline constexpr float SPEED_SCALE = 15.0F;
inline constexpr float VEHICLE_SHAPE_SCALE = 10.0F;
}  // namespace autoware::ml_planner
#endif  // AUTOWARE__ML_PLANNER__DIMENSIONS_HPP_
