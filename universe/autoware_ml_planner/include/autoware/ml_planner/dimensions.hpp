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

namespace autoware::ml_planner
{
using ::diffusion_planner::adapter::AGENT_LABEL_SHAPE;
using ::diffusion_planner::adapter::AGENT_SHAPE_SHAPE;
using ::diffusion_planner::adapter::EGO_AGENT_PAST_IDX_VELOCITY;
using ::diffusion_planner::adapter::EGO_HISTORY_SHAPE;
using ::diffusion_planner::adapter::EGO_SHAPE_SHAPE;
using ::diffusion_planner::adapter::GOAL_POSE_SHAPE;
using ::diffusion_planner::adapter::HISTORY_WINDOW_S;
using ::diffusion_planner::adapter::INITIAL_NOISE_SHAPE;
using ::diffusion_planner::adapter::INTERSECTION_AREA_SHAPE;
using ::diffusion_planner::adapter::LANE_TRAFFIC_LIGHT_FUTURE_SHAPE;
using ::diffusion_planner::adapter::LANE_TRAFFIC_LIGHT_PAST_SHAPE;
using ::diffusion_planner::adapter::LANE_TYPES_SHAPE;
using ::diffusion_planner::adapter::LANES_SHAPE;
using ::diffusion_planner::adapter::LANES_SPEED_LIMIT_SHAPE;
using ::diffusion_planner::adapter::LB_X;
using ::diffusion_planner::adapter::LB_Y;
using ::diffusion_planner::adapter::MAX_NUM_AGENTS;
using ::diffusion_planner::adapter::MAX_NUM_NEIGHBORS;
using ::diffusion_planner::adapter::NEIGHBOR_SHAPE;
using ::diffusion_planner::adapter::NUM_ROUTE_WAYPOINTS;
using ::diffusion_planner::adapter::NUM_SEGMENTS_IN_ROUTE;
using ::diffusion_planner::adapter::OUTPUT_SHAPE;
using ::diffusion_planner::adapter::OUTPUT_T;
using ::diffusion_planner::adapter::POSE_DIM;
using ::diffusion_planner::adapter::POSITION_SCALE;
using ::diffusion_planner::adapter::RB_X;
using ::diffusion_planner::adapter::RB_Y;
using ::diffusion_planner::adapter::ROAD_BORDERS_SHAPE;
using ::diffusion_planner::adapter::ROUTE_WAYPOINTS_SHAPE;
using ::diffusion_planner::adapter::STOP_LINES_SHAPE;
using ::diffusion_planner::adapter::TURN_INDICATOR_LOGIT_SHAPE;
using ::diffusion_planner::adapter::TURN_INDICATOR_OUTPUT_DIM;
using ::diffusion_planner::adapter::TURN_INDICATOR_OUTPUT_DISABLE;
using ::diffusion_planner::adapter::TURN_INDICATOR_OUTPUT_ENABLE_LEFT;
using ::diffusion_planner::adapter::TURN_INDICATORS_SHAPE;
using ::diffusion_planner::adapter::X;
using ::diffusion_planner::adapter::Y;
}  // namespace autoware::ml_planner
#endif  // AUTOWARE__ML_PLANNER__DIMENSIONS_HPP_
