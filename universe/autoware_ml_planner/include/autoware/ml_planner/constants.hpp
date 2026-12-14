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

#ifndef AUTOWARE__ML_PLANNER__CONSTANTS_HPP_
#define AUTOWARE__ML_PLANNER__CONSTANTS_HPP_

#include <cmath>
#include <cstdint>

namespace autoware::ml_planner::constants
{

// Velocity thresholds
constexpr float MOVING_VELOCITY_THRESHOLD_MPS = 0.2f;

// Time constants
constexpr double PREDICTION_TIME_STEP_S = 0.1;
constexpr int LOG_THROTTLE_INTERVAL_MS = 5000;

// Geometric constants
constexpr double LANE_MASK_RANGE_M = 100.0;
constexpr double MAX_ROUTE_SEGMENT_YAW_DIFF_RAD = M_PI / 3.0;
// A map element is on another level than the ego (an overpass or an underpass) and is not an
// input when its point closest to the ego, in the ego frame, is higher or lower than the ego by
// more than MAX_SAME_LEVEL_HEIGHT_DIFF_M plus SAME_LEVEL_HEIGHT_DIFF_PER_DISTANCE times its
// horizontal distance. Levels of a grade separation differ by 5.5 m or more (4.5 m clearance), and
// the distance term allows for a 5% change of grade on the ego's own road. On 2,699 frames of 16
// sites this leaves out 0.1-0.6% of the lanelets within 150 m, all 6.4 m or more above or below.
constexpr double MAX_SAME_LEVEL_HEIGHT_DIFF_M = 4.0;
constexpr double SAME_LEVEL_HEIGHT_DIFF_PER_DISTANCE = 0.05;
// Lane and route segments, intersection areas, stop lines and road borders are kept when a
// point lies within this box in the ego frame: LANE_MASK_BACKWARD_M behind to
// LANE_MASK_FORWARD_M ahead, and LANE_MASK_RANGE_M to either side.
constexpr double LANE_MASK_BACKWARD_M = 50.0;
constexpr double LANE_MASK_FORWARD_M = 150.0;
// Lanelets whose centerline is longer than this are split into consecutive lane segments of
// equal length, so a long lanelet keeps a fine point spacing in the fixed-size lane tensors.
constexpr double LANE_SEGMENT_MAX_LENGTH_M = 40.0;
// Maximum distance between consecutive road border points; longer gaps are divided evenly by
// linear interpolation. Original points are always kept. A road border piece of
// POINTS_PER_ROAD_BORDER points is at most (POINTS_PER_ROAD_BORDER - 1) * this long.
constexpr double ROAD_BORDER_MAX_STEP_M = 2.5;
// Route subgoal (preprocessing/items/route_subgoal.hpp): the route input of the model is the point
// this far along the route ahead of the ego. It must equal the value the model was trained with.
constexpr double ROUTE_SUBGOAL_DISTANCE_M = 50.0;
// Current-lane path (preprocessing/items/current_lane_path.hpp): where earlier drives passed
// through the ego's position, the route subgoal is taken from their median path and not from the
// route waypoints. All values must equal the ones the model's training data was built with.
// Distance between the stored track points of a drive.
constexpr double LANE_TRACK_POINT_SPACING_M = 2.0;
// A stored drive is in the ego's lane when it has a point this near to the ego, with a heading
// this near to the ego's, on the way to a goal this near to the ego's goal.
constexpr double CURRENT_LANE_RADIUS_M = 1.0;
constexpr double CURRENT_LANE_HEADING_RAD = 30.0 * M_PI / 180.0;
constexpr double CURRENT_LANE_SAME_GOAL_M = 30.0;
// A path, and each of its points, needs this many drives.
constexpr int64_t CURRENT_LANE_MIN_DRIVES = 3;
// Path points: this far apart, from POINTS_BEHIND points behind the ego's place to POINTS_AHEAD
// ahead of it. The path is used when at least MIN_POINTS_AHEAD points lie ahead of the ego.
constexpr double CURRENT_LANE_PATH_STEP_M = 5.0;
constexpr int64_t CURRENT_LANE_PATH_POINTS_BEHIND = 2;
constexpr int64_t CURRENT_LANE_PATH_POINTS_AHEAD = 16;
constexpr int64_t CURRENT_LANE_PATH_POINTS =
  CURRENT_LANE_PATH_POINTS_BEHIND + 1 + CURRENT_LANE_PATH_POINTS_AHEAD;
constexpr int64_t CURRENT_LANE_PATH_MIN_POINTS_AHEAD = 11;

}  // namespace autoware::ml_planner::constants

#endif  // AUTOWARE__ML_PLANNER__CONSTANTS_HPP_
