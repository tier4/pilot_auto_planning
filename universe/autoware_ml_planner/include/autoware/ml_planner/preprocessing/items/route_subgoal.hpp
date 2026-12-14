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

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_SUBGOAL_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_SUBGOAL_HPP_

#include <xtensor/xarray.hpp>

namespace autoware::ml_planner::preprocess
{

/**
 * @brief Build the route subgoal of one frame from its route waypoints.
 *
 * The subgoal is the point constants::ROUTE_SUBGOAL_DISTANCE_M of arc length along the line
 * through the route waypoints, counted from the place of that line nearest to the ego. When
 * the route ends before that, it is the last waypoint. This is the same rule as the training
 * transform of the model, so both must change together.
 *
 * @param route_waypoints (NUM_ROUTE_WAYPOINTS, POSE_DIM) x, y, cos, sin in the ego frame, in
 * meters; all-zero rows lie past the route end.
 * @return (NUM_ROUTE_SUBGOALS, ROUTE_SUBGOAL_DIM) x, y in the ego frame, in meters; zero for
 * a frame without a route waypoint.
 */
xt::xarray<float> create_route_subgoal(const xt::xarray<float> & route_waypoints);

}  // namespace autoware::ml_planner::preprocess

#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__ITEMS__ROUTE_SUBGOAL_HPP_
