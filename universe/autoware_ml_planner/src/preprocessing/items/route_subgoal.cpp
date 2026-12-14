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

#include "autoware/ml_planner/preprocessing/items/route_subgoal.hpp"

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace autoware::ml_planner::preprocess
{
namespace
{
constexpr double min_length_m = 1e-6;

bool is_zero_row(const float * row, const int64_t size)
{
  for (int64_t i = 0; i < size; ++i) {
    if (row[i] != 0.0F) {
      return false;
    }
  }
  return true;
}
}  // namespace

xt::xarray<float> create_route_subgoal(const xt::xarray<float> & route_waypoints)
{
  if (route_waypoints.size() % POSE_DIM != 0) {
    throw std::invalid_argument("create_route_subgoal: unexpected tensor size");
  }
  xt::xarray<float> subgoal = xt::zeros<float>(
    {static_cast<size_t>(NUM_ROUTE_SUBGOALS), static_cast<size_t>(ROUTE_SUBGOAL_DIM)});

  // The waypoints of the route: all-zero rows lie past its end
  std::vector<double> xs;
  std::vector<double> ys;
  for (size_t row = 0; row + POSE_DIM <= route_waypoints.size(); row += POSE_DIM) {
    const float * waypoint = route_waypoints.data() + row;
    if (!is_zero_row(waypoint, POSE_DIM)) {
      xs.push_back(static_cast<double>(waypoint[X]));
      ys.push_back(static_cast<double>(waypoint[Y]));
    }
  }
  if (xs.empty()) {
    return subgoal;
  }
  if (xs.size() == 1) {
    subgoal(0, X) = static_cast<float>(xs.front());
    subgoal(0, Y) = static_cast<float>(ys.front());
    return subgoal;
  }

  // The place on the route nearest to the ego, as a distance along the route
  const size_t num_parts = xs.size() - 1;
  double nearest = std::numeric_limits<double>::infinity();
  double start = 0.0;
  double travelled = 0.0;
  for (size_t i = 0; i < num_parts; ++i) {
    const double step_x = xs[i + 1] - xs[i];
    const double step_y = ys[i + 1] - ys[i];
    const double length = std::max(std::hypot(step_x, step_y), min_length_m);
    const double ratio =
      std::min(std::max(-(xs[i] * step_x + ys[i] * step_y) / (length * length), 0.0), 1.0);
    const double offset = std::hypot(xs[i] + ratio * step_x, ys[i] + ratio * step_y);
    if (offset < nearest) {
      nearest = offset;
      start = travelled + ratio * length;
    }
    travelled += length;
  }

  // The point the subgoal distance further along the route, or the route end
  const double target = start + constants::ROUTE_SUBGOAL_DISTANCE_M;
  double x = xs.back();
  double y = ys.back();
  travelled = 0.0;
  for (size_t i = 0; i < num_parts; ++i) {
    const double step_x = xs[i + 1] - xs[i];
    const double step_y = ys[i + 1] - ys[i];
    const double length = std::max(std::hypot(step_x, step_y), min_length_m);
    if (travelled + length >= target) {
      const double ratio = (target - travelled) / length;
      x = xs[i] + ratio * step_x;
      y = ys[i] + ratio * step_y;
      break;
    }
    travelled += length;
  }
  subgoal(0, X) = static_cast<float>(x);
  subgoal(0, Y) = static_cast<float>(y);
  return subgoal;
}

}  // namespace autoware::ml_planner::preprocess
