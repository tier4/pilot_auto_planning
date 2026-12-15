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

#include "trajectory_selector.hpp"

#include <autoware/motion_utils/trajectory/trajectory.hpp>
#include <autoware_utils/geometry/geometry.hpp>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace autoware::in_lane_mrm_planner
{

const char * to_string(const CandidateKind kind)
{
  switch (kind) {
    case CandidateKind::LANE_CENTER:
      return "lane_center";
    case CandidateKind::KEEP_OFFSET:
      return "keep_offset";
  }
  return "unknown";
}

std::optional<CandidateKind> candidate_kind_from_string(const std::string & name)
{
  for (const auto kind : kAllCandidateKinds) {
    if (name == to_string(kind)) {
      return kind;
    }
  }
  return std::nullopt;
}

std::vector<CandidateKind> parse_candidate_kinds(const std::vector<std::string> & names)
{
  std::vector<CandidateKind> kinds;
  for (const auto & name : names) {
    const auto kind = candidate_kind_from_string(name);
    if (kind && std::find(kinds.begin(), kinds.end(), *kind) == kinds.end()) {
      kinds.push_back(*kind);
    }
  }
  if (kinds.empty()) {
    kinds.push_back(CandidateKind::KEEP_OFFSET);
  }
  return kinds;
}

std::optional<size_t> TrajectorySelector::select(
  const std::vector<CandidateEvaluation> & evaluations,
  const double required_deceleration_tolerance)
{
  if (evaluations.empty()) {
    return std::nullopt;
  }
  for (size_t i = 0; i < evaluations.size(); ++i) {
    if (evaluations.at(i).stop.can_stop_with_target) {
      return i;
    }
  }
  // Deceleration is negative: the weakest one is the largest value. Strictly larger by the
  // tolerance is needed to beat a higher priority candidate.
  size_t best = 0;
  for (size_t i = 1; i < evaluations.size(); ++i) {
    if (
      evaluations.at(i).stop.required_deceleration >
      evaluations.at(best).stop.required_deceleration + required_deceleration_tolerance) {
      best = i;
    }
  }
  return best;
}

void SelectedCandidateTracker::on_candidate_updated(
  const StopProfile profile, const CandidateKind kind)
{
  profile_kinds_.at(to_index(profile)) = kind;
}

void SelectedCandidateTracker::on_latched(const StopProfile profile)
{
  if (const auto kind = profile_kinds_.at(to_index(profile))) {
    latched_kind_ = kind;
  }
}

void SelectedCandidateTracker::on_unlatched()
{
  latched_kind_.reset();
}

std::optional<CandidateKind> SelectedCandidateTracker::candidate_kind(
  const StopProfile profile) const
{
  return profile_kinds_.at(to_index(profile));
}

double max_lateral_acceleration(
  const TrajectoryPoints & points, const size_t start_idx, const size_t end_idx,
  const double velocity, const double deceleration, const double baseline)
{
  if (points.size() < 3 || start_idx >= points.size()) {
    return 0.0;
  }
  const size_t last = std::min(end_idx, points.size() - 1);
  std::vector<double> s(points.size(), 0.0);
  for (size_t i = 1; i < points.size(); ++i) {
    s.at(i) = s.at(i - 1) + autoware_utils::calc_distance2d(points.at(i - 1), points.at(i));
  }
  double max_lateral_accel = 0.0;
  size_t back = 0;
  size_t front = 0;
  for (size_t i = start_idx; i <= last; ++i) {
    while (back + 1 < i && s.at(back + 1) <= s.at(i) - baseline) {
      ++back;
    }
    front = std::max(front, i);
    while (front + 1 < points.size() && s.at(front) < s.at(i) + baseline) {
      ++front;
    }
    if (back >= i || front <= i) {
      continue;
    }
    const double v_squared = std::max(
      0.0, velocity * velocity + 2.0 * std::min(deceleration, 0.0) * (s.at(i) - s.at(start_idx)));
    if (v_squared <= 0.0) {
      break;
    }
    const auto & p0 = points.at(back).pose.position;
    const auto & p1 = points.at(i).pose.position;
    const auto & p2 = points.at(front).pose.position;
    max_lateral_accel =
      std::max(max_lateral_accel, v_squared * std::abs(autoware_utils::calc_curvature(p0, p1, p2)));
  }
  return max_lateral_accel;
}

}  // namespace autoware::in_lane_mrm_planner
