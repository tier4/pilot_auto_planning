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

#ifndef TRAJECTORY_SELECTOR_HPP_
#define TRAJECTORY_SELECTOR_HPP_

#include "stop_profile.hpp"
#include "type_alias.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace autoware::in_lane_mrm_planner
{

// Candidate trajectories of the trajectory selector (Phase3,
// in_lane_mrm_planner_trajectory_selector design). The value is also published in
// ~/debug/planner_status (0 means none).
enum class CandidateKind : uint8_t {
  LANE_CENTER = 1,  // returns to the centerline of the preferred lane
  KEEP_OFFSET = 2,  // keeps the lateral offset at the MRM start (Phase2)
};

inline constexpr std::array<CandidateKind, 2> kAllCandidateKinds{
  CandidateKind::LANE_CENTER, CandidateKind::KEEP_OFFSET};
inline constexpr size_t kNumCandidateKinds = kAllCandidateKinds.size();

inline constexpr size_t to_index(const CandidateKind kind)
{
  return static_cast<size_t>(kind) - 1;
}

const char * to_string(CandidateKind kind);

std::optional<CandidateKind> candidate_kind_from_string(const std::string & name);

// Parses `trajectory_selector.candidates` (priority order). Unknown names and duplicates are
// skipped (the parameter validation rejects them at load time). Falls back to [keep_offset] when
// nothing is left.
std::vector<CandidateKind> parse_candidate_kinds(const std::vector<std::string> & names);

// Result of checking whether a candidate stops before its first stop point (obstacle stop, road
// border stop, or the end of the trajectory). Filled by MrmStopVelocityPlanner::evaluate_stop().
struct StopEvaluation
{
  // Stops with the target deceleration and jerk of the profile (moderate: -3.0 m/s^2, -5.0 m/s^3).
  bool can_stop_with_target{false};
  // Weakest deceleration [m/s^2] (negative) that stops before the stop point with the target jerk.
  double required_deceleration{0.0};
  // Arc length from ego to the first stop point [m].
  double distance_to_stop_point{0.0};
};

struct CandidateEvaluation
{
  CandidateKind kind{CandidateKind::KEEP_OFFSET};
  StopEvaluation stop;
};

class TrajectorySelector
{
public:
  // Default of trajectory_selector.required_deceleration_tolerance [m/s^2].
  static constexpr double kRequiredDecelerationTolerance = 0.5;

  // `evaluations` is in priority order (first is highest). Returns the index of the highest
  // priority candidate that stops with the target deceleration; if none does, the candidate that
  // needs the weakest deceleration. A lower priority candidate wins only when its required
  // deceleration is weaker by more than `required_deceleration_tolerance` [m/s^2]; within it the
  // decelerations are treated as equal and the higher priority wins.
  static std::optional<size_t> select(
    const std::vector<CandidateEvaluation> & evaluations,
    double required_deceleration_tolerance = kRequiredDecelerationTolerance);
};

// Keeps the candidate kind of each stored profile candidate and of the latched trajectory, so that
// a re-latch on a profile change plans the same candidate (MRM-STOP-VER-009).
class SelectedCandidateTracker
{
public:
  void on_candidate_updated(StopProfile profile, CandidateKind kind);
  // Call after TrajectoryLatcher::latch() succeeded for `profile`.
  void on_latched(StopProfile profile);
  void on_unlatched();

  std::optional<CandidateKind> candidate_kind(StopProfile profile) const;
  // Candidate to plan while latched; std::nullopt while not latched (select freely).
  std::optional<CandidateKind> latched_kind() const { return latched_kind_; }

private:
  std::array<std::optional<CandidateKind>, kNumStopProfiles> profile_kinds_{};
  std::optional<CandidateKind> latched_kind_;
};

// Largest lateral acceleration [m/s^2] when driving `points` from `start_idx` to `end_idx`,
// starting at `velocity` and slowing down with the constant `deceleration` [m/s^2] (0 keeps the
// speed). The curvature is taken from three points `baseline` [m] apart, so that it does not depend
// on the point interval.
double max_lateral_acceleration(
  const TrajectoryPoints & points, size_t start_idx, size_t end_idx, double velocity,
  double deceleration = 0.0, double baseline = 2.0);

}  // namespace autoware::in_lane_mrm_planner

#endif  // TRAJECTORY_SELECTOR_HPP_
