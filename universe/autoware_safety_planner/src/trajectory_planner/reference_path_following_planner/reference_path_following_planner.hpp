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

#ifndef TRAJECTORY_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER_HPP_
#define TRAJECTORY_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER_HPP_

#include "../../utils/reference_path_smoother.hpp"
#include "../../utils/turn_indicator_decider.hpp"
#include "../frenet_sampling_based_planner/constraints_compiler.hpp"
#include "../trajectory_planner_interface.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::safety_planner::experimental
{

//! The attempts of the lateral optimization, in the order they are tried. The values are
//! published as they are: new ones are appended only
enum class LateralAttempt : std::int32_t {
  STEERABLE = 0,
  RELAXED_CURVATURE = 1,
  END_FREE = 2,
  NO_STEER_CONTINUITY = 3,
  FAILED = 4,          //!< as the adopted one: every attempt failed
  SHORT_STRAIGHT = 5,  //!< as the adopted one: too few samples for the QP, continued straight
};

constexpr std::size_t NUM_LATERAL_ATTEMPTS = 4;  //!< STEERABLE to NO_STEER_CONTINUITY

//! How each attempt of the lateral optimization ended and which one was adopted
struct LateralOptimizationReport
{
  struct Attempt
  {
    bool tried{false};
    LateralOptimizationDiagnostics diagnostics;
  };
  LateralAttempt adopted{LateralAttempt::FAILED};
  std::array<Attempt, NUM_LATERAL_ATTEMPTS> attempts{};
};

//! The entry of TrajectoryPlannerDebug::solver_statuses the report goes out in
constexpr const char * LATERAL_STATUS_NAME = "lateral_optimization/status";

//! The report laid out as published: the adopted LateralAttempt, then per attempt (STEERABLE to
//! NO_STEER_CONTINUITY) the pair of its LateralOptimizationStatus (-1: not tried) and its OSQP
//! status code (0: OSQP not run)
std::vector<std::int32_t> to_status_array(const LateralOptimizationReport & report);

class ReferencePathFollowingPlanner : public TrajectoryPlannerInterface
{
public:
  std::string get_name() const override { return "reference_path_following_planner"; }

  void on_initialize(
    const std::shared_ptr<autoware_utils_debug::TimeKeeper> time_keeper,
    const Params & params) override;

  PathOptimizationResult optimize_path(
    const PlannerContext & context, const std::vector<Constraint> & constraints,
    TrajectoryPlannerDebug & debug) override;

  TrajectoryPlannerResult plan_trajectories(const TrajectoryPlannerInput & input) override;

private:
  std::pair<PlannedTrajectory, PlanningFactorData> plan_one_side(
    TurnIndicatorDecider & turn_indicator_decider, const PlannerContext & context,
    const CompiledConstraints & compiled_constraints,
    const std::optional<std::string> & path_optimization_failure,
    std::optional<Trajectory> & previous_trajectory, TrajectoryPlannerDebug & debug) const;

  //! The reference_path shifted along its normal from the ego's offset and heading, so that the
  //! footprint keeps clear of the HARD lateral bounds ahead of the ego and the curvature within the
  //! steering, held near previous_path, or nullopt when the QP does not solve even with the end
  //! left free
  std::optional<PathPointTrajectory> shift_path_within_hard_bounds(
    const PlannerContext & context, const CompiledConstraints & compiled_constraints,
    const std::optional<PathPointTrajectory> & previous_path, TrajectoryPlannerDebug & debug) const;

  // One decider per output, since each holds its own anti-chatter and latch state
  TurnIndicatorDecider normal_turn_indicator_decider_{TurnSignalParams{}};
  TurnIndicatorDecider cautious_turn_indicator_decider_{TurnSignalParams{}};
  //! Output of the previous cycle, one per side, where the initial acceleration is read from
  std::optional<Trajectory> normal_previous_trajectory_;
  std::optional<Trajectory> cautious_previous_trajectory_;
  std::optional<PathPointTrajectory> previous_path_;
};

}  // namespace autoware::safety_planner::experimental

// clang-format off
#endif  // TRAJECTORY_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER__REFERENCE_PATH_FOLLOWING_PLANNER_HPP_  // NOLINT
// clang-format on
