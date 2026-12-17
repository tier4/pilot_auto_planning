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

#include "scenario/metrics.hpp"
#include "scenario/plant.hpp"

#include <gtest/gtest.h>

namespace autoware::mppi_optimizer::scenario
{
TEST(Scenario, ClearanceAndFailureThreshold)
{
  Scene scene(YAML::Load(R"(
reference: {type: straight}
road: {left_border_m: 3}
obstacles: [{x: 0, y: 4, length_m: 4, width_m: 2, yaw_deg: 90}]
)"));
  FirstOrderDubinsMppiVehicleParams v;
  v.ego_length = 4;
  v.ego_width = 2;
  Metrics metrics;
  metrics.observe(scene, v, scene.initial, 0, 0, 0, 0, 5);
  EXPECT_NEAR(metrics.actual.clearance, 1, 1e-8);
  EXPECT_NEAR(metrics.actual.border, 2, 1e-8);
  const auto eval = YAML::Load("min_clearance_m: 1.1");
  EXPECT_FALSE(metrics.report(eval, "accepted", "none")["passed"].as<bool>());
  const Path path(scene.geometry);
  auto ref = scene.reference(path, {}, 0);
  scene.obstacles.front().initial = {10, 0, 0};
  metrics.reference.horizon(scene, v, ref, 0);
  EXPECT_DOUBLE_EQ(metrics.reference.clearance, 0);
  EXPECT_NEAR(metrics.actual.clearance, 1, 1e-8);
  scene.obstacles.front().initial = {0, 4, M_PI / 2};
  scene.initial.pose.y = 2;
  metrics.observe(scene, v, scene.initial, dt, 2, 0, 0, 5);
  EXPECT_DOUBLE_EQ(metrics.actual.clearance, 0);
  EXPECT_DOUBLE_EQ(metrics.actual.border, 0);
}

TEST(Scenario, VegetationPointAndLineClearance)
{
  const Scene scene(YAML::Load(R"(
reference: {type: straight}
vegetation:
  - {x: 8, y: 0}
  - {x: -3, y: 2, x1: 3, y1: 2, count: 3}
)"));
  ASSERT_EQ(scene.vegetation.size(), 4U);
  EXPECT_DOUBLE_EQ(scene.vegetation[1].x, -3);
  EXPECT_DOUBLE_EQ(scene.vegetation[2].x, 0);
  EXPECT_DOUBLE_EQ(scene.vegetation[3].x, 3);
  FirstOrderDubinsMppiVehicleParams v;
  v.ego_length = 4;
  v.ego_width = 2;
  v.ego_axle_to_box_center = 0;
  Metrics metrics;
  metrics.observe(scene, v, scene.initial, 0, 0, 0, 0, 5);
  EXPECT_DOUBLE_EQ(metrics.actual.objects.at("vegetation"), 1);
  metrics.reference.horizon(scene, v, scene.reference(Path(scene.geometry), scene.initial.pose, 0), 0);
  EXPECT_DOUBLE_EQ(metrics.reference.clearance, 0);
  auto rotated = scene.initial;
  rotated.pose.yaw = M_PI / 2;
  metrics.observe(scene, v, rotated, dt, 0, 0, 0, 5);
  EXPECT_EQ(metrics.collisions, 1U);
  EXPECT_FALSE(metrics.report(YAML::Load("{}"), "accepted", "none")["passed"].as<bool>());
}

TEST(Scenario, InvalidVegetationFails)
{
  for (const auto * cloud :
       {"{}", "[{x: 2}]", "[{x: .nan, y: 1}]", "[{x: 0, y: 1, count: 4}]",
        "[{x: 0, y: 1, x1: 2, y1: 1, count: 1}]", "[{x: 0, y: 1, x1: 0, y1: 1, count: 3}]",
        "[{x: 0, y: 1, z: 2}]", "[{x: 0, y: 1}]\nobstacles: [{id: vegetation, x: 0, y: 0}]"}) {
    SCOPED_TRACE(cloud);
    EXPECT_THROW(
      Scene(YAML::Load(std::string("reference: {type: straight}\nvegetation: ") + cloud)),
      std::invalid_argument);
  }
}

TEST(Scenario, MissingFieldsAndTyposFail)
{
  EXPECT_THROW(
    Scene(YAML::Load("reference: {type: straight, velocity: 10}")), std::invalid_argument);
  EXPECT_THROW(
    Scene(YAML::Load("reference: {type: straight}\nobstacles: [{x: 1}]")), std::invalid_argument);
}
TEST(Scenario, RepeatablePerturbation)
{
  const Scene scene(YAML::Load(R"(
reference: {type: straight}
perturbation: {seed: 7, lateral_m: 0.05, jump_tick: 5, jump_m: -0.3, points: 40}
)"));
  const Path path(scene.geometry);
  const auto a = scene.reference(path, {}, 4);
  const auto b = scene.reference(path, {}, 5);
  EXPECT_EQ(a.points.size(), 40U);
  EXPECT_EQ(a, scene.reference(path, {}, 4));
  EXPECT_NE(a, b);
  for (const auto & p : b.points) EXPECT_NEAR(p.pose.position.y, -0.3, 0.050001);
}
TEST(Scenario, IndependentDelayDoesNotUsePredictedState)
{
  State ego{{0, 0, 0}, 2.0, 0, 0};
  Plant model(YAML::Load("{type: independent, steer_delay_s: 0.1}"), {}, ego);
  FirstOrderDubinsMppiAppliedPlantState next;
  next.x = 100;
  next.applied_control.steer_cmd = 0.2F;
  EXPECT_THROW(model.advance(ego, next), std::invalid_argument);
  next.valid = true;
  ego = model.advance(ego, next);
  EXPECT_NEAR(ego.pose.x, 0.2, 1e-8);
  EXPECT_DOUBLE_EQ(ego.steer, 0);
  ego = model.advance(ego, next);
  EXPECT_GT(ego.steer, 0);
  EXPECT_GT(ego.pose.y, 0);
}

TEST(Scenario, PassRequiresRearClearanceAndReportsPerObjectDistances)
{
  const Scene scene(YAML::Load(R"(
reference: {type: straight}
pass_target: parked
obstacles:
  - {id: parked, x: 10, y: -3, length_m: 4, width_m: 2}
  - {id: moving, x: 0, y: 5, velocity_mps: 5, width_m: 2}
)"));
  FirstOrderDubinsMppiVehicleParams v;
  v.ego_length = 4;
  v.ego_width = 2;
  v.ego_axle_to_box_center = 1;
  Metrics m;
  auto ego = scene.initial;
  m.observe(scene, v, ego, 0, 0, 0, 0, 5);
  ego.speed = 0;
  ego.pose.x = 13;
  m.observe(scene, v, ego, dt, 0, 0, 13, 5);
  EXPECT_EQ(m.outcome("accepted"), "stopped");
  EXPECT_EQ(m.outcome("rejected"), "rejected");
  ego.speed = 5;
  ego.pose.x = 14;
  m.observe(scene, v, ego, 2 * dt, 0, 0, 14, 5);
  auto report = m.report(YAML::Load("outcomes: [yielded_and_passed]"), "accepted", "none");
  EXPECT_TRUE(report["passed"].as<bool>());
  EXPECT_DOUBLE_EQ(report["pass_s"].as<double>(), 2 * dt);
  EXPECT_DOUBLE_EQ(report["stopped_s"].as<double>(), dt);
  EXPECT_DOUBLE_EQ(report["objects"]["moving"]["executed_m"].as<double>(), 3.0);
  EXPECT_DOUBLE_EQ(report["objects"]["parked"]["executed_m"].as<double>(), 1.0);
  m.collisions++;
  EXPECT_EQ(m.outcome("rejected"), "collision");
}

TEST(Scenario, TargetMustBeUniqueAndStationary)
{
  EXPECT_THROW(
    Scene(YAML::Load(R"(
reference: {type: straight}
obstacles: [{x: 1, y: 2, id: a}, {x: 3, y: 4, id: a}]
)")),
    std::invalid_argument);
  EXPECT_THROW(
    Scene(YAML::Load(R"(
reference: {type: straight}
pass_target: a
obstacles: [{x: 1, y: 2, id: a, velocity_mps: 3}]
)")),
    std::invalid_argument);
}

TEST(Scenario, ScriptedTruthAndPredictionAreIndependent)
{
  Scene scene(YAML::Load(R"(
reference: {type: straight}
obstacles:
  - id: merging
    x: 4
    y: 3
    prediction: scripted
    motion:
      type: piecewise
      states:
        - {time_s: 0, velocity_mps: 4}
        - {time_s: 2, velocity_mps: 2, lateral_m: -3}
        - {time_s: 4, velocity_mps: 0}
  - {x: 15, y: 1, velocity_mps: 1}
)"));
  auto & o = scene.obstacles.front();
  EXPECT_NEAR(o.at(1).x, 7.5, 1e-8);
  EXPECT_NEAR(o.at(1).y, 1.5, 1e-8);
  EXPECT_NEAR(o.state(1).speed, 3.75, 1e-8);
  EXPECT_NEAR(o.at(10).x, 12, 1e-8);
  EXPECT_NEAR(o.at(10).y, 0, 1e-8);
  auto tracks = scene.objects(1);
  auto msg = scene.predictions(tracks, 1);
  ASSERT_EQ(msg.objects.size(), 1U);
  EXPECT_EQ(msg.objects.front().object_id, tracks.objects.front().object_id);
  const auto & path = msg.objects.front().kinematics.predicted_paths.at(0);
  EXPECT_EQ(path.time_step, duration(1));
  ASSERT_EQ(path.path.size(), 81U);
  EXPECT_EQ(path.path.front(), tracks.objects[0].kinematics.pose_with_covariance.pose);
  EXPECT_NEAR(path.path[10].position.x, 10, 1e-8);
  EXPECT_NEAR(path.path.back().position.x, 12, 1e-8);
  o.prediction = "constant_velocity";
  EXPECT_TRUE(scene.predictions(tracks, 1).objects.empty());
  EXPECT_NEAR(o.forecast(1, 1).x, 10.5, 1e-8);
  EXPECT_NEAR(o.forecast(1, 1).y, -0.75, 1e-8);
  o.prediction = "frozen";
  EXPECT_NEAR(o.forecast(1, 1).x, 7.5, 1e-8);
  EXPECT_EQ(scene.objects(1), tracks);
  EXPECT_NEAR(o.at(2).x, 10, 1e-8);
}

TEST(Scenario, RejectsMissingPlantType)
{
  EXPECT_THROW(Plant(YAML::Load("{wheel_base: 3}"), {}, {}), std::invalid_argument);
}

TEST(Scenario, RejectsLateralMotionEndingAtRest)
{
  EXPECT_THROW(
    Scene(YAML::Load(R"(
reference: {type: straight}
obstacles:
  - x: 2
    y: 1
    motion:
      type: piecewise
      states: [{time_s: 0, velocity_mps: 1}, {time_s: 2, velocity_mps: 0, lateral_m: 1}]
)")),
    std::invalid_argument);
}

TEST(Scenario, BypassHorizonStartsOneStepAheadOnRamp)
{
  Scene scene(YAML::Load(R"(
reference: {type: straight, velocity_mps: 5}
maneuver: {center_m: 20, offset_m: 3.5, begin_tick: 2, end_tick: 5}
)"));
  const auto ego = scene.bypass->at(10);
  ASSERT_GT(ego.y, 0);
  const auto ref = scene.reference(Path(scene.geometry), ego, 2);
  const auto expected = scene.bypass->at(10 + scene.speed * dt);
  ASSERT_FALSE(ref.points.empty());
  EXPECT_NEAR(ref.points.front().pose.position.x, expected.x, 1e-8);
  EXPECT_NEAR(ref.points.front().pose.position.y, expected.y, 1e-8);
}

TEST(Scenario, RejectsNonIncreasingMotionTimes)
{
  EXPECT_THROW(
    Scene(YAML::Load(R"(
reference: {type: straight}
obstacles:
  - x: 2
    y: 1
    motion:
      type: piecewise
      states: [{time_s: 0, velocity_mps: 1}, {time_s: 0, velocity_mps: 2}]
)")),
    std::invalid_argument);
}

TEST(Scenario, BypassChangesOnlyTheSuppliedReferenceDuringSelectedTicks)
{
  Scene scene(YAML::Load(R"(
reference: {type: straight, velocity_mps: 5}
maneuver: {center_m: 20, offset_m: 3.5, begin_tick: 2, end_tick: 5}
)"));
  Path scoring_path(scene.geometry);
  auto peak = [](const Trajectory & trajectory) {
    double y = 0;
    for (const auto & pt : trajectory.points) y = std::max(y, pt.pose.position.y);
    return y;
  };
  EXPECT_DOUBLE_EQ(peak(scene.reference(scoring_path, {}, 1)), 0);
  EXPECT_NEAR(peak(scene.reference(scoring_path, {}, 2)), 3.5, 0.01);
  EXPECT_DOUBLE_EQ(peak(scene.reference(scoring_path, {}, 5)), 0);
  EXPECT_DOUBLE_EQ(scoring_path.at(20).y, 0);
  EXPECT_DOUBLE_EQ(scene.bypass->at(45).y, 0);
}

TEST(Scenario, HoldOnlyBeforeMovingAndCountConsecutiveRejections)
{
  EXPECT_THROW(
    Scene(YAML::Load(R"(
reference: {type: straight}
hold_stopped_on_rejection: true
)")),
    std::invalid_argument);
  Metrics m;
  m.samples = 5;
  m.held_steps = 2;
  for (const bool rejected : {true, true, false, true}) m.attempt(rejected);
  auto report = m.report(YAML::Load("max_consecutive_rejections: 1"), "accepted", "none");
  EXPECT_EQ(report["max_consecutive_rejections"].as<int>(), 2);
  EXPECT_EQ(report["executed_steps"].as<int>(), 2);
  EXPECT_FALSE(report["passed"].as<bool>());
}
}  // namespace autoware::mppi_optimizer::scenario
