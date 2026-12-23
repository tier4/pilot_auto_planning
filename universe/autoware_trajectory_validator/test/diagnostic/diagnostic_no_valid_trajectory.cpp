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

#include "diagnostic_test_utils.hpp"

#include <rclcpp/duration.hpp>
#include <rclcpp/time.hpp>

#include <gtest/gtest.h>

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace
{

constexpr const char * kModerate = "no_valid_moderate";
constexpr const char * kEmergency = "no_valid_emergency";

rclcpp::Time time_at(const double seconds)
{
  return rclcpp::Time(0, 0, RCL_ROS_TIME) + rclcpp::Duration::from_seconds(seconds);
}

ValidationReport report_with_risk(
  const std::string & generator_name, const uint8_t risk_level,
  std::vector<MetricReport> metrics = {})
{
  auto report = make_report(std::move(metrics));
  report.generator_name = generator_name;
  report.risk.level = risk_level;
  return report;
}

TrajectoryValidatorDiagnostic make_tier_diag(
  autoware::agnocast_wrapper::Node & node, FilterConfiguredActionsMap filter_map,
  const std::unordered_set<std::string> & active_filter_names, const double escalation_time_s,
  const std::string & moderate_name = kModerate, const std::string & emergency_name = kEmergency)
{
  return make_diag(
    node, std::move(filter_map), emergency_name, active_filter_names, moderate_name,
    escalation_time_s);
}

void expect_level(const DiagHarness & harness, const std::string & name, const unsigned char level)
{
  const auto status = harness.find(name);
  ASSERT_TRUE(status.has_value()) << name;
  EXPECT_EQ(status->level, level) << name;
}

}  // namespace

class NoValidTrajectoryDiagnosticTest : public ::testing::Test
{
protected:
  void SetUp() override { rclcpp::init(0, nullptr); }
  void TearDown() override { rclcpp::shutdown(); }
};

TEST_F(NoValidTrajectoryDiagnosticTest, MixedRejectionFiresModerateAndBothFilterStatuses)
{
  DiagHarness h("mixed_node");
  FilterConfiguredActionsMap filter_map;
  filter_map["filter_1"][Action::MODERATE] = "status_1";
  filter_map["filter_2"][Action::MODERATE] = "status_2";
  auto diag = make_tier_diag(*h.node, filter_map, {"filter_1", "filter_2"}, 1.0);

  const auto candidate_a = report_with_risk(
    "A", RiskLevel::DANGER,
    {make_metric("filter_1", RiskLevel::DANGER), make_metric("filter_2", RiskLevel::SAFE)});
  const auto candidate_b = report_with_risk(
    "B", RiskLevel::DANGER,
    {make_metric("filter_1", RiskLevel::SAFE), make_metric("filter_2", RiskLevel::DANGER)});

  h.run(diag, {candidate_a, candidate_b}, false, time_at(0.0));

  expect_level(h, "status_1", DiagnosticStatus::ERROR);
  expect_level(h, "status_2", DiagnosticStatus::ERROR);
  expect_level(h, kModerate, DiagnosticStatus::ERROR);
  expect_level(h, kEmergency, DiagnosticStatus::OK);
}

TEST_F(NoValidTrajectoryDiagnosticTest, AllFatalFiresEmergency)
{
  DiagHarness h("fatal_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0);

  h.run(
    diag, {report_with_risk("ML", RiskLevel::FATAL), report_with_risk("RB_Stop", RiskLevel::FATAL)},
    false, time_at(0.0));

  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, EmptyReportsFireEmergency)
{
  DiagHarness h("empty_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0);

  h.run(diag, {}, false, time_at(0.0));

  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, EscalatesAtThreshold)
{
  DiagHarness h("timing_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0);
  const auto danger = report_with_risk("RB_Stop", RiskLevel::DANGER);

  h.run(diag, {danger}, false, time_at(0.0));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);
  expect_level(h, kEmergency, DiagnosticStatus::OK);

  h.run(diag, {danger}, false, time_at(0.999));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);
  expect_level(h, kEmergency, DiagnosticStatus::OK);

  h.run(diag, {danger}, false, time_at(1.0));
  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, ValidTrajectoryResetsTheTimer)
{
  DiagHarness h("reset_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0);
  const auto danger = report_with_risk("RB_Stop", RiskLevel::DANGER);
  const auto safe = report_with_risk("RB_Stop", RiskLevel::SAFE);

  h.run(diag, {danger}, false, time_at(0.0));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);

  h.run(diag, {danger}, false, time_at(1.0));
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);

  h.run(diag, {safe}, true, time_at(1.1));
  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::OK);

  h.run(diag, {danger}, false, time_at(1.2));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);
  expect_level(h, kEmergency, DiagnosticStatus::OK);

  h.run(diag, {danger}, false, time_at(2.1));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);

  h.run(diag, {danger}, false, time_at(2.2));
  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, SeverityChangeDoesNotRestartTheTimer)
{
  DiagHarness h("severity_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0);
  const auto danger = report_with_risk("RB_Stop", RiskLevel::DANGER);
  const auto fatal = report_with_risk("ML", RiskLevel::FATAL);

  h.run(diag, {danger}, false, time_at(0.0));
  expect_level(h, kModerate, DiagnosticStatus::ERROR);

  h.run(diag, {fatal}, false, time_at(0.4));
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);

  // Elapsed time is still measured from 0.0, so DANGER at 1.0 stays emergency.
  h.run(diag, {danger}, false, time_at(1.0));
  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, ZeroThresholdEscalatesOnTheFirstSample)
{
  DiagHarness h("zero_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 0.0);

  h.run(diag, {report_with_risk("RB_Stop", RiskLevel::DANGER)}, false, time_at(0.0));

  expect_level(h, kModerate, DiagnosticStatus::OK);
  expect_level(h, kEmergency, DiagnosticStatus::ERROR);
}

TEST_F(NoValidTrajectoryDiagnosticTest, ShadowFilterDoesNotRaiseTheTier)
{
  DiagHarness h("shadow_node");
  FilterConfiguredActionsMap filter_map;
  filter_map["active_filter"][Action::MODERATE] = "active_status";
  filter_map["shadow_filter"][Action::EMERGENCY] = "shadow_status";
  auto diag = make_tier_diag(*h.node, filter_map, {"active_filter"}, 1.0);

  const auto report = report_with_risk(
    "ML", RiskLevel::DANGER,
    {make_metric("active_filter", RiskLevel::DANGER),
     make_metric("shadow_filter", RiskLevel::FATAL)});

  h.run(diag, {report}, false, time_at(0.0));

  expect_level(h, "active_status", DiagnosticStatus::ERROR);
  expect_level(h, "shadow_status", DiagnosticStatus::OK);
  expect_level(h, kModerate, DiagnosticStatus::ERROR);
  expect_level(h, kEmergency, DiagnosticStatus::OK);
}

TEST_F(NoValidTrajectoryDiagnosticTest, EmptyModerateNameFiresNothingForTheModerateTier)
{
  DiagHarness h("empty_moderate_node");
  auto diag = make_tier_diag(*h.node, {}, {}, 1.0, "");

  h.run(diag, {report_with_risk("RB_Stop", RiskLevel::DANGER)}, false, time_at(0.0));

  EXPECT_FALSE(h.find(kModerate).has_value());
  expect_level(h, kEmergency, DiagnosticStatus::OK);
}
