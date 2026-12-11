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

#include "autoware/trajectory_validator/detail/risk_action.hpp"

#include <autoware_internal_planning_msgs/msg/validation_report.hpp>

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace autoware::trajectory_validator
{
namespace
{

using autoware_internal_planning_msgs::msg::RiskLevel;
using autoware_internal_planning_msgs::msg::ValidationReport;

ValidationReport make_report(const std::string & generator_name, const uint8_t risk_level)
{
  ValidationReport report;
  report.generator_name = generator_name;
  report.risk.level = risk_level;
  return report;
}

TEST(LeastSevereActionTest, EmptyReportsReturnEmergency)
{
  EXPECT_EQ(least_severe_action({}), Action::EMERGENCY);
}

TEST(LeastSevereActionTest, MixedFatalAndDangerReturnsModerate)
{
  const std::vector<ValidationReport> reports{
    make_report("ML", RiskLevel::FATAL), make_report("RB_Go", RiskLevel::DANGER),
    make_report("RB_Stop", RiskLevel::DANGER)};

  EXPECT_EQ(least_severe_action(reports), Action::MODERATE);
}

TEST(LeastSevereActionTest, AllFatalReturnsEmergency)
{
  const std::vector<ValidationReport> reports{
    make_report("ML", RiskLevel::FATAL), make_report("RB_Go", RiskLevel::FATAL),
    make_report("RB_Stop", RiskLevel::FATAL)};

  EXPECT_EQ(least_severe_action(reports), Action::EMERGENCY);
}

TEST(LeastSevereActionTest, BelowModerateIsClampedToModerate)
{
  const std::vector<ValidationReport> reports{
    make_report("ML", RiskLevel::SAFE), make_report("RB_Go", RiskLevel::HIGH_CAUTION)};

  EXPECT_EQ(least_severe_action(reports), Action::MODERATE);
}

}  // namespace
}  // namespace autoware::trajectory_validator
