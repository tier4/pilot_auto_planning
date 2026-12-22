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

#include "trajectory_planner/frenet_sampling_based_planner/constraints_compiler.hpp"
#include "utils/frenet_utils.hpp"

#include <Eigen/Core>
#include <autoware_utils_geometry/geometry.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ios>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace autoware::safety_planner
{

namespace
{

struct Arc
{
  double length_m;
  double curvature;  //!< [1/m] positive to the left
};

double total_length(const std::vector<Arc> & arcs)
{
  double length_m = 0.0;
  for (const auto & arc : arcs) {
    length_m += arc.length_m;
  }
  return length_m;
}

//! The pose at s along the arcs, which start at map coordinates with yaw 0; before the first and
//! after the last arc, along the heading there
Pose2d pose_at(const std::vector<Arc> & arcs, const double s)
{
  Pose2d pose{{65000.0, 42000.0}, 0.0};
  const auto advance = [&pose](const double distance_m, const double curvature) {
    const double half_turn = 0.5 * distance_m * curvature;
    const double chord_m =
      half_turn == 0.0 ? distance_m : distance_m * std::sin(half_turn) / half_turn;
    pose.position.x() += chord_m * std::cos(pose.yaw + half_turn);
    pose.position.y() += chord_m * std::sin(pose.yaw + half_turn);
    pose.yaw += 2.0 * half_turn;
  };
  double remaining_m = s;
  for (const auto & arc : arcs) {
    const double distance_m = std::clamp(remaining_m, 0.0, arc.length_m);
    advance(distance_m, arc.curvature);
    remaining_m -= distance_m;
  }
  advance(remaining_m, 0.0);
  return pose;
}

PathPointTrajectory make_path(const std::vector<Arc> & arcs)
{
  constexpr double POINT_INTERVAL_M = 0.05;
  const double length_m = total_length(arcs);
  const auto count = static_cast<int>(std::round(length_m / POINT_INTERVAL_M));
  std::vector<PathPointWithLaneId> points;
  for (int i = 0; i <= count; ++i) {
    const auto pose = pose_at(arcs, length_m * i / count);
    auto & p = points.emplace_back();
    p.point.pose.position.x = pose.position.x();
    p.point.pose.position.y = pose.position.y();
    p.point.pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(pose.yaw);
  }
  return *PathPointTrajectory::Builder{}.build(points);
}

//! A boundary at offset_m to the left of the arcs, reaching OVERHANG_M beyond both ends. Its
//! vertices are closer than the interval at which the compiler would add more
Constraint make_boundary(const std::vector<Arc> & arcs, const double offset_m)
{
  constexpr double OVERHANG_M = 5.45;
  constexpr double VERTEX_INTERVAL_M = 0.1;
  Boundary boundary;
  const auto count = static_cast<int>((total_length(arcs) + 2.0 * OVERHANG_M) / VERTEX_INTERVAL_M);
  for (int i = 0; i <= count; ++i) {
    const auto pose = pose_at(arcs, VERTEX_INTERVAL_M * i - OVERHANG_M);
    boundary.polyline.emplace_back(
      pose.position.x() - offset_m * std::sin(pose.yaw),
      pose.position.y() + offset_m * std::cos(pose.yaw));
  }
  Constraint constraint;
  constraint.payload = boundary;
  return constraint;
}

struct PathSample
{
  double s;
  Eigen::Vector2d position;
};

//! The path every 0.5 m and at its end, the polyline the compiler projects onto
std::vector<PathSample> sample_path(const PathPointTrajectory & path)
{
  constexpr double SAMPLE_INTERVAL_M = 0.5;
  std::vector<PathSample> samples;
  const auto segment_count = static_cast<int>(std::ceil(path.length() / SAMPLE_INTERVAL_M));
  for (int i = 0; i <= segment_count; ++i) {
    const double s = std::min(i * SAMPLE_INTERVAL_M, path.length());
    const auto p = path.compute(s).point.pose.position;
    samples.push_back({s, {p.x, p.y}});
  }
  return samples;
}

//! The nearest foot of q over every segment, the first one among equal distances. The first and the
//! last segment extend beyond the path, where there is no projection
std::optional<SlPoint> nearest_foot(const std::vector<PathSample> & samples, const Point2d & q)
{
  SlPoint nearest;
  double nearest_dist2 = INF;
  for (std::size_t i = 0; i + 1 < samples.size(); ++i) {
    const auto & [s0, a] = samples[i];
    const auto & [s1, b] = samples[i + 1];
    const Eigen::Vector2d ab = b - a;
    const Eigen::Vector2d aq = q - a;
    const double t = std::clamp(
      aq.dot(ab) / ab.squaredNorm(), i == 0 ? -INF : 0.0, i + 2 == samples.size() ? INF : 1.0);
    const double dist2 = (q - (a + t * ab)).squaredNorm();
    if (dist2 < nearest_dist2) {
      const Eigen::Vector2d direction = ab.normalized();
      nearest = {s0 + t * (s1 - s0), direction.x() * aq.y() - direction.y() * aq.x()};
      nearest_dist2 = dist2;
    }
  }
  if (nearest.s < 0.0 || nearest.s > samples.back().s) {
    return std::nullopt;
  }
  return nearest;
}

struct ProjectionCase
{
  std::string name;
  std::vector<Arc> path;
  std::vector<double> boundary_offsets_m;  //!< positive to the left
};

void expect_nearest_feet(const ProjectionCase & c)
{
  SCOPED_TRACE(c.name);
  const auto path = make_path(c.path);
  const auto samples = sample_path(path);
  std::vector<Constraint> constraints;
  for (const double offset_m : c.boundary_offsets_m) {
    constraints.push_back(make_boundary(c.path, offset_m));
  }
  SafetyPlannerInput input;

  const auto compiled = compile_constraint_list(PlannerContext(input, path), constraints);

  ASSERT_EQ(compiled.lateral_bounds.size(), constraints.size());
  for (const auto & entry : compiled.lateral_bounds) {
    SCOPED_TRACE(c.boundary_offsets_m[entry.raw_index]);
    std::vector<SlPoint> kept;
    for (const auto & piece : entry.pieces) {
      for (const auto & vertex : piece) {
        kept.push_back(vertex.sl);
      }
    }
    std::vector<SlPoint> expected;
    for (const auto & q : std::get<Boundary>(constraints[entry.raw_index].payload).polyline) {
      const auto foot = nearest_foot(samples, q);
      if (foot && (foot->l > 0.0) == (entry.forbidden_side == Side::LEFT)) {
        expected.push_back(*foot);
      }
    }
    ASSERT_EQ(kept.size(), expected.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
      EXPECT_DOUBLE_EQ(kept[i].s, expected[i].s) << "i=" << i;
      EXPECT_DOUBLE_EQ(kept[i].l, expected[i].l) << "i=" << i;
    }
  }
}

//! One constraint of every kind around a path of 40 m along arcs, and a gate that misses the path
std::vector<Constraint> make_every_kind(
  const std::vector<Arc> & arcs, const PathPointTrajectory & path)
{
  const SpeedLimitZone zone{
    make_band_polygon({pose_at(arcs, 10.0), pose_at(arcs, 15.0)}, 1.0), 5.0};
  const KeepOut keep_out{
    make_band_polygon({{{-2.0, 0.0}, 0.0}, {{2.0, 0.0}, 0.0}}, 1.0),
    {{0.0, to_world_pose(path, 20.0, 3.0)}, {1.0, to_world_pose(path, 25.0, 3.0)}}};
  const auto make_gate = [&path](const double l0, const double l1) {
    return Gate{
      Segment2d{to_world_pose(path, 30.0, l0).position, to_world_pose(path, 30.0, l1).position}};
  };

  std::vector<Constraint> constraints{make_boundary(arcs, 2.0)};
  for (const ConstraintPayload & payload : std::vector<ConstraintPayload>{
         ScalarBound{BoundedQuantity::LON_ACCEL, -1.0, 1.0}, zone, keep_out, make_gate(1.0, -1.0),
         make_gate(9.0, 8.0)}) {
    constraints.emplace_back().payload = payload;
  }
  return constraints;
}

//! Every value of compiled as text, the raw constraints by their target_id
std::string to_text(const CompiledConstraints & compiled)
{
  std::ostringstream text;
  text << std::hexfloat << "raw";
  for (const auto & constraint : compiled.raw_constraints) {
    text << " " << constraint.source.target_id;
  }
  for (const auto & e : compiled.scalar_bounds) {
    text << "\nscalar " << e.raw_index << " "
         << +static_cast<std::underlying_type_t<BoundedQuantity>>(e.quantity) << " " << e.s0 << " "
         << e.s1 << " " << e.min << " " << e.max;
  }
  for (const auto & e : compiled.lateral_bounds) {
    text << "\nlateral " << e.raw_index << " "
         << +static_cast<std::underlying_type_t<Side>>(e.forbidden_side);
    for (const auto & p : e.polyline) {
      text << " " << p.s << " " << p.l;
    }
    for (const auto & piece : e.pieces) {
      text << "\n  piece";
      for (const auto & v : piece) {
        text << " " << v.position.x() << " " << v.position.y() << " " << v.sl.s << " " << v.sl.l;
      }
    }
  }
  for (const auto & e : compiled.stop_bars) {
    text << "\nstop " << e.raw_index << " " << e.s_stop << " " << e.time.t0 << " " << e.time.t1;
  }
  for (const auto & e : compiled.occupancies) {
    text << "\noccupancy " << e.raw_index;
    for (const auto & b : e.slabs) {
      text << " " << b.t0 << " " << b.t1 << " " << b.s0 << " " << b.s1 << " " << b.l0 << " "
           << b.l1;
    }
  }
  for (const auto raw_index : compiled.unprojected) {
    text << "\nunprojected " << raw_index;
  }
  return text.str();
}

}  // namespace

TEST(CompileConstraintList, ProjectsBoundaryVerticesOntoTheNearestFootOfAllSegments)
{
  // The legs of the hairpin are 24 m apart: a boundary at 11.5 m is about as near to both
  const std::vector<Arc> hairpin{
    {30.0, 0.0}, {12.0 * M_PI, 1.0 / 12.0}, {40.0, 0.0}, {15.0 * M_PI, -1.0 / 30.0}, {20.0, 0.0}};
  // The end points at the first leg from 6 m: the vertices farthest beyond it are nearer to the
  // first leg than to the last segment, but lie on the extension of the last segment
  const std::vector<Arc> end_at_first_leg{
    {20.0, 0.0}, {5.0 * M_PI, 1.0 / 5.0}, {3.0, 0.0}, {1.5 * M_PI, 1.0 / 3.0}, {1.0, 0.0}};
  const std::vector<Arc> start_at_last_leg(end_at_first_leg.rbegin(), end_at_first_leg.rend());

  std::vector<ProjectionCase> cases{
    {"hairpin", hairpin, {2.5, -2.5, 6.0, -6.0, 11.5, -11.5}},
    {"end pointing at the first leg", end_at_first_leg, {0.2}},
    {"start pointing away from the last leg", start_at_last_leg, {0.2}},
  };
  // One segment, no inner segment, one, and a block of 16 inner segments less one, full, plus one
  for (const int segment_count : {1, 2, 3, 17, 18, 19}) {
    const double length_m = 0.5 * segment_count - 0.2;
    cases.push_back({std::to_string(segment_count) + " segments", {{length_m, 0.05}}, {1.0, -1.0}});
  }
  for (const auto & c : cases) {
    expect_nearest_feet(c);
  }
}

TEST(SelectDefinite, KeepsWhatCompilingTheDefiniteConstraintsGives)
{
  const std::vector<Arc> arcs{{20.0, 0.0}, {20.0, 0.02}};
  SafetyPlannerInput input;
  const PlannerContext context(input, make_path(arcs));

  // Certainties repeated over the list: each kind is DEFINITE in one alternating case and POSSIBLE
  // in the other
  constexpr auto D = Certainty::DEFINITE;
  constexpr auto P = Certainty::POSSIBLE;
  for (const auto & certainties : std::vector<std::vector<Certainty>>{{D, P}, {P, D}, {D}, {P}}) {
    auto constraints = make_every_kind(arcs, context.reference_path);
    std::vector<Constraint> definite;
    for (std::size_t i = 0; i < constraints.size(); ++i) {
      constraints[i].source.target_id = std::to_string(i);
      constraints[i].certainty = certainties[i % certainties.size()];
      if (constraints[i].certainty == D) {
        definite.push_back(constraints[i]);
      }
    }
    const auto selected = select_definite(compile_constraint_list(context, constraints));
    EXPECT_EQ(to_text(selected), to_text(compile_constraint_list(context, definite)));
  }
}

}  // namespace autoware::safety_planner
