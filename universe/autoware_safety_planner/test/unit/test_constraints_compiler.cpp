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

#include <autoware_utils_geometry/geometry.hpp>

#include <boost/geometry/algorithms/distance.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace autoware::safety_planner
{

namespace
{

constexpr double SAMPLE_INTERVAL_M = 0.5;
constexpr double S_EPS = 1e-6;
constexpr double VERTEX_STEP_M = 0.4;

struct PathPose
{
  double x;
  double y;
  double yaw;
};

//! 30 m straight, a left hairpin of radius 12 m, 40 m straight back, a right quarter turn of
//! radius 30 m, then 20 m straight
PathPose pose_at(const double x0, const double y0, const double s)
{
  constexpr double STRAIGHT_1_M = 30.0;
  constexpr double HAIRPIN_RADIUS_M = 12.0;
  constexpr double STRAIGHT_2_M = 40.0;
  constexpr double TURN_RADIUS_M = 30.0;
  const double hairpin_m = M_PI * HAIRPIN_RADIUS_M;
  const double turn_m = 0.5 * M_PI * TURN_RADIUS_M;
  if (s <= STRAIGHT_1_M) {
    return {x0 + s, y0, 0.0};
  }
  if (s <= STRAIGHT_1_M + hairpin_m) {
    const double yaw = (s - STRAIGHT_1_M) / HAIRPIN_RADIUS_M;
    return {
      x0 + STRAIGHT_1_M + HAIRPIN_RADIUS_M * std::sin(yaw),
      y0 + HAIRPIN_RADIUS_M * (1.0 - std::cos(yaw)), yaw};
  }
  const double x1 = x0 + STRAIGHT_1_M;
  const double y1 = y0 + 2.0 * HAIRPIN_RADIUS_M;
  const double s1 = STRAIGHT_1_M + hairpin_m;
  if (s <= s1 + STRAIGHT_2_M) {
    return {x1 - (s - s1), y1, M_PI};
  }
  const double x2 = x1 - STRAIGHT_2_M;
  const double s2 = s1 + STRAIGHT_2_M;
  if (s <= s2 + turn_m) {
    const double turned = (s - s2) / TURN_RADIUS_M;
    return {
      x2 - TURN_RADIUS_M * std::sin(turned), y1 + TURN_RADIUS_M * (1.0 - std::cos(turned)),
      M_PI - turned};
  }
  return {x2 - TURN_RADIUS_M, y1 + TURN_RADIUS_M + (s - s2 - turn_m), 0.5 * M_PI};
}

constexpr double PATH_LENGTH_M = 30.0 + M_PI * 12.0 + 40.0 + 0.5 * M_PI * 30.0 + 20.0;

using PoseAt = std::function<PathPose(double)>;

PathPointTrajectory make_path(const PoseAt & pose_at, const double length_m, const double step_m)
{
  std::vector<PathPointWithLaneId> points;
  const auto count = static_cast<int>(std::round(length_m / step_m));
  for (int i = 0; i <= count; ++i) {
    const auto pose = pose_at(length_m * i / count);
    auto & p = points.emplace_back();
    p.point.pose.position.x = pose.x;
    p.point.pose.position.y = pose.y;
    p.point.pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(pose.yaw);
  }
  return *PathPointTrajectory::Builder{}.build(points);
}

//! The projection onto the centerline as a scan of every segment, the reference for the views
class FullScanCenterline
{
public:
  explicit FullScanCenterline(const PathPointTrajectory & path) : length_(path.length())
  {
    const auto n = static_cast<std::size_t>(std::ceil(length_ / SAMPLE_INTERVAL_M));
    for (std::size_t i = 0; i <= n; ++i) {
      const double s = std::min(static_cast<double>(i) * SAMPLE_INTERVAL_M, length_);
      if (!s_.empty() && s - s_.back() < S_EPS) {
        continue;
      }
      const auto p = path.compute(s).point.pose.position;
      s_.push_back(s);
      points_.emplace_back(p.x, p.y);
    }
    curvature_ = path.curvature(s_);
  }

  std::optional<SlPoint> project(const Point2d & q) const
  {
    double best_dist2 = std::numeric_limits<double>::infinity();
    std::optional<SlPoint> best;
    for (std::size_t i = 0; i + 1 < points_.size(); ++i) {
      const double dx = points_[i + 1].x() - points_[i].x();
      const double dy = points_[i + 1].y() - points_[i].y();
      const double seg_len2 = dx * dx + dy * dy;
      if (seg_len2 < S_EPS * S_EPS) {
        continue;
      }
      const double qx = q.x() - points_[i].x();
      const double qy = q.y() - points_[i].y();
      double t = (qx * dx + qy * dy) / seg_len2;
      if (i != 0) {
        t = std::max(t, 0.0);
      }
      if (i + 2 != points_.size()) {
        t = std::min(t, 1.0);
      }
      const double foot_x = points_[i].x() + t * dx;
      const double foot_y = points_[i].y() + t * dy;
      const double dist2 =
        (q.x() - foot_x) * (q.x() - foot_x) + (q.y() - foot_y) * (q.y() - foot_y);
      if (dist2 >= best_dist2) {
        continue;
      }
      const double seg_len = std::sqrt(seg_len2);
      best = SlPoint{s_[i] + t * (s_[i + 1] - s_[i]), (dx / seg_len) * qy - (dy / seg_len) * qx};
      best_dist2 = dist2;
    }
    if (!best || best->s < -S_EPS || best->s > length_ + S_EPS) {
      return std::nullopt;
    }
    best->s = std::clamp(best->s, 0.0, length_);
    const auto it = std::lower_bound(s_.begin(), s_.end(), best->s);
    const auto idx = static_cast<std::size_t>(std::distance(s_.begin(), it));
    if (std::abs(best->l) * std::abs(curvature_[std::min(idx, curvature_.size() - 1)]) >= 1.0) {
      return std::nullopt;
    }
    return best;
  }

private:
  double length_;
  std::vector<double> s_;
  std::vector<Point2d> points_;
  std::vector<double> curvature_;
};

//! A boundary at a lateral offset with a sinusoidal ripple, a vertex every vertex_step_m, reaching
//! overhang_m beyond both ends of the path along its end headings
Constraint make_boundary(
  const PoseAt & pose_at, const double length_m, const double offset_m, const double ripple_m,
  const double overhang_m, const double vertex_step_m)
{
  Boundary boundary;
  const auto count = static_cast<int>((length_m + 2.0 * overhang_m) / vertex_step_m);
  for (int i = 0; i <= count; ++i) {
    const double s = -overhang_m + vertex_step_m * i;
    const double on_path = std::clamp(s, 0.0, length_m);
    const auto pose = pose_at(on_path);
    const double along = s - on_path;
    const double l = offset_m + ripple_m * std::sin(0.7 * s);
    boundary.polyline.emplace_back(
      pose.x + along * std::cos(pose.yaw) - l * std::sin(pose.yaw),
      pose.y + along * std::sin(pose.yaw) + l * std::cos(pose.yaw));
  }
  Constraint constraint;
  constraint.payload = boundary;
  return constraint;
}

//! How many vertices of the polyline the lateral view keeps when projected by the reference: those
//! on the forbidden side, the side most of the projected vertices lie on
std::size_t expected_kept_count(const FullScanCenterline & reference, const LineString2d & polyline)
{
  std::vector<std::optional<SlPoint>> projected;
  std::size_t projected_count = 0;
  std::size_t left_count = 0;
  for (const auto & v : polyline) {
    const auto & sl = projected.emplace_back(reference.project(v));
    projected_count += static_cast<std::size_t>(sl.has_value());
    left_count += static_cast<std::size_t>(sl && sl->l > 0.0);
  }
  const bool forbids_left = 2 * left_count >= projected_count;
  return static_cast<std::size_t>(std::count_if(
    projected.begin(), projected.end(),
    [&](const auto & sl) { return sl && forbids_left == (sl->l > 0.0); }));
}

//! Compiles the boundaries over path and checks every kept vertex and the kept counts against the
//! full scan. The edges stay below twice the sample interval, so that densify adds no vertex and
//! the kept vertices are those of the polylines
void expect_full_scan_lateral_bounds(
  const PathPointTrajectory & path, const std::vector<Constraint> & constraints)
{
  for (const auto & constraint : constraints) {
    const auto & polyline = std::get<Boundary>(constraint.payload).polyline;
    for (std::size_t k = 0; k + 1 < polyline.size(); ++k) {
      ASSERT_LT(boost::geometry::distance(polyline[k], polyline[k + 1]), 2.0 * SAMPLE_INTERVAL_M);
    }
  }
  const FullScanCenterline reference(path);
  SafetyPlannerInput input;
  const PlannerContext context(input, path);

  const auto compiled = compile_constraint_list(context, constraints);

  std::vector<std::size_t> kept(constraints.size(), 0);
  for (const auto & entry : compiled.lateral_bounds) {
    for (const auto & piece : entry.pieces) {
      for (const auto & vertex : piece) {
        const auto expected = reference.project(vertex.position);
        ASSERT_TRUE(expected.has_value());
        EXPECT_DOUBLE_EQ(vertex.sl.s, expected->s);
        EXPECT_DOUBLE_EQ(vertex.sl.l, expected->l);
      }
      kept[entry.raw_index] += piece.size();
    }
  }
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    const auto expected =
      expected_kept_count(reference, std::get<Boundary>(constraints[i].payload).polyline);
    EXPECT_EQ(kept[i], expected) << "boundary " << i;
    EXPECT_GT(expected, 0U) << "boundary " << i;
  }
}

}  // namespace

// Every boundary vertex the lateral view keeps carries the (s, l) of the full scan, and the view
// keeps exactly the vertices the full scan projects to the forbidden side: on the inside of the
// hairpin (the other leg as near as the own one), beyond the center of curvature, past both ends
// and at map coordinates
TEST(ConstraintsCompilerTest, LateralBoundsMatchTheFullScanProjection)
{
  constexpr std::array<std::array<double, 2>, 2> ORIGINS{{{0.0, 0.0}, {65000.0, 42000.0}}};
  constexpr std::array<std::array<double, 2>, 6> OFFSETS_AND_RIPPLES{
    {{2.5, 0.3}, {-2.5, 0.3}, {6.0, 2.0}, {-6.0, 2.0}, {11.9, 0.5}, {-15.0, 1.0}}};
  for (const auto & [x0, y0] : ORIGINS) {
    const PoseAt pose = [x0 = x0, y0 = y0](const double s) { return pose_at(x0, y0, s); };
    std::vector<Constraint> constraints;
    for (const auto & [offset, ripple] : OFFSETS_AND_RIPPLES) {
      constraints.push_back(make_boundary(pose, PATH_LENGTH_M, offset, ripple, 3.0, VERTEX_STEP_M));
    }
    expect_full_scan_lateral_bounds(make_path(pose, PATH_LENGTH_M, 1.0), constraints);
  }
}

// Centerlines of 1, 2, 3, 17, 18 and 19 segments: a single segment that extrapolates at both
// ends, no inner block, one inner segment, and a partial last inner block
TEST(ConstraintsCompilerTest, ShortCenterlinesMatchTheFullScanProjection)
{
  constexpr double RADIUS_M = 20.0;
  const PoseAt pose = [](const double s) {
    const double yaw = s / RADIUS_M;
    return PathPose{
      65000.0 + RADIUS_M * std::sin(yaw), 42000.0 + RADIUS_M * (1.0 - std::cos(yaw)), yaw};
  };
  for (const double length_m : {0.3, 0.8, 1.2, 8.2, 8.7, 9.2}) {
    SCOPED_TRACE(length_m);
    const std::vector<Constraint> constraints{
      make_boundary(pose, length_m, 1.0, 0.2, 2.0, 0.1),
      make_boundary(pose, length_m, -1.0, 0.2, 2.0, 0.1)};
    expect_full_scan_lateral_bounds(make_path(pose, length_m, 0.05), constraints);
  }
}

// The path curls back towards its first leg and ends 6 m from it. A boundary vertex beyond the
// end projects onto the extension of the last segment, beyond the path, so it is dropped, although
// a block of the first leg lies nearer than the box of the last segment
TEST(ConstraintsCompilerTest, PointsBeyondTheEndAreNotTakenByANearerBlock)
{
  constexpr double X0 = 65000.0;
  constexpr double Y0 = 42000.0;
  constexpr double FIRST_LEG_M = 20.0;
  constexpr double HAIRPIN_RADIUS_M = 5.0;
  constexpr double SECOND_LEG_M = 3.0;
  constexpr double TURN_RADIUS_M = 3.0;
  constexpr double LAST_LEG_M = 1.0;
  const double hairpin_m = M_PI * HAIRPIN_RADIUS_M;
  const double turn_m = 0.5 * M_PI * TURN_RADIUS_M;
  const double length_m = FIRST_LEG_M + hairpin_m + SECOND_LEG_M + turn_m + LAST_LEG_M;
  const PoseAt pose = [&](const double s) {
    if (s <= FIRST_LEG_M) {
      return PathPose{X0 + s, Y0, 0.0};
    }
    if (s <= FIRST_LEG_M + hairpin_m) {
      const double yaw = (s - FIRST_LEG_M) / HAIRPIN_RADIUS_M;
      return PathPose{
        X0 + FIRST_LEG_M + HAIRPIN_RADIUS_M * std::sin(yaw),
        Y0 + HAIRPIN_RADIUS_M * (1.0 - std::cos(yaw)), yaw};
    }
    const double x1 = X0 + FIRST_LEG_M;
    const double y1 = Y0 + 2.0 * HAIRPIN_RADIUS_M;
    const double s1 = FIRST_LEG_M + hairpin_m;
    if (s <= s1 + SECOND_LEG_M) {
      return PathPose{x1 - (s - s1), y1, M_PI};
    }
    const double x2 = x1 - SECOND_LEG_M;
    const double s2 = s1 + SECOND_LEG_M;
    if (s <= s2 + turn_m) {
      const double turned = (s - s2) / TURN_RADIUS_M;
      return PathPose{
        x2 - TURN_RADIUS_M * std::sin(turned), y1 - TURN_RADIUS_M * (1.0 - std::cos(turned)),
        M_PI + turned};
    }
    return PathPose{x2 - TURN_RADIUS_M, y1 - TURN_RADIUS_M - (s - s2 - turn_m), 1.5 * M_PI};
  };
  // 0.2 m to the left of the last leg, from its start down to 0.5 m above the first leg
  Boundary boundary;
  const double x = X0 + FIRST_LEG_M - SECOND_LEG_M - TURN_RADIUS_M + 0.2;
  constexpr int VERTEX_COUNT = 66;
  for (int k = 0; k < VERTEX_COUNT; ++k) {
    boundary.polyline.emplace_back(x, Y0 + 2.0 * HAIRPIN_RADIUS_M - TURN_RADIUS_M - 0.1 * k);
  }
  Constraint constraint;
  constraint.payload = boundary;

  expect_full_scan_lateral_bounds(make_path(pose, length_m, 0.1), {constraint});
}

}  // namespace autoware::safety_planner
