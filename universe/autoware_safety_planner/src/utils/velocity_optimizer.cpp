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

// cspell:ignore igamma isigma
#include "velocity_optimizer.hpp"

#include "csc_matrix.hpp"

#include <Eigen/Sparse>
#include <autoware/osqp_interface/osqp_interface.hpp>
#include <autoware_utils_geometry/geometry.hpp>
#include <rclcpp/duration.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

namespace autoware::safety_planner
{

namespace
{

constexpr double STOP_VELOCITY_MPS = 1.0e-3;

//! JerkFilteredSmoother::forwardJerkFilter on a uniform grid: from (v, a), accelerate at the jerk
//! j_max up to a_max, clipped by v_max. Only the velocity is kept, the QP takes nothing else
std::vector<double> forward_jerk_filter(
  double v, double a, const double a_max, const double j_max, const double j_min,
  const std::vector<double> & v_max, const double ds)
{
  // The time a start from rest at the jerk j_max takes over ds, which bounds the step at low speed
  const double max_dt = std::cbrt(6.0 * ds / j_max);
  std::vector<double> filtered(v_max.size());
  for (std::size_t i = 0; i < v_max.size(); ++i) {
    if (i > 0) {
      const double dt = std::min(ds / std::max(v, 1.0e-6), max_dt);
      if (a > a_max) {
        const double j = std::max((a_max - a) / dt, j_min);
        v += a * dt + 0.5 * j * dt * dt;
        a += j * dt;
      } else if (a + j_max * dt >= a_max) {
        const double j = std::min((a_max - a) / dt, j_max);
        v += a * dt + 0.5 * j * dt * dt;
        a = a_max;
      } else {
        v += a * dt + 0.5 * j_max * dt * dt;
        a += j_max * dt;
      }
    }
    if (v > v_max[i]) {
      v = v_max[i];
      a = 0.0;
    }
    if (v < 0.0) {
      v = 0.0;
      a = 0.0;
    }
    filtered[i] = v;
  }
  return filtered;
}

//! JerkFilteredSmoother::mergeFilteredTrajectory: the smaller of the two, except that an ego
//! faster than the backward profile first brakes into it at the jerk j_min. Unlike there, the
//! braking is released at -j_min once the excess left is what the release takes: braking at j_min
//! all the way meets the backward profile with a kink, and the QP, bounded by this profile, can
//! only stay under it by braking harder than a_min before it. Nor is it capped by the forward
//! profile, which cuts an ego over v_max down to v_max on its first point. The steps follow the
//! discretization of the QP (b' = 2a over each interval), so that the QP can ride on the profile
std::vector<double> merge_filtered(
  const double v0, const double a0, const double a_min, const double j_min,
  const std::vector<double> & forward, const std::vector<double> & backward, const double ds)
{
  const std::size_t n = forward.size();
  std::vector<double> merged(n);
  std::size_t i = 0;
  if (backward.front() < v0) {
    const double max_dt = std::cbrt(6.0 * ds / std::abs(j_min));
    double v = v0;
    double a = a0;
    while (i + 1 < n && backward[i] < v) {
      merged[i] = v;
      v = std::sqrt(std::max(v * v + 2.0 * a * ds, 0.0));
      const double dt = std::min(ds / std::max(v, 1.0e-6), max_dt);
      const double release_drop = a * a / (2.0 * std::abs(j_min));
      const double j = a < 0.0 && v - release_drop <= backward[i + 1]
                         ? std::min(-a / dt, std::abs(j_min))
                         : std::max((a_min - a) / dt, j_min);
      a += j * dt;
      ++i;
    }
  }
  for (; i < n; ++i) {
    merged[i] = std::min(forward[i], backward[i]);
  }
  return merged;
}

//! [m/s] a floor on the mean speed of a grid interval, where the jerk divides by it
constexpr double MIN_MEAN_SPEED_MPS = 0.1;

double mean_speed(const std::vector<double> & v, const std::size_t i)
{
  return std::max(0.5 * (v[i] + v[i + 1]), MIN_MEAN_SPEED_MPS);
}

//! Raises ref to the fastest braking from (v0, a0) in the QP's own model, the jerk linearized at
//! ref: below it the speed bound cannot be met from the start, whatever the plan. The braking
//! tightens at j_min until a_min; an a0 already below a_min is released towards a_min no faster
//! than j_max, as the QP's jerk rows allow (it cannot jump back to a_min). 0 once stopped
void raise_to_fastest_braking(
  std::vector<double> & ref, const double v0, const double a0, const double a_min,
  const double j_min, const double j_max, const double ds)
{
  const double two_ds = 2.0 * ds;
  const double release_step = j_max * ds;
  const double tighten_step = j_min * ds;
  double b = v0 * v0;
  double a = a0;
  ref.front() = std::max(ref.front(), v0);
  for (std::size_t i = 0; i + 1 < ref.size(); ++i) {
    b = std::max(0.0, b + two_ds * a);
    ref[i + 1] = std::max(ref[i + 1], std::sqrt(b));
    const double v_mean = mean_speed(ref, i);
    if (b <= 0.0) {
      a = 0.0;
    } else if (a < a_min) {
      a = std::min(a_min, a + release_step / v_mean);
    } else {
      a = std::max(a_min, a + tighten_step / v_mean);
    }
  }
}

//! [m/s] the fastest braking from (v0, a0) at every grid point, the jerk linearized at the speed
//! reached
std::vector<double> fastest_braking(
  const double v0, const double a0, const double a_min, const double j_min, const double j_max,
  const double ds, const std::size_t n)
{
  std::vector<double> v(n, std::numeric_limits<double>::lowest());
  raise_to_fastest_braking(v, v0, a0, a_min, j_min, j_max, ds);
  return v;
}

TrajectoryPoint make_trajectory_point(
  const PathPointTrajectory & path, const double s, const double t, const double vel,
  const double acc, const double wheel_base_m)
{
  const double kappa = path.curvature(s);
  TrajectoryPoint point;
  point.time_from_start = rclcpp::Duration::from_seconds(t);
  // The road z, not the ego z: the longitudinal controller reads the slope it compensates from
  // the z of the trajectory
  point.pose.position = path.compute(s).point.pose.position;
  point.pose.orientation = autoware_utils_geometry::create_quaternion_from_yaw(path.azimuth(s));
  point.longitudinal_velocity_mps = static_cast<float>(vel);
  point.acceleration_mps2 = static_cast<float>(acc);
  point.heading_rate_rps = static_cast<float>(vel * kappa);
  point.front_wheel_angle_rad = static_cast<float>(std::atan(kappa * wheel_base_m));
  return point;
}

}  // namespace

std::optional<VelocityOptimizerResult> optimize_velocity(
  const std::vector<double> & v_max, const double ds, const double v0,
  const std::optional<double> a0, const VelocityOptimizerParams & params)
{
  // A start that stops inside the first interval drives b below 0 at its end, which no plan
  // can follow: it brakes at the mean deceleration that stops at the end of the interval instead
  const double v0_sq = v0 * v0;
  std::optional<double> a_init = a0;
  if (a_init && v0_sq + 2.0 * ds * *a_init < 0.0) {
    a_init = -v0_sq / (2.0 * ds);
  }
  // The filters and the linearization need a start; with a0 free it is the one at rest
  const double a_start = a_init.value_or(0.0);
  // The points after the first stop stay stopped and are left out of the QP
  const auto stop_it =
    std::find_if(v_max.begin(), v_max.end(), [](const double v) { return v < STOP_VELOCITY_MPS; });
  const auto n = static_cast<std::size_t>(
    stop_it == v_max.end() ? v_max.size() : std::distance(v_max.begin(), stop_it) + 1);
  const std::vector<double> limit(v_max.begin(), v_max.begin() + static_cast<std::ptrdiff_t>(n));
  // The filtered profile is both the soft bound on v and the velocity the pseudo jerk is
  // linearized around, as in JerkFilteredSmoother
  const auto build_ref = [&](const std::vector<double> & caps) {
    const auto forward = forward_jerk_filter(
      v0, std::max(a_start, params.a_min), params.a_max, params.j_max, params.j_min, caps, ds);
    std::vector<double> reversed(caps.rbegin(), caps.rend());
    auto backward = forward_jerk_filter(
      reversed.front(), 0.0, std::abs(params.a_min), std::abs(params.j_min),
      -std::abs(params.j_max), reversed, ds);
    std::reverse(backward.begin(), backward.end());
    auto ref = merge_filtered(v0, a_start, params.a_min, params.j_min, forward, backward, ds);
    // The second point is where (v0, a0) leads whatever the plan; a bound below it is always
    // violated, which slows OSQP down to thousands of iterations
    if (a_init && n > 1) {
      ref[1] = std::max(ref[1], std::sqrt(std::max(v0_sq + 2.0 * *a_init * ds, 0.0)));
    }
    return ref;
  };
  // Bounds below the fastest braking from the start are out of reach and only make the QP break
  // the jerk limit, slowly. The caps are raised to it before the filters (braking linearized at its
  // own speed), ref after them (linearized at ref, as the QP's jerk rows are). Not when ref then
  // stays above 0 at a stop point ahead: the stop would be lifted, so ref is rebuilt from the
  // unraised caps and the soft QP brakes harder than the limits instead
  const double a_braking_start = a_init ? *a_init : params.a_min;
  const auto braking_v =
    fastest_braking(v0, a_braking_start, params.a_min, params.j_min, params.j_max, ds, n);
  std::vector<double> raised_caps(n);
  for (std::size_t i = 0; i < n; ++i) {
    raised_caps[i] = std::max(limit[i], braking_v[i]);
  }
  auto ref = build_ref(raised_caps);
  raise_to_fastest_braking(ref, v0, a_braking_start, params.a_min, params.j_min, params.j_max, ds);
  const bool stop_out_of_reach = limit.back() < STOP_VELOCITY_MPS && ref.back() > STOP_VELOCITY_MPS;
  if (stop_out_of_reach) {
    ref = build_ref(limit);
  }

  // x = [b (v^2), a, delta (over v^2), sigma (over a), gamma (over j)], n each
  const auto ni = static_cast<int>(n);
  const int ib = 0;
  const int ia = ni;
  const int idelta = 2 * ni;
  const int isigma = 3 * ni;
  const int igamma = 4 * ni;
  const int num_variables = 5 * ni;
  const int num_rows = 4 * ni;

  // Only the upper triangle of P, as OSQP takes it
  std::vector<Eigen::Triplet<double>> p_entries;
  std::vector<double> q(static_cast<std::size_t>(num_variables), 0.0);
  for (int i = 0; i + 1 < ni; ++i) {
    const double ref_v = 0.5 * (ref[i] + ref[i + 1]);
    const double w = params.jerk_weight * (ref_v / ds) * (ref_v / ds) * ds;
    p_entries.emplace_back(ia + i, ia + i, w);
    p_entries.emplace_back(ia + i + 1, ia + i + 1, w);
    p_entries.emplace_back(ia + i, ia + i + 1, -w);
  }
  for (int i = 0; i < ni; ++i) {
    // Maximizes v^2 / v_ref^2 over the arc length; left out where v_ref is too small to divide by
    if (ref[i] > 0.01) {
      q[static_cast<std::size_t>(ib + i)] = -(i + 1 < ni ? ds : 1.0) / (ref[i] * ref[i]);
    }
    p_entries.emplace_back(idelta + i, idelta + i, params.over_v_weight);
    p_entries.emplace_back(isigma + i, isigma + i, params.over_a_weight);
    p_entries.emplace_back(igamma + i, igamma + i, params.over_j_weight);
  }
  Eigen::SparseMatrix<double> p_matrix(num_variables, num_variables);
  p_matrix.setFromTriplets(p_entries.begin(), p_entries.end());

  std::vector<Eigen::Triplet<double>> a_entries;
  std::vector<double> lower(static_cast<std::size_t>(num_rows));
  std::vector<double> upper(static_cast<std::size_t>(num_rows));
  // An a0 outside [a_min, a_max] is held: the range widens to what a0 can reach at the nominal
  // jerk, or the fixed slack it would cost loosens the solver's stopping test for every variable
  std::vector<double> a_lower(n, params.a_min);
  std::vector<double> a_upper(n, params.a_max);
  if (a_init && (*a_init < params.a_min || *a_init > params.a_max)) {
    const double release_step = params.j_max * ds;
    const double tighten_step = params.j_min * ds;
    double reach_lower = *a_init;
    double reach_upper = *a_init;
    for (std::size_t i = 0; i < n; ++i) {
      a_lower[i] = std::min(params.a_min, reach_lower);
      a_upper[i] = std::max(params.a_max, reach_upper);
      if (i + 1 < n) {
        const double v_mean = mean_speed(ref, i);
        reach_lower += release_step / v_mean;
        reach_upper += tighten_step / v_mean;
      }
    }
  }
  int row = 0;
  const auto bound = [&](const double lo, const double hi) {
    lower[static_cast<std::size_t>(row)] = lo;
    upper[static_cast<std::size_t>(row)] = hi;
    ++row;
  };
  // b may go negative through delta: b >= 0 alone is infeasible for v = 0 with a < 0, and a
  // negative b is read as a stop
  for (int i = 0; i < ni; ++i) {
    a_entries.emplace_back(row, ib + i, 1.0);
    a_entries.emplace_back(row, idelta + i, -1.0);
    bound(0.0, ref[i] * ref[i]);
  }
  for (int i = 0; i < ni; ++i) {
    a_entries.emplace_back(row, ia + i, 1.0);
    a_entries.emplace_back(row, isigma + i, -1.0);
    if (ref[i] < STOP_VELOCITY_MPS) {
      bound(0.0, 0.0);
    } else {
      bound(a_lower[static_cast<std::size_t>(i)], a_upper[static_cast<std::size_t>(i)]);
    }
  }
  // j = da/ds * v, with v frozen at the reference
  for (int i = 0; i + 1 < ni; ++i) {
    const double ref_v = 0.5 * (ref[i] + ref[i + 1]);
    a_entries.emplace_back(row, ia + i, -ref_v);
    a_entries.emplace_back(row, ia + i + 1, ref_v);
    a_entries.emplace_back(row, igamma + i, -ds);
    bound(params.j_min * ds, params.j_max * ds);
  }
  // db/ds = 2a
  for (int i = 0; i + 1 < ni; ++i) {
    a_entries.emplace_back(row, ib + i, -1.0);
    a_entries.emplace_back(row, ib + i + 1, 1.0);
    a_entries.emplace_back(row, ia + i, -2.0 * ds);
    bound(0.0, 0.0);
  }
  a_entries.emplace_back(row, ib, 1.0);
  bound(v0_sq, v0_sq);
  // Hard when free: a slack on the first acceleration would go straight to the controller
  a_entries.emplace_back(row, ia, 1.0);
  if (a_init) {
    bound(*a_init, *a_init);
  } else {
    bound(params.a_min, params.a_max);
  }
  Eigen::SparseMatrix<double> a_matrix(num_rows, num_variables);
  a_matrix.setFromTriplets(a_entries.begin(), a_entries.end());

  // eps_rel 1e-3 (OSQP_interface sets 1e-4) is 0.1 on b ~ 100, 0.005 m/s; at 1e-4 a start at the
  // limit takes a few thousand iterations
  constexpr double OSQP_EPS_ABS = 1.0e-4;
  constexpr double OSQP_EPS_REL = 1.0e-3;
  osqp_interface::OSQPInterface solver(
    to_csc(p_matrix), to_csc(a_matrix), q, lower, upper, OSQP_EPS_ABS);
  solver.updateEpsRel(OSQP_EPS_REL);
  const auto result = solver.optimize();
  if (
    result.solution_status != OSQP_SOLVED ||
    result.primal_solution.size() != static_cast<std::size_t>(num_variables)) {
    return std::nullopt;
  }

  VelocityOptimizerResult output;
  output.v.assign(v_max.size(), 0.0);
  output.a.assign(v_max.size(), 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double b = result.primal_solution[static_cast<std::size_t>(ib) + i];
    const double a = result.primal_solution[static_cast<std::size_t>(ia) + i];
    if (!std::isfinite(b) || !std::isfinite(a)) {
      return std::nullopt;
    }
    output.v[i] = std::sqrt(std::max(b, 0.0));
    output.a[i] = a;
  }
  return output;
}

namespace
{

//! The profile on the time grid t = k * time_step_s
struct TimedVelocityProfile
{
  std::vector<double> sigma;  //!< [m] arc length from the first point of v_max
  std::vector<double> v;      //!< [m/s]
  std::vector<double> a;      //!< [m/s^2]
};

//! optimize_velocity, then back onto num_points of the time grid. An interval at standstill at
//! both ends is never left; past the end of the grid the last speed is held
std::optional<TimedVelocityProfile> apply_velocity_optimizer(
  const std::vector<double> & v_max, const double ds, const InitialMotion & initial,
  const VelocityOptimizerParams & params, const std::size_t num_points, const double time_step_s)
{
  const auto profile = optimize_velocity(v_max, ds, initial.v, initial.a, params);
  if (!profile) {
    return std::nullopt;
  }

  const auto & v = profile->v;
  const auto & a = profile->a;
  TimedVelocityProfile output;
  output.sigma.reserve(num_points);
  output.v.reserve(num_points);
  output.a.reserve(num_points);
  std::size_t i = 0;
  double t_i = 0.0;
  double seg_dt = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < num_points; ++k) {
    const double t = static_cast<double>(k) * time_step_s;
    while (i + 1 < v.size()) {
      const double v_sum = v[i] + v[i + 1];
      seg_dt = v_sum > 1e-6 ? 2.0 * ds / v_sum : std::numeric_limits<double>::infinity();
      if (t_i + seg_dt > t) {
        break;
      }
      t_i += seg_dt;
      ++i;
    }
    double sigma = static_cast<double>(i) * ds;
    double vel = 0.0;
    double acc = 0.0;
    if (i + 1 < v.size() && std::isfinite(seg_dt)) {
      const double tau = t - t_i;
      const double a_seg = (v[i + 1] * v[i + 1] - v[i] * v[i]) / (2.0 * ds);
      sigma += v[i] * tau + 0.5 * a_seg * tau * tau;
      vel = v[i] + a_seg * tau;
      acc = a[i] + (a[i + 1] - a[i]) * tau / seg_dt;
    } else if (i + 1 == v.size()) {
      sigma += v[i] * (t - t_i);
      vel = v[i];
    }
    output.sigma.push_back(sigma);
    output.v.push_back(vel);
    output.a.push_back(acc);
  }
  return output;
}

}  // namespace

std::optional<TrajectoryPoints> plan_velocity(
  const PathPointTrajectory & path, const double s0, const InitialMotion & initial,
  const VelocityPlanningParams & params, const std::size_t num_points, const double time_step_s)
{
  const double path_length = path.length();
  const auto bases = path.get_underlying_bases();
  const auto speed_limit_at = [&](const double s) {
    return static_cast<double>(path.compute(s).point.longitudinal_velocity_mps);
  };

  double s_stop = path_length;
  if (s0 <= path_length && speed_limit_at(s0) < STOP_VELOCITY_MPS) {
    s_stop = s0;
  } else {
    for (auto it = std::upper_bound(bases.begin(), bases.end(), s0); it != bases.end(); ++it) {
      if (speed_limit_at(*it) < STOP_VELOCITY_MPS) {
        s_stop = *it;
        break;
      }
    }
  }
  s_stop = std::max(s_stop, s0);

  constexpr double MIN_GRID_LENGTH_M = 0.01;
  const double length = std::min(path_length - s0, params.max_length_m);
  // Not the QP for a stop within one grid interval: it would step the velocity to 0 at the stop
  const double stop_dist = s_stop - s0;
  const bool near_stop = stop_dist < params.resolution_m;
  const bool brake_to_stop =
    near_stop && initial.a && initial.v > STOP_VELOCITY_MPS &&
    initial.v * initial.v <= 2.0 * std::abs(params.optimizer.a_min) * stop_dist;
  if (length < MIN_GRID_LENGTH_M || (near_stop && !brake_to_stop)) {
    // a_min rather than 0 while the ego still moves: with no feedforward the controller brakes on
    // the velocity error alone, too weakly at a crawl to overcome the creep of the vehicle
    const double acc = initial.a && initial.v > STOP_VELOCITY_MPS ? params.optimizer.a_min : 0.0;
    TrajectoryPoints points;
    points.reserve(num_points);
    for (std::size_t k = 0; k < num_points; ++k) {
      const double ratio = static_cast<double>(k) / static_cast<double>(num_points - 1);
      points.push_back(make_trajectory_point(
        path, s0 + ratio * stop_dist, static_cast<double>(k) * time_step_s, 0.0, acc,
        params.wheel_base_m));
    }
    return points;
  }
  if (brake_to_stop) {
    const double decel = initial.v * initial.v / (2.0 * stop_dist);
    const double t_stop = initial.v / decel;
    TrajectoryPoints points;
    points.reserve(num_points);
    for (std::size_t k = 0; k < num_points; ++k) {
      const double t_k = static_cast<double>(k) * time_step_s;
      const double t = std::min(t_k, t_stop);
      points.push_back(make_trajectory_point(
        path, std::min(s0 + initial.v * t - 0.5 * decel * t * t, s_stop), t_k,
        t_k < t_stop ? initial.v - decel * t : 0.0, t_k < t_stop ? -decel : 0.0,
        params.wheel_base_m));
    }
    return points;
  }

  constexpr std::size_t MIN_INTERVALS = 10;
  const auto intervals =
    std::max(static_cast<std::size_t>(std::ceil(length / params.resolution_m)), MIN_INTERVALS);
  const double ds = length / static_cast<double>(intervals);
  constexpr double EPS = 1e-6;
  std::vector<double> v_max(intervals + 1);
  // The steer rate is averaged over steer_rate_window_m, around the interval ending at the grid
  // point: read over one interval, a short wiggle of the curvature of the path, which the steering
  // does not follow, lowers the speed bound and brakes the plan hard
  std::vector<double> steers(intervals + 1);
  for (std::size_t i = 0; i <= intervals; ++i) {
    steers[i] = std::atan(path.curvature(s0 + static_cast<double>(i) * ds) * params.wheel_base_m);
  }
  const auto window = std::max<std::size_t>(
    1, static_cast<std::size_t>(std::lround(params.steer_rate_window_m / ds)));
  for (std::size_t i = 0; i <= intervals; ++i) {
    const double s = s0 + static_cast<double>(i) * ds;
    const double lo = std::clamp(s - ds + EPS, 0.0, path_length);
    const double hi = s + ds - EPS;
    double v = hi >= path_length ? 0.0 : speed_limit_at(lo);
    for (auto it = std::upper_bound(bases.begin(), bases.end(), lo); it != bases.end() && *it <= hi;
         ++it) {
      v = std::min(v, speed_limit_at(*it));
    }
    const double kappa = path.curvature(s);
    if (std::abs(kappa) > 1e-6) {
      v = std::min(v, std::sqrt(params.lat_accel / std::abs(kappa)));
    }
    double steer_grad = 0.0;  // [rad/m]
    if (i > 0) {
      const std::size_t last = std::min(intervals, i + window / 2);
      const std::size_t span = std::min(last, window);
      steer_grad = std::abs(steers[last] - steers[last - span]) / (static_cast<double>(span) * ds);
    }
    if (steer_grad > 1e-6) {
      v = std::min(v, params.steer_rate / steer_grad);
    }
    v_max[i] = v;
  }

  const auto profile =
    apply_velocity_optimizer(v_max, ds, initial, params.optimizer, num_points, time_step_s);
  if (!profile) {
    return std::nullopt;
  }

  const bool stop_on_grid = s_stop <= s0 + length + EPS;
  TrajectoryPoints points;
  points.reserve(num_points);
  for (std::size_t k = 0; k < num_points; ++k) {
    double s = std::min(s0 + profile->sigma[k], path_length);
    double v = profile->v[k];
    double a = profile->a[k];
    if (stop_on_grid && s >= s_stop) {
      s = s_stop;
      v = 0.0;
      a = 0.0;
    }
    points.push_back(make_trajectory_point(
      path, s, static_cast<double>(k) * time_step_s, v, a, params.wheel_base_m));
  }
  return points;
}

}  // namespace autoware::safety_planner
