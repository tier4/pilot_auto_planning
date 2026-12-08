#pragma once

// Model helpers of first_order_dubins_bicycle.cu (anonymous namespace), in their own file so that
// other kernels of this model (first_order_dubins_bicycle_register_rollout.cuh) can share them.
namespace
{
using S = FirstOrderDubinsBicycleParams::StateIndex;
using C = FirstOrderDubinsBicycleParams::ControlIndex;

__host__ __device__ inline int accelDelayTapIndex(const int i)
{
  return static_cast<int>(S::ACCEL_CMD_D0) + i;
}

__host__ __device__ inline int steerDelayTapIndex(const int i)
{
  return static_cast<int>(S::STEER_CMD_D0) + i;
}

__host__ __device__ float restartBlend(const float velocity, const float release_velocity_threshold)
{
  const float threshold = fmaxf(release_velocity_threshold, 0.0F);
  if (threshold <= 1.0E-6F) {
    return 1.0F;
  }
  const float ratio = fminf(fmaxf(fabsf(velocity) / threshold, 0.0F), 1.0F);
  return ratio * ratio * (3.0F - 2.0F * ratio);
}

/** Bound an issued steering command relative to the last accepted command and command rate. */
__host__ __device__ void enforceSteeringCommandContinuity(
  const FirstOrderDubinsBicycleParams & p, const float * state, float * control)
{
  const float dt = FirstOrderDubinsBicycleParams::kControlDt;
  const float velocity = state[static_cast<int>(S::VEL_X)];
  const bool hold_active =
    state[static_cast<int>(S::SHORT_REFERENCE_STEERING_HOLD_ACTIVE)] > 0.5F ||
    (state[static_cast<int>(S::STEERING_COMMAND_HOLD_ACTIVE)] > 0.5F &&
     fabsf(velocity) < fmaxf(p.standstill_steer_hold_exit_velocity_mps, 0.0F));
  if (hold_active) {
    const float held_command = state[static_cast<int>(S::PREVIOUS_STEER_CMD)];
    control[static_cast<int>(C::STEER_CMD)] =
      fmaxf(fminf(held_command, p.max_steer_angle), -p.max_steer_angle);
    return;
  }
  const float blend = restartBlend(velocity, p.restart_velocity_threshold_mps);
  // Above the release speed, allow the complete steering-command range in one control step. The
  // physical actuator-rate and lateral-jerk limits remain active in state propagation.
  const float moving_rate_limit = 2.0F * fmaxf(p.max_steer_angle, 0.0F) / dt;
  const float stopped_rate_limit =
    fminf(fmaxf(p.restart_steer_command_rate_lim, 0.0F), moving_rate_limit);
  const float rate_limit = stopped_rate_limit + blend * (moving_rate_limit - stopped_rate_limit);
  // This permits a full command-rate reversal within one step after restart protection releases.
  const float moving_acceleration_limit = 2.0F * moving_rate_limit / dt;
  const float stopped_acceleration_limit = fmaxf(p.restart_steer_command_acceleration_lim, 0.0F);
  const float acceleration_limit =
    stopped_acceleration_limit + blend * (moving_acceleration_limit - stopped_acceleration_limit);

  const float previous_command = state[static_cast<int>(S::PREVIOUS_STEER_CMD)];
  const float previous_rate = state[static_cast<int>(S::PREVIOUS_STEER_CMD_RATE)];
  const int steer_index = static_cast<int>(C::STEER_CMD);
  float requested_rate = (control[steer_index] - previous_command) / dt;
  requested_rate = fmaxf(
    fminf(requested_rate, previous_rate + acceleration_limit * dt),
    previous_rate - acceleration_limit * dt);
  requested_rate = fmaxf(fminf(requested_rate, rate_limit), -rate_limit);
  control[steer_index] =
    fmaxf(fminf(previous_command + requested_rate * dt, p.max_steer_angle), -p.max_steer_angle);
}

/** Resolve plant-facing commands: front of each delay pipe, or raw u when N=0. */
__host__ __device__ void resolveDelayedControl(
  const FirstOrderDubinsBicycleParams & p, const float * state, const float * control,
  float & accel_cmd, float & steer_cmd)
{
  accel_cmd = control[static_cast<int>(C::ACCELERATION_CMD)];
  steer_cmd = control[static_cast<int>(C::STEER_CMD)];
  const int n_acc = clampInputDelaySteps(p.acc_delay_steps);
  const int n_steer = clampInputDelaySteps(p.steer_delay_steps);
  if (n_acc > 0) {
    accel_cmd = state[accelDelayTapIndex(0)];
  }
  if (n_steer > 0) {
    steer_cmd = state[steerDelayTapIndex(0)];
  }
}

/** Discrete ZOH shift: drop applied cmd, append newly issued cmd. */
__host__ __device__ void advanceInputDelayPipes(
  const FirstOrderDubinsBicycleParams & p, const float * state, float * next_state,
  const float * control)
{
  next_state[static_cast<int>(S::PREVIOUS_ACCEL_CMD)] =
    control[static_cast<int>(C::ACCELERATION_CMD)];
  next_state[static_cast<int>(S::PREVIOUS_STEER_CMD)] = control[static_cast<int>(C::STEER_CMD)];
  next_state[static_cast<int>(S::PREVIOUS_STEER_CMD_RATE)] =
    (control[static_cast<int>(C::STEER_CMD)] - state[static_cast<int>(S::PREVIOUS_STEER_CMD)]) /
    FirstOrderDubinsBicycleParams::kControlDt;
  next_state[static_cast<int>(S::STEERING_COMMAND_HOLD_ACTIVE)] =
    state[static_cast<int>(S::STEERING_COMMAND_HOLD_ACTIVE)] > 0.5F &&
        fabsf(next_state[static_cast<int>(S::VEL_X)]) <
          fmaxf(p.standstill_steer_hold_exit_velocity_mps, 0.0F)
      ? 1.0F
      : 0.0F;
  next_state[static_cast<int>(S::SHORT_REFERENCE_STEERING_HOLD_ACTIVE)] =
    state[static_cast<int>(S::SHORT_REFERENCE_STEERING_HOLD_ACTIVE)] > 0.5F ? 1.0F : 0.0F;
  constexpr int kMax = FirstOrderDubinsBicycleParams::kMaxInputDelaySteps;
  const int n_acc = clampInputDelaySteps(p.acc_delay_steps);
  const int n_steer = clampInputDelaySteps(p.steer_delay_steps);
  const float accel_cmd = control[static_cast<int>(C::ACCELERATION_CMD)];
  const float steer_cmd = control[static_cast<int>(C::STEER_CMD)];

  // Fixed trip count so the compiler can fully unroll (n_* chosen at runtime).
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
  for (int i = 0; i < kMax; ++i) {
    if (i < n_acc - 1) {
      next_state[accelDelayTapIndex(i)] = state[accelDelayTapIndex(i + 1)];
    } else if (n_acc > 0 && i == n_acc - 1) {
      next_state[accelDelayTapIndex(i)] = accel_cmd;
    } else {
      next_state[accelDelayTapIndex(i)] = 0.0F;
    }

    if (i < n_steer - 1) {
      next_state[steerDelayTapIndex(i)] = state[steerDelayTapIndex(i + 1)];
    } else if (n_steer > 0 && i == n_steer - 1) {
      next_state[steerDelayTapIndex(i)] = steer_cmd;
    } else {
      next_state[steerDelayTapIndex(i)] = 0.0F;
    }
  }
}

// Only the six continuous states have nonzero derivatives. Named fields allow scalar
// replacement without a dynamically indexed thread-local array in the cooperative GPU path.
struct FirstOrderDubinsDerivatives
{
  float acceleration;
  float velocity;
  float yaw;
  float x;
  float y;
  float steering;

  __host__ __device__ __forceinline__ float component(const int index) const
  {
    static_assert(
      static_cast<int>(S::NUM_STATES) ==
        6 + 2 * FirstOrderDubinsBicycleParams::kMaxInputDelaySteps + 5,
      "Update derivative selection when extending the continuous/discrete state layout");
    switch (static_cast<S>(index)) {
      case S::ACCELERATION:
        return acceleration;
      case S::VEL_X:
        return velocity;
      case S::YAW:
        return yaw;
      case S::POS_X:
        return x;
      case S::POS_Y:
        return y;
      case S::STEER_ANGLE:
        return steering;
      default:
        // Delay taps, command history and hold flags advance discretely in step().
        return 0.0F;
    }
  }
};

__host__ __device__ __forceinline__ FirstOrderDubinsDerivatives firstOrderDubinsDerivativeValues(
  const FirstOrderDubinsBicycleParams & p, const float * state, const float * control)
{
  const float v = state[static_cast<int>(S::VEL_X)];
  const float yaw = state[static_cast<int>(S::YAW)];
  const float steer = state[static_cast<int>(S::STEER_ANGLE)];
  const float accel = state[static_cast<int>(S::ACCELERATION)];
  float accel_cmd = 0.0F;
  float steer_cmd = 0.0F;
  resolveDelayedControl(p, state, control, accel_cmd, steer_cmd);

  const float accel_tau = fmaxf(p.accel_time_constant, 1.0E-4F);
  const float steer_tau = fmaxf(p.steer_time_constant, 1.0E-4F);

  FirstOrderDubinsDerivatives result;
  result.acceleration = (accel_cmd - accel) / accel_tau;
  result.velocity = accel;
  result.yaw = (v / p.wheel_base) * tanf(steer);

  float sin_yaw = 0.0F;
  float cos_yaw = 0.0F;
  sincosf(yaw, &sin_yaw, &cos_yaw);
  result.x = v * cos_yaw;
  result.y = v * sin_yaw;

  // Sampled controls are target steering angles and may jump because of rollout noise. Clamp the
  // realized actuator derivative here so every host/device integration step remains achievable.
  const float steer_dot = clampSteerRate(p, v, (steer_cmd - steer) / steer_tau);
  result.steering = steer_dot;
  return result;
}

__host__ __device__ void firstOrderDubinsBicycleDeriv(
  const FirstOrderDubinsBicycleParams & p, const float * state, const float * control,
  float * state_der)
{
  const auto derivative = firstOrderDubinsDerivativeValues(p, state, control);
  for (int i = 0; i < static_cast<int>(S::NUM_STATES); ++i) {
    state_der[i] = derivative.component(i);
  }
}
// Transition outputs must be computed before the caller advances/swaps the state buffers.
// Rate costs use realized increments, including actuator lag, queue delay and saturation.
__host__ __device__ void transitionRates(
  const FirstOrderDubinsBicycleParams & p, const float * state, const float * next_state,
  const float * control, float * output, const float dt)
{
#ifdef __CUDA_ARCH__
  // All Y workers reach the caller's barriers; only one writes each rollout's outputs.
  if (threadIdx.y != 0) return;
#endif
  using O = FirstOrderDubinsBicycleParams::OutputIndex;
  const float inv_dt = 1.0F / dt;
  const float acceleration_rate =
    (next_state[static_cast<int>(S::ACCELERATION)] - state[static_cast<int>(S::ACCELERATION)]) *
    inv_dt;
  const float steering_rate =
    (next_state[static_cast<int>(S::STEER_ANGLE)] - state[static_cast<int>(S::STEER_ANGLE)]) *
    inv_dt;
  const float v = state[static_cast<int>(S::VEL_X)];
  const float acceleration = (next_state[static_cast<int>(S::VEL_X)] - v) * inv_dt;
  const float steering = state[static_cast<int>(S::STEER_ANGLE)];
  const float wheel_base = fmaxf(p.wheel_base, 1.0E-4F);
  const float cosine = cosf(steering);
  const float curvature = tanf(steering) / wheel_base;
  const float curvature_rate = steering_rate / (wheel_base * fmaxf(cosine * cosine, 1.0E-6F));
  output[static_cast<int>(O::LONGITUDINAL_JERK)] = acceleration_rate;
  output[static_cast<int>(O::STEERING_RATE)] = steering_rate;
  // Preserve the lateral component of inertial jerk expressed in the vehicle frame:
  // d(v^2*kappa)/dt + yaw_rate*a = v^2*kappa_dot + 3*v*a*kappa.
  // Evaluate the stage derivative at the pre-step state with realized rates.
  output[static_cast<int>(O::LATERAL_JERK)] =
    v * v * curvature_rate + 3.0F * v * acceleration * curvature;
  output[static_cast<int>(O::ACCEL_COMMAND_RATE)] =
    (control[static_cast<int>(C::ACCELERATION_CMD)] -
     state[static_cast<int>(S::PREVIOUS_ACCEL_CMD)]) *
    inv_dt;
  output[static_cast<int>(O::STEER_COMMAND_RATE)] =
    (control[static_cast<int>(C::STEER_CMD)] - state[static_cast<int>(S::PREVIOUS_STEER_CMD)]) *
    inv_dt;
}

/** Euler step of state component i, then that component's limit (updateState). */
__host__ __device__ __forceinline__ float integrateStateComponent(
  const FirstOrderDubinsBicycleParams & p, const int i, const float state, const float state_der,
  const float dt)
{
  float next = state + state_der * dt;
  if (i == static_cast<int>(S::VEL_X) && p.prevent_reverse_velocity) {
    next = fmaxf(next, 0.0F);
  }
  if (i == static_cast<int>(S::YAW)) {
    next = angle_utils::normalizeAngle(next);
  }
  if (i == static_cast<int>(S::STEER_ANGLE)) {
    next = fmaxf(fminf(next, p.max_steer_angle), -p.max_steer_angle);
  }
  if (i == static_cast<int>(S::ACCELERATION)) {
    next = fmaxf(fminf(next, p.max_accel), p.min_accel);
  }
  return next;
}

/** prevent_reverse_velocity: limit the acceleration command so that it cannot reverse the vehicle.
 */
__host__ __device__ __forceinline__ void preventReverseCommand(
  const FirstOrderDubinsBicycleParams & p, const float * state, float * control)
{
  if (!p.prevent_reverse_velocity) return;
  const int acceleration_idx = static_cast<int>(C::ACCELERATION_CMD);
  const float velocity = state[static_cast<int>(S::VEL_X)];
  const float acceleration_command = control[acceleration_idx];
  if (
    velocity >= 0.0F &&
    velocity + acceleration_command * FirstOrderDubinsBicycleParams::kControlDt < 0.0F) {
    control[acceleration_idx] = -velocity / FirstOrderDubinsBicycleParams::kControlDt;
  }
}
}  // namespace
