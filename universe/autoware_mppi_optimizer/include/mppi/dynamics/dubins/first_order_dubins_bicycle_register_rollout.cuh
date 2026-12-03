#pragma once
// Register-resident rollout dynamics for FirstOrderDubinsBicycle with the colored-noise sampler.
//
// One thread per rollout keeps the 27-float state, the 2 controls and the 13 outputs in registers
// and evaluates the same per-step operations, in the same order and with the same expressions, as
// rolloutDynamicsKernel + FirstOrderDubinsBicycle (control deadband/clamp, steering continuity,
// prevent-reverse rule, derivative, state clamps, input-delay pipes, stateToOutput, transition
// rates). Results (y_d and the written-back constrained controls) are bitwise identical.
//
// The outputs are first staged in shared memory for S steps; each warp then writes every lane's
// contiguous S x 13-float chunk with consecutive lanes on consecutive addresses. On the target GPU
// the original kernel spends ~88% of its time on scattered 52-byte output stores.
//
// Included by the interface translation unit after the model and sampler headers (the model's
// helpers live in an anonymous namespace of first_order_dubins_bicycle.cu).
#include <mppi/core/mppi_common.cuh>
#include <mppi/dynamics/dubins/first_order_dubins_bicycle.cuh>
#include <mppi/sampling_distributions/colored_noise/colored_noise.cuh>
#include <mppi/cost_functions/dubins/first_order_dubins_bicycle_cost.cuh>

#include <cuda_fp16.h>

#include <cstdlib>

// Compact rollout outputs (kCompactOutputsExact / kCompactOutputsRounded), see CompactCostOutputs.
// Mode 1 (11 words): v, x, y, yaw, steer, accel, lateral jerk, longitudinal jerk, steering rate,
//   accel command rate, steer command rate. BASELINK_VEL_B_X = v, BASELINK_VEL_B_Y = 0 and
//   TOTAL_VELOCITY = |v| are what stateToOutput writes, so expand() rebuilds them exactly.
// Mode 2 (9 words): the same six floats, then the five jerk/rate outputs as fp16 pairs
//   (round to nearest, saturated to +-65504; relative error <= 2^-11).
namespace mppi_compact_outputs
{
using O = FirstOrderDubinsBicycleParams::OutputIndex;
__host__ __device__ constexpr int words(const int mode) { return mode == 2 ? 9 : 11; }
__device__ __forceinline__ float sat16(const float v) { return fminf(fmaxf(v, -65504.0F), 65504.0F); }
__device__ __forceinline__ float pairWord(const float a, const float b)
{
  const __half2 h = __floats2half2_rn(sat16(a), sat16(b));
  return *reinterpret_cast<const float *>(&h);
}
template <int MODE>
__device__ __forceinline__ void pack(const float * y, float * w)
{
  w[0] = y[static_cast<int>(O::BASELINK_VEL_B_X)];
  w[1] = y[static_cast<int>(O::BASELINK_POS_I_X)];
  w[2] = y[static_cast<int>(O::BASELINK_POS_I_Y)];
  w[3] = y[static_cast<int>(O::YAW)];
  w[4] = y[static_cast<int>(O::STEER_ANGLE)];
  w[5] = y[static_cast<int>(O::ACCELERATION)];
  if constexpr (MODE == 1) {
    w[6] = y[static_cast<int>(O::LATERAL_JERK)];
    w[7] = y[static_cast<int>(O::LONGITUDINAL_JERK)];
    w[8] = y[static_cast<int>(O::STEERING_RATE)];
    w[9] = y[static_cast<int>(O::ACCEL_COMMAND_RATE)];
    w[10] = y[static_cast<int>(O::STEER_COMMAND_RATE)];
  } else {
    w[6] = pairWord(y[static_cast<int>(O::LATERAL_JERK)], y[static_cast<int>(O::LONGITUDINAL_JERK)]);
    w[7] = pairWord(y[static_cast<int>(O::STEERING_RATE)], y[static_cast<int>(O::ACCEL_COMMAND_RATE)]);
    w[8] = pairWord(y[static_cast<int>(O::STEER_COMMAND_RATE)], 0.0F);
  }
}
template <int MODE>
__device__ __forceinline__ void expand(const float * w, float * y)
{
  y[static_cast<int>(O::BASELINK_VEL_B_X)] = w[0];
  y[static_cast<int>(O::BASELINK_VEL_B_Y)] = 0.0F;
  y[static_cast<int>(O::BASELINK_POS_I_X)] = w[1];
  y[static_cast<int>(O::BASELINK_POS_I_Y)] = w[2];
  y[static_cast<int>(O::YAW)] = w[3];
  y[static_cast<int>(O::STEER_ANGLE)] = w[4];
  y[static_cast<int>(O::ACCELERATION)] = w[5];
  y[static_cast<int>(O::TOTAL_VELOCITY)] = fabsf(w[0]);
  if constexpr (MODE == 1) {
    y[static_cast<int>(O::LATERAL_JERK)] = w[6];
    y[static_cast<int>(O::LONGITUDINAL_JERK)] = w[7];
    y[static_cast<int>(O::STEERING_RATE)] = w[8];
    y[static_cast<int>(O::ACCEL_COMMAND_RATE)] = w[9];
    y[static_cast<int>(O::STEER_COMMAND_RATE)] = w[10];
  } else {
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&w[6]));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&w[7]));
    const float2 c = __half22float2(*reinterpret_cast<const __half2 *>(&w[8]));
    y[static_cast<int>(O::LATERAL_JERK)] = a.x;
    y[static_cast<int>(O::LONGITUDINAL_JERK)] = a.y;
    y[static_cast<int>(O::STEERING_RATE)] = b.x;
    y[static_cast<int>(O::ACCEL_COMMAND_RATE)] = b.y;
    y[static_cast<int>(O::STEER_COMMAND_RATE)] = c.x;
  }
}
}  // namespace mppi_compact_outputs

namespace mppi_register_rollout
{
template <class DYN_T, int S, int COMPACT = 0>
__global__ void __launch_bounds__(64) rolloutDynamicsRegisterStagedKernel(
  DYN_T * __restrict__ dynamics, float2 * __restrict__ controls, const float dt, const int T, const int R,
  const int r_begin,
  const float * __restrict__ init_x_d, float * __restrict__ y_d, const int t_begin = 0, int t_end = -1,
  float * __restrict__ state_d = nullptr)
{
  using P = typename DYN_T::DYN_PARAMS_T;
  using SI = typename P::StateIndex;
  using C = typename P::ControlIndex;
  constexpr int NS = DYN_T::STATE_DIM, NC = DYN_T::CONTROL_DIM, NO = DYN_T::OUTPUT_DIM;
  constexpr int NW = COMPACT == 0 ? NO : mppi_compact_outputs::words(COMPACT);  // words per step
  constexpr int CHUNK = S * NW;
  constexpr int ROW = CHUNK | 1;  // odd row stride: lane-strided writes are bank-conflict free
  __shared__ P p_s;
  __shared__ float2 rng_s[NC];
  __shared__ float db_s[NC], zero_s[NC];
  __shared__ float stage[64 / 32][32 * ROW];
  if (threadIdx.x == 0) {
    p_s = dynamics->getParams();
    for (int c = 0; c < NC; ++c) {
      rng_s[c] = dynamics->control_rngs_[c];
      db_s[c] = dynamics->control_deadband_[c];
      zero_s[c] = dynamics->zero_control_[c];
    }
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // Rollouts [r_begin, R) of the full population; indices stay global.
  const int r = r_begin + blockIdx.x * blockDim.x + threadIdx.x;
  const int warp_first = r - lane;
  const bool active = r < R;
  const P & p = p_s;
  float * buf = stage[warp];
  float x[NS], xn[NS], u[NC], y[NO];
  // Time chunk [t_begin, t_end) (kTimePipeline): later chunks resume from state_d, and every
  // chunk but the last saves its final state there. t_begin must be a multiple of S.
  if (t_end < 0) t_end = T;
  const float * x_src = (t_begin > 0 && active) ? state_d + static_cast<size_t>(r) * NS : init_x_d;
#pragma unroll
  for (int i = 0; i < NS; ++i) x[i] = x_src[i];
  float2 * u_r = controls + static_cast<size_t>(active ? r : 0) * T;
  for (int t = t_begin; t < t_end; ++t) {
    if (active) {
      const float2 uu = u_r[t];
      u[0] = uu.x;
      u[1] = uu.y;
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        if (fabsf(u[c]) < db_s[c]) {
          u[c] = zero_s[c];
        } else {
          u[c] += db_s[c] * -mppi::math::sign(u[c]);
        }
        u[c] = fminf(fmaxf(rng_s[c].x, u[c]), rng_s[c].y);
      }
      enforceSteeringCommandContinuity(p, x, u);
      if (p.prevent_reverse_velocity) {
        const int a = static_cast<int>(C::ACCELERATION_CMD);
        const float velocity = x[static_cast<int>(SI::VEL_X)];
        if (velocity >= 0.0F && velocity + u[a] * P::kControlDt < 0.0F) {
          u[a] = -velocity / P::kControlDt;
        }
      }
      u_r[t] = make_float2(u[0], u[1]);
      const auto der = firstOrderDubinsDerivativeValues(p, x, u);
#pragma unroll
      for (int i = 0; i < NS; ++i) {
        xn[i] = x[i] + der.component(i) * dt;
        if (i == static_cast<int>(SI::VEL_X) && p.prevent_reverse_velocity) xn[i] = fmaxf(xn[i], 0.0F);
        if (i == static_cast<int>(SI::YAW)) {
          xn[i] = angle_utils::normalizeAngle(xn[i]);
        }
        if (i == static_cast<int>(SI::STEER_ANGLE)) xn[i] = fmaxf(fminf(xn[i], p.max_steer_angle), -p.max_steer_angle);
        if (i == static_cast<int>(SI::ACCELERATION)) xn[i] = fmaxf(fminf(xn[i], p.max_accel), p.min_accel);
      }
      advanceInputDelayPipes(p, x, xn, u);
      dynamics->stateToOutput(xn, y);
      transitionRates(p, x, xn, u, y, dt);
#pragma unroll
      for (int i = 0; i < NS; ++i) x[i] = xn[i];
      const int slot = t % S;
      if constexpr (COMPACT == 0) {
#pragma unroll
        for (int k = 0; k < NO; ++k) buf[lane * ROW + slot * NO + k] = y[k];
      } else {
        float w[NW];
        mppi_compact_outputs::pack<COMPACT>(y, w);
#pragma unroll
        for (int k = 0; k < NW; ++k) buf[lane * ROW + slot * NW + k] = w[k];
      }
    }
    if (t % S == S - 1 || t == t_end - 1) {
      __syncwarp();
      const int t0 = t - t % S, n = (t - t0 + 1) * NW;  // floats per rollout in this chunk
      for (int j = 0; j < 32; ++j) {
        const int rj = warp_first + j;
        if (rj >= R) break;
        float * dst = y_d + (static_cast<size_t>(rj) * T + t0) * NW;
        for (int k = lane; k < n; k += 32) dst[k] = buf[j * ROW + k];
      }
      __syncwarp();
    }
  }
  if (state_d != nullptr && t_end < T && active) {
#pragma unroll
    for (int i = 0; i < NS; ++i) state_d[static_cast<size_t>(r) * NS + i] = x[i];
  }
}

/** True when kRegisterDynamics is selected (mppi::kernels::gpuOptimizations()). */
inline bool enabled()
{
  return (mppi::kernels::gpuOptimizations() & mppi::kernels::kRegisterDynamics) != 0;
}

/** Staged rollout of all rollouts, timesteps [t_begin, t_end) (t_end < 0: to the horizon). */
template <class DYN_T>
void launchStaged(
  cudaStream_t stream, DYN_T * model, float2 * controls, float dt, int T, int R, const float * init_x_d,
  float * y_d, int compact = 0, int t_begin = 0, int t_end = -1, float * state_d = nullptr)
{
  constexpr int kBlock = 64;
  const int blocks = (R + kBlock - 1) / kBlock;
  switch (compact) {
    case 1:
      rolloutDynamicsRegisterStagedKernel<DYN_T, 4, 1><<<blocks, kBlock, 0, stream>>>(
        model, controls, dt, T, R, 0, init_x_d, y_d, t_begin, t_end, state_d);
      break;
    case 2:
      rolloutDynamicsRegisterStagedKernel<DYN_T, 4, 2><<<blocks, kBlock, 0, stream>>>(
        model, controls, dt, T, R, 0, init_x_d, y_d, t_begin, t_end, state_d);
      break;
    default:
      rolloutDynamicsRegisterStagedKernel<DYN_T, 4, 0><<<blocks, kBlock, 0, stream>>>(
        model, controls, dt, T, R, 0, init_x_d, y_d, t_begin, t_end, state_d);
  }
}
}  // namespace mppi_register_rollout

namespace mppi
{
namespace kernels
{
template <>
struct CustomRolloutDynamics<
  FirstOrderDubinsBicycle,
  mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>>
{
  static constexpr bool available = true;
  using SAMPLER = mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>;
  static bool launch(
    FirstOrderDubinsBicycle * dynamics, SAMPLER * sampling, float dt, int num_timesteps, int num_rollouts,
    const float * init_x_d, float * y_d, cudaStream_t stream)
  {
    return launchCompact(dynamics, sampling, dt, num_timesteps, num_rollouts, init_x_d, y_d, stream, 0);
  }
  /** Outputs in compact layout `mode` (see mppi_compact_outputs; 0 = full outputs). */
  static bool launchCompact(
    FirstOrderDubinsBicycle * dynamics, SAMPLER * sampling, float dt, int num_timesteps, int num_rollouts,
    const float * init_x_d, float * y_d, cudaStream_t stream, int mode)
  {
    return launchCompactTime(
      dynamics, sampling, dt, num_timesteps, num_rollouts, 0, num_timesteps, init_x_d, nullptr, y_d, stream,
      mode);
  }
  /** Timesteps [t_begin, t_end) only, resuming from / saving to state_d (kTimePipeline). */
  static bool launchCompactTime(
    FirstOrderDubinsBicycle * dynamics, SAMPLER * sampling, float dt, int num_timesteps, int num_rollouts,
    int t_begin, int t_end, const float * init_x_d, float * state_d, float * y_d, cudaStream_t stream, int mode)
  {
    if (!mppi_register_rollout::enabled() || sampling->getNumDistributions() != 1 || t_begin % 4 != 0) {
      return false;
    }
    auto * controls = reinterpret_cast<float2 *>(sampling->getControlSample(0, 0, 0, nullptr, nullptr));
    mppi_register_rollout::launchStaged(
      stream, dynamics->model_d_, controls, dt, num_timesteps, num_rollouts, init_x_d, y_d, mode, t_begin,
      t_end, state_d);
    return true;
  }
};
}  // namespace kernels
}  // namespace mppi

namespace mppi
{
namespace kernels
{
template <int T>
struct CompactCostOutputs<FirstOrderDubinsBicycleCost<T>>
{
  static constexpr bool available = true;
  __host__ __device__ static constexpr int words(const int mode)
  {
    return mppi_compact_outputs::words(mode);
  }
  template <int MODE>
  __device__ static void expand(const float * w, float * y)
  {
    mppi_compact_outputs::expand<MODE>(w, y);
  }
};
}  // namespace kernels
}  // namespace mppi
