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
#include "autoware/mppi_optimizer/detail/trajectory_utils.hpp"

#include <mppi/core/mppi_common.cuh>
#include <mppi/cost_functions/dubins/first_order_dubins_bicycle_cost.cuh>
#include <mppi/dynamics/dubins/first_order_dubins_bicycle.cuh>
#include <mppi/sampling_distributions/colored_noise/colored_noise.cuh>

// Compact rollout outputs (kTimePipeline, see CompactCostOutputs): 11 of the 13 outputs. The other
// two are what stateToOutput writes, BASELINK_VEL_B_Y = 0 and TOTAL_VELOCITY = |v|, so expand()
// rebuilds all 13 exactly.
namespace mppi_compact_outputs
{
using O = FirstOrderDubinsBicycleParams::OutputIndex;
constexpr int kWords = 11;
__device__ __forceinline__ void pack(const float * y, float * w)
{
  w[0] = y[static_cast<int>(O::BASELINK_VEL_B_X)];
  w[1] = y[static_cast<int>(O::BASELINK_POS_I_X)];
  w[2] = y[static_cast<int>(O::BASELINK_POS_I_Y)];
  w[3] = y[static_cast<int>(O::YAW)];
  w[4] = y[static_cast<int>(O::STEER_ANGLE)];
  w[5] = y[static_cast<int>(O::ACCELERATION)];
  w[6] = y[static_cast<int>(O::LATERAL_JERK)];
  w[7] = y[static_cast<int>(O::LONGITUDINAL_JERK)];
  w[8] = y[static_cast<int>(O::STEERING_RATE)];
  w[9] = y[static_cast<int>(O::ACCEL_COMMAND_RATE)];
  w[10] = y[static_cast<int>(O::STEER_COMMAND_RATE)];
}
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
  y[static_cast<int>(O::LATERAL_JERK)] = w[6];
  y[static_cast<int>(O::LONGITUDINAL_JERK)] = w[7];
  y[static_cast<int>(O::STEERING_RATE)] = w[8];
  y[static_cast<int>(O::ACCEL_COMMAND_RATE)] = w[9];
  y[static_cast<int>(O::STEER_COMMAND_RATE)] = w[10];
}
}  // namespace mppi_compact_outputs

namespace mppi_register_rollout
{
/**
 * Rolls out the timesteps [t_begin, t_end) of every rollout; one thread per rollout. The first
 * chunk starts from init_x_d, later ones resume from state_d, and every chunk but the last saves
 * its final state there (kTimePipeline). t_begin must be a multiple of S. COMPACT: y_d holds
 * mppi_compact_outputs::kWords floats per (rollout, timestep) instead of the 13 outputs.
 */
template <class DYN_T, int S, bool COMPACT>
__global__ void __launch_bounds__(64) rolloutDynamicsRegisterStagedKernel(
  DYN_T * __restrict__ dynamics, float2 * __restrict__ controls, const float dt, const int T,
  const int R, const float * __restrict__ init_x_d, float * __restrict__ y_d, const int t_begin,
  const int t_end, float * __restrict__ state_d)
{
  using P = typename DYN_T::DYN_PARAMS_T;
  constexpr int NS = DYN_T::STATE_DIM, NC = DYN_T::CONTROL_DIM, NO = DYN_T::OUTPUT_DIM;
  constexpr int NW = COMPACT ? mppi_compact_outputs::kWords : NO;  // words per step
  constexpr int ROW = S * NW | 1;  // odd row stride: lane-strided writes are bank-conflict free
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
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  const int warp_first = r - lane;
  const bool active = r < R;
  const P & p = p_s;
  float * buf = stage[warp];
  float x[NS], xn[NS], u[NC], y[NO];
  const float * x_src = (t_begin > 0 && active) ? state_d + static_cast<size_t>(r) * NS : init_x_d;
#pragma unroll
  for (int i = 0; i < NS; ++i) x[i] = x_src[i];
  float2 * u_r = controls + static_cast<size_t>(active ? r : 0) * T;
  for (int t = t_begin; t < t_end; ++t) {
    if (active) {
      // rolloutDynamicsKernel's step: enforceConstraints, then step().
      const float2 uu = u_r[t];
      u[0] = uu.x;
      u[1] = uu.y;
#pragma unroll
      for (int c = 0; c < NC; ++c)
        u[c] = DYN_T::constrainControl(u[c], db_s[c], zero_s[c], rng_s[c]);
      enforceSteeringCommandContinuity(p, x, u);
      preventReverseCommand(p, x, u);
      u_r[t] = make_float2(u[0], u[1]);
      const auto der = firstOrderDubinsDerivativeValues(p, x, u);
#pragma unroll
      for (int i = 0; i < NS; ++i)
        xn[i] = integrateStateComponent(p, i, x[i], der.component(i), dt);
      advanceInputDelayPipes(p, x, xn, u);
      dynamics->stateToOutput(xn, y);
      transitionRates(p, x, xn, u, y, dt);
#pragma unroll
      for (int i = 0; i < NS; ++i) x[i] = xn[i];
      float * slot = &buf[lane * ROW + t % S * NW];
      if constexpr (COMPACT) {
        mppi_compact_outputs::pack(y, slot);
      } else {
#pragma unroll
        for (int k = 0; k < NO; ++k) slot[k] = y[k];
      }
    }
    // Every S steps, each warp writes its lanes' contiguous outputs with consecutive lanes on
    // consecutive addresses.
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
  using SAMPLER =
    mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>;
  static bool launch(
    FirstOrderDubinsBicycle * dynamics, SAMPLER * sampling, float dt, int num_timesteps,
    int num_rollouts, int t_begin, int t_end, const float * init_x_d, float * state_d, float * y_d,
    bool compact, cudaStream_t stream)
  {
    constexpr int kSteps = 4, kBlock = 64;
    if (sampling->getNumDistributions() != 1 || t_begin % kSteps != 0) {
      return false;
    }
    auto * controls =
      reinterpret_cast<float2 *>(sampling->getControlSample(0, 0, 0, nullptr, nullptr));
    auto kernel = compact ? mppi_register_rollout::rolloutDynamicsRegisterStagedKernel<
                              FirstOrderDubinsBicycle, kSteps, true>
                          : mppi_register_rollout::rolloutDynamicsRegisterStagedKernel<
                              FirstOrderDubinsBicycle, kSteps, false>;
    if (!supportsKernelLaunch(kernel, kBlock, 0)) return false;
    kernel<<<(num_rollouts + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
      dynamics->model_d_, controls, dt, num_timesteps, num_rollouts, init_x_d, y_d, t_begin, t_end,
      state_d);
    return true;
  }
};

template <>
struct CompactCostOutputs<
  FirstOrderDubinsBicycleCost<autoware::mppi_optimizer::detail::kMppiHorizon>>
{
  static constexpr int kWords = mppi_compact_outputs::kWords;
  __device__ static void expand(const float * w, float * y) { mppi_compact_outputs::expand(w, y); }
};
// These costs use private per-step scratch and terminal evaluation reads only the final output.
template <>
struct FlatCostCompatibility<
  FirstOrderDubinsBicycleCost<autoware::mppi_optimizer::detail::kMppiHorizon>,
  mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>>
{
  static constexpr bool available = true;
};

template <>
struct PipelineCompatibility<
  FirstOrderDubinsBicycle,
  FirstOrderDubinsBicycleCost<autoware::mppi_optimizer::detail::kMppiHorizon>,
  mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>>
{
  static constexpr bool available = true;
  using SAMPLER =
    mppi::sampling_distributions::ColoredNoiseDistribution<FirstOrderDubinsBicycle::DYN_PARAMS_T>;
  static bool supports(FirstOrderDubinsBicycle *, SAMPLER * sampler, int horizon, int rollouts)
  {
    // The packer and expander above both use mppi_compact_outputs, for this exact model/cost pair.
    return horizon > 0 && rollouts > 0 && sampler->getNumDistributions() == 1 &&
           supportsKernelLaunch(
             mppi_register_rollout::rolloutDynamicsRegisterStagedKernel<
               FirstOrderDubinsBicycle, 4, true>,
             64, 0);
  }
};
}  // namespace kernels
}  // namespace mppi
