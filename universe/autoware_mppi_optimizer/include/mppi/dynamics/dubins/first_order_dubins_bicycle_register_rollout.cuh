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

namespace mppi_register_rollout
{
/** Rolls out every rollout from init_x_d; one thread per rollout. */
template <class DYN_T, int S>
__global__ void __launch_bounds__(64) rolloutDynamicsRegisterStagedKernel(
  DYN_T * __restrict__ dynamics, float2 * __restrict__ controls, const float dt, const int T,
  const int R, const float * __restrict__ init_x_d, float * __restrict__ y_d)
{
  using P = typename DYN_T::DYN_PARAMS_T;
  constexpr int NS = DYN_T::STATE_DIM, NC = DYN_T::CONTROL_DIM, NO = DYN_T::OUTPUT_DIM;
  constexpr int ROW = S * NO | 1;  // odd row stride: lane-strided writes are bank-conflict free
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
#pragma unroll
  for (int i = 0; i < NS; ++i) x[i] = init_x_d[i];
  float2 * u_r = controls + static_cast<size_t>(active ? r : 0) * T;
  for (int t = 0; t < T; ++t) {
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
      float * slot = &buf[lane * ROW + t % S * NO];
#pragma unroll
      for (int k = 0; k < NO; ++k) slot[k] = y[k];
    }
    // Every S steps, each warp writes its lanes' contiguous outputs with consecutive lanes on
    // consecutive addresses.
    if (t % S == S - 1 || t == T - 1) {
      __syncwarp();
      const int t0 = t - t % S, n = (t - t0 + 1) * NO;  // floats per rollout in this chunk
      for (int j = 0; j < 32; ++j) {
        const int rj = warp_first + j;
        if (rj >= R) break;
        float * dst = y_d + (static_cast<size_t>(rj) * T + t0) * NO;
        for (int k = lane; k < n; k += 32) dst[k] = buf[j * ROW + k];
      }
      __syncwarp();
    }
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
    int num_rollouts, const float * init_x_d, float * y_d, cudaStream_t stream)
  {
    constexpr int kSteps = 4, kBlock = 64;
    if (sampling->getNumDistributions() != 1) {
      return false;
    }
    auto * controls =
      reinterpret_cast<float2 *>(sampling->getControlSample(0, 0, 0, nullptr, nullptr));
    mppi_register_rollout::rolloutDynamicsRegisterStagedKernel<FirstOrderDubinsBicycle, kSteps>
      <<<(num_rollouts + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
        dynamics->model_d_, controls, dt, num_timesteps, num_rollouts, init_x_d, y_d);
    return true;
  }
};
}  // namespace kernels
}  // namespace mppi
