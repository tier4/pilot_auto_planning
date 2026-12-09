# MPPI review fixes — 2026-12-09

This series addresses the static review of planning since `23cc3c6b4` and vendor since `32aaff59`.
Use the exact vendor revision in `build_depends_cuda.repos`; the historical benchmark revision is
no longer the compatibility requirement. Commits are local and have not been pushed.

## Implemented changes

| Area | Result |
| --- | --- |
| cuFFT errors | Error codes are accepted by value, including enum literals. |
| Workspace | Each controller owns buffers, side stream and events; growth, rebinding and cleanup drain consumers. Device mismatch is rejected. |
| Output compatibility | Compact outputs have private storage and expand to full public trajectories before readers run. |
| Launch resources | Fast dispatch checks the current GPU, actual kernel limits, static/dynamic shared memory and occupancy. |
| Generic compatibility | Flat cost and compact pipeline require explicit type-specific opt-ins. Pipeline preflight rejects unsupported launches before modifying samples. |
| Sampler math | Fused noise requires certified compiler arithmetic. Unsupported modes retain two-pass sampling. |
| Reductions | All stages use block barriers, including power-of-two horizons and robust-controller cost reductions. |
| Geometry | Projection candidate ranges and grouped SAT use exhaustive fallback until conservative floating-point bounds exist. SAT retains its previous unordered-comparison behavior. |
| Benchmark selection | Legacy/cooperative store comparisons mask register/pipeline dynamics. Reports expose effective implementations and masks. |
| Timing | Dynamics chunks are measured on the side stream; costs, expansion and reduction have separate main-stream intervals. |
| Coverage | Added raw-output, constrained-control, compact expansion, intermediate cost, weighting, sampler, workspace, resource-limit and forced-dispatch cases. |

The full-output expansion adds memory bandwidth and private storage. Exhaustive geometry fallback
can reduce the earlier performance benefit. Neither tradeoff has been benchmarked in this series.
The split obstacle map remains enabled; any signed-zero differences in internal map texels are not
a promise of bitwise texel equality. Public-output parity is the tested contract.

## Validation status and owner checks

The agent ran no build, test, sanitizer, simulation, benchmark or profiler. Source inspection,
formatting of changed code and `git diff --check` are the only completed checks. Added tests remain
uncompiled and unexecuted. Commit hooks were bypassed so they could not run checks implicitly;
commits are unsigned because the signing prompt was unavailable in this session.

Run the vendor tests with C++17 and planning's GPU tests first, particularly
`rollout_workspace_tests`, `normexp_kernel_tests`, `colored_noise_tests`, `test_dynamics_output`
and `test_gpu_fast_paths`. Forced-dispatch tests intentionally fail if their requested rollout
implementation does not execute; run those on supported hardware. Resource-limit tests separately
exercise fallback. Multi-device coverage skips when fewer than two devices are available.

New dynamics cases compare raw full outputs, constrained controls and compact expansion against
the frozen legacy kernel, including short/odd horizons, partial blocks, input delays and hold state.
Integration cases force split dispatch, assert effective rollout bits and chunk event counts,
compare final outputs, and exercise moving/invariant obstacle transitions, yaw and count changes.
Automatic kernel selection retains a separate integration case. Workspace tests exercise separate
streams, changing capacities, rebinding, destruction/recreation and device mismatch. Analytic flat
cost tests inspect every step, terminal value and status; weight/noise comparisons retain raw values.

Remaining owner validation includes actual concurrent controllers with different scenes, lifecycle
stress, multi-device execution, memory/race/synchronization sanitizers, moving-obstacle horizon
cutoffs and per-texel map comparisons. Repeat sampler checks with default certified math and with
certification disabled under alternative math flags. Finally, benchmark cached and rebuilt maps,
all-invariant/mixed/all-varying obstacles, output expansion and complete-call latency on deployment
hardware, including other GPU workloads. Historical figures do not measure this revision pair.

See [benchmark instructions](test/PERFORMANCE_BENCHMARKS.md) and the vendor's
`docs/GPU_FAST_PATH_CONTRACTS.md` for execution contracts and timing interpretation.
