# MPPI GPU profiling memo

## Executed soft-obstacle follow-up (2026-12-03)

The next local experiment uses planning `c6622e33a` / vendor `c0ff279` as the baseline, retaining
the two sampling remaps. Its artifact bundle is workspace-relative
`mppi_benchmark_results/cost_inline_20261203_4090/`. RTX 4000 SFF Ada validation remains deferred
by the user; all execution in this follow-up used the local RTX 4090.

Fresh source-imported full NCU captures for free space, static-16, static-64 and overlapping groups
identify repeated circle-coordinate local loads inside the soft-obstacle loop. A single targeted
experiment changes that helper from `__noinline__` to `__forceinline__`, preserving the 64-register
cap and arithmetic/traversal order. The candidate removes those hot-loop loads and saves about
4.43 ms per dense-scene optimizer call in four alternating AB/BA rounds. No second optimization
experiment was attempted. Read the [current results](../GPU_PERFORMANCE_REVIEW.md#local-soft-obstacle-cost-follow-up-2026-12-03)
for all seven scenes, resource counters, source attribution and acceptance evidence.

The bundle includes `baseline-source-summary.json`, `inline-source-comparison.json`, full
source/SASS CSVs and `.ncu-repz` reports, `exp1-summary.json` with all 28 paired scene/round
results, `warm-phases.json`, exact-parity payloads and test/sanitizer logs. Baseline and candidate
manifests identify binary hashes and source revisions; the baseline reuses the previously verified
sampling binary, with inherited build commands and provenance retained. Configure-time Git fields
in benchmark JSON remain stale and must not override those identities.

The broader cost suite initially reproduced the same obsolete penetration expectation in both
variants. Both original failure logs are preserved. The corrected independent expectation retains
existing tolerances; both variants subsequently pass all 54 cost tests. The candidate also passes
37 distance-map tests, memcheck, synccheck and exact baseline comparison across all 16 optimizer
scenarios (336 recorded calls per variant). No production behavior or strict parity requirement
was relaxed. Latency runs have parity and phase instrumentation disabled; diagnostic/profiler wall
times are excluded from acceptance. Detailed build/run commands are saved with the artifacts.

## Executed local follow-up and SFF handoff (2026-12-03)

The following older runbook remains useful, but the new baseline is planning `9d08152c3` /
vendor `ffbc443`, after correctness fixes. The local desktop RTX 4090 follow-up used exactly two
experiments: frequency-lane remapping, then time-lane remapping in the colored-noise reorder.
See the [new results and SFF acceptance gate](../GPU_PERFORMANCE_REVIEW.md#local-sampling-follow-up-2026-12-03).
No Docker, ROS nodes or `ros2` commands were used.

The result bundle is workspace-relative `mppi_benchmark_results/sampling_20261203_4090/`.
It contains isolated binaries/library hashes, source patches, build/run commands, GPU snapshots,
raw benchmark JSON, sanitizer logs, four-round summaries and Nsight reports. Configure-time Git
strings in these binaries came from an older build configuration; the manifests record the actual
planning baseline and vendor base plus source patches and SHA256s. `combined` identifies both
remaps; `frequency` identifies the first alone. `exp1-*`, `exp2-*` and `final-*` are uninstrumented
latency runs; `parity-*` are diagnostics whose timings must be ignored. Early diagnostic reports
still say `latency_only`; identify them by `run.json`'s parity flag and the sample `parity` payload.
The final harness explicitly labels them `parity_diagnostic`.

Builds used CUDA 13.0 nvcc, `sm_89`, `-O3`, `--maxrregcount=64`, precise projection math and the
existing barrier flags. NCU 2026.4 at `/usr/local/cuda-13.5/bin/ncu` ran without sudo. Its exported
reports use **`.ncu-repz`**. Each counter capture uses full sections, kernel replay, cache control
`all`, clock control `none`, and one launch after 100 matching launches. Frequency/reorder use
NVTX `MPPI\/random_sampling/` and their respective kernel names. Import those reports to inspect
counters; profiler-instrumented wall times are not latency results. Nsight Systems 2026.5 warm
phase summaries exclude the first ten calls and include the following twenty.

For the RTX 4000 SFF Ada, use separate baseline/candidate binaries and the same build flags. Run
`colored_noise_layout_tests`, enabled `colored_noise_tests`, memcheck and synccheck, followed by
all sixteen `MppiPerformanceBenchmark.*` cases with `MPPI_BENCHMARK_PARITY=1`, 10 warmups and
20 samples. Compare every first-call/sample non-timing value and all exact-bit parity payloads;
require equal report sets and sample counts. The bundle's `compare_parity.py` illustrates the
comparison; adjust its results root for the SFF run.

Then unset parity recording, set phase timing to zero, and perform four alternating AB/BA rounds
with 10 warmups and 100 samples for FreeSpaceCached, Hairpin256Cached, StaticObstacles16Cached,
StaticObstacles64Cached, OverlappingProjectionGroups, StaticObstacleGeometryUpdates and
GridBoundaryCrossings. Keep 16,384 rollouts, 80 steps, 10 iterations, projection pruning and
cooperative output stores enabled. Use the shipped cost/vehicle YAMLs and record GPU conditions
without changing policy between variants. Do not reuse the 4090 UUID in the local runner on SFF;
select the SFF's own device and record its identity. No SFF execution or speedup is established here.

Updated 2026-12-02. This is the next-analysis plan following the supplied target results, not a
record of newly executed commands. No build, test, benchmark or profiler command below was run
during the documentation update.

Use **planning `226ba3407` / vendor `ffbc443` as the next baseline**. The supplied historical base
was planning `113c3992a`, also with vendor `ffbc443`. Both target traces contain split-rollout NVTX
ranges. The old commit-switching instructions have been superseded.

Read the [findings and optimization roadmap](../GPU_PERFORMANCE_REVIEW.md#target-hardware-findings-2026-12-02)
first. Only hairpin has a supplied timeline; its kernel breakdown cannot explain dense-obstacle
or changing-map latency.

## 1. Freeze inputs and establish repeatability

Use separate baseline/experiment workspaces with matching runtime libraries. Follow
[the build and correctness guide](PERFORMANCE_BENCHMARKS.md#explicit-build-and-execution) when
preparing binaries; do not switch revisions in a working checkout just to run this comparison.
Before accepting another optimization, obtain the latest barrier, partial-block, yaw and sanitizer
validation results.

For each variant, retain full planning/vendor revisions and dirty state, executable and loaded
optimizer-library hashes, build/CUDA flags, cost and vehicle YAML, `ldd` output, GPU/driver/tool
versions, and raw JSON plus console output. Configure-time Git strings alone are insufficient.
Use the same profiles and fixed workload. Record clock/power policy, temperature, persistence mode
and competing processes; do not silently change system policy between runs.

The following are **future user-run Bash examples**. Replace the three absolute paths and environment
description. Source each workspace in its own subshell from a neutral parent environment.

```bash
export MPPI_BASELINE_WS=/absolute/path/to/current-candidate-workspace
export MPPI_EXPERIMENT_WS=/absolute/path/to/experiment-workspace
export MPPI_RESULTS=/absolute/path/to/new-results-directory
export MPPI_BENCHMARK_COST_PROFILE="$MPPI_BASELINE_WS/src/autoware/planning/universe/autoware_mppi_optimizer/config/mppi_optimizer.param.yaml"
export MPPI_BENCHMARK_VEHICLE_PROFILE="$MPPI_BASELINE_WS/src/autoware/planning/universe/autoware_mppi_optimizer/test/data/performance_vehicle.yaml"
export MPPI_BENCHMARK_ENVIRONMENT='record target power/clock policy, temperature and other GPU users'
export MPPI_BENCHMARK_WARMUP=10 MPPI_BENCHMARK_SAMPLES=100
export MPPI_BENCHMARK_ITERATIONS=10 MPPI_BENCHMARK_PHASE_TIMING=0
export MPPI_BENCHMARK_PROJECTION_PRUNING=1 MPPI_BENCHMARK_COOPERATIVE_OUTPUT_STORES=1
mppi_filter='MppiPerformanceBenchmark.FreeSpaceCached:MppiPerformanceBenchmark.Hairpin256Cached:MppiPerformanceBenchmark.StaticObstacles64Cached:MppiPerformanceBenchmark.StaticObstacleGeometryUpdates:MppiPerformanceBenchmark.GridBoundaryCrossings'

for mppi_round in 1 2 3 4; do
  if ((mppi_round % 2)); then
    mppi_order=(baseline experiment)
  else
    mppi_order=(experiment baseline)
  fi
  for mppi_variant in "${mppi_order[@]}"; do
    if [[ $mppi_variant == baseline ]]; then
      mppi_ws=$MPPI_BASELINE_WS
    else
      mppi_ws=$MPPI_EXPERIMENT_WS
    fi
    (
      cd "$mppi_ws" || exit
      source install/setup.bash
      MPPI_BENCHMARK_OUTPUT_DIR="$MPPI_RESULTS/latency/${mppi_variant}_${mppi_round}" \
        build/autoware_mppi_optimizer/test_performance_benchmarks --gtest_filter="$mppi_filter"
    )
  done
done
```

For the analysis-only stage, use repeated baseline runs without an experiment workspace. Add the
targeted scenes below to latency comparisons as relevant. Require `measurements_valid: true`,
expected success/rejection, matching workload/profile/kernel mode and unchanged non-timing outcomes.
Compare per-round median/p95 and sample order; report uncertainty between runs. Maxima and the rate
above an agreed budget are useful, but 100 samples do not establish rare-tail reliability.
Collect more rounds when the effect is close to environmental variation.

The benchmark disables debug, does not use the last control as nominal, and defers history commit
without committing. RNG/ESS state still evolves. Preserve those settings; measure production history
behavior separately. Both cooperative-store settings force split rollouts.

## 2. Capture timelines that answer the remaining questions

Start with these four baseline cases; each addresses a specific missing attribution:

| First capture | Question | Follow-up control |
| --- | --- | --- |
| StaticObstacles64Cached | How much is analytical cost versus dynamics/sampling? | StaticObstacles16Cached |
| StaticObstacleGeometryUpdates | Which rebuild dominates, and how often? | StaticObstacles16Cached with the same profiles |
| GridBoundaryCrossings | Obstacle, border, nearest-segment rebuild, or host preparation? | TightCorridor256Cached; inspect actual dirty reasons |
| Hairpin256Cached | Confirm cost/dynamics/sampling split and repeatability | FreeSpaceCached |

Then capture `OverlappingProjectionGroups`, `ShortProjectionPath` and `ReferenceGeometryUpdates`
if projection counters justify further work. Include near-contact and `NoEligibleRollouts` cases
when evaluating safety geometry or failure behavior. Moving predictions, tied hypotheses and
vegetation need new representative fixtures or integration captures; existing static updates do
not cover them.

Run one process at a time. Example after the setup above:

```bash
(
  cd "$MPPI_BASELINE_WS" || exit
  source install/setup.bash
  mkdir -p "$MPPI_RESULTS/nsys"
  for mppi_scene in StaticObstacles64Cached StaticObstacleGeometryUpdates GridBoundaryCrossings Hairpin256Cached; do
    MPPI_BENCHMARK_SAMPLES=20 MPPI_BENCHMARK_PHASE_TIMING=0 \
    MPPI_BENCHMARK_OUTPUT_DIR="$MPPI_RESULTS/nsys/${mppi_scene}_json" \
      nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --output="$MPPI_RESULTS/nsys/$mppi_scene" \
      build/autoware_mppi_optimizer/test_performance_benchmarks \
      --gtest_filter="MppiPerformanceBenchmark.$mppi_scene"
    nsys export --type=sqlite --output="$MPPI_RESULTS/nsys/$mppi_scene.sqlite" \
      "$MPPI_RESULTS/nsys/$mppi_scene.nsys-rep"
  done
)
```

These flags follow the [Nsight Systems CLI documentation](https://docs.nvidia.com/nsight-systems/UserGuide/).
Record installed versions and verify option support before collection. Use new output directories
for additional runs. Collect optional `MPPI_BENCHMARK_PHASE_TIMING=1` reports separately to inspect
rebuild assertions/event phases; do not mix them with uninstrumented latency.

### Warm-window analysis contract

- Pair trace and JSON by process/run identity. Exclude constructor kernel-selection trials and
  all ten warmup calls, including the separately reported first call.
- With these settings, use the 11th `MPPI/prepare_reference` as the first measured call, and stop
  after the final measured call's completion synchronization. Verify range counts against JSON
  before using this rule; inspect the timeline if instrumentation changes.
- Attribute kernels and copies to their launch correlations/streams. Report kernel families,
  counts, total duration per call, transfers/bytes, rebuild counts, GPU gaps and host critical path.
  Whole-process `nsys stats` includes startup and is not the warm-call table.
- For one non-overlapping stream, sum kernels. With overlap, also report the union of GPU intervals
  and the dependency path; summed work is not elapsed time.
- Host NVTX push/pop ranges around asynchronous launches measure enqueue scope. Parent rollout
  ranges include child dynamics/cost ranges. Final stream waits overlap queued GPU work. None of
  these should be double-counted as additional kernel time.
- The benchmark wall interval includes final device completion. Keep its earlier drain and teardown
  outside the measured window. Process CPU time is cumulative across threads, not host critical-path time.

If unexplained tails persist, take a separate CPU scheduling/sampling capture with the target's
supported permissions and profiler settings. Correlate the actual slow call with CPU scheduling,
GPU clocks and competing work before attributing it to the scheduler.

## 3. Collect targeted Nsight Compute counters

Collect only the launches needed to test a hypothesis:

| Kernel / scene | Counters or evidence to inspect | Decision |
| --- | --- | --- |
| Cost / static-64 and hairpin | Instruction/SFU activity, branch behavior, source-level local traffic, registers, occupancy, L1/L2/DRAM traffic | Obstacle arithmetic, projection, latency or bandwidth limiter? |
| Dynamics / hairpin | Barrier stalls, eligible warps, shared-memory conflicts, SFU activity, output traffic | Worker shape, reuse or memory layout? |
| Frequency configuration and noise reorder / hairpin | Memory sectors per request, cache behavior, achieved bandwidth, instruction count | Contiguous mapping or fusion likely to help? |
| Dominant map kernel / update case | Grid size, geometry scan instructions, memory traffic, occupancy | Static-slice reuse or search acceleration? |

Query the installed `ncu --version`, `--list-sections` and `--query-metrics`; metric names differ by
version/GPU. Use overview/resource, scheduler/warp-state, memory and instruction sections as available.
A small number of full reports is useful initially; narrow subsequent collection to the suspected
limiter. Retain compiler resource reports and source correlation where available.

Example for one warm static-64 cost launch:

```bash
(
  cd "$MPPI_BASELINE_WS" || exit
  source install/setup.bash
  mkdir -p "$MPPI_RESULTS/ncu"
  MPPI_BENCHMARK_SAMPLES=1 MPPI_BENCHMARK_PHASE_TIMING=0 \
  MPPI_BENCHMARK_OUTPUT_DIR="$MPPI_RESULTS/ncu/static64_json" \
    ncu --set full --replay-mode kernel --cache-control all --clock-control none \
    --nvtx --nvtx-include 'MPPI\/rollout_cost/' \
    --kernel-name 'regex:rolloutCostKernel' --launch-skip 100 --launch-count 1 \
    --export "$MPPI_RESULTS/ncu/static64_cost_iter1" \
    build/autoware_mppi_optimizer/test_performance_benchmarks \
    --gtest_filter=MppiPerformanceBenchmark.StaticObstacles64Cached
)
```

`--launch-skip` counts matching launches. The escaped slash belongs to the NVTX range name; the
trailing slash selects a push/pop range. See the
[Nsight Compute CLI reference](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html).
Here the range excludes constructor selection, leaving 10 warmup calls × 10 cost launches = 100.
Confirm the selected launch in the report; use skips 104 and 109 in separately named captures for
iterations 5 and 10 of the first measured call. Three consecutive launches would mean three
iterations, not three independent optimizer calls.

For dynamics use `MPPI\/rollout_dynamics/` and `regex:rolloutDynamicsKernel`. For each sampling
kernel separately, use `MPPI\/random_sampling/` and its exact observed family. Recalculate skip
counts from the timeline if a kernel occurs more than once per iteration. For map kernels, select
the observed rebuild occurrence; **do not reuse the skip of 100**.

Kernel replay with cache flushing is a controlled counter experiment, not the normal dynamics-to-cost
cache state. For a cache-handoff hypothesis, collect a separate application-replay report with
`--replay-mode application --cache-control none`, fixed inputs and verified launch matching.
This repeats preceding work per pass. Avoid interpreting non-flushing multi-pass kernel replay as
a faithful warm-cache measurement. Record replay/cache policy and keep these reports separate.
See NVIDIA's [replay and cache guidance](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

Profiler replay and counter instrumentation perturb execution. Use these reports to explain a
mechanism; use unprofiled balanced runs for the speedup claim. A low occupancy value or a prominent
stall category alone does not identify a fix. Require the corresponding source/resource evidence
and a successful controlled experiment.

## 4. Add diagnostics only where attribution is still missing

If counters cannot distinguish geometry work inside the cost kernel, propose a separate diagnostic
build that records sampled projection group/segment counts, fallback reasons and obstacle rejection
rates. Similarly record map dirty/rebuild reasons, active hypothesis count and eligible fraction.
Do not put global per-thread atomics into headline latency measurements.

Keep synthetic diagnostic conclusions separate from real query distributions. Later integration
captures should include moving/tied predictions, vegetation, recentering, deployed vehicle/cost
profiles, warm history, actual debug settings and co-running GPU work. Measure activation through
publication against the agreed application budget.

## 5. Return a reviewable result bundle

For each experiment retain:

1. Manifest with source/binary identities, exact commands, profiles, workload and environment.
2. Raw unprofiled JSON from balanced rounds, plus per-run median/p95/max and sample-order plots if useful.
3. Paired Nsight Systems report, SQLite and benchmark JSON, with the warm-window definition.
4. Selected Nsight Compute reports, launch identity, replay/cache settings and the hypothesis tested.
5. Relevant correctness/sanitizer results and a decision: retain, reject, or collect one named missing measurement.

The first deliverable is a per-scene phase table and bottleneck ranking, not a broad kernel rewrite.
Apply one optimization at a time, then repeat the affected scenarios and the existing five-scene
comparison. Broaden profiling only when a result leaves a concrete question unanswered.
