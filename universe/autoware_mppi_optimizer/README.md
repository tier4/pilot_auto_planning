# Autoware MPPI Optimizer

The `autoware_mppi_optimizer` package optimizes trajectories with Model Predictive Path Integral (MPPI) control. Its trajectory modifier plugin applies MPPI to the first candidate in an ordered processing pipeline.

## Overview

This package depends on the external [mppi_generic_vendor](https://github.com/autowarefoundation/mppi_generic_vendor) package (`MPPI-Generic`) and ships first-order Dubins path-tracking extensions under `include/mppi/`. A CUDA library interface (`FirstOrderDubinsMppiInterface`) wraps the two-lane double-park MPPI example for use from C++ / ROS nodes.

### Layout

```text
autoware_mppi_optimizer/
├── include/mppi/         # First-order Dubins dynamics, cost, path utilities
├── include/autoware/mppi_optimizer/
│   └── first_order_dubins_mppi_interface.hpp
└── src/first_order_dubins/
    └── first_order_dubins_mppi_interface.cu
```

### Requirements

- CUDA Toolkit (curand, cufft)
- Eigen3

The optimizer requires MPPI-Generic performance-recorder,
stream-aware NVTX, and cooperative output-store APIs, available in vendor
`perf/GPU-usage-improvements` at `ffbc443`. Vendor `main` at `32aaff5` does not supply these APIs;
disabling standalone benchmarks does not remove this library dependency.

TensorRT is not required by this package. CUDA remains required for the optimizer library, plugin, and CUDA-linked tests.

## Trajectory modifier plugin

Configure `autoware::mppi_optimizer::plugin::TrajectoryMppiOptimizer` in the `plugin_names` list of `autoware_trajectory_modifier`. Place it first to optimize the primary candidate before other modifiers and optimizers.

Only candidate index zero is processed; secondary candidates return before parameter updates or execution-history changes.

The plugin requires odometry, tracked objects, route, and raw lanelet map data from the modifier. Acceleration, steering, and supplied predicted objects are used when available. Disabled, shadow-mode, conditional-gate skip, and error cycles preserve the upstream candidate. A rejected result preserves input geometry and may apply its deterministic velocity-limit fallback. A reference-length skip can still apply the existing short-reference steering hold.

Road borders are filtered by elevation before they enter MPPI or its input collision trigger. For each border segment, the closest trajectory point in XY supplies a local height reference; a border whose interpolated height differs by more than `road_border_max_height_difference_m` is excluded. The parameter defaults to 2.5 m and can be changed at runtime. This filters borders on other levels when finite height data are available. Nonfinite border endpoint heights are retained conservatively; if no trajectory point has a finite height, the query falls back to 2D selection.

Plugin parameters are below `mppi_optimizer`. The `enabled` and `shadow_mode` parameters control result application. Debug topics are below `~/debug/mppi` in the trajectory modifier node. The transient-local `enabled` debug topic is true only for a cycle where an optimized MPPI trajectory replaced the primary candidate; it is false when MPPI is disabled, skipped, rejected, or running in shadow mode.

`limit_velocity_from_external` defaults to `false`. Set it to `true` to apply the latest subscribed `~/input/external_velocity_limit_mps` to MPPI. `limit_velocity_from_map` remains independent; map limits can still apply when external limits are disabled. Changes to either parameter take effect on the next primary-candidate processing cycle.

An active deterministic velocity profile only lowers velocity/acceleration fields in the preserved suffix and fallback; it does not raise slower input speeds or relax stronger braking. Nominal and optimized acceleration commands are lowered only when the profile demands it, before dynamics constraints. The engage adjustment described below is a separate, later operation.

`output_acceleration_state` and `output_steering_state` independently select the predicted physical actuator states for optimized trajectory points. Each defaults to `false`, which keeps the existing acceleration and steering command output. MPPI has no velocity command: optimized points use predicted velocity, except where the existing engage adjustment applies. The engage adjustment applies in both acceleration output modes: it can overwrite early published velocity and acceleration with fixed 0.25 values, subject to the first point's effective velocity limit. It runs after model-state validation; consistency with every point's limit and the validated state remains an unresolved design decision. Selecting the steering state keeps the predicted tire angle during a short-reference steering command hold.

The selections apply to the optimized prefix only, up to 80 points. Remaining points and skipped or rejected outputs retain their existing behavior, including velocity-limit and steering-hold fallbacks. The debug `optimized_trajectory` uses the selected values; `nominal_control_trajectory` continues to show commands.

### Obstacle margins

Static and dynamic obstacles have separate margin copies: `obstacle_{collision,safe}_margin_{lateral,longitudinal}_{static,dynamic}`. `_lateral` applies to the obstacle's sides (in the obstacle's own box axes); `_longitudinal` to its front and back, along its heading. A negative longitudinal value (the default) means "same as lateral". Soft cost is 1 at each face's collision boundary and falls to 0 at that face's safe margin (anisotropic ramps). See `MPPI_COSTS.md` section 9.1.

### Conditional optimization

Set `optimize_only_on_input_collision: true` to run MPPI only when an enabled input collision condition is met. `trigger_on_road_border_collision` and `trigger_on_static_object_collision` are independent; either match starts optimization. Both triggers default to true, while conditional mode defaults to false to retain the existing behavior. For an eligible reference, when neither enabled condition matches and no activation hold applies, the plugin leaves all input points unchanged, including their velocity and steering fields, and publishes a skip diagnostic. With both triggers disabled, every cycle passes through unchanged.

By default, activation uses the static/dynamic `obstacle_collision_margin_*` params and `road_border_collision_margin`. Set `use_soft_margins_for_input_collision: true` to also use the soft-cost zones: the static-object trigger uses the `_static` collision+safe margins, the dynamic-object trigger uses the `_dynamic` counterparts, and the road-border trigger uses `road_border_collision_margin + road_border_safe_margin`. This changes when MPPI starts; it does not change the MPPI costs or output collision validation.

`min_input_collision_activation_duration_s` keeps the conditional gate open for at least that many seconds after the last matching collision check. Every matching cycle refreshes the hold. The default `0.0` disables the hold. The timer uses the node's ROS clock, so paused simulation time pauses the hold; a backward clock jump clears it. Disabling MPPI, missing required inputs, short trajectories, parameter updates, route or map changes, and processing errors also clear it. The hold requests an MPPI optimization, but output validation can still reject the result. The diagnostic `input_collision/activation_source` reports `condition`, `hold`, or `none`; `~/debug/mppi/enabled` continues to report whether an optimized output was applied.

The check covers the first 80 input points, which are the points MPPI can replace. It samples between points and uses the same inflated vehicle footprint, object boxes, vegetation points, and road-border segment intersection routines as MPPI's output validation. The static-object condition uses the stationary avoidance targets selected by `autoware_avoidance_target_detector` and, when enabled, nearby vegetation points; it does not include moving vehicles or stationary objects filtered out by that selector. A matched trigger or activation hold does not override `min_optimization_length` or the two-point minimum. Set `min_optimization_length: 0.0` to disable the length check; a reference with no planar extent still cannot be optimized. A reference that fails these prerequisites clears the activation hold. When the conditional collision check runs, a trigger enabled alongside its corresponding `ignore_obstacles` or `ignore_road_borders` option raises a configuration error. This check does not prohibit ignore flags in unconditional mode.

### Vegetation pointclouds

With `use_vegetation_pointcloud` enabled, the modifier reads contiguous little-endian PointCloud2
records with float32 XYZ and uint8 `class_id`. It selects finite VEGETATION returns within the
reference corridor and the configured ego-relative height window.

`vegetation_max_cloud_age_s` defaults to zero (age filtering disabled). A positive limit
rejects unstamped clouds, clouds older than the limit in ROS time, and clouds more than
100 ms in the future. Negative seconds and nanoseconds outside the range 0–999,999,999
always produce an `invalid_timestamp` diagnostic.
`vegetation_tf_timeout_s` defaults to 0.1 s and accepts zero for a nonblocking transform lookup.
Missing or rejected clouds supply no points that cycle. Other collision checks still run.
Check the `vegetation/` diagnostics for status, age, raw and filtered counts and processing time.

The [input collision gate tests](test/test_input_collision_gate.cpp) cover activation between
trajectory points and beyond the dynamic prediction horizon. The [clearance tests](test/test_distance_map.cpp)
cover the [vegetation barrier](MPPI_COSTS.md#95-vegetation-barrier) and hard footprint checks.

### Object prediction

The route-aware selector still owns which tracked objects reach MPPI. Moving vehicles on routably connected lanes are intentionally left to other modules. A conservative swept-path bounding-box check admits tracked objects whose supplied predictions cross the candidate corridor, and those objects remain admitted through the selector's distance check. The selector's classification and lane policy still apply.

Selected tracked objects are associated with supplied predicted objects by UUID. For each associated object, MPPI uses every path whose confidence equals the highest confidence, including all exact ties. Each tied path occupies a separate obstacle slot; confidence is used for selection, not as a probability weight in the collision cost. Missing associations or objects without predicted paths use the constant longitudinal-velocity, fixed-yaw fallback. Invalid confidence, malformed selected paths, duplicate UUIDs, or incompatible frames raise an error instead of silently dropping hypotheses.

Object poses are interpolated in XY and shortest-arc yaw at `(i + 1) × 0.1 s`, matching the ego post-step states. Beyond a supplied path's duration, its endpoint is held. World coordinates retain double precision until subtracting the ego-local origin. There is no message-age compensation or stale-object policy yet.

Capacity is still fixed at 64 obstacle hypotheses, including tied paths. Exceeding it rejects optimization; paths are never silently truncated. `dynamic_obstacle_horizon_s` limits moving hypotheses, while hypotheses classified as static remain active for the full horizon; zero means the full horizon.

### Nominal control and execution history

The nominal comes from the fitted reference curvature, a continuity-checked previous accepted control sequence, or the optional fresh MPC steering prefix. Temporal MPT and the plugin's steering EMA have been removed, along with their parameters. The generic interface control-postprocessor hook remains; states are replayed after it changes controls.

Both the first acceleration and first steering command receive colored-noise exploration. Previously issued controls are represented by actuator-delay queues rather than a frozen prefix of newly sampled controls. Physical constraints and the accepted standstill or short-reference steering hold can still constrain the sampled commands.

The plugin commits pending warm-start and execution history only when it selects an optimized result for application. Shadow, rejected, and fallback results do not commit the attempted optimization. This selection is not an acknowledgement from the downstream actuator controller.

Input point spacing is required to be 0.1 s. The plugin warns when adjacent `time_from_start` values differ by more than 1 microsecond from that spacing, or duration fields are invalid. It preserves the supplied timestamps and does not resample the reference; the warning does not reject the input.

### Rollout eligibility and output validation

Finite, collision-free rollouts are eligible for weighting. Eligible costs are normalized using the configured upper percentile and receive exponential weights; ESS adapts lambda for the next cycle. This is the current intentional MPPI variant. Zeroing a soft obstacle, road-border, or lateral weight does not disable its hard safety check. Ablation flags and object selection remain separate controls over scene coverage.

A weighted control sequence can be invalid even when contributing rollouts are valid, so the final reconstructed post-step states are validated separately. `validation_interpolation_substeps` accepts integers from 1 through 100 (default 1). With 1, only `x[1]` through `x[H]` are checked; larger values add evenly spaced geometric checks between those states, with matching fractional obstacle times. For example, 4 adds three checks per interval. This does not cover the initial ego-to-`x[1]` interval or guarantee continuous swept-volume clearance.

`skip_if_invalid: true` rejects an invalid optimized result and preserves input geometry, with the deterministic velocity-limit fallback when active. A cycle with no eligible rollouts always rejects, regardless of that option. The meaning of disabling final rejection and any future option to retain unsafe rollouts in weighting remain unresolved requirements; neither policy was changed. Returning the upstream input when MPPI fails is accepted behavior, not a guarantee that the fallback is safe.

## Costmap heatmaps in RViz

Set `enable_obstacle_costmap_debug: true` under `mppi_optimizer` to publish an obstacle cost heatmap
as a `nav_msgs/OccupancyGrid` on `~/debug/mppi/obstacle_costmap`. In RViz add
a **Map** display on that topic, set its **Color Scheme** to `costmap` (0 is transparent, then blue
to red) and lower **Alpha** for a translucent overlay. The heatmap is produced when MPPI optimizes;
otherwise a single transparent cell is published.

- **Frame.** The grid covers the obstacle texture's 512 x 512 cells at 0.30 m resolution (about
  153 m square). It is axis-aligned in the
  odometry (map) frame and centered on the reference path, not on `base_link`; the origin comes
  from the texture grid and is converted from the persistent local frame. The ego pose is in
  `FirstOrderDubinsMppiCostmapSnapshot::ego_x/ego_y/ego_yaw`.
- **Value.** For each cell, the host evaluates the anisotropic obstacle soft violation for an ego
  footprint circle centered there. The snapshot stores `1 - violation`; published heat is 100 at
  the collision boundary and 0 beyond each axis's safe margin.
- **Time slice.** `obstacle_costmap_time_step` selects the texture slice (post-step index, 0 is
  `dt` ahead; moving objects advance with it).
- **Static layers.** Set `enable_static_costmap_debug: true` to also publish the road-border
  (`~/debug/mppi/road_border_costmap`) and drivable-area (`~/debug/mppi/drivable_area_costmap`)
  distance fields the same way (one 1024 x 1024 grid at 0.15 m, about 154 m square, copied in one
  go and only when the static texture is rebuilt), each with its own **Map** display. Their heat
  is the barrier intrusion normalized so that 100 means the ego footprint center is on the line,
  because the drivable-area safe margin can be zero. The three grids sit 2 cm apart in height so
  they never z-fight. There is no OpenGL or display requirement.
- **Cost.** One texture slice (about 1 MB) is copied asynchronously into pinned host memory on the
  rollout stream before `computeControl()`, whose synchronization completes it. The copy is skipped
  while the texture is unchanged, but enabled debug still incurs host snapshot generation. Conversion
  to an occupancy grid is skipped while nobody subscribes. The snapshot is returned in
  `FirstOrderDubinsMppiDebug::obstacle_costmap` with the result. Disabled (the default), this
  feature incurs no cost.

## Offline debug logging + retune

Enable CSV logging from the MPPI plugin parameters:

```yaml
mppi_optimizer:
  enable_debug_trajectory_log: true
  # Empty -> current working directory of the trajectory modifier node
  debug_trajectory_log_directory: ""
```

The shipped YAML already enables CSV logging; generated-parameter and direct-interface defaults
are false. Logging adds CPU cost reconstruction and synchronous file I/O. Only optimizer calls that
reach the logging path produce frame files; early skips/errors do not. Parameter files are written
with logger initialization, not once per frame. A logging session contains:

```text
<debug_trajectory_log_directory>/
  index.csv
  cost_params.csv
  vehicle_params.csv
  000000_reference.csv
  000000_optimized.csv
  000000_ego.csv
  000000_vegetation.csv
  ...
```

Logging occurs before fallback and plugin application selection. The optimized/applied files
describe the attempted result and control sequence, not confirmation of publication or execution.

`*_ego.csv` stores the odometry / accel / steer initial condition used online.
Offline retune loads ego, cost/vehicle/runtime parameters, nominal controls, tracked objects,
road/drivable geometry, preferred centerline, limits, and control/delay history where recorded.
Each `*_vegetation.csv` stores the selected XY points in the reference frame. The retuner treats
missing files from older logs as empty. Logged cost parameters include both vegetation margins.
Supplied predicted-path hypotheses are omitted, so a no-op retune may differ from the
online scene. Rollout diagnostics include decoded collision reason, time, geometry index, and object
UUID when available. The separate cost-test report parser accepts encoded safety-status integers as
well as legacy boolean values.

Various features can be disabled by changing the following parameters set in `mppi_optimizer.param.yaml`:

```yaml
ignore_obstacles: true
ignore_road_borders: true
ignore_drivable_area: true
force_cold_start_each_step: true
min_optimization_length: 0.0
steering_hold_reference_length_threshold_m: 0.5
use_last_control_as_nominal: true
max_lateral_jerk_mps3: 2.5
standstill_steer_rate_lim: 0.15
restart_steer_command_rate_lim: 0.15
restart_steer_command_acceleration_lim: 0.5
restart_velocity_threshold_mps: 0.5
use_mpc_predicted_trajectory_as_nominal_steering: false
mpc_predicted_trajectory_max_age_s: 0.5
nominal_initial_steering_max_deviation_rad: 0.1
```

Then restart the trajectory modifier and compare live MPPI to offline retune.

Notes:

- `ignore_obstacles` drops tracked objects before MPPI (matches offline's empty objects).
- `ignore_road_borders` drops static road-border segments before MPPI.
- `ignore_drivable_area` is retained as an ablation flag; on this stack boundary crash is already
  disabled in the cost (`isEgoOutsideDrivableArea` always false).
- `force_cold_start_each_step` invalidates only the reusable nominal horizon. It preserves actuator
  delay FIFOs and execution-history diagnostics.
- `min_optimization_length` skips MPPI for a stopping reference shorter than the configured arc
  length in meters; `0.0` disables the length-based skip.
- Rollout steering propagation smoothly releases `standstill_steer_rate_lim` up to
  `restart_velocity_threshold_mps`. Issued steering commands also obey the restart command-rate
  and command-acceleration limits. Above the release speed, physical steering rate is the smaller
  of hardware `steer_rate_lim` and `max_lateral_jerk_mps3 * wheel_base / velocity^2`.
- The diffusion-reference nominal derives curvature from a local least-squares path fit over
  `nominal_curvature_fit_window_m`. It advances through the path by predicted travel distance, so
  a stopped vehicle does not consume one noisy reference point per controller tick.
- Restart command continuity uses the last accepted command and command rate independently of the
  reusable trajectory warm start, which is still invalidated while stopped.
- On entry to the stopped state, MPPI latches the last accepted steering command (or the measured
  steering fallback) and holds it exactly. Rollouts release the hold once predicted absolute
  velocity reaches `last_control_warm_start_stop_exit_velocity_mps`, after which the restart
  command-rate and command-acceleration limits provide the transition back to optimized steering.
- The same command is held across the entire output when the current reference arc length is at or
  below `steering_hold_reference_length_threshold_m`. This also applies when short stopping
  references skip MPPI optimization. Set the threshold to `0.0` to disable the length trigger.
- `use_last_control_as_nominal` warm-starts `u_nom` from the previous applied MPPI result when its
  timestamp, plant replay, and shifted reference remain continuous. The elapsed timestamp selects
  the shift count, and the current diffusion seed fills the newly exposed tail.
- `use_mpc_predicted_trajectory_as_nominal_steering` replaces the nominal steering prefix with
  steering inferred from the fresh MPC-predicted path only when MPPI was not applied on the
  preceding primary-candidate cycle. The MPC trajectory is read from
  `~/input/mpc_predicted_trajectory`; `mpc_predicted_trajectory_max_age_s` rejects stale input.
  Acceleration and the nominal suffix continue to come from the configured diffusion or temporal
  seed.
- `nominal_initial_steering_max_deviation_rad` limits `u_nom[0]` around the steering predicted when
  that command reaches the actuator after the existing steering-delay queue. A discontinuous
  reused horizon is discarded before the current-reference seed is clamped; `0.0` disables the
  guard.

### Replay only

```bash
ros2 run autoware_mppi_optimizer mppi_debug_visualizer.py -- \
  --log-dir /path/to/debug_trajectory_log_directory
```

### Batch retune (CLI)

```bash
ros2 run autoware_mppi_optimizer mppi_offline_retune -- \
  --log-dir /path/to/debug_trajectory_log_directory \
  --out-dir "$HOME/.cache/autoware/mppi_retune" \
  --params-yaml $(ros2 pkg prefix autoware_mppi_optimizer)/share/autoware_mppi_optimizer/config/mppi_optimizer.param.yaml \
  --set track_coeff=2000 --set steer_rate_coeff=5000 \
  --copy-reference
```

### Interactive compare + retune

Same plots as `mppi_debug_visualizer.py` (XY, heading, velocity, accel, steer, steer-rate,
rollout cost/weight distributions, and a stacked selected-output cost breakdown), with
diffusion reference (cyan), logged MPPI (red), and retuned MPPI (green):

```bash
# Option A — visualizer with retune panel
ros2 run autoware_mppi_optimizer mppi_debug_visualizer.py -- \
  --log-dir /path/to/debug_trajectory_log_directory \
  --enable-retune \
  --params-yaml $(ros2 pkg prefix autoware_mppi_optimizer)/share/autoware_mppi_optimizer/config/mppi_optimizer.param.yaml

# Option B — wrapper alias
ros2 run autoware_mppi_optimizer mppi_offline_tuner.py -- \
  --log-dir /path/to/debug_trajectory_log_directory \
  --params-yaml $(ros2 pkg prefix autoware_mppi_optimizer)/share/autoware_mppi_optimizer/config/mppi_optimizer.param.yaml
```

Adjust sliders, press **Retune** (or `r`). Overlay updates in place; metrics show max position/velocity error vs the reference.

## Review and test coverage

[Feature requirements and implementation status](FEATURE_REQUIREMENTS_REVIEW.md) preserves the user's feedback, subsequent decisions, and remaining TBD items. [GPU performance review](GPU_PERFORMANCE_REVIEW.md) traces the current execution path and distinguishes static findings from measurements still needed.

The `test/` directory covers prediction selection and confidence ties, capacity and malformed input, post-step obstacle timing, first-command noise, zero-weight safety checks, activation, output/engage modes, interpolated validation, warm-start/history behavior, and report parsing. CPU-capable and GPU-dependent cases are registered separately where applicable. GPU initialization errors fail the affected tests; absence of a CUDA device can skip GPU cases. The standalone GTest performance benchmark is opt-in (`MPPI_BUILD_PERFORMANCE_BENCHMARKS=ON`) and is never registered with CTest. It measures optimizer-interface wall time and process CPU time, with optional CUDA phase timings and map rebuild counts. Its default cost profile comes from the shipped YAML (10 iterations), with an explicit synthetic vehicle fixture. See [benchmark usage and measurement boundaries](test/PERFORMANCE_BENCHMARKS.md). These measurements are not production plugin latency guarantees.
