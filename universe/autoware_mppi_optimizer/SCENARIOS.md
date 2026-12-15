# Testing MPPI without the ML planner

The standalone simulator calls `FirstOrderDubinsMppiInterface::optimizeTrajectory` directly.
It uses ROS messages and the actual CUDA solver. It needs no live topics, map server or planner.
The separate ROS launch exercises the modifier, route selection and plugin application.
For adjacent traffic, cut-ins, braking, prediction errors and replay videos, see the
[moving-object experiments](MOVING_OBJECTS.md).

## Quick start

Build with the CUDA toolkit including cuFFT and cuRAND, the matching MPPI-Generic revision
and the Autoware dependencies described in the README. In a sourced Jazzy development environment
with dependencies already built, run the following from the workspace root.

```bash
colcon build --packages-select MPPI-Generic autoware_mppi_optimizer \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMPPI_CUDA_ARCH=Auto
source install/setup.bash
pkg=autoware_mppi_optimizer
scenes=$(ros2 pkg prefix --share "$pkg")/scenarios
ros2 run "$pkg" mppi_scenario_sim --scenario "$scenes/recovery.yaml" --out-dir /tmp/recovery
ros2 run "$pkg" mppi_scenario_plot.py /tmp/recovery --tick 0
ros2 run "$pkg" mppi_scenario_sim --scenario "$scenes/parked.yaml" --frame --out-dir /tmp/parked
colcon test --packages-select "$pkg" --ctest-args -L scenario --output-on-failure
```

In this workspace, `./docker/dev/aw run COMMAND ...` runs a command in the sourced development
container. The wrapper's `aw build` command appends `-DBUILD_TESTING=OFF`.
Use `aw run` with colcon to enable the tests. Build and run in the same overlay.
For example, run the top-level smoke scenarios in a container with a built workspace as follows.
If you used a separate overlay, source its setup file inside the command first.

```bash
./docker/dev/aw run bash -ec '
  pkg=autoware_mppi_optimizer
  scenes=$(ros2 pkg prefix --share "$pkg")/scenarios
  out=$(mktemp -d "$PWD/build/mppi-trials.XXXXXX")
  echo "$out"
  ros2 run "$pkg" mppi_scenario_suite.py "$scenes"/*.yaml --out-dir "$out"
'
```

The suite checks the settings in each scenario. Several fixtures override individual weights
to exercise a particular behavior. For a comparison with package weights, see the sweeps below.

Start with `straight.yaml` to verify optimizer execution. Compare `recovery.yaml` and
`delay.yaml` to explore tracking with different plants. Use `blocked.yaml` to check rejection.
The `--frame` flag runs just the first optimization, with normal acceptance and collision checks.
Omit it when checking a scenario's evaluation criteria, including expected rejection.

## Scene definition

All positions and obstacle headings are in the map frame. The ego position is the rear axle.
The simulator runs at 10 Hz and regenerates a post-step reference at 0.1 through 8.0 s relative
to each cycle. Position along the ideal path comes from nearest-segment projection.
Choose paths without self-intersections and leave a full horizon beyond the last expected
position. Non-stopping references fail if they run out. A stop uses constant deceleration
from the specified speed to zero at the path end, then repeats the stopped pose.

```yaml
duration_s: 3.0
reference: {type: straight, length_m: 100, velocity_mps: 4.0}
ego: {y: 0.3, yaw_deg: 1.0}
road: {left_border_m: 3.5, right_border_m: -3.5}
obstacles:
  - {x: 22, y: -2.1, length_m: 4.5, width_m: 1.8}
optimizer: {max_iter: 3, skip_if_invalid: true}
evaluation: {min_progress_m: 5, max_rms_lateral_m: 0.7, require_collision_free: true}
```

- `duration_s` defaults to 0.1. Use multiples of 0.1. Each run creates one solver and retains its
  sampling state, adaptive temperature, warm start and delay histories across cycles.
- `reference.type` accepts `straight`, `stop`, `arc`, `clothoid`, `s_curve`, `lane_change` or
  `lanelet`. The synthetic origin is `x`, `y`, `yaw_deg`. Length defaults to 150 m and speed to
  5 m/s. Arcs turn left with radius `radius_m`. Clothoid curvature rises linearly to the
  reciprocal of this radius. The S-curve follows A(1 − cos(2πx/L)) using `amplitude_m` and
  `wavelength_m`. The quintic lane change reaches `amplitude_m` after `transition_m` along x.
- For `lanelet`, supply `map` as an absolute MGRS OSM path in the running environment and
  `lanelet_ids` as an ordered, forward-connected list. The loader samples 0.5 m centerlines
  and rejects gaps over 1 m. It uses the map for reference geometry only. Supply borders explicitly.
- `ego` defaults to the reference origin and speed. Override `x`, `y`, `yaw_deg`, `velocity_mps`,
  `acceleration_mps2` or `steering_rad`. Set an optional top-level `velocity_limit_mps`.
- `road.left_border_m` and `right_border_m` are constant world y coordinates. Use
  `road.segments: [[x0, y0, x1, y1], ...]` for arbitrary line segments.
- Each obstacle is a tracked rectangular car. Supply its center `x`, `y`, optional
  `length_m`, `width_m`, `yaw_deg` and `velocity_mps`. By default the center advances along its
  fixed heading and the solver uses its constant-velocity fallback. Optional `motion` and
  `prediction` fields specify separate scripted motion and forecasts.
- `--params-yaml` selects a ROS parameter file under `/**.ros__parameters.mppi_optimizer`.
  The package YAML is the default. The scenario's `optimizer` mapping overrides numeric and
  boolean solver settings. Plugin activation, object selection and output selection are outside
  the standalone API. The simulator disables the plugin CSV logger.
- The synthetic car has a 2.7 m wheelbase and 4.6 × 1.8 m footprint. To use a vehicle
  description, supply both `--vehicle-info-yaml` and `--simulator-yaml`.
- The default plant feeds back MPPI's first applied state. Set `plant.type: independent` for a
  forward-only kinematic bicycle integrated every 10 ms using the first accepted control.
  Set `wheel_base`, `steer_bias_rad`, `steer_delay_s`, `accel_delay_s`, `steer_tau_s` or
  `accel_tau_s` under `plant` to create model mismatch. Delays round to 10 ms.
- `perturbation` injects bounded uniform noise keyed by `seed` and cycle index. Use
  `lateral_m`, `yaw_deg` and `velocity_mps` for independent point noise, `frame_jitter_m` for
  a common offset, `jump_tick` and `jump_m` for a persistent step, and `points` for 2–80 samples.
  Metrics always use the unperturbed path.

## Vegetation pointclouds

Use a single map-frame XY return or a uniformly sampled line including both endpoints.
For a line, supply both end coordinates and an integer `count` of at least two.
Only the samples are obstacles. Gaps between points are empty.

```yaml
vegetation:
  - {x: 12, y: 1.3}
  - {x: 18, y: -1.05, x1: 24, y1: -1.05, count: 61}
```

The standalone runner supplies these points directly to the solver as already selected
vegetation. The ROS publisher sends a stamped map-frame PointCloud2 with float32 XYZ,
uint8 `class_id` set to VEGETATION and Z one meter above the initial ego elevation.
The scenario modifier enables the plugin's cloud filter. To check the input collision gate,
run the launch check below from the package source directory in a sourced workspace.
It checks activation for a single return, excludes it with a short age limit and restores it
when the age limit is disabled.

```bash
python3 test/check_scenario_launch.py --vegetation
ros2 run "$pkg" mppi_scenario_suite.py "$scenes"/vegetation/*.yaml --out-dir "$(mktemp -d)"
ros2 run "$pkg" mppi_scenario_suite.py "$scenes/vegetation/dense.yaml" \
  --sweep vegetation.0.count=10,100,1000,10000 --out-dir "$(mktemp -d)"
```

| Scene | Check |
| --- | --- |
| `single` | One return 0.4 m outside the reference footprint |
| `hedge` | Pass a hedge with 0.15 m reference clearance and at least 0.2 m executed clearance |
| `guided` | Pass the same hedge with a planned 0.65 m lateral offset |
| `corridor` | Make progress between two rows of points |
| `blocked` | Reject a transverse row with no eligible rollouts |
| `mixed` | Check a hedge, a parked car and road borders together |
| `dense` | Exercise near-footprint queries with 10,000 points over five cycles |

All seven fixtures use three iterations. The two seven-second passes use the same
`initial_steer_rate_coeff: 10.0` as the synthetic lane-change fixture. To compare with
the package weight, sweep `optimizer.initial_steer_rate_coeff=10.0,800000.0` on
`hedge.yaml`. The higher weight can exhaust eligible rollouts before reaching the hedge.
Use the `vegetation` CTest label for the seven GPU checks.

The summary reports `vegetation_points` and groups all point clearances under
`objects.vegetation`, reserving that ID when vegetation is present. The minimum physical
distance from the vehicle rectangle to any return participates in the same collision
and clearance checks as tracked objects. The plots and videos show the returns in green.

### Vegetation timing comparison

The table shows median solver time in milliseconds after dropping the initialization cycle.
Both runs used the seven fixtures above with the package parameters and scene overrides on
an RTX 4090 and i9-14900K in Release mode. The baseline is `31657e337`. The indexed version
also enables the vegetation soft cost, so the optimizer can choose different trajectories.
The simulator excludes ROS filtering, TF and the conditional gate.

| Scene | Warm samples | Baseline (ms) | Indexed (ms) |
| --- | ---: | ---: | ---: |
| Corridor | 9 | 45.17 | 5.42 |
| Guided | 69 | 43.16 | 4.08 |
| Hedge | 69 | 43.22 | 4.14 |
| Dense | 4 | 88.22 | 22.70 |

For a longer density sweep add `--sweep duration_s=3.0` to the dense command above.
At 10, 100, 1,000 and 10,000 points the indexed version took 4.07, 4.18, 5.75 and
18.68 ms respectively (median of 29 warm cycles per setting). These synthetic results
do not establish latency on a vehicle.

## Regression and tuning

```bash
ros2 run "$pkg" mppi_scenario_suite.py "$scenes/straight.yaml" "$scenes/jitter.yaml" \
  --sweep optimizer.max_iter=2,5 --sweep ego.y=-0.2,0.2 --repeat 2 \
  --out-dir "$(mktemp -d)"
```

Use a fresh output directory. Each combination runs in a separate process. The suite writes
the exact scenario YAML, log and results per trial and a combined `comparison.csv`.
Array indices work in sweep fields such as `obstacles.0.y`. Keep the same solver and vehicle
parameter files when replaying a trial. Compare behavior with tolerances across GPUs.

| Output | Contents |
| --- | --- |
| `cycles.csv` | Pre-step state, acceptance, validation reasons, eligible count, unsafe fraction, final ESS, lambda, seed source, reset reason and optimizer timing |
| `horizons.csv` | Supplied reference and returned output per cycle. Rejection can return fallback geometry. |
| `geometry.csv` | Road segments, vegetation points and obstacle initial poses, dimensions and velocities |
| `objects.csv` | Actual obstacle poses and dimensions at each recorded plant tick |
| `plant.csv` | Initial state followed by executed states with the commands that produced them, errors and progress |
| `summary.yaml` | Outcome, failed checks, aggregate tracking, comfort, sampled clearances, seed and timing |
| `scenario.png` | Headless plot of horizon speeds for a single frame or tracking and controls for a closed loop |

A rejected, skipped or invalid result ends the simulation immediately without executing
a fallback. An opt-in stationary hold can wait for the first accepted command.
The default expected status is `accepted`. Use `evaluation.expected_status`
and optionally `reason` to test a specific failure. Status refers to the last attempted cycle.
Optional checks include `min_progress_m`, `max_rms_lateral_m`, `max_final_lateral_m`,
`max_jerk_mps3` (longitudinal), `min_clearance_m`, `min_border_m` and `max_overspeed_mps`.
Use `max_final_speed_mps` for stopping and `max_lateral_jerk_mps3` for comfort. Lateral jerk
is the finite difference of lateral acceleration estimated with the plant wheelbase.
Use `min_horizon_clearance_m` and `min_horizon_border_m` to check the full accepted output
at every tick. Compare these with `reference_clearance_m` and `reference_border_m` to
distinguish an input conflict from a residual one. These measurements cover all supplied
objects even if solver options ignore them or use a shorter prediction horizon.

The collision check defaults to enabled. It uses independent rectangle, point and segment distances
on the executed trace including the initial point, without cost margins. It cannot detect
every collision between samples. Timing includes initialization. Exit codes are 0 for a pass,
1 for failed checks, 2 for tool errors and 77 for a missing CUDA device.

### Reproduce a tuning comparison

The curved paths, corridor, lane change, recovery and actuator mismatch trials set
`initial_steer_rate_coeff` to 10 for the synthetic car. Compare this with the package value of
800000. This sweep changes only that coefficient. A trial that misses its tracking threshold
still writes its results and makes the suite exit nonzero.

```bash
ros2 run "$pkg" mppi_scenario_suite.py "$scenes/recovery.yaml" \
  --sweep optimizer.initial_steer_rate_coeff=10,800000 --out-dir "$(mktemp -d)"
```

The stop fixture keeps optimization active on short references with
`min_optimization_length: 0.0`. Hold this setting fixed and compare the package overspeed
weight of 5000 with the fixture's 1000000. In one synthetic 20 m stop, the lower weight
reached the path end at 0.80 m/s. The next reference contained only the endpoint and the
solver skipped it. The higher weight reached zero speed at 19.995 m. These values describe
the synthetic vehicle and are not recommendations for vehicle tuning.

```bash
ros2 run "$pkg" mppi_scenario_suite.py "$scenes/stop.yaml" \
  --sweep optimizer.spatial_overspeed_coeff=5000,1000000 --out-dir "$(mktemp -d)"
```

### Use the Autoware test map

For a workspace containing `autoware_test_utils`, this example uses the lane sequence
from its normal behavior route. Run from the workspace root.

```bash
cat >/tmp/mppi_lanelet.yaml <<EOF
reference:
  type: lanelet
  velocity_mps: 2.0
  map: $PWD/src/autoware/common/core/testing/autoware_test_utils/test_map/lanelet2_map.osm
  lanelet_ids: [9102, 9540, 9546, 9178, 54, 112]
optimizer: {max_iter: 3, initial_steer_rate_coeff: 10.0}
EOF
ros2 run "$pkg" mppi_scenario_sim --scenario /tmp/mppi_lanelet.yaml --out-dir /tmp/map_run
```

## ROS 2 integration

```bash
ros2 launch autoware_mppi_optimizer mppi_scenario.launch.xml
# In another sourced terminal
ros2 topic echo /mppi_test/trajectory_modifier/debug/mppi/enabled
ros2 topic echo /mppi_test/trajectory --once
```

The launch feeds repeated snapshots to a dedicated MPPI-only modifier at 10 Hz. It publishes
a synthetic lane and route with borders 3.5 m either side of the path. The ego and tracked
objects stay at their initial poses while reference perturbations advance. This mode exercises
plugin loading, route selection and publication. Use the standalone runner for plant feedback,
explicit road segments, solver overrides, velocity limits and evaluation. Launch arguments
`scenario`, `modifier_params`, `vehicle` and `simulator` select the input files.
The default modifier settings request unconditional optimization without MPC steering input.
The modifier may warn about the unused point cloud and traffic signals in this minimal scene.
The enabled topic indicates whether MPPI actually replaced the first candidate.

Run the optional integration check from the workspace root after sourcing the install.
It starts the launch in a unique namespace, matches input and output timestamps, verifies
application, shadow mode, disabling, clear-road gating and reactivation, then shuts down the launch.

```bash
python3 src/autoware/planning/universe/autoware_mppi_optimizer/test/check_scenario_launch.py
```
