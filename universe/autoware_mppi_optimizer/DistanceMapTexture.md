# Distance textures and exact geometry in MPPI

Texture queries accelerate obstacle and road distance costs and screen possible hard contacts.
Vegetation uses a separate point index. See [GPU_PERFORMANCE_REVIEW.md](GPU_PERFORMANCE_REVIEW.md)
for historical measurements and their applicability limits.

## Representations

| Resource              | Contents                                                                                                                   | Grid and logical payload         |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| Static environment    | `float4`: unsigned road-border distance in X, unsigned drivable-boundary distance in Y, Z and W unused | 1024 × 1024 at 0.15 m, 16 MiB    |
| Obstacle volume       | Signed point-to-OBB distance, taking the minimum over active stationary **and** moving hypotheses                          | 512 × 512 × 80 at 0.30 m, 80 MiB |
| Preferred lane center | Optional unsigned distance to selected centerline segments                                                                 | 1024 × 1024 at 0.15 m, 4 MiB     |
| Nearest-segment hints | Index of a nearest reference/corridor segment; not a distance field                                                        | 256 × 256 `uint8`, 64 KiB        |

These payloads exclude allocation overhead, staging, and other optimizer buffers. The static and
obstacle resources are allocated together by the environment-map setup, even when the obstacle
scene is empty. Empty scenes skip the dense obstacle generation kernel. Preferred-centerline
resources are managed independently.

Road/drivable fields are distances to line segments, not polygon signed-distance fields. They do
not establish inside/outside containment. Stationary objects are not placed in the static 2D map:
they occupy all 80 layers of the obstacle volume. Moving hypotheses are omitted after the configured
`dynamic_obstacle_horizon_s`; zero means the full horizon. Each highest-confidence tied path uses
its own hypothesis slot, up to 64.

## Coordinates, sampling, and cache lifetime

Geometry uses a persistent translation-only ego-local frame. It recenters on a frame change or
when an ego coordinate moves more than 32 m from the origin; it does not recenter every cycle.
The environment grids cover 153.6 m squares. Their centers follow the reference bounding box with
snapped origins. Nearest-segment hints use a separate adaptive grid, with at least 0.15 m resolution
and padding around the active path.

Distance textures use unnormalized coordinates and linear filtering. Spatial queries interpolate
neighboring texels. Normal rollout obstacle queries use `t + 0.5` in the third coordinate, selecting
the center of the layer for post-step time `(t + 1) × 0.1 s`; they do **not** interpolate predictions
between adjacent time layers. CPU interpolated final validation uses its own geometric time sampling.
The nearest-segment index texture uses point filtering.

Changed geometry, active dynamic horizon, or snapped origin can invalidate environment maps.
Unchanged obstacle trajectories reuse the volume even when objects move within each prediction.
A new planning timestamp alone is not a map-rebuild condition. The optional centerline and nearest
segment maps have separate dirty/validity state. Reference/corridor changes also update cached
projection deltas and group bounds.

Updating vegetation rebuilds the host index immediately. During a batched update the GPU
keeps the previous index until `commitDataUpdate()` uploads the final index and then the
runtime snapshot that references it. An empty point set clears the device view at the
same point and retains staging capacity for reuse. Vegetation changes leave textures intact.

## Generation and upload ordering

The interface batches cost setters. At commit, the cost stream receives the runtime snapshot,
then any dirty exact-obstacle-axis cache, then pending map builds, before rollouts consume them.
Ordinary analytic map kernels write directly into CUDA arrays through surface objects; there is
no general intermediate linear distance buffer copied into the arrays afterward.

The static kernel scans road/drivable segments per cell. The obstacle kernel scans active OBB
hypotheses per voxel and repeats stationary geometry across time layers. This is dense work:
512 × 512 × 80 is 20,971,520 voxels per nonempty volume rebuild. No universal sub-millisecond build
time is established.

Vegetation uses a bounding volume hierarchy over ego-local XY points. The host partitions
points along each node's longest axis and uploads the flat tree on the rollout stream.
Each node stores a bounding rectangle and the index following its subtree. This allows
stackless traversal on both CPU and GPU. A CUDA event protects the pinned upload buffer.

A separate 40 KiB device cache stores `cosf`/`sinf` axes for all active obstacle/timestep pairs,
including inactive dynamic tails. Count or yaw changes regenerate it; position/size-only and
cutoff-only changes reuse it. The current yaw comparison distinguishes signed zero and invalidates
every NaN comparison. These arrays are outside the uploaded runtime snapshot. Exact rollout
intersection checks use them; map generation retains its own trigonometry, and CPU validation
retains direct host calculations.

## Soft costs and hard contact checks

Obstacle, road-border, and drivable soft costs use four circles enclosing slices of the ego box.
In-grid GPU queries subtract the circle radius from sampled point distances. Road clearance is
clamped nonnegative; obstacle and drivable clearance can be negative. Outside the interpolation
interior, these channels use analytic geometry instead of accepting texture edge clamping.
Preferred-centerline queries likewise fall back to exact segment distance outside their interior.
CPU breakdowns use analytic geometry, so they need not reproduce interpolated GPU soft costs exactly.

Vegetation queries project node bounds onto the vehicle axes. A nearby leaf seeds the
distance bound. A subtree can be skipped only if it cannot improve clearance or change
the hard contact result. Leaf tests use original point coordinates at local float precision.
The gate and final validator request only the inflated footprint test.

Hard obstacle/road-border eligibility uses conservative distance screening followed by exact
inflated-ego-OBB intersection against boxes/segments. Zero soft weights do not disable
these hard checks. Final validation samples geometry and can miss contact between poses.

## Exact path projection

The nearest-segment texture supplies a hint, not proof that all other segments are farther away.
Device projection uses cached segment deltas and conservative bounds over groups of eight to prune
only groups whose lower bound exceeds the best computed distance. Lowest-index ties and global
finite-segment coverage are preserved. Unsupported math, invalid bounds/queries, disabled pruning,
and paths with at most eight segments use exhaustive fallback. CPU projection remains exhaustive.

## Source and performance limits

The implementation is in [distance_map_texture.cuh](include/mppi/cost_functions/dubins/distance_map_texture.cuh),
[first_order_dubins_distance_map.cu](include/mppi/cost_functions/dubins/first_order_dubins_distance_map.cu),
[first_order_dubins_bicycle_cost.cu](include/mppi/cost_functions/dubins/first_order_dubins_bicycle_cost.cu),
and [path_tracking_geometry.cuh](include/mppi/cost_functions/path_tracking_geometry.cuh).

A texture fetch has constant lookup work, but the complete cost path includes multiple fetches,
projection, boundary branches, and exact geometry. Texture use does not imply zero warp divergence,
low register pressure, high cache hit rate, or a real-time deadline guarantee. Measure map rebuilds,
exact-contact frequency, resource usage, and full-call latency for the intended workload.
