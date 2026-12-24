/** Path-tracking and texture-accelerated environment cost for FirstOrderDubinsBicycle. */
#pragma once

#ifndef MPPI_COST_FUNCTIONS_FIRST_ORDER_DUBINS_BICYCLE_COST_CUH_
#define MPPI_COST_FUNCTIONS_FIRST_ORDER_DUBINS_BICYCLE_COST_CUH_

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"

#include <mppi/core/rollout_safety_status.cuh>
#include <mppi/cost_functions/cost.cuh>
#include <mppi/cost_functions/dubins/distance_map_texture.cuh>
#include <mppi/cost_functions/dubins/first_order_dubins_bicycle_kinematic_limits.cuh>
#include <mppi/cost_functions/obstacle_margin_profile.cuh>
#include <mppi/cost_functions/path_tracking_geometry.cuh>
#include <mppi/cost_functions/sat.cuh>
#include <mppi/dynamics/dubins/first_order_dubins_bicycle.cuh>
#include <mppi/utils/pinned_host_buffer.cuh>

#include <cstdint>
#include <type_traits>
#include <vector>

__host__ __device__ inline float computeSmoothBarrierCost(
  const float distance, const float safe_margin, const float precomputed_weight)
{
  const float violation = fmaxf(0.0f, safe_margin - distance);
  // At distance 0.0, this exactly equals max_penalty.
  // If distance < 0.0, it naturally grows > max_penalty, preserving the gradient!
  return precomputed_weight * violation * violation;
}

template <int NUM_TIMESTEPS>
struct FirstOrderDubinsBicycleCostParams : public CostParams<2>
{
  /** Spatial reference-velocity overspeed cost, weighted by progress along the corridor. */
  float spatial_overspeed_coeff = 0.0F;
  /** Pull toward ref position at each step: coeff * ||p - ref[t]||^2; 0 disables. */
  float track_coeff = 1000.0F;
  /** Multiplier on track_coeff * track_val in terminalCost (running state cost uses scale 1). */
  float track_terminal_scale = 10.0F;
  /** Terminal-only squared XY error to the final reference point. */
  float terminal_error_coeff = 0.0F;
  /** Terminal-only squared shortest-angle error to the final reference heading. */
  float terminal_heading_coeff = 0.0F;
  /** Pull toward ref heading at each horizon step: coeff * (yaw - ref_yaw[t])^2; 0 disables. */
  float heading_coeff = 500.0F;
  /** Spatial (closest-segment) cross-track error: coeff * e_lat^2; 0 disables. */
  float lateral_distance_coeff = 0.0F;
  /** Spatial yaw error vs closest-segment tangent: coeff * Δψ^2; 0 disables. */
  float lateral_yaw_error_coeff = 0.0F;
  /** Progress along corridor: coeff * (remaining chord length [m])^2; 0 disables. */
  float remaining_distance_coeff = 0.0F;
  /** Along-track distance past the corridor tip: coeff * (overshoot [m])^2; 0 disables. */
  float path_overshoot_coeff = 0.0F;
  /** Track ego footprint center vs ref[t]: coeff * ||center - ref[t]||^2; 0 disables. */
  /** Squared rear-axle distance to preferred route centerlines; zero disables. */
  float preferred_lane_center_coeff{0.0F};
  float track_center_coeff = 0.0F;
  /** Quadratic soft cost for ego corners closer than corner_safe_margin to a boundary. */
  float corner_buffer_coeff = 0.0F;
  /** Desired minimum distance [m] from each ego corner to drivable-area boundary segments. */
  float corner_safe_margin = 0.3F;
  float boundary_threshold = 0.8F;
  /** Distance inside boundary_threshold at which the gradual lateral barrier activates. */
  float lateral_boundary_soft_margin = 0.2F;
  float lateral_boundary_barrier_weight = 0.0F;
  /** Beyond bound if signed lateral offset exceeds these (path-left = +); <0 falls back to
   * boundary_threshold. */
  float accel_cmd_coeff = 0.0F;
  float steer_cmd_coeff = 0.0F;
  /** Direct cost on steer rate [rad/s]: (post_steer - pre_steer) / dt. */
  float steer_rate_coeff = 0.0F;
  /** Horizon-compensated cost on (first steer command - initial steering) / control dt. */
  float initial_steer_rate_coeff = 0.0F;
  /** Independent weights on squared command increments / dt, for horizon t >= 1. */
  float accel_cmd_rate_coeff = 0.0F;
  float steer_cmd_rate_coeff = 0.0F;
  /** Shared cost weight for optional velocity, acceleration, and jerk interval violations. */
  float overlimit_coeff = 10000.0F;
  float lateral_acceleration_coeff = 300.0F;
  float lateral_jerk_coeff = 300.0F;
  float longitudinal_jerk_coeff = 10.0F;
  float wheel_base = 0.32F;
  float accel_time_constant = 0.15F;
  float steer_time_constant = 0.08F;
  /** From vehicle config steer_rate_lim (set in setup / fillGeometry). */
  float max_steer_rate = 5.0F;
  /** Ego OBB for parked-car collision (rear axle at pose; box center offset forward). */
  float ego_length = 0.55F * 1.5F;
  float ego_width = 0.28F * 1.5F;
  float ego_axle_to_box_center = 0.2F;
  /**
   * Obstacle collision margin (~standoff to obstacle surfaces) on the obstacle's sides, i.e. its
   * lateral direction. Separate copies for static and dynamic obstacles. The longitudinal
   * counterpart (front/back of the obstacle) is below.
   */
  float obstacle_collision_margin_lateral_static = 0.2F;
  float obstacle_collision_margin_lateral_dynamic = 0.2F;
  /** Longitudinal obstacle collision margin; negative means "same as the lateral margin". */
  float obstacle_collision_margin_longitudinal_static = -1.0F;
  float obstacle_collision_margin_longitudinal_dynamic = -1.0F;
  /** Added to the ego footprint when testing collision with road-border segments. */
  float road_border_collision_margin = 0.2F;
  /** Soft-barrier width beyond the collision margin on the obstacle's sides (lateral). */
  float obstacle_safe_margin_lateral_static = 0.5F;
  float obstacle_safe_margin_lateral_dynamic = 0.5F;
  /** Longitudinal soft-barrier width; negative means "same as the lateral margin". */
  float obstacle_safe_margin_longitudinal_static = -1.0F;
  float obstacle_safe_margin_longitudinal_dynamic = -1.0F;
  float obstacle_barrier_weight = 0.0F;
  float vegetation_collision_margin = 0.2F;
  float vegetation_safe_margin = 0.4F;
  float vegetation_barrier_weight = 0.0F;
  float road_border_safe_margin = 0.3F;
  float road_border_barrier_weight = 0.0F;
  float drivable_area_safe_margin = 0.0F;
  float drivable_area_barrier_weight = 2000.0F;
  float crash_contact_penalty = 100000.0F;

  /**
   * Resolved static/dynamic margin shells. Rebuilt by refreshObstacleMarginProfiles() when the
   * raw margin fields change; hot paths only read these. Defaults match the raw fields above.
   */
  mppi::cost::detail::ObstacleMarginProfile obstacle_margin_profile_static =
    mppi::cost::detail::makeObstacleMarginProfile(0.2F, -1.0F, 0.5F, -1.0F);
  mppi::cost::detail::ObstacleMarginProfile obstacle_margin_profile_dynamic =
    mppi::cost::detail::makeObstacleMarginProfile(0.2F, -1.0F, 0.5F, -1.0F);

  /** Rebuild the cached static/dynamic profiles from the raw margin fields. */
  __host__ void refreshObstacleMarginProfiles()
  {
    obstacle_margin_profile_static = mppi::cost::detail::makeObstacleMarginProfile(
      obstacle_collision_margin_lateral_static, obstacle_collision_margin_longitudinal_static,
      obstacle_safe_margin_lateral_static, obstacle_safe_margin_longitudinal_static);
    obstacle_margin_profile_dynamic = mppi::cost::detail::makeObstacleMarginProfile(
      obstacle_collision_margin_lateral_dynamic, obstacle_collision_margin_longitudinal_dynamic,
      obstacle_safe_margin_lateral_dynamic, obstacle_safe_margin_longitudinal_dynamic);
  }

  /** Cached lateral/longitudinal obstacle zones for a static or dynamic obstacle. */
  __host__ __device__ const mppi::cost::detail::ObstacleMarginProfile & obstacleMarginProfile(
    const bool is_static) const
  {
    return is_static ? obstacle_margin_profile_static : obstacle_margin_profile_dynamic;
  }
  // Shared mask bounds must cover either class. Exact checks use the individual profiles.
  __host__ __device__ mppi::cost::detail::ObstacleMarginProfile obstacleMaskMargins() const
  {
    auto bounds = obstacleMarginProfile(true);
    const auto & other = obstacleMarginProfile(false);
    bounds.collision_lon = fmaxf(bounds.collision_lon, other.collision_lon);
    bounds.collision_lat = fmaxf(bounds.collision_lat, other.collision_lat);
    bounds.safe_lon = fmaxf(bounds.safe_lon, other.safe_lon);
    bounds.safe_lat = fmaxf(bounds.safe_lat, other.safe_lat);
    bounds.collision_ego_margin = fmaxf(bounds.collision_ego_margin, other.collision_ego_margin);
    bounds.collision_extra_length =
      fmaxf(bounds.collision_extra_length, other.collision_extra_length);
    bounds.collision_extra_width = fmaxf(bounds.collision_extra_width, other.collision_extra_width);
    return bounds;
  }
};

template <int NUM_TIMESTEPS>
struct alignas(16) FirstOrderDubinsRuntimeData
{
  static constexpr int kMaxObstacles = 64;
  static constexpr int kMaxRoadBorderSegments = 256;
  static constexpr int kMaxDrivableAreaSegments = 256;
  static constexpr int kMaxLateralCorridorPoints = 256;

  float ref_x_[NUM_TIMESTEPS] = {};
  float ref_y_[NUM_TIMESTEPS] = {};
  /** Local-frame endpoint differences and conservative projection group bounds. */
  mppi::cost::detail::PolylineSegmentDelta ref_segment_delta_[NUM_TIMESTEPS] = {};
  mppi::cost::detail::PolylineGroupBounds ref_group_bounds_
    [(NUM_TIMESTEPS + mppi::cost::detail::kPolylineGroupSize - 1) /
     mppi::cost::detail::kPolylineGroupSize] = {};
  bool ref_group_bounds_valid_ = false;
  bool projection_pruning_enabled_ = true;
  /** Cumulative reference chord length [m], allowing O(1) projected path-length lookup. */
  float ref_s_[NUM_TIMESTEPS] = {};
  float ref_v_[NUM_TIMESTEPS] = {};
  float ref_yaw_[NUM_TIMESTEPS] = {};
  /** Full reference-trajectory terminal pose: x, y, yaw. */
  float terminal_reference_[3] = {};
  float ref_max_velocity_[NUM_TIMESTEPS] = {};
  std::uint8_t ref_velocity_limit_active_[NUM_TIMESTEPS] = {};
  bool has_pointwise_velocity_limits_ = false;
  FirstOrderDubinsBicycleKinematicLimitData kinematic_limits_{};
  int num_lateral_corridor_points_ = 0;
  float lateral_corridor_x_[kMaxLateralCorridorPoints] = {};
  float lateral_corridor_y_[kMaxLateralCorridorPoints] = {};
  mppi::cost::detail::PolylineGroupBounds
    lateral_corridor_group_bounds_[mppi::cost::detail::polylineGroupCount(
      kMaxLateralCorridorPoints)] = {};
  bool lateral_corridor_group_bounds_valid_ = false;
  /** Local-frame endpoint differences for exhaustive corridor projection. */
  mppi::cost::detail::PolylineSegmentDelta
    lateral_corridor_segment_delta_[kMaxLateralCorridorPoints - 1] = {};
  /** Cumulative chord length [m] along lateral_corridor_* (s[0]=0); valid when count >= 1. */
  float lateral_corridor_s_[kMaxLateralCorridorPoints] = {};
  /** Reference longitudinal velocity [m/s] at each corridor vertex. */
  float lateral_corridor_ref_velocity_[kMaxLateralCorridorPoints] = {};
  /** Final path length = s[n-1]; staged into shared memory with corridor/ref on GPU. */
  float lateral_corridor_total_length_s_ = 0.0F;
  bool lateral_corridor_has_s_ = false;
  /** Measured steering state at the start of the current rollout. */
  float initial_steering_angle_ = 0.0F;
  /** Ego-local vegetation points, sorted by x for exact collision queries after the texture check.
   */
  const float2 * vegetation_collision_points_ = nullptr;
  int num_vegetation_collision_points_ = 0;
  int num_obstacles_ = 0;
  float obs_x_[kMaxObstacles][NUM_TIMESTEPS] = {};
  float obs_y_[kMaxObstacles][NUM_TIMESTEPS] = {};
  float obs_yaw_[kMaxObstacles][NUM_TIMESTEPS] = {};
  /** True obstacle half extents (no margin growth). Soft and collision margins are applied at use.
   */
  float obs_half_length_[kMaxObstacles] = {};
  float obs_half_width_[kMaxObstacles] = {};
  /** True when the obstacle pose is invariant across the supplied horizon. */
  bool obs_is_static_[kMaxObstacles] = {};
  /** Moving obstacles participate only in this many post-step samples; static ones always do. */
  int dynamic_obstacle_timesteps_ = NUM_TIMESTEPS;
  /** Fractional post-step index of the cutoff, retained for interpolated host validation. */
  float dynamic_obstacle_last_step_ = static_cast<float>(NUM_TIMESTEPS - 1);

  __host__ __device__ bool obstacleActiveAtStep(const int obstacle, const int timestep) const
  {
    return timestep < dynamic_obstacle_timesteps_ || obs_is_static_[obstacle];
  }

  int num_road_border_segments_ = 0;
  float road_border_x0_[kMaxRoadBorderSegments] = {};
  float road_border_y0_[kMaxRoadBorderSegments] = {};
  float road_border_x1_[kMaxRoadBorderSegments] = {};
  float road_border_y1_[kMaxRoadBorderSegments] = {};
  /** Per-8-segment AABBs for the exact road-border SAT broad phase
   * (setRoadBorderBroadphaseEnabled). */
  SegmentGroupBounds road_border_groups_[kMaxRoadBorderSegments / kSegmentGroupSize] = {};
  int road_border_broadphase_ = 0;
  static constexpr int kMaxPreferredLaneCenterSegments =
    autoware::mppi_optimizer::kMaxPreferredLaneCenterSegments;
  int num_preferred_lane_center_segments_ = 0;
  float preferred_lane_center_x0_[kMaxPreferredLaneCenterSegments] = {};
  float preferred_lane_center_y0_[kMaxPreferredLaneCenterSegments] = {};
  float preferred_lane_center_x1_[kMaxPreferredLaneCenterSegments] = {};
  float preferred_lane_center_y1_[kMaxPreferredLaneCenterSegments] = {};
  int num_drivable_area_segments_ = 0;
  float drivable_area_x0_[kMaxDrivableAreaSegments] = {};
  float drivable_area_y0_[kMaxDrivableAreaSegments] = {};
  float drivable_area_x1_[kMaxDrivableAreaSegments] = {};
  float drivable_area_y1_[kMaxDrivableAreaSegments] = {};
};

static_assert(
  std::is_trivially_copyable<FirstOrderDubinsRuntimeData<1>>::value,
  "FirstOrderDubinsRuntimeData is copied directly into device memory");
static_assert(
  std::is_standard_layout<FirstOrderDubinsRuntimeData<1>>::value,
  "FirstOrderDubinsRuntimeData must have the same standard layout in host and device code");
static_assert(
  alignof(FirstOrderDubinsRuntimeData<1>) >= 16,
  "FirstOrderDubinsRuntimeData must remain 16-byte aligned");

template <
  class CLASS_T, int NUM_TIMESTEPS,
  class PARAMS_T = FirstOrderDubinsBicycleCostParams<NUM_TIMESTEPS>,
  class DYN_PARAMS_T = FirstOrderDubinsBicycleParams>
class FirstOrderDubinsBicycleCostImpl : public Cost<CLASS_T, PARAMS_T, DYN_PARAMS_T>
{
public:
  using RuntimeData = FirstOrderDubinsRuntimeData<NUM_TIMESTEPS>;
  static constexpr bool COST_OBJECT_READ_ONLY = true;
  static constexpr int kNumTimesteps = NUM_TIMESTEPS;
  static constexpr int kMaxObstacles = RuntimeData::kMaxObstacles;
  static constexpr int kMaxPreferredLaneCenterSegments =
    RuntimeData::kMaxPreferredLaneCenterSegments;
  static constexpr int kMaxDrivablePolygonVertices = 1024;
  static constexpr int kMaxRoadBorderSegments = RuntimeData::kMaxRoadBorderSegments;
  static constexpr int kMaxDrivableAreaSegments = RuntimeData::kMaxDrivableAreaSegments;
  /** Full diffusion-path polyline for spatial lateral / crash. */
  static constexpr int kMaxLateralCorridorPoints = RuntimeData::kMaxLateralCorridorPoints;

  /** Page-locked authoritative host copy used as the source of asynchronous cycle-data uploads. */
  mppi::memory::PinnedHostBuffer<RuntimeData> runtime_data_{};
  /** Value-initialized CPU storage before GPU setup; copied into the device-side cost object. */
  RuntimeData runtime_data_device_{};
  /** Device-generated exact collision axes. Outside RuntimeData to avoid per-cycle uploads.
   * Host validation continues to evaluate std::cos/std::sin directly from the stored yaw. */
  float obstacle_cos_device_[kMaxObstacles][NUM_TIMESTEPS] = {};
  float obstacle_sin_device_[kMaxObstacles][NUM_TIMESTEPS] = {};
  DistanceMapTextureState texture_state_{};

  __host__ __device__ __forceinline__ RuntimeData & runtimeData()
  {
#ifdef __CUDA_ARCH__
    return runtime_data_device_;
#else
    return runtime_data_.size() == 0 ? runtime_data_device_ : runtime_data_.data()[0];
#endif
  }

  __host__ __device__ __forceinline__ const RuntimeData & runtimeData() const
  {
#ifdef __CUDA_ARCH__
    return runtime_data_device_;
#else
    return runtime_data_.size() == 0 ? runtime_data_device_ : runtime_data_.data()[0];
#endif
  }

  /**
   * Block shared-memory layout in theta_c (floats):
   *   GRD (all samples share):
   *     [0] total corridor path length
   *     [1] num corridor points (sign encodes has_s)
   *     [2, 2+kMax) corridor_x, then corridor_y, corridor_s
   *     then ref_x/y/s/v/yaw [NUM_TIMESTEPS each]
   *   BLK (per sample, after float4-aligned GRD):
   *     [0] first-candidate segment index for polyline projection (-1 = no hint)
   */
  static constexpr int kSharedTotalOffset = 0;
  static constexpr int kSharedNumCorridorOffset = 1;
  static constexpr int kSharedCorridorXOffset = 2;
  static constexpr int kSharedCorridorYOffset = kSharedCorridorXOffset + kMaxLateralCorridorPoints;
  static constexpr int kSharedCorridorSOffset = kSharedCorridorYOffset + kMaxLateralCorridorPoints;
  static constexpr int kSharedRefXOffset = kSharedCorridorSOffset + kMaxLateralCorridorPoints;
  static constexpr int kSharedRefYOffset = kSharedRefXOffset + NUM_TIMESTEPS;
  static constexpr int kSharedRefSOffset = kSharedRefYOffset + NUM_TIMESTEPS;
  static constexpr int kSharedRefVOffset = kSharedRefSOffset + NUM_TIMESTEPS;
  static constexpr int kSharedRefYawOffset = kSharedRefVOffset + NUM_TIMESTEPS;
  static constexpr int kSharedNumFloats = kSharedRefYawOffset + NUM_TIMESTEPS;
  /** Per-sample BLK: previous closest-segment index for warm-started projection. */
  static constexpr int kSharedBlkHintFloats = 1;

  using PARENT_CLASS = Cost<CLASS_T, PARAMS_T, DYN_PARAMS_T>;
  using output_array = typename PARENT_CLASS::output_array;
  using control_array = typename PARENT_CLASS::control_array;

  /** Refresh cached margin profiles, then upload params (including the cache) to the device. */
  void setParams(const PARAMS_T & params)
  {
    PARAMS_T refreshed = params;
    refreshed.refreshObstacleMarginProfiles();
    PARENT_CLASS::setParams(refreshed);
  }

  __host__ FirstOrderDubinsBicycleCostImpl(cudaStream_t stream = 0);

  __host__ ~FirstOrderDubinsBicycleCostImpl() override;
  __host__ void GPUSetup();
  __host__ void freeCudaMem() noexcept;

  FirstOrderDubinsBicycleCostImpl(const FirstOrderDubinsBicycleCostImpl &) = delete;
  FirstOrderDubinsBicycleCostImpl & operator=(const FirstOrderDubinsBicycleCostImpl &) = delete;

  /** Stage corridor + time-aligned ref into block shared memory (theta_c). */
  __device__ void initializeCosts(
    float * output, float * control, float * theta_c, float t_0, float dt) const;

  /** Per-sample BLK slot: previous closest-segment index (-1 = full scan). */
  __device__ float * projectionHintSlot(float * theta_c) const;

  void paramsToDevice();

  /**
   * Defer runtime-cost uploads and distance-map rebuilds until commitDataUpdate().
   * Calls are idempotent so a control cycle can begin staging before all inputs are available.
   */
  __host__ void beginDataUpdate();

  /** Upload the staged runtime data once, then refresh each affected distance map once. */
  __host__ void commitDataUpdate();

  void setReferenceTrajectory(
    const float * x, const float * y, const float * v, int count, const float * yaw = nullptr,
    const float * max_velocity = nullptr, const std::uint8_t * velocity_limit_active = nullptr,
    const float * terminal_reference = nullptr);

  /** Set the measured pre-rollout steering angle used by the timestep-zero transient cost. */
  void setInitialSteeringAngle(float steering_angle);

  void setKinematicLimits(const FirstOrderDubinsBicycleKinematicLimitData & limits);

  /**
   * Spatial corridor for lateral_distance / lateral crash / lateral yaw error.
   * Prefer the full diffusion path. When unset (< 2 points), those checks fall back
   * to the time-aligned ref_ polyline.
   * @param s optional cumulative chord length [m] per vertex (same length as x/y); nullptr
   *          falls back to segment lengths from xy.
   * @param reference_velocity optional longitudinal velocity [m/s] per vertex. This profile stays
   *          in global device memory to preserve the existing shared-memory footprint.
   */
  void setLateralCorridor(
    const float * x, const float * y, int count, const float * s = nullptr,
    const float * reference_velocity = nullptr);

  void clearLateralCorridor();

  /** Returns active/unavailable/invalid_geometry/overflow; invalid input clears old geometry. */
  std::string setPreferredLaneCenterSegments(
    const std::vector<autoware::mppi_optimizer::Segment> & segments);
  __host__ __device__ float computePreferredLaneCenterCost(float x, float y) const;
  /** Exact-only mode for validation and backend benchmarks. */
  void setPreferredLaneCenterTextureEnabled(bool enabled);

  /** Exact broad phase of the soft obstacle cost: per-cell masks of the obstacles that can reach
   * a cell (buildObstacleMaskKernel). Outputs are bitwise identical with and without it; on by
   * default. */
  void setObstacleMaskEnabled(bool on) { obstacle_mask_enabled_ = on; }
  bool obstacle_mask_enabled_ = true;
  /** Exact candidate-segment ranges for the path projection (generateNearestSegmentMapKernel).
   * Outputs are bitwise identical with and without them; on by default. Enabling takes effect at
   * the next nearest-segment rebuild; disabling drops the current ranges at once. */
  void setProjectionRangeEnabled(bool on)
  {
    projection_range_enabled_ = on;
    if (!on && texture_state_.nearest_segment_range_points_ != 0) {
      texture_state_.nearest_segment_range_points_ = 0;
      if (this->GPUMemStatus_) distanceMapStateToDevice();
    }
  }
  bool projection_range_enabled_ = true;
  /** Exact broad phase of the road-border SAT over groups of 8 segments (bitwise identical); on
   * by default. Takes effect at the next road-border update. */
  void setRoadBorderBroadphaseEnabled(bool on) { road_border_broadphase_enabled_ = on; }
  bool road_border_broadphase_enabled_ = true;
  /** Split obstacle distance map: obstacles active at every step with a bitwise-identical pose
   * are evaluated once per texel instead of once per step slice (bitwise identical); on by
   * default. */
  void setSplitObstacleMapEnabled(bool on) { split_obstacle_map_enabled_ = on; }
  bool split_obstacle_map_enabled_ = true;

  /** Diagnostic baseline switch; no ROS parameter. Call with exclusive access. */
  void setProjectionPruningEnabled(bool enabled)
  {
    runtimeData().projection_pruning_enabled_ = enabled;
    dataToDevice();
  }

  /** Limit moving-object costs and validation to horizon_s; zero uses the full horizon. */
  void setDynamicObstacleHorizon(float horizon_s, float dt);

  /** Static obstacles: same pose replicated at every MPPI horizon step. */
  void setOrientedBoxObstacles(
    const float * x, const float * y, const float * yaw, const float * half_length,
    const float * half_width, int count);

  /**
   * Time-varying obstacle poses. All trajectories participate in hard output validation and the
   * gradual obstacle barrier's 3D ESDF.
   */
  void setOrientedBoxObstacleTrajectories(
    const float * x, const float * y, const float * yaw, const float * half_length,
    const float * half_width, int obstacle_count, int num_timesteps);

  void clearObstacles();

  /** Host diagnostic: successful cache-build launches over this object's lifetime. */
  std::uint64_t obstacleAxesBuildCount() const { return obstacle_axes_build_count_; }

  /** Local-frame vegetation points; rebuilt into the third static distance-map channel. */
  void setVegetationPoints(const std::vector<autoware::mppi_optimizer::VegetationPoint> & points);

  void setRoadBorderSegments(const std::vector<autoware::mppi_optimizer::Segment> & segments);

  void clearRoadBorders();

  void setDrivableAreaSegments(const std::vector<autoware::mppi_optimizer::Segment> & segments);

  void clearDrivableAreaSegments();

  void setDrivableAreaPolygon(const float * x, const float * y, int count);

  void clearDrivableArea();

  /**
   * Queue an asynchronous copy of one obstacle texture slice into pinned host memory. The texture
   * is filled here, once per obstacle change; the rollouts do not sample it. The copy is
   * ordered on the rollout stream, so call it after commitDataUpdate() and before
   * computeControl(); the controller's own synchronization then completes it. The copy is
   * skipped while the texture has not been rebuilt since the last copy of the same slice.
   * @return false when no valid obstacle texture is available.
   */
  __host__ bool enqueueObstacleCostmap(int time_step);

  /**
   * Hand out the slice queued by enqueueObstacleCostmap() (once). Coordinates are in the cost's
   * local frame; frame_id, stamp and ego pose are left to the caller.
   */
  __host__ bool collectObstacleCostmap(
    autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & out);

  /**
   * Queue an asynchronous copy of the static (road-border / drivable-area) distance texture into
   * pinned host memory, with the same ordering and synchronization contract as
   * enqueueObstacleCostmap(). The copy is skipped while the texture has not been rebuilt since
   * the last copy.
   * @return false when no static texture is available.
   */
  __host__ bool enqueueStaticCostmaps();

  /**
   * Hand out the layers queued by enqueueStaticCostmaps() (once). Coordinates are in the cost's
   * local frame; frame_id, stamp and ego pose are left to the caller. A layer whose texture channel
   * is not valid (or has no geometry) is returned `empty`.
   */
  __host__ bool collectStaticCostmaps(
    autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & road_border,
    autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & drivable_area);

  /** Number of device-to-host static texture copies issued so far. */
  [[nodiscard]] std::uint64_t staticCostmapCopyCount() const { return static_costmap_copy_count_; }

  /** Number of device-to-host slice copies issued so far. */
  [[nodiscard]] std::uint64_t obstacleCostmapCopyCount() const
  {
    return obstacle_costmap_copy_count_;
  }

  /** Euclidean position error squared: ||p - ref[t]||^2. */
  __host__ __device__ float computeTrackValue(
    float x, float y, int timestep, const float * theta_c = nullptr) const;

  __host__ __device__ float computeHeadingValue(
    float yaw, int timestep, const float * theta_c = nullptr) const;

  /**
   * Cross-track distance to the lateral corridor (or ref_ polyline). Returns signed
   * lateral offset (+ = left of segment tangent); use fabs for magnitude-based checks.
   */
  __host__ __device__ float computeLateralDistanceValue(
    float x, float y, float * theta_c = nullptr) const;

  /**
   * Unified closest-segment projection used when either lateral weight is active.
   * Also stores path length along the corridor chord-length array and remaining distance
   * to the polyline end (used by remaining_distance_coeff).
   * On device, a texture fetch or per-sample theta_c hint supplies an optional first candidate.
   * Host scans every segment; device skips only groups proven farther than the best candidate.
   * Both select the lowest index on equal computed distances.
   */
  struct LateralPathMetrics
  {
    /** Signed cross-track error [m]; + = left of closest-segment tangent. */
    float lateral_distance = 0.0F;
    float lateral_yaw_error_sq = 0.0F;
    float path_length_s = 0.0F;
    /** Clamped arc length [m] of the closest spatial projection. */
    float spatial_s = 0.0F;
    /** Reference velocity [m/s] interpolated at spatial_s. */
    float spatial_ref_velocity = 0.0F;
    float remaining_distance_s = 0.0F;
    /** Along-track extension past the corridor tip (0 if not past the end). */
    float overshoot_distance_s = 0.0F;
    /** Closest corridor/ref segment index (warm-start seed for the next query). */
    int best_segment_i = 0;
  };

  __host__ __device__ LateralPathMetrics
  computeLateralPathMetrics(float x, float y, float yaw, float * theta_c = nullptr) const;

  /** Squared distance from the ego footprint center to the time-aligned reference sample. */
  __host__ __device__ float computeTrackCenterValue(
    float x, float y, float yaw, int timestep, const float * theta_c = nullptr) const;

  /** Soft clearance cost for ego corners near drivable-area boundary segments. */
  __host__ __device__ float computeCornerBufferCost(float x, float y, float yaw) const;

  /** True if the lateral error exceeds boundary_threshold(_left/_right). */
  __host__ __device__ bool exceedsLateralBoundary(
    const float x, const float y, float * theta_c = nullptr) const;

  __host__ __device__ bool egoIntersectsObstacleAtStep(
    const float x, const float y, const float yaw, int timestep,
    int * intersecting_obstacle = nullptr) const;

  /** Host output validation between post-step samples; interpolates object pose in time. */
  __host__ bool egoIntersectsObstacleAtFractionalStep(
    float x, float y, float yaw, float timestep) const;

  __host__ __device__ bool egoIntersectsVegetation(float x, float y, float yaw) const;
  __host__ __device__ float distanceToClosestVegetation(float x, float y, float yaw) const;

  /**
   * Signed clearance from the ego's four-circle spine approximation to the closest obstacle,
   * evaluated analytically. Supplying closest_obstacle returns the nearest index.
   */
  __host__ __device__ float distanceToClosestObstacle(
    float x, float y, float yaw, int timestep, int * closest_obstacle = nullptr) const;

  /**
   * Anisotropic soft-obstacle violation in [0, 1] for the ego spine circles: 1 at/inside the
   * collision-inflated box, 0 at/outside each axis's safe margin. The max over circles and
   * obstacles is returned.
   */
  __host__ __device__ float softViolationToClosestObstacle(
    float x, float y, float yaw, int timestep) const;

  /** Exact inflated-footprint collision; optionally returns the first intersecting segment. */
  __host__ __device__ bool egoIntersectsRoadBorder(
    const float x, const float y, const float yaw, int * intersecting_segment = nullptr) const;

  /**
   * Clearance from the ego's four-circle spine approximation to the closest road border. GPU and
   * host paths use the same circle geometry.
   * Supplying closest_segment forces analytical evaluation and returns the nearest index.
   */
  __host__ __device__ float distanceToRoadBorder(
    float x, float y, float yaw, int * closest_segment = nullptr) const;

  /**
   * Signed clearance from the ego's four-circle spine approximation to drivable-area segments.
   * GPU and host paths use the same circle geometry.
   */
  __host__ __device__ float distanceToDrivableArea(float x, float y, float yaw) const;

  __host__ __device__ void computeGradualCrashCosts(
    float x, float y, float yaw, int timestep, float & drivable_area_cost, float & obstacle_cost,
    float & road_border_cost, bool * safety_violation = nullptr,
    int * rollout_status = nullptr) const;

  float computeStateCost(
    const Eigen::Ref<const output_array> & y, int timestep, int * crash_status);

  __device__ float computeStateCost(
    float * y, int timestep, float * theta_c, int * crash_status) const;

  float computeControlCost(const Eigen::Ref<const control_array> & u, int timestep, int * crash);

  __device__ float computeControlCost(float * u, int timestep, float * theta_c, int * crash) const;

  /** Physical transition costs and kinematic limits; excludes command-change penalties. */
  float computeComfortCost(
    const Eigen::Ref<const control_array> & u, const Eigen::Ref<const output_array> & y,
    int timestep);

  /** Cost components for one host-replayed running step, including gradual static constraints. */
  autoware::mppi_optimizer::FirstOrderDubinsMppiCostBreakdown computeRunningCostBreakdown(
    const Eigen::Ref<const output_array> & y, const Eigen::Ref<const control_array> & u,
    int timestep, int * crash_status) const;

  /** Cost components for the terminal output, before division by the horizon length. */
  autoware::mppi_optimizer::FirstOrderDubinsMppiCostBreakdown computeTerminalCostBreakdown(
    const Eigen::Ref<const output_array> & y) const;

  __device__ float computeComfortCost(float * u, float * y, int timestep) const;

  __host__ __device__ float computeCommandChangeCost(
    const float * u, const float * y, int timestep) const;

  __host__ __device__ FirstOrderDubinsBicycleKinematicCost computeKinematicLimitCost(
    float velocity, float longitudinal_acceleration, float longitudinal_jerk, int timestep) const;

  __device__ __noinline__ float terminalCost(float * y, float * theta_c) const;

  float computeRunningCost(
    const Eigen::Ref<const output_array> & y, const Eigen::Ref<const control_array> & u,
    int timestep, int * crash);

  __device__ float computeRunningCost(
    float * y, float * u, int timestep, float * theta_c, int * crash) const;

private:
  friend struct DistanceMapTextureTestAccess;

  __host__ __device__ float computeInitialSteeringRateCost(
    const float * control, int timestep) const;

  __host__ void dataToDevice();
  __host__ void uploadDataToDevice();
  __host__ void refreshObstacleAxes();
  __host__ bool updateDistanceMapGrid(
    DistanceMapTextureGrid & grid, int width, int height, float resolution);
  __host__ bool updateNearestSegmentMapGrid();
  __host__ void refreshPreferredLaneCenterTexture();
  __host__ void ensurePreferredLaneCenterResources();
  __host__ void ensureDistanceMapResources();
  __host__ void ensureNearestSegmentMapResources();
  __host__ void rebuildStaticDistanceTexture(
    bool update_road_border, bool update_drivable_area, bool update_vegetation);
  __host__ void rebuildObstacleDistanceTexture();
  __host__ void fillObstacleDistanceTexture();
  __host__ void rebuildNearestSegmentTexture();
  __host__ void refreshNearestSegmentTexture(bool geometry_changed);
  __host__ void refreshNearestSegmentTextureNow();
  __host__ void refreshDistanceMapTextures(
    bool obstacle_geometry_changed, bool road_border_geometry_changed,
    bool drivable_area_geometry_changed);
  __host__ void refreshDistanceMapTexturesNow(
    bool obstacle_geometry_changed, bool road_border_geometry_changed,
    bool drivable_area_geometry_changed, bool vegetation_geometry_changed);
  __host__ void distanceMapStateToDevice();
  __host__ void uploadVegetationCollisionPoints();
  __host__ void releaseDistanceMapResources();
  __host__ void ensureObstacleCostmapResources();
  __host__ void ensureStaticCostmapResources();

  bool preferred_lane_center_geometry_dirty_ = false;
  bool preferred_lane_center_texture_enabled_ = true;
  bool data_update_active_ = false;
  bool runtime_data_dirty_ = false;
  bool obstacle_axes_dirty_ = true;
  std::uint64_t obstacle_axes_build_count_ = 0;
  bool distance_map_refresh_pending_ = false;
  bool obstacle_geometry_dirty_ = false;
  bool road_border_geometry_dirty_ = false;
  bool drivable_area_geometry_dirty_ = false;
  bool vegetation_geometry_dirty_ = false;
  std::vector<autoware::mppi_optimizer::VegetationPoint> vegetation_points_;
  mppi::memory::PinnedHostBuffer<float> vegetation_distance_upload_{};
  float * vegetation_distance_device_ = nullptr;
  mppi::memory::PinnedHostBuffer<float2> vegetation_collision_upload_{};
  float2 * vegetation_collision_device_ = nullptr;
  std::size_t vegetation_collision_capacity_ = 0U;
  cudaEvent_t vegetation_collision_upload_done_ = nullptr;
  bool nearest_segment_refresh_pending_ = false;
  bool nearest_segment_geometry_dirty_ = false;

  mppi::memory::PinnedHostBuffer<float> obstacle_costmap_host_{};
  cudaEvent_t obstacle_costmap_done_ = nullptr;
  bool obstacle_costmap_pending_ = false;
  bool obstacle_costmap_empty_ = true;
  int obstacle_costmap_time_step_ = 0;
  DistanceMapTextureGrid obstacle_costmap_grid_{};
  /** The pinned buffer holds slice obstacle_costmap_cached_step_ of that texture build. */
  bool obstacle_costmap_cached_ = false;
  std::uint64_t obstacle_costmap_cached_build_ = 0;
  int obstacle_costmap_cached_step_ = 0;
  std::uint64_t obstacle_costmap_copy_count_ = 0;
  /** Interleaved (road border, drivable area) distances of the static texture build below. */
  mppi::memory::PinnedHostBuffer<float> static_costmap_host_{};
  cudaEvent_t static_costmap_done_ = nullptr;
  bool static_costmap_pending_ = false;
  DistanceMapTextureGrid static_costmap_grid_{};
  bool static_costmap_road_border_valid_ = false;
  bool static_costmap_drivable_area_valid_ = false;
  bool static_costmap_cached_ = false;
  std::uint64_t static_costmap_cached_build_ = 0;
  std::uint64_t static_costmap_copy_count_ = 0;
  std::uint64_t static_texture_build_count_ = 0;
  std::uint64_t obstacle_texture_build_count_ = 0;
  /** obstacle_texture_build_count_ for which the obstacle distance texture was last filled. */
  std::uint64_t obstacle_texture_filled_build_ = 0;
};

template <int NUM_TIMESTEPS>
class FirstOrderDubinsBicycleCost
: public FirstOrderDubinsBicycleCostImpl<FirstOrderDubinsBicycleCost<NUM_TIMESTEPS>, NUM_TIMESTEPS>
{
public:
  FirstOrderDubinsBicycleCost(cudaStream_t stream = 0)
  : FirstOrderDubinsBicycleCostImpl<FirstOrderDubinsBicycleCost<NUM_TIMESTEPS>, NUM_TIMESTEPS>(
      stream)
  {
  }
};

#if __CUDACC__
#include "first_order_dubins_bicycle_cost.cu"
#include "first_order_dubins_distance_map.cu"
#endif

#endif  // MPPI_COST_FUNCTIONS_FIRST_ORDER_DUBINS_BICYCLE_COST_CUH_
