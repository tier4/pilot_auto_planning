/** CUDA texture state for distance fields and nearest path-segment lookup. */
#pragma once

#include <mppi/utils/read_only_load.cuh>

#ifndef MPPI_COST_FUNCTIONS_DUBINS_DISTANCE_MAP_TEXTURE_CUH_
#define MPPI_COST_FUNCTIONS_DUBINS_DISTANCE_MAP_TEXTURE_CUH_

#include <mppi/cost_functions/path_tracking_geometry.cuh>

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

using NearestSegmentIndex = std::uint8_t;

struct alignas(8) DistanceMapTextureGrid
{
  float origin_x = 0.0F;
  float origin_y = 0.0F;
  float resolution = 0.15F;
  int width = 0;
  int height = 0;
  int time_steps = 0;
};

struct DistanceMapTextureTestAccess;

inline constexpr float kDistanceMapEmptyDistance = 1.0E8F;
inline constexpr int kEgoSpineCircleCount = 4;

/**
 * Trivially-copyable texture state embedded in the hybrid host/device cost object.
 * Device code reads the grids, texture handles, and validity flags. CUDA arrays and surfaces are
 * host-owned but remain POD so copying the cost object is safe.
 */
struct alignas(16) DistanceMapTextureState
{
  DistanceMapTextureGrid static_distance_map_grid_{};
  DistanceMapTextureGrid obstacle_distance_map_grid_{};
  DistanceMapTextureGrid nearest_segment_map_grid_{};
  DistanceMapTextureGrid preferred_lane_center_grid_{};
  cudaTextureObject_t preferred_lane_center_texture_ = 0;
  cudaArray_t preferred_lane_center_array_ = nullptr;
  cudaSurfaceObject_t preferred_lane_center_surface_ = 0;
  bool preferred_lane_center_texture_valid_ = false;
  std::uint64_t preferred_lane_center_build_count_ = 0;
  cudaTextureObject_t static_distance_texture_ = 0;
  cudaTextureObject_t obstacle_distance_texture_ = 0;
  cudaTextureObject_t nearest_segment_texture_ = 0;
  bool road_border_texture_valid_ = false;
  bool drivable_area_texture_valid_ = false;
  bool vegetation_texture_valid_ = false;
  bool obstacle_texture_valid_ = false;
  bool obstacle_texture_has_obstacles_ = false;
  bool nearest_segment_texture_valid_ = false;
  bool static_distance_visualization_dirty_ = true;
  /** Obstacle mask broad phase (setObstacleMaskEnabled): per-cell bit masks of obstacles whose soft
   * rectangle, inflated by the ego spine reach, can touch the cell (cells = kObstacleMaskDiv^2
   * obstacle texels). Valid only while the current soft extents and spine reach do not exceed the
   * stored ones. */
  unsigned long long * obstacle_mask_ = nullptr;
  bool obstacle_mask_valid_ = false;
  float obstacle_mask_soft_lon_ = 0.0F;
  float obstacle_mask_soft_lat_ = 0.0F;
  float obstacle_mask_reach_ = 0.0F;
  /** Same cells for the hard ego/obstacle box overlap test: obstacles whose collision box, grown by
   * the ego box's half diagonal, can reach the cell. Valid with obstacle_mask_valid_ while the
   * current ego radius and obstacle collision extras do not exceed the stored ones. */
  unsigned long long * obstacle_hard_mask_ = nullptr;
  float obstacle_hard_mask_ego_radius_ = 0.0F;
  float obstacle_hard_mask_extra_length_ = 0.0F;
  float obstacle_hard_mask_extra_width_ = 0.0F;
  /** Scratch of the mask build, per obstacle and step: |cos|, |sin| of the yaw and the cell index
   * ranges that hold every cell the soft or hard test of the step can hit. The range is empty
   * (lo_x > hi_x) when the cell test skips the step: inactive or a repeat of the previous active
   * pose. */
  struct ObstacleMaskStep
  {
    double abs_cos;
    double abs_sin;
    int lo_x;
    int hi_x;
    int lo_y;
    int hi_y;
  };
  /** Scratch of the mask build, per obstacle: cell index ranges that hold every cell the soft or
   * hard test can hit (empty when lo > hi), or `always` for a non-finite pose or extent. */
  struct ObstacleMaskBounds
  {
    int lo_x;
    int hi_x;
    int lo_y;
    int hi_y;
    int always;
  };
  ObstacleMaskStep * obstacle_mask_steps_ = nullptr;
  ObstacleMaskBounds * obstacle_mask_bounds_ = nullptr;
  static constexpr int kObstacleMaskDiv = 4;
  /** Projection candidate ranges (setProjectionRangeEnabled): for each nearest-segment texel, the
   * contiguous index range that holds every segment that can be nearest to a point of the texel,
   * packed as first | count << 16 (count 0: unknown, search all). Valid with
   * nearest_segment_texture_valid_ for the polyline of nearest_segment_range_points_ points it was
   * built from. */
  unsigned int * nearest_segment_range_ = nullptr;
  int nearest_segment_range_points_ = 0;
  static constexpr int kNearestSegmentRangeMax = 32;
  friend struct DistanceMapTextureTestAccess;

  static constexpr int kStaticDistanceMapWidth = 1024;
  static constexpr int kStaticDistanceMapHeight = 1024;
  static constexpr float kStaticDistanceMapResolution = 0.15F;
  static constexpr int kObstacleDistanceMapWidth = 512;
  static constexpr int kObstacleDistanceMapHeight = 512;
  static constexpr float kObstacleDistanceMapResolution = 0.30F;
  static constexpr int kNearestSegmentMapWidth = 256;
  static constexpr int kNearestSegmentMapHeight = 256;
  static constexpr float kNearestSegmentMapMinimumResolution = 0.15F;
  static constexpr float kNearestSegmentMapPadding = 10.0F;

  cudaArray_t static_distance_array_ = nullptr;
  cudaArray_t obstacle_distance_array_ = nullptr;
  cudaArray_t nearest_segment_array_ = nullptr;
  cudaSurfaceObject_t static_distance_surface_ = 0;
  cudaSurfaceObject_t obstacle_distance_surface_ = 0;
  cudaSurfaceObject_t nearest_segment_surface_ = 0;
};

static_assert(
  std::is_trivially_copyable<DistanceMapTextureState>::value,
  "DistanceMapTextureState is copied into device memory with the cost object");
static_assert(
  std::is_standard_layout<DistanceMapTextureState>::value,
  "DistanceMapTextureState must have the same standard layout in host and device code");
static_assert(
  alignof(DistanceMapTextureState) >= 16, "DistanceMapTextureState must remain 16-byte aligned");

__host__ __device__ inline void computeEgoSpineCircles(
  const float center_x, const float center_y, const float cos_yaw, const float sin_yaw,
  const float half_length, const float half_width, float circle_x[kEgoSpineCircleCount],
  float circle_y[kEgoSpineCircleCount], float & circle_radius)
{
  const float clamped_half_length = fmaxf(half_length, 0.0F);
  const float slice_half_length = clamped_half_length / static_cast<float>(kEgoSpineCircleCount);
  circle_radius = mppi::cost::detail::vectorLength(slice_half_length, fmaxf(half_width, 0.0F));
#pragma unroll
  for (int circle = 0; circle < kEgoSpineCircleCount; ++circle) {
    const float longitudinal_offset =
      -clamped_half_length + static_cast<float>(2 * circle + 1) * slice_half_length;
    circle_x[circle] = center_x + longitudinal_offset * cos_yaw;
    circle_y[circle] = center_y + longitudinal_offset * sin_yaw;
  }
}

/**
 * Broad phase only: a positive result requires exact rectangle collision testing.
 * The circle union encloses the original rectangle. Inflating both rectangle axes by m
 * adds at most sqrt(2)*m clearance. Bilinear sampling of a 1-Lipschitz distance field
 * overestimates distance by at most a cell diagonal (including clamped edge texels).
 * Obstacle samples use texel-center time coordinates, so there is no temporal interpolation.
 * Pass resolution=0 for analytical distances. Include float roundoff at map coordinates.
 */
__host__ __device__ inline bool distanceFieldMayIntersectInflatedRectangle(
  const float distance, const float margin, const float resolution, const float x, const float y)
{
  const float roundoff = 1.0E-3F + 16.0F * FLT_EPSILON * (fabsf(x) + fabsf(y));
  const float threshold = 1.414214F * (fmaxf(margin, 0.0F) + fmaxf(resolution, 0.0F)) + roundoff;
  // A NaN cannot prove separation; let the exact check decide.
  return !(distance > threshold);
}

__device__ inline bool textureCoordinateInBounds(
  const float texture_x, const float texture_y, const DistanceMapTextureGrid & grid)
{
  return texture_x >= 0.0F && texture_x < static_cast<float>(grid.width) && texture_y >= 0.0F &&
         texture_y < static_cast<float>(grid.height);
}

__host__ __device__ inline float signedDistancePointToOrientedBox(
  const float x, const float y, const float cx, const float cy, const float cos_yaw,
  const float sin_yaw, const float half_length, const float half_width)
{
  const float dx = x - cx;
  const float dy = y - cy;
  const float local_x = fabsf(cos_yaw * dx + sin_yaw * dy) - half_length;
  const float local_y = fabsf(-sin_yaw * dx + cos_yaw * dy) - half_width;
  const float outside_x = fmaxf(local_x, 0.0F);
  const float outside_y = fmaxf(local_y, 0.0F);
  const float outside_distance = mppi::cost::detail::vectorLength(outside_x, outside_y);
  const float inside_distance = fminf(fmaxf(local_x, local_y), 0.0F);
  return outside_distance + inside_distance;
}

static __host__ __device__ __noinline__ float distanceEgoSpineToSegments(
  const float circle_x[kEgoSpineCircleCount], const float circle_y[kEgoSpineCircleCount],
  const float circle_radius, const float * segment_x0, const float * segment_y0,
  const float * segment_x1, const float * segment_y1, const int segment_count,
  const bool signed_penetration, int * closest_segment = nullptr)
{
  if (closest_segment != nullptr) *closest_segment = -1;
  if (segment_count <= 0) {
    return kDistanceMapEmptyDistance;
  }

  float minimum = kDistanceMapEmptyDistance;
#pragma unroll
  for (int circle = 0; circle < kEgoSpineCircleCount; ++circle) {
    for (int segment = 0; segment < segment_count; ++segment) {
      const float distance =
        mppi::cost::detail::distancePointToSegment(
          circle_x[circle], circle_y[circle], mppi::memory::loadReadOnly(&segment_x0[segment]),
          mppi::memory::loadReadOnly(&segment_y0[segment]),
          mppi::memory::loadReadOnly(&segment_x1[segment]),
          mppi::memory::loadReadOnly(&segment_y1[segment])) -
        circle_radius;
      if (closest_segment != nullptr && distance < minimum) *closest_segment = segment;
      minimum = fminf(minimum, distance);
    }
  }
  return signed_penetration ? minimum : fmaxf(minimum, 0.0F);
}

#endif  // MPPI_COST_FUNCTIONS_DUBINS_DISTANCE_MAP_TEXTURE_CUH_
