// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
#include <mppi/utils/read_only_load.cuh>

#include <cfloat>
#include <cmath>

/// The vehicle rectangle of checkRectSegmentIntersections, set up once per pose for the SAT test.
struct SatRectangle
{
  float s, c;                // rotation of the ego frame
  float center_x, center_y;  // rectangle centre in the ego frame
  float hx, hy;              // half-extents
};

__host__ __device__ __forceinline__ SatRectangle makeSatRectangle(
  const float ego_yaw, const float front_ext, const float back_ext, const float left_ext,
  const float right_ext, const float margin)
{
  SatRectangle r;
  // 1. Calculate local AABB bounds with margin
  const float max_x = front_ext + margin;
  const float min_x = -back_ext - margin;
  const float max_y = left_ext + margin;
  const float min_y = -right_ext - margin;

  // 2. Pre-calculate center and half-extents for SAT math
  r.center_x = (max_x + min_x) * 0.5f;
  r.center_y = (max_y + min_y) * 0.5f;
  r.hx = (max_x - min_x) * 0.5f;
  r.hy = (max_y - min_y) * 0.5f;

  // 3. Compute rotation once per pose
#ifdef __CUDA_ARCH__
  // Fast hardware intrinsic on GPU
  __sincosf(ego_yaw, &r.s, &r.c);
#else
  r.s = std::sin(ego_yaw);
  r.c = std::cos(ego_yaw);
#endif
  return r;
}

/// SAT test of the rectangle at (ego_x, ego_y) against segment i.
__host__ __device__ __forceinline__ bool satRectangleIntersectsSegment(
  const SatRectangle & r, const float ego_x, const float ego_y, const float * __restrict__ seg_x0,
  const float * __restrict__ seg_y0, const float * __restrict__ seg_x1,
  const float * __restrict__ seg_y1, const int i)
{
  // Shift global coordinates to ego-relative origin
  const float dx0 = mppi::memory::loadReadOnly(&seg_x0[i]) - ego_x;
  const float dy0 = mppi::memory::loadReadOnly(&seg_y0[i]) - ego_y;
  const float dx1 = mppi::memory::loadReadOnly(&seg_x1[i]) - ego_x;
  const float dy1 = mppi::memory::loadReadOnly(&seg_y1[i]) - ego_y;

  // Rotate to align with AABB
  float lx0 = r.c * dx0 + r.s * dy0;
  float ly0 = -r.s * dx0 + r.c * dy0;
  float lx1 = r.c * dx1 + r.s * dy1;
  float ly1 = -r.s * dx1 + r.c * dy1;

  // Shift to exact AABB center
  lx0 -= r.center_x;
  ly0 -= r.center_y;
  lx1 -= r.center_x;
  ly1 -= r.center_y;

  // SAT Axis 1 & 2: AABB vs Segment Bounding Box
  // fminf/fmaxf map to fast single-cycle hardware instructions on GPU
  const float min_sx = fminf(lx0, lx1);
  const float max_sx = fmaxf(lx0, lx1);
  if (min_sx > r.hx || max_sx < -r.hx) return false;

  const float min_sy = fminf(ly0, ly1);
  const float max_sy = fmaxf(ly0, ly1);
  if (min_sy > r.hy || max_sy < -r.hy) return false;

  // SAT Axis 3: Segment Normal
  const float seg_dx = lx1 - lx0;
  const float seg_dy = ly1 - ly0;

  // R is the projection of AABB half-extents onto the line's normal
  const float R = r.hx * fabsf(seg_dy) + r.hy * fabsf(seg_dx);
  // D is the orthogonal distance from the AABB center to the line
  const float D = fabsf(lx0 * ly1 - lx1 * ly0);

  // If it passes all 3 SAT tests, we have an intersection!
  // Preserve the original rejection semantics for unordered intermediates.
  return !(D > R);
}

/// @brief rectangle to segment intersection check
__host__ __device__ __forceinline__ bool checkRectSegmentIntersections(
  const float ego_x, const float ego_y, const float ego_yaw, const float front_ext,
  const float back_ext, const float left_ext, const float right_ext, const float margin,
  const float * __restrict__ seg_x0, const float * __restrict__ seg_y0,
  const float * __restrict__ seg_x1, const float * __restrict__ seg_y1, const int num_segments,
  int * intersecting_segment = nullptr)
{
  if (intersecting_segment != nullptr) *intersecting_segment = -1;
  if (num_segments <= 0) return false;
  const SatRectangle rect =
    makeSatRectangle(ego_yaw, front_ext, back_ext, left_ext, right_ext, margin);

// 4. Iterate over segments
// Unrolling helps the compiler pipeline memory loads and math instructions
#pragma unroll 4
  for (int i = 0; i < num_segments; ++i) {
    if (!satRectangleIntersectsSegment(rect, ego_x, ego_y, seg_x0, seg_y0, seg_x1, seg_y1, i)) {
      continue;
    }
    if (intersecting_segment != nullptr) *intersecting_segment = i;
    return true;
  }
  return false;
}

/** Axis-aligned bounds of a group of consecutive road-border segments (exact broad phase). */
struct SegmentGroupBounds
{
  float min_x;
  float min_y;
  float max_x;
  float max_y;
};
inline constexpr int kSegmentGroupSize = 8;

#ifdef __CUDACC__
/** Compatibility entry point. Use exhaustive SAT until a floating-point bound covering
 * the narrow phase (including intrinsic rotation and nonfinite geometry) is certified.
 */
__device__ __forceinline__ bool checkRectSegmentIntersectionsGrouped(
  const float ego_x, const float ego_y, const float ego_yaw, const float front_ext,
  const float back_ext, const float left_ext, const float right_ext, const float margin,
  const float * __restrict__ seg_x0, const float * __restrict__ seg_y0,
  const float * __restrict__ seg_x1, const float * __restrict__ seg_y1, const int num_segments,
  const SegmentGroupBounds * __restrict__ groups, int * intersecting_segment = nullptr)
{
  (void)groups;
  return checkRectSegmentIntersections(
    ego_x, ego_y, ego_yaw, front_ext, back_ext, left_ext, right_ext, margin, seg_x0, seg_y0, seg_x1,
    seg_y1, num_segments, intersecting_segment);
}

#endif  // __CUDACC__
