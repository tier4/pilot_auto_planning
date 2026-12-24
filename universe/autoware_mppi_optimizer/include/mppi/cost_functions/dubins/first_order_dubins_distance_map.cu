#include <mppi/cost_functions/dubins/distance_map_texture.cuh>
#include <mppi/cost_functions/dubins/first_order_dubins_bicycle_cost.cuh>
#include <mppi/utils/nvtx.cuh>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
using mppi::cost::detail::distancePointToSegment;

void squaredDistanceTransform1d(
  const float * input, const int input_stride, float * output, const int output_stride,
  const int count, std::vector<int> & sites, std::vector<double> & boundaries)
{
  int last = 0;
  sites[0] = 0;
  boundaries[0] = -std::numeric_limits<double>::infinity();
  boundaries[1] = std::numeric_limits<double>::infinity();
  for (int index = 1; index < count; ++index) {
    double crossing;
    do {
      const int previous = sites[last];
      crossing = (static_cast<double>(input[index * input_stride]) + index * index -
                  static_cast<double>(input[previous * input_stride]) - previous * previous) /
                 (2.0 * (index - previous));
      if (crossing > boundaries[last]) break;
      --last;
    } while (last >= 0);
    if (last < 0) {
      last = 0;
      sites[0] = index;
      boundaries[0] = -std::numeric_limits<double>::infinity();
      boundaries[1] = std::numeric_limits<double>::infinity();
    } else {
      ++last;
      sites[last] = index;
      boundaries[last] = crossing;
      boundaries[last + 1] = std::numeric_limits<double>::infinity();
    }
  }
  int site = 0;
  for (int index = 0; index < count; ++index) {
    while (boundaries[site + 1] < index) ++site;
    const int delta = index - sites[site];
    output[index * output_stride] = delta * delta + input[sites[site] * input_stride];
  }
}

std::vector<float> makeVegetationDistanceField(
  const std::vector<autoware::mppi_optimizer::VegetationPoint> & points,
  const DistanceMapTextureGrid & grid)
{
  constexpr float infinity = 1.0E12F;
  const int width = grid.width;
  const int height = grid.height;
  std::vector<float> values(static_cast<std::size_t>(width) * height, infinity);
  for (const auto & point : points) {
    // Clamping exterior points to the edge can only reduce their apparent clearance.
    const int x = std::clamp(
      static_cast<int>(std::floor((point.x - grid.origin_x) / grid.resolution)), 0, width - 1);
    const int y = std::clamp(
      static_cast<int>(std::floor((point.y - grid.origin_y) / grid.resolution)), 0, height - 1);
    values[static_cast<std::size_t>(y) * width + x] = 0.0F;
  }
  std::vector<float> intermediate(values.size());
  std::vector<int> sites(static_cast<std::size_t>(std::max(width, height)));
  std::vector<double> boundaries(sites.size() + 1U);
  for (int y = 0; y < height; ++y) {
    squaredDistanceTransform1d(
      values.data() + static_cast<std::size_t>(y) * width, 1,
      intermediate.data() + static_cast<std::size_t>(y) * width, 1, width, sites, boundaries);
  }
  for (int x = 0; x < width; ++x) {
    squaredDistanceTransform1d(
      intermediate.data() + x, width, values.data() + x, width, height, sites, boundaries);
  }
  for (auto & value : values) value = std::sqrt(value) * grid.resolution;
  return values;
}

__global__ void writeVegetationDistanceMapKernel(
  const float * distances, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid)
{
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= grid.width || y >= grid.height) return;
  auto channels = surf2Dread<float4>(output, x * static_cast<int>(sizeof(float4)), y);
  channels.z = distances[static_cast<std::size_t>(y) * grid.width + x];
  surf2Dwrite(channels, output, x * static_cast<int>(sizeof(float4)), y);
}

template <class COST_T>
__global__ void generatePreferredLaneCenterDistanceMapKernel(
  const COST_T * cost, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid)
{
  __shared__ float4 segments[COST_T::kMaxPreferredLaneCenterSegments];
  const auto & data = cost->runtimeData();
  const int count = data.num_preferred_lane_center_segments_;
  const int local = threadIdx.y * blockDim.x + threadIdx.x;
  for (int i = local; i < count; i += blockDim.x * blockDim.y) {
    segments[i] = make_float4(
      data.preferred_lane_center_x0_[i], data.preferred_lane_center_y0_[i],
      data.preferred_lane_center_x1_[i], data.preferred_lane_center_y1_[i]);
  }
  __syncthreads();
  const int gx = blockIdx.x * blockDim.x + threadIdx.x;
  const int gy = blockIdx.y * blockDim.y + threadIdx.y;
  if (gx >= grid.width || gy >= grid.height) return;
  const float x = grid.origin_x + (gx + 0.5F) * grid.resolution;
  const float y = grid.origin_y + (gy + 0.5F) * grid.resolution;
  float distance = kDistanceMapEmptyDistance;
  for (int i = 0; i < count; ++i) {
    const float4 s = segments[i];
    distance = fminf(distance, distancePointToSegment(x, y, s.x, s.y, s.z, s.w));
  }
  surf2Dwrite(distance, output, gx * static_cast<int>(sizeof(float)), gy);
}

template <class COST_T>
__global__ void generateNearestSegmentMapKernel(
  const COST_T * cost, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid,
  unsigned int * range_output)
{
  static_assert(
    COST_T::kMaxLateralCorridorPoints <= 256,
    "The uint8 nearest-segment texture cannot represent every corridor segment");
  constexpr int kMaxSegments =
    std::max(COST_T::kMaxLateralCorridorPoints, COST_T::kNumTimesteps) - 1;
  __shared__ float4 segments[kMaxSegments];
  __shared__ float inverse_length_squared[kMaxSegments];
  const auto & data = cost->runtimeData();
  const int corridor_points = mppi::memory::loadReadOnly(&data.num_lateral_corridor_points_);
  const bool use_corridor = corridor_points >= 2;
  const int path_points = use_corridor ? corridor_points : COST_T::kNumTimesteps;
  const int segment_count = path_points - 1;
  const int local_thread = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int local_thread_count = static_cast<int>(blockDim.x * blockDim.y);
  bool path_nonfinite = false;
  for (int segment = local_thread; segment < segment_count; segment += local_thread_count) {
    const float x0 = mppi::memory::loadReadOnly(
      use_corridor ? &data.lateral_corridor_x_[segment] : &data.ref_x_[segment]);
    const float y0 = mppi::memory::loadReadOnly(
      use_corridor ? &data.lateral_corridor_y_[segment] : &data.ref_y_[segment]);
    const float x1 = mppi::memory::loadReadOnly(
      use_corridor ? &data.lateral_corridor_x_[segment + 1] : &data.ref_x_[segment + 1]);
    const float y1 = mppi::memory::loadReadOnly(
      use_corridor ? &data.lateral_corridor_y_[segment + 1] : &data.ref_y_[segment + 1]);
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float length_squared = dx * dx + dy * dy;
    segments[segment] = make_float4(x0, y0, dx, dy);
    inverse_length_squared[segment] = length_squared > 1.0E-8F ? 1.0F / length_squared : 0.0F;
    path_nonfinite =
      path_nonfinite || !isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1);
  }
  // A non-finite path makes the full search order-dependent; leave the ranges unknown then.
  if (__syncthreads_or(path_nonfinite)) range_output = nullptr;

  for (int gy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); gy < grid.height;
       gy += static_cast<int>(blockDim.y * gridDim.y)) {
    for (int gx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); gx < grid.width;
         gx += static_cast<int>(blockDim.x * gridDim.x)) {
      const float world_x = grid.origin_x + (static_cast<float>(gx) + 0.5F) * grid.resolution;
      const float world_y = grid.origin_y + (static_cast<float>(gy) + 0.5F) * grid.resolution;
      float best_distance_squared = FLT_MAX;
      NearestSegmentIndex best_segment = 0;
      for (int segment = 0; segment < segment_count; ++segment) {
        const float4 line = segments[segment];
        const float t = fmaxf(
          0.0F, fminf(
                  1.0F, ((world_x - line.x) * line.z + (world_y - line.y) * line.w) *
                          inverse_length_squared[segment]));
        const float error_x = world_x - (line.x + t * line.z);
        const float error_y = world_y - (line.y + t * line.w);
        const float distance_squared = error_x * error_x + error_y * error_y;
        if (distance_squared < best_distance_squared) {
          best_distance_squared = distance_squared;
          best_segment = static_cast<NearestSegmentIndex>(segment);
        }
      }
      surf2Dwrite(best_segment, output, gx * static_cast<int>(sizeof(NearestSegmentIndex)), gy);
      if (range_output != nullptr) {
        // Every point p of the texel is within h of its center c, so the nearest distance at p is
        // at most d(c, nearest) + h, and a segment can only be nearest at p if d(c, segment) <=
        // d(c, nearest) + 2h. The margin covers the float error of these center distances and of
        // the querying distances (a few ulps of the coordinates), and the rounding of the texel
        // index computed from p. Candidates outside [first, last] are never the computed argmin,
        // nor tie it, so scanning [first, last] in index order reproduces the full search.
        const float h = 0.70711F * grid.resolution * 1.01F;
        const float magnitude =
          fmaxf(fabsf(grid.origin_x), fabsf(grid.origin_x + grid.width * grid.resolution)) +
          fmaxf(fabsf(grid.origin_y), fabsf(grid.origin_y + grid.height * grid.resolution));
        const float margin = 1.0E-3F + 1.0E-2F * grid.resolution + 64.0F * FLT_EPSILON * magnitude;
        const float threshold = sqrtf(best_distance_squared) + 2.0F * h + margin;
        int first = segment_count;
        int last = -1;
        for (int segment = 0; segment < segment_count; ++segment) {
          const float4 line = segments[segment];
          const float t = fmaxf(
            0.0F, fminf(
                    1.0F, ((world_x - line.x) * line.z + (world_y - line.y) * line.w) *
                            inverse_length_squared[segment]));
          const float error_x = world_x - (line.x + t * line.z);
          const float error_y = world_y - (line.y + t * line.w);
          // NaN distances count as candidates.
          if (!(sqrtf(error_x * error_x + error_y * error_y) > threshold)) {
            first = min(first, segment);
            last = segment;
          }
        }
        const int count = last - first + 1;
        const bool usable = isfinite(threshold) && last >= 0 &&
                            count <= DistanceMapTextureState::kNearestSegmentRangeMax;
        range_output[gy * grid.width + gx] =
          usable ? static_cast<unsigned int>(first) | (static_cast<unsigned int>(count) << 16) : 0U;
      }
    }
  }
}

template <class COST_T>
__global__ void generateStaticDistanceMapKernel(
  const COST_T * cost, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid,
  const bool update_road_border, const bool update_drivable_area)
{
  constexpr int kMaxRoadSegments = COST_T::kMaxRoadBorderSegments;
  constexpr int kMaxDrivableSegments = COST_T::kMaxDrivableAreaSegments;
  __shared__ float road_x0[kMaxRoadSegments];
  __shared__ float road_y0[kMaxRoadSegments];
  __shared__ float road_x1[kMaxRoadSegments];
  __shared__ float road_y1[kMaxRoadSegments];
  __shared__ float drivable_x0[kMaxDrivableSegments];
  __shared__ float drivable_y0[kMaxDrivableSegments];
  __shared__ float drivable_x1[kMaxDrivableSegments];
  __shared__ float drivable_y1[kMaxDrivableSegments];
  const int local_thread = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int local_thread_count = static_cast<int>(blockDim.x * blockDim.y);
  const auto & data = cost->runtimeData();
  const int road_segment_count = mppi::memory::loadReadOnly(&data.num_road_border_segments_);
  const int drivable_segment_count = mppi::memory::loadReadOnly(&data.num_drivable_area_segments_);
  if (update_road_border) {
    for (int segment = local_thread; segment < road_segment_count; segment += local_thread_count) {
      road_x0[segment] = mppi::memory::loadReadOnly(&data.road_border_x0_[segment]);
      road_y0[segment] = mppi::memory::loadReadOnly(&data.road_border_y0_[segment]);
      road_x1[segment] = mppi::memory::loadReadOnly(&data.road_border_x1_[segment]);
      road_y1[segment] = mppi::memory::loadReadOnly(&data.road_border_y1_[segment]);
    }
  }
  if (update_drivable_area) {
    for (int segment = local_thread; segment < drivable_segment_count;
         segment += local_thread_count) {
      drivable_x0[segment] = mppi::memory::loadReadOnly(&data.drivable_area_x0_[segment]);
      drivable_y0[segment] = mppi::memory::loadReadOnly(&data.drivable_area_y0_[segment]);
      drivable_x1[segment] = mppi::memory::loadReadOnly(&data.drivable_area_x1_[segment]);
      drivable_y1[segment] = mppi::memory::loadReadOnly(&data.drivable_area_y1_[segment]);
    }
  }
  __syncthreads();

  for (int gy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); gy < grid.height;
       gy += static_cast<int>(blockDim.y * gridDim.y)) {
    for (int gx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); gx < grid.width;
         gx += static_cast<int>(blockDim.x * gridDim.x)) {
      const float world_x = grid.origin_x + (static_cast<float>(gx) + 0.5F) * grid.resolution;
      const float world_y = grid.origin_y + (static_cast<float>(gy) + 0.5F) * grid.resolution;
      float4 distances = make_float4(
        kDistanceMapEmptyDistance, kDistanceMapEmptyDistance, kDistanceMapEmptyDistance, 0.0F);
      if (!update_road_border || !update_drivable_area) {
        distances = surf2Dread<float4>(output, gx * static_cast<int>(sizeof(float4)), gy);
      }

      if (update_road_border) {
        float minimum = kDistanceMapEmptyDistance;
        for (int segment = 0; segment < road_segment_count; ++segment) {
          minimum = fminf(
            minimum, distancePointToSegment(
                       world_x, world_y, road_x0[segment], road_y0[segment], road_x1[segment],
                       road_y1[segment]));
        }
        distances.x = minimum;
      }

      if (update_drivable_area) {
        float minimum = kDistanceMapEmptyDistance;
        for (int segment = 0; segment < drivable_segment_count; ++segment) {
          minimum = fminf(
            minimum, distancePointToSegment(
                       world_x, world_y, drivable_x0[segment], drivable_y0[segment],
                       drivable_x1[segment], drivable_y1[segment]));
        }
        distances.y = minimum;
      }

      surf2Dwrite(distances, output, gx * static_cast<int>(sizeof(float4)), gy);
    }
  }
}

/** Obstacle mask broad phase (setObstacleMaskEnabled), first pass: one block per obstacle. For
 * each step that buildObstacleMaskKernel tests (active and not a repeat of the previous active
 * pose; == is transitive for non-NaN values, so this is the same as comparing with the last tested
 * pose), |cos| and |sin| of the yaw and the cell index ranges that contain every cell the step's
 * soft or hard test can hit: the per-cell tolerance is bounded by its grid maximum and 1 mm covers
 * the rounding. The obstacle's ranges are the union over its steps. Any non-finite pose or extent
 * marks the obstacle `always`, as the cell test would include it in every cell. */
template <class COST_T>
__global__ void prepareObstacleMaskKernel(
  const COST_T * cost, DistanceMapTextureState::ObstacleMaskStep * steps,
  DistanceMapTextureState::ObstacleMaskBounds * bounds, const DistanceMapTextureGrid grid,
  const float soft_lon, const float soft_lat, const float reach, const float hard_extra_lon,
  const float hard_extra_lat, const float hard_reach)
{
  constexpr int kDiv = DistanceMapTextureState::kObstacleMaskDiv;
  constexpr int kSteps = COST_T::kNumTimesteps;
  __shared__ int lo_x, hi_x, lo_y, hi_y, always;
  const int i = static_cast<int>(blockIdx.x);
  const auto & data = cost->runtimeData();
  const int cells_x = grid.width / kDiv;
  const int cells_y = grid.height / kDiv;
  const double cell = static_cast<double>(grid.resolution) * kDiv;
  const double origin_x = grid.origin_x;
  const double origin_y = grid.origin_y;
  const double max_x = fmax(fabs(origin_x), fabs(origin_x + cells_x * cell));
  const double max_y = fmax(fabs(origin_y), fabs(origin_y + cells_y * cell));
  const double tol_max = 1.0e-2 + 1.0e-5 * (max_x + max_y + cell);
  if (threadIdx.x == 0) {
    lo_x = cells_x;
    hi_x = -1;
    lo_y = cells_y;
    hi_y = -1;
    always = 0;
  }
  __syncthreads();
  const double sx = static_cast<double>(data.obs_half_length_[i]) + soft_lon;
  const double sy = static_cast<double>(data.obs_half_width_[i]) + soft_lat;
  const double hx = static_cast<double>(data.obs_half_length_[i]) + hard_extra_lon;
  const double hy = static_cast<double>(data.obs_half_width_[i]) + hard_extra_lat;
  const bool extents_finite = isfinite(sx) && isfinite(sy) && isfinite(hx) && isfinite(hy);
  const auto to_cell = [](const double v, const int cells) {
    return static_cast<int>(fmin(fmax(v, -1.0), static_cast<double>(cells)));
  };
  for (int t = static_cast<int>(threadIdx.x); t < kSteps; t += static_cast<int>(blockDim.x)) {
    auto & step = steps[i * kSteps + t];
    step = {0.0, 0.0, 0, -1, 0, -1};
    if (!data.obstacleActiveAtStep(i, t)) continue;
    const float ox = data.obs_x_[i][t];
    const float oy = data.obs_y_[i][t];
    const float yaw = data.obs_yaw_[i][t];
    int previous = t - 1;
    while (previous >= 0 && !data.obstacleActiveAtStep(i, previous)) --previous;
    if (
      previous >= 0 && ox == data.obs_x_[i][previous] && oy == data.obs_y_[i][previous] &&
      yaw == data.obs_yaw_[i][previous]) {
      continue;
    }
    if (!isfinite(ox) || !isfinite(oy) || !isfinite(yaw) || !extents_finite) {
      atomicExch(&always, 1);
      continue;
    }
    const double c = fabs(cos(static_cast<double>(yaw)));
    const double s = fabs(sin(static_cast<double>(yaw)));
    const double relative = 1.0e-5 * (fabs(ox) + fabs(oy)) + 2.0 * tol_max + 1.0e-3;
    const double extent_x = fmax(c * sx + s * sy + reach, c * hx + s * hy + hard_reach) + relative;
    const double extent_y = fmax(s * sx + c * sy + reach, s * hx + c * hy + hard_reach) + relative;
    step.abs_cos = c;
    step.abs_sin = s;
    step.lo_x = to_cell(floor((ox - extent_x - cell - origin_x) / cell), cells_x);
    step.hi_x = to_cell(ceil((ox + extent_x - origin_x) / cell), cells_x);
    step.lo_y = to_cell(floor((oy - extent_y - cell - origin_y) / cell), cells_y);
    step.hi_y = to_cell(ceil((oy + extent_y - origin_y) / cell), cells_y);
    atomicMin(&lo_x, step.lo_x);
    atomicMax(&hi_x, step.hi_x);
    atomicMin(&lo_y, step.lo_y);
    atomicMax(&hi_y, step.hi_y);
  }
  __syncthreads();
  if (threadIdx.x == 0) bounds[i] = {lo_x, hi_x, lo_y, hi_y, always};
}

/** Obstacle mask broad phase (setObstacleMaskEnabled): one thread per mask cell. Obstacle i is in
 * the cell's mask when the world AABB of its soft rectangle at any active step, grown by `reach`
 * and a 1 cm + relative tolerance, overlaps the cell. Non-finite poses or extents are always
 * included. Obstacles and steps whose prepared cell ranges exclude the cell are skipped; the other
 * steps are tested as before. */
template <class COST_T>
__global__ void buildObstacleMaskKernel(
  const COST_T * cost, unsigned long long * masks, const DistanceMapTextureGrid grid,
  const float soft_lon, const float soft_lat, const float reach, unsigned long long * hard_masks,
  const float hard_extra_lon, const float hard_extra_lat, const float hard_reach,
  const DistanceMapTextureState::ObstacleMaskStep * steps,
  const DistanceMapTextureState::ObstacleMaskBounds * bounds)
{
  static_assert(COST_T::kMaxObstacles <= 64, "A 64-bit mask must cover every obstacle");
  constexpr int kDiv = DistanceMapTextureState::kObstacleMaskDiv;
  constexpr int kSteps = COST_T::kNumTimesteps;
  const int cells_x = grid.width / kDiv;
  const int cells_y = grid.height / kDiv;
  const int cx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int cy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (cx >= cells_x || cy >= cells_y) return;
  const auto & data = cost->runtimeData();
  const double cell = static_cast<double>(grid.resolution) * kDiv;
  const double x0 = grid.origin_x + cx * cell;
  const double y0 = grid.origin_y + cy * cell;
  const double tol = 1.0e-2 + 1.0e-5 * (fabs(x0) + fabs(y0) + cell);
  const int n = data.num_obstacles_ < 64 ? data.num_obstacles_ : 64;
  unsigned long long mask = 0ULL;
  unsigned long long hard_mask = 0ULL;
  for (int i = 0; i < n; ++i) {
    const auto b = bounds[i];
    if (b.always) {
      mask |= 1ULL << i;
      hard_mask |= 1ULL << i;
      continue;
    }
    if (cx < b.lo_x || cx > b.hi_x || cy < b.lo_y || cy > b.hi_y) continue;
    const double sx = static_cast<double>(data.obs_half_length_[i]) + soft_lon;
    const double sy = static_cast<double>(data.obs_half_width_[i]) + soft_lat;
    const double hx = static_cast<double>(data.obs_half_length_[i]) + hard_extra_lon;
    const double hy = static_cast<double>(data.obs_half_width_[i]) + hard_extra_lat;
    bool hit = false;
    bool hard_hit = false;
    for (int t = 0; t < kSteps && !(hit && hard_hit); ++t) {
      const auto & step = steps[i * kSteps + t];
      if (cx < step.lo_x || cx > step.hi_x || cy < step.lo_y || cy > step.hi_y) continue;
      const float ox = data.obs_x_[i][t];
      const float oy = data.obs_y_[i][t];
      const double c = step.abs_cos;
      const double s = step.abs_sin;
      const double ex = c * sx + s * sy + reach + tol + 1.0e-5 * (fabs(ox) + fabs(oy));
      const double ey = s * sx + c * sy + reach + tol + 1.0e-5 * (fabs(ox) + fabs(oy));
      hit = hit || (ox + ex >= x0 - tol && ox - ex <= x0 + cell + tol && oy + ey >= y0 - tol &&
                    oy - ey <= y0 + cell + tol);
      const double hex = c * hx + s * hy + hard_reach + tol + 1.0e-5 * (fabs(ox) + fabs(oy));
      const double hey = s * hx + c * hy + hard_reach + tol + 1.0e-5 * (fabs(ox) + fabs(oy));
      hard_hit = hard_hit || (ox + hex >= x0 - tol && ox - hex <= x0 + cell + tol &&
                              oy + hey >= y0 - tol && oy - hey <= y0 + cell + tol);
    }
    if (hit) mask |= 1ULL << i;
    if (hard_hit) hard_mask |= 1ULL << i;
  }
  masks[cy * cells_x + cx] = mask;
  hard_masks[cy * cells_x + cx] = hard_mask;
}

/** Shared-memory copies of the obstacles that one obstacle distance map step reads. */
template <int N>
struct ObstacleSlots
{
  float x[N];
  float y[N];
  float cos[N];
  float sin[N];
  float half_length[N];
  float half_width[N];
  bool active[N];

  /** Slot `slot` := obstacle `obstacle` at `timestep`, if it is active there. */
  template <class DATA_T>
  __device__ void load(const DATA_T & data, const int slot, const int obstacle, const int timestep)
  {
    active[slot] = data.obstacleActiveAtStep(obstacle, timestep);
    if (!active[slot]) return;
    x[slot] = mppi::memory::loadReadOnly(&data.obs_x_[obstacle][timestep]);
    y[slot] = mppi::memory::loadReadOnly(&data.obs_y_[obstacle][timestep]);
    __sincosf(
      mppi::memory::loadReadOnly(&data.obs_yaw_[obstacle][timestep]), &sin[slot], &cos[slot]);
    half_length[slot] = mppi::memory::loadReadOnly(&data.obs_half_length_[obstacle]);
    half_width[slot] = mppi::memory::loadReadOnly(&data.obs_half_width_[obstacle]);
  }

  /** fminf of `minimum` and the distances to the active obstacles of slots [0, count), in order. */
  __device__ float minimumDistance(
    float minimum, const float world_x, const float world_y, const int count) const
  {
    for (int slot = 0; slot < count; ++slot) {
      if (!active[slot]) continue;
      minimum = fminf(
        minimum, signedDistancePointToOrientedBox(
                   world_x, world_y, x[slot], y[slot], cos[slot], sin[slot], half_length[slot],
                   half_width[slot]));
    }
    return minimum;
  }
};

template <class COST_T>
__global__ void generateObstacleDistanceMapKernel(
  const COST_T * cost, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid)
{
  __shared__ ObstacleSlots<COST_T::kMaxObstacles> obstacles;
  const int local_thread = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int local_thread_count = static_cast<int>(blockDim.x * blockDim.y);
  const auto & data = cost->runtimeData();
  const int obstacle_count = mppi::memory::loadReadOnly(&data.num_obstacles_);
  for (int timestep = static_cast<int>(blockIdx.z * blockDim.z + threadIdx.z);
       timestep < grid.time_steps; timestep += static_cast<int>(blockDim.z * gridDim.z)) {
    for (int obstacle = local_thread; obstacle < obstacle_count; obstacle += local_thread_count) {
      obstacles.load(data, obstacle, obstacle, timestep);
    }
    __syncthreads();
    for (int gy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y); gy < grid.height;
         gy += static_cast<int>(blockDim.y * gridDim.y)) {
      for (int gx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); gx < grid.width;
           gx += static_cast<int>(blockDim.x * gridDim.x)) {
        const float world_x = grid.origin_x + (static_cast<float>(gx) + 0.5F) * grid.resolution;
        const float world_y = grid.origin_y + (static_cast<float>(gy) + 0.5F) * grid.resolution;
        const float minimum =
          obstacles.minimumDistance(kDistanceMapEmptyDistance, world_x, world_y, obstacle_count);
        surf3Dwrite(minimum, output, gx * static_cast<int>(sizeof(float)), gy, timestep);
      }
    }
    __syncthreads();
  }
}

// Split obstacle maps (setSplitObstacleMapEnabled). Same texels as
// generateObstacleDistanceMapKernel: each texel is the minimum over the obstacles active at its
// step. Obstacles whose pose is bitwise identical at every step and that are active at every step
// (invariant_mask, decided on the host) give the same distances in every slice, so their minimum is
// computed once per texel and the per-step loop only adds the others. fminf is order-independent
// (NaN operands are dropped in either order), so only the sign of an exact zero could differ.
template <class COST_T>
__global__ void generateObstacleDistanceMapSplitKernel(
  const COST_T * cost, const cudaSurfaceObject_t output, const DistanceMapTextureGrid grid,
  const unsigned long long invariant_mask)
{
  constexpr int kMaxObstacles = COST_T::kMaxObstacles;
  static_assert(kMaxObstacles <= 64, "invariant_mask holds one bit per obstacle");
  __shared__ ObstacleSlots<kMaxObstacles> invariant;
  __shared__ ObstacleSlots<kMaxObstacles> varying;
  __shared__ int varying_index[kMaxObstacles];
  __shared__ int varying_count;
  const int local_thread = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int local_thread_count = static_cast<int>(blockDim.x * blockDim.y);
  const auto & data = cost->runtimeData();
  const int obstacle_count = mppi::memory::loadReadOnly(&data.num_obstacles_);
  const int gx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int gy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  const bool in_grid = gx < grid.width && gy < grid.height;
  const float world_x = grid.origin_x + (static_cast<float>(gx) + 0.5F) * grid.resolution;
  const float world_y = grid.origin_y + (static_cast<float>(gy) + 0.5F) * grid.resolution;
  const auto is_invariant = [&](int obstacle) {
    return ((invariant_mask >> obstacle) & 1ULL) != 0ULL;
  };

  // Pass 1: the time-invariant obstacles, read at step 0 (bitwise the same at every step). The
  // others are compacted into varying_index once.
  for (int obstacle = local_thread; obstacle < obstacle_count; obstacle += local_thread_count) {
    if (is_invariant(obstacle)) {
      invariant.load(data, obstacle, obstacle, 0);
    } else {
      invariant.active[obstacle] = false;
    }
  }
  if (local_thread == 0) {
    int count = 0;
    for (int obstacle = 0; obstacle < obstacle_count; ++obstacle) {
      if (!is_invariant(obstacle)) varying_index[count++] = obstacle;
    }
    varying_count = count;
  }
  __syncthreads();
  const float invariant_minimum =
    in_grid ? invariant.minimumDistance(kDistanceMapEmptyDistance, world_x, world_y, obstacle_count)
            : 0.0F;
  const int varying_obstacles = varying_count;

  // Pass 2: per step, the varying obstacles active at that step, in index order; a step without
  // any only writes the invariant minimum.
  for (int timestep = 0; timestep < grid.time_steps; ++timestep) {
    if (varying_obstacles > 0) {
      for (int k = local_thread; k < varying_obstacles; k += local_thread_count) {
        varying.load(data, k, varying_index[k], timestep);
      }
      __syncthreads();
    }
    if (in_grid) {
      const float minimum =
        varying.minimumDistance(invariant_minimum, world_x, world_y, varying_obstacles);
      surf3Dwrite(minimum, output, gx * static_cast<int>(sizeof(float)), gy, timestep);
    }
    if (varying_obstacles > 0) __syncthreads();
  }
}
}  // namespace

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  updateDistanceMapGrid(
    DistanceMapTextureGrid & grid, const int width, const int height, const float resolution)
{
  float minimum_x = this->runtimeData().ref_x_[0];
  float maximum_x = this->runtimeData().ref_x_[0];
  float minimum_y = this->runtimeData().ref_y_[0];
  float maximum_y = this->runtimeData().ref_y_[0];
  for (int timestep = 1; timestep < NUM_TIMESTEPS; ++timestep) {
    minimum_x = std::min(minimum_x, this->runtimeData().ref_x_[timestep]);
    maximum_x = std::max(maximum_x, this->runtimeData().ref_x_[timestep]);
    minimum_y = std::min(minimum_y, this->runtimeData().ref_y_[timestep]);
    maximum_y = std::max(maximum_y, this->runtimeData().ref_y_[timestep]);
  }

  const float center_x = 0.5F * (minimum_x + maximum_x);
  const float center_y = 0.5F * (minimum_y + maximum_y);
  const float snapped_center_x = std::floor(center_x / resolution + 0.5F) * resolution;
  const float snapped_center_y = std::floor(center_y / resolution + 0.5F) * resolution;
  const float next_origin_x = snapped_center_x - 0.5F * static_cast<float>(width) * resolution;
  const float next_origin_y = snapped_center_y - 0.5F * static_cast<float>(height) * resolution;

  const bool changed = grid.width != width || grid.height != height ||
                       grid.time_steps != NUM_TIMESTEPS || grid.origin_x != next_origin_x ||
                       grid.origin_y != next_origin_y || grid.resolution != resolution;
  grid.origin_x = next_origin_x;
  grid.origin_y = next_origin_y;
  grid.resolution = resolution;
  grid.width = width;
  grid.height = height;
  grid.time_steps = NUM_TIMESTEPS;
  return changed;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::updateNearestSegmentMapGrid()
{
  const bool use_corridor = runtimeData().num_lateral_corridor_points_ >= 2;
  const float * path_x = use_corridor ? runtimeData().lateral_corridor_x_ : runtimeData().ref_x_;
  const float * path_y = use_corridor ? runtimeData().lateral_corridor_y_ : runtimeData().ref_y_;
  const int path_points = use_corridor ? runtimeData().num_lateral_corridor_points_ : NUM_TIMESTEPS;
  auto & grid = this->texture_state_.nearest_segment_map_grid_;
  if (path_points < 2) {
    grid.width = 0;
    grid.height = 0;
    return false;
  }

  float minimum_x = path_x[0];
  float maximum_x = path_x[0];
  float minimum_y = path_y[0];
  float maximum_y = path_y[0];
  for (int point = 1; point < path_points; ++point) {
    minimum_x = std::min(minimum_x, path_x[point]);
    maximum_x = std::max(maximum_x, path_x[point]);
    minimum_y = std::min(minimum_y, path_y[point]);
    maximum_y = std::max(maximum_y, path_y[point]);
  }

  const float required_width =
    maximum_x - minimum_x + 2.0F * this->texture_state_.kNearestSegmentMapPadding;
  const float required_height =
    maximum_y - minimum_y + 2.0F * this->texture_state_.kNearestSegmentMapPadding;
  const float resolution = std::max(
    this->texture_state_.kNearestSegmentMapMinimumResolution,
    std::max(
      required_width / static_cast<float>(this->texture_state_.kNearestSegmentMapWidth),
      required_height / static_cast<float>(this->texture_state_.kNearestSegmentMapHeight)));
  const float center_x = 0.5F * (minimum_x + maximum_x);
  const float center_y = 0.5F * (minimum_y + maximum_y);
  const float snapped_center_x = std::floor(center_x / resolution + 0.5F) * resolution;
  const float snapped_center_y = std::floor(center_y / resolution + 0.5F) * resolution;
  const float origin_x =
    snapped_center_x -
    0.5F * static_cast<float>(this->texture_state_.kNearestSegmentMapWidth) * resolution;
  const float origin_y =
    snapped_center_y -
    0.5F * static_cast<float>(this->texture_state_.kNearestSegmentMapHeight) * resolution;

  const bool changed = grid.width != this->texture_state_.kNearestSegmentMapWidth ||
                       grid.height != this->texture_state_.kNearestSegmentMapHeight ||
                       grid.time_steps != 1 || grid.origin_x != origin_x ||
                       grid.origin_y != origin_y || grid.resolution != resolution;
  grid.origin_x = origin_x;
  grid.origin_y = origin_y;
  grid.resolution = resolution;
  grid.width = this->texture_state_.kNearestSegmentMapWidth;
  grid.height = this->texture_state_.kNearestSegmentMapHeight;
  grid.time_steps = 1;
  return changed;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::ensureNearestSegmentMapResources()
{
  if (this->texture_state_.nearest_segment_array_ != nullptr) {
    return;
  }

  if (this->texture_state_.nearest_segment_range_ == nullptr) {
    HANDLE_ERROR(cudaMalloc(
      &this->texture_state_.nearest_segment_range_,
      sizeof(unsigned int) * this->texture_state_.kNearestSegmentMapWidth *
        this->texture_state_.kNearestSegmentMapHeight));
  }
  const cudaChannelFormatDesc channel = cudaCreateChannelDesc<NearestSegmentIndex>();
  HANDLE_ERROR(cudaMallocArray(
    &this->texture_state_.nearest_segment_array_, &channel,
    this->texture_state_.kNearestSegmentMapWidth, this->texture_state_.kNearestSegmentMapHeight,
    cudaArraySurfaceLoadStore));
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = this->texture_state_.nearest_segment_array_;
  HANDLE_ERROR(cudaCreateSurfaceObject(&this->texture_state_.nearest_segment_surface_, &resource));
  cudaTextureDesc texture{};
  texture.addressMode[0] = cudaAddressModeClamp;
  texture.addressMode[1] = cudaAddressModeClamp;
  texture.filterMode = cudaFilterModePoint;
  texture.readMode = cudaReadModeElementType;
  texture.normalizedCoords = 0;
  HANDLE_ERROR(cudaCreateTextureObject(
    &this->texture_state_.nearest_segment_texture_, &resource, &texture, nullptr));
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::ensurePreferredLaneCenterResources()
{
  auto & state = texture_state_;
  // Check each handle independently so partial allocation can be retried or cleaned up.
  if (!state.preferred_lane_center_array_) {
    const auto channel = cudaCreateChannelDesc<float>();
    HANDLE_ERROR(cudaMallocArray(
      &state.preferred_lane_center_array_, &channel, state.kStaticDistanceMapWidth,
      state.kStaticDistanceMapHeight, cudaArraySurfaceLoadStore));
  }
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = state.preferred_lane_center_array_;
  if (!state.preferred_lane_center_surface_) {
    HANDLE_ERROR(cudaCreateSurfaceObject(&state.preferred_lane_center_surface_, &resource));
  }
  if (!state.preferred_lane_center_texture_) {
    cudaTextureDesc texture{};
    texture.addressMode[0] = cudaAddressModeClamp;
    texture.addressMode[1] = cudaAddressModeClamp;
    texture.filterMode = cudaFilterModeLinear;
    texture.readMode = cudaReadModeElementType;
    HANDLE_ERROR(
      cudaCreateTextureObject(&state.preferred_lane_center_texture_, &resource, &texture, nullptr));
  }
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::refreshPreferredLaneCenterTexture()
{
  if (!this->GPUMemStatus_) return;
  auto & state = texture_state_;
  if (
    !(this->params_.preferred_lane_center_coeff > 0.0F) ||
    runtimeData().num_preferred_lane_center_segments_ == 0 ||
    !preferred_lane_center_texture_enabled_) {
    const bool publish =
      state.preferred_lane_center_texture_valid_ || preferred_lane_center_geometry_dirty_;
    state.preferred_lane_center_texture_valid_ = false;
    preferred_lane_center_geometry_dirty_ = false;
    if (publish) distanceMapStateToDevice();
    return;
  }
  // Use the same snapped grid definition without changing the environment maps' cache keys.
  const bool moved = updateDistanceMapGrid(
    state.preferred_lane_center_grid_, state.kStaticDistanceMapWidth,
    state.kStaticDistanceMapHeight, state.kStaticDistanceMapResolution);
  if (
    !moved && !preferred_lane_center_geometry_dirty_ && state.preferred_lane_center_texture_valid_)
    return;
  state.preferred_lane_center_texture_valid_ = false;
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/distance_map_preferred_lane_center", mppi::instrumentation::NvtxColor::MAP_GENERATION,
    this->stream_);
  ensurePreferredLaneCenterResources();
  const dim3 block(16, 16);
  const dim3 grid(
    (state.preferred_lane_center_grid_.width + 15) / 16,
    (state.preferred_lane_center_grid_.height + 15) / 16);
  generatePreferredLaneCenterDistanceMapKernel<<<grid, block, 0, this->stream_>>>(
    this->cost_d_, state.preferred_lane_center_surface_, state.preferred_lane_center_grid_);
  HANDLE_ERROR(cudaGetLastError());
  state.preferred_lane_center_texture_valid_ = true;
  ++state.preferred_lane_center_build_count_;
  preferred_lane_center_geometry_dirty_ = false;
  distanceMapStateToDevice();
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::ensureDistanceMapResources()
{
  if (this->texture_state_.static_distance_array_ != nullptr) {
    return;
  }

  const cudaChannelFormatDesc static_channel = cudaCreateChannelDesc<float4>();
  HANDLE_ERROR(cudaMallocArray(
    &this->texture_state_.static_distance_array_, &static_channel,
    this->texture_state_.kStaticDistanceMapWidth, this->texture_state_.kStaticDistanceMapHeight,
    cudaArraySurfaceLoadStore));
  const cudaChannelFormatDesc obstacle_channel = cudaCreateChannelDesc<float>();
  const cudaExtent obstacle_extent = make_cudaExtent(
    this->texture_state_.kObstacleDistanceMapWidth, this->texture_state_.kObstacleDistanceMapHeight,
    NUM_TIMESTEPS);
  HANDLE_ERROR(cudaMalloc3DArray(
    &this->texture_state_.obstacle_distance_array_, &obstacle_channel, obstacle_extent,
    cudaArraySurfaceLoadStore));

  cudaResourceDesc static_resource{};
  static_resource.resType = cudaResourceTypeArray;
  static_resource.res.array.array = this->texture_state_.static_distance_array_;
  HANDLE_ERROR(
    cudaCreateSurfaceObject(&this->texture_state_.static_distance_surface_, &static_resource));
  cudaTextureDesc static_texture{};
  static_texture.addressMode[0] = cudaAddressModeClamp;
  static_texture.addressMode[1] = cudaAddressModeClamp;
  static_texture.filterMode = cudaFilterModeLinear;
  static_texture.readMode = cudaReadModeElementType;
  static_texture.normalizedCoords = 0;
  HANDLE_ERROR(cudaCreateTextureObject(
    &this->texture_state_.static_distance_texture_, &static_resource, &static_texture, nullptr));

  cudaResourceDesc obstacle_resource{};
  obstacle_resource.resType = cudaResourceTypeArray;
  obstacle_resource.res.array.array = this->texture_state_.obstacle_distance_array_;
  HANDLE_ERROR(
    cudaCreateSurfaceObject(&this->texture_state_.obstacle_distance_surface_, &obstacle_resource));
  cudaTextureDesc obstacle_texture{};
  obstacle_texture.addressMode[0] = cudaAddressModeClamp;
  obstacle_texture.addressMode[1] = cudaAddressModeClamp;
  obstacle_texture.addressMode[2] = cudaAddressModeClamp;
  obstacle_texture.filterMode = cudaFilterModeLinear;
  obstacle_texture.readMode = cudaReadModeElementType;
  obstacle_texture.normalizedCoords = 0;
  HANDLE_ERROR(cudaCreateTextureObject(
    &this->texture_state_.obstacle_distance_texture_, &obstacle_resource, &obstacle_texture,
    nullptr));
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::rebuildNearestSegmentTexture()
{
  if (!this->GPUMemStatus_) {
    return;
  }
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/distance_map_nearest_segment", mppi::instrumentation::NvtxColor::MAP_GENERATION,
    this->stream_);
  ensureNearestSegmentMapResources();
  const dim3 block(16, 16, 1);
  const dim3 grid(
    (this->texture_state_.nearest_segment_map_grid_.width + static_cast<int>(block.x) - 1) /
      static_cast<int>(block.x),
    (this->texture_state_.nearest_segment_map_grid_.height + static_cast<int>(block.y) - 1) /
      static_cast<int>(block.y),
    1);
  // The ranges describe this polyline; the query uses them only for a polyline of as many points.
  const bool use_corridor = runtimeData().num_lateral_corridor_points_ >= 2;
  this->texture_state_.nearest_segment_range_points_ =
    projection_range_enabled_ && this->texture_state_.nearest_segment_range_ != nullptr
      ? (use_corridor ? runtimeData().num_lateral_corridor_points_ : NUM_TIMESTEPS)
      : 0;
  generateNearestSegmentMapKernel<<<grid, block, 0, this->stream_>>>(
    this->cost_d_, this->texture_state_.nearest_segment_surface_,
    this->texture_state_.nearest_segment_map_grid_,
    this->texture_state_.nearest_segment_range_points_ > 0
      ? this->texture_state_.nearest_segment_range_
      : nullptr);
  HANDLE_ERROR(cudaGetLastError());
  this->texture_state_.nearest_segment_texture_valid_ = true;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::distanceMapStateToDevice()
{
  if (!this->GPUMemStatus_) {
    return;
  }
  HANDLE_ERROR(cudaMemcpyAsync(
    &this->cost_d_->texture_state_, &this->texture_state_, sizeof(DistanceMapTextureState),
    cudaMemcpyHostToDevice, this->stream_));
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::uploadVegetationCollisionPoints()
{
  auto & data = this->runtimeData();
  if (!this->GPUMemStatus_) {
    data.vegetation_collision_points_ = nullptr;
    data.num_vegetation_collision_points_ = 0;
    return;
  }
  if (vegetation_points_.empty()) {
    data.vegetation_collision_points_ = nullptr;
    data.num_vegetation_collision_points_ = 0;
    this->dataToDevice();
    return;
  }
  if (vegetation_points_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::length_error("MPPI vegetation point count exceeds GPU indexing capacity");
  }

  std::vector<float2> sorted_points;
  sorted_points.reserve(vegetation_points_.size());
  for (const auto & point : vegetation_points_) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
      throw std::invalid_argument("MPPI vegetation point has non-finite coordinates");
    }
    sorted_points.push_back(make_float2(static_cast<float>(point.x), static_cast<float>(point.y)));
  }
  std::sort(sorted_points.begin(), sorted_points.end(), [](const float2 & a, const float2 & b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  });

  if (vegetation_collision_upload_done_ != nullptr) {
    // The previous H2D copy must stop reading pinned storage before it is rewritten or resized.
    HANDLE_ERROR(cudaEventSynchronize(vegetation_collision_upload_done_));
  }
  if (sorted_points.size() > vegetation_collision_capacity_) {
    float2 * allocation = nullptr;
    HANDLE_ERROR(cudaMalloc(&allocation, sorted_points.size() * sizeof(float2)));
    if (vegetation_collision_device_ != nullptr) {
      // cudaFree waits for prior users of the old allocation before it is replaced.
      HANDLE_ERROR(cudaFree(vegetation_collision_device_));
    }
    vegetation_collision_device_ = allocation;
    vegetation_collision_capacity_ = sorted_points.size();
  }
  if (sorted_points.size() > vegetation_collision_upload_.size()) {
    vegetation_collision_upload_.resize(sorted_points.size());
  }
  std::copy(sorted_points.begin(), sorted_points.end(), vegetation_collision_upload_.data());
  if (vegetation_collision_upload_done_ == nullptr) {
    HANDLE_ERROR(
      cudaEventCreateWithFlags(&vegetation_collision_upload_done_, cudaEventDisableTiming));
  }
  HANDLE_ERROR(cudaMemcpyAsync(
    vegetation_collision_device_, vegetation_collision_upload_.data(),
    sorted_points.size() * sizeof(float2), cudaMemcpyHostToDevice, this->stream_));
  HANDLE_ERROR(cudaEventRecord(vegetation_collision_upload_done_, this->stream_));
  data.vegetation_collision_points_ = vegetation_collision_device_;
  data.num_vegetation_collision_points_ = static_cast<int>(sorted_points.size());
  this->dataToDevice();
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  rebuildStaticDistanceTexture(
    const bool update_road_border, const bool update_drivable_area, const bool update_vegetation)
{
  if (
    !this->GPUMemStatus_ || (!update_road_border && !update_drivable_area && !update_vegetation)) {
    return;
  }
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/distance_map_static", mppi::instrumentation::NvtxColor::MAP_GENERATION, this->stream_);
  ensureDistanceMapResources();
  const dim3 block(16, 16, 1);
  const dim3 grid(
    (this->texture_state_.static_distance_map_grid_.width + static_cast<int>(block.x) - 1) /
      static_cast<int>(block.x),
    (this->texture_state_.static_distance_map_grid_.height + static_cast<int>(block.y) - 1) /
      static_cast<int>(block.y),
    1);
  if (update_road_border || update_drivable_area) {
    generateStaticDistanceMapKernel<<<grid, block, 0, this->stream_>>>(
      this->cost_d_, this->texture_state_.static_distance_surface_,
      this->texture_state_.static_distance_map_grid_, update_road_border, update_drivable_area);
    HANDLE_ERROR(cudaGetLastError());
  }
  // Recompute z when both segment channels are rewritten: that kernel initializes the full pixel.
  const bool refresh_vegetation =
    update_vegetation ||
    (update_road_border && update_drivable_area && !vegetation_points_.empty());
  if (refresh_vegetation) {
    this->texture_state_.vegetation_texture_valid_ = false;
    if (!vegetation_points_.empty()) {
      const auto vegetation_distance_values = makeVegetationDistanceField(
        vegetation_points_, this->texture_state_.static_distance_map_grid_);
      vegetation_distance_upload_.resize(vegetation_distance_values.size());
      std::copy(
        vegetation_distance_values.begin(), vegetation_distance_values.end(),
        vegetation_distance_upload_.data());
      const std::size_t bytes = vegetation_distance_upload_.size() * sizeof(float);
      if (vegetation_distance_device_ == nullptr) {
        HANDLE_ERROR(cudaMalloc(&vegetation_distance_device_, bytes));
      }
      HANDLE_ERROR(cudaMemcpyAsync(
        vegetation_distance_device_, vegetation_distance_upload_.data(), bytes,
        cudaMemcpyHostToDevice, this->stream_));
      writeVegetationDistanceMapKernel<<<grid, block, 0, this->stream_>>>(
        vegetation_distance_device_, this->texture_state_.static_distance_surface_,
        this->texture_state_.static_distance_map_grid_);
      HANDLE_ERROR(cudaGetLastError());
      this->texture_state_.vegetation_texture_valid_ = true;
    }
  }
  this->texture_state_.static_distance_visualization_dirty_ = true;
  ++static_texture_build_count_;
  this->texture_state_.road_border_texture_valid_ =
    this->texture_state_.road_border_texture_valid_ || update_road_border;
  this->texture_state_.drivable_area_texture_valid_ =
    this->texture_state_.drivable_area_texture_valid_ || update_drivable_area;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::fillObstacleDistanceTexture()
{
  if (obstacle_texture_filled_build_ == obstacle_texture_build_count_) {
    return;
  }
  const dim3 block(16, 16, 1);
  const dim3 grid(
    (this->texture_state_.obstacle_distance_map_grid_.width + static_cast<int>(block.x) - 1) /
      static_cast<int>(block.x),
    (this->texture_state_.obstacle_distance_map_grid_.height + static_cast<int>(block.y) - 1) /
      static_cast<int>(block.y),
    this->texture_state_.obstacle_distance_map_grid_.time_steps);
  if (split_obstacle_map_enabled_) {
    // Split obstacle map: obstacles active at every step with a bitwise-identical pose at every
    // step are evaluated once per texel (see generateObstacleDistanceMapSplitKernel).
    const auto & data = this->runtimeData();
    unsigned long long invariant_mask = 0ULL;
    for (int obstacle = 0; obstacle < data.num_obstacles_ && obstacle < 64; ++obstacle) {
      bool invariant = true;
      for (int timestep = 0; timestep < NUM_TIMESTEPS && invariant; ++timestep) {
        invariant =
          data.obstacleActiveAtStep(obstacle, timestep) &&
          std::memcmp(&data.obs_x_[obstacle][timestep], &data.obs_x_[obstacle][0], sizeof(float)) ==
            0 &&
          std::memcmp(&data.obs_y_[obstacle][timestep], &data.obs_y_[obstacle][0], sizeof(float)) ==
            0 &&
          std::memcmp(
            &data.obs_yaw_[obstacle][timestep], &data.obs_yaw_[obstacle][0], sizeof(float)) == 0;
      }
      if (invariant) invariant_mask |= 1ULL << obstacle;
    }
    const dim3 split_grid(grid.x, grid.y, 1);
    generateObstacleDistanceMapSplitKernel<<<split_grid, block, 0, this->stream_>>>(
      this->cost_d_, this->texture_state_.obstacle_distance_surface_,
      this->texture_state_.obstacle_distance_map_grid_, invariant_mask);
  } else {
    generateObstacleDistanceMapKernel<<<grid, block, 0, this->stream_>>>(
      this->cost_d_, this->texture_state_.obstacle_distance_surface_,
      this->texture_state_.obstacle_distance_map_grid_);
  }
  HANDLE_ERROR(cudaGetLastError());
  obstacle_texture_filled_build_ = obstacle_texture_build_count_;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::rebuildObstacleDistanceTexture()
{
  if (!this->GPUMemStatus_) {
    return;
  }
  this->texture_state_.obstacle_texture_has_obstacles_ = this->runtimeData().num_obstacles_ > 0;
  if (!this->texture_state_.obstacle_texture_has_obstacles_) {
    this->texture_state_.obstacle_texture_valid_ = true;
    return;
  }
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/distance_map_obstacle", mppi::instrumentation::NvtxColor::MAP_GENERATION, this->stream_);
  ensureDistanceMapResources();
  this->texture_state_.obstacle_texture_valid_ = true;
  ++obstacle_texture_build_count_;
  if (obstacle_mask_enabled_) {
    constexpr int kDiv = DistanceMapTextureState::kObstacleMaskDiv;
    const auto & grid_m = this->texture_state_.obstacle_distance_map_grid_;
    const int cells_x = grid_m.width / kDiv;
    const int cells_y = grid_m.height / kDiv;
    if (this->texture_state_.obstacle_mask_ == nullptr) {
      const std::size_t mask_bytes = sizeof(unsigned long long) *
                                     (this->texture_state_.kObstacleDistanceMapWidth / kDiv) *
                                     (this->texture_state_.kObstacleDistanceMapHeight / kDiv);
      HANDLE_ERROR(cudaMalloc(&this->texture_state_.obstacle_mask_, mask_bytes));
      HANDLE_ERROR(cudaMalloc(&this->texture_state_.obstacle_hard_mask_, mask_bytes));
      HANDLE_ERROR(cudaMalloc(
        &this->texture_state_.obstacle_mask_steps_,
        sizeof(DistanceMapTextureState::ObstacleMaskStep) * kMaxObstacles * NUM_TIMESTEPS));
      HANDLE_ERROR(cudaMalloc(
        &this->texture_state_.obstacle_mask_bounds_,
        sizeof(DistanceMapTextureState::ObstacleMaskBounds) * kMaxObstacles));
    }
    // Host copies of the query-side expressions, plus a margin; the query re-checks them.
    const auto margins = this->params_.obstacleMaskMargins();
    const float half_length = this->params_.ego_length * 0.5F;
    const float half_width = this->params_.ego_width * 0.5F;
    const float circle_radius = mppi::cost::detail::vectorLength(
      std::max(half_length, 0.0F) / static_cast<float>(kEgoSpineCircleCount),
      std::max(half_width, 0.0F));
    const float soft_lon =
      (std::max(margins.collision_lon + circle_radius, 0.0F) + std::max(margins.safe_lon, 0.0F)) *
        1.00001F +
      1.0E-4F;
    const float soft_lat =
      (std::max(margins.collision_lat + circle_radius, 0.0F) + std::max(margins.safe_lat, 0.0F)) *
        1.00001F +
      1.0E-4F;
    const float reach = 0.75F * std::max(half_length, 0.0F) * 1.0001F + 1.0E-3F;
    // Hard test (egoIntersectsObstacleAtStep): ego box half-extents (half + collision_ego_margin)
    // lie within their half diagonal of the box centre; obstacle grown by the collision extras.
    const float hard_radius =
      std::hypot(
        half_length + margins.collision_ego_margin, half_width + margins.collision_ego_margin) *
        1.00001F +
      1.0E-4F;
    const float hard_extra_lon =
      std::max(margins.collision_extra_length, 0.0F) * 1.00001F + 1.0E-4F;
    const float hard_extra_lat = std::max(margins.collision_extra_width, 0.0F) * 1.00001F + 1.0E-4F;
    const int mask_obstacles = std::min(this->runtimeData().num_obstacles_, 64);
    if (mask_obstacles > 0) {
      prepareObstacleMaskKernel<<<mask_obstacles, 128, 0, this->stream_>>>(
        this->cost_d_, this->texture_state_.obstacle_mask_steps_,
        this->texture_state_.obstacle_mask_bounds_, grid_m, soft_lon, soft_lat, reach,
        hard_extra_lon, hard_extra_lat, hard_radius);
      HANDLE_ERROR(cudaGetLastError());
    }
    const dim3 mblock(16, 16, 1);
    const dim3 mgrid((cells_x + 15) / 16, (cells_y + 15) / 16, 1);
    buildObstacleMaskKernel<<<mgrid, mblock, 0, this->stream_>>>(
      this->cost_d_, this->texture_state_.obstacle_mask_, grid_m, soft_lon, soft_lat, reach,
      this->texture_state_.obstacle_hard_mask_, hard_extra_lon, hard_extra_lat, hard_radius,
      this->texture_state_.obstacle_mask_steps_, this->texture_state_.obstacle_mask_bounds_);
    HANDLE_ERROR(cudaGetLastError());
    this->texture_state_.obstacle_mask_soft_lon_ = soft_lon;
    this->texture_state_.obstacle_mask_soft_lat_ = soft_lat;
    this->texture_state_.obstacle_mask_reach_ = reach;
    this->texture_state_.obstacle_hard_mask_ego_radius_ = hard_radius;
    this->texture_state_.obstacle_hard_mask_extra_length_ = hard_extra_lon;
    this->texture_state_.obstacle_hard_mask_extra_width_ = hard_extra_lat;
    this->texture_state_.obstacle_mask_valid_ = true;
  }
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::ensureObstacleCostmapResources()
{
  const std::size_t cell_count =
    static_cast<std::size_t>(this->texture_state_.kObstacleDistanceMapWidth) *
    static_cast<std::size_t>(this->texture_state_.kObstacleDistanceMapHeight);
  if (obstacle_costmap_host_.size() != cell_count) {
    obstacle_costmap_host_.resize(cell_count);
    obstacle_costmap_cached_ = false;
  }
  if (obstacle_costmap_done_ == nullptr) {
    HANDLE_ERROR(cudaEventCreateWithFlags(&obstacle_costmap_done_, cudaEventDisableTiming));
  }
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::enqueueObstacleCostmap(const int time_step)
{
  obstacle_costmap_pending_ = false;
  if (!this->GPUMemStatus_ || !this->texture_state_.obstacle_texture_valid_) {
    return false;
  }
  const auto & texture_grid = this->texture_state_.obstacle_distance_map_grid_;
  const bool has_obstacles = this->texture_state_.obstacle_texture_has_obstacles_;
  if (
    has_obstacles &&
    (this->texture_state_.obstacle_distance_array_ == nullptr || texture_grid.width <= 0 ||
     texture_grid.height <= 0 || texture_grid.time_steps <= 0)) {
    return false;
  }
  const int step = std::clamp(time_step, 0, std::max(texture_grid.time_steps, 1) - 1);
  obstacle_costmap_empty_ = !has_obstacles;
  obstacle_costmap_time_step_ = step;
  obstacle_costmap_grid_ = texture_grid;
  obstacle_costmap_pending_ = true;
  if (!has_obstacles) {
    // The texture is not rebuilt without obstacles and holds stale data; nothing to copy.
    return true;
  }

  ensureObstacleCostmapResources();
  fillObstacleDistanceTexture();
  // The texture only changes when the obstacles or its grid change. Re-copy it only then;
  // otherwise the previous pinned copy is still exact.
  if (
    obstacle_costmap_cached_ && obstacle_costmap_cached_build_ == obstacle_texture_build_count_ &&
    obstacle_costmap_cached_step_ == step) {
    return true;
  }
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/obstacle_costmap_copy", mppi::instrumentation::NvtxColor::DATA_TRANSFER);
  cudaMemcpy3DParms copy{};
  copy.srcArray = this->texture_state_.obstacle_distance_array_;
  copy.srcPos = make_cudaPos(0, 0, static_cast<std::size_t>(step));
  copy.dstPtr = make_cudaPitchedPtr(
    obstacle_costmap_host_.data(), static_cast<std::size_t>(texture_grid.width) * sizeof(float),
    static_cast<std::size_t>(texture_grid.width), static_cast<std::size_t>(texture_grid.height));
  copy.extent = make_cudaExtent(
    static_cast<std::size_t>(texture_grid.width), static_cast<std::size_t>(texture_grid.height), 1);
  copy.kind = cudaMemcpyDeviceToHost;
  // Pinned destination on the rollout stream: ordered after the texture build, asynchronous, and
  // completed by the synchronization the controller performs anyway.
  HANDLE_ERROR(cudaMemcpy3DAsync(&copy, this->stream_));
  HANDLE_ERROR(cudaEventRecord(obstacle_costmap_done_, this->stream_));
  obstacle_costmap_cached_ = true;
  obstacle_costmap_cached_build_ = obstacle_texture_build_count_;
  obstacle_costmap_cached_step_ = step;
  ++obstacle_costmap_copy_count_;
  return true;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  collectObstacleCostmap(autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & out)
{
  if (!obstacle_costmap_pending_) {
    out.valid = false;
    return false;
  }
  obstacle_costmap_pending_ = false;
  const auto & grid = obstacle_costmap_grid_;
  out.width = grid.width;
  out.height = grid.height;
  out.resolution_m = grid.resolution;
  out.origin_x = grid.origin_x;
  out.origin_y = grid.origin_y;
  out.time_step_index = obstacle_costmap_time_step_;
  out.empty = obstacle_costmap_empty_;

  // Costmap cells show anisotropic soft violation for an ego footprint circle centered on the
  // cell: heat = 100 at the collision boundary, 0 at each axis's safe margin. Store (1 - v) as
  // "clearance" with unit safety margin so costmapHeat maps it linearly. Circle radius is already
  // folded into the collision margins below — leave footprint_circle_radius_m at 0 so barrierCost
  // does not subtract it again (that made every cell full heat).
  float circle_x[kEgoSpineCircleCount];
  float circle_y[kEgoSpineCircleCount];
  float circle_radius = 0.0F;
  computeEgoSpineCircles(
    0.0F, 0.0F, 1.0F, 0.0F, this->params_.ego_length * 0.5F, this->params_.ego_width * 0.5F,
    circle_x, circle_y, circle_radius);
  out.footprint_circle_radius_m = 0.0F;
  out.safety_margin_m = 1.0F;
  out.full_scale_violation_m = 1.0F;
  out.barrier_weight = 1.0F;

  const std::size_t cell_count = static_cast<std::size_t>(std::max(grid.width, 0)) *
                                 static_cast<std::size_t>(std::max(grid.height, 0));
  out.clearance_m.assign(cell_count, 1.0F);
  if (!out.empty && grid.width > 0 && grid.height > 0) {
    const auto & data = runtimeData();
    const int t = std::clamp(obstacle_costmap_time_step_, 0, std::max(NUM_TIMESTEPS, 1) - 1);
    const auto static_margins = this->params_.obstacleMarginProfile(true);
    const auto dynamic_margins = this->params_.obstacleMarginProfile(false);
    for (int row = 0; row < grid.height; ++row) {
      for (int col = 0; col < grid.width; ++col) {
        const float wx =
          static_cast<float>(grid.origin_x) + (static_cast<float>(col) + 0.5F) * grid.resolution;
        const float wy =
          static_cast<float>(grid.origin_y) + (static_cast<float>(row) + 0.5F) * grid.resolution;
        float violation = 0.0F;
        for (int i = 0; i < data.num_obstacles_; ++i) {
          if (!data.obstacleActiveAtStep(i, t)) continue;
          const auto & margins = data.obs_is_static_[i] ? static_margins : dynamic_margins;
          const float collision_lon = margins.collision_lon + circle_radius;
          const float collision_lat = margins.collision_lat + circle_radius;
          const float obs_yaw = data.obs_yaw_[i][t];
          const float obs_cos = std::cos(obs_yaw);
          const float obs_sin = std::sin(obs_yaw);
          violation = std::max(
            violation, mppi::cost::detail::anisotropicSoftViolation(
                         wx, wy, data.obs_x_[i][t], data.obs_y_[i][t], obs_cos, obs_sin,
                         data.obs_half_length_[i], data.obs_half_width_[i], collision_lon,
                         collision_lat, margins.safe_lon, margins.safe_lat));
        }
        out.clearance_m
          [static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
           static_cast<std::size_t>(col)] = 1.0F - violation;
      }
    }
  }
  out.valid = true;
  return true;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::ensureStaticCostmapResources()
{
  // static_distance_array_ is float4 (road border .x, drivable area .y, ...).
  const std::size_t value_count =
    4U * static_cast<std::size_t>(this->texture_state_.kStaticDistanceMapWidth) *
    static_cast<std::size_t>(this->texture_state_.kStaticDistanceMapHeight);
  if (static_costmap_host_.size() != value_count) {
    static_costmap_host_.resize(value_count);
    static_costmap_cached_ = false;
  }
  if (static_costmap_done_ == nullptr) {
    HANDLE_ERROR(cudaEventCreateWithFlags(&static_costmap_done_, cudaEventDisableTiming));
  }
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::enqueueStaticCostmaps()
{
  static_costmap_pending_ = false;
  const auto & texture_grid = this->texture_state_.static_distance_map_grid_;
  if (
    !this->GPUMemStatus_ || this->texture_state_.static_distance_array_ == nullptr ||
    texture_grid.width <= 0 || texture_grid.height <= 0 ||
    (!this->texture_state_.road_border_texture_valid_ &&
     !this->texture_state_.drivable_area_texture_valid_)) {
    return false;
  }
  static_costmap_grid_ = texture_grid;
  static_costmap_road_border_valid_ = this->texture_state_.road_border_texture_valid_;
  static_costmap_drivable_area_valid_ = this->texture_state_.drivable_area_texture_valid_;
  static_costmap_pending_ = true;

  ensureStaticCostmapResources();
  // The static texture is the optimizer's own distance field and is only rebuilt when the map
  // geometry or its grid change. Re-copy it only then; otherwise the pinned copy is still exact.
  if (static_costmap_cached_ && static_costmap_cached_build_ == static_texture_build_count_) {
    return true;
  }
  mppi::instrumentation::ScopedNvtxRange range(
    "MPPI/static_costmap_copy", mppi::instrumentation::NvtxColor::DATA_TRANSFER);
  cudaMemcpy3DParms copy{};
  copy.srcArray = this->texture_state_.static_distance_array_;
  copy.dstPtr = make_cudaPitchedPtr(
    static_costmap_host_.data(), static_cast<std::size_t>(texture_grid.width) * sizeof(float4),
    static_cast<std::size_t>(texture_grid.width), static_cast<std::size_t>(texture_grid.height));
  copy.extent = make_cudaExtent(
    static_cast<std::size_t>(texture_grid.width), static_cast<std::size_t>(texture_grid.height), 1);
  copy.kind = cudaMemcpyDeviceToHost;
  HANDLE_ERROR(cudaMemcpy3DAsync(&copy, this->stream_));
  HANDLE_ERROR(cudaEventRecord(static_costmap_done_, this->stream_));
  static_costmap_cached_ = true;
  static_costmap_cached_build_ = static_texture_build_count_;
  ++static_costmap_copy_count_;
  return true;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ bool FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  collectStaticCostmaps(
    autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & road_border,
    autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & drivable_area)
{
  if (!static_costmap_pending_) {
    road_border.valid = false;
    drivable_area.valid = false;
    return false;
  }
  static_costmap_pending_ = false;
  const auto & grid = static_costmap_grid_;
  const std::size_t cell_count = static_cast<std::size_t>(std::max(grid.width, 0)) *
                                 static_cast<std::size_t>(std::max(grid.height, 0));

  // Same footprint model as distanceToRoadBorder()/distanceToDrivableArea(): the circle union's
  // radius is removed from the field, then the barrier is applied to the remaining clearance.
  float circle_x[kEgoSpineCircleCount];
  float circle_y[kEgoSpineCircleCount];
  float circle_radius = 0.0F;
  computeEgoSpineCircles(
    0.0F, 0.0F, 1.0F, 0.0F, this->params_.ego_length * 0.5F, this->params_.ego_width * 0.5F,
    circle_x, circle_y, circle_radius);

  const auto fill_metadata = [&](
                               autoware::mppi_optimizer::FirstOrderDubinsMppiCostmapSnapshot & out,
                               const float margin, const float weight, const bool channel_valid) {
    out.width = grid.width;
    out.height = grid.height;
    out.resolution_m = grid.resolution;
    out.origin_x = grid.origin_x;
    out.origin_y = grid.origin_y;
    out.time_step_index = 0;
    out.empty = !channel_valid;
    out.footprint_circle_radius_m = circle_radius;
    out.safety_margin_m = margin;
    out.barrier_weight = weight;
    // Full scale (heat 100) = footprint center on the line, since the margin itself can be zero.
    out.full_scale_violation_m = margin + circle_radius;
    out.clearance_m.assign(cell_count, kDistanceMapEmptyDistance);
  };
  fill_metadata(
    road_border, this->params_.road_border_collision_margin + this->params_.road_border_safe_margin,
    this->params_.road_border_barrier_weight, static_costmap_road_border_valid_);
  fill_metadata(
    drivable_area, this->params_.drivable_area_safe_margin,
    this->params_.drivable_area_barrier_weight, static_costmap_drivable_area_valid_);

  if (!road_border.empty || !drivable_area.empty) {
    // Wait for the copy (normally already complete). A cached copy has nothing new to wait for.
    HANDLE_ERROR(cudaEventSynchronize(static_costmap_done_));
    const float * interleaved = static_costmap_host_.data();
    for (std::size_t cell = 0; cell < cell_count; ++cell) {
      const std::size_t base = 4U * cell;
      if (!road_border.empty) road_border.clearance_m[cell] = interleaved[base];
      if (!drivable_area.empty) drivable_area.clearance_m[cell] = interleaved[base + 1U];
    }
  }
  road_border.valid = true;
  drivable_area.valid = true;
  return true;
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  refreshNearestSegmentTexture(const bool geometry_changed)
{
  if (!geometry_changed) {
    return;
  }
  nearest_segment_refresh_pending_ = true;
  nearest_segment_geometry_dirty_ = true;
  if (data_update_active_) {
    return;
  }
  nearest_segment_refresh_pending_ = false;
  nearest_segment_geometry_dirty_ = false;
  refreshNearestSegmentTextureNow();
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::refreshNearestSegmentTextureNow()
{
  if (!this->GPUMemStatus_) {
    return;
  }
  const bool lateral_metrics_enabled =
    this->params_.lateral_distance_coeff > 0.0F || this->params_.lateral_yaw_error_coeff > 0.0F ||
    this->params_.remaining_distance_coeff > 0.0F || this->params_.path_overshoot_coeff > 0.0F ||
    this->params_.lateral_boundary_barrier_weight > 0.0F ||
    this->params_.spatial_overspeed_coeff > 0.0F;
  if (!lateral_metrics_enabled) {
    if (this->texture_state_.nearest_segment_texture_valid_) {
      this->texture_state_.nearest_segment_texture_valid_ = false;
      distanceMapStateToDevice();
    }
    return;
  }

  updateNearestSegmentMapGrid();
  if (
    this->texture_state_.nearest_segment_map_grid_.width <= 0 ||
    this->texture_state_.nearest_segment_map_grid_.height <= 0) {
    this->texture_state_.nearest_segment_texture_valid_ = false;
    distanceMapStateToDevice();
    return;
  }
  this->texture_state_.nearest_segment_texture_valid_ = false;
  rebuildNearestSegmentTexture();
  distanceMapStateToDevice();
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  refreshDistanceMapTextures(
    const bool obstacle_geometry_changed, const bool road_border_geometry_changed,
    const bool drivable_area_geometry_changed)
{
  distance_map_refresh_pending_ = true;
  obstacle_geometry_dirty_ = obstacle_geometry_dirty_ || obstacle_geometry_changed;
  road_border_geometry_dirty_ = road_border_geometry_dirty_ || road_border_geometry_changed;
  drivable_area_geometry_dirty_ = drivable_area_geometry_dirty_ || drivable_area_geometry_changed;
  if (data_update_active_) {
    return;
  }

  const bool pending_obstacle_geometry_changed = obstacle_geometry_dirty_;
  const bool pending_road_border_geometry_changed = road_border_geometry_dirty_;
  const bool pending_drivable_area_geometry_changed = drivable_area_geometry_dirty_;
  const bool pending_vegetation_geometry_changed = vegetation_geometry_dirty_;
  distance_map_refresh_pending_ = false;
  obstacle_geometry_dirty_ = false;
  road_border_geometry_dirty_ = false;
  drivable_area_geometry_dirty_ = false;
  vegetation_geometry_dirty_ = false;
  refreshDistanceMapTexturesNow(
    pending_obstacle_geometry_changed, pending_road_border_geometry_changed,
    pending_drivable_area_geometry_changed, pending_vegetation_geometry_changed);
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::
  refreshDistanceMapTexturesNow(
    const bool obstacle_geometry_changed, const bool road_border_geometry_changed,
    const bool drivable_area_geometry_changed, const bool vegetation_geometry_changed)
{
  if (!this->GPUMemStatus_) {
    return;
  }

  refreshPreferredLaneCenterTexture();
  const bool static_grid_changed = updateDistanceMapGrid(
    this->texture_state_.static_distance_map_grid_, this->texture_state_.kStaticDistanceMapWidth,
    this->texture_state_.kStaticDistanceMapHeight,
    this->texture_state_.kStaticDistanceMapResolution);
  const bool obstacle_grid_changed = updateDistanceMapGrid(
    this->texture_state_.obstacle_distance_map_grid_,
    this->texture_state_.kObstacleDistanceMapWidth, this->texture_state_.kObstacleDistanceMapHeight,
    this->texture_state_.kObstacleDistanceMapResolution);

  if (static_grid_changed) {
    this->texture_state_.road_border_texture_valid_ = false;
    this->texture_state_.drivable_area_texture_valid_ = false;
    this->texture_state_.vegetation_texture_valid_ = false;
    rebuildStaticDistanceTexture(true, true, true);
  } else if (
    road_border_geometry_changed || drivable_area_geometry_changed || vegetation_geometry_changed) {
    rebuildStaticDistanceTexture(
      road_border_geometry_changed, drivable_area_geometry_changed, vegetation_geometry_changed);
  }

  if (obstacle_grid_changed) {
    this->texture_state_.obstacle_texture_valid_ = false;
  }
  if (obstacle_grid_changed || obstacle_geometry_changed) {
    rebuildObstacleDistanceTexture();
  }
  if (
    static_grid_changed || obstacle_grid_changed || road_border_geometry_changed ||
    drivable_area_geometry_changed || obstacle_geometry_changed || vegetation_geometry_changed) {
    distanceMapStateToDevice();
  }
}

template <class CLASS_T, int NUM_TIMESTEPS, class PARAMS_T, class DYN_PARAMS_T>
__host__ void FirstOrderDubinsBicycleCostImpl<
  CLASS_T, NUM_TIMESTEPS, PARAMS_T, DYN_PARAMS_T>::releaseDistanceMapResources()
{
  if (
    this->texture_state_.static_distance_texture_ == 0 &&
    this->texture_state_.obstacle_distance_texture_ == 0 &&
    this->texture_state_.preferred_lane_center_texture_ == 0 &&
    this->texture_state_.nearest_segment_texture_ == 0 &&
    this->texture_state_.static_distance_surface_ == 0 &&
    this->texture_state_.obstacle_distance_surface_ == 0 &&
    this->texture_state_.preferred_lane_center_surface_ == 0 &&
    this->texture_state_.nearest_segment_surface_ == 0 &&
    this->texture_state_.static_distance_array_ == nullptr &&
    vegetation_distance_device_ == nullptr && vegetation_collision_device_ == nullptr &&
    vegetation_collision_upload_done_ == nullptr &&
    this->texture_state_.obstacle_distance_array_ == nullptr &&
    this->texture_state_.preferred_lane_center_array_ == nullptr &&
    this->texture_state_.nearest_segment_array_ == nullptr && obstacle_costmap_done_ == nullptr &&
    obstacle_costmap_host_.size() == 0U && static_costmap_done_ == nullptr &&
    static_costmap_host_.size() == 0U) {
    return;
  }

  gpuAssert(cudaStreamSynchronize(this->stream_), __FILE__, __LINE__, false);
  if (obstacle_costmap_done_ != nullptr) {
    gpuAssert(cudaEventDestroy(obstacle_costmap_done_), __FILE__, __LINE__, false);
    obstacle_costmap_done_ = nullptr;
  }
  obstacle_costmap_host_.resetNoThrow();
  obstacle_costmap_pending_ = false;
  obstacle_costmap_cached_ = false;
  if (static_costmap_done_ != nullptr) {
    gpuAssert(cudaEventDestroy(static_costmap_done_), __FILE__, __LINE__, false);
    static_costmap_done_ = nullptr;
  }
  static_costmap_host_.resetNoThrow();
  static_costmap_pending_ = false;
  static_costmap_cached_ = false;
  if (this->texture_state_.static_distance_surface_ != 0) {
    gpuAssert(
      cudaDestroySurfaceObject(this->texture_state_.static_distance_surface_), __FILE__, __LINE__,
      false);
    this->texture_state_.static_distance_surface_ = 0;
  }
  if (this->texture_state_.obstacle_distance_surface_ != 0) {
    gpuAssert(
      cudaDestroySurfaceObject(this->texture_state_.obstacle_distance_surface_), __FILE__, __LINE__,
      false);
    this->texture_state_.obstacle_distance_surface_ = 0;
  }
  if (this->texture_state_.preferred_lane_center_surface_ != 0) {
    gpuAssert(
      cudaDestroySurfaceObject(this->texture_state_.preferred_lane_center_surface_), __FILE__,
      __LINE__, false);
    this->texture_state_.preferred_lane_center_surface_ = 0;
  }
  if (this->texture_state_.nearest_segment_surface_ != 0) {
    gpuAssert(
      cudaDestroySurfaceObject(this->texture_state_.nearest_segment_surface_), __FILE__, __LINE__,
      false);
    this->texture_state_.nearest_segment_surface_ = 0;
  }
  if (this->texture_state_.static_distance_texture_ != 0) {
    gpuAssert(
      cudaDestroyTextureObject(this->texture_state_.static_distance_texture_), __FILE__, __LINE__,
      false);
    this->texture_state_.static_distance_texture_ = 0;
  }
  if (this->texture_state_.obstacle_distance_texture_ != 0) {
    gpuAssert(
      cudaDestroyTextureObject(this->texture_state_.obstacle_distance_texture_), __FILE__, __LINE__,
      false);
    this->texture_state_.obstacle_distance_texture_ = 0;
  }
  if (this->texture_state_.preferred_lane_center_texture_ != 0) {
    gpuAssert(
      cudaDestroyTextureObject(this->texture_state_.preferred_lane_center_texture_), __FILE__,
      __LINE__, false);
    this->texture_state_.preferred_lane_center_texture_ = 0;
  }
  if (this->texture_state_.nearest_segment_texture_ != 0) {
    gpuAssert(
      cudaDestroyTextureObject(this->texture_state_.nearest_segment_texture_), __FILE__, __LINE__,
      false);
    this->texture_state_.nearest_segment_texture_ = 0;
  }
  if (this->texture_state_.obstacle_mask_ != nullptr) {
    gpuAssert(cudaFree(this->texture_state_.obstacle_mask_), __FILE__, __LINE__, false);
    this->texture_state_.obstacle_mask_ = nullptr;
    this->texture_state_.obstacle_mask_valid_ = false;
  }
  if (this->texture_state_.obstacle_hard_mask_ != nullptr) {
    gpuAssert(cudaFree(this->texture_state_.obstacle_hard_mask_), __FILE__, __LINE__, false);
    this->texture_state_.obstacle_hard_mask_ = nullptr;
  }
  if (this->texture_state_.obstacle_mask_steps_ != nullptr) {
    gpuAssert(cudaFree(this->texture_state_.obstacle_mask_steps_), __FILE__, __LINE__, false);
    this->texture_state_.obstacle_mask_steps_ = nullptr;
  }
  if (this->texture_state_.obstacle_mask_bounds_ != nullptr) {
    gpuAssert(cudaFree(this->texture_state_.obstacle_mask_bounds_), __FILE__, __LINE__, false);
    this->texture_state_.obstacle_mask_bounds_ = nullptr;
  }
  if (this->texture_state_.nearest_segment_range_ != nullptr) {
    gpuAssert(cudaFree(this->texture_state_.nearest_segment_range_), __FILE__, __LINE__, false);
    this->texture_state_.nearest_segment_range_ = nullptr;
    this->texture_state_.nearest_segment_range_points_ = 0;
  }
  if (this->texture_state_.static_distance_array_ != nullptr) {
    gpuAssert(
      cudaFreeArray(this->texture_state_.static_distance_array_), __FILE__, __LINE__, false);
    this->texture_state_.static_distance_array_ = nullptr;
  }
  if (vegetation_distance_device_ != nullptr) {
    gpuAssert(cudaFree(vegetation_distance_device_), __FILE__, __LINE__, false);
    vegetation_distance_device_ = nullptr;
  }
  vegetation_distance_upload_.resetNoThrow();
  if (vegetation_collision_device_ != nullptr) {
    gpuAssert(cudaFree(vegetation_collision_device_), __FILE__, __LINE__, false);
    vegetation_collision_device_ = nullptr;
  }
  if (vegetation_collision_upload_done_ != nullptr) {
    gpuAssert(cudaEventDestroy(vegetation_collision_upload_done_), __FILE__, __LINE__, false);
    vegetation_collision_upload_done_ = nullptr;
  }
  vegetation_collision_capacity_ = 0U;
  vegetation_collision_upload_.resetNoThrow();
  this->runtimeData().vegetation_collision_points_ = nullptr;
  this->runtimeData().num_vegetation_collision_points_ = 0;
  if (this->texture_state_.obstacle_distance_array_ != nullptr) {
    gpuAssert(
      cudaFreeArray(this->texture_state_.obstacle_distance_array_), __FILE__, __LINE__, false);
    this->texture_state_.obstacle_distance_array_ = nullptr;
  }
  if (this->texture_state_.preferred_lane_center_array_ != nullptr) {
    gpuAssert(
      cudaFreeArray(this->texture_state_.preferred_lane_center_array_), __FILE__, __LINE__, false);
    this->texture_state_.preferred_lane_center_array_ = nullptr;
  }
  if (this->texture_state_.nearest_segment_array_ != nullptr) {
    gpuAssert(
      cudaFreeArray(this->texture_state_.nearest_segment_array_), __FILE__, __LINE__, false);
    this->texture_state_.nearest_segment_array_ = nullptr;
  }
  this->texture_state_.road_border_texture_valid_ = false;
  this->texture_state_.drivable_area_texture_valid_ = false;
  this->texture_state_.vegetation_texture_valid_ = false;
  this->texture_state_.obstacle_texture_valid_ = false;
  this->texture_state_.obstacle_texture_has_obstacles_ = false;
  this->texture_state_.preferred_lane_center_texture_valid_ = false;
  this->texture_state_.nearest_segment_texture_valid_ = false;
}
