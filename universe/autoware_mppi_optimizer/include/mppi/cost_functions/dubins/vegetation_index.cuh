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

#include "autoware/mppi_optimizer/first_order_dubins_mppi_interface.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace mppi::vegetation
{
// Preorder BVH. A leaf stores one original point. Each skip index points just
// beyond the subtree so neither CUDA threads nor host queries need a stack.
struct Node
{
  float xmin, ymin, xmax, ymax;
  int skip;
};

inline std::vector<Node> build(std::vector<autoware::mppi_optimizer::VegetationPoint> points)
{
  std::vector<Node> nodes;
  if (points.empty()) return nodes;
  if (points.size() > static_cast<size_t>(std::numeric_limits<int>::max()) / 2)
    throw std::length_error("Too many vegetation points");
  for (const auto & p : points) {
    if (!std::isfinite(static_cast<float>(p.x)) || !std::isfinite(static_cast<float>(p.y)))
      throw std::invalid_argument("Invalid local vegetation coordinates");
  }
  nodes.reserve(2 * points.size() - 1);
  auto append = [&](auto & self, auto first, auto last) -> void {
    const float x = first->x, y = first->y;
    Node bounds{x, y, x, y, 0};
    for (auto it = first + 1; it != last; ++it) {
      bounds.xmin = std::min(bounds.xmin, static_cast<float>(it->x));
      bounds.xmax = std::max(bounds.xmax, static_cast<float>(it->x));
      bounds.ymin = std::min(bounds.ymin, static_cast<float>(it->y));
      bounds.ymax = std::max(bounds.ymax, static_cast<float>(it->y));
    }
    const auto index = nodes.size();
    nodes.push_back(bounds);
    if (bounds.xmin != bounds.xmax || bounds.ymin != bounds.ymax) {
      const bool split_x = bounds.xmax - bounds.xmin >= bounds.ymax - bounds.ymin;
      const auto mid = first + (last - first) / 2;
      std::nth_element(first, mid, last, [split_x](const auto & a, const auto & b) {
        return split_x ? a.x < b.x : a.y < b.y;
      });
      self(self, first, mid);
      self(self, mid, last);
    }
    nodes[index].skip = static_cast<int>(nodes.size());
  };
  append(append, points.begin(), points.end());
  return nodes;
}

struct Result
{
  float distance;
  bool collision;
};

// Minimum absolute projection of an axis-aligned node onto a vehicle axis.
// Select extremal corners directly to keep bounds tight for thin hedges.
__host__ __device__ inline float projection(const Node & n, float x, float y, float a, float b)
{
  const float lo = ((a >= 0 ? n.xmin : n.xmax) - x) * a + ((b >= 0 ? n.ymin : n.ymax) - y) * b;
  const float hi = ((a >= 0 ? n.xmax : n.xmin) - x) * a + ((b >= 0 ? n.ymax : n.ymin) - y) * b;
  return fmaxf(0.0F, fmaxf(lo, -hi));
}

// Signed distance is capped at max_distance. A zero cap still measures penetration.
__host__ __device__ inline Result query(
  const Node * nodes, int count, float x, float y, float yaw, float offset, float half_length,
  float half_width, float margin, float max_distance, bool compute_distance, bool check_collision)
{
  Result result{max_distance, false};
  if (!count || (!compute_distance && !check_collision)) return result;
  const float c = cosf(yaw), s = sinf(yaw);
  x += offset * c;
  y += offset * s;
  // Seed the bound with a nearby leaf. Visiting a long slanted hedge in
  // storage order can otherwise improve the bound at every single point.
  auto evaluate = [&](int i) {
    const Node & n = nodes[i];
    const float u = projection(n, x, y, c, s);
    const float v = projection(n, x, y, -s, c);
    const float dx = u - half_length, dy = v - half_width;
    const float distance = fminf(dx, dy) > 0 ? sqrtf(dx * dx + dy * dy) : fmaxf(dx, dy);
    return Result{distance, u <= half_length + margin && v <= half_width + margin};
  };
  if (compute_distance && count > 1) {
    const auto root = evaluate(0);
    if ((!check_collision || !root.collision) && root.distance >= max_distance) return result;
    int leaf = 0;
    while (nodes[leaf].skip != leaf + 1) {
      const int left = leaf + 1, right = nodes[left].skip;
      leaf = evaluate(left).distance <= evaluate(right).distance ? left : right;
    }
    const auto seed = evaluate(leaf);
    result.distance = fminf(max_distance, seed.distance);
    result.collision = check_collision && seed.collision;
  }
  for (int i = 0; i < count;) {
    const auto bound = evaluate(i);
    const int skip = nodes[i].skip;
    if (
      (!check_collision || !bound.collision || result.collision) &&
      (!compute_distance || bound.distance >= result.distance)) {
      i = skip;
      continue;
    }
    if (++i != skip) continue;
    result.collision |= check_collision && bound.collision;
    if (!compute_distance && result.collision) return result;
    result.distance = fminf(result.distance, bound.distance);
  }
  return result;
}
}  // namespace mppi::vegetation
