/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "VoronoiTessellation.h"

#include "MooseError.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace VoronoiTessellation
{

namespace
{

/// portable 64 bit generator (splitmix64)
struct Random
{
  uint64_t state;
  double uniform()
  {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
  }
};

double
minimumImage(double d, double length, bool periodic)
{
  if (periodic)
    d -= length * std::round(d / length);
  return d;
}

double
distance(const Point & a, const Point & b, const Grid & grid)
{
  double d2 = 0.0;
  for (int d = 0; d < grid.dim; ++d)
  {
    const double dd = minimumImage(a[d] - b[d], grid.length[d], grid.periodic[d]);
    d2 += dd * dd;
  }
  return std::sqrt(d2);
}

} // namespace

std::vector<Point>
generateSeeds(std::size_t n, const Grid & grid, unsigned int seed, double min_distance)
{
  Random random{seed};
  std::vector<Point> seeds;
  seeds.reserve(n);

  // cell list for the minimum distance check
  std::array<int64_t, 3> bins{{1, 1, 1}};
  if (min_distance > 0.0)
    for (int d = 0; d < grid.dim; ++d)
      bins[d] = std::max<int64_t>(1, static_cast<int64_t>(grid.length[d] / min_distance));
  std::vector<std::vector<std::size_t>> cells(bins[0] * bins[1] * bins[2]);
  const auto binOf = [&](const Point & p, int d)
  {
    return std::min<int64_t>(bins[d] - 1,
                             static_cast<int64_t>((p[d] - grid.min[d]) / grid.length[d] * bins[d]));
  };

  const std::size_t max_attempts = 1000 * n + 1000;
  for (std::size_t attempt = 0; seeds.size() < n; ++attempt)
  {
    if (attempt > max_attempts)
      mooseError("Could not place ",
                 n,
                 " seed points at least ",
                 min_distance,
                 " apart; reduce the minimum distance.");

    Point p{{0.0, 0.0, 0.0}};
    for (int d = 0; d < grid.dim; ++d)
      p[d] = grid.min[d] + random.uniform() * grid.length[d];

    std::array<int64_t, 3> b{{0, 0, 0}};
    for (int d = 0; d < grid.dim; ++d)
      b[d] = binOf(p, d);

    bool accepted = true;
    if (min_distance > 0.0)
      for (int64_t i = -1; i <= 1 && accepted; ++i)
        for (int64_t j = (grid.dim > 1 ? -1 : 0); j <= (grid.dim > 1 ? 1 : 0) && accepted; ++j)
          for (int64_t k = (grid.dim > 2 ? -1 : 0); k <= (grid.dim > 2 ? 1 : 0) && accepted; ++k)
          {
            std::array<int64_t, 3> c{{b[0] + i, b[1] + j, b[2] + k}};
            bool inside = true;
            for (int d = 0; d < grid.dim; ++d)
            {
              if (grid.periodic[d])
                c[d] = (c[d] + bins[d]) % bins[d];
              else if (c[d] < 0 || c[d] >= bins[d])
                inside = false;
            }
            if (!inside)
              continue;
            for (const auto s : cells[(c[0] * bins[1] + c[1]) * bins[2] + c[2]])
              if (distance(p, seeds[s], grid) < min_distance)
              {
                accepted = false;
                break;
              }
          }

    if (accepted)
    {
      cells[(b[0] * bins[1] + b[1]) * bins[2] + b[2]].push_back(seeds.size());
      seeds.push_back(p);
    }
  }
  return seeds;
}

NearestTwo
nearestTwoSeeds(const std::vector<Point> & seeds,
                const Grid & grid,
                const torch::TensorOptions & float_options,
                int64_t tile_size)
{
  if (seeds.size() < 2)
    mooseError("At least two seed points are required.");
  const int dim = grid.dim;
  const auto int_options = torch::TensorOptions().dtype(torch::kInt64).device(float_options.device());

  std::vector<int64_t> shape(grid.n.begin(), grid.n.begin() + dim);
  NearestTwo result;
  result.nearest = torch::empty(shape, int_options);
  result.second = torch::empty(shape, int_options);
  result.distance = torch::empty(shape, float_options);

  std::array<int64_t, 3> n_tiles{{1, 1, 1}};
  for (int d = 0; d < dim; ++d)
    n_tiles[d] = (grid.n[d] + tile_size - 1) / tile_size;

  // cell center coordinate
  const auto coordinate = [&](int d, double local_index)
  { return grid.min[d] + (static_cast<double>(grid.begin[d]) + local_index + 0.5) * grid.spacing[d]; };

  std::vector<std::pair<double, int64_t>> by_distance(seeds.size());
  std::vector<int64_t> candidates;
  std::vector<double> diffs;

  for (int64_t t0 = 0; t0 < n_tiles[0]; ++t0)
    for (int64_t t1 = 0; t1 < n_tiles[1]; ++t1)
      for (int64_t t2 = 0; t2 < n_tiles[2]; ++t2)
      {
        const std::array<int64_t, 3> tile{{t0, t1, t2}};
        std::array<int64_t, 3> lo{{0, 0, 0}}, len{{1, 1, 1}};
        Point center{{0.0, 0.0, 0.0}};
        double half_diagonal2 = 0.0;
        for (int d = 0; d < dim; ++d)
        {
          lo[d] = tile[d] * tile_size;
          len[d] = std::min(tile_size, grid.n[d] - lo[d]);
          center[d] = coordinate(d, lo[d] + 0.5 * (len[d] - 1));
          const double half = 0.5 * (len[d] - 1) * grid.spacing[d];
          half_diagonal2 += half * half;
        }
        const double half_diagonal = std::sqrt(half_diagonal2);

        // The two nearest seeds of the tile center are within D2 of it, hence
        // within D2 + h of every cell of the tile (h: half diagonal). The two
        // nearest seeds of any cell are therefore within D2 + 2h of the center.
        for (std::size_t s = 0; s < seeds.size(); ++s)
          by_distance[s] = {distance(center, seeds[s], grid), static_cast<int64_t>(s)};
        std::nth_element(by_distance.begin(), by_distance.begin() + 1, by_distance.end());
        const double reach = by_distance[1].first + 2.0 * half_diagonal;
        candidates.clear();
        for (const auto & [dist, s] : by_distance)
          if (dist <= reach)
            candidates.push_back(s);
        std::sort(candidates.begin(), candidates.end());
        const auto n_candidates = static_cast<int64_t>(candidates.size());

        // per dimension minimum image differences cell - seed: [K, len_d]
        torch::Tensor dist2;
        std::vector<torch::Tensor> diff(dim);
        for (int d = 0; d < dim; ++d)
        {
          diffs.resize(n_candidates * len[d]);
          for (int64_t k = 0; k < n_candidates; ++k)
            for (int64_t i = 0; i < len[d]; ++i)
              diffs[k * len[d] + i] = minimumImage(coordinate(d, lo[d] + i) - seeds[candidates[k]][d],
                                                   grid.length[d],
                                                   grid.periodic[d]);
          std::vector<int64_t> view(dim + 1, 1);
          view[0] = n_candidates;
          view[d + 1] = len[d];
          diff[d] = torch::tensor(diffs, torch::TensorOptions().dtype(torch::kFloat64))
                        .to(float_options)
                        .view(view);
          dist2 = d == 0 ? diff[d] * diff[d] : dist2 + diff[d] * diff[d];
        }

        // two nearest candidates per cell
        std::vector<int64_t> tile_shape(len.begin(), len.begin() + dim);
        std::vector<int64_t> full_shape = tile_shape;
        full_shape.insert(full_shape.begin(), n_candidates);
        dist2 = dist2.expand(full_shape);
        const auto top = torch::topk(dist2, 2, 0, /*largest=*/false, /*sorted=*/true);
        const auto & values = std::get<0>(top);
        const auto & index = std::get<1>(top);

        // distance to the bisecting plane of the two (image) seed positions:
        // (d2^2 - d1^2) / (2 |p1 - p2|) with p1 - p2 = diff_2 - diff_1
        torch::Tensor separation2;
        for (int d = 0; d < dim; ++d)
        {
          const auto both = diff[d].expand(full_shape).gather(0, index);
          const auto delta = both.select(0, 0) - both.select(0, 1);
          separation2 = d == 0 ? delta * delta : separation2 + delta * delta;
        }
        const auto plane_distance =
            (values.select(0, 1) - values.select(0, 0)) / (2.0 * torch::sqrt(separation2));

        const auto ids = torch::tensor(candidates, torch::TensorOptions().dtype(torch::kInt64))
                             .to(int_options.device());
        auto nearest_view = result.nearest, second_view = result.second,
             distance_view = result.distance;
        for (int d = 0; d < dim; ++d)
        {
          nearest_view = nearest_view.narrow(d, lo[d], len[d]);
          second_view = second_view.narrow(d, lo[d], len[d]);
          distance_view = distance_view.narrow(d, lo[d], len[d]);
        }
        nearest_view.copy_(ids.index({index.select(0, 0)}));
        second_view.copy_(ids.index({index.select(0, 1)}));
        distance_view.copy_(plane_distance);
      }

  return result;
}

std::vector<int>
balancedColoring(std::size_t n_vertices,
                 const std::vector<std::pair<int64_t, int64_t>> & edges,
                 int n_colors,
                 int & colors_needed)
{
  std::vector<std::vector<int64_t>> adjacency(n_vertices);
  for (const auto & [a, b] : edges)
  {
    if (a < 0 || b < 0 || a >= static_cast<int64_t>(n_vertices) ||
        b >= static_cast<int64_t>(n_vertices))
      mooseError("Edge (", a, ", ", b, ") is outside the vertex range.");
    adjacency[a].push_back(b);
    adjacency[b].push_back(a);
  }

  std::vector<std::size_t> order(n_vertices);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(),
                   order.end(),
                   [&](std::size_t a, std::size_t b)
                   { return adjacency[a].size() > adjacency[b].size(); });

  std::vector<int> colors(n_vertices, -1);
  std::vector<std::size_t> usage(n_colors, 0);
  std::vector<char> blocked;
  colors_needed = 0;
  for (const auto v : order)
  {
    blocked.assign(usage.size(), 0);
    for (const auto neighbor : adjacency[v])
      if (colors[neighbor] >= 0)
        blocked[colors[neighbor]] = 1;

    int best = -1;
    for (std::size_t c = 0; c < usage.size(); ++c)
      if (!blocked[c] && (best < 0 || usage[c] < usage[best]))
        best = static_cast<int>(c);
    if (best < 0)
    {
      // out of colors: keep counting how many would be needed
      best = static_cast<int>(usage.size());
      usage.push_back(0);
    }
    colors[v] = best;
    usage[best]++;
  }

  for (std::size_t c = 0; c < usage.size(); ++c)
    if (usage[c] > 0)
      colors_needed = static_cast<int>(c) + 1;
  return colors;
}

} // namespace VoronoiTessellation
