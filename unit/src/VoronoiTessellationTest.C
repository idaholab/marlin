/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/**********************************************************************/

#include "VoronoiTessellation.h"
#include "MarlinUtils.h"

#include "gtest/gtest.h"

#include <cmath>

using namespace VoronoiTessellation;

namespace
{
Grid
makeGrid(int dim, int64_t n, bool periodic)
{
  Grid grid;
  grid.dim = dim;
  for (int d = 0; d < dim; ++d)
  {
    grid.n[d] = n + 3 * d; // unequal extents
    grid.spacing[d] = 0.5;
    grid.min[d] = -1.0;
    grid.length[d] = grid.n[d] * grid.spacing[d];
    grid.periodic[d] = periodic;
  }
  return grid;
}

double
imageDiff(double d, double length, bool periodic)
{
  return periodic ? d - length * std::round(d / length) : d;
}
}

TEST(VoronoiTessellation, seedsAreDeterministicAndSeparated)
{
  const auto grid = makeGrid(3, 40, true);
  const auto a = generateSeeds(200, grid, 5, 2.0);
  const auto b = generateSeeds(200, grid, 5, 2.0);
  const auto c = generateSeeds(200, grid, 6, 2.0);
  ASSERT_EQ(a.size(), 200u);
  EXPECT_EQ(a, b);
  EXPECT_NE(a, c);

  for (std::size_t i = 0; i < a.size(); ++i)
  {
    for (int d = 0; d < 3; ++d)
    {
      EXPECT_GE(a[i][d], grid.min[d]);
      EXPECT_LT(a[i][d], grid.min[d] + grid.length[d]);
    }
    for (std::size_t j = i + 1; j < a.size(); ++j)
    {
      double d2 = 0.0;
      for (int d = 0; d < 3; ++d)
        d2 += std::pow(imageDiff(a[i][d] - a[j][d], grid.length[d], true), 2);
      EXPECT_GE(std::sqrt(d2), 2.0);
    }
  }
}

TEST(VoronoiTessellation, nearestTwoMatchesBruteForce)
{
  for (const int dim : {2, 3})
    for (const bool periodic : {false, true})
    {
      auto grid = makeGrid(dim, dim == 2 ? 70 : 26, periodic);
      // a block that starts outside the box, as used for ghost cells
      grid.begin = {{-1, 3, -2}};
      const auto seeds = generateSeeds(dim == 2 ? 60 : 90, grid, 2);
      // small tiles so that many tiles and partial tiles are exercised
      const auto result = nearestTwoSeeds(seeds, grid, MooseTensor::floatTensorOptions(), 8);

      const auto nearest = result.nearest.to(torch::kCPU).contiguous();
      const auto second = result.second.to(torch::kCPU).contiguous();
      const auto distance = result.distance.to(torch::kCPU).to(torch::kDouble).contiguous();
      const auto * pn = nearest.data_ptr<int64_t>();
      const auto * ps = second.data_ptr<int64_t>();
      const auto * pd = distance.data_ptr<double>();

      int64_t flat = 0, mismatches = 0, distance_errors = 0;
      for (int64_t i = 0; i < grid.n[0]; ++i)
        for (int64_t j = 0; j < grid.n[1]; ++j)
          for (int64_t k = 0; k < (dim == 3 ? grid.n[2] : 1); ++k, ++flat)
          {
            const std::array<int64_t, 3> cell{{i, j, k}};
            Point x{{0.0, 0.0, 0.0}};
            for (int d = 0; d < dim; ++d)
              x[d] = grid.min[d] + (grid.begin[d] + cell[d] + 0.5) * grid.spacing[d];

            double best = 1e300, next = 1e300;
            int64_t best_id = -1, next_id = -1;
            Point best_diff{{0.0, 0.0, 0.0}}, next_diff{{0.0, 0.0, 0.0}};
            for (std::size_t s = 0; s < seeds.size(); ++s)
            {
              double d2 = 0.0;
              Point diff{{0.0, 0.0, 0.0}};
              for (int d = 0; d < dim; ++d)
              {
                diff[d] = imageDiff(x[d] - seeds[s][d], grid.length[d], periodic);
                d2 += diff[d] * diff[d];
              }
              if (d2 < best)
              {
                next = best;
                next_id = best_id;
                next_diff = best_diff;
                best = d2;
                best_id = s;
                best_diff = diff;
              }
              else if (d2 < next)
              {
                next = d2;
                next_id = s;
                next_diff = diff;
              }
            }
            // ties aside (single precision), the ids must agree
            const bool tie = std::abs(std::sqrt(next) - std::sqrt(best)) < 1e-3;
            if (tie)
              continue;
            if (pn[flat] != best_id || ps[flat] != next_id)
            {
              mismatches++;
              continue;
            }
            // distance to the plane bisecting the two (image) seed positions
            double separation2 = 0.0;
            for (int d = 0; d < dim; ++d)
              separation2 += std::pow(next_diff[d] - best_diff[d], 2);
            const double expected = (next - best) / (2.0 * std::sqrt(separation2));
            if (std::abs(pd[flat] - expected) > 1e-3)
              distance_errors++;
          }
      EXPECT_EQ(mismatches, 0) << "dim " << dim << (periodic ? " periodic" : "");
      EXPECT_EQ(distance_errors, 0) << "dim " << dim << (periodic ? " periodic" : "");
    }
}

TEST(VoronoiTessellation, balancedColoring)
{
  // ring of 6 with 3 colors: valid and balanced
  std::vector<std::pair<int64_t, int64_t>> ring;
  for (int64_t i = 0; i < 6; ++i)
    ring.emplace_back(i, (i + 1) % 6);
  int needed = 0;
  const auto colors = balancedColoring(6, ring, 3, needed);
  EXPECT_LE(needed, 3);
  for (const auto & [a, b] : ring)
    EXPECT_NE(colors[a], colors[b]);
  std::array<int, 3> usage{{0, 0, 0}};
  for (const auto c : colors)
    usage[c]++;
  EXPECT_EQ(usage[0], 2);
  EXPECT_EQ(usage[1], 2);
  EXPECT_EQ(usage[2], 2);

  // a triangle does not fit into 2 colors
  balancedColoring(3, {{0, 1}, {1, 2}, {0, 2}}, 2, needed);
  EXPECT_EQ(needed, 3);
}
