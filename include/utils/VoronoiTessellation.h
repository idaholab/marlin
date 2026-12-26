/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include <torch/torch.h>
#include <array>
#include <cstdint>
#include <vector>

/**
 * Voronoi tessellation of seed points on a regular grid, for polycrystal
 * initial conditions with many grains.
 */
namespace VoronoiTessellation
{

using Point = std::array<double, 3>;

/// Regular grid block (cell centered) inside a box.
struct Grid
{
  int dim = 2;
  /// number of cells of the block per dimension
  std::array<int64_t, 3> n{{1, 1, 1}};
  /// global index of the first cell of the block (may lie outside the box)
  std::array<int64_t, 3> begin{{0, 0, 0}};
  /// lower corner of the box, cell size, and box length
  Point min{{0.0, 0.0, 0.0}};
  Point spacing{{1.0, 1.0, 1.0}};
  Point length{{1.0, 1.0, 1.0}};
  /// periodic directions (minimum image distances)
  std::array<bool, 3> periodic{{false, false, false}};
};

/**
 * Random seed points in the box of the grid, optionally at least min_distance
 * apart (dart throwing; errors if the points cannot be placed). The generator
 * is self-contained, so the points are identical on every platform and rank.
 */
std::vector<Point>
generateSeeds(std::size_t n, const Grid & grid, unsigned int seed, double min_distance = 0.0);

/// Result of nearestTwoSeeds; all tensors have the shape of the grid block.
struct NearestTwo
{
  torch::Tensor nearest; ///< index of the nearest seed (int64)
  torch::Tensor second;  ///< index of the second nearest seed (int64)
  torch::Tensor
      distance; ///< distance of the cell center to the plane bisecting the two seeds (>= 0)
};

/**
 * Nearest and second nearest seed of every cell of the grid block. The block
 * is processed in tiles; for each tile only the seeds that can be among the
 * two nearest of any of its cells are evaluated on the device, so the cost is
 * proportional to the number of cells rather than cells times seeds.
 */
NearestTwo nearestTwoSeeds(const std::vector<Point> & seeds,
                           const Grid & grid,
                           const torch::TensorOptions & float_options,
                           int64_t tile_size = 32);

/**
 * Assign each vertex of a graph one of n_colors colors different from the
 * colors of its neighbors, using the least used available color (which
 * balances the colors). Vertices are visited in descending order of their
 * degree. Returns the colors; `colors_needed` is the number of colors used,
 * which exceeds n_colors if the coloring failed (the returned colors are then
 * not valid).
 */
std::vector<int> balancedColoring(std::size_t n_vertices,
                                  const std::vector<std::pair<int64_t, int64_t>> & edges,
                                  int n_colors,
                                  int & colors_needed);

} // namespace VoronoiTessellation
