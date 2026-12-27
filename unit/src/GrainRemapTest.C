/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/**********************************************************************/

#include "GrainRemap.h"
#include "MarlinUtils.h"

#include "gtest/gtest.h"

#include <torch/torch.h>

#include <algorithm>
#include <limits>

namespace
{

const std::array<bool, 3> no_wrap{{false, false, false}};
const std::array<bool, 3> wrap_x{{false, true, false}}; // dim 1 is x in [ny, nx]
const std::array<bool, 3> wrap_xy{{true, true, false}};

torch::TensorOptions
floatOpts()
{
  return MooseTensor::floatTensorOptions();
}

torch::Tensor
makeBool(const std::vector<int64_t> & shape)
{
  return torch::zeros(shape, floatOpts().dtype(torch::kBool));
}

/// add a smooth (Gaussian) grain to channel `color` of eta [ny, nx, n_op]
void
addDisk(torch::Tensor & eta, float cy, float cx, float sigma, int color, bool wrap = false)
{
  const auto ny = eta.size(0);
  const auto nx = eta.size(1);
  auto y = torch::arange(ny, eta.options());
  auto x = torch::arange(nx, eta.options());
  auto grids = torch::meshgrid({y, x}, "ij");
  auto dy = torch::abs(grids[0] - cy);
  auto dx = torch::abs(grids[1] - cx);
  if (wrap)
  {
    dy = torch::minimum(dy, ny - dy);
    dx = torch::minimum(dx, nx - dx);
  }
  auto val = torch::exp(-(dy * dy + dx * dx) / (2.0f * sigma * sigma));
  auto current = eta.select(-1, color);
  eta.select(-1, color).copy_(torch::maximum(val, current));
}

} // namespace

TEST(GrainRemap, computeColorMasks2D)
{
  auto eta = torch::zeros({2, 2, 2}, floatOpts());
  eta.index_put_({0, 0, 1}, 0.2);
  eta.index_put_({0, 1, 0}, 0.3);
  eta.index_put_({1, 1, 0}, 0.5);
  eta.index_put_({1, 1, 1}, 0.4);

  auto masks = GrainRemap::computeColorMasks(eta, 0.05);
  ASSERT_EQ(masks.size(), 2u);

  EXPECT_FALSE(masks[0].index({0, 0}).item<bool>());
  EXPECT_TRUE(masks[1].index({0, 0}).item<bool>());
  EXPECT_TRUE(masks[0].index({0, 1}).item<bool>());
  EXPECT_FALSE(masks[1].index({0, 1}).item<bool>());
  // both zero, below threshold
  EXPECT_FALSE(masks[0].index({1, 0}).item<bool>());
  EXPECT_FALSE(masks[1].index({1, 0}).item<bool>());
  // color 0 is maximal
  EXPECT_TRUE(masks[0].index({1, 1}).item<bool>());
  EXPECT_FALSE(masks[1].index({1, 1}).item<bool>());
}

TEST(GrainRemap, labelConnectedComponents4vs8)
{
  auto mask = makeBool({2, 2});
  mask.index_put_({0, 0}, true);
  mask.index_put_({1, 1}, true); // diagonal separation

  auto labels4 = GrainRemap::labelConnectedComponents(mask, 4, no_wrap);
  EXPECT_EQ(labels4.index({0, 0}).item<int64_t>(), 0);
  EXPECT_EQ(labels4.index({1, 1}).item<int64_t>(), 1);
  EXPECT_EQ(labels4.index({0, 1}).item<int64_t>(), -1);

  auto labels8 = GrainRemap::labelConnectedComponents(mask, 8, no_wrap);
  EXPECT_EQ(labels8.index({0, 0}).item<int64_t>(), 0);
  EXPECT_EQ(labels8.index({1, 1}).item<int64_t>(), 0); // merged via the diagonal
}

TEST(GrainRemap, labelConnectedComponentsPeriodicWrap)
{
  // stripe crossing the x boundary
  auto mask = makeBool({8, 12});
  for (const int x : {0, 1, 10, 11})
    mask.index_put_({4, x}, true);

  auto labels = GrainRemap::labelConnectedComponents(mask, 4, no_wrap);
  EXPECT_NE(labels.index({4, 0}).item<int64_t>(), labels.index({4, 11}).item<int64_t>());

  auto labels_wrap = GrainRemap::labelConnectedComponents(mask, 4, wrap_x);
  EXPECT_EQ(labels_wrap.index({4, 0}).item<int64_t>(), labels_wrap.index({4, 11}).item<int64_t>());
  EXPECT_EQ(labels_wrap.index({4, 5}).item<int64_t>(), -1);
}

TEST(GrainRemap, labelColoredComponentsMatchesPerColorLabeling)
{
  // random dense color field with winding components
  torch::manual_seed(11);
  const int n_colors = 4;
  for (const auto & shape : std::vector<std::vector<int64_t>>{{40, 56}, {12, 14, 16}})
  {
    const int dim = static_cast<int>(shape.size());
    auto eta_shape = shape;
    eta_shape.push_back(n_colors);
    auto eta = torch::rand(eta_shape, floatOpts());
    // smooth a little so that components are larger than single cells
    for (int d = 0; d < dim; ++d)
      eta = eta + torch::roll(eta, 1, d) + torch::roll(eta, -1, d);
    eta = eta / eta.max();

    for (const auto & wrap : {no_wrap, wrap_xy})
      for (const int connectivity : {dim == 2 ? 4 : 6, dim == 2 ? 8 : 26})
      {
        const auto masks = GrainRemap::computeColorMasks(eta, 0.3);
        std::vector<torch::Tensor> per_color;
        for (const auto & mask : masks)
          per_color.push_back(GrainRemap::labelConnectedComponents(mask, connectivity, wrap));
        std::vector<int64_t> ref_offsets, ref_counts;
        const auto reference =
            GrainRemap::buildGlobalContiguousLabels(per_color, ref_offsets, ref_counts);

        std::vector<int64_t> offsets, counts;
        const auto labels = GrainRemap::labelColoredComponents(
            GrainRemap::computeCellColors(eta, 0.3), n_colors, connectivity, wrap, offsets, counts);

        EXPECT_EQ(offsets, ref_offsets);
        EXPECT_EQ(counts, ref_counts);
        EXPECT_TRUE(torch::equal(labels, reference));
      }
  }
}

TEST(GrainRemap, labelConnectedComponentsLongWindingComponent)
{
  // a spiral: one component whose length is many times the grid size
  const int64_t n = 41;
  auto mask = makeBool({n, n});
  int64_t top = 0, bottom = n - 1, left = 0, right = n - 1;
  while (top <= bottom && left <= right)
  {
    mask.index_put_({top, torch::indexing::Slice(left, right + 1)}, true);
    mask.index_put_({torch::indexing::Slice(top, bottom + 1), right}, true);
    mask.index_put_({bottom, torch::indexing::Slice(left, right + 1)}, true);
    if (top + 2 <= bottom)
      mask.index_put_({torch::indexing::Slice(top + 2, bottom + 1), left}, true);
    // step two cells inwards, connected to the previous ring at its start
    if (top + 2 <= bottom && left + 1 <= right)
      mask.index_put_({top + 2, left + 1}, true);
    top += 2;
    bottom -= 2;
    left += 2;
    right -= 2;
  }
  auto labels = GrainRemap::labelConnectedComponents(mask, 4, no_wrap);
  EXPECT_EQ(labels.max().item<int64_t>(), 0);
  EXPECT_TRUE(torch::equal(labels >= 0, mask));
}

TEST(GrainRemap, expandLabels)
{
  auto labels = torch::full({9, 9}, -1, floatOpts().dtype(torch::kInt64));
  labels.index_put_({4, 4}, 7);

  auto expanded = GrainRemap::expandLabels(labels, 2, no_wrap);
  // Chebyshev ball of radius 2
  for (int64_t y = 0; y < 9; ++y)
    for (int64_t x = 0; x < 9; ++x)
    {
      const auto expected = (std::abs(y - 4) <= 2 && std::abs(x - 4) <= 2) ? 7 : -1;
      EXPECT_EQ(expanded.index({y, x}).item<int64_t>(), expected) << "at " << y << "," << x;
    }

  // expansion across a periodic boundary
  auto edge = torch::full({6, 6}, -1, floatOpts().dtype(torch::kInt64));
  edge.index_put_({3, 0}, 2);
  auto edge_nowrap = GrainRemap::expandLabels(edge, 1, no_wrap);
  EXPECT_EQ(edge_nowrap.index({3, 5}).item<int64_t>(), -1);
  auto edge_wrap = GrainRemap::expandLabels(edge, 1, wrap_x);
  EXPECT_EQ(edge_wrap.index({3, 5}).item<int64_t>(), 2);
}

TEST(GrainRemap, expandLabelsFirstArrivalOwnership)
{
  // a small-id grain must keep the cells it reaches first, even when a larger
  // id grain expands towards it later
  auto labels = torch::full({1, 9}, -1, floatOpts().dtype(torch::kInt64));
  labels.index_put_({0, 1}, 9); // large id left
  labels.index_put_({0, 7}, 3); // small id right

  auto expanded = GrainRemap::expandLabels(labels, 3, no_wrap);
  // cells closer to grain 3 belong to grain 3
  EXPECT_EQ(expanded.index({0, 6}).item<int64_t>(), 3);
  EXPECT_EQ(expanded.index({0, 5}).item<int64_t>(), 3);
  // cells closer to grain 9 belong to grain 9
  EXPECT_EQ(expanded.index({0, 2}).item<int64_t>(), 9);
  EXPECT_EQ(expanded.index({0, 3}).item<int64_t>(), 9);
  // the equidistant cell goes to the larger id
  EXPECT_EQ(expanded.index({0, 4}).item<int64_t>(), 9);
}

TEST(GrainRemap, componentMomentsBasic)
{
  // two rectangles on a 10x12 grid, no padding
  auto labels = torch::full({10, 12}, -1, floatOpts().dtype(torch::kInt64));
  labels.index_put_({torch::indexing::Slice(1, 4), torch::indexing::Slice(2, 6)}, 0);  // 3x4
  labels.index_put_({torch::indexing::Slice(6, 8), torch::indexing::Slice(8, 11)}, 1); // 2x3

  auto geom = GrainRemap::Geometry::serial(labels);
  auto moments = GrainRemap::computeComponentMoments(labels, 2, geom);
  ASSERT_EQ(moments.size(), 2u);

  EXPECT_DOUBLE_EQ(moments[0].volume, 12.0);
  EXPECT_NEAR(moments[0].sum[0] / moments[0].volume, 2.0, 1e-5); // y centroid
  EXPECT_NEAR(moments[0].sum[1] / moments[0].volume, 3.5, 1e-5); // x centroid
  EXPECT_DOUBLE_EQ(moments[1].volume, 6.0);
  EXPECT_NEAR(moments[1].sum[0] / moments[1].volume, 6.5, 1e-5);
  EXPECT_NEAR(moments[1].sum[1] / moments[1].volume, 9.0, 1e-5);
}

TEST(GrainRemap, componentMomentsCroppingAndOffset)
{
  // labels on a padded grid (pad=1, owned 4x4); the halo ring must not count
  auto labels = torch::full({6, 6}, -1, floatOpts().dtype(torch::kInt64));
  // fill everything with label 0, including the ring
  labels.fill_(0);

  GrainRemap::Geometry geom;
  geom.spatial_dim = 2;
  geom.pad = 1;
  geom.owned = {{4, 4, 0}};
  geom.global = {{16, 16, 0}};
  geom.global_begin = {{8, 4, 0}};

  auto moments = GrainRemap::computeComponentMoments(labels, 1, geom);
  ASSERT_EQ(moments.size(), 1u);
  EXPECT_DOUBLE_EQ(moments[0].volume, 16.0); // owned cells only
  // owned region covers global rows 8..11 and columns 4..7
  EXPECT_NEAR(moments[0].sum[0] / moments[0].volume, 9.5, 1e-5);
  EXPECT_NEAR(moments[0].sum[1] / moments[0].volume, 5.5, 1e-5);
}

TEST(GrainRemap, periodicCentroid)
{
  // component wrapping the x boundary: cells x = {46, 47, 0, 1} -> centroid 47.5
  auto labels = torch::full({8, 48}, -1, floatOpts().dtype(torch::kInt64));
  for (const int x : {46, 47, 0, 1})
    labels.index_put_({3, x}, 0);

  auto geom = GrainRemap::Geometry::serial(labels, wrap_x);
  auto moments = GrainRemap::computeComponentMoments(labels, 1, geom);
  auto grains = GrainRemap::finalizeGrains(moments, {0}, {0}, 1, geom);
  ASSERT_EQ(grains.size(), 1u);
  EXPECT_EQ(grains[0].volume, 4);
  EXPECT_NEAR(grains[0].centroid[0], 3.0, 1e-4);
  EXPECT_NEAR(grains[0].centroid[1], 47.5, 1e-3);
}

TEST(GrainRemap, seamEquivalencesAndMerge)
{
  // pad=1, owned 4x4. Label 5 owns the right edge and extends into the ghost
  // column; after the exchange the ghost column holds the neighbor's label 9.
  const auto int_opts = floatOpts().dtype(torch::kInt64);
  auto pre = torch::full({6, 6}, -1, int_opts);
  pre.index_put_({torch::indexing::Slice(1, 5), torch::indexing::Slice(3, 6)}, 5);
  auto post = pre.clone();
  post.index_put_({torch::indexing::Slice(1, 5), 5}, 9);

  GrainRemap::Geometry geom;
  geom.spatial_dim = 2;
  geom.pad = 1;
  geom.owned = {{4, 4, 0}};
  geom.global = {{4, 8, 0}};

  auto pairs = GrainRemap::detectSeamEquivalences(pre, post, geom);
  ASSERT_EQ(pairs.size(), 1u);
  EXPECT_EQ(pairs[0].first, 5);
  EXPECT_EQ(pairs[0].second, 9);

  int64_t n_grains = 0;
  auto label_to_grain = GrainRemap::mergeLabels(10, pairs, n_grains);
  EXPECT_EQ(n_grains, 9); // 10 labels, one merged pair
  EXPECT_EQ(label_to_grain[5], label_to_grain[9]);
  EXPECT_NE(label_to_grain[4], label_to_grain[5]);
}

TEST(GrainRemap, greedyRecolor)
{
  // path graph 0-1-2 with all-equal colors resolves with 2 colors
  std::vector<std::vector<int64_t>> path = {{1}, {0, 2}, {1}};
  std::vector<int> initial = {0, 0, 0};
  std::vector<int64_t> order = {0, 1, 2};
  std::vector<int64_t> conflicts;
  auto colors = GrainRemap::greedyRecolor(path, initial, 2, order, conflicts);
  EXPECT_TRUE(conflicts.empty());
  EXPECT_NE(colors[0], colors[1]);
  EXPECT_NE(colors[1], colors[2]);

  // triangle with 2 colors is infeasible and must report a conflict
  std::vector<std::vector<int64_t>> triangle = {{1, 2}, {0, 2}, {0, 1}};
  auto tri_colors = GrainRemap::greedyRecolor(triangle, initial, 2, order, conflicts);
  EXPECT_FALSE(conflicts.empty());

  // with 3 colors the triangle resolves
  auto tri3 = GrainRemap::greedyRecolor(triangle, initial, 3, order, conflicts);
  EXPECT_TRUE(conflicts.empty());
  EXPECT_NE(tri3[0], tri3[1]);
  EXPECT_NE(tri3[1], tri3[2]);
  EXPECT_NE(tri3[0], tri3[2]);
}

TEST(GrainRemap, remapOrderParameterStackPreservesUntouchedCells)
{
  const int64_t n = 16;
  auto eta = torch::zeros({n, n, 3}, floatOpts());
  addDisk(eta, 5, 5, 1.5, 0);
  addDisk(eta, 11, 11, 1.5, 2);
  auto eta_before = eta.clone();

  // grain 0 (channel 0) has the expanded footprint rows/cols 0..8, grain 1
  // (channel 2) covers the rest; only grain 0 moves (to channel 1)
  auto stack = torch::full({n, n, 3}, -1, floatOpts().dtype(torch::kInt64));
  stack.index_put_({torch::indexing::Slice(0, 9), torch::indexing::Slice(0, 9), 0}, 0);
  stack.index_put_({torch::indexing::Slice(9, n), torch::indexing::Slice(9, n), 2}, 1);

  GrainRemap::remapOrderParameterStack(eta, stack, {1, 2});

  // total mass conserved
  EXPECT_NEAR(eta.sum().item<float>(), eta_before.sum().item<float>(), 1e-4);
  // the other grain is untouched, including its sub-threshold tails
  auto far_region = [&](const torch::Tensor & t)
  { return t.index({torch::indexing::Slice(9, n), torch::indexing::Slice(9, n)}); };
  EXPECT_TRUE(torch::equal(far_region(eta), far_region(eta_before)));
  // within the footprint the value moved from channel 0 to channel 1
  auto foot = [&](const torch::Tensor & t, int c)
  { return t.index({torch::indexing::Slice(0, 9), torch::indexing::Slice(0, 9), c}); };
  EXPECT_LT(foot(eta, 0).abs().max().item<float>(), 1e-6);
  EXPECT_TRUE(torch::allclose(foot(eta, 1), foot(eta_before, 0)));

  // the id stack follows the move
  auto moved = GrainRemap::remapIdStack(stack, {1, 2});
  EXPECT_EQ(moved.index({4, 4, 0}).item<int64_t>(), -1);
  EXPECT_EQ(moved.index({4, 4, 1}).item<int64_t>(), 0);
  EXPECT_EQ(moved.index({12, 12, 2}).item<int64_t>(), 1);
}

TEST(GrainRemap, remapOrderParameterStackSimultaneousMoves)
{
  // grain 0 moves 0 -> 1 while grain 1 moves 1 -> 2 with overlapping footprints:
  // the moves must not chain (grain 0 must not end up in channel 2)
  auto eta = torch::zeros({1, 4, 3}, floatOpts());
  eta.index_put_({0, torch::indexing::Slice(), 0}, 0.75);
  eta.index_put_({0, torch::indexing::Slice(), 1}, 0.25);
  auto stack = torch::full({1, 4, 3}, -1, floatOpts().dtype(torch::kInt64));
  stack.index_put_({0, torch::indexing::Slice(), 0}, 0);
  stack.index_put_({0, torch::indexing::Slice(), 1}, 1);

  GrainRemap::remapOrderParameterStack(eta, stack, {1, 2});
  EXPECT_NEAR(eta.select(-1, 0).abs().max().item<float>(), 0.0, 1e-7);
  EXPECT_NEAR(eta.select(-1, 1).min().item<float>(), 0.75, 1e-7);
  EXPECT_NEAR(eta.select(-1, 2).min().item<float>(), 0.25, 1e-7);
}

TEST(GrainRemap, stackExpansionPassesThroughOtherColors)
{
  // dense row: grain 0 (color 0) | grain 1 (color 1) | grain 2 (color 0)
  auto ids = torch::full({1, 12}, -1, floatOpts().dtype(torch::kInt64));
  ids.index_put_({0, torch::indexing::Slice(0, 5)}, 0);
  ids.index_put_({0, torch::indexing::Slice(5, 8)}, 1);
  ids.index_put_({0, torch::indexing::Slice(8, 12)}, 2);

  // a single grid has no background to expand into
  EXPECT_TRUE(torch::equal(GrainRemap::expandLabels(ids, 2, no_wrap), ids));

  auto stack = GrainRemap::stackColorLabels(ids, {0, 1, 0}, 2);
  ASSERT_EQ(stack.dim(), 3);
  auto expanded = GrainRemap::expandLabels(stack, 2, no_wrap, 2);
  // grains 0 and 2 expand into grain 1 from both sides (the equidistant
  // middle cell goes to the larger id)
  EXPECT_EQ(expanded.index({0, 5, 0}).item<int64_t>(), 0);
  EXPECT_EQ(expanded.index({0, 6, 0}).item<int64_t>(), 2);
  EXPECT_EQ(expanded.index({0, 7, 0}).item<int64_t>(), 2);
  // grain 1 reaches two cells into both neighbors
  EXPECT_EQ(expanded.index({0, 3, 1}).item<int64_t>(), 1);
  EXPECT_EQ(expanded.index({0, 2, 1}).item<int64_t>(), -1);
  EXPECT_EQ(expanded.index({0, 9, 1}).item<int64_t>(), 1);

  // gap between grains 0 and 2 is 3 cells: neighbors for halo_width 2 (3 <= 4)
  // but not for halo_width 1 (3 > 2)
  const std::pair<int64_t, int64_t> same_color{0, 2};
  auto hasPair = [&](int hw)
  {
    auto e = GrainRemap::expandLabels(stack, hw, no_wrap, 2);
    auto pairs = GrainRemap::proximityPairs(ids, e, hw, 2, no_wrap);
    return std::find(pairs.begin(), pairs.end(), same_color) != pairs.end();
  };
  EXPECT_TRUE(hasPair(2));
  EXPECT_FALSE(hasPair(1));
}

TEST(GrainRemap, proximityPairsConsistentAcrossColors)
{
  // two single-cell grains with a gap of g cells are neighbors iff g <= 2*hw,
  // whether or not they share a color
  const int hw = 2;
  for (const bool same_color : {true, false})
    for (int gap = 3; gap <= 6; ++gap)
    {
      auto ids = torch::full({5, 16}, -1, floatOpts().dtype(torch::kInt64));
      ids.index_put_({2, 2}, 0);
      ids.index_put_({2, 3 + gap}, 1);
      auto stack = GrainRemap::stackColorLabels(ids, {0, same_color ? 0 : 1}, 2);
      auto e = GrainRemap::expandLabels(stack, hw, no_wrap, 2);
      auto pairs = GrainRemap::proximityPairs(ids, e, hw, 2, no_wrap);
      EXPECT_EQ(pairs.size(), gap <= 2 * hw ? 1u : 0u)
          << "gap " << gap << (same_color ? " same color" : " different colors");
    }
}

/// dense stripes along x: channel per stripe given by `colors`, tanh interfaces at `edges`
torch::Tensor
makeStripes(int64_t ny,
            int64_t nx,
            int n_op,
            const std::vector<float> & edges,
            const std::vector<int> & colors)
{
  auto eta = torch::zeros({ny, nx, n_op}, floatOpts());
  auto x = torch::arange(nx, floatOpts()).unsqueeze(0).expand({ny, nx});
  for (std::size_t i = 0; i < colors.size(); ++i)
  {
    auto profile = 0.5 * (torch::tanh(x - edges[i]) - torch::tanh(x - edges[i + 1]));
    eta.select(-1, colors[i]).add_(profile);
  }
  return eta;
}

TEST(GrainRemap, remapStepDenseStripes)
{
  // A (color 0) | B (color 1, 4 cells) | C (color 0) | D (color 1). There is no
  // background: A and C are separated only by the thin grain B.
  auto eta = makeStripes(8, 64, 3, {-20, 22, 26, 44, 90}, {0, 1, 0, 1});
  const auto eta_before = eta.clone();

  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 6;

  auto res = GrainRemap::runRemapStep(eta, options, {});
  ASSERT_EQ(res.grains.size(), 4u);
  EXPECT_TRUE(res.conflicts.empty());
  // A-B, B-C and C-D touch and A-C is separated by the 4 cells of B, so these pairs are
  // within 2*halo_width. B-D (18 cells apart) and A-D are not and may share an order
  // parameter. The centroid distances are A-B 13, B-C 11, C-D 19, A-C 24 and B-D 30, A-D 43
  // cells. The bound must not sit on one of them: in the cell at the C|D interface both order
  // parameters are 0.5 up to round-off, so it goes to either grain depending on the tanh
  // implementation, which moves the centroid of D by half a cell.
  EXPECT_FALSE(res.remapped_grains.empty());
  for (std::size_t i = 0; i < res.grains.size(); ++i)
    for (std::size_t j = i + 1; j < res.grains.size(); ++j)
      if (std::abs(res.grains[i].centroid[1] - res.grains[j].centroid[1]) < 27)
        EXPECT_NE(res.grains[i].new_color, res.grains[j].new_color);

  // the remap moves whole interface profiles: the sum over the order
  // parameters is unchanged in every cell and the values are a permutation
  EXPECT_TRUE(torch::allclose(eta.sum(-1), eta_before.sum(-1), 1e-6, 1e-6));
  EXPECT_TRUE(
      torch::allclose(std::get<0>(eta.sort(-1)), std::get<0>(eta_before.sort(-1)), 0, 1e-6));

  // a second step is a no-op
  auto eta_after = eta.clone();
  auto res2 = GrainRemap::runRemapStep(eta, options, res.grains);
  EXPECT_TRUE(res2.remapped_grains.empty());
  EXPECT_TRUE(torch::equal(eta, eta_after));
}

TEST(GrainRemap, matchPersistentGrains)
{
  GrainRemap::Geometry geom;
  geom.spatial_dim = 2;
  geom.owned = {{48, 48, 0}};
  geom.global = {{48, 48, 0}};
  geom.periodic = {{false, true, false}};

  GrainRemap::GrainRemapOptions options;
  options.tracking_tolerance = 3.0;
  options.tracking_volume_ratio = 4.0;

  std::vector<GrainRemap::GrainMeta> previous(3);
  previous[0].persistent_id = 10;
  previous[0].centroid = {{10, 10, 0}};
  previous[0].volume = 100;
  previous[1].persistent_id = 11;
  previous[1].centroid = {{30, 30, 0}};
  previous[1].volume = 100;
  previous[2].persistent_id = 12;
  previous[2].centroid = {{20, 1, 0}}; // near the periodic x boundary
  previous[2].volume = 100;

  std::vector<GrainRemap::GrainMeta> current(3);
  current[0].centroid = {{31, 31, 0}}; // matches previous[1]
  current[0].volume = 110;
  current[1].centroid = {{20, 47, 0}}; // matches previous[2] across the wrap
  current[1].volume = 95;
  current[2].centroid = {{10.5, 10.5, 0}}; // near previous[0] but volume mismatch
  current[2].volume = 1000;

  auto ids = GrainRemap::matchPersistentGrains(previous, current, options, geom);
  EXPECT_EQ(ids[0], 11);
  EXPECT_EQ(ids[1], 12);
  EXPECT_EQ(ids[2], 13); // volume guard rejected the match -> new id
}

TEST(GrainRemap, persistentIdsOfVanishedGrainsAreNotReused)
{
  GrainRemap::Geometry geom;
  geom.spatial_dim = 2;
  geom.owned = {{48, 48, 0}};
  geom.global = {{48, 48, 0}};

  GrainRemap::GrainRemapOptions options;
  options.tracking_tolerance = 3.0;

  // grain 7 vanished in an earlier step; only grain 3 survives
  std::vector<GrainRemap::GrainMeta> previous(1);
  previous[0].persistent_id = 3;
  previous[0].centroid = {{10, 10, 0}};
  previous[0].volume = 100;

  std::vector<GrainRemap::GrainMeta> current(2);
  current[0].centroid = {{10, 10, 0}}; // matches previous grain 3
  current[0].volume = 100;
  current[1].centroid = {{40, 40, 0}}; // nucleated grain
  current[1].volume = 100;

  // without a monotone counter the new grain would reuse the vanished id 7+
  auto ids =
      GrainRemap::matchPersistentGrains(previous, current, options, geom, /*first_new_id=*/8);
  EXPECT_EQ(ids[0], 3);
  EXPECT_EQ(ids[1], 8);
}

TEST(GrainRemap, canonicalGrainOrder)
{
  // labels in arbitrary order; grains are renumbered by their first cell
  auto labels = torch::full({4, 6}, -1, floatOpts().dtype(torch::kInt64));
  labels.index_put_({3, 0}, 0);
  labels.index_put_({0, 4}, 1);
  labels.index_put_({1, 1}, 2);
  labels.index_put_({2, 5}, 2);

  auto geom = GrainRemap::Geometry::serial(labels);
  const auto min_index = GrainRemap::computeComponentMinIndex(labels, 4, geom);
  EXPECT_EQ(min_index[0], 18);
  EXPECT_EQ(min_index[1], 4);
  EXPECT_EQ(min_index[2], 7);
  EXPECT_EQ(min_index[3], std::numeric_limits<int64_t>::max());

  // an offset slab reports global indices
  auto slab = geom;
  slab.global = {{8, 6, 0}};
  slab.global_begin = {{4, 0, 0}};
  EXPECT_EQ(GrainRemap::computeComponentMinIndex(labels, 4, slab)[1], 4 * 6 + 4);

  std::vector<int64_t> label_to_grain = {0, 1, 2};
  const auto sorted = GrainRemap::sortGrainsByMinIndex(
      label_to_grain, {min_index[0], min_index[1], min_index[2]}, 3);
  EXPECT_EQ(label_to_grain, (std::vector<int64_t>{2, 0, 1}));
  EXPECT_EQ(sorted, (std::vector<int64_t>{4, 7, 18}));
}

TEST(GrainRemap, computeOverlaps)
{
  auto current = torch::full({2, 6}, -1, floatOpts().dtype(torch::kInt64));
  auto previous = current.clone();
  current.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, 3)}, 0);
  current.index_put_({torch::indexing::Slice(), torch::indexing::Slice(3, 5)}, 1);
  previous.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, 2)}, 7);
  previous.index_put_({torch::indexing::Slice(), torch::indexing::Slice(2, 6)}, 40);

  auto overlaps = GrainRemap::computeOverlaps(current, previous);
  // doubling the list and merging doubles the counts (rank reduction)
  auto doubled = overlaps;
  doubled.insert(doubled.end(), overlaps.begin(), overlaps.end());
  overlaps = GrainRemap::mergeOverlaps(overlaps);
  doubled = GrainRemap::mergeOverlaps(doubled);

  ASSERT_EQ(overlaps.size(), 3u);
  EXPECT_EQ(overlaps[0].current, 0);
  EXPECT_EQ(overlaps[0].previous, 7);
  EXPECT_EQ(overlaps[0].count, 4);
  EXPECT_EQ(overlaps[1].current, 0);
  EXPECT_EQ(overlaps[1].previous, 40);
  EXPECT_EQ(overlaps[1].count, 2);
  EXPECT_EQ(overlaps[2].current, 1);
  EXPECT_EQ(overlaps[2].previous, 40);
  EXPECT_EQ(overlaps[2].count, 4);
  ASSERT_EQ(doubled.size(), 3u);
  EXPECT_EQ(doubled[2].count, 8);

  EXPECT_TRUE(GrainRemap::computeOverlaps(current, torch::Tensor()).empty());
}

TEST(GrainRemap, matchByOverlapEvents)
{
  using GrainRemap::GrainEvent;
  GrainRemap::Geometry geom;
  geom.spatial_dim = 2;
  geom.owned = {{64, 64, 0}};
  geom.global = {{64, 64, 0}};
  GrainRemap::GrainRemapOptions options;

  auto grain = [](int64_t pid, double y, double x, int64_t volume)
  {
    GrainRemap::GrainMeta g;
    g.persistent_id = pid;
    g.centroid = {{y, x, 0.0}};
    g.volume = volume;
    return g;
  };

  // previous grains 3, 5, 6, 9, 11
  std::vector<GrainRemap::GrainMeta> previous = {grain(3, 10, 10, 100),
                                                 grain(5, 30, 30, 100),
                                                 grain(6, 50, 50, 20),
                                                 grain(9, 10, 50, 30),
                                                 grain(11, 50, 10, 40)};
  previous[1].parent_id = 2;

  // current grains:
  //  0: grain 3 after absorbing grain 6 (far from both old centroids)
  //  1, 2: grain 5 split in two (grain 1 holds the larger part)
  //  3: overlaps nothing, close to the old centroid of grain 9 (centroid fallback)
  //  4: overlaps nothing, far from everything (nucleated)
  // grain 11 overlaps nothing and has no successor (vanished)
  std::vector<GrainRemap::GrainMeta> current = {grain(-1, 25, 25, 120),
                                                grain(-1, 28, 28, 60),
                                                grain(-1, 34, 34, 40),
                                                grain(-1, 11, 51, 28),
                                                grain(-1, 30, 60, 10)};
  std::vector<GrainRemap::Overlap> overlaps = {
      {0, 3, 90}, {0, 6, 15}, {1, 5, 55}, {2, 5, 35}, {2, 6, 1}};

  int64_t next_id = 0;
  std::vector<GrainEvent> events;
  GrainRemap::matchByOverlap(previous, current, overlaps, options, geom, next_id, events);

  EXPECT_EQ(current[0].persistent_id, 3);
  EXPECT_EQ(current[1].persistent_id, 5);
  EXPECT_EQ(current[1].parent_id, 2); // lineage is carried along
  EXPECT_EQ(current[2].persistent_id, 12);
  EXPECT_EQ(current[2].parent_id, 5);
  EXPECT_EQ(current[3].persistent_id, 9);
  EXPECT_EQ(current[4].persistent_id, 13);
  EXPECT_EQ(current[4].parent_id, -1);
  EXPECT_EQ(next_id, 14);

  auto has = [&](GrainEvent::Type type, int64_t id, int64_t other)
  {
    return std::any_of(events.begin(),
                       events.end(),
                       [&](const GrainEvent & e)
                       { return e.type == type && e.id == id && e.other == other; });
  };
  EXPECT_EQ(events.size(), 4u);
  EXPECT_TRUE(has(GrainEvent::SPLIT, 12, 5));
  EXPECT_TRUE(has(GrainEvent::NUCLEATED, 13, -1));
  EXPECT_TRUE(has(GrainEvent::ABSORBED, 6, 3));
  EXPECT_TRUE(has(GrainEvent::VANISHED, 11, -1));
}

TEST(GrainRemap, remapStepTracksByOverlap)
{
  // a grain that changes shape so much that its centroid jumps keeps its id
  // through overlap, where centroid matching alone would lose it
  const int64_t n = 48;
  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 2;

  auto eta = torch::zeros({n, n, 2}, floatOpts());
  eta.index_put_({torch::indexing::Slice(10, 14), torch::indexing::Slice(4, 40), 0}, 1.0);
  eta.index_put_({torch::indexing::Slice(30, 40), torch::indexing::Slice(30, 40), 1}, 1.0);
  int64_t next_id = 0;
  auto res = GrainRemap::runRemapStep(eta, options, {}, {}, &next_id);
  ASSERT_EQ(res.grains.size(), 2u);
  EXPECT_EQ(res.grains[0].persistent_id, 0);
  EXPECT_EQ(res.grains[1].persistent_id, 1);
  EXPECT_EQ(next_id, 2);

  // the bar retracts to its right end (centroid moves by 13 cells), the block
  // vanishes, and a new grain nucleates elsewhere
  auto eta2 = torch::zeros({n, n, 2}, floatOpts());
  eta2.index_put_({torch::indexing::Slice(10, 14), torch::indexing::Slice(30, 40), 0}, 1.0);
  eta2.index_put_({torch::indexing::Slice(40, 44), torch::indexing::Slice(4, 8), 1}, 1.0);

  auto centroid_only = GrainRemap::runRemapStep(eta2, options, res.grains);
  EXPECT_NE(centroid_only.grains[0].persistent_id, 0);

  auto res2 = GrainRemap::runRemapStep(eta2, options, res.grains, res.persistent_ids, &next_id);
  ASSERT_EQ(res2.grains.size(), 2u);
  EXPECT_EQ(res2.grains[0].persistent_id, 0);
  EXPECT_EQ(res2.grains[1].persistent_id, 2);
  EXPECT_EQ(next_id, 3);
  EXPECT_EQ(res2.persistent_ids.index({12, 35}).item<int64_t>(), 0);
  EXPECT_EQ(res2.persistent_ids.index({42, 6}).item<int64_t>(), 2);
  ASSERT_EQ(res2.events.size(), 2u);

  // a user supplied id map seeds the ids of the first step
  auto map = torch::full({n, n}, -1, floatOpts().dtype(torch::kInt64));
  map.index_put_({torch::indexing::Slice(0, 24)}, 17);
  map.index_put_({torch::indexing::Slice(24, n)}, 4);
  int64_t seeded_next = 0;
  auto seeded = GrainRemap::runRemapStep(eta, options, {}, map, &seeded_next);
  ASSERT_EQ(seeded.grains.size(), 2u);
  EXPECT_EQ(seeded.grains[0].persistent_id, 17);
  EXPECT_EQ(seeded.grains[1].persistent_id, 4);
  EXPECT_EQ(seeded_next, 18);
}

TEST(GrainRemap, int32IdStackMatchesInt64)
{
  // dense stripes (remap through a thin grain) with both stack types
  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 6;

  auto eta64 = makeStripes(8, 64, 3, {-20, 22, 26, 44, 90}, {0, 1, 0, 1});
  auto eta32 = eta64.clone();

  // int32 is the default
  const auto res32 = GrainRemap::runRemapStep(eta32, options, {});
  options.stack_dtype = torch::kInt64;
  const auto res64 = GrainRemap::runRemapStep(eta64, options, {});

  EXPECT_EQ(res64.id_stack.scalar_type(), torch::kInt64);
  EXPECT_EQ(res32.id_stack.scalar_type(), torch::kInt32);
  EXPECT_FALSE(res32.remapped_grains.empty());
  EXPECT_EQ(res32.remapped_grains, res64.remapped_grains);
  EXPECT_TRUE(torch::equal(eta32, eta64));
  EXPECT_TRUE(torch::equal(res32.id_stack.to(torch::kInt64), res64.id_stack));
  ASSERT_EQ(res32.grains.size(), res64.grains.size());
  for (std::size_t i = 0; i < res32.grains.size(); ++i)
    EXPECT_EQ(res32.grains[i].new_color, res64.grains[i].new_color);

  // the building blocks keep the type of the stack
  auto ids = torch::full({1, 12}, -1, floatOpts().dtype(torch::kInt64));
  ids.index_put_({0, torch::indexing::Slice(0, 5)}, 0);
  ids.index_put_({0, torch::indexing::Slice(8, 12)}, 1);
  auto stack = GrainRemap::stackColorLabels(ids, {0, 0}, 2, torch::kInt32);
  EXPECT_EQ(stack.scalar_type(), torch::kInt32);
  auto expanded = GrainRemap::expandLabels(stack, 2, no_wrap, 2);
  EXPECT_EQ(expanded.scalar_type(), torch::kInt32);
  EXPECT_EQ(GrainRemap::remapIdStack(expanded, {1, 0}).scalar_type(), torch::kInt32);
  auto mapped = GrainRemap::applyLabelMapStack(expanded, {70, 900});
  EXPECT_EQ(mapped.scalar_type(), torch::kInt32);
  EXPECT_EQ(mapped.index({0, 0, 0}).item<int64_t>(), 70);
  EXPECT_EQ(mapped.index({0, 11, 0}).item<int64_t>(), 900);
  EXPECT_EQ(mapped.index({0, 0, 1}).item<int64_t>(), -1);
  EXPECT_EQ(GrainRemap::proximityPairs(ids, expanded, 2, 2, no_wrap).size(), 1u);
}

TEST(GrainRemap, remapStepSeparatesCloseGrains)
{
  const int64_t n = 64;
  auto eta = torch::zeros({n, n, 2}, floatOpts());
  // two grains on color 0 close to each other, one far grain on color 1
  addDisk(eta, 32, 16, 2.0, 0);
  addDisk(eta, 32, 28, 2.0, 0);
  addDisk(eta, 10, 52, 2.0, 1);
  const auto total_before = eta.sum().item<float>();

  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 4;

  auto res = GrainRemap::runRemapStep(eta, options, {});
  ASSERT_EQ(res.grains.size(), 3u);
  EXPECT_TRUE(res.conflicts.empty());
  ASSERT_EQ(res.remapped_grains.size(), 1u);

  // the two close grains must now occupy different order parameters
  std::vector<int> colors;
  for (const auto & g : res.grains)
    if (std::abs(g.centroid[0] - 32) < 2)
      colors.push_back(g.new_color);
  ASSERT_EQ(colors.size(), 2u);
  EXPECT_NE(colors[0], colors[1]);

  // mass conserved by the move
  EXPECT_NEAR(eta.sum().item<float>(), total_before, 1e-3);

  // a second step starting from the remapped field must be a no-op with stable ids
  auto res2 = GrainRemap::runRemapStep(eta, options, res.grains);
  ASSERT_EQ(res2.grains.size(), 3u);
  EXPECT_TRUE(res2.remapped_grains.empty());
  for (std::size_t i = 0; i < res2.grains.size(); ++i)
  {
    // match by centroid proximity
    bool found = false;
    for (std::size_t j = 0; j < res.grains.size(); ++j)
    {
      const double dy = res2.grains[i].centroid[0] - res.grains[j].centroid[0];
      const double dx = res2.grains[i].centroid[1] - res.grains[j].centroid[1];
      if (std::sqrt(dy * dy + dx * dx) < 1.0)
      {
        EXPECT_EQ(res2.grains[i].persistent_id, res.grains[j].persistent_id);
        EXPECT_EQ(res2.grains[i].color, res.grains[j].new_color);
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found);
  }
}

TEST(GrainRemap, remapStepFarGrainsShareOrderParameter)
{
  const int64_t n = 64;
  auto eta = torch::zeros({n, n, 2}, floatOpts());
  // two grains on color 0 far apart: no remap needed
  addDisk(eta, 16, 16, 2.0, 0);
  addDisk(eta, 48, 48, 2.0, 0);
  auto eta_before = eta.clone();

  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 4;

  auto res = GrainRemap::runRemapStep(eta, options, {});
  ASSERT_EQ(res.grains.size(), 2u);
  EXPECT_TRUE(res.remapped_grains.empty());
  // the field is bit-identical (no destructive global rebuild)
  EXPECT_TRUE(torch::equal(eta, eta_before));
}

TEST(GrainRemap, remapStepPeriodicBoundary)
{
  const int64_t n = 48;
  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 3;

  // two grains on color 0 adjacent only across the periodic x boundary
  auto make_eta = [&]()
  {
    auto eta = torch::zeros({n, n, 2}, floatOpts());
    addDisk(eta, 24, 4, 1.5, 0, /*wrap=*/true);
    addDisk(eta, 24, 44, 1.5, 0, /*wrap=*/true);
    return eta;
  };

  // without wrap they are far apart through the interior: no remap
  auto eta_nowrap = make_eta();
  auto res_nowrap = GrainRemap::runRemapStep(eta_nowrap, options, {});
  ASSERT_EQ(res_nowrap.grains.size(), 2u);
  EXPECT_TRUE(res_nowrap.remapped_grains.empty());

  // with periodic wrap they conflict and one moves to the free order parameter
  options.wrap = wrap_x;
  auto eta_wrap = make_eta();
  auto res_wrap = GrainRemap::runRemapStep(eta_wrap, options, {});
  ASSERT_EQ(res_wrap.grains.size(), 2u);
  ASSERT_EQ(res_wrap.remapped_grains.size(), 1u);
  EXPECT_NE(res_wrap.grains[0].new_color, res_wrap.grains[1].new_color);
}

TEST(GrainRemap, remapStepWrapSpanningGrain)
{
  const int64_t n = 48;
  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 2;
  options.wrap = wrap_xy;

  // one grain centered on the periodic boundary must be detected as a single
  // grain with the correct wrapped centroid
  auto eta = torch::zeros({n, n, 2}, floatOpts());
  addDisk(eta, 24, 0, 2.0, 0, /*wrap=*/true);

  auto res = GrainRemap::runRemapStep(eta, options, {});
  ASSERT_EQ(res.grains.size(), 1u);
  EXPECT_NEAR(res.grains[0].centroid[0], 24.0, 0.1);
  const double cx = res.grains[0].centroid[1];
  EXPECT_TRUE(cx < 0.1 || cx > n - 0.1) << "wrapped centroid was " << cx;
}

TEST(GrainRemap, remapStep3D)
{
  const int64_t n = 32;
  auto eta = torch::zeros({n, n, n, 3}, floatOpts());

  auto addBlob = [&](float cz, float cy, float cx, float sigma, int color)
  {
    auto z = torch::arange(n, eta.options());
    auto grids = torch::meshgrid({z, z, z}, "ij");
    auto dz = grids[0] - cz;
    auto dy = grids[1] - cy;
    auto dx = grids[2] - cx;
    auto val = torch::exp(-(dz * dz + dy * dy + dx * dx) / (2.0f * sigma * sigma));
    eta.select(-1, color).copy_(torch::maximum(val, eta.select(-1, color)));
  };

  // two close blobs on color 0, far blobs on colors 1 and 2
  addBlob(16, 16, 10, 1.5, 0);
  addBlob(16, 16, 18, 1.5, 0);
  addBlob(8, 8, 26, 1.5, 1);
  addBlob(26, 26, 6, 1.5, 2);
  const auto total_before = eta.sum().item<float>();

  GrainRemap::GrainRemapOptions options;
  options.threshold = 0.1;
  options.halo_width = 3;
  options.connectivity = 26;

  auto res = GrainRemap::runRemapStep(eta, options, {});
  ASSERT_EQ(res.grains.size(), 4u);
  ASSERT_EQ(res.remapped_grains.size(), 1u);
  EXPECT_TRUE(res.conflicts.empty());
  EXPECT_NEAR(eta.sum().item<float>(), total_before, 1e-2);

  // the two close blobs now live on different order parameters
  std::vector<int> colors;
  for (const auto & g : res.grains)
    if (std::abs(g.centroid[0] - 16) < 2 && std::abs(g.centroid[1] - 16) < 2)
      colors.push_back(g.new_color);
  ASSERT_EQ(colors.size(), 2u);
  EXPECT_NE(colors[0], colors[1]);
}
