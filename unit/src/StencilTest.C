/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Stencil.h"
#include "gtest/gtest.h"

#include "libmesh/int_range.h"

#include <map>

namespace
{
std::map<std::vector<int>, Real>
byOffset(const Stencil & stencil)
{
  std::map<std::vector<int>, Real> result;
  for (const auto & entry : stencil)
    result[entry.offset] += entry.coefficient;
  return result;
}
}

TEST(StencilTest, AddAndQueries)
{
  Stencil s(2);
  EXPECT_TRUE(s.empty());
  EXPECT_EQ(s.radius(), 0u);
  s.add({0, 0}, -4.0);
  s.add({1, 0}, 1.0);
  s.add({0, -2}, 1.0);
  EXPECT_EQ(s.size(), 3u);
  EXPECT_EQ(s.dim(), 2u);
  EXPECT_EQ(s.radius(), 2u);
  EXPECT_FALSE(s.isBox());
  EXPECT_FALSE(s.hasFields());
  s.add({1, 1}, 0.5);
  EXPECT_TRUE(s.isBox());
  const auto offsets = s.offsets();
  ASSERT_EQ(offsets.size(), 4u);
  EXPECT_EQ(offsets[2], (std::vector<int>{0, -2}));
}

TEST(StencilTest, AddRejectsWrongDimension)
{
  Stencil s(2);
  EXPECT_ANY_THROW(s.add({1}, 1.0));
}

TEST(StencilTest, SumConcatenatesAndAdoptsDimension)
{
  Stencil sum;
  sum += Stencil::pointStencil(3, 2.0);
  EXPECT_EQ(sum.dim(), 3u);
  sum += Stencil::centralLaplacianStencil(3, 3, {1.0, 1.0, 1.0}, 1.0);
  EXPECT_EQ(sum.size(), 1u + 9u);
  EXPECT_NEAR(byOffset(sum).at({0, 0, 0}), 2.0 - 6.0, 1e-14);

  Stencil two_d(2);
  EXPECT_ANY_THROW(two_d += Stencil::pointStencil(3, 1.0));
}

TEST(StencilTest, EqualityIsOrderedAndComparesFields)
{
  Stencil a(1), b(1);
  a.add({-1}, 1.0);
  a.add({1}, 1.0);
  b.add({1}, 1.0);
  b.add({-1}, 1.0);
  EXPECT_FALSE(a == b);
  EXPECT_TRUE(a == a.scaled(1.0));
  EXPECT_FALSE(a == a.scaled(2.0));

  Stencil f(1), g(1);
  f.add({0}, 1.0, torch::ones({4}, torch::kFloat64));
  g.add({0}, 1.0, torch::ones({4}, torch::kFloat64));
  EXPECT_TRUE(f == g);
  Stencil h(1);
  h.add({0}, 1.0, 2.0 * torch::ones({4}, torch::kFloat64));
  EXPECT_FALSE(f == h);
  EXPECT_TRUE(f.hasFields());
  EXPECT_FALSE(f.withoutFields().hasFields());
  EXPECT_FALSE(f == f.withoutFields());

  // a default stencil (e.g. nothing assembled yet) differs from any real one
  EXPECT_FALSE(Stencil() == Stencil::pointStencil(1, 0.0));
}

TEST(StencilTest, CentralLaplacianOrderAndCoefficients)
{
  const auto three = Stencil::centralLaplacianStencil(2, 3, {0.5, 2.0}, -1.5);
  ASSERT_EQ(three.size(), 6u);
  // per axis 0, +1, -1
  EXPECT_EQ(three[0].offset, (std::vector<int>{0, 0}));
  EXPECT_EQ(three[1].offset, (std::vector<int>{1, 0}));
  EXPECT_EQ(three[2].offset, (std::vector<int>{-1, 0}));
  EXPECT_EQ(three[3].offset, (std::vector<int>{0, 0}));
  EXPECT_EQ(three[4].offset, (std::vector<int>{0, 1}));
  EXPECT_NEAR(three[1].coefficient, -1.5 / 0.25, 1e-14);
  EXPECT_NEAR(three[4].coefficient, -1.5 / 4.0, 1e-14);

  const auto five = Stencil::centralLaplacianStencil(1, 5, {1.0}, 1.0);
  ASSERT_EQ(five.size(), 5u);
  EXPECT_EQ(five.radius(), 2u);
  EXPECT_NEAR(byOffset(five).at({0}), -2.5, 1e-14);
  EXPECT_NEAR(byOffset(five).at({2}), -1.0 / 12.0, 1e-14);

  EXPECT_ANY_THROW(Stencil::centralLaplacianStencil(1, 4, {1.0}, 1.0));
}

TEST(StencilTest, ComposeGivesThe13PointBiharmonic)
{
  const auto lap = Stencil::centralLaplacianStencil(2, 3, {1.0, 1.0}, 1.0);
  const auto bih = lap.compose(lap);
  ASSERT_EQ(bih.size(), 13u);
  const auto c = byOffset(bih);
  EXPECT_NEAR(c.at({0, 0}), 20.0, 1e-12);
  EXPECT_NEAR(c.at({1, 0}), -8.0, 1e-12);
  EXPECT_NEAR(c.at({1, 1}), 2.0, 1e-12);
  EXPECT_NEAR(c.at({0, -2}), 1.0, 1e-12);
  EXPECT_EQ(bih.radius(), 2u);
  EXPECT_TRUE(bih.isBox());

  Stencil with_field(2);
  with_field.add({0, 0}, 1.0, torch::ones({2, 2}, torch::kFloat64));
  EXPECT_ANY_THROW(lap.compose(with_field));
}

TEST(StencilTest, DenseKernelPlacesOffsets)
{
  Stencil s(2);
  s.add({0, 0}, -4.0);
  s.add({1, 0}, 1.0);
  s.add({0, -1}, 2.0);
  s.add({0, -1}, 0.5); // summed
  const auto k = s.denseKernelWeights(torch::TensorOptions().dtype(torch::kFloat64));
  ASSERT_EQ(k.sizes(), (std::vector<int64_t>{3, 3}));
  EXPECT_DOUBLE_EQ(k[1][1].item<double>(), -4.0);
  EXPECT_DOUBLE_EQ(k[2][1].item<double>(), 1.0);
  EXPECT_DOUBLE_EQ(k[1][0].item<double>(), 2.5);
  EXPECT_DOUBLE_EQ(k.sum().item<double>(), -0.5);
}
