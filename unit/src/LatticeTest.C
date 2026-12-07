/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Lattice.h"
#include "StencilKernel.h"
#include "gtest/gtest.h"

#include "libmesh/int_range.h"

#include <cmath>
#include <map>

// The lattice tables below are copies of LBMD2Q9.C, LBMD3Q19.C and LBMD3Q27.C (a Lattice is a
// MooseObject and cannot be built here). The tests check the stencils a lattice derives:
// moment identities of the weights, and exactness of the isotropic gradient and Laplacian on
// polynomials they must reproduce.
namespace
{
struct Table
{
  std::string name;
  unsigned int dim;
  std::array<std::vector<int64_t>, 3> e;
  std::vector<Real> w;
};

Table
d2q9()
{
  return {"D2Q9",
          2,
          {{{0, 1, 0, -1, 0, 1, -1, -1, 1},
            {0, 0, 1, 0, -1, 1, 1, -1, -1},
            std::vector<int64_t>(9, 0)}},
          {4.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 9, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36}};
}

Table
d3q19()
{
  return {"D3Q19",
          3,
          {{{0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1},
            {0, 0, 0, 1, -1, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 1, -1, 1, -1},
            {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0}}},
          {1.0 / 3,
           1.0 / 18,
           1.0 / 18,
           1.0 / 18,
           1.0 / 18,
           1.0 / 18,
           1.0 / 18,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36,
           1.0 / 36}};
}

Table
d3q27()
{
  std::vector<Real> w{8.0 / 27};
  w.insert(w.end(), 6, 2.0 / 27);
  w.insert(w.end(), 12, 1.0 / 54);
  w.insert(w.end(), 8, 1.0 / 216);
  return {
      "D3Q27",
      3,
      {{{0, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1},
        {0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1},
        {0,  0, 0,  0, 0,  1, -1, 0,  0,  0, 0, 1,  -1, 1,
         -1, 1, -1, 1, -1, 1, 1,  -1, -1, 1, 1, -1, -1}}},
      w};
}

std::vector<Table>
tables()
{
  return {d2q9(), d3q19(), d3q27()};
}

/// sum_e c_e p(o_e) for a polynomial p of the offset (the stencil applied at x = 0)
template <typename P>
Real
applyAtOrigin(const Stencil & s, P p)
{
  Real total = 0.0;
  for (const auto & entry : s)
    total += entry.coefficient * p(entry.offset);
  return total;
}
}

TEST(LatticeTest, WeightMoments)
{
  for (const auto & t : tables())
  {
    Real sum = 0.0;
    std::array<std::array<Real, 3>, 3> second{};
    for (const auto i : index_range(t.w))
    {
      sum += t.w[i];
      for (const auto a : make_range(3))
        for (const auto b : make_range(3))
          second[a][b] += t.w[i] * t.e[a][i] * t.e[b][i];
    }
    EXPECT_NEAR(sum, 1.0, 1e-14) << t.name;
    for (const auto a : make_range(t.dim))
      for (const auto b : make_range(t.dim))
        EXPECT_NEAR(second[a][b], a == b ? Lattice::cs2() : 0.0, 1e-14) << t.name;
  }
}

TEST(LatticeTest, IsotropicGradientIsExactOnLinearAndQuadraticFields)
{
  for (const auto & t : tables())
    for (const auto axis : make_range(t.dim))
    {
      const auto g = Lattice::isotropicGradientStencil(t.e, t.w, t.dim, axis);
      // only directions with a component along axis
      for (const auto & entry : g)
        EXPECT_NE(entry.offset[axis], 0) << t.name;
      for (const auto b : make_range(t.dim))
      {
        // d(x_b)/dx_axis = delta
        EXPECT_NEAR(applyAtOrigin(g, [&](const auto & o) { return Real(o[b]); }),
                    b == axis ? 1.0 : 0.0,
                    1e-14)
            << t.name;
        // the derivative of a quadratic vanishes at 0 (symmetric lattice)
        EXPECT_NEAR(applyAtOrigin(g, [&](const auto & o) { return Real(o[b] * o[b]); }), 0.0, 1e-14)
            << t.name;
      }
    }
}

TEST(LatticeTest, IsotropicLaplacianIsExactOnQuadratics)
{
  for (const auto & t : tables())
  {
    const auto L = Lattice::isotropicLaplacianStencil(t.e, t.w, t.dim);
    // one entry per direction, the rest weight folded into the center
    EXPECT_EQ(L.size(), t.w.size()) << t.name;
    EXPECT_NEAR(applyAtOrigin(L, [](const auto &) { return 1.0; }), 0.0, 1e-13) << t.name;
    for (const auto a : make_range(t.dim))
      for (const auto b : make_range(t.dim))
        // lap(x_a x_b) = 2 delta_ab
        EXPECT_NEAR(applyAtOrigin(L, [&](const auto & o) { return Real(o[a] * o[b]); }),
                    a == b ? 2.0 : 0.0,
                    1e-13)
            << t.name;
  }
}

TEST(LatticeTest, D2Q9LaplacianIsTheIsotropicNinePointStencil)
{
  const auto t = d2q9();
  const auto L = Lattice::isotropicLaplacianStencil(t.e, t.w, 2);
  std::map<std::vector<int>, Real> c;
  for (const auto & entry : L)
    c[entry.offset] += entry.coefficient;
  EXPECT_NEAR(c.at({0, 0}), -10.0 / 3.0, 1e-14);
  EXPECT_NEAR(c.at({1, 0}), 2.0 / 3.0, 1e-14);
  EXPECT_NEAR(c.at({1, 1}), 1.0 / 6.0, 1e-14);
}

TEST(LatticeTest, KernelMatchesAnalyticGradientOfSmoothField)
{
  // the gradient of a periodic field on a fine grid: second-order accurate for every lattice
  const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
  for (const auto & t : tables())
    for (const auto method :
         {StencilKernel::Method::CONVOLUTION, StencilKernel::Method::SHIFTED_SUM})
    {
      const int64_t n = 32;
      const Real h = 2.0 * M_PI / n;
      std::vector<int64_t> shape(t.dim, n + 2);
      const auto x = (torch::arange(-1, n + 1, f64) * h);
      // phi = sin(x) + cos(2 y) (+ sin(z)), with one ghost layer of the periodic field
      torch::Tensor phi, dphi;
      if (t.dim == 2)
      {
        auto X = x.view({-1, 1}), Y = x.view({1, -1});
        phi = torch::sin(X) + torch::cos(2 * Y);
        dphi = torch::cos(X).expand({n + 2, n + 2});
      }
      else
      {
        auto X = x.view({-1, 1, 1}), Y = x.view({1, -1, 1}), Z = x.view({1, 1, -1});
        phi = torch::sin(X) + torch::cos(2 * Y) + torch::sin(Z);
        dphi = torch::cos(X).expand({n + 2, n + 2, n + 2});
      }
      std::vector<Stencil> channels;
      for (const auto axis : make_range(t.dim))
        channels.push_back(
            Lattice::isotropicGradientStencil(t.e, t.w, t.dim, axis).scaled(1.0 / h));
      const auto grad = StencilKernel(channels, method, f64).apply(phi, 1);
      auto exact = dphi;
      for (const auto d : make_range(t.dim))
        exact = exact.narrow(d, 1, n);
      const auto err = (grad.select(-1, 0) - exact).abs().max().item<double>();
      EXPECT_LT(err, 0.02) << t.name;
    }
}
