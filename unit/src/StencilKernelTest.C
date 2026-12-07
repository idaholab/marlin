/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "StencilKernel.h"
#include "gtest/gtest.h"

#include "libmesh/int_range.h"

namespace
{
const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);

/// out[x] = sum_e c_e field_e(x) in[x + o_e] by explicit shifted views (the reference)
torch::Tensor
reference(const Stencil & stencil, const torch::Tensor & in, int64_t halo)
{
  const auto dim = stencil.dim();
  torch::Tensor out;
  for (const auto & entry : stencil)
  {
    auto view = in;
    for (const auto d : make_range(dim))
      view = view.narrow(d, halo + entry.offset[d], in.size(d) - 2 * halo);
    auto term = entry.coefficient * view;
    if (entry.field.defined())
      term = term * entry.field;
    out = out.defined() ? out + term : term;
  }
  return out;
}

/// a box stencil with distinct coefficients on every offset of radius r
Stencil
boxStencil(unsigned int dim, int r, Real scale)
{
  Stencil s(dim);
  std::vector<int> o(dim, -r);
  int n = 0;
  while (true)
  {
    s.add(o, scale * (1.0 + 0.37 * n) * (n % 2 == 0 ? 1.0 : -0.6));
    ++n;
    unsigned int d = 0;
    while (d < dim && ++o[d] > r)
      o[d++] = -r;
    if (d == dim)
      break;
  }
  return s;
}

std::vector<int64_t>
ghostedShape(unsigned int dim, int64_t halo)
{
  const std::vector<int64_t> owned{7, 5, 6};
  std::vector<int64_t> shape;
  for (const auto d : make_range(dim))
    shape.push_back(owned[d] + 2 * halo);
  return shape;
}

using Method = StencilKernel::Method;
}

TEST(StencilKernelTest, MatchesReferenceAllDimsMethodsAndHalos)
{
  torch::manual_seed(3);
  for (const unsigned int dim : {1u, 2u, 3u})
    for (const auto method : {Method::CONVOLUTION, Method::SHIFTED_SUM})
      for (const int r : {1, 2})
        for (const int64_t extra : {0, 1})
        {
          const auto stencil = boxStencil(dim, r, 0.5);
          const int64_t halo = r + extra;
          const auto in = torch::rand(ghostedShape(dim, halo), f64);
          const StencilKernel kernel(stencil, method, f64);
          EXPECT_EQ(kernel.radius(), unsigned(r));
          const auto out = kernel.apply(in, halo);
          const auto ref = reference(stencil, in, halo);
          EXPECT_TRUE(torch::allclose(out, ref, 1e-12, 1e-12))
              << "dim " << dim << " method " << int(method) << " r " << r << " halo " << halo;
        }
}

TEST(StencilKernelTest, ConvolutionEqualsShiftedSum)
{
  torch::manual_seed(4);
  for (const unsigned int dim : {1u, 2u, 3u})
  {
    const auto stencil = Stencil::centralLaplacianStencil(dim, 5, {0.1, 0.2, 0.3}, -2.0);
    const auto in = torch::rand(ghostedShape(dim, 2), f64);
    const auto conv = StencilKernel(stencil, Method::CONVOLUTION, f64).apply(in, 2);
    const auto sum = StencilKernel(stencil, Method::SHIFTED_SUM, f64).apply(in, 2);
    EXPECT_TRUE(torch::allclose(conv, sum, 1e-12, 1e-10)) << "dim " << dim;
  }
}

TEST(StencilKernelTest, MultiChannelWritesTrailingAxis)
{
  torch::manual_seed(5);
  for (const unsigned int dim : {2u, 3u})
    for (const auto method : {Method::CONVOLUTION, Method::SHIFTED_SUM})
    {
      // channels of different radius: a gradient per axis plus a wide Laplacian
      std::vector<Stencil> channels;
      for (const auto axis : make_range(dim))
      {
        Stencil g(dim);
        std::vector<int> plus(dim, 0), minus(dim, 0);
        plus[axis] = 1;
        minus[axis] = -1;
        g.add(plus, 0.5);
        g.add(minus, -0.5);
        channels.push_back(g);
      }
      channels.push_back(Stencil::centralLaplacianStencil(dim, 5, {1.0, 1.0, 1.0}, 1.0));

      const int64_t halo = 2;
      const auto in = torch::rand(ghostedShape(dim, halo), f64);
      const StencilKernel kernel(channels, method, f64);
      const auto out = kernel.apply(in, halo);
      ASSERT_EQ(out.size(-1), int64_t(channels.size()));
      for (const auto c : index_range(channels))
        EXPECT_TRUE(
            torch::allclose(out.select(-1, c), reference(channels[c], in, halo), 1e-12, 1e-12))
            << "dim " << dim << " method " << int(method) << " channel " << c;
    }
}

TEST(StencilKernelTest, FieldsNeedShiftedSum)
{
  torch::manual_seed(6);
  const unsigned int dim = 2;
  const int64_t halo = 1;
  const auto in = torch::rand(ghostedShape(dim, halo), f64);
  const auto owned = reference(Stencil::pointStencil(dim, 1.0), in, halo).sizes().vec();
  Stencil s(dim);
  s.add({0, 0}, -2.0, torch::rand(owned, f64));
  s.add({1, 0}, 1.0, torch::rand(owned, f64));
  s.add({1, 0}, 0.25);
  s.add({0, -1}, 3.0);
  const auto out = StencilKernel(s, Method::SHIFTED_SUM, f64).apply(in, halo);
  EXPECT_TRUE(torch::allclose(out, reference(s, in, halo), 1e-12, 1e-12));
  EXPECT_ANY_THROW(StencilKernel(s, Method::CONVOLUTION, f64));
}

TEST(StencilKernelTest, TrailingUnitAxisAndStridedOutput)
{
  // a 2D LBM-style buffer [Nx+2h, Ny+2h, 1], written into the owned block of a ghosted tensor
  torch::manual_seed(7);
  const int64_t halo = 1;
  const auto stencil = boxStencil(2, 1, 1.0);
  auto shape = ghostedShape(2, halo);
  shape.push_back(1);
  const auto in = torch::rand(shape, f64);
  for (const auto method : {Method::CONVOLUTION, Method::SHIFTED_SUM})
  {
    auto full = torch::full(ghostedShape(2, halo), -7.0, f64);
    auto owned = full.narrow(0, halo, 7).narrow(1, halo, 5);
    StencilKernel(stencil, method, f64).apply(in, halo, owned);
    EXPECT_TRUE(torch::allclose(owned, reference(stencil, in.squeeze(-1), halo), 1e-12, 1e-12));
    // the ghost layers of the output are not written
    EXPECT_DOUBLE_EQ(full[0][0].item<double>(), -7.0);
    EXPECT_DOUBLE_EQ(full[-1][2].item<double>(), -7.0);
  }
}

TEST(StencilKernelTest, RejectsTooFewGhostLayersAndWrongOutput)
{
  const auto stencil = Stencil::centralLaplacianStencil(2, 5, {1.0, 1.0}, 1.0);
  const StencilKernel kernel(stencil, Method::CONVOLUTION, f64);
  const auto in = torch::rand(ghostedShape(2, 1), f64);
  EXPECT_ANY_THROW(kernel.apply(in, 1));
  const auto in2 = torch::rand(ghostedShape(2, 2), f64);
  EXPECT_ANY_THROW(kernel.apply(in2, 2, torch::empty({3, 3}, f64)));
}

TEST(StencilKernelTest, ShiftedInteriorViews)
{
  const auto t = torch::arange(5 * 6, f64).reshape({5, 6});
  const auto v = shiftedInterior(t, 1, {1, -1});
  ASSERT_EQ(v.sizes(), (std::vector<int64_t>{3, 4}));
  EXPECT_DOUBLE_EQ(v[0][0].item<double>(), t[2][0].item<double>());
  const auto w = shiftedInterior(t, 2, 1, 1, 1);
  EXPECT_DOUBLE_EQ(w[0][0].item<double>(), t[1][2].item<double>());
}

TEST(StencilKernelTest, InputOfAnotherDtype)
{
  // a float32 input with float64 weights (e.g. a single precision initial condition on a
  // double precision problem): computed in the input's precision, written with copy semantics
  torch::manual_seed(8);
  const auto f32 = torch::TensorOptions().dtype(torch::kFloat32);
  const auto stencil = Stencil::centralLaplacianStencil(2, 3, {0.1, 0.1}, 1.0);
  const auto in = torch::rand(ghostedShape(2, 1), f32);
  for (const auto method : {Method::CONVOLUTION, Method::SHIFTED_SUM})
  {
    auto out = torch::empty({7, 5}, f64);
    StencilKernel(stencil, method, f64).apply(in, 1, out);
    EXPECT_TRUE(torch::allclose(out, reference(stencil, in.to(torch::kFloat64), 1), 1e-4, 1e-3))
        << int(method);
  }
}
