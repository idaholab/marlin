/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "MooseObjectUnitTest.h"
#include "Lattice.h"

#include "libmesh/int_range.h"

// The pointwise kernels of a Lattice (equilibria, force projection, incoming directions), on
// the real D2Q9, D3Q19 and D3Q27 objects, checked against the per-direction formulas and
// against the moments an equilibrium must reproduce.
class LatticeKernelsTest : public MooseObjectUnitTest
{
public:
  LatticeKernelsTest() : MooseObjectUnitTest("MarlinApp") {}

protected:
  std::shared_ptr<Lattice> lattice(const std::string & type)
  {
    auto params = _factory.getValidParams(type);
    return _factory.create<Lattice>(type, type, params, 0);
  }

  const std::vector<std::string> _types = {"LBMD2Q9", "LBMD3Q19", "LBMD3Q27"};

  /// the lattice tensors live on the app's device and precision (MPS: single); inputs are made
  /// there and results are compared in double on the CPU, to a tolerance of a few ulp
  static torch::TensorOptions options(const Lattice & lat) { return lat._weights.options(); }
  static Real tol(const Lattice & lat)
  {
    return lat._weights.scalar_type() == torch::kFloat64 ? 1e-14 : 1e-6;
  }
  static torch::Tensor cpu(const torch::Tensor & t) { return t.cpu().to(torch::kFloat64); }

  /// a few nodes of velocities (|u| < 0.1, nonzero in every component) and densities
  static torch::Tensor velocities(const Lattice & lat)
  {
    auto u = torch::tensor({0.05, -0.03, 0.02, -0.07, 0.04, 0.01, 0.0, 0.0, 0.0, 0.08, 0.06, -0.09},
                           torch::kFloat64)
                 .view({4, 3});
    return u.slice(1, 0, lat.dim()).contiguous().to(options(lat).dtype()).to(options(lat).device());
  }
  static torch::Tensor densities(const Lattice & lat)
  {
    return torch::tensor({1.0, 0.9, 1.2, 1.05}, torch::kFloat64)
        .to(options(lat).dtype())
        .to(options(lat).device());
  }
};

TEST_F(LatticeKernelsTest, VelocitiesAndForceProjection)
{
  for (const auto & type : _types)
  {
    const auto lat = lattice(type);
    const auto & h = lat->host();
    const auto E = cpu(lat->velocities());
    const auto P = cpu(lat->forceProjection());
    ASSERT_EQ(E.size(0), lat->_q) << type;
    ASSERT_EQ(E.size(1), lat->dim()) << type;
    ASSERT_EQ(P.size(0), lat->dim()) << type;
    ASSERT_EQ(P.size(1), lat->_q) << type;

    const std::array<const std::vector<int64_t> *, 3> e = {&h.ex, &h.ey, &h.ez};
    for (const auto i : make_range(lat->_q))
      for (const auto d : make_range(lat->dim()))
      {
        EXPECT_EQ(E[i][d].item<double>(), double((*e[d])[i])) << type;
        EXPECT_NEAR(P[d][i].item<double>(), h.weights[i] * (*e[d])[i] / Lattice::cs2(), tol(*lat))
            << type;
      }
  }
}

TEST_F(LatticeKernelsTest, EquilibriumMatchesTheFormulaAndItsMoments)
{
  for (const auto & type : _types)
  {
    const auto lat = lattice(type);
    const auto & h = lat->host();
    const auto dim = lat->dim();
    const auto u_dev = velocities(*lat);
    const auto rho_dev = densities(*lat);
    const auto u = cpu(u_dev);
    const auto rho = cpu(rho_dev);

    const auto feq_dev = lat->equilibrium(rho_dev, u_dev);
    const auto feq = cpu(feq_dev);
    ASSERT_EQ(feq.size(0), 4);
    ASSERT_EQ(feq.size(1), lat->_q);

    const std::array<const std::vector<int64_t> *, 3> e = {&h.ex, &h.ey, &h.ez};
    const auto cs2 = Lattice::cs2();
    for (const auto n : make_range(4))
    {
      Real usqr = 0;
      for (const auto d : make_range(dim))
        usqr += std::pow(u[n][d].item<double>(), 2);

      Real mass = 0;
      std::vector<Real> momentum(dim, 0.0);
      for (const auto i : make_range(lat->_q))
      {
        Real eu = 0;
        for (const auto d : make_range(dim))
          eu += (*e[d])[i] * u[n][d].item<double>();
        const auto expected = h.weights[i] * rho[n].item<double>() *
                              (1 + eu / cs2 + eu * eu / (2 * cs2 * cs2) - usqr / (2 * cs2));
        const auto f = feq[n][i].item<double>();
        EXPECT_NEAR(f, expected, tol(*lat)) << type << " node " << n << " direction " << i;
        mass += f;
        for (const auto d : make_range(dim))
          momentum[d] += f * (*e[d])[i];
      }
      // the equilibrium carries the density and the momentum exactly
      EXPECT_NEAR(mass, rho[n].item<double>(), tol(*lat)) << type;
      for (const auto d : make_range(dim))
        EXPECT_NEAR(momentum[d], rho[n].item<double>() * u[n][d].item<double>(), tol(*lat)) << type;
    }

    // undefined rho means rho = 1, and the in-place form writes the same values
    auto out = torch::empty_like(feq_dev);
    lat->equilibrium(torch::Tensor(), u_dev, out);
    EXPECT_TRUE(torch::allclose(cpu(out) * rho.unsqueeze(1), feq, 0, tol(*lat))) << type;

    // a velocity with extra trailing components uses only the first dim
    auto u_wide = torch::cat({u_dev, torch::ones({4, 3 - dim + 1}, u_dev.options())}, 1);
    EXPECT_TRUE(torch::equal(lat->equilibrium(rho_dev, u_wide), feq_dev)) << type;
  }
}

TEST_F(LatticeKernelsTest, FirstOrderEquilibrium)
{
  for (const auto & type : _types)
  {
    const auto lat = lattice(type);
    const auto & h = lat->host();
    const auto dim = lat->dim();
    const auto u_dev = velocities(*lat);
    const auto phi_dev = densities(*lat);
    const auto u = cpu(u_dev);
    const auto phi = cpu(phi_dev);

    auto out_dev = torch::empty({4, lat->_q}, options(*lat));
    lat->firstOrderEquilibrium(phi_dev, u_dev, out_dev);
    const auto out = cpu(out_dev);

    const std::array<const std::vector<int64_t> *, 3> e = {&h.ex, &h.ey, &h.ez};
    for (const auto n : make_range(4))
    {
      Real zeroth = 0;
      for (const auto i : make_range(lat->_q))
      {
        Real eu = 0;
        for (const auto d : make_range(dim))
          eu += (*e[d])[i] * u[n][d].item<double>();
        EXPECT_NEAR(out[n][i].item<double>(),
                    h.weights[i] * phi[n].item<double>() * (1 + eu / Lattice::cs2()),
                    tol(*lat))
            << type;
        zeroth += out[n][i].item<double>();
      }
      EXPECT_NEAR(zeroth, phi[n].item<double>(), tol(*lat)) << type;
    }
  }
}

TEST_F(LatticeKernelsTest, IncomingDirectionsPointIntoTheDomain)
{
  const std::array<DomainFace, 6> faces = {DomainFace::LEFT,
                                           DomainFace::RIGHT,
                                           DomainFace::BOTTOM,
                                           DomainFace::TOP,
                                           DomainFace::FRONT,
                                           DomainFace::BACK};
  for (const auto & type : _types)
  {
    const auto lat = lattice(type);
    const auto & h = lat->host();
    const std::array<const std::vector<int64_t> *, 3> e = {&h.ex, &h.ey, &h.ez};

    for (const auto face : faces)
    {
      const auto axis = faceAxis(face);
      const auto incoming = lat->incoming(face);
      const Lattice::Incoming in{incoming.dirs.cpu(), incoming.opposite.cpu()};
      ASSERT_EQ(in.dirs.numel(), in.opposite.numel());

      // a lattice with no velocities along the axis (D2Q9 in z) has none, and the empty tensors
      // are defined
      if (axis >= lat->dim())
      {
        EXPECT_TRUE(in.dirs.defined());
        EXPECT_EQ(in.dirs.numel(), 0) << type;
        continue;
      }

      // the incoming directions are all with e_axis pointing into the domain, and their
      // opposites
      const int64_t inward = isUpperFace(face) ? -1 : 1;
      std::size_t expected = 0;
      for (const auto i : make_range(lat->_q))
        expected += (*e[axis])[i] == inward;
      ASSERT_EQ(std::size_t(in.dirs.numel()), expected) << type;
      for (const auto k : make_range(in.dirs.numel()))
      {
        const auto i = in.dirs[k].item<int64_t>();
        const auto o = in.opposite[k].item<int64_t>();
        EXPECT_EQ((*e[axis])[i], inward) << type;
        EXPECT_EQ(o, h.op[i]) << type;
      }
    }
  }
}
