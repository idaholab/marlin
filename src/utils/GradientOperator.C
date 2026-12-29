/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GradientOperator.h"
#include "DomainAction.h"
#include "MarlinUtils.h"

namespace GradientOperator
{

MooseEnum
options()
{
  return MooseEnum("FOURIER ROTATED", "ROTATED");
}

namespace
{
/// k grid with a trailing component dimension (also in 1D)
torch::Tensor
kGrid(const DomainAction & domain)
{
  const auto & k = domain.getKGrid();
  return domain.getDim() == 1 ? k.unsqueeze(-1) : k;
}
}

torch::Tensor
waveVector(const DomainAction & domain, const MooseEnum & type)
{
  const auto dim = domain.getDim();
  const auto k = kGrid(domain);
  const auto & h = domain.getGridSpacing();
  const auto & n = domain.getGridSize();

  // Nyquist mode of direction d (even grids only), |k_d| h_d = pi. The tolerance only has to
  // separate it from the neighbouring mode, which is 2 pi / n_d away.
  const auto isNyquist = [&](unsigned int d)
  {
    const auto kd = k.select(-1, d);
    if (n[d] % 2 != 0)
      return torch::zeros_like(kd, torch::kBool);
    return torch::abs(kd) * h(d) > libMesh::pi * (1.0 - 1.0 / n[d]);
  };

  if (type == "FOURIER")
  {
    auto nyquist = torch::zeros_like(k.select(-1, 0), torch::kBool);
    for (const auto d : make_range(dim))
      nyquist = nyquist | isNyquist(d);
    return torch::where(nyquist.unsqueeze(-1), torch::zeros_like(k), k);
  }

  // Willot (2015) rotated scheme: q_j = 2/h_j sin(k_j h_j/2) prod_{d!=j} cos(k_d h_d/2)
  std::vector<torch::Tensor> s, c, components;
  for (const auto d : make_range(dim))
  {
    s.push_back(torch::sin(k.select(-1, d) * (h(d) / 2.0)));
    c.push_back(torch::cos(k.select(-1, d) * (h(d) / 2.0)));
  }
  for (const auto j : make_range(dim))
  {
    auto qj = s[j] * (2.0 / h(j));
    for (const auto d : make_range(dim))
      if (d != j)
      {
        // cos(k_d h_d/2) vanishes exactly at the Nyquist mode of direction d; select that mode by
        // its index rather than by magnitude, which would also remove small physical components
        qj = torch::where(isNyquist(d), torch::zeros_like(qj), qj * c[d]);
      }
    components.push_back(qj);
  }
  return torch::stack(components, -1);
}

torch::Tensor
centerToNodePhase(const DomainAction & domain)
{
  const auto k = kGrid(domain);
  const auto & h = domain.getGridSpacing();
  auto phi = torch::zeros_like(k.select(-1, 0));
  for (const auto d : make_range(domain.getDim()))
    phi = phi + k.select(-1, d) * (h(d) / 2.0);
  return torch::polar(torch::ones_like(phi), -phi);
}

}
