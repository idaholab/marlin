/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "Lattice.h"
#include "libmesh/int_range.h"

namespace
{
template <typename T>
std::vector<T>
toHost(const torch::Tensor & t)
{
  if (!t.defined())
    return {};

  const auto c = t.to(torch::kCPU).to(c10::CppTypeToScalarType<T>::value).contiguous();
  const auto * data = c.template data_ptr<T>();
  return std::vector<T>(data, data + c.numel());
}
}

InputParameters
Lattice::validParams()
{
  InputParameters params = MooseObject::validParams();
  params.addClassDescription("Lattice Boltzmann lattice (velocity set).");
  params.registerBase("Lattice");
  return params;
}

Lattice::Lattice(const InputParameters & parameters) : MooseObject(parameters) {}

const Lattice::HostTables &
Lattice::host() const
{
  if (!_host)
    _host = HostTables{toHost<int64_t>(_ex),
                       toHost<int64_t>(_ey),
                       toHost<int64_t>(_ez),
                       toHost<int64_t>(_op),
                       toHost<int64_t>(_left),
                       toHost<int64_t>(_right),
                       toHost<int64_t>(_bottom),
                       toHost<int64_t>(_top),
                       toHost<int64_t>(_front),
                       toHost<int64_t>(_back),
                       toHost<Real>(_weights)};
  return *_host;
}

Stencil
Lattice::isotropicGradientStencil(unsigned int dim, unsigned int axis) const
{
  const auto & h = host();
  return isotropicGradientStencil({h.ex, h.ey, h.ez}, h.weights, dim, axis);
}

Stencil
Lattice::isotropicLaplacianStencil(unsigned int dim) const
{
  const auto & h = host();
  return isotropicLaplacianStencil({h.ex, h.ey, h.ez}, h.weights, dim);
}

Stencil
Lattice::isotropicGradientStencil(const std::array<std::vector<int64_t>, 3> & e,
                                  const std::vector<Real> & weights,
                                  unsigned int dim,
                                  unsigned int axis)
{
  if (axis >= dim)
    ::mooseError("Lattice::isotropicGradientStencil: axis ", axis, " on a ", dim, "D grid.");
  Stencil stencil(dim);
  for (const auto i : index_range(weights))
  {
    // a direction with a component on an axis beyond dim does not belong to this grid
    if (dim < 3 && e[2][i] != 0)
      continue;
    if (e[axis][i] == 0)
      continue;
    std::vector<int> offset(dim);
    for (const auto d : make_range(dim))
      offset[d] = int(e[d][i]);
    stencil.add(offset, weights[i] * Real(e[axis][i]) / cs2());
  }
  return stencil;
}

Stencil
Lattice::isotropicLaplacianStencil(const std::array<std::vector<int64_t>, 3> & e,
                                   const std::vector<Real> & weights,
                                   unsigned int dim)
{
  Stencil stencil(dim);
  Real center = 0.0;
  Real sum_w = 0.0;
  for (const auto i : index_range(weights))
  {
    if (dim < 3 && e[2][i] != 0)
      continue;
    sum_w += weights[i];
    bool is_center = true;
    std::vector<int> offset(dim);
    for (const auto d : make_range(dim))
    {
      offset[d] = int(e[d][i]);
      is_center = is_center && offset[d] == 0;
    }
    if (is_center)
      center += weights[i];
    else
      stencil.add(offset, 2.0 * weights[i] / cs2());
  }
  stencil.add(std::vector<int>(dim, 0), 2.0 * (center - sum_w) / cs2());
  return stencil;
}
