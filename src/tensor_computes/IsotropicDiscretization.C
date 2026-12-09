/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "IsotropicDiscretization.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

#include "libmesh/int_range.h"

namespace IsotropicDiscretization
{
void
addParams(InputParameters & params)
{
  params.addParam<MultiMooseEnum>(
      "periodic_axes",
      MultiMooseEnum("X=0 Y=1 Z=2"),
      "Lattice Boltzmann grid: the axes on which the stencil wraps the field periodically. The "
      "faces of the other axes give the field a zero normal gradient, as next to a wall.");
}

unsigned int
ghostLayers(const TensorProblem & problem)
{
  if (const auto * lb = dynamic_cast<const LatticeBoltzmannProblem *>(&problem))
    return lb->getGhostRadius();
  return 1;
}

std::unique_ptr<LatticeFieldPadding>
latticePadding(const MooseObject & object,
               const TensorProblem & problem,
               const DomainAction & domain,
               int64_t halo)
{
  const auto & periodic_axes = object.getParam<MultiMooseEnum>("periodic_axes");
  if (!dynamic_cast<const LatticeBoltzmannProblem *>(&problem))
  {
    if (object.isParamSetByUser("periodic_axes"))
      object.paramError("periodic_axes",
                        "Only a lattice Boltzmann grid takes its periodic axes here; on other "
                        "grids the domain's periodic_directions and the boundary conditions on the "
                        "input buffer set the faces.");
    return nullptr;
  }

  // zero gradient on the faces of every axis that is not listed as periodic
  std::array<bool, 3> periodic = {};
  for (const auto & axis : periodic_axes)
  {
    if (unsigned(axis.id()) >= domain.getDim())
      object.paramError(
          "periodic_axes", "The ", domain.getDim(), "D domain has no ", axis, " axis.");
    periodic[axis.id()] = true;
  }
  std::vector<DomainFace> faces;
  for (const auto d : make_range(domain.getDim()))
    if (!periodic[d])
      for (const bool upper : {false, true})
        faces.push_back(domainFace(d, upper));
  return std::make_unique<LatticeFieldPadding>(domain, halo, faces);
}

Stencil
laplacianStencil(const TensorProblem & problem,
                 unsigned int dim,
                 const std::vector<Real> & grid_spacing)
{
  const auto & lattice = problem.getLattice();
  if (lattice.dim() != dim)
    mooseError("The ", lattice.dim(), "D lattice does not match the ", dim, "D domain.");
  // the diagonal directions mix the axes, so the spacing must be the same on all of them
  for (const auto d : make_range(dim))
    if (std::abs(grid_spacing[d] - grid_spacing[0]) > 1e-12 * grid_spacing[0])
      mooseError("The isotropic Laplacian needs the same grid spacing on every axis.");
  const auto h = grid_spacing[0];
  return lattice.isotropicLaplacianStencil(dim).scaled(1.0 / (h * h));
}

Stencil
gradientStencil(const TensorProblem & problem,
                unsigned int dim,
                unsigned int axis,
                const std::vector<Real> & grid_spacing)
{
  const auto & lattice = problem.getLattice();
  if (lattice.dim() != dim)
    mooseError("The ", lattice.dim(), "D lattice does not match the ", dim, "D domain.");
  return lattice.isotropicGradientStencil(dim, axis).scaled(1.0 / grid_spacing[axis]);
}

StencilKernel::Method
kernelMethod(unsigned int dim)
{
  return dim == 3 ? StencilKernel::Method::SHIFTED_SUM : StencilKernel::Method::CONVOLUTION;
}
}
