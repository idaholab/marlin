/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "LatticeFieldPadding.h"
#include "Stencil.h"
#include "StencilKernel.h"

class TensorProblem;
class MooseObject;

/**
 * The isotropic discretization of the gradient, Laplacian and biharmonic operators: the stencils of
 * the problem's [Lattice], scaled to the grid spacing. On a lattice Boltzmann grid the field is
 * padded by a LatticeFieldPadding; on any other grid the ghost layers come from the halo
 * exchange and the boundary conditions, as for the central discretization.
 */
namespace IsotropicDiscretization
{
/// the periodic_axes parameter
void addParams(InputParameters & params);

/// ghost layers the isotropic stencils read on this problem
unsigned int ghostLayers(const TensorProblem & problem);

/// the padding of the field on a lattice Boltzmann grid (zero gradient on the faces of the axes
/// not in periodic_axes), null on any other grid (where periodic_axes is an error)
std::unique_ptr<LatticeFieldPadding> latticePadding(const MooseObject & object,
                                                    const TensorProblem & problem,
                                                    const DomainAction & domain,
                                                    int64_t halo);

/// the isotropic Laplacian and gradient stencils at the given grid spacing
Stencil laplacianStencil(const TensorProblem & problem,
                         unsigned int dim,
                         const std::vector<Real> & grid_spacing);
Stencil gradientStencil(const TensorProblem & problem,
                        unsigned int dim,
                        unsigned int axis,
                        const std::vector<Real> & grid_spacing);

/// conv in 2D, shifted views in 3D (the methods the gold files were generated with)
StencilKernel::Method kernelMethod(unsigned int dim);
}
