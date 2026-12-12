/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMMicroscopicZeroGradientBC.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMMicroscopicZeroGradientBC);

InputParameters
LBMMicroscopicZeroGradientBC::validParams()
{
  InputParameters params = PopulationBC::validParams();
  params.addClassDescription("LBMMicroscopicZeroGradientBC object");
  return params;
}

LBMMicroscopicZeroGradientBC::LBMMicroscopicZeroGradientBC(const InputParameters & parameters)
  : PopulationBC(parameters)
{
}

void
LBMMicroscopicZeroGradientBC::apply(DomainFace face)
{
  // copy the interior neighbor layer onto the face's layer
  std::vector<TensorIndex> to(4, Slice()), from(4, Slice());
  to[faceAxis(face)] = faceIndex(face);
  from[faceAxis(face)] = inwardIndex(face, 1);
  _u_owned.index_put_(to, _u_owned.index(from));
}

void
LBMMicroscopicZeroGradientBC::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  PopulationBC::computeBuffer();
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
