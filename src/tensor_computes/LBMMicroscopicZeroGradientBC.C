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
  InputParameters params = LBMBoundaryCondition::validParams();
  params.addClassDescription("LBMMicroscopicZeroGradientBC object");
  return params;
}

LBMMicroscopicZeroGradientBC::LBMMicroscopicZeroGradientBC(const InputParameters & parameters)
  : LBMBoundaryCondition(parameters)
{
}

void
LBMMicroscopicZeroGradientBC::leftBoundary()
{
  _u_owned.index_put_({0, Slice(), Slice(), Slice()},
                      _u_owned.index({1, Slice(), Slice(), Slice()}));
}

void
LBMMicroscopicZeroGradientBC::rightBoundary()
{
  _u_owned.index_put_({_shape[0] - 1, Slice(), Slice(), Slice()},
                      _u_owned.index({_shape[0] - 2, Slice(), Slice(), Slice()}));
}

void
LBMMicroscopicZeroGradientBC::bottomBoundary()
{
  _u_owned.index_put_({Slice(), 0, Slice(), Slice()},
                      _u_owned.index({Slice(), 1, Slice(), Slice()}));
}

void
LBMMicroscopicZeroGradientBC::topBoundary()
{
  _u_owned.index_put_({Slice(), _shape[1] - 1, Slice(), Slice()},
                      _u_owned.index({Slice(), _shape[1] - 2, Slice(), Slice()}));
}

void
LBMMicroscopicZeroGradientBC::frontBoundary()
{
  _u_owned.index_put_({Slice(), Slice(), 0, Slice()},
                      _u_owned.index({Slice(), Slice(), 1, Slice()}));
}

void
LBMMicroscopicZeroGradientBC::backBoundary()
{
  _u_owned.index_put_({Slice(), Slice(), _shape[2] - 1, Slice()},
                      _u_owned.index({Slice(), Slice(), _shape[2] - 2, Slice()}));
}

void
LBMMicroscopicZeroGradientBC::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  LBMBoundaryCondition::computeBuffer();
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
