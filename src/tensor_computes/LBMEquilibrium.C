/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMEquilibrium.h"

registerMooseObject("MarlinApp", LBMEquilibrium);

InputParameters
LBMEquilibrium::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addClassDescription("Compute LB equilibrium distribution object.");
  params.addRequiredParam<TensorInputBufferName>(
      "bulk", "LBM bluk macroscpic parameter, e.g density or temperature");
  params.addRequiredParam<TensorInputBufferName>("velocity",
                                                 "LBM Velocty in x, y and z directions");
  return params;
}

LBMEquilibrium::LBMEquilibrium(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters),
    _rho(getInputBuffer("bulk", _radius)),
    _velocity(getInputBuffer("velocity", _radius))
{
}

void
LBMEquilibrium::computeBuffer()
{
  _lattice.equilibrium(_rho, _velocity, _u);

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
