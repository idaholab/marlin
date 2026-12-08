/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMPhaseEquilibrium.h"

registerMooseObject("MarlinApp", LBMPhaseEquilibrium);

InputParameters
LBMPhaseEquilibrium::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addClassDescription(
      "Compute LB equilibrium distribution object for phase field parameter.");
  params.addRequiredParam<TensorInputBufferName>("phi", "LBM phase field parameter");
  params.addRequiredParam<TensorInputBufferName>("velocity", "LBM fluid velocity");

  return params;
}

LBMPhaseEquilibrium::LBMPhaseEquilibrium(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters),
    _phi(getInputBuffer("phi", _radius)),
    _velocity(getInputBuffer("velocity", _radius))
{
}

void
LBMPhaseEquilibrium::computeBuffer()
{
  _lattice.firstOrderEquilibrium(_phi, _velocity, _u);

  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
