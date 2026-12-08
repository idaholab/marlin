/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMComputeDensity.h"
#include "LatticeBoltzmannProblem.h"

registerMooseObject("MarlinApp", LBMComputeDensity);

InputParameters
LBMComputeDensity::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addRequiredParam<TensorInputBufferName>("f", "Distribution function");
  params.addClassDescription("Compute object for macroscopic density reconstruction.");
  return params;
}

LBMComputeDensity::LBMComputeDensity(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters), _f(getInputBuffer("f", _radius))
{
}

void
LBMComputeDensity::computeBuffer()
{
  const int64_t N = _u.numel();
  const int Q = _f.size(-1);
  _u.view({N}).copy_(_f.view({N, Q}).sum(-1));
  _u_owned = ownedView(_u);
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
