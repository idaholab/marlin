/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "MacroscopicShearTensor.h"
#include "DomainAction.h"
#include "MarlinUtils.h"
#include "TensorProblem.h"

registerMooseObject("MarlinApp", MacroscopicShearTensor);

InputParameters
MacroscopicShearTensor::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Applied macroscopic shear I + t e0 x e1 minus the average deformation gradient.");
  params.addParam<TensorInputBufferName>("F", "F", "Deformation gradient tensor.");
  params.addParam<std::vector<Real>>(
      "deformation_rate",
      "Rate of the macroscopic displacement gradient (dim x dim components, row major). The "
      "applied macroscopic deformation gradient is I + time * deformation_rate. Defaults to simple "
      "shear, a unit rate in the xy component.");
  return params;
}

MacroscopicShearTensor::MacroscopicShearTensor(const InputParameters & parameters)
  : TensorOperator<>(parameters), _tF(getInputBuffer<>("F"))
{
  std::vector<Real> rate(_dim * _dim, 0.0);
  if (isParamValid("deformation_rate"))
  {
    rate = getParam<std::vector<Real>>("deformation_rate");
    if (rate.size() != _dim * _dim)
      paramError("deformation_rate", "Expected ", _dim * _dim, " components.");
  }
  else if (_dim > 1)
    rate[1] = 1.0;
  _rate = torch::tensor(rate, MooseTensor::floatTensorOptions()).reshape({_dim, _dim});
}

void
MacroscopicShearTensor::computeBuffer()
{
  const auto avg = _domain.average(_tF);

  // macroscopic loading
  const auto applied = torch::eye(_dim, MooseTensor::floatTensorOptions()) + _time * _rate;

  _u = (applied - avg);
}
