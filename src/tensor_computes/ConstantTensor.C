/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ConstantTensor.h"
#include "MarlinUtils.h"
#include "DomainAction.h"
#include "TensorProblem.h"

registerMooseObject("MarlinApp", ConstantTensor);
registerMooseObject("MarlinApp", ConstantReciprocalTensor);

template <bool reciprocal>
InputParameters
ConstantTensorTempl<reciprocal>::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  if constexpr (reciprocal)
  {
    params.addClassDescription("Constant tensor in reciprocal space.");
    params.addParam<MarlinConstantName>("real", "0.0", "Real part of the constant value.");
    params.addParam<MarlinConstantName>(
        "imaginary", "0.0", "Imaginary part of the constant value.");
  }
  else
  {
    params.addClassDescription(
        "Fills a real space buffer, its ghost layers included, with constants: one value for "
        "every entry, or one per component of the trailing axis.");
    params.addParam<std::vector<MarlinConstantName>>(
        "values",
        {"0"},
        "The constant, or one constant per component of the buffer's trailing axis.");
  }
  return params;
}

template <bool reciprocal>
ConstantTensorTempl<reciprocal>::ConstantTensorTempl(const InputParameters & parameters)
  : TensorOperator(parameters)
{
  if constexpr (reciprocal)
  {
    _values.push_back(&this->getConstant<Real>("real"));
    _values.push_back(&this->getConstant<Real>("imaginary"));
  }
  else
    for (const auto & name : getParam<std::vector<MarlinConstantName>>("values"))
      _values.push_back(&this->getConstantByName<Real>(name));
}

template <bool reciprocal>
void
ConstantTensorTempl<reciprocal>::computeBuffer()
{
  if constexpr (reciprocal)
    _u = torch::complex(
        torch::full(_domain.getReciprocalShape(), *_values[0], MooseTensor::floatTensorOptions()),
        torch::full(_domain.getReciprocalShape(), *_values[1], MooseTensor::floatTensorOptions()));
  else
  {
    const auto spatial = static_cast<int64_t>(_domain.getDim());
    if (_values.size() == 1)
    {
      _u.fill_(*_values[0]);
      return;
    }
    if (_u.dim() != spatial + 1 || _u.size(-1) != static_cast<int64_t>(_values.size()))
      paramError("values",
                 "Got ",
                 _values.size(),
                 " values for a buffer of shape ",
                 _u.sizes(),
                 "; give one value, or one per component of the trailing axis.");
    for (const auto i : index_range(_values))
      _u.select(-1, i).fill_(*_values[i]);
  }
}

template class ConstantTensorTempl<true>;
template class ConstantTensorTempl<false>;
