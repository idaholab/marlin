/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "SelectComponent.h"

registerMooseObject("MarlinApp", SelectComponent);

InputParameters
SelectComponent::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addRequiredParam<TensorInputBufferName>(
      "input", "The vector buffer (a trailing component axis, e.g. value_dimensions = dim)");
  params.addRequiredParam<unsigned int>("component",
                                        "The component to select (0 = x, 1 = y, 2 = z)");
  params.addClassDescription("Copies one component of a vector buffer into a scalar buffer.");
  return params;
}

SelectComponent::SelectComponent(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _input(getInputBuffer("input")),
    _component(getParam<unsigned int>("component"))
{
}

void
SelectComponent::computeBuffer()
{
  const auto dim = static_cast<int64_t>(_domain.getDim());
  if (_input.dim() != dim + 1 || _component >= _input.size(-1))
    paramError("component",
               "The input '",
               getParam<TensorInputBufferName>("input"),
               "' of shape ",
               _input.sizes(),
               " has no component ",
               _component,
               " (a vector buffer has one trailing component axis).");
  _u = _input.select(-1, _component).contiguous();
}
