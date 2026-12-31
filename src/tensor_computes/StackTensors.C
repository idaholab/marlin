/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "StackTensors.h"

registerMooseObject("MarlinApp", StackTensors);

InputParameters
StackTensors::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addRequiredParam<std::vector<TensorInputBufferName>>(
      "inputs", "The scalar buffers to stack, one per component of the output buffer.");
  params.addClassDescription(
      "Stack scalar buffers along a new trailing axis into a vector buffer.");
  return params;
}

StackTensors::StackTensors(const InputParameters & parameters) : TensorOperator<>(parameters)
{
  const auto & names = getParam<std::vector<TensorInputBufferName>>("inputs");
  if (std::set<TensorInputBufferName>(names.begin(), names.end()).size() != names.size())
    paramError("inputs", "Duplicate buffer name.");
  for (const auto & name : names)
    _inputs.push_back(&getInputBufferByName(name));
}

void
StackTensors::computeBuffer()
{
  const auto n = static_cast<int64_t>(_inputs.size());
  if (_u.dim() != static_cast<int64_t>(_domain.getDim()) + 1 || _u.size(-1) != n)
    mooseError("The output buffer must have one trailing component per input (",
               n,
               "), but its shape is ",
               _u.sizes(),
               ".");

  for (const auto i : make_range(n))
  {
    const auto & in = *_inputs[i];
    if (in.sizes() != _u.select(-1, i).sizes())
      mooseError("Input buffer '",
                 getParam<std::vector<TensorInputBufferName>>("inputs")[i],
                 "' of shape ",
                 in.sizes(),
                 " is not a scalar field of the output's grid.");
    _u.select(-1, i).copy_(in);
  }
}
