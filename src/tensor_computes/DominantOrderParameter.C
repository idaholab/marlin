/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "DominantOrderParameter.h"

#include "GrainTracker.h"

registerMooseObject("MarlinApp", DominantOrderParameter);

InputParameters
DominantOrderParameter::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Index of the order parameter with the largest value in each cell as an integer field.");
  params.addRequiredParam<std::vector<TensorInputBufferName>>("op_buffers",
                                                              "Order parameter buffers.");
  params.addParam<Real>("threshold",
                        "Cells where no order parameter exceeds this value get the index -1.");
  MooseEnum index_type("int32 int64", "int32");
  params.addParam<MooseEnum>("index_type", index_type, "Integer type of the output field.");
  params.addParam<TensorComputeName>(
      "grain_tracker",
      "GrainTracker compute object. If given, this compute runs after the tracker, i.e. on the "
      "remapped order parameters.");
  return params;
}

DominantOrderParameter::DominantOrderParameter(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _has_threshold(isParamValid("threshold")),
    _threshold(_has_threshold ? getParam<Real>("threshold") : 0.0),
    _dtype(getParam<MooseEnum>("index_type") == "int32" ? torch::kInt32 : torch::kInt64)
{
  const auto & names = getParam<std::vector<TensorInputBufferName>>("op_buffers");
  if (names.empty())
    paramError("op_buffers", "At least one order parameter buffer is required.");
  for (const auto & name : names)
    _ops.push_back(&getInputBufferByName(name));

  if (isParamValid("grain_tracker"))
    _requested_buffers.insert(
        GrainTracker::dependencyItem(getParam<TensorComputeName>("grain_tracker")));
}

void
DominantOrderParameter::computeBuffer()
{
  // running maximum, one order parameter at a time (no stacked copy of all order parameters)
  auto best = _ops[0]->clone();
  auto index =
      torch::zeros(best.sizes(), torch::TensorOptions().dtype(_dtype).device(best.device()));
  for (std::size_t c = 1; c < _ops.size(); ++c)
  {
    const auto larger = *_ops[c] > best;
    index.masked_fill_(larger, static_cast<int64_t>(c));
    best = torch::where(larger, *_ops[c], best);
  }
  if (_has_threshold)
    index.masked_fill_(best <= _threshold, static_cast<int64_t>(-1));
  _u = index;
}
