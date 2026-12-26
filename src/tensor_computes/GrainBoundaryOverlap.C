/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainBoundaryOverlap.h"

#include "GrainTracker.h"

registerMooseObject("MarlinApp", GrainBoundaryOverlap);

InputParameters
GrainBoundaryOverlap::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription("Overlap of the order parameters, the sum of eta_i * eta_j over all "
                             "pairs i != j, which is non-zero at the grain boundaries.");
  params.addRequiredParam<std::vector<TensorInputBufferName>>("op_buffers",
                                                              "Order parameter buffers.");
  params.addParam<TensorComputeName>(
      "grain_tracker",
      "GrainTracker compute object. If given, this compute runs after the tracker, i.e. on the "
      "remapped order parameters.");
  return params;
}

GrainBoundaryOverlap::GrainBoundaryOverlap(const InputParameters & parameters)
  : TensorOperator<>(parameters)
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
GrainBoundaryOverlap::computeBuffer()
{
  // sum_{i != j} eta_i eta_j = (sum_i eta_i)^2 - sum_i eta_i^2, accumulated one order parameter
  // at a time
  auto sum = _ops[0]->clone();
  auto sum_sq = _ops[0]->square();
  for (std::size_t c = 1; c < _ops.size(); ++c)
  {
    sum += *_ops[c];
    sum_sq.addcmul_(*_ops[c], *_ops[c]);
  }
  _u = sum.square_() - sum_sq;
}
