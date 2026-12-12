/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "BoundaryData.h"
#include "TensorOperatorBase.h"
#include "FunctionInterface.h"
#include "Function.h"
#include "DomainAction.h"
#include "MarlinUtils.h"

void
BoundaryData::addParams(InputParameters & params,
                        const Names & names,
                        Real value,
                        const std::string & value_doc,
                        const std::string & function_doc,
                        const std::string & buffer_doc)
{
  params.addParam<Real>(names.value, value, value_doc);
  params.addParam<FunctionName>(names.function, function_doc);
  params.addParam<TensorInputBufferName>(names.buffer, buffer_doc);
}

BoundaryData::BoundaryData(TensorOperatorBase & bc,
                           FunctionInterface & functions,
                           DomainFace face,
                           const Names & names)
  : _bc(bc),
    _face(face),
    _scalar(torch::tensor(bc.getParam<Real>(names.value), MooseTensor::floatTensorOptions())),
    _function(bc.isParamValid(names.function) ? &functions.getFunction(names.function) : nullptr),
    _buffer_name(bc.isParamValid(names.buffer) ? bc.getParam<TensorInputBufferName>(names.buffer)
                                               : TensorInputBufferName()),
    _buffer(bc.isParamValid(names.buffer) ? &bc.getInputBuffer(names.buffer) : nullptr),
    _function_time(std::numeric_limits<Real>::quiet_NaN())
{
  const auto & params = bc.parameters();
  if (unsigned(bc.isParamSetByUser(names.value)) + bool(_function) + bool(_buffer) > 1)
    bc.paramError(names.value,
                  "Give only one of ",
                  params.checkForRename(names.value),
                  ", ",
                  params.checkForRename(names.function),
                  " and ",
                  params.checkForRename(names.buffer),
                  ".");
}

void
BoundaryData::prepare(unsigned int ghost_layers) const
{
  // the ghost fill reads the data across the buffer's halo along the other axes
  if (_buffer)
    _bc._tensor_problem.exchangeGhostLayers(_buffer_name, ghost_layers, faceAxis(_face));
}

torch::Tensor
BoundaryData::value() const
{
  const auto & problem = _bc._tensor_problem;
  if (problem.homogeneousBoundaryData())
    return torch::zeros_like(_scalar);
  if (_buffer)
  {
    // the first owned layer next to the face, over the whole padded extent of the other axes
    // (its halo is filled by prepare)
    const auto halo = int64_t(problem.getMaxGhostLayer());
    const auto d = faceAxis(_face);
    return _buffer->narrow(
        d, isUpperFace(_face) ? halo + _bc._domain.getLocalGridSize()[d] - 1 : halo, 1);
  }
  if (_function)
  {
    const auto t = problem.boundaryTime();
    if (t != _function_time)
    {
      _function_face = functionFaceValue(t);
      _function_time = t;
    }
    return _function_face;
  }
  return _scalar;
}

torch::Tensor
BoundaryData::functionFaceValue(Real t) const
{
  // cell centers of the padded local grid along every axis; the face axis is set to the face
  // position. Ghost positions along the other axes are true cell positions, so later axes'
  // fills see the right value at the corners.
  const auto & domain = _bc._domain;
  const auto dim = _bc._dim;
  std::array<int64_t, 3> begin{{0, 0, 0}}, end{{0, 0, 0}};
  domain.getLocalBounds(domain.comm().rank(), begin, end);
  const auto & dx = domain.getGridSpacing();
  const auto & x0 = domain.getDomainMin();
  const auto halo = int64_t(_bc._tensor_problem.getMaxGhostLayer());
  const auto shape = _bc._tensor_problem.getLocalTensorShape({});
  const auto d = faceAxis(_face);
  const auto upper = isUpperFace(_face);

  std::vector<int64_t> face_shape(shape.begin(), shape.end());
  face_shape[d] = 1;
  const auto position = [&](unsigned int axis, int64_t i)
  {
    if (axis == d)
      return upper ? domain.getDomainMax()(d) : x0(d);
    return x0(axis) + (begin[axis] + i - halo + 0.5) * dx(axis);
  };

  // row-major (last axis fastest), as the tensor below
  face_shape.resize(3, 1);
  std::vector<double> values;
  values.reserve(face_shape[0] * face_shape[1] * face_shape[2]);
  for (const auto i : make_range(face_shape[0]))
    for (const auto j : make_range(face_shape[1]))
      for (const auto k : make_range(face_shape[2]))
        values.push_back(_function->value(t,
                                          Point(position(0, i),
                                                dim > 1 ? position(1, j) : 0.0,
                                                dim > 2 ? position(2, k) : 0.0)));
  face_shape.resize(dim);
  return torch::tensor(values, torch::TensorOptions().dtype(torch::kDouble))
      .reshape(face_shape)
      .to(MooseTensor::floatTensorOptions());
}
