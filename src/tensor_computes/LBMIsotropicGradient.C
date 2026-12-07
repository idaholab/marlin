/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMIsotropicGradient.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMIsotropicGradient);

InputParameters
LBMIsotropicGradient::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addClassDescription("Compute isotropic gradient object.");
  params.addRequiredParam<TensorInputBufferName>("scalar_field",
                                                 "Scalar field to compute the gradient of");

  return params;
}

LBMIsotropicGradient::LBMIsotropicGradient(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters), _scalar_field(getInputBuffer("scalar_field", _radius))
{
  const unsigned int dim = _domain.getDim();

  // Note: if D3Q19 stencil is used, isotropic gradient is NOT going to work,
  // because D3Q19 is NOT isotropic.
  if (_lattice._q == 19)
    mooseError("Isotropic gradient cannot be computed for D3Q19 stencil");

  std::vector<Stencil> components;
  for (const auto axis : make_range(dim))
    components.push_back(_lattice.isotropicGradientStencil(dim, axis));
  _kernel = StencilKernel(components, kernelMethod(dim), MooseTensor::floatTensorOptions());

  // determine the position of partition
  const auto real_space_index = _domain.getRealSpaceIndex();
  const auto real_space_parts = _domain.getRealSpacePartitions();

  _is_interior = true;
  for (unsigned int d = 0; d < dim; d++)
    if (real_space_index[d] == 0 || real_space_index[d] == real_space_parts[d] - 1)
      _is_interior = false;
}

StencilKernel::Method
LBMIsotropicGradient::kernelMethod(unsigned int dim)
{
  return dim == 3 ? StencilKernel::Method::SHIFTED_SUM : StencilKernel::Method::CONVOLUTION;
}

torch::Tensor
LBMIsotropicGradient::scalarField() const
{
  // 2D scalar buffers have a trailing dim of 1 that must be removed for conv2d (use a view, the
  // input buffer is shared with other objects)
  if (_domain.getDim() == 2 && _scalar_field.dim() > 2)
    return _scalar_field.squeeze(-1);
  return _scalar_field;
}

torch::Tensor
LBMIsotropicGradient::padScalarField(const torch::Tensor & field) const
{
  // replicate-edge padding of every dimension in one allocation (instead of one cat per dim)
  namespace F = torch::nn::functional;
  std::vector<int64_t> pad(2 * field.dim(), _padding);
  auto batched = field;
  for (int i = 0; i < 2; i++)
    batched = batched.unsqueeze(0);
  return F::pad(batched, F::PadFuncOptions(pad).mode(torch::kReplicate)).squeeze(0).squeeze(0);
}

torch::Tensor
LBMIsotropicGradient::prepareInputField()
{
  const unsigned int dim = _domain.getDim();

  const auto scalar_field = scalarField();

  // Serial: replicate-edge pad on all sides
  if (_domain.comm().size() == 1)
    return padScalarField(scalar_field);

  // Parallel boundary partitions: replicate ghost edges
  if (!_is_interior)
  {
    const auto & idx = _domain.getRealSpaceIndex();
    const auto & parts = _domain.getRealSpacePartitions();
    auto field = scalar_field.clone();

    for (unsigned int d = 0; d < dim; d++)
    {
      std::vector<TensorIndex> lo(dim, Slice()), lo_src(dim, Slice());
      std::vector<TensorIndex> hi(dim, Slice()), hi_src(dim, Slice());
      lo[d] = (int64_t)0;
      lo_src[d] = (int64_t)1;
      hi[d] = (int64_t)-1;
      hi_src[d] = (int64_t)-2;

      if (idx[d] == 0)
        field.index_put_(lo, field.index(lo_src));
      if (idx[d] == parts[d] - 1)
        field.index_put_(hi, field.index(hi_src));
    }
    return field;
  }

  // Interior partition: ghost data already exchanged
  return scalar_field;
}

void
LBMIsotropicGradient::computeBuffer()
{
  const unsigned int dim = _domain.getDim();
  if ((unsigned int)_u.size(-1) != dim)
    mooseError("Output buffer must have the same number of dimensions as the domain.");

  _lb_problem.exchangeGhostLayers(getParam<TensorInputBufferName>("scalar_field"), _radius);

  // [owned..., (1,) dim] -> [owned..., dim]: 2D buffers have a unit axis before the components
  _u_owned = ownedView(_u);
  auto out = dim == 2 ? _u_owned.select(2, 0) : _u_owned;
  _kernel.apply(prepareInputField(), _padding, out);
  _lb_problem.maskedFillSolids(_u_owned, _solid_values);
}
