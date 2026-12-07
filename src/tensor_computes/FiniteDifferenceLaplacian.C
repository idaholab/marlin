/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "FiniteDifferenceLaplacian.h"
#include "DomainAction.h"

registerMooseObject("MarlinApp", FiniteDifferenceLaplacian);

InputParameters
FiniteDifferenceLaplacian::validParams()
{
  InputParameters params = TensorOperator<torch::Tensor>::validParams();
  params.addRequiredParam<TensorInputBufferName>("input", "The input buffer");
  params.addParam<Real>("factor", 1, "Pre-factor for the Laplacian");
  MooseEnum stencil("3=3 5=5", "3");
  params.addParam<MooseEnum>(
      "stencil_width", stencil, "Stencil width for the Laplacian (3 => 3-point, 5 => 5-point)");
  params.addClassDescription("Computes the Laplacian using finite differences.");
  return params;
}

FiniteDifferenceLaplacian::FiniteDifferenceLaplacian(const InputParameters & parameters)
  : TensorOperator<torch::Tensor>(parameters),
    _radius(getParam<MooseEnum>("stencil_width") == 5 ? 2u : 1u),
    _input_name(getParam<TensorInputBufferName>("input")),
    _u_in(getInputBufferByName(_input_name, _radius)),
    _factor(getParam<Real>("factor"))
{
  gridChanged();
}

void
FiniteDifferenceLaplacian::gridChanged()
{
  _kernel = StencilKernel(
      stencilAt(), StencilKernel::Method::CONVOLUTION, MooseTensor::floatTensorOptions());
}

void
FiniteDifferenceLaplacian::realSpaceComputeBuffer()
{
  _tensor_problem.runComputeWithGhosts(*this);
}

void
FiniteDifferenceLaplacian::computeBuffer()
{
  const int64_t halo = _tensor_problem.getMaxGhostLayer();
  _kernel.apply(_u_in, halo, shiftedInterior(_u, _dim, halo, 0, 0));
}

Stencil
FiniteDifferenceLaplacian::stencilAt() const
{
  const auto & grid_spacing = _domain.getGridSpacing();
  std::vector<Real> dx(_dim);
  for (unsigned int axis = 0; axis < _dim; ++axis)
    dx[axis] = grid_spacing(axis);

  return stencilAt(dx);
}

Stencil
FiniteDifferenceLaplacian::stencilAt(const std::vector<Real> & grid_spacing) const
{
  return Stencil::centralLaplacianStencil(_dim, 2 * _radius + 1, grid_spacing, _factor);
}

LinearFDOperator::Definiteness
FiniteDifferenceLaplacian::definiteness() const
{
  // The discrete periodic Laplacian (3- or 5-point) is symmetric negative
  // semidefinite with the constants as its nullspace: factor < 0 flips it to
  // positive semidefinite.
  return _factor < 0.0 ? Definiteness::POSITIVE_SEMIDEFINITE : Definiteness::OTHER;
}
