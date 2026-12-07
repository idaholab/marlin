/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMIsotropicLaplacian.h"

registerMooseObject("MarlinApp", LBMIsotropicLaplacian);

InputParameters
LBMIsotropicLaplacian::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params.addClassDescription("Compute isotropic Laplacian object.");
  params.addRequiredParam<TensorInputBufferName>("scalar_field",
                                                 "Scalar field to compute the Laplacian of");

  return params;
}

LBMIsotropicLaplacian::LBMIsotropicLaplacian(const InputParameters & parameters)
  : LBMIsotropicGradient(parameters)
{
  const unsigned int dim = _domain.getDim();

  // Note: if D3Q19 stencil is used, isotropic gradient is NOT going to work,
  // because D3Q19 is NOT isotropic.
  if (_lattice._q == 19)
    mooseError("Isotropic Laplacian cannot be computed for D3Q19 stencil");

  _kernel = StencilKernel(_lattice.isotropicLaplacianStencil(dim),
                          kernelMethod(dim),
                          MooseTensor::floatTensorOptions());
}

void
LBMIsotropicLaplacian::computeBuffer()
{
  _lb_problem.exchangeGhostLayers(getParam<TensorInputBufferName>("scalar_field"), _radius);

  // [owned..., (1)]: 2D buffers have a trailing unit axis
  _u_owned = ownedView(_u);
  auto out = _domain.getDim() == 2 ? _u_owned.select(2, 0) : _u_owned;
  _kernel.apply(prepareInputField(), _padding, out);
}
