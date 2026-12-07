/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "LatticeBoltzmannOperator.h"
#include "StencilKernel.h"

/**
 * Compute gradient with isotropic discretization scheme
 */
class LBMIsotropicGradient : public LatticeBoltzmannOperator
{
public:
  static InputParameters validParams();

  LBMIsotropicGradient(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// the input field, without the trailing unit dimension of 2D buffers
  torch::Tensor scalarField() const;
  torch::Tensor padScalarField(const torch::Tensor & field) const;
  /// the scalar field with one valid ghost layer on every side (_padding)
  torch::Tensor prepareInputField();
  /// conv in 2D, shifted views in 3D (the methods the gold files were generated with)
  static StencilKernel::Method kernelMethod(unsigned int dim);

  const torch::Tensor & _scalar_field;
  const int64_t _padding = 1;
  bool _is_interior = false;

  /// one channel per axis, (1/cs2) sum_i w_i e_i phi(x + e_i)
  StencilKernel _kernel;
};
