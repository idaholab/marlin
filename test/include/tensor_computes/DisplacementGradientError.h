/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"

/**
 * Test object that compares a cell centered deformation gradient to the rotated finite difference
 * gradient of nodal displacements on the oversized nodal grid (n+1 nodes per direction).
 */
class DisplacementGradientError : public TensorOperator<>
{
public:
  static InputParameters validParams();

  DisplacementGradientError(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  const torch::Tensor & _displacements;
  const torch::Tensor & _deformation_gradient_tensor;
};
