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
 * St. Venant-Kirchhoff hyperelastic isotropic material model
 */
class HyperElasticIsotropic : public TensorOperator<>
{
public:
  static InputParameters validParams();

  HyperElasticIsotropic(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// R2 identity tensor
  const torch::Tensor _ti;
  const torch::Tensor _tI;
  const torch::Tensor _tI4;
  const torch::Tensor _tI4rt;
  const torch::Tensor _tI4s;
  const torch::Tensor _tII;

  const torch::Tensor & _tF;
  const torch::Tensor & _tmu;
  const torch::Tensor & _tK;
  torch::Tensor & _tK4;
  /// out-of-plane normal Cauchy stress (optional, 2D plane strain)
  torch::Tensor * const _szz;
};
