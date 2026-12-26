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
 * Compressible Neo-Hookean hyperelastic isotropic material model with the polyconvex energy
 * W = mu/2 (I1 - 3 - 2 ln J) + lambda/2 (J - 1)^2
 */
class NeoHookeanIsotropic : public TensorOperator<>
{
public:
  static InputParameters validParams();

  NeoHookeanIsotropic(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// delta_il delta_jk
  const torch::Tensor _tI4;

  const torch::Tensor & _tF;
  const torch::Tensor & _tmu;
  const torch::Tensor & _tK;
  torch::Tensor & _tK4;
  /// out-of-plane normal Cauchy stress (optional, 2D plane strain)
  torch::Tensor * const _szz;
};
