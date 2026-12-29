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
 * Macroscopic load increment for the mechanics tests (simple shear by default)
 */
class MacroscopicShearTensor : public TensorOperator<>
{
public:
  static InputParameters validParams();

  MacroscopicShearTensor(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  const torch::Tensor & _tF;
  /// rate of the macroscopic displacement gradient
  torch::Tensor _rate;
};
