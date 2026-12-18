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
 * Misorientation angle field between two unit quaternion fields, e.g. the
 * per-order-parameter orientation fields written by GrainProperty.
 */
class GrainMisorientation : public TensorOperator<>
{
public:
  static InputParameters validParams();

  GrainMisorientation(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  const torch::Tensor & _qa;
  const torch::Tensor & _qb;
  const bool _cubic;
  const Real _background_value;
  const bool _degrees;
};
