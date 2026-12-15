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
 * One component of a vector buffer as a scalar buffer (the inverse of StackTensors)
 */
class SelectComponent : public TensorOperator<>
{
public:
  static InputParameters validParams();

  SelectComponent(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// the vector input and the selected component
  const torch::Tensor & _input;
  const unsigned int _component;
};
