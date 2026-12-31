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
 * Stack scalar buffers along a new trailing axis into a vector buffer
 */
class StackTensors : public TensorOperator<>
{
public:
  static InputParameters validParams();

  StackTensors(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// the scalar inputs, one per component of the output
  std::vector<const torch::Tensor *> _inputs;
};
