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
 * Index of the order parameter with the largest value in each cell as an
 * integer field, e.g. for visualizing which order parameter represents the
 * grain at a point.
 */
class DominantOrderParameter : public TensorOperator<>
{
public:
  static InputParameters validParams();

  DominantOrderParameter(const InputParameters & parameters);

  virtual void computeBuffer() override;
  virtual bool supportsJIT() const override { return false; }

protected:
  /// order parameter buffers
  std::vector<const torch::Tensor *> _ops;
  /// cells where no order parameter exceeds this value get the index -1
  const bool _has_threshold;
  const Real _threshold;
  /// integer type of the output field
  const torch::Dtype _dtype;
};
