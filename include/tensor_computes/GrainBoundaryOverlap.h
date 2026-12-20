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
 * Overlap of the order parameters, sum_{i != j} eta_i * eta_j. It is zero in
 * the grain interiors and positive where interfaces overlap, i.e. at the grain
 * boundaries.
 */
class GrainBoundaryOverlap : public TensorOperator<>
{
public:
  static InputParameters validParams();

  GrainBoundaryOverlap(const InputParameters & parameters);

  virtual void computeBuffer() override;
  virtual bool supportsJIT() const override { return false; }

protected:
  /// order parameter buffers
  std::vector<const torch::Tensor *> _ops;
};
