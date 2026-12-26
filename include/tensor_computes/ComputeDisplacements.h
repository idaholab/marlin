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
 * Compute updated displacements from the deformation gradient tensor
 */
class ComputeDisplacements : public TensorOperator<>
{
public:
  static InputParameters validParams();

  ComputeDisplacements(const InputParameters & parameters);

  virtual void check() override;
  virtual void computeBuffer() override;

  /// Parallel FFT uses MPI communication which cannot be JIT traced
  virtual bool supportsJIT() const override { return !usesParallelFFT(); }

protected:
  const torch::Tensor & _deformation_gradient_tensor;

  /// discrete gradient operator the deformation gradient was computed with
  const MooseEnum _gradient_operator;

  /// discrete gradient wave vector divided by its square (complex dtype), zero for excluded modes
  torch::Tensor _q_over_q2;
  /// -i * exp(-i k.h/2): integration factor including the shift from cell centers to nodes
  torch::Tensor _factor;

  /// axes along which the domain is decomposed over the MPI ranks
  std::vector<unsigned int> _decomposed_axes;
  /// Phase factors exp(i sum_d k_d h_d) that shift a field by one cell along a subset of the
  /// decomposed axes. The index is the bit mask of the subset (bit b <-> _decomposed_axes[b]),
  /// entry 0 (no shift) is unused.
  std::vector<torch::Tensor> _shift_phase;
};
