/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"
#include "LinearFDOperator.h"

/**
 * Computes the Laplacian using finite differences with ghost layer support.
 */
class FiniteDifferenceLaplacian : public TensorOperator<torch::Tensor>, public LinearFDOperator
{
public:
  static InputParameters validParams();

  FiniteDifferenceLaplacian(const InputParameters & parameters);

  virtual void realSpaceComputeBuffer() override;

  virtual void computeBuffer() override;

  virtual std::vector<FDStencilEntry> stencilAt() const override;
  virtual std::vector<FDStencilEntry>
  stencilAt(const std::vector<Real> & grid_spacing) const override;
  virtual Definiteness definiteness() const override;
  virtual const std::string & inputBufferName() const override { return _input_name; }

  /**
   * Builds the isotropic 3-pt or 5-pt Laplacian stencil for a grid of the
   * given dimension and spacing. This is the single source of truth for the
   * stencil coefficients: both computeBuffer() (matrix-free convolution)
   * and stencilAt() build their result from this table, so the two cannot
   * drift apart. No MOOSE/TensorProblem dependency, so it is directly
   * unit-testable.
   */
  static std::vector<FDStencilEntry>
  buildStencil(unsigned int dim, bool wide, const std::vector<Real> & grid_spacing, Real factor);

protected:
  const unsigned int _radius;
  /// input buffer name
  const TensorInputBufferName _input_name;
  /// input buffer
  const torch::Tensor & _u_in;
  /// prefactor
  const Real _factor;

  /// largest number of column buffer entries per 3D convolution call
  const int64_t _max_conv_columns;
};
