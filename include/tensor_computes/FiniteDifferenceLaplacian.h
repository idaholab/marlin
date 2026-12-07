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
#include "StencilKernel.h"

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

  virtual void gridChanged() override;

  /// factor * the 3- or 5-point Laplacian (Stencil::centralLaplacianStencil); computeBuffer applies
  /// exactly this stencil
  virtual Stencil stencilAt() const override;
  virtual Stencil stencilAt(const std::vector<Real> & grid_spacing) const override;
  virtual Definiteness definiteness() const override;
  virtual const std::string & inputBufferName() const override { return _input_name; }

protected:
  const unsigned int _radius;
  /// input buffer name
  const TensorInputBufferName _input_name;
  /// input buffer
  const torch::Tensor & _u_in;
  /// prefactor
  const Real _factor;
  /// the stencil at the domain's grid spacing, applied matrix-free
  StencilKernel _kernel;
};
