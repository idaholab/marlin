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
#include "LatticeFieldPadding.h"
#include "StencilKernel.h"
#include "Discretization.h"

/**
 * factor * Laplacian(input), discretized by the template parameter:
 * CentralLaplacian (3- or 5-point central differences), IsotropicLaplacian (the [Lattice]'s
 * isotropic stencil) and SpectralLaplacian (-k^2 in Fourier space).
 */
template <Discretization discretization>
class LaplacianOperatorTempl : public TensorOperator<torch::Tensor>, public LinearFDOperator
{
public:
  static InputParameters validParams();

  LaplacianOperatorTempl(const InputParameters & parameters);

  virtual void computeBuffer() override;

  /// the input, whose closed-face ghosts the lattice padding fills (isotropic on a lattice grid)
  virtual std::set<std::string> selfPaddedInputs() const override
  {
    return _lattice_padding ? std::set<std::string>{_input_name} : std::set<std::string>{};
  }
  virtual void gridChanged() override;

  /// factor * the stencil computeBuffer applies (central or isotropic)
  virtual Stencil stencilAt() const override;
  virtual Stencil stencilAt(const std::vector<Real> & grid_spacing) const override;
  virtual Definiteness definiteness() const override;
  virtual const std::string & inputBufferName() const override { return _input_name; }

protected:
  /// ghost layers the stencil reads
  const unsigned int _radius;
  const TensorInputBufferName _input_name;
  const torch::Tensor & _u_in;
  const Real _factor;

  /// the stencil at the domain's grid spacing, applied matrix-free (central, isotropic)
  StencilKernel _kernel;

  /// the padding of a lattice Boltzmann grid's field (isotropic when TensorProblem::latticeGrid())
  std::unique_ptr<LatticeFieldPadding> _lattice_padding;
};

typedef LaplacianOperatorTempl<Discretization::CENTRAL> CentralLaplacian;
typedef LaplacianOperatorTempl<Discretization::ISOTROPIC> IsotropicLaplacian;
typedef LaplacianOperatorTempl<Discretization::SPECTRAL> SpectralLaplacian;
