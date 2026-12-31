/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"
#include "LatticeFieldPadding.h"
#include "StencilKernel.h"
#include "Discretization.h"

/**
 * The gradient of the input, discretized by the template parameter: CentralGradient (3- or
 * 5-point central differences), IsotropicGradient (the [Lattice]'s isotropic stencil) and
 * SpectralGradient (i k in Fourier space). The output is a vector buffer with the components
 * along its last axis, or one component as a scalar buffer.
 */
template <Discretization discretization>
class GradientOperatorTempl : public TensorOperator<torch::Tensor>
{
public:
  static InputParameters validParams();

  GradientOperatorTempl(const InputParameters & parameters);

  virtual void computeBuffer() override;

  /// the input, whose closed-face ghosts the lattice padding fills (isotropic on a lattice grid)
  virtual std::set<std::string> selfPaddedInputs() const override
  {
    return _lattice_padding ? std::set<std::string>{_input_name} : std::set<std::string>{};
  }
  virtual void gridChanged() override;

  /// Parallel FFT uses MPI communication, which cannot be JIT traced
  virtual bool supportsJIT() const override;

protected:
  /// the axes whose derivatives are computed (all of them, or the one component)
  std::vector<unsigned int> _axes;
  /// a single component: the output is a scalar buffer
  const bool _single_component;
  /// components of the vector output (dim, or 3 with zeros beyond dim)
  const unsigned int _components;

  /// ghost layers the stencil reads
  const unsigned int _radius;
  const TensorInputBufferName _input_name;
  const torch::Tensor & _u_in;

  /// one channel per computed axis (central, isotropic)
  StencilKernel _kernel;

  /// the padding of a lattice Boltzmann grid's field (isotropic when TensorProblem::latticeGrid())
  std::unique_ptr<LatticeFieldPadding> _lattice_padding;
};

typedef GradientOperatorTempl<Discretization::CENTRAL> CentralGradient;
typedef GradientOperatorTempl<Discretization::ISOTROPIC> IsotropicGradient;
typedef GradientOperatorTempl<Discretization::SPECTRAL> SpectralGradient;
